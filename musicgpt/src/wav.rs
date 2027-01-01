use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};

use audiocpp::AudioView;
use hound::{SampleFormat, WavReader};

/// Owned interleaved float32 PCM audio buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AudioBuffer {
    pub(crate) samples: Vec<f32>,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u16,
}

impl AudioBuffer {
    /// Total number of per-channel PCM frames in this buffer.
    pub(crate) fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    /// Borrows this buffer as an [`AudioView`] for `audiocpp` / WAV encoding APIs.
    pub(crate) fn as_view(&self) -> AudioView<'_> {
        AudioView {
            samples: &self.samples,
            frames: self.frames(),
            sample_rate: self.sample_rate as i32,
            channels: self.channels as i32,
        }
    }

    /// Slices the buffer to `[start_sec, end_sec)` in seconds, clamping `end_sec` to the audio length.
    pub(crate) fn slice(
        &self,
        start_sec: Option<f32>,
        end_sec: Option<f32>,
    ) -> Result<Self, WavError> {
        let ch = self.channels as usize;
        if ch == 0 || self.sample_rate == 0 {
            return Err(WavError::InvalidSlice("audio buffer has no samples".into()));
        }
        let total_frames = self.frames();
        let start_frame = match start_sec {
            Some(s) if !s.is_finite() || s < 0.0 => {
                return Err(WavError::InvalidSlice(format!(
                    "start time {s} must be non-negative"
                )));
            }
            Some(s) => (s as f64 * self.sample_rate as f64).round() as usize,
            None => 0,
        };
        let end_frame = match end_sec {
            Some(e) if !e.is_finite() || e <= 0.0 => {
                return Err(WavError::InvalidSlice(format!(
                    "end time {e} must be greater than 0"
                )));
            }
            Some(e) => ((e as f64 * self.sample_rate as f64).round() as usize).min(total_frames),
            None => total_frames,
        };
        if start_frame >= end_frame {
            let duration = total_frames as f64 / self.sample_rate as f64;
            return Err(WavError::InvalidSlice(format!(
                "empty slice (audio duration is {duration:.2}s)"
            )));
        }
        Ok(Self {
            samples: self.samples[start_frame * ch..end_frame * ch].to_vec(),
            sample_rate: self.sample_rate,
            channels: self.channels,
        })
    }
}

/// Errors produced when decoding or encoding WAV audio.
#[derive(Debug, thiserror::Error)]
pub(crate) enum WavError {
    #[error("wav codec error: {0}")]
    Hound(#[from] hound::Error),
    #[error("unsupported wav bit depth: {0}")]
    UnsupportedBits(u16),
    #[error("stream audio format changed mid-stream")]
    FormatChanged,
    #[error("invalid audio slice: {0}")]
    InvalidSlice(String),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

impl From<WavError> for io::Error {
    fn from(err: WavError) -> Self {
        match err {
            WavError::Io(io_err) => io_err,
            other => io::Error::other(other),
        }
    }
}

/// Decodes a WAV stream (integer PCM or 32-bit float) into normalized `[-1.0, 1.0]` f32 samples.
pub(crate) fn read_wav<R: Read>(reader: R) -> Result<AudioBuffer, WavError> {
    let wav = WavReader::new(reader)?;
    let spec = wav.spec();
    let samples = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => wav.into_samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        (SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = (1u64 << (bits - 1)) as f32;
            wav.into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
        (_, bits) => return Err(WavError::UnsupportedBits(bits)),
    };
    Ok(AudioBuffer {
        samples,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
    })
}

/// Encodes `audio` as 16-bit PCM WAV bytes with exact header lengths and writes them to `writer`.
pub(crate) fn write_wav<W: Write>(writer: W, audio: AudioView<'_>) -> Result<(), WavError> {
    let mut out = BufWriter::new(writer);
    let data_bytes = u32::try_from(audio.samples.len() * 2).unwrap_or(u32::MAX);
    write_wav_header(
        &mut out,
        audio.sample_rate as u32,
        audio.channels as u16,
        Some(data_bytes),
    )?;
    write_pcm16_samples(&mut out, audio.samples)?;
    out.flush()?;
    Ok(())
}

/// Incrementally encodes 16-bit PCM WAV chunks to a writer as audio arrives.
///
/// Emits a standard streaming RIFF/WAV header (`0xFFFFFFFF` sizes) on the first chunk so
/// non-seekable pipes (`stdout`) can be consumed immediately. Call [`Self::finish_seekable`]
/// for files to patch exact RIFF/data byte lengths on completion.
pub(crate) struct StreamingWavWriter<W: Write> {
    writer: BufWriter<W>,
    format: Option<(u32, u16)>,
    frames_written: u64,
    data_bytes: u64,
}

impl<W: Write> StreamingWavWriter<W> {
    /// Wraps `writer` for incremental WAV encoding.
    pub(crate) fn new(writer: W) -> Self {
        Self {
            writer: BufWriter::new(writer),
            format: None,
            frames_written: 0,
            data_bytes: 0,
        }
    }

    /// Writes and flushes one interleaved f32 PCM chunk.
    pub(crate) fn write_chunk(&mut self, audio: AudioView<'_>) -> Result<(), WavError> {
        if audio.samples.is_empty() {
            return Ok(());
        }
        let fmt = (audio.sample_rate as u32, audio.channels as u16);
        match self.format {
            None => {
                write_wav_header(&mut self.writer, fmt.0, fmt.1, None)?;
                self.format = Some(fmt);
            }
            Some(prev) if prev != fmt => return Err(WavError::FormatChanged),
            Some(_) => {}
        }
        write_pcm16_samples(&mut self.writer, audio.samples)?;
        self.writer.flush()?;
        self.frames_written += audio.frames as u64;
        self.data_bytes += (audio.samples.len() * 2) as u64;
        Ok(())
    }

    /// Audio format `(sample_rate, channels)` observed on the stream, if any chunks were written.
    pub(crate) fn format(&self) -> Option<(u32, u16)> {
        self.format
    }

    /// Total frames written so far.
    pub(crate) fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// Flushes a non-seekable stream (such as `stdout`), leaving streaming `0xFFFFFFFF` sizes.
    pub(crate) fn finish_stream(mut self) -> Result<(), WavError> {
        self.writer.flush()?;
        Ok(())
    }
}

impl<W: Write + Seek> StreamingWavWriter<W> {
    /// Flushes and patches the RIFF/data header lengths on a seekable file.
    pub(crate) fn finish_seekable(mut self) -> Result<(), WavError> {
        self.writer.flush()?;
        if self.format.is_some() {
            let mut inner = self.writer.into_inner().map_err(|e| e.into_error())?;
            let data_size = u32::try_from(self.data_bytes).unwrap_or(u32::MAX);
            let riff_size = data_size.saturating_add(36);
            inner.seek(SeekFrom::Start(4))?;
            inner.write_all(&riff_size.to_le_bytes())?;
            inner.seek(SeekFrom::Start(40))?;
            inner.write_all(&data_size.to_le_bytes())?;
            inner.flush()?;
        }
        Ok(())
    }
}

fn write_wav_header<W: Write>(
    writer: &mut W,
    sample_rate: u32,
    channels: u16,
    data_bytes: Option<u32>,
) -> io::Result<()> {
    let data_size = data_bytes.unwrap_or(u32::MAX);
    let riff_size = data_bytes.map_or(u32::MAX, |n| n.saturating_add(36));
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?; // PCM
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&16u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_size.to_le_bytes())?;
    Ok(())
}

fn write_pcm16_samples<W: Write>(writer: &mut W, samples: &[f32]) -> io::Result<()> {
    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        writer.write_all(&pcm.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn wav_roundtrip_preserves_stereo_pcm_and_metadata() {
        let input = [0.0_f32, 0.5, -0.5, 1.0, -1.0, 0.25];
        let view = AudioView {
            samples: &input,
            frames: 3,
            sample_rate: 44_100,
            channels: 2,
        };

        let mut encoded = Vec::new();
        write_wav(&mut encoded, view).unwrap();
        let decoded = read_wav(Cursor::new(&encoded)).unwrap();

        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples.len(), input.len());
        for (a, b) in input.iter().zip(decoded.samples.iter()) {
            assert!((a - b).abs() < 1e-3, "sample mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn streaming_wav_seekable_patches_exact_sizes_and_matches_one_shot() {
        let chunk_a = [0.0_f32, 0.5, -0.5, 0.25];
        let chunk_b = [1.0_f32, -1.0];
        let combined = [0.0_f32, 0.5, -0.5, 0.25, 1.0, -1.0];

        let mut cursor = Cursor::new(Vec::new());
        {
            let mut w = StreamingWavWriter::new(&mut cursor);
            w.write_chunk(AudioView {
                samples: &chunk_a,
                frames: 2,
                sample_rate: 48_000,
                channels: 2,
            })
            .unwrap();
            w.write_chunk(AudioView {
                samples: &chunk_b,
                frames: 1,
                sample_rate: 48_000,
                channels: 2,
            })
            .unwrap();
            assert_eq!(w.frames_written(), 3);
            w.finish_seekable().unwrap();
        }

        let mut expected = Vec::new();
        write_wav(
            &mut expected,
            AudioView {
                samples: &combined,
                frames: 3,
                sample_rate: 48_000,
                channels: 2,
            },
        )
        .unwrap();
        assert_eq!(cursor.into_inner(), expected);
    }

    #[test]
    fn streaming_wav_non_seekable_writes_streaming_unknown_sizes() {
        let mut buf = Vec::new();
        let mut w = StreamingWavWriter::new(&mut buf);
        w.write_chunk(AudioView {
            samples: &[0.25, -0.25],
            frames: 1,
            sample_rate: 48_000,
            channels: 2,
        })
        .unwrap();
        w.finish_stream().unwrap();

        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), u32::MAX);
        assert_eq!(&buf[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes(buf[40..44].try_into().unwrap()),
            u32::MAX
        );
        assert_eq!(buf.len(), 44 + 4);
    }

    #[test]
    fn audio_buffer_slice_extracts_frame_window_and_rejects_empty_ranges() {
        // 4 stereo frames at 2 Hz = 2.0 seconds
        let buf = AudioBuffer {
            samples: vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1, 3.0, 3.1],
            sample_rate: 2,
            channels: 2,
        };

        let mid = buf.slice(Some(0.5), Some(1.5)).unwrap();
        assert_eq!(mid.samples, vec![1.0, 1.1, 2.0, 2.1]);

        // End past duration clamps cleanly to the end of the buffer.
        let tail = buf.slice(Some(1.5), Some(10.0)).unwrap();
        assert_eq!(tail.samples, vec![3.0, 3.1]);

        assert!(buf.slice(Some(1.5), Some(1.0)).is_err());
        assert!(buf.slice(Some(2.0), None).is_err());
    }
}
