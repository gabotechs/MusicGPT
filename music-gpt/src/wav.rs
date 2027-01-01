use std::io::{self, Cursor, Read, Write};

use audiocpp::AudioView;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

/// Owned interleaved float32 PCM audio buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Errors produced when decoding or encoding WAV audio.
#[derive(Debug, thiserror::Error)]
pub enum WavError {
    #[error("wav codec error: {0}")]
    Hound(#[from] hound::Error),
    #[error("unsupported wav bit depth: {0}")]
    UnsupportedBits(u16),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

/// Decodes a WAV stream (integer PCM or 32-bit float) into normalized `[-1.0, 1.0]` f32 samples.
pub fn read_wav<R: Read>(reader: R) -> Result<AudioBuffer, WavError> {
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

/// Encodes `audio` as 16-bit PCM WAV bytes and writes them to `writer`.
pub fn write_wav<W: Write>(mut writer: W, audio: AudioView<'_>) -> Result<(), WavError> {
    let spec = WavSpec {
        channels: audio.channels as u16,
        sample_rate: audio.sample_rate as u32,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    // hound::WavWriter requires Seek, so buffer in memory to support non-seekable writers like stdout.
    let mut bytes = Vec::with_capacity(44 + audio.samples.len() * 2);
    {
        let mut wav = WavWriter::new(Cursor::new(&mut bytes), spec)?;
        for &s in audio.samples {
            let pcm = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            wav.write_sample(pcm)?;
        }
        wav.finalize()?;
    }
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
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
}
