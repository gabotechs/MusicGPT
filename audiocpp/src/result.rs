use std::fmt;
use std::marker::PhantomData;
use std::ops::Deref;

use audiocpp_sys::ffi;
use cxx::UniquePtr;

use crate::error::{check, Result, Status};
use crate::request::ArtifactKind;
use crate::stream::Event;

/// Borrowed interleaved float PCM audio slice from an [`AudioResult`].
#[derive(Debug, Clone, Copy)]
pub struct AudioView<'a> {
    pub samples: &'a [f32],
    pub frames: usize,
    pub sample_rate: i32,
    pub channels: i32,
}

/// Borrowed named audio stream (e.g. an isolated stem) from an [`AudioResult`].
#[derive(Debug, Clone)]
pub struct NamedAudioView<'a> {
    pub id: String,
    pub audio: AudioView<'a>,
}

/// Borrowed artifact payload from an [`AudioResult`].
#[derive(Debug, Clone)]
pub struct ArtifactView<'a> {
    pub kind: ArtifactKind,
    pub id: String,
    pub payload: &'a [u8],
}

/// Text output and detected/declared language from an [`AudioResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextOutput {
    pub text: String,
    pub language: String,
}

/// Custom schema name and JSON payload from an [`AudioResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomSchema {
    pub schema: String,
    pub data: String,
}

/// Transcript or VAD segment entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start_sample: i64,
    pub end_sample: i64,
    pub confidence: f32,
    pub text: String,
}

/// Speaker diarization turn entry.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerTurn {
    pub start_sample: i64,
    pub end_sample: i64,
    pub speaker_id: String,
    pub confidence: f32,
    pub text: String,
}

/// Word-level timestamp entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub word: String,
    pub start_sample: i64,
    pub end_sample: i64,
    pub confidence: f32,
}

/// Result produced by a session run or stream completion.
pub struct AudioResult {
    inner: UniquePtr<ffi::AudiocppResult>,
}

impl AudioResult {
    pub(crate) fn from_raw(inner: UniquePtr<ffi::AudiocppResult>) -> Self {
        Self { inner }
    }

    fn as_ffi(&self) -> &ffi::AudiocppResult {
        self.inner.as_ref().unwrap()
    }

    /// Borrows the primary interleaved float PCM audio output, if present.
    pub fn audio(&self) -> Result<AudioView<'_>> {
        let (mut frames, mut sample_rate, mut channels) = (0usize, 0i32, 0i32);
        let mut status = Status::ErrRuntime;
        let samples = ffi::audiocpp_result_audio(
            self.as_ffi(),
            &mut frames,
            &mut sample_rate,
            &mut channels,
            &mut status,
        );
        check(status)?;
        Ok(AudioView {
            samples,
            frames,
            sample_rate,
            channels,
        })
    }

    /// Reads the primary text and language outputs, if present.
    pub fn text(&self) -> Result<TextOutput> {
        let (mut text, mut language) = Default::default();
        check(ffi::audiocpp_result_text(
            self.as_ffi(),
            &mut text,
            &mut language,
        ))?;
        Ok(TextOutput { text, language })
    }

    /// Reads the custom schema identifier and JSON payload, if present.
    pub fn custom_schema(&self) -> Result<CustomSchema> {
        let (mut schema, mut data) = Default::default();
        check(ffi::audiocpp_result_custom_schema(
            self.as_ffi(),
            &mut schema,
            &mut data,
        ))?;
        Ok(CustomSchema { schema, data })
    }

    /// Number of transcript or VAD segments.
    pub fn segment_count(&self) -> usize {
        ffi::audiocpp_result_segment_count(self.as_ffi())
    }

    /// Reads the segment at `index`.
    pub fn segment(&self, index: usize) -> Result<Segment> {
        let (mut start_sample, mut end_sample, mut confidence, mut text) =
            (0i64, 0i64, 0.0f32, String::new());
        check(ffi::audiocpp_result_segment(
            self.as_ffi(),
            index,
            &mut start_sample,
            &mut end_sample,
            &mut confidence,
            &mut text,
        ))?;
        Ok(Segment {
            start_sample,
            end_sample,
            confidence,
            text,
        })
    }

    /// Collects all segments in order.
    pub fn segments(&self) -> Result<Vec<Segment>> {
        (0..self.segment_count()).map(|i| self.segment(i)).collect()
    }

    /// Number of speaker turns.
    pub fn speaker_turn_count(&self) -> usize {
        ffi::audiocpp_result_speaker_turn_count(self.as_ffi())
    }

    /// Reads the speaker turn at `index`.
    pub fn speaker_turn(&self, index: usize) -> Result<SpeakerTurn> {
        let (mut start_sample, mut end_sample, mut speaker_id, mut confidence, mut text) =
            (0i64, 0i64, String::new(), 0.0f32, String::new());
        check(ffi::audiocpp_result_speaker_turn(
            self.as_ffi(),
            index,
            &mut start_sample,
            &mut end_sample,
            &mut speaker_id,
            &mut confidence,
            &mut text,
        ))?;
        Ok(SpeakerTurn {
            start_sample,
            end_sample,
            speaker_id,
            confidence,
            text,
        })
    }

    /// Collects all speaker turns in order.
    pub fn speaker_turns(&self) -> Result<Vec<SpeakerTurn>> {
        (0..self.speaker_turn_count())
            .map(|i| self.speaker_turn(i))
            .collect()
    }

    /// Number of word timestamps.
    pub fn word_count(&self) -> usize {
        ffi::audiocpp_result_word_count(self.as_ffi())
    }

    /// Reads the word timestamp at `index`.
    pub fn word(&self, index: usize) -> Result<Word> {
        let (mut word, mut start_sample, mut end_sample, mut confidence) =
            (String::new(), 0i64, 0i64, 0.0f32);
        check(ffi::audiocpp_result_word(
            self.as_ffi(),
            index,
            &mut word,
            &mut start_sample,
            &mut end_sample,
            &mut confidence,
        ))?;
        Ok(Word {
            word,
            start_sample,
            end_sample,
            confidence,
        })
    }

    /// Collects all word timestamps in order.
    pub fn words(&self) -> Result<Vec<Word>> {
        (0..self.word_count()).map(|i| self.word(i)).collect()
    }

    /// Number of named audio streams (e.g. separated stems).
    pub fn named_audio_count(&self) -> usize {
        ffi::audiocpp_result_named_audio_count(self.as_ffi())
    }

    /// Borrows the named audio stream at `index`.
    pub fn named_audio(&self, index: usize) -> Result<NamedAudioView<'_>> {
        let mut id = String::new();
        let (mut frames, mut sample_rate, mut channels) = (0usize, 0i32, 0i32);
        let mut status = Status::ErrRuntime;
        let samples = ffi::audiocpp_result_named_audio(
            self.as_ffi(),
            index,
            &mut id,
            &mut frames,
            &mut sample_rate,
            &mut channels,
            &mut status,
        );
        check(status)?;
        Ok(NamedAudioView {
            id,
            audio: AudioView {
                samples,
                frames,
                sample_rate,
                channels,
            },
        })
    }

    /// Number of attached output artifacts.
    pub fn artifact_count(&self) -> usize {
        ffi::audiocpp_result_artifact_count(self.as_ffi())
    }

    /// Borrows the output artifact at `index`.
    pub fn artifact(&self, index: usize) -> Result<ArtifactView<'_>> {
        let mut kind = ArtifactKind::Custom;
        let mut id = String::new();
        let mut status = Status::ErrRuntime;
        let payload =
            ffi::audiocpp_result_artifact(self.as_ffi(), index, &mut kind, &mut id, &mut status);
        check(status)?;
        Ok(ArtifactView { kind, id, payload })
    }

    /// Reads all metadata `(key, value)` pairs for output artifact `index`.
    pub fn artifact_meta(&self, index: usize) -> Result<Vec<(String, String)>> {
        (0..ffi::audiocpp_result_artifact_meta_count(self.as_ffi(), index))
            .map(|meta_idx| {
                let (mut key, mut value) = Default::default();
                check(ffi::audiocpp_result_artifact_meta(
                    self.as_ffi(),
                    index,
                    meta_idx,
                    &mut key,
                    &mut value,
                ))?;
                Ok((key, value))
            })
            .collect()
    }
}

impl fmt::Debug for AudioResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioResult")
            .field("segments", &self.segment_count())
            .field("named_audio", &self.named_audio_count())
            .field("artifacts", &self.artifact_count())
            .finish()
    }
}

/// Borrowed view of an [`AudioResult`] tied to the lifetime of its parent [`Event`].
pub struct EventResult<'a> {
    inner: AudioResult,
    _parent: PhantomData<&'a Event>,
}

impl<'a> EventResult<'a> {
    pub(crate) fn new(inner: AudioResult) -> Self {
        Self {
            inner,
            _parent: PhantomData,
        }
    }
}

impl Deref for EventResult<'_> {
    type Target = AudioResult;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl fmt::Debug for EventResult<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}
