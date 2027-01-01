use std::fmt;
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::{self, NonNull};
use std::slice;

use audiocpp_sys::{audiocpp_artifact_kind, audiocpp_result};

use crate::error::{check, cstr_to_string, Result};
use crate::lib;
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
    raw: NonNull<audiocpp_result>,
    owned: bool,
}

unsafe impl Send for AudioResult {}

impl AudioResult {
    pub(crate) fn from_owned(raw: NonNull<audiocpp_result>) -> Self {
        Self { raw, owned: true }
    }

    /// Wraps a borrowed `const audiocpp_result*` without taking ownership.
    ///
    /// # Safety
    ///
    /// The returned `AudioResult` must not outlive the owner of `raw`.
    pub(crate) unsafe fn from_borrowed(raw: NonNull<audiocpp_result>) -> Self {
        Self { raw, owned: false }
    }

    fn as_ptr(&self) -> *const audiocpp_result {
        self.raw.as_ptr()
    }

    /// Borrows the primary interleaved float PCM audio output, if present.
    pub fn audio(&self) -> Result<AudioView<'_>> {
        let (mut samples_ptr, mut frames, mut sample_rate, mut channels) = (ptr::null(), 0, 0, 0);
        check(unsafe {
            lib().audiocpp_result_audio(
                self.as_ptr(),
                &mut samples_ptr,
                &mut frames,
                &mut sample_rate,
                &mut channels,
            )
        })?;
        Ok(unsafe { audio_view_from_raw(samples_ptr, frames, sample_rate, channels) })
    }

    /// Reads the primary text and language outputs, if present.
    pub fn text(&self) -> Result<TextOutput> {
        let (mut text, mut language) = (ptr::null(), ptr::null());
        check(unsafe { lib().audiocpp_result_text(self.as_ptr(), &mut text, &mut language) })?;
        Ok(TextOutput {
            text: cstr_to_string(text),
            language: cstr_to_string(language),
        })
    }

    /// Reads the custom schema identifier and JSON payload, if present.
    pub fn custom_schema(&self) -> Result<CustomSchema> {
        let (mut schema, mut data) = (ptr::null(), ptr::null());
        check(unsafe {
            lib().audiocpp_result_custom_schema(self.as_ptr(), &mut schema, &mut data)
        })?;
        Ok(CustomSchema {
            schema: cstr_to_string(schema),
            data: cstr_to_string(data),
        })
    }

    /// Number of transcript or VAD segments.
    pub fn segment_count(&self) -> usize {
        unsafe { lib().audiocpp_result_segment_count(self.as_ptr()) }
    }

    /// Reads the segment at `index`.
    pub fn segment(&self, index: usize) -> Result<Segment> {
        let (mut start_sample, mut end_sample, mut confidence, mut text) =
            (0i64, 0i64, 0.0f32, ptr::null());
        check(unsafe {
            lib().audiocpp_result_segment(
                self.as_ptr(),
                index,
                &mut start_sample,
                &mut end_sample,
                &mut confidence,
                &mut text,
            )
        })?;
        Ok(Segment {
            start_sample,
            end_sample,
            confidence,
            text: cstr_to_string(text),
        })
    }

    /// Collects all segments in order.
    pub fn segments(&self) -> Result<Vec<Segment>> {
        (0..self.segment_count()).map(|i| self.segment(i)).collect()
    }

    /// Number of speaker turns.
    pub fn speaker_turn_count(&self) -> usize {
        unsafe { lib().audiocpp_result_speaker_turn_count(self.as_ptr()) }
    }

    /// Reads the speaker turn at `index`.
    pub fn speaker_turn(&self, index: usize) -> Result<SpeakerTurn> {
        let (mut start_sample, mut end_sample, mut speaker_id, mut confidence, mut text) =
            (0i64, 0i64, ptr::null(), 0.0f32, ptr::null());
        check(unsafe {
            lib().audiocpp_result_speaker_turn(
                self.as_ptr(),
                index,
                &mut start_sample,
                &mut end_sample,
                &mut speaker_id,
                &mut confidence,
                &mut text,
            )
        })?;
        Ok(SpeakerTurn {
            start_sample,
            end_sample,
            speaker_id: cstr_to_string(speaker_id),
            confidence,
            text: cstr_to_string(text),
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
        unsafe { lib().audiocpp_result_word_count(self.as_ptr()) }
    }

    /// Reads the word timestamp at `index`.
    pub fn word(&self, index: usize) -> Result<Word> {
        let (mut word, mut start_sample, mut end_sample, mut confidence) =
            (ptr::null(), 0i64, 0i64, 0.0f32);
        check(unsafe {
            lib().audiocpp_result_word(
                self.as_ptr(),
                index,
                &mut word,
                &mut start_sample,
                &mut end_sample,
                &mut confidence,
            )
        })?;
        Ok(Word {
            word: cstr_to_string(word),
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
        unsafe { lib().audiocpp_result_named_audio_count(self.as_ptr()) }
    }

    /// Borrows the named audio stream at `index`.
    pub fn named_audio(&self, index: usize) -> Result<NamedAudioView<'_>> {
        let (mut id, mut samples_ptr, mut frames, mut sample_rate, mut channels) =
            (ptr::null(), ptr::null(), 0, 0, 0);
        check(unsafe {
            lib().audiocpp_result_named_audio(
                self.as_ptr(),
                index,
                &mut id,
                &mut samples_ptr,
                &mut frames,
                &mut sample_rate,
                &mut channels,
            )
        })?;
        Ok(NamedAudioView {
            id: cstr_to_string(id),
            audio: unsafe { audio_view_from_raw(samples_ptr, frames, sample_rate, channels) },
        })
    }

    /// Number of attached output artifacts.
    pub fn artifact_count(&self) -> usize {
        unsafe { lib().audiocpp_result_artifact_count(self.as_ptr()) }
    }

    /// Borrows the output artifact at `index`.
    pub fn artifact(&self, index: usize) -> Result<ArtifactView<'_>> {
        let mut kind = audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_CUSTOM;
        let (mut id, mut payload_ptr, mut payload_bytes) = (ptr::null(), ptr::null(), 0usize);
        check(unsafe {
            lib().audiocpp_result_artifact(
                self.as_ptr(),
                index,
                &mut kind,
                &mut id,
                &mut payload_ptr,
                &mut payload_bytes,
            )
        })?;
        let payload = if payload_ptr.is_null() || payload_bytes == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(payload_ptr as *const u8, payload_bytes) }
        };
        Ok(ArtifactView {
            kind: ArtifactKind::from(kind),
            id: cstr_to_string(id),
            payload,
        })
    }

    /// Reads all metadata `(key, value)` pairs for output artifact `index`.
    pub fn artifact_meta(&self, index: usize) -> Result<Vec<(String, String)>> {
        let api = lib();
        let count = unsafe { api.audiocpp_result_artifact_meta_count(self.as_ptr(), index) };
        (0..count)
            .map(|meta_idx| {
                let (mut key, mut value) = (ptr::null(), ptr::null());
                check(unsafe {
                    api.audiocpp_result_artifact_meta(
                        self.as_ptr(),
                        index,
                        meta_idx,
                        &mut key,
                        &mut value,
                    )
                })?;
                Ok((cstr_to_string(key), cstr_to_string(value)))
            })
            .collect()
    }
}

impl Drop for AudioResult {
    fn drop(&mut self) {
        if self.owned {
            unsafe { lib().audiocpp_result_free(self.raw.as_ptr()) };
        }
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

/// # Safety
///
/// `samples_ptr`, when non-null, must point to `frames * channels` valid `f32` samples for `'a`.
unsafe fn audio_view_from_raw<'a>(
    samples_ptr: *const f32,
    frames: usize,
    sample_rate: i32,
    channels: i32,
) -> AudioView<'a> {
    let total = frames.saturating_mul(channels.max(0) as usize);
    let samples = if samples_ptr.is_null() || total == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(samples_ptr, total) }
    };
    AudioView {
        samples,
        frames,
        sample_rate,
        channels,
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
