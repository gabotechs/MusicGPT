use std::ffi::{c_char, c_void, CString};
use std::fmt;
use std::ptr::{self, NonNull};

use audiocpp_sys::{audiocpp_artifact_kind, audiocpp_request, lib};

use crate::error::{check, opt_cstring, to_cstring, validate_pcm_frames, Result};

/// Opaque artifact payload category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArtifactKind {
    SpeakerEmbedding,
    StyleEmbedding,
    PromptEmbedding,
    AcousticTokens,
    Midi,
    TranscriptAlignment,
    DiarizationState,
    VadState,
    Custom,
}

impl From<ArtifactKind> for audiocpp_artifact_kind {
    fn from(kind: ArtifactKind) -> Self {
        match kind {
            ArtifactKind::SpeakerEmbedding => Self::AUDIOCPP_ARTIFACT_SPEAKER_EMBEDDING,
            ArtifactKind::StyleEmbedding => Self::AUDIOCPP_ARTIFACT_STYLE_EMBEDDING,
            ArtifactKind::PromptEmbedding => Self::AUDIOCPP_ARTIFACT_PROMPT_EMBEDDING,
            ArtifactKind::AcousticTokens => Self::AUDIOCPP_ARTIFACT_ACOUSTIC_TOKENS,
            ArtifactKind::Midi => Self::AUDIOCPP_ARTIFACT_MIDI,
            ArtifactKind::TranscriptAlignment => Self::AUDIOCPP_ARTIFACT_TRANSCRIPT_ALIGNMENT,
            ArtifactKind::DiarizationState => Self::AUDIOCPP_ARTIFACT_DIARIZATION_STATE,
            ArtifactKind::VadState => Self::AUDIOCPP_ARTIFACT_VAD_STATE,
            ArtifactKind::Custom => Self::AUDIOCPP_ARTIFACT_CUSTOM,
        }
    }
}

impl From<audiocpp_artifact_kind> for ArtifactKind {
    fn from(raw: audiocpp_artifact_kind) -> Self {
        match raw {
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_SPEAKER_EMBEDDING => Self::SpeakerEmbedding,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_STYLE_EMBEDDING => Self::StyleEmbedding,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_PROMPT_EMBEDDING => Self::PromptEmbedding,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_ACOUSTIC_TOKENS => Self::AcousticTokens,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_MIDI => Self::Midi,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_TRANSCRIPT_ALIGNMENT => {
                Self::TranscriptAlignment
            }
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_DIARIZATION_STATE => Self::DiarizationState,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_VAD_STATE => Self::VadState,
            audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_CUSTOM => Self::Custom,
        }
    }
}

/// Input request passed to [`crate::Session::run`] or [`crate::Session::stream_start`].
pub struct Request {
    raw: NonNull<audiocpp_request>,
}

unsafe impl Send for Request {}

impl Request {
    /// Creates an empty request.
    pub fn new() -> Self {
        let raw = NonNull::new(unsafe { lib().audiocpp_request_create() })
            .expect("audiocpp_request_create returned null");
        Self { raw }
    }

    /// Sets the primary text prompt and optional language hint.
    pub fn set_text(&mut self, text: &str, language: Option<&str>) -> Result<&mut Self> {
        let text_c = to_cstring(text)?;
        let lang_c = opt_cstring(language)?;
        let lang_ptr = lang_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        check(unsafe {
            lib().audiocpp_request_set_text(self.raw.as_ptr(), text_c.as_ptr(), lang_ptr)
        })?;
        Ok(self)
    }

    /// Sets the transcript language without mutating `options["language"]`.
    pub fn set_text_language(&mut self, language: &str) -> Result<&mut Self> {
        let lang_c = to_cstring(language)?;
        check(unsafe {
            lib().audiocpp_request_set_text_language(self.raw.as_ptr(), lang_c.as_ptr())
        })?;
        Ok(self)
    }

    /// Sets interleaved float PCM input audio (`samples.len() == frames * channels`).
    pub fn set_audio(
        &mut self,
        samples: &[f32],
        sample_rate: i32,
        channels: i32,
    ) -> Result<&mut Self> {
        let frames = validate_pcm_frames(samples, channels)?;
        let ptr = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        check(unsafe {
            lib().audiocpp_request_set_audio(self.raw.as_ptr(), ptr, frames, sample_rate, channels)
        })?;
        Ok(self)
    }

    /// Sets interleaved float PCM speaker reference audio (`samples.len() == frames * channels`).
    pub fn set_voice_audio(
        &mut self,
        samples: &[f32],
        sample_rate: i32,
        channels: i32,
    ) -> Result<&mut Self> {
        let frames = validate_pcm_frames(samples, channels)?;
        let ptr = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        check(unsafe {
            lib().audiocpp_request_set_voice_audio(
                self.raw.as_ptr(),
                ptr,
                frames,
                sample_rate,
                channels,
            )
        })?;
        Ok(self)
    }

    /// Sets a cached speaker reference ID.
    pub fn set_voice_id(&mut self, cached_voice_id: &str) -> Result<&mut Self> {
        let id_c = to_cstring(cached_voice_id)?;
        check(unsafe { lib().audiocpp_request_set_voice_id(self.raw.as_ptr(), id_c.as_ptr()) })?;
        Ok(self)
    }

    /// Sets the style conditioning language.
    pub fn set_style_language(&mut self, language: &str) -> Result<&mut Self> {
        let lang_c = to_cstring(language)?;
        check(unsafe {
            lib().audiocpp_request_set_style_language(self.raw.as_ptr(), lang_c.as_ptr())
        })?;
        Ok(self)
    }

    /// Sets the style emotion string.
    pub fn set_emotion(&mut self, emotion: &str) -> Result<&mut Self> {
        let emotion_c = to_cstring(emotion)?;
        check(unsafe {
            lib().audiocpp_request_set_emotion(self.raw.as_ptr(), emotion_c.as_ptr())
        })?;
        Ok(self)
    }

    /// Sets the speaking rate multiplier.
    pub fn set_speaking_rate(&mut self, speaking_rate: f32) -> Result<&mut Self> {
        check(unsafe {
            lib().audiocpp_request_set_speaking_rate(self.raw.as_ptr(), speaking_rate)
        })?;
        Ok(self)
    }

    /// Sets the pitch shift amount.
    pub fn set_pitch_shift(&mut self, pitch_shift: f32) -> Result<&mut Self> {
        check(unsafe { lib().audiocpp_request_set_pitch_shift(self.raw.as_ptr(), pitch_shift) })?;
        Ok(self)
    }

    /// Sets the energy scale multiplier.
    pub fn set_energy_scale(&mut self, energy_scale: f32) -> Result<&mut Self> {
        check(unsafe { lib().audiocpp_request_set_energy_scale(self.raw.as_ptr(), energy_scale) })?;
        Ok(self)
    }

    /// Sets a key/value style tag.
    pub fn set_style_tag(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        let key_c = to_cstring(key)?;
        let val_c = to_cstring(value)?;
        check(unsafe {
            lib().audiocpp_request_set_style_tag(self.raw.as_ptr(), key_c.as_ptr(), val_c.as_ptr())
        })?;
        Ok(self)
    }

    /// Attaches an opaque artifact payload and returns its index.
    pub fn add_artifact(&mut self, kind: ArtifactKind, id: &str, payload: &[u8]) -> Result<usize> {
        let id_c = to_cstring(id)?;
        let payload_ptr = if payload.is_empty() {
            ptr::null()
        } else {
            payload.as_ptr() as *const c_void
        };
        let mut index = 0usize;
        check(unsafe {
            lib().audiocpp_request_add_artifact(
                self.raw.as_ptr(),
                kind.into(),
                id_c.as_ptr(),
                payload_ptr,
                payload.len(),
                &mut index,
            )
        })?;
        Ok(index)
    }

    /// Sets a metadata key/value pair on a previously added artifact.
    pub fn set_artifact_meta(&mut self, index: usize, key: &str, value: &str) -> Result<&mut Self> {
        let key_c = to_cstring(key)?;
        let val_c = to_cstring(value)?;
        check(unsafe {
            lib().audiocpp_request_set_artifact_meta(
                self.raw.as_ptr(),
                index,
                key_c.as_ptr(),
                val_c.as_ptr(),
            )
        })?;
        Ok(self)
    }

    /// Sets a single-valued request option.
    pub fn set_option(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        let key_c = to_cstring(key)?;
        let val_c = to_cstring(value)?;
        check(unsafe {
            lib().audiocpp_request_set_option(self.raw.as_ptr(), key_c.as_ptr(), val_c.as_ptr())
        })?;
        Ok(self)
    }

    /// Sets a list-valued request option.
    pub fn set_option_array(&mut self, key: &str, values: &[&str]) -> Result<&mut Self> {
        let key_c = to_cstring(key)?;
        let owned: Vec<CString> = values
            .iter()
            .map(|&s| to_cstring(s))
            .collect::<Result<_>>()?;
        let ptrs: Vec<*const c_char> = owned.iter().map(|s| s.as_ptr()).collect();
        let arr_ptr = if ptrs.is_empty() {
            ptr::null()
        } else {
            ptrs.as_ptr()
        };
        check(unsafe {
            lib().audiocpp_request_set_option_array(
                self.raw.as_ptr(),
                key_c.as_ptr(),
                arr_ptr,
                ptrs.len(),
            )
        })?;
        Ok(self)
    }

    pub(crate) fn as_raw_ptr(&self) -> *const audiocpp_request {
        self.raw.as_ptr()
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        unsafe { lib().audiocpp_request_free(self.raw.as_ptr()) };
    }
}

impl Default for Request {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Request").finish_non_exhaustive()
    }
}
