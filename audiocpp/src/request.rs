use std::fmt;

use audiocpp_sys::ffi::{self, AudiocppArtifactKind};
use cxx::UniquePtr;

use crate::error::{check, opt_str, validate_pcm_frames, Result};

/// Opaque artifact payload category.
pub type ArtifactKind = AudiocppArtifactKind;

/// Input request passed to [`crate::Session::run`] or [`crate::Session::stream_start`].
pub struct Request {
    inner: UniquePtr<ffi::Request>,
}

impl Request {
    /// Creates an empty request.
    pub fn new() -> Self {
        let inner = ffi::audiocpp_request_create();
        assert!(!inner.is_null(), "audiocpp_request_create returned null");
        Self { inner }
    }

    /// Sets the primary text prompt and optional language hint.
    pub fn set_text(&mut self, text: &str, language: Option<&str>) -> Result<&mut Self> {
        let lang = opt_str(language);
        check(ffi::audiocpp_request_set_text(
            self.inner.pin_mut(),
            text,
            &lang,
        ))?;
        Ok(self)
    }

    /// Sets the transcript language without mutating `options["language"]`.
    pub fn set_text_language(&mut self, language: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_text_language(
            self.inner.pin_mut(),
            language,
        ))?;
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
        check(unsafe {
            ffi::audiocpp_request_set_audio(
                self.inner.pin_mut(),
                samples,
                frames,
                sample_rate,
                channels,
            )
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
        check(unsafe {
            ffi::audiocpp_request_set_voice_audio(
                self.inner.pin_mut(),
                samples,
                frames,
                sample_rate,
                channels,
            )
        })?;
        Ok(self)
    }

    /// Sets a cached speaker reference ID.
    pub fn set_voice_id(&mut self, cached_voice_id: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_voice_id(
            self.inner.pin_mut(),
            cached_voice_id,
        ))?;
        Ok(self)
    }

    /// Sets the style conditioning language.
    pub fn set_style_language(&mut self, language: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_style_language(
            self.inner.pin_mut(),
            language,
        ))?;
        Ok(self)
    }

    /// Sets the style emotion string.
    pub fn set_emotion(&mut self, emotion: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_emotion(
            self.inner.pin_mut(),
            emotion,
        ))?;
        Ok(self)
    }

    /// Sets the speaking rate multiplier.
    pub fn set_speaking_rate(&mut self, speaking_rate: f32) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_speaking_rate(
            self.inner.pin_mut(),
            speaking_rate,
        ))?;
        Ok(self)
    }

    /// Sets the pitch shift amount.
    pub fn set_pitch_shift(&mut self, pitch_shift: f32) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_pitch_shift(
            self.inner.pin_mut(),
            pitch_shift,
        ))?;
        Ok(self)
    }

    /// Sets the energy scale multiplier.
    pub fn set_energy_scale(&mut self, energy_scale: f32) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_energy_scale(
            self.inner.pin_mut(),
            energy_scale,
        ))?;
        Ok(self)
    }

    /// Sets a key/value style tag.
    pub fn set_style_tag(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_style_tag(
            self.inner.pin_mut(),
            key,
            value,
        ))?;
        Ok(self)
    }

    /// Attaches an opaque artifact payload and returns its index.
    pub fn add_artifact(&mut self, kind: ArtifactKind, id: &str, payload: &[u8]) -> Result<usize> {
        let mut index = 0usize;
        check(ffi::audiocpp_request_add_artifact(
            self.inner.pin_mut(),
            kind,
            id,
            payload,
            &mut index,
        ))?;
        Ok(index)
    }

    /// Sets a metadata key/value pair on a previously added artifact.
    pub fn set_artifact_meta(&mut self, index: usize, key: &str, value: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_artifact_meta(
            self.inner.pin_mut(),
            index,
            key,
            value,
        ))?;
        Ok(self)
    }

    /// Sets a single-valued request option.
    pub fn set_option(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_request_set_option(
            self.inner.pin_mut(),
            key,
            value,
        ))?;
        Ok(self)
    }

    /// Sets a list-valued request option.
    pub fn set_option_array(&mut self, key: &str, values: &[&str]) -> Result<&mut Self> {
        let owned: Vec<String> = values.iter().map(|&s| s.to_string()).collect();
        check(ffi::audiocpp_request_set_option_array(
            self.inner.pin_mut(),
            key,
            &owned,
        ))?;
        Ok(self)
    }

    pub(crate) fn as_ffi(&self) -> &ffi::Request {
        self.inner.as_ref().unwrap()
    }

    pub(crate) fn as_raw_ptr(&self) -> *const ffi::Request {
        self.as_ffi() as *const ffi::Request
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
