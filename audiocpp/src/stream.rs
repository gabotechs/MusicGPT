use std::fmt;

use audiocpp_sys::ffi::{
    self, AudiocppStreamInputKind, AudiocppStreamOutputKind, AudiocppVoiceActivityKind,
};
use cxx::UniquePtr;

use crate::error::{check, Result};
use crate::result::{AudioResult, EventResult};

/// Streaming input contract advertised by a session.
pub type StreamInputKind = AudiocppStreamInputKind;

/// Streaming output contract advertised by a session.
pub type StreamOutputKind = AudiocppStreamOutputKind;

/// Voice activity transition kind reported on streaming VAD events.
pub type VoiceActivityKind = AudiocppVoiceActivityKind;

/// Streaming input/output policy and preferred chunk size for a session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamPolicy {
    pub input: StreamInputKind,
    pub output: StreamOutputKind,
    pub preferred_chunk_samples: i64,
    pub preferred_chunk_seconds: f64,
}

/// Voice activity entry carried by a streaming [`Event`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceActivity {
    pub kind: VoiceActivityKind,
    pub sample: i64,
    pub probability: f32,
}

/// Event emitted during a streaming session.
pub struct Event {
    inner: UniquePtr<ffi::Event>,
}

impl Event {
    pub(crate) fn from_raw(inner: UniquePtr<ffi::Event>) -> Self {
        Self { inner }
    }

    fn as_ffi(&self) -> &ffi::Event {
        self.inner.as_ref().unwrap()
    }

    /// Returns `true` if this event marks the end of the stream.
    pub fn is_final(&self) -> bool {
        ffi::audiocpp_event_is_final(self.as_ffi()) != 0
    }

    /// Borrows the [`AudioResult`] payload carried by this event, if any.
    pub fn as_result(&self) -> Option<EventResult<'_>> {
        let raw = unsafe { ffi::audiocpp_event_as_result(self.as_ffi()) };
        (!raw.is_null()).then(|| EventResult::new(AudioResult::from_raw(raw)))
    }

    /// Number of voice activity entries in this event.
    pub fn voice_activity_count(&self) -> usize {
        ffi::audiocpp_event_voice_activity_count(self.as_ffi())
    }

    /// Reads the voice activity entry at `index`.
    pub fn voice_activity(&self, index: usize) -> Result<VoiceActivity> {
        let mut kind = VoiceActivityKind::SpeechStart;
        let mut sample = 0i64;
        let mut probability = 0.0f32;
        check(ffi::audiocpp_event_voice_activity(
            self.as_ffi(),
            index,
            &mut kind,
            &mut sample,
            &mut probability,
        ))?;
        Ok(VoiceActivity {
            kind,
            sample,
            probability,
        })
    }

    /// Collects all voice activity entries in this event.
    pub fn voice_activities(&self) -> Result<Vec<VoiceActivity>> {
        (0..self.voice_activity_count())
            .map(|i| self.voice_activity(i))
            .collect()
    }
}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event")
            .field("is_final", &self.is_final())
            .field("voice_activities", &self.voice_activity_count())
            .finish()
    }
}
