use std::fmt;
use std::ptr::NonNull;

use audiocpp_sys::{
    audiocpp_event, audiocpp_result, audiocpp_stream_input_kind, audiocpp_stream_output_kind,
    audiocpp_voice_activity_kind,
};

use crate::error::{check, Result};
use crate::lib;
use crate::result::{AudioResult, EventResult};

/// Streaming input contract advertised by a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamInputKind {
    None,
    AudioChunks,
}

impl From<audiocpp_stream_input_kind> for StreamInputKind {
    fn from(raw: audiocpp_stream_input_kind) -> Self {
        match raw {
            audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_NONE => Self::None,
            audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_AUDIO_CHUNKS => Self::AudioChunks,
        }
    }
}

/// Streaming output contract advertised by a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamOutputKind {
    FinalResult,
    PullEvents,
}

impl From<audiocpp_stream_output_kind> for StreamOutputKind {
    fn from(raw: audiocpp_stream_output_kind) -> Self {
        match raw {
            audiocpp_stream_output_kind::AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT => Self::FinalResult,
            audiocpp_stream_output_kind::AUDIOCPP_STREAM_OUTPUT_PULL_EVENTS => Self::PullEvents,
        }
    }
}

/// Voice activity transition kind reported on streaming VAD events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceActivityKind {
    SpeechStart,
    SpeechEnd,
    SpeechSegment,
}

impl From<audiocpp_voice_activity_kind> for VoiceActivityKind {
    fn from(raw: audiocpp_voice_activity_kind) -> Self {
        match raw {
            audiocpp_voice_activity_kind::AUDIOCPP_VOICE_ACTIVITY_SPEECH_START => Self::SpeechStart,
            audiocpp_voice_activity_kind::AUDIOCPP_VOICE_ACTIVITY_SPEECH_END => Self::SpeechEnd,
            audiocpp_voice_activity_kind::AUDIOCPP_VOICE_ACTIVITY_SPEECH_SEGMENT => {
                Self::SpeechSegment
            }
        }
    }
}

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
    raw: NonNull<audiocpp_event>,
    owned: bool,
}

unsafe impl Send for Event {}

impl Event {
    pub(crate) fn from_owned(raw: NonNull<audiocpp_event>) -> Self {
        Self { raw, owned: true }
    }

    /// Wraps a borrowed `const audiocpp_event*` without taking ownership.
    ///
    /// # Safety
    ///
    /// The returned `Event` must not outlive the callback invocation that provided `raw`.
    pub(crate) unsafe fn from_borrowed(raw: NonNull<audiocpp_event>) -> Self {
        Self { raw, owned: false }
    }

    fn as_ptr(&self) -> *const audiocpp_event {
        self.raw.as_ptr()
    }

    /// Returns `true` if this event marks the end of the stream.
    pub fn is_final(&self) -> bool {
        unsafe { lib().audiocpp_event_is_final(self.as_ptr()) != 0 }
    }

    /// Borrows the [`AudioResult`] payload carried by this event, if any.
    pub fn as_result(&self) -> Option<EventResult<'_>> {
        let raw = unsafe { lib().audiocpp_event_as_result(self.as_ptr()) };
        NonNull::new(raw as *mut audiocpp_result)
            .map(|ptr| EventResult::new(unsafe { AudioResult::from_borrowed(ptr) }))
    }

    /// Number of voice activity entries in this event.
    pub fn voice_activity_count(&self) -> usize {
        unsafe { lib().audiocpp_event_voice_activity_count(self.as_ptr()) }
    }

    /// Reads the voice activity entry at `index`.
    pub fn voice_activity(&self, index: usize) -> Result<VoiceActivity> {
        let mut kind = audiocpp_voice_activity_kind::AUDIOCPP_VOICE_ACTIVITY_SPEECH_START;
        let mut sample = 0i64;
        let mut probability = 0.0f32;
        check(unsafe {
            lib().audiocpp_event_voice_activity(
                self.as_ptr(),
                index,
                &mut kind,
                &mut sample,
                &mut probability,
            )
        })?;
        Ok(VoiceActivity {
            kind: VoiceActivityKind::from(kind),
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

impl Drop for Event {
    fn drop(&mut self) {
        if self.owned {
            unsafe { lib().audiocpp_event_free(self.raw.as_ptr()) };
        }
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
