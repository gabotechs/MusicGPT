//! Safe, idiomatic, unopinionated Rust wrapper over [`audiocpp_sys`].
//!
//! Translates the raw `audio.cpp` C ABI into safe Rust types (`Result`, `Option`,
//! slices, lifetimes, and closures) without adding opinionated workflows or policy.

mod error;
mod model;
mod options;
mod registry;
mod request;
mod result;
mod session;
mod stream;

use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::{Mutex, RwLock};

use audiocpp_sys::{self, audiocpp_log_level, lib, AudiocppLib};

pub use audiocpp_sys::{
    AUDIOCPP_ABI_VERSION_MAJOR, AUDIOCPP_ABI_VERSION_MINOR, AUDIOCPP_ABI_VERSION_PATCH,
};
pub use error::{Error, Result, Status};
pub use model::{Model, SessionBuilder};
pub use options::{BackendConfig, BackendInfo, ModelConfig, OptionInfo, OptionScope, Options};
pub use registry::Registry;
pub use request::{ArtifactKind, Request};
pub use result::{
    ArtifactView, AudioResult, AudioView, CustomSchema, EventResult, NamedAudioView, Segment,
    SpeakerTurn, TextOutput, Word,
};
pub use session::Session;
pub use stream::{
    Event, StreamInputKind, StreamOutputKind, StreamPolicy, VoiceActivity, VoiceActivityKind,
};

use error::{cstr_to_opt_string, cstr_to_string, to_cstring};

/// Log severity level emitted by `audio.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogLevel {
    None,
    Debug,
    Info,
    Warn,
    Error,
    Cont,
}

impl From<audiocpp_log_level> for LogLevel {
    fn from(raw: audiocpp_log_level) -> Self {
        match raw {
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_NONE => Self::None,
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_DEBUG => Self::Debug,
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_INFO => Self::Info,
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_WARN => Self::Warn,
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_ERROR => Self::Error,
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_CONT => Self::Cont,
        }
    }
}

/// Explicitly loads `libaudiocpp` from `path`, overriding automatic discovery/download.
///
/// Subsequent calls after initialization are no-ops.
pub fn init_from(path: impl AsRef<Path>) -> Result<()> {
    let api = unsafe { audiocpp_sys::init_from(path.as_ref()) }
        .map_err(|err| Error::load_failed(err.to_string()))?;
    sync_log_callback(api);
    Ok(())
}

/// Packed `(major << 16) | (minor << 8) | patch` C ABI version reported by `libaudiocpp`.
pub fn abi_version() -> u32 {
    unsafe { lib().audiocpp_abi_version() }
}

/// Build version string reported by `libaudiocpp`.
pub fn build_version() -> String {
    cstr_to_string(unsafe { lib().audiocpp_build_version() })
}

/// Canonical task tokens accepted by this `audio.cpp` build.
pub fn task_names() -> Vec<String> {
    let api = lib();
    let count = unsafe { api.audiocpp_task_count() };
    (0..count)
        .filter_map(|i| cstr_to_opt_string(unsafe { api.audiocpp_task_name(i) }))
        .collect()
}

/// Maps a model-spec task name (e.g. `"music"`) to its canonical C API task token (`"gen"`).
pub fn task_from_spec_name(spec_task: &str) -> Option<String> {
    let spec = to_cstring(spec_task).ok()?;
    cstr_to_opt_string(unsafe { lib().audiocpp_task_from_spec_name(spec.as_ptr()) })
}

type LogCallback = Box<dyn Fn(LogLevel, &str) + Send + Sync>;

static LOG_CALLBACK: RwLock<Option<LogCallback>> = RwLock::new(None);
// Kept separate from `LOG_CALLBACK` so `audiocpp_log_set` is never called while
// holding `LOG_CALLBACK.write()`, avoiding AB-BA deadlocks with C++'s log mutex.
static LOG_SET_LOCK: Mutex<()> = Mutex::new(());

/// Registers a process-global log callback for `audio.cpp`.
///
/// Replaces any previously installed callback. Call [`clear_log_callback`] to detach.
pub fn set_log_callback<F>(callback: F)
where
    F: Fn(LogLevel, &str) + Send + Sync + 'static,
{
    let _set_guard = LOG_SET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    *LOG_CALLBACK.write().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(callback));
    if let Some(api) = audiocpp_sys::loaded() {
        unsafe {
            api.audiocpp_log_set(Some(log_trampoline), ptr::null_mut());
        }
    }
}

/// Clears the process-global `audio.cpp` log callback.
pub fn clear_log_callback() {
    let _set_guard = LOG_SET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(api) = audiocpp_sys::loaded() {
        unsafe {
            api.audiocpp_log_set(None, ptr::null_mut());
        }
    }
    *LOG_CALLBACK.write().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(crate) fn sync_log_callback(api: &AudiocppLib) {
    let _set_guard = LOG_SET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let has_cb = LOG_CALLBACK
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    if has_cb {
        unsafe {
            api.audiocpp_log_set(Some(log_trampoline), ptr::null_mut());
        }
    }
}

unsafe extern "C" fn log_trampoline(
    level: audiocpp_log_level,
    text: *const c_char,
    _user_data: *mut c_void,
) {
    if text.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let msg = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        if let Ok(guard) = LOG_CALLBACK.read() {
            if let Some(cb) = guard.as_ref() {
                cb(LogLevel::from(level), &msg);
            }
        }
    }));
}
