use std::ffi::{c_char, CStr, CString};

use audiocpp_sys::{self, audiocpp_status};

/// Status code returned by `audio.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    Ok,
    ErrInvalidArgument,
    ErrUnsupportedFamily,
    ErrLoadFailed,
    ErrRuntime,
    ErrOutOfMemory,
    ErrOutOfRange,
    ErrNotAvailable,
}

impl From<audiocpp_status> for Status {
    fn from(raw: audiocpp_status) -> Self {
        match raw {
            audiocpp_status::AUDIOCPP_OK => Self::Ok,
            audiocpp_status::AUDIOCPP_ERR_INVALID_ARGUMENT => Self::ErrInvalidArgument,
            audiocpp_status::AUDIOCPP_ERR_UNSUPPORTED_FAMILY => Self::ErrUnsupportedFamily,
            audiocpp_status::AUDIOCPP_ERR_LOAD_FAILED => Self::ErrLoadFailed,
            audiocpp_status::AUDIOCPP_ERR_RUNTIME => Self::ErrRuntime,
            audiocpp_status::AUDIOCPP_ERR_OUT_OF_MEMORY => Self::ErrOutOfMemory,
            audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE => Self::ErrOutOfRange,
            audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE => Self::ErrNotAvailable,
        }
    }
}

impl From<Status> for audiocpp_status {
    fn from(status: Status) -> Self {
        match status {
            Status::Ok => Self::AUDIOCPP_OK,
            Status::ErrInvalidArgument => Self::AUDIOCPP_ERR_INVALID_ARGUMENT,
            Status::ErrUnsupportedFamily => Self::AUDIOCPP_ERR_UNSUPPORTED_FAMILY,
            Status::ErrLoadFailed => Self::AUDIOCPP_ERR_LOAD_FAILED,
            Status::ErrRuntime => Self::AUDIOCPP_ERR_RUNTIME,
            Status::ErrOutOfMemory => Self::AUDIOCPP_ERR_OUT_OF_MEMORY,
            Status::ErrOutOfRange => Self::AUDIOCPP_ERR_OUT_OF_RANGE,
            Status::ErrNotAvailable => Self::AUDIOCPP_ERR_NOT_AVAILABLE,
        }
    }
}

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Error returned by an `audio.cpp` operation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}: {message}", status_display(*.status))]
pub struct Error {
    pub status: Status,
    pub message: String,
}

impl Error {
    pub(crate) fn from_status(status: Status) -> Self {
        let message = audiocpp_sys::loaded()
            .map(|api| cstr_to_string(unsafe { api.audiocpp_last_error() }))
            .unwrap_or_default();
        Self { status, message }
    }

    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self {
            status: Status::ErrInvalidArgument,
            message: message.into(),
        }
    }

    pub(crate) fn load_failed(message: impl Into<String>) -> Self {
        Self {
            status: Status::ErrLoadFailed,
            message: message.into(),
        }
    }
}

fn status_display(status: Status) -> String {
    if let Some(api) = audiocpp_sys::loaded() {
        let s = cstr_to_string(unsafe { api.audiocpp_status_string(status.into()) });
        if !s.is_empty() {
            return s;
        }
    }
    format!("{status:?}")
}

pub(crate) fn check(raw: audiocpp_status) -> Result<()> {
    let status = Status::from(raw);
    if status == Status::Ok {
        Ok(())
    } else {
        Err(Error::from_status(status))
    }
}

pub(crate) fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::invalid_argument("string contains interior NUL byte"))
}

pub(crate) fn opt_cstring(s: Option<&str>) -> Result<Option<CString>> {
    s.map(to_cstring).transpose()
}

pub(crate) fn opt_cstr_ptr(s: &Option<CString>) -> *const c_char {
    s.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())
}

pub(crate) fn slice_ptr<T>(s: &[T]) -> *const T {
    if s.is_empty() {
        std::ptr::null()
    } else {
        s.as_ptr()
    }
}

pub(crate) fn slice_mut_ptr<T>(s: &mut [T]) -> *mut T {
    if s.is_empty() {
        std::ptr::null_mut()
    } else {
        s.as_mut_ptr()
    }
}

pub(crate) fn cstr_to_string(ptr: *const c_char) -> String {
    cstr_to_opt_string(ptr).unwrap_or_default()
}

pub(crate) fn cstr_to_opt_string(ptr: *const c_char) -> Option<String> {
    (!ptr.is_null()).then(|| {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    })
}

pub(crate) fn validate_pcm_frames(samples: &[f32], channels: i32) -> Result<usize> {
    if channels <= 0 {
        return Err(Error::invalid_argument("channels must be > 0"));
    }
    let ch = channels as usize;
    if !samples.len().is_multiple_of(ch) {
        return Err(Error::invalid_argument(format!(
            "sample count {} is not divisible by channels {channels}",
            samples.len()
        )));
    }
    Ok(samples.len() / ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_pcm_frames_checks_channels_and_divisibility() {
        assert_eq!(validate_pcm_frames(&[0.0, 0.5, -0.5, 1.0], 2).unwrap(), 2);
        assert_eq!(
            validate_pcm_frames(&[0.0, 0.5, -0.5], 2)
                .unwrap_err()
                .status,
            Status::ErrInvalidArgument
        );
        assert_eq!(
            validate_pcm_frames(&[0.0, 0.5], 0).unwrap_err().status,
            Status::ErrInvalidArgument
        );
    }

    #[test]
    fn error_display_does_not_require_loaded_library() {
        let err = Error::load_failed("missing library");
        assert!(err.to_string().contains("missing library"));
    }
}
