use audiocpp_sys::ffi::{self, AudiocppStatus, NullableString};

/// Status code returned by `audio.cpp`.
pub type Status = AudiocppStatus;

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Error returned by an `audio.cpp` operation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}: {message}", ffi::audiocpp_status_string(*.status))]
pub struct Error {
    pub status: Status,
    pub message: String,
}

impl Error {
    pub(crate) fn from_status(status: Status) -> Self {
        Self {
            status,
            message: ffi::audiocpp_last_error(),
        }
    }

    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self {
            status: Status::ErrInvalidArgument,
            message: message.into(),
        }
    }
}

pub(crate) fn check(status: Status) -> Result<()> {
    if status == Status::Ok {
        Ok(())
    } else {
        Err(Error::from_status(status))
    }
}

pub(crate) fn opt_str(s: Option<&str>) -> NullableString {
    match s {
        Some(v) => NullableString {
            present: true,
            value: v.to_string(),
        },
        None => NullableString {
            present: false,
            value: String::new(),
        },
    }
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
}
