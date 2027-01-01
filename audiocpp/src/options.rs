use std::ffi::CString;
use std::fmt;
use std::ptr::{self, NonNull};

use audiocpp_sys::{
    audiocpp_backend_config, audiocpp_model_config, audiocpp_option_scope, audiocpp_options, lib,
};

use crate::error::{check, opt_cstring, to_cstring, Result};

/// Scope in which a model option applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptionScope {
    Request,
    Session,
    Load,
}

impl From<OptionScope> for audiocpp_option_scope {
    fn from(scope: OptionScope) -> Self {
        match scope {
            OptionScope::Request => Self::AUDIOCPP_OPTION_SCOPE_REQUEST,
            OptionScope::Session => Self::AUDIOCPP_OPTION_SCOPE_SESSION,
            OptionScope::Load => Self::AUDIOCPP_OPTION_SCOPE_LOAD,
        }
    }
}

/// Metadata describing a single option declared by a loaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptionInfo {
    pub name: String,
    pub value_name: String,
    pub description: String,
    pub default_value: String,
    pub min_value: String,
    pub max_value: String,
    pub required: bool,
}

/// Key/value option map passed to model loading or session creation.
pub struct Options {
    raw: NonNull<audiocpp_options>,
}

// Per `audiocpp.h`, handles are not thread-safe individually (`!Sync`), while
// separate handles may be moved across threads (`Send`).
unsafe impl Send for Options {}

impl Options {
    /// Creates an empty option map.
    pub fn new() -> Self {
        let raw = NonNull::new(unsafe { lib().audiocpp_options_create() })
            .expect("audiocpp_options_create returned null");
        Self { raw }
    }

    /// Sets a string key/value entry.
    pub fn set(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        let key_c = to_cstring(key)?;
        let val_c = to_cstring(value)?;
        check(unsafe {
            lib().audiocpp_options_set(self.raw.as_ptr(), key_c.as_ptr(), val_c.as_ptr())
        })?;
        Ok(self)
    }

    pub(crate) fn as_raw_ptr(&self) -> *const audiocpp_options {
        self.raw.as_ptr()
    }
}

impl Drop for Options {
    fn drop(&mut self) {
        unsafe { lib().audiocpp_options_free(self.raw.as_ptr()) };
    }
}

impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Options").finish_non_exhaustive()
    }
}

/// Optional configuration for loading a model via [`crate::Registry::load_model`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelConfig {
    pub family_hint: Option<String>,
    pub config_id: Option<String>,
    pub weight_id: Option<String>,
    pub model_spec_override: Option<String>,
}

pub(crate) struct OwnedModelConfig {
    _family_hint: Option<CString>,
    _config_id: Option<CString>,
    _weight_id: Option<CString>,
    _model_spec_override: Option<CString>,
    pub(crate) raw: audiocpp_model_config,
}

impl ModelConfig {
    /// Creates a `ModelConfig` with `family_hint` populated.
    pub fn with_family(family: impl Into<String>) -> Self {
        Self {
            family_hint: Some(family.into()),
            ..Self::default()
        }
    }

    pub(crate) fn to_ffi(&self) -> Result<OwnedModelConfig> {
        let family_hint = opt_cstring(self.family_hint.as_deref())?;
        let config_id = opt_cstring(self.config_id.as_deref())?;
        let weight_id = opt_cstring(self.weight_id.as_deref())?;
        let model_spec_override = opt_cstring(self.model_spec_override.as_deref())?;
        let raw = audiocpp_model_config {
            family_hint: family_hint.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            config_id: config_id.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            weight_id: weight_id.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            model_spec_override: model_spec_override
                .as_ref()
                .map_or(ptr::null(), |s| s.as_ptr()),
        };
        Ok(OwnedModelConfig {
            _family_hint: family_hint,
            _config_id: config_id,
            _weight_id: weight_id,
            _model_spec_override: model_spec_override,
            raw,
        })
    }
}

/// Compute backend selection passed to session creation.
///
/// Matches `audiocpp.h`: `Default` uses CPU (`backend: None`), device `0`, and `1` thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendConfig {
    pub backend: Option<String>,
    pub device: i32,
    pub threads: i32,
}

pub(crate) struct OwnedBackendConfig {
    _backend: Option<CString>,
    pub(crate) raw: audiocpp_backend_config,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            backend: None,
            device: 0,
            threads: 1,
        }
    }
}

impl BackendConfig {
    /// Creates a `BackendConfig` selecting `backend` (e.g. `"best"`, `"cpu"`, `"metal"`, `"cuda"`, `"vulkan"`),
    /// with device `0` and `1` thread.
    pub fn new(backend: impl Into<String>) -> Self {
        Self {
            backend: Some(backend.into()),
            ..Self::default()
        }
    }

    /// Sets the target device index.
    pub fn with_device(mut self, device: i32) -> Self {
        self.device = device;
        self
    }

    /// Sets the CPU thread count (must be positive).
    pub fn with_threads(mut self, threads: i32) -> Self {
        self.threads = threads;
        self
    }

    pub(crate) fn to_ffi(&self) -> Result<OwnedBackendConfig> {
        let backend = opt_cstring(self.backend.as_deref())?;
        let raw = audiocpp_backend_config {
            backend: backend.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            device: self.device,
            threads: self.threads,
        };
        Ok(OwnedBackendConfig {
            _backend: backend,
            raw,
        })
    }
}

/// Resolved backend and device metadata reported by a live [`crate::Session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendInfo {
    pub backend: String,
    pub device: i32,
    pub device_name: String,
    pub device_description: String,
}
