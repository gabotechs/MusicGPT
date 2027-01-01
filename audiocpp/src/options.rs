use std::fmt;

use audiocpp_sys::ffi::{self, AudiocppOptionScope};
use cxx::UniquePtr;

use crate::error::{check, opt_str, Result};

/// Scope in which a model option applies.
pub type OptionScope = AudiocppOptionScope;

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
    inner: UniquePtr<ffi::Options>,
}

impl Options {
    /// Creates an empty option map.
    pub fn new() -> Self {
        let inner = ffi::audiocpp_options_create();
        assert!(!inner.is_null(), "audiocpp_options_create returned null");
        Self { inner }
    }

    /// Sets a string key/value entry.
    pub fn set(&mut self, key: &str, value: &str) -> Result<&mut Self> {
        check(ffi::audiocpp_options_set(self.inner.pin_mut(), key, value))?;
        Ok(self)
    }

    pub(crate) fn as_raw_ptr(&self) -> *const ffi::Options {
        self.inner.as_ref().unwrap() as *const ffi::Options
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

impl ModelConfig {
    /// Creates a `ModelConfig` with `family_hint` populated.
    pub fn with_family(family: impl Into<String>) -> Self {
        Self {
            family_hint: Some(family.into()),
            ..Self::default()
        }
    }

    pub(crate) fn to_ffi(&self) -> ffi::ModelConfig {
        ffi::ModelConfig {
            family_hint: opt_str(self.family_hint.as_deref()),
            config_id: opt_str(self.config_id.as_deref()),
            weight_id: opt_str(self.weight_id.as_deref()),
            model_spec_override: opt_str(self.model_spec_override.as_deref()),
        }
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

    pub(crate) fn to_ffi(&self) -> ffi::BackendConfig {
        ffi::BackendConfig {
            backend: opt_str(self.backend.as_deref()),
            device: self.device,
            threads: self.threads,
        }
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
