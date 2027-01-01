use std::fmt;
use std::ptr;

use audiocpp_sys::ffi;
use cxx::UniquePtr;

use crate::error::{check, opt_str, Result, Status};
use crate::options::{BackendConfig, OptionInfo, OptionScope, Options};
use crate::session::Session;

/// Loaded `audio.cpp` model handle.
pub struct Model {
    inner: UniquePtr<ffi::Model>,
}

impl Model {
    pub(crate) fn from_raw(inner: UniquePtr<ffi::Model>) -> Self {
        Self { inner }
    }

    /// Model family name (e.g. `"stable_audio"`, `"silero_vad"`).
    pub fn family(&self) -> String {
        ffi::audiocpp_model_family(self.inner.as_ref().unwrap())
    }

    /// Human-readable model description.
    pub fn description(&self) -> String {
        ffi::audiocpp_model_description(self.inner.as_ref().unwrap())
    }

    /// Whether this model supports the given `(task, mode)` pair.
    pub fn supports(&self, task: &str, mode: &str) -> bool {
        ffi::audiocpp_model_supports(self.inner.as_ref().unwrap(), task, mode) != 0
    }

    /// Whether this model emits timestamps.
    pub fn supports_timestamps(&self) -> bool {
        ffi::audiocpp_model_supports_timestamps(self.inner.as_ref().unwrap()) != 0
    }

    /// Whether this model supports speaker reference audio.
    pub fn supports_speaker_reference(&self) -> bool {
        ffi::audiocpp_model_supports_speaker_reference(self.inner.as_ref().unwrap()) != 0
    }

    /// Whether this model supports style conditioning.
    pub fn supports_style_condition(&self) -> bool {
        ffi::audiocpp_model_supports_style_condition(self.inner.as_ref().unwrap()) != 0
    }

    /// Declared language codes supported by this model.
    pub fn languages(&self) -> Result<Vec<String>> {
        let m = self.inner.as_ref().unwrap();
        (0..ffi::audiocpp_model_language_count(m))
            .map(|i| {
                let mut lang = String::new();
                check(ffi::audiocpp_model_language(m, i, &mut lang))?;
                Ok(lang)
            })
            .collect()
    }

    /// Declared options for `scope`.
    pub fn options(&self, scope: OptionScope) -> Result<Vec<OptionInfo>> {
        let m = self.inner.as_ref().unwrap();
        (0..ffi::audiocpp_model_option_count(m, scope))
            .map(|i| {
                let (
                    mut name,
                    mut value_name,
                    mut description,
                    mut default_value,
                    mut min_value,
                    mut max_value,
                ) = Default::default();
                let mut required = 0i32;
                check(ffi::audiocpp_model_option(
                    m,
                    scope,
                    i,
                    &mut name,
                    &mut value_name,
                    &mut description,
                    &mut default_value,
                    &mut min_value,
                    &mut max_value,
                    &mut required,
                ))?;
                Ok(OptionInfo {
                    name,
                    value_name,
                    description,
                    default_value,
                    min_value,
                    max_value,
                    required: required != 0,
                })
            })
            .collect()
    }

    /// Starts building a [`Session`] for the given `task` (e.g. `"gen"`, `"vad"`, `"asr"`)
    /// and `mode` (`"offline"` or `"streaming"`).
    pub fn session<'a>(&'a self, task: &'a str, mode: &'a str) -> SessionBuilder<'a> {
        SessionBuilder {
            model: self,
            task,
            mode,
            backend: None,
            backend_impl: None,
            options: None,
            extra_options: Vec::new(),
        }
    }
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("family", &self.family())
            .finish()
    }
}

/// Builder for creating a [`Session`] from a loaded [`Model`].
#[derive(Debug)]
pub struct SessionBuilder<'a> {
    model: &'a Model,
    task: &'a str,
    mode: &'a str,
    backend: Option<BackendConfig>,
    backend_impl: Option<String>,
    options: Option<Options>,
    extra_options: Vec<(String, String)>,
}

impl SessionBuilder<'_> {
    /// Selects the compute backend (e.g. `"best"`, `"cpu"`, `"metal"`, `"cuda"`, `"vulkan"`).
    pub fn backend(mut self, backend: impl Into<String>) -> Self {
        self.backend
            .get_or_insert_with(BackendConfig::default)
            .backend = Some(backend.into());
        self
    }

    /// Sets the target backend device index.
    pub fn device(mut self, device: i32) -> Self {
        self.backend
            .get_or_insert_with(BackendConfig::default)
            .device = device;
        self
    }

    /// Sets the CPU thread count (must be positive).
    pub fn threads(mut self, threads: i32) -> Self {
        self.backend
            .get_or_insert_with(BackendConfig::default)
            .threads = threads;
        self
    }

    /// Replaces the full [`BackendConfig`].
    pub fn backend_config(mut self, config: BackendConfig) -> Self {
        self.backend = Some(config);
        self
    }

    /// Selects an explicit backend implementation name (`audiocpp_session_create_with_impl`).
    pub fn backend_impl(mut self, impl_name: impl Into<String>) -> Self {
        self.backend_impl = Some(impl_name.into());
        self
    }

    /// Sets a session option key/value pair.
    pub fn option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_options.push((key.into(), value.into()));
        self
    }

    /// Supplies a pre-populated [`Options`] map for this session.
    pub fn options(mut self, options: Options) -> Self {
        self.options = Some(options);
        self
    }

    /// Creates the configured [`Session`].
    pub fn build(self) -> Result<Session> {
        let ffi_cfg = self.backend.as_ref().map(BackendConfig::to_ffi);
        let cfg_ptr = ffi_cfg
            .as_ref()
            .map_or(ptr::null(), |c| c as *const ffi::BackendConfig);

        let built_opts = if self.options.is_some() || !self.extra_options.is_empty() {
            let mut opts = self.options.unwrap_or_default();
            for (k, v) in &self.extra_options {
                opts.set(k, v)?;
            }
            Some(opts)
        } else {
            None
        };
        let opts_ptr = built_opts.as_ref().map_or(ptr::null(), Options::as_raw_ptr);

        let mut status = Status::ErrRuntime;
        let inner = match self.backend_impl.as_deref() {
            Some(impl_name) => {
                let impl_str = opt_str(Some(impl_name));
                unsafe {
                    ffi::audiocpp_session_create_with_impl(
                        self.model.inner.as_ref().unwrap(),
                        self.task,
                        self.mode,
                        cfg_ptr,
                        &impl_str,
                        opts_ptr,
                        &mut status,
                    )
                }
            }
            None => unsafe {
                ffi::audiocpp_session_create(
                    self.model.inner.as_ref().unwrap(),
                    self.task,
                    self.mode,
                    cfg_ptr,
                    opts_ptr,
                    &mut status,
                )
            },
        };
        check(status)?;
        assert!(!inner.is_null(), "session creation returned null on Ok");
        Ok(Session::from_raw(inner))
    }
}
