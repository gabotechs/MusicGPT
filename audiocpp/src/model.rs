use std::fmt;
use std::ptr::{self, NonNull};

use audiocpp_sys::audiocpp_model;

use crate::error::{check, cstr_to_string, to_cstring, Result};
use crate::lib;
use crate::options::{BackendConfig, OptionInfo, OptionScope, Options};
use crate::session::Session;

/// Loaded `audio.cpp` model handle.
pub struct Model {
    raw: NonNull<audiocpp_model>,
}

unsafe impl Send for Model {}

impl Model {
    pub(crate) fn from_raw(raw: NonNull<audiocpp_model>) -> Self {
        Self { raw }
    }

    /// Model family name (e.g. `"stable_audio"`, `"silero_vad"`).
    pub fn family(&self) -> String {
        cstr_to_string(unsafe { lib().audiocpp_model_family(self.raw.as_ptr()) })
    }

    /// Human-readable model description.
    pub fn description(&self) -> String {
        cstr_to_string(unsafe { lib().audiocpp_model_description(self.raw.as_ptr()) })
    }

    /// Whether this model supports the given `(task, mode)` pair.
    pub fn supports(&self, task: &str, mode: &str) -> bool {
        let Ok(task_c) = to_cstring(task) else {
            return false;
        };
        let Ok(mode_c) = to_cstring(mode) else {
            return false;
        };
        unsafe {
            lib().audiocpp_model_supports(self.raw.as_ptr(), task_c.as_ptr(), mode_c.as_ptr()) != 0
        }
    }

    /// Whether this model emits timestamps.
    pub fn supports_timestamps(&self) -> bool {
        unsafe { lib().audiocpp_model_supports_timestamps(self.raw.as_ptr()) != 0 }
    }

    /// Whether this model supports speaker reference audio.
    pub fn supports_speaker_reference(&self) -> bool {
        unsafe { lib().audiocpp_model_supports_speaker_reference(self.raw.as_ptr()) != 0 }
    }

    /// Whether this model supports style conditioning.
    pub fn supports_style_condition(&self) -> bool {
        unsafe { lib().audiocpp_model_supports_style_condition(self.raw.as_ptr()) != 0 }
    }

    /// Declared language codes supported by this model.
    pub fn languages(&self) -> Result<Vec<String>> {
        let api = lib();
        let count = unsafe { api.audiocpp_model_language_count(self.raw.as_ptr()) };
        (0..count)
            .map(|i| {
                let mut ptr = ptr::null();
                check(unsafe { api.audiocpp_model_language(self.raw.as_ptr(), i, &mut ptr) })?;
                Ok(cstr_to_string(ptr))
            })
            .collect()
    }

    /// Declared options for `scope`.
    pub fn options(&self, scope: OptionScope) -> Result<Vec<OptionInfo>> {
        let api = lib();
        let raw_scope = scope.into();
        let count = unsafe { api.audiocpp_model_option_count(self.raw.as_ptr(), raw_scope) };
        (0..count)
            .map(|i| {
                let (
                    mut name,
                    mut value_name,
                    mut description,
                    mut default_value,
                    mut min_value,
                    mut max_value,
                ) = (
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                );
                let mut required = 0i32;
                check(unsafe {
                    api.audiocpp_model_option(
                        self.raw.as_ptr(),
                        raw_scope,
                        i,
                        &mut name,
                        &mut value_name,
                        &mut description,
                        &mut default_value,
                        &mut min_value,
                        &mut max_value,
                        &mut required,
                    )
                })?;
                Ok(OptionInfo {
                    name: cstr_to_string(name),
                    value_name: cstr_to_string(value_name),
                    description: cstr_to_string(description),
                    default_value: cstr_to_string(default_value),
                    min_value: cstr_to_string(min_value),
                    max_value: cstr_to_string(max_value),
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

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { lib().audiocpp_model_free(self.raw.as_ptr()) };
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
        let task_c = to_cstring(self.task)?;
        let mode_c = to_cstring(self.mode)?;
        let ffi_cfg = self
            .backend
            .as_ref()
            .map(BackendConfig::to_ffi)
            .transpose()?;
        let cfg_ptr = ffi_cfg.as_ref().map_or(ptr::null(), |c| &c.raw);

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

        let mut raw = ptr::null_mut();
        match self.backend_impl.as_deref() {
            Some(impl_name) => {
                let impl_c = to_cstring(impl_name)?;
                check(unsafe {
                    lib().audiocpp_session_create_with_impl(
                        self.model.raw.as_ptr(),
                        task_c.as_ptr(),
                        mode_c.as_ptr(),
                        cfg_ptr,
                        impl_c.as_ptr(),
                        opts_ptr,
                        &mut raw,
                    )
                })?;
            }
            None => {
                check(unsafe {
                    lib().audiocpp_session_create(
                        self.model.raw.as_ptr(),
                        task_c.as_ptr(),
                        mode_c.as_ptr(),
                        cfg_ptr,
                        opts_ptr,
                        &mut raw,
                    )
                })?;
            }
        }
        let raw = NonNull::new(raw).expect("session creation returned null on Ok");
        Ok(Session::from_raw(raw))
    }
}
