use std::fmt;
use std::path::Path;
use std::ptr::{self, NonNull};

use audiocpp_sys::{self, audiocpp_registry, lib};

use crate::error::{check, cstr_to_string, opt_cstring, to_cstring, Error, Result};
use crate::model::Model;
use crate::options::{ModelConfig, Options};

/// Registry of compiled-in `audio.cpp` model families.
pub struct Registry {
    raw: NonNull<audiocpp_registry>,
}

unsafe impl Send for Registry {}

impl Registry {
    /// Creates a registry with default built-in configuration.
    pub fn new() -> Result<Self> {
        Self::create_inner(None)
    }

    /// Creates a registry loading additional configuration from `config_path`.
    pub fn from_config(config_path: impl AsRef<Path>) -> Result<Self> {
        let path_str = config_path
            .as_ref()
            .to_str()
            .ok_or_else(|| Error::invalid_argument("config_path is not valid UTF-8"))?;
        Self::create_inner(Some(path_str))
    }

    fn create_inner(config_path: Option<&str>) -> Result<Self> {
        let api = audiocpp_sys::try_lib().ok_or_else(|| {
            Error::load_failed("audio.cpp runtime is not initialized; call audiocpp::init_from")
        })?;
        let cfg_c = opt_cstring(config_path)?;
        let cfg_ptr = cfg_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let mut raw = ptr::null_mut();
        check(unsafe { api.audiocpp_registry_create(cfg_ptr, &mut raw) })?;
        let raw = NonNull::new(raw).expect("audiocpp_registry_create returned null on Ok");
        Ok(Self { raw })
    }

    /// Number of registered model families.
    pub fn family_count(&self) -> usize {
        unsafe { lib().audiocpp_registry_family_count(self.raw.as_ptr()) }
    }

    /// Names of all registered model families.
    pub fn families(&self) -> Result<Vec<String>> {
        let api = lib();
        (0..self.family_count())
            .map(|i| {
                let mut ptr = ptr::null();
                check(unsafe { api.audiocpp_registry_family(self.raw.as_ptr(), i, &mut ptr) })?;
                Ok(cstr_to_string(ptr))
            })
            .collect()
    }

    /// Loads a model from a checkpoint file or directory.
    pub fn load_model(
        &mut self,
        model_path: impl AsRef<Path>,
        config: Option<&ModelConfig>,
        options: Option<&Options>,
    ) -> Result<Model> {
        let path_str = model_path
            .as_ref()
            .to_str()
            .ok_or_else(|| Error::invalid_argument("model_path is not valid UTF-8"))?;
        let path_c = to_cstring(path_str)?;
        let ffi_cfg = config.map(ModelConfig::to_ffi).transpose()?;
        let cfg_ptr = ffi_cfg.as_ref().map_or(ptr::null(), |c| &c.raw);
        let opts_ptr = options.map_or(ptr::null(), Options::as_raw_ptr);

        let mut raw = ptr::null_mut();
        check(unsafe {
            lib().audiocpp_model_load(
                self.raw.as_ptr(),
                path_c.as_ptr(),
                cfg_ptr,
                opts_ptr,
                &mut raw,
            )
        })?;
        let raw = NonNull::new(raw).expect("audiocpp_model_load returned null on Ok");
        Ok(Model::from_raw(raw))
    }
}

impl Drop for Registry {
    fn drop(&mut self) {
        unsafe { lib().audiocpp_registry_free(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field("family_count", &self.family_count())
            .finish()
    }
}
