use std::fmt;
use std::path::Path;
use std::ptr;

use audiocpp_sys::ffi;
use cxx::UniquePtr;

use crate::error::{check, opt_str, Error, Result, Status};
use crate::model::Model;
use crate::options::{ModelConfig, Options};

/// Registry of compiled-in `audio.cpp` model families.
pub struct Registry {
    inner: UniquePtr<ffi::Registry>,
}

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
        let mut status = Status::ErrRuntime;
        let inner = ffi::audiocpp_registry_create(&opt_str(config_path), &mut status);
        check(status)?;
        assert!(
            !inner.is_null(),
            "audiocpp_registry_create returned null on Ok"
        );
        Ok(Self { inner })
    }

    /// Number of registered model families.
    pub fn family_count(&self) -> usize {
        ffi::audiocpp_registry_family_count(self.inner.as_ref().unwrap())
    }

    /// Names of all registered model families.
    pub fn families(&self) -> Result<Vec<String>> {
        let reg = self.inner.as_ref().unwrap();
        (0..self.family_count())
            .map(|i| {
                let mut name = String::new();
                check(ffi::audiocpp_registry_family(reg, i, &mut name))?;
                Ok(name)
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
        let ffi_cfg = config.map(ModelConfig::to_ffi);
        let cfg_ptr = ffi_cfg
            .as_ref()
            .map_or(ptr::null(), |c| c as *const ffi::ModelConfig);
        let opts_ptr = options.map_or(ptr::null(), Options::as_raw_ptr);

        let mut status = Status::ErrRuntime;
        let inner = unsafe {
            ffi::audiocpp_model_load(
                self.inner.pin_mut(),
                path_str,
                cfg_ptr,
                opts_ptr,
                &mut status,
            )
        };
        check(status)?;
        assert!(!inner.is_null(), "audiocpp_model_load returned null on Ok");
        Ok(Model::from_raw(inner))
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field("family_count", &self.family_count())
            .finish()
    }
}
