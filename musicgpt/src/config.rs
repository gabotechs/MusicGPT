use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use directories::BaseDirs;
use serde::{Deserialize, Serialize};

use crate::model_manager::ModelId;

/// Errors produced when resolving or persisting MusicGPT configuration.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ConfigError {
    #[error("could not resolve user home directory")]
    NoHomeDir,
    #[error("invalid config json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

/// Resolves the MusicGPT home directory (`--home` > `$MUSICGPT_HOME` > `~/.musicgpt`).
pub(crate) fn home_dir(override_dir: Option<&Path>) -> Result<PathBuf, ConfigError> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    if let Ok(custom) = env::var("MUSICGPT_HOME") {
        if !custom.is_empty() {
            return Ok(PathBuf::from(custom));
        }
    }
    let base = BaseDirs::new().ok_or(ConfigError::NoHomeDir)?;
    Ok(base.home_dir().join(".musicgpt"))
}

/// Global user configuration stored in `<home>/config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Config {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_ask_model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_extract_model: Option<ModelId>,
}

impl Config {
    /// Config file path inside `home` (`<home>/config.json`).
    pub(crate) fn path_in(home: &Path) -> PathBuf {
        home.join("config.json")
    }

    /// Loads config from `home`, returning defaults if the file does not exist yet.
    pub(crate) fn load_in(home: &Path) -> Result<Self, ConfigError> {
        Self::load_from(&Self::path_in(home))
    }

    /// Saves config to `home`.
    pub(crate) fn save_in(&self, home: &Path) -> Result<(), ConfigError> {
        self.save_to(&Self::path_in(home))
    }

    /// Resolves the generation model: CLI `--model` > `config.default_model` > built-in default.
    pub(crate) fn effective_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override.or(self.default_model).unwrap_or_default()
    }

    /// Resolves the audio Q&A model: CLI `--model` > `config.default_ask_model` > built-in default.
    pub(crate) fn effective_ask_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override
            .or(self.default_ask_model)
            .unwrap_or(ModelId::DEFAULT_ASK)
    }

    /// Resolves the audio extraction model: CLI `--model` > `config.default_extract_model` > built-in default.
    pub(crate) fn effective_extract_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override
            .or(self.default_extract_model)
            .unwrap_or(ModelId::DEFAULT_EXTRACT)
    }

    fn load_from(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    fn save_to(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut json = serde_json::to_string_pretty(self)?;
        json.push('\n');
        fs::write(path, json)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn missing_config_file_returns_defaults() {
        let tmp = TempDir::new().unwrap();
        let cfg = Config::load_in(tmp.path()).unwrap();

        assert_eq!(cfg, Config::default());
        assert_eq!(cfg.effective_model(None), ModelId::StableAudio3Small);
        assert_eq!(cfg.effective_ask_model(None), ModelId::AudioFlamingoNext);
        assert_eq!(cfg.effective_extract_model(None), ModelId::SamAudioSmall);
    }

    #[test]
    fn save_and_load_roundtrips_default_models() {
        let tmp = TempDir::new().unwrap();
        let home = tmp.path().join("nested");
        let cfg = Config {
            default_model: Some(ModelId::MagentaRt2Base),
            default_ask_model: Some(ModelId::MusicFlamingo2601),
            default_extract_model: Some(ModelId::SamAudioBase),
        };

        cfg.save_in(&home).unwrap();
        let loaded = Config::load_in(&home).unwrap();
        let raw = fs::read_to_string(Config::path_in(&home)).unwrap();

        assert_eq!(loaded, cfg);
        assert!(raw.contains("\"magenta-rt2-base\""));
        assert!(raw.contains("\"music-flamingo-2601\""));
        assert!(raw.contains("\"sam-audio-base\""));
    }
}
