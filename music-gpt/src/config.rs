use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use directories::BaseDirs;
use serde::{Deserialize, Serialize};

use crate::model_manager::ModelId;

/// Errors produced when resolving or persisting MusicGPT configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("could not resolve user home directory")]
    NoHomeDir,
    #[error("invalid config json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

/// Resolves the MusicGPT home directory (`$MUSICGPT_HOME` or `~/.musicgpt`).
pub fn home_dir() -> Result<PathBuf, ConfigError> {
    if let Ok(custom) = env::var("MUSICGPT_HOME") {
        if !custom.is_empty() {
            return Ok(PathBuf::from(custom));
        }
    }
    let base = BaseDirs::new().ok_or(ConfigError::NoHomeDir)?;
    Ok(base.home_dir().join(".musicgpt"))
}

/// Global user configuration stored in `~/.musicgpt/config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_ask_model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_extract_model: Option<ModelId>,
}

impl Config {
    /// Default config file path (`<MUSICGPT_HOME>/config.json`).
    pub fn default_path() -> Result<PathBuf, ConfigError> {
        Ok(home_dir()?.join("config.json"))
    }

    /// Loads config from the default path, returning defaults if the file does not exist yet.
    pub fn load() -> Result<Self, ConfigError> {
        Self::load_from(&Self::default_path()?)
    }

    /// Loads config from `path`, returning defaults if `path` does not exist.
    pub fn load_from(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Saves config to the default path.
    pub fn save(&self) -> Result<(), ConfigError> {
        self.save_to(&Self::default_path()?)
    }

    /// Saves config as formatted JSON to `path`, creating parent directories if needed.
    pub fn save_to(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut json = serde_json::to_string_pretty(self)?;
        json.push('\n');
        fs::write(path, json)?;
        Ok(())
    }

    /// Resolves the generation model: CLI `--model` > `config.default_model` > built-in default.
    pub fn effective_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override.or(self.default_model).unwrap_or_default()
    }

    /// Resolves the audio Q&A model: CLI `--model` > `config.default_ask_model` > built-in default.
    pub fn effective_ask_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override
            .or(self.default_ask_model)
            .unwrap_or(ModelId::DEFAULT_ASK)
    }

    /// Resolves the audio extraction model: CLI `--model` > `config.default_extract_model` > built-in default.
    pub fn effective_extract_model(&self, cli_override: Option<ModelId>) -> ModelId {
        cli_override
            .or(self.default_extract_model)
            .unwrap_or(ModelId::DEFAULT_EXTRACT)
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn missing_config_file_returns_defaults() {
        let tmp = TempDir::new().unwrap();
        let cfg = Config::load_from(&tmp.path().join("config.json")).unwrap();

        assert_eq!(cfg, Config::default());
        assert_eq!(cfg.effective_model(None), ModelId::StableAudio3Small);
        assert_eq!(cfg.effective_ask_model(None), ModelId::AudioFlamingoNext);
        assert_eq!(cfg.effective_extract_model(None), ModelId::SamAudioSmall);
    }

    #[test]
    fn save_and_load_roundtrips_default_models() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("nested").join("config.json");
        let cfg = Config {
            default_model: Some(ModelId::MagentaRt2Base),
            default_ask_model: Some(ModelId::MusicFlamingo2601),
            default_extract_model: Some(ModelId::SamAudioBase),
        };

        cfg.save_to(&path).unwrap();
        let loaded = Config::load_from(&path).unwrap();
        let raw = fs::read_to_string(&path).unwrap();

        assert_eq!(loaded, cfg);
        assert!(raw.contains("\"magenta-rt2-base\""));
        assert!(raw.contains("\"music-flamingo-2601\""));
        assert!(raw.contains("\"sam-audio-base\""));
    }

    #[test]
    fn cli_model_flag_overrides_saved_defaults() {
        let cfg = Config {
            default_model: Some(ModelId::MagentaRt2Small),
            default_ask_model: Some(ModelId::MusicFlamingo2601),
            default_extract_model: Some(ModelId::SamAudioBase),
        };

        assert_eq!(cfg.effective_model(None), ModelId::MagentaRt2Small);
        assert_eq!(
            cfg.effective_model(Some(ModelId::AceMusicV1Flash)),
            ModelId::AceMusicV1Flash
        );
        assert_eq!(cfg.effective_ask_model(None), ModelId::MusicFlamingo2601);
        assert_eq!(
            cfg.effective_ask_model(Some(ModelId::AudioFlamingoNext)),
            ModelId::AudioFlamingoNext
        );
        assert_eq!(cfg.effective_extract_model(None), ModelId::SamAudioBase);
        assert_eq!(
            cfg.effective_extract_model(Some(ModelId::SamAudioLarge)),
            ModelId::SamAudioLarge
        );
    }
}
