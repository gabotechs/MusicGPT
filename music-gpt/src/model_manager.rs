use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use clap::ValueEnum;
use hf_hub::progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler};
use hf_hub::HFClientSync;
use serde::{Deserialize, Serialize};

use crate::config;

/// High-level workflow category for a built-in model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Generate,
    Ask,
    Extract,
}

/// Supported built-in models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, ValueEnum, Serialize, Deserialize)]
pub enum ModelId {
    #[default]
    #[value(name = "stable-audio-3-small")]
    #[serde(rename = "stable-audio-3-small")]
    StableAudio3Small,
    #[value(name = "stable-audio-3-medium")]
    #[serde(rename = "stable-audio-3-medium")]
    StableAudio3Medium,
    #[value(name = "magenta-rt2-small")]
    #[serde(rename = "magenta-rt2-small")]
    MagentaRt2Small,
    #[value(name = "magenta-rt2-base")]
    #[serde(rename = "magenta-rt2-base")]
    MagentaRt2Base,
    #[value(name = "ace-music-v1-flash")]
    #[serde(rename = "ace-music-v1-flash")]
    AceMusicV1Flash,
    #[value(name = "ace-step-1.5-turbo")]
    #[serde(rename = "ace-step-1.5-turbo")]
    AceStep15Turbo,
    #[value(name = "audio-flamingo-next")]
    #[serde(rename = "audio-flamingo-next")]
    AudioFlamingoNext,
    #[value(name = "music-flamingo-2601")]
    #[serde(rename = "music-flamingo-2601")]
    MusicFlamingo2601,
    #[value(name = "sam-audio-small")]
    #[serde(rename = "sam-audio-small")]
    SamAudioSmall,
    #[value(name = "sam-audio-base")]
    #[serde(rename = "sam-audio-base")]
    SamAudioBase,
    #[value(name = "sam-audio-large")]
    #[serde(rename = "sam-audio-large")]
    SamAudioLarge,
}

impl ModelId {
    /// Default model for `musicgpt ask`.
    pub const DEFAULT_ASK: ModelId = ModelId::AudioFlamingoNext;

    /// Default model for `musicgpt extract`.
    pub const DEFAULT_EXTRACT: ModelId = ModelId::SamAudioSmall;

    /// All built-in models in display order.
    pub const ALL: &'static [ModelId] = &[
        ModelId::StableAudio3Small,
        ModelId::StableAudio3Medium,
        ModelId::MagentaRt2Small,
        ModelId::MagentaRt2Base,
        ModelId::AceMusicV1Flash,
        ModelId::AceStep15Turbo,
        ModelId::AudioFlamingoNext,
        ModelId::MusicFlamingo2601,
        ModelId::SamAudioSmall,
        ModelId::SamAudioBase,
        ModelId::SamAudioLarge,
    ];

    /// Static metadata for this model.
    pub const fn spec(self) -> &'static ModelSpec {
        match self {
            ModelId::StableAudio3Small => &STABLE_AUDIO_3_SMALL,
            ModelId::StableAudio3Medium => &STABLE_AUDIO_3_MEDIUM,
            ModelId::MagentaRt2Small => &MAGENTA_RT2_SMALL,
            ModelId::MagentaRt2Base => &MAGENTA_RT2_BASE,
            ModelId::AceMusicV1Flash => &ACE_MUSIC_V1_FLASH,
            ModelId::AceStep15Turbo => &ACE_STEP_15_TURBO,
            ModelId::AudioFlamingoNext => &AUDIO_FLAMINGO_NEXT,
            ModelId::MusicFlamingo2601 => &MUSIC_FLAMINGO_2601,
            ModelId::SamAudioSmall => &SAM_AUDIO_SMALL,
            ModelId::SamAudioBase => &SAM_AUDIO_BASE,
            ModelId::SamAudioLarge => &SAM_AUDIO_LARGE,
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.spec().slug)
    }
}

impl FromStr for ModelId {
    type Err = ModelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|id| id.spec().slug == s)
            .ok_or_else(|| ModelError::UnknownModel(s.to_string()))
    }
}

/// Static descriptor for a downloadable model checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: ModelId,
    pub kind: ModelKind,
    pub slug: &'static str,
    pub display_name: &'static str,
    pub description: &'static str,
    pub capabilities: &'static [&'static str],
    pub example: &'static str,
    pub audiocpp_family: &'static str,
    pub hf_owner: &'static str,
    pub hf_repo: &'static str,
    pub hf_filename: &'static str,
    pub local_filename: &'static str,
    pub approx_bytes: u64,
}

const STABLE_AUDIO_3_SMALL: ModelSpec = ModelSpec {
    id: ModelId::StableAudio3Small,
    kind: ModelKind::Generate,
    slug: "stable-audio-3-small",
    display_name: "Stable Audio 3 Small Music (Q8_0)",
    description: "Fast 8-step diffusion text-to-music and audio remixing (44.1 kHz stereo)",
    capabilities: &["offline", "audio-prompt"],
    example: "musicgpt \"warm lofi hip hop beat\" --secs 15 -o lofi.wav",
    audiocpp_family: "stable_audio",
    hf_owner: "audio-cpp",
    hf_repo: "audio.cpp-gguf",
    hf_filename: "Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf",
    local_filename: "stable-audio-3-small-music-q8_0.gguf",
    approx_bytes: 1_683_576_608,
};

const STABLE_AUDIO_3_MEDIUM: ModelSpec = ModelSpec {
    id: ModelId::StableAudio3Medium,
    kind: ModelKind::Generate,
    slug: "stable-audio-3-medium",
    display_name: "Stable Audio 3 Medium (Q8_0)",
    description: "Higher-fidelity Stable Audio 3 diffusion model for music and remixing",
    capabilities: &["offline", "audio-prompt"],
    example: "musicgpt \"wide cinematic ambient piano and strings\" --model stable-audio-3-medium --secs 30",
    audiocpp_family: "stable_audio",
    hf_owner: "audio-cpp",
    hf_repo: "audio.cpp-gguf",
    hf_filename: "Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf",
    local_filename: "stable-audio-3-medium-q8_0.gguf",
    approx_bytes: 3_582_601_408,
};

const MAGENTA_RT2_SMALL: ModelSpec = ModelSpec {
    id: ModelId::MagentaRt2Small,
    kind: ModelKind::Generate,
    slug: "magenta-rt2-small",
    display_name: "Magenta RealTime 2 Small (Q8_0)",
    description: "Lightweight 230M model with sub-second live streaming (48 kHz stereo)",
    capabilities: &["streaming", "audio-prompt"],
    example: "musicgpt \"disco funk\" --model magenta-rt2-small --secs 20 | ffplay -autoexit -",
    audiocpp_family: "magenta_realtime_2",
    hf_owner: "audio-cpp",
    hf_repo: "Magenta-RealTime-2-GGUF",
    hf_filename: "magenta-rt2-small-q8_0.gguf",
    local_filename: "magenta-rt2-small-q8_0.gguf",
    approx_bytes: 1_326_277_984,
};

const MAGENTA_RT2_BASE: ModelSpec = ModelSpec {
    id: ModelId::MagentaRt2Base,
    kind: ModelKind::Generate,
    slug: "magenta-rt2-base",
    display_name: "Magenta RealTime 2 Base (Q8_0)",
    description: "Larger 2.4B Magenta RealTime 2 with live streaming (48 kHz stereo)",
    capabilities: &["streaming", "audio-prompt"],
    example: "musicgpt \"electro techno tokyo\" --model magenta-rt2-base --secs 20 | ffplay -autoexit -",
    audiocpp_family: "magenta_realtime_2",
    hf_owner: "audio-cpp",
    hf_repo: "Magenta-RealTime-2-GGUF",
    hf_filename: "magenta-rt2-base-q8_0.gguf",
    local_filename: "magenta-rt2-base-q8_0.gguf",
    approx_bytes: 3_665_006_528,
};

const ACE_MUSIC_V1_FLASH: ModelSpec = ModelSpec {
    id: ModelId::AceMusicV1Flash,
    kind: ModelKind::Generate,
    slug: "ace-music-v1-flash",
    display_name: "ACE Music V1 Flash (Q4_0)",
    description: "Full songs with singing vocals and streaming output",
    capabilities: &["streaming", "lyrics"],
    example: "musicgpt \"indie synth pop\" --model ace-music-v1-flash --lyrics \"[verse]\\nNeon lights\" --secs 20 --low-mem",
    audiocpp_family: "ace_music",
    hf_owner: "audio-cpp",
    hf_repo: "ACE-Music-V1-Flash-GGUF",
    hf_filename: "ace-music-v1-flash-q4_0.gguf",
    local_filename: "ace-music-v1-flash-q4_0.gguf",
    approx_bytes: 4_889_680_864,
};

const ACE_STEP_15_TURBO: ModelSpec = ModelSpec {
    id: ModelId::AceStep15Turbo,
    kind: ModelKind::Generate,
    slug: "ace-step-1.5-turbo",
    display_name: "ACE-Step 1.5 Turbo (Q8_0)",
    description: "Multilingual full-song generation with vocals and audio cover mode",
    capabilities: &["offline", "audio-prompt", "lyrics"],
    example: "musicgpt \"acoustic folk ballad\" --model ace-step-1.5-turbo --lyrics \"Morning light\" --secs 30 --low-mem",
    audiocpp_family: "ace_step",
    hf_owner: "audio-cpp",
    hf_repo: "audio.cpp-gguf",
    hf_filename: "ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf",
    local_filename: "ace-step-1.5-turbo-q8_0.gguf",
    approx_bytes: 6_185_468_096,
};

const AUDIO_FLAMINGO_NEXT: ModelSpec = ModelSpec {
    id: ModelId::AudioFlamingoNext,
    kind: ModelKind::Ask,
    slug: "audio-flamingo-next",
    display_name: "Audio Flamingo Next (Q4_K)",
    description: "General audio, music, and speech Q&A and captioning (up to 30 min; non-commercial)",
    capabilities: &["audio-qa", "transcription"],
    example: "musicgpt ask song.wav \"What instruments, genre, and mood are in this track?\"",
    audiocpp_family: "audio_flamingo",
    hf_owner: "audio-cpp",
    hf_repo: "Audio-Flamingo-GGUF",
    hf_filename: "audio-flamingo-next-q4_k.gguf",
    local_filename: "audio-flamingo-next-q4_k.gguf",
    approx_bytes: 5_455_139_584,
};

const MUSIC_FLAMINGO_2601: ModelSpec = ModelSpec {
    id: ModelId::MusicFlamingo2601,
    kind: ModelKind::Ask,
    slug: "music-flamingo-2601",
    display_name: "Music Flamingo 2601 (Q8_0)",
    description: "Music-specialized Q&A for instruments, harmony, structure, and production (up to 20 min; non-commercial)",
    capabilities: &["audio-qa", "music-analysis"],
    example: "musicgpt ask song.wav \"Break down the instrumentation, tempo, and song structure\" --model music-flamingo-2601",
    audiocpp_family: "audio_flamingo",
    hf_owner: "audio-cpp",
    hf_repo: "Audio-Flamingo-GGUF",
    hf_filename: "music-flamingo-2601-q8_0.gguf",
    local_filename: "music-flamingo-2601-q8_0.gguf",
    approx_bytes: 9_312_778_080,
};

const SAM_AUDIO_SMALL: ModelSpec = ModelSpec {
    id: ModelId::SamAudioSmall,
    kind: ModelKind::Extract,
    slug: "sam-audio-small",
    display_name: "SAM Audio Small (Q8_0)",
    description: "Fast prompt-conditioned sound separation and instrument extraction (48 kHz mono)",
    capabilities: &["text-extract", "time-anchors", "residual"],
    example: "musicgpt extract song.wav \"drums\" -o drums.wav",
    audiocpp_family: "sam_audio",
    hf_owner: "audio-cpp",
    hf_repo: "SAM-Audio-GGUF",
    hf_filename: "sam-audio-small-q8_0.gguf",
    local_filename: "sam-audio-small-q8_0.gguf",
    approx_bytes: 2_380_000_000,
};

const SAM_AUDIO_BASE: ModelSpec = ModelSpec {
    id: ModelId::SamAudioBase,
    kind: ModelKind::Extract,
    slug: "sam-audio-base",
    display_name: "SAM Audio Base (Q8_0)",
    description: "Higher-accuracy prompt-conditioned sound separation and instrument extraction (48 kHz mono)",
    capabilities: &["text-extract", "time-anchors", "residual"],
    example: "musicgpt extract song.wav \"synthesizer lead\" --model sam-audio-base -o synth.wav",
    audiocpp_family: "sam_audio",
    hf_owner: "audio-cpp",
    hf_repo: "SAM-Audio-GGUF",
    hf_filename: "sam-audio-base-q8_0.gguf",
    local_filename: "sam-audio-base-q8_0.gguf",
    approx_bytes: 3_100_000_000,
};

const SAM_AUDIO_LARGE: ModelSpec = ModelSpec {
    id: ModelId::SamAudioLarge,
    kind: ModelKind::Extract,
    slug: "sam-audio-large",
    display_name: "SAM Audio Large (Q8_0)",
    description: "Largest SAM Audio model for complex mixes and fine-grained sound extraction (48 kHz mono)",
    capabilities: &["text-extract", "time-anchors", "residual"],
    example: "musicgpt extract song.wav \"snare drum\" --model sam-audio-large --low-mem -o snare.wav",
    audiocpp_family: "sam_audio",
    hf_owner: "audio-cpp",
    hf_repo: "SAM-Audio-GGUF",
    hf_filename: "sam-audio-large-q8_0.gguf",
    local_filename: "sam-audio-large-q8_0.gguf",
    approx_bytes: 5_030_000_000,
};

/// Byte-level progress snapshot emitted during a model download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Errors produced by [`ModelManager`].
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("could not resolve musicgpt home directory")]
    NoDataDir,
    #[error("unknown model '{0}'")]
    UnknownModel(String),
    #[error("hugging face hub error: {0}")]
    Hub(#[from] hf_hub::HFError),
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
}

/// Manages local model files and downloads from Hugging Face.
///
/// Models are stored in a flat per-model directory layout:
/// `<models_dir>/<model-slug>/<local_filename>`.
#[derive(Debug, Clone)]
pub struct ModelManager {
    models_dir: PathBuf,
    client: HFClientSync,
}

impl ModelManager {
    /// Creates a manager rooted in `<MUSICGPT_HOME>/models` (defaulting to `~/.musicgpt/models`).
    pub fn new() -> Result<Self, ModelError> {
        let home = config::home_dir().map_err(|_| ModelError::NoDataDir)?;
        Self::with_dir(home.join("models"))
    }

    /// Creates a manager storing models under `models_dir` using the default Hugging Face client.
    pub fn with_dir(models_dir: impl Into<PathBuf>) -> Result<Self, ModelError> {
        Ok(Self::with_client(models_dir, HFClientSync::new()?))
    }

    /// Creates a manager with an explicit models directory and preconfigured [`HFClientSync`].
    pub fn with_client(models_dir: impl Into<PathBuf>, client: HFClientSync) -> Self {
        Self {
            models_dir: models_dir.into(),
            client,
        }
    }

    /// Root directory where all models are stored.
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Directory reserved for a single model (`<models_dir>/<slug>`).
    pub fn model_dir(&self, id: ModelId) -> PathBuf {
        self.models_dir.join(id.spec().slug)
    }

    /// Expected local path of a model's checkpoint file.
    pub fn model_path(&self, id: ModelId) -> PathBuf {
        self.model_dir(id).join(id.spec().local_filename)
    }

    /// Returns `true` if the model checkpoint exists locally.
    pub fn is_installed(&self, id: ModelId) -> bool {
        self.model_path(id).is_file()
    }

    /// Returns all built-in models currently installed on disk.
    pub fn installed(&self) -> Vec<ModelId> {
        ModelId::ALL
            .iter()
            .copied()
            .filter(|&id| self.is_installed(id))
            .collect()
    }

    /// Ensures the model is present locally, downloading it if missing.
    pub fn ensure(&self, id: ModelId) -> Result<PathBuf, ModelError> {
        self.download(id, false, |_| {})
    }

    /// Downloads the model from Hugging Face into its local directory.
    ///
    /// When `force` is `false` and the checkpoint already exists locally, returns
    /// its path immediately without hitting the network. Downloads are staged in a
    /// temporary subdirectory and moved into place only on completion so partial
    /// files are never mistaken for installed checkpoints.
    pub fn download<F>(
        &self,
        id: ModelId,
        force: bool,
        on_progress: F,
    ) -> Result<PathBuf, ModelError>
    where
        F: Fn(DownloadProgress) + Send + Sync + 'static,
    {
        let dest = self.model_path(id);
        if !force && dest.is_file() {
            return Ok(dest);
        }

        let spec = id.spec();
        let model_dir = self.model_dir(id);
        let staging_dir = model_dir.join(".download");
        if staging_dir.exists() {
            fs::remove_dir_all(&staging_dir)?;
        }
        fs::create_dir_all(&staging_dir)?;

        let result = self
            .client
            .model(spec.hf_owner, spec.hf_repo)
            .download_file()
            .filename(spec.hf_filename)
            .local_dir(&staging_dir)
            .progress(Progress::new(ProgressBridge(on_progress)))
            .send();

        let downloaded = match result {
            Ok(path) => path,
            Err(err) => {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err.into());
            }
        };

        #[cfg(windows)]
        if dest.exists() {
            fs::remove_file(&dest)?;
        }
        fs::rename(&downloaded, &dest)?;
        let _ = fs::remove_dir_all(&staging_dir);
        Ok(dest)
    }

    /// Removes a model's local directory. Returns `true` if anything was deleted.
    pub fn remove(&self, id: ModelId) -> Result<bool, ModelError> {
        let dir = self.model_dir(id);
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir)?;
        Ok(true)
    }
}

struct ProgressBridge<F>(F);

impl<F> ProgressHandler for ProgressBridge<F>
where
    F: Fn(DownloadProgress) + Send + Sync,
{
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(dl) = event else {
            return;
        };
        match dl {
            DownloadEvent::Start { total_bytes, .. } => (self.0)(DownloadProgress {
                downloaded_bytes: 0,
                total_bytes: *total_bytes,
            }),
            DownloadEvent::Progress { files } => {
                if let Some(file) = files.last() {
                    (self.0)(DownloadProgress {
                        downloaded_bytes: file.bytes_completed,
                        total_bytes: file.total_bytes,
                    });
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => (self.0)(DownloadProgress {
                downloaded_bytes: *bytes_completed,
                total_bytes: *total_bytes,
            }),
            DownloadEvent::Complete => {}
        }
    }
}
