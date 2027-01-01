use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use hf_hub::progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler};
use hf_hub::HFClientSync;
use serde::{Deserialize, Serialize};

/// High-level workflow category for a built-in model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelKind {
    Generate,
    Ask,
    Extract,
}

/// Supported built-in models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, ValueEnum, Serialize, Deserialize)]
pub(crate) enum ModelId {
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
    pub(crate) const DEFAULT_ASK: ModelId = ModelId::AudioFlamingoNext;

    /// Default model for `musicgpt extract`.
    pub(crate) const DEFAULT_EXTRACT: ModelId = ModelId::SamAudioSmall;

    /// All built-in models in display order.
    pub(crate) const ALL: &'static [ModelId] = &[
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
    pub(crate) const fn spec(self) -> &'static ModelSpec {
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

    /// Validates that this model supports the expected high-level workflow kind.
    pub(crate) fn validate_kind(self, expected: ModelKind) -> Result<(), String> {
        match (expected, self.spec().kind) {
            (a, b) if a == b => Ok(()),
            (ModelKind::Generate, ModelKind::Ask) => Err(format!(
                "'{self}' is an audio Q&A model; use `musicgpt ask <audio> <question> --model {self}`"
            )),
            (ModelKind::Generate, ModelKind::Extract) => Err(format!(
                "'{self}' is an audio extraction model; use `musicgpt extract <audio> <prompt> --model {self}`"
            )),
            (ModelKind::Ask, _) => Err(format!(
                "'{self}' is not an audio Q&A model; use `audio-flamingo-next` or `music-flamingo-2601` with `musicgpt ask`"
            )),
            (ModelKind::Extract, _) => Err(format!(
                "'{self}' is not an extraction model; use `sam-audio-small`, `sam-audio-base`, or `sam-audio-large` with `musicgpt extract`"
            )),
            _ => unreachable!(),
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.spec().slug)
    }
}

/// Static descriptor for a downloadable model checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModelSpec {
    #[allow(dead_code)]
    pub(crate) id: ModelId,
    pub(crate) kind: ModelKind,
    pub(crate) slug: &'static str,
    pub(crate) display_name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) capabilities: &'static [&'static str],
    pub(crate) example: &'static str,
    pub(crate) audiocpp_family: &'static str,
    pub(crate) hf_owner: &'static str,
    pub(crate) hf_repo: &'static str,
    pub(crate) hf_filename: &'static str,
    pub(crate) local_filename: &'static str,
    pub(crate) approx_bytes: u64,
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
    example:
        "musicgpt \"electro techno tokyo\" --model magenta-rt2-base --secs 20 | ffplay -autoexit -",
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
    description:
        "General audio, music, and speech Q&A and captioning (up to 30 min; non-commercial)",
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
    description:
        "Largest SAM Audio model for complex mixes and fine-grained sound extraction (48 kHz mono)",
    capabilities: &["text-extract", "time-anchors", "residual"],
    example:
        "musicgpt extract song.wav \"snare drum\" --model sam-audio-large --low-mem -o snare.wav",
    audiocpp_family: "sam_audio",
    hf_owner: "audio-cpp",
    hf_repo: "SAM-Audio-GGUF",
    hf_filename: "sam-audio-large-q8_0.gguf",
    local_filename: "sam-audio-large-q8_0.gguf",
    approx_bytes: 5_030_000_000,
};

/// Byte-level progress snapshot emitted during a model download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DownloadProgress {
    pub(crate) downloaded_bytes: u64,
    pub(crate) total_bytes: u64,
}

/// Errors produced by [`ModelManager`].
#[derive(Debug, thiserror::Error)]
pub(crate) enum ModelError {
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
pub(crate) struct ModelManager {
    models_dir: PathBuf,
    client: HFClientSync,
}

impl ModelManager {
    /// Creates a manager rooted in `<home>/models`.
    pub(crate) fn in_home(home: &Path) -> Result<Self, ModelError> {
        Ok(Self::with_client(home.join("models"), HFClientSync::new()?))
    }

    fn with_client(models_dir: impl Into<PathBuf>, client: HFClientSync) -> Self {
        Self {
            models_dir: models_dir.into(),
            client,
        }
    }

    /// Root directory where all models are stored.
    pub(crate) fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    fn model_dir(&self, id: ModelId) -> PathBuf {
        self.models_dir.join(id.spec().slug)
    }

    fn model_path(&self, id: ModelId) -> PathBuf {
        self.model_dir(id).join(id.spec().local_filename)
    }

    /// Returns `true` if the model checkpoint exists locally.
    pub(crate) fn is_installed(&self, id: ModelId) -> bool {
        self.model_path(id).is_file()
    }

    /// Downloads the model from Hugging Face into its local directory if not already present.
    ///
    /// Downloads are staged in a temporary subdirectory and moved into place only on
    /// completion so partial files are never mistaken for installed checkpoints.
    pub(crate) fn download<F>(&self, id: ModelId, on_progress: F) -> Result<PathBuf, ModelError>
    where
        F: Fn(DownloadProgress) + Send + Sync + 'static,
    {
        let dest = self.model_path(id);
        if dest.is_file() {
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

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use hf_hub::HFClient;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn download_places_nested_hf_file_flat_and_reports_progress() {
        let tmp = TempDir::new().unwrap();
        let payload = b"GGUF-fake-stable-audio-weights".to_vec();
        let server = MockHubServer::start(Some(payload.clone()));
        let manager = manager_for(&tmp, &server);
        let events = Arc::new(Mutex::new(Vec::<DownloadProgress>::new()));
        let events_cb = Arc::clone(&events);

        let path = manager
            .download(ModelId::StableAudio3Small, move |p| {
                events_cb.lock().unwrap().push(p);
            })
            .unwrap();

        let expected = tmp
            .path()
            .join("stable-audio-3-small")
            .join("stable-audio-3-small-music-q8_0.gguf");
        assert_eq!(path, expected);
        assert_eq!(fs::read(&path).unwrap(), payload);
        assert!(!tmp
            .path()
            .join("stable-audio-3-small")
            .join(".download")
            .exists());
        assert!(manager.is_installed(ModelId::StableAudio3Small));

        let recorded = events.lock().unwrap();
        assert!(!recorded.is_empty());
        let last = recorded.last().unwrap();
        assert_eq!(last.downloaded_bytes, payload.len() as u64);
        assert_eq!(last.total_bytes, payload.len() as u64);
    }

    #[test]
    fn download_reuses_installed_model_without_network_requests() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(Some(b"GGUF-magenta-v1".to_vec()));
        let manager = manager_for(&tmp, &server);

        let first = manager.download(ModelId::MagentaRt2Small, |_| {}).unwrap();
        let requests_after_first = server.request_count();
        let second = manager.download(ModelId::MagentaRt2Small, |_| {}).unwrap();

        assert_eq!(first, second);
        assert!(requests_after_first > 0);
        assert_eq!(server.request_count(), requests_after_first);
    }

    #[test]
    fn failed_download_leaves_no_partial_or_staging_files() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(None);
        let manager = manager_for(&tmp, &server);

        let err = manager
            .download(ModelId::AceStep15Turbo, |_| {})
            .unwrap_err();

        assert!(matches!(err, ModelError::Hub(_)));
        assert!(!manager.is_installed(ModelId::AceStep15Turbo));
        assert!(!tmp
            .path()
            .join("ace-step-1.5-turbo")
            .join(".download")
            .exists());
    }

    fn manager_for(tmp: &TempDir, server: &MockHubServer) -> ModelManager {
        let client = HFClient::builder()
            .endpoint(server.endpoint())
            .build()
            .unwrap();
        ModelManager::with_client(tmp.path(), HFClientSync::from_inner(client).unwrap())
    }

    struct MockHubServer {
        endpoint: String,
        requests: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockHubServer {
        fn start(payload: Option<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));

            let srv_requests = Arc::clone(&requests);
            let srv_shutdown = Arc::clone(&shutdown);

            let handle = thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    if srv_shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    srv_requests.fetch_add(1, Ordering::SeqCst);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut request_line = String::new();
                    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let mut line = String::new();
                    while reader.read_line(&mut line).unwrap_or(0) > 0 {
                        if line == "\r\n" || line == "\n" {
                            break;
                        }
                        line.clear();
                    }

                    let is_head = request_line.starts_with("HEAD ");
                    let mut out = stream;
                    match payload.as_deref() {
                        Some(body) => {
                            let header = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"mock-etag\"\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = out.write_all(header.as_bytes());
                            if !is_head {
                                let _ = out.write_all(body);
                            }
                        }
                        None => {
                            let _ = out.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                }
            });

            Self {
                endpoint: format!("http://{addr}"),
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn endpoint(&self) -> &str {
            &self.endpoint
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for MockHubServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let addr = self.endpoint.trim_start_matches("http://");
            let _ = std::net::TcpStream::connect(addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}
