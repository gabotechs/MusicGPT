use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Cursor};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::cli::{Backend, TimeAnchor};
use crate::model_manager::ModelId;
use crate::progress::ProgressKind;
use crate::wav::{read_wav, AudioBuffer};

/// Default duration (10 minutes) to keep an idle model loaded in memory.
pub(crate) const DEFAULT_KEEP_ALIVE_SECS: u64 = 600;

/// Default maximum number of models kept resident simultaneously.
pub(crate) const DEFAULT_MAX_LOADED_MODELS: usize = 1;

/// Default loopback bind address (`127.0.0.1:0` picks an ephemeral local port).
pub(crate) const DEFAULT_LISTEN_ADDR: &str = "127.0.0.1:0";

pub(super) const CONNECT_TIMEOUT: Duration = Duration::from_millis(500);

/// Input audio passed to the daemon — either a local file path or inline WAV bytes
/// (base64-encoded on the wire, used for stdin pipes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum AudioSource {
    Path { path: PathBuf },
    WavBase64 { data: String },
}

impl AudioSource {
    /// Encodes raw WAV bytes inline for stdin pipes or in-memory callers.
    pub(crate) fn wav_bytes(bytes: &[u8]) -> Self {
        Self::WavBase64 {
            data: BASE64.encode(bytes),
        }
    }

    pub(super) fn decode(&self) -> Result<AudioBuffer, String> {
        match self {
            Self::Path { path } => {
                let file = File::open(path)
                    .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
                read_wav(file).map_err(|e| format!("invalid input wav: {e}"))
            }
            Self::WavBase64 { data } => {
                let bytes = BASE64
                    .decode(data)
                    .map_err(|e| format!("invalid base64 wav input: {e}"))?;
                read_wav(Cursor::new(bytes)).map_err(|e| format!("invalid input wav: {e}"))
            }
        }
    }
}

/// Serialized parameters for a music generation request (`POST /generate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct GenerateParams {
    pub(crate) prompt: String,
    pub(crate) model: ModelId,
    pub(crate) secs: f32,
    pub(crate) strength: f32,
    pub(crate) lyrics: Option<String>,
    pub(crate) seed: Option<u32>,
    pub(crate) backend: Backend,
    pub(crate) low_mem: bool,
    #[serde(default)]
    pub(crate) verbose: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) audio: Option<AudioSource>,
}

/// Serialized parameters for an audio Q&A request (`POST /ask`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AskParams {
    pub(crate) question: String,
    pub(crate) model: ModelId,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) seed: Option<u32>,
    pub(crate) backend: Backend,
    #[serde(default)]
    pub(crate) verbose: bool,
    pub(crate) audio: AudioSource,
}

/// Serialized parameters for a sound extraction request (`POST /extract`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ExtractParams {
    pub(crate) prompt: String,
    pub(crate) model: ModelId,
    pub(crate) want_residual: bool,
    pub(crate) start: Option<f32>,
    pub(crate) end: Option<f32>,
    pub(crate) anchors: Vec<TimeAnchor>,
    pub(crate) steps: Option<u32>,
    pub(crate) seed: Option<u32>,
    pub(crate) backend: Backend,
    pub(crate) low_mem: bool,
    #[serde(default)]
    pub(crate) verbose: bool,
    pub(crate) audio: AudioSource,
}

/// Audio streams returned by a sound extraction (`extract`) request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ExtractOutput {
    pub(crate) target: AudioBuffer,
    pub(crate) residual: Option<AudioBuffer>,
}

/// Summary of a cached execution session attached to a resident model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LoadedSessionInfo {
    pub(crate) task: String,
    pub(crate) mode: String,
    pub(crate) backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device: Option<String>,
    #[serde(default)]
    pub(crate) low_mem: bool,
}

/// Summary of a model currently resident in the daemon cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LoadedModelInfo {
    pub(crate) model: ModelId,
    pub(crate) file_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) memory_bytes: Option<u64>,
    pub(crate) sessions: Vec<LoadedSessionInfo>,
    pub(crate) loaded_secs: u64,
    pub(crate) idle_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expires_in_secs: Option<u64>,
}

/// Resolves the active daemon state file (`<home>/daemon.json`), honoring
/// `MUSICGPT_DAEMON_STATE` when `--home` was not explicitly provided.
pub(crate) fn state_path_for(home_override: Option<&Path>, home: &Path) -> PathBuf {
    if home_override.is_none() {
        if let Ok(custom) = std::env::var("MUSICGPT_DAEMON_STATE") {
            if !custom.is_empty() {
                return PathBuf::from(custom);
            }
        }
    }
    home.join("daemon.json")
}

/// Configuration for running the background model-caching daemon.
#[derive(Debug, Clone)]
pub(crate) struct DaemonConfig {
    pub(crate) home_dir: PathBuf,
    pub(crate) state_path: PathBuf,
    pub(crate) listen_addr: String,
    pub(crate) max_loaded_models: usize,
    /// Unload idle models after this duration; `None` keeps them resident indefinitely.
    pub(crate) keep_alive: Option<Duration>,
    /// Exit the daemon after this duration of inactivity once no models are loaded.
    pub(crate) idle_exit: Option<Duration>,
    /// Forward `audio.cpp` logs to stderr by default (useful in `--foreground` mode).
    pub(crate) verbose: bool,
}

/// Live status snapshot returned by `GET /status` (`musicgpt daemon status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DaemonStatus {
    pub(crate) pid: u32,
    pub(crate) addr: String,
    pub(crate) uptime_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_memory_bytes: Option<u64>,
    pub(crate) max_loaded_models: usize,
    pub(crate) keep_alive_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) idle_exit_secs: Option<u64>,
    pub(crate) busy_model: Option<ModelId>,
    pub(crate) loaded_models: Vec<LoadedModelInfo>,
}

/// Errors returned by daemon server/client operations.
#[derive(Debug, thiserror::Error)]
pub(crate) enum DaemonError {
    #[error("daemon is already running at {0}")]
    AlreadyRunning(String),
    #[error("daemon is not running ({})", .0.display())]
    NotRunning(PathBuf),
    #[error("timed out waiting for daemon to start ({})", .0.display())]
    StartTimeout(PathBuf),
    #[error("timed out waiting for daemon to stop ({})", .0.display())]
    StopTimeout(PathBuf),
    #[error("failed to initialize daemon worker: {0}")]
    Init(String),
    #[error("daemon protocol error: {0}")]
    Protocol(String),
    #[error("daemon error: {0}")]
    Remote(String),
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

/// Exclusive OS advisory file lock held for the full lifetime of a daemon process.
///
/// The lock file (`<state>.lock`) is intentionally never unlinked so concurrent
/// processes always contend on the same inode.
pub(super) struct DaemonLock {
    _file: File,
}

impl DaemonLock {
    /// Non-blocking exclusive lock acquisition for `state_path`.
    /// Returns `Ok(None)` if another daemon process already holds the lock.
    pub(super) fn try_acquire(state_path: &Path) -> io::Result<Option<Self>> {
        let lock_path = lock_path_for(state_path);
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(err)) => Err(err),
        }
    }
}

pub(super) fn lock_path_for(state_path: &Path) -> PathBuf {
    state_path.with_extension("lock")
}

/// Returns `true` if another daemon process currently holds the exclusive lock for `state_path`.
pub(crate) fn is_daemon_locked(state_path: &Path) -> bool {
    let lock_path = lock_path_for(state_path);
    let Ok(file) = OpenOptions::new().read(true).open(&lock_path) else {
        return false;
    };
    matches!(file.try_lock_shared(), Err(TryLockError::WouldBlock))
}

/// Waits until the daemon lock for `state_path` is released.
pub(super) fn wait_for_lock_release(
    state_path: &Path,
    timeout: Duration,
) -> Result<(), DaemonError> {
    let deadline = Instant::now() + timeout;
    while is_daemon_locked(state_path) {
        if Instant::now() >= deadline {
            return Err(DaemonError::StopTimeout(state_path.to_path_buf()));
        }
        thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// Resolves the `musicgpt` binary path for spawning background daemons and worker subprocesses.
///
/// Normally this is `current_exe()`, but when invoked via the library from a Cargo
/// integration test binary under `target/<profile>/deps/`, falls back to the built
/// `musicgpt` executable so subprocess spawning works identically in tests.
pub(super) fn musicgpt_exe() -> io::Result<PathBuf> {
    if let Some(bin) = std::env::var_os("CARGO_BIN_EXE_musicgpt") {
        let path = PathBuf::from(bin);
        if path.is_file() {
            return Ok(path);
        }
    }
    let exe = std::env::current_exe()?;
    if exe.parent().and_then(Path::file_name) == Some(OsStr::new("deps")) {
        if let Some(target_dir) = exe.parent().and_then(Path::parent) {
            let candidate = target_dir.join(format!("musicgpt{}", std::env::consts::EXE_SUFFIX));
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Ok(exe)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct DaemonEndpoint {
    pub(super) pid: u32,
    pub(super) addr: SocketAddr,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct UnloadRequest {
    #[serde(default)]
    pub(super) model: Option<ModelId>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct UnloadResponse {
    pub(super) count: usize,
}

/// NDJSON event streamed by `/generate`, `/ask`, and `/extract`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(super) enum StreamEvent {
    Log {
        message: String,
    },
    Progress {
        message: String,
        #[serde(flatten)]
        kind: ProgressKind,
    },
    Metric {
        name: String,
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Audio {
        sample_rate: u32,
        channels: u16,
        pcm_f32_b64: String,
    },
    Residual {
        sample_rate: u32,
        channels: u16,
        pcm_f32_b64: String,
    },
    Text {
        text: String,
    },
    Done,
    Error {
        message: String,
    },
}

pub(super) fn read_endpoint(state_path: &Path) -> io::Result<DaemonEndpoint> {
    let raw = fs::read_to_string(state_path)?;
    serde_json::from_str(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub(super) fn encode_pcm_f32_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    BASE64.encode(&bytes)
}

pub(super) fn decode_pcm_f32_b64(b64: &str) -> Result<Vec<f32>, DaemonError> {
    let bytes = BASE64
        .decode(b64)
        .map_err(|e| DaemonError::Protocol(format!("invalid base64 PCM audio: {e}")))?;
    if bytes.len() % 4 != 0 {
        return Err(DaemonError::Protocol("malformed PCM audio payload".into()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn pcm_base64_roundtrips_samples_and_rejects_malformed_input() {
        let samples = [0.0_f32, -0.5, 0.25, 1.0, -1.0, 0.125];
        let encoded = encode_pcm_f32_b64(&samples);
        assert_eq!(decode_pcm_f32_b64(&encoded).unwrap(), samples);

        assert!(decode_pcm_f32_b64("!!!not-base64!!!").is_err());
        assert!(decode_pcm_f32_b64(&BASE64.encode([1u8, 2, 3])).is_err());
    }

    #[test]
    fn daemon_lock_enforces_mutual_exclusion_and_releases_on_drop() {
        let tmp = TempDir::new().unwrap();
        let state_path = tmp.path().join("daemon.json");

        assert!(!is_daemon_locked(&state_path));

        let lock = DaemonLock::try_acquire(&state_path)
            .unwrap()
            .expect("first lock acquisition should succeed");
        assert!(is_daemon_locked(&state_path));
        assert!(
            DaemonLock::try_acquire(&state_path).unwrap().is_none(),
            "second lock acquisition must fail while first lock is held"
        );

        drop(lock);
        assert!(!is_daemon_locked(&state_path));
        assert!(DaemonLock::try_acquire(&state_path).unwrap().is_some());
    }
}
