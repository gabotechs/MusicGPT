use std::io::{self, BufRead, BufReader};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use crate::model_manager::ModelId;
use crate::progress::ProgressDisplay;
use crate::report::StageMetric;
use crate::wav::AudioBuffer;

use super::protocol::{
    decode_pcm_f32_b64, is_daemon_locked, musicgpt_exe, read_endpoint, wait_for_lock_release,
    AskParams, DaemonConfig, DaemonError, DaemonStatus, ExtractOutput, ExtractParams,
    GenerateParams, StreamEvent, UnloadRequest, UnloadResponse, CONNECT_TIMEOUT,
    DEFAULT_KEEP_ALIVE_SECS, DEFAULT_LISTEN_ADDR, DEFAULT_MAX_LOADED_MODELS,
};

const AUTO_SPAWN_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// HTTP client connected to a running local `musicgpt` daemon.
pub(crate) struct DaemonClient {
    base_url: String,
    http: reqwest::blocking::Client,
}

impl DaemonClient {
    /// Connects to an already-running daemon described by `state_path`.
    pub(crate) fn connect(state_path: &Path) -> Result<Self, DaemonError> {
        let ep = read_endpoint(state_path)
            .map_err(|_| DaemonError::NotRunning(state_path.to_path_buf()))?;
        TcpStream::connect_timeout(&ep.addr, CONNECT_TIMEOUT)
            .map_err(|_| DaemonError::NotRunning(state_path.to_path_buf()))?;
        let http = reqwest::blocking::Client::builder()
            .no_proxy()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(None)
            .build()?;
        Ok(Self {
            base_url: format!("http://{}", ep.addr),
            http,
        })
    }

    /// Connects to the daemon described by `state_path`, lazily auto-spawning one in
    /// the background if none is running yet. Returns `(client, spawned)`.
    pub(crate) fn connect_or_spawn(
        home_dir: &Path,
        state_path: &Path,
    ) -> Result<(Self, bool), DaemonError> {
        if let Ok(client) = Self::connect(state_path) {
            return Ok((client, false));
        }

        let _spinner = ProgressDisplay::spinner("Starting daemon...");
        let deadline = Instant::now() + AUTO_SPAWN_TIMEOUT;
        // Wait while another daemon holds the lock (starting up or shutting down)
        // so we never spawn a duplicate on top of an active or draining process.
        while is_daemon_locked(state_path) {
            if let Ok(client) = Self::connect(state_path) {
                return Ok((client, false));
            }
            if Instant::now() >= deadline {
                return Err(DaemonError::StartTimeout(state_path.to_path_buf()));
            }
            thread::sleep(Duration::from_millis(25));
        }

        if let Ok(client) = Self::connect(state_path) {
            return Ok((client, false));
        }

        spawn_background_daemon(&DaemonConfig {
            home_dir: home_dir.to_path_buf(),
            state_path: state_path.to_path_buf(),
            listen_addr: DEFAULT_LISTEN_ADDR.to_string(),
            max_loaded_models: DEFAULT_MAX_LOADED_MODELS,
            keep_alive: Some(Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS)),
            idle_exit: Some(Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS + 60)),
            verbose: false,
        })?;
        let remaining = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_secs(1));
        Ok((wait_for_daemon(state_path, remaining)?, true))
    }

    /// Stops the running daemon (if any) and waits until it releases its lockfile.
    /// Returns `Ok(true)` if a daemon was stopped, or `Ok(false)` if none was running.
    pub(crate) fn stop(state_path: &Path) -> Result<bool, DaemonError> {
        match Self::connect(state_path) {
            Ok(client) => {
                client.shutdown()?;
                wait_for_lock_release(state_path, STOP_TIMEOUT)?;
                Ok(true)
            }
            Err(DaemonError::NotRunning(_)) => {
                if is_daemon_locked(state_path) {
                    wait_for_lock_release(state_path, STOP_TIMEOUT)?;
                    Ok(true)
                } else {
                    let _ = std::fs::remove_file(state_path);
                    Ok(false)
                }
            }
            Err(err) => Err(err),
        }
    }

    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Queries the daemon's live status and resident models (`GET /status`).
    pub(crate) fn status(&self) -> Result<DaemonStatus, DaemonError> {
        let resp = check_http_status(self.http.get(self.url("/status")).send()?)?;
        Ok(resp.json()?)
    }

    /// Unloads a specific model (or all models when `None`) from the daemon's memory.
    pub(crate) fn unload(&self, model: Option<ModelId>) -> Result<usize, DaemonError> {
        let resp = check_http_status(
            self.http
                .post(self.url("/unload"))
                .json(&UnloadRequest { model })
                .send()?,
        )?;
        Ok(resp.json::<UnloadResponse>()?.count)
    }

    /// Requests a graceful daemon shutdown (`POST /shutdown`).
    pub(crate) fn shutdown(&self) -> Result<(), DaemonError> {
        check_http_status(self.http.post(self.url("/shutdown")).send()?)?;
        Ok(())
    }

    /// Sends a generation request (`POST /generate`) and returns an iterator over PCM chunks.
    pub(crate) fn generate(&self, params: &GenerateParams) -> Result<AudioStream, DaemonError> {
        let resp = check_http_status(self.http.post(self.url("/generate")).json(params).send()?)?;
        Ok(AudioStream {
            lines: BufReader::new(resp).lines(),
            stages: Vec::new(),
            progress: Some(ProgressDisplay::stderr()),
        })
    }

    /// Sends an audio Q&A request (`POST /ask`) and returns the text response and worker stages.
    pub(crate) fn ask(
        &self,
        params: &AskParams,
    ) -> Result<(String, Vec<StageMetric>), DaemonError> {
        let resp = check_http_status(self.http.post(self.url("/ask")).json(params).send()?)?;
        let mut lines = BufReader::new(resp).lines();
        let mut stages = Vec::new();
        let mut progress = ProgressDisplay::stderr();
        match next_stream_event(&mut lines, &mut stages, &mut progress)? {
            Some(StreamEvent::Text { text }) => Ok((text, stages)),
            other => Err(DaemonError::Protocol(format!(
                "unexpected stream event: {other:?}"
            ))),
        }
    }

    /// Sends an extraction request (`POST /extract`) and returns target/residual audio and worker stages.
    pub(crate) fn extract(
        &self,
        params: &ExtractParams,
    ) -> Result<(ExtractOutput, Vec<StageMetric>), DaemonError> {
        let resp = check_http_status(self.http.post(self.url("/extract")).json(params).send()?)?;
        let mut lines = BufReader::new(resp).lines();
        let mut stages = Vec::new();
        let mut progress = ProgressDisplay::stderr();
        let mut target = None;
        let mut residual = None;
        while let Some(event) = next_stream_event(&mut lines, &mut stages, &mut progress)? {
            match event {
                StreamEvent::Audio {
                    sample_rate,
                    channels,
                    pcm_f32_b64,
                } => {
                    target = Some(AudioBuffer {
                        samples: decode_pcm_f32_b64(&pcm_f32_b64)?,
                        sample_rate,
                        channels,
                    });
                }
                StreamEvent::Residual {
                    sample_rate,
                    channels,
                    pcm_f32_b64,
                } => {
                    residual = Some(AudioBuffer {
                        samples: decode_pcm_f32_b64(&pcm_f32_b64)?,
                        sample_rate,
                        channels,
                    });
                }
                StreamEvent::Done => {
                    let target = target.ok_or_else(|| {
                        DaemonError::Protocol("missing target audio event".into())
                    })?;
                    return Ok((ExtractOutput { target, residual }, stages));
                }
                other => {
                    return Err(DaemonError::Protocol(format!(
                        "unexpected stream event: {other:?}"
                    )));
                }
            }
        }
        Err(DaemonError::Protocol(
            "extract stream ended before done".into(),
        ))
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }
}

/// Pull-based stream of PCM audio chunks returned by [`DaemonClient::generate`].
pub(crate) struct AudioStream {
    lines: io::Lines<BufReader<reqwest::blocking::Response>>,
    stages: Vec<StageMetric>,
    progress: Option<ProgressDisplay>,
}

impl AudioStream {
    pub(crate) fn into_stages(self) -> Vec<StageMetric> {
        self.stages
    }
}

impl Iterator for AudioStream {
    type Item = Result<AudioBuffer, DaemonError>;

    fn next(&mut self) -> Option<Self::Item> {
        let progress = self.progress.as_mut()?;
        match next_stream_event(&mut self.lines, &mut self.stages, progress) {
            Ok(Some(StreamEvent::Audio {
                sample_rate,
                channels,
                pcm_f32_b64,
            })) => Some(decode_pcm_f32_b64(&pcm_f32_b64).map(|samples| AudioBuffer {
                samples,
                sample_rate,
                channels,
            })),
            other => {
                self.progress = None;
                match other {
                    Ok(Some(StreamEvent::Done)) | Ok(None) => None,
                    Ok(Some(ev)) => Some(Err(DaemonError::Protocol(format!(
                        "unexpected stream event: {ev:?}"
                    )))),
                    Err(err) => Some(Err(err)),
                }
            }
        }
    }
}

fn check_http_status(
    resp: reqwest::blocking::Response,
) -> Result<reqwest::blocking::Response, DaemonError> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let body = resp.text().unwrap_or_default();
    Err(DaemonError::Remote(if body.is_empty() {
        status.to_string()
    } else {
        format!("{status}: {body}")
    }))
}

fn next_stream_event<R: BufRead>(
    lines: &mut io::Lines<R>,
    stages: &mut Vec<StageMetric>,
    progress: &mut ProgressDisplay,
) -> Result<Option<StreamEvent>, DaemonError> {
    for line in lines.by_ref() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let event: StreamEvent = serde_json::from_str(&line)
            .map_err(|e| DaemonError::Protocol(format!("invalid NDJSON event: {e}")))?;
        match event {
            StreamEvent::Log { message } => progress.println(&message),
            StreamEvent::Progress { message, kind } => progress.update(&message, kind),
            StreamEvent::Metric {
                name,
                duration_ms,
                detail,
            } => stages.push(StageMetric {
                name,
                duration: Duration::from_millis(duration_ms),
                detail,
            }),
            StreamEvent::Error { message } => return Err(DaemonError::Remote(message)),
            other => return Ok(Some(other)),
        }
    }
    Ok(None)
}

/// Spawns a detached background daemon using the resolved `musicgpt` executable.
pub(crate) fn spawn_background_daemon(config: &DaemonConfig) -> Result<(), DaemonError> {
    let exe = musicgpt_exe()?;
    let mut cmd = Command::new(exe);
    cmd.args([
        "--home",
        &config.home_dir.to_string_lossy(),
        "daemon",
        "start",
        "--foreground",
        "--listen",
        &config.listen_addr,
        "--max-models",
        &config.max_loaded_models.max(1).to_string(),
        "--keep-alive",
        &config.keep_alive.map_or(0, |d| d.as_secs()).to_string(),
    ]);
    if let Some(exit_dur) = config.idle_exit {
        cmd.args(["--idle-exit", &exit_dur.as_secs().to_string()]);
    }
    if config.state_path != config.home_dir.join("daemon.json") {
        cmd.env("MUSICGPT_DAEMON_STATE", &config.state_path);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // Detach into a separate process group so Ctrl-C in the CLI cancels only the CLI call,
    // keeping models warm in the daemon.
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(windows)]
    cmd.creation_flags(0x0000_0200); // CREATE_NEW_PROCESS_GROUP
    cmd.spawn()?;
    Ok(())
}

/// Polls until a newly spawned daemon accepts connections via `state_path`.
pub(crate) fn wait_for_daemon(
    state_path: &Path,
    timeout: Duration,
) -> Result<DaemonClient, DaemonError> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(client) = DaemonClient::connect(state_path) {
            return Ok(client);
        }
        if Instant::now() >= deadline {
            return Err(DaemonError::StartTimeout(state_path.to_path_buf()));
        }
        thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn ndjson_stream_parses_progress_metrics_events_and_remote_errors() {
        use crate::progress::ProgressKind;

        let encoded = [
            StreamEvent::Progress {
                message: "Downloading model".into(),
                kind: ProgressKind::Bytes {
                    current: 512,
                    total: Some(1024),
                },
            },
            StreamEvent::Progress {
                message: "Loading model...".into(),
                kind: ProgressKind::Spinner,
            },
            StreamEvent::Progress {
                message: "Generating".into(),
                kind: ProgressKind::AudioMs {
                    current: 500,
                    total: 2000,
                },
            },
            StreamEvent::Log {
                message: "hello".into(),
            },
            StreamEvent::Metric {
                name: "model.load".into(),
                duration_ms: 42,
                detail: Some("cache hit".into()),
            },
            StreamEvent::Text {
                text: "jazz".into(),
            },
            StreamEvent::Error {
                message: "boom".into(),
            },
        ]
        .into_iter()
        .map(|ev| serde_json::to_string(&ev).unwrap())
        .collect::<Vec<_>>()
        .join("\n");

        let mut lines = BufReader::new(Cursor::new(encoded)).lines();
        let mut stages = Vec::new();
        let mut progress = ProgressDisplay::hidden();
        assert!(matches!(
            next_stream_event(&mut lines, &mut stages, &mut progress).unwrap(),
            Some(StreamEvent::Text { ref text }) if text == "jazz"
        ));
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].name, "model.load");
        assert_eq!(stages[0].duration, Duration::from_millis(42));
        assert_eq!(stages[0].detail.as_deref(), Some("cache hit"));

        assert!(matches!(
            next_stream_event(&mut lines, &mut stages, &mut progress).unwrap_err(),
            DaemonError::Remote(ref msg) if msg == "boom"
        ));
    }
}
