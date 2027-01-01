use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use tokio::sync::{mpsc as tokio_mpsc, oneshot, watch};

use crate::model_manager::ModelId;

use super::memory::current_process_memory;
use super::protocol::{
    read_endpoint, AskParams, DaemonConfig, DaemonEndpoint, DaemonError, DaemonLock, DaemonStatus,
    ExtractParams, GenerateParams, StreamEvent, UnloadRequest, UnloadResponse,
};
use super::worker::{EventSender, InferenceTask, Worker};

const IDLE_TICK: Duration = Duration::from_secs(2);
const NDJSON_CONTENT_TYPE: &str = "application/x-ndjson";

struct StateFileGuard {
    path: PathBuf,
    endpoint: DaemonEndpoint,
    // Dropped after `Drop::drop` removes `path`, keeping the exclusive OS lock
    // held until worker shutdown completes and the state file is cleaned up.
    _lock: DaemonLock,
}

impl StateFileGuard {
    fn acquire_lock(path: &Path) -> Result<DaemonLock, DaemonError> {
        if let Some(lock) = DaemonLock::try_acquire(path)? {
            return Ok(lock);
        }
        let target = read_endpoint(path)
            .map(|ep| ep.addr.to_string())
            .unwrap_or_else(|_| path.display().to_string());
        Err(DaemonError::AlreadyRunning(target))
    }

    fn write(path: &Path, addr: SocketAddr, lock: DaemonLock) -> Result<Self, DaemonError> {
        let endpoint = DaemonEndpoint {
            pid: std::process::id(),
            addr,
        };
        let bytes = serde_json::to_vec_pretty(&endpoint)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tmp_path = path.with_extension(format!("json.{}.tmp", std::process::id()));
        fs::write(&tmp_path, bytes)?;
        #[cfg(unix)]
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(Self {
            path: path.to_path_buf(),
            endpoint,
            _lock: lock,
        })
    }
}

impl Drop for StateFileGuard {
    fn drop(&mut self) {
        // Only remove the state file if it still points to this daemon instance.
        if let Ok(current) = read_endpoint(&self.path) {
            if current == self.endpoint {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

enum WorkerJob {
    Run {
        task: InferenceTask,
        sender: EventSender,
    },
    Unload {
        model: Option<ModelId>,
        reply: oneshot::Sender<usize>,
    },
    Shutdown,
}

struct ServerState {
    started_at: Instant,
    status: Mutex<DaemonStatus>,
    shutdown_tx: watch::Sender<bool>,
    tx: mpsc::Sender<WorkerJob>,
}

/// Runs the local HTTP model-caching daemon in the current thread until stopped or idle-exited.
pub(crate) fn run_daemon(config: DaemonConfig) -> Result<DaemonStatus, DaemonError> {
    let lock = StateFileGuard::acquire_lock(&config.state_path)?;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve_daemon(config, lock))
}

async fn serve_daemon(config: DaemonConfig, lock: DaemonLock) -> Result<DaemonStatus, DaemonError> {
    let listener = tokio::net::TcpListener::bind(&config.listen_addr).await?;
    let addr = listener.local_addr()?;
    let _state_guard = StateFileGuard::write(&config.state_path, addr, lock)?;

    let max_models = config.max_loaded_models.max(1);
    let daemon_verbose = config.verbose;
    let home_dir = config.home_dir.clone();
    configure_audiocpp_logging(daemon_verbose);

    let (tx, rx) = mpsc::channel::<WorkerJob>();
    let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let initial_mem = current_process_memory();
    let state = Arc::new(ServerState {
        started_at: Instant::now(),
        status: Mutex::new(DaemonStatus {
            pid: std::process::id(),
            addr: addr.to_string(),
            uptime_secs: 0,
            memory_bytes: initial_mem.map(|m| m.resident_bytes),
            peak_memory_bytes: initial_mem.map(|m| m.peak_bytes),
            max_loaded_models: max_models,
            keep_alive_secs: config.keep_alive.map(|d| d.as_secs()),
            idle_exit_secs: config.idle_exit.map(|d| d.as_secs()),
            busy_model: None,
            loaded_models: Vec::new(),
        }),
        shutdown_tx,
        tx,
    });

    let worker_state = Arc::clone(&state);
    let keep_alive = config.keep_alive;
    let idle_exit = config.idle_exit;

    // Single worker thread owns the `audiocpp` handles (non-Send/non-Sync) and serializes
    // GPU/Metal runs cleanly while enforcing bounded model slots and idle retirement.
    let worker_thread = thread::spawn(move || {
        let mut worker = match Worker::new(&home_dir, max_models) {
            Ok(w) => {
                let _ = init_tx.send(Ok(()));
                w
            }
            Err(err) => {
                let _ = init_tx.send(Err(err.to_string()));
                return;
            }
        };

        let mut last_activity = Instant::now();
        loop {
            match rx.recv_timeout(IDLE_TICK) {
                Ok(WorkerJob::Run { task, sender }) => {
                    handle_inference_job(
                        &mut worker,
                        &worker_state.status,
                        keep_alive,
                        task,
                        sender,
                        daemon_verbose,
                    );
                    last_activity = Instant::now();
                }
                Ok(WorkerJob::Unload { model, reply }) => {
                    let count = worker.unload(model);
                    worker_state.status.lock().unwrap().loaded_models =
                        worker.loaded_models(keep_alive);
                    let _ = reply.send(count);
                    last_activity = Instant::now();
                }
                Ok(WorkerJob::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(ttl) = keep_alive {
                        worker.evict_idle(ttl);
                    }
                    let loaded = worker.loaded_models(keep_alive);
                    let is_empty = loaded.is_empty();
                    worker_state.status.lock().unwrap().loaded_models = loaded;
                    if let Some(exit_after) = idle_exit {
                        if is_empty && last_activity.elapsed() >= exit_after {
                            let _ = worker_state.shutdown_tx.send(true);
                            break;
                        }
                    }
                }
            }
        }
    });

    if let Err(msg) = init_rx
        .recv()
        .unwrap_or_else(|_| Err("worker thread exited before initialization".into()))
    {
        let _ = worker_thread.join();
        return Err(DaemonError::Init(msg));
    }

    let app = Router::new()
        .route("/status", get(handle_status))
        .route("/unload", post(handle_unload))
        .route("/shutdown", post(handle_shutdown))
        .route("/generate", post(handle_generate))
        .route("/ask", post(handle_ask))
        .route("/extract", post(handle_extract))
        .layer(DefaultBodyLimit::disable())
        .with_state(Arc::clone(&state));

    let serve_res = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.wait_for(|&stopped| stopped).await;
        })
        .await;

    let _ = state.tx.send(WorkerJob::Shutdown);
    let _ = worker_thread.join();
    serve_res.map_err(DaemonError::Io)?;
    let mut final_status = state.status.lock().unwrap().clone();
    refresh_live_status(&mut final_status, state.started_at);
    Ok(final_status)
}

async fn handle_status(State(state): State<Arc<ServerState>>) -> Json<DaemonStatus> {
    let mut snap = state.status.lock().unwrap().clone();
    refresh_live_status(&mut snap, state.started_at);
    Json(snap)
}

fn refresh_live_status(status: &mut DaemonStatus, started_at: Instant) {
    status.uptime_secs = started_at.elapsed().as_secs();
    let mem = current_process_memory();
    status.memory_bytes = mem.map(|m| m.resident_bytes);
    status.peak_memory_bytes = mem.map(|m| m.peak_bytes);
}

async fn handle_unload(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<UnloadRequest>,
) -> Result<Json<UnloadResponse>, (StatusCode, String)> {
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .tx
        .send(WorkerJob::Unload {
            model: req.model,
            reply: reply_tx,
        })
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "daemon is shutting down".into(),
            )
        })?;
    let count = reply_rx.await.map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "daemon worker terminated".into(),
        )
    })?;
    Ok(Json(UnloadResponse { count }))
}

async fn handle_shutdown(State(state): State<Arc<ServerState>>) -> StatusCode {
    let _ = state.shutdown_tx.send(true);
    StatusCode::OK
}

async fn handle_generate(
    State(state): State<Arc<ServerState>>,
    Json(params): Json<GenerateParams>,
) -> Response {
    stream_inference_task(&state, InferenceTask::Generate(params))
}

async fn handle_ask(
    State(state): State<Arc<ServerState>>,
    Json(params): Json<AskParams>,
) -> Response {
    stream_inference_task(&state, InferenceTask::Ask(params))
}

async fn handle_extract(
    State(state): State<Arc<ServerState>>,
    Json(params): Json<ExtractParams>,
) -> Response {
    stream_inference_task(&state, InferenceTask::Extract(params))
}

fn stream_inference_task(state: &ServerState, task: InferenceTask) -> Response {
    let (event_tx, event_rx) = tokio_mpsc::unbounded_channel();
    let sender = EventSender(event_tx);
    if let Some(busy) = state.status.lock().unwrap().busy_model {
        sender.spinner(&format!("Waiting for {busy}..."));
    }
    if state.tx.send(WorkerJob::Run { task, sender }).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, "daemon is shutting down").into_response();
    }
    let body_stream = stream::unfold(event_rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    (
        [(header::CONTENT_TYPE, NDJSON_CONTENT_TYPE)],
        Body::from_stream(body_stream),
    )
        .into_response()
}

fn handle_inference_job(
    worker: &mut Worker,
    status: &Mutex<DaemonStatus>,
    keep_alive: Option<Duration>,
    task: InferenceTask,
    sender: EventSender,
    daemon_verbose: bool,
) {
    status.lock().unwrap().busy_model = Some(task.model());

    let _log_guard = task.verbose().then(|| {
        let log_sender = sender.clone();
        audiocpp::set_log_callback(move |level, msg| {
            log_sender.log(&format!("[audiocpp {level:?}] {}", msg.trim_end()));
        });
        RestoreLogGuard(daemon_verbose)
    });

    let terminal = worker
        .run_task(task, &sender)
        .unwrap_or_else(|err| StreamEvent::Error {
            message: err.to_string(),
        });
    let _ = sender.send(&terminal);

    let mut snap = status.lock().unwrap();
    snap.busy_model = None;
    snap.loaded_models = worker.loaded_models(keep_alive);
}

fn configure_audiocpp_logging(verbose: bool) {
    if verbose {
        audiocpp::set_log_callback(|level, msg| {
            eprintln!("[audiocpp {level:?}] {}", msg.trim_end());
        });
    } else {
        audiocpp::set_log_callback(|_, _| {});
    }
}

struct RestoreLogGuard(bool);

impl Drop for RestoreLogGuard {
    fn drop(&mut self) {
        configure_audiocpp_logging(self.0);
    }
}
