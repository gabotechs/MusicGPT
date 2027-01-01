use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use audiocpp::{
    AudioResult, AudioView, Event, Model, ModelConfig, Registry, Request, Session, StreamInputKind,
    StreamOutputKind,
};
use axum::body::Bytes;
use tokio::sync::mpsc as tokio_mpsc;

use crate::cli::{Backend, TimeAnchor};
use crate::model_manager::{ModelId, ModelKind, ModelManager};
use crate::progress::ProgressKind;

use super::memory::{apply_memory_delta, current_process_memory};
use super::protocol::{
    encode_pcm_f32_b64, AskParams, AudioSource, ExtractParams, GenerateParams, LoadedModelInfo,
    LoadedSessionInfo, StreamEvent,
};

#[derive(Clone)]
pub(super) struct EventSender(pub(super) tokio_mpsc::UnboundedSender<Result<Bytes, io::Error>>);

impl EventSender {
    pub(super) fn send(&self, event: &StreamEvent) -> bool {
        let Ok(mut line) = serde_json::to_vec(event) else {
            return false;
        };
        line.push(b'\n');
        self.0.send(Ok(Bytes::from(line))).is_ok()
    }

    pub(super) fn log(&self, message: &str) {
        let _ = self.send(&StreamEvent::Log {
            message: message.to_string(),
        });
    }

    pub(super) fn spinner(&self, message: &str) {
        self.progress(message, ProgressKind::Spinner);
    }

    fn progress(&self, message: &str, kind: ProgressKind) {
        let _ = self.send(&StreamEvent::Progress {
            message: message.to_string(),
            kind,
        });
    }

    pub(super) fn metric(&self, name: &str, duration: Duration, detail: Option<String>) {
        let _ = self.send(&StreamEvent::Metric {
            name: name.to_string(),
            duration_ms: duration.as_millis() as u64,
            detail,
        });
    }

    fn send_audio(&self, audio: AudioView<'_>, residual: bool) -> bool {
        let pcm_f32_b64 = encode_pcm_f32_b64(audio.samples);
        let sample_rate = audio.sample_rate as u32;
        let channels = audio.channels as u16;
        let event = if residual {
            StreamEvent::Residual {
                sample_rate,
                channels,
                pcm_f32_b64,
            }
        } else {
            StreamEvent::Audio {
                sample_rate,
                channels,
                pcm_f32_b64,
            }
        };
        self.send(&event)
    }
}

pub(super) enum InferenceTask {
    Generate(GenerateParams),
    Ask(AskParams),
    Extract(ExtractParams),
}

impl InferenceTask {
    pub(super) fn model(&self) -> ModelId {
        match self {
            Self::Generate(p) => p.model,
            Self::Ask(p) => p.model,
            Self::Extract(p) => p.model,
        }
    }

    pub(super) fn verbose(&self) -> bool {
        match self {
            Self::Generate(p) => p.verbose,
            Self::Ask(p) => p.verbose,
            Self::Extract(p) => p.verbose,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SessionKey {
    task: &'static str,
    mode: &'static str,
    backend: Backend,
    low_mem: bool,
}

struct CachedSession {
    session: Session,
    info: LoadedSessionInfo,
}

struct LoadedSlot {
    id: ModelId,
    file_bytes: u64,
    memory_bytes: Option<u64>,
    // Drop sessions before their parent model so backend buffers release first.
    sessions: HashMap<SessionKey, CachedSession>,
    model: Model,
    loaded_at: Instant,
    last_used: Instant,
}

pub(super) struct Worker {
    registry: Option<Registry>,
    manager: ModelManager,
    max_loaded_models: usize,
    threads: i32,
    slots: Vec<LoadedSlot>,
}

impl Worker {
    pub(super) fn new(
        home_dir: &Path,
        max_loaded_models: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            registry: None,
            manager: ModelManager::in_home(home_dir)?,
            max_loaded_models: max_loaded_models.max(1),
            threads: default_threads(),
            slots: Vec::new(),
        })
    }

    pub(super) fn loaded_models(&self, keep_alive: Option<Duration>) -> Vec<LoadedModelInfo> {
        let now = Instant::now();
        self.slots
            .iter()
            .map(|slot| {
                let loaded_secs = now.saturating_duration_since(slot.loaded_at).as_secs();
                let idle_secs = now.saturating_duration_since(slot.last_used).as_secs();
                let expires_in_secs = keep_alive.map(|ttl| ttl.as_secs().saturating_sub(idle_secs));
                let mut sessions: Vec<LoadedSessionInfo> =
                    slot.sessions.values().map(|s| s.info.clone()).collect();
                sessions.sort_by(|a, b| {
                    (&a.task, &a.mode, &a.backend, a.low_mem)
                        .cmp(&(&b.task, &b.mode, &b.backend, b.low_mem))
                });
                LoadedModelInfo {
                    model: slot.id,
                    file_bytes: slot.file_bytes,
                    memory_bytes: slot.memory_bytes,
                    sessions,
                    loaded_secs,
                    idle_secs,
                    expires_in_secs,
                }
            })
            .collect()
    }

    pub(super) fn evict_idle(&mut self, idle_ttl: Duration) {
        let now = Instant::now();
        self.slots
            .retain(|slot| now.saturating_duration_since(slot.last_used) < idle_ttl);
    }

    pub(super) fn unload(&mut self, model: Option<ModelId>) -> usize {
        let before = self.slots.len();
        match model {
            Some(id) => self.slots.retain(|slot| slot.id != id),
            None => self.slots.clear(),
        }
        before - self.slots.len()
    }

    pub(super) fn run_task(
        &mut self,
        task: InferenceTask,
        sender: &EventSender,
    ) -> Result<StreamEvent, Box<dyn std::error::Error>> {
        match task {
            InferenceTask::Generate(params) => {
                self.run_generate(&params, sender)?;
                Ok(StreamEvent::Done)
            }
            InferenceTask::Ask(params) => {
                let text = self.run_ask(&params, sender)?;
                Ok(StreamEvent::Text { text })
            }
            InferenceTask::Extract(params) => {
                self.run_extract(&params, sender)?;
                Ok(StreamEvent::Done)
            }
        }
    }

    fn run_generate(
        &mut self,
        params: &GenerateParams,
        sender: &EventSender,
    ) -> Result<(), Box<dyn std::error::Error>> {
        params.model.validate_kind(ModelKind::Generate)?;
        let audio_input = params.audio.as_ref().map(AudioSource::decode).transpose()?;
        let slot_idx = self.ensure_model_loaded(params.model, sender)?;

        let mut req = Request::new();
        req.set_text(&params.prompt, None)?
            .set_option("duration_sec", &params.secs.to_string())?;
        if let Some(lyrics) = params.lyrics.as_deref() {
            req.set_option("lyrics", lyrics)?;
        }
        if let Some(seed) = params.seed {
            req.set_option("seed", &seed.to_string())?;
        }
        if let Some(buf) = audio_input.as_ref() {
            req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?;
            match params.model {
                ModelId::StableAudio3Small | ModelId::StableAudio3Medium => {
                    req.set_option("audio_input_kind", "init_audio")?
                        .set_option("init_noise_level", &params.strength.to_string())?;
                }
                ModelId::AceStep15Turbo => {
                    req.set_option("route", "cover")?;
                }
                _ => {}
            }
        }

        if self.slots[slot_idx].model.supports("gen", "streaming") {
            if params.model == ModelId::AceMusicV1Flash {
                req.set_option("stream_chunk_policy", "grow")?;
            }
            let key = SessionKey {
                task: "gen",
                mode: "streaming",
                backend: params.backend,
                low_mem: params.low_mem,
            };
            let streamed = self.with_session(slot_idx, key, sender, |session| {
                let policy = session.stream_policy()?;
                if policy.input != StreamInputKind::None {
                    return Ok(false);
                }
                let label = format!("Generating with {}", params.model);
                let target_ms = (params.secs * 1000.0).round() as u64;
                execute_stream(session, policy.output, &req, sender, label, target_ms)?;
                Ok(true)
            })?;
            if streamed {
                return Ok(());
            }
        }

        let key = SessionKey {
            task: "gen",
            mode: "offline",
            backend: params.backend,
            low_mem: params.low_mem,
        };
        self.with_session(slot_idx, key, sender, |session| {
            sender.spinner(&format!(
                "Generating {}s with {}...",
                params.secs, params.model
            ));
            let t0 = Instant::now();
            let result = session.run(&req)?;
            let audio = result.audio()?;
            let elapsed = t0.elapsed();
            sender.send_audio(audio, false);
            sender.metric("inference", elapsed, Some("gen/offline".into()));
            sender.log(&format!(
                "Generated {:.2}s ({} Hz, {} ch) in {elapsed:.2?}",
                audio.frames as f64 / audio.sample_rate as f64,
                audio.sample_rate,
                audio.channels,
            ));
            Ok(())
        })
    }

    fn run_ask(
        &mut self,
        params: &AskParams,
        sender: &EventSender,
    ) -> Result<String, Box<dyn std::error::Error>> {
        params.model.validate_kind(ModelKind::Ask)?;
        let audio_input = params.audio.decode()?;
        let slot_idx = self.ensure_model_loaded(params.model, sender)?;

        let mut req = Request::new();
        req.set_audio(
            &audio_input.samples,
            audio_input.sample_rate as i32,
            audio_input.channels as i32,
        )?
        .set_option("instruct", &params.question)?;
        if let Some(max_tokens) = params.max_tokens {
            req.set_option("max_tokens", &max_tokens.to_string())?;
        }
        if let Some(seed) = params.seed {
            req.set_option("seed", &seed.to_string())?;
        }

        let key = SessionKey {
            task: "asr",
            mode: "offline",
            backend: params.backend,
            low_mem: false,
        };
        self.with_session(slot_idx, key, sender, |session| {
            sender.spinner(&format!("Analyzing audio with {}...", params.model));
            let t0 = Instant::now();
            session.prepare(&req)?;
            let answer = session.run(&req)?.text()?.text;
            let elapsed = t0.elapsed();
            sender.metric("inference", elapsed, Some("asr/offline".into()));
            sender.log(&format!("Answered in {elapsed:.2?}"));
            Ok(answer.trim().to_string())
        })
    }

    fn run_extract(
        &mut self,
        params: &ExtractParams,
        sender: &EventSender,
    ) -> Result<(), Box<dyn std::error::Error>> {
        params.model.validate_kind(ModelKind::Extract)?;
        let mut buf = params.audio.decode()?;
        if params.start.is_some() || params.end.is_some() {
            buf = buf.slice(params.start, params.end)?;
        }

        let slot_idx = self.ensure_model_loaded(params.model, sender)?;

        let mut req = Request::new();
        req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?
            .set_text(&params.prompt, None)?;
        if let Some(steps) = params.steps {
            req.set_option("num_inference_steps", &steps.to_string())?;
        }
        if let Some(seed) = params.seed {
            req.set_option("seed", &seed.to_string())?;
        }
        if !params.anchors.is_empty() {
            req.set_option("anchors", &TimeAnchor::to_json(&params.anchors))?;
        }

        let key = SessionKey {
            task: "s2s",
            mode: "offline",
            backend: params.backend,
            low_mem: params.low_mem,
        };
        self.with_session(slot_idx, key, sender, |session| {
            sender.spinner(&format!("Extracting with {}...", params.model));
            let t0 = Instant::now();
            let result = session.run(&req)?;
            let target = match find_named_audio(&result, "target")? {
                Some(audio) => audio,
                None => result.audio()?,
            };
            let elapsed = t0.elapsed();
            sender.metric("inference", elapsed, Some("s2s/offline".into()));
            sender.log(&format!(
                "Extracted {:.2}s ({} Hz, {} ch) in {elapsed:.2?}",
                target.frames as f64 / target.sample_rate as f64,
                target.sample_rate,
                target.channels,
            ));
            sender.send_audio(target, false);
            if params.want_residual {
                let residual = find_named_audio(&result, "residual")?
                    .ok_or("model did not return a residual audio stream")?;
                sender.send_audio(residual, true);
            }
            Ok(())
        })
    }

    fn ensure_model_loaded(
        &mut self,
        model_id: ModelId,
        sender: &EventSender,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        if let Some(idx) = self.slots.iter().position(|s| s.id == model_id) {
            self.slots[idx].last_used = Instant::now();
            sender.metric("model.load", Duration::ZERO, Some("cache hit".into()));
            return Ok(idx);
        }

        let model_path = ensure_downloaded(&self.manager, model_id, sender)?;

        // Evict least-recently-used resident model(s) before loading new weights so peak
        // RAM/VRAM stays bounded within `max_loaded_models`.
        while self.slots.len() >= self.max_loaded_models {
            let (lru_idx, _) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.last_used)
                .unwrap();
            let evicted = self.slots.remove(lru_idx);
            sender.spinner(&format!("Unloading {}...", evicted.id));
        }

        let registry = match self.registry.as_mut() {
            Some(reg) => reg,
            None => {
                sender.spinner("Initializing audio.cpp runtime...");
                self.registry.insert(Registry::new()?)
            }
        };
        let file_bytes = std::fs::metadata(&model_path)
            .map(|m| m.len())
            .unwrap_or(model_id.spec().approx_bytes);
        let mem_before = current_process_memory().map(|m| m.resident_bytes);
        sender.spinner(&format!("Loading {model_id}..."));
        let t0 = Instant::now();
        let model = registry.load_model(
            &model_path,
            Some(&ModelConfig::with_family(model_id.spec().audiocpp_family)),
            None,
        )?;
        let mem_after = current_process_memory().map(|m| m.resident_bytes);
        sender.metric("model.load", t0.elapsed(), Some(model_id.to_string()));
        let now = Instant::now();
        self.slots.push(LoadedSlot {
            id: model_id,
            file_bytes,
            memory_bytes: apply_memory_delta(None, mem_before, mem_after),
            sessions: HashMap::new(),
            model,
            loaded_at: now,
            last_used: now,
        });
        Ok(self.slots.len() - 1)
    }

    fn with_session<T>(
        &mut self,
        slot_idx: usize,
        key: SessionKey,
        sender: &EventSender,
        f: impl FnOnce(&mut Session) -> Result<T, Box<dyn std::error::Error>>,
    ) -> Result<T, Box<dyn std::error::Error>> {
        let threads = self.threads;
        let slot = &mut self.slots[slot_idx];
        slot.last_used = Instant::now();
        let mem_before = current_process_memory().map(|m| m.resident_bytes);
        if !slot.sessions.contains_key(&key) {
            sender.spinner(&format!(
                "Initializing {} ({}/{})...",
                slot.id,
                key.backend.as_str(),
                key.mode
            ));
            let t0 = Instant::now();
            let session = build_session(&slot.model, slot.id, key, threads)?;
            let info = session_info(key, &session);
            sender.metric(
                "session.init",
                t0.elapsed(),
                Some(format!("{}/{}", key.backend.as_str(), key.mode)),
            );
            slot.sessions.insert(key, CachedSession { session, info });
        } else {
            sender.metric("session.init", Duration::ZERO, Some("cache hit".into()));
        }
        let res = f(&mut slot.sessions.get_mut(&key).unwrap().session);
        slot.last_used = Instant::now();
        if res.is_err() {
            // Drop a failed session so the next request starts from clean backend state
            // without reloading the model weights.
            slot.sessions.remove(&key);
        }
        let mem_after = current_process_memory().map(|m| m.resident_bytes);
        slot.memory_bytes = apply_memory_delta(slot.memory_bytes, mem_before, mem_after);
        res
    }
}

fn default_threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8) as i32)
        .unwrap_or(4)
}

fn ensure_downloaded(
    manager: &ModelManager,
    model_id: ModelId,
    sender: &EventSender,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let spec = model_id.spec();
    let label = format!("Downloading {}", spec.display_name);
    let needed_download = !manager.is_installed(model_id);
    if needed_download {
        sender.spinner(&label);
    }
    let t0 = Instant::now();
    let last_tick = AtomicU64::new(0);
    let progress_sender = sender.clone();
    let path = manager.download(model_id, move |p| {
        let tick = t0.elapsed().as_millis() as u64 / 50;
        let is_edge =
            p.downloaded_bytes == 0 || (p.total_bytes > 0 && p.downloaded_bytes >= p.total_bytes);
        if is_edge || tick > last_tick.fetch_max(tick, Ordering::Relaxed) {
            progress_sender.progress(
                &label,
                ProgressKind::Bytes {
                    current: p.downloaded_bytes,
                    total: (p.total_bytes > 0).then_some(p.total_bytes),
                },
            );
        }
    })?;
    if needed_download {
        sender.metric("model.download", t0.elapsed(), Some(model_id.to_string()));
    }
    Ok(path)
}

fn build_session(
    model: &Model,
    model_id: ModelId,
    key: SessionKey,
    threads: i32,
) -> Result<Session, audiocpp::Error> {
    let mut builder = model
        .session(key.task, key.mode)
        .backend(key.backend.as_str())
        .threads(threads);
    if key.low_mem {
        match model_id {
            ModelId::StableAudio3Small | ModelId::StableAudio3Medium => {
                builder = builder.option("stable_audio.mem_saver", "true");
            }
            ModelId::AceStep15Turbo => {
                builder = builder.option("ace_step.mem_saver", "true");
            }
            ModelId::AceMusicV1Flash => {
                let level = if key.mode == "offline" { "2" } else { "1" };
                builder = builder.option("ace_music.mem_saver_level", level);
            }
            ModelId::SamAudioSmall | ModelId::SamAudioBase | ModelId::SamAudioLarge => {
                builder = builder.option("sam_audio.memory_bounded", "true");
            }
            _ => {}
        }
    }
    builder.build()
}

fn session_info(key: SessionKey, session: &Session) -> LoadedSessionInfo {
    match session.backend() {
        Ok(info) => {
            let backend = if info.backend.is_empty() {
                key.backend.as_str().to_string()
            } else {
                info.backend
            };
            let device = (!info.device_name.is_empty()
                && !info.device_name.eq_ignore_ascii_case(&backend))
            .then_some(info.device_name);
            LoadedSessionInfo {
                task: key.task.to_string(),
                mode: key.mode.to_string(),
                backend,
                device,
                low_mem: key.low_mem,
            }
        }
        Err(_) => LoadedSessionInfo {
            task: key.task.to_string(),
            mode: key.mode.to_string(),
            backend: key.backend.as_str().to_string(),
            device: None,
            low_mem: key.low_mem,
        },
    }
}

fn find_named_audio<'a>(
    result: &'a AudioResult,
    id: &str,
) -> Result<Option<AudioView<'a>>, audiocpp::Error> {
    for i in 0..result.named_audio_count() {
        let named = result.named_audio(i)?;
        if named.id == id {
            return Ok(Some(named.audio));
        }
    }
    Ok(None)
}

struct StreamState {
    sender: EventSender,
    label: String,
    target_ms: u64,
    started: Instant,
    chunks: usize,
    frames: u64,
    format: Option<(u32, u16)>,
    ttfa: Option<Duration>,
    closed: bool,
}

impl StreamState {
    fn handle_audio(&mut self, audio: AudioView<'_>) {
        if self.closed || audio.samples.is_empty() {
            return;
        }
        if self.ttfa.is_none() {
            self.ttfa = Some(self.started.elapsed());
        }
        let sr = audio.sample_rate as u32;
        self.format = Some((sr, audio.channels as u16));
        self.chunks += 1;
        if self.sender.send_audio(audio, false) {
            self.frames += audio.frames as u64;
            if sr > 0 {
                let emitted_ms = self.frames * 1000 / sr as u64;
                self.sender.progress(
                    &self.label,
                    ProgressKind::AudioMs {
                        current: emitted_ms,
                        total: self.target_ms,
                    },
                );
            }
        } else {
            self.closed = true;
        }
    }

    fn handle_event(&mut self, ev: &Event) {
        if self.closed {
            return;
        }
        if let Some(res) = ev.as_result() {
            if let Ok(audio) = res.audio() {
                self.handle_audio(audio);
            }
        }
    }
}

fn execute_stream(
    session: &mut Session,
    output_kind: StreamOutputKind,
    req: &Request,
    sender: &EventSender,
    label: String,
    target_ms: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    sender.progress(
        &label,
        ProgressKind::AudioMs {
            current: 0,
            total: target_ms,
        },
    );
    session.prepare(req)?;
    let started = Instant::now();
    let mut state = StreamState {
        sender: sender.clone(),
        label,
        target_ms,
        started,
        chunks: 0,
        frames: 0,
        format: None,
        ttfa: None,
        closed: false,
    };

    let final_res = match output_kind {
        StreamOutputKind::FinalResult => {
            let shared = Arc::new(Mutex::new(state));
            let state_cb = Arc::clone(&shared);
            session.set_event_callback(move |ev| {
                state_cb.lock().unwrap().handle_event(ev);
            })?;
            let start_res = session.stream_start(Some(req));
            let finish_res = match start_res {
                Ok(()) => session.stream_finish(),
                Err(err) => {
                    let _ = session.clear_event_callback();
                    return Err(err.into());
                }
            };
            let _ = session.clear_event_callback();
            state = Arc::try_unwrap(shared)
                .unwrap_or_else(|_| panic!("stream callback still held"))
                .into_inner()
                .unwrap();
            finish_res?
        }
        StreamOutputKind::PullEvents => {
            session.stream_start(Some(req))?;
            while let Some(ev) = session.stream_next_event()? {
                state.handle_event(&ev);
                if state.closed || ev.is_final() {
                    break;
                }
            }
            if state.closed {
                let _ = session.stream_reset();
                None
            } else {
                session.stream_finish()?
            }
        }
    };

    if state.frames == 0 && !state.closed {
        if let Some(res) = final_res {
            if let Ok(audio) = res.audio() {
                state.handle_audio(audio);
            }
        }
    }

    let elapsed = started.elapsed();
    sender.metric("inference", elapsed, Some("gen/streaming".into()));
    if let Some((sr, ch)) = state.format {
        let secs = state.frames as f64 / sr as f64;
        let ttfa = state.ttfa.unwrap();
        sender.log(&format!(
            "Streamed {secs:.2}s in {} chunks ({sr} Hz, {ch} ch) in {elapsed:.2?} (first audio in {ttfa:.2?})",
            state.chunks
        ));
    }
    Ok(())
}
