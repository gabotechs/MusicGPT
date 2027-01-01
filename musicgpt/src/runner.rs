use std::fs::File;
use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use audiocpp::AudioView;
use dialoguer::Select;

use crate::cli::{
    Args, AskArgs, AudioInput, Command, DaemonAction, ExtractArgs, ModelsAction, OutputTarget,
};
use crate::config::{self, Config};
use crate::daemon::{
    is_daemon_locked, run_daemon, spawn_background_daemon, state_path_for, wait_for_daemon,
    AskParams, AudioSource, DaemonClient, DaemonConfig, DaemonError, ExtractParams, GenerateParams,
};
use crate::model_manager::{ModelId, ModelKind, ModelManager};
use crate::report::{
    format_bytes, format_keep_alive, format_memory_summary, AskOutcome, DaemonStartedOutcome,
    DaemonStatusOutcome, DaemonStoppedOutcome, DaemonUnloadedOutcome, ExtractOutcome,
    GenerateOutcome, LoadedModelMetric, LoadedSessionMetric, ModelDefaultOutcome,
    ModelsListedOutcome, RunOutcome, RunReport, StageMetric,
};
use crate::wav::{write_wav, StreamingWavWriter, WavError};

/// Executes a parsed [`Args`] CLI invocation and returns structured runtime metrics.
pub fn run(args: &Args) -> Result<RunReport, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let home = config::home_dir(args.home.as_deref())?;
    let state_path = state_path_for(args.home.as_deref(), &home);
    let mut stages = Vec::new();

    let outcome = match &args.command {
        Some(Command::Models { action }) => run_models(&home, action.as_ref(), &mut stages)?,
        Some(Command::Ask(ask)) => run_ask(&home, &state_path, ask, &mut stages)?,
        Some(Command::Extract(extract)) => run_extract(&home, &state_path, extract, &mut stages)?,
        Some(Command::Daemon { action }) => {
            run_daemon_command(&home, &state_path, action.as_ref(), &mut stages)?
        }
        None => run_generate(&home, &state_path, args, &mut stages)?,
    };

    Ok(RunReport {
        duration: started.elapsed(),
        stages,
        outcome,
    })
}

fn push_stage(stages: &mut Vec<StageMetric>, name: &str, started: Instant, detail: Option<String>) {
    stages.push(StageMetric {
        name: name.to_string(),
        duration: started.elapsed(),
        detail,
    });
}

fn run_generate(
    home: &Path,
    state_path: &Path,
    args: &Args,
    stages: &mut Vec<StageMetric>,
) -> Result<RunOutcome, Box<dyn std::error::Error>> {
    let prompt = args.prompt.as_deref().ok_or(
        "a <PROMPT> or subcommand is required (try `musicgpt --help`, `musicgpt ask`, `musicgpt extract`, `musicgpt daemon`, or `musicgpt models`)",
    )?;

    let cfg = Config::load_in(home)?;
    let model_id = cfg.effective_model(args.model);
    model_id.validate_kind(ModelKind::Generate)?;

    let audio = args
        .audio_input()
        .map(audio_source_from_input)
        .transpose()?;
    let params = GenerateParams {
        prompt: prompt.to_string(),
        model: model_id,
        secs: args.secs,
        strength: args.strength,
        lyrics: args.lyrics.clone(),
        seed: args.seed,
        backend: args.backend,
        low_mem: args.low_mem,
        verbose: args.verbose,
        audio,
    };

    let t_conn = Instant::now();
    let (client, daemon_spawned) = DaemonClient::connect_or_spawn(home, state_path)?;
    push_stage(
        stages,
        if daemon_spawned {
            "daemon.spawn"
        } else {
            "daemon.connect"
        },
        t_conn,
        Some(client.base_url().to_string()),
    );

    let mut sink = TargetWavSink::Pending(args.output_target());
    let mut chunks = 0usize;
    let mut stream = client.generate(&params)?;
    for chunk in &mut stream {
        chunks += 1;
        if !sink.write_chunk(chunk?.as_view())? {
            break;
        }
    }
    stages.extend(stream.into_stages());

    let t_out = Instant::now();
    let finished = sink.finish()?;
    push_stage(
        stages,
        "output.write",
        t_out,
        finished.output.as_ref().map(|p| p.display().to_string()),
    );

    Ok(RunOutcome::Generate(GenerateOutcome {
        model: model_id.to_string(),
        output: finished.output,
        chunks,
        frames: finished.frames,
        sample_rate: finished.sample_rate,
        channels: finished.channels,
        daemon_spawned,
    }))
}

fn run_ask(
    home: &Path,
    state_path: &Path,
    ask: &AskArgs,
    stages: &mut Vec<StageMetric>,
) -> Result<RunOutcome, Box<dyn std::error::Error>> {
    let cfg = Config::load_in(home)?;
    let model_id = cfg.effective_ask_model(ask.model);
    model_id.validate_kind(ModelKind::Ask)?;

    let params = AskParams {
        question: ask.question.clone(),
        model: model_id,
        max_tokens: ask.max_tokens,
        seed: ask.seed,
        backend: ask.backend,
        verbose: ask.verbose,
        audio: audio_source_from_input(ask.audio_input())?,
    };

    let t_conn = Instant::now();
    let (client, daemon_spawned) = DaemonClient::connect_or_spawn(home, state_path)?;
    push_stage(
        stages,
        if daemon_spawned {
            "daemon.spawn"
        } else {
            "daemon.connect"
        },
        t_conn,
        Some(client.base_url().to_string()),
    );

    let (answer, worker_stages) = client.ask(&params)?;
    stages.extend(worker_stages);
    println!("{answer}");

    Ok(RunOutcome::Ask(AskOutcome {
        model: model_id.to_string(),
        answer,
        daemon_spawned,
    }))
}

fn run_extract(
    home: &Path,
    state_path: &Path,
    extract: &ExtractArgs,
    stages: &mut Vec<StageMetric>,
) -> Result<RunOutcome, Box<dyn std::error::Error>> {
    let cfg = Config::load_in(home)?;
    let model_id = cfg.effective_extract_model(extract.model);
    model_id.validate_kind(ModelKind::Extract)?;

    let params = ExtractParams {
        prompt: extract.prompt.clone(),
        model: model_id,
        want_residual: extract.residual.is_some(),
        start: extract.start,
        end: extract.end,
        anchors: extract.anchors.clone(),
        steps: extract.steps,
        seed: extract.seed,
        backend: extract.backend,
        low_mem: extract.low_mem,
        verbose: extract.verbose,
        audio: audio_source_from_input(extract.audio_input())?,
    };

    let t_conn = Instant::now();
    let (client, daemon_spawned) = DaemonClient::connect_or_spawn(home, state_path)?;
    push_stage(
        stages,
        if daemon_spawned {
            "daemon.spawn"
        } else {
            "daemon.connect"
        },
        t_conn,
        Some(client.base_url().to_string()),
    );

    let (output, worker_stages) = client.extract(&params)?;
    stages.extend(worker_stages);

    let t_out = Instant::now();
    let output_path = match extract.output_target() {
        OutputTarget::Stdout => {
            if let Err(err) = write_wav(io::stdout(), output.target.as_view()) {
                if !is_broken_pipe(&err) {
                    return Err(err.into());
                }
            }
            None
        }
        OutputTarget::File(path) => {
            write_wav(File::create(&path)?, output.target.as_view())?;
            eprintln!("Wrote {}", path.display());
            Some(path)
        }
    };
    let residual_path = if let (Some(path), Some(residual)) = (&extract.residual, &output.residual)
    {
        write_wav(File::create(path)?, residual.as_view())?;
        eprintln!("Wrote residual {}", path.display());
        Some(path.clone())
    } else {
        None
    };
    push_stage(
        stages,
        "output.write",
        t_out,
        output_path.as_ref().map(|p| p.display().to_string()),
    );

    Ok(RunOutcome::Extract(ExtractOutcome {
        model: model_id.to_string(),
        output: output_path,
        residual: residual_path,
        frames: output.target.frames() as u64,
        sample_rate: output.target.sample_rate,
        channels: output.target.channels,
        daemon_spawned,
    }))
}

fn run_daemon_command(
    home: &Path,
    state_path: &Path,
    action: Option<&DaemonAction>,
    stages: &mut Vec<StageMetric>,
) -> Result<RunOutcome, Box<dyn std::error::Error>> {
    match action {
        None | Some(DaemonAction::Status) => {
            let t0 = Instant::now();
            match DaemonClient::connect(state_path) {
                Ok(client) => {
                    let status = client.status()?;
                    push_stage(stages, "daemon.status", t0, Some(status.addr.clone()));
                    println!(
                        "Daemon running (pid {}, uptime {}s, addr {})",
                        status.pid, status.uptime_secs, status.addr
                    );
                    if let Some(mem) = status.memory_bytes {
                        println!(
                            "  Memory:     {}",
                            format_memory_summary(mem, status.peak_memory_bytes)
                        );
                    }
                    let mut policy =
                        format!("keep-alive: {}", format_keep_alive(status.keep_alive_secs));
                    if let Some(idle_exit) = status.idle_exit_secs {
                        policy.push_str(&format!(", idle-exit: {idle_exit}s"));
                    }
                    println!(
                        "  Slots:      {}/{} models loaded ({policy})",
                        status.loaded_models.len(),
                        status.max_loaded_models,
                    );
                    if let Some(busy) = status.busy_model {
                        println!("  Active job: {busy}");
                    }
                    let loaded_models: Vec<LoadedModelMetric> = status
                        .loaded_models
                        .into_iter()
                        .map(|m| LoadedModelMetric {
                            model: m.model.to_string(),
                            file_bytes: m.file_bytes,
                            memory_bytes: m.memory_bytes,
                            sessions: m
                                .sessions
                                .into_iter()
                                .map(|s| LoadedSessionMetric {
                                    task: s.task,
                                    mode: s.mode,
                                    backend: s.backend,
                                    device: s.device,
                                    low_mem: s.low_mem,
                                })
                                .collect(),
                            loaded_secs: m.loaded_secs,
                            idle_secs: m.idle_secs,
                            expires_in_secs: m.expires_in_secs,
                        })
                        .collect();
                    if loaded_models.is_empty() {
                        println!("  Loaded:     (none)");
                    } else {
                        println!("  Loaded:");
                        for m in &loaded_models {
                            let mut parts = Vec::new();
                            if let Some(mem) = m.memory_bytes {
                                parts.push(format!("{} RAM", format_bytes(mem)));
                            }
                            parts.push(format!("{} file", format_bytes(m.file_bytes)));
                            parts.push(format!("loaded {}s", m.loaded_secs));
                            parts.push(format!("idle {}s", m.idle_secs));
                            if let Some(rem) = m.expires_in_secs {
                                parts.push(format!("expires in {rem}s"));
                            }
                            println!("    - {} ({})", m.model, parts.join(", "));
                            for s in &m.sessions {
                                println!("        session: {s}");
                            }
                        }
                    }
                    Ok(RunOutcome::DaemonStatus(DaemonStatusOutcome {
                        running: true,
                        pid: Some(status.pid),
                        addr: Some(status.addr),
                        memory_bytes: status.memory_bytes,
                        peak_memory_bytes: status.peak_memory_bytes,
                        max_loaded_models: Some(status.max_loaded_models),
                        keep_alive_secs: status.keep_alive_secs,
                        idle_exit_secs: status.idle_exit_secs,
                        busy_model: status.busy_model.map(|m| m.to_string()),
                        loaded_models,
                    }))
                }
                Err(DaemonError::NotRunning(_)) => {
                    push_stage(stages, "daemon.status", t0, Some("not running".into()));
                    println!("Daemon not running ({})", state_path.display());
                    Ok(RunOutcome::DaemonStatus(DaemonStatusOutcome {
                        running: false,
                        pid: None,
                        addr: None,
                        memory_bytes: None,
                        peak_memory_bytes: None,
                        max_loaded_models: None,
                        keep_alive_secs: None,
                        idle_exit_secs: None,
                        busy_model: None,
                        loaded_models: Vec::new(),
                    }))
                }
                Err(err) => Err(err.into()),
            }
        }
        Some(DaemonAction::Start {
            foreground,
            listen,
            keep_alive,
            max_models,
            idle_exit,
            verbose,
        }) => {
            let t0 = Instant::now();
            let cfg = DaemonConfig {
                home_dir: home.to_path_buf(),
                state_path: state_path.to_path_buf(),
                listen_addr: listen.clone(),
                max_loaded_models: *max_models,
                keep_alive: (*keep_alive > 0).then(|| Duration::from_secs(*keep_alive)),
                idle_exit: idle_exit.map(Duration::from_secs),
                verbose: *verbose,
            };
            if *foreground {
                let final_status = run_daemon(cfg)?;
                push_stage(stages, "daemon.serve", t0, Some(final_status.addr.clone()));
                Ok(RunOutcome::DaemonStarted(DaemonStartedOutcome {
                    foreground: true,
                    pid: final_status.pid,
                    addr: final_status.addr,
                    max_loaded_models: final_status.max_loaded_models,
                    keep_alive_secs: final_status.keep_alive_secs,
                }))
            } else {
                if let Ok(existing) = DaemonClient::connect(state_path) {
                    let addr = existing
                        .status()
                        .map(|s| s.addr)
                        .unwrap_or_else(|_| state_path.display().to_string());
                    return Err(DaemonError::AlreadyRunning(addr).into());
                }
                if is_daemon_locked(state_path) {
                    return Err(
                        DaemonError::AlreadyRunning(state_path.display().to_string()).into(),
                    );
                }
                spawn_background_daemon(&cfg)?;
                let status = wait_for_daemon(state_path, Duration::from_secs(5))?.status()?;
                push_stage(stages, "daemon.start", t0, Some(status.addr.clone()));
                println!(
                    "Daemon started (pid {}, addr {}, max-models {}, keep-alive {})",
                    status.pid,
                    status.addr,
                    status.max_loaded_models,
                    format_keep_alive(status.keep_alive_secs)
                );
                Ok(RunOutcome::DaemonStarted(DaemonStartedOutcome {
                    foreground: false,
                    pid: status.pid,
                    addr: status.addr,
                    max_loaded_models: status.max_loaded_models,
                    keep_alive_secs: status.keep_alive_secs,
                }))
            }
        }
        Some(DaemonAction::Unload { model }) => {
            let t0 = Instant::now();
            let count = DaemonClient::connect(state_path)?.unload(*model)?;
            push_stage(stages, "daemon.unload", t0, model.map(|m| m.to_string()));
            if count == 0 {
                println!("No matching models were loaded.");
            } else {
                println!(
                    "Unloaded {count} model{}.",
                    if count == 1 { "" } else { "s" }
                );
            }
            Ok(RunOutcome::DaemonUnloaded(DaemonUnloadedOutcome { count }))
        }
        Some(DaemonAction::Stop) => {
            let t0 = Instant::now();
            if DaemonClient::stop(state_path)? {
                push_stage(stages, "daemon.stop", t0, Some("stopped".into()));
                println!("Daemon stopped.");
                Ok(RunOutcome::DaemonStopped(DaemonStoppedOutcome {
                    was_running: true,
                }))
            } else {
                push_stage(stages, "daemon.stop", t0, Some("not running".into()));
                println!("Daemon is not running.");
                Ok(RunOutcome::DaemonStopped(DaemonStoppedOutcome {
                    was_running: false,
                }))
            }
        }
    }
}

fn run_models(
    home: &Path,
    action: Option<&ModelsAction>,
    stages: &mut Vec<StageMetric>,
) -> Result<RunOutcome, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let mut cfg = Config::load_in(home)?;
    let manager = ModelManager::in_home(home)?;
    let default_gen = cfg.effective_model(None);
    let default_ask = cfg.effective_ask_model(None);
    let default_extract = cfg.effective_extract_model(None);

    match action {
        None | Some(ModelsAction::List) => {
            println!(
                "Models ({}, config: {}):\n",
                manager.models_dir().display(),
                Config::path_in(home).display()
            );
            for (heading, kind, default_id) in [
                ("Music generation:", ModelKind::Generate, default_gen),
                ("Audio Q&A (`musicgpt ask`):", ModelKind::Ask, default_ask),
                (
                    "Audio extraction (`musicgpt extract`):",
                    ModelKind::Extract,
                    default_extract,
                ),
            ] {
                println!("{heading}");
                for &id in ModelId::ALL.iter().filter(|id| id.spec().kind == kind) {
                    let spec = id.spec();
                    let marker = if id == default_id { "*" } else { " " };
                    let size_gb = spec.approx_bytes as f64 / 1e9;
                    let mut tags = Vec::new();
                    if id == default_id {
                        tags.push("default");
                    }
                    if manager.is_installed(id) {
                        tags.push("installed");
                    }
                    let tag_str = if tags.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", tags.join(", "))
                    };
                    println!("{marker} {:<22} [{size_gb:.1} GB]{tag_str}", spec.slug);
                    println!("    {}", spec.description);
                    println!("    Capabilities: {}", spec.capabilities.join(", "));
                    println!("    Example:      {}\n", spec.example);
                }
            }
            println!("Set default: musicgpt models default [MODEL]");
            push_stage(stages, "models.list", t0, None);
            Ok(RunOutcome::ModelsListed(ModelsListedOutcome {
                models: ModelId::ALL.iter().map(|id| id.to_string()).collect(),
                default_generate: default_gen.to_string(),
                default_ask: default_ask.to_string(),
                default_extract: default_extract.to_string(),
            }))
        }
        Some(ModelsAction::Default { model: Some(id) }) => {
            set_default_model(home, &mut cfg, *id)?;
            push_stage(stages, "models.default", t0, Some(id.to_string()));
            Ok(RunOutcome::ModelDefault(ModelDefaultOutcome {
                model: id.to_string(),
                saved: true,
            }))
        }
        Some(ModelsAction::Default { model: None }) => {
            if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
                println!("{default_gen}");
                push_stage(stages, "models.default", t0, Some(default_gen.to_string()));
                return Ok(RunOutcome::ModelDefault(ModelDefaultOutcome {
                    model: default_gen.to_string(),
                    saved: false,
                }));
            }
            let items: Vec<String> = ModelId::ALL
                .iter()
                .map(|&id| {
                    let s = id.spec();
                    let size_gb = s.approx_bytes as f64 / 1e9;
                    let installed = if manager.is_installed(id) {
                        ", installed"
                    } else {
                        ""
                    };
                    let role = match s.kind {
                        ModelKind::Generate => "gen",
                        ModelKind::Ask => "ask",
                        ModelKind::Extract => "extract",
                    };
                    format!(
                        "[{role}] {:<22} [{size_gb:.1} GB{installed}] — {}",
                        s.slug, s.description
                    )
                })
                .collect();
            let default_idx = ModelId::ALL
                .iter()
                .position(|&id| id == default_gen)
                .unwrap_or(0);
            let picked = Select::new()
                .with_prompt("Select default model")
                .items(&items)
                .default(default_idx)
                .interact()?;
            let id = ModelId::ALL[picked];
            set_default_model(home, &mut cfg, id)?;
            push_stage(stages, "models.default", t0, Some(id.to_string()));
            Ok(RunOutcome::ModelDefault(ModelDefaultOutcome {
                model: id.to_string(),
                saved: true,
            }))
        }
    }
}

fn set_default_model(
    home: &Path,
    cfg: &mut Config,
    id: ModelId,
) -> Result<(), Box<dyn std::error::Error>> {
    let label = match id.spec().kind {
        ModelKind::Generate => {
            cfg.default_model = Some(id);
            "Default generation model"
        }
        ModelKind::Ask => {
            cfg.default_ask_model = Some(id);
            "Default ask model"
        }
        ModelKind::Extract => {
            cfg.default_extract_model = Some(id);
            "Default extract model"
        }
    };
    cfg.save_in(home)?;
    println!("{label} set to {id} ({})", Config::path_in(home).display());
    Ok(())
}

fn audio_source_from_input(input: AudioInput) -> Result<AudioSource, io::Error> {
    match input {
        AudioInput::Stdin => {
            let mut buf = Vec::new();
            io::stdin().lock().read_to_end(&mut buf)?;
            Ok(AudioSource::wav_bytes(&buf))
        }
        AudioInput::File(path) => Ok(AudioSource::Path {
            path: std::fs::canonicalize(path)?,
        }),
    }
}

/// Lazily opens the destination WAV file on the first received chunk so failed runs
/// never leave empty `.wav` files behind, while preserving streaming stdout pipes.
enum TargetWavSink {
    Pending(OutputTarget),
    Stdout(StreamingWavWriter<io::Stdout>),
    File(PathBuf, StreamingWavWriter<File>),
}

struct FinishedWav {
    output: Option<PathBuf>,
    frames: u64,
    sample_rate: u32,
    channels: u16,
}

impl TargetWavSink {
    fn finish(self) -> Result<FinishedWav, Box<dyn std::error::Error>> {
        match self {
            Self::Pending(_) => Ok(FinishedWav {
                output: None,
                frames: 0,
                sample_rate: 0,
                channels: 0,
            }),
            Self::Stdout(wav) => {
                let frames = wav.frames_written();
                let (sample_rate, channels) = wav.format().unwrap_or((0, 0));
                if let Err(err) = wav.finish_stream() {
                    if !is_broken_pipe(&err) {
                        return Err(err.into());
                    }
                }
                Ok(FinishedWav {
                    output: None,
                    frames,
                    sample_rate,
                    channels,
                })
            }
            Self::File(path, wav) => {
                let frames = wav.frames_written();
                let (sample_rate, channels) = wav.format().unwrap_or((0, 0));
                wav.finish_seekable()?;
                eprintln!("Wrote {}", path.display());
                Ok(FinishedWav {
                    output: Some(path),
                    frames,
                    sample_rate,
                    channels,
                })
            }
        }
    }

    fn write_chunk(&mut self, audio: AudioView<'_>) -> io::Result<bool> {
        if let Self::Pending(target) = self {
            *self = match target {
                OutputTarget::Stdout => Self::Stdout(StreamingWavWriter::new(io::stdout())),
                OutputTarget::File(path) => {
                    let file = File::create(&*path)?;
                    Self::File(path.clone(), StreamingWavWriter::new(file))
                }
            };
        }
        let res = match self {
            Self::Stdout(wav) => wav.write_chunk(audio),
            Self::File(_, wav) => wav.write_chunk(audio),
            Self::Pending(_) => unreachable!(),
        };
        match res {
            Ok(()) => Ok(true),
            Err(err) if is_broken_pipe(&err) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }
}

fn is_broken_pipe(err: &WavError) -> bool {
    matches!(err, WavError::Io(io_err) if io_err.kind() == io::ErrorKind::BrokenPipe)
}
