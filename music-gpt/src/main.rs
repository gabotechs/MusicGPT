use std::fs::File;
use std::io::{self, BufReader, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use audiocpp::{
    AudioResult, AudioView, Event, Model, ModelConfig, Registry, Request, Session, Status,
    StreamInputKind, StreamOutputKind,
};
use clap::Parser;
use dialoguer::Select;
use music_gpt::cli::{
    Args, AskArgs, AudioInput, Command, ExtractArgs, ModelsAction, OutputTarget, TimeAnchor,
};
use music_gpt::config::Config;
use music_gpt::model_manager::{ModelId, ModelKind, ModelManager};
use music_gpt::wav::{read_wav, write_wav, AudioBuffer, StreamingWavWriter, WavError};

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    match &args.command {
        Some(Command::Models { action }) => return run_models(action.as_ref()),
        Some(Command::Ask(ask)) => return run_ask(ask),
        Some(Command::Extract(extract)) => return run_extract(extract),
        None => {}
    }

    let prompt = args.prompt.as_deref().ok_or(
        "a <PROMPT> or subcommand is required (try `musicgpt --help`, `musicgpt ask`, `musicgpt extract`, or `musicgpt models`)",
    )?;

    let config = Config::load()?;
    let model_id = config.effective_model(args.model);
    match model_id.spec().kind {
        ModelKind::Generate => {}
        ModelKind::Ask => {
            return Err(format!(
                "'{model_id}' is an audio Q&A model; use `musicgpt ask <audio> <question> --model {model_id}`"
            )
            .into());
        }
        ModelKind::Extract => {
            return Err(format!(
                "'{model_id}' is an audio extraction model; use `musicgpt extract <audio> <prompt> --model {model_id}`"
            )
            .into());
        }
    }

    configure_logging(args.verbose);
    let manager = ModelManager::new()?;
    let model_path = ensure_downloaded(&manager, model_id)?;

    let threads = default_threads();
    let mut registry = Registry::new()?;
    let model = registry.load_model(
        &model_path,
        Some(&ModelConfig::with_family(model_id.spec().audiocpp_family)),
        None,
    )?;

    let mut req = Request::new();
    req.set_text(prompt, None)?
        .set_option("duration_sec", &args.secs.to_string())?;
    if let Some(lyrics) = args.lyrics.as_deref() {
        req.set_option("lyrics", lyrics)?;
    }
    if let Some(seed) = args.seed {
        req.set_option("seed", &seed.to_string())?;
    }
    if let Some(audio_input) = args.audio_input() {
        let buf = load_audio_input(audio_input)?;
        req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?;
        match model_id {
            ModelId::StableAudio3Small | ModelId::StableAudio3Medium => {
                req.set_option("audio_input_kind", "init_audio")?
                    .set_option("init_noise_level", &args.strength.to_string())?;
            }
            ModelId::AceStep15Turbo => {
                req.set_option("route", "cover")?;
            }
            _ => {}
        }
    }

    if model.supports("gen", "streaming") {
        if model_id == ModelId::AceMusicV1Flash {
            req.set_option("stream_chunk_policy", "grow")?;
        }
        run_streaming(&model, model_id, args, threads, &req)
    } else {
        run_offline(&model, model_id, args, threads, &req)
    }
}

fn run_ask(ask: &AskArgs) -> Result<(), Box<dyn std::error::Error>> {
    let config = Config::load()?;
    let model_id = config.effective_ask_model(ask.model);
    if model_id.spec().kind != ModelKind::Ask {
        return Err(format!(
            "'{model_id}' is not an audio Q&A model; use `audio-flamingo-next` or `music-flamingo-2601` with `musicgpt ask`"
        )
        .into());
    }

    configure_logging(ask.verbose);
    let manager = ModelManager::new()?;
    let model_path = ensure_downloaded(&manager, model_id)?;
    let buf = load_audio_input(ask.audio_input())?;

    let threads = default_threads();
    let mut registry = Registry::new()?;
    let model = registry.load_model(
        &model_path,
        Some(&ModelConfig::with_family(model_id.spec().audiocpp_family)),
        None,
    )?;
    let mut session = model
        .session("asr", "offline")
        .backend(ask.backend.as_str())
        .threads(threads)
        .build()?;

    let mut req = Request::new();
    req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?
        .set_option("instruct", &ask.question)?;
    if let Some(max_tokens) = ask.max_tokens {
        req.set_option("max_tokens", &max_tokens.to_string())?;
    }
    if let Some(seed) = ask.seed {
        req.set_option("seed", &seed.to_string())?;
    }

    let t0 = Instant::now();
    session.prepare(&req)?;
    let answer = session.run(&req)?.text()?.text;
    eprintln!("Answered in {:.2?}", t0.elapsed());
    println!("{}", answer.trim());
    Ok(())
}

fn run_extract(extract: &ExtractArgs) -> Result<(), Box<dyn std::error::Error>> {
    let config = Config::load()?;
    let model_id = config.effective_extract_model(extract.model);
    if model_id.spec().kind != ModelKind::Extract {
        return Err(format!(
            "'{model_id}' is not an extraction model; use `sam-audio-small`, `sam-audio-base`, or `sam-audio-large` with `musicgpt extract`"
        )
        .into());
    }

    configure_logging(extract.verbose);
    let manager = ModelManager::new()?;
    let model_path = ensure_downloaded(&manager, model_id)?;
    let mut buf = load_audio_input(extract.audio_input())?;
    if extract.start.is_some() || extract.end.is_some() {
        buf = buf.slice(extract.start, extract.end)?;
    }

    let threads = default_threads();
    let mut registry = Registry::new()?;
    let model = registry.load_model(
        &model_path,
        Some(&ModelConfig::with_family(model_id.spec().audiocpp_family)),
        None,
    )?;

    let mut builder = model
        .session("s2s", "offline")
        .backend(extract.backend.as_str())
        .threads(threads);
    if extract.low_mem {
        builder = builder.option("sam_audio.memory_bounded", "true");
    }
    let mut session = builder.build()?;

    let mut req = Request::new();
    req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?
        .set_text(&extract.prompt, None)?;
    if let Some(steps) = extract.steps {
        req.set_option("num_inference_steps", &steps.to_string())?;
    }
    if let Some(seed) = extract.seed {
        req.set_option("seed", &seed.to_string())?;
    }
    if !extract.anchors.is_empty() {
        req.set_option("anchors", &TimeAnchor::to_json(&extract.anchors))?;
    }

    let t0 = Instant::now();
    let result = session.run(&req)?;
    let target = match find_named_audio(&result, "target")? {
        Some(audio) => audio,
        None => result.audio()?,
    };
    eprintln!(
        "Extracted {:.2}s ({} Hz, {} ch) in {:.2?}",
        target.frames as f64 / target.sample_rate as f64,
        target.sample_rate,
        target.channels,
        t0.elapsed()
    );

    write_output_target(extract.output_target(), target)?;

    if let Some(residual_path) = &extract.residual {
        let residual = find_named_audio(&result, "residual")?.ok_or(
            "model did not return a residual audio stream",
        )?;
        write_wav(File::create(residual_path)?, residual)?;
        eprintln!("Wrote residual {}", residual_path.display());
    }
    Ok(())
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

fn write_output_target(
    target: OutputTarget,
    audio: AudioView<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    match target {
        OutputTarget::Stdout => write_wav(io::stdout().lock(), audio)?,
        OutputTarget::File(path) => {
            write_wav(File::create(&path)?, audio)?;
            eprintln!("Wrote {}", path.display());
        }
    }
    Ok(())
}

fn run_models(action: Option<&ModelsAction>) -> Result<(), Box<dyn std::error::Error>> {
    let mut config = Config::load()?;
    let manager = ModelManager::new()?;
    let default_gen = config.effective_model(None);
    let default_ask = config.effective_ask_model(None);
    let default_extract = config.effective_extract_model(None);

    match action {
        None | Some(ModelsAction::List) => {
            println!(
                "Models ({}, config: {}):\n",
                manager.models_dir().display(),
                Config::default_path()?.display()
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
        }
        Some(ModelsAction::Default { model: Some(id) }) => {
            set_default_model(&mut config, *id)?;
        }
        Some(ModelsAction::Default { model: None }) => {
            if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
                println!("{default_gen}");
                return Ok(());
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
            set_default_model(&mut config, ModelId::ALL[picked])?;
        }
    }
    Ok(())
}

fn set_default_model(config: &mut Config, id: ModelId) -> Result<(), Box<dyn std::error::Error>> {
    let label = match id.spec().kind {
        ModelKind::Generate => {
            config.default_model = Some(id);
            "Default generation model"
        }
        ModelKind::Ask => {
            config.default_ask_model = Some(id);
            "Default ask model"
        }
        ModelKind::Extract => {
            config.default_extract_model = Some(id);
            "Default extract model"
        }
    };
    config.save()?;
    println!(
        "{label} set to {id} ({})",
        Config::default_path()?.display()
    );
    Ok(())
}

fn configure_logging(verbose: bool) {
    if verbose {
        audiocpp::set_log_callback(|level, msg| {
            eprintln!("[audiocpp {level:?}] {}", msg.trim_end());
        });
    } else {
        audiocpp::set_log_callback(|_, _| {});
    }
}

fn default_threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8) as i32)
        .unwrap_or(4)
}

fn load_audio_input(input: AudioInput) -> Result<AudioBuffer, Box<dyn std::error::Error>> {
    Ok(match input {
        AudioInput::Stdin => read_wav(io::stdin().lock())?,
        AudioInput::File(path) => read_wav(BufReader::new(File::open(path)?))?,
    })
}

fn ensure_downloaded(
    manager: &ModelManager,
    model_id: ModelId,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let spec = model_id.spec();
    if !manager.is_installed(model_id) {
        eprintln!("Downloading {}...", spec.display_name);
    }
    let last_bucket = AtomicU64::new(0);
    let path = manager.download(model_id, false, move |p| {
        let bucket = p.downloaded_bytes / (100 * 1024 * 1024);
        if bucket > last_bucket.fetch_max(bucket, Ordering::Relaxed) {
            if p.total_bytes > 0 {
                eprintln!(
                    "  {:.0} / {:.0} MB",
                    p.downloaded_bytes as f64 / 1e6,
                    p.total_bytes as f64 / 1e6
                );
            } else {
                eprintln!("  {:.0} MB", p.downloaded_bytes as f64 / 1e6);
            }
        }
    })?;
    Ok(path)
}

fn build_session(
    model: &Model,
    model_id: ModelId,
    args: &Args,
    mode: &str,
    threads: i32,
) -> Result<Session, audiocpp::Error> {
    let mut builder = model
        .session("gen", mode)
        .backend(args.backend.as_str())
        .threads(threads);
    if args.low_mem {
        match model_id {
            ModelId::StableAudio3Small | ModelId::StableAudio3Medium => {
                builder = builder.option("stable_audio.mem_saver", "true");
            }
            ModelId::AceStep15Turbo => {
                builder = builder.option("ace_step.mem_saver", "true");
            }
            ModelId::AceMusicV1Flash => {
                // Level 1 works in both offline and streaming; level 2 enables offline stage release.
                let level = if mode == "offline" { "2" } else { "1" };
                builder = builder.option("ace_music.mem_saver_level", level);
            }
            _ => {}
        }
    }
    builder.build()
}

fn run_offline(
    model: &Model,
    model_id: ModelId,
    args: &Args,
    threads: i32,
    req: &Request,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut session = build_session(model, model_id, args, "offline", threads)?;

    let t0 = Instant::now();
    let result = session.run(req)?;
    let audio = result.audio()?;
    eprintln!(
        "Generated {:.2}s ({} Hz, {} ch) in {:.2?}",
        audio.frames as f64 / audio.sample_rate as f64,
        audio.sample_rate,
        audio.channels,
        t0.elapsed()
    );

    write_output_target(args.output_target(), audio)
}

fn run_streaming(
    model: &Model,
    model_id: ModelId,
    args: &Args,
    threads: i32,
    req: &Request,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut session = build_session(model, model_id, args, "streaming", threads)?;

    let policy = session.stream_policy()?;
    if policy.input != StreamInputKind::None {
        return run_offline(model, model_id, args, threads, req);
    }

    match args.output_target() {
        OutputTarget::Stdout => {
            let (wav, stats) = execute_stream(&mut session, policy.output, req, io::stdout())?;
            let (format, frames) = (wav.format(), wav.frames_written());
            if let Err(err) = wav.finish_stream() {
                if !is_broken_pipe(&err) {
                    return Err(err.into());
                }
            }
            print_stream_stats(format, frames, stats);
        }
        OutputTarget::File(path) => {
            let file = File::create(&path)?;
            let (wav, stats) = execute_stream(&mut session, policy.output, req, file)?;
            let (format, frames) = (wav.format(), wav.frames_written());
            wav.finish_seekable()?;
            print_stream_stats(format, frames, stats);
            eprintln!("Wrote {}", path.display());
        }
    }
    Ok(())
}

struct StreamStats {
    chunks: usize,
    ttfa: Option<Duration>,
    elapsed: Duration,
}

struct StreamSink<W: Write> {
    wav: StreamingWavWriter<W>,
    started: Instant,
    chunks: usize,
    ttfa: Option<Duration>,
    error: Option<WavError>,
    pipe_closed: bool,
}

impl<W: Write> StreamSink<W> {
    fn handle_event(&mut self, ev: &Event) {
        if self.error.is_some() || self.pipe_closed {
            return;
        }
        let Some(res) = ev.as_result() else {
            return;
        };
        match res.audio() {
            Ok(audio) if !audio.samples.is_empty() => {
                if self.ttfa.is_none() {
                    self.ttfa = Some(self.started.elapsed());
                }
                self.chunks += 1;
                if let Err(err) = self.wav.write_chunk(audio) {
                    if is_broken_pipe(&err) {
                        self.pipe_closed = true;
                    } else {
                        self.error = Some(err);
                    }
                }
            }
            Ok(_) => {}
            Err(err) if err.status == Status::ErrNotAvailable => {}
            Err(_) => {}
        }
    }
}

fn execute_stream<W: Write + Send + 'static>(
    session: &mut Session,
    output_kind: StreamOutputKind,
    req: &Request,
    writer: W,
) -> Result<(StreamingWavWriter<W>, StreamStats), Box<dyn std::error::Error>> {
    session.prepare(req)?;
    let started = Instant::now();
    let sink = Arc::new(Mutex::new(StreamSink {
        wav: StreamingWavWriter::new(writer),
        started,
        chunks: 0,
        ttfa: None,
        error: None,
        pipe_closed: false,
    }));

    match output_kind {
        StreamOutputKind::FinalResult => {
            let sink_cb = Arc::clone(&sink);
            session.set_event_callback(move |ev| {
                sink_cb.lock().unwrap().handle_event(ev);
            })?;
            session.stream_start(Some(req))?;
            let final_res = session.stream_finish()?;
            session.clear_event_callback()?;

            let mut guard = sink.lock().unwrap();
            if guard.wav.frames_written() == 0 && guard.error.is_none() && !guard.pipe_closed {
                if let Some(res) = final_res {
                    if let Ok(audio) = res.audio() {
                        guard.wav.write_chunk(audio)?;
                    }
                }
            }
        }
        StreamOutputKind::PullEvents => {
            session.stream_start(Some(req))?;
            while let Some(ev) = session.stream_next_event()? {
                let mut guard = sink.lock().unwrap();
                guard.handle_event(&ev);
                if guard.pipe_closed || guard.error.is_some() || ev.is_final() {
                    break;
                }
            }
            let pipe_closed = sink.lock().unwrap().pipe_closed;
            if pipe_closed {
                let _ = session.stream_reset();
            } else if let Some(res) = session.stream_finish()? {
                let mut guard = sink.lock().unwrap();
                if guard.wav.frames_written() == 0 {
                    if let Ok(audio) = res.audio() {
                        guard.wav.write_chunk(audio)?;
                    }
                }
            }
        }
        _ => {}
    }

    let elapsed = started.elapsed();
    let state = Arc::try_unwrap(sink)
        .unwrap_or_else(|_| panic!("stream callback still held"))
        .into_inner()
        .unwrap();
    if let Some(err) = state.error {
        return Err(err.into());
    }
    Ok((
        state.wav,
        StreamStats {
            chunks: state.chunks,
            ttfa: state.ttfa,
            elapsed,
        },
    ))
}

fn print_stream_stats(format: Option<(u32, u16)>, frames_written: u64, stats: StreamStats) {
    let Some((sr, ch)) = format else {
        return;
    };
    let secs = frames_written as f64 / sr as f64;
    match stats.ttfa {
        Some(ttfa) => eprintln!(
            "Streamed {secs:.2}s in {} chunks ({sr} Hz, {ch} ch) in {:.2?} (first audio in {ttfa:.2?})",
            stats.chunks, stats.elapsed
        ),
        None => eprintln!(
            "Streamed {secs:.2}s ({sr} Hz, {ch} ch) in {:.2?}",
            stats.elapsed
        ),
    }
}

fn is_broken_pipe(err: &WavError) -> bool {
    matches!(err, WavError::Io(io_err) if io_err.kind() == io::ErrorKind::BrokenPipe)
}
