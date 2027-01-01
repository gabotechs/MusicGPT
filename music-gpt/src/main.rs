use std::fs::File;
use std::io::{self, BufReader, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use audiocpp::{
    Event, Model, ModelConfig, Registry, Request, Session, Status, StreamInputKind,
    StreamOutputKind,
};
use clap::Parser;
use music_gpt::cli::{Args, AudioInput, OutputTarget};
use music_gpt::model_manager::{ModelId, ModelManager};
use music_gpt::wav::{read_wav, write_wav, StreamingWavWriter, WavError};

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
    if args.verbose {
        audiocpp::set_log_callback(|level, msg| {
            eprintln!("[audiocpp {level:?}] {}", msg.trim_end());
        });
    } else {
        audiocpp::set_log_callback(|_, _| {});
    }

    let manager = ModelManager::new()?;
    let spec = args.model.spec();
    if !manager.is_installed(args.model) {
        eprintln!("Downloading {}...", spec.display_name);
    }
    let last_bucket = AtomicU64::new(0);
    let model_path = manager.download(args.model, false, move |p| {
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

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8) as i32)
        .unwrap_or(4);
    let mut registry = Registry::new()?;
    let model = registry.load_model(
        &model_path,
        Some(&ModelConfig::with_family(spec.audiocpp_family)),
        None,
    )?;

    let mut req = Request::new();
    req.set_text(&args.prompt, None)?
        .set_option("duration_sec", &args.secs.to_string())?;
    if let Some(lyrics) = args.lyrics.as_deref() {
        req.set_option("lyrics", lyrics)?;
    }
    if let Some(seed) = args.seed {
        req.set_option("seed", &seed.to_string())?;
    }
    if let Some(audio_input) = args.audio_input() {
        let buf = match audio_input {
            AudioInput::Stdin => read_wav(io::stdin().lock())?,
            AudioInput::File(path) => read_wav(BufReader::new(File::open(path)?))?,
        };
        req.set_audio(&buf.samples, buf.sample_rate as i32, buf.channels as i32)?;
        match args.model {
            ModelId::StableAudio3Small | ModelId::StableAudio3Medium => {
                req.set_option("audio_input_kind", "init_audio")?
                    .set_option("init_noise_level", &args.strength.to_string())?;
            }
            ModelId::AceStep15Turbo => {
                req.set_option("route", "cover")?;
            }
            ModelId::MagentaRt2Small | ModelId::MagentaRt2Base | ModelId::AceMusicV1Flash => {}
        }
    }

    if model.supports("gen", "streaming") {
        if args.model == ModelId::AceMusicV1Flash {
            req.set_option("stream_chunk_policy", "grow")?;
        }
        run_streaming(&model, args, threads, &req)
    } else {
        run_offline(&model, args, threads, &req)
    }
}

fn build_session(
    model: &Model,
    args: &Args,
    mode: &str,
    threads: i32,
) -> Result<Session, audiocpp::Error> {
    let mut builder = model
        .session("gen", mode)
        .backend(args.backend.as_str())
        .threads(threads);
    if args.low_mem {
        match args.model {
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
            ModelId::MagentaRt2Small | ModelId::MagentaRt2Base => {}
        }
    }
    builder.build()
}

fn run_offline(
    model: &Model,
    args: &Args,
    threads: i32,
    req: &Request,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut session = build_session(model, args, "offline", threads)?;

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

    match args.output_target() {
        OutputTarget::Stdout => write_wav(io::stdout().lock(), audio)?,
        OutputTarget::File(path) => {
            write_wav(File::create(&path)?, audio)?;
            eprintln!("Wrote {}", path.display());
        }
    }
    Ok(())
}

fn run_streaming(
    model: &Model,
    args: &Args,
    threads: i32,
    req: &Request,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut session = build_session(model, args, "streaming", threads)?;

    let policy = session.stream_policy()?;
    if policy.input != StreamInputKind::None {
        return run_offline(model, args, threads, req);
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
