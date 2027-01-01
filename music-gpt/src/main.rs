use std::fs::File;
use std::io::{self, BufReader};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use audiocpp::{ModelConfig, Registry, Request};
use clap::Parser;
use music_gpt::cli::{Args, AudioInput, OutputTarget};
use music_gpt::model_manager::{ModelId, ModelManager};
use music_gpt::wav::{read_wav, write_wav};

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
    let mut session = model
        .session("gen", "offline")
        .backend(args.backend.as_str())
        .threads(threads)
        .build()?;

    let mut req = Request::new();
    req.set_text(&args.prompt, Some("en"))?
        .set_option("duration_sec", &args.secs.to_string())?;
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
            ModelId::StableAudio3Small => {
                req.set_option("audio_input_kind", "init_audio")?
                    .set_option("init_noise_level", &args.strength.to_string())?;
            }
            ModelId::AceStep15Turbo => {
                req.set_option("route", "cover")?;
            }
            ModelId::MagentaRt2Small => {}
        }
    }

    let t0 = Instant::now();
    let result = session.run(&req)?;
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
