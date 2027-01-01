use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};

use crate::model_manager::ModelId;

const DEFAULT_OUTPUT: &str = "musicgpt-generated.wav";

/// Compute backend passed to `audio.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum Backend {
    #[default]
    Best,
    Cpu,
    Metal,
    Cuda,
    Vulkan,
}

impl Backend {
    /// Backend identifier expected by `audio.cpp`'s `BackendConfig`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Backend::Best => "best",
            Backend::Cpu => "cpu",
            Backend::Metal => "metal",
            Backend::Cuda => "cuda",
            Backend::Vulkan => "vulkan",
        }
    }
}

/// Resolved destination for generated WAV audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputTarget {
    Stdout,
    File(PathBuf),
}

/// Resolved source for an optional `--audio` conditioning input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioInput {
    Stdin,
    File(PathBuf),
}

/// Generate music locally from text and audio prompts using `audio.cpp`.
#[derive(Debug, Clone, Parser)]
#[command(name = "musicgpt", version, about)]
pub struct Args {
    /// Text prompt describing the music to generate.
    pub prompt: String,

    /// Model to use for generation.
    #[arg(short, long, value_enum, default_value_t = ModelId::StableAudio3Small)]
    pub model: ModelId,

    /// Duration of generated audio in seconds.
    #[arg(short, long, default_value_t = 10.0, value_parser = parse_positive_secs)]
    pub secs: f32,

    /// Output `.wav` path, or `-` to write WAV bytes to stdout.
    /// Defaults to stdout when piped, otherwise `musicgpt-generated.wav`.
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Input `.wav` file for audio-conditioned generation, or `-` to read from stdin.
    #[arg(short, long)]
    pub audio: Option<PathBuf>,

    /// How strongly to depart from `--audio` (`0.0` stays close, `1.0` ignores input).
    #[arg(long, default_value_t = 0.5, value_parser = parse_strength)]
    pub strength: f32,

    /// Optional random seed for reproducible generation.
    #[arg(long)]
    pub seed: Option<u32>,

    /// Inference compute backend.
    #[arg(long, value_enum, default_value_t = Backend::Best)]
    pub backend: Backend,

    /// Print `audio.cpp` runtime logs to stderr.
    #[arg(short, long)]
    pub verbose: bool,
}

impl Args {
    /// Resolves where to write the generated WAV using the current process's stdout TTY state.
    pub fn output_target(&self) -> OutputTarget {
        self.resolve_output_target(std::io::stdout().is_terminal())
    }

    /// Resolves the output destination given whether stdout is attached to a terminal.
    pub fn resolve_output_target(&self, stdout_is_tty: bool) -> OutputTarget {
        match self.output.as_deref() {
            Some(p) if p == Path::new("-") => OutputTarget::Stdout,
            Some(p) => OutputTarget::File(p.to_path_buf()),
            None if !stdout_is_tty => OutputTarget::Stdout,
            None => OutputTarget::File(PathBuf::from(DEFAULT_OUTPUT)),
        }
    }

    /// Resolves the optional `--audio` input into stdin or a file path.
    pub fn audio_input(&self) -> Option<AudioInput> {
        self.audio.as_deref().map(|p| {
            if p == Path::new("-") {
                AudioInput::Stdin
            } else {
                AudioInput::File(p.to_path_buf())
            }
        })
    }
}

fn parse_positive_secs(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid duration '{s}'"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err("duration must be greater than 0".to_string());
    }
    Ok(v)
}

fn parse_strength(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid strength '{s}'"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err("strength must be between 0.0 and 1.0".to_string());
    }
    Ok(v)
}
