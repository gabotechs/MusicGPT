use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};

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

/// Top-level subcommands.
#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum Command {
    /// List available models or configure the default model.
    Models {
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
}

/// Subcommands under `musicgpt models`.
#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum ModelsAction {
    /// List all available models with descriptions, capabilities, and sample usage.
    List,
    /// Show, pick interactively, or set the default model in `~/.musicgpt/config.json`.
    Default {
        /// Model to set as default. Omit in an interactive terminal to open a picker.
        #[arg(value_enum)]
        model: Option<ModelId>,
    },
}

/// Generate music locally from text and audio prompts using `audio.cpp`.
#[derive(Debug, Clone, Parser)]
#[command(name = "musicgpt", version, about, args_conflicts_with_subcommands = true)]
pub struct Args {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Text prompt describing the music to generate.
    pub prompt: Option<String>,

    /// Model to use for generation (overrides default in `~/.musicgpt/config.json`).
    #[arg(short, long, value_enum)]
    pub model: Option<ModelId>,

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

    /// Optional vocal lyrics (for vocal models such as `ace-step-1.5-turbo` and `ace-music-v1-flash`).
    #[arg(long)]
    pub lyrics: Option<String>,

    /// Optional random seed for reproducible generation.
    #[arg(long)]
    pub seed: Option<u32>,

    /// Inference compute backend.
    #[arg(long, value_enum, default_value_t = Backend::Best)]
    pub backend: Backend,

    /// Release intermediate buffers between stages to reduce peak RAM/VRAM on larger models.
    #[arg(long)]
    pub low_mem: bool,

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_prompt_with_defaults() {
        let args = Args::try_parse_from(["musicgpt", "lofi hip hop"]).unwrap();

        assert_eq!(args.command, None);
        assert_eq!(args.prompt.as_deref(), Some("lofi hip hop"));
        assert_eq!(args.model, None);
        assert_eq!(args.secs, 10.0);
        assert_eq!(args.strength, 0.5);
        assert_eq!(args.lyrics, None);
        assert_eq!(args.seed, None);
        assert_eq!(args.backend, Backend::Best);
        assert!(!args.low_mem);
        assert!(!args.verbose);
        assert_eq!(args.audio_input(), None);
    }

    #[test]
    fn parses_all_model_slugs_and_flags() {
        for &id in ModelId::ALL {
            let slug = id.to_string();
            let args = Args::try_parse_from([
                "musicgpt",
                "liquid dnb",
                "--model",
                &slug,
                "--secs",
                "45.5",
                "--output",
                "out.wav",
                "--audio",
                "in.wav",
                "--strength",
                "0.75",
                "--lyrics",
                "hello world",
                "--seed",
                "42",
                "--backend",
                "metal",
                "--low-mem",
                "--verbose",
            ])
            .unwrap();

            assert_eq!(args.model, Some(id));
            assert_eq!(args.secs, 45.5);
            assert_eq!(
                args.audio_input(),
                Some(AudioInput::File(PathBuf::from("in.wav")))
            );
            assert_eq!(args.strength, 0.75);
            assert_eq!(args.lyrics.as_deref(), Some("hello world"));
            assert_eq!(args.seed, Some(42));
            assert_eq!(args.backend, Backend::Metal);
            assert!(args.low_mem);
            assert!(args.verbose);
        }
    }

    #[test]
    fn parses_models_subcommands() {
        let list_default = Args::try_parse_from(["musicgpt", "models"]).unwrap();
        assert_eq!(list_default.command, Some(Command::Models { action: None }));

        let list_explicit = Args::try_parse_from(["musicgpt", "models", "list"]).unwrap();
        assert_eq!(
            list_explicit.command,
            Some(Command::Models {
                action: Some(ModelsAction::List)
            })
        );

        let pick = Args::try_parse_from(["musicgpt", "models", "default"]).unwrap();
        assert_eq!(
            pick.command,
            Some(Command::Models {
                action: Some(ModelsAction::Default { model: None })
            })
        );

        let set =
            Args::try_parse_from(["musicgpt", "models", "default", "magenta-rt2-base"]).unwrap();
        assert_eq!(
            set.command,
            Some(Command::Models {
                action: Some(ModelsAction::Default {
                    model: Some(ModelId::MagentaRt2Base)
                })
            })
        );
    }

    #[test]
    fn resolves_output_target_for_tty_pipe_and_dash() {
        let omitted = Args::try_parse_from(["musicgpt", "beat"]).unwrap();
        assert_eq!(
            omitted.resolve_output_target(true),
            OutputTarget::File(PathBuf::from("musicgpt-generated.wav"))
        );
        assert_eq!(omitted.resolve_output_target(false), OutputTarget::Stdout);

        let dash = Args::try_parse_from(["musicgpt", "beat", "-o", "-"]).unwrap();
        assert_eq!(dash.resolve_output_target(true), OutputTarget::Stdout);
        assert_eq!(dash.resolve_output_target(false), OutputTarget::Stdout);

        let file = Args::try_parse_from(["musicgpt", "beat", "-o", "song.wav"]).unwrap();
        assert_eq!(
            file.resolve_output_target(false),
            OutputTarget::File(PathBuf::from("song.wav"))
        );
    }

    #[test]
    fn resolves_audio_dash_as_stdin() {
        let args = Args::try_parse_from(["musicgpt", "jazz remix", "--audio", "-"]).unwrap();

        assert_eq!(args.audio_input(), Some(AudioInput::Stdin));
    }

    #[test]
    fn rejects_invalid_numeric_flags() {
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "0"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "-5"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "nan"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "-0.1"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "1.1"]).is_err());
    }
}
