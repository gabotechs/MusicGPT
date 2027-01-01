use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use clap::{Parser, Subcommand, ValueEnum};

use crate::model_manager::ModelId;

const DEFAULT_OUTPUT: &str = "musicgpt-generated.wav";
const DEFAULT_EXTRACT_OUTPUT: &str = "musicgpt-extracted.wav";
const DEFAULT_ASK_QUESTION: &str =
    "Describe the instruments, genre, tempo, and mood of this music.";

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
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum Command {
    /// Ask a question about a `.wav` file (or WAV bytes on stdin) and print the answer to stdout.
    Ask(AskArgs),
    /// Extract or isolate a described sound/instrument from a `.wav` file (or stdin).
    Extract(ExtractArgs),
    /// List available models or configure default models.
    Models {
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
}

/// Positive (`+`) or negative (`-`) temporal anchor span in seconds for SAM Audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeAnchor {
    pub positive: bool,
    pub start: f32,
    pub end: f32,
}

impl TimeAnchor {
    /// Serializes anchors to the JSON array expected by `sam_audio` (`[["+",0.5,2.0], ...]`).
    pub fn to_json(anchors: &[Self]) -> String {
        let items: Vec<serde_json::Value> = anchors
            .iter()
            .map(|a| {
                let sign = if a.positive { "+" } else { "-" };
                serde_json::json!([sign, a.start, a.end])
            })
            .collect();
        serde_json::Value::Array(items).to_string()
    }
}

impl FromStr for TimeAnchor {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (positive, rest) = if let Some(r) = s.strip_prefix('+') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('-') {
            (false, r)
        } else {
            (true, s)
        };
        let (start_s, end_s) = rest
            .split_once("..")
            .ok_or_else(|| format!("invalid anchor '{s}'; expected [+|-]START..END (e.g. +0.5..2.0)"))?;
        let start: f32 = start_s
            .parse()
            .map_err(|_| format!("invalid anchor start '{start_s}'"))?;
        let end: f32 = end_s
            .parse()
            .map_err(|_| format!("invalid anchor end '{end_s}'"))?;
        if !start.is_finite() || !end.is_finite() || start < 0.0 || start >= end {
            return Err(format!(
                "invalid anchor '{s}'; requires 0 <= start < end"
            ));
        }
        Ok(Self {
            positive,
            start,
            end,
        })
    }
}

/// Arguments for `musicgpt extract`.
#[derive(Debug, Clone, PartialEq, clap::Args)]
pub struct ExtractArgs {
    /// Input `.wav` file path, or `-` to read WAV bytes from stdin.
    pub audio: PathBuf,

    /// Text description of the sound or instrument to extract (e.g. "drums", "synth lead").
    pub prompt: String,

    /// Extraction model to use (overrides `default_extract_model` in `~/.musicgpt/config.json`).
    #[arg(short, long, value_enum)]
    pub model: Option<ModelId>,

    /// Output `.wav` path, or `-` to write WAV bytes to stdout.
    /// Defaults to stdout when piped, otherwise `musicgpt-extracted.wav`.
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Optional `.wav` path to also save the residual (everything except the extracted sound).
    #[arg(long)]
    pub residual: Option<PathBuf>,

    /// Optional start time in seconds to slice from the input audio before extracting.
    #[arg(long, value_parser = parse_non_negative_secs)]
    pub start: Option<f32>,

    /// Optional end time in seconds to slice from the input audio before extracting.
    #[arg(long, value_parser = parse_positive_secs)]
    pub end: Option<f32>,

    /// Temporal anchor span (`[+|-]START..END` in seconds, relative to the audio sent to the model).
    /// Repeatable; `+` marks where the target is present, `-` marks sounds to exclude.
    #[arg(long = "anchor", value_name = "SPAN", allow_hyphen_values = true)]
    pub anchors: Vec<TimeAnchor>,

    /// Diffusion solver steps (defaults to the model's built-in setting, 16 for SAM Audio).
    #[arg(long, value_parser = parse_positive_steps)]
    pub steps: Option<u32>,

    /// Optional random seed for reproducible output.
    #[arg(long)]
    pub seed: Option<u32>,

    /// Inference compute backend.
    #[arg(long, value_enum, default_value_t = Backend::Best)]
    pub backend: Backend,

    /// Enable bounded-memory tiled execution for longer recordings.
    #[arg(long)]
    pub low_mem: bool,

    /// Print `audio.cpp` runtime logs to stderr.
    #[arg(short, long)]
    pub verbose: bool,
}

impl ExtractArgs {
    /// Resolves the `audio` input into stdin or a file path.
    pub fn audio_input(&self) -> AudioInput {
        resolve_audio_input(&self.audio)
    }

    /// Resolves where to write the extracted WAV using the current process's stdout TTY state.
    pub fn output_target(&self) -> OutputTarget {
        self.resolve_output_target(std::io::stdout().is_terminal())
    }

    /// Resolves the output destination given whether stdout is attached to a terminal.
    pub fn resolve_output_target(&self, stdout_is_tty: bool) -> OutputTarget {
        resolve_output_target(
            self.output.as_deref(),
            stdout_is_tty,
            DEFAULT_EXTRACT_OUTPUT,
        )
    }
}

/// Arguments for `musicgpt ask`.
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
pub struct AskArgs {
    /// Input `.wav` file path, or `-` to read WAV bytes from stdin.
    pub audio: PathBuf,

    /// Question or instruction about the audio.
    #[arg(default_value = DEFAULT_ASK_QUESTION)]
    pub question: String,

    /// Audio Q&A model to use (overrides `default_ask_model` in `~/.musicgpt/config.json`).
    #[arg(short, long, value_enum)]
    pub model: Option<ModelId>,

    /// Maximum tokens to generate in the text response.
    #[arg(long)]
    pub max_tokens: Option<u32>,

    /// Optional random seed for reproducible output.
    #[arg(long)]
    pub seed: Option<u32>,

    /// Inference compute backend.
    #[arg(long, value_enum, default_value_t = Backend::Best)]
    pub backend: Backend,

    /// Print `audio.cpp` runtime logs to stderr.
    #[arg(short, long)]
    pub verbose: bool,
}

impl AskArgs {
    /// Resolves the `audio` input into stdin or a file path.
    pub fn audio_input(&self) -> AudioInput {
        resolve_audio_input(&self.audio)
    }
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
        resolve_output_target(self.output.as_deref(), stdout_is_tty, DEFAULT_OUTPUT)
    }

    /// Resolves the optional `--audio` input into stdin or a file path.
    pub fn audio_input(&self) -> Option<AudioInput> {
        self.audio.as_deref().map(resolve_audio_input)
    }
}

fn resolve_output_target(
    output: Option<&Path>,
    stdout_is_tty: bool,
    default_filename: &str,
) -> OutputTarget {
    match output {
        Some(p) if p == Path::new("-") => OutputTarget::Stdout,
        Some(p) => OutputTarget::File(p.to_path_buf()),
        None if !stdout_is_tty => OutputTarget::Stdout,
        None => OutputTarget::File(PathBuf::from(default_filename)),
    }
}

fn resolve_audio_input(path: &Path) -> AudioInput {
    if path == Path::new("-") {
        AudioInput::Stdin
    } else {
        AudioInput::File(path.to_path_buf())
    }
}

fn parse_non_negative_secs(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid time '{s}'"))?;
    if !v.is_finite() || v < 0.0 {
        return Err("time must be 0 or greater".to_string());
    }
    Ok(v)
}

fn parse_positive_secs(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid duration '{s}'"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err("duration must be greater than 0".to_string());
    }
    Ok(v)
}

fn parse_positive_steps(s: &str) -> Result<u32, String> {
    let v: u32 = s.parse().map_err(|_| format!("invalid steps '{s}'"))?;
    if v == 0 {
        return Err("steps must be greater than 0".to_string());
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
    fn parses_ask_subcommand_for_file_and_stdin() {
        let default_q = Args::try_parse_from(["musicgpt", "ask", "song.wav"]).unwrap();
        let Some(Command::Ask(ask)) = default_q.command else {
            panic!("expected Ask subcommand");
        };
        assert_eq!(ask.audio_input(), AudioInput::File(PathBuf::from("song.wav")));
        assert_eq!(ask.question, DEFAULT_ASK_QUESTION);
        assert_eq!(ask.model, None);
        assert_eq!(ask.max_tokens, None);

        let custom = Args::try_parse_from([
            "musicgpt",
            "ask",
            "-",
            "What BPM is this?",
            "--model",
            "music-flamingo-2601",
            "--max-tokens",
            "256",
            "--seed",
            "7",
            "--backend",
            "cpu",
            "-v",
        ])
        .unwrap();
        let Some(Command::Ask(ask)) = custom.command else {
            panic!("expected Ask subcommand");
        };
        assert_eq!(ask.audio_input(), AudioInput::Stdin);
        assert_eq!(ask.question, "What BPM is this?");
        assert_eq!(ask.model, Some(ModelId::MusicFlamingo2601));
        assert_eq!(ask.max_tokens, Some(256));
        assert_eq!(ask.seed, Some(7));
        assert_eq!(ask.backend, Backend::Cpu);
        assert!(ask.verbose);
    }

    #[test]
    fn parses_extract_subcommand_and_anchors() {
        let minimal = Args::try_parse_from(["musicgpt", "extract", "song.wav", "drums"]).unwrap();
        let Some(Command::Extract(ex)) = minimal.command else {
            panic!("expected Extract subcommand");
        };
        assert_eq!(ex.audio_input(), AudioInput::File(PathBuf::from("song.wav")));
        assert_eq!(ex.prompt, "drums");
        assert_eq!(ex.model, None);
        assert_eq!(
            ex.resolve_output_target(true),
            OutputTarget::File(PathBuf::from("musicgpt-extracted.wav"))
        );
        assert_eq!(ex.resolve_output_target(false), OutputTarget::Stdout);

        let full = Args::try_parse_from([
            "musicgpt",
            "extract",
            "-",
            "synth lead",
            "--model",
            "sam-audio-base",
            "-o",
            "synth.wav",
            "--residual",
            "rest.wav",
            "--start",
            "12.5",
            "--end",
            "20.0",
            "--anchor",
            "+0.5..2.0",
            "--anchor",
            "-3.0..4.5",
            "--steps",
            "24",
            "--seed",
            "9",
            "--backend",
            "metal",
            "--low-mem",
            "-v",
        ])
        .unwrap();
        let Some(Command::Extract(ex)) = full.command else {
            panic!("expected Extract subcommand");
        };
        assert_eq!(ex.audio_input(), AudioInput::Stdin);
        assert_eq!(ex.prompt, "synth lead");
        assert_eq!(ex.model, Some(ModelId::SamAudioBase));
        assert_eq!(
            ex.resolve_output_target(false),
            OutputTarget::File(PathBuf::from("synth.wav"))
        );
        assert_eq!(ex.residual, Some(PathBuf::from("rest.wav")));
        assert_eq!(ex.start, Some(12.5));
        assert_eq!(ex.end, Some(20.0));
        assert_eq!(
            ex.anchors,
            vec![
                TimeAnchor {
                    positive: true,
                    start: 0.5,
                    end: 2.0,
                },
                TimeAnchor {
                    positive: false,
                    start: 3.0,
                    end: 4.5,
                },
            ]
        );
        assert_eq!(
            TimeAnchor::to_json(&ex.anchors),
            r#"[["+",0.5,2.0],["-",3.0,4.5]]"#
        );
        assert_eq!(ex.steps, Some(24));
        assert_eq!(ex.seed, Some(9));
        assert_eq!(ex.backend, Backend::Metal);
        assert!(ex.low_mem);
        assert!(ex.verbose);
    }

    #[test]
    fn rejects_invalid_numeric_flags() {
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "0"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "-5"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--secs", "nan"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "-0.1"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "beat", "--strength", "1.1"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "extract", "a.wav", "drums", "--steps", "0"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "extract", "a.wav", "drums", "--anchor", "+2.0..1.0"]).is_err());
        assert!(Args::try_parse_from(["musicgpt", "extract", "a.wav", "drums", "--anchor", "bad"]).is_err());
    }
}
