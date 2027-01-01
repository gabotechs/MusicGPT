use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// Structured runtime metrics returned by [`crate::run`], analogous to `EXPLAIN ANALYZE`.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    /// Total wall-clock duration of the CLI invocation.
    pub duration: Duration,
    /// Ordered per-stage timings observed across CLI and daemon execution.
    pub stages: Vec<StageMetric>,
    /// Command-specific observable outcome.
    pub outcome: RunOutcome,
}

impl fmt::Display for RunReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "outcome:")?;
        for line in self.outcome.to_string().lines() {
            writeln!(f, "  {line}")?;
        }
        writeln!(f, "stages:")?;
        if self.stages.is_empty() {
            writeln!(f, "  (none)")?;
        } else {
            for stage in &self.stages {
                writeln!(f, "  - {stage}")?;
            }
        }
        write!(f, "total: {}", format_duration(self.duration))
    }
}

/// Timing and optional context for a single execution stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageMetric {
    pub name: String,
    pub duration: Duration,
    pub detail: Option<String>,
}

impl fmt::Display for StageMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.name, format_duration(self.duration))?;
        if let Some(detail) = &self.detail {
            write!(f, " [{detail}]")?;
        }
        Ok(())
    }
}

/// Snapshot of a model resident in the daemon at the time of `daemon status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedModelMetric {
    pub model: String,
    pub sessions: usize,
    pub idle_secs: u64,
}

impl fmt::Display for LoadedModelMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({} session{}, idle {}s)",
            self.model,
            self.sessions,
            if self.sessions == 1 { "" } else { "s" },
            self.idle_secs
        )
    }
}

/// Command-specific observable outcome recorded in [`RunReport`].
#[derive(Debug, Clone, PartialEq)]
pub enum RunOutcome {
    Generate(GenerateOutcome),
    Ask(AskOutcome),
    Extract(ExtractOutcome),
    DaemonStatus(DaemonStatusOutcome),
    DaemonStarted(DaemonStartedOutcome),
    DaemonUnloaded(DaemonUnloadedOutcome),
    DaemonStopped(DaemonStoppedOutcome),
    ModelsListed(ModelsListedOutcome),
    ModelDefault(ModelDefaultOutcome),
}

impl fmt::Display for RunOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Generate(o) => write!(f, "{o}"),
            Self::Ask(o) => write!(f, "{o}"),
            Self::Extract(o) => write!(f, "{o}"),
            Self::DaemonStatus(o) => write!(f, "{o}"),
            Self::DaemonStarted(o) => write!(f, "{o}"),
            Self::DaemonUnloaded(o) => write!(f, "{o}"),
            Self::DaemonStopped(o) => write!(f, "{o}"),
            Self::ModelsListed(o) => write!(f, "{o}"),
            Self::ModelDefault(o) => write!(f, "{o}"),
        }
    }
}

/// Outcome of a music generation command.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOutcome {
    pub model: String,
    pub output: Option<PathBuf>,
    pub chunks: usize,
    pub frames: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub daemon_spawned: bool,
}

impl fmt::Display for GenerateOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "generate")?;
        writeln!(f, "  model: {}", self.model)?;
        writeln!(f, "  output: {}", format_output(self.output.as_deref()))?;
        writeln!(
            f,
            "  audio: {} frames ({} Hz, {} ch, {} chunks)",
            self.frames, self.sample_rate, self.channels, self.chunks
        )?;
        write!(f, "  daemon: {}", format_daemon_state(self.daemon_spawned))
    }
}

/// Outcome of an audio Q&A (`ask`) command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskOutcome {
    pub model: String,
    pub answer: String,
    pub daemon_spawned: bool,
}

impl fmt::Display for AskOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "ask")?;
        writeln!(f, "  model: {}", self.model)?;
        writeln!(f, "  answer: {}", self.answer)?;
        write!(f, "  daemon: {}", format_daemon_state(self.daemon_spawned))
    }
}

/// Outcome of a sound extraction (`extract`) command.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractOutcome {
    pub model: String,
    pub output: Option<PathBuf>,
    pub residual: Option<PathBuf>,
    pub frames: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub daemon_spawned: bool,
}

impl fmt::Display for ExtractOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "extract")?;
        writeln!(f, "  model: {}", self.model)?;
        writeln!(f, "  output: {}", format_output(self.output.as_deref()))?;
        if let Some(path) = &self.residual {
            writeln!(f, "  residual: {}", path.display())?;
        }
        writeln!(
            f,
            "  audio: {} frames ({} Hz, {} ch)",
            self.frames, self.sample_rate, self.channels
        )?;
        write!(f, "  daemon: {}", format_daemon_state(self.daemon_spawned))
    }
}

/// Outcome of `musicgpt daemon status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonStatusOutcome {
    pub running: bool,
    pub pid: Option<u32>,
    pub addr: Option<String>,
    pub max_loaded_models: Option<usize>,
    pub keep_alive_secs: Option<u64>,
    pub busy_model: Option<String>,
    pub loaded_models: Vec<LoadedModelMetric>,
}

impl fmt::Display for DaemonStatusOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "daemon.status")?;
        if !self.running {
            return write!(f, "  running: false");
        }
        writeln!(f, "  running: true")?;
        if let Some(pid) = self.pid {
            writeln!(f, "  pid: {pid}")?;
        }
        if let Some(addr) = &self.addr {
            writeln!(f, "  addr: {addr}")?;
        }
        if let Some(max) = self.max_loaded_models {
            writeln!(f, "  slots: {}/{max}", self.loaded_models.len())?;
        }
        writeln!(
            f,
            "  keep_alive: {}",
            format_keep_alive(self.keep_alive_secs)
        )?;
        if let Some(busy) = &self.busy_model {
            writeln!(f, "  busy: {busy}")?;
        }
        if self.loaded_models.is_empty() {
            write!(f, "  loaded: (none)")
        } else {
            writeln!(f, "  loaded:")?;
            for (i, m) in self.loaded_models.iter().enumerate() {
                if i > 0 {
                    writeln!(f)?;
                }
                write!(f, "    - {m}")?;
            }
            Ok(())
        }
    }
}

/// Outcome of `musicgpt daemon start`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonStartedOutcome {
    pub foreground: bool,
    pub pid: u32,
    pub addr: String,
    pub max_loaded_models: usize,
    pub keep_alive_secs: Option<u64>,
}

impl fmt::Display for DaemonStartedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "daemon.started")?;
        writeln!(
            f,
            "  mode: {}",
            if self.foreground {
                "foreground"
            } else {
                "background"
            }
        )?;
        writeln!(f, "  pid: {}", self.pid)?;
        writeln!(f, "  addr: {}", self.addr)?;
        writeln!(f, "  max_models: {}", self.max_loaded_models)?;
        write!(
            f,
            "  keep_alive: {}",
            format_keep_alive(self.keep_alive_secs)
        )
    }
}

/// Outcome of `musicgpt daemon unload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonUnloadedOutcome {
    pub count: usize,
}

impl fmt::Display for DaemonUnloadedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "daemon.unloaded")?;
        write!(f, "  count: {}", self.count)
    }
}

/// Outcome of `musicgpt daemon stop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonStoppedOutcome {
    pub was_running: bool,
}

impl fmt::Display for DaemonStoppedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "daemon.stopped")?;
        write!(f, "  was_running: {}", self.was_running)
    }
}

/// Outcome of `musicgpt models [list]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsListedOutcome {
    pub models: Vec<String>,
    pub default_generate: String,
    pub default_ask: String,
    pub default_extract: String,
}

impl fmt::Display for ModelsListedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "models.listed")?;
        writeln!(f, "  default_generate: {}", self.default_generate)?;
        writeln!(f, "  default_ask: {}", self.default_ask)?;
        writeln!(f, "  default_extract: {}", self.default_extract)?;
        writeln!(f, "  models:")?;
        for (i, m) in self.models.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "    - {m}")?;
        }
        Ok(())
    }
}

/// Outcome of `musicgpt models default`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDefaultOutcome {
    pub model: String,
    pub saved: bool,
}

impl fmt::Display for ModelDefaultOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "models.default")?;
        writeln!(f, "  model: {}", self.model)?;
        write!(f, "  saved: {}", self.saved)
    }
}

pub(crate) fn format_keep_alive(secs: Option<u64>) -> String {
    match secs {
        Some(s) => format!("{s}s"),
        None => "forever".to_string(),
    }
}

fn format_output(path: Option<&std::path::Path>) -> String {
    path.map_or_else(|| "stdout".to_string(), |p| p.display().to_string())
}

fn format_daemon_state(spawned: bool) -> &'static str {
    if spawned {
        "spawned"
    } else {
        "connected"
    }
}

fn format_duration(duration: Duration) -> String {
    let secs = duration.as_secs_f64();
    if secs >= 1.0 {
        format!("{secs:.2}s")
    } else {
        format!("{:.1}ms", secs * 1000.0)
    }
}
