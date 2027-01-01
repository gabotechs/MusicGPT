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

/// Summary of a cached execution session attached to a resident model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSessionMetric {
    pub task: String,
    pub mode: String,
    pub backend: String,
    pub device: Option<String>,
    pub low_mem: bool,
}

impl fmt::Display for LoadedSessionMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{} on {}", self.task, self.mode, self.backend)?;
        if let Some(device) = &self.device {
            write!(f, " ({device})")?;
        }
        if self.low_mem {
            write!(f, ", low-mem")?;
        }
        Ok(())
    }
}

/// Snapshot of a model resident in the daemon at the time of `daemon status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedModelMetric {
    pub model: String,
    pub file_bytes: u64,
    pub memory_bytes: Option<u64>,
    pub sessions: Vec<LoadedSessionMetric>,
    pub loaded_secs: u64,
    pub idle_secs: u64,
    pub expires_in_secs: Option<u64>,
}

impl fmt::Display for LoadedModelMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (", self.model)?;
        if let Some(mem) = self.memory_bytes {
            write!(f, "{} RAM, ", format_bytes(mem))?;
        }
        write!(f, "{} file, ", format_bytes(self.file_bytes))?;
        let n = self.sessions.len();
        write!(f, "{n} session{}", if n == 1 { "" } else { "s" })?;
        if !self.sessions.is_empty() {
            write!(f, ": ")?;
            for (i, s) in self.sessions.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{s}")?;
            }
        }
        write!(f, ", idle {}s", self.idle_secs)?;
        if let Some(rem) = self.expires_in_secs {
            write!(f, ", expires in {rem}s")?;
        }
        write!(f, ")")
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
    pub memory_bytes: Option<u64>,
    pub peak_memory_bytes: Option<u64>,
    pub max_loaded_models: Option<usize>,
    pub keep_alive_secs: Option<u64>,
    pub idle_exit_secs: Option<u64>,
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
        if let Some(mem) = self.memory_bytes {
            writeln!(
                f,
                "  memory: {}",
                format_memory_summary(mem, self.peak_memory_bytes)
            )?;
        }
        if let Some(max) = self.max_loaded_models {
            writeln!(f, "  slots: {}/{max}", self.loaded_models.len())?;
        }
        writeln!(
            f,
            "  keep_alive: {}",
            format_keep_alive(self.keep_alive_secs)
        )?;
        if let Some(idle_exit) = self.idle_exit_secs {
            writeln!(f, "  idle_exit: {idle_exit}s")?;
        }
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

pub(crate) fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * KIB;
    const GIB: f64 = 1024.0 * MIB;
    const TIB: f64 = 1024.0 * GIB;

    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) fn format_memory_summary(resident_bytes: u64, peak_bytes: Option<u64>) -> String {
    match peak_bytes {
        Some(peak) => format!(
            "{} (peak {})",
            format_bytes(resident_bytes),
            format_bytes(peak)
        ),
        None => format_bytes(resident_bytes),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_byte_sizes_across_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.0 KiB");
        assert_eq!(format_bytes(15 * 1024 * 1024), "15.0 MiB");
        assert_eq!(format_bytes(1_683_576_608), "1.57 GiB");
        assert_eq!(format_bytes(2 * 1024u64.pow(4)), "2.00 TiB");
        assert_eq!(
            format_memory_summary(15 * 1024 * 1024, Some(32 * 1024 * 1024)),
            "15.0 MiB (peak 32.0 MiB)"
        );
    }
}
