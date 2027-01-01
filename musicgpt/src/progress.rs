use std::fmt;
use std::io::{self, IsTerminal};
use std::time::Duration;

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressFinish, ProgressState, ProgressStyle};
use serde::{Deserialize, Serialize};

const TICK_INTERVAL: Duration = Duration::from_millis(100);
const SPINNER_TICKS: &str = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ ";
const BAR_CHARS: &str = "━╸─";
const NON_TTY_BYTE_STEP: u64 = 100 * 1024 * 1024;

/// Structured progress payload streamed from the daemon to the CLI's stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum ProgressKind {
    Spinner,
    Bytes {
        current: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
    },
    AudioMs {
        current: u64,
        total: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BarKind {
    Spinner,
    Bytes,
    AudioMs,
}

/// Minimal `stderr` progress bar / spinner controller backed by `indicatif`.
///
/// Renders animated bars on interactive terminals and falls back to quiet,
/// newline-delimited status lines when `stderr` is redirected or `stdout` is piped.
pub(crate) struct ProgressDisplay(DisplayState);

enum DisplayState {
    Interactive {
        bar: ProgressBar,
        active: Option<(BarKind, String)>,
    },
    Plain {
        last_phase: Option<String>,
        last_byte_bucket: u64,
    },
}

impl ProgressDisplay {
    /// Creates a display targeting `stderr`.
    ///
    /// Falls back to plain lines when `stderr` is non-interactive or `stdout` is piped
    /// (e.g. `musicgpt ... | ffplay -`) so animated redraws don't fight downstream
    /// processes over the shared `stderr` terminal.
    pub(crate) fn stderr() -> Self {
        let target = ProgressDrawTarget::stderr();
        Self(if target.is_hidden() || !io::stdout().is_terminal() {
            DisplayState::Plain {
                last_phase: None,
                last_byte_bucket: 0,
            }
        } else {
            DisplayState::Interactive {
                bar: ProgressBar::with_draw_target(None, target)
                    .with_finish(ProgressFinish::AndClear),
                active: None,
            }
        })
    }

    /// Starts an immediately ticking spinner on `stderr` that clears on drop.
    pub(crate) fn spinner(message: &str) -> Self {
        let mut display = Self::stderr();
        display.update(message, ProgressKind::Spinner);
        display
    }

    #[cfg(test)]
    pub(crate) fn hidden() -> Self {
        Self(DisplayState::Interactive {
            bar: ProgressBar::hidden().with_finish(ProgressFinish::AndClear),
            active: None,
        })
    }

    /// Updates or transitions the current progress indicator.
    pub(crate) fn update(&mut self, message: &str, kind: ProgressKind) {
        match &mut self.0 {
            DisplayState::Interactive { bar, active } => {
                let (bar_kind, pos, total) = match kind {
                    ProgressKind::Spinner => (BarKind::Spinner, 0, None),
                    ProgressKind::Bytes { current, total } => match total.filter(|&t| t > 0) {
                        Some(len) => (BarKind::Bytes, current, Some(len)),
                        None => (BarKind::Spinner, 0, None),
                    },
                    ProgressKind::AudioMs { current, total } => {
                        if total > 0 {
                            (BarKind::AudioMs, current.min(total), Some(total))
                        } else {
                            (BarKind::Spinner, 0, None)
                        }
                    }
                };

                let phase_changed = active
                    .as_ref()
                    .is_none_or(|(k, m)| *k != bar_kind || m != message);
                if phase_changed {
                    let first = active.is_none();
                    bar.reset();
                    bar.set_style(style_for(bar_kind));
                    match total {
                        Some(len) => bar.set_length(len),
                        None => bar.unset_length(),
                    }
                    bar.set_position(pos);
                    bar.set_message(message.to_string());
                    if first {
                        bar.enable_steady_tick(TICK_INTERVAL);
                    }
                    *active = Some((bar_kind, message.to_string()));
                } else {
                    if let Some(len) = total {
                        if bar.length() != Some(len) {
                            bar.set_length(len);
                        }
                    }
                    bar.set_position(pos);
                }
            }
            DisplayState::Plain {
                last_phase,
                last_byte_bucket,
            } => {
                if last_phase.as_deref() != Some(message) {
                    eprintln!("{message}");
                    *last_phase = Some(message.to_string());
                    *last_byte_bucket = 0;
                }
                if let ProgressKind::Bytes { current, total } = kind {
                    let bucket = current / NON_TTY_BYTE_STEP;
                    if bucket > *last_byte_bucket {
                        *last_byte_bucket = bucket;
                        match total.filter(|&t| t > 0) {
                            Some(tot) => eprintln!(
                                "  {:.0} / {:.0} MB",
                                current as f64 / 1e6,
                                tot as f64 / 1e6
                            ),
                            None => eprintln!("  {:.0} MB", current as f64 / 1e6),
                        }
                    }
                }
            }
        }
    }

    /// Prints a log line to `stderr` without corrupting any active progress bar.
    pub(crate) fn println(&self, message: &str) {
        match &self.0 {
            DisplayState::Interactive { bar, .. } => bar.suspend(|| eprintln!("{message}")),
            DisplayState::Plain { .. } => eprintln!("{message}"),
        }
    }
}

fn style_for(kind: BarKind) -> ProgressStyle {
    match kind {
        BarKind::Spinner => ProgressStyle::with_template("{spinner} {msg} ({elapsed_short})")
            .unwrap()
            .tick_chars(SPINNER_TICKS)
            .with_key("elapsed_short", write_elapsed_key),
        BarKind::Bytes => ProgressStyle::with_template(
            "{spinner} {msg} [{bar:24}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
        )
        .unwrap()
        .tick_chars(SPINNER_TICKS)
        .progress_chars(BAR_CHARS),
        BarKind::AudioMs => ProgressStyle::with_template(
            "{spinner} {msg} [{bar:24}] {audio_pos}/{audio_len} ({elapsed_short})",
        )
        .unwrap()
        .tick_chars(SPINNER_TICKS)
        .progress_chars(BAR_CHARS)
        .with_key("elapsed_short", write_elapsed_key)
        .with_key("audio_pos", |s: &ProgressState, w: &mut dyn fmt::Write| {
            let _ = write!(w, "{:.1}s", s.pos() as f64 / 1000.0);
        })
        .with_key("audio_len", |s: &ProgressState, w: &mut dyn fmt::Write| {
            let _ = write!(w, "{:.1}s", s.len().unwrap_or(0) as f64 / 1000.0);
        }),
    }
}

fn write_elapsed_key(state: &ProgressState, w: &mut dyn fmt::Write) {
    let _ = write_elapsed(state.elapsed(), w);
}

fn write_elapsed(elapsed: Duration, w: &mut dyn fmt::Write) -> fmt::Result {
    let secs = elapsed.as_secs();
    if secs >= 3600 {
        write!(
            w,
            "{}:{:02}:{:02}",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60
        )
    } else {
        write!(w, "{}:{:02}", secs / 60, secs % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_transitions_upgrade_spinner_to_bar_and_reuse_single_bar() {
        let mut display = ProgressDisplay::hidden();

        // Unknown total falls back to a spinner.
        display.update(
            "Downloading model",
            ProgressKind::Bytes {
                current: 0,
                total: None,
            },
        );
        let DisplayState::Interactive { bar, active } = &display.0 else {
            unreachable!()
        };
        assert_eq!(active.as_ref().unwrap().0, BarKind::Spinner);
        assert_eq!(bar.length(), None);

        // Once total bytes are known, upgrades to a determinate Bytes bar.
        display.update(
            "Downloading model",
            ProgressKind::Bytes {
                current: 500,
                total: Some(1_000),
            },
        );
        let DisplayState::Interactive { bar, active } = &display.0 else {
            unreachable!()
        };
        assert_eq!(active.as_ref().unwrap().0, BarKind::Bytes);
        assert_eq!(bar.length(), Some(1_000));
        assert_eq!(bar.position(), 500);

        // Subsequent updates advance in place.
        display.update(
            "Downloading model",
            ProgressKind::Bytes {
                current: 900,
                total: Some(1_000),
            },
        );
        let DisplayState::Interactive { bar, .. } = &display.0 else {
            unreachable!()
        };
        assert_eq!(bar.position(), 900);

        // AudioMs clamps overshoot past target duration.
        display.update(
            "Generating with magenta-rt2-small",
            ProgressKind::AudioMs {
                current: 2_400,
                total: 2_000,
            },
        );
        let DisplayState::Interactive { bar, active } = &display.0 else {
            unreachable!()
        };
        assert_eq!(active.as_ref().unwrap().0, BarKind::AudioMs);
        assert_eq!(bar.length(), Some(2_000));
        assert_eq!(bar.position(), 2_000);
    }

    #[test]
    fn formats_elapsed_durations_concisely() {
        let fmt = |secs| {
            let mut s = String::new();
            write_elapsed(Duration::from_secs(secs), &mut s).unwrap();
            s
        };
        assert_eq!(fmt(0), "0:00");
        assert_eq!(fmt(9), "0:09");
        assert_eq!(fmt(125), "2:05");
        assert_eq!(fmt(3_661), "1:01:01");
    }
}
