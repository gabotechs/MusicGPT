use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use music_gpt::{run, Args, RunOutcome, RunReport};

pub fn run_cli(home: &Path, args: &[&str]) -> Result<RunReport, Box<dyn std::error::Error>> {
    let home_str = home.to_str().unwrap();
    let mut argv = vec!["musicgpt", "--home", home_str];
    argv.extend_from_slice(args);
    let parsed = Args::try_parse_from(argv)?;
    run(&parsed)
}

pub fn snapshot_settings(home: &Path) -> insta::Settings {
    let mut settings = insta::Settings::clone_current();
    settings.add_filter(&escape_regex(&home.display().to_string()), "<HOME>");
    settings.add_filter(r"127\.0\.0\.1:\d+", "127.0.0.1:<PORT>");
    settings.add_filter(r"pid: \d+", "pid: <PID>");
    settings.add_filter(r"\(\d+\.\d+(?:ms|s)\)", "(<DURATION>)");
    settings.add_filter(r"total: \d+\.\d+(?:ms|s)", "total: <DURATION>");
    settings
}

fn escape_regex(literal: &str) -> String {
    let mut out = String::with_capacity(literal.len() * 2);
    for ch in literal.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Writes a valid 16-bit mono PCM WAV containing `frames` silent samples at `sample_rate` Hz.
pub fn write_silent_wav(path: &Path, sample_rate: u32, frames: u32) {
    let data_bytes = frames * 2;
    let riff_size = data_bytes + 36;
    let byte_rate = sample_rate * 2;
    let mut file = File::create(path).unwrap();
    file.write_all(b"RIFF").unwrap();
    file.write_all(&riff_size.to_le_bytes()).unwrap();
    file.write_all(b"WAVE").unwrap();
    file.write_all(b"fmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    file.write_all(&1u16.to_le_bytes()).unwrap(); // mono
    file.write_all(&sample_rate.to_le_bytes()).unwrap();
    file.write_all(&byte_rate.to_le_bytes()).unwrap();
    file.write_all(&2u16.to_le_bytes()).unwrap(); // block align
    file.write_all(&16u16.to_le_bytes()).unwrap(); // bits per sample
    file.write_all(b"data").unwrap();
    file.write_all(&data_bytes.to_le_bytes()).unwrap();
    file.write_all(&vec![0u8; data_bytes as usize]).unwrap();
}

/// RAII handle for a foreground daemon started through the real CLI in tests.
pub struct TestDaemon {
    home: PathBuf,
    handle: Option<thread::JoinHandle<RunReport>>,
}

impl TestDaemon {
    pub fn start(home: &Path, extra_args: &[&str]) -> (Self, RunReport) {
        let home_owned = home.to_path_buf();
        let owned_args: Vec<String> = extra_args.iter().map(|s| (*s).to_string()).collect();
        let handle = thread::spawn(move || {
            let mut argv = vec!["daemon", "start", "--foreground"];
            let extra_refs: Vec<&str> = owned_args.iter().map(String::as_str).collect();
            argv.extend_from_slice(&extra_refs);
            run_cli(&home_owned, &argv).unwrap()
        });

        let deadline = Instant::now() + Duration::from_secs(3);
        let status = loop {
            let report = run_cli(home, &["daemon", "status"]).unwrap();
            if matches!(&report.outcome, RunOutcome::DaemonStatus(s) if s.running) {
                break report;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for daemon in {}",
                home.display()
            );
            thread::sleep(Duration::from_millis(25));
        };

        (
            Self {
                home: home.to_path_buf(),
                handle: Some(handle),
            },
            status,
        )
    }

    pub fn stop(mut self) -> (RunReport, RunReport) {
        let stopped = run_cli(&self.home, &["daemon", "stop"]).unwrap();
        let served = self.handle.take().unwrap().join().unwrap();
        (stopped, served)
    }
}

impl Drop for TestDaemon {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = run_cli(&self.home, &["daemon", "stop"]);
            let _ = handle.join();
        }
    }
}
