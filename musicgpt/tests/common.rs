use std::f32::consts::TAU;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use musicgpt::{run, Args, RunOutcome, RunReport};
use tempfile::TempDir;

// Serialize real-inference tests so peak RAM stays bounded to one model at a time
// (important for 7 GB CI runners) and process-global GGML/log state never races.
static INFERENCE_LOCK: Mutex<()> = Mutex::new(());

pub fn lock_inference() -> MutexGuard<'static, ()> {
    INFERENCE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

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
    settings.add_filter(r"<HOME>\\", "<HOME>/");
    settings.add_filter(r"127\.0\.0\.1:\d+", "127.0.0.1:<PORT>");
    settings.add_filter(r"pid: \d+", "pid: <PID>");
    settings.add_filter(
        r"memory: \d+(?:\.\d+)? (?:B|KiB|MiB|GiB|TiB) \(peak \d+(?:\.\d+)? (?:B|KiB|MiB|GiB|TiB)\)",
        "memory: <MEM> (peak <MEM>)",
    );
    settings.add_filter(r"\d+(?:\.\d+)? (?:B|KiB|MiB|GiB|TiB) RAM", "<MEM> RAM");
    settings.add_filter(r"idle \d+s", "idle <IDLE>");
    settings.add_filter(r"expires in \d+s", "expires in <TTL>");
    settings.add_filter(r"\(\d+\.\d+(?:ms|s)\)", "(<DURATION>)");
    settings.add_filter(r"total: \d+\.\d+(?:ms|s)", "total: <DURATION>");
    settings
}

pub fn strip_download_stage(mut report: RunReport) -> RunReport {
    report.stages.retain(|s| s.name != "model.download");
    report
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

/// Isolated `--home` directory backed by `target/musicgpt-test-models` via hard links so
/// real-inference tests avoid re-downloading checkpoints without touching `~/.musicgpt`.
pub struct ModelHome {
    cache_dir: PathBuf,
    dir: TempDir,
}

impl ModelHome {
    pub fn new() -> Self {
        let target_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target");
        let cache_dir = target_dir.join("musicgpt-test-models");
        let tmp_root = target_dir.join("musicgpt-test-tmp");
        fs::create_dir_all(&cache_dir).unwrap();
        fs::create_dir_all(&tmp_root).unwrap();

        let dir = TempDir::new_in(&tmp_root).unwrap();
        sync_model_files(&cache_dir, &dir.path().join("models"));
        Self { cache_dir, dir }
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for ModelHome {
    fn drop(&mut self) {
        sync_model_files(&self.dir.path().join("models"), &self.cache_dir);
    }
}

fn sync_model_files(src_root: &Path, dst_root: &Path) {
    let Ok(slugs) = fs::read_dir(src_root) else {
        return;
    };
    for slug in slugs.flatten() {
        let src_slug = slug.path();
        if !src_slug.is_dir() {
            continue;
        }
        let Ok(files) = fs::read_dir(&src_slug) else {
            continue;
        };
        for file in files.flatten() {
            let src_file = file.path();
            if !src_file.is_file() || src_file.extension().and_then(|e| e.to_str()) != Some("gguf")
            {
                continue;
            }
            let dst_slug = dst_root.join(slug.file_name());
            let dst_file = dst_slug.join(file.file_name());
            if dst_file.is_file() {
                continue;
            }
            if fs::create_dir_all(&dst_slug).is_ok() && fs::hard_link(&src_file, &dst_file).is_err()
            {
                let _ = fs::copy(&src_file, &dst_file);
            }
        }
    }
}

/// Writes a valid 16-bit mono PCM WAV containing `frames` silent samples at `sample_rate` Hz.
pub fn write_silent_wav(path: &Path, sample_rate: u32, frames: u32) {
    write_pcm16_mono_wav(path, sample_rate, &vec![0i16; frames as usize]);
}

/// Writes a valid 16-bit mono PCM WAV containing a sine tone at `freq_hz`.
pub fn write_tone_wav(path: &Path, sample_rate: u32, frames: u32, freq_hz: f32) {
    let samples: Vec<i16> = (0..frames)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            ((t * freq_hz * TAU).sin() * 0.4 * i16::MAX as f32) as i16
        })
        .collect();
    write_pcm16_mono_wav(path, sample_rate, &samples);
}

fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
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
    for &sample in samples {
        file.write_all(&sample.to_le_bytes()).unwrap();
    }
}

/// Decodes `path` with `hound` and verifies its format, length, and non-silent energy.
pub fn assert_non_silent_wav(
    path: &Path,
    expected_rate: u32,
    expected_channels: u16,
    expected_frames: u64,
) {
    let mut reader = hound::WavReader::open(path).expect("output should be a valid WAV file");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, expected_rate);
    assert_eq!(spec.channels, expected_channels);

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / scale)
                .collect()
        }
    };
    assert_eq!(
        samples.len() as u64,
        expected_frames * expected_channels as u64
    );
    assert!(samples.iter().all(|s| s.is_finite()));
    let peak = samples.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
    assert!(
        peak > 1e-4,
        "expected non-silent WAV at {}, peak={peak}",
        path.display()
    );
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
