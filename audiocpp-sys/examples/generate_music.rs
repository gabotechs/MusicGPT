use std::ffi::{c_char, c_void, CStr};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

use audiocpp_sys::ffi::{
    self, AudiocppLogLevel, AudiocppStatus, BackendConfig, ModelConfig, NullableString,
};

const MODEL_URL: &str = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf";
const DEFAULT_PROMPT: &str =
    "warm lofi hip hop beat with Rhodes electric piano, soft vinyl crackle, and mellow boom bap drums";

fn null_str() -> NullableString {
    NullableString {
        present: false,
        value: String::new(),
    }
}

fn some_str(s: &str) -> NullableString {
    NullableString {
        present: true,
        value: s.to_string(),
    }
}

extern "C" fn log_cb(level: AudiocppLogLevel, text: *const c_char, _user_data: *mut c_void) {
    if text.is_null() {
        return;
    }
    let msg = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    eprintln!("[audiocpp {:?}] {}", level, msg.trim_end());
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let prompt = args.get(1).map(String::as_str).unwrap_or(DEFAULT_PROMPT);
    let duration_sec = args.get(3).map(String::as_str).unwrap_or("10");
    let scratch_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target")
        .join("audiocpp-scratch");
    fs::create_dir_all(&scratch_dir)?;

    let out_path = args
        .get(2)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| scratch_dir.join("stable_audio_10s.wav"));
    let model_path = scratch_dir.join("stable-audio-3-small-music-q8_0.gguf");
    download_if_missing(&model_path, MODEL_URL)?;

    unsafe {
        ffi::audiocpp_log_set(log_cb as *const () as usize, ptr::null_mut());
    }

    let mut status = AudiocppStatus::ErrRuntime;
    let mut registry = ffi::audiocpp_registry_create(&null_str(), &mut status);
    check(status, "registry_create")?;

    let t0 = Instant::now();
    let model_cfg = ModelConfig {
        family_hint: some_str("stable_audio"),
        config_id: null_str(),
        weight_id: null_str(),
        model_spec_override: null_str(),
    };
    let model = unsafe {
        ffi::audiocpp_model_load(
            registry.pin_mut(),
            model_path.to_str().unwrap(),
            &model_cfg,
            ptr::null(),
            &mut status,
        )
    };
    check(status, "model_load")?;
    eprintln!("Loaded model in {:.2?}", t0.elapsed());

    let backend_cfg = BackendConfig {
        backend: some_str("best"),
        device: 0,
        threads: 4,
    };
    let mut session = unsafe {
        ffi::audiocpp_session_create(
            model.as_ref().unwrap(),
            "gen",
            "offline",
            &backend_cfg,
            ptr::null(),
            &mut status,
        )
    };
    check(status, "session_create")?;

    let (mut backend, mut dev_name, mut dev_desc) = Default::default();
    let mut device = -1;
    check(
        ffi::audiocpp_session_backend(
            session.as_ref().unwrap(),
            &mut backend,
            &mut device,
            &mut dev_name,
            &mut dev_desc,
        ),
        "session_backend",
    )?;
    eprintln!("Session backend: {backend} (device {device}: {dev_name})");

    let mut req = ffi::audiocpp_request_create();
    check(
        ffi::audiocpp_request_set_text(req.pin_mut(), prompt, &some_str("en")),
        "set_text",
    )?;
    check(
        ffi::audiocpp_request_set_option(req.pin_mut(), "duration_sec", duration_sec),
        "set_option(duration_sec)",
    )?;
    check(
        ffi::audiocpp_request_set_option(req.pin_mut(), "num_inference_steps", "8"),
        "set_option(num_inference_steps)",
    )?;
    check(
        ffi::audiocpp_request_set_option(req.pin_mut(), "seed", "42"),
        "set_option(seed)",
    )?;

    eprintln!("Generating {duration_sec}s of music for prompt: \"{prompt}\"");
    let t1 = Instant::now();
    let result = ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
    check(status, "session_run")?;
    eprintln!("Generated in {:.2?}", t1.elapsed());

    let (mut frames, mut sample_rate, mut channels) = (0usize, 0i32, 0i32);
    let samples = ffi::audiocpp_result_audio(
        result.as_ref().unwrap(),
        &mut frames,
        &mut sample_rate,
        &mut channels,
        &mut status,
    );
    check(status, "result_audio")?;

    let duration_sec = frames as f64 / sample_rate as f64;
    let peak = samples.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
    eprintln!(
        "Audio: {frames} frames ({duration_sec:.2}s), {sample_rate} Hz, {channels} ch, peak={peak:.3}"
    );

    write_pcm16_wav(&out_path, samples, sample_rate as u32, channels as u16)?;
    println!("Wrote {}", out_path.display());

    unsafe {
        ffi::audiocpp_log_set(0, ptr::null_mut());
    }
    Ok(())
}

fn check(status: AudiocppStatus, step: &str) -> Result<(), String> {
    if status == AudiocppStatus::Ok {
        Ok(())
    } else {
        Err(format!(
            "{step} failed ({status:?}): {}",
            ffi::audiocpp_last_error()
        ))
    }
}

fn download_if_missing(dest: &Path, url: &str) -> Result<(), Box<dyn std::error::Error>> {
    if dest.exists() {
        eprintln!("Using cached model: {}", dest.display());
        return Ok(());
    }
    eprintln!("Downloading {url} ...");
    let client = reqwest::blocking::Client::builder().timeout(None).build()?;
    let mut resp = client.get(url).send()?.error_for_status()?;
    let total = resp.content_length().unwrap_or(0);
    let tmp = dest.with_extension("part");
    let mut out = File::create(&tmp)?;
    let mut buf = vec![0u8; 1024 * 1024];
    let mut downloaded = 0u64;
    let mut next_log = 100 * 1024 * 1024u64;

    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        downloaded += n as u64;
        if downloaded >= next_log {
            if total > 0 {
                eprintln!(
                    "  {:.0} / {:.0} MB ({:.0}%)",
                    downloaded as f64 / 1e6,
                    total as f64 / 1e6,
                    (downloaded as f64 / total as f64) * 100.0
                );
            } else {
                eprintln!("  {:.0} MB", downloaded as f64 / 1e6);
            }
            next_log += 100 * 1024 * 1024;
        }
    }
    drop(out);
    fs::rename(&tmp, dest)?;
    eprintln!(
        "Downloaded {} ({:.0} MB)",
        dest.display(),
        downloaded as f64 / 1e6
    );
    Ok(())
}

fn write_pcm16_wav(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> io::Result<()> {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let pcm = (clamped * 32767.0).round() as i16;
        f.write_all(&pcm.to_le_bytes())?;
    }
    Ok(())
}
