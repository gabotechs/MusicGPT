use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::ptr;
use std::slice;
use std::time::Instant;

use audiocpp_sys::{
    audiocpp_backend_config, audiocpp_log_level, audiocpp_model_config, audiocpp_status,
    AudiocppLib,
};

const MODEL_URL: &str = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Stable-Audio-3-Small-Music-GGUF/stable-audio-3-small-music-q8_0.gguf";
const DEFAULT_PROMPT: &str =
    "warm lofi hip hop beat with Rhodes electric piano, soft vinyl crackle, and mellow boom bap drums";

unsafe extern "C" fn log_cb(
    level: audiocpp_log_level,
    text: *const c_char,
    _user_data: *mut c_void,
) {
    if text.is_null() {
        return;
    }
    let msg = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    eprintln!("[audiocpp {:?}] {}", level, msg.trim_end());
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("string contains NUL")
}

fn from_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let lib_path = std::env::var("MUSICGPT_AUDIOCPP_LIB")
        .expect("set MUSICGPT_AUDIOCPP_LIB to the path of libaudiocpp.{dylib,so,dll}");
    let lib = unsafe { audiocpp_sys::init_from(&lib_path)? };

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
        lib.audiocpp_log_set(Some(log_cb), ptr::null_mut());

        let mut registry = ptr::null_mut();
        check(
            lib,
            lib.audiocpp_registry_create(ptr::null(), &mut registry),
            "registry_create",
        )?;

        let t0 = Instant::now();
        let family = cstr("stable_audio");
        let model_path_c = cstr(model_path.to_str().unwrap());
        let model_cfg = audiocpp_model_config {
            family_hint: family.as_ptr(),
            config_id: ptr::null(),
            weight_id: ptr::null(),
            model_spec_override: ptr::null(),
        };
        let mut model = ptr::null_mut();
        check(
            lib,
            lib.audiocpp_model_load(
                registry,
                model_path_c.as_ptr(),
                &model_cfg,
                ptr::null(),
                &mut model,
            ),
            "model_load",
        )?;
        eprintln!("Loaded model in {:.2?}", t0.elapsed());

        let backend_c = cstr("best");
        let task = cstr("gen");
        let mode = cstr("offline");
        let backend_cfg = audiocpp_backend_config {
            backend: backend_c.as_ptr(),
            device: 0,
            threads: 4,
        };
        let mut session = ptr::null_mut();
        check(
            lib,
            lib.audiocpp_session_create(
                model,
                task.as_ptr(),
                mode.as_ptr(),
                &backend_cfg,
                ptr::null(),
                &mut session,
            ),
            "session_create",
        )?;

        let (mut backend, mut dev_name, mut dev_desc) = (ptr::null(), ptr::null(), ptr::null());
        let mut device = -1;
        check(
            lib,
            lib.audiocpp_session_backend(
                session,
                &mut backend,
                &mut device,
                &mut dev_name,
                &mut dev_desc,
            ),
            "session_backend",
        )?;
        eprintln!(
            "Session backend: {} (device {device}: {})",
            from_cstr(backend),
            from_cstr(dev_name)
        );

        let req = lib.audiocpp_request_create();
        let prompt_c = cstr(prompt);
        let en = cstr("en");
        check(
            lib,
            lib.audiocpp_request_set_text(req, prompt_c.as_ptr(), en.as_ptr()),
            "set_text",
        )?;
        for (k, v) in [
            ("duration_sec", duration_sec),
            ("num_inference_steps", "8"),
            ("seed", "42"),
        ] {
            let kc = cstr(k);
            let vc = cstr(v);
            check(
                lib,
                lib.audiocpp_request_set_option(req, kc.as_ptr(), vc.as_ptr()),
                k,
            )?;
        }

        eprintln!("Generating {duration_sec}s of music for prompt: \"{prompt}\"");
        let t1 = Instant::now();
        let mut result = ptr::null_mut();
        check(
            lib,
            lib.audiocpp_session_run(session, req, &mut result),
            "session_run",
        )?;
        eprintln!("Generated in {:.2?}", t1.elapsed());

        let (mut samples_ptr, mut frames, mut sample_rate, mut channels) = (ptr::null(), 0, 0, 0);
        check(
            lib,
            lib.audiocpp_result_audio(
                result,
                &mut samples_ptr,
                &mut frames,
                &mut sample_rate,
                &mut channels,
            ),
            "result_audio",
        )?;
        let len = frames * (channels as usize);
        let samples = if samples_ptr.is_null() || len == 0 {
            &[]
        } else {
            slice::from_raw_parts(samples_ptr, len)
        };

        let duration_sec = frames as f64 / sample_rate as f64;
        let peak = samples.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        eprintln!(
            "Audio: {frames} frames ({duration_sec:.2}s), {sample_rate} Hz, {channels} ch, peak={peak:.3}"
        );

        write_pcm16_wav(&out_path, samples, sample_rate as u32, channels as u16)?;
        println!("Wrote {}", out_path.display());

        lib.audiocpp_result_free(result);
        lib.audiocpp_request_free(req);
        lib.audiocpp_session_free(session);
        lib.audiocpp_model_free(model);
        lib.audiocpp_registry_free(registry);
        lib.audiocpp_log_set(None, ptr::null_mut());
    }
    Ok(())
}

fn check(lib: &AudiocppLib, status: audiocpp_status, step: &str) -> Result<(), String> {
    if status == audiocpp_status::AUDIOCPP_OK {
        Ok(())
    } else {
        Err(format!(
            "{step} failed ({status:?}): {}",
            from_cstr(unsafe { lib.audiocpp_last_error() })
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
