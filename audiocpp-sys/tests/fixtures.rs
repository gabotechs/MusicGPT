use std::ffi::{c_char, CStr, CString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, MutexGuard, OnceLock};

use audiocpp_sys::{
    audiocpp_backend_config, audiocpp_model, audiocpp_model_config, audiocpp_registry,
    audiocpp_request, audiocpp_result, audiocpp_session, audiocpp_status, AudiocppLib,
};

const UPSTREAM_TAG: &str = "v0.9.9";

// Upstream `audiocpp_log_set` and GGML backend discovery/init mutate process-global state.
static RUNTIME_LOCK: Mutex<()> = Mutex::new(());
static FIXTURES_LOCK: Mutex<()> = Mutex::new(());
static FIXTURES: OnceLock<Fixtures> = OnceLock::new();

pub struct AudioClip {
    pub samples: Vec<f32>,
    pub frames: usize,
    pub sample_rate: i32,
    pub channels: i32,
}

pub struct Fixtures {
    pub silero_dir: PathBuf,
    pub clip: AudioClip,
}

pub fn lock_runtime() -> MutexGuard<'static, ()> {
    RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn api() -> &'static AudiocppLib {
    audiocpp_sys::lib()
}

pub fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

pub fn from_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

pub fn last_error() -> String {
    from_cstr(unsafe { api().audiocpp_last_error() })
}

pub fn create_registry() -> *mut audiocpp_registry {
    let mut reg = ptr::null_mut();
    let status = unsafe { api().audiocpp_registry_create(ptr::null(), &mut reg) };
    assert_eq!(status, audiocpp_status::AUDIOCPP_OK, "{}", last_error());
    assert!(!reg.is_null());
    reg
}

pub fn load_silero_model(reg: *mut audiocpp_registry) -> *mut audiocpp_model {
    let family = cstr("silero_vad");
    let path = cstr(fixtures().silero_dir.to_str().unwrap());
    let cfg = audiocpp_model_config {
        family_hint: family.as_ptr(),
        config_id: ptr::null(),
        weight_id: ptr::null(),
        model_spec_override: ptr::null(),
    };
    let mut model = ptr::null_mut();
    let status =
        unsafe { api().audiocpp_model_load(reg, path.as_ptr(), &cfg, ptr::null(), &mut model) };
    assert_eq!(status, audiocpp_status::AUDIOCPP_OK, "{}", last_error());
    assert!(!model.is_null());
    model
}

pub fn create_vad_session(model: *const audiocpp_model, mode: &str) -> *mut audiocpp_session {
    let task = cstr("vad");
    let mode_c = cstr(mode);
    let backend = cstr("cpu");
    let cfg = audiocpp_backend_config {
        backend: backend.as_ptr(),
        device: 0,
        threads: 2,
    };
    let mut session = ptr::null_mut();
    let status = unsafe {
        api().audiocpp_session_create(
            model,
            task.as_ptr(),
            mode_c.as_ptr(),
            &cfg,
            ptr::null(),
            &mut session,
        )
    };
    assert_eq!(status, audiocpp_status::AUDIOCPP_OK, "{}", last_error());
    assert!(!session.is_null());
    session
}

pub fn audio_request(clip: &AudioClip) -> *mut audiocpp_request {
    let req = unsafe { api().audiocpp_request_create() };
    assert!(!req.is_null());
    let status = unsafe {
        api().audiocpp_request_set_audio(
            req,
            clip.samples.as_ptr(),
            clip.frames,
            clip.sample_rate,
            clip.channels,
        )
    };
    assert_eq!(status, audiocpp_status::AUDIOCPP_OK);
    req
}

pub fn collect_segments(result: *const audiocpp_result) -> Vec<(i64, i64)> {
    let count = unsafe { api().audiocpp_result_segment_count(result) };
    (0..count)
        .map(|i| {
            let (mut start, mut end, mut conf, mut text) =
                (-1i64, -1i64, -1.0f32, ptr::null::<c_char>());
            let status = unsafe {
                api().audiocpp_result_segment(result, i, &mut start, &mut end, &mut conf, &mut text)
            };
            assert_eq!(status, audiocpp_status::AUDIOCPP_OK);
            (start, end)
        })
        .collect()
}

pub fn fixtures() -> &'static Fixtures {
    if let Some(f) = FIXTURES.get() {
        return f;
    }
    let _guard = FIXTURES_LOCK.lock().unwrap();
    FIXTURES.get_or_init(|| {
        let root = fixture_root();
        let silero_dir = root.join("silero_vad");
        fs::create_dir_all(&silero_dir).unwrap();

        let base =
            format!("https://raw.githubusercontent.com/0xShug0/audio.cpp/{UPSTREAM_TAG}/assets");
        download_if_missing(
            &silero_dir.join("silero_vad_16k.safetensors"),
            &format!("{base}/framework/models/silero_vad/silero_vad_16k.safetensors"),
        );
        let wav_path = root.join("sample_16k.wav");
        download_if_missing(&wav_path, &format!("{base}/resources/sample_16k.wav"));

        Fixtures {
            silero_dir,
            clip: load_pcm16_wav(&wav_path),
        }
    })
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target")
        .join("audiocpp-test-fixtures")
        .join(UPSTREAM_TAG)
}

fn download_if_missing(dest: &Path, url: &str) {
    if dest.exists() {
        return;
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let tmp = dest.with_extension("part");
    let mut resp = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .unwrap()
        .get(url)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap();
    io::copy(&mut resp, &mut fs::File::create(&tmp).unwrap()).unwrap();
    fs::rename(&tmp, dest).unwrap();
}

fn load_pcm16_wav(path: &Path) -> AudioClip {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let (mut pos, mut channels, mut sample_rate, mut bits) = (12usize, 0u16, 0u32, 0u16);
    let mut pcm: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
        } else if id == b"data" {
            pcm = Some(&bytes[pos..pos + size]);
            break;
        }
        pos += size + (size & 1);
    }

    assert!(bits == 16 && channels > 0 && sample_rate > 0);
    let samples: Vec<f32> = pcm
        .expect("missing WAV data chunk")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
        .collect();
    AudioClip {
        frames: samples.len() / channels as usize,
        samples,
        sample_rate: sample_rate as i32,
        channels: channels as i32,
    }
}
