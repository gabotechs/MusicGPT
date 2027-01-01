#[cfg(test)]
mod tests {
    use std::fs;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    use audiocpp::{
        abi_version, build_version, clear_log_callback, init_from, is_initialized,
        set_log_callback, task_from_spec_name, task_names, LogLevel, ModelConfig, OptionScope,
        Registry, Request, Status, StreamInputKind, AUDIOCPP_ABI_VERSION_MAJOR,
        AUDIOCPP_ABI_VERSION_MINOR, AUDIOCPP_ABI_VERSION_PATCH,
    };

    #[test]
    fn version_and_task_vocabulary() {
        ensure_initialized();
        let expected = (AUDIOCPP_ABI_VERSION_MAJOR << 16)
            | (AUDIOCPP_ABI_VERSION_MINOR << 8)
            | AUDIOCPP_ABI_VERSION_PATCH;

        assert_eq!(abi_version(), expected);
        assert!(!build_version().is_empty());
        assert!(!task_names().is_empty());
        assert_eq!(task_from_spec_name("music").as_deref(), Some("gen"));
        assert_eq!(task_from_spec_name("__nonexistent__"), None);
    }

    #[test]
    fn log_callback_receives_errors_and_clears_cleanly() {
        let _guard = lock_runtime();
        ensure_initialized();
        let mut reg = Registry::new().unwrap();
        let corrupt =
            std::env::temp_dir().join(format!("audiocpp_safe_corrupt_{}.gguf", std::process::id()));
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(b"GGUF");
        fs::write(&corrupt, bytes).unwrap();

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        set_log_callback(move |level, msg| {
            if level == LogLevel::Error && !msg.is_empty() {
                hits_cb.fetch_add(1, Ordering::Relaxed);
            }
        });

        let res = reg.load_model(&corrupt, None, None);
        clear_log_callback();
        let _ = fs::remove_file(&corrupt);

        assert!(res.is_err());
        assert!(hits.load(Ordering::SeqCst) > 0);
    }

    #[test]
    fn registry_and_model_introspection() {
        let _guard = lock_runtime();
        let (reg, model) = load_silero();

        assert!(reg.families().unwrap().iter().any(|f| f == "silero_vad"));
        assert_eq!(model.family(), "silero_vad");
        assert!(model.supports("vad", "offline"));
        assert!(model.supports("vad", "streaming"));
        assert!(!model.supports("tts", "offline"));
        let _ = model.languages().unwrap();
        assert!(model
            .options(OptionScope::Session)
            .unwrap()
            .iter()
            .all(|o| !o.name.is_empty()));
    }

    #[test]
    fn session_rejects_bad_option_and_resolves_best_backend() {
        let _guard = lock_runtime();
        let (_reg, model) = load_silero();

        let err = model
            .session("vad", "offline")
            .backend("cpu")
            .option("threshold", "not-a-number")
            .build()
            .unwrap_err();
        assert_eq!(err.status, Status::ErrInvalidArgument);
        assert!(err.message.contains("threshold"));

        let session = model
            .session("vad", "offline")
            .backend("best")
            .backend_impl("")
            .build()
            .unwrap();
        let info = session.backend().unwrap();
        assert_eq!(session.family(), "silero_vad");
        assert!(!info.backend.is_empty() && info.backend != "best");
        assert!(info.device >= 0);
    }

    #[test]
    fn offline_vad_is_deterministic_and_survives_parent_drops() {
        let _guard = lock_runtime();
        let (reg, model) = load_silero();
        let mut session = model
            .session("vad", "offline")
            .backend("cpu")
            .build()
            .unwrap();

        let clip = &fixtures().clip;
        let mut req = Request::new();
        req.set_audio(&clip.samples, clip.sample_rate, clip.channels)
            .unwrap();

        let first = session.run(&req).unwrap().segments().unwrap();
        drop(model);
        drop(reg);
        let second = session.run(&req).unwrap().segments().unwrap();

        assert!(!first.is_empty());
        assert_eq!(first, second);
    }

    #[test]
    fn streaming_vad_events_borrowed_result_and_callback_lifecycle() {
        let _guard = lock_runtime();
        let (_reg, model) = load_silero();
        let mut stream = model
            .session("vad", "streaming")
            .backend("cpu")
            .build()
            .unwrap();

        let policy = stream.stream_policy().unwrap();
        assert_eq!(policy.input, StreamInputKind::AudioChunks);
        let chunk = policy.preferred_chunk_samples as usize;

        stream.stream_start(None).unwrap();
        let clip = &fixtures().clip;
        let mut activities = 0;
        let mut checked_result_view = false;

        for offset in (0..=clip.frames - chunk).step_by(chunk) {
            if let Some(ev) = stream
                .stream_push(
                    &clip.samples[offset..offset + chunk],
                    clip.sample_rate,
                    clip.channels,
                    offset as i64,
                    true,
                )
                .unwrap()
            {
                if !checked_result_view {
                    let view = ev.as_result().expect("event should carry result view");
                    let segs = view.segment_count();
                    drop(view);
                    assert_eq!(ev.as_result().unwrap().segment_count(), segs);
                    checked_result_view = true;
                }
                activities += ev.voice_activities().unwrap().len();
            }
        }
        let _ = stream.stream_next_event().unwrap();
        let final_segs = stream
            .stream_finish()
            .unwrap()
            .map_or(0, |r| r.segment_count());
        assert!(activities > 0 || final_segs > 0);
        assert!(checked_result_view);

        stream.set_event_callback(|_ev| {}).unwrap();
        stream.clear_event_callback().unwrap();
        stream.stream_reset().unwrap();
    }

    // ------------------------------------------------------------------
    // Shared fixture loader (reuses target/audiocpp-test-fixtures/v0.9.9)
    // ------------------------------------------------------------------

    const UPSTREAM_TAG: &str = "v0.9.9";
    static RUNTIME_LOCK: Mutex<()> = Mutex::new(());
    static FIXTURES_LOCK: Mutex<()> = Mutex::new(());
    static FIXTURES: OnceLock<Fixtures> = OnceLock::new();

    struct AudioClip {
        samples: Vec<f32>,
        frames: usize,
        sample_rate: i32,
        channels: i32,
    }

    struct Fixtures {
        silero_dir: PathBuf,
        clip: AudioClip,
    }

    fn lock_runtime() -> MutexGuard<'static, ()> {
        RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn load_silero() -> (Registry, audiocpp::Model) {
        ensure_initialized();
        let mut reg = Registry::new().unwrap();
        let model = reg
            .load_model(
                &fixtures().silero_dir,
                Some(&ModelConfig::with_family("silero_vad")),
                None,
            )
            .unwrap();
        (reg, model)
    }

    fn ensure_initialized() {
        if is_initialized() {
            return;
        }
        let lib_path = ensure_test_library();
        init_from(&lib_path).expect("failed to initialize audiocpp");
    }

    fn fixture_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join("audiocpp-test-fixtures")
            .join(UPSTREAM_TAG)
    }

    fn ensure_test_library() -> PathBuf {
        if let Ok(custom) = std::env::var("MUSICGPT_AUDIOCPP_LIB") {
            if !custom.is_empty() {
                return PathBuf::from(custom);
            }
        }
        let _guard = FIXTURES_LOCK.lock().unwrap();
        let lib_dir = fixture_root().join("libs");
        let lib_filename = if cfg!(target_os = "macos") {
            "libaudiocpp.dylib"
        } else if cfg!(target_os = "windows") {
            "audiocpp.dll"
        } else {
            "libaudiocpp.so"
        };
        let lib_path = lib_dir.join(lib_filename);
        let marker = lib_dir.join(".installed");
        if marker.exists() && lib_path.exists() {
            return lib_path;
        }

        let archive = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => "audio-v0.9.9-lib-macos-arm64-metal.tar.gz",
            ("macos", "x86_64") => "audio-v0.9.9-lib-macos-x64-cpu.tar.gz",
            ("linux", "x86_64") => "audio-v0.9.9-lib-ubuntu-x64-cpu-portable.tar.gz",
            ("linux", "aarch64") => "audio-v0.9.9-b583f2ff-lib-ubuntu-arm64-cpu-portable.tar.gz",
            ("windows", "x86_64") => "audio-v0.9.9-lib-windows-x64-cpu-portable.zip",
            (os, arch) => panic!("unsupported test target: {os}/{arch}"),
        };
        let url = format!(
            "https://github.com/0xShug0/audio.cpp/releases/download/{UPSTREAM_TAG}/{archive}"
        );
        let _ = fs::remove_dir_all(&lib_dir);
        fs::create_dir_all(&lib_dir).unwrap();

        let archive_path = fixture_root().join(archive);
        download_if_missing(&archive_path, &url);
        extract_libs(&archive_path, &lib_dir);
        let _ = fs::remove_file(&archive_path);
        fs::write(&marker, &url).unwrap();
        lib_path
    }

    fn extract_libs(archive_path: &Path, dest_dir: &Path) {
        if archive_path.extension().and_then(|e| e.to_str()) == Some("zip") {
            let file = fs::File::open(archive_path).unwrap();
            let mut zip = zip::ZipArchive::new(file).unwrap();
            for i in 0..zip.len() {
                let mut entry = zip.by_index(i).unwrap();
                let name = entry.name().replace('\\', "/");
                let Some(rel) = name.trim_start_matches("./").strip_prefix("libs/") else {
                    continue;
                };
                if rel.is_empty() || entry.is_dir() {
                    continue;
                }
                let out = dest_dir.join(rel);
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                io::copy(&mut entry, &mut fs::File::create(&out).unwrap()).unwrap();
            }
        } else {
            let file = fs::File::open(archive_path).unwrap();
            let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
            for entry in tar.entries().unwrap() {
                let mut entry = entry.unwrap();
                let path = entry.path().unwrap().into_owned();
                let normalized = path.to_string_lossy();
                let Some(rel) = normalized.trim_start_matches("./").strip_prefix("libs/") else {
                    continue;
                };
                if rel.is_empty() {
                    continue;
                }
                let out = dest_dir.join(rel);
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                entry.unpack(&out).unwrap();
            }
        }
    }

    fn fixtures() -> &'static Fixtures {
        if let Some(f) = FIXTURES.get() {
            return f;
        }
        let _guard = FIXTURES_LOCK.lock().unwrap();
        FIXTURES.get_or_init(|| {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("target")
                .join("audiocpp-test-fixtures")
                .join(UPSTREAM_TAG);
            let silero_dir = root.join("silero_vad");
            fs::create_dir_all(&silero_dir).unwrap();

            let base = format!(
                "https://raw.githubusercontent.com/0xShug0/audio.cpp/{UPSTREAM_TAG}/assets"
            );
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

    fn download_if_missing(dest: &Path, url: &str) {
        if dest.exists() {
            return;
        }
        let tmp = dest.with_extension("part");
        let mut resp = reqwest::blocking::get(url)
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
}
