#[cfg(test)]
mod tests {
    use std::ffi::{c_char, c_void};
    use std::fs;
    use std::ptr;
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

    use audiocpp_sys::ffi::{self, AudiocppArtifactKind, AudiocppLogLevel, AudiocppStatus};
    use audiocpp_sys::{
        AUDIOCPP_ABI_VERSION_MAJOR, AUDIOCPP_ABI_VERSION_MINOR, AUDIOCPP_ABI_VERSION_PATCH,
    };

    use crate::fixtures::{create_registry, lock_runtime, null_str, some_str};

    #[test]
    fn abi_and_build_version_match_header() {
        let expected = (AUDIOCPP_ABI_VERSION_MAJOR << 16)
            | (AUDIOCPP_ABI_VERSION_MINOR << 8)
            | AUDIOCPP_ABI_VERSION_PATCH;

        assert_eq!(ffi::audiocpp_abi_version(), expected);
        assert!(!ffi::audiocpp_build_version().is_empty());
    }

    #[test]
    fn status_strings_are_unique_and_non_empty() {
        let all = [
            AudiocppStatus::Ok,
            AudiocppStatus::ErrInvalidArgument,
            AudiocppStatus::ErrUnsupportedFamily,
            AudiocppStatus::ErrLoadFailed,
            AudiocppStatus::ErrRuntime,
            AudiocppStatus::ErrOutOfMemory,
            AudiocppStatus::ErrOutOfRange,
            AudiocppStatus::ErrNotAvailable,
        ];

        let mut names: Vec<String> = all
            .iter()
            .map(|&s| ffi::audiocpp_status_string(s))
            .collect();
        assert!(names.iter().all(|n| !n.is_empty()));
        names.sort();
        names.dedup();
        assert_eq!(names.len(), all.len());
    }

    #[test]
    fn task_vocabulary_distinguishes_null_from_present() {
        let count = ffi::audiocpp_task_count();

        assert!(count > 0);
        assert!(ffi::audiocpp_task_name(0).present);
        assert!(!ffi::audiocpp_task_name(count).present);
        assert_eq!(ffi::audiocpp_task_from_spec_name("music"), some_str("gen"));
        assert!(!ffi::audiocpp_task_from_spec_name("__nonexistent__").present);
    }

    #[test]
    fn registry_lists_silero_and_rejects_out_of_range() {
        let _guard = lock_runtime();
        let reg = create_registry();
        let count = ffi::audiocpp_registry_family_count(reg.as_ref().unwrap());

        let mut families = Vec::with_capacity(count);
        let mut name = String::new();
        for i in 0..count {
            assert_eq!(
                ffi::audiocpp_registry_family(reg.as_ref().unwrap(), i, &mut name),
                AudiocppStatus::Ok
            );
            families.push(name.clone());
        }

        assert!(families.iter().any(|f| f == "silero_vad"));
        assert_eq!(
            ffi::audiocpp_registry_family(reg.as_ref().unwrap(), count, &mut name),
            AudiocppStatus::ErrOutOfRange
        );
        assert!(!ffi::audiocpp_last_error().is_empty());
    }

    #[test]
    fn log_callback_captures_backend_errors() {
        struct LogState {
            count: AtomicUsize,
            last_level: AtomicI32,
        }
        extern "C" fn on_log(level: AudiocppLogLevel, _text: *const c_char, data: *mut c_void) {
            let state = unsafe { &*(data as *const LogState) };
            state.count.fetch_add(1, Ordering::Relaxed);
            state.last_level.store(level.repr, Ordering::Relaxed);
        }

        let _guard = lock_runtime();
        let mut reg = create_registry();
        let corrupt_gguf =
            std::env::temp_dir().join(format!("audiocpp_corrupt_{}.gguf", std::process::id()));
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(b"GGUF");
        fs::write(&corrupt_gguf, bytes).unwrap();
        let state = LogState {
            count: AtomicUsize::new(0),
            last_level: AtomicI32::new(-1),
        };

        unsafe {
            ffi::audiocpp_log_set(
                on_log as *const () as usize,
                (&state as *const LogState) as *mut u8,
            );
        }
        let mut status = AudiocppStatus::Ok;
        let model = unsafe {
            ffi::audiocpp_model_load(
                reg.pin_mut(),
                corrupt_gguf.to_str().unwrap(),
                ptr::null(),
                ptr::null(),
                &mut status,
            )
        };
        unsafe { ffi::audiocpp_log_set(0, ptr::null_mut()) };
        let _ = fs::remove_file(&corrupt_gguf);

        assert_ne!(status, AudiocppStatus::Ok);
        assert!(model.is_null());
        assert!(state.count.load(Ordering::SeqCst) > 0);
        assert_eq!(
            state.last_level.load(Ordering::SeqCst),
            AudiocppLogLevel::Error.repr
        );
    }

    #[test]
    fn request_accepts_text_audio_and_style_fields() {
        let mut req = ffi::audiocpp_request_create();
        let pcm = [0.0_f32, 0.25, -0.25, 0.5];

        assert_eq!(
            ffi::audiocpp_request_set_text(req.pin_mut(), "lofi", &null_str()),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_text(req.pin_mut(), "lofi", &some_str("en")),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_text_language(req.pin_mut(), "en"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            unsafe { ffi::audiocpp_request_set_audio(req.pin_mut(), &pcm, 2, 44100, 2) },
            AudiocppStatus::Ok
        );
        assert_eq!(
            unsafe { ffi::audiocpp_request_set_voice_audio(req.pin_mut(), &pcm, 4, 16000, 1) },
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_voice_id(req.pin_mut(), "voice-1"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_style_language(req.pin_mut(), "en"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_emotion(req.pin_mut(), "calm"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_speaking_rate(req.pin_mut(), 1.0),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_pitch_shift(req.pin_mut(), 0.0),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_energy_scale(req.pin_mut(), 1.0),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_style_tag(req.pin_mut(), "genre", "jazz"),
            AudiocppStatus::Ok
        );
    }

    #[test]
    fn request_accepts_artifacts_and_option_arrays() {
        let mut req = ffi::audiocpp_request_create();
        let mut idx = usize::MAX;
        let tags = vec!["piano".to_string(), "warm".to_string()];

        assert_eq!(
            ffi::audiocpp_request_add_artifact(
                req.pin_mut(),
                AudiocppArtifactKind::Midi,
                "melody",
                &[1, 2, 3, 4],
                &mut idx
            ),
            AudiocppStatus::Ok
        );
        assert_eq!(idx, 0);
        assert_eq!(
            ffi::audiocpp_request_set_artifact_meta(req.pin_mut(), idx, "bpm", "120"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_option(req.pin_mut(), "seed", "7"),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_option_array(req.pin_mut(), "tags", &tags),
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_request_set_option_array(req.pin_mut(), "tags", &[]),
            AudiocppStatus::Ok
        );
    }
}
