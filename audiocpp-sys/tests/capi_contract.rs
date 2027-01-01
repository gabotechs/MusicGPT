#[cfg(test)]
mod tests {
    use std::ffi::{c_char, c_void};
    use std::fs;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use audiocpp_sys::{
        audiocpp_artifact_kind, audiocpp_log_level, audiocpp_status, AUDIOCPP_ABI_VERSION_MAJOR,
        AUDIOCPP_ABI_VERSION_MINOR, AUDIOCPP_ABI_VERSION_PATCH,
    };

    use crate::fixtures::{api, create_registry, cstr, from_cstr, last_error, lock_runtime};

    #[test]
    fn abi_and_build_version_match_header() {
        let lib = api();
        let expected = (AUDIOCPP_ABI_VERSION_MAJOR << 16)
            | (AUDIOCPP_ABI_VERSION_MINOR << 8)
            | AUDIOCPP_ABI_VERSION_PATCH;

        assert_eq!(unsafe { lib.audiocpp_abi_version() }, expected);
        assert!(!from_cstr(unsafe { lib.audiocpp_build_version() }).is_empty());
    }

    #[test]
    fn status_strings_are_unique_and_non_empty() {
        let lib = api();
        let all = [
            audiocpp_status::AUDIOCPP_OK,
            audiocpp_status::AUDIOCPP_ERR_INVALID_ARGUMENT,
            audiocpp_status::AUDIOCPP_ERR_UNSUPPORTED_FAMILY,
            audiocpp_status::AUDIOCPP_ERR_LOAD_FAILED,
            audiocpp_status::AUDIOCPP_ERR_RUNTIME,
            audiocpp_status::AUDIOCPP_ERR_OUT_OF_MEMORY,
            audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE,
            audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE,
        ];

        let mut names: Vec<String> = all
            .iter()
            .map(|&s| from_cstr(unsafe { lib.audiocpp_status_string(s) }))
            .collect();
        assert!(names.iter().all(|n| !n.is_empty()));
        names.sort();
        names.dedup();
        assert_eq!(names.len(), all.len());
    }

    #[test]
    fn task_vocabulary_distinguishes_null_from_present() {
        let lib = api();
        let count = unsafe { lib.audiocpp_task_count() };

        assert!(count > 0);
        assert!(!unsafe { lib.audiocpp_task_name(0) }.is_null());
        assert!(unsafe { lib.audiocpp_task_name(count) }.is_null());
        let music = cstr("music");
        let missing = cstr("__nonexistent__");
        assert_eq!(
            from_cstr(unsafe { lib.audiocpp_task_from_spec_name(music.as_ptr()) }),
            "gen"
        );
        assert!(unsafe { lib.audiocpp_task_from_spec_name(missing.as_ptr()) }.is_null());
    }

    #[test]
    fn registry_lists_silero_and_rejects_out_of_range() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let count = unsafe { lib.audiocpp_registry_family_count(reg) };

        let mut families = Vec::with_capacity(count);
        for i in 0..count {
            let mut ptr = ptr::null();
            assert_eq!(
                unsafe { lib.audiocpp_registry_family(reg, i, &mut ptr) },
                audiocpp_status::AUDIOCPP_OK
            );
            families.push(from_cstr(ptr));
        }

        let mut out = ptr::null();
        assert!(families.iter().any(|f| f == "silero_vad"));
        assert_eq!(
            unsafe { lib.audiocpp_registry_family(reg, count, &mut out) },
            audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE
        );
        assert!(!last_error().is_empty());
        unsafe { lib.audiocpp_registry_free(reg) };
    }

    #[test]
    fn log_callback_captures_backend_errors() {
        struct LogState {
            count: AtomicUsize,
            last_level: AtomicU32,
        }
        unsafe extern "C" fn on_log(
            level: audiocpp_log_level,
            _text: *const c_char,
            data: *mut c_void,
        ) {
            let state = unsafe { &*(data as *const LogState) };
            state.count.fetch_add(1, Ordering::Relaxed);
            state.last_level.store(level as u32, Ordering::Relaxed);
        }

        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let corrupt_gguf =
            std::env::temp_dir().join(format!("audiocpp_corrupt_{}.gguf", std::process::id()));
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(b"GGUF");
        fs::write(&corrupt_gguf, bytes).unwrap();
        let path = cstr(corrupt_gguf.to_str().unwrap());
        let state = LogState {
            count: AtomicUsize::new(0),
            last_level: AtomicU32::new(u32::MAX),
        };

        unsafe {
            lib.audiocpp_log_set(Some(on_log), (&state as *const LogState) as *mut c_void);
        }
        let mut model = ptr::null_mut();
        let status = unsafe {
            lib.audiocpp_model_load(reg, path.as_ptr(), ptr::null(), ptr::null(), &mut model)
        };
        unsafe {
            lib.audiocpp_log_set(None, ptr::null_mut());
            lib.audiocpp_registry_free(reg);
        }
        let _ = fs::remove_file(&corrupt_gguf);

        assert_ne!(status, audiocpp_status::AUDIOCPP_OK);
        assert!(model.is_null());
        assert!(state.count.load(Ordering::SeqCst) > 0);
        assert_eq!(
            state.last_level.load(Ordering::SeqCst),
            audiocpp_log_level::AUDIOCPP_LOG_LEVEL_ERROR as u32
        );
    }

    #[test]
    fn request_accepts_text_audio_and_style_fields() {
        let lib = api();
        let req = unsafe { lib.audiocpp_request_create() };
        let pcm = [0.0_f32, 0.25, -0.25, 0.5];
        let lofi = cstr("lofi");
        let en = cstr("en");
        let voice = cstr("voice-1");
        let calm = cstr("calm");
        let genre = cstr("genre");
        let jazz = cstr("jazz");

        unsafe {
            assert_eq!(
                lib.audiocpp_request_set_text(req, lofi.as_ptr(), ptr::null()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_text(req, lofi.as_ptr(), en.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_text_language(req, en.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_audio(req, pcm.as_ptr(), 2, 44100, 2),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_voice_audio(req, pcm.as_ptr(), 4, 16000, 1),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_voice_id(req, voice.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_style_language(req, en.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_emotion(req, calm.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_speaking_rate(req, 1.0),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_pitch_shift(req, 0.0),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_energy_scale(req, 1.0),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_style_tag(req, genre.as_ptr(), jazz.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            lib.audiocpp_request_free(req);
        }
    }

    #[test]
    fn request_accepts_artifacts_and_option_arrays() {
        let lib = api();
        let req = unsafe { lib.audiocpp_request_create() };
        let mut idx = usize::MAX;
        let payload = [1u8, 2, 3, 4];
        let melody = cstr("melody");
        let bpm = cstr("bpm");
        let bpm_val = cstr("120");
        let seed = cstr("seed");
        let seed_val = cstr("7");
        let tags_key = cstr("tags");
        let tag_a = cstr("piano");
        let tag_b = cstr("warm");
        let tag_ptrs = [tag_a.as_ptr(), tag_b.as_ptr()];

        unsafe {
            assert_eq!(
                lib.audiocpp_request_add_artifact(
                    req,
                    audiocpp_artifact_kind::AUDIOCPP_ARTIFACT_MIDI,
                    melody.as_ptr(),
                    payload.as_ptr() as *const c_void,
                    payload.len(),
                    &mut idx,
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(idx, 0);
            assert_eq!(
                lib.audiocpp_request_set_artifact_meta(req, idx, bpm.as_ptr(), bpm_val.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_option(req, seed.as_ptr(), seed_val.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_option_array(
                    req,
                    tags_key.as_ptr(),
                    tag_ptrs.as_ptr(),
                    tag_ptrs.len(),
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_request_set_option_array(req, tags_key.as_ptr(), ptr::null(), 0),
                audiocpp_status::AUDIOCPP_OK
            );
            lib.audiocpp_request_free(req);
        }
    }
}
