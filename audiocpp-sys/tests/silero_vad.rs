//! End-to-end Silero VAD integration tests modeled on upstream
//! `0xShug0/audio.cpp`'s `tests/capi/path_test.c`.

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr;

    use audiocpp_sys::ffi::{
        self, AudiocppOptionScope, AudiocppStatus, AudiocppStreamInputKind,
        AudiocppStreamOutputKind, AudiocppVoiceActivityKind, BackendConfig, ModelConfig,
    };

    use crate::fixtures::{
        audio_request, collect_segments, cpu_backend, create_registry, create_vad_session,
        fixtures, load_silero_model, lock_runtime, null_str, some_str,
    };

    extern "C" fn noop_event_cb(_event: usize, _user_data: *mut c_void) {}

    #[test]
    fn model_load_rejects_unknown_family() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let cfg = ModelConfig {
            family_hint: some_str("no_such_family"),
            config_id: null_str(),
            weight_id: null_str(),
            model_spec_override: null_str(),
        };

        let mut status = AudiocppStatus::Ok;
        let model = unsafe {
            ffi::audiocpp_model_load(
                reg.pin_mut(),
                fixtures().silero_dir.to_str().unwrap(),
                &cfg,
                ptr::null(),
                &mut status,
            )
        };

        assert_eq!(status, AudiocppStatus::ErrUnsupportedFamily);
        assert!(model.is_null());
        assert!(!ffi::audiocpp_last_error().is_empty());
    }

    #[test]
    fn model_reports_family_and_capabilities() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let m = model.as_ref().unwrap();

        assert_eq!(ffi::audiocpp_model_family(m), "silero_vad");
        assert_eq!(ffi::audiocpp_model_supports(m, "vad", "offline"), 1);
        assert_eq!(ffi::audiocpp_model_supports(m, "vad", "streaming"), 1);
        assert_eq!(ffi::audiocpp_model_supports(m, "tts", "offline"), 0);
        assert_eq!(ffi::audiocpp_model_supports(m, "nonsense", "offline"), 0);
    }

    #[test]
    fn model_introspects_languages_and_options_with_bounds() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let m = model.as_ref().unwrap();

        let lang_count = ffi::audiocpp_model_language_count(m);
        let mut lang = String::new();
        assert_eq!(
            ffi::audiocpp_model_language(m, lang_count, &mut lang),
            AudiocppStatus::ErrOutOfRange
        );

        for scope in [
            AudiocppOptionScope::Request,
            AudiocppOptionScope::Session,
            AudiocppOptionScope::Load,
        ] {
            let count = ffi::audiocpp_model_option_count(m, scope);
            let (mut name, mut val, mut desc, mut def, mut min_v, mut max_v) = Default::default();
            let mut required = -1;
            for i in 0..count {
                assert_eq!(
                    ffi::audiocpp_model_option(
                        m,
                        scope,
                        i,
                        &mut name,
                        &mut val,
                        &mut desc,
                        &mut def,
                        &mut min_v,
                        &mut max_v,
                        &mut required,
                    ),
                    AudiocppStatus::Ok
                );
                assert!(!name.is_empty() && (required == 0 || required == 1));
            }
            assert_eq!(
                ffi::audiocpp_model_option(
                    m,
                    scope,
                    count,
                    &mut name,
                    &mut val,
                    &mut desc,
                    &mut def,
                    &mut min_v,
                    &mut max_v,
                    &mut required,
                ),
                AudiocppStatus::ErrOutOfRange
            );
        }
    }

    #[test]
    fn session_rejects_malformed_option() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut opts = ffi::audiocpp_options_create();
        assert_eq!(
            ffi::audiocpp_options_set(opts.pin_mut(), "threshold", "not-a-number"),
            AudiocppStatus::Ok
        );

        let mut status = AudiocppStatus::Ok;
        let session = unsafe {
            ffi::audiocpp_session_create(
                model.as_ref().unwrap(),
                "vad",
                "offline",
                &cpu_backend(),
                opts.as_ref().unwrap(),
                &mut status,
            )
        };

        assert_eq!(status, AudiocppStatus::ErrInvalidArgument);
        assert!(session.is_null());
        assert!(ffi::audiocpp_last_error().contains("threshold"));
    }

    #[test]
    fn session_resolves_best_backend_to_concrete_device() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let best = BackendConfig {
            backend: some_str("best"),
            device: 0,
            threads: 2,
        };

        let mut status = AudiocppStatus::Ok;
        let session = unsafe {
            ffi::audiocpp_session_create_with_impl(
                model.as_ref().unwrap(),
                "vad",
                "offline",
                &best,
                &null_str(),
                ptr::null(),
                &mut status,
            )
        };
        assert_eq!(status, AudiocppStatus::Ok);

        let (mut backend, mut dev_name, mut dev_desc) = Default::default();
        let mut device = -1;
        assert_eq!(
            ffi::audiocpp_session_backend(
                session.as_ref().unwrap(),
                &mut backend,
                &mut device,
                &mut dev_name,
                &mut dev_desc,
            ),
            AudiocppStatus::Ok
        );

        assert_eq!(
            ffi::audiocpp_session_family(session.as_ref().unwrap()),
            "silero_vad"
        );
        assert!(!backend.is_empty() && backend != "best");
        assert!(device >= 0);
    }

    #[test]
    fn offline_session_is_deterministic_across_reused_runs() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut session = create_vad_session(&model, "offline");
        let clip = &fixtures().clip;
        let req = audio_request(clip);

        let mut status = AudiocppStatus::ErrRuntime;
        let first =
            ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        let second =
            ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);

        let segs_1 = collect_segments(first.as_ref().unwrap());
        let segs_2 = collect_segments(second.as_ref().unwrap());

        assert!(!segs_1.is_empty());
        assert!(segs_1.windows(2).all(|w| w[0].1 <= w[1].0));
        assert!(segs_1
            .iter()
            .all(|&(s, e)| 0 <= s && s <= e && e <= clip.frames as i64));
        assert_eq!(segs_1, segs_2);
    }

    #[test]
    fn offline_prepare_with_shorter_clip_preserves_full_run() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut session = create_vad_session(&model, "offline");
        let clip = &fixtures().clip;
        let full_req = audio_request(clip);

        let mut status = AudiocppStatus::ErrRuntime;
        let baseline =
            ffi::audiocpp_session_run(session.pin_mut(), full_req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);

        let mut short_req = ffi::audiocpp_request_create();
        let short_frames = clip.frames / 8;
        assert_eq!(
            unsafe {
                ffi::audiocpp_request_set_audio(
                    short_req.pin_mut(),
                    &clip.samples[..short_frames],
                    short_frames,
                    clip.sample_rate,
                    clip.channels,
                )
            },
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_session_prepare(session.pin_mut(), short_req.as_ref().unwrap()),
            AudiocppStatus::Ok
        );

        let after =
            ffi::audiocpp_session_run(session.pin_mut(), full_req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        assert_eq!(
            collect_segments(baseline.as_ref().unwrap()),
            collect_segments(after.as_ref().unwrap())
        );
    }

    #[test]
    fn offline_result_rejects_out_of_range_and_absent_outputs() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut session = create_vad_session(&model, "offline");
        let req = audio_request(&fixtures().clip);

        let mut status = AudiocppStatus::ErrRuntime;
        let res = ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        let r = res.as_ref().unwrap();

        let (mut s, mut e, mut c, mut text) = (0, 0, 0.0, String::new());
        let (mut frames, mut sr, mut ch) = (0, 0, 0);
        let (mut schema, mut data) = (String::new(), String::new());

        assert_eq!(
            ffi::audiocpp_result_segment(
                r,
                ffi::audiocpp_result_segment_count(r),
                &mut s,
                &mut e,
                &mut c,
                &mut text
            ),
            AudiocppStatus::ErrOutOfRange
        );
        let _ = ffi::audiocpp_result_audio(r, &mut frames, &mut sr, &mut ch, &mut status);
        assert_eq!(status, AudiocppStatus::ErrNotAvailable);
        assert_eq!(
            ffi::audiocpp_result_custom_schema(r, &mut schema, &mut data),
            AudiocppStatus::ErrNotAvailable
        );
    }

    #[test]
    fn offline_session_rejects_streaming_calls() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut session = create_vad_session(&model, "offline");
        let clip = &fixtures().clip;

        let mut status = AudiocppStatus::Ok;
        let ev = unsafe {
            ffi::audiocpp_stream_push(
                session.pin_mut(),
                &clip.samples[..512],
                512,
                clip.sample_rate,
                clip.channels,
                0,
                false,
                &mut status,
            )
        };
        let cb_status = unsafe {
            ffi::audiocpp_stream_set_event_callback(
                session.pin_mut(),
                noop_event_cb as *const () as usize,
                ptr::null_mut(),
            )
        };

        assert_eq!(status, AudiocppStatus::ErrNotAvailable);
        assert!(ev.is_null());
        assert_eq!(cb_status, AudiocppStatus::ErrNotAvailable);
    }

    #[test]
    fn streaming_session_emits_vad_events_and_final_segments() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut stream = create_vad_session(&model, "streaming");
        let clip = &fixtures().clip;

        let (mut input, mut output) = (
            AudiocppStreamInputKind::None,
            AudiocppStreamOutputKind::FinalResult,
        );
        let (mut chunk_frames, mut chunk_secs) = (0i64, 0.0f64);
        assert_eq!(
            ffi::audiocpp_stream_policy(
                stream.as_ref().unwrap(),
                &mut input,
                &mut output,
                &mut chunk_frames,
                &mut chunk_secs
            ),
            AudiocppStatus::Ok
        );
        assert_eq!(input, AudiocppStreamInputKind::AudioChunks);
        assert!(chunk_frames > 0);
        assert_eq!(
            unsafe { ffi::audiocpp_stream_start(stream.pin_mut(), ptr::null()) },
            AudiocppStatus::Ok
        );

        let chunk = chunk_frames as usize;
        let mut status = AudiocppStatus::Ok;
        let mut activities = 0;
        for offset in (0..=clip.frames - chunk).step_by(chunk) {
            let ev = unsafe {
                ffi::audiocpp_stream_push(
                    stream.pin_mut(),
                    &clip.samples[offset..offset + chunk],
                    chunk,
                    clip.sample_rate,
                    clip.channels,
                    offset as i64,
                    true,
                    &mut status,
                )
            };
            assert_eq!(status, AudiocppStatus::Ok);
            if let Some(ev) = ev.as_ref() {
                let count = ffi::audiocpp_event_voice_activity_count(ev);
                let (mut kind, mut sample, mut prob) =
                    (AudiocppVoiceActivityKind::SpeechStart, -1, -1.0);
                for i in 0..count {
                    assert_eq!(
                        ffi::audiocpp_event_voice_activity(
                            ev,
                            i,
                            &mut kind,
                            &mut sample,
                            &mut prob
                        ),
                        AudiocppStatus::Ok
                    );
                    assert!((0.0..=1.0).contains(&prob));
                }
                assert_eq!(
                    ffi::audiocpp_event_voice_activity(
                        ev,
                        count,
                        &mut kind,
                        &mut sample,
                        &mut prob
                    ),
                    AudiocppStatus::ErrOutOfRange
                );
                activities += count;
            }
        }

        let _ = ffi::audiocpp_stream_next_event(stream.pin_mut(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        let final_res = ffi::audiocpp_stream_finish(stream.pin_mut(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        let final_segs = final_res
            .as_ref()
            .map_or(0, ffi::audiocpp_result_segment_count);

        assert!(activities > 0 || final_segs > 0);
    }

    #[test]
    fn streaming_event_borrowed_result_view_survives_drop() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut stream = create_vad_session(&model, "streaming");
        let clip = &fixtures().clip;

        let (mut input, mut output, mut chunk_frames, mut chunk_secs) = (
            AudiocppStreamInputKind::None,
            AudiocppStreamOutputKind::FinalResult,
            0,
            0.0,
        );
        assert_eq!(
            ffi::audiocpp_stream_policy(
                stream.as_ref().unwrap(),
                &mut input,
                &mut output,
                &mut chunk_frames,
                &mut chunk_secs
            ),
            AudiocppStatus::Ok
        );
        assert_eq!(
            unsafe { ffi::audiocpp_stream_start(stream.pin_mut(), ptr::null()) },
            AudiocppStatus::Ok
        );

        let chunk = chunk_frames as usize;
        let mut status = AudiocppStatus::Ok;
        let ev = unsafe {
            ffi::audiocpp_stream_push(
                stream.pin_mut(),
                &clip.samples[..chunk],
                chunk,
                clip.sample_rate,
                clip.channels,
                0,
                true,
                &mut status,
            )
        };
        assert_eq!(status, AudiocppStatus::Ok);

        let view = unsafe { ffi::audiocpp_event_as_result(ev.as_ref().unwrap()) };
        let segs_before = ffi::audiocpp_result_segment_count(view.as_ref().unwrap());
        drop(view);
        let view_after = unsafe { ffi::audiocpp_event_as_result(ev.as_ref().unwrap()) };

        assert_eq!(
            ffi::audiocpp_result_segment_count(view_after.as_ref().unwrap()),
            segs_before
        );
    }

    #[test]
    fn streaming_session_rejects_offline_and_batch_calls() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut stream = create_vad_session(&model, "streaming");
        let empty_req = ffi::audiocpp_request_create();

        let mut run_status = AudiocppStatus::Ok;
        let run_res = ffi::audiocpp_session_run(
            stream.pin_mut(),
            empty_req.as_ref().unwrap(),
            &mut run_status,
        );
        let mut batch_status = AudiocppStatus::Ok;
        let batch_res =
            unsafe { ffi::audiocpp_session_run_batch(stream.pin_mut(), &[], &mut batch_status) };

        assert_eq!(
            ffi::audiocpp_session_supports_batch(stream.as_ref().unwrap()),
            0
        );
        assert_eq!(run_status, AudiocppStatus::ErrNotAvailable);
        assert!(run_res.is_null());
        assert_eq!(batch_status, AudiocppStatus::ErrNotAvailable);
        assert!(batch_res.is_null());
    }

    #[test]
    fn streaming_session_accepts_callback_and_reset() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut stream = create_vad_session(&model, "streaming");

        assert_eq!(
            unsafe { ffi::audiocpp_stream_start(stream.pin_mut(), ptr::null()) },
            AudiocppStatus::Ok
        );
        assert_eq!(
            unsafe {
                ffi::audiocpp_stream_set_event_callback(
                    stream.pin_mut(),
                    noop_event_cb as *const () as usize,
                    ptr::null_mut(),
                )
            },
            AudiocppStatus::Ok
        );
        assert_eq!(
            unsafe {
                ffi::audiocpp_stream_set_event_callback(stream.pin_mut(), 0, ptr::null_mut())
            },
            AudiocppStatus::Ok
        );
        assert_eq!(
            ffi::audiocpp_stream_reset(stream.pin_mut()),
            AudiocppStatus::Ok
        );
    }

    #[test]
    fn session_survives_dropping_parent_model_and_registry() {
        let _guard = lock_runtime();
        let mut reg = create_registry();
        let model = load_silero_model(&mut reg);
        let mut session = create_vad_session(&model, "offline");
        let req = audio_request(&fixtures().clip);

        let mut status = AudiocppStatus::ErrRuntime;
        let before =
            ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);

        drop(model);
        drop(reg);

        let after =
            ffi::audiocpp_session_run(session.pin_mut(), req.as_ref().unwrap(), &mut status);
        assert_eq!(status, AudiocppStatus::Ok);
        assert_eq!(
            collect_segments(before.as_ref().unwrap()),
            collect_segments(after.as_ref().unwrap())
        );
    }
}
