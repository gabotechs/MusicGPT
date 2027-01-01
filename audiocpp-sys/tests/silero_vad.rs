//! End-to-end Silero VAD integration tests modeled on upstream
//! `0xShug0/audio.cpp`'s `tests/capi/path_test.c`.

#[cfg(test)]
mod tests {
    use std::ffi::{c_char, c_void};
    use std::ptr;

    use audiocpp_sys::{
        audiocpp_backend_config, audiocpp_event, audiocpp_model_config, audiocpp_option_scope,
        audiocpp_status, audiocpp_stream_input_kind, audiocpp_stream_output_kind,
        audiocpp_voice_activity_kind,
    };

    use crate::fixtures::{
        api, audio_request, collect_segments, create_registry, create_vad_session, cstr, fixtures,
        from_cstr, last_error, load_silero_model, lock_runtime,
    };

    unsafe extern "C" fn noop_event_cb(_event: *const audiocpp_event, _user_data: *mut c_void) {}

    #[test]
    fn model_load_rejects_unknown_family() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let family = cstr("no_such_family");
        let path = cstr(fixtures().silero_dir.to_str().unwrap());
        let cfg = audiocpp_model_config {
            family_hint: family.as_ptr(),
            config_id: ptr::null(),
            weight_id: ptr::null(),
            model_spec_override: ptr::null(),
        };

        let mut model = ptr::null_mut();
        let status =
            unsafe { lib.audiocpp_model_load(reg, path.as_ptr(), &cfg, ptr::null(), &mut model) };

        assert_eq!(status, audiocpp_status::AUDIOCPP_ERR_UNSUPPORTED_FAMILY);
        assert!(model.is_null());
        assert!(!last_error().is_empty());
        unsafe { lib.audiocpp_registry_free(reg) };
    }

    #[test]
    fn model_reports_family_and_capabilities() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let vad = cstr("vad");
        let tts = cstr("tts");
        let nonsense = cstr("nonsense");
        let offline = cstr("offline");
        let streaming = cstr("streaming");

        unsafe {
            assert_eq!(from_cstr(lib.audiocpp_model_family(model)), "silero_vad");
            assert_eq!(
                lib.audiocpp_model_supports(model, vad.as_ptr(), offline.as_ptr()),
                1
            );
            assert_eq!(
                lib.audiocpp_model_supports(model, vad.as_ptr(), streaming.as_ptr()),
                1
            );
            assert_eq!(
                lib.audiocpp_model_supports(model, tts.as_ptr(), offline.as_ptr()),
                0
            );
            assert_eq!(
                lib.audiocpp_model_supports(model, nonsense.as_ptr(), offline.as_ptr()),
                0
            );
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn model_introspects_languages_and_options_with_bounds() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);

        unsafe {
            let lang_count = lib.audiocpp_model_language_count(model);
            let mut lang = ptr::null();
            assert_eq!(
                lib.audiocpp_model_language(model, lang_count, &mut lang),
                audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE
            );

            for scope in [
                audiocpp_option_scope::AUDIOCPP_OPTION_SCOPE_REQUEST,
                audiocpp_option_scope::AUDIOCPP_OPTION_SCOPE_SESSION,
                audiocpp_option_scope::AUDIOCPP_OPTION_SCOPE_LOAD,
            ] {
                let count = lib.audiocpp_model_option_count(model, scope);
                let (mut name, mut val, mut desc, mut def, mut min_v, mut max_v) = (
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                );
                let mut required = -1;
                for i in 0..count {
                    assert_eq!(
                        lib.audiocpp_model_option(
                            model,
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
                        audiocpp_status::AUDIOCPP_OK
                    );
                    assert!(!from_cstr(name).is_empty() && (required == 0 || required == 1));
                }
                assert_eq!(
                    lib.audiocpp_model_option(
                        model,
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
                    audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE
                );
            }

            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn session_rejects_malformed_option() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let key = cstr("threshold");
        let val = cstr("not-a-number");
        let task = cstr("vad");
        let mode = cstr("offline");
        let cpu = cstr("cpu");
        let cfg = audiocpp_backend_config {
            backend: cpu.as_ptr(),
            device: 0,
            threads: 2,
        };

        unsafe {
            let opts = lib.audiocpp_options_create();
            assert_eq!(
                lib.audiocpp_options_set(opts, key.as_ptr(), val.as_ptr()),
                audiocpp_status::AUDIOCPP_OK
            );
            let mut session = ptr::null_mut();
            let status = lib.audiocpp_session_create(
                model,
                task.as_ptr(),
                mode.as_ptr(),
                &cfg,
                opts,
                &mut session,
            );
            assert_eq!(status, audiocpp_status::AUDIOCPP_ERR_INVALID_ARGUMENT);
            assert!(session.is_null());
            assert!(last_error().contains("threshold"));

            lib.audiocpp_options_free(opts);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn session_resolves_best_backend_to_concrete_device() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let best_c = cstr("best");
        let task = cstr("vad");
        let mode = cstr("offline");
        let best = audiocpp_backend_config {
            backend: best_c.as_ptr(),
            device: 0,
            threads: 2,
        };

        unsafe {
            let mut session = ptr::null_mut();
            let status = lib.audiocpp_session_create_with_impl(
                model,
                task.as_ptr(),
                mode.as_ptr(),
                &best,
                ptr::null(),
                ptr::null(),
                &mut session,
            );
            assert_eq!(status, audiocpp_status::AUDIOCPP_OK);

            let (mut backend, mut dev_name, mut dev_desc) = (ptr::null(), ptr::null(), ptr::null());
            let mut device = -1;
            assert_eq!(
                lib.audiocpp_session_backend(
                    session,
                    &mut backend,
                    &mut device,
                    &mut dev_name,
                    &mut dev_desc,
                ),
                audiocpp_status::AUDIOCPP_OK
            );

            assert_eq!(
                from_cstr(lib.audiocpp_session_family(session)),
                "silero_vad"
            );
            let backend_str = from_cstr(backend);
            assert!(!backend_str.is_empty() && backend_str != "best");
            assert!(device >= 0);

            lib.audiocpp_session_free(session);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn offline_session_is_deterministic_across_reused_runs() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let session = create_vad_session(model, "offline");
        let clip = &fixtures().clip;
        let req = audio_request(clip);

        unsafe {
            let mut first = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, req, &mut first),
                audiocpp_status::AUDIOCPP_OK
            );
            let mut second = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, req, &mut second),
                audiocpp_status::AUDIOCPP_OK
            );

            let segs_1 = collect_segments(first);
            let segs_2 = collect_segments(second);

            assert!(!segs_1.is_empty());
            assert!(segs_1.windows(2).all(|w| w[0].1 <= w[1].0));
            assert!(segs_1
                .iter()
                .all(|&(s, e)| 0 <= s && s <= e && e <= clip.frames as i64));
            assert_eq!(segs_1, segs_2);

            lib.audiocpp_result_free(first);
            lib.audiocpp_result_free(second);
            lib.audiocpp_request_free(req);
            lib.audiocpp_session_free(session);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn offline_prepare_with_shorter_clip_preserves_full_run() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let session = create_vad_session(model, "offline");
        let clip = &fixtures().clip;
        let full_req = audio_request(clip);

        unsafe {
            let mut baseline = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, full_req, &mut baseline),
                audiocpp_status::AUDIOCPP_OK
            );

            let short_req = lib.audiocpp_request_create();
            let short_frames = clip.frames / 8;
            assert_eq!(
                lib.audiocpp_request_set_audio(
                    short_req,
                    clip.samples.as_ptr(),
                    short_frames,
                    clip.sample_rate,
                    clip.channels,
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_session_prepare(session, short_req),
                audiocpp_status::AUDIOCPP_OK
            );

            let mut after = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, full_req, &mut after),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(collect_segments(baseline), collect_segments(after));

            lib.audiocpp_result_free(baseline);
            lib.audiocpp_result_free(after);
            lib.audiocpp_request_free(short_req);
            lib.audiocpp_request_free(full_req);
            lib.audiocpp_session_free(session);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn offline_result_rejects_out_of_range_and_absent_outputs() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let session = create_vad_session(model, "offline");
        let req = audio_request(&fixtures().clip);

        unsafe {
            let mut res = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, req, &mut res),
                audiocpp_status::AUDIOCPP_OK
            );

            let (mut s, mut e, mut c, mut text) = (0, 0, 0.0, ptr::null::<c_char>());
            let (mut samples, mut frames, mut sr, mut ch) = (ptr::null(), 0, 0, 0);
            let (mut schema, mut data) = (ptr::null(), ptr::null());

            assert_eq!(
                lib.audiocpp_result_segment(
                    res,
                    lib.audiocpp_result_segment_count(res),
                    &mut s,
                    &mut e,
                    &mut c,
                    &mut text,
                ),
                audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE
            );
            assert_eq!(
                lib.audiocpp_result_audio(res, &mut samples, &mut frames, &mut sr, &mut ch),
                audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE
            );
            assert_eq!(
                lib.audiocpp_result_custom_schema(res, &mut schema, &mut data),
                audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE
            );

            lib.audiocpp_result_free(res);
            lib.audiocpp_request_free(req);
            lib.audiocpp_session_free(session);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn offline_session_rejects_streaming_calls() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let session = create_vad_session(model, "offline");
        let clip = &fixtures().clip;

        unsafe {
            let status = lib.audiocpp_stream_push(
                session,
                clip.samples.as_ptr(),
                512,
                clip.sample_rate,
                clip.channels,
                0,
                ptr::null_mut(),
            );
            let cb_status = lib.audiocpp_stream_set_event_callback(
                session,
                Some(noop_event_cb),
                ptr::null_mut(),
            );

            assert_eq!(status, audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE);
            assert_eq!(cb_status, audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE);

            lib.audiocpp_session_free(session);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn streaming_session_emits_vad_events_and_final_segments() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let stream = create_vad_session(model, "streaming");
        let clip = &fixtures().clip;

        unsafe {
            let (mut input, mut output) = (
                audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_NONE,
                audiocpp_stream_output_kind::AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT,
            );
            let (mut chunk_frames, mut chunk_secs) = (0i64, 0.0f64);
            assert_eq!(
                lib.audiocpp_stream_policy(
                    stream,
                    &mut input,
                    &mut output,
                    &mut chunk_frames,
                    &mut chunk_secs,
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                input,
                audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_AUDIO_CHUNKS
            );
            assert!(chunk_frames > 0);
            assert_eq!(
                lib.audiocpp_stream_start(stream, ptr::null()),
                audiocpp_status::AUDIOCPP_OK
            );

            let chunk = chunk_frames as usize;
            let mut activities = 0;
            for offset in (0..=clip.frames - chunk).step_by(chunk) {
                let mut ev = ptr::null_mut();
                assert_eq!(
                    lib.audiocpp_stream_push(
                        stream,
                        clip.samples[offset..offset + chunk].as_ptr(),
                        chunk,
                        clip.sample_rate,
                        clip.channels,
                        offset as i64,
                        &mut ev,
                    ),
                    audiocpp_status::AUDIOCPP_OK
                );
                if !ev.is_null() {
                    let count = lib.audiocpp_event_voice_activity_count(ev);
                    let (mut kind, mut sample, mut prob) = (
                        audiocpp_voice_activity_kind::AUDIOCPP_VOICE_ACTIVITY_SPEECH_START,
                        -1,
                        -1.0,
                    );
                    for i in 0..count {
                        assert_eq!(
                            lib.audiocpp_event_voice_activity(
                                ev,
                                i,
                                &mut kind,
                                &mut sample,
                                &mut prob,
                            ),
                            audiocpp_status::AUDIOCPP_OK
                        );
                        assert!((0.0..=1.0).contains(&prob));
                    }
                    assert_eq!(
                        lib.audiocpp_event_voice_activity(
                            ev,
                            count,
                            &mut kind,
                            &mut sample,
                            &mut prob,
                        ),
                        audiocpp_status::AUDIOCPP_ERR_OUT_OF_RANGE
                    );
                    activities += count;
                    lib.audiocpp_event_free(ev);
                }
            }

            let mut queued = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_stream_next_event(stream, &mut queued),
                audiocpp_status::AUDIOCPP_OK
            );
            if !queued.is_null() {
                lib.audiocpp_event_free(queued);
            }
            let mut final_res = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_stream_finish(stream, &mut final_res),
                audiocpp_status::AUDIOCPP_OK
            );
            let final_segs = if final_res.is_null() {
                0
            } else {
                let n = lib.audiocpp_result_segment_count(final_res);
                lib.audiocpp_result_free(final_res);
                n
            };
            assert!(activities > 0 || final_segs > 0);

            lib.audiocpp_session_free(stream);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn streaming_event_borrowed_result_view_survives_repeated_reads() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let stream = create_vad_session(model, "streaming");
        let clip = &fixtures().clip;

        unsafe {
            let (mut input, mut output, mut chunk_frames, mut chunk_secs) = (
                audiocpp_stream_input_kind::AUDIOCPP_STREAM_INPUT_NONE,
                audiocpp_stream_output_kind::AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT,
                0,
                0.0,
            );
            assert_eq!(
                lib.audiocpp_stream_policy(
                    stream,
                    &mut input,
                    &mut output,
                    &mut chunk_frames,
                    &mut chunk_secs,
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_stream_start(stream, ptr::null()),
                audiocpp_status::AUDIOCPP_OK
            );

            let chunk = chunk_frames as usize;
            let mut ev = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_stream_push(
                    stream,
                    clip.samples[..chunk].as_ptr(),
                    chunk,
                    clip.sample_rate,
                    clip.channels,
                    0,
                    &mut ev,
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            let view = lib.audiocpp_event_as_result(ev);
            assert!(!view.is_null());
            let segs_before = lib.audiocpp_result_segment_count(view);
            let view_after = lib.audiocpp_event_as_result(ev);
            assert_eq!(lib.audiocpp_result_segment_count(view_after), segs_before);

            lib.audiocpp_event_free(ev);
            lib.audiocpp_session_free(stream);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn streaming_session_rejects_offline_and_batch_calls() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let stream = create_vad_session(model, "streaming");

        unsafe {
            let empty_req = lib.audiocpp_request_create();
            let mut run_res = ptr::null_mut();
            let run_status = lib.audiocpp_session_run(stream, empty_req, &mut run_res);
            let batch_status =
                lib.audiocpp_session_run_batch(stream, ptr::null(), 0, ptr::null_mut());

            assert_eq!(lib.audiocpp_session_supports_batch(stream), 0);
            assert_eq!(run_status, audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE);
            assert!(run_res.is_null());
            assert_eq!(batch_status, audiocpp_status::AUDIOCPP_ERR_NOT_AVAILABLE);

            lib.audiocpp_request_free(empty_req);
            lib.audiocpp_session_free(stream);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn streaming_session_accepts_callback_and_reset() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let stream = create_vad_session(model, "streaming");

        unsafe {
            assert_eq!(
                lib.audiocpp_stream_start(stream, ptr::null()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_stream_set_event_callback(
                    stream,
                    Some(noop_event_cb),
                    ptr::null_mut(),
                ),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_stream_set_event_callback(stream, None, ptr::null_mut()),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(
                lib.audiocpp_stream_reset(stream),
                audiocpp_status::AUDIOCPP_OK
            );

            lib.audiocpp_session_free(stream);
            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);
        }
    }

    #[test]
    fn session_survives_dropping_parent_model_and_registry() {
        let _guard = lock_runtime();
        let lib = api();
        let reg = create_registry();
        let model = load_silero_model(reg);
        let session = create_vad_session(model, "offline");
        let req = audio_request(&fixtures().clip);

        unsafe {
            let mut before = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, req, &mut before),
                audiocpp_status::AUDIOCPP_OK
            );
            let before_segs = collect_segments(before);

            lib.audiocpp_model_free(model);
            lib.audiocpp_registry_free(reg);

            let mut after = ptr::null_mut();
            assert_eq!(
                lib.audiocpp_session_run(session, req, &mut after),
                audiocpp_status::AUDIOCPP_OK
            );
            assert_eq!(before_segs, collect_segments(after));

            lib.audiocpp_result_free(before);
            lib.audiocpp_result_free(after);
            lib.audiocpp_request_free(req);
            lib.audiocpp_session_free(session);
        }
    }
}
