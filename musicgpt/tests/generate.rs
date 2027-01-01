#[cfg(test)]
mod tests {
    use insta::assert_snapshot;
    use musicgpt::RunOutcome;
    use tempfile::TempDir;

    use crate::common::{
        assert_non_silent_wav, lock_inference, run_cli, snapshot_settings, strip_download_stage,
        ModelHome, TestDaemon,
    };

    #[test]
    fn rejects_missing_prompt() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let err = run_cli(tmp.path(), &[]).unwrap_err();
        assert_snapshot!(
            err,
            @"a <PROMPT> or subcommand is required (try `musicgpt --help`, `musicgpt ask`, `musicgpt extract`, `musicgpt daemon`, or `musicgpt models`)"
        );
    }

    #[test]
    fn rejects_non_generation_models() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let ask_err = run_cli(
            tmp.path(),
            &["jazz", "--model", "audio-flamingo-next", "--backend", "cpu"],
        )
        .unwrap_err();
        assert_snapshot!(
            ask_err,
            @"'audio-flamingo-next' is an audio Q&A model; use `musicgpt ask <audio> <question> --model audio-flamingo-next`"
        );

        let extract_err = run_cli(
            tmp.path(),
            &["drums", "--model", "sam-audio-small", "--backend", "cpu"],
        )
        .unwrap_err();
        assert_snapshot!(
            extract_err,
            @"'sam-audio-small' is an audio extraction model; use `musicgpt extract <audio> <prompt> --model sam-audio-small`"
        );
    }

    #[test]
    fn generates_offline_audio_caches_model_and_unloads() {
        let _inference = lock_inference();
        let home = ModelHome::new();
        let _guard = snapshot_settings(home.path()).bind_to_scope();
        let (daemon, _) = TestDaemon::start(home.path(), &["--keep-alive", "0"]);

        let out_first = home.path().join("first.wav");
        let first = strip_download_stage(
            run_cli(
                home.path(),
                &[
                    "warm piano chord",
                    "--model",
                    "stable-audio-3-small",
                    "--secs",
                    "1",
                    "--seed",
                    "42",
                    "--backend",
                    "cpu",
                    "-o",
                    out_first.to_str().unwrap(),
                ],
            )
            .unwrap(),
        );
        assert_snapshot!(first, @"
        outcome:
          generate
            model: stable-audio-3-small
            output: <HOME>/first.wav
            audio: 44100 frames (44100 Hz, 2 ch, 1 chunks)
            daemon: connected
        stages:
          - daemon.connect (<DURATION>) [http://127.0.0.1:<PORT>]
          - model.load (<DURATION>) [stable-audio-3-small]
          - session.init (<DURATION>) [cpu/offline]
          - inference (<DURATION>) [gen/offline]
          - output.write (<DURATION>) [<HOME>/first.wav]
        total: <DURATION>
        ");
        assert_non_silent_wav(&out_first, 44_100, 2, 44_100);

        let out_second = home.path().join("second.wav");
        let second = run_cli(
            home.path(),
            &[
                "soft acoustic guitar",
                "--model",
                "stable-audio-3-small",
                "--secs",
                "1",
                "--seed",
                "7",
                "--backend",
                "cpu",
                "-o",
                out_second.to_str().unwrap(),
            ],
        )
        .unwrap();
        assert_snapshot!(second, @"
        outcome:
          generate
            model: stable-audio-3-small
            output: <HOME>/second.wav
            audio: 44100 frames (44100 Hz, 2 ch, 1 chunks)
            daemon: connected
        stages:
          - daemon.connect (<DURATION>) [http://127.0.0.1:<PORT>]
          - model.load (<DURATION>) [cache hit]
          - session.init (<DURATION>) [cache hit]
          - inference (<DURATION>) [gen/offline]
          - output.write (<DURATION>) [<HOME>/second.wav]
        total: <DURATION>
        ");
        assert_non_silent_wav(&out_second, 44_100, 2, 44_100);

        let status = run_cli(home.path(), &["daemon", "status"]).unwrap();
        if let RunOutcome::DaemonStatus(ref s) = status.outcome {
            let daemon_mem = s.memory_bytes.expect("daemon should report memory_bytes");
            let daemon_peak = s
                .peak_memory_bytes
                .expect("daemon should report peak_memory_bytes");
            assert!(daemon_mem > 0);
            assert!(daemon_peak >= daemon_mem);
            assert_eq!(s.loaded_models.len(), 1);
            let loaded = &s.loaded_models[0];
            assert!(loaded.file_bytes > 1_000_000_000);
            assert!(
                loaded.memory_bytes.unwrap_or(0) > 0,
                "expected loaded model memory_bytes > 0"
            );
            assert_eq!(loaded.sessions.len(), 1);
            assert_eq!(loaded.sessions[0].backend, "cpu");
        } else {
            panic!("expected DaemonStatus outcome");
        }
        assert_snapshot!(status, @"
        outcome:
          daemon.status
            running: true
            pid: <PID>
            addr: 127.0.0.1:<PORT>
            memory: <MEM> (peak <MEM>)
            slots: 1/1
            keep_alive: forever
            loaded:
              - stable-audio-3-small (<MEM> RAM, 1.57 GiB file, 1 session: gen/offline on cpu, idle <IDLE>)
        stages:
          - daemon.status (<DURATION>) [127.0.0.1:<PORT>]
        total: <DURATION>
        ");

        let unloaded = run_cli(home.path(), &["daemon", "unload"]).unwrap();
        assert_snapshot!(unloaded, @"
        outcome:
          daemon.unloaded
            count: 1
        stages:
          - daemon.unload (<DURATION>)
        total: <DURATION>
        ");

        daemon.stop();
    }

    #[test]
    fn generates_streaming_audio_with_magenta_rt2_small() {
        let _inference = lock_inference();
        let home = ModelHome::new();
        let _guard = snapshot_settings(home.path()).bind_to_scope();
        let (daemon, _) = TestDaemon::start(home.path(), &["--keep-alive", "0"]);

        let out = home.path().join("streamed.wav");
        let report = strip_download_stage(
            run_cli(
                home.path(),
                &[
                    "funky bass groove",
                    "--model",
                    "magenta-rt2-small",
                    "--secs",
                    "2",
                    "--seed",
                    "42",
                    "--backend",
                    "cpu",
                    "-o",
                    out.to_str().unwrap(),
                ],
            )
            .unwrap(),
        );
        assert_snapshot!(report, @"
        outcome:
          generate
            model: magenta-rt2-small
            output: <HOME>/streamed.wav
            audio: 96000 frames (48000 Hz, 2 ch, 13 chunks)
            daemon: connected
        stages:
          - daemon.connect (<DURATION>) [http://127.0.0.1:<PORT>]
          - model.load (<DURATION>) [magenta-rt2-small]
          - session.init (<DURATION>) [cpu/streaming]
          - inference (<DURATION>) [gen/streaming]
          - output.write (<DURATION>) [<HOME>/streamed.wav]
        total: <DURATION>
        ");
        assert_non_silent_wav(&out, 48_000, 2, 96_000);

        daemon.stop();
    }
}
