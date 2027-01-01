#[cfg(test)]
mod tests {
    use std::fs;

    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{
        assert_non_silent_wav, lock_inference, run_cli, snapshot_settings, strip_download_stage,
        write_silent_wav, write_tone_wav, ModelHome, TestDaemon,
    };

    #[test]
    fn rejects_non_extract_model() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();
        let wav = tmp.path().join("clip.wav");
        fs::write(&wav, b"placeholder").unwrap();

        let err = run_cli(
            tmp.path(),
            &[
                "extract",
                wav.to_str().unwrap(),
                "drums",
                "--model",
                "stable-audio-3-small",
                "--backend",
                "cpu",
            ],
        )
        .unwrap_err();
        assert_snapshot!(
            err,
            @"'stable-audio-3-small' is not an extraction model; use `sam-audio-small`, `sam-audio-base`, or `sam-audio-large` with `musicgpt extract`"
        );
    }

    #[test]
    fn daemon_rejects_invalid_wav_and_out_of_range_slice() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();
        let (daemon, _) = TestDaemon::start(tmp.path(), &["--keep-alive", "0"]);

        let bad_wav = tmp.path().join("bad.wav");
        fs::write(&bad_wav, b"not-a-valid-wav").unwrap();
        let bad_wav_err = run_cli(
            tmp.path(),
            &[
                "extract",
                bad_wav.to_str().unwrap(),
                "drums",
                "--backend",
                "cpu",
            ],
        )
        .unwrap_err();
        assert_snapshot!(
            bad_wav_err,
            @"daemon error: invalid input wav: wav codec error: Ill-formed WAVE file: no RIFF tag found"
        );

        // 0.5s valid WAV sliced past its end exercises file open, WAV decode, and slice validation in the daemon.
        let short_wav = tmp.path().join("short.wav");
        write_silent_wav(&short_wav, 16_000, 8_000);
        let slice_err = run_cli(
            tmp.path(),
            &[
                "extract",
                short_wav.to_str().unwrap(),
                "drums",
                "--start",
                "2.0",
                "--end",
                "4.0",
                "--backend",
                "cpu",
            ],
        )
        .unwrap_err();
        assert_snapshot!(
            slice_err,
            @"daemon error: invalid audio slice: empty slice (audio duration is 0.50s)"
        );

        let healthy = run_cli(tmp.path(), &["daemon", "status"]).unwrap();
        assert_snapshot!(healthy, @"
        outcome:
          daemon.status
            running: true
            pid: <PID>
            addr: 127.0.0.1:<PORT>
            memory: <MEM> (peak <MEM>)
            slots: 0/1
            keep_alive: forever
            loaded: (none)
        stages:
          - daemon.status (<DURATION>) [127.0.0.1:<PORT>]
        total: <DURATION>
        ");

        daemon.stop();
    }

    #[test]
    fn extracts_target_and_residual_with_sam_audio_small() {
        let _inference = lock_inference();
        let home = ModelHome::new();
        let _guard = snapshot_settings(home.path()).bind_to_scope();
        let (daemon, _) = TestDaemon::start(home.path(), &["--keep-alive", "0"]);

        let input = home.path().join("tone.wav");
        write_tone_wav(&input, 48_000, 48_000, 440.0);

        let out = home.path().join("target.wav");
        let residual = home.path().join("residual.wav");
        let report = strip_download_stage(
            run_cli(
                home.path(),
                &[
                    "extract",
                    input.to_str().unwrap(),
                    "piano",
                    "--model",
                    "sam-audio-small",
                    "--steps",
                    "2",
                    "--seed",
                    "42",
                    "--low-mem",
                    "--backend",
                    "cpu",
                    "-o",
                    out.to_str().unwrap(),
                    "--residual",
                    residual.to_str().unwrap(),
                ],
            )
            .unwrap(),
        );
        assert_snapshot!(report, @"
        outcome:
          extract
            model: sam-audio-small
            output: <HOME>/target.wav
            residual: <HOME>/residual.wav
            audio: 48000 frames (48000 Hz, 1 ch)
            daemon: connected
        stages:
          - daemon.connect (<DURATION>) [http://127.0.0.1:<PORT>]
          - model.load (<DURATION>) [sam-audio-small]
          - session.init (<DURATION>) [cpu/offline]
          - inference (<DURATION>) [s2s/offline]
          - output.write (<DURATION>) [<HOME>/target.wav]
        total: <DURATION>
        ");
        assert_non_silent_wav(&out, 48_000, 1, 48_000);
        assert_non_silent_wav(&residual, 48_000, 1, 48_000);

        daemon.stop();
    }
}
