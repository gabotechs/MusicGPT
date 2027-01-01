#[cfg(test)]
mod tests {
    use std::fs;

    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{run_cli, snapshot_settings, write_silent_wav, TestDaemon};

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
            slots: 0/1
            keep_alive: forever
            loaded: (none)
        stages:
          - daemon.status (<DURATION>) [127.0.0.1:<PORT>]
        total: <DURATION>
        ");

        daemon.stop();
    }
}
