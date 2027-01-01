#[cfg(test)]
mod tests {
    use std::fs;

    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{run_cli, snapshot_settings, TestDaemon};

    #[test]
    fn rejects_non_ask_model() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();
        let wav = tmp.path().join("clip.wav");
        fs::write(&wav, b"placeholder").unwrap();

        let err = run_cli(
            tmp.path(),
            &[
                "ask",
                wav.to_str().unwrap(),
                "what genre is this?",
                "--model",
                "stable-audio-3-small",
                "--backend",
                "cpu",
            ],
        )
        .unwrap_err();
        assert_snapshot!(
            err,
            @"'stable-audio-3-small' is not an audio Q&A model; use `audio-flamingo-next` or `music-flamingo-2601` with `musicgpt ask`"
        );
    }

    #[test]
    fn reports_invalid_wav_from_daemon_and_keeps_daemon_healthy() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();
        let (daemon, _) = TestDaemon::start(tmp.path(), &["--keep-alive", "0"]);

        let bad_wav = tmp.path().join("bad.wav");
        fs::write(&bad_wav, b"not-a-valid-wav").unwrap();
        let err = run_cli(
            tmp.path(),
            &[
                "ask",
                bad_wav.to_str().unwrap(),
                "what is this?",
                "--backend",
                "cpu",
            ],
        )
        .unwrap_err();
        assert_snapshot!(
            err,
            @"daemon error: invalid input wav: wav codec error: Ill-formed WAVE file: no RIFF tag found"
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
}
