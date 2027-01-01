#[cfg(test)]
mod tests {
    use std::fs;

    use insta::assert_snapshot;
    use tempfile::TempDir;

    use crate::common::{run_cli, snapshot_settings, TestDaemon};

    #[test]
    fn lifecycle_status_unload_and_clean_shutdown() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let before = run_cli(tmp.path(), &["daemon", "status"]).unwrap();
        assert_snapshot!(before, @"
        outcome:
          daemon.status
            running: false
        stages:
          - daemon.status (<DURATION>) [not running]
        total: <DURATION>
        ");

        let stop_idle = run_cli(tmp.path(), &["daemon", "stop"]).unwrap();
        assert_snapshot!(stop_idle, @"
        outcome:
          daemon.stopped
            was_running: false
        stages:
          - daemon.stop (<DURATION>) [not running]
        total: <DURATION>
        ");

        let (daemon, status) =
            TestDaemon::start(tmp.path(), &["--max-models", "2", "--keep-alive", "120"]);
        assert_snapshot!(status, @"
        outcome:
          daemon.status
            running: true
            pid: <PID>
            addr: 127.0.0.1:<PORT>
            slots: 0/2
            keep_alive: 120s
            loaded: (none)
        stages:
          - daemon.status (<DURATION>) [127.0.0.1:<PORT>]
        total: <DURATION>
        ");

        let dup_err = run_cli(tmp.path(), &["daemon", "start", "--foreground"]).unwrap_err();
        assert_snapshot!(dup_err, @"daemon is already running at 127.0.0.1:<PORT>");

        let unloaded = run_cli(tmp.path(), &["daemon", "unload"]).unwrap();
        assert_snapshot!(unloaded, @"
        outcome:
          daemon.unloaded
            count: 0
        stages:
          - daemon.unload (<DURATION>)
        total: <DURATION>
        ");

        let (stopped, served) = daemon.stop();
        assert_snapshot!(stopped, @"
        outcome:
          daemon.stopped
            was_running: true
        stages:
          - daemon.stop (<DURATION>) [stopped]
        total: <DURATION>
        ");
        assert_snapshot!(served, @"
        outcome:
          daemon.started
            mode: foreground
            pid: <PID>
            addr: 127.0.0.1:<PORT>
            max_models: 2
            keep_alive: 120s
        stages:
          - daemon.serve (<DURATION>) [127.0.0.1:<PORT>]
        total: <DURATION>
        ");

        assert!(
            !tmp.path().join("daemon.json").exists(),
            "state file should be removed cleanly on shutdown"
        );
        let after = run_cli(tmp.path(), &["daemon", "status"]).unwrap();
        assert_snapshot!(after, @"
        outcome:
          daemon.status
            running: false
        stages:
          - daemon.status (<DURATION>) [not running]
        total: <DURATION>
        ");
    }

    #[test]
    fn replaces_stale_state_file_with_infinite_keep_alive() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();
        fs::write(
            tmp.path().join("daemon.json"),
            r#"{"pid":999999,"addr":"127.0.0.1:1"}"#,
        )
        .unwrap();

        let (daemon, status) = TestDaemon::start(tmp.path(), &["--keep-alive", "0"]);
        assert_snapshot!(status, @"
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
