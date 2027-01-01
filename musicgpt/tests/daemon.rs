#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    use insta::assert_snapshot;
    use musicgpt::RunOutcome;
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

        let (daemon, status) = TestDaemon::start(
            tmp.path(),
            &[
                "--max-models",
                "2",
                "--keep-alive",
                "120",
                "--idle-exit",
                "600",
            ],
        );
        if let RunOutcome::DaemonStatus(ref s) = status.outcome {
            let mem = s.memory_bytes.expect("daemon should report memory_bytes");
            let peak = s
                .peak_memory_bytes
                .expect("daemon should report peak_memory_bytes");
            assert!(mem > 0, "expected positive memory_bytes");
            assert!(peak >= mem, "expected peak ({peak}) >= resident ({mem})");
            assert_eq!(s.idle_exit_secs, Some(600));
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
            slots: 0/2
            keep_alive: 120s
            idle_exit: 600s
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
    fn rejects_second_daemon_while_lock_is_held_even_without_socket() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        // Simulate a daemon whose TCP listener already closed while its worker is
        // still shutting down: daemon.lock is held, but daemon.json is unreachable.
        let lock_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(tmp.path().join("daemon.lock"))
            .unwrap();
        lock_file.try_lock().unwrap();
        fs::write(
            tmp.path().join("daemon.json"),
            r#"{"pid":999999,"addr":"127.0.0.1:1"}"#,
        )
        .unwrap();

        let fg_err = run_cli(tmp.path(), &["daemon", "start", "--foreground"]).unwrap_err();
        assert_snapshot!(fg_err, @"daemon is already running at 127.0.0.1:<PORT>");

        let bg_err = run_cli(tmp.path(), &["daemon", "start"]).unwrap_err();
        assert_snapshot!(bg_err, @"daemon is already running at <HOME>/daemon.json");

        // Once the lock is released, a fresh daemon takes over cleanly.
        drop(lock_file);
        let (daemon, status) = TestDaemon::start(tmp.path(), &["--keep-alive", "0"]);
        assert!(matches!(
            status.outcome,
            RunOutcome::DaemonStatus(s) if s.running
        ));
        daemon.stop();
    }

    #[test]
    fn concurrent_foreground_starts_allow_only_one_daemon() {
        let tmp = TempDir::new().unwrap();
        let barrier = Arc::new(Barrier::new(4));
        let (done_tx, done_rx) = std::sync::mpsc::channel();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let home = tmp.path().to_path_buf();
                let b = Arc::clone(&barrier);
                let tx = done_tx.clone();
                thread::spawn(move || {
                    b.wait();
                    let res = run_cli(&home, &["daemon", "start", "--foreground"])
                        .map_err(|e| e.to_string());
                    let _ = tx.send(res.is_ok());
                    res
                })
            })
            .collect();
        drop(done_tx);

        // Wait until the single winning daemon is accepting requests AND all 3 losing
        // threads have been rejected while the winner still holds the lock.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let report = run_cli(tmp.path(), &["daemon", "status"]).unwrap();
            if matches!(report.outcome, RunOutcome::DaemonStatus(s) if s.running) {
                break;
            }
            assert!(Instant::now() < deadline, "winning daemon never started");
            thread::sleep(Duration::from_millis(20));
        }

        for _ in 0..3 {
            let won = done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("losing daemon start should reject immediately");
            assert!(!won, "a second daemon should not exit successfully yet");
        }

        let stopped = run_cli(tmp.path(), &["daemon", "stop"]).unwrap();
        assert!(matches!(
            stopped.outcome,
            RunOutcome::DaemonStopped(s) if s.was_running
        ));

        let mut winners = 0usize;
        let mut rejected = 0usize;
        for h in handles {
            match h.join().unwrap() {
                Ok(_) => winners += 1,
                Err(msg) => {
                    assert!(
                        msg.contains("daemon is already running"),
                        "unexpected error from losing daemon: {msg}"
                    );
                    rejected += 1;
                }
            }
        }
        assert_eq!(winners, 1);
        assert_eq!(rejected, 3);
    }

    #[test]
    fn background_start_and_sync_stop_release_lock_before_returning() {
        let tmp = TempDir::new().unwrap();
        let _guard = snapshot_settings(tmp.path()).bind_to_scope();

        let started = run_cli(tmp.path(), &["daemon", "start", "--keep-alive", "0"]).unwrap();
        assert!(matches!(
            started.outcome,
            RunOutcome::DaemonStarted(ref s) if !s.foreground
        ));

        let dup_err = run_cli(tmp.path(), &["daemon", "start"]).unwrap_err();
        assert_snapshot!(dup_err, @"daemon is already running at 127.0.0.1:<PORT>");

        let stopped = run_cli(tmp.path(), &["daemon", "stop"]).unwrap();
        assert!(matches!(
            stopped.outcome,
            RunOutcome::DaemonStopped(ref s) if s.was_running
        ));

        // Synchronous stop guarantees the daemon has finished exiting and released
        // both daemon.json and daemon.lock before returning.
        assert!(!tmp.path().join("daemon.json").exists());
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(tmp.path().join("daemon.lock"))
            .unwrap();
        lock_file
            .try_lock()
            .expect("daemon.lock should be unlocked immediately after daemon stop");
    }
}
