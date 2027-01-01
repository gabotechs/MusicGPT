#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::str::FromStr;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use hf_hub::{HFClient, HFClientSync};
    use music_gpt::model_manager::{DownloadProgress, ModelError, ModelId, ModelManager};
    use tempfile::TempDir;

    #[test]
    fn model_id_roundtrips_all_slugs_and_rejects_unknown() {
        for &id in ModelId::ALL {
            let parsed = ModelId::from_str(&id.to_string()).unwrap();
            assert_eq!(parsed, id);
        }

        let err = ModelId::from_str("nonexistent-model").unwrap_err();
        assert!(matches!(err, ModelError::UnknownModel(s) if s == "nonexistent-model"));
    }

    #[test]
    fn default_manager_uses_home_musicgpt_models_directory() {
        let manager = ModelManager::new().unwrap();
        let dir = manager.models_dir();

        assert_eq!(dir.file_name().and_then(|s| s.to_str()), Some("models"));
        assert!(dir.to_string_lossy().contains(".musicgpt"));
    }

    #[test]
    fn download_places_nested_hf_file_flat_and_reports_progress() {
        let tmp = TempDir::new().unwrap();
        let payload = b"GGUF-fake-stable-audio-weights".to_vec();
        let server = MockHubServer::start(Some(payload.clone()));
        let manager = manager_for(&tmp, &server);
        let events = Arc::new(Mutex::new(Vec::<DownloadProgress>::new()));
        let events_cb = Arc::clone(&events);

        let path = manager
            .download(ModelId::StableAudio3Small, false, move |p| {
                events_cb.lock().unwrap().push(p);
            })
            .unwrap();

        let expected = tmp
            .path()
            .join("stable-audio-3-small")
            .join("stable-audio-3-small-music-q8_0.gguf");
        assert_eq!(path, expected);
        assert_eq!(fs::read(&path).unwrap(), payload);
        assert!(!manager.model_dir(ModelId::StableAudio3Small).join(".download").exists());
        assert!(manager.is_installed(ModelId::StableAudio3Small));
        assert_eq!(manager.installed(), vec![ModelId::StableAudio3Small]);

        let recorded = events.lock().unwrap();
        assert!(!recorded.is_empty());
        let last = recorded.last().unwrap();
        assert_eq!(last.downloaded_bytes, payload.len() as u64);
        assert_eq!(last.total_bytes, payload.len() as u64);
    }

    #[test]
    fn ensure_reuses_installed_model_without_network_requests() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(Some(b"GGUF-magenta-v1".to_vec()));
        let manager = manager_for(&tmp, &server);

        let first = manager.ensure(ModelId::MagentaRt2Small).unwrap();
        let requests_after_first = server.request_count();
        let second = manager.ensure(ModelId::MagentaRt2Small).unwrap();

        assert_eq!(first, second);
        assert!(requests_after_first > 0);
        assert_eq!(server.request_count(), requests_after_first);
    }

    #[test]
    fn force_download_overwrites_existing_checkpoint() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(Some(b"GGUF-version-1".to_vec()));
        let manager = manager_for(&tmp, &server);
        let path = manager.ensure(ModelId::MagentaRt2Small).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"GGUF-version-1");

        server.set_payload(Some(b"GGUF-version-2-updated".to_vec()));
        let updated = manager
            .download(ModelId::MagentaRt2Small, true, |_| {})
            .unwrap();

        assert_eq!(updated, path);
        assert_eq!(fs::read(&updated).unwrap(), b"GGUF-version-2-updated");
    }

    #[test]
    fn failed_download_leaves_no_partial_or_staging_files() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(None);
        let manager = manager_for(&tmp, &server);

        let err = manager.ensure(ModelId::AceStep15Turbo).unwrap_err();

        assert!(matches!(err, ModelError::Hub(_)));
        assert!(!manager.is_installed(ModelId::AceStep15Turbo));
        assert!(!manager.model_dir(ModelId::AceStep15Turbo).join(".download").exists());
    }

    #[test]
    fn remove_deletes_installed_model_and_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let server = MockHubServer::start(Some(b"GGUF-to-delete".to_vec()));
        let manager = manager_for(&tmp, &server);
        manager.ensure(ModelId::MagentaRt2Small).unwrap();

        assert!(manager.remove(ModelId::MagentaRt2Small).unwrap());
        assert!(!manager.is_installed(ModelId::MagentaRt2Small));
        assert!(manager.installed().is_empty());
        assert!(!manager.remove(ModelId::MagentaRt2Small).unwrap());
    }

    // ------------------------------------------------------------------
    // Minimal local HTTP server exercising the real hf-hub download path
    // ------------------------------------------------------------------

    fn manager_for(tmp: &TempDir, server: &MockHubServer) -> ModelManager {
        let client = HFClient::builder()
            .endpoint(server.endpoint())
            .build()
            .unwrap();
        ModelManager::with_client(tmp.path(), HFClientSync::from_inner(client).unwrap())
    }

    struct MockHubServer {
        endpoint: String,
        payload: Arc<Mutex<Option<Vec<u8>>>>,
        requests: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockHubServer {
        fn start(payload: Option<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let payload = Arc::new(Mutex::new(payload));
            let requests = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));

            let srv_payload = Arc::clone(&payload);
            let srv_requests = Arc::clone(&requests);
            let srv_shutdown = Arc::clone(&shutdown);

            let handle = thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    if srv_shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    srv_requests.fetch_add(1, Ordering::SeqCst);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut request_line = String::new();
                    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    // Drain request headers
                    let mut line = String::new();
                    while reader.read_line(&mut line).unwrap_or(0) > 0 {
                        if line == "\r\n" || line == "\n" {
                            break;
                        }
                        line.clear();
                    }

                    let is_head = request_line.starts_with("HEAD ");
                    let mut out = stream;
                    let guard = srv_payload.lock().unwrap();
                    match guard.as_deref() {
                        Some(body) => {
                            let header = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"mock-etag\"\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = out.write_all(header.as_bytes());
                            if !is_head {
                                let _ = out.write_all(body);
                            }
                        }
                        None => {
                            let _ = out.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                }
            });

            Self {
                endpoint: format!("http://{addr}"),
                payload,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn endpoint(&self) -> &str {
            &self.endpoint
        }

        fn set_payload(&self, payload: Option<Vec<u8>>) {
            *self.payload.lock().unwrap() = payload;
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for MockHubServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let addr = self.endpoint.trim_start_matches("http://");
            let _ = std::net::TcpStream::connect(addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}