//! Low-level 1:1 FFI bindings to `audio.cpp` (`include/audiocpp.h`) using `cxx`.
//!
//! This crate is an unopinionated mechanical plumbing layer over the upstream
//! C ABI. Higher-level ergonomic wrappers belong in a separate crate.

/// ABI major version pinned by this crate (`AUDIOCPP_ABI_VERSION_MAJOR`).
pub const AUDIOCPP_ABI_VERSION_MAJOR: u32 = 0;

/// ABI minor version pinned by this crate (`AUDIOCPP_ABI_VERSION_MINOR`).
pub const AUDIOCPP_ABI_VERSION_MINOR: u32 = 7;

/// ABI patch version pinned by this crate (`AUDIOCPP_ABI_VERSION_PATCH`).
pub const AUDIOCPP_ABI_VERSION_PATCH: u32 = 0;

/// Direct `cxx` bridge over `include/audiocpp.h`.
#[allow(
    clippy::clone_on_copy,
    clippy::missing_safety_doc,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "audiocpp_bridge")]
pub mod ffi {
    /// Mirrors `audiocpp_status`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppStatus {
        Ok = 0,
        ErrInvalidArgument = 1,
        ErrUnsupportedFamily = 2,
        ErrLoadFailed = 3,
        ErrRuntime = 4,
        ErrOutOfMemory = 5,
        ErrOutOfRange = 6,
        ErrNotAvailable = 7,
    }

    /// Mirrors `audiocpp_log_level`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppLogLevel {
        None = 0,
        Debug = 1,
        Info = 2,
        Warn = 3,
        Error = 4,
        Cont = 5,
    }

    /// Mirrors `audiocpp_option_scope`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppOptionScope {
        Request = 0,
        Session = 1,
        Load = 2,
    }

    /// Mirrors `audiocpp_artifact_kind`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppArtifactKind {
        SpeakerEmbedding = 0,
        StyleEmbedding = 1,
        PromptEmbedding = 2,
        AcousticTokens = 3,
        Midi = 4,
        TranscriptAlignment = 5,
        DiarizationState = 6,
        VadState = 7,
        Custom = 8,
    }

    /// Mirrors `audiocpp_stream_input_kind`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppStreamInputKind {
        None = 0,
        AudioChunks = 1,
    }

    /// Mirrors `audiocpp_stream_output_kind`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppStreamOutputKind {
        FinalResult = 0,
        PullEvents = 1,
    }

    /// Mirrors `audiocpp_voice_activity_kind`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(i32)]
    pub enum AudiocppVoiceActivityKind {
        SpeechStart = 0,
        SpeechEnd = 1,
        SpeechSegment = 2,
    }

    /// Minimal `cxx` representation of a nullable `const char *` preserving
    /// the distinction between `NULL` (`present: false`) and `""`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct NullableString {
        pub present: bool,
        pub value: String,
    }

    /// Mirrors `audiocpp_model_config`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ModelConfig {
        pub family_hint: NullableString,
        pub config_id: NullableString,
        pub weight_id: NullableString,
        pub model_spec_override: NullableString,
    }

    /// Mirrors `audiocpp_backend_config`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct BackendConfig {
        pub backend: NullableString,
        pub device: i32,
        pub threads: i32,
    }

    unsafe extern "C++" {
        include!("audiocpp-sys/src/version.h");
        include!("audiocpp-sys/src/options.h");
        include!("audiocpp-sys/src/registry.h");
        include!("audiocpp-sys/src/model.h");
        include!("audiocpp-sys/src/request.h");
        include!("audiocpp-sys/src/result.h");
        include!("audiocpp-sys/src/session.h");
        include!("audiocpp-sys/src/stream.h");

        /// Owning handle for `audiocpp_options`.
        type Options;

        /// Owning handle for `audiocpp_registry`.
        type Registry;

        /// Owning handle for `audiocpp_model`.
        type Model;

        /// Owning handle for `audiocpp_request`.
        type Request;

        /// Handle for `audiocpp_result` (owning or borrowed).
        type AudiocppResult;

        /// Minimal `cxx` container for the `audiocpp_result**` output array of
        /// `audiocpp_session_run_batch`.
        type AudiocppResultList;

        /// Owning handle for `audiocpp_session`.
        type Session;

        /// Handle for `audiocpp_event` (owning or borrowed).
        type Event;

        // ------------------------------------------------------------------
        // Versioning, status, errors, logging
        // ------------------------------------------------------------------

        /// Packed `(major << 16) | (minor << 8) | patch` ABI version.
        #[cxx_name = "audiocpp_abi_version_raw"]
        fn audiocpp_abi_version() -> u32;

        /// Build version string of `audio.cpp`.
        #[cxx_name = "audiocpp_build_version_raw"]
        fn audiocpp_build_version() -> String;

        /// Detail string for the most recent failure on the calling thread.
        #[cxx_name = "audiocpp_last_error_raw"]
        fn audiocpp_last_error() -> String;

        /// Human-readable name for a status code.
        #[cxx_name = "audiocpp_status_string_raw"]
        fn audiocpp_status_string(status: AudiocppStatus) -> String;

        /// Register or clear (`log_callback = 0`) the C `audiocpp_log_callback`.
        ///
        /// `cxx` cannot pass raw C function pointers directly, so `log_callback`
        /// accepts the address of an `extern "C" fn(AudiocppLogLevel, *const c_char, *mut c_void)`
        /// cast to `usize` (or `0` for `NULL`).
        #[cxx_name = "audiocpp_log_set_raw"]
        unsafe fn audiocpp_log_set(log_callback: usize, user_data: *mut u8);

        // ------------------------------------------------------------------
        // Options
        // ------------------------------------------------------------------

        /// Create a new option map (`audiocpp_options_create`).
        #[cxx_name = "audiocpp_options_create_raw"]
        fn audiocpp_options_create() -> UniquePtr<Options>;

        /// Set a key/value entry (`audiocpp_options_set`).
        #[cxx_name = "audiocpp_options_set_raw"]
        fn audiocpp_options_set(
            options: Pin<&mut Options>,
            key: &str,
            value: &str,
        ) -> AudiocppStatus;

        // ------------------------------------------------------------------
        // Registry & task vocabulary
        // ------------------------------------------------------------------

        /// Create a model registry (`audiocpp_registry_create`).
        #[cxx_name = "audiocpp_registry_create_raw"]
        fn audiocpp_registry_create(
            config_path: &NullableString,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Registry>;

        /// Number of registered model families (`audiocpp_registry_family_count`).
        #[cxx_name = "audiocpp_registry_family_count_raw"]
        fn audiocpp_registry_family_count(registry: &Registry) -> usize;

        /// Name of the registered family at `index` (`audiocpp_registry_family`).
        #[cxx_name = "audiocpp_registry_family_raw"]
        fn audiocpp_registry_family(
            registry: &Registry,
            index: usize,
            out_family: &mut String,
        ) -> AudiocppStatus;

        /// Number of task tokens accepted by this build (`audiocpp_task_count`).
        #[cxx_name = "audiocpp_task_count_raw"]
        fn audiocpp_task_count() -> usize;

        /// Canonical task token at `index`, or `present: false` when out of range.
        #[cxx_name = "audiocpp_task_name_raw"]
        fn audiocpp_task_name(index: usize) -> NullableString;

        /// Canonical task token for a model-spec task name, or `present: false`.
        #[cxx_name = "audiocpp_task_from_spec_name_raw"]
        fn audiocpp_task_from_spec_name(spec_task: &str) -> NullableString;

        // ------------------------------------------------------------------
        // Model
        // ------------------------------------------------------------------

        /// Load a model (`audiocpp_model_load`). `config` and `options` may be null.
        #[cxx_name = "audiocpp_model_load_raw"]
        unsafe fn audiocpp_model_load(
            registry: Pin<&mut Registry>,
            model_path: &str,
            config: *const ModelConfig,
            options: *const Options,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Model>;

        /// Loaded model family name (`audiocpp_model_family`).
        #[cxx_name = "audiocpp_model_family_raw"]
        fn audiocpp_model_family(model: &Model) -> String;

        /// Loaded model description (`audiocpp_model_description`).
        #[cxx_name = "audiocpp_model_description_raw"]
        fn audiocpp_model_description(model: &Model) -> String;

        /// Query `(task, mode)` support (`audiocpp_model_supports`). Returns 1 or 0.
        #[cxx_name = "audiocpp_model_supports_raw"]
        fn audiocpp_model_supports(model: &Model, task: &str, mode: &str) -> i32;

        /// Query timestamp support (`audiocpp_model_supports_timestamps`). Returns 1 or 0.
        #[cxx_name = "audiocpp_model_supports_timestamps_raw"]
        fn audiocpp_model_supports_timestamps(model: &Model) -> i32;

        /// Query speaker reference support (`audiocpp_model_supports_speaker_reference`). Returns 1 or 0.
        #[cxx_name = "audiocpp_model_supports_speaker_reference_raw"]
        fn audiocpp_model_supports_speaker_reference(model: &Model) -> i32;

        /// Query style conditioning support (`audiocpp_model_supports_style_condition`). Returns 1 or 0.
        #[cxx_name = "audiocpp_model_supports_style_condition_raw"]
        fn audiocpp_model_supports_style_condition(model: &Model) -> i32;

        /// Number of declared languages (`audiocpp_model_language_count`).
        #[cxx_name = "audiocpp_model_language_count_raw"]
        fn audiocpp_model_language_count(model: &Model) -> usize;

        /// Declared language at `index` (`audiocpp_model_language`).
        #[cxx_name = "audiocpp_model_language_raw"]
        fn audiocpp_model_language(
            model: &Model,
            index: usize,
            out_language: &mut String,
        ) -> AudiocppStatus;

        /// Number of declared options in `scope` (`audiocpp_model_option_count`).
        #[cxx_name = "audiocpp_model_option_count_raw"]
        fn audiocpp_model_option_count(model: &Model, scope: AudiocppOptionScope) -> usize;

        /// Introspect declared option metadata at `index` (`audiocpp_model_option`).
        #[cxx_name = "audiocpp_model_option_raw"]
        fn audiocpp_model_option(
            model: &Model,
            scope: AudiocppOptionScope,
            index: usize,
            out_name: &mut String,
            out_value_name: &mut String,
            out_description: &mut String,
            out_default_value: &mut String,
            out_min_value: &mut String,
            out_max_value: &mut String,
            out_required: &mut i32,
        ) -> AudiocppStatus;

        // ------------------------------------------------------------------
        // Session
        // ------------------------------------------------------------------

        /// Create a task session (`audiocpp_session_create`). `backend_config` and `options` may be null.
        #[cxx_name = "audiocpp_session_create_raw"]
        unsafe fn audiocpp_session_create(
            model: &Model,
            task: &str,
            mode: &str,
            backend_config: *const BackendConfig,
            options: *const Options,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Session>;

        /// Create a task session with an explicit backend impl (`audiocpp_session_create_with_impl`).
        #[cxx_name = "audiocpp_session_create_with_impl_raw"]
        unsafe fn audiocpp_session_create_with_impl(
            model: &Model,
            task: &str,
            mode: &str,
            backend_config: *const BackendConfig,
            impl_name: &NullableString,
            options: *const Options,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Session>;

        /// Family name of the session's model (`audiocpp_session_family`).
        #[cxx_name = "audiocpp_session_family_raw"]
        fn audiocpp_session_family(session: &Session) -> String;

        /// Resolved backend and device metadata (`audiocpp_session_backend`).
        #[cxx_name = "audiocpp_session_backend_raw"]
        fn audiocpp_session_backend(
            session: &Session,
            out_backend: &mut String,
            out_device: &mut i32,
            out_device_name: &mut String,
            out_device_description: &mut String,
        ) -> AudiocppStatus;

        /// Eagerly prepare a session for `request` (`audiocpp_session_prepare`).
        #[cxx_name = "audiocpp_session_prepare_raw"]
        fn audiocpp_session_prepare(
            session: Pin<&mut Session>,
            request: &Request,
        ) -> AudiocppStatus;

        /// Execute an offline request (`audiocpp_session_run`).
        #[cxx_name = "audiocpp_session_run_raw"]
        fn audiocpp_session_run(
            session: Pin<&mut Session>,
            request: &Request,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<AudiocppResult>;

        /// Query native offline batching support (`audiocpp_session_supports_batch`). Returns 1 or 0.
        #[cxx_name = "audiocpp_session_supports_batch_raw"]
        fn audiocpp_session_supports_batch(session: &Session) -> i32;

        /// Execute a native offline batch (`audiocpp_session_run_batch`).
        #[cxx_name = "audiocpp_session_run_batch_raw"]
        unsafe fn audiocpp_session_run_batch(
            session: Pin<&mut Session>,
            requests: &[*const Request],
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<AudiocppResultList>;

        /// Execute a native offline batch with synchronous callback (`audiocpp_session_run_batch_callback`).
        ///
        /// `callback` is the address of an `extern "C" fn(usize, usize, *mut c_void)`
        /// matching `audiocpp_batch_result_callback`, cast to `usize` (or `0` for `NULL`).
        #[cxx_name = "audiocpp_session_run_batch_callback_raw"]
        unsafe fn audiocpp_session_run_batch_callback(
            session: Pin<&mut Session>,
            requests: &[*const Request],
            callback: usize,
            user_data: *mut u8,
        ) -> AudiocppStatus;

        // ------------------------------------------------------------------
        // Request
        // ------------------------------------------------------------------

        /// Create a new request (`audiocpp_request_create`).
        #[cxx_name = "audiocpp_request_create_raw"]
        fn audiocpp_request_create() -> UniquePtr<Request>;

        /// Set request text and optional language (`audiocpp_request_set_text`).
        #[cxx_name = "audiocpp_request_set_text_raw"]
        fn audiocpp_request_set_text(
            request: Pin<&mut Request>,
            text: &str,
            language: &NullableString,
        ) -> AudiocppStatus;

        /// Set transcript language without touching `options["language"]` (`audiocpp_request_set_text_language`).
        #[cxx_name = "audiocpp_request_set_text_language_raw"]
        fn audiocpp_request_set_text_language(
            request: Pin<&mut Request>,
            language: &str,
        ) -> AudiocppStatus;

        /// Set interleaved float PCM input (`audiocpp_request_set_audio`).
        ///
        /// Caller must ensure `samples.len() >= frames * channels` when `frames > 0`.
        #[cxx_name = "audiocpp_request_set_audio_raw"]
        unsafe fn audiocpp_request_set_audio(
            request: Pin<&mut Request>,
            samples: &[f32],
            frames: usize,
            sample_rate: i32,
            channels: i32,
        ) -> AudiocppStatus;

        /// Set speaker reference audio (`audiocpp_request_set_voice_audio`).
        ///
        /// Caller must ensure `samples.len() >= frames * channels` when `frames > 0`.
        #[cxx_name = "audiocpp_request_set_voice_audio_raw"]
        unsafe fn audiocpp_request_set_voice_audio(
            request: Pin<&mut Request>,
            samples: &[f32],
            frames: usize,
            sample_rate: i32,
            channels: i32,
        ) -> AudiocppStatus;

        /// Set cached speaker reference id (`audiocpp_request_set_voice_id`).
        #[cxx_name = "audiocpp_request_set_voice_id_raw"]
        fn audiocpp_request_set_voice_id(
            request: Pin<&mut Request>,
            cached_voice_id: &str,
        ) -> AudiocppStatus;

        /// Set style language (`audiocpp_request_set_style_language`).
        #[cxx_name = "audiocpp_request_set_style_language_raw"]
        fn audiocpp_request_set_style_language(
            request: Pin<&mut Request>,
            language: &str,
        ) -> AudiocppStatus;

        /// Set style emotion (`audiocpp_request_set_emotion`).
        #[cxx_name = "audiocpp_request_set_emotion_raw"]
        fn audiocpp_request_set_emotion(
            request: Pin<&mut Request>,
            emotion: &str,
        ) -> AudiocppStatus;

        /// Set speaking rate (`audiocpp_request_set_speaking_rate`).
        #[cxx_name = "audiocpp_request_set_speaking_rate_raw"]
        fn audiocpp_request_set_speaking_rate(
            request: Pin<&mut Request>,
            speaking_rate: f32,
        ) -> AudiocppStatus;

        /// Set pitch shift (`audiocpp_request_set_pitch_shift`).
        #[cxx_name = "audiocpp_request_set_pitch_shift_raw"]
        fn audiocpp_request_set_pitch_shift(
            request: Pin<&mut Request>,
            pitch_shift: f32,
        ) -> AudiocppStatus;

        /// Set energy scale (`audiocpp_request_set_energy_scale`).
        #[cxx_name = "audiocpp_request_set_energy_scale_raw"]
        fn audiocpp_request_set_energy_scale(
            request: Pin<&mut Request>,
            energy_scale: f32,
        ) -> AudiocppStatus;

        /// Set a style tag (`audiocpp_request_set_style_tag`).
        #[cxx_name = "audiocpp_request_set_style_tag_raw"]
        fn audiocpp_request_set_style_tag(
            request: Pin<&mut Request>,
            key: &str,
            value: &str,
        ) -> AudiocppStatus;

        /// Attach an opaque artifact payload (`audiocpp_request_add_artifact`).
        #[cxx_name = "audiocpp_request_add_artifact_raw"]
        fn audiocpp_request_add_artifact(
            request: Pin<&mut Request>,
            kind: AudiocppArtifactKind,
            id: &str,
            payload: &[u8],
            out_index: &mut usize,
        ) -> AudiocppStatus;

        /// Set metadata on an attached artifact (`audiocpp_request_set_artifact_meta`).
        #[cxx_name = "audiocpp_request_set_artifact_meta_raw"]
        fn audiocpp_request_set_artifact_meta(
            request: Pin<&mut Request>,
            index: usize,
            key: &str,
            value: &str,
        ) -> AudiocppStatus;

        /// Set a single-valued request option (`audiocpp_request_set_option`).
        #[cxx_name = "audiocpp_request_set_option_raw"]
        fn audiocpp_request_set_option(
            request: Pin<&mut Request>,
            key: &str,
            value: &str,
        ) -> AudiocppStatus;

        /// Set a list-valued request option (`audiocpp_request_set_option_array`).
        #[cxx_name = "audiocpp_request_set_option_array_raw"]
        fn audiocpp_request_set_option_array(
            request: Pin<&mut Request>,
            key: &str,
            values: &[String],
        ) -> AudiocppStatus;

        // ------------------------------------------------------------------
        // Result
        // ------------------------------------------------------------------

        /// Number of results in a batch output list.
        #[cxx_name = "audiocpp_result_list_len_raw"]
        fn audiocpp_result_list_len(list: &AudiocppResultList) -> usize;

        /// Whether a batch output list is empty.
        #[cxx_name = "audiocpp_result_list_is_empty_raw"]
        fn audiocpp_result_list_is_empty(list: &AudiocppResultList) -> bool;

        /// Take ownership of the result at `index` (returns null if out of range or already taken).
        #[cxx_name = "audiocpp_result_list_take_raw"]
        fn audiocpp_result_list_take(
            list: Pin<&mut AudiocppResultList>,
            index: usize,
        ) -> UniquePtr<AudiocppResult>;

        /// Wrap a borrowed raw `const audiocpp_result*` (e.g. inside `audiocpp_batch_result_callback`)
        /// without taking ownership. Must not outlive the callback invocation.
        #[cxx_name = "audiocpp_result_from_raw_borrowed_raw"]
        unsafe fn audiocpp_result_from_raw_borrowed(raw: usize) -> UniquePtr<AudiocppResult>;

        /// Read borrowed audio samples and metadata (`audiocpp_result_audio`).
        #[cxx_name = "audiocpp_result_audio_raw"]
        fn audiocpp_result_audio<'a>(
            result: &'a AudiocppResult,
            out_frames: &mut usize,
            out_sample_rate: &mut i32,
            out_channels: &mut i32,
            out_status: &mut AudiocppStatus,
        ) -> &'a [f32];

        /// Read text and language outputs (`audiocpp_result_text`).
        #[cxx_name = "audiocpp_result_text_raw"]
        fn audiocpp_result_text(
            result: &AudiocppResult,
            out_text: &mut String,
            out_language: &mut String,
        ) -> AudiocppStatus;

        /// Read custom schema identifier and JSON payload (`audiocpp_result_custom_schema`).
        #[cxx_name = "audiocpp_result_custom_schema_raw"]
        fn audiocpp_result_custom_schema(
            result: &AudiocppResult,
            out_schema: &mut String,
            out_data: &mut String,
        ) -> AudiocppStatus;

        /// Number of transcript segments (`audiocpp_result_segment_count`).
        #[cxx_name = "audiocpp_result_segment_count_raw"]
        fn audiocpp_result_segment_count(result: &AudiocppResult) -> usize;

        /// Read transcript segment at `index` (`audiocpp_result_segment`).
        #[cxx_name = "audiocpp_result_segment_raw"]
        fn audiocpp_result_segment(
            result: &AudiocppResult,
            index: usize,
            out_start_sample: &mut i64,
            out_end_sample: &mut i64,
            out_confidence: &mut f32,
            out_text: &mut String,
        ) -> AudiocppStatus;

        /// Number of speaker turns (`audiocpp_result_speaker_turn_count`).
        #[cxx_name = "audiocpp_result_speaker_turn_count_raw"]
        fn audiocpp_result_speaker_turn_count(result: &AudiocppResult) -> usize;

        /// Read speaker turn at `index` (`audiocpp_result_speaker_turn`).
        #[cxx_name = "audiocpp_result_speaker_turn_raw"]
        fn audiocpp_result_speaker_turn(
            result: &AudiocppResult,
            index: usize,
            out_start_sample: &mut i64,
            out_end_sample: &mut i64,
            out_speaker_id: &mut String,
            out_confidence: &mut f32,
            out_text: &mut String,
        ) -> AudiocppStatus;

        /// Number of word timestamps (`audiocpp_result_word_count`).
        #[cxx_name = "audiocpp_result_word_count_raw"]
        fn audiocpp_result_word_count(result: &AudiocppResult) -> usize;

        /// Read word timestamp at `index` (`audiocpp_result_word`).
        #[cxx_name = "audiocpp_result_word_raw"]
        fn audiocpp_result_word(
            result: &AudiocppResult,
            index: usize,
            out_word: &mut String,
            out_start_sample: &mut i64,
            out_end_sample: &mut i64,
            out_confidence: &mut f32,
        ) -> AudiocppStatus;

        /// Number of named audio streams (`audiocpp_result_named_audio_count`).
        #[cxx_name = "audiocpp_result_named_audio_count_raw"]
        fn audiocpp_result_named_audio_count(result: &AudiocppResult) -> usize;

        /// Read borrowed named audio stream at `index` (`audiocpp_result_named_audio`).
        #[cxx_name = "audiocpp_result_named_audio_raw"]
        fn audiocpp_result_named_audio<'a>(
            result: &'a AudiocppResult,
            index: usize,
            out_id: &mut String,
            out_frames: &mut usize,
            out_sample_rate: &mut i32,
            out_channels: &mut i32,
            out_status: &mut AudiocppStatus,
        ) -> &'a [f32];

        /// Number of output artifacts (`audiocpp_result_artifact_count`).
        #[cxx_name = "audiocpp_result_artifact_count_raw"]
        fn audiocpp_result_artifact_count(result: &AudiocppResult) -> usize;

        /// Read borrowed output artifact payload at `index` (`audiocpp_result_artifact`).
        #[cxx_name = "audiocpp_result_artifact_raw"]
        fn audiocpp_result_artifact<'a>(
            result: &'a AudiocppResult,
            index: usize,
            out_kind: &mut AudiocppArtifactKind,
            out_id: &mut String,
            out_status: &mut AudiocppStatus,
        ) -> &'a [u8];

        /// Number of metadata entries on artifact `index` (`audiocpp_result_artifact_meta_count`).
        #[cxx_name = "audiocpp_result_artifact_meta_count_raw"]
        fn audiocpp_result_artifact_meta_count(result: &AudiocppResult, index: usize) -> usize;

        /// Read metadata entry `meta_index` on artifact `index` (`audiocpp_result_artifact_meta`).
        #[cxx_name = "audiocpp_result_artifact_meta_raw"]
        fn audiocpp_result_artifact_meta(
            result: &AudiocppResult,
            index: usize,
            meta_index: usize,
            out_key: &mut String,
            out_value: &mut String,
        ) -> AudiocppStatus;

        // ------------------------------------------------------------------
        // Streaming & events
        // ------------------------------------------------------------------

        /// Wrap a borrowed raw `const audiocpp_event*` (e.g. inside `audiocpp_stream_event_callback`)
        /// without taking ownership. Must not outlive the callback invocation.
        #[cxx_name = "audiocpp_event_from_raw_borrowed_raw"]
        unsafe fn audiocpp_event_from_raw_borrowed(raw: usize) -> UniquePtr<Event>;

        /// Query streaming input/output policy and preferred chunk size (`audiocpp_stream_policy`).
        #[cxx_name = "audiocpp_stream_policy_raw"]
        fn audiocpp_stream_policy(
            session: &Session,
            out_input: &mut AudiocppStreamInputKind,
            out_output: &mut AudiocppStreamOutputKind,
            out_preferred_chunk_samples: &mut i64,
            out_preferred_chunk_seconds: &mut f64,
        ) -> AudiocppStatus;

        /// Register or clear (`callback = 0`) the push streaming callback (`audiocpp_stream_set_event_callback`).
        ///
        /// `callback` is the address of an `extern "C" fn(usize, *mut c_void)`
        /// matching `audiocpp_stream_event_callback`, cast to `usize` (or `0` for `NULL`).
        #[cxx_name = "audiocpp_stream_set_event_callback_raw"]
        unsafe fn audiocpp_stream_set_event_callback(
            session: Pin<&mut Session>,
            callback: usize,
            user_data: *mut u8,
        ) -> AudiocppStatus;

        /// Start (or restart) a stream (`audiocpp_stream_start`). `request` may be null.
        #[cxx_name = "audiocpp_stream_start_raw"]
        unsafe fn audiocpp_stream_start(
            session: Pin<&mut Session>,
            request: *const Request,
        ) -> AudiocppStatus;

        /// Push one audio chunk (`audiocpp_stream_push`).
        ///
        /// Pass `want_event = false` to mirror passing `NULL` for `out_event`.
        /// Caller must ensure `samples.len() >= frames * channels` when `frames > 0`.
        #[cxx_name = "audiocpp_stream_push_raw"]
        unsafe fn audiocpp_stream_push(
            session: Pin<&mut Session>,
            samples: &[f32],
            frames: usize,
            sample_rate: i32,
            channels: i32,
            start_sample: i64,
            want_event: bool,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Event>;

        /// Drain the next queued event (`audiocpp_stream_next_event`).
        ///
        /// Returns null with `AudiocppStatus::Ok` when the queue is empty.
        #[cxx_name = "audiocpp_stream_next_event_raw"]
        fn audiocpp_stream_next_event(
            session: Pin<&mut Session>,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<Event>;

        /// Finish the stream and return its final result (`audiocpp_stream_finish`).
        #[cxx_name = "audiocpp_stream_finish_raw"]
        fn audiocpp_stream_finish(
            session: Pin<&mut Session>,
            out_status: &mut AudiocppStatus,
        ) -> UniquePtr<AudiocppResult>;

        /// Reset stream state (`audiocpp_stream_reset`).
        #[cxx_name = "audiocpp_stream_reset_raw"]
        fn audiocpp_stream_reset(session: Pin<&mut Session>) -> AudiocppStatus;

        /// Whether `event` is final (`audiocpp_event_is_final`). Returns 1 or 0.
        #[cxx_name = "audiocpp_event_is_final_raw"]
        fn audiocpp_event_is_final(event: &Event) -> i32;

        /// Borrow the result payload carried by `event` (`audiocpp_event_as_result`).
        ///
        /// # Safety
        ///
        /// The returned non-owning handle must not outlive `event`.
        #[cxx_name = "audiocpp_event_as_result_raw"]
        unsafe fn audiocpp_event_as_result(event: &Event) -> UniquePtr<AudiocppResult>;

        /// Number of VAD entries in `event` (`audiocpp_event_voice_activity_count`).
        #[cxx_name = "audiocpp_event_voice_activity_count_raw"]
        fn audiocpp_event_voice_activity_count(event: &Event) -> usize;

        /// Read VAD entry at `index` (`audiocpp_event_voice_activity`).
        #[cxx_name = "audiocpp_event_voice_activity_raw"]
        fn audiocpp_event_voice_activity(
            event: &Event,
            index: usize,
            out_kind: &mut AudiocppVoiceActivityKind,
            out_sample: &mut i64,
            out_probability: &mut f32,
        ) -> AudiocppStatus;
    }
}

// Per `audiocpp.h`, handles are not thread-safe individually (so not `Sync`),
// while separate handles may be moved and used across threads (`Send`).
unsafe impl Send for ffi::Options {}
unsafe impl Send for ffi::Registry {}
unsafe impl Send for ffi::Model {}
unsafe impl Send for ffi::Request {}
unsafe impl Send for ffi::AudiocppResult {}
unsafe impl Send for ffi::AudiocppResultList {}
unsafe impl Send for ffi::Session {}
unsafe impl Send for ffi::Event {}

