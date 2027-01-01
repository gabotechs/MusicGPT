#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

#include <audiocpp.h>

namespace audiocpp_bridge {

// Compile-time parity checks against the pinned audiocpp.h header.
static_assert(AUDIOCPP_ABI_VERSION_MAJOR == 0, "ABI major drift");
static_assert(AUDIOCPP_ABI_VERSION_MINOR == 7, "ABI minor drift");
static_assert(AUDIOCPP_ABI_VERSION_PATCH == 0, "ABI patch drift");

static_assert(static_cast<int32_t>(AudiocppStatus::Ok) == AUDIOCPP_OK);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrInvalidArgument) == AUDIOCPP_ERR_INVALID_ARGUMENT);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrUnsupportedFamily) == AUDIOCPP_ERR_UNSUPPORTED_FAMILY);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrLoadFailed) == AUDIOCPP_ERR_LOAD_FAILED);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrRuntime) == AUDIOCPP_ERR_RUNTIME);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrOutOfMemory) == AUDIOCPP_ERR_OUT_OF_MEMORY);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrOutOfRange) == AUDIOCPP_ERR_OUT_OF_RANGE);
static_assert(static_cast<int32_t>(AudiocppStatus::ErrNotAvailable) == AUDIOCPP_ERR_NOT_AVAILABLE);

static_assert(static_cast<int32_t>(AudiocppLogLevel::None) == AUDIOCPP_LOG_LEVEL_NONE);
static_assert(static_cast<int32_t>(AudiocppLogLevel::Debug) == AUDIOCPP_LOG_LEVEL_DEBUG);
static_assert(static_cast<int32_t>(AudiocppLogLevel::Info) == AUDIOCPP_LOG_LEVEL_INFO);
static_assert(static_cast<int32_t>(AudiocppLogLevel::Warn) == AUDIOCPP_LOG_LEVEL_WARN);
static_assert(static_cast<int32_t>(AudiocppLogLevel::Error) == AUDIOCPP_LOG_LEVEL_ERROR);
static_assert(static_cast<int32_t>(AudiocppLogLevel::Cont) == AUDIOCPP_LOG_LEVEL_CONT);

static_assert(static_cast<int32_t>(AudiocppOptionScope::Request) == AUDIOCPP_OPTION_SCOPE_REQUEST);
static_assert(static_cast<int32_t>(AudiocppOptionScope::Session) == AUDIOCPP_OPTION_SCOPE_SESSION);
static_assert(static_cast<int32_t>(AudiocppOptionScope::Load) == AUDIOCPP_OPTION_SCOPE_LOAD);

static_assert(static_cast<int32_t>(AudiocppArtifactKind::SpeakerEmbedding) == AUDIOCPP_ARTIFACT_SPEAKER_EMBEDDING);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::StyleEmbedding) == AUDIOCPP_ARTIFACT_STYLE_EMBEDDING);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::PromptEmbedding) == AUDIOCPP_ARTIFACT_PROMPT_EMBEDDING);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::AcousticTokens) == AUDIOCPP_ARTIFACT_ACOUSTIC_TOKENS);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::Midi) == AUDIOCPP_ARTIFACT_MIDI);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::TranscriptAlignment) == AUDIOCPP_ARTIFACT_TRANSCRIPT_ALIGNMENT);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::DiarizationState) == AUDIOCPP_ARTIFACT_DIARIZATION_STATE);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::VadState) == AUDIOCPP_ARTIFACT_VAD_STATE);
static_assert(static_cast<int32_t>(AudiocppArtifactKind::Custom) == AUDIOCPP_ARTIFACT_CUSTOM);

static_assert(static_cast<int32_t>(AudiocppStreamInputKind::None) == AUDIOCPP_STREAM_INPUT_NONE);
static_assert(static_cast<int32_t>(AudiocppStreamInputKind::AudioChunks) == AUDIOCPP_STREAM_INPUT_AUDIO_CHUNKS);

static_assert(static_cast<int32_t>(AudiocppStreamOutputKind::FinalResult) == AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT);
static_assert(static_cast<int32_t>(AudiocppStreamOutputKind::PullEvents) == AUDIOCPP_STREAM_OUTPUT_PULL_EVENTS);

static_assert(static_cast<int32_t>(AudiocppVoiceActivityKind::SpeechStart) == AUDIOCPP_VOICE_ACTIVITY_SPEECH_START);
static_assert(static_cast<int32_t>(AudiocppVoiceActivityKind::SpeechEnd) == AUDIOCPP_VOICE_ACTIVITY_SPEECH_END);
static_assert(static_cast<int32_t>(AudiocppVoiceActivityKind::SpeechSegment) == AUDIOCPP_VOICE_ACTIVITY_SPEECH_SEGMENT);

uint32_t audiocpp_abi_version_raw() {
    return ::audiocpp_abi_version();
}

rust::String audiocpp_build_version_raw() {
    return to_rust_string(::audiocpp_build_version());
}

rust::String audiocpp_last_error_raw() {
    return to_rust_string(::audiocpp_last_error());
}

rust::String audiocpp_status_string_raw(AudiocppStatus status) {
    return to_rust_string(::audiocpp_status_string(static_cast<audiocpp_status>(status)));
}

void audiocpp_log_set_raw(size_t log_callback, uint8_t* user_data) {
    auto cb = reinterpret_cast<audiocpp_log_callback>(log_callback);
    ::audiocpp_log_set(cb, static_cast<void*>(user_data));
}

} // namespace audiocpp_bridge
