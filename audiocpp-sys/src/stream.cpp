#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

namespace audiocpp_bridge {

Event::Event(audiocpp_event* ptr, bool owned) : inner(ptr), owned(owned) {}

Event::~Event() {
    if (owned) {
        ::audiocpp_event_free(inner);
    }
}

std::unique_ptr<Event> audiocpp_event_from_raw_borrowed_raw(size_t raw) {
    auto* ptr = reinterpret_cast<audiocpp_event*>(raw);
    return ptr ? std::make_unique<Event>(ptr, false) : nullptr;
}

AudiocppStatus audiocpp_stream_policy_raw(
    const Session& session,
    AudiocppStreamInputKind& out_input,
    AudiocppStreamOutputKind& out_output,
    int64_t& out_preferred_chunk_samples,
    double& out_preferred_chunk_seconds) {
    audiocpp_stream_input_kind input = AUDIOCPP_STREAM_INPUT_NONE;
    audiocpp_stream_output_kind output = AUDIOCPP_STREAM_OUTPUT_FINAL_RESULT;
    int64_t chunk_samples = 0;
    double chunk_seconds = 0.0;
    audiocpp_status st = ::audiocpp_stream_policy(
        session.inner, &input, &output, &chunk_samples, &chunk_seconds);
    out_input = static_cast<AudiocppStreamInputKind>(input);
    out_output = static_cast<AudiocppStreamOutputKind>(output);
    out_preferred_chunk_samples = chunk_samples;
    out_preferred_chunk_seconds = chunk_seconds;
    return static_cast<AudiocppStatus>(st);
}

AudiocppStatus audiocpp_stream_set_event_callback_raw(
    Session& session,
    size_t callback,
    uint8_t* user_data) {
    auto cb = reinterpret_cast<audiocpp_stream_event_callback>(callback);
    return static_cast<AudiocppStatus>(
        ::audiocpp_stream_set_event_callback(session.inner, cb, static_cast<void*>(user_data)));
}

AudiocppStatus audiocpp_stream_start_raw(Session& session, const Request* request) {
    const audiocpp_request* c_req = request ? request->inner : nullptr;
    return static_cast<AudiocppStatus>(::audiocpp_stream_start(session.inner, c_req));
}

std::unique_ptr<Event> audiocpp_stream_push_raw(
    Session& session,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels,
    int64_t start_sample,
    bool want_event,
    AudiocppStatus& out_status) {
    const float* ptr = samples.empty() ? nullptr : samples.data();
    audiocpp_event* raw = nullptr;
    audiocpp_status st = ::audiocpp_stream_push(
        session.inner,
        ptr,
        frames,
        sample_rate,
        channels,
        start_sample,
        want_event ? &raw : nullptr);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Event>(raw, true) : nullptr;
}

std::unique_ptr<Event> audiocpp_stream_next_event_raw(
    Session& session,
    AudiocppStatus& out_status) {
    audiocpp_event* raw = nullptr;
    audiocpp_status st = ::audiocpp_stream_next_event(session.inner, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Event>(raw, true) : nullptr;
}

std::unique_ptr<AudiocppResult> audiocpp_stream_finish_raw(
    Session& session,
    AudiocppStatus& out_status) {
    audiocpp_result* raw = nullptr;
    audiocpp_status st = ::audiocpp_stream_finish(session.inner, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<AudiocppResult>(raw, true) : nullptr;
}

AudiocppStatus audiocpp_stream_reset_raw(Session& session) {
    return static_cast<AudiocppStatus>(::audiocpp_stream_reset(session.inner));
}

int32_t audiocpp_event_is_final_raw(const Event& event) {
    return ::audiocpp_event_is_final(event.inner);
}

std::unique_ptr<AudiocppResult> audiocpp_event_as_result_raw(const Event& event) {
    const audiocpp_result* raw = ::audiocpp_event_as_result(event.inner);
    return raw ? std::make_unique<AudiocppResult>(const_cast<audiocpp_result*>(raw), false)
               : nullptr;
}

size_t audiocpp_event_voice_activity_count_raw(const Event& event) {
    return ::audiocpp_event_voice_activity_count(event.inner);
}

AudiocppStatus audiocpp_event_voice_activity_raw(
    const Event& event,
    size_t index,
    AudiocppVoiceActivityKind& out_kind,
    int64_t& out_sample,
    float& out_probability) {
    audiocpp_voice_activity_kind kind = AUDIOCPP_VOICE_ACTIVITY_SPEECH_START;
    int64_t sample = 0;
    float prob = 0.0f;
    audiocpp_status st = ::audiocpp_event_voice_activity(
        event.inner, index, &kind, &sample, &prob);
    out_kind = static_cast<AudiocppVoiceActivityKind>(kind);
    out_sample = sample;
    out_probability = prob;
    return static_cast<AudiocppStatus>(st);
}

} // namespace audiocpp_bridge
