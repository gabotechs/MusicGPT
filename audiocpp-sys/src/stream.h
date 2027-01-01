#ifndef AUDIOCPP_SYS_STREAM_H
#define AUDIOCPP_SYS_STREAM_H

#include <audiocpp.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "common.h"
#include "request.h"
#include "result.h"
#include "session.h"

namespace audiocpp_bridge {

struct Event {
    audiocpp_event* inner;
    bool owned;

    Event(audiocpp_event* ptr, bool owned);
    ~Event();
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

// Mechanical non-owning wrapper for borrowed `const audiocpp_event*` passed to
// `audiocpp_stream_event_callback`.
std::unique_ptr<Event> audiocpp_event_from_raw_borrowed_raw(size_t raw);

AudiocppStatus audiocpp_stream_policy_raw(
    const Session& session,
    AudiocppStreamInputKind& out_input,
    AudiocppStreamOutputKind& out_output,
    int64_t& out_preferred_chunk_samples,
    double& out_preferred_chunk_seconds);

AudiocppStatus audiocpp_stream_set_event_callback_raw(
    Session& session,
    size_t callback,
    uint8_t* user_data);

AudiocppStatus audiocpp_stream_start_raw(Session& session, const Request* request);

std::unique_ptr<Event> audiocpp_stream_push_raw(
    Session& session,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels,
    int64_t start_sample,
    bool want_event,
    AudiocppStatus& out_status);

std::unique_ptr<Event> audiocpp_stream_next_event_raw(
    Session& session,
    AudiocppStatus& out_status);

std::unique_ptr<AudiocppResult> audiocpp_stream_finish_raw(
    Session& session,
    AudiocppStatus& out_status);

AudiocppStatus audiocpp_stream_reset_raw(Session& session);

int32_t audiocpp_event_is_final_raw(const Event& event);
std::unique_ptr<AudiocppResult> audiocpp_event_as_result_raw(const Event& event);
size_t audiocpp_event_voice_activity_count_raw(const Event& event);
AudiocppStatus audiocpp_event_voice_activity_raw(
    const Event& event,
    size_t index,
    AudiocppVoiceActivityKind& out_kind,
    int64_t& out_sample,
    float& out_probability);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_STREAM_H
