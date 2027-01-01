#ifndef AUDIOCPP_SYS_REQUEST_H
#define AUDIOCPP_SYS_REQUEST_H

#include <audiocpp.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "common.h"

namespace audiocpp_bridge {

struct Request {
    audiocpp_request* inner;

    explicit Request(audiocpp_request* ptr);
    ~Request();
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
};

std::unique_ptr<Request> audiocpp_request_create_raw();

AudiocppStatus audiocpp_request_set_text_raw(
    Request& request,
    rust::Str text,
    const NullableString& language);
AudiocppStatus audiocpp_request_set_text_language_raw(
    Request& request,
    rust::Str language);
AudiocppStatus audiocpp_request_set_audio_raw(
    Request& request,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels);
AudiocppStatus audiocpp_request_set_voice_audio_raw(
    Request& request,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels);
AudiocppStatus audiocpp_request_set_voice_id_raw(
    Request& request,
    rust::Str cached_voice_id);
AudiocppStatus audiocpp_request_set_style_language_raw(
    Request& request,
    rust::Str language);
AudiocppStatus audiocpp_request_set_emotion_raw(
    Request& request,
    rust::Str emotion);
AudiocppStatus audiocpp_request_set_speaking_rate_raw(
    Request& request,
    float speaking_rate);
AudiocppStatus audiocpp_request_set_pitch_shift_raw(
    Request& request,
    float pitch_shift);
AudiocppStatus audiocpp_request_set_energy_scale_raw(
    Request& request,
    float energy_scale);
AudiocppStatus audiocpp_request_set_style_tag_raw(
    Request& request,
    rust::Str key,
    rust::Str value);
AudiocppStatus audiocpp_request_add_artifact_raw(
    Request& request,
    AudiocppArtifactKind kind,
    rust::Str id,
    rust::Slice<const uint8_t> payload,
    size_t& out_index);
AudiocppStatus audiocpp_request_set_artifact_meta_raw(
    Request& request,
    size_t index,
    rust::Str key,
    rust::Str value);
AudiocppStatus audiocpp_request_set_option_raw(
    Request& request,
    rust::Str key,
    rust::Str value);
AudiocppStatus audiocpp_request_set_option_array_raw(
    Request& request,
    rust::Str key,
    rust::Slice<const rust::String> values);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_REQUEST_H
