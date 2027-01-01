#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

#include <vector>

namespace audiocpp_bridge {

Request::Request(audiocpp_request* ptr) : inner(ptr) {}

Request::~Request() {
    ::audiocpp_request_free(inner);
}

std::unique_ptr<Request> audiocpp_request_create_raw() {
    audiocpp_request* ptr = ::audiocpp_request_create();
    return ptr ? std::make_unique<Request>(ptr) : nullptr;
}

AudiocppStatus audiocpp_request_set_text_raw(
    Request& request,
    rust::Str text,
    const NullableString& language) {
    std::string text_buf = to_std_string(text);
    std::string lang_buf;
    const char* lang_ptr = nullptr;
    if (language.present) {
        lang_buf = to_std_string(language.value);
        lang_ptr = lang_buf.c_str();
    }
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_text(request.inner, text_buf.c_str(), lang_ptr));
}

AudiocppStatus audiocpp_request_set_text_language_raw(
    Request& request,
    rust::Str language) {
    std::string lang_buf = to_std_string(language);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_text_language(request.inner, lang_buf.c_str()));
}

AudiocppStatus audiocpp_request_set_audio_raw(
    Request& request,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels) {
    const float* ptr = samples.empty() ? nullptr : samples.data();
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_audio(request.inner, ptr, frames, sample_rate, channels));
}

AudiocppStatus audiocpp_request_set_voice_audio_raw(
    Request& request,
    rust::Slice<const float> samples,
    size_t frames,
    int32_t sample_rate,
    int32_t channels) {
    const float* ptr = samples.empty() ? nullptr : samples.data();
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_voice_audio(request.inner, ptr, frames, sample_rate, channels));
}

AudiocppStatus audiocpp_request_set_voice_id_raw(
    Request& request,
    rust::Str cached_voice_id) {
    std::string id_buf = to_std_string(cached_voice_id);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_voice_id(request.inner, id_buf.c_str()));
}

AudiocppStatus audiocpp_request_set_style_language_raw(
    Request& request,
    rust::Str language) {
    std::string lang_buf = to_std_string(language);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_style_language(request.inner, lang_buf.c_str()));
}

AudiocppStatus audiocpp_request_set_emotion_raw(
    Request& request,
    rust::Str emotion) {
    std::string buf = to_std_string(emotion);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_emotion(request.inner, buf.c_str()));
}

AudiocppStatus audiocpp_request_set_speaking_rate_raw(
    Request& request,
    float speaking_rate) {
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_speaking_rate(request.inner, speaking_rate));
}

AudiocppStatus audiocpp_request_set_pitch_shift_raw(
    Request& request,
    float pitch_shift) {
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_pitch_shift(request.inner, pitch_shift));
}

AudiocppStatus audiocpp_request_set_energy_scale_raw(
    Request& request,
    float energy_scale) {
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_energy_scale(request.inner, energy_scale));
}

AudiocppStatus audiocpp_request_set_style_tag_raw(
    Request& request,
    rust::Str key,
    rust::Str value) {
    std::string k = to_std_string(key);
    std::string v = to_std_string(value);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_style_tag(request.inner, k.c_str(), v.c_str()));
}

AudiocppStatus audiocpp_request_add_artifact_raw(
    Request& request,
    AudiocppArtifactKind kind,
    rust::Str id,
    rust::Slice<const uint8_t> payload,
    size_t& out_index) {
    std::string id_buf = to_std_string(id);
    const void* data = payload.empty() ? nullptr : static_cast<const void*>(payload.data());
    size_t idx = 0;
    audiocpp_status st = ::audiocpp_request_add_artifact(
        request.inner,
        static_cast<audiocpp_artifact_kind>(kind),
        id_buf.c_str(),
        data,
        payload.size(),
        &idx);
    out_index = idx;
    return static_cast<AudiocppStatus>(st);
}

AudiocppStatus audiocpp_request_set_artifact_meta_raw(
    Request& request,
    size_t index,
    rust::Str key,
    rust::Str value) {
    std::string k = to_std_string(key);
    std::string v = to_std_string(value);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_artifact_meta(request.inner, index, k.c_str(), v.c_str()));
}

AudiocppStatus audiocpp_request_set_option_raw(
    Request& request,
    rust::Str key,
    rust::Str value) {
    std::string k = to_std_string(key);
    std::string v = to_std_string(value);
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_option(request.inner, k.c_str(), v.c_str()));
}

AudiocppStatus audiocpp_request_set_option_array_raw(
    Request& request,
    rust::Str key,
    rust::Slice<const rust::String> values) {
    std::string k = to_std_string(key);
    std::vector<std::string> bufs;
    bufs.reserve(values.size());
    std::vector<const char*> ptrs;
    ptrs.reserve(values.size());
    for (const auto& item : values) {
        bufs.emplace_back(item.data(), item.size());
    }
    for (const auto& buf : bufs) {
        ptrs.push_back(buf.c_str());
    }
    const char* const* arr = ptrs.empty() ? nullptr : ptrs.data();
    return static_cast<AudiocppStatus>(
        ::audiocpp_request_set_option_array(request.inner, k.c_str(), arr, ptrs.size()));
}

} // namespace audiocpp_bridge
