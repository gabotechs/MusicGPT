#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

namespace audiocpp_bridge {

AudiocppResult::AudiocppResult(audiocpp_result* ptr, bool owned)
    : inner(ptr), owned(owned) {}

AudiocppResult::~AudiocppResult() {
    if (owned) {
        ::audiocpp_result_free(inner);
    }
}

size_t audiocpp_result_list_len_raw(const AudiocppResultList& list) {
    return list.items.size();
}

bool audiocpp_result_list_is_empty_raw(const AudiocppResultList& list) {
    return list.items.empty();
}

std::unique_ptr<AudiocppResult> audiocpp_result_list_take_raw(
    AudiocppResultList& list,
    size_t index) {
    if (index >= list.items.size()) {
        return nullptr;
    }
    return std::move(list.items[index]);
}

std::unique_ptr<AudiocppResult> audiocpp_result_from_raw_borrowed_raw(size_t raw) {
    auto* ptr = reinterpret_cast<audiocpp_result*>(raw);
    return ptr ? std::make_unique<AudiocppResult>(ptr, false) : nullptr;
}

rust::Slice<const float> audiocpp_result_audio_raw(
    const AudiocppResult& result,
    size_t& out_frames,
    int32_t& out_sample_rate,
    int32_t& out_channels,
    AudiocppStatus& out_status) {
    const float* samples = nullptr;
    size_t frames = 0;
    int sample_rate = 0;
    int channels = 0;
    audiocpp_status st = ::audiocpp_result_audio(
        result.inner, &samples, &frames, &sample_rate, &channels);
    out_frames = frames;
    out_sample_rate = static_cast<int32_t>(sample_rate);
    out_channels = static_cast<int32_t>(channels);
    out_status = static_cast<AudiocppStatus>(st);
    if (st == AUDIOCPP_OK && samples != nullptr && frames > 0 && channels > 0) {
        return rust::Slice<const float>(samples, frames * static_cast<size_t>(channels));
    }
    return rust::Slice<const float>();
}

AudiocppStatus audiocpp_result_text_raw(
    const AudiocppResult& result,
    rust::String& out_text,
    rust::String& out_language) {
    const char* text = nullptr;
    const char* lang = nullptr;
    audiocpp_status st = ::audiocpp_result_text(result.inner, &text, &lang);
    assign_c_str(out_text, text);
    assign_c_str(out_language, lang);
    return static_cast<AudiocppStatus>(st);
}

AudiocppStatus audiocpp_result_custom_schema_raw(
    const AudiocppResult& result,
    rust::String& out_schema,
    rust::String& out_data) {
    const char* schema = nullptr;
    const char* data = nullptr;
    audiocpp_status st = ::audiocpp_result_custom_schema(result.inner, &schema, &data);
    assign_c_str(out_schema, schema);
    assign_c_str(out_data, data);
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_result_segment_count_raw(const AudiocppResult& result) {
    return ::audiocpp_result_segment_count(result.inner);
}

AudiocppStatus audiocpp_result_segment_raw(
    const AudiocppResult& result,
    size_t index,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    float& out_confidence,
    rust::String& out_text) {
    int64_t start = 0;
    int64_t end = 0;
    float conf = 0.0f;
    const char* text = nullptr;
    audiocpp_status st = ::audiocpp_result_segment(
        result.inner, index, &start, &end, &conf, &text);
    out_start_sample = start;
    out_end_sample = end;
    out_confidence = conf;
    assign_c_str(out_text, text);
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_result_speaker_turn_count_raw(const AudiocppResult& result) {
    return ::audiocpp_result_speaker_turn_count(result.inner);
}

AudiocppStatus audiocpp_result_speaker_turn_raw(
    const AudiocppResult& result,
    size_t index,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    rust::String& out_speaker_id,
    float& out_confidence,
    rust::String& out_text) {
    int64_t start = 0;
    int64_t end = 0;
    const char* speaker_id = nullptr;
    float conf = 0.0f;
    const char* text = nullptr;
    audiocpp_status st = ::audiocpp_result_speaker_turn(
        result.inner, index, &start, &end, &speaker_id, &conf, &text);
    out_start_sample = start;
    out_end_sample = end;
    assign_c_str(out_speaker_id, speaker_id);
    out_confidence = conf;
    assign_c_str(out_text, text);
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_result_word_count_raw(const AudiocppResult& result) {
    return ::audiocpp_result_word_count(result.inner);
}

AudiocppStatus audiocpp_result_word_raw(
    const AudiocppResult& result,
    size_t index,
    rust::String& out_word,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    float& out_confidence) {
    const char* word = nullptr;
    int64_t start = 0;
    int64_t end = 0;
    float conf = 0.0f;
    audiocpp_status st = ::audiocpp_result_word(
        result.inner, index, &word, &start, &end, &conf);
    assign_c_str(out_word, word);
    out_start_sample = start;
    out_end_sample = end;
    out_confidence = conf;
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_result_named_audio_count_raw(const AudiocppResult& result) {
    return ::audiocpp_result_named_audio_count(result.inner);
}

rust::Slice<const float> audiocpp_result_named_audio_raw(
    const AudiocppResult& result,
    size_t index,
    rust::String& out_id,
    size_t& out_frames,
    int32_t& out_sample_rate,
    int32_t& out_channels,
    AudiocppStatus& out_status) {
    const char* id = nullptr;
    const float* samples = nullptr;
    size_t frames = 0;
    int sample_rate = 0;
    int channels = 0;
    audiocpp_status st = ::audiocpp_result_named_audio(
        result.inner, index, &id, &samples, &frames, &sample_rate, &channels);
    assign_c_str(out_id, id);
    out_frames = frames;
    out_sample_rate = static_cast<int32_t>(sample_rate);
    out_channels = static_cast<int32_t>(channels);
    out_status = static_cast<AudiocppStatus>(st);
    if (st == AUDIOCPP_OK && samples != nullptr && frames > 0 && channels > 0) {
        return rust::Slice<const float>(samples, frames * static_cast<size_t>(channels));
    }
    return rust::Slice<const float>();
}

size_t audiocpp_result_artifact_count_raw(const AudiocppResult& result) {
    return ::audiocpp_result_artifact_count(result.inner);
}

rust::Slice<const uint8_t> audiocpp_result_artifact_raw(
    const AudiocppResult& result,
    size_t index,
    AudiocppArtifactKind& out_kind,
    rust::String& out_id,
    AudiocppStatus& out_status) {
    audiocpp_artifact_kind kind = AUDIOCPP_ARTIFACT_SPEAKER_EMBEDDING;
    const char* id = nullptr;
    const void* payload = nullptr;
    size_t payload_bytes = 0;
    audiocpp_status st = ::audiocpp_result_artifact(
        result.inner, index, &kind, &id, &payload, &payload_bytes);
    out_kind = static_cast<AudiocppArtifactKind>(kind);
    assign_c_str(out_id, id);
    out_status = static_cast<AudiocppStatus>(st);
    if (st == AUDIOCPP_OK && payload != nullptr && payload_bytes > 0) {
        return rust::Slice<const uint8_t>(
            static_cast<const uint8_t*>(payload), payload_bytes);
    }
    return rust::Slice<const uint8_t>();
}

size_t audiocpp_result_artifact_meta_count_raw(
    const AudiocppResult& result,
    size_t index) {
    return ::audiocpp_result_artifact_meta_count(result.inner, index);
}

AudiocppStatus audiocpp_result_artifact_meta_raw(
    const AudiocppResult& result,
    size_t index,
    size_t meta_index,
    rust::String& out_key,
    rust::String& out_value) {
    const char* key = nullptr;
    const char* value = nullptr;
    audiocpp_status st = ::audiocpp_result_artifact_meta(
        result.inner, index, meta_index, &key, &value);
    assign_c_str(out_key, key);
    assign_c_str(out_value, value);
    return static_cast<AudiocppStatus>(st);
}

} // namespace audiocpp_bridge
