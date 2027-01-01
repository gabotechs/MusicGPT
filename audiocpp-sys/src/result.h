#ifndef AUDIOCPP_SYS_RESULT_H
#define AUDIOCPP_SYS_RESULT_H

#include <audiocpp.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "common.h"

namespace audiocpp_bridge {

struct AudiocppResult {
    audiocpp_result* inner;
    bool owned;

    AudiocppResult(audiocpp_result* ptr, bool owned);
    ~AudiocppResult();
    AudiocppResult(const AudiocppResult&) = delete;
    AudiocppResult& operator=(const AudiocppResult&) = delete;
};

// Minimal cxx bridge container for the `audiocpp_result**` output array of
// `audiocpp_session_run_batch`, because cxx cannot return `Vec<UniquePtr<T>>`.
struct AudiocppResultList {
    std::vector<std::unique_ptr<AudiocppResult>> items;
};

size_t audiocpp_result_list_len_raw(const AudiocppResultList& list);
bool audiocpp_result_list_is_empty_raw(const AudiocppResultList& list);
std::unique_ptr<AudiocppResult> audiocpp_result_list_take_raw(
    AudiocppResultList& list,
    size_t index);

// Mechanical non-owning wrapper for borrowed `const audiocpp_result*` passed to
// `audiocpp_batch_result_callback`.
std::unique_ptr<AudiocppResult> audiocpp_result_from_raw_borrowed_raw(size_t raw);

rust::Slice<const float> audiocpp_result_audio_raw(
    const AudiocppResult& result,
    size_t& out_frames,
    int32_t& out_sample_rate,
    int32_t& out_channels,
    AudiocppStatus& out_status);

AudiocppStatus audiocpp_result_text_raw(
    const AudiocppResult& result,
    rust::String& out_text,
    rust::String& out_language);

AudiocppStatus audiocpp_result_custom_schema_raw(
    const AudiocppResult& result,
    rust::String& out_schema,
    rust::String& out_data);

size_t audiocpp_result_segment_count_raw(const AudiocppResult& result);
AudiocppStatus audiocpp_result_segment_raw(
    const AudiocppResult& result,
    size_t index,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    float& out_confidence,
    rust::String& out_text);

size_t audiocpp_result_speaker_turn_count_raw(const AudiocppResult& result);
AudiocppStatus audiocpp_result_speaker_turn_raw(
    const AudiocppResult& result,
    size_t index,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    rust::String& out_speaker_id,
    float& out_confidence,
    rust::String& out_text);

size_t audiocpp_result_word_count_raw(const AudiocppResult& result);
AudiocppStatus audiocpp_result_word_raw(
    const AudiocppResult& result,
    size_t index,
    rust::String& out_word,
    int64_t& out_start_sample,
    int64_t& out_end_sample,
    float& out_confidence);

size_t audiocpp_result_named_audio_count_raw(const AudiocppResult& result);
rust::Slice<const float> audiocpp_result_named_audio_raw(
    const AudiocppResult& result,
    size_t index,
    rust::String& out_id,
    size_t& out_frames,
    int32_t& out_sample_rate,
    int32_t& out_channels,
    AudiocppStatus& out_status);

size_t audiocpp_result_artifact_count_raw(const AudiocppResult& result);
rust::Slice<const uint8_t> audiocpp_result_artifact_raw(
    const AudiocppResult& result,
    size_t index,
    AudiocppArtifactKind& out_kind,
    rust::String& out_id,
    AudiocppStatus& out_status);

size_t audiocpp_result_artifact_meta_count_raw(
    const AudiocppResult& result,
    size_t index);
AudiocppStatus audiocpp_result_artifact_meta_raw(
    const AudiocppResult& result,
    size_t index,
    size_t meta_index,
    rust::String& out_key,
    rust::String& out_value);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_RESULT_H
