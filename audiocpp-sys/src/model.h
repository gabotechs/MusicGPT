#ifndef AUDIOCPP_SYS_MODEL_H
#define AUDIOCPP_SYS_MODEL_H

#include <audiocpp.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "common.h"
#include "options.h"
#include "registry.h"

namespace audiocpp_bridge {

struct Model {
    audiocpp_model* inner;

    explicit Model(audiocpp_model* ptr);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
};

std::unique_ptr<Model> audiocpp_model_load_raw(
    Registry& registry,
    rust::Str model_path,
    const ModelConfig* config,
    const Options* options,
    AudiocppStatus& out_status);

rust::String audiocpp_model_family_raw(const Model& model);
rust::String audiocpp_model_description_raw(const Model& model);
int32_t audiocpp_model_supports_raw(const Model& model, rust::Str task, rust::Str mode);
int32_t audiocpp_model_supports_timestamps_raw(const Model& model);
int32_t audiocpp_model_supports_speaker_reference_raw(const Model& model);
int32_t audiocpp_model_supports_style_condition_raw(const Model& model);

size_t audiocpp_model_language_count_raw(const Model& model);
AudiocppStatus audiocpp_model_language_raw(
    const Model& model,
    size_t index,
    rust::String& out_language);

size_t audiocpp_model_option_count_raw(const Model& model, AudiocppOptionScope scope);
AudiocppStatus audiocpp_model_option_raw(
    const Model& model,
    AudiocppOptionScope scope,
    size_t index,
    rust::String& out_name,
    rust::String& out_value_name,
    rust::String& out_description,
    rust::String& out_default_value,
    rust::String& out_min_value,
    rust::String& out_max_value,
    int32_t& out_required);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_MODEL_H
