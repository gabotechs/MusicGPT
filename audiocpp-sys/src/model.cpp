#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

namespace audiocpp_bridge {

Model::Model(audiocpp_model* ptr) : inner(ptr) {}

Model::~Model() {
    ::audiocpp_model_free(inner);
}

std::unique_ptr<Model> audiocpp_model_load_raw(
    Registry& registry,
    rust::Str model_path,
    const ModelConfig* config,
    const Options* options,
    AudiocppStatus& out_status) {
    std::string path_buf = to_std_string(model_path);

    std::string family_hint_buf;
    std::string config_id_buf;
    std::string weight_id_buf;
    std::string spec_override_buf;
    audiocpp_model_config c_config{};
    const audiocpp_model_config* c_config_ptr = nullptr;

    if (config != nullptr) {
        if (config->family_hint.present) {
            family_hint_buf = to_std_string(config->family_hint.value);
            c_config.family_hint = family_hint_buf.c_str();
        }
        if (config->config_id.present) {
            config_id_buf = to_std_string(config->config_id.value);
            c_config.config_id = config_id_buf.c_str();
        }
        if (config->weight_id.present) {
            weight_id_buf = to_std_string(config->weight_id.value);
            c_config.weight_id = weight_id_buf.c_str();
        }
        if (config->model_spec_override.present) {
            spec_override_buf = to_std_string(config->model_spec_override.value);
            c_config.model_spec_override = spec_override_buf.c_str();
        }
        c_config_ptr = &c_config;
    }

    const audiocpp_options* c_options = options ? options->inner : nullptr;
    audiocpp_model* raw = nullptr;
    audiocpp_status st = ::audiocpp_model_load(
        registry.inner, path_buf.c_str(), c_config_ptr, c_options, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Model>(raw) : nullptr;
}

rust::String audiocpp_model_family_raw(const Model& model) {
    return to_rust_string(::audiocpp_model_family(model.inner));
}

rust::String audiocpp_model_description_raw(const Model& model) {
    return to_rust_string(::audiocpp_model_description(model.inner));
}

int32_t audiocpp_model_supports_raw(const Model& model, rust::Str task, rust::Str mode) {
    std::string t = to_std_string(task);
    std::string m = to_std_string(mode);
    return ::audiocpp_model_supports(model.inner, t.c_str(), m.c_str());
}

int32_t audiocpp_model_supports_timestamps_raw(const Model& model) {
    return ::audiocpp_model_supports_timestamps(model.inner);
}

int32_t audiocpp_model_supports_speaker_reference_raw(const Model& model) {
    return ::audiocpp_model_supports_speaker_reference(model.inner);
}

int32_t audiocpp_model_supports_style_condition_raw(const Model& model) {
    return ::audiocpp_model_supports_style_condition(model.inner);
}

size_t audiocpp_model_language_count_raw(const Model& model) {
    return ::audiocpp_model_language_count(model.inner);
}

AudiocppStatus audiocpp_model_language_raw(
    const Model& model,
    size_t index,
    rust::String& out_language) {
    const char* lang = nullptr;
    audiocpp_status st = ::audiocpp_model_language(model.inner, index, &lang);
    assign_c_str(out_language, lang);
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_model_option_count_raw(const Model& model, AudiocppOptionScope scope) {
    return ::audiocpp_model_option_count(
        model.inner, static_cast<audiocpp_option_scope>(scope));
}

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
    int32_t& out_required) {
    const char* name = nullptr;
    const char* value_name = nullptr;
    const char* description = nullptr;
    const char* default_value = nullptr;
    const char* min_value = nullptr;
    const char* max_value = nullptr;
    int required = 0;

    audiocpp_status st = ::audiocpp_model_option(
        model.inner,
        static_cast<audiocpp_option_scope>(scope),
        index,
        &name,
        &value_name,
        &description,
        &default_value,
        &min_value,
        &max_value,
        &required);

    assign_c_str(out_name, name);
    assign_c_str(out_value_name, value_name);
    assign_c_str(out_description, description);
    assign_c_str(out_default_value, default_value);
    assign_c_str(out_min_value, min_value);
    assign_c_str(out_max_value, max_value);
    out_required = static_cast<int32_t>(required);
    return static_cast<AudiocppStatus>(st);
}

} // namespace audiocpp_bridge
