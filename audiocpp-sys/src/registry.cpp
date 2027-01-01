#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

namespace audiocpp_bridge {

Registry::Registry(audiocpp_registry* ptr) : inner(ptr) {}

Registry::~Registry() {
    ::audiocpp_registry_free(inner);
}

std::unique_ptr<Registry> audiocpp_registry_create_raw(
    const NullableString& config_path,
    AudiocppStatus& out_status) {
    std::string path_buf;
    const char* path_ptr = nullptr;
    if (config_path.present) {
        path_buf = to_std_string(config_path.value);
        path_ptr = path_buf.c_str();
    }
    audiocpp_registry* raw = nullptr;
    audiocpp_status st = ::audiocpp_registry_create(path_ptr, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Registry>(raw) : nullptr;
}

size_t audiocpp_registry_family_count_raw(const Registry& registry) {
    return ::audiocpp_registry_family_count(registry.inner);
}

AudiocppStatus audiocpp_registry_family_raw(
    const Registry& registry,
    size_t index,
    rust::String& out_family) {
    const char* fam = nullptr;
    audiocpp_status st = ::audiocpp_registry_family(registry.inner, index, &fam);
    assign_c_str(out_family, fam);
    return static_cast<AudiocppStatus>(st);
}

size_t audiocpp_task_count_raw() {
    return ::audiocpp_task_count();
}

NullableString audiocpp_task_name_raw(size_t index) {
    const char* name = ::audiocpp_task_name(index);
    if (!name) {
        return NullableString{false, rust::String()};
    }
    return NullableString{true, to_rust_string(name)};
}

NullableString audiocpp_task_from_spec_name_raw(rust::Str spec_task) {
    std::string s = to_std_string(spec_task);
    const char* name = ::audiocpp_task_from_spec_name(s.c_str());
    if (!name) {
        return NullableString{false, rust::String()};
    }
    return NullableString{true, to_rust_string(name)};
}

} // namespace audiocpp_bridge
