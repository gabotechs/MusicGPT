#ifndef AUDIOCPP_SYS_REGISTRY_H
#define AUDIOCPP_SYS_REGISTRY_H

#include <audiocpp.h>
#include <cstddef>
#include <memory>
#include "common.h"

namespace audiocpp_bridge {

struct Registry {
    audiocpp_registry* inner;

    explicit Registry(audiocpp_registry* ptr);
    ~Registry();
    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;
};

std::unique_ptr<Registry> audiocpp_registry_create_raw(
    const NullableString& config_path,
    AudiocppStatus& out_status);
size_t audiocpp_registry_family_count_raw(const Registry& registry);
AudiocppStatus audiocpp_registry_family_raw(
    const Registry& registry,
    size_t index,
    rust::String& out_family);

size_t audiocpp_task_count_raw();
NullableString audiocpp_task_name_raw(size_t index);
NullableString audiocpp_task_from_spec_name_raw(rust::Str spec_task);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_REGISTRY_H
