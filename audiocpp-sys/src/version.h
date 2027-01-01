#ifndef AUDIOCPP_SYS_VERSION_H
#define AUDIOCPP_SYS_VERSION_H

#include <audiocpp.h>
#include <cstdint>
#include "common.h"

namespace audiocpp_bridge {

uint32_t audiocpp_abi_version_raw();
rust::String audiocpp_build_version_raw();
rust::String audiocpp_last_error_raw();
rust::String audiocpp_status_string_raw(AudiocppStatus status);
void audiocpp_log_set_raw(size_t log_callback, uint8_t* user_data);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_VERSION_H
