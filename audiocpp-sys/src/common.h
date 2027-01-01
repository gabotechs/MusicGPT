#ifndef AUDIOCPP_SYS_COMMON_H
#define AUDIOCPP_SYS_COMMON_H

#include <audiocpp.h>
#include <cstdint>
#include <string>
#include "rust/cxx.h"

namespace audiocpp_bridge {

enum class AudiocppStatus : ::std::int32_t;
enum class AudiocppLogLevel : ::std::int32_t;
enum class AudiocppOptionScope : ::std::int32_t;
enum class AudiocppArtifactKind : ::std::int32_t;
enum class AudiocppStreamInputKind : ::std::int32_t;
enum class AudiocppStreamOutputKind : ::std::int32_t;
enum class AudiocppVoiceActivityKind : ::std::int32_t;
struct NullableString;
struct ModelConfig;
struct BackendConfig;

inline std::string to_std_string(rust::Str s) {
    return std::string(s.data(), s.size());
}

inline rust::String to_rust_string(const char* s) {
    return s ? rust::String::lossy(s) : rust::String();
}

inline void assign_c_str(rust::String& out, const char* s) {
    out = to_rust_string(s);
}

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_COMMON_H
