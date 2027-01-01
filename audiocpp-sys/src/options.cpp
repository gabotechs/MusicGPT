#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

namespace audiocpp_bridge {

Options::Options(audiocpp_options* ptr) : inner(ptr) {}

Options::~Options() {
    ::audiocpp_options_free(inner);
}

std::unique_ptr<Options> audiocpp_options_create_raw() {
    audiocpp_options* ptr = ::audiocpp_options_create();
    return ptr ? std::make_unique<Options>(ptr) : nullptr;
}

AudiocppStatus audiocpp_options_set_raw(Options& options, rust::Str key, rust::Str value) {
    std::string k = to_std_string(key);
    std::string v = to_std_string(value);
    return static_cast<AudiocppStatus>(
        ::audiocpp_options_set(options.inner, k.c_str(), v.c_str()));
}

} // namespace audiocpp_bridge
