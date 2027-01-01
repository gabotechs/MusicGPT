#ifndef AUDIOCPP_SYS_OPTIONS_H
#define AUDIOCPP_SYS_OPTIONS_H

#include <audiocpp.h>
#include <memory>
#include "common.h"

namespace audiocpp_bridge {

struct Options {
    audiocpp_options* inner;

    explicit Options(audiocpp_options* ptr);
    ~Options();
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
};

std::unique_ptr<Options> audiocpp_options_create_raw();
AudiocppStatus audiocpp_options_set_raw(Options& options, rust::Str key, rust::Str value);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_OPTIONS_H
