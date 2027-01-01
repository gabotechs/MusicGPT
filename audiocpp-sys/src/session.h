#ifndef AUDIOCPP_SYS_SESSION_H
#define AUDIOCPP_SYS_SESSION_H

#include <audiocpp.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "common.h"
#include "model.h"
#include "options.h"
#include "request.h"
#include "result.h"

namespace audiocpp_bridge {

struct Session {
    audiocpp_session* inner;

    explicit Session(audiocpp_session* ptr);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
};

std::unique_ptr<Session> audiocpp_session_create_raw(
    const Model& model,
    rust::Str task,
    rust::Str mode,
    const BackendConfig* backend_config,
    const Options* options,
    AudiocppStatus& out_status);

std::unique_ptr<Session> audiocpp_session_create_with_impl_raw(
    const Model& model,
    rust::Str task,
    rust::Str mode,
    const BackendConfig* backend_config,
    const NullableString& impl_name,
    const Options* options,
    AudiocppStatus& out_status);

rust::String audiocpp_session_family_raw(const Session& session);

AudiocppStatus audiocpp_session_backend_raw(
    const Session& session,
    rust::String& out_backend,
    int32_t& out_device,
    rust::String& out_device_name,
    rust::String& out_device_description);

AudiocppStatus audiocpp_session_prepare_raw(Session& session, const Request& request);

std::unique_ptr<AudiocppResult> audiocpp_session_run_raw(
    Session& session,
    const Request& request,
    AudiocppStatus& out_status);

int32_t audiocpp_session_supports_batch_raw(const Session& session);

std::unique_ptr<AudiocppResultList> audiocpp_session_run_batch_raw(
    Session& session,
    rust::Slice<const Request* const> requests,
    AudiocppStatus& out_status);

AudiocppStatus audiocpp_session_run_batch_callback_raw(
    Session& session,
    rust::Slice<const Request* const> requests,
    size_t callback,
    uint8_t* user_data);

} // namespace audiocpp_bridge

#endif // AUDIOCPP_SYS_SESSION_H
