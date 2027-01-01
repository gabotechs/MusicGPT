#include "audiocpp-sys/src/lib.rs.h"
#include "common.h"

#include <vector>

namespace audiocpp_bridge {

Session::Session(audiocpp_session* ptr) : inner(ptr) {}

Session::~Session() {
    ::audiocpp_session_free(inner);
}

std::unique_ptr<Session> audiocpp_session_create_raw(
    const Model& model,
    rust::Str task,
    rust::Str mode,
    const BackendConfig* backend_config,
    const Options* options,
    AudiocppStatus& out_status) {
    std::string task_buf = to_std_string(task);
    std::string mode_buf = to_std_string(mode);

    std::string backend_buf;
    audiocpp_backend_config c_cfg{};
    const audiocpp_backend_config* c_cfg_ptr = nullptr;
    if (backend_config != nullptr) {
        if (backend_config->backend.present) {
            backend_buf = to_std_string(backend_config->backend.value);
            c_cfg.backend = backend_buf.c_str();
        }
        c_cfg.device = backend_config->device;
        c_cfg.threads = backend_config->threads;
        c_cfg_ptr = &c_cfg;
    }

    const audiocpp_options* c_options = options ? options->inner : nullptr;
    audiocpp_session* raw = nullptr;
    audiocpp_status st = ::audiocpp_session_create(
        model.inner, task_buf.c_str(), mode_buf.c_str(), c_cfg_ptr, c_options, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Session>(raw) : nullptr;
}

std::unique_ptr<Session> audiocpp_session_create_with_impl_raw(
    const Model& model,
    rust::Str task,
    rust::Str mode,
    const BackendConfig* backend_config,
    const NullableString& impl_name,
    const Options* options,
    AudiocppStatus& out_status) {
    std::string task_buf = to_std_string(task);
    std::string mode_buf = to_std_string(mode);

    std::string backend_buf;
    audiocpp_backend_config c_cfg{};
    const audiocpp_backend_config* c_cfg_ptr = nullptr;
    if (backend_config != nullptr) {
        if (backend_config->backend.present) {
            backend_buf = to_std_string(backend_config->backend.value);
            c_cfg.backend = backend_buf.c_str();
        }
        c_cfg.device = backend_config->device;
        c_cfg.threads = backend_config->threads;
        c_cfg_ptr = &c_cfg;
    }

    std::string impl_buf;
    const char* impl_ptr = nullptr;
    if (impl_name.present) {
        impl_buf = to_std_string(impl_name.value);
        impl_ptr = impl_buf.c_str();
    }

    const audiocpp_options* c_options = options ? options->inner : nullptr;
    audiocpp_session* raw = nullptr;
    audiocpp_status st = ::audiocpp_session_create_with_impl(
        model.inner,
        task_buf.c_str(),
        mode_buf.c_str(),
        c_cfg_ptr,
        impl_ptr,
        c_options,
        &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<Session>(raw) : nullptr;
}

rust::String audiocpp_session_family_raw(const Session& session) {
    return to_rust_string(::audiocpp_session_family(session.inner));
}

AudiocppStatus audiocpp_session_backend_raw(
    const Session& session,
    rust::String& out_backend,
    int32_t& out_device,
    rust::String& out_device_name,
    rust::String& out_device_description) {
    const char* backend = nullptr;
    int device = 0;
    const char* device_name = nullptr;
    const char* device_desc = nullptr;
    audiocpp_status st = ::audiocpp_session_backend(
        session.inner, &backend, &device, &device_name, &device_desc);
    assign_c_str(out_backend, backend);
    out_device = static_cast<int32_t>(device);
    assign_c_str(out_device_name, device_name);
    assign_c_str(out_device_description, device_desc);
    return static_cast<AudiocppStatus>(st);
}

AudiocppStatus audiocpp_session_prepare_raw(Session& session, const Request& request) {
    return static_cast<AudiocppStatus>(
        ::audiocpp_session_prepare(session.inner, request.inner));
}

std::unique_ptr<AudiocppResult> audiocpp_session_run_raw(
    Session& session,
    const Request& request,
    AudiocppStatus& out_status) {
    audiocpp_result* raw = nullptr;
    audiocpp_status st = ::audiocpp_session_run(session.inner, request.inner, &raw);
    out_status = static_cast<AudiocppStatus>(st);
    return raw ? std::make_unique<AudiocppResult>(raw, true) : nullptr;
}

int32_t audiocpp_session_supports_batch_raw(const Session& session) {
    return ::audiocpp_session_supports_batch(session.inner);
}

std::unique_ptr<AudiocppResultList> audiocpp_session_run_batch_raw(
    Session& session,
    rust::Slice<const Request* const> requests,
    AudiocppStatus& out_status) {
    std::vector<const audiocpp_request*> req_ptrs;
    req_ptrs.reserve(requests.size());
    for (const Request* req : requests) {
        req_ptrs.push_back(req ? req->inner : nullptr);
    }

    std::vector<audiocpp_result*> raw_results(requests.size(), nullptr);
    audiocpp_status st = ::audiocpp_session_run_batch(
        session.inner,
        req_ptrs.empty() ? nullptr : req_ptrs.data(),
        req_ptrs.size(),
        raw_results.empty() ? nullptr : raw_results.data());
    out_status = static_cast<AudiocppStatus>(st);

    if (st != AUDIOCPP_OK) {
        return nullptr;
    }

    auto list = std::make_unique<AudiocppResultList>();
    list->items.reserve(raw_results.size());
    for (audiocpp_result* raw : raw_results) {
        list->items.push_back(raw ? std::make_unique<AudiocppResult>(raw, true) : nullptr);
    }
    return list;
}

AudiocppStatus audiocpp_session_run_batch_callback_raw(
    Session& session,
    rust::Slice<const Request* const> requests,
    size_t callback,
    uint8_t* user_data) {
    std::vector<const audiocpp_request*> req_ptrs;
    req_ptrs.reserve(requests.size());
    for (const Request* req : requests) {
        req_ptrs.push_back(req ? req->inner : nullptr);
    }

    auto cb = reinterpret_cast<audiocpp_batch_result_callback>(callback);
    return static_cast<AudiocppStatus>(::audiocpp_session_run_batch_callback(
        session.inner,
        req_ptrs.empty() ? nullptr : req_ptrs.data(),
        req_ptrs.size(),
        cb,
        static_cast<void*>(user_data)));
}

} // namespace audiocpp_bridge
