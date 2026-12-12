#pragma once

#include <shelf/models/qwen4/model/config.h>
#include <shelf/runtime/mtp/mtp_drafter.h>

namespace shelf::qwen4 {

inline runtime::mtp::AsyncVerifyProfile mtp_async_verify_profile(const Qwen4TextConfig& cfg) noexcept {
    using runtime::mtp::AsyncVerifyProfile;
    return cfg.hidden_size == 2560u && cfg.num_hidden_layers == 48u &&
           cfg.ffn.num_experts == 512u && cfg.ffn.num_experts_per_tok == 10u
        ? AsyncVerifyProfile::FlashNext : AsyncVerifyProfile::Extended;
}

}
