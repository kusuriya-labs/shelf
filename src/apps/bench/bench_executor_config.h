#pragma once

#include "bench_rope.h"

#include <shelf/runtime/executor.h>
#include <shelf/runtime/rope_profile.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace shelf::bench {

inline ::shelf::runtime::ExecutorConfig make_quality_executor_config(
    uint32_t prefill_chunk,
    uint32_t batch_size,
    uint32_t required_seq_len,
    bool dump_prefill,
    const std::optional<::shelf::runtime::EffectiveRopeProfile>& rope_profile) {
    ::shelf::runtime::ExecutorConfig exec_config;
    exec_config.max_batch_rows = std::max(prefill_chunk, std::max(2u, batch_size));
    exec_config.max_scheduled_requests = batch_size;
    exec_config.max_scheduled_output_rows =
        dump_prefill ? exec_config.max_batch_rows : batch_size;
    exec_config.max_context_tokens = required_seq_len;
    exec_config.disable_head_screen = true;
    if (rope_profile.has_value()) exec_config.rope_profile = *rope_profile;
    return exec_config;
}

inline Result<runtime::ExecutorConfig> make_batch_executor_config(
    uint32_t sched_tokens,
    uint32_t prefix, uint32_t suffix, uint32_t max_new_tokens,
    const std::optional<::shelf::runtime::EffectiveRopeProfile>& rope_profile) {
    ::shelf::runtime::ExecutorConfig exec_config;
    const uint64_t request_tokens = static_cast<uint64_t>(prefix) + suffix + max_new_tokens;
    const uint64_t capacity = request_tokens + 8u;
    if (capacity > std::numeric_limits<int32_t>::max()) {
        return Status::out_of_range("batch sequence length exceeds the position range", __FILE__, __LINE__);
    }
    if (rope_profile) {
        const Status status = check_bench_rope_len(*rope_profile, "auto", static_cast<uint32_t>(request_tokens));
        if (!status.ok()) return status;
        exec_config.rope_profile = *rope_profile;
    }
    exec_config.max_batch_rows = sched_tokens;
    exec_config.max_scheduled_requests = 1u;
    exec_config.max_context_tokens = static_cast<uint32_t>(capacity);
    return exec_config;
}

inline ::shelf::runtime::ExecutorConfig make_pp_executor_config(
    uint32_t exec_max_tokens,
    uint32_t required_seq_len,
    ::shelf::runtime::DecodeBackend backend,
    const std::optional<::shelf::runtime::EffectiveRopeProfile>& rope_profile) {
    ::shelf::runtime::ExecutorConfig exec_config;
    exec_config.max_batch_rows = exec_max_tokens;
    exec_config.max_scheduled_requests = 1u;
    exec_config.max_context_tokens = required_seq_len;
    exec_config.disable_head_screen = true;
    exec_config.backend = backend;
    if (rope_profile.has_value()) exec_config.rope_profile = *rope_profile;
    return exec_config;
}

inline Result<runtime::ExecutorConfig> make_tg_executor_config(
    uint32_t prefill_chunk,
    uint32_t tokens,
    uint32_t warmup,
    uint32_t context,
    ::shelf::runtime::DecodeBackend backend,
    const std::optional<::shelf::runtime::EffectiveRopeProfile>& rope_profile) {
    ::shelf::runtime::ExecutorConfig exec_config;
    const uint64_t decode_steps = static_cast<uint64_t>(tokens) + warmup;
    const uint64_t required_seq_len = context + decode_steps + 1u;
    const uint64_t decode_rows = decode_steps + 16u;
    if (std::max(required_seq_len, decode_rows) > std::numeric_limits<int32_t>::max()) {
        return Status::out_of_range("tg dimensions exceed the position or row range", __FILE__, __LINE__);
    }
    exec_config.max_batch_rows = std::max(prefill_chunk, static_cast<uint32_t>(decode_rows));
    exec_config.max_scheduled_requests = 1u;
    exec_config.max_context_tokens = static_cast<uint32_t>(required_seq_len);
    exec_config.backend = backend;
    if (rope_profile.has_value()) exec_config.rope_profile = *rope_profile;
    return exec_config;
}

}
