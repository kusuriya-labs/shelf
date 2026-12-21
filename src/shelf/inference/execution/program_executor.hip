#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/kv_calib_dump.h>
#include <shelf/inference/execution/linear_input_dump.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/inference/execution/weight_slot_validation.h>
#include <shelf/kernels/optimized/attention/qsa_sparse.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/runtime/tp/tp_argmax.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <vector>
namespace shelf::execution {

using shelf::Result;
using shelf::Status;
using ::shelf::runtime::StagingProgramRefs;
using ::shelf::runtime::StagingSectionOffsets;
using ::shelf::runtime::staging_section_offsets;
using ::shelf::runtime::staging_bytes_for;

Status fill_staging_image(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& binding,
    const HostExecutionContext& ctx,
    ::shelf::runtime::DeviceProgramView* prog_out,
    ::shelf::runtime::DispatchBinding* binding_out,
    ::shelf::runtime::DeviceValueBinding* values_out,
    StagingProgramRefs* refs_out) {
    const auto& plan = program;
    uint32_t n = 0;
    for (uint32_t i = 0; i < binding.input_count; ++i) {
        const ::shelf::runtime::ValueId vid{binding.input_slots[i]};
        const auto* found = plan.find_value(vid);
        if (found == nullptr)
            return Status::invalid_argument("dispatch input value unbound", __FILE__, __LINE__);
        auto& d = values_out[n++];
        d.logical_value = vid.id;
        d.storage = found->storage;
        d.dtype = found->dtype;
        d.row_domain = found->row_domain;
        d.slot = found->slot;
        d.feature_count = found->feature_count;
        d.row_stride = found->row_stride;
        d.bytes = found->bytes;
        if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_INPUT) {
            if (found->slot >= ctx.external_input_count || ctx.external_inputs == nullptr)
                return Status::invalid_argument("external input slot out of range", __FILE__, __LINE__);
            d.offset = reinterpret_cast<uint64_t>(ctx.external_inputs[found->slot]);
        } else if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT) {
            if (found->slot >= ctx.external_output_count || ctx.external_outputs == nullptr)
                return Status::invalid_argument("external output slot out of range", __FILE__, __LINE__);
            d.offset = reinterpret_cast<uint64_t>(ctx.external_outputs[found->slot]);
        } else {
            d.offset = found->offset;
        }
    }
    for (uint32_t i = 0; i < binding.output_count; ++i) {
        const ::shelf::runtime::ValueId vid{binding.output_slots[i]};
        const auto* found = plan.find_value(vid);
        if (found == nullptr)
            return Status::invalid_argument("dispatch output value unbound", __FILE__, __LINE__);
        auto& d = values_out[n++];
        d.logical_value = vid.id;
        d.storage = found->storage;
        d.dtype = found->dtype;
        d.row_domain = found->row_domain;
        d.slot = found->slot;
        d.feature_count = found->feature_count;
        d.row_stride = found->row_stride;
        d.bytes = found->bytes;
        if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_INPUT) {
            if (found->slot >= ctx.external_input_count || ctx.external_inputs == nullptr)
                return Status::invalid_argument("external input slot out of range", __FILE__, __LINE__);
            d.offset = reinterpret_cast<uint64_t>(ctx.external_inputs[found->slot]);
        } else if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT) {
            if (found->slot >= ctx.external_output_count || ctx.external_outputs == nullptr)
                return Status::invalid_argument("external output slot out of range", __FILE__, __LINE__);
            d.offset = reinterpret_cast<uint64_t>(ctx.external_outputs[found->slot]);
        } else {
            d.offset = found->offset;
        }
    }
    if (refs_out != nullptr) {
        const ::shelf::runtime::ProgramStagingMeta* meta = ctx.program_meta;
        refs_out->ranges = (meta != nullptr) ? meta->ranges : nullptr;
        refs_out->range_count =
            (meta != nullptr) ? meta->range_count
                              : static_cast<uint32_t>(plan.workspace.ranges.size());
        refs_out->states = (meta != nullptr) ? meta->states : nullptr;
        refs_out->state_count =
            (meta != nullptr) ? meta->state_count
                              : static_cast<uint32_t>(plan.states.size());
    }
    *binding_out = binding;
    prog_out->values = static_cast<const ::shelf::runtime::DeviceValueBinding*>(nullptr);
    prog_out->value_count = n;
    prog_out->weight_table = ctx.device_weight_table();
    prog_out->weight_slot_count = ctx.weight_count;
    prog_out->parameter_table = ctx.parameters;
    prog_out->parameter_slot_count = ctx.parameter_count;
    prog_out->workspace_ranges = static_cast<const ::shelf::runtime::DeviceWorkspaceRange*>(nullptr);
    prog_out->workspace_range_count = static_cast<uint32_t>(plan.workspace.ranges.size());
    prog_out->states = static_cast<const ::shelf::runtime::DeviceStateBinding*>(nullptr);
    prog_out->state_count = static_cast<uint32_t>(plan.states.size());
    prog_out->workspace_base = reinterpret_cast<uint64_t>(ctx.workspace);
    return Status::make_ok();
}



using ::shelf::Result;
using ::shelf::Status;
using ::shelf::runtime::WeightSlot;
using ::shelf::runtime::StaticParameterSlot;

Result<HostResolvedValue> resolve_host_value(
    const ::shelf::runtime::Program& program,
    ::shelf::runtime::ValueId id,
    const HostExecutionContext& ctx) {
    const auto* found = program.find_value(id);
    if (found == nullptr)
        return Status::invalid_argument("value unbound", __FILE__, __LINE__);
    HostResolvedValue out{};
    out.row_stride = found->row_stride;
    out.feature_count = found->feature_count;
    out.dtype = found->dtype;
    out.row_domain = found->row_domain;
    if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_INPUT) {
        if (found->slot >= ctx.external_input_count || ctx.external_inputs == nullptr)
            return Status::invalid_argument("external input slot out of range", __FILE__, __LINE__);
        out.ptr = const_cast<void*>(ctx.external_inputs[found->slot]);
    } else if (found->storage == ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT) {
        if (found->slot >= ctx.external_output_count || ctx.external_outputs == nullptr)
            return Status::invalid_argument("external output slot out of range", __FILE__, __LINE__);
        out.ptr = ctx.external_outputs[found->slot];
    } else {
        if (ctx.workspace == nullptr)
            return Status::invalid_state("workspace not bound", __FILE__, __LINE__);
        out.ptr = ctx.workspace + found->offset;
    }
    if (ctx.sp_row_offset != 0u &&
        out.row_domain == ::shelf::runtime::ValueRowDomain::TOKEN_ROWS &&
        out.ptr != nullptr) {
        const std::size_t elem = ::shelf::runtime::value_dtype_bytes(out.dtype);
        out.ptr = static_cast<uint8_t*>(out.ptr) +
                  static_cast<std::size_t>(ctx.sp_row_offset) * out.row_stride * elem;
    }
    return out;
}

namespace {
const bool g_op_dump_enabled = [] {
    const char* e = std::getenv("SHELF_OP_DUMP");
    return e != nullptr && e[0] != '\0';
}();
const bool g_op_sync_enabled = [] {
    const char* e = std::getenv("SHELF_OP_SYNC");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}();
const bool g_op_fallback_debug_enabled = [] {
    const char* e = std::getenv("SHELF_OP_FALLBACK_DEBUG");
    return e != nullptr && e[0] != '\0';
}();
struct OpDumpTimer {
    std::chrono::steady_clock::time_point t0;
    const ::shelf::runtime::KernelId id;
    explicit OpDumpTimer(::shelf::runtime::KernelId k) : t0(std::chrono::steady_clock::now()), id(k) {}
    ~OpDumpTimer() {
        if (!g_op_dump_enabled) return;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "OPDUMP %s %.4f\n", ::shelf::runtime::kernel_to_name(id), ms);
    }
};
}

// A dispatch whose values live in the grouped row domain has no correctness path: the
// interpreter counts rows in tokens, so it would process part of a group plane and leave
// the rest stale. Report the geometry instead of running it.
namespace {
struct FallbackDomain {
    bool grouped = false;
    uint32_t rows = 0;
};

FallbackDomain fallback_domain(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    const HostExecutionContext& ctx) {
    FallbackDomain out;
    out.rows = ctx.actual_rows;
    const uint32_t slots = b.input_count + b.output_count;
    for (uint32_t i = 0u; i < slots; ++i) {
        const uint32_t slot = i < b.input_count ? b.input_slots[i] : b.output_slots[i - b.input_count];
        const Result<HostResolvedValue> v =
            resolve_host_value(program, ::shelf::runtime::ValueId{slot}, ctx);
        if (!v.ok()) continue;
        if (v.value().row_domain == ::shelf::runtime::ValueRowDomain::GROUPED_ROWS) {
            out.grouped = true;
            out.rows = moe_group_rows(b, ctx);
            return out;
        }
    }
    return out;
}
}  // namespace

static int bucket_to_index(::shelf::runtime::RowBucket bucket) {
    switch (bucket) {
        case ::shelf::runtime::RowBucket::R16: return 0;
        case ::shelf::runtime::RowBucket::R32: return 1;
        case ::shelf::runtime::RowBucket::R64: return 2;
        case ::shelf::runtime::RowBucket::R128: return 3;
        case ::shelf::runtime::RowBucket::R256: return 4;
        case ::shelf::runtime::RowBucket::R512: return 5;
        case ::shelf::runtime::RowBucket::R1024: return 6;
        case ::shelf::runtime::RowBucket::R2048: return 7;
        case ::shelf::runtime::RowBucket::R4096: return 8;
        case ::shelf::runtime::RowBucket::R8192: return 9;
    }
    return -1;
}

static Status upload_staging_pool_slot(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& binding,
    const HostExecutionContext& ctx,
    uint64_t slot,
    uint8_t* dev_base,
    hipStream_t stream) {
    if (ctx.host_staging == nullptr || ctx.staging_bytes < ctx.staging_pool->bytes[slot])
        return Status::invalid_state(
            "dispatch staging not bound for pool upload", __FILE__, __LINE__);
    const uint64_t nval = static_cast<uint64_t>(binding.input_count + binding.output_count);
    const auto seco = staging_section_offsets(nval);
    auto* host_base = static_cast<uint8_t*>(ctx.host_staging);
    auto* binding_host = reinterpret_cast<::shelf::runtime::DispatchBinding*>(host_base);
    auto* values_host = reinterpret_cast<::shelf::runtime::DeviceValueBinding*>(host_base + seco.values);
    auto* refs_host = reinterpret_cast<StagingProgramRefs*>(host_base + seco.refs);
    ::shelf::runtime::DeviceProgramView prog_host{};
    Status fst = fill_staging_image(
        program, binding, ctx, &prog_host, binding_host, values_host,
        refs_host);
    if (!fst.ok()) return fst;
    hipError_t uherr = hipMemcpyAsync(dev_base, ctx.host_staging,
                                      ctx.staging_pool->bytes[slot],
                                      hipMemcpyHostToDevice, stream);
    if (uherr != hipSuccess)
        return Status::hip_error("hipMemcpyAsync staging pool",
                                 hipGetErrorString(uherr), __FILE__, __LINE__);
    uherr = hipStreamSynchronize(stream);
    if (uherr != hipSuccess)
        return Status::hip_error("staging pool upload sync",
                                 hipGetErrorString(uherr), __FILE__, __LINE__);
    ctx.staging_pool->uploaded[slot] = 1;
    return Status::make_ok();
}

Status refresh_staging_pool_bucket(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.staging_pool == nullptr || ctx.staging_pool->device == nullptr)
        return Status::make_ok();
    const int bidx = bucket_to_index(program.row_bucket);
    if (bidx < 0) return Status::make_ok();
    for (uint32_t bindx = 0u; bindx < static_cast<uint32_t>(program.dispatches.size()); ++bindx) {
        const uint64_t slot = ctx.staging_pool->slot(static_cast<uint32_t>(bidx), bindx);
        if (slot >= ctx.staging_pool->bytes.size() || ctx.staging_pool->bytes[slot] == 0u)
            continue;
        if (slot >= ctx.staging_pool->run_seen.size() || ctx.staging_pool->run_seen[slot] == 0u)
            continue;
        if (ctx.staging_pool->uploaded[slot] != 0u)
            continue;
        uint8_t* dev_base =
            static_cast<uint8_t*>(ctx.staging_pool->device) + ctx.staging_pool->offsets[slot];
        Status st = upload_staging_pool_slot(
            program, program.dispatches[bindx], ctx, slot, dev_base, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status launch_host_binding(
    const ::shelf::runtime::DispatchBinding& binding,
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.sp_row_offset != 0u) {
        return Status::invalid_state(
            "sequence-parallel dispatch fell back to correctness interpreter",
            __FILE__, __LINE__);
    }
    const bool sync_each_op = g_op_dump_enabled || g_op_sync_enabled;
    if (ctx.batch_context == nullptr)
        return Status::invalid_state("batch context not bound", __FILE__, __LINE__);
    if (ctx.scratch == nullptr || ctx.scratch_floats < 2048)
        return Status::invalid_state("dispatch scratch not bound", __FILE__, __LINE__);
    if (ctx.error_word == nullptr)
        return Status::invalid_state("error word not bound", __FILE__, __LINE__);
    const uint64_t nval = static_cast<uint64_t>(binding.input_count + binding.output_count);
    const auto seco = staging_section_offsets(nval);
#ifdef SHELF_HIP_GRAPH
    bool stream_capturing = false;
    {
        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess)
            stream_capturing = (cap_status == hipStreamCaptureStatusActive);
    }
#endif
    uint8_t* dev_base = nullptr;
    bool via_pool = false;
    if (ctx.staging_pool != nullptr && ctx.staging_pool->device != nullptr) {
        const int bidx = bucket_to_index(program.row_bucket);
        const uint32_t bindx =
            static_cast<uint32_t>(&binding - program.dispatches.data());
        if (bidx >= 0 && bindx < program.dispatches.size()) {
            const uint64_t slot = ctx.staging_pool->slot(static_cast<uint32_t>(bidx), bindx);
            if (slot < ctx.staging_pool->bytes.size() && ctx.staging_pool->bytes[slot] > 0) {
                dev_base = static_cast<uint8_t*>(ctx.staging_pool->device)
                           + ctx.staging_pool->offsets[slot];
                via_pool = true;
                if (slot < ctx.staging_pool->run_seen.size())
                    ctx.staging_pool->run_seen[slot] = 1;
                if (!ctx.staging_pool->uploaded[slot]) {
#ifdef SHELF_HIP_GRAPH
                    if (stream_capturing)
                        return Status::invalid_state(
                            "staging pool upload during capture", __FILE__, __LINE__);
#endif
                    Status ust = upload_staging_pool_slot(
                        program, binding, ctx, slot, dev_base, stream);
                    if (!ust.ok()) return ust;
                }
            }
        }
    }
    if (dev_base == nullptr) {
#ifdef SHELF_HIP_GRAPH
        if (stream_capturing)
            return Status::invalid_state(
                "non-pool dispatch staging during capture", __FILE__, __LINE__);
#endif
        if (ctx.staging == nullptr || ctx.host_staging == nullptr || ctx.staging_bytes == 0)
            return Status::invalid_state("dispatch staging not bound", __FILE__, __LINE__);
        const uint64_t need = staging_bytes_for(binding);
        if (need > ctx.staging_bytes)
            return Status::insufficient_memory("dispatch staging too small", __FILE__, __LINE__);
        auto* host_base = static_cast<uint8_t*>(ctx.host_staging);
        auto* binding_host =
            reinterpret_cast<::shelf::runtime::DispatchBinding*>(host_base);
        auto* values_host = reinterpret_cast<::shelf::runtime::DeviceValueBinding*>(host_base + seco.values);
        auto* refs_host = reinterpret_cast<StagingProgramRefs*>(host_base + seco.refs);
        ::shelf::runtime::DeviceProgramView prog_host{};
        Status fst = fill_staging_image(
            program, binding, ctx, &prog_host, binding_host, values_host, refs_host);
        if (!fst.ok()) return fst;
        hipError_t herr = hipMemcpyAsync(ctx.staging, ctx.host_staging, need,
                                         hipMemcpyHostToDevice, stream);
        if (herr != hipSuccess)
            return Status::hip_error("hipMemcpyAsync dispatch staging",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        dev_base = static_cast<uint8_t*>(ctx.staging);
    }
    const auto* refs_dev = reinterpret_cast<const StagingProgramRefs*>(dev_base + seco.refs);
    ::shelf::runtime::DeviceProgramView prog_dev{};
    prog_dev.values = reinterpret_cast<const ::shelf::runtime::DeviceValueBinding*>(dev_base + seco.values);
    prog_dev.value_count = static_cast<uint32_t>(nval);
    prog_dev.weight_table = ctx.device_weight_table();
    prog_dev.weight_slot_count = ctx.weight_count;
    prog_dev.parameter_table = ctx.parameters;
    prog_dev.parameter_slot_count = ctx.parameter_count;
    prog_dev.workspace_ranges =
        reinterpret_cast<const ::shelf::runtime::DeviceWorkspaceRange*>(refs_dev->ranges);
    prog_dev.workspace_range_count = refs_dev->range_count;
    prog_dev.states =
        reinterpret_cast<const ::shelf::runtime::DeviceStateBinding*>(refs_dev->states);
    prog_dev.state_count = refs_dev->state_count;
    prog_dev.workspace_base = reinterpret_cast<uint64_t>(ctx.workspace);
    Status lstat = ::shelf::kernel::launch_model_dispatch_correctness(
        prog_dev, binding, ctx.batch_context, ctx.model_state, ctx.scratch,
        ctx.error_word, stream);
    if (!lstat.ok()) return lstat;
    hipError_t herr = hipSuccess;
    if (!via_pool || sync_each_op ||
        binding.kernel_id == ::shelf::runtime::KernelId::EMBEDDING_LOOKUP) {
#ifdef SHELF_HIP_GRAPH
        if (stream_capturing && via_pool)
            return Status::make_ok();
#endif
        herr = hipStreamSynchronize(stream);
        if (herr != hipSuccess)
            return Status::hip_error("host_dispatch_kernel sync",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

namespace {

uint32_t probe_rows(const HostResolvedValue& v, const HostExecutionContext& ctx) {
    if (v.row_domain == ::shelf::runtime::ValueRowDomain::OUTPUT_ROWS) return ctx.actual_outputs;
    return ctx.actual_rows != 0 ? ctx.actual_rows : 1u;
}

bool output_tail_has_no_work(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    const HostExecutionContext& ctx) {
    if (ctx.actual_outputs != 0u) return false;
    switch (b.kernel_id) {
        case ::shelf::runtime::KernelId::RMS_NORM:
        case ::shelf::runtime::KernelId::OUTPUT_GATHER:
        case ::shelf::runtime::KernelId::SAMPLING:
            break;
        default:
            return false;
    }
    const uint32_t slots = b.input_count + b.output_count;
    for (uint32_t s = 0; s < slots; ++s) {
        const uint32_t slot = s < b.input_count ? b.input_slots[s]
                                                : b.output_slots[s - b.input_count];
        const Result<HostResolvedValue> v =
            resolve_host_value(program, ::shelf::runtime::ValueId{slot}, ctx);
        if (!v.ok()) continue;
        if (v.value().row_domain == ::shelf::runtime::ValueRowDomain::OUTPUT_ROWS)
            return true;
    }
    return false;
}

Status record_value_trace(const ::shelf::runtime::Program& program, std::size_t first,
                          uint32_t count, const HostExecutionContext& ctx,
                          hipStream_t stream) {
    auto* sink = ctx.value_trace;
    if (sink == nullptr || sink->on_value == nullptr) return Status::make_ok();
    for (uint32_t j = 0; j < count; ++j) {
        const auto& binding = program.dispatches[first + j];
        for (uint32_t o = 0; o < binding.output_count; ++o) {
            const uint32_t vid = binding.output_slots[o];
            auto resolved = resolve_host_value(program, ::shelf::runtime::ValueId{vid}, ctx);
            if (!resolved.ok()) return resolved.status();
            const HostResolvedValue v = resolved.value();
            if (v.ptr == nullptr || v.feature_count == 0) continue;
            sink->on_value(vid, v.ptr, v.row_stride, v.feature_count, v.dtype,
                           probe_rows(v, ctx), stream);
        }
    }
    return Status::make_ok();
}

bool greedy_argmax_allowed(const HostExecutionContext& ctx) {
    if (!::shelf::runtime::tp_argmax_enabled() || ::shelf::runtime::logit_bias_enabled() ||
        !ctx.sampled_ids_only || ctx.value_trace || g_op_dump_enabled || ctx.actual_outputs == 0u ||
        ctx.actual_sampled_outputs != ctx.actual_outputs || ctx.staged_requests == nullptr || ctx.staged_request_count == 0u)
        return false;
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& sampling = ctx.staged_requests[i].sampling;
        if (ctx.staged_requests[i].output_count == 0u) continue;
        if (sampling.mode != 1u || sampling.reserved[1] != 0u) return false;
        ::shelf::runtime::TpGreedyProbe probe;
        probe.temperature = sampling.temperature;
        probe.top_p = sampling.top_p;
        probe.min_p = sampling.min_p;
        probe.presence_penalty = ctx.has_presence_penalty ? 1.0f : 0.0f;
        probe.top_k = sampling.top_k;
        probe.has_token_bitmask = sampling.token_bitmask != nullptr;
        if (!::shelf::runtime::tp_greedy_argmax_eligible(probe)) return false;
    }
    return true;
}

}

static bool is_prefix_capture_stateful_op(::shelf::runtime::KernelId kind) noexcept {
    switch (kind) {
        case ::shelf::runtime::KernelId::STATEFUL_CAUSAL_CONV1D:
        case ::shelf::runtime::KernelId::GDN_RECURRENCE:
        case ::shelf::runtime::KernelId::QSA_KEY_CACHE:
        case ::shelf::runtime::KernelId::PLE_CONV:
            return true;
        default:
            return false;
    }
}

static uint32_t find_prefix_capture_state_index(
    const ::shelf::runtime::Program& program,
    uint32_t descriptor_slot,
    ::shelf::runtime::PrimitiveStateKind expected_kind) noexcept {
    if (descriptor_slot == 0u) return UINT32_MAX;
    for (const auto& s : program.states) {
        if (s.slot + 1u == descriptor_slot && s.kind == expected_kind) return s.state_index;
    }
    return UINT32_MAX;
}

static Status copy_device_slice(void* dst, const void* src, std::size_t bytes,
                                hipStream_t stream, const char* tag) {
    if (bytes == 0u) return Status::make_ok();
    const hipError_t err =
        hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error(tag, hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

static Status capture_stateful_op_layer(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& binding,
    const HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.prefix_capture_count == 0u || ctx.prefix_capture_targets == nullptr) {
        return Status::make_ok();
    }
    for (uint32_t k = 0u; k < ctx.prefix_capture_count; ++k) {
        const uint32_t src_slot = ctx.prefix_capture_targets[k].source_slot;
        const uint32_t dst_slot = ctx.prefix_capture_targets[k].destination_slot;
        if (binding.kernel_id == ::shelf::runtime::KernelId::STATEFUL_CAUSAL_CONV1D) {
            const uint32_t state_index = find_prefix_capture_state_index(
                program, binding.descriptor_slot,
                ::shelf::runtime::PrimitiveStateKind::GDN_CONV_STATE);
            const auto& src_gdn = ctx.model_state.gdn;
            const auto& dst_gdn = ctx.prefix_capture_gdn;
            if (state_index == UINT32_MAX || src_gdn.conv_base == nullptr ||
                dst_gdn.conv_base == nullptr || src_slot >= src_gdn.max_sequences ||
                dst_slot >= dst_gdn.max_sequences || state_index >= src_gdn.num_gdn_states) {
                return Status::invalid_state("prefix capture conv state unavailable",
                                             __FILE__, __LINE__);
            }
            const std::size_t bytes =
                static_cast<std::size_t>(src_gdn.conv_history) *
                src_gdn.conv_history_stride * sizeof(shelf::bf16_t);
            const auto* src = src_gdn.conv_base +
                static_cast<uint64_t>(src_slot) * src_gdn.conv_slot_stride +
                static_cast<uint64_t>(state_index) * src_gdn.conv_layer_stride;
            auto* dst = dst_gdn.conv_base +
                static_cast<uint64_t>(dst_slot) * dst_gdn.conv_slot_stride +
                static_cast<uint64_t>(state_index) * dst_gdn.conv_layer_stride;
            Status st = copy_device_slice(dst, src, bytes, stream, "prefix capture gdn conv");
            if (!st.ok()) return st;
        } else if (binding.kernel_id == ::shelf::runtime::KernelId::GDN_RECURRENCE) {
            const uint32_t state_index = find_prefix_capture_state_index(
                program, binding.descriptor_slot,
                ::shelf::runtime::PrimitiveStateKind::GDN_RECURRENCE_STATE);
            const auto& src_gdn = ctx.model_state.gdn;
            const auto& dst_gdn = ctx.prefix_capture_gdn;
            if (state_index == UINT32_MAX || src_gdn.recurrent_base == nullptr ||
                dst_gdn.recurrent_base == nullptr || src_slot >= src_gdn.max_sequences ||
                dst_slot >= dst_gdn.max_sequences || state_index >= src_gdn.num_gdn_states) {
                return Status::invalid_state("prefix capture gdn recurrent state unavailable",
                                             __FILE__, __LINE__);
            }
            const std::size_t bytes =
                static_cast<std::size_t>(src_gdn.num_v_heads) * src_gdn.head_k *
                src_gdn.head_v * sizeof(::shelf::state::GdnStateScalar);
            const auto* src = src_gdn.recurrent_base +
                static_cast<uint64_t>(src_slot) * src_gdn.recurrent_slot_stride +
                static_cast<uint64_t>(state_index) * src_gdn.recurrent_layer_stride;
            auto* dst = dst_gdn.recurrent_base +
                static_cast<uint64_t>(dst_slot) * dst_gdn.recurrent_slot_stride +
                static_cast<uint64_t>(state_index) * dst_gdn.recurrent_layer_stride;
            Status st = copy_device_slice(dst, src, bytes, stream,
                                          "prefix capture gdn recurrent");
            if (!st.ok()) return st;
        } else if (binding.kernel_id == ::shelf::runtime::KernelId::QSA_KEY_CACHE) {
            const uint32_t state_index = find_prefix_capture_state_index(
                program, binding.descriptor_slot,
                ::shelf::runtime::PrimitiveStateKind::QSA_KEY_STATE);
            const auto& src_qsa = ctx.model_state.qsa;
            const auto& dst_qsa = ctx.prefix_capture_qsa;
            if (src_qsa.partial_base == nullptr || dst_qsa.partial_base == nullptr ||
                src_qsa.pool_count_base == nullptr || dst_qsa.pool_count_base == nullptr ||
                src_slot >= src_qsa.max_sequences || dst_slot >= dst_qsa.max_sequences ||
                state_index >= src_qsa.num_qsa_states || state_index >= dst_qsa.num_qsa_states) {
                return Status::invalid_state("prefix capture qsa state unavailable",
                                             __FILE__, __LINE__);
            }
            const std::size_t partial_bytes =
                static_cast<std::size_t>(src_qsa.compress_ratio) * src_qsa.head_dim *
                sizeof(shelf::bf16_t);
            const auto* partial_src = src_qsa.partial_base +
                static_cast<uint64_t>(src_slot) * src_qsa.partial_slot_stride +
                static_cast<uint64_t>(state_index) * src_qsa.partial_layer_stride;
            auto* partial_dst = dst_qsa.partial_base +
                static_cast<uint64_t>(dst_slot) * dst_qsa.partial_slot_stride +
                static_cast<uint64_t>(state_index) * dst_qsa.partial_layer_stride;
            Status st = copy_device_slice(partial_dst, partial_src, partial_bytes, stream,
                                   "prefix capture qsa partial");
            if (!st.ok()) return st;
            const std::size_t count_bytes = 2u * sizeof(uint32_t);
            const auto* count_src = src_qsa.pool_count_base +
                static_cast<uint64_t>(src_slot) * src_qsa.count_slot_stride +
                static_cast<uint64_t>(state_index) * src_qsa.count_layer_stride;
            auto* count_dst = dst_qsa.pool_count_base +
                static_cast<uint64_t>(dst_slot) * dst_qsa.count_slot_stride +
                static_cast<uint64_t>(state_index) * dst_qsa.count_layer_stride;
            st = copy_device_slice(count_dst, count_src, count_bytes, stream,
                                   "prefix capture qsa counts");
            if (!st.ok()) return st;
        } else if (binding.kernel_id == ::shelf::runtime::KernelId::PLE_CONV) {
            const uint32_t state_index = find_prefix_capture_state_index(
                program, binding.descriptor_slot,
                ::shelf::runtime::PrimitiveStateKind::PLE_CONV_STATE);
            const auto& src_ple = ctx.model_state.ple_conv;
            const auto& dst_ple = ctx.prefix_capture_ple_conv;
            if (state_index == UINT32_MAX || src_ple.base == nullptr ||
                dst_ple.base == nullptr || src_slot >= src_ple.max_sequences ||
                dst_slot >= dst_ple.max_sequences || src_ple.layer_stride == 0u ||
                dst_ple.layer_stride != src_ple.layer_stride) {
                return Status::invalid_state("prefix capture ple state unavailable",
                                             __FILE__, __LINE__);
            }
            const std::size_t bytes =
                static_cast<std::size_t>(src_ple.layer_stride) * sizeof(shelf::bf16_t);
            const auto* src = src_ple.base +
                static_cast<uint64_t>(src_slot) * src_ple.slot_stride +
                static_cast<uint64_t>(state_index) * src_ple.layer_stride;
            auto* dst = dst_ple.base +
                static_cast<uint64_t>(dst_slot) * dst_ple.slot_stride +
                static_cast<uint64_t>(state_index) * dst_ple.layer_stride;
            Status st = copy_device_slice(dst, src, bytes, stream, "prefix capture ple conv");
            if (!st.ok()) return st;
        }
    }
    return Status::make_ok();
}

struct DispatchStepResult {
    bool handled = false;
    uint32_t advance = 1;
    SemPath sem_path = SemPath::Correctness;
    uint32_t sem_count = 1;
};

static Result<DispatchStepResult> launch_single_dispatch(
    const ::shelf::runtime::Program& program,
    size_t i,
    const ::shelf::runtime::DispatchBinding& binding,
    KernelMode mode,
    bool sync_each_op,
    HostExecutionContext& ctx,
    hipStream_t stream,
    size_t end) {
    if (mode == KernelMode::Auto) {
        const Result<OptimizedLaunchResult> optimized =
            try_launch_optimized(program, i, ctx, stream, end);
        if (!optimized.ok()) return optimized.status();
        if (optimized.value().kind == OptimizedLaunchKind::Launched) {
            const uint32_t count = optimized.value().dispatch_count;
            if (count == 0u || count > end - i)
                return Status::invalid_state("optimized dispatch range", __FILE__, __LINE__);
            if (sync_each_op) {
                const hipError_t herr = hipStreamSynchronize(stream);
                if (herr != hipSuccess) {
                    char detail[160];
                    std::snprintf(detail, sizeof(detail),
                                  "optimized dispatch sync (op %zu %s rows=%u)", i,
                                  ::shelf::runtime::kernel_to_name(binding.kernel_id),
                                  ctx.actual_rows);
                    return Status::hip_error(detail, hipGetErrorString(herr), __FILE__, __LINE__);
                }
            }
            record_optimized_dispatch(binding.kernel_id);
            for (uint32_t j = 1; j < count; ++j) {
                record_logical_dispatch(program.dispatches[i + j].kernel_id);
                record_optimized_dispatch(program.dispatches[i + j].kernel_id);
            }
            return DispatchStepResult{true, count, SemPath::Optimized, count};
        }
        if (optimized.value().kind == OptimizedLaunchKind::Skipped) {
            return DispatchStepResult{false, optimized.value().dispatch_count, SemPath::Optimized, 0};
        }
    }
    if (binding.kernel_id == ::shelf::runtime::KernelId::SAMPLING &&
        (ctx.presence_rows != nullptr || ::shelf::runtime::ja_langmix_guard_enabled())) {
        auto input = resolve_host_value(program, ::shelf::runtime::ValueId{binding.input_slots[0]}, ctx);
        if (!input.ok()) return input.status();
        if (ctx.presence_rows != nullptr) {
            auto st = apply_sampling_presence(ctx, input.value(), binding.rotary_dim, stream);
            if (!st.ok()) return st;
        }
        if (::shelf::runtime::ja_langmix_guard_enabled()) {
            const uint32_t vocab =
                (binding.rotary_dim != 0u && binding.rotary_dim <= input.value().feature_count)
                    ? binding.rotary_dim : input.value().feature_count;
            auto st = apply_sampling_ja_langmix_guard(ctx, input.value(), vocab, stream);
            if (!st.ok()) return st;
        }
    }
    const FallbackDomain domain = fallback_domain(program, binding, ctx);
    if (domain.grouped) {
        char detail[200];
        std::snprintf(detail, sizeof(detail),
                      "grouped-row dispatch has no correctness path (op %zu %s rows=%u; "
                      "raise the elementwise allowlist or lower the row budget)",
                      i, ::shelf::runtime::kernel_to_name(binding.kernel_id), domain.rows);
        return Status::unsupported(detail, __FILE__, __LINE__);
    }
    if (binding.kernel_id == ::shelf::runtime::KernelId::LINEAR_EXL3_INT8) {
        return Status::unsupported(
            "exl3 linear has no correctness-path kernel", __FILE__, __LINE__);
    }
    if (binding.kernel_id == ::shelf::runtime::KernelId::EMBEDDING_LOOKUP &&
        ctx.mm_embed_count > 0u) {
        return Status::unsupported(
            "multimodal embedding scatter requires optimized embedding dispatch",
            __FILE__, __LINE__);
    }
    if (binding.kernel_id == ::shelf::runtime::KernelId::ROPE &&
        ctx.mrope_pos_3d != nullptr) {
        return Status::unsupported(
            "3D M-RoPE requires optimized rope dispatch",
            __FILE__, __LINE__);
    }
    if (g_op_fallback_debug_enabled) {
        std::fprintf(stderr, "FALLBACK op %zu %s rows=%u io=", i,
                     ::shelf::runtime::kernel_to_name(binding.kernel_id), domain.rows);
        const uint32_t slots = binding.input_count + binding.output_count;
        for (uint32_t o = 0u; o < slots; ++o) {
            const uint32_t slot = o < binding.input_count
                                      ? binding.input_slots[o]
                                      : binding.output_slots[o - binding.input_count];
            const Result<HostResolvedValue> v =
                resolve_host_value(program, ::shelf::runtime::ValueId{slot}, ctx);
            if (!v.ok()) {
                std::fprintf(stderr, " v%u(?)", slot);
                continue;
            }
            std::fprintf(stderr, " v%u(f%u,dt%u,dom%u,s%u)", slot,
                         v.value().feature_count, static_cast<unsigned>(v.value().dtype),
                         static_cast<unsigned>(v.value().row_domain), v.value().row_stride);
        }
        if (binding.weight_index != ::shelf::runtime::kNoWeight)
            std::fprintf(stderr, "  w=%u", binding.weight_index);
        std::fprintf(stderr, "\n");
    }
    Status st = launch_host_binding(binding, program, ctx, stream);
    if (!st.ok()) return st;
    record_fallback_dispatch(binding.kernel_id, domain.rows);
    record_physical_launch(1);
    return DispatchStepResult{true, 1u, SemPath::Correctness, 1u};
}

Status execute_program_range(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    size_t begin,
    size_t end) {
    hipError_t herr = hipSuccess;
    struct MoeDownCombineGuard {
        HostExecutionContext& c;
        ~MoeDownCombineGuard() {
            c.moe_down_packed_active = false;
            c.moe_down_packed_slot = UINT32_MAX;
            c.moe_down_packed_bf16 = nullptr;
            c.moe_down_packed_weight = nullptr;
            c.moe_down_packed_tok_count = nullptr;
            c.moe_down_packed_tokens = 0u;
            c.moe_down_packed_top_k = 0u;
            c.moe_down_packed_stride = 0u;
        }
    } moe_down_combine_guard{ctx};
    ctx.moe_down_packed_active = false;
    ctx.moe_down_packed_slot = UINT32_MAX;
    ctx.moe_down_packed_bf16 = nullptr;
    ctx.moe_down_packed_weight = nullptr;
    ctx.moe_down_packed_tok_count = nullptr;
    ctx.moe_down_packed_tokens = 0u;
    ctx.moe_down_packed_top_k = 0u;
    ctx.moe_down_packed_stride = 0u;
    if (ctx.layer_overrides != nullptr && ctx.layer_override_count != 0) {
        for (uint32_t oi = 0; oi < ctx.layer_override_count; ++oi) {
            ctx.layer_override_injected[oi] = 0;
        }
    }
    auto mode_result = read_kernel_mode();
    if (!mode_result.ok()) return mode_result.status();
    const KernelMode mode = mode_result.value();
    const bool sync_each_op = g_op_dump_enabled || g_op_sync_enabled;
    size_t i = begin;
    while (i < end) {
        if (i == ctx.argmax_skip_dispatch) {
            ctx.argmax_skip_dispatch = UINT32_MAX;
            ++i;
            continue;
        }
        const auto& binding = program.dispatches[i];
        if (output_tail_has_no_work(program, binding, ctx)) {
            ++i;
            continue;
        }
        if (ctx.layer_overrides != nullptr && ctx.layer_override_count != 0) {
            for (uint32_t oi = 0; oi < ctx.layer_override_count; ++oi) {
                if (ctx.layer_override_injected[oi] != 0) continue;
                const LayerInputOverride& ov = ctx.layer_overrides[oi];
                bool consumes = false;
                for (uint32_t s = 0; s < binding.input_count &&
                                    s < ::shelf::runtime::kMaxIoSlots; ++s) {
                    if (binding.input_slots[s] == ov.value_id.id) {
                        consumes = true;
                        break;
                    }
                }
                if (!consumes) continue;
                ctx.layer_override_injected[oi] = 1;
                auto resolved = resolve_host_value(program, ov.value_id, ctx);
                if (!resolved.ok()) return resolved.status();
                const HostResolvedValue v = resolved.value();
                const uint32_t rows = probe_rows(v, ctx);
                if (v.ptr == nullptr || rows != ov.rows || v.feature_count != ov.hidden ||
                    v.row_stride != ov.hidden) {
                    if (std::getenv("SHELF_LAYER_INPUT_DEBUG") != nullptr) {
                        std::fprintf(stderr,
                                     "OVERRIDE skip id=%u rows=%u stride=%u feat=%u\n",
                                     ov.value_id.id, rows, v.row_stride, v.feature_count);
                    }
                    continue;
                }
                if (std::getenv("SHELF_LAYER_INPUT_DEBUG") != nullptr) {
                    const auto* spec = program.find_value(ov.value_id);
                    std::fprintf(stderr,
                                 "OVERRIDE id=%u ptr=%p off=%llu rows=%u stride=%u "
                                 "feat=%u i=%zu begin=%zu\n",
                                 ov.value_id.id, v.ptr,
                                 spec != nullptr
                                     ? static_cast<unsigned long long>(spec->offset)
                                     : 0ull,
                                 rows, v.row_stride, v.feature_count, i, begin);
                }
                const std::size_t bytes =
                    static_cast<std::size_t>(ov.rows) * ov.hidden * sizeof(std::uint16_t);
                herr = hipMemcpyAsync(v.ptr, ov.host_bf16, bytes, hipMemcpyHostToDevice, stream);
                if (herr != hipSuccess) {
                    return Status::hip_error("layer input override copy",
                                             hipGetErrorString(herr), __FILE__, __LINE__);
                }
            }
        }
        kv_calib_dump_maybe(program, i, ctx, stream);
        linear_input_dump_maybe(program, i, ctx, stream);
        OpDumpTimer op_timer(binding.kernel_id);
        const bool sem_on = semantic_timing_enabled();
        const uint32_t sem_seq = sem_on ? semantic_timing_start(stream) : 0xFFFFFFFFu;
        const uint32_t binding_as_kid = static_cast<uint32_t>(binding.kernel_id);
        record_logical_dispatch(binding.kernel_id);
        if (ctx.prefix_capture_count != 0u &&
            is_prefix_capture_stateful_op(binding.kernel_id)) {
            struct CaptureContextGuard {
                HostExecutionContext& c;
                const ::shelf::runtime::DeviceRequestDescriptor* dev_req;
                const ::shelf::runtime::DeviceRequestDescriptor* stg_req;
                ::shelf::runtime::DeviceBatchContext* bctx;
                uint32_t num_req;
                uint32_t stg_count;
                uint32_t stg_verify;
                ~CaptureContextGuard() {
                    c.device_requests = dev_req;
                    c.staged_requests = stg_req;
                    c.batch_context = bctx;
                    c.num_requests = num_req;
                    c.staged_request_count = stg_count;
                    c.staged_verify_request_count = stg_verify;
                }
            } guard{ctx, ctx.device_requests, ctx.staged_requests, ctx.batch_context,
                    ctx.num_requests, ctx.staged_request_count,
                    ctx.staged_verify_request_count};
            ctx.device_requests = ctx.prefix_capture_phase1_device_requests;
            ctx.staged_requests = ctx.prefix_capture_phase1_staged_requests;
            ctx.batch_context = ctx.prefix_capture_phase1_batch_context;
            auto phase1 = launch_single_dispatch(program, i, binding, mode, sync_each_op,
                                                 ctx, stream, i + 1u);
            if (!phase1.ok()) return phase1.status();
            if (!phase1.value().handled || phase1.value().advance != 1u) {
                return Status::invalid_state(
                    "prefix capture stateful op phase1 unexpected advance",
                    __FILE__, __LINE__);
            }
            Status cap_st = capture_stateful_op_layer(program, binding, ctx, stream);
            if (!cap_st.ok()) return cap_st;
            ctx.device_requests = ctx.prefix_capture_phase2_device_requests;
            ctx.staged_requests = ctx.prefix_capture_phase2_staged_requests;
            ctx.batch_context = ctx.prefix_capture_phase2_batch_context;
            ctx.num_requests = ctx.prefix_capture_count;
            ctx.staged_request_count = ctx.prefix_capture_count;
            ctx.staged_verify_request_count = ctx.prefix_capture_phase2_verify_count;
            auto phase2 = launch_single_dispatch(program, i, binding, mode, sync_each_op,
                                                 ctx, stream, i + 1u);
            if (!phase2.ok()) return phase2.status();
            if (!phase2.value().handled || phase2.value().advance != 1u) {
                return Status::invalid_state(
                    "prefix capture stateful op phase2 unexpected advance",
                    __FILE__, __LINE__);
            }
            if (sem_on)
                semantic_timing_finish(stream, sem_seq, binding_as_kid,
                                       static_cast<uint32_t>(phase2.value().sem_path), 1u);
            Status tst = record_value_trace(program, i, 1u, ctx, stream);
            if (!tst.ok()) return tst;
            ++i;
            continue;
        }
        auto step_res =
            launch_single_dispatch(program, i, binding, mode, sync_each_op, ctx, stream, end);
        if (!step_res.ok()) return step_res.status();
        const DispatchStepResult step = step_res.value();
        if (!step.handled) {
            i += step.advance;
            continue;
        }
        if (sem_on)
            semantic_timing_finish(stream, sem_seq, binding_as_kid,
                                   static_cast<uint32_t>(step.sem_path), step.sem_count);
        {
            Status tst = record_value_trace(program, i, step.sem_count, ctx, stream);
            if (!tst.ok()) return tst;
        }
        i += step.advance;
    }
#ifdef SHELF_HIP_GRAPH
    if (ctx.staging_pool != nullptr) {
        const int bidx = bucket_to_index(program.row_bucket);
        if (bidx >= 0 &&
            static_cast<std::size_t>(bidx) < ctx.staging_pool->bucket_ran.size())
            ctx.staging_pool->bucket_ran[static_cast<std::size_t>(bidx)] = 1;
    }
#endif
    return Status::make_ok();
}

static bool tp_segment_pool_warm(const HostExecutionContext& ctx,
                                 const ::shelf::runtime::Program& program) {
    if (ctx.staging_pool == nullptr) return false;
    const int bidx = bucket_to_index(program.row_bucket);
    if (bidx < 0) return false;
    const std::size_t index = static_cast<std::size_t>(bidx);
    return index < ctx.staging_pool->bucket_ran.size() &&
           ctx.staging_pool->bucket_ran[index] != 0;
}

bool tp_graph_dispatch_signature(const ::shelf::runtime::Program& program,
                                 HostExecutionContext& ctx, uint32_t& out) {
    uint32_t hash = 2166136261u;
    for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
        const ::shelf::runtime::KernelId kind = program.dispatches[i].kernel_id;
        if (kind == ::shelf::runtime::KernelId::PAGED_ATTENTION) {
            auto signature = paged_attention_plan_signature(program, i, ctx, false);
            if (!signature.ok()) return false;
            hash = (hash ^ signature.value()) * 16777619u;
        } else if (kind == ::shelf::runtime::KernelId::QSA_SELECT) {
            const auto& binding = program.dispatches[i];
            const bool within_budget =
                binding.compute_spec != 0u && ctx.spec.max_visible_tokens != 0u &&
                (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
                        ::shelf::kernel::kQsaSparseBlockTokens <=
                    binding.compute_spec;
            const uint32_t window_count = qsa_active_window_count(
                binding.flags, static_cast<uint32_t>(binding.scalar_b),
                ctx.spec.max_visible_tokens);
            hash = (hash ^ (within_budget ? 0x9E37u : 0x85EBu)) * 16777619u;
            hash = (hash ^ window_count) * 16777619u;
        }
    }
    out = hash;
    return true;
}

TpSegmentGraphKey tp_segment_graph_key(const ::shelf::runtime::Program& program,
                                       HostExecutionContext& ctx) {
    TpSegmentGraphKey key{};
    key.role = static_cast<uint32_t>(ctx.role);
    key.qsa_stage_key = qsa_two_stage_graph_key(ctx);
    key.rotg4_view = ctx.model_state.kv_rotg4;
    key.qsa_view = ctx.model_state.qsa;
    key.actual_rows = ctx.actual_rows;
    key.num_requests = ctx.num_requests;
    key.num_verify_requests = ctx.num_verify_requests;
    key.bucket_m = ctx.bucket_m;
    if (!tp_graph_dispatch_signature(program, ctx, key.dispatch_signature))
        key.dispatch_signature = 0xFFFFFFFFu;
    uint64_t shape_sig = 14695981039346656037ull;
    if (ctx.staged_requests != nullptr) {
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            const auto& req = ctx.staged_requests[i];
            const uint64_t packed =
                (static_cast<uint64_t>(req.row_count) << 32u) |
                (static_cast<uint64_t>(static_cast<uint8_t>(req.execution_class)) << 16u) |
                static_cast<uint64_t>(req.output_count);
            shape_sig = (shape_sig ^ req.row_begin) * 1099511628211ull;
            shape_sig = (shape_sig ^ packed) * 1099511628211ull;
            if (req.row_count >= kPagedAttentionPrefillMinRows &&
                ctx.model_state.kv_dtype == static_cast<uint32_t>(::shelf::kernel::KVCacheDType::ROTG4) &&
                (req.execution_class == ::shelf::runtime::ExecutionClass::PREFILL ||
                 req.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY)) {
                const uint32_t visible =
                    req.execution_class == ::shelf::runtime::ExecutionClass::PREFILL &&
                    req.sequence_length != 0u && ctx.staged_request_count > 1u
                        ? req.sequence_length : ctx.spec.max_visible_tokens;
                shape_sig = (shape_sig ^ visible) * 1099511628211ull;
            }
        }
    }
    key.row_sequence_slots = ctx.row_sequence_slots;
    key.decode_attn_partials = ctx.decode_attn_partials;
    key.decode_attn_partial_bytes = ctx.decode_attn_partial_bytes;
    key.rope_table_stride = ctx.rope_table_stride;
    key.qsa_dense_row_stride = ctx.qsa_dense_row_stride;
    key.exl3_accum = ctx.exl3_accum;
    key.exl3_dense = ctx.exl3_dense;
    key.exl3_xrot = ctx.exl3_xrot;
    key.exl3_accum_bytes = ctx.exl3_accum_bytes;
    key.exl3_dense_bytes = ctx.exl3_dense_bytes;
    key.exl3_xrot_bytes = ctx.exl3_xrot_bytes;
    key.request_shape_sig = shape_sig;
    key.tree_committed_end = ctx.spec.tree_committed_end;
    key.row_positions = ctx.row_positions;
    key.rope_positions = ctx.rope_positions;
    key.device_requests = ctx.device_requests;
    key.outputs = ctx.actual_outputs;
    key.sampled_outputs = ctx.actual_sampled_outputs;
    key.stochastic_outputs = ctx.actual_stochastic_outputs;
    key.stochastic_top_k = ctx.stochastic_top_k;
    for (const auto& dispatch : program.dispatches) {
        if (dispatch.kernel_id == ::shelf::runtime::KernelId::SAMPLING) {
            auto choice = sampling_choice(ctx, dispatch.rotary_dim);
            key.sampling_implementation = static_cast<uint32_t>(choice.implementation);
            key.sampling_partitions = choice.partitions;
            break;
        }
    }
    key.has_presence_penalty = ctx.has_presence_penalty;
    for (uint32_t i = 0; i < ctx.staged_request_count; ++i) {
        key.has_token_bitmask |= ctx.staged_requests[i].sampling.token_bitmask != nullptr;
    }
    key.presence_rows_ptr = ctx.presence_rows;
    key.graph_flags =
        (ctx.sampled_ids_only ? 1u : 0u) |
        (greedy_argmax_allowed(ctx) ? 2u : 0u) |
        (ctx.block_mask_all_ones ? 4u : 0u);
    key.sampling_params = ctx.output_sampling_params;
    key.staged_requests = ctx.staged_requests;
    key.output_rows = ctx.device_output_rows;
    key.tree_anc_offsets = ctx.spec.tree_anc_offsets;
    key.tree_anc_positions = ctx.spec.tree_anc_positions;
    key.tree_committed_end_rows = ctx.spec.tree_committed_end_rows;
    key.tree_row_parent = ctx.spec.tree_row_parent;
    key.gdn_history = ctx.spec.gdn_spec_history;
    key.gdn_compact = ctx.spec.gdn_compact;
    key.qsa_history = ctx.spec.qsa_spec_history;
    key.qsa_replay = ctx.spec.qsa_replay;
    key.ple_history = ctx.spec.ple_conv_history;
    key.workspace = ctx.workspace;
    if (ctx.external_inputs)
        std::copy_n(ctx.external_inputs, std::min(ctx.external_input_count, kHostExternalValueCapacity),
                    key.inputs.begin());
    if (ctx.external_outputs)
        std::copy_n(ctx.external_outputs, std::min(ctx.external_output_count, kHostExternalValueCapacity),
                    key.output_ptrs.begin());
    return key;
}

static uint32_t tp_graph_capture_budget() {
    const char* env = std::getenv("SHELF_TP_GRAPH_CAPTURE_BUDGET");
    if (env == nullptr || env[0] == '\0') return 1024u;
    const long value = std::strtol(env, nullptr, 10);
    return value <= 0 ? 0u : static_cast<uint32_t>(value);
}

static void tp_graph_note_run(TpSegmentGraphCache& cache,
                              const ::shelf::runtime::Program& program,
                              HostExecutionContext& ctx,
                              const ::shelf::runtime::TpExecutionSchedule& schedule,
                              uint64_t tp_gen,
                              int tp_rank) {
    constexpr uint32_t kCaptureThreshold = 2u;
    TpSegmentGraphKey key = tp_segment_graph_key(program, ctx);
    key.tp_rank = tp_rank;
    key.tp_buffer_generation = tp_gen;
    if (cache.stable_runs != 0u && cache.run_key == key) {
        ++cache.stable_runs;
    } else {
        cache.run_key = key;
        cache.stable_runs = 1u;
        cache.capture_progress = 0u;
    }
    cache.capture_allowed = cache.stable_runs >= kCaptureThreshold;
    if (!cache.capture_allowed) return;
    if (cache.capture_rank.size() != schedule.segments.size()) {
        cache.capture_rank.resize(schedule.segments.size());
        std::vector<uint32_t> order(schedule.segments.size());
        for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t sa =
                schedule.segments[a].dispatch_end - schedule.segments[a].dispatch_begin;
            const uint32_t sb =
                schedule.segments[b].dispatch_end - schedule.segments[b].dispatch_begin;
            return sa != sb ? sa > sb : a < b;
        });
        for (uint32_t rank = 0; rank < order.size(); ++rank)
            cache.capture_rank[order[rank]] = rank;
    }
    const uint32_t budget = tp_graph_capture_budget();
    const uint32_t total = static_cast<uint32_t>(cache.capture_rank.size());
    cache.capture_progress = std::min(cache.capture_progress + budget, total);
}

static bool tp_graph_capture_due(const TpSegmentGraphCache& cache, std::size_t segment_index) {
    return segment_index < cache.capture_rank.size() &&
           cache.capture_rank[segment_index] < cache.capture_progress;
}

static bool tp_segment_graph_may_run(const ::shelf::runtime::Program& program,
                                     const HostExecutionContext& ctx,
                                     std::size_t segment_index) {
    const TpSegmentGraphCache* cache = ctx.tp_segment_graphs;
    if (cache == nullptr || segment_index >= cache->slots.size() ||
        ctx.tp_graph_policy == TpGraphPolicy::Disabled) {
        return false;
    }
    const TpSegmentGraphSlot& slot = cache->slots[segment_index];
    if (slot.valid) return slot.key == cache->run_key;
    return !slot.failed && tp_segment_pool_warm(ctx, program) &&
           cache->capture_allowed && tp_graph_capture_due(*cache, segment_index) &&
           ctx.tp_graph_policy == TpGraphPolicy::CaptureAndReplay;
}

static Status execute_tp_segment(const ::shelf::runtime::Program& program,
                                 HostExecutionContext& ctx, hipStream_t stream,
                                 uint32_t begin, uint32_t end, std::size_t segment_index) {
    if (ctx.tp_peer_armed)
        return execute_program_range(program, ctx, stream, begin, end);
    if (ctx.argmax_skip_dispatch != UINT32_MAX && ctx.argmax_skip_dispatch >= begin &&
        ctx.argmax_skip_dispatch < end)
        return execute_program_range(program, ctx, stream, begin, end);
    TpSegmentGraphCache* cache = ctx.tp_segment_graphs;
    if (cache == nullptr || segment_index >= cache->slots.size() ||
        ctx.tp_graph_policy == TpGraphPolicy::Disabled)
        return execute_program_range(program, ctx, stream, begin, end);
    TpSegmentGraphSlot& slot = cache->slots[segment_index];
    static const bool graph_debug = std::getenv("SHELF_TP_GRAPH_DEBUG") != nullptr;
    const TpSegmentGraphKey& key = cache->run_key;
    if (slot.valid && !(slot.key == key))
        return execute_program_range(program, ctx, stream, begin, end);
    if (slot.valid) {
        if (hipGraphLaunch(slot.exec, stream) == hipSuccess) {
            if (graph_debug) {
                static thread_local uint32_t replay_log = 0u;
                if (replay_log < 6u) {
                    ++replay_log;
                    std::fprintf(stderr, "[tp-graph] replay seg=%zu\n", segment_index);
                }
            }
            return Status::make_ok();
        }
        if (graph_debug)
            std::fprintf(stderr, "[tp-graph] replay failed seg=%zu err=%s\n", segment_index,
                         hipGetErrorString(hipGetLastError()));
        shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(slot.exec));
        slot = TpSegmentGraphSlot{};
        slot.failed = true;
        return execute_program_range(program, ctx, stream, begin, end);
    }
    const bool warm = tp_segment_pool_warm(ctx, program);
    if (slot.failed || !warm || !cache->capture_allowed ||
        !tp_graph_capture_due(*cache, segment_index) ||
        ctx.tp_graph_policy != TpGraphPolicy::CaptureAndReplay)
        return execute_program_range(program, ctx, stream, begin, end);
    hipGraph_t graph = nullptr;
    const hipError_t begin_error =
        hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (begin_error != hipSuccess) {
        if (graph_debug)
            std::fprintf(stderr, "[tp-graph] begin failed seg=%zu err=%s\n", segment_index,
                         hipGetErrorString(begin_error));
        slot.failed = true;
        return execute_program_range(program, ctx, stream, begin, end);
    }
    const bool previous_capture = ctx.capturing_graph;
    ctx.capturing_graph = true;
    Status captured = execute_program_range(program, ctx, stream, begin, end);
    ctx.capturing_graph = previous_capture;
    const hipError_t end_error = hipStreamEndCapture(stream, &graph);
    if (!captured.ok() || end_error != hipSuccess || graph == nullptr) {
        if (graph_debug)
            std::fprintf(stderr, "[tp-graph] capture failed seg=%zu cap=%s end=%s graph=%p\n",
                         segment_index, captured.ok() ? "ok" : captured.message().c_str(),
                         hipGetErrorString(end_error), static_cast<void*>(graph));
        if (graph != nullptr) shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
        slot.failed = true;
        return captured.ok() ? execute_program_range(program, ctx, stream, begin, end)
                             : captured;
    }
    size_t captured_nodes = 0u;
    (void)hipGraphGetNodes(graph, nullptr, &captured_nodes);
    if (captured_nodes == 0u) {
        shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
        slot.failed = true;
        if (graph_debug)
            std::fprintf(stderr, "[tp-graph] empty seg=%zu\n", segment_index);
        return execute_program_range(program, ctx, stream, begin, end);
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t instantiate = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
    if (instantiate != hipSuccess || exec == nullptr) {
        if (graph_debug)
            std::fprintf(stderr, "[tp-graph] instantiate failed seg=%zu err=%s\n",
                         segment_index, hipGetErrorString(instantiate));
        slot.failed = true;
        return execute_program_range(program, ctx, stream, begin, end);
    }
    slot.exec = exec;
    slot.key = key;
    slot.valid = true;
    if (graph_debug)
        std::fprintf(stderr, "[tp-graph] capture seg=%zu nodes=%zu\n", segment_index,
                     captured_nodes);
    if (hipGraphLaunch(exec, stream) == hipSuccess) return Status::make_ok();
    shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(exec));
    slot = TpSegmentGraphSlot{};
    slot.failed = true;
    return execute_program_range(program, ctx, stream, begin, end);
}

static Result<bool> bind_tp_rmsnorm(const ::shelf::runtime::Program& program,
                                    HostExecutionContext& ctx,
                                    const ::shelf::runtime::TpProgramSegment& segment,
                                    ::shelf::runtime::TpSumTarget& target) {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_TP_FUSE_RMSNORM");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    if (!enabled || target.dtype != ::shelf::runtime::ValueDType::BF16 ||
        !target.hidden || !target.hc || segment.fusion_norm_dispatch >= program.dispatches.size())
        return false;
    PhysicalRmsNormLaunch norm{};
    auto result = resolve_rmsnorm_physical(program, program.dispatches[segment.fusion_norm_dispatch],
                                           ctx, norm);
    if (!result.ok()) return result.status();
    const auto width = static_cast<uint64_t>(target.hc) * target.hidden;
    if (result.value() != PhysicalResolveStatus::Applicable ||
        norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
        norm.rows != target.rows || norm.features != width || norm.group_size != target.hidden ||
        norm.input != reinterpret_cast<uintptr_t>(target.fusion_output) ||
        norm.input_row_stride != target.output_row_stride || norm.output_row_stride < width ||
        !norm.weight || !norm.output) return false;
    auto fused = target;
    fused.norm_output = reinterpret_cast<void*>(norm.output);
    fused.norm_output_row_stride = norm.output_row_stride;
    fused.norm_weight = reinterpret_cast<const void*>(norm.weight);
    fused.norm_eps = norm.eps;
    if (!::shelf::runtime::tp_norm_outputs_disjoint(fused)) return false;
    target = fused;
    return true;
}

static Result<bool> try_bind_tp_moe_combine(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    const ::shelf::runtime::TpProgramSegment& segment,
    ::shelf::runtime::TpBarrierHook* active_barrier,
    uint32_t producer_begin,
    uint32_t& run_end,
    ::shelf::runtime::TpSumTarget& target) {
    static const bool dump_or_sync =
        std::getenv("SHELF_OP_DUMP") != nullptr ||
        std::getenv("SHELF_OP_SYNC") != nullptr ||
        std::getenv("SHELF_LINEAR_INPUT_DUMP") != nullptr;
    const bool oneshot_ok = active_barrier != nullptr && active_barrier->supports_fused_moe_oneshot();
    const char* fuse_dc_env = std::getenv("SHELF_MOE_DOWN_COMBINE_FUSE");
    const bool fuse_dc_on =
        fuse_dc_env == nullptr || fuse_dc_env[0] == '\0' || fuse_dc_env[0] != '0';
    const bool twoshot_ok = !ctx.capturing_graph && fuse_dc_on && active_barrier != nullptr &&
                            active_barrier->supports_fused_moe_twoshot();
    if (dump_or_sync || (!oneshot_ok && !twoshot_ok) ||
        segment.producer_moe_combine_dispatch == UINT32_MAX ||
        segment.combine_local_cols != 0u ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.cpu_moe != nullptr ||
        ctx.cpu_projection != 0u) {
        return false;
    }
    const uint32_t comb_idx = segment.producer_moe_combine_dispatch;
    if (comb_idx >= program.dispatches.size() || comb_idx + 1u != run_end) return false;
    const uint32_t skip_begin =
        segment.producer_moe_sigmoid_dispatch != UINT32_MAX
            ? segment.producer_moe_sigmoid_dispatch
            : comb_idx;
    if (skip_begin < producer_begin || skip_begin >= run_end) return false;
    const bool use_oneshot = oneshot_ok && target.rows >= 1u && target.rows <= 64u &&
                             target.feature_count > 0u && target.feature_count <= 4096u;
    const bool use_twoshot = !use_oneshot && twoshot_ok && target.rows > 64u &&
                             target.rows <= UINT32_MAX &&
                             target.feature_count > 0u && (target.feature_count & 31u) == 0u;
    if (target.dtype != ::shelf::runtime::ValueDType::BF16 ||
        (!use_oneshot && !use_twoshot) || (target.feature_count & 7u) != 0u) {
        return false;
    }

    const auto& comb = program.dispatches[comb_idx];
    if (comb.kernel_id != ::shelf::runtime::KernelId::MOE_COMBINE ||
        comb.input_count != 3u || comb.output_count != 1u ||
        comb.output_slots[0] != segment.combine_value.id) {
        return false;
    }
    const bool include_experts = (comb.flags & 1u) != 0u;
    const bool include_shared = (comb.flags & 2u) != 0u;
    if (!include_experts && !include_shared) return false;

    const Result<MoePlanView> plan_res = resolve_moe_plan(program, comb, ctx);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens != target.rows || plan.top_k == 0u || plan.top_k > 16u) return false;

    ::shelf::runtime::TpSumTarget fused = target;
    fused.moe_combine = {};
    fused.moe_combine.active = true;
    fused.moe_combine.include_experts = include_experts;
    fused.moe_combine.top_k = plan.top_k;
    fused.moe_combine.sel_weight = plan.arrays.sel_weight;
    fused.moe_combine.slot_row_of = plan.arrays.slot_row_of;

    if (include_experts) {
        auto expert_res =
            resolve_host_value(program, ::shelf::runtime::ValueId{comb.input_slots[0]}, ctx);
        if (!expert_res.ok()) return expert_res.status();
        const HostResolvedValue& expert = expert_res.value();
        if (expert.dtype != ::shelf::runtime::ValueDType::BF16 ||
            expert.row_domain != ::shelf::runtime::ValueRowDomain::GROUPED_ROWS ||
            expert.feature_count != target.feature_count || expert.ptr == nullptr ||
            expert.row_stride < target.feature_count) {
            return false;
        }
        const auto* binding = program.find_value(::shelf::runtime::ValueId{comb.input_slots[0]});
        if (!binding || plan.row_capacity > binding->bytes / sizeof(uint16_t) / expert.row_stride)
            return false;
        fused.moe_combine.expert_rows = plan.row_capacity;
        fused.moe_combine.expert_output = expert.ptr;
        fused.moe_combine.expert_row_stride = expert.row_stride;
    }

    if (include_shared) {
        auto shared_res =
            resolve_host_value(program, ::shelf::runtime::ValueId{comb.input_slots[1]}, ctx);
        if (!shared_res.ok()) return shared_res.status();
        const HostResolvedValue& shared = shared_res.value();
        if (shared.dtype != ::shelf::runtime::ValueDType::BF16 ||
            shared.row_domain != ::shelf::runtime::ValueRowDomain::TOKEN_ROWS ||
            shared.feature_count != target.feature_count || shared.ptr == nullptr ||
            shared.row_stride < target.feature_count) {
            return false;
        }
        fused.moe_combine.shared_output = shared.ptr;
        fused.moe_combine.shared_row_stride = shared.row_stride;

        const bool fuse_sig = segment.producer_moe_sigmoid_dispatch != UINT32_MAX;
        const uint32_t gate_slot =
            fuse_sig ? program.dispatches[segment.producer_moe_sigmoid_dispatch].input_slots[0]
                     : comb.input_slots[2];
        auto gate_res = resolve_host_value(program, ::shelf::runtime::ValueId{gate_slot}, ctx);
        if (!gate_res.ok()) return gate_res.status();
        const HostResolvedValue& gate = gate_res.value();
        if ((gate.dtype != ::shelf::runtime::ValueDType::F32 &&
             gate.dtype != ::shelf::runtime::ValueDType::BF16) ||
            gate.row_domain != ::shelf::runtime::ValueRowDomain::TOKEN_ROWS ||
            gate.feature_count != 1u || gate.row_stride == 0u || gate.ptr == nullptr) {
            return false;
        }
        fused.moe_combine.shared_gate_weight = gate.ptr;
        fused.moe_combine.shared_gate_row_stride = gate.row_stride;
        fused.moe_combine.gate_sigmoid = fuse_sig;
        fused.moe_combine.gate_bf16 = gate.dtype == ::shelf::runtime::ValueDType::BF16;
    }

    const uint32_t barrier_ranks = active_barrier->rank_count();
    if (barrier_ranks != 2u && barrier_ranks != 4u) return false;
    if (use_oneshot) {
        if (!::shelf::runtime::tp4_oneshot_target_eligible(fused)) return false;
    } else if (barrier_ranks == 2u) {
        if (!::shelf::runtime::tp2_pair_moe_target_eligible(
                fused, active_barrier->graph_inbox_capacity())) return false;
    } else if (!::shelf::runtime::tp4_twoshot_target_eligible(
                   fused, active_barrier->graph_inbox_capacity())) {
        return false;
    }
    target = fused;
    run_end = skip_begin;
    return true;
}

#ifdef SHELF_HIP_GRAPH
static bool tp_continuous_graph_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_TP_CONTINUOUS_GRAPH");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    return enabled;
}

static Status try_execute_tp_continuous_graph(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::runtime::TpExecutionSchedule& schedule,
    ::shelf::runtime::TpBarrierHook* barrier,
    int rank,
    bool& executed) {
    executed = false;
    if (!tp_continuous_graph_enabled()) return Status::make_ok();
    if (barrier == nullptr) {
        return Status::make_ok();
    }
    TpSegmentGraphCache* cache = ctx.tp_segment_graphs;
    bool eligible = barrier->supports_graph_capture() && cache != nullptr &&
                    cache->run_key.dispatch_signature != UINT32_MAX &&
                    ctx.tp_graph_policy != TpGraphPolicy::Disabled &&
                    ctx.value_trace == nullptr &&
                    ctx.layer_override_count == 0u &&
                    ctx.prefix_capture_count == 0u;
    uint32_t needed_tp_barriers = 0u;
    if (eligible) {
        uint32_t next_begin = 0u;
        for (const auto& segment : schedule.segments) {
            if (segment.dispatch_begin != next_begin ||
                segment.dispatch_end < segment.dispatch_begin ||
                segment.dispatch_end > program.dispatches.size()) {
                return Status::invalid_argument("tp segment range is not contiguous",
                                                __FILE__, __LINE__);
            }
            next_begin = segment.dispatch_end;
            if (segment.barrier_after == ::shelf::runtime::TpBarrierKind::None) continue;
            auto* active_barrier = barrier;
            if (active_barrier == nullptr || !active_barrier->supports_graph_capture()) {
                eligible = false;
                break;
            }
            auto resolved = resolve_host_value(program, segment.combine_value, ctx);
            if (!resolved.ok()) return resolved.status();
            const HostResolvedValue& value = resolved.value();
            if (value.ptr == nullptr || value.feature_count == 0u || value.row_stride == 0u) {
                eligible = false;
                break;
            }
            const bool use_argmax = segment.argmax_dispatch != UINT32_MAX &&
                value.dtype == ::shelf::runtime::ValueDType::F32 &&
                segment.combine_local_cols != 0u &&
                segment.combine_local_cols < value.feature_count &&
                greedy_argmax_allowed(ctx) && active_barrier->supports_argmax_reduce();
            if (!use_argmax) {
                const uint64_t rows = probe_rows(value, ctx);
                const uint64_t bytes = rows * static_cast<uint64_t>(value.row_stride) *
                                       ::shelf::runtime::value_dtype_bytes(value.dtype);
                if (bytes == 0u || bytes > active_barrier->graph_inbox_capacity()) {
                    eligible = false;
                    break;
                }
            }
            ++needed_tp_barriers;
        }
        if (needed_tp_barriers != 0u && needed_tp_barriers + 2u > barrier->graph_max_barriers()) {
            eligible = false;
        }
    }

    TpWholeProgramGraphSlot* hit_slot = nullptr;
    if (eligible) {
        const TpSegmentGraphKey& key = cache->run_key;
        for (auto& slot : cache->whole_slots) {
            if (slot.valid && slot.key == key) {
                hit_slot = &slot;
                break;
            }
        }
    }
    static const bool graph_debug = std::getenv("SHELF_TP_GRAPH_DEBUG") != nullptr;
    auto replay_agreed = barrier->agree_on_continuous_graph(eligible && hit_slot != nullptr);
    if (!replay_agreed.ok()) return replay_agreed.status();
    if (replay_agreed.value()) {
        const hipError_t launch_err = hipGraphLaunch(hit_slot->exec, stream);
        if (launch_err != hipSuccess) {
            return Status::hip_error("tp continuous graph launch",
                                     hipGetErrorString(launch_err), __FILE__, __LINE__);
        }
        if (graph_debug) {
            static thread_local uint32_t replay_logs = 0u;
            if (replay_logs < 4u) {
                ++replay_logs;
                std::fprintf(stderr, "[tp-graph] continuous replay tp=%u argmax=%d\n",
                             hit_slot->tp_barriers,
                             hit_slot->has_argmax ? 1 : 0);
            }
        }
        executed = true;
        return Status::make_ok();
    }

    const bool want_capture = eligible && !cache->whole_failed &&
                              tp_segment_pool_warm(ctx, program) &&
                              cache->capture_allowed &&
                              ctx.tp_graph_policy == TpGraphPolicy::CaptureAndReplay;
    auto capture_agreed = barrier->agree_on_continuous_graph(want_capture);
    if (!capture_agreed.ok()) return capture_agreed.status();
    if (!capture_agreed.value()) return Status::make_ok();

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    Status capture_status = Status::make_ok();
    bool local_ok = false;
    uint32_t tp_step = 0u;
    uint32_t tp_inbox_steps = 0u;
    bool has_argmax = false;

    const hipError_t begin_err =
        hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (begin_err == hipSuccess) {
        const bool prev_capture = ctx.capturing_graph;
        ctx.capturing_graph = true;
        ctx.argmax_skip_dispatch = UINT32_MAX;
        ctx.tp_peer_armed = false;
        ctx.tp_peer_out = nullptr;
        ctx.tp_peer_written = false;
        ctx.tp_peer_value = 0u;

        auto graph_boundary = [&]() -> Status {
            if (needed_tp_barriers != 0u) {
                Status st = barrier->record_graph_barrier(rank, tp_step++, stream);
                if (!st.ok()) return st;
            }
            return Status::make_ok();
        };
        capture_status = graph_boundary();
        for (std::size_t segment_index = 0u; capture_status.ok() && segment_index < schedule.segments.size();
             ++segment_index) {
            const ::shelf::runtime::TpProgramSegment& segment = schedule.segments[segment_index];
            const uint32_t seg_begin = segment.dispatch_begin;
            const bool combines = segment.barrier_after != ::shelf::runtime::TpBarrierKind::None;
            auto* active_barrier = barrier;
            const int active_rank = rank;
            HostResolvedValue value{};
            uint32_t producer_begin = seg_begin;
            bool use_argmax = false;
            ctx.tp_peer_armed = false;
            ctx.tp_peer_out = nullptr;
            ctx.tp_peer_written = false;
            ctx.tp_peer_value = 0u;
            if (combines) {
                auto resolved = resolve_host_value(program, segment.combine_value, ctx);
                if (!resolved.ok()) {
                    capture_status = resolved.status();
                    break;
                }
                value = resolved.value();
                use_argmax = segment.argmax_dispatch != UINT32_MAX &&
                    value.dtype == ::shelf::runtime::ValueDType::F32 &&
                    segment.combine_local_cols != 0u &&
                    segment.combine_local_cols < value.feature_count &&
                    greedy_argmax_allowed(ctx) && active_barrier->supports_argmax_reduce();
                const uint64_t arm_rows = probe_rows(value, ctx);
                const uint64_t arm_bytes = arm_rows * static_cast<uint64_t>(value.row_stride) *
                                           ::shelf::runtime::value_dtype_bytes(value.dtype);
                if (arm_bytes != 0u && !use_argmax && segment.combine_local_cols == 0u) {
                    const uint32_t peek_parity =
                        tp_inbox_steps & 1u;
                    void* peer = nullptr;
                    Status peer_status = active_barrier->peer_write_target_graph(
                        active_rank, static_cast<std::size_t>(arm_bytes), peek_parity, peer);
                    if (!peer_status.ok()) {
                        capture_status = peer_status;
                        break;
                    }
                    if (peer != nullptr) {
                        ctx.tp_peer_value = segment.combine_value.id;
                        ctx.tp_peer_out = peer;
                        ctx.tp_peer_armed = true;
                    }
                }
                if (segment.combine_local_cols != 0u &&
                    segment.combine_local_cols < value.feature_count) {
                    uint32_t producer = segment.dispatch_end;
                    for (uint32_t i = segment.dispatch_end; i > seg_begin; --i) {
                        const auto& binding = program.dispatches[i - 1u];
                        bool writes_combine = false;
                        for (uint32_t o = 0u; o < binding.output_count; ++o) {
                            if (binding.output_slots[o] == segment.combine_value.id) {
                                writes_combine = true;
                                break;
                            }
                        }
                        if (writes_combine) {
                            producer = i - 1u;
                            break;
                        }
                    }
                    if (producer == segment.dispatch_end) {
                        capture_status = Status::invalid_state(
                            "tp combine producer dispatch not found", __FILE__, __LINE__);
                        break;
                    }
                    producer_begin = producer;
                    if (producer_begin != seg_begin) {
                        capture_status = execute_program_range(
                            program, ctx, stream, seg_begin, producer_begin);
                        if (!capture_status.ok()) break;
                    }
                    const uint64_t rows = probe_rows(value, ctx);
                    const uint64_t bytes = rows * static_cast<uint64_t>(value.row_stride) *
                                           ::shelf::runtime::value_dtype_bytes(value.dtype);
                    if (bytes != 0u && !use_argmax) {
                        const hipError_t memset_err =
                            hipMemsetAsync(value.ptr, 0, static_cast<size_t>(bytes), stream);
                        if (memset_err != hipSuccess) {
                            capture_status = Status::hip_error(
                                "tp combine zero fill", hipGetErrorString(memset_err),
                                __FILE__, __LINE__);
                            break;
                        }
                    }
                }
            }
            const bool fuse = segment.fusion != ::shelf::runtime::TpCombineFusion::None &&
                              active_barrier->supports_combine_fusion();
            uint32_t run_end =
                segment.fusion != ::shelf::runtime::TpCombineFusion::None
                    ? segment.producer_end
                    : segment.dispatch_end;
            ::shelf::runtime::TpSumTarget target;
            uint32_t post_barrier_begin = segment.dispatch_end;
            if (combines) {
                target.ptr = value.ptr;
                target.rows = probe_rows(value, ctx);
                target.row_stride = value.row_stride;
                target.feature_count = value.feature_count;
                target.dtype = value.dtype;
                if (fuse) {
                    auto residual = resolve_host_value(program, segment.fusion_residual, ctx);
                    if (!residual.ok()) {
                        capture_status = residual.status();
                        break;
                    }
                    auto fused_output = resolve_host_value(program, segment.fusion_output, ctx);
                    if (!fused_output.ok()) {
                        capture_status = fused_output.status();
                        break;
                    }
                    target.fusion = segment.fusion;
                    target.residual = residual.value().ptr;
                    target.residual_row_stride = residual.value().row_stride;
                    target.fusion_output = fused_output.value().ptr;
                    target.output_row_stride = fused_output.value().row_stride;
                    target.hidden = value.feature_count;
                    if (segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApply ||
                        segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                        auto injection =
                            resolve_host_value(program, segment.fusion_injection, ctx);
                        if (!injection.ok()) {
                            capture_status = injection.status();
                            break;
                        }
                        target.injection = injection.value().ptr;
                        target.injection_row_stride = injection.value().row_stride;
                        if (target.hidden != 0u) {
                            target.hc = residual.value().feature_count / target.hidden;
                        }
                    }
                    if (segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                        auto bound = bind_tp_rmsnorm(program, ctx, segment, target);
                        if (!bound.ok()) {
                            capture_status = bound.status();
                            break;
                        }
                        if (!bound.value()) {
                            target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
                            post_barrier_begin = segment.fusion_norm_dispatch;
                        }
                    }
                } else if (segment.fusion != ::shelf::runtime::TpCombineFusion::None) {
                    post_barrier_begin = segment.producer_end;
                }
                if (!use_argmax) {
                    auto moe_bound = try_bind_tp_moe_combine(
                        program, ctx, segment, active_barrier, producer_begin, run_end, target);
                    if (!moe_bound.ok()) {
                        capture_status = moe_bound.status();
                        break;
                    }
                    if (moe_bound.value()) {
                        ctx.tp_peer_armed = false;
                        ctx.tp_peer_out = nullptr;
                        ctx.tp_peer_written = false;
                        ctx.tp_peer_value = 0u;
                    }
                }
            }
            capture_status = execute_program_range(program, ctx, stream, producer_begin, run_end);
            if (!capture_status.ok()) break;
            if (!combines) continue;

            const uint32_t barrier_idx = tp_step++;
            if (use_argmax) {
                has_argmax = true;
                auto sampled = resolve_host_value(program, segment.argmax_output, ctx);
                if (!sampled.ok()) {
                    capture_status = sampled.status();
                    break;
                }
                if (sampled.value().ptr == nullptr ||
                    sampled.value().dtype != ::shelf::runtime::ValueDType::I32) {
                    capture_status = Status::invalid_state(
                        "argmax output is not an I32 value", __FILE__, __LINE__);
                    break;
                }
                ::shelf::runtime::TpArgmaxInvocation invocation;
                invocation.out_ids = static_cast<int32_t*>(sampled.value().ptr);
                invocation.rows = static_cast<uint32_t>(target.rows);
                invocation.row_stride = value.row_stride;
                invocation.vocab = value.feature_count;
                invocation.local_cols = segment.combine_local_cols;
                invocation.local_offset =
                    static_cast<uint32_t>(active_rank) * segment.combine_local_cols;
                if (static_cast<uint64_t>(invocation.local_offset) + invocation.local_cols >
                    invocation.vocab) {
                    capture_status = Status::invalid_state(
                        "argmax shard exceeds vocabulary", __FILE__, __LINE__);
                    break;
                }
                invocation.local_logits =
                    static_cast<const float*>(value.ptr) + invocation.local_offset;
                invocation.stream = stream;
                capture_status = active_barrier->record_graph_argmax(
                    active_rank, barrier_idx, invocation);
                if (!capture_status.ok()) break;
                ctx.argmax_skip_dispatch = segment.argmax_dispatch;
            } else {
                const uint32_t parity =
                    tp_inbox_steps++ & 1u;
                capture_status = active_barrier->record_graph_sum(
                    active_rank, barrier_idx, parity, target, stream,
                    ctx.tp_peer_armed && ctx.tp_peer_written);
                ctx.tp_peer_armed = false;
                ctx.tp_peer_out = nullptr;
                ctx.tp_peer_written = false;
                ctx.tp_peer_value = 0u;
                if (!capture_status.ok()) break;
            }
            if (post_barrier_begin < segment.dispatch_end) {
                capture_status = execute_program_range(
                    program, ctx, stream, post_barrier_begin, segment.dispatch_end);
                if (!capture_status.ok()) break;
            }
        }

        if (capture_status.ok()) capture_status = graph_boundary();
        ctx.tp_peer_armed = false;
        ctx.tp_peer_out = nullptr;
        ctx.tp_peer_written = false;
        ctx.tp_peer_value = 0u;
        ctx.argmax_skip_dispatch = UINT32_MAX;
        ctx.capturing_graph = prev_capture;
        const hipError_t end_err = hipStreamEndCapture(stream, &graph);
        if (capture_status.ok() && end_err == hipSuccess && graph != nullptr) {
            size_t captured_nodes = 0u;
            (void)hipGraphGetNodes(graph, nullptr, &captured_nodes);
            if (captured_nodes > 0u) {
                const hipError_t inst_err =
                    hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                if (inst_err == hipSuccess && exec != nullptr) {
                    local_ok = true;
                    if (graph_debug) {
                        std::fprintf(stderr,
                                     "[tp-graph] continuous capture nodes=%zu tp=%u argmax=%d\n",
                                     captured_nodes, tp_step, has_argmax ? 1 : 0);
                    }
                } else if (graph_debug) {
                    std::fprintf(stderr, "[tp-graph] continuous instantiate failed err=%s\n",
                                 hipGetErrorString(inst_err));
                }
            }
        } else if (graph_debug) {
            std::fprintf(stderr, "[tp-graph] continuous capture failed cap=%s end=%s\n",
                         capture_status.ok() ? "ok" : capture_status.message().c_str(),
                         hipGetErrorString(end_err));
        }
        if (graph != nullptr) shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
    } else if (graph_debug) {
        std::fprintf(stderr, "[tp-graph] continuous begin failed err=%s\n",
                     hipGetErrorString(begin_err));
    }

    auto inst_agreed = barrier->agree_on_continuous_graph(local_ok);
    if (!inst_agreed.ok()) {
        if (exec != nullptr) shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(exec));
        return inst_agreed.status();
    }
    if (!inst_agreed.value()) {
        if (exec != nullptr) shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(exec));
        cache->whole_failed = true;
        shelf::gpu::discard_cleanup_result(hipGetLastError());
        return Status::make_ok();
    }

    TpWholeProgramGraphSlot& dst =
        cache->whole_slots[cache->whole_cursor % TpSegmentGraphCache::kWholeProgramSlots];
    if (dst.valid) {
        shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(dst.exec));
        dst = TpWholeProgramGraphSlot{};
    }
    dst.exec = exec;
    dst.key = cache->run_key;
    dst.tp_barriers = tp_step;
    dst.has_argmax = has_argmax;
    dst.valid = true;
    ++cache->whole_cursor;

    const hipError_t launch_err = hipGraphLaunch(dst.exec, stream);
    if (launch_err != hipSuccess) {
        return Status::hip_error("tp continuous graph launch", hipGetErrorString(launch_err),
                                 __FILE__, __LINE__);
    }
    executed = true;
    return Status::make_ok();
}
#endif

Status execute_program_tp_ranges(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::runtime::TpExecutionSchedule& schedule,
    ::shelf::runtime::TpBarrierHook* barrier,
    int rank,
    size_t begin_dispatch) {
    struct TpActiveGuard {
        bool& active;
        bool previous;
        ~TpActiveGuard() { active = previous; }
    } guard{ctx.tp_active, ctx.tp_active};
    ctx.tp_active = true;
    if (barrier == nullptr) {
        return Status::invalid_state("tp barrier hook not bound", __FILE__, __LINE__);
    }
    if (schedule.segments.empty()) {
        return Status::invalid_argument("tp execution schedule is empty", __FILE__, __LINE__);
    }
    if (schedule.segments.front().dispatch_begin != 0 ||
        schedule.segments.back().dispatch_end != program.dispatches.size()) {
        return Status::invalid_argument(
            "tp execution schedule does not cover the program", __FILE__, __LINE__);
    }
    const uint64_t tp_gen = barrier != nullptr ? barrier->graph_buffer_generation() : 0u;
    if (ctx.tp_segment_graphs != nullptr && begin_dispatch == 0u) {
        tp_graph_note_run(*ctx.tp_segment_graphs, program, ctx, schedule, tp_gen, rank);
        if (ctx.tp_segment_graphs->run_key.dispatch_signature == UINT32_MAX)
            ctx.tp_graph_policy = TpGraphPolicy::Disabled;
    }
#ifdef SHELF_HIP_GRAPH
    if (begin_dispatch == 0u) {
        bool continuous_ran = false;
        Status cont_st = try_execute_tp_continuous_graph(
            program, ctx, stream, schedule, barrier, rank, continuous_ran);
        if (!cont_st.ok()) return cont_st;
        if (continuous_ran) return Status::make_ok();
    }
#endif
    struct SpScopeGuard {
        uint32_t& actual_rows;
        uint32_t& sp_row_offset;
        uint32_t saved_rows;
        uint32_t saved_offset;
        SpScopeGuard(HostExecutionContext& c, uint32_t rows, uint32_t offset)
            : actual_rows(c.actual_rows),
              sp_row_offset(c.sp_row_offset),
              saved_rows(c.actual_rows),
              saved_offset(c.sp_row_offset) {
            actual_rows = rows;
            sp_row_offset = offset;
        }
        ~SpScopeGuard() {
            actual_rows = saved_rows;
            sp_row_offset = saved_offset;
        }
    };
    const auto sp_env_enabled = []() noexcept -> bool {
        const char* env = std::getenv("SHELF_TP_PREFILL_SP");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    };
    const auto sp_env_min_rows = []() noexcept -> uint32_t {
        const char* env = std::getenv("SHELF_TP_PREFILL_SP_MIN_ROWS");
        if (env != nullptr && env[0] != '\0') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env, &end, 10);
            if (*env >= '0' && *env <= '9' && *end == '\0' && v >= 65ul && v <= UINT32_MAX)
                return static_cast<uint32_t>(v);
        }
        return 1024u;
    };
    const uint32_t sp_total_rows = ctx.actual_rows;
    bool sp_run =
        schedule.sp_enabled &&
        ctx.role == ::shelf::runtime::ExecutionRole::Prefill &&
        ctx.num_prefill_requests != 0u &&
        ctx.num_decode_requests == 0u &&
        ctx.num_verify_requests == 0u &&
        sp_env_enabled() &&
        begin_dispatch == 0u &&
        ctx.tp_size == 2u &&
        (rank == 0 || rank == 1) &&
        sp_total_rows >= sp_env_min_rows() &&
        ctx.value_trace == nullptr &&
        ctx.layer_override_count == 0u &&
        ctx.prefix_capture_count == 0u &&
        ctx.cpu_moe == nullptr &&
        ctx.cpu_projection == 0u &&
        !ctx.capturing_graph &&
        ctx.tp_graph_policy == TpGraphPolicy::Disabled &&
        barrier->rank_count() == 2u &&
        barrier->supports_combine_fusion() &&
        barrier->supports_sp_prefill();
    const uint32_t sp_split_row =
        sp_run ? ::shelf::runtime::tp2_sp_split_row(sp_total_rows) : 0u;
    if (sp_run && (sp_split_row == 0u || sp_split_row >= sp_total_rows)) {
        sp_run = false;
    }
    if (sp_run) {
        const std::size_t inbox_cap = barrier->graph_inbox_capacity();
        const uint64_t max_half =
            std::max<uint64_t>(sp_split_row, sp_total_rows - sp_split_row);
        for (const auto& seg : schedule.segments) {
            if (!seg.sp_reduce_scatter) continue;
            const auto* vb = program.find_value(seg.combine_value);
            if (vb == nullptr || vb->dtype != ::shelf::runtime::ValueDType::BF16 ||
                max_half * vb->feature_count * sizeof(uint16_t) > inbox_cap) {
                sp_run = false;
                break;
            }
        }
    }
    const uint32_t sp_my_base = (sp_run && rank == 1) ? sp_split_row : 0u;
    const uint32_t sp_my_rows =
        sp_run ? (rank == 0 ? sp_split_row : (sp_total_rows - sp_split_row)) : 0u;

    uint32_t next_begin = 0;
    for (std::size_t segment_index = 0; segment_index < schedule.segments.size();
         ++segment_index) {
        const ::shelf::runtime::TpProgramSegment& segment = schedule.segments[segment_index];
        if (segment.dispatch_begin != next_begin ||
            segment.dispatch_end < segment.dispatch_begin ||
            segment.dispatch_end > program.dispatches.size()) {
            return Status::invalid_argument("tp segment range is not contiguous",
                                            __FILE__, __LINE__);
        }
        next_begin = segment.dispatch_end;
        if (static_cast<size_t>(segment.dispatch_end) <= begin_dispatch) {
            continue;
        }
        uint32_t seg_begin =
            (static_cast<size_t>(segment.dispatch_begin) < begin_dispatch)
                ? static_cast<uint32_t>(begin_dispatch)
                : segment.dispatch_begin;
        const bool combines = segment.barrier_after != ::shelf::runtime::TpBarrierKind::None;
        const bool seg_sp_rs = sp_run && segment.sp_reduce_scatter;
        auto* active_barrier = barrier;
        const int active_rank = rank;
        if (combines && active_barrier == nullptr) {
            return Status::invalid_state("tp barrier hook not bound", __FILE__, __LINE__);
        }
        if (sp_run && segment.sp_in) {
            if (segment.sp_prefix_end <= seg_begin ||
                segment.sp_prefix_end > segment.dispatch_end) {
                return Status::invalid_state("tp sp prefix range is invalid",
                                             __FILE__, __LINE__);
            }
            {
                SpScopeGuard sp_guard(ctx, sp_my_rows, sp_my_base);
                Status sp_st = execute_program_range(
                    program, ctx, stream, seg_begin, segment.sp_prefix_end);
                if (!sp_st.ok()) return sp_st;
            }
            auto gather_res = resolve_host_value(program, segment.sp_gather_value, ctx);
            if (!gather_res.ok()) return gather_res.status();
            const HostResolvedValue& gv = gather_res.value();
            Status ag_st = active_barrier->allgather_bf16(
                active_rank, gv.ptr, sp_total_rows, sp_split_row,
                gv.feature_count, gv.row_stride, stream);
            if (!ag_st.ok()) return ag_st;
            seg_begin = segment.sp_prefix_end;
        }
        HostResolvedValue value{};
        uint32_t producer_begin = seg_begin;
        bool use_argmax = false;
        ctx.tp_peer_armed = false;
        ctx.tp_peer_out = nullptr;
        ctx.tp_peer_written = false;
        ctx.tp_peer_value = 0;
        if (combines) {
            auto resolved = resolve_host_value(program, segment.combine_value, ctx);
            if (!resolved.ok()) return resolved.status();
            value = resolved.value();
            if (value.ptr == nullptr || value.feature_count == 0 || value.row_stride == 0) {
                return Status::invalid_state("tp combine value is empty", __FILE__, __LINE__);
            }
            use_argmax = segment.argmax_dispatch != UINT32_MAX &&
                value.dtype == ::shelf::runtime::ValueDType::F32 &&
                segment.combine_local_cols != 0u && segment.combine_local_cols < value.feature_count &&
                greedy_argmax_allowed(ctx) && active_barrier->supports_argmax_reduce();
            const uint64_t arm_rows = probe_rows(value, ctx);
            const uint64_t arm_bytes = arm_rows * static_cast<uint64_t>(value.row_stride) *
                                       ::shelf::runtime::value_dtype_bytes(value.dtype);
            const bool allow_peer_write =
                !seg_sp_rs && arm_bytes != 0 && !use_argmax && segment.combine_local_cols == 0u &&
                (begin_dispatch != 0u || !tp_segment_graph_may_run(program, ctx, segment_index));
            if (allow_peer_write) {
                void* peer = nullptr;
                Status peer_status = active_barrier->peer_write_target(
                    active_rank, static_cast<std::size_t>(arm_bytes), stream, peer);
                if (!peer_status.ok()) return peer_status;
                if (peer != nullptr) {
                    ctx.tp_peer_value = segment.combine_value.id;
                    ctx.tp_peer_out = peer;
                    ctx.tp_peer_armed = true;
                }
            }
            if (segment.combine_local_cols != 0 &&
                segment.combine_local_cols < value.feature_count) {
                uint32_t producer = segment.dispatch_end;
                for (uint32_t i = segment.dispatch_end; i > seg_begin; --i) {
                    const auto& binding = program.dispatches[i - 1];
                    bool writes_combine = false;
                    for (uint32_t o = 0; o < binding.output_count; ++o) {
                        if (binding.output_slots[o] == segment.combine_value.id) {
                            writes_combine = true;
                            break;
                        }
                    }
                    if (writes_combine) {
                        producer = i - 1;
                        break;
                    }
                }
                if (producer == segment.dispatch_end) {
                    return Status::invalid_state("tp combine producer dispatch not found",
                                                 __FILE__, __LINE__);
                }
                producer_begin = producer;
                if (producer_begin != seg_begin) {
                    Status head = execute_program_range(program, ctx, stream,
                                                        seg_begin,
                                                        producer_begin);
                    if (!head.ok()) return head;
                }
                const uint64_t rows = probe_rows(value, ctx);
                const uint64_t bytes = rows * static_cast<uint64_t>(value.row_stride) *
                                       ::shelf::runtime::value_dtype_bytes(value.dtype);
                if (bytes != 0 && !use_argmax) {
                    const hipError_t memset_err =
                        hipMemsetAsync(value.ptr, 0, static_cast<size_t>(bytes), stream);
                    if (memset_err != hipSuccess) {
                        return Status::hip_error("tp combine zero fill",
                                                 hipGetErrorString(memset_err), __FILE__,
                                                 __LINE__);
                    }
                }
            }
        }
        const bool fuse = segment.fusion != ::shelf::runtime::TpCombineFusion::None &&
                          active_barrier->supports_combine_fusion();
        uint32_t run_end =
            segment.fusion != ::shelf::runtime::TpCombineFusion::None
                ? segment.producer_end
                : segment.dispatch_end;
        ::shelf::runtime::TpSumTarget target;
        uint32_t post_barrier_begin = segment.dispatch_end;
        if (combines) {
            target.ptr = value.ptr;
            target.rows = probe_rows(value, ctx);
            target.row_stride = value.row_stride;
            target.feature_count = value.feature_count;
            target.dtype = value.dtype;
            if (fuse) {
                auto residual =
                    resolve_host_value(program, segment.fusion_residual, ctx);
                if (!residual.ok()) return residual.status();
                auto fused_output =
                    resolve_host_value(program, segment.fusion_output, ctx);
                if (!fused_output.ok()) return fused_output.status();
                target.fusion = segment.fusion;
                target.residual = residual.value().ptr;
                target.residual_row_stride = residual.value().row_stride;
                target.fusion_output = fused_output.value().ptr;
                target.output_row_stride = fused_output.value().row_stride;
                target.hidden = value.feature_count;
                if (segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApply ||
                    segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                    auto injection =
                        resolve_host_value(program, segment.fusion_injection, ctx);
                    if (!injection.ok()) return injection.status();
                    target.injection = injection.value().ptr;
                    target.injection_row_stride = injection.value().row_stride;
                    if (target.hidden != 0u) {
                        target.hc = residual.value().feature_count / target.hidden;
                    }
                }
                if (segment.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm) {
                    if (seg_sp_rs && segment.sp_exit_allgather) {
                        target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
                        post_barrier_begin = segment.fusion_norm_dispatch;
                    } else {
                        auto bound = bind_tp_rmsnorm(program, ctx, segment, target);
                        if (!bound.ok()) return bound.status();
                        if (!bound.value()) {
                            target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
                            post_barrier_begin = segment.fusion_norm_dispatch;
                        }
                    }
                }
            } else if (segment.fusion != ::shelf::runtime::TpCombineFusion::None) {
                post_barrier_begin = segment.producer_end;
            }
            if (seg_sp_rs) {
                target.sp_split_row = sp_split_row;
            }
            if (!use_argmax) {
                auto moe_bound = try_bind_tp_moe_combine(
                    program, ctx, segment, active_barrier, producer_begin, run_end, target);
                if (!moe_bound.ok()) return moe_bound.status();
                if (moe_bound.value()) {
                    ctx.tp_peer_armed = false;
                    ctx.tp_peer_out = nullptr;
                    ctx.tp_peer_written = false;
                    ctx.tp_peer_value = 0u;
                }
            }
        }
        Status st = (use_argmax || begin_dispatch != 0u)
            ? execute_program_range(program, ctx, stream, producer_begin, run_end)
            : execute_tp_segment(program, ctx, stream, producer_begin, run_end, segment_index);
        if (!st.ok()) return st;
        if (!combines) continue;
        if (std::getenv("SHELF_TP_SUM_DEBUG") != nullptr) {
            std::fprintf(stderr,
                         "SUM rank=%d id=%u ptr=%p rows=%llu stride=%u feat=%u dtype=%d "
                         "actual_rows=%u actual_out=%u sp_split=%u\n",
                         active_rank, segment.combine_value.id, target.ptr,
                         static_cast<unsigned long long>(target.rows),
                         target.row_stride, target.feature_count,
                         static_cast<int>(target.dtype), ctx.actual_rows,
                         ctx.actual_outputs, target.sp_split_row);
        }
        if (use_argmax) {
            auto sampled = resolve_host_value(program, segment.argmax_output, ctx);
            if (!sampled.ok()) return sampled.status();
            if (sampled.value().ptr == nullptr || sampled.value().dtype != ::shelf::runtime::ValueDType::I32)
                return Status::invalid_state("argmax output is not an I32 value", __FILE__,
                                             __LINE__);
            ::shelf::runtime::TpArgmaxInvocation invocation;

            invocation.out_ids = static_cast<int32_t*>(sampled.value().ptr);
            invocation.rows = static_cast<uint32_t>(target.rows);
            invocation.row_stride = value.row_stride;
            invocation.vocab = value.feature_count;
            invocation.local_cols = segment.combine_local_cols;
            invocation.local_offset =
                static_cast<uint32_t>(active_rank) * segment.combine_local_cols;
            if (static_cast<uint64_t>(invocation.local_offset) + invocation.local_cols > invocation.vocab)
                return Status::invalid_state("argmax shard exceeds vocabulary", __FILE__, __LINE__);
            invocation.local_logits = static_cast<const float*>(value.ptr) + invocation.local_offset;
            invocation.stream = stream;
            st = active_barrier->argmax_reduce(active_rank, invocation);
            ctx.argmax_skip_dispatch = segment.argmax_dispatch;
        } else {
            const bool peer_written = ctx.tp_peer_armed && ctx.tp_peer_written;
            auto direct = active_barrier->try_direct_sum(active_rank, target, stream, peer_written);
            if (!direct.ok()) {
                st = direct.status();
            } else if (!direct.value()) {
                if (seg_sp_rs) {
                    st = Status::invalid_state(
                        "tp2 sp reduce-scatter direct path declined", __FILE__, __LINE__);
                    active_barrier->abort(st);
                } else {
                    st = active_barrier->arrive(active_rank, target, stream, peer_written);
                }
            } else if (seg_sp_rs && segment.sp_exit_allgather) {
                const uint32_t gather_features = target.hc != 0u
                    ? target.hc * target.hidden
                    : target.feature_count;
                st = active_barrier->allgather_bf16(
                    active_rank, target.fusion_output, sp_total_rows, sp_split_row,
                    gather_features, target.output_row_stride, stream);
            }
        }
        ctx.tp_peer_armed = false;
        ctx.tp_peer_out = nullptr;
        ctx.tp_peer_written = false;
        ctx.tp_peer_value = 0;
        if (!st.ok()) return st;
        if (post_barrier_begin < segment.dispatch_end) {
            if (seg_sp_rs && !segment.sp_exit_allgather) {
                SpScopeGuard sp_guard(ctx, sp_my_rows, sp_my_base);
                Status consumer = execute_program_range(program, ctx, stream,
                                                        post_barrier_begin,
                                                        segment.dispatch_end);
                if (!consumer.ok()) return consumer;
            } else {
                Status consumer = execute_program_range(program, ctx, stream,
                                                        post_barrier_begin,
                                                        segment.dispatch_end);
                if (!consumer.ok()) return consumer;
            }
        }
    }
    return Status::make_ok();
}

Status validate_program_plan_scratch(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx) {
    if (program.plan_scratch_slot == ::shelf::runtime::kNoWorkspace) return Status::make_ok();
    if (ctx.workspace == nullptr)
        return Status::invalid_state("plan scratch zero: workspace not bound", __FILE__,
                                     __LINE__);
    if (program.plan_scratch_slot >= program.workspace.ranges.size())
        return Status::invalid_state("plan scratch zero: slot out of range", __FILE__,
                                     __LINE__);
    const auto& range = program.workspace.ranges[program.plan_scratch_slot];
    if (range.offset > ctx.workspace_bytes || range.bytes > ctx.workspace_bytes - range.offset)
        return Status::invalid_state("plan scratch zero: range exceeds workspace", __FILE__,
                                     __LINE__);
    return Status::make_ok();
}

namespace {

std::atomic<int> g_workspace_poison_7f_mode{-1};

bool resolve_workspace_poison_7f() noexcept {
    int mode = g_workspace_poison_7f_mode.load(std::memory_order_relaxed);
    if (__builtin_expect(mode >= 0, 1)) {
        return mode != 0;
    }
    const char* env = std::getenv("SHELF_POISON_WORKSPACE_7F");
    const int parsed = env != nullptr && env[0] == '1' && env[1] == '\0';
    int expected = -1;
    (void)g_workspace_poison_7f_mode.compare_exchange_strong(
        expected, parsed, std::memory_order_relaxed);
    return g_workspace_poison_7f_mode.load(std::memory_order_relaxed) != 0;
}

}

void set_workspace_poison_7f_for_testing(bool enabled) noexcept {
    g_workspace_poison_7f_mode.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool workspace_poison_7f_enabled() noexcept {
    return resolve_workspace_poison_7f();
}

Status prepare_program_run(const ::shelf::runtime::Program& program,
                           HostExecutionContext& ctx, hipStream_t stream,
                           bool poison_workspace) {
    if (program.plan_scratch_slot != ::shelf::runtime::kNoWorkspace) {
        const Status valid = validate_program_plan_scratch(program, ctx);
        if (!valid.ok()) return valid;
    }
    if (__builtin_expect(poison_workspace, 0)) {
        if (program.workspace.total_bytes > ctx.workspace_bytes ||
            (ctx.workspace_bytes != 0u && ctx.workspace == nullptr))
            return Status::invalid_state("workspace poison: invalid binding", __FILE__, __LINE__);
        if (ctx.workspace_bytes != 0u) {
            const hipError_t poison_err =
                hipMemsetAsync(ctx.workspace, 0x7F, ctx.workspace_bytes, stream);
            if (poison_err != hipSuccess)
                return Status::hip_error("workspace poison 0x7f",
                                         hipGetErrorString(poison_err), __FILE__, __LINE__);
        }
    }
    if (program.plan_scratch_slot == ::shelf::runtime::kNoWorkspace) return Status::make_ok();
    const auto& range = program.workspace.ranges[program.plan_scratch_slot];
    const hipError_t err = hipMemsetAsync(ctx.workspace + range.offset, 0, range.bytes, stream);
    if (err != hipSuccess)
        return Status::hip_error("plan scratch zero", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    return Status::make_ok();
}

Status execute_program(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.error_word == nullptr)
        return Status::invalid_state("error word not bound", __FILE__, __LINE__);
    ctx.argmax_skip_dispatch = UINT32_MAX;
    {
        const Status zero_status = prepare_program_run(program, ctx, stream);
        if (!zero_status.ok()) return zero_status;
    }
    const hipError_t herr =
        hipMemsetAsync(ctx.error_word, 0, sizeof(uint32_t), stream);
    if (herr != hipSuccess)
        return Status::hip_error("hipMemsetAsync error word",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    return execute_program_range(program, ctx, stream, 0u,
                                 program.dispatches.size());
}

Status upload_host_weight_table(
    const ::shelf::runtime::WeightTableView& weights,
    WeightSlot** out,
    hipStream_t stream) {
    if (out == nullptr)
        return Status::invalid_argument("weight table out is null", __FILE__, __LINE__);
    *out = nullptr;
    std::vector<WeightSlot> host(weights.count);
    for (size_t i = 0; i < weights.count; ++i) {
        auto s = weights.at(i);
        Status vst = validate_host_weight_slot(s, i);
        if (!vst.ok()) return vst;
        host[i] = s;
    }
    WeightSlot* dev = nullptr;
    hipError_t err =
        hipMalloc(reinterpret_cast<void**>(&dev), sizeof(WeightSlot) * host.size());
    if (err != hipSuccess)
        return Status::hip_error("hipMalloc weight table", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    err = hipMemcpyWithStream(dev, host.data(), sizeof(WeightSlot) * host.size(),
                              hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        shelf::gpu::discard_cleanup_result(hipFree(dev));
        return Status::hip_error("hipMemcpy weight table", hipGetErrorString(err), __FILE__,
                                  __LINE__);
    }
    *out = dev;
    return Status::make_ok();
}

Status upload_host_parameter_table(
    const ::shelf::runtime::StaticParameterTableView& params,
    ::shelf::runtime::StaticParameterSlot** out,
    hipStream_t stream) {
    if (out == nullptr)
        return Status::invalid_argument("parameter table out is null", __FILE__, __LINE__);
    *out = nullptr;
    std::vector<::shelf::runtime::StaticParameterSlot> host(params.count);
    for (size_t i = 0; i < params.count; ++i) {
        host[i] = params.slots[i];
    }
    ::shelf::runtime::StaticParameterSlot* dev = nullptr;
    const size_t bytes =
        sizeof(::shelf::runtime::StaticParameterSlot) * host.size();
    hipError_t err = hipMalloc(reinterpret_cast<void**>(&dev), bytes);
    if (err != hipSuccess)
        return Status::hip_error("hipMalloc parameter table", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    err = hipMemcpyWithStream(dev, host.data(), bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        shelf::gpu::discard_cleanup_result(hipFree(dev));
        return Status::hip_error("hipMemcpy parameter table", hipGetErrorString(err), __FILE__,
                                  __LINE__);
    }
    *out = dev;
    return Status::make_ok();
}

}
