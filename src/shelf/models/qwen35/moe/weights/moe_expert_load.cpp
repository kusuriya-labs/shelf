#include <shelf/models/qwen35/moe/weights/moe_expert_load.h>

#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/weights/weight_store.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::qwen35::moe {
namespace {

using ::shelf::gpu::GpuArena;
using ::shelf::quantization::bundle::QuantizedModelReader;
using ::shelf::quantization::manifest::QuantizedEncoding;
using ::shelf::weights::ExpertGroupLoadRequest;
using ::shelf::weights::MatrixWeight;
using ::shelf::weights::PartitionAxis;
using ::shelf::weights::WeightStore;

std::vector<std::string> collect_projection_names(const MoeExpertGroupPlan& plan,
                                                  MoeExpertProjection projection) {
    std::vector<std::string> names(plan.experts);
    for (const auto& src : plan.sources) {
        if (src.projection != projection) continue;
        if (src.expert < plan.expert_begin || src.expert >= plan.expert_begin + plan.experts) {
            return {};
        }
        const std::size_t index = src.expert - plan.expert_begin;
        if (!names[index].empty()) return {};
        names[index] = src.name;
    }
    for (const auto& name : names) {
        if (name.empty()) return {};
    }
    return names;
}

Status load_single_plane(const QuantizedModelReader& reader,
                         const std::vector<std::string>& names,
                         const std::vector<std::string>* fused_second,
                         PartitionAxis tp_axis,
                         std::uint32_t tp_size,
                         std::uint32_t tp_rank,
                         std::uint32_t host_experts,
                         ::shelf::weights::PinnedHostArena* host_arena,
                         GpuArena& arena,
                         hipStream_t stream,
                         MatrixWeight& vram_out,
                         MatrixWeight* host_out) {
    ExpertGroupLoadRequest req;
    req.per_expert_names = names;
    if (fused_second != nullptr) {
        req.fused_second_expert_names = *fused_second;
    }
    req.expert_count = static_cast<std::uint32_t>(names.size());
    req.vram_expert_count = req.expert_count - host_experts;
    if (tp_size > 1u) {
        req.tp_shard.axis = tp_axis;
        req.tp_shard.rank = tp_rank;
        req.tp_shard.world_size = tp_size;
    }
    auto res = WeightStore::load_expert_group_from_reader(
        reader, req, arena, host_arena, stream);
    if (!res.ok()) return res.status();
    vram_out = std::move(res.value().vram_plane);
    if (host_experts > 0u && host_out != nullptr) {
        if (res.value().host_plane.has_value()) {
            *host_out = std::move(*res.value().host_plane);
        } else if (res.value().cpu_plane.has_value()) {
            *host_out = std::move(*res.value().cpu_plane);
        }
    }
    return Status::make_ok();
}

Result<MoeExpertGroupWeights> load_moe_expert_group_impl(
    const QuantizedModelReader& reader,
    const MoeExpertGroupPlan& plan,
    ::shelf::weights::PinnedHostArena* host_arena,
    std::uint32_t host_experts,
    MoeExpertHostPlanes* host_out,
    GpuArena& arena,
    hipStream_t stream) {
    if (plan.experts == 0u) {
        return Status::invalid_argument(
            "load_moe_expert_group: plan has no experts", __FILE__, __LINE__);
    }
    if (plan.sources.size() != static_cast<std::size_t>(plan.experts) * 3u) {
        return Status::invalid_argument(
            "load_moe_expert_group: plan source count mismatch", __FILE__, __LINE__);
    }
    for (const auto& src : plan.sources) {
        const std::uint32_t plane_rows =
            src.projection == MoeExpertProjection::Down ? plan.w2_rows : plan.w13_rows;
        if (static_cast<std::uint64_t>(src.row_offset) + src.rows > plane_rows) {
            return Status::invalid_argument(
                "load_moe_expert_group: expert source rows out of plane", __FILE__, __LINE__);
        }
    }
    if (host_experts != 0u) {
        if (host_arena == nullptr || host_out == nullptr) {
            return Status::invalid_argument(
                "load_moe_expert_group: host planes require an arena and an output",
                __FILE__, __LINE__);
        }
        if (host_experts >= plan.experts) {
            return Status::invalid_argument(
                "load_moe_expert_group: host expert count leaves no VRAM expert",
                __FILE__, __LINE__);
        }
        if (host_experts < 2u || plan.experts - host_experts < 2u) {
            return Status::invalid_argument(
                "load_moe_expert_group: both expert planes need at least two experts",
                __FILE__, __LINE__);
        }
    }

    auto gate_names = collect_projection_names(plan, MoeExpertProjection::Gate);
    auto up_names = collect_projection_names(plan, MoeExpertProjection::Up);
    auto down_names = collect_projection_names(plan, MoeExpertProjection::Down);
    if (gate_names.size() != plan.experts || up_names.size() != plan.experts ||
        down_names.size() != plan.experts) {
        return Status::invalid_argument(
            "load_moe_expert_group: incomplete expert projection names", __FILE__, __LINE__);
    }

    auto head = reader.resolve(plan.sources.front().name);
    if (!head.ok()) return head.status();

    MoeExpertGroupWeights out;
    if (head.value().encoding == QuantizedEncoding::Exl3) {
        if (plan.tp_size != 1u) {
            return Status::unsupported(
                "moe EXL3 routed experts require TP=1", __FILE__, __LINE__);
        }
        Status st = load_single_plane(
            reader, gate_names, nullptr, PartitionAxis::Replicated, 1u, 0u, host_experts,
            host_arena, arena, stream, out.gate, host_out ? &host_out->gate : nullptr);
        if (!st.ok()) return st;
        st = load_single_plane(
            reader, up_names, nullptr, PartitionAxis::Replicated, 1u, 0u, host_experts,
            host_arena, arena, stream, out.up, host_out ? &host_out->up : nullptr);
        if (!st.ok()) return st;
        st = load_single_plane(
            reader, down_names, nullptr, PartitionAxis::Replicated, 1u, 0u, host_experts,
            host_arena, arena, stream, out.w2, host_out ? &host_out->w2 : nullptr);
        if (!st.ok()) return st;
        if (out.gate.rows != plan.w13_gate_rows || out.gate.cols != plan.w13_cols ||
            out.up.rows != plan.w13_up_rows || out.up.cols != plan.w13_cols ||
            out.w2.rows != plan.w2_rows || out.w2.cols != plan.w2_cols) {
            return Status::invalid_argument(
                "load_moe_expert_group: EXL3 expert shape mismatch with plan",
                __FILE__, __LINE__);
        }
        return out;
    }

    if (head.value().encoding != QuantizedEncoding::Mxfp4) {
        return Status::unsupported(
            "load_moe_expert_group: unsupported routed expert encoding", __FILE__, __LINE__);
    }

    Status st = load_single_plane(
        reader, gate_names, &up_names, PartitionAxis::ColParallel, plan.tp_size, plan.tp_rank,
        host_experts, host_arena, arena, stream, out.w13, host_out ? &host_out->w13 : nullptr);
    if (!st.ok()) return st;
    st = load_single_plane(
        reader, down_names, nullptr, PartitionAxis::RowParallel, plan.tp_size, plan.tp_rank,
        host_experts, host_arena, arena, stream, out.w2, host_out ? &host_out->w2 : nullptr);
    if (!st.ok()) return st;
    if (out.w13.rows != plan.w13_rows || out.w13.cols != plan.w13_cols ||
        out.w13.k_padded != plan.w13_k_padded ||
        out.w2.rows != plan.w2_rows || out.w2.cols != plan.w2_cols ||
        out.w2.k_padded != plan.w2_k_padded) {
        return Status::invalid_argument(
            "load_moe_expert_group: MXFP4 expert shape mismatch with plan", __FILE__, __LINE__);
    }
    return out;
}

}

Result<MoeExpertGroupWeights> load_moe_expert_group(
    const QuantizedModelReader& reader,
    const MoeExpertGroupPlan& plan,
    GpuArena& arena,
    hipStream_t stream) {
    return load_moe_expert_group_impl(reader, plan, nullptr, 0u, nullptr, arena, stream);
}

Result<MoeExpertGroupWeights> load_moe_expert_group(
    const QuantizedModelReader& reader,
    const MoeExpertGroupPlan& plan,
    GpuArena& arena,
    hipStream_t stream,
    ::shelf::weights::PinnedHostArena& host_arena,
    std::uint32_t host_experts,
    MoeExpertHostPlanes& host) {
    return load_moe_expert_group_impl(
        reader, plan, &host_arena, host_experts, &host, arena, stream);
}

}
