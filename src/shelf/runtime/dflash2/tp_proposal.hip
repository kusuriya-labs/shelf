#include <shelf/runtime/dflash2/tp_proposal.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace shelf::runtime::dflash2 {

namespace {

template <typename T>
Status allocate_buffer(gpu::GpuArena& arena, std::size_t count, gpu::Tensor& out) {
    if (count == 0u) {
        return Status::invalid_argument("tp proposal buffer is empty", __FILE__, __LINE__);
    }
    auto view = arena.allocate_aligned(count * sizeof(T), 128);
    if (!view.ok()) return view.status();
    auto backing = view.release();
    const std::size_t shape[1] = {count};
    const std::size_t strides[1] = {1};
    auto tensor = gpu::Tensor::create<T>(backing, shape, 1u, strides);
    if (!tensor.ok()) return tensor.status();
    out = tensor.release();
    return Status::make_ok();
}

__global__ void proposal_copy_kernel(
    std::uint8_t* __restrict__ dst,
    const std::uint8_t* __restrict__ src,
    std::uint64_t bytes) {
    if ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & 15u) {
        for (std::uint64_t j = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             j < bytes; j += static_cast<std::uint64_t>(blockDim.x) * gridDim.x) {
            dst[j] = src[j];
        }
        return;
    }
    const std::uint64_t stride =
        static_cast<std::uint64_t>(blockDim.x) * gridDim.x * 16u;
    std::uint64_t i =
        (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16u;
    for (; i + 16u <= bytes; i += stride) {
        *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    }
    const std::uint64_t tail = (bytes / 16u) * 16u;
    for (std::uint64_t j = tail +
                           static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < bytes; j += static_cast<std::uint64_t>(blockDim.x) * gridDim.x) {
        dst[j] = src[j];
    }
}

Status launch_copy(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
    if (bytes == 0u) return Status::make_ok();
    const std::uint64_t blocks = (bytes + 256u * 16u - 1u) / (256u * 16u);
    const std::uint32_t grid = static_cast<std::uint32_t>(blocks < 256u ? blocks : 256u);
    proposal_copy_kernel<<<grid, 256u, 0, stream>>>(
        static_cast<std::uint8_t*>(dst), static_cast<const std::uint8_t*>(src), bytes);
    const auto err = hipGetLastError();
    if (err != hipSuccess)
        return Status::hip_error("tp proposal copy", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status create_event(int device, hipEvent_t& event) {
    auto scope = gpu::ScopedDevice::create(device);
    if (!scope.ok()) return scope.status();
    const hipError_t err = hipEventCreate(&event);
    if (err != hipSuccess) {
        return Status::hip_error("hipEventCreate tp proposal", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Result<std::vector<std::size_t>> proposal_shard_ranks(
    const DFlash2TpProposalConfig& config, uint64_t vocab, std::span<const uint8_t> writable_from_leader,
    std::span<const uint8_t> writable_to_leader) {
    const auto physical_ranks = config.heads.size();
    if (physical_ranks != config.vocab_offsets.size() || writable_from_leader.size() != physical_ranks ||
        writable_to_leader.size() != physical_ranks)
        return Status::invalid_argument("inconsistent proposal rank count", __FILE__, __LINE__);
    if (config.local_vocab == 0 || vocab == 0)
        return Status::invalid_argument("invalid vocabulary shard width", __FILE__, __LINE__);
    const uint64_t rank_count_u64 = (vocab + config.local_vocab - 1u) / config.local_vocab;
    const uint64_t padded_vocab = rank_count_u64 * config.local_vocab;
    const bool padded_ok = (padded_vocab == vocab) ||
        ((config.local_vocab % 128u) == 0u && (padded_vocab - vocab) < 128u * rank_count_u64);
    if (!padded_ok)
        return Status::invalid_argument("invalid vocabulary shard width", __FILE__, __LINE__);
    const std::size_t rank_count = static_cast<std::size_t>(rank_count_u64);
    if (rank_count < 2 || rank_count > physical_ranks || physical_ranks % rank_count)
        return Status::invalid_argument("invalid vocabulary shard count", __FILE__, __LINE__);
    std::vector<std::size_t> representatives;
    std::vector<std::size_t> copies(rank_count, 0);
    for (std::size_t r = 0; r < physical_ranks; ++r) {
        const auto* head = config.heads[r];
        if (!head || !head->partition || head->partition->axis != 0 ||
            head->rows != config.local_vocab || head->cols != config.hidden_stride ||
            head->partition->count != rank_count || head->partition->index >= rank_count ||
            config.vocab_offsets[r] != head->partition->index * uint64_t(config.local_vocab))
            return Status::invalid_argument("inconsistent vocabulary shard", __FILE__, __LINE__);
        const auto& part = *head->partition;
        if (part.ranges.size() != 1 || part.ranges[0].extent != config.local_vocab ||
            part.ranges[0].global_offset != config.vocab_offsets[r] ||
            part.global_shape.size() != 2 ||
            static_cast<uint64_t>(part.global_shape[0]) != padded_vocab ||
            part.global_shape[1] != config.hidden_stride)
            return Status::invalid_argument("inconsistent vocabulary range", __FILE__, __LINE__);
        if (++copies[part.index] > 1) continue;
        if (r && (!writable_from_leader[r] || !writable_to_leader[r]))
            return Status::unsupported("sharded proposal requires bidirectional peer writes", __FILE__, __LINE__);
        representatives.push_back(r);
    }
    if (std::any_of(copies.begin(), copies.end(), [&](auto n) { return n != physical_ranks / rank_count; }))
        return Status::invalid_argument("missing or duplicated vocabulary shard", __FILE__, __LINE__);
    return representatives;
}

Result<DFlash2TpProposal> DFlash2TpProposal::create(const DFlash2TpProposalConfig& config) {
    if (config.coordinator == nullptr) {
        return Status::invalid_argument("tp proposal needs a coordinator", __FILE__,
                                        __LINE__);
    }
    const std::size_t physical_ranks = static_cast<std::size_t>(config.coordinator->tp_size());
    if (physical_ranks < 2u) {
        return Status::invalid_argument("tp proposal needs at least two ranks", __FILE__,
                                        __LINE__);
    }
    if (config.heads.size() != physical_ranks || config.vocab_offsets.size() != physical_ranks) {
        return Status::invalid_argument("tp proposal head count mismatch", __FILE__,
                                        __LINE__);
    }
    if (config.local_vocab == 0u || config.top_k == 0u || config.hidden_stride == 0u ||
        config.max_rows == 0u) {
        return Status::invalid_argument("tp proposal geometry is invalid", __FILE__,
                                        __LINE__);
    }

    DFlash2TpProposal out;
    out.config_ = config;
    out.config_.heads.clear();
    out.config_.vocab_offsets.clear();
    std::vector<uint8_t> outgoing(physical_ranks), incoming(physical_ranks);
    for (std::size_t r = 1; r < physical_ranks; ++r) {
        outgoing[r] = config.coordinator->peer_writable(0, r);
        incoming[r] = config.coordinator->peer_writable(r, 0);
    }
    const uint64_t global_vocab = config.coordinator->rank(0).geometry().vocab_size;
    auto selected = proposal_shard_ranks(config, global_vocab, outgoing, incoming);
    if (!selected.ok()) return selected.status();
    out.global_vocab_ = static_cast<uint32_t>(global_vocab);
    out.shard_ranks_ = selected.release();
    for (auto r : out.shard_ranks_) {
        out.config_.heads.push_back(config.heads[r]);
        out.config_.vocab_offsets.push_back(config.vocab_offsets[r]);
    }
    const auto rank_count = out.shard_ranks_.size();
    out.devices_.resize(rank_count);
    out.proposal_streams_.assign(rank_count, nullptr);
    out.shards_.resize(rank_count);
    out.peer_hidden_.resize(rank_count);
    out.peer_done_.assign(rank_count, nullptr);
    out.hidden_sent_.assign(rank_count, nullptr);

    for (std::size_t r = 0; r < rank_count; ++r) {
        TpRankRuntime& rank = config.coordinator->rank(out.shard_ranks_[r]);
        out.devices_[r] = rank.device_id();

        auto scope = gpu::ScopedDevice::create(rank.device_id());
        if (!scope.ok()) return scope.status();
        const auto& ex = rank.executor();
        const void* shared_hs_codes = nullptr;
        const uint16_t* shared_hs_scales = nullptr;
        auto shared_hs_mode = shelf::kernel::HeadScreenMode::Off;
        uint32_t shared_hs_hot = 0u;
        const auto* head_ptr = out.config_.heads[r];
        if (config.enable_coarse_head &&
            head_ptr->encoding == shelf::weights::MatrixEncoding::Exl3 &&
            head_ptr->codes.ndim() != 0u &&
            ex.head_screen_source == head_ptr->codes.data<void>() &&
            ex.head_screen_codes.ndim() != 0u &&
            ex.head_screen_scales.ndim() != 0u &&
            ex.head_screen_mode != shelf::kernel::HeadScreenMode::Off) {
            shared_hs_codes = ex.head_screen_codes.data<void>();
            shared_hs_scales = ex.head_screen_scales.data<uint16_t>();
            shared_hs_mode = ex.head_screen_mode;
            shared_hs_hot = ex.head_screen_hot;
        }
        auto buffers = create_proposal_shard_buffers(
            rank.arena(), *head_ptr, config.max_rows, config.local_vocab,
            config.top_k, config.enable_coarse_head, rank.stream(),
            shared_hs_codes, shared_hs_scales, shared_hs_mode, shared_hs_hot);
        if (!buffers.ok()) return buffers.status();
        out.shards_[r] = buffers.release();
        if (r == 0u) {
            continue;
        }
        auto peer = allocate_buffer<bf16_t>(
            rank.arena(),
            static_cast<std::size_t>(config.max_rows) * config.hidden_stride,
            out.peer_hidden_[r]);
        if (!peer.ok()) return peer;
        hipStream_t proposal_stream = nullptr;
        hipError_t stream_err = hipStreamCreate(&proposal_stream);
        if (stream_err != hipSuccess) {
            return Status::hip_error("tp proposal stream", hipGetErrorString(stream_err),
                                     __FILE__, __LINE__);
        }
        out.proposal_streams_[r] = proposal_stream;
        Status event = create_event(rank.device_id(), out.peer_done_[r]);
        if (!event.ok()) return event;
    }

    auto scope = gpu::ScopedDevice::create(out.devices_[0]);
    if (!scope.ok()) return scope.status();
    TpRankRuntime& leader = config.coordinator->rank(0u);
    out.ranked_stride_ = config.max_rows * config.top_k;
    out.stats_stride_ = config.max_rows * 2u;
    Status st = allocate_buffer<int32_t>(
        leader.arena(), rank_count * out.ranked_stride_, out.ranked_ids_);
    if (!st.ok()) return st;
    st = allocate_buffer<float>(leader.arena(), rank_count * out.ranked_stride_,
                                out.ranked_logits_);
    if (!st.ok()) return st;
    st = allocate_buffer<float>(leader.arena(), rank_count * out.stats_stride_,
                                out.ranked_stats_);
    if (!st.ok()) return st;
    for (std::size_t r = 1; r < rank_count; ++r) {
        st = create_event(out.devices_[0], out.hidden_sent_[r]);
        if (!st.ok()) return st;
    }

    out.initialized_ = true;
    return out;
}

DFlash2TpProposal::DFlash2TpProposal(DFlash2TpProposal&& other) noexcept {
    *this = std::move(other);
}

DFlash2TpProposal& DFlash2TpProposal::operator=(DFlash2TpProposal&& other) noexcept {
    if (this == &other) return *this;
    shutdown();
    config_ = std::move(other.config_);
    shard_ranks_ = std::move(other.shard_ranks_);
    devices_ = std::move(other.devices_);
    shards_ = std::move(other.shards_);
    peer_hidden_ = std::move(other.peer_hidden_);
    ranked_ids_ = std::move(other.ranked_ids_);
    ranked_logits_ = std::move(other.ranked_logits_);
    ranked_stats_ = std::move(other.ranked_stats_);
    ranked_stride_ = other.ranked_stride_;
    stats_stride_ = other.stats_stride_;
    global_vocab_ = other.global_vocab_;
    peer_done_ = std::move(other.peer_done_);
    hidden_sent_ = std::move(other.hidden_sent_);
    proposal_streams_ = std::move(other.proposal_streams_);
    leader_backbone_hidden_ = other.leader_backbone_hidden_;
    peer_backbone_hidden_ = other.peer_backbone_hidden_;
    peer_backbone_stream_ = other.peer_backbone_stream_;
    initialized_ = other.initialized_;
    other.peer_done_.clear();
    other.initialized_ = false;
    return *this;
}

DFlash2TpProposal::~DFlash2TpProposal() noexcept { shutdown(); }

void DFlash2TpProposal::shutdown() noexcept {
    for (std::size_t r = 0; r < peer_done_.size(); ++r) {
        if (peer_done_[r] == nullptr) continue;
        auto scope = gpu::ScopedDevice::create(devices_[r]);
        if (scope.ok()) shelf::gpu::discard_cleanup_result(hipEventDestroy(peer_done_[r]));
        peer_done_[r] = nullptr;
    }
    for (std::size_t r = 0; r < hidden_sent_.size(); ++r) {
        if (hidden_sent_[r] == nullptr) continue;
        auto scope = gpu::ScopedDevice::create(devices_[0]);
        if (scope.ok()) shelf::gpu::discard_cleanup_result(hipEventDestroy(hidden_sent_[r]));
        hidden_sent_[r] = nullptr;
    }
    for (std::size_t r = 0; r < proposal_streams_.size(); ++r) {
        if (proposal_streams_[r] == nullptr) continue;
        auto scope = gpu::ScopedDevice::create(devices_[r]);
        if (scope.ok()) shelf::gpu::discard_cleanup_result(hipStreamDestroy(proposal_streams_[r]));
        proposal_streams_[r] = nullptr;
    }
    peer_hidden_.clear();
    shards_.clear();
    ranked_ids_ = gpu::Tensor{};
    ranked_logits_ = gpu::Tensor{};
    ranked_stats_ = gpu::Tensor{};
    proposal_streams_.clear();
    devices_.clear();
    shard_ranks_.clear();
    config_ = DFlash2TpProposalConfig{};
    ranked_stride_ = 0;
    stats_stride_ = 0;
    global_vocab_ = 0;
    leader_backbone_hidden_ = nullptr;
    peer_backbone_hidden_ = nullptr;
    peer_backbone_stream_ = nullptr;
    initialized_ = false;
}

Status DFlash2TpProposal::distribute(
    const bf16_t* hidden,
    uint32_t hidden_stride,
    uint32_t rows,
    int32_t* topk_ids,
    float* topk_logits,
    float* normalizers,
    hipStream_t stream) {
    if (!initialized_) {
        return Status::invalid_state("tp proposal is not initialized", __FILE__, __LINE__);
    }
    if (hidden == nullptr || topk_ids == nullptr || topk_logits == nullptr) {
        return Status::invalid_argument("tp proposal buffers are null", __FILE__, __LINE__);
    }
    if (rows == 0u) return Status::make_ok();
    if (rows > config_.max_rows || hidden_stride != config_.hidden_stride) {
        return Status::invalid_argument("tp proposal rows out of range", __FILE__,
                                        __LINE__);
    }

    const bool want_normalizers = normalizers != nullptr;
    const bool allow_head_screen = config_.enable_coarse_head && !want_normalizers;
    const std::size_t rank_count = devices_.size();
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(rows) * hidden_stride * sizeof(bf16_t);
    const std::size_t candidate_bytes =
        static_cast<std::size_t>(rows) * config_.top_k * sizeof(int32_t);
    const std::size_t stat_bytes = static_cast<std::size_t>(rows) * 2u * sizeof(float);

    const bool direct_peer_hidden =
        rank_count == 2u &&
        leader_backbone_hidden_ != nullptr &&
        peer_backbone_hidden_ != nullptr &&
        peer_backbone_stream_ != nullptr &&
        hidden == leader_backbone_hidden_;

    if (!direct_peer_hidden) {
        auto scope = gpu::ScopedDevice::create(devices_[0]);
        if (!scope.ok()) return scope.status();
        for (std::size_t r = 1; r < rank_count; ++r) {
            auto sent = launch_copy(peer_hidden_[r].data<void>(), hidden, hidden_bytes, stream);
            if (!sent.ok()) return sent;
            const hipError_t err = hipEventRecord(hidden_sent_[r], stream);
            if (err != hipSuccess) {
                return Status::hip_error("tp proposal hidden event", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    }

    for (std::size_t r = 1; r < rank_count; ++r) {
        auto scope = gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        hipStream_t peer_stream = direct_peer_hidden ? peer_backbone_stream_ : proposal_streams_[r];
        const bf16_t* peer_src = direct_peer_hidden
            ? peer_backbone_hidden_
            : peer_hidden_[r].data<bf16_t>();
        if (!direct_peer_hidden) {
            hipError_t err = hipStreamWaitEvent(peer_stream, hidden_sent_[r], 0);
            if (err != hipSuccess) {
                return Status::hip_error("tp proposal hidden wait", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
        const uint32_t valid_local = (config_.vocab_offsets[r] < global_vocab_)
            ? std::min(config_.local_vocab, global_vocab_ - config_.vocab_offsets[r])
            : 0u;
        Status st = proposal_shard_compute(*config_.heads[r], shards_[r],
                                           peer_src, hidden_stride,
                                           rows, config_.vocab_offsets[r], peer_stream,
                                           want_normalizers, allow_head_screen, valid_local);
        if (!st.ok()) return st;
        st = launch_copy(ranked_ids_.data<int32_t>() + r * ranked_stride_,
                    shards_[r].topk_ids.data<int32_t>(), candidate_bytes, peer_stream);
        if (!st.ok()) return st;
        st = launch_copy(ranked_logits_.data<float>() + r * ranked_stride_,
                    shards_[r].topk_logits.data<float>(), candidate_bytes, peer_stream);
        if (!st.ok()) return st;
        if (want_normalizers) {
            st = launch_copy(ranked_stats_.data<float>() + r * stats_stride_,
                        shards_[r].stats.data<float>(), stat_bytes, peer_stream);
            if (!st.ok()) return st;
        }
        hipError_t err = hipEventRecord(peer_done_[r], peer_stream);
        if (err != hipSuccess) {
            return Status::hip_error("tp proposal peer event", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    auto scope = gpu::ScopedDevice::create(devices_[0]);
    if (!scope.ok()) return scope.status();
    const uint32_t valid_local0 = (config_.vocab_offsets[0] < global_vocab_)
        ? std::min(config_.local_vocab, global_vocab_ - config_.vocab_offsets[0])
        : 0u;
    Status st = proposal_shard_compute(*config_.heads[0], shards_[0], hidden,
                                       hidden_stride, rows, config_.vocab_offsets[0],
                                       stream, want_normalizers, allow_head_screen, valid_local0);
    if (!st.ok()) return st;
    hipError_t err = hipMemcpyAsync(ranked_ids_.data<int32_t>(),
                                    shards_[0].topk_ids.data<int32_t>(),
                                    candidate_bytes, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp proposal leader id copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    err = hipMemcpyAsync(ranked_logits_.data<float>(),
                         shards_[0].topk_logits.data<float>(), candidate_bytes,
                         hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp proposal leader logit copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (want_normalizers) {
        err = hipMemcpyAsync(ranked_stats_.data<float>(), shards_[0].stats.data<float>(),
                             stat_bytes, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("tp proposal leader stat copy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    for (std::size_t r = 1; r < rank_count; ++r) {
        const hipError_t werr = hipStreamWaitEvent(stream, peer_done_[r], 0);
        if (werr != hipSuccess) {
            return Status::hip_error("tp proposal peer wait", hipGetErrorString(werr),
                                     __FILE__, __LINE__);
        }
    }
    st = proposal_merge_candidates(
        ranked_ids_.data<int32_t>(), ranked_logits_.data<float>(),
        static_cast<uint32_t>(rank_count), ranked_stride_, rows, config_.top_k,
        topk_ids, topk_logits, stream);
    if (!st.ok()) return st;
    if (!want_normalizers) return Status::make_ok();
    return proposal_combine_denominators(
        ranked_stats_.data<float>(), static_cast<uint32_t>(rank_count), stats_stride_,
        rows, normalizers, stream);
}

}  // namespace shelf::runtime::dflash2
