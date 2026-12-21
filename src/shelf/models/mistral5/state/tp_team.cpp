#include <shelf/models/mistral5/state/tp_team.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace shelf::mistral5 {

namespace {

float host_bf16_to_f32(bf16_t v) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

bf16_t host_f32_to_bf16(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(float));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7FFFu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

}

TpTeam::TpTeam(Residency& residency)
    : residency_(&residency),
      tp_size_(residency.tp_size) {
    engine::tp::P2pRingConfig cfg{};
    cfg.devices.clear();
    cfg.devices.reserve(tp_size_);
    for (std::uint32_t r = 0u; r < tp_size_ && r < residency.ranks.size(); ++r) {
        cfg.devices.push_back(residency.ranks[r].device_id);
    }
    if (cfg.devices.empty()) {
        cfg.devices.assign(tp_size_ > 0u ? tp_size_ : 1u, 0);
    }
    cfg.ring_slots = kMistral5P2pRingSlots;
    cfg.max_barriers = kMistral5P2pMaxBarriers;
    cfg.bind_hip_device = !residency.ranks.empty();
    (void)ring_group_.init(cfg);
    if (residency.p2p_enabled && residency.abort_host != nullptr) {
        ring_group_.bind_abort_word(&residency.abort_host->flag);
    }
}

TpTeam::~TpTeam() {
    (void)ring_group_.shutdown();
}

void TpTeam::reset_p2p_cursors(std::uint32_t rank, std::uint32_t rows, bool mtp) noexcept {
    if (rank < tp_size_ && rank < kMaxTpRanks) {
        p2p_wait_[rank] = {residency_->ranks[rank].barrier_timeout_ticks, rows, 0u, 0u, 0u, mtp};
        ring_group_.reset_cursors(rank);
    }
}

void TpTeam::abort_p2p_barriers() noexcept {
    if (residency_ != nullptr && residency_->p2p_enabled && residency_->abort_host != nullptr) {
        ring_group_.abort();
    }
}

bool TpTeam::p2p_aborted() const noexcept {
    if (residency_ == nullptr || !residency_->p2p_enabled || residency_->abort_host == nullptr) {
        return false;
    }
    return ring_group_.is_aborted();
}

Status TpTeam::finish_p2p_chunk(std::uint32_t rank) {
    if (!residency_->p2p_enabled) {
        return Status::make_ok();
    }
    return launch_p2p_barrier(rank, (1u << tp_size_) - 1u);
}

bool TpTeam::host_barrier_wait() {
    return ring_group_.host_barrier_wait();
}

std::uint32_t TpTeam::next_ring_slot(std::uint32_t rank) noexcept {
    return ring_group_.next_ring_slot(rank);
}

Status TpTeam::run(const std::function<Status(std::uint32_t)>& fn) {
    const auto aborted = [&] {
        if (!p2p_aborted()) {
            return false;
        }
        const auto flag = ring_group_.abort_flag_value();
        if (!timeout_reported_ && flag >= 2u && flag - 2u < kMaxTpRanks * kMistral5MaxBatchRows) {
            const auto slot = flag - 2u;
            const auto& rec = residency_->abort_host->records[slot];
            std::fprintf(
                stderr,
                "mistral5: P2P barrier timed out rank=%u peer=%u b_id=%u "
                "expected_epoch=%u observed_flag=%u cursor=%u rows=%u phase=%s layer=%u "
                "cta=%u site=p2p_fused.hip:%u\n",
                slot / kMistral5MaxBatchRows, rec.peer, rec.barrier, rec.expected,
                rec.observed, rec.wait.cursor, rec.wait.rows, rec.wait.mtp ? "mtp" : "target",
                rec.wait.layer, slot % kMistral5MaxBatchRows, rec.wait.site);
            timeout_reported_ = true;
        }
        return true;
    };
    if (aborted()) {
        return Status::invalid_state("mistral5: P2P team aborted", __FILE__, __LINE__);
    }
    Status st = ring_group_.run(fn);
    const bool failed = aborted();
    if (!st.ok()) {
        return st;
    }
    if (failed) {
        return Status::invalid_state("mistral5: P2P barrier timed out", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_reduce_argmax(
    std::uint32_t rank,
    float local_val,
    std::int32_t local_id,
    std::int32_t& out_global_id) {
    if (tp_size_ <= 1u) {
        if (local_id < 0 || !std::isfinite(local_val)) {
            return Status::invalid_argument("mistral5: invalid rank argmax", __FILE__, __LINE__);
        }
        out_global_id = local_id;
        return Status::make_ok();
    }
    argmax_vals_[rank] = local_val;
    argmax_ids_[rank] = local_id;
    if (!ring_group_.host_barrier_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    bool valid = argmax_ids_[0] >= 0 && std::isfinite(argmax_vals_[0]);
    float best_v = argmax_vals_[0];
    std::int32_t best_id = argmax_ids_[0];
    for (std::uint32_t r = 1u; r < tp_size_; ++r) {
        valid = valid && argmax_ids_[r] >= 0 && std::isfinite(argmax_vals_[r]);
        if (argmax_vals_[r] > best_v ||
            (argmax_vals_[r] == best_v && argmax_ids_[r] < best_id)) {
            best_v = argmax_vals_[r];
            best_id = argmax_ids_[r];
        }
    }
    if (!ring_group_.host_barrier_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    if (!valid) {
        return Status::invalid_argument("mistral5: invalid rank argmax", __FILE__, __LINE__);
    }
    out_global_id = best_id;
    return Status::make_ok();
}

bool probe_p2p_reduce(Residency& residency) noexcept {
    const std::uint32_t tp = residency.tp_size;
    if (tp != 2u && tp != 4u) return false;
    if (residency.p2p_comm_bufs.size() < tp || residency.p2p_hier_bufs.size() < tp ||
        residency.p2p_signal_flags.size() < tp || residency.p2p_epoch_counters.size() < tp ||
        residency.ranks.size() < tp) {
        return false;
    }
    constexpr std::uint32_t kProbeCount = 64u;
    if (residency.p2p_comm_slot_elems < kProbeCount) return false;
    for (const auto& rr : residency.ranks) {
        if (static_cast<std::size_t>(rr.ws.max_batch_rows) *
                std::max(residency.config.dim, residency.config.moe.expert_latent_dim) < kProbeCount ||
            !rr.abort_device || !rr.barrier_timeout_ticks) return false;
    }
    std::array<bf16_t, kProbeCount> init_vals{};
    for (std::uint32_t r = 0u; r < tp; ++r) {
        for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
            init_vals[i] = host_f32_to_bf16(static_cast<float>((1u << r) + i % 17u));
        }
        if (residency.p2p_comm_bufs[r] == nullptr || residency.p2p_hier_bufs[r] == nullptr ||
            residency.p2p_signal_flags[r] == nullptr || residency.p2p_epoch_counters[r] == nullptr ||
            residency.ranks[r].ws.tp_reduce_buf == nullptr) {
            return false;
        }
        if (hipSetDevice(residency.ranks[r].device_id) != hipSuccess) return false;
        if (hipMemcpyAsync(
                residency.ranks[r].ws.tp_reduce_buf, init_vals.data(),
                kProbeCount * sizeof(bf16_t), hipMemcpyHostToDevice,
                residency.ranks[r].stream) != hipSuccess ||
            hipStreamSynchronize(residency.ranks[r].stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }

    if (!residency.abort_host) return false;
    const bool saved_p2p = residency.p2p_enabled;
    (void)hipGetLastError();
    residency.p2p_enabled = true;
    try {
        TpTeam probe_team(residency);
        const Status st = probe_team.run([&](std::uint32_t rank) -> Status {
            probe_team.reset_p2p_cursors(rank);
            Status ar = probe_team.all_reduce_bf16(
                rank, residency.ranks[rank].ws.tp_reduce_buf, kProbeCount);
            if (!ar.ok()) return ar;
            const hipError_t sync_err = hipStreamSynchronize(residency.ranks[rank].stream);
            if (sync_err != hipSuccess) {
                return Status::hip_error("mistral5: probe sync failed",
                                         hipGetErrorString(sync_err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        });
        residency.p2p_enabled = saved_p2p;
        if (!st.ok()) {
            (void)hipGetLastError();
            return false;
        }
    } catch (...) {
        residency.p2p_enabled = saved_p2p;
        return false;
    }

    for (std::uint32_t r = 0u; r < tp; ++r) {
        auto& rr = residency.ranks[r];
        if (hipSetDevice(rr.device_id) != hipSuccess) return false;
        std::array<bf16_t, kProbeCount> out_vals{};
        if (hipMemcpyAsync(
                out_vals.data(), rr.ws.tp_reduce_buf,
                kProbeCount * sizeof(bf16_t), hipMemcpyDeviceToHost,
                rr.stream) != hipSuccess ||
            hipStreamSynchronize(rr.stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
            const float expected = static_cast<float>((1u << tp) - 1u + tp * (i % 17u));
            if (host_bf16_to_f32(out_vals[i]) != expected) {
                return false;
            }
        }
    }

    const std::size_t flag_bytes =
        (static_cast<std::size_t>(kMistral5P2pMaxBarriers) * kMaxTpRanks + kMaxTpRanks) *
        sizeof(std::uint32_t);
    const std::size_t ep_bytes = kP2pEpochWords * sizeof(std::uint32_t);
    for (std::uint32_t r = 0u; r < tp; ++r) {
        if (hipSetDevice(residency.ranks[r].device_id) != hipSuccess) return false;
        if (hipMemsetAsync(residency.p2p_signal_flags[r], 0, flag_bytes, residency.ranks[r].stream) != hipSuccess ||
            hipMemsetAsync(residency.p2p_epoch_counters[r], 0, ep_bytes, residency.ranks[r].stream) != hipSuccess ||
            hipStreamSynchronize(residency.ranks[r].stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    return true;
}

}
