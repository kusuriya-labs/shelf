#include <shelf/models/mistral5/state/tp_team.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/models/mistral5/kernels/ops.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

Status sample_rows_top_p_distributed(
    std::span<const TopPDistributedRankView> ranks,
    TpTeam* team,
    std::uint32_t rows,
    std::uint32_t vocab_size,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax,
    std::span<const std::int32_t> precomputed_first_id) {
    auto hip_check_tp = [](hipError_t err, const char* what, const char* file, int line) -> Status {
        if (err == hipSuccess) return Status::make_ok();
        return Status::hip_error(what, hipGetErrorString(err), file, line);
    };
    const std::uint32_t num_ranks = static_cast<std::uint32_t>(ranks.size());
    if (num_ranks == 0u || num_ranks > kMaxTpRanks ||
        rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        vocab_size == 0u || vocab_size > 0x7fffffffu ||
        samplings.size() < rows || sample_indices.size() < rows || out_tokens.size() < rows) {
        return Status::invalid_argument("mistral5: invalid distributed Top-P arguments", __FILE__, __LINE__);
    }
    if (precomputed_lmax.empty() != precomputed_first_id.empty()) {
        return Status::invalid_argument("mistral5: precomputed Top-P lmax and first_id must both be provided", __FILE__, __LINE__);
    }
    const bool use_precomputed = !precomputed_lmax.empty() && !precomputed_first_id.empty();
    if ((!precomputed_lmax.empty() && precomputed_lmax.size() != rows) ||
        (!precomputed_first_id.empty() && precomputed_first_id.size() != rows)) {
        return Status::invalid_argument("mistral5: invalid precomputed Top-P spans", __FILE__, __LINE__);
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const auto& sampling = samplings[r];
        if (!(sampling.temperature > 0.0f) || !std::isfinite(sampling.temperature) ||
            sampling.top_k != 0u || !(sampling.top_p > 0.0f && sampling.top_p < 1.0f) ||
            !std::isfinite(sampling.top_p) || !std::isfinite(sampling.min_p) ||
            sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
            return Status::invalid_argument("mistral5: invalid GPU Top-P sampling config", __FILE__, __LINE__);
        }
    }
    constexpr std::size_t kCollectOutBytes =
        ((kMistral5GpuGumbelMaxRows * sizeof(TopPRowCollectOut)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kValHistOutBytes =
        ((kMistral5GpuGumbelMaxRows * sizeof(TopPRadixValHist)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kIdHistOutBytes =
        ((kMistral5GpuGumbelMaxRows * 256u * sizeof(std::uint32_t)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kRowMaxOutBytes = 1024u;
    constexpr std::size_t kCutoffOutBytes = 1024u;
    std::array<std::uint32_t, kMaxTpRanks> rank_order{};
    for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
        const auto& rv = ranks[rk];
        if (rv.logits == nullptr || rv.local_vocab == 0u ||
            rv.vocab_offset > vocab_size || rv.local_vocab > vocab_size - rv.vocab_offset ||
            rv.scratch == nullptr || rv.scratch_bytes < kMistral5TopPScratchBytes ||
            (reinterpret_cast<std::uintptr_t>(rv.scratch) & 15u) != 0u) {
            return Status::invalid_state("mistral5: invalid distributed Top-P rank workspace", __FILE__, __LINE__);
        }
        rank_order[rk] = rk;
    }
    std::sort(rank_order.begin(), rank_order.begin() + num_ranks,
              [&](std::uint32_t a, std::uint32_t b) noexcept {
                  return ranks[a].vocab_offset < ranks[b].vocab_offset;
              });
    {
        std::uint32_t expected_off = 0u;
        for (std::uint32_t oi = 0u; oi < num_ranks; ++oi) {
            const auto& rv = ranks[rank_order[oi]];
            if (rv.vocab_offset != expected_off) {
                return Status::invalid_state("mistral5: distributed Top-P shards must partition vocab without gaps or overlaps", __FILE__, __LINE__);
            }
            expected_off += rv.local_vocab;
        }
        if (expected_off != vocab_size) {
            return Status::invalid_state("mistral5: distributed Top-P shards do not cover full vocab", __FILE__, __LINE__);
        }
    }

    auto run_ranks = [&](const auto& fn) -> Status {
        if (team != nullptr) {
            return team->run(fn);
        }
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            Status st = hip_check_tp(hipSetDevice(ranks[rk].device_id), "mistral5: Top-P set device", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = fn(rk);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    };

    std::array<float, kMistral5GpuGumbelMaxRows> row_lmax{};
    std::array<std::int32_t, kMistral5GpuGumbelMaxRows> row_first_id{};

    if (use_precomputed) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (!std::isfinite(precomputed_lmax[r]) || precomputed_first_id[r] < 0 ||
                static_cast<std::uint32_t>(precomputed_first_id[r]) >= vocab_size) {
                return Status::invalid_argument("no finite logits available for Top-P sampling", __FILE__, __LINE__);
            }
            row_lmax[r] = precomputed_lmax[r];
            row_first_id[r] = precomputed_first_id[r];
        }
    } else {
        std::array<std::array<RowMaxFirstStatus, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_max{};
        Status st = run_ranks([&](std::uint32_t rk) -> Status {
            const auto& rv = ranks[rk];
            auto* dev_out = static_cast<RowMaxFirstStatus*>(rv.scratch);
            void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kRowMaxOutBytes;
            Status s = hip_check_tp(
                launch_row_max_first_validate_f32(
                    rv.logits, dev_out, rows, rv.local_vocab, rv.vocab_offset,
                    rv.stream, tmp, rv.scratch_bytes - kRowMaxOutBytes),
                "mistral5: Top-P row_max_first_validate", __FILE__, __LINE__);
            if (!s.ok()) return s;
            void* dst = (rv.host_staging != nullptr &&
                         rv.host_staging_bytes >= rows * sizeof(RowMaxFirstStatus))
                ? rv.host_staging
                : static_cast<void*>(rank_max[rk].data());
            s = hip_check_tp(
                hipMemcpyAsync(dst, dev_out, rows * sizeof(RowMaxFirstStatus),
                               hipMemcpyDeviceToHost, rv.stream),
                "mistral5: Top-P D2H row_max_first", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P row_max_first sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            if (dst != static_cast<void*>(rank_max[rk].data())) {
                std::memcpy(rank_max[rk].data(), dst, rows * sizeof(RowMaxFirstStatus));
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        for (std::uint32_t r = 0u; r < rows; ++r) {
            bool any_fin = false;
            float gmax = -3.402823466e+38f;
            std::int32_t gfirst = -1;
            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                const auto& rm = rank_max[rk][r];
                if (rm.status < 0) {
                    return Status::invalid_argument("NaN or positive infinity in logits", __FILE__, __LINE__);
                }
                if (rm.status > 0) {
                    if (!any_fin || rm.max_val > gmax ||
                        (rm.max_val == gmax && rm.first_id < gfirst)) {
                        gmax = rm.max_val;
                        gfirst = rm.first_id;
                        any_fin = true;
                    }
                }
            }
            if (!any_fin || !std::isfinite(gmax) || gfirst < 0) {
                return Status::invalid_argument("no finite logits available for Top-P sampling", __FILE__, __LINE__);
            }
            row_lmax[r] = gmax;
            row_first_id[r] = gfirst;
        }
    }

    TopPCollectBatchParams cparams{};
    for (std::uint32_t r = 0u; r < rows; ++r) {
        cparams.lmax[r] = row_lmax[r];
        cparams.temperature[r] = samplings[r].temperature;
        if (samplings[r].min_p > 0.0f) {
            const float floor = runtime::min_p_logit_delta_floor(
                samplings[r].temperature, samplings[r].min_p);
            cparams.delta_cap[r] = std::nextafter(floor, -std::numeric_limits<float>::infinity());
        } else {
            cparams.delta_cap[r] = -10.0f * samplings[r].temperature;
        }
    }

    std::array<std::vector<TopPRowCollectOut>, kMaxTpRanks> collect_fallback_storage{};
    std::array<const TopPRowCollectOut*, kMaxTpRanks> collect_host{};
    Status st = run_ranks([&](std::uint32_t rk) -> Status {
        const auto& rv = ranks[rk];
        auto* dev_out = static_cast<TopPRowCollectOut*>(rv.scratch);
        void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kCollectOutBytes;
        Status s = hip_check_tp(
            launch_top_p_collect_f32(
                rv.logits, dev_out, rows, rv.local_vocab, rv.vocab_offset,
                cparams, rv.stream, tmp, rv.scratch_bytes - kCollectOutBytes),
            "mistral5: Top-P collect", __FILE__, __LINE__);
        if (!s.ok()) return s;
        const std::size_t copy_bytes = static_cast<std::size_t>(rows) * sizeof(TopPRowCollectOut);
        TopPRowCollectOut* dst = nullptr;
        if (rv.host_staging != nullptr && rv.host_staging_bytes >= copy_bytes) {
            dst = static_cast<TopPRowCollectOut*>(rv.host_staging);
        } else {
            collect_fallback_storage[rk].resize(rows);
            dst = collect_fallback_storage[rk].data();
        }
        collect_host[rk] = dst;
        s = hip_check_tp(
            hipMemcpyAsync(dst, dev_out, copy_bytes, hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H collect", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P collect sync", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    std::vector<std::uint32_t> fallback_rows;
    std::vector<TopPCandidate> merged_cands;
    std::vector<double> cand_weights;

    for (std::uint32_t r = 0u; r < rows; ++r) {
        double z_gpu = 0.0;
        double cm_gpu = 0.0;
        std::uint64_t fin_total = 0u;
        std::uint64_t cand_total = 0u;
        bool any_overflow = false;
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const auto& sum = collect_host[rk][r].summary;
            z_gpu += sum.z_total;
            cm_gpu += sum.cand_mass;
            fin_total += sum.finite_count;
            cand_total += sum.cand_count;
            if (sum.cand_count > kMistral5TopPCandCap) any_overflow = true;
        }
        if (!std::isfinite(z_gpu) || !(z_gpu > 0.0) || fin_total == 0u) {
            return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
        }
        const double top_p_mass_gpu = static_cast<double>(samplings[r].top_p) * z_gpu;
        const bool fast_exact = !any_overflow && cand_total > 0u &&
            (samplings[r].min_p > 0.0f ||
             cand_total == fin_total ||
             cm_gpu > top_p_mass_gpu * (1.0 + 1e-12));
        if (!fast_exact) {
            fallback_rows.push_back(r);
            continue;
        }

        merged_cands.clear();
        merged_cands.reserve(static_cast<std::size_t>(cand_total));
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const auto& row_out = collect_host[rk][r];
            const std::uint32_t cnt = row_out.summary.cand_count;
            merged_cands.insert(merged_cands.end(), row_out.cands, row_out.cands + cnt);
        }
        std::sort(merged_cands.begin(), merged_cands.end(),
                  [](const TopPCandidate& a, const TopPCandidate& b) noexcept {
                      return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
                  });

        const float lmax = row_lmax[r];
        const float temp = samplings[r].temperature;
        const float min_p = samplings[r].min_p;
        const double inv_temp = 1.0 / static_cast<double>(temp);
        cand_weights.resize(merged_cands.size());
        double cand_mass_host = 0.0;
        for (std::size_t i = 0u; i < merged_cands.size(); ++i) {
            const double w = std::exp(static_cast<double>(merged_cands[i].logit - lmax) * inv_temp);
            cand_weights[i] = w;
            cand_mass_host += w;
        }
        const double tail_z = (cand_total == fin_total) ? 0.0 : std::max(0.0, z_gpu - cm_gpu);
        const double z_total = cand_mass_host + tail_z;
        if (!std::isfinite(z_total) || !(z_total > 0.0)) {
            fallback_rows.push_back(r);
            continue;
        }
        const double top_p_mass = static_cast<double>(samplings[r].top_p) * z_total;
        const double tail_count = (cand_total == fin_total)
            ? 0.0
            : static_cast<double>(fin_total - cand_total);
        const double z_err = (cand_total == fin_total)
            ? 0.0
            : (z_gpu * 1e-13 + std::min(tail_z * 1e-5, tail_count * 2e-20) + tail_count * 1e-24);
        const double mass_tol = static_cast<double>(samplings[r].top_p) * z_err;
        if (cand_total < fin_total && min_p == 0.0f &&
            !(cand_mass_host > top_p_mass + mass_tol)) {
            fallback_rows.push_back(r);
            continue;
        }

        double prefix = 0.0;
        float best_score = -std::numeric_limits<float>::infinity();
        std::int32_t best_tok = -1;
        bool near_boundary = false;
        for (std::size_t i = 0u; i < merged_cands.size(); ++i) {
            const double w = cand_weights[i];
            const bool passes_min_p = min_p == 0.0f || static_cast<float>(w) >= min_p;
            if (i > 0u && passes_min_p && mass_tol > 0.0 &&
                std::abs(prefix - top_p_mass) <= mass_tol) {
                near_boundary = true;
                break;
            }
            const bool take = (i == 0u) || ((prefix < top_p_mass) && passes_min_p);
            if (take) {
                const std::int32_t tok = merged_cands[i].id;
                const float u = ::shelf::kernel::sampling_uniform(
                    samplings[r].seed, sample_indices[r], 0u,
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)));
                const float score = ((merged_cands[i].logit - lmax) / temp) +
                    ::shelf::kernel::sampling_gumbel(u);
                if (best_tok < 0 || score > best_score || (score == best_score && tok < best_tok)) {
                    best_score = score;
                    best_tok = tok;
                }
            }
            prefix += w;
        }
        if (near_boundary) {
            fallback_rows.push_back(r);
            continue;
        }
        if (best_tok < 0 || static_cast<std::uint32_t>(best_tok) >= vocab_size) {
            return Status::invalid_state("mistral5: GPU Top-P fast sampling selected no token", __FILE__, __LINE__);
        }
        out_tokens[r] = best_tok;
    }

    if (fallback_rows.empty()) {
        return Status::make_ok();
    }

    const std::uint32_t F = static_cast<std::uint32_t>(fallback_rows.size());
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_val_prefix{};
    std::array<double, kMistral5GpuGumbelMaxRows> fb_remaining{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_equal_count{};
    std::array<std::array<std::uint32_t, kMaxTpRanks>, kMistral5GpuGumbelMaxRows> fb_rank_eq_cnt{};
    std::array<bool, kMistral5GpuGumbelMaxRows> fb_val_done{};
    for (std::uint32_t f = 0u; f < F; ++f) {
        fb_remaining[f] = 0.0;
    }

    std::array<std::array<TopPRadixValHist, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_val_hists{};
    for (std::uint32_t pass = 0u; pass < 8u; ++pass) {
        std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> active_fb{};
        std::uint32_t active_n = 0u;
        TopPRadixValBatchParams vparams{};
        vparams.pass = pass;
        for (std::uint32_t f = 0u; f < F; ++f) {
            if (fb_val_done[f]) continue;
            const std::uint32_t r = fallback_rows[f];
            active_fb[active_n] = f;
            vparams.row_map[active_n] = r;
            vparams.lmax[active_n] = row_lmax[r];
            vparams.temperature[active_n] = samplings[r].temperature;
            vparams.val_prefix[active_n] = fb_val_prefix[f];
            ++active_n;
        }
        if (active_n == 0u) break;

        st = run_ranks([&](std::uint32_t rk) -> Status {
            const auto& rv = ranks[rk];
            auto* dev_out = static_cast<TopPRadixValHist*>(rv.scratch);
            void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kValHistOutBytes;
            Status s = hip_check_tp(
                launch_top_p_radix_val_hist_f32(
                    rv.logits, dev_out, active_n, rv.local_vocab, vparams,
                    rv.stream, tmp, rv.scratch_bytes - kValHistOutBytes),
                "mistral5: Top-P radix val hist", __FILE__, __LINE__);
            if (!s.ok()) return s;
            const std::size_t bytes = static_cast<std::size_t>(active_n) * sizeof(TopPRadixValHist);
            void* dst = (rv.host_staging != nullptr && rv.host_staging_bytes >= bytes)
                ? rv.host_staging
                : static_cast<void*>(rank_val_hists[rk].data());
            s = hip_check_tp(
                hipMemcpyAsync(dst, dev_out, bytes, hipMemcpyDeviceToHost, rv.stream),
                "mistral5: Top-P D2H val hist", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P val hist sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            if (dst != static_cast<void*>(rank_val_hists[rk].data())) {
                std::memcpy(rank_val_hists[rk].data(), dst, bytes);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        const std::uint32_t shift = 28u - pass * 4u;
        for (std::uint32_t ai = 0u; ai < active_n; ++ai) {
            const std::uint32_t f = active_fb[ai];
            double bin_mass[16]{};
            std::uint32_t bin_cnt[16]{};
            std::uint32_t bin_min[16]{};
            std::uint32_t bin_max[16]{};
            for (std::uint32_t b = 0u; b < 16u; ++b) {
                bin_min[b] = 0xffffffffu;
                bin_max[b] = 0u;
                for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                    const auto& h = rank_val_hists[rk][ai];
                    if (h.cnt[b] > 0u) {
                        bin_mass[b] += h.mass[b];
                        bin_cnt[b] += h.cnt[b];
                        if (h.min_key[b] < bin_min[b]) bin_min[b] = h.min_key[b];
                        if (h.max_key[b] > bin_max[b]) bin_max[b] = h.max_key[b];
                    }
                }
            }
            if (pass == 0u) {
                double z_exact = 0.0;
                for (std::uint32_t b = 0u; b < 16u; ++b) z_exact += bin_mass[b];
                if (!std::isfinite(z_exact) || !(z_exact > 0.0)) {
                    return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
                }
                fb_remaining[f] = static_cast<double>(samplings[fallback_rows[f]].top_p) * z_exact;
            }
            double acc = 0.0;
            double before = 0.0;
            int selected = -1;
            for (int d = 15; d >= 0; --d) {
                const double m = bin_mass[d];
                if (!(m > 0.0)) continue;
                selected = d;
                before = acc;
                acc += m;
                if (acc >= fb_remaining[f]) break;
            }
            if (selected < 0) {
                return Status::invalid_state("mistral5: Top-P value radix failed", __FILE__, __LINE__);
            }
            fb_remaining[f] -= before;
            if (bin_min[selected] == bin_max[selected]) {
                fb_val_prefix[f] = bin_min[selected];
                fb_equal_count[f] = bin_cnt[selected];
                for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                    fb_rank_eq_cnt[f][rk] = rank_val_hists[rk][ai].cnt[selected];
                }
                fb_val_done[f] = true;
            } else {
                fb_val_prefix[f] |= static_cast<std::uint32_t>(selected) << shift;
                if (pass == 7u) {
                    fb_equal_count[f] = bin_cnt[selected];
                    for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                        fb_rank_eq_cnt[f][rk] = rank_val_hists[rk][ai].cnt[selected];
                    }
                    fb_val_done[f] = true;
                }
            }
        }
    }

    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_prefix{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_needed{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_target_rank{};
    std::array<bool, kMistral5GpuGumbelMaxRows> fb_id_done{};
    bool any_id_search = false;

    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        const std::uint32_t eq_cnt = fb_equal_count[f];
        if (eq_cnt == 0u) {
            return Status::invalid_state("mistral5: Top-P empty cutoff bucket", __FILE__, __LINE__);
        }
        const std::uint32_t key = fb_val_prefix[f];
        const std::uint32_t raw_bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
        float cutoff_val = 0.0f;
        std::memcpy(&cutoff_val, &raw_bits, sizeof(float));
        const double inv_temp = 1.0 / static_cast<double>(samplings[r].temperature);
        const double weight = std::exp(static_cast<double>(cutoff_val - row_lmax[r]) * inv_temp);
        std::uint32_t needed = 1u;
        if (fb_remaining[f] > 0.0 && weight > 0.0) {
            const double raw = std::ceil(fb_remaining[f] / weight);
            needed = raw <= 1.0 ? 1u
                : (raw >= static_cast<double>(eq_cnt) ? eq_cnt : static_cast<std::uint32_t>(raw));
        } else if (fb_remaining[f] > 0.0) {
            needed = eq_cnt;
        }
        if (needed >= eq_cnt) {
            fb_id_prefix[f] = vocab_size - 1u;
            fb_id_done[f] = true;
            continue;
        }
        std::uint32_t cum = 0u;
        bool located = false;
        for (std::uint32_t oi = 0u; oi < num_ranks; ++oi) {
            const std::uint32_t rk = rank_order[oi];
            const std::uint32_t rc = fb_rank_eq_cnt[f][rk];
            if (needed <= cum + rc) {
                if (needed == cum + rc) {
                    fb_id_prefix[f] = ranks[rk].vocab_offset + ranks[rk].local_vocab - 1u;
                    fb_id_done[f] = true;
                } else {
                    fb_id_target_rank[f] = rk;
                    fb_id_needed[f] = needed - cum;
                    fb_id_prefix[f] = 0u;
                    fb_id_done[f] = false;
                    any_id_search = true;
                }
                located = true;
                break;
            }
            cum += rc;
        }
        if (!located) {
            return Status::invalid_state("mistral5: Top-P cutoff rank resolution failed", __FILE__, __LINE__);
        }
    }

    if (any_id_search) {
        std::array<std::vector<std::uint32_t>, kMaxTpRanks> rank_id_counts{};
        for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
            const std::uint32_t shift = 24u - pass * 8u;
            if (((vocab_size - 1u) >> shift) == 0u) continue;
            std::array<std::array<std::uint32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_active_fb{};
            std::array<std::uint32_t, kMaxTpRanks> rank_active_n{};
            std::array<TopPRadixIdBatchParams, kMaxTpRanks> rank_iparams{};
            bool any_active = false;
            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                rank_iparams[rk].pass = pass;
            }
            for (std::uint32_t f = 0u; f < F; ++f) {
                if (fb_id_done[f]) continue;
                const std::uint32_t rk = fb_id_target_rank[f];
                const std::uint32_t idx = rank_active_n[rk]++;
                rank_active_fb[rk][idx] = f;
                rank_iparams[rk].row_map[idx] = fallback_rows[f];
                rank_iparams[rk].val_prefix[idx] = fb_val_prefix[f];
                rank_iparams[rk].id_prefix[idx] = fb_id_prefix[f];
                any_active = true;
            }
            if (!any_active) break;

            st = run_ranks([&](std::uint32_t rk) -> Status {
                const std::uint32_t an = rank_active_n[rk];
                if (an == 0u) return Status::make_ok();
                const auto& rv = ranks[rk];
                auto* dev_out = static_cast<std::uint32_t*>(rv.scratch);
                void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kIdHistOutBytes;
                Status s = hip_check_tp(
                    launch_top_p_radix_id_hist_f32(
                        rv.logits, dev_out, an, rv.local_vocab, rv.vocab_offset,
                        rank_iparams[rk], rv.stream, tmp, rv.scratch_bytes - kIdHistOutBytes),
                    "mistral5: Top-P radix id hist", __FILE__, __LINE__);
                if (!s.ok()) return s;
                const std::size_t elems = static_cast<std::size_t>(an) * 256u;
                const std::size_t bytes = elems * sizeof(std::uint32_t);
                rank_id_counts[rk].resize(elems);
                void* dst = (rv.host_staging != nullptr && rv.host_staging_bytes >= bytes)
                    ? rv.host_staging
                    : static_cast<void*>(rank_id_counts[rk].data());
                s = hip_check_tp(
                    hipMemcpyAsync(dst, dev_out, bytes, hipMemcpyDeviceToHost, rv.stream),
                    "mistral5: Top-P D2H id hist", __FILE__, __LINE__);
                if (!s.ok()) return s;
                s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P id hist sync", __FILE__, __LINE__);
                if (!s.ok()) return s;
                if (dst != static_cast<void*>(rank_id_counts[rk].data())) {
                    std::memcpy(rank_id_counts[rk].data(), dst, bytes);
                }
                return Status::make_ok();
            });
            if (!st.ok()) return st;

            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                for (std::uint32_t ai = 0u; ai < rank_active_n[rk]; ++ai) {
                    const std::uint32_t f = rank_active_fb[rk][ai];
                    const std::uint32_t* cnts = rank_id_counts[rk].data() + static_cast<std::size_t>(ai) * 256u;
                    std::uint32_t acc = 0u;
                    int selected = -1;
                    for (std::uint32_t d = 0u; d < 256u; ++d) {
                        if (cnts[d] == 0u) continue;
                        if (acc + cnts[d] >= fb_id_needed[f]) {
                            selected = static_cast<int>(d);
                            break;
                        }
                        acc += cnts[d];
                    }
                    if (selected < 0) {
                        return Status::invalid_state("mistral5: Top-P id radix failed", __FILE__, __LINE__);
                    }
                    fb_id_prefix[f] |= static_cast<std::uint32_t>(selected) << shift;
                    fb_id_needed[f] -= acc;
                }
            }
        }
    }

    TopPCutoffSampleBatchParams sparams{};
    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        sparams.row_map[f] = r;
        sparams.lmax[f] = row_lmax[r];
        sparams.first_id[f] = row_first_id[r];
        sparams.val_prefix[f] = fb_val_prefix[f];
        sparams.id_prefix[f] = fb_id_prefix[f];
        sparams.temperature[f] = samplings[r].temperature;
        sparams.min_delta[f] = samplings[r].min_p > 0.0f
            ? runtime::min_p_logit_delta_floor(samplings[r].temperature, samplings[r].min_p)
            : -std::numeric_limits<float>::infinity();
        sparams.seed[f] = samplings[r].seed;
        sparams.sample_index[f] = sample_indices[r];
    }

    std::array<std::array<float, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_score{};
    std::array<std::array<std::int32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_id{};
    st = run_ranks([&](std::uint32_t rk) -> Status {
        const auto& rv = ranks[rk];
        auto* dev_vals = static_cast<float*>(rv.scratch);
        auto* dev_ids = reinterpret_cast<std::int32_t*>(dev_vals + kMistral5GpuGumbelMaxRows);
        void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kCutoffOutBytes;
        Status s = hip_check_tp(
            launch_top_p_sample_cutoff_f32(
                rv.logits, dev_vals, dev_ids, F, rv.local_vocab, rv.vocab_offset,
                sparams, rv.stream, tmp, rv.scratch_bytes - kCutoffOutBytes),
            "mistral5: Top-P cutoff sample", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check_tp(
            hipMemcpyAsync(rank_score[rk].data(), dev_vals, F * sizeof(float),
                           hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H cutoff score", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check_tp(
            hipMemcpyAsync(rank_id[rk].data(), dev_ids, F * sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H cutoff id", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P cutoff sync", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        float best_s = -3.402823466e+38f;
        std::int32_t best_id = -1;
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const std::int32_t cid = rank_id[rk][f];
            if (cid < 0) continue;
            const float cs = rank_score[rk][f];
            if (best_id < 0 || cs > best_s || (cs == best_s && cid < best_id)) {
                best_s = cs;
                best_id = cid;
            }
        }
        if (best_id < 0 || static_cast<std::uint32_t>(best_id) >= vocab_size) {
            return Status::invalid_state("mistral5: GPU Top-P sampling selected no token", __FILE__, __LINE__);
        }
        out_tokens[r] = best_id;
    }
    return Status::make_ok();
}

}
