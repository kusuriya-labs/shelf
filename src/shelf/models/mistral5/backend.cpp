#include <shelf/models/mistral5/backend.h>

#include <shelf/models/mistral5/kernels/dsa.h>
#include <shelf/models/mistral5/kernels/gdp.h>
#include <shelf/models/mistral5/kernels/moe.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/models/mistral5/kernels/ops.h>
#include <shelf/components/spec/spec_sampling_coupling.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shelf::mistral5 {
namespace {

inline constexpr std::uint32_t kMistral5NgramVerifyMaxRows = kGdpSnapshotSlots + 1u;

std::uint32_t q108_ngram_min_match_len() noexcept {
    static const std::uint32_t ml = []() -> std::uint32_t {
        const char* v = std::getenv("SHELF_MISTRAL5_NGRAM_MIN_ML");
        if (!v || !*v) return 5u;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return (end == v || parsed <= 0L) ? 0u : static_cast<std::uint32_t>(parsed);
    }();
    return ml;
}

std::uint32_t q105_ngram_max_k() noexcept {
    static const std::uint32_t cap = []() -> std::uint32_t {
        const char* v = std::getenv("SHELF_MISTRAL5_NGRAM_MAX_K");
        if (!v || !*v) return kGdpSnapshotSlots;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || parsed < 3L) return kMistral5GraphMaxRows - 1u;
        const std::uint32_t u = static_cast<std::uint32_t>(parsed);
        return std::min<std::uint32_t>(u, kGdpSnapshotSlots);
    }();
    return cap;
}

int q103_mk_offload_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("SHELF_MISTRAL5_MK_OFFLOAD");
        if (!v || !*v) return 3;
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "hot") == 0) return 1;
        if (std::strcmp(v, "cold") == 0) return 2;
        if (std::strcmp(v, "both") == 0 || std::strcmp(v, "1") == 0) return 3;
        return 0;
    }();
    return mode;
}

hipError_t q103_launch_routed_offload(
    const Exl3DeviceExpertPlane& w1, const Exl3DeviceExpertPlane& w2,
    const bf16_t* latent_in, const std::int32_t* topk_ids, const float* topk_weights,
    bf16_t* latent_acc, RankWorkspace& ws, std::uint32_t rows, std::uint32_t topk,
    std::uint32_t LD, std::uint32_t hidden, float clamp, hipStream_t stream,
    std::uint32_t expert_offset, const std::int32_t* slot_map, bool is_cold, bool acc) {
    const int m = q103_mk_offload_mode();
    const bool use_mk = rows >= 2u && rows <= 16u && ((m & (is_cold ? 2 : 1)) != 0);
    if (use_mk) {
        hipError_t e = launch_moe_routed_exl3_mk_offload_forward(
            w1, w2, latent_in, topk_ids, topk_weights, latent_acc, ws, rows, topk, LD, hidden,
            clamp, expert_offset, slot_map, is_cold, acc, stream);
        if (e != hipErrorNotSupported) return e;
    }
    return launch_moe_routed_exl3_forward(
        w1, w2, latent_in, topk_ids, topk_weights, latent_acc, ws, rows, topk, LD, hidden,
        clamp, stream, expert_offset, nullptr, is_cold, slot_map, acc);
}

Status hip_check(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) return Status::make_ok();
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

Status finish_batch(TpTeam& team, RankResidency& rr, bool greedy, Status st) {
    if (!st.ok() || !greedy) return st;
    if (!team.host_barrier_wait()) {
        return Status::invalid_state("mistral5: batch argmax submission aborted", __FILE__, __LINE__);
    }
    st = hip_check(hipMemcpyAsync(&rr.host_batch_argmax, rr.ws.batch_argmax, sizeof(BatchArgmax),
                                  hipMemcpyDeviceToHost, rr.stream),
                   "mistral5: read batch argmax", __FILE__, __LINE__);
    if (!st.ok()) return st;
    return hip_check(hipStreamSynchronize(rr.stream), "mistral5: batch argmax sync", __FILE__, __LINE__);
}

Status merge_rank_argmax(std::uint32_t ranks, std::int32_t& winner, const auto& candidate) {
    winner = -1;
    float best = 0.0f;
    for (std::uint32_t rank = 0; rank < ranks; ++rank) {
        const auto [score, id] = candidate(rank);
        if (id == -1 && score == -std::numeric_limits<float>::infinity()) continue;
        if (!std::isfinite(score) || id < 0) {
            return Status::invalid_argument("mistral5: invalid argmax logits", __FILE__, __LINE__);
        }
        if (winner < 0 || score > best || (score == best && id < winner)) {
            best = score;
            winner = id;
        }
    }
    if (winner < 0) return Status::invalid_argument("mistral5: no finite argmax logits", __FILE__, __LINE__);
    return Status::make_ok();
}

Status merge_batch_argmax(const Residency& res, std::uint32_t row, std::int32_t& winner) {
    return merge_rank_argmax(res.tp_size, winner, [&](std::uint32_t rank) {
        const auto& result = res.ranks[rank].host_batch_argmax;
        return std::pair{result.values[row], result.ids[row]};
    });
}

Status replace_image_rows(RankResidency& rr, const Mistral5Config& cfg, ImageRows images,
                          std::uint32_t base, std::uint32_t rows, const bf16_t* previous = nullptr) {
    static const auto indices = [] {
        std::array<std::int32_t, 65535> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        return ids;
    }();
    auto& ws = rr.ws;
    const auto& mtp = rr.weights.mtp;
    const auto dim = cfg.dim;
    auto pos = images.positions;
    std::size_t i = std::lower_bound(pos.begin(), pos.end(), base) - pos.begin();
    while (i < pos.size() && pos[i] < base + rows) {
        const auto first = i;
        const auto offset = static_cast<std::size_t>(pos[first] - base) * dim;
        do {
            ++i;
        } while (i < pos.size() && pos[i] < base + rows && pos[i] == pos[i - 1] + 1);
        const auto n = static_cast<std::uint32_t>(i - first);
        auto err = hipMemcpyAsync(ws.mixer_in, images.embeddings.data() + first * dim,
                                  static_cast<std::size_t>(n) * dim * sizeof(bf16_t),
                                  hipMemcpyHostToDevice, rr.stream);
        if (err == hipSuccess) {
            err = hipMemcpyAsync(ws.token_ids, indices.data(), n * sizeof(std::int32_t),
                                 hipMemcpyHostToDevice, rr.stream);
        }
        if (err != hipSuccess) return hip_check(err, "mistral5: upload image rows", __FILE__, __LINE__);
        if (previous) {
            err = launch_mtp_embed_rmsnorm_concat_bf16(
                ws.mixer_in, ws.token_ids, previous + offset,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_e.data) : nullptr,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_h.data) : nullptr,
                ws.mtp_concat + 2 * offset, n, dim, cfg.norm_eps, mtp.use_megatron_norm, rr.stream);
        } else {
            err = launch_embed_replicate(ws.mixer_in, ws.token_ids,
                ws.residual_streams + offset * cfg.num_streams(), n, dim, cfg.num_streams(), rr.stream);
        }
        if (err != hipSuccess) return hip_check(err, "mistral5: replace image rows", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

template <typename Submit>
hipGraphExec_t capture_graph(hipStream_t stream, Submit submit) {
    if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    hipGraph_t graph = nullptr;
    bool submitted = false;
    try {
        submitted = submit().ok();
    } catch (...) {
        (void)hipStreamEndCapture(stream, &graph);
        if (graph) (void)hipGraphDestroy(graph);
        throw;
    }
    const auto end = hipStreamEndCapture(stream, &graph);
    hipGraphExec_t exec = nullptr;
    if (submitted && end == hipSuccess && graph &&
        hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) {
        if (exec) (void)hipGraphExecDestroy(exec);
        exec = nullptr;
    }
    if (graph) (void)hipGraphDestroy(graph);
    if (!exec) (void)hipGetLastError();
    return exec;
}

Status upload_step_descriptor(RankResidency& rr, const Mistral5StepDescriptor& desc) {
    auto err = hipEventSynchronize(rr.descriptor_uploaded);
    if (err != hipSuccess) return hip_check(err, "mistral5: wait for step descriptor", __FILE__, __LINE__);
    rr.host_descriptor = desc;
    err = hipMemcpyAsync(rr.ws.step_desc, &rr.host_descriptor, sizeof(desc), hipMemcpyHostToDevice, rr.stream);
    if (err == hipSuccess) err = hipEventRecord(rr.descriptor_uploaded, rr.stream);
    return hip_check(err, "mistral5: upload step descriptor", __FILE__, __LINE__);
}

Status upload_batch_descriptor(RankResidency& rr, const Mistral5BatchDescriptor& desc) {
    auto err = hipEventSynchronize(rr.descriptor_uploaded);
    if (err != hipSuccess) return hip_check(err, "mistral5: wait for batch descriptor", __FILE__, __LINE__);
    rr.host_batch_desc = desc;
    err = hipMemcpyAsync(rr.ws.batch_desc, &rr.host_batch_desc, sizeof(desc), hipMemcpyHostToDevice, rr.stream);
    if (err == hipSuccess) err = hipEventRecord(rr.descriptor_uploaded, rr.stream);
    return hip_check(err, "mistral5: upload batch descriptor", __FILE__, __LINE__);
}

bool mistral5_profile_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("SHELF_MISTRAL5_PROFILE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool mtp_pruning_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("SHELF_MISTRAL5_MTP_PRUNING");
        if (v == nullptr) return true;
        const std::string value(v);
        return value != "0" && value != "off" && value != "false";
    }();
    return enabled;
}

enum class ProfCat : std::uint8_t {
    EmbedWr = 0,
    GdpLinear,
    GdpConv,
    GdpRec,
    GdpOut,
    AttnLinear,
    DsaIdx,
    MqaAttn,
    DenseFfn,
    MoeRouter,
    MoeRouted,
    MoeShared,
    AllReduce,
    LmHead,
    Count
};

struct ChunkProfiler {
    bool active = false;
    hipStream_t stream = nullptr;
    struct Span {
        ProfCat cat;
        hipEvent_t start;
        hipEvent_t stop;
    };
    std::vector<Span> spans;

    ChunkProfiler(bool enable, hipStream_t s) : active(enable), stream(s) {
        if (active) spans.reserve(512u);
    }

    ~ChunkProfiler() {
        for (const auto& sp : spans) {
            if (sp.start) (void)hipEventDestroy(sp.start);
            if (sp.stop) (void)hipEventDestroy(sp.stop);
        }
    }

    std::size_t begin(ProfCat cat) {
        if (!active) return 0u;
        hipEvent_t s = nullptr;
        hipEvent_t e = nullptr;
        if (hipEventCreate(&s) != hipSuccess || hipEventCreate(&e) != hipSuccess) {
            if (s) (void)hipEventDestroy(s);
            if (e) (void)hipEventDestroy(e);
            active = false;
            return 0u;
        }
        (void)hipEventRecord(s, stream);
        spans.push_back(Span{cat, s, e});
        return spans.size() - 1u;
    }

    void end(std::size_t idx) {
        if (!active || idx >= spans.size()) return;
        (void)hipEventRecord(spans[idx].stop, stream);
    }

    void flush(std::uint32_t rows, std::uint32_t base_pos) {
        if (!active || spans.empty()) return;
        if (hipStreamSynchronize(stream) != hipSuccess) return;
        std::array<double, static_cast<std::size_t>(ProfCat::Count)> ms{};
        double total = 0.0;
        for (const auto& sp : spans) {
            float dt = 0.0f;
            if (hipEventElapsedTime(&dt, sp.start, sp.stop) == hipSuccess) {
                ms[static_cast<std::size_t>(sp.cat)] += static_cast<double>(dt);
                total += static_cast<double>(dt);
            }
        }
        std::fprintf(
            stderr,
            "MISTRAL5_PROFILE {\"rows\":%u,\"base_pos\":%u,\"total_ms\":%.3f,"
            "\"embed_wr\":%.3f,\"gdp_linear\":%.3f,\"gdp_conv\":%.3f,\"gdp_rec\":%.3f,\"gdp_out\":%.3f,"
            "\"attn_linear\":%.3f,\"dsa_idx\":%.3f,\"mqa_attn\":%.3f,\"dense_ffn\":%.3f,"
            "\"moe_router\":%.3f,\"moe_routed\":%.3f,\"moe_shared\":%.3f,\"allreduce\":%.3f,\"lm_head\":%.3f}\n",
            rows, base_pos, total,
            ms[0], ms[1], ms[2], ms[3], ms[4],
            ms[5], ms[6], ms[7], ms[8],
            ms[9], ms[10], ms[11], ms[12], ms[13]);
    }
};

struct ProfScope {
    ChunkProfiler& prof;
    std::size_t idx = 0u;
    bool armed = false;
    ProfScope(ChunkProfiler& p, ProfCat cat) : prof(p) {
        if (prof.active) {
            idx = prof.begin(cat);
            armed = prof.active;
        }
    }
    ~ProfScope() {
        if (armed) prof.end(idx);
    }
};

}

Status SamplingContext::apply(std::span<float> logits, float penalty,
                              std::span<const std::int32_t> drafts,
                              std::vector<std::uint32_t>& scratch_seen_words) const {
    runtime::LogitProcessRequest req{};
    req.grammar_bitmask = mask;
    req.presence_penalty = penalty;
    req.history_tokens = generated;
    req.draft_prefix_tokens = drafts;
    return runtime::apply_logit_processors_host(logits, req, scratch_seen_words);
}

Status SamplingContext::apply(std::span<float> logits, float penalty,
                              std::span<const std::int32_t> drafts) const {
    std::vector<std::uint32_t> scratch;
    return apply(logits, penalty, drafts, scratch);
}

Result<std::int32_t> sample_logits_cpu(
    std::span<const float> logits,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t sample_index, SamplingContext context) {
    if (logits.size() > 0x7fffffffu) {
        return Status::invalid_argument("mistral5: invalid vocabulary size", __FILE__, __LINE__);
    }
    std::vector<float> scratch;
    if (!context.mask.empty() || sampling.presence_penalty != 0.0f) {
        scratch.assign(logits.begin(), logits.end());
        Status st = context.apply(scratch, sampling.presence_penalty);
        if (!st.ok()) return st;
        logits = scratch;
    }
    std::int32_t token = -1;
    Status st = runtime::sample_gumbel_coupled_host(
        logits.data(), static_cast<std::uint32_t>(logits.size()), sampling, sample_index, token);
    if (!st.ok()) return st;
    return token;
}

Executor::Executor(std::unique_ptr<Residency> residency)
    : residency_(std::move(residency)),
      team_(std::make_unique<TpTeam>(*residency_)),
      graph_cache_(std::make_unique<Mistral5GraphCache>()) {
    configure_mtp(-1, DynKMode::Auto);
}

void Executor::configure_mtp(std::int32_t requested_drafts, DynKMode dyn_k_mode) noexcept {
    if (residency_ == nullptr) {
        resolved_mtp_drafts_ = 0u;
        dyn_k_policy_.enabled = false;
        dyn_k_policy_.max_drafts = 0u;
        return;
    }
    resolved_mtp_drafts_ = resolve_mtp_drafts(
        requested_drafts, residency_->config, residency_->mtp_loaded);
    dyn_k_policy_.enabled = resolve_dyn_k_enabled(dyn_k_mode);
    dyn_k_policy_.max_drafts = resolved_mtp_drafts_;
    dyn_k_policy_.k0_probe_interval = 1u;
}

bool Executor::mtp_enabled() const noexcept {
    return residency_ != nullptr && residency_->mtp_loaded && resolved_mtp_drafts_ > 0u;
}

bool Executor::p2p_aborted() const noexcept {
    return team_ != nullptr && team_->p2p_aborted();
}

bool Executor::mcu_poisoned() const noexcept {
    return mcu_v2_ != nullptr && mcu_v2_->poisoned();
}

Status Executor::check_ready() const {
    if (shut_down_ || residency_ == nullptr) {
        return Status::invalid_state("mistral5: executor is shut down", __FILE__, __LINE__);
    }
    if (mcu_poisoned() || p2p_aborted()) {
        return Status::invalid_state("mistral5: MCU or P2P team aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Executor::~Executor() {
    (void)shutdown();
}

Result<std::unique_ptr<Executor>> Executor::create(std::unique_ptr<Residency> residency) {
    if (residency == nullptr || residency->ranks.empty()) {
        return Status::invalid_argument("mistral5: null residency", __FILE__, __LINE__);
    }
    auto ex = std::unique_ptr<Executor>(new Executor(std::move(residency)));
    const auto& rr0 = ex->residency_->ranks[0];
    const std::uint32_t dcp_world = ex->residency_->dcp_enabled ? ex->residency_->tp_size : 1u;
    Status pst = ex->slot_pool_.init(
        ex->residency_->max_concurrent_requests,
        rr0.state.max_seq_len,
        rr0.dcp.page_size,
        dcp_world,
        rr0.state.total_local_pages);
    if (!pst.ok()) return pst;
    if (ex->residency_->mcu_enabled) {
        auto mr = mcu_v2::Mistral5McuV2Runtime::create(*ex->residency_);
        if (mr.ok()) {
            ex->mcu_v2_ = mr.release();
        } else {
            std::fprintf(stderr, "mistral5: GPU-MCU v2 unavailable (%s); falling back to MCU=0\n",
                         mr.status().message().c_str());
        }
    }
    bool ng_on = true;
    if (const char* ng_env = std::getenv("SHELF_MISTRAL5_NGRAM"); ng_env != nullptr && ng_env[0] != '\0') {
        if (ng_env[0] == '0' || ng_env[0] == 'f' || ng_env[0] == 'F' ||
            ng_env[0] == 'n' || ng_env[0] == 'N' ||
            std::string_view(ng_env) == "off" || std::string_view(ng_env) == "OFF") {
            ng_on = false;
        }
    }
    if (ng_on) {
        ex->ngram_enabled_ = true;
        runtime::OnlineNgramConfig ng_cfg{};
        ng_cfg.enabled = true;
        ex->ngram_matcher_.configure(ng_cfg);
    }
    return ex;
}

bool Executor::mcu_v2_enabled() const noexcept {
    return mcu_v2_ != nullptr && mcu_v2_->available();
}

mcu_v2::M5McuStats Executor::mcu_v2_stats() const noexcept {
    return mcu_v2_ != nullptr ? mcu_v2_->stats() : mcu_v2::M5McuStats{};
}

std::uint32_t Executor::max_concurrent_requests() const noexcept {
    return residency_ != nullptr ? residency_->max_concurrent_requests : 1u;
}

Status Executor::sync_page_tables() {
    if (residency_ == nullptr || !slot_pool_.uses_page_table()) return Status::make_ok();
    bool any_dirty = false;
    for (std::uint32_t r = 0u; r < slot_pool_.dcp_world(); ++r) {
        if (slot_pool_.page_table_dirty(r)) any_dirty = true;
    }
    if (!any_dirty) return Status::make_ok();
    Status st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        if (rr.state.page_table_dev == nullptr) return Status::make_ok();
        const std::uint32_t pool_rank = rr.dcp.enabled ? rr.dcp.dcp_rank : 0u;
        if (!slot_pool_.page_table_dirty(pool_rank)) return Status::make_ok();
        auto err = hipEventSynchronize(rr.descriptor_uploaded);
        if (err != hipSuccess) return hip_check(err, "mistral5: wait pre page_table upload", __FILE__, __LINE__);
        slot_pool_.fill_host_page_table(pool_rank, rr.host_page_table);
        err = hipMemcpyAsync(
            rr.state.page_table_dev, rr.host_page_table.data(),
            rr.host_page_table.size() * sizeof(std::int32_t),
            hipMemcpyHostToDevice, rr.stream);
        if (err == hipSuccess) err = hipEventRecord(rr.descriptor_uploaded, rr.stream);
        return hip_check(err, "mistral5: H2D page_table", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;
    for (std::uint32_t r = 0u; r < slot_pool_.dcp_world(); ++r) {
        slot_pool_.clear_page_table_dirty(r);
    }
    mcu_hip_stream_dirty_ = true;
    return Status::make_ok();
}

Status Executor::reset() {
    if (const Status st = check_ready(); !st.ok()) return st;
    budget_state_.reset();
    mtp_stats_.reset();
    pending_mtp_tokens_.clear();
    mtp_synced_ = false;
    slot_pool_.reset_all();
    mcu_hip_stream_dirty_ = true;
    const auto st = residency_->reset_state();
    if (!st.ok()) return st;
    return graph_cache_->invalidate_and_destroy();
}

std::uint32_t Executor::seq_len() const noexcept {
    if (residency_ == nullptr || residency_->ranks.empty()) return 0u;
    return residency_->ranks[0].state.seq_len;
}

std::uint32_t Executor::mtp_seq_len() const noexcept {
    if (residency_ == nullptr || residency_->ranks.empty()) return 0u;
    return residency_->ranks[0].state.mtp_seq_len;
}

const Mistral5Config& Executor::config() const noexcept {
    return residency_->config;
}

Status Executor::shutdown() noexcept {
    if (shut_down_) return Status::make_ok();
    shut_down_ = true;
    Status first_err = Status::make_ok();
    if (mcu_v2_ != nullptr) {
        const Status mst = mcu_v2_->shutdown();
        if (!mst.ok() && first_err.ok()) first_err = mst;
        if (!mcu_v2_->safe_to_free()) {
            team_.reset();
            (void)residency_.release();
            return first_err;
        }
        mcu_v2_.reset();
    }
    if (graph_cache_ != nullptr) {
        const Status gst = graph_cache_->invalidate_and_destroy();
        if (!gst.ok() && first_err.ok()) first_err = gst;
        graph_cache_.reset();
    }
    slot_pool_.clear_prefix_cache();
    for (std::uint32_t id = 0; id < slot_pool_.max_slots(); ++id) {
        if (slot_pool_.active_slots()) {
            const auto st = slot_pool_.release_slot(id);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
    }
    team_.reset();
    if (residency_ != nullptr) {
        const Status st = residency_->shutdown();
        if (!st.ok() && first_err.ok()) first_err = st;
        residency_.reset();
    }
    return first_err;
}

Status Executor::run_rank_chunk(
    std::uint32_t rank,
    std::uint32_t rows,
    std::uint32_t base_pos,
    bool all_logits,
    bool include_argmax,
    bool capturing,
    const Mistral5StepDescriptor* step_desc,
    bool dcp_sparse_topk,
    bool record_gdp_snapshots,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t slot_id,
    bool compute_logits,
    bool dcp_packed_topk, ImageRows images) {
    const Mistral5Config& cfg = residency_->config;
    RankResidency& rr = residency_->ranks[rank];
    const TpShardPlan& tp = rr.tp;
    RankWorkspace& ws = rr.ws;
    RankStatePool& state = rr.state;
    hipStream_t stream = rr.stream;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t S = cfg.num_streams();
    const std::int32_t* pt = slot_pool_.uses_page_table() ? state.page_table_dev : nullptr;
    const std::uint32_t mlp = state.max_local_pages_per_slot;
    const bool use_mk = residency_->mk_enabled && rows >= 1u && rows <= 4u;
    const bool use_exl3_fused_group = residency_->mk_enabled && rows >= 1u &&
        (rows < 32u || (rows == 32u && batch_desc != nullptr));
    const std::size_t exl3_act_codes_cap = static_cast<std::size_t>(ws.max_batch_rows) * ws.exl3_max_k;
    const std::size_t exl3_act_scales_cap = static_cast<std::size_t>(ws.max_batch_rows) * (ws.exl3_max_k >> 7u);
    const auto use_bf16_fusion = [&](std::uint32_t width) {
        return use_mk && (batch_desc == nullptr || (width >= 768u && width % 256u == 0u));
    };
    const bool use_tp2_p2p_wr =
        residency_->tp_size == 2u && residency_->p2p_enabled &&
        rows >= 1u && (rows > 16u || residency_->mk_enabled) &&
        D <= 4096u && (D % 8u == 0u) && S <= 8u &&
        static_cast<std::uint64_t>(rows) * D <= residency_->p2p_comm_slot_elems;
    team_->reset_p2p_cursors(rank, rows);
    ChunkProfiler prof(!capturing && rank == 0u && mistral5_profile_enabled(), stream);

    auto run_linear_single = [&](const DeviceMatrix& mat, const bf16_t* in, bf16_t* out,
                                 const char* label, bool apply_sqrelu = false) -> Status {
        if (use_exl3_fused_group && mat.format == MatrixStorageFormat::Exl3Int8) {
            const Exl3FusedGroupItem item{&mat, out};
            const hipError_t ferr = launch_exl3_fused_decode_group(
                &item, 1u, in, rows, apply_sqrelu, cfg.squared_relu_tanh_clamp_scale, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, exl3_act_codes_cap, exl3_act_scales_cap);
            if (ferr == hipSuccess) return Status::make_ok();
            if (ferr != hipErrorNotSupported) return hip_check(ferr, label, __FILE__, __LINE__);
        }
        if (use_bf16_fusion(mat.cols) && mat.format == MatrixStorageFormat::Bf16 && !apply_sqrelu) {
            const hipError_t berr = launch_bf16_dual_mixed_linear(
                nullptr, 0u, nullptr,
                static_cast<const bf16_t*>(mat.data), mat.rows, out,
                in, rows, mat.cols, stream);
            if (berr == hipSuccess) return Status::make_ok();
            if (berr != hipErrorNotSupported) return hip_check(berr, label, __FILE__, __LINE__);
        }
        Status ls = hip_check(
            launch_linear_matrix(mat, in, out, false, rows, ws, stream, batch_desc != nullptr),
            label, __FILE__, __LINE__);
        if (!ls.ok()) return ls;
        if (apply_sqrelu) {
            return hip_check(
                launch_clamped_relu2_bf16(
                    out, out, static_cast<std::uint64_t>(rows) * mat.rows,
                    cfg.squared_relu_tanh_clamp_scale, stream),
                label, __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    const std::int32_t* tok_ptr = batch_desc != nullptr
        ? batch_desc->token_ids
        : (step_desc != nullptr ? step_desc->token_ids : ws.token_ids);
    Status st = Status::make_ok();
    {
        ProfScope ps(prof, ProfCat::EmbedWr);
        if (rr.weights.tok_embeddings.format == MatrixStorageFormat::Int8W32) {
            st = hip_check(
                launch_embed_int8_w32_replicate(
                    rr.weights.tok_embeddings.int8_codes,
                    rr.weights.tok_embeddings.int8_scales,
                    tok_ptr, ws.residual_streams, rows, D, S, stream),
                "mistral5: embed_int8_w32_replicate", __FILE__, __LINE__);
        } else {
            st = hip_check(
                launch_embed_replicate(
                    static_cast<const bf16_t*>(rr.weights.tok_embeddings.data),
                    tok_ptr, ws.residual_streams, rows, D, S, stream),
                "mistral5: embed_replicate", __FILE__, __LINE__);
        }
    }
    if (!st.ok()) return st;

    if (!images.positions.empty()) {
        st = replace_image_rows(rr, cfg, images, base_pos, rows);
        if (!st.ok()) return st;
    }

    const auto& blocks = rr.weights.blocks;
    std::size_t moe_block_count = 0u;
    for (const auto& blk : blocks) {
        if (blk.spec.ffn == FfnKind::LatentMoE || blk.spec.ffn == FfnKind::LatentShortcutMoE) {
            ++moe_block_count;
        }
    }
    const std::uint64_t est_wr_barriers =
        (blocks.size() * 2u - moe_block_count) * (rows <= 32u ? static_cast<std::uint64_t>(rows) : 1ull) +
        moe_block_count * 2u * static_cast<std::uint64_t>(rows) + 128ull;
    const bool allow_shared_p2p_overlap =
        use_tp2_p2p_wr && (est_wr_barriers <= kMistral5P2pMaxBarriers);

    auto launch_wr_transition = [&](
        std::size_t next_bi,
        bf16_t* update,
        const bf16_t* extra_update,
        const float* write_logit,
        const float* retention_logit,
        const char* label,
        bool fused_all_reduce = false,
        const P2pSplitToken* pre_pushed_token = nullptr) -> Status {
        ProfScope ps(prof, ProfCat::EmbedWr);
        const float* r1_logit = nullptr;
        const bf16_t* r1_norm = nullptr;
        bf16_t* r1_out = nullptr;
        const float* r2_logit = nullptr;
        const bf16_t* r2_norm = nullptr;
        bf16_t* r2_out = nullptr;
        if (next_bi < blocks.size()) {
            const auto& nb = blocks[next_bi];
            const auto& nspec = nb.spec;
            if (nspec.mixer == MixerKind::Gdp) {
                r1_logit = static_cast<const float*>(nb.gdp.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.gdp.attention_norm.data);
                r1_out = ws.mixer_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            } else if (nspec.mixer == MixerKind::SparseMqa) {
                r1_logit = static_cast<const float*>(nb.attn.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.attn.attention_norm.data);
                r1_out = ws.mixer_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            } else if (nspec.ffn == FfnKind::Dense) {
                r1_logit = static_cast<const float*>(nb.dense_ffn.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.dense_ffn.ffn_norm.data);
                r1_out = ws.ffn_in;
            } else if (nspec.ffn == FfnKind::LatentMoE || nspec.ffn == FfnKind::LatentShortcutMoE) {
                r1_logit = static_cast<const float*>(nb.moe.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.moe.ffn_norm.data);
                r1_out = ws.ffn_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            }
        } else {
            r1_logit = static_cast<const float*>(rr.weights.wide_readout_logit.data);
            r1_norm = static_cast<const bf16_t*>(rr.weights.final_norm.data);
            r1_out = ws.final_hidden;
        }
        if (fused_all_reduce && update != nullptr && use_tp2_p2p_wr &&
            r1_out != nullptr && r1_logit != nullptr && r1_norm != nullptr) {
            return team_->all_reduce_bf16_wr_fused_tp2(
                rank, update, extra_update, ws.residual_streams,
                write_logit, retention_logit, cfg.wide_residual.max_forget,
                r1_logit, r1_norm, r1_out,
                r2_logit, r2_norm, r2_out,
                rows, D, S, cfg.norm_eps, pre_pushed_token);
        }
        if (fused_all_reduce && update != nullptr) {
            Status ar_st = team_->all_reduce_bf16(rank, update, static_cast<std::uint64_t>(rows) * D);
            if (!ar_st.ok()) return ar_st;
        }
        return hip_check(
            launch_wr_write_fused_read_rms(
                ws.residual_streams, update, extra_update, write_logit, retention_logit,
                cfg.wide_residual.max_forget,
                r1_logit, r1_norm, r1_out,
                r2_logit, r2_norm, r2_out,
                rows, D, S, cfg.norm_eps, stream),
            label, __FILE__, __LINE__);
    };

    // S3-A1: Fused initial read (+ shortcut read if block 0 has Shortcut MoE) before block 0.
    st = launch_wr_transition(0u, nullptr, nullptr, nullptr, nullptr, "mistral5: initial wr_read_rms");
    if (!st.ok()) return st;

    auto prefill_split_mode = []() -> int {
        const char* v = std::getenv("SHELF_MISTRAL5_PREFILL_SPLIT");
        if (!v || !*v || std::strcmp(v, "gpu") == 0) return 1;
        if (std::strcmp(v, "hybrid") == 0) return 2;
        if (std::strcmp(v, "cpu") == 0 || std::strcmp(v, "0") == 0) return 0;
        return 1;
    };
    auto decode_split_mode = []() -> int {
        const char* v = std::getenv("SHELF_MISTRAL5_DECODE_SPLIT");
        if (!v || !*v || std::strcmp(v, "gpu") == 0) return 1;
        if (std::strcmp(v, "cpu") == 0 || std::strcmp(v, "0") == 0) return 0;
        return 1;
    };

    auto run_routed_exl3 = [&](const RoutedExpertsDevicePayload& routed, hipStream_t target_stream) -> Status {
        const std::uint32_t LD = cfg.moe.expert_latent_dim;
        const std::int32_t* l_slot_map = routed.slot_map_dev ? routed.slot_map_dev : rr.moe_slot_map_dev;
        if (rr.tp_rank == 0u && (rr.moe_profile_counts_dev != nullptr || rr.moe_stats_dev != nullptr)) {
            Status pst = hip_check(
                launch_moe_record_routing_stats(
                    ws.topk_ids, ws.topk_weights, l_slot_map,
                    rr.moe_profile_counts_dev, rr.moe_stats_dev,
                    routed.moe_layer_ordinal, rows, cfg.moe.num_experts_per_tok,
                    cfg.moe.num_experts, target_stream),
                "mistral5: moe routing stats", __FILE__, __LINE__);
            if (!pst.ok()) return pst;
        }
        const std::size_t assign_total = static_cast<std::size_t>(rows) * cfg.moe.num_experts_per_tok;
        const int pf_mode = (routed.has_cpu_offload && rr.cpu_moe != nullptr && routed.has_cold_host_gpu &&
                             assign_total <= 65535u)
                                ? (rows >= 17u ? prefill_split_mode() : decode_split_mode())
                                : 0;
        if (pf_mode == 1) {
            Status gst = hip_check(
                q103_launch_routed_offload(
                    routed.w1_exl3, routed.w2_exl3,
                    ws.latent_in, ws.topk_ids, ws.topk_weights,
                    ws.latent_acc, ws, rows, cfg.moe.num_experts_per_tok, LD,
                    tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                    target_stream, 0u, l_slot_map, false, false),
                "mistral5: moe routed exl3 hot", __FILE__, __LINE__);
            if (!gst.ok()) return gst;
            return hip_check(
                q103_launch_routed_offload(
                    routed.w1_exl3_cold_host, routed.w2_exl3_cold_host,
                    ws.latent_in, ws.topk_ids, ws.topk_weights,
                    ws.latent_acc, ws, rows, cfg.moe.num_experts_per_tok, LD,
                    tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                    target_stream, routed.cold_expert_offset, l_slot_map, true, true),
                "mistral5: moe routed exl3 cold zero-copy", __FILE__, __LINE__);
        }
        if (routed.has_cpu_offload && rr.cpu_moe != nullptr) {
            const bool split = (pf_mode == 2);
            Status cst = rr.cpu_moe->publish(
                routed.cpu_moe_job, split, rows, cfg.moe.num_experts_per_tok,
                cfg.moe.num_experts, LD, ws.latent_in, LD,
                ws.topk_ids, ws.topk_weights, l_slot_map, target_stream);
            if (!cst.ok()) return cst;
            if (split) {
                Status sst = rr.cpu_moe->split(l_slot_map, cfg.moe.num_experts, target_stream);
                if (!sst.ok()) return sst;
            }
        }
        const bool use_cpu_decode_hot_mk =
            (routed.has_cpu_offload && rr.cpu_moe != nullptr && pf_mode == 0 && rows <= 16u);
        Status gst = hip_check(
            use_cpu_decode_hot_mk
                ? q103_launch_routed_offload(
                      routed.w1_exl3, routed.w2_exl3,
                      ws.latent_in, ws.topk_ids, ws.topk_weights,
                      ws.latent_acc, ws, rows, cfg.moe.num_experts_per_tok, LD,
                      tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                      target_stream, 0u, l_slot_map, false, false)
                : launch_moe_routed_exl3_forward(
                      routed.w1_exl3, routed.w2_exl3,
                      ws.latent_in, ws.topk_ids, ws.topk_weights,
                      ws.latent_acc, ws, rows,
                      cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                      cfg.squared_relu_tanh_clamp_scale, target_stream,
                      0u, nullptr, false, l_slot_map, false),
            "mistral5: moe routed exl3", __FILE__, __LINE__);
        if (!gst.ok()) return gst;
        if (pf_mode == 2) {
            Status cold_gst = hip_check(
                launch_moe_routed_exl3_forward(
                    routed.w1_exl3_cold_host, routed.w2_exl3_cold_host,
                    ws.latent_in, ws.topk_ids, ws.topk_weights,
                    ws.latent_acc, ws, rows,
                    cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                    cfg.squared_relu_tanh_clamp_scale, target_stream,
                    routed.cold_expert_offset, rr.cpu_moe->split_slots(), true, l_slot_map, true),
                "mistral5: moe routed exl3 cold split", __FILE__, __LINE__);
            if (!cold_gst.ok()) return cold_gst;
        }
        if (routed.has_cpu_offload && rr.cpu_moe != nullptr) {
            Status wst = rr.cpu_moe->wait(target_stream);
            if (!wst.ok()) return wst;
            return hip_check(
                launch_add_f32_to_bf16(
                    ws.latent_acc, rr.cpu_moe->output(),
                    static_cast<std::size_t>(rows) * LD, target_stream),
                "mistral5: moe cpu add", __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    auto launch_moe_routed_on = [&](const auto& m, const bf16_t* router_in, hipStream_t target_stream) -> Status {
        const std::uint32_t LD = cfg.moe.expert_latent_dim;
        Status mst = hip_check(
            launch_linear_matrix(m.gate, router_in, ws.router_logits, true, rows, ws, target_stream, batch_desc != nullptr),
            "mistral5: moe gate", __FILE__, __LINE__);
        if (!mst.ok()) return mst;
        mst = hip_check(
            launch_router_sigmoid_topk(
                ws.router_logits,
                cfg.moe.use_load_balancing_bias ? static_cast<const float*>(m.router_biases.data) : nullptr,
                ws.topk_ids, ws.topk_weights, rows,
                cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                cfg.moe.routed_scale, cfg.moe.router_bias_space, target_stream),
            "mistral5: moe router", __FILE__, __LINE__);
        if (!mst.ok()) return mst;
        mst = hip_check(
            launch_linear_matrix(m.down_proj, router_in, ws.latent_in, false, rows, ws, target_stream, batch_desc != nullptr),
            "mistral5: moe down_proj", __FILE__, __LINE__);
        if (!mst.ok()) return mst;
        if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
            return run_routed_exl3(m.routed, target_stream);
        }
        return hip_check(
            launch_moe_routed_mxfp4_forward(
                m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                ws.latent_in, ws.topk_ids, ws.topk_weights,
                ws.latent_acc, ws, rows,
                cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                cfg.squared_relu_tanh_clamp_scale, target_stream),
            "mistral5: moe routed mxfp4", __FILE__, __LINE__);
    };

    auto mat_uses_ws_scratch = [](const DeviceMatrix& mat) noexcept {
        return mat.format == MatrixStorageFormat::Exl3Int8 ||
               mat.format == MatrixStorageFormat::Mxfp8G32;
    };

    for (std::size_t bi = 0u; bi < blocks.size(); ++bi) {
        team_->set_p2p_layer(rank, bi);
        const auto& block = blocks[bi];
        const BlockSpec& spec = block.spec;
        bool shortcut_routed_done = false;
        bool shortcut_routed_joined = false;
        const bool can_overlap_shortcut =
            !residency_->moe_offload_enabled && !capturing && batch_desc == nullptr && rows >= 32u &&
            spec.ffn == FfnKind::LatentShortcutMoE && block.moe.has_shortcut &&
            rr.aux_stream != nullptr && rr.aux_start_ev != nullptr && rr.aux_done_ev != nullptr;
        const bool moe_routed_uses_ws =
            spec.ffn == FfnKind::LatentShortcutMoE &&
            (mat_uses_ws_scratch(block.moe.gate) || mat_uses_ws_scratch(block.moe.down_proj));
        const bool shortcut_defer_join = can_overlap_shortcut && !moe_routed_uses_ws;
        auto start_shortcut_overlap = [&]() -> Status {
            Status sst = hip_check(hipEventRecord(rr.aux_start_ev, stream), "mistral5: shortcut aux_start", __FILE__, __LINE__);
            if (!sst.ok()) return sst;
            sst = hip_check(hipStreamWaitEvent(rr.aux_stream, rr.aux_start_ev, 0u), "mistral5: shortcut aux_wait", __FILE__, __LINE__);
            if (!sst.ok()) return sst;
            sst = launch_moe_routed_on(block.moe, ws.shortcut_in, rr.aux_stream);
            if (!sst.ok()) return sst;
            sst = hip_check(hipEventRecord(rr.aux_done_ev, rr.aux_stream), "mistral5: shortcut aux_done", __FILE__, __LINE__);
            if (!sst.ok()) return sst;
            shortcut_routed_done = true;
            return Status::make_ok();
        };
        auto join_shortcut_overlap = [&]() -> Status {
            if (!shortcut_routed_done || shortcut_routed_joined) return Status::make_ok();
            ProfScope ps(prof, ProfCat::MoeRouted);
            Status sst = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: shortcut join", __FILE__, __LINE__);
            if (!sst.ok()) return sst;
            shortcut_routed_joined = true;
            return Status::make_ok();
        };

        if (spec.mixer == MixerKind::Gdp) {
            const auto& g = block.gdp;
            const std::uint32_t q_dim = tp.local_gdp_qk_heads * cfg.gdp.qk_head_dim;
            const std::uint32_t k_dim = q_dim * cfg.gdp.num_householder;
            const std::uint32_t o_dim = tp.local_gdp_v_heads * cfg.gdp.v_head_dim;
            const std::uint32_t v_dim = o_dim * cfg.gdp.num_householder;

            {
                ProfScope ps(prof, ProfCat::GdpLinear);
                bool gdp_qkvg_done = false;
                if (use_exl3_fused_group && g.wq.format == MatrixStorageFormat::Exl3Int8 &&
                    g.wk.format == MatrixStorageFormat::Exl3Int8 &&
                    g.wv.format == MatrixStorageFormat::Exl3Int8 &&
                    g.wo_gate.format == MatrixStorageFormat::Exl3Int8) {
                    const std::array<Exl3FusedGroupItem, 4u> items{{
                        {&g.wq, ws.gdp_q},
                        {&g.wk, ws.gdp_k},
                        {&g.wv, ws.gdp_v},
                        {&g.wo_gate, ws.gdp_gate},
                    }};
                    const hipError_t ferr = launch_exl3_fused_decode_group(
                        items.data(), 4u, ws.mixer_in, rows, false, 0.0f, stream,
                        ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                        ws.exl3_act_codes, ws.exl3_act_scales, exl3_act_codes_cap, exl3_act_scales_cap);
                    if (ferr == hipSuccess) {
                        gdp_qkvg_done = true;
                    } else if (ferr != hipErrorNotSupported) {
                        return hip_check(ferr, "mistral5: gdp exl3 qkvg", __FILE__, __LINE__);
                    }
                }
                if (!gdp_qkvg_done) {
                    st = hip_check(launch_linear_matrix(g.wq, ws.mixer_in, ws.gdp_q, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp wq", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(g.wk, ws.mixer_in, ws.gdp_k, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp wk", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(g.wv, ws.mixer_in, ws.gdp_v, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp wv", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(g.wo_gate, ws.mixer_in, ws.gdp_gate, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp wo_gate", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
                bool gdp_db_done = false;
                if (use_bf16_fusion(D) && g.w_decay.format == MatrixStorageFormat::Bf16 &&
                    g.w_beta.format == MatrixStorageFormat::Bf16) {
                    const hipError_t ferr = launch_bf16_dual_small_linear(
                        static_cast<const bf16_t*>(g.w_decay.data), g.w_decay.rows, ws.gdp_decay_logits,
                        static_cast<const bf16_t*>(g.w_beta.data), g.w_beta.rows, ws.gdp_beta_logits,
                        ws.mixer_in, rows, D, stream);
                    if (ferr == hipSuccess) {
                        gdp_db_done = true;
                    } else if (ferr != hipErrorNotSupported) {
                        return hip_check(ferr, "mistral5: gdp dual decay+beta", __FILE__, __LINE__);
                    }
                }
                if (!gdp_db_done) {
                    st = hip_check(launch_linear_matrix(g.w_decay, ws.mixer_in, ws.gdp_decay_logits, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp w_decay", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(g.w_beta, ws.mixer_in, ws.gdp_beta_logits, false, rows, ws, stream, batch_desc != nullptr), "mistral5: gdp w_beta", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            }

            if (can_overlap_shortcut && !shortcut_routed_done) {
                st = start_shortcut_overlap();
                if (!st.ok()) return st;
            }

            const std::size_t gi = static_cast<std::size_t>(spec.gdp_state_index);
            const bool has_gdp_snaps = (gi < state.gdp_ssm_snapshots.size()) &&
                                       (state.gdp_ssm_snapshots[gi] != nullptr);
            const bool snap = record_gdp_snapshots && has_gdp_snaps;
            bool gdp_mk_done = false;
            if (batch_desc != nullptr) {
                bf16_t* q_snap = has_gdp_snaps ? state.gdp_q_conv_snapshots[gi] : nullptr;
                bf16_t* k_snap = has_gdp_snaps ? state.gdp_k_conv_snapshots[gi] : nullptr;
                bf16_t* v_snap = has_gdp_snaps ? state.gdp_v_conv_snapshots[gi] : nullptr;
                float* ssm_snap = has_gdp_snaps ? state.gdp_ssm_snapshots[gi] : nullptr;

                if (residency_->mk_enabled) {
                    ProfScope ps(prof, ProfCat::GdpRec);
                    const hipError_t mk_err = launch_gdp_decode_mk_batched(
                        ws.gdp_q, ws.gdp_k, ws.gdp_v,
                        static_cast<const bf16_t*>(g.q_conv1d.data),
                        static_cast<const bf16_t*>(g.k_conv1d.data),
                        static_cast<const bf16_t*>(g.v_conv1d.data),
                        state.gdp_q_conv_states[gi], state.gdp_q_conv_slot_stride,
                        state.gdp_k_conv_states[gi], state.gdp_k_conv_slot_stride,
                        state.gdp_v_conv_states[gi], state.gdp_v_conv_slot_stride,
                        ws.gdp_decay_logits, ws.gdp_beta_logits,
                        static_cast<const float*>(g.a_log.data),
                        static_cast<const float*>(g.dt_bias.data),
                        ws.gdp_gate,
                        static_cast<const bf16_t*>(g.o_norm.data),
                        state.gdp_ssm_states[gi], state.gdp_ssm_slot_stride,
                        ws.gdp_norm_out, batch_desc, num_lanes,
                        tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                        cfg.gdp.num_householder, cfg.gdp.conv_kernel_size,
                        cfg.gdp.decay_lower_bound.has_value(),
                        cfg.gdp.decay_lower_bound.value_or(0.0f),
                        cfg.norm_eps, stream, q_snap, k_snap, v_snap, ssm_snap, snap);
                    if (mk_err == hipSuccess) {
                        gdp_mk_done = true;
                    } else if (mk_err != hipErrorNotSupported) {
                        return hip_check(mk_err, "mistral5: gdp decode mk batched", __FILE__, __LINE__);
                    }
                }
                if (!gdp_mk_done) {
                    {
                        ProfScope ps(prof, ProfCat::GdpConv);
                        st = hip_check(launch_gdp_conv1d_silu_batched(ws.gdp_q, static_cast<const bf16_t*>(g.q_conv1d.data), state.gdp_q_conv_states[gi], state.gdp_q_conv_slot_stride, ws.gdp_q_conv, batch_desc, num_lanes, q_dim, cfg.gdp.conv_kernel_size, stream, q_snap, snap), "mistral5: gdp q_conv batched", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        st = hip_check(launch_gdp_conv1d_silu_batched(ws.gdp_k, static_cast<const bf16_t*>(g.k_conv1d.data), state.gdp_k_conv_states[gi], state.gdp_k_conv_slot_stride, ws.gdp_k_conv, batch_desc, num_lanes, k_dim, cfg.gdp.conv_kernel_size, stream, k_snap, snap), "mistral5: gdp k_conv batched", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        st = hip_check(launch_gdp_conv1d_silu_batched(ws.gdp_v, static_cast<const bf16_t*>(g.v_conv1d.data), state.gdp_v_conv_states[gi], state.gdp_v_conv_slot_stride, ws.gdp_v_conv, batch_desc, num_lanes, v_dim, cfg.gdp.conv_kernel_size, stream, v_snap, snap), "mistral5: gdp v_conv batched", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }

                    {
                        ProfScope ps(prof, ProfCat::GdpRec);
                        const bool use_fused_decode =
                            (cfg.gdp.num_householder == 3u) &&
                            (cfg.gdp.qk_head_dim == 128u) && ((cfg.gdp.v_head_dim % 8u) == 0u) &&
                            ((reinterpret_cast<std::uintptr_t>(state.gdp_ssm_states[gi]) % 16u) == 0u) &&
                            ((state.gdp_ssm_slot_stride * sizeof(float)) % 16u == 0u) &&
                            (ssm_snap == nullptr || (reinterpret_cast<std::uintptr_t>(ssm_snap) % 16u) == 0u);
                        if (use_fused_decode) {
                            st = hip_check(
                                launch_gdp_decode_fused_gates_batched(
                                    ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                                    ws.gdp_decay_logits, ws.gdp_beta_logits,
                                    static_cast<const float*>(g.a_log.data),
                                    static_cast<const float*>(g.dt_bias.data),
                                    state.gdp_ssm_states[gi], state.gdp_ssm_slot_stride, ws.gdp_rec_out,
                                    batch_desc, num_lanes, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                                    cfg.gdp.num_householder,
                                    cfg.gdp.decay_lower_bound.has_value(),
                                    cfg.gdp.decay_lower_bound.value_or(0.0f),
                                    stream, ssm_snap, snap),
                                "mistral5: gdp fused decode batched", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        } else {
                            st = hip_check(
                                launch_gdp_gates(
                                    ws.gdp_decay_logits, ws.gdp_beta_logits,
                                    static_cast<const float*>(g.a_log.data),
                                    static_cast<const float*>(g.dt_bias.data),
                                    ws.gdp_log_decay, ws.gdp_beta,
                                    rows, tp.local_gdp_v_heads, cfg.gdp.num_householder,
                                    cfg.gdp.decay_lower_bound.has_value(),
                                    cfg.gdp.decay_lower_bound.value_or(0.0f),
                                    stream),
                                "mistral5: gdp gates batched", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                            st = hip_check(
                                launch_gdp_recurrence_batched(
                                    ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                                    ws.gdp_log_decay, ws.gdp_beta,
                                    state.gdp_ssm_states[gi], state.gdp_ssm_slot_stride, ws.gdp_rec_out,
                                    batch_desc, num_lanes, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                                    cfg.gdp.num_householder, stream, ssm_snap, snap),
                                "mistral5: gdp recurrence batched", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        }
                    }
                }
            } else {
                const std::size_t s_off_ssm = static_cast<std::size_t>(slot_id) * state.gdp_ssm_slot_stride;
                const std::size_t s_off_q = static_cast<std::size_t>(slot_id) * state.gdp_q_conv_slot_stride;
                const std::size_t s_off_k = static_cast<std::size_t>(slot_id) * state.gdp_k_conv_slot_stride;
                const std::size_t s_off_v = static_cast<std::size_t>(slot_id) * state.gdp_v_conv_slot_stride;
                bf16_t* q_st = state.gdp_q_conv_states[gi] + s_off_q;
                bf16_t* k_st = state.gdp_k_conv_states[gi] + s_off_k;
                bf16_t* v_st = state.gdp_v_conv_states[gi] + s_off_v;
                float* ssm_st = state.gdp_ssm_states[gi] + s_off_ssm;
                bf16_t* q_snap = snap ? (state.gdp_q_conv_snapshots[gi] + s_off_q * kGdpSnapshotSlots) : nullptr;
                bf16_t* k_snap = snap ? (state.gdp_k_conv_snapshots[gi] + s_off_k * kGdpSnapshotSlots) : nullptr;
                bf16_t* v_snap = snap ? (state.gdp_v_conv_snapshots[gi] + s_off_v * kGdpSnapshotSlots) : nullptr;
                float* ssm_snap = snap ? (state.gdp_ssm_snapshots[gi] + s_off_ssm * kGdpSnapshotSlots) : nullptr;

                if (use_mk) {
                    ProfScope ps(prof, ProfCat::GdpRec);
                    const hipError_t mk_err = launch_gdp_decode_mk(
                        ws.gdp_q, ws.gdp_k, ws.gdp_v,
                        static_cast<const bf16_t*>(g.q_conv1d.data),
                        static_cast<const bf16_t*>(g.k_conv1d.data),
                        static_cast<const bf16_t*>(g.v_conv1d.data),
                        q_st, k_st, v_st,
                        ws.gdp_decay_logits, ws.gdp_beta_logits,
                        static_cast<const float*>(g.a_log.data),
                        static_cast<const float*>(g.dt_bias.data),
                        ws.gdp_gate,
                        static_cast<const bf16_t*>(g.o_norm.data),
                        ssm_st, ws.gdp_norm_out,
                        rows, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                        cfg.gdp.num_householder, cfg.gdp.conv_kernel_size,
                        cfg.gdp.decay_lower_bound.has_value(),
                        cfg.gdp.decay_lower_bound.value_or(0.0f),
                        cfg.norm_eps, stream, q_snap, k_snap, v_snap, ssm_snap);
                    if (mk_err == hipSuccess) {
                        gdp_mk_done = true;
                    } else if (mk_err != hipErrorNotSupported) {
                        return hip_check(mk_err, "mistral5: gdp decode mk", __FILE__, __LINE__);
                    }
                }
                if (!gdp_mk_done) {
                    {
                        ProfScope ps(prof, ProfCat::GdpConv);
                        st = hip_check(launch_gdp_conv1d_silu(ws.gdp_q, static_cast<const bf16_t*>(g.q_conv1d.data), q_st, ws.gdp_q_conv, rows, q_dim, cfg.gdp.conv_kernel_size, stream, q_snap), "mistral5: gdp q_conv", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        st = hip_check(launch_gdp_conv1d_silu(ws.gdp_k, static_cast<const bf16_t*>(g.k_conv1d.data), k_st, ws.gdp_k_conv, rows, k_dim, cfg.gdp.conv_kernel_size, stream, k_snap), "mistral5: gdp k_conv", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        st = hip_check(launch_gdp_conv1d_silu(ws.gdp_v, static_cast<const bf16_t*>(g.v_conv1d.data), v_st, ws.gdp_v_conv, rows, v_dim, cfg.gdp.conv_kernel_size, stream, v_snap), "mistral5: gdp v_conv", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }

                    {
                        ProfScope ps(prof, ProfCat::GdpRec);
                        const bool use_fused_decode =
                            (rows <= 16u) && (cfg.gdp.num_householder == 3u) &&
                            (cfg.gdp.qk_head_dim == 128u) && ((cfg.gdp.v_head_dim % 8u) == 0u) &&
                            ((reinterpret_cast<std::uintptr_t>(ssm_st) % 16u) == 0u) &&
                            (ssm_snap == nullptr || (reinterpret_cast<std::uintptr_t>(ssm_snap) % 16u) == 0u);
                        if (use_fused_decode) {
                            st = hip_check(
                                launch_gdp_decode_fused_gates(
                                    ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                                    ws.gdp_decay_logits, ws.gdp_beta_logits,
                                    static_cast<const float*>(g.a_log.data),
                                    static_cast<const float*>(g.dt_bias.data),
                                    ssm_st, ws.gdp_rec_out,
                                    rows, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                                    cfg.gdp.num_householder,
                                    cfg.gdp.decay_lower_bound.has_value(),
                                    cfg.gdp.decay_lower_bound.value_or(0.0f),
                                    stream, ssm_snap),
                                "mistral5: gdp fused decode", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        } else {
                            st = hip_check(
                                launch_gdp_gates(
                                    ws.gdp_decay_logits, ws.gdp_beta_logits,
                                    static_cast<const float*>(g.a_log.data),
                                    static_cast<const float*>(g.dt_bias.data),
                                    ws.gdp_log_decay, ws.gdp_beta,
                                    rows, tp.local_gdp_v_heads, cfg.gdp.num_householder,
                                    cfg.gdp.decay_lower_bound.has_value(),
                                    cfg.gdp.decay_lower_bound.value_or(0.0f),
                                    stream),
                                "mistral5: gdp gates", __FILE__, __LINE__);
                            if (!st.ok()) return st;

                            st = hip_check(
                                launch_gdp_recurrence(
                                    ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                                    ws.gdp_log_decay, ws.gdp_beta,
                                    ssm_st, ws.gdp_rec_out,
                                    rows, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                                    cfg.gdp.num_householder, stream,
                                    ws.gdp_wy_workspace, ws.gdp_wy_workspace_floats, ssm_snap),
                                "mistral5: gdp recurrence", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        }
                    }
                }
            }

            if (!gdp_mk_done) {
                ProfScope ps(prof, ProfCat::GdpOut);
                st = hip_check(
                    launch_gdp_mamba2_gated_rmsnorm(
                        ws.gdp_rec_out, ws.gdp_gate,
                        static_cast<const bf16_t*>(g.o_norm.data),
                        ws.gdp_norm_out, rows, tp.local_gdp_v_heads, cfg.gdp.v_head_dim,
                        cfg.norm_eps, stream),
                    "mistral5: gdp o_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            if (shortcut_routed_done && moe_routed_uses_ws && mat_uses_ws_scratch(g.wo)) {
                st = join_shortcut_overlap();
                if (!st.ok()) return st;
            }

            {
                ProfScope ps(prof, ProfCat::GdpOut);
                st = run_linear_single(g.wo, ws.gdp_norm_out, ws.mixer_out, "mistral5: gdp wo");
                if (!st.ok()) return st;
            }

            if (spec.ffn == FfnKind::Dense) {
                if (use_tp2_p2p_wr) {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    st = team_->all_reduce_bf16_wr_fused_tp2(
                        rank, ws.mixer_out, nullptr, ws.residual_streams,
                        static_cast<const float*>(g.connection.write_logit.data),
                        static_cast<const float*>(g.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                        ws.ffn_in, nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps);
                } else {
                    {
                        ProfScope ps(prof, ProfCat::AllReduce);
                        st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
                        if (!st.ok()) return st;
                    }
                    {
                        ProfScope ps(prof, ProfCat::EmbedWr);
                        st = hip_check(
                            launch_wr_write_fused_read_rms(
                                ws.residual_streams, ws.mixer_out, nullptr,
                                static_cast<const float*>(g.connection.write_logit.data),
                                static_cast<const float*>(g.connection.retention_logit.data),
                                cfg.wide_residual.max_forget,
                                static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                                static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                                ws.ffn_in,
                                nullptr, nullptr, nullptr,
                                rows, D, S, cfg.norm_eps, stream),
                            "mistral5: gdp wr_write+dense_read", __FILE__, __LINE__);
                    }
                }
            } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
                if (use_tp2_p2p_wr) {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    st = team_->all_reduce_bf16_wr_fused_tp2(
                        rank, ws.mixer_out, nullptr, ws.residual_streams,
                        static_cast<const float*>(g.connection.write_logit.data),
                        static_cast<const float*>(g.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.moe.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                        ws.ffn_in, nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps);
                } else {
                    {
                        ProfScope ps(prof, ProfCat::AllReduce);
                        st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
                        if (!st.ok()) return st;
                    }
                    {
                        ProfScope ps(prof, ProfCat::EmbedWr);
                        st = hip_check(
                            launch_wr_write_fused_read_rms(
                                ws.residual_streams, ws.mixer_out, nullptr,
                                static_cast<const float*>(g.connection.write_logit.data),
                                static_cast<const float*>(g.connection.retention_logit.data),
                                cfg.wide_residual.max_forget,
                                static_cast<const float*>(block.moe.connection.read_logit.data),
                                static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                                ws.ffn_in,
                                nullptr, nullptr, nullptr,
                                rows, D, S, cfg.norm_eps, stream),
                            "mistral5: gdp wr_write+moe_read", __FILE__, __LINE__);
                    }
                }
            } else {
                st = launch_wr_transition(
                    bi + 1u, ws.mixer_out, nullptr,
                    static_cast<const float*>(g.connection.write_logit.data),
                    static_cast<const float*>(g.connection.retention_logit.data),
                    "mistral5: gdp wr_write+next_read", true);
            }
            if (!st.ok()) return st;
            if (!shortcut_defer_join) {
                st = join_shortcut_overlap();
                if (!st.ok()) return st;
            }
        } else if (spec.mixer == MixerKind::SparseMqa) {
            const auto& a = block.attn;
            const std::size_t ai = static_cast<std::size_t>(spec.attn_state_index);
            const std::uint32_t dcp_rank = state.dcp.dcp_rank;
            const std::uint32_t dcp_world = state.dcp.dcp_world;
            const std::uint32_t dcp_page = state.dcp.page_size;

            {
                ProfScope ps(prof, ProfCat::AttnLinear);
                bool attn_qkv_done = false;
                if (use_exl3_fused_group && a.wq.format == MatrixStorageFormat::Exl3Int8 &&
                    a.wk.format == MatrixStorageFormat::Exl3Int8 &&
                    a.wv.format == MatrixStorageFormat::Exl3Int8) {
                    const std::array<Exl3FusedGroupItem, 3u> items{{
                        {&a.wq, ws.attn_q},
                        {&a.wk, ws.attn_k},
                        {&a.wv, ws.attn_v},
                    }};
                    const hipError_t ferr = launch_exl3_fused_decode_group(
                        items.data(), 3u, ws.mixer_in, rows, false, 0.0f, stream,
                        ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                        ws.exl3_act_codes, ws.exl3_act_scales, exl3_act_codes_cap, exl3_act_scales_cap);
                    if (ferr == hipSuccess) {
                        attn_qkv_done = true;
                    } else if (ferr != hipErrorNotSupported) {
                        return hip_check(ferr, "mistral5: attn exl3 qkv", __FILE__, __LINE__);
                    }
                }
                if (!attn_qkv_done) {
                    st = hip_check(launch_linear_matrix(a.wq, ws.mixer_in, ws.attn_q, false, rows, ws, stream, batch_desc != nullptr), "mistral5: attn wq", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(a.wk, ws.mixer_in, ws.attn_k, false, rows, ws, stream, batch_desc != nullptr), "mistral5: attn wk", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(a.wv, ws.mixer_in, ws.attn_v, false, rows, ws, stream, batch_desc != nullptr), "mistral5: attn wv", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }

                if (state.kv_format.dtype == kernel::KVCacheDType::ROTG4) {
                    st = hip_check(launch_kv_write_rotg4(
                        ws.attn_k, ws.attn_v,
                        state.mqa_k_rotg4[ai], state.mqa_v_rotg4[ai],
                        state.mqa_k_sink.empty() ? nullptr : state.mqa_k_sink[ai],
                        state.mqa_v_sink.empty() ? nullptr : state.mqa_v_sink[ai],
                        state.kv_format.rotg4, base_pos, rows,
                        tp.local_attn_kv_heads, stream, dcp_rank, dcp_world, dcp_page,
                        step_desc, batch_desc, pt, mlp, slot_id),
                        "mistral5: kv_write_rotg4", __FILE__, __LINE__);
                } else if (state.fp8_kv_cache) {
                    st = hip_check(launch_kv_write_fp8(
                        ws.attn_k, ws.attn_v, state.mqa_kv_fp8[ai], base_pos, rows,
                        tp.local_attn_kv_heads, stream, dcp_rank, dcp_world, dcp_page,
                        step_desc, batch_desc, pt, mlp, slot_id),
                        "mistral5: kv_write_fp8", __FILE__, __LINE__);
                } else {
                    st = hip_check(launch_kv_write_bf16(
                        ws.attn_k, ws.attn_v, state.mqa_k_bf16[ai], state.mqa_v_bf16[ai],
                        base_pos, rows, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, pt, mlp, slot_id),
                        "mistral5: kv_write_bf16", __FILE__, __LINE__);
                }
                if (!st.ok()) return st;
            }

            if (shortcut_defer_join) {
                st = start_shortcut_overlap();
                if (!st.ok()) return st;
            }

            const std::uint32_t topk = std::min(cfg.dsa.topk, state.max_seq_len);
            // Pillar 3.2: Generalized DSA skip for ALL single-slot & continuous-batching paths
            // (TP=1 and DCP TP=2/4) whenever every active row has seq_len <= topk.
            const bool need_topk_select = dcp_sparse_topk;
            bool dcp_use_owned_topk = false;
            if (a.has_indexer) {
                ProfScope ps(prof, ProfCat::DsaIdx);
                const auto& idx = a.indexer;
                st = run_linear_single(idx.wk, ws.mixer_in, ws.dsa_k, "mistral5: dsa wk");
                if (!st.ok()) return st;
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.dsa_k,
                        static_cast<const bf16_t*>(idx.k_norm_weight.data),
                        static_cast<const bf16_t*>(idx.k_norm_bias.data),
                        ws.dsa_k_normed, rows, cfg.dsa.head_dim, cfg.dsa.norm_eps, stream),
                    "mistral5: dsa k_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;

                if (state.fp8_indexer) {
                    st = hip_check(launch_dsa_k_write_fp8(
                        ws.dsa_k_normed, state.dsa_k_fp8[ai], state.dsa_k_fp8_scales[ai],
                        base_pos, rows, cfg.dsa.head_dim, stream, dcp_rank, dcp_world, dcp_page,
                        step_desc, batch_desc, pt, mlp, slot_id),
                        "mistral5: dsa_k_write_fp8", __FILE__, __LINE__);
                } else {
                    st = hip_check(launch_dsa_k_write_bf16(
                        ws.dsa_k_normed, state.dsa_k_bf16[ai], base_pos, rows,
                        cfg.dsa.head_dim, stream, dcp_rank, dcp_world, dcp_page,
                        step_desc, batch_desc, pt, mlp, slot_id),
                        "mistral5: dsa_k_write_bf16", __FILE__, __LINE__);
                }
                if (!st.ok()) return st;

                if (need_topk_select) {
                    st = hip_check(
                        launch_layernorm_bf16(
                            ws.mixer_in,
                            static_cast<const bf16_t*>(idx.q_input_norm_weight.data),
                            static_cast<const bf16_t*>(idx.q_input_norm_bias.data),
                            ws.dsa_q_normed, rows, D, cfg.dsa.norm_eps, stream),
                        "mistral5: dsa q_input_norm", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = run_linear_single(idx.wq_b, ws.dsa_q_normed, ws.dsa_q, "mistral5: dsa wq_b");
                    if (!st.ok()) return st;
                    st = run_linear_single(idx.weights_proj, ws.mixer_in, ws.dsa_weights, "mistral5: dsa weights_proj");
                    if (!st.ok()) return st;

                    if (can_overlap_shortcut && !shortcut_routed_done) {
                        st = start_shortcut_overlap();
                        if (!st.ok()) return st;
                    }

                    const std::size_t dsa_ws_floats =
                        static_cast<std::size_t>(ws.dsa_score_rows) * ws.dsa_score_stride;
                    const bool use_dosa =
                        step_desc == nullptr && batch_desc == nullptr &&
                        plan_dsa_dosa_batch(
                            dsa_ws_floats, rows, base_pos, base_pos + rows, topk,
                            cfg.dsa.n_heads, cfg.dsa.head_dim, state.fp8_indexer,
                            (ws.dsa_q_fp8 != nullptr && ws.dsa_q_wscale != nullptr),
                            dcp_rank, dcp_world, dcp_page).eligible;
                    if (use_dosa) {
                        st = hip_check(
                            launch_dsa_scores_and_topk_dosa(
                                ws.dsa_q, ws.dsa_weights,
                                state.fp8_indexer ? state.dsa_k_fp8[ai] : nullptr,
                                state.fp8_indexer ? state.dsa_k_fp8_scales[ai] : nullptr,
                                state.fp8_indexer ? nullptr : state.dsa_k_bf16[ai],
                                state.fp8_indexer,
                                ws.dsa_scores, dsa_ws_floats,
                                state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices,
                                state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts,
                                state.dcp.enabled ? ws.dcp_local_topk_scores : nullptr,
                                base_pos, rows, base_pos + rows, topk,
                                cfg.dsa.n_heads, cfg.dsa.head_dim, stream,
                                dcp_rank, dcp_world, dcp_page, pt, mlp, slot_id,
                                ws.dsa_q_fp8, ws.dsa_q_wscale,
                                state.max_slots, state.total_local_pages),
                            "mistral5: dsa_dosa", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    } else {
                        const std::uint32_t score_chunk = std::max(1u, ws.dsa_score_rows);
                        for (std::uint32_t r0 = 0u; r0 < rows; r0 += score_chunk) {
                            const std::uint32_t r_cnt = std::min(rows - r0, score_chunk);
                            st = hip_check(
                                launch_dsa_scores(
                                    ws.dsa_q + static_cast<std::size_t>(r0) * cfg.dsa.n_heads * cfg.dsa.head_dim,
                                    ws.dsa_weights + static_cast<std::size_t>(r0) * cfg.dsa.n_heads,
                                    state.fp8_indexer ? state.dsa_k_fp8[ai] : nullptr,
                                    state.fp8_indexer ? state.dsa_k_fp8_scales[ai] : nullptr,
                                    state.fp8_indexer ? nullptr : state.dsa_k_bf16[ai],
                                    state.fp8_indexer,
                                    ws.dsa_scores, base_pos + r0, r_cnt, base_pos + rows,
                                    ws.dsa_score_stride, cfg.dsa.n_heads, cfg.dsa.head_dim, stream,
                                    dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, r0, pt, mlp, slot_id,
                                    ws.dsa_q_fp8, ws.dsa_q_wscale, state.max_slots, state.total_local_pages),
                                "mistral5: dsa_scores", __FILE__, __LINE__);
                            if (!st.ok()) return st;

                            st = hip_check(
                                launch_dsa_topk(
                                    ws.dsa_scores,
                                    (state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices) +
                                        static_cast<std::size_t>(r0) * topk,
                                    (state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts) + r0,
                                    base_pos + r0, r_cnt, ws.dsa_score_stride, topk, stream,
                                    state.dcp.enabled ? (ws.dcp_local_topk_scores + static_cast<std::size_t>(r0) * topk) : nullptr,
                                    dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, r0,
                                    ws.dsa_topk_part_hist, ws.dsa_topk_state,
                                    ws.dsa_topk_cand_idx, ws.dsa_topk_cand_key, ws.dsa_topk_cand_cap),
                                "mistral5: dsa_topk", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        }
                    }
                    if (state.dcp.enabled) {
                        st = team_->all_gather_dcp_topk(
                            rank, ws.dcp_local_topk_scores, ws.dcp_local_topk_pos,
                            ws.dcp_local_topk_counts, ws.dcp_owned_local_slots,
                            ws.dcp_owned_counts, rows, topk, dcp_packed_topk);
                        if (!st.ok()) return st;
                        dcp_use_owned_topk = true;
                    }
                }
            }

            if (can_overlap_shortcut && !shortcut_routed_done) {
                st = start_shortcut_overlap();
                if (!st.ok()) return st;
            }

            {
                ProfScope ps(prof, ProfCat::MqaAttn);
                if (state.dcp.enabled) {
                    st = team_->all_gather_q_bf16(
                        rank, ws.attn_q, ws.dcp_attn_q_full, rows, tp.local_attn_heads, cfg.head_dim);
                    if (!st.ok()) return st;

                    if (state.kv_format.dtype == kernel::KVCacheDType::ROTG4) {
                        st = hip_check(
                            launch_sparse_mqa_attention_rotg4(
                                ws.dcp_attn_q_full,
                                state.mqa_k_rotg4[ai], state.mqa_v_rotg4[ai],
                                state.mqa_k_sink.empty() ? nullptr : state.mqa_k_sink[ai],
                                state.mqa_v_sink.empty() ? nullptr : state.mqa_v_sink[ai],
                                state.kv_format.rotg4,
                                dcp_use_owned_topk ? ws.dcp_owned_local_slots : nullptr,
                                dcp_use_owned_topk ? ws.dcp_owned_counts : nullptr,
                                dcp_use_owned_topk,
                                nullptr, base_pos, rows, topk,
                                cfg.n_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                                ws.dcp_partial_o, ws.dcp_partial_lse, dcp_rank, dcp_world, dcp_page,
                                step_desc, false, batch_desc, pt, mlp, slot_id,
                                ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                            "mistral5: dcp sparse_mqa_attention_rotg4_partial", __FILE__, __LINE__);
                    } else {
                        st = hip_check(
                            launch_sparse_mqa_attention(
                                ws.dcp_attn_q_full,
                                state.fp8_kv_cache ? state.mqa_kv_fp8[ai] : nullptr,
                                state.fp8_kv_cache ? nullptr : state.mqa_k_bf16[ai],
                                state.fp8_kv_cache ? nullptr : state.mqa_v_bf16[ai],
                                state.fp8_kv_cache,
                                dcp_use_owned_topk ? ws.dcp_owned_local_slots : nullptr,
                                dcp_use_owned_topk ? ws.dcp_owned_counts : nullptr,
                                dcp_use_owned_topk,
                                nullptr, base_pos, rows, topk,
                                cfg.n_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                                ws.dcp_partial_o, ws.dcp_partial_lse, dcp_rank, dcp_world, dcp_page,
                                step_desc, false, batch_desc, pt, mlp, slot_id,
                                ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                            "mistral5: dcp sparse_mqa_attention_partial", __FILE__, __LINE__);
                    }
                    if (!st.ok()) return st;

                    st = team_->reduce_scatter_dcp_lse(
                        rank, ws.dcp_partial_o, ws.dcp_partial_lse, ws.attn_out,
                        rows, cfg.n_heads, tp.local_attn_heads, tp.attn_head_offset, cfg.head_dim);
                    if (!st.ok()) return st;
                } else {
                    const bool use_idx = a.has_indexer && need_topk_select;
                    if (state.kv_format.dtype == kernel::KVCacheDType::ROTG4) {
                        st = hip_check(
                            launch_sparse_mqa_attention_rotg4(
                                ws.attn_q,
                                state.mqa_k_rotg4[ai], state.mqa_v_rotg4[ai],
                                state.mqa_k_sink.empty() ? nullptr : state.mqa_k_sink[ai],
                                state.mqa_v_sink.empty() ? nullptr : state.mqa_v_sink[ai],
                                state.kv_format.rotg4,
                                use_idx ? ws.dsa_topk_indices : nullptr,
                                use_idx ? ws.dsa_topk_counts : nullptr,
                                use_idx,
                                ws.attn_out, base_pos, rows, topk,
                                tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                                ws.dcp_partial_o, ws.dcp_partial_lse, 0u, 1u, dcp_page, step_desc,
                                use_replicated_tp2_wmma(cfg, tp), batch_desc, pt, mlp, slot_id,
                                ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                            "mistral5: sparse_mqa_attention_rotg4", __FILE__, __LINE__);
                    } else {
                        st = hip_check(
                            launch_sparse_mqa_attention(
                                ws.attn_q,
                                state.fp8_kv_cache ? state.mqa_kv_fp8[ai] : nullptr,
                                state.fp8_kv_cache ? nullptr : state.mqa_k_bf16[ai],
                                state.fp8_kv_cache ? nullptr : state.mqa_v_bf16[ai],
                                state.fp8_kv_cache,
                                use_idx ? ws.dsa_topk_indices : nullptr,
                                use_idx ? ws.dsa_topk_counts : nullptr,
                                use_idx,
                                ws.attn_out, base_pos, rows, topk,
                                tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                                ws.dcp_partial_o, ws.dcp_partial_lse, 0u, 1u, dcp_page, step_desc,
                                use_replicated_tp2_wmma(cfg, tp), batch_desc, pt, mlp, slot_id,
                                ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                            "mistral5: sparse_mqa_attention", __FILE__, __LINE__);
                    }
                    if (!st.ok()) return st;
                }
            }

            if (shortcut_routed_done && moe_routed_uses_ws && mat_uses_ws_scratch(a.wo)) {
                st = join_shortcut_overlap();
                if (!st.ok()) return st;
            }

            {
                ProfScope ps(prof, ProfCat::AttnLinear);
                st = run_linear_single(a.wo, ws.attn_out, ws.mixer_out, "mistral5: attn wo");
                if (!st.ok()) return st;
            }

            if (spec.ffn == FfnKind::Dense) {
                if (use_tp2_p2p_wr) {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    st = team_->all_reduce_bf16_wr_fused_tp2(
                        rank, ws.mixer_out, nullptr, ws.residual_streams,
                        static_cast<const float*>(a.connection.write_logit.data),
                        static_cast<const float*>(a.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                        ws.ffn_in, nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps);
                } else {
                    {
                        ProfScope ps(prof, ProfCat::AllReduce);
                        st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
                        if (!st.ok()) return st;
                    }
                    {
                        ProfScope ps(prof, ProfCat::EmbedWr);
                        st = hip_check(
                            launch_wr_write_fused_read_rms(
                                ws.residual_streams, ws.mixer_out, nullptr,
                                static_cast<const float*>(a.connection.write_logit.data),
                                static_cast<const float*>(a.connection.retention_logit.data),
                                cfg.wide_residual.max_forget,
                                static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                                static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                                ws.ffn_in,
                                nullptr, nullptr, nullptr,
                                rows, D, S, cfg.norm_eps, stream),
                            "mistral5: attn wr_write+dense_read", __FILE__, __LINE__);
                    }
                }
            } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
                if (use_tp2_p2p_wr) {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    st = team_->all_reduce_bf16_wr_fused_tp2(
                        rank, ws.mixer_out, nullptr, ws.residual_streams,
                        static_cast<const float*>(a.connection.write_logit.data),
                        static_cast<const float*>(a.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.moe.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                        ws.ffn_in, nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps);
                } else {
                    {
                        ProfScope ps(prof, ProfCat::AllReduce);
                        st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
                        if (!st.ok()) return st;
                    }
                    {
                        ProfScope ps(prof, ProfCat::EmbedWr);
                        st = hip_check(
                            launch_wr_write_fused_read_rms(
                                ws.residual_streams, ws.mixer_out, nullptr,
                                static_cast<const float*>(a.connection.write_logit.data),
                                static_cast<const float*>(a.connection.retention_logit.data),
                                cfg.wide_residual.max_forget,
                                static_cast<const float*>(block.moe.connection.read_logit.data),
                                static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                                ws.ffn_in,
                                nullptr, nullptr, nullptr,
                                rows, D, S, cfg.norm_eps, stream),
                            "mistral5: attn wr_write+moe_read", __FILE__, __LINE__);
                    }
                }
            } else {
                st = launch_wr_transition(
                    bi + 1u, ws.mixer_out, nullptr,
                    static_cast<const float*>(a.connection.write_logit.data),
                    static_cast<const float*>(a.connection.retention_logit.data),
                    "mistral5: attn wr_write+next_read", true);
            }
            if (!st.ok()) return st;
            if (!shortcut_defer_join) {
                st = join_shortcut_overlap();
                if (!st.ok()) return st;
            }
        }

        if (spec.ffn == FfnKind::Dense) {
            const auto& f = block.dense_ffn;
            {
                ProfScope ps(prof, ProfCat::DenseFfn);
                st = run_linear_single(f.w1, ws.ffn_in, ws.dense_mid, "mistral5: dense w1", true);
                if (!st.ok()) return st;
                st = run_linear_single(f.w2, ws.dense_mid, ws.ffn_out, "mistral5: dense w2");
                if (!st.ok()) return st;
            }

            st = launch_wr_transition(
                bi + 1u, ws.ffn_out, nullptr,
                static_cast<const float*>(f.connection.write_logit.data),
                static_cast<const float*>(f.connection.retention_logit.data),
                "mistral5: dense wr_write+next_read", true);
            if (!st.ok()) return st;
        } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
            const auto& m = block.moe;
            const std::uint32_t LD = cfg.moe.expert_latent_dim;
            const bool use_split_p2p =
                residency_->mk_enabled && rows >= 1u && rows <= kMistral5MaxBatchRows &&
                !shortcut_routed_done && residency_->tp_size == 2u &&
                residency_->p2p_enabled && LD <= 4096u &&
                static_cast<std::uint64_t>(rows) * LD <= residency_->p2p_comm_slot_elems;
            bool mk_routed_ok = false;

            if (!shortcut_routed_done) {
                const bf16_t* router_in = m.has_shortcut ? ws.shortcut_in : ws.ffn_in;
                {
                    ProfScope ps(prof, ProfCat::MoeRouter);
                    bool fused_gd_done = false;
                    if (use_bf16_fusion(m.gate.cols) && m.gate.format == MatrixStorageFormat::Bf16 &&
                        m.down_proj.format == MatrixStorageFormat::Bf16 &&
                        m.gate.cols == m.down_proj.cols) {
                        const hipError_t gerr = launch_bf16_dual_mixed_linear(
                            static_cast<const bf16_t*>(m.gate.data), m.gate.rows, ws.router_logits,
                            static_cast<const bf16_t*>(m.down_proj.data), m.down_proj.rows, ws.latent_in,
                            router_in, rows, m.gate.cols, stream);
                        if (gerr == hipSuccess) {
                            fused_gd_done = true;
                        } else if (gerr != hipErrorNotSupported) {
                            return hip_check(gerr, "mistral5: moe gate+down_proj", __FILE__, __LINE__);
                        }
                    }
                    if (!fused_gd_done) {
                        st = hip_check(launch_linear_matrix(m.gate, router_in, ws.router_logits, true, rows, ws, stream, batch_desc != nullptr), "mistral5: moe gate", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }

                    st = hip_check(
                        launch_router_sigmoid_topk(
                            ws.router_logits,
                            cfg.moe.use_load_balancing_bias ? static_cast<const float*>(m.router_biases.data) : nullptr,
                            ws.topk_ids, ws.topk_weights, rows,
                            cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                            cfg.moe.routed_scale, cfg.moe.router_bias_space, stream),
                        "mistral5: moe router", __FILE__, __LINE__);
                    if (!st.ok()) return st;

                    if (!fused_gd_done) {
                        st = run_linear_single(m.down_proj, router_in, ws.latent_in, "mistral5: moe down_proj");
                        if (!st.ok()) return st;
                    }
                }

                const bool use_moe_exl3_mk =
                    residency_->mk_enabled && rows >= 1u && rows <= 16u &&
                    m.routed.format == RoutedExpertFormat::Exl3Int8;
                if (use_moe_exl3_mk || use_mk) {
                    ProfScope ps(prof, ProfCat::MoeRouted);
                    const hipError_t mk_err = (m.routed.format == RoutedExpertFormat::Exl3Int8)
                        ? launch_moe_routed_exl3_mk_forward(
                              m.routed.w1_exl3, m.routed.w2_exl3,
                              ws.latent_in, ws.topk_ids, ws.topk_weights,
                              ws.latent_acc, ws, rows,
                              cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                              cfg.squared_relu_tanh_clamp_scale, use_split_p2p, stream)
                        : launch_moe_routed_mxfp4_mk_forward(
                              m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                              ws.latent_in, ws.topk_ids, ws.topk_weights,
                              ws.latent_acc, ws, rows,
                              cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                              cfg.squared_relu_tanh_clamp_scale, use_split_p2p, stream);
                    if (mk_err == hipSuccess) {
                        mk_routed_ok = true;
                    } else if (mk_err != hipErrorNotSupported) {
                        return hip_check(mk_err, "mistral5: moe routed mk", __FILE__, __LINE__);
                    }
                }
            }

            if (use_split_p2p) {
                P2pSplitToken split_tok{};
                if (mk_routed_ok) {
                    st = team_->p2p_push_moe_combine_tp2(
                        rank, ws.moe_w2_out, ws.topk_weights, ws.latent_acc,
                        rows, cfg.moe.num_experts_per_tok, LD, split_tok);
                    if (!st.ok()) return st;
                } else {
                    {
                        ProfScope ps(prof, ProfCat::MoeRouted);
                        if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                            st = run_routed_exl3(m.routed, stream);
                        } else {
                            st = hip_check(
                                launch_moe_routed_mxfp4_forward(
                                    m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                                    ws.latent_in, ws.topk_ids, ws.topk_weights,
                                    ws.latent_acc, ws, rows,
                                    cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                                    cfg.squared_relu_tanh_clamp_scale, stream),
                                "mistral5: moe routed mxfp4", __FILE__, __LINE__);
                        }
                        if (!st.ok()) return st;
                    }
                    st = team_->p2p_push_bf16_tp2(
                        rank, ws.latent_acc, static_cast<std::uint64_t>(rows) * LD, split_tok, rows);
                    if (!st.ok()) return st;
                }

                {
                    ProfScope ps(prof, ProfCat::MoeShared);
                    st = run_linear_single(m.shared_w1, ws.ffn_in, ws.shared_mid, "mistral5: shared w1", true);
                    if (!st.ok()) return st;
                    st = run_linear_single(m.shared_w2, ws.shared_mid, ws.shared_out, "mistral5: shared w2");
                    if (!st.ok()) return st;
                }

                P2pSplitToken shared_tok{};
                {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    const bf16_t* norm_w = cfg.moe.expert_latent_rms_norm
                        ? static_cast<const bf16_t*>(m.latent_norm.data)
                        : nullptr;
                    bf16_t* norm_dst = cfg.moe.expert_latent_rms_norm ? ws.latent_normed : nullptr;
                    st = team_->p2p_acquire_reduce_rmsnorm_tp2(
                        rank, split_tok, ws.latent_acc, norm_w, norm_dst, rows, LD, cfg.norm_eps,
                        allow_shared_p2p_overlap ? ws.shared_out : nullptr,
                        allow_shared_p2p_overlap ? D : 0u,
                        allow_shared_p2p_overlap ? &shared_tok : nullptr);
                    if (!st.ok()) return st;
                }

                {
                    ProfScope ps(prof, ProfCat::MoeShared);
                    const bf16_t* up_in = cfg.moe.expert_latent_rms_norm ? ws.latent_normed : ws.latent_acc;
                    st = run_linear_single(m.up_proj, up_in, ws.routed_out, "mistral5: moe up_proj");
                    if (!st.ok()) return st;
                }

                st = launch_wr_transition(
                    bi + 1u, ws.shared_out, ws.routed_out,
                    static_cast<const float*>(m.connection.write_logit.data),
                    static_cast<const float*>(m.connection.retention_logit.data),
                    "mistral5: moe wr_write+next_read", true,
                    shared_tok.active ? &shared_tok : nullptr);
                if (!st.ok()) return st;
            } else {
                if (!shortcut_routed_done && !mk_routed_ok) {
                    ProfScope ps(prof, ProfCat::MoeRouted);
                    if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                        st = run_routed_exl3(m.routed, stream);
                    } else {
                        st = hip_check(
                            launch_moe_routed_mxfp4_forward(
                                m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                                ws.latent_in, ws.topk_ids, ws.topk_weights,
                                ws.latent_acc, ws, rows,
                                cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                                cfg.squared_relu_tanh_clamp_scale, stream),
                            "mistral5: moe routed mxfp4", __FILE__, __LINE__);
                    }
                    if (!st.ok()) return st;
                }

                const bool deferred_shortcut_join = shortcut_routed_done && !shortcut_routed_joined;
                if (deferred_shortcut_join) {
                    {
                        ProfScope ps(prof, ProfCat::MoeShared);
                        st = run_linear_single(m.shared_w1, ws.ffn_in, ws.shared_mid, "mistral5: shared w1", true);
                        if (!st.ok()) return st;
                        st = run_linear_single(m.shared_w2, ws.shared_mid, ws.shared_out, "mistral5: shared w2");
                        if (!st.ok()) return st;
                    }
                    st = join_shortcut_overlap();
                    if (!st.ok()) return st;
                }

                const bool overlap_shared =
                    !deferred_shortcut_join && !capturing &&
                    (rr.aux_stream != nullptr && rr.aux_start_ev != nullptr && rr.aux_done_ev != nullptr);
                hipStream_t shared_stream = overlap_shared ? rr.aux_stream : stream;
                if (overlap_shared) {
                    st = hip_check(hipEventRecord(rr.aux_start_ev, stream), "mistral5: aux_start record", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(hipStreamWaitEvent(rr.aux_stream, rr.aux_start_ev, 0u), "mistral5: aux_start wait", __FILE__, __LINE__);
                    if (!st.ok()) return st;

                    st = hip_check(launch_linear_matrix(m.shared_w1, ws.ffn_in, ws.shared_mid, false, rows, ws, shared_stream, batch_desc != nullptr), "mistral5: shared w1", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_clamped_relu2_bf16(ws.shared_mid, ws.shared_mid, static_cast<std::uint64_t>(rows) * tp.local_shared_hidden, cfg.squared_relu_tanh_clamp_scale, shared_stream), "mistral5: shared act", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(m.shared_w2, ws.shared_mid, ws.shared_out, false, rows, ws, shared_stream, batch_desc != nullptr), "mistral5: shared w2", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(hipEventRecord(rr.aux_done_ev, shared_stream), "mistral5: aux_done record", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }

                {
                    ProfScope ps(prof, ProfCat::AllReduce);
                    st = team_->all_reduce_bf16(rank, ws.latent_acc, static_cast<std::uint64_t>(rows) * LD);
                    if (!st.ok()) return st;
                }

                {
                    ProfScope ps(prof, ProfCat::MoeShared);
                    const bf16_t* up_in = ws.latent_acc;
                    if (cfg.moe.expert_latent_rms_norm) {
                        st = hip_check(
                            launch_rmsnorm_bf16(
                                ws.latent_acc, static_cast<const bf16_t*>(m.latent_norm.data),
                                ws.latent_normed, rows, LD, cfg.norm_eps, stream),
                            "mistral5: moe latent_norm", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                        up_in = ws.latent_normed;
                    }
                    if (overlap_shared && m.up_proj.format != MatrixStorageFormat::Bf16) {
                        st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: aux_done wait pre-up", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }
                    st = run_linear_single(m.up_proj, up_in, ws.routed_out, "mistral5: moe up_proj");
                    if (!st.ok()) return st;

                    if (overlap_shared) {
                        if (m.up_proj.format == MatrixStorageFormat::Bf16) {
                            st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: aux_done wait", __FILE__, __LINE__);
                            if (!st.ok()) return st;
                        }
                    } else if (!deferred_shortcut_join) {
                        st = run_linear_single(m.shared_w1, ws.ffn_in, ws.shared_mid, "mistral5: shared w1", true);
                        if (!st.ok()) return st;
                        st = run_linear_single(m.shared_w2, ws.shared_mid, ws.shared_out, "mistral5: shared w2");
                        if (!st.ok()) return st;
                    }
                }

                st = launch_wr_transition(
                    bi + 1u, ws.shared_out, ws.routed_out,
                    static_cast<const float*>(m.connection.write_logit.data),
                    static_cast<const float*>(m.connection.retention_logit.data),
                    "mistral5: moe wr_write+next_read", true);
                if (!st.ok()) return st;
            }
        }
    }

    if (compute_logits) {
        ProfScope ps(prof, ProfCat::LmHead);
        const bf16_t* lm_in = all_logits
            ? ws.final_hidden
            : (ws.final_hidden + static_cast<std::size_t>(rows - 1u) * D);
        const std::uint32_t lm_rows = all_logits ? rows : 1u;
        auto* vals = batch_desc ? ws.batch_argmax->values : ws.tp_argmax_vals;
        auto* ids = batch_desc ? ws.batch_argmax->ids : ws.tp_argmax_ids;
        bool lm_fused_done = false;
        if (include_argmax && residency_->mk_enabled && lm_rows >= 1u && lm_rows <= kMistral5MaxBatchRows) {
            const std::size_t scratch_floats =
                static_cast<std::size_t>(ws.logits_max_rows) * tp.local_vocab_size;
            const hipError_t lm_err = launch_lm_head_fused_top2(
                rr.weights.output_weight, lm_in, ws.logits_f32, scratch_floats,
                vals, ids, lm_rows, tp.vocab_offset, false, stream);
            if (lm_err == hipSuccess) {
                lm_fused_done = true;
            } else if (lm_err != hipErrorNotSupported) {
                return hip_check(lm_err, "mistral5: lm_head fused argmax", __FILE__, __LINE__);
            }
        }
        if (!lm_fused_done) {
            const std::size_t red_bytes =
                static_cast<std::size_t>(ws.max_batch_rows) *
                std::max<std::size_t>(D, cfg.moe.expert_latent_dim) * sizeof(bf16_t);
            if (lm_rows <= ws.logits_max_rows) {
                st = hip_check(
                    launch_linear_matrix(rr.weights.output_weight, lm_in, ws.logits_f32, true, lm_rows, ws, stream, batch_desc != nullptr),
                    "mistral5: lm_head", __FILE__, __LINE__);
                if (!st.ok()) return st;
                if (include_argmax) {
                    st = hip_check(
                        launch_argmax_f32(
                            ws.logits_f32, vals, ids,
                            lm_rows, tp.local_vocab_size, tp.vocab_offset, stream,
                            ws.tp_reduce_buf, red_bytes),
                        "mistral5: argmax", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            } else if (include_argmax) {
                const std::uint32_t chunk_cap = std::max(1u, ws.logits_max_rows);
                for (std::uint32_t r0 = 0u; r0 < lm_rows; r0 += chunk_cap) {
                    const std::uint32_t rc = std::min(lm_rows - r0, chunk_cap);
                    st = hip_check(
                        launch_linear_matrix(
                            rr.weights.output_weight, lm_in + static_cast<std::size_t>(r0) * D,
                            ws.logits_f32, true, rc, ws, stream, batch_desc != nullptr),
                        "mistral5: lm_head chunk", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(
                        launch_argmax_f32(
                            ws.logits_f32, vals + r0, ids + r0,
                            rc, tp.local_vocab_size, tp.vocab_offset, stream,
                            ws.tp_reduce_buf, red_bytes),
                        "mistral5: argmax chunk", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            } else {
                return Status::invalid_argument(
                    "mistral5: lm_head rows exceed bounded logits_max_rows", __FILE__, __LINE__);
            }
        }
    }
    if (needs_p2p_chunk_barrier(residency_->tp_size, batch_desc != nullptr, compute_logits && all_logits)) {
        st = team_->finish_p2p_chunk(rank);
        if (!st.ok()) return st;
    }
    prof.flush(rows, base_pos);
    return Status::make_ok();
}

Status Executor::forward_chunk(
    std::span<const std::int32_t> chunk,
    bool all_logits,
    bool include_argmax,
    bool record_gdp_snapshots,
    std::uint32_t slot_id,
    bool compute_logits, ImageRows images) {
    const std::uint32_t rows = static_cast<std::uint32_t>(chunk.size());
    const std::uint32_t base_pos = slot_pool_.uses_page_table()
        ? slot_pool_.slot(slot_id).seq_len
        : residency_->ranks[0].state.seq_len;
    const std::uint32_t topk = std::min(
        residency_->config.dsa.topk, residency_->ranks[0].state.max_seq_len);
    const bool sparse_topk_active = (base_pos + rows > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, base_pos + rows - 1u);
    mcu_hip_stream_dirty_ = true;

    if (slot_pool_.uses_page_table()) {
        Status sync_st = sync_page_tables();
        if (!sync_st.ok()) return sync_st;
    }
    mcu_hip_stream_dirty_ = true;

    const bool can_graph =
        images.positions.empty() && compute_logits &&
        (!slot_pool_.prefix_config().max_entries || slot_pool_.uses_page_table()) &&
        residency_->max_concurrent_requests == 1u &&
        slot_id == 0u &&
        residency_->graph_enabled &&
        graph_cache_ != nullptr &&
        !graph_cache_->is_capture_disabled() &&
        rows >= 1u &&
        rows <= kMistral5GraphMaxRows &&
        rows <= residency_->ranks[0].ws.dsa_score_rows &&
        (!all_logits || rows <= residency_->ranks[0].ws.logits_max_rows) &&
        !(residency_->tp_size > 1u && !residency_->p2p_enabled);

    if (can_graph) {
        const Mistral5GraphKey key = make_graph_key(
            rows, all_logits, include_argmax, residency_->dcp_enabled, sparse_topk_active,
            record_gdp_snapshots, false, false, 1u, false, false, false, dcp_packed_topk);
        Mistral5GraphEntry* entry = graph_cache_->find(key);
        if (entry != nullptr) {
            Status replay_st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(chunk, base_pos, rr.dcp, topk, key.graph_mode);
                Status st = upload_step_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(entry->exec[rank], rr.stream),
                    "mistral5: hipGraphLaunch replay", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.seq_len = base_pos + rows;
                return Status::make_ok();
            });
            if (!replay_st.ok()) return replay_st;
            graph_cache_->record_replay(*entry);
            return Status::make_ok();
        }

        // Capture full 44-block decode/verify graph per TP rank.
        graph_cache_->prepare_insert();
        std::array<hipGraphExec_t, kMaxTpRanks> cap_exec{};
        std::array<int, kMaxTpRanks> cap_devs{};
        std::array<bool, kMaxTpRanks> cap_ok{};
        Status cap_run = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            cap_devs[rank] = rr.device_id;
            if (rr.cpu_moe) rr.cpu_moe->warm_up();
            cap_exec[rank] = capture_graph(rr.stream, [&] {
                return run_rank_chunk(
                    rank, rows, base_pos, all_logits, include_argmax,
                    true, rr.ws.step_desc, sparse_topk_active,
                    record_gdp_snapshots, nullptr, 1u, 0u, true, dcp_packed_topk);
            });
            cap_ok[rank] = cap_exec[rank] != nullptr;
            return Status::make_ok();
        });

        bool all_captured = cap_run.ok();
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!cap_ok[r]) all_captured = false;
        }
        if (all_captured) {
            Mistral5GraphEntry new_entry{};
            new_entry.key = key;
            new_entry.exec = cap_exec;
            new_entry.device_ids = cap_devs;
            new_entry.tp_size = residency_->tp_size;
            Mistral5GraphEntry& stored = graph_cache_->insert(std::move(new_entry));

            Status first_launch = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(chunk, base_pos, rr.dcp, topk, key.graph_mode);
                Status st = upload_step_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(stored.exec[rank], rr.stream),
                    "mistral5: hipGraphLaunch initial", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.seq_len = base_pos + rows;
                return Status::make_ok();
            });
            if (!first_launch.ok()) return first_launch;
            return Status::make_ok();
        }

        // Clean fallback to eager if graph capture fails on any rank (0 leaks).
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (cap_exec[r] != nullptr) {
                (void)hipSetDevice(cap_devs[r]);
                (void)hipGraphExecDestroy(cap_exec[r]);
                cap_exec[r] = nullptr;
            }
        }
        if (!cap_run.ok()) return cap_run;
        graph_cache_->disable_capture();
        graph_cache_->record_fallback();
    }

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = hip_check(
            hipMemcpyAsync(rr.ws.token_ids, chunk.data(), rows * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, rr.stream),
            "mistral5: H2D token_ids", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = run_rank_chunk(
            rank, rows, base_pos, all_logits, include_argmax,
            false, nullptr, sparse_topk_active,
            record_gdp_snapshots, nullptr, 1u, slot_id, compute_logits, dcp_packed_topk, images);
        if (!st.ok()) return st;
        if (slot_id == 0u) rr.state.seq_len = base_pos + rows;
        return Status::make_ok();
    });
}

Status Executor::forward_batch(
    const Mistral5BatchDescriptor& host_desc,
    bool all_logits,
    bool include_argmax,
    bool record_gdp_snapshots) {
    const std::uint32_t rows = host_desc.num_rows;
    const std::uint32_t num_lanes = host_desc.num_lanes;
    if (rows == 0u || num_lanes == 0u || rows > residency_->ranks[0].ws.max_batch_rows ||
        rows > kMistral5MaxBatchRows || num_lanes > kMistral5MaxConcurrentRequests) {
        return Status::invalid_argument("mistral5: invalid batch dimensions", __FILE__, __LINE__);
    }
    Status sync_st = sync_page_tables();
    if (!sync_st.ok()) return sync_st;

    const std::uint32_t topk = std::min(
        residency_->config.dsa.topk, residency_->ranks[0].state.max_seq_len);
    const bool sparse_topk_active = (host_desc.max_row_pos + 1u > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, host_desc.max_row_pos);
    mcu_hip_stream_dirty_ = true;

    const bool can_graph =
        residency_->graph_enabled &&
        graph_cache_ != nullptr &&
        !graph_cache_->is_capture_disabled() &&
        rows <= residency_->ranks[0].ws.dsa_score_rows &&
        (!all_logits || include_argmax || rows <= residency_->ranks[0].ws.logits_max_rows) &&
        !(residency_->tp_size > 1u && !residency_->p2p_enabled);

    if (can_graph) {
        const Mistral5GraphKey key = make_graph_key(
            rows, all_logits, include_argmax, residency_->dcp_enabled, sparse_topk_active,
            record_gdp_snapshots, false, false, num_lanes, true, false, false, dcp_packed_topk);
        Mistral5GraphEntry* entry = graph_cache_->find(key);
        if (entry != nullptr) {
            Status replay_st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status st = upload_batch_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(entry->exec[rank], rr.stream),
                    "mistral5: batch hipGraphLaunch replay", __FILE__, __LINE__);
                return finish_batch(*team_, rr, include_argmax, std::move(st));
            });
            if (!replay_st.ok()) return replay_st;
            graph_cache_->record_replay(*entry);
            return Status::make_ok();
        }

        graph_cache_->prepare_insert();
        std::array<hipGraphExec_t, kMaxTpRanks> cap_exec{};
        std::array<int, kMaxTpRanks> cap_devs{};
        std::array<bool, kMaxTpRanks> cap_ok{};
        Status cap_run = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            cap_devs[rank] = rr.device_id;
            if (rr.cpu_moe) rr.cpu_moe->warm_up();
            cap_exec[rank] = capture_graph(rr.stream, [&] {
                return run_rank_chunk(
                    rank, rows, 0u, all_logits, include_argmax,
                    true, nullptr, sparse_topk_active,
                    record_gdp_snapshots,
                    rr.ws.batch_desc, num_lanes, 0u, true, dcp_packed_topk);
            });
            cap_ok[rank] = cap_exec[rank] != nullptr;
            return Status::make_ok();
        });

        bool all_captured = cap_run.ok();
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!cap_ok[r]) all_captured = false;
        }
        if (all_captured) {
            Mistral5GraphEntry new_entry{};
            new_entry.key = key;
            new_entry.exec = cap_exec;
            new_entry.device_ids = cap_devs;
            new_entry.tp_size = residency_->tp_size;
            Mistral5GraphEntry& stored = graph_cache_->insert(std::move(new_entry));

            Status first_launch = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status st = upload_batch_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(stored.exec[rank], rr.stream),
                    "mistral5: batch hipGraphLaunch initial", __FILE__, __LINE__);
                return finish_batch(*team_, rr, include_argmax, std::move(st));
            });
            if (!first_launch.ok()) return first_launch;
            return Status::make_ok();
        }
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (cap_exec[r] != nullptr) {
                (void)hipSetDevice(cap_devs[r]);
                (void)hipGraphExecDestroy(cap_exec[r]);
                cap_exec[r] = nullptr;
            }
        }
        if (!cap_run.ok()) return cap_run;
        graph_cache_->disable_capture();
        graph_cache_->record_fallback();
    }

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = upload_batch_descriptor(rr, host_desc);
        if (!st.ok()) return st;
        st = run_rank_chunk(
            rank, rows, 0u, all_logits, include_argmax,
            false, nullptr, sparse_topk_active,
            record_gdp_snapshots,
            rr.ws.batch_desc, num_lanes, 0u, true, dcp_packed_topk);
        return finish_batch(*team_, rr, include_argmax, std::move(st));
    });
}

Status Executor::run_mtp_rank_chunk(
    std::uint32_t rank,
    std::uint32_t rows,
    std::uint32_t base_mtp_pos,
    bool compute_last_logits,
    bool compute_last_top2,
    bool use_target_final_hidden_as_prev,
    bool capturing,
    const Mistral5StepDescriptor* step_desc,
    bool dcp_sparse_topk,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t slot_id,
    bool gather_last_per_lane,
    bool gather_slot_prev_hidden,
    bool skip_logits_store,
    bool dcp_packed_topk, ImageRows images) {
    const Mistral5Config& cfg = residency_->config;
    RankResidency& rr = residency_->ranks[rank];
    const TpShardPlan& tp = rr.tp;
    RankWorkspace& ws = rr.ws;
    RankStatePool& state = rr.state;
    const auto& mtp = rr.weights.mtp;
    hipStream_t stream = rr.stream;
    const std::uint32_t D = cfg.dim;
    std::uint32_t work_rows = rows;
    const bool single_history = batch_desc == nullptr && mtp.layers.size() == 1u && images.positions.empty() &&
        (!compute_last_logits || (rows > 1u && !gather_last_per_lane));
    const bool batch_history = batch_desc != nullptr && gather_last_per_lane && rows > num_lanes &&
        mtp.layers.size() == 1u && images.positions.empty();
    const std::uint32_t proposal_rows = batch_history ? num_lanes : (compute_last_logits ? 1u : 0u);
    const bool prune_history = mtp_pruning_enabled() && (single_history || batch_history) &&
        (proposal_rows > 0u || (!compute_last_logits && use_target_final_hidden_as_prev));
    const bool kv_only = prune_history && proposal_rows == 0u;
    const bool prune_downstream = prune_history && proposal_rows > 0u && proposal_rows < rows;
    std::uint32_t attn_rows = rows;
    const bf16_t* attn_q_ptr = ws.attn_q;
    const Mistral5StepDescriptor* attn_step_desc = step_desc;
    const Mistral5BatchDescriptor* attn_batch_desc = batch_desc;
    if (kv_only && (compute_last_logits || !use_target_final_hidden_as_prev)) {
        return Status::invalid_argument("mistral5: MTP KV-only history requires target final hidden and no logits", __FILE__, __LINE__);
    }
    const std::int32_t* pt = slot_pool_.uses_page_table() ? state.page_table_dev : nullptr;
    const std::uint32_t mlp = state.max_local_pages_per_slot;
    const bool use_mk = residency_->mk_enabled && rows >= 1u && rows <= 4u;
    const bool use_exl3_fused_group = residency_->mk_enabled && rows >= 1u && rows < 32u;
    const std::size_t exl3_act_codes_cap = static_cast<std::size_t>(ws.max_batch_rows) * ws.exl3_max_k;
    const std::size_t exl3_act_scales_cap = static_cast<std::size_t>(ws.max_batch_rows) * (ws.exl3_max_k >> 7u);
    team_->reset_p2p_cursors(rank, rows, true);

    auto run_linear_single = [&](const DeviceMatrix& mat, const bf16_t* in, bf16_t* out,
                                 const char* label, bool apply_sqrelu = false) -> Status {
        if (use_exl3_fused_group && mat.format == MatrixStorageFormat::Exl3Int8) {
            const Exl3FusedGroupItem item{&mat, out};
            const hipError_t ferr = launch_exl3_fused_decode_group(
                &item, 1u, in, work_rows, apply_sqrelu, cfg.squared_relu_tanh_clamp_scale, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, exl3_act_codes_cap, exl3_act_scales_cap);
            if (ferr == hipSuccess) return Status::make_ok();
            if (ferr != hipErrorNotSupported) return hip_check(ferr, label, __FILE__, __LINE__);
        }
        if (use_mk && mat.format == MatrixStorageFormat::Bf16 && !apply_sqrelu) {
            const hipError_t berr = launch_bf16_dual_mixed_linear(
                nullptr, 0u, nullptr,
                static_cast<const bf16_t*>(mat.data), mat.rows, out,
                in, work_rows, mat.cols, stream);
            if (berr == hipSuccess) return Status::make_ok();
            if (berr != hipErrorNotSupported) return hip_check(berr, label, __FILE__, __LINE__);
        }
        Status ls = hip_check(launch_linear_matrix(mat, in, out, false, work_rows, ws, stream), label, __FILE__, __LINE__);
        if (!ls.ok()) return ls;
        if (apply_sqrelu) {
            return hip_check(
                launch_clamped_relu2_bf16(
                    out, out, static_cast<std::uint64_t>(work_rows) * mat.rows,
                    cfg.squared_relu_tanh_clamp_scale, stream),
                label, __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    Status st = Status::make_ok();
    auto finish_kv_only = [&]() -> Status {
        if (needs_p2p_chunk_barrier(residency_->tp_size, batch_desc != nullptr,
                                    compute_last_logits && gather_last_per_lane)) {
            return team_->finish_p2p_chunk(rank);
        }
        return Status::make_ok();
    };
    const std::int32_t* tok_ptr = (batch_desc != nullptr)
        ? batch_desc->token_ids
        : ((step_desc != nullptr) ? step_desc->token_ids : ws.token_ids);
    const bf16_t* h_prev_ptr = use_target_final_hidden_as_prev ? ws.final_hidden : ws.mtp_prev_hidden;
    if (batch_desc != nullptr && gather_slot_prev_hidden) {
        st = hip_check(
            launch_mtp_gather_slot_prev_hidden_bf16(
                state.slot_mtp_prev_hidden, batch_desc, ws.mtp_prev_hidden, num_lanes, D, stream),
            "mistral5: mtp gather_slot_prev_hidden", __FILE__, __LINE__);
        if (!st.ok()) return st;
        h_prev_ptr = ws.mtp_prev_hidden;
    }

    if (rr.weights.tok_embeddings.format == MatrixStorageFormat::Int8W32) {
        st = hip_check(
            launch_mtp_embed_rmsnorm_concat_int8_w32(
                rr.weights.tok_embeddings.int8_codes,
                rr.weights.tok_embeddings.int8_scales,
                tok_ptr, h_prev_ptr,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_e.data) : nullptr,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_h.data) : nullptr,
                ws.mtp_concat, rows, D, cfg.norm_eps, mtp.use_megatron_norm, stream),
            "mistral5: mtp embed_rmsnorm_concat_int8", __FILE__, __LINE__);
    } else {
        st = hip_check(
            launch_mtp_embed_rmsnorm_concat_bf16(
                static_cast<const bf16_t*>(rr.weights.tok_embeddings.data),
                tok_ptr, h_prev_ptr,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_e.data) : nullptr,
                mtp.use_megatron_norm ? static_cast<const bf16_t*>(mtp.norm_h.data) : nullptr,
                ws.mtp_concat, rows, D, cfg.norm_eps, mtp.use_megatron_norm, stream),
            "mistral5: mtp embed_rmsnorm_concat_bf16", __FILE__, __LINE__);
    }
    if (!st.ok()) return st;

    if (!images.positions.empty()) {
        st = replace_image_rows(rr, cfg, images, base_mtp_pos + 1u, rows, h_prev_ptr);
        if (!st.ok()) return st;
    }

    st = run_linear_single(mtp.linear, ws.mtp_concat, ws.mtp_x, "mistral5: mtp_linear");
    if (!st.ok()) return st;

    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
    const std::uint32_t dcp_rank = state.dcp.dcp_rank;
    const std::uint32_t dcp_world = state.dcp.dcp_world;
    const std::uint32_t dcp_page = state.dcp.page_size;

    for (std::size_t mi = 0u; mi < mtp.layers.size(); ++mi) {
        team_->set_p2p_layer(rank, mi);
        const auto& ml = mtp.layers[mi];
        const auto& a = ml.attn;
        // Single residual stream: x = ws.mtp_x, shortcut_in = x (pre-attention).
        st = hip_check(
            launch_rmsnorm_bf16(
                ws.mtp_x, static_cast<const bf16_t*>(a.attention_norm.data),
                ws.mixer_in, rows, D, cfg.norm_eps, stream),
            "mistral5: mtp attention_norm", __FILE__, __LINE__);
        if (!st.ok()) return st;

        if (ml.is_moe && ml.has_shortcut && !prune_history) {
            st = hip_check(
                launch_rmsnorm_bf16(
                    ws.mtp_x, static_cast<const bf16_t*>(ml.moe.shortcut_pre_norm.data),
                    ws.shortcut_in, rows, D, cfg.norm_eps, stream),
                "mistral5: mtp shortcut_moe_pre_norm", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }

        bool mtp_qkv_done = false;
        if (use_exl3_fused_group && a.wq.format == MatrixStorageFormat::Exl3Int8 &&
            a.wk.format == MatrixStorageFormat::Exl3Int8 &&
            a.wv.format == MatrixStorageFormat::Exl3Int8) {
            const std::array<Exl3FusedGroupItem, 3u> items{{
                {&a.wq, ws.attn_q},
                {&a.wk, ws.attn_k},
                {&a.wv, ws.attn_v},
            }};
            const hipError_t ferr = launch_exl3_fused_decode_group(
                items.data(), 3u, ws.mixer_in, rows, false, 0.0f, stream,
                ws.exl3_yprime, ws.exl3_decode_ctl, ws.exl3_yprime_floats, ws.exl3_decode_ctl_words,
                ws.exl3_act_codes, ws.exl3_act_scales, exl3_act_codes_cap, exl3_act_scales_cap);
            if (ferr == hipSuccess) {
                mtp_qkv_done = true;
            } else if (ferr != hipErrorNotSupported) {
                return hip_check(ferr, "mistral5: mtp attn exl3 qkv", __FILE__, __LINE__);
            }
        }
        if (!mtp_qkv_done) {
            st = hip_check(launch_linear_matrix(a.wq, ws.mixer_in, ws.attn_q, false, rows, ws, stream), "mistral5: mtp attn wq", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(a.wk, ws.mixer_in, ws.attn_k, false, rows, ws, stream), "mistral5: mtp attn wk", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(a.wv, ws.mixer_in, ws.attn_v, false, rows, ws, stream), "mistral5: mtp attn wv", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }

        if (state.mtp_kv_format.dtype == kernel::KVCacheDType::ROTG4) {
            st = hip_check(launch_kv_write_rotg4(
                ws.attn_k, ws.attn_v,
                state.mtp_mqa_k_rotg4[mi], state.mtp_mqa_v_rotg4[mi],
                state.mtp_mqa_k_sink.empty() ? nullptr : state.mtp_mqa_k_sink[mi],
                state.mtp_mqa_v_sink.empty() ? nullptr : state.mtp_mqa_v_sink[mi],
                state.mtp_kv_format.rotg4, base_mtp_pos, rows,
                tp.local_attn_kv_heads, stream, dcp_rank, dcp_world, dcp_page,
                step_desc, batch_desc, pt, mlp, slot_id),
                "mistral5: mtp kv_write_rotg4", __FILE__, __LINE__);
        } else if (state.mtp_fp8_kv_cache) {
            st = hip_check(launch_kv_write_fp8(
                ws.attn_k, ws.attn_v, state.mtp_mqa_kv_fp8[mi], base_mtp_pos, rows,
                tp.local_attn_kv_heads, stream, dcp_rank, dcp_world, dcp_page,
                step_desc, batch_desc, pt, mlp, slot_id),
                "mistral5: mtp kv_write_fp8", __FILE__, __LINE__);
        } else {
            st = hip_check(launch_kv_write_bf16(
                ws.attn_k, ws.attn_v, state.mtp_mqa_k_bf16[mi], state.mtp_mqa_v_bf16[mi],
                base_mtp_pos, rows, tp.local_attn_kv_heads, cfg.head_dim, stream,
                dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, pt, mlp, slot_id),
                "mistral5: mtp kv_write_bf16", __FILE__, __LINE__);
        }
        if (!st.ok()) return st;

        const std::uint32_t topk = std::min(mdsa.topk, state.max_seq_len);
        const bool need_topk_select = dcp_sparse_topk;
        bool dcp_use_owned_topk = false;
        if (a.has_indexer) {
            const auto& idx = a.indexer;
            st = run_linear_single(idx.wk, ws.mixer_in, ws.dsa_k, "mistral5: mtp dsa wk");
            if (!st.ok()) return st;
            st = hip_check(
                launch_layernorm_bf16(
                    ws.dsa_k,
                    static_cast<const bf16_t*>(idx.k_norm_weight.data),
                    static_cast<const bf16_t*>(idx.k_norm_bias.data),
                    ws.dsa_k_normed, rows, mdsa.head_dim, mdsa.norm_eps, stream),
                "mistral5: mtp dsa k_norm", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (state.mtp_fp8_indexer) {
                st = hip_check(launch_dsa_k_write_fp8(
                    ws.dsa_k_normed, state.mtp_dsa_k_fp8[mi], state.mtp_dsa_k_fp8_scales[mi],
                    base_mtp_pos, rows, mdsa.head_dim, stream, dcp_rank, dcp_world, dcp_page,
                    step_desc, batch_desc, pt, mlp, slot_id),
                    "mistral5: mtp dsa_k_write_fp8", __FILE__, __LINE__);
            } else {
                st = hip_check(launch_dsa_k_write_bf16(
                    ws.dsa_k_normed, state.mtp_dsa_k_bf16[mi], base_mtp_pos, rows,
                    mdsa.head_dim, stream, dcp_rank, dcp_world, dcp_page,
                    step_desc, batch_desc, pt, mlp, slot_id),
                    "mistral5: mtp dsa_k_write_bf16", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;

            if (kv_only) return finish_kv_only();
            if (need_topk_select && !prune_downstream) {
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.mixer_in,
                        static_cast<const bf16_t*>(idx.q_input_norm_weight.data),
                        static_cast<const bf16_t*>(idx.q_input_norm_bias.data),
                        ws.dsa_q_normed, rows, D, mdsa.norm_eps, stream),
                    "mistral5: mtp dsa q_input_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = run_linear_single(idx.wq_b, ws.dsa_q_normed, ws.dsa_q, "mistral5: mtp dsa wq_b");
                if (!st.ok()) return st;
                st = run_linear_single(idx.weights_proj, ws.mixer_in, ws.dsa_weights, "mistral5: mtp dsa weights_proj");
                if (!st.ok()) return st;

                const std::size_t dsa_ws_floats =
                    static_cast<std::size_t>(ws.dsa_score_rows) * ws.dsa_score_stride;
                const bool use_dosa =
                    step_desc == nullptr && batch_desc == nullptr &&
                    plan_dsa_dosa_batch(
                        dsa_ws_floats, rows, base_mtp_pos, base_mtp_pos + rows, topk,
                        mdsa.n_heads, mdsa.head_dim, state.mtp_fp8_indexer,
                        (ws.dsa_q_fp8 != nullptr && ws.dsa_q_wscale != nullptr),
                        dcp_rank, dcp_world, dcp_page).eligible;
                if (use_dosa) {
                    st = hip_check(
                        launch_dsa_scores_and_topk_dosa(
                            ws.dsa_q, ws.dsa_weights,
                            state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8[mi] : nullptr,
                            state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8_scales[mi] : nullptr,
                            state.mtp_fp8_indexer ? nullptr : state.mtp_dsa_k_bf16[mi],
                            state.mtp_fp8_indexer,
                            ws.dsa_scores, dsa_ws_floats,
                            state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices,
                            state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts,
                            state.dcp.enabled ? ws.dcp_local_topk_scores : nullptr,
                            base_mtp_pos, rows, base_mtp_pos + rows, topk,
                            mdsa.n_heads, mdsa.head_dim, stream,
                            dcp_rank, dcp_world, dcp_page, pt, mlp, slot_id,
                            ws.dsa_q_fp8, ws.dsa_q_wscale,
                            state.max_slots, state.total_local_pages),
                        "mistral5: mtp dsa_dosa", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                } else {
                    const std::uint32_t score_chunk = std::max(1u, ws.dsa_score_rows);
                    for (std::uint32_t r0 = 0u; r0 < rows; r0 += score_chunk) {
                        const std::uint32_t r_cnt = std::min(rows - r0, score_chunk);
                        st = hip_check(
                            launch_dsa_scores(
                                ws.dsa_q + static_cast<std::size_t>(r0) * mdsa.n_heads * mdsa.head_dim,
                                ws.dsa_weights + static_cast<std::size_t>(r0) * mdsa.n_heads,
                                state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8[mi] : nullptr,
                                state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8_scales[mi] : nullptr,
                                state.mtp_fp8_indexer ? nullptr : state.mtp_dsa_k_bf16[mi],
                                state.mtp_fp8_indexer,
                                ws.dsa_scores, base_mtp_pos + r0, r_cnt, base_mtp_pos + rows,
                                ws.dsa_score_stride, mdsa.n_heads, mdsa.head_dim, stream,
                                dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, r0, pt, mlp, slot_id,
                                ws.dsa_q_fp8, ws.dsa_q_wscale, state.max_slots, state.total_local_pages),
                            "mistral5: mtp dsa_scores", __FILE__, __LINE__);
                        if (!st.ok()) return st;

                        st = hip_check(
                            launch_dsa_topk(
                                ws.dsa_scores,
                                (state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices) +
                                    static_cast<std::size_t>(r0) * topk,
                                (state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts) + r0,
                                base_mtp_pos + r0, r_cnt, ws.dsa_score_stride, topk, stream,
                                state.dcp.enabled ? (ws.dcp_local_topk_scores + static_cast<std::size_t>(r0) * topk) : nullptr,
                                dcp_rank, dcp_world, dcp_page, step_desc, batch_desc, r0,
                                ws.dsa_topk_part_hist, ws.dsa_topk_state,
                                ws.dsa_topk_cand_idx, ws.dsa_topk_cand_key, ws.dsa_topk_cand_cap),
                            "mistral5: mtp dsa_topk", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }
                }
                if (state.dcp.enabled) {
                    st = team_->all_gather_dcp_topk(
                        rank, ws.dcp_local_topk_scores, ws.dcp_local_topk_pos,
                        ws.dcp_local_topk_counts, ws.dcp_owned_local_slots,
                        ws.dcp_owned_counts, rows, topk, dcp_packed_topk);
                    if (!st.ok()) return st;
                    dcp_use_owned_topk = true;
                }
            }
        }

        if (kv_only) return finish_kv_only();

        if (prune_downstream) {
            st = hip_check(
                launch_mtp_make_proposal_desc(
                    batch_desc, tok_ptr, base_mtp_pos,
                    rows, num_lanes, slot_id, ws.mtp_proposal_desc, stream, step_desc),
                "mistral5: mtp proposal descriptor", __FILE__, __LINE__);
            if (!st.ok()) return st;
            auto gather_proposal = [&](const bf16_t* src, bf16_t* dst, std::uint32_t width) -> Status {
                if (batch_desc != nullptr) {
                    return hip_check(
                        launch_mtp_gather_rows_bf16(
                            src, batch_desc->lane_last_row, dst, proposal_rows, width, stream),
                        "mistral5: mtp proposal gather", __FILE__, __LINE__);
                }
                return hip_check(
                    launch_mtp_gather_tail_rows_bf16(
                        src, dst, proposal_rows, rows - proposal_rows, width, stream),
                    "mistral5: mtp proposal tail gather", __FILE__, __LINE__);
            };
            st = gather_proposal(ws.mixer_in, ws.ffn_in, D);
            if (!st.ok()) return st;
            st = gather_proposal(ws.attn_q, ws.mtp_proposal_q, tp.local_attn_heads * cfg.head_dim);
            if (!st.ok()) return st;
            st = gather_proposal(ws.mtp_x, ws.mtp_concat, D);
            if (!st.ok()) return st;
            if (ml.is_moe && ml.has_shortcut) {
                st = hip_check(
                    launch_rmsnorm_bf16(
                        ws.mtp_concat, static_cast<const bf16_t*>(ml.moe.shortcut_pre_norm.data),
                        ws.shortcut_in, proposal_rows, D, cfg.norm_eps, stream),
                    "mistral5: mtp shortcut_moe_pre_norm pruned", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
            work_rows = proposal_rows;
            attn_rows = proposal_rows;
            attn_q_ptr = ws.mtp_proposal_q;
            attn_step_desc = nullptr;
            attn_batch_desc = ws.mtp_proposal_desc;
            if (a.has_indexer && need_topk_select) {
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.ffn_in,
                        static_cast<const bf16_t*>(a.indexer.q_input_norm_weight.data),
                        static_cast<const bf16_t*>(a.indexer.q_input_norm_bias.data),
                        ws.dsa_q_normed, proposal_rows, D, mdsa.norm_eps, stream),
                    "mistral5: mtp dsa q_input_norm pruned", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = run_linear_single(a.indexer.wq_b, ws.dsa_q_normed, ws.dsa_q,
                                       "mistral5: mtp dsa wq_b pruned");
                if (!st.ok()) return st;
                st = run_linear_single(a.indexer.weights_proj, ws.ffn_in, ws.dsa_weights,
                                       "mistral5: mtp dsa weights_proj pruned");
                if (!st.ok()) return st;
                const std::uint32_t score_chunk = std::max(1u, ws.dsa_score_rows);
                for (std::uint32_t r0 = 0u; r0 < proposal_rows; r0 += score_chunk) {
                    const std::uint32_t r_cnt = std::min(proposal_rows - r0, score_chunk);
                    st = hip_check(
                        launch_dsa_scores(
                            ws.dsa_q + static_cast<std::size_t>(r0) * mdsa.n_heads * mdsa.head_dim,
                            ws.dsa_weights + static_cast<std::size_t>(r0) * mdsa.n_heads,
                            state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8[mi] : nullptr,
                            state.mtp_fp8_indexer ? state.mtp_dsa_k_fp8_scales[mi] : nullptr,
                            state.mtp_fp8_indexer ? nullptr : state.mtp_dsa_k_bf16[mi],
                            state.mtp_fp8_indexer,
                            ws.dsa_scores, base_mtp_pos + r0, r_cnt, base_mtp_pos + rows,
                            ws.dsa_score_stride, mdsa.n_heads, mdsa.head_dim, stream,
                            dcp_rank, dcp_world, dcp_page, nullptr, ws.mtp_proposal_desc, r0,
                            pt, mlp, slot_id,
                            ws.dsa_q_fp8, ws.dsa_q_wscale, state.max_slots, state.total_local_pages),
                        "mistral5: mtp dsa_scores pruned", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(
                        launch_dsa_topk(
                            ws.dsa_scores,
                            (state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices) +
                                static_cast<std::size_t>(r0) * topk,
                            (state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts) + r0,
                            base_mtp_pos + r0, r_cnt, ws.dsa_score_stride, topk, stream,
                            state.dcp.enabled ? (ws.dcp_local_topk_scores + static_cast<std::size_t>(r0) * topk) : nullptr,
                            dcp_rank, dcp_world, dcp_page, nullptr, ws.mtp_proposal_desc, r0,
                            ws.dsa_topk_part_hist, ws.dsa_topk_state,
                            ws.dsa_topk_cand_idx, ws.dsa_topk_cand_key, ws.dsa_topk_cand_cap),
                        "mistral5: mtp dsa_topk pruned", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
                if (state.dcp.enabled) {
                    st = team_->all_gather_dcp_topk(
                        rank, ws.dcp_local_topk_scores, ws.dcp_local_topk_pos,
                        ws.dcp_local_topk_counts, ws.dcp_owned_local_slots,
                        ws.dcp_owned_counts, proposal_rows, topk, dcp_packed_topk);
                    if (!st.ok()) return st;
                    dcp_use_owned_topk = true;
                }
            }
        }

        if (state.dcp.enabled) {
            st = team_->all_gather_q_bf16(
                rank, attn_q_ptr, ws.dcp_attn_q_full, attn_rows, tp.local_attn_heads, cfg.head_dim);
            if (!st.ok()) return st;

            if (state.mtp_kv_format.dtype == kernel::KVCacheDType::ROTG4) {
                st = hip_check(
                    launch_sparse_mqa_attention_rotg4(
                        ws.dcp_attn_q_full,
                        state.mtp_mqa_k_rotg4[mi], state.mtp_mqa_v_rotg4[mi],
                        state.mtp_mqa_k_sink.empty() ? nullptr : state.mtp_mqa_k_sink[mi],
                        state.mtp_mqa_v_sink.empty() ? nullptr : state.mtp_mqa_v_sink[mi],
                        state.mtp_kv_format.rotg4,
                        dcp_use_owned_topk ? ws.dcp_owned_local_slots : nullptr,
                        dcp_use_owned_topk ? ws.dcp_owned_counts : nullptr,
                        dcp_use_owned_topk,
                        nullptr, base_mtp_pos, attn_rows, topk,
                        cfg.n_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        ws.dcp_partial_o, ws.dcp_partial_lse, dcp_rank, dcp_world, dcp_page,
                        attn_step_desc, false, attn_batch_desc, pt, mlp, slot_id,
                        ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                    "mistral5: mtp dcp sparse_mqa_attention_rotg4_partial", __FILE__, __LINE__);
            } else {
                st = hip_check(
                    launch_sparse_mqa_attention(
                        ws.dcp_attn_q_full,
                        state.mtp_fp8_kv_cache ? state.mtp_mqa_kv_fp8[mi] : nullptr,
                        state.mtp_fp8_kv_cache ? nullptr : state.mtp_mqa_k_bf16[mi],
                        state.mtp_fp8_kv_cache ? nullptr : state.mtp_mqa_v_bf16[mi],
                        state.mtp_fp8_kv_cache,
                        dcp_use_owned_topk ? ws.dcp_owned_local_slots : nullptr,
                        dcp_use_owned_topk ? ws.dcp_owned_counts : nullptr,
                        dcp_use_owned_topk,
                        nullptr, base_mtp_pos, attn_rows, topk,
                        cfg.n_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        ws.dcp_partial_o, ws.dcp_partial_lse, dcp_rank, dcp_world, dcp_page,
                        attn_step_desc, false, attn_batch_desc, pt, mlp, slot_id,
                        ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                    "mistral5: mtp dcp sparse_mqa_attention_partial", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;

            st = team_->reduce_scatter_dcp_lse(
                rank, ws.dcp_partial_o, ws.dcp_partial_lse, ws.attn_out,
                attn_rows, cfg.n_heads, tp.local_attn_heads, tp.attn_head_offset, cfg.head_dim);
            if (!st.ok()) return st;
        } else {
            const bool use_idx = a.has_indexer && need_topk_select;
            if (state.mtp_kv_format.dtype == kernel::KVCacheDType::ROTG4) {
                st = hip_check(
                    launch_sparse_mqa_attention_rotg4(
                        attn_q_ptr,
                        state.mtp_mqa_k_rotg4[mi], state.mtp_mqa_v_rotg4[mi],
                        state.mtp_mqa_k_sink.empty() ? nullptr : state.mtp_mqa_k_sink[mi],
                        state.mtp_mqa_v_sink.empty() ? nullptr : state.mtp_mqa_v_sink[mi],
                        state.mtp_kv_format.rotg4,
                        use_idx ? ws.dsa_topk_indices : nullptr,
                        use_idx ? ws.dsa_topk_counts : nullptr,
                        use_idx,
                        ws.attn_out, base_mtp_pos, attn_rows, topk,
                        tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        ws.dcp_partial_o, ws.dcp_partial_lse, 0u, 1u, dcp_page, attn_step_desc,
                        use_replicated_tp2_wmma(cfg, tp), attn_batch_desc, pt, mlp, slot_id,
                        ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                    "mistral5: mtp sparse_mqa_attention_rotg4", __FILE__, __LINE__);
            } else {
                st = hip_check(
                    launch_sparse_mqa_attention(
                        attn_q_ptr,
                        state.mtp_fp8_kv_cache ? state.mtp_mqa_kv_fp8[mi] : nullptr,
                        state.mtp_fp8_kv_cache ? nullptr : state.mtp_mqa_k_bf16[mi],
                        state.mtp_fp8_kv_cache ? nullptr : state.mtp_mqa_v_bf16[mi],
                        state.mtp_fp8_kv_cache,
                        use_idx ? ws.dsa_topk_indices : nullptr,
                        use_idx ? ws.dsa_topk_counts : nullptr,
                        use_idx,
                        ws.attn_out, base_mtp_pos, attn_rows, topk,
                        tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        ws.dcp_partial_o, ws.dcp_partial_lse, 0u, 1u, dcp_page, attn_step_desc,
                        use_replicated_tp2_wmma(cfg, tp), attn_batch_desc, pt, mlp, slot_id,
                        ws.mqa_splitk_o, ws.mqa_splitk_lse, ws.mqa_splitk_slots),
                    "mistral5: mtp sparse_mqa_attention", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;
        }

        st = run_linear_single(a.wo, ws.attn_out, ws.mixer_out, "mistral5: mtp attn wo");
        if (!st.ok()) return st;

        const bool use_tp2_p2p_mtp =
            residency_->tp_size == 2u && residency_->p2p_enabled && residency_->mk_enabled &&
            work_rows >= 1u && work_rows <= kMistral5MaxBatchRows &&
            D <= 4096u && (D % 8u == 0u) &&
            static_cast<std::uint64_t>(work_rows) * D <= residency_->p2p_comm_slot_elems &&
            static_cast<std::uint64_t>(mtp.layers.size()) * 3u * work_rows + 128u <= kMistral5P2pMaxBarriers;

        // residual = x + attn_out; shared_in = RMSNorm(residual, ffn_norm)
        const bf16_t* ffn_norm_w = ml.is_moe
            ? static_cast<const bf16_t*>(ml.moe.ffn_norm.data)
            : static_cast<const bf16_t*>(ml.dense_ffn.ffn_norm.data);
        const bf16_t* residual_x = prune_downstream ? ws.mtp_concat : ws.mtp_x;
        if (use_tp2_p2p_mtp) {
            st = team_->all_reduce_bf16_mtp_add_rmsnorm_tp2(
                rank, ws.mixer_out, residual_x, nullptr, ffn_norm_w,
                ws.mtp_residual, ws.ffn_in, work_rows, D, cfg.norm_eps);
            if (!st.ok()) return st;
        } else {
            st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(work_rows) * D);
            if (!st.ok()) return st;

            st = hip_check(
                launch_mtp_add_rmsnorm_bf16(
                    residual_x, ws.mixer_out, nullptr, ffn_norm_w,
                    ws.mtp_residual, ws.ffn_in, work_rows, D, cfg.norm_eps, stream),
                "mistral5: mtp residual+ffn_norm", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }

        const bf16_t* residual_in = ws.mtp_residual;
        const bf16_t* ffn_in_ptr = ws.ffn_in;
        const bf16_t* shortcut_in_ptr = ws.shortcut_in;
        bf16_t* hidden_out = prune_downstream ? ws.mtp_x : ws.mtp_hidden_out;

        const bool is_last_layer = (mi + 1u == mtp.layers.size());
        if (ml.is_moe) {
            const auto& m = ml.moe;
            const std::uint32_t LD = cfg.moe.expert_latent_dim;
            auto run_mtp_routed_exl3 = [&](hipStream_t target_stream) -> Status {
                const std::int32_t* l_slot_map = m.routed.slot_map_dev ? m.routed.slot_map_dev : rr.moe_slot_map_dev;
                if (rr.tp_rank == 0u && (rr.moe_profile_counts_dev != nullptr || rr.moe_stats_dev != nullptr)) {
                    Status pst = hip_check(
                        launch_moe_record_routing_stats(
                            ws.topk_ids, ws.topk_weights, l_slot_map,
                            rr.moe_profile_counts_dev, rr.moe_stats_dev,
                            m.routed.moe_layer_ordinal, work_rows, cfg.moe.num_experts_per_tok,
                            cfg.moe.num_experts, target_stream),
                        "mistral5: mtp moe routing stats", __FILE__, __LINE__);
                    if (!pst.ok()) return pst;
                }
                const std::size_t assign_total = static_cast<std::size_t>(work_rows) * cfg.moe.num_experts_per_tok;
                const char* pf_env = std::getenv("SHELF_MISTRAL5_PREFILL_SPLIT");
                const char* dc_env = std::getenv("SHELF_MISTRAL5_DECODE_SPLIT");
                const int pf_mode = (m.routed.has_cpu_offload && rr.cpu_moe != nullptr && m.routed.has_cold_host_gpu &&
                                     assign_total <= 65535u)
                                        ? (work_rows >= 17u
                                               ? ((!pf_env || !*pf_env || std::strcmp(pf_env, "gpu") == 0) ? 1
                                                  : (std::strcmp(pf_env, "hybrid") == 0 ? 2 : 0))
                                               : ((!dc_env || !*dc_env || std::strcmp(dc_env, "gpu") == 0) ? 1 : 0))
                                        : 0;
                if (pf_mode == 1) {
                    Status gst = hip_check(
                        q103_launch_routed_offload(
                            m.routed.w1_exl3, m.routed.w2_exl3,
                            ws.latent_in, ws.topk_ids, ws.topk_weights,
                            ws.latent_acc, ws, work_rows, cfg.moe.num_experts_per_tok, LD,
                            tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                            target_stream, 0u, l_slot_map, false, false),
                        "mistral5: mtp moe routed exl3 hot", __FILE__, __LINE__);
                    if (!gst.ok()) return gst;
                    return hip_check(
                        q103_launch_routed_offload(
                            m.routed.w1_exl3_cold_host, m.routed.w2_exl3_cold_host,
                            ws.latent_in, ws.topk_ids, ws.topk_weights,
                            ws.latent_acc, ws, work_rows, cfg.moe.num_experts_per_tok, LD,
                            tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                            target_stream, m.routed.cold_expert_offset, l_slot_map, true, true),
                        "mistral5: mtp moe routed exl3 cold zero-copy", __FILE__, __LINE__);
                }
                if (m.routed.has_cpu_offload && rr.cpu_moe != nullptr) {
                    const bool split = (pf_mode == 2);
                    Status cst = rr.cpu_moe->publish(
                        m.routed.cpu_moe_job, split, work_rows, cfg.moe.num_experts_per_tok,
                        cfg.moe.num_experts, LD, ws.latent_in, LD,
                        ws.topk_ids, ws.topk_weights, l_slot_map, target_stream);
                    if (!cst.ok()) return cst;
                    if (split) {
                        Status sst = rr.cpu_moe->split(l_slot_map, cfg.moe.num_experts, target_stream);
                        if (!sst.ok()) return sst;
                    }
                }
                const bool use_cpu_decode_hot_mk =
                    (m.routed.has_cpu_offload && rr.cpu_moe != nullptr && pf_mode == 0 && work_rows <= 16u);
                Status gst = hip_check(
                    use_cpu_decode_hot_mk
                        ? q103_launch_routed_offload(
                              m.routed.w1_exl3, m.routed.w2_exl3,
                              ws.latent_in, ws.topk_ids, ws.topk_weights,
                              ws.latent_acc, ws, work_rows, cfg.moe.num_experts_per_tok, LD,
                              tp.local_expert_hidden, cfg.squared_relu_tanh_clamp_scale,
                              target_stream, 0u, l_slot_map, false, false)
                        : launch_moe_routed_exl3_forward(
                              m.routed.w1_exl3, m.routed.w2_exl3,
                              ws.latent_in, ws.topk_ids, ws.topk_weights,
                              ws.latent_acc, ws, work_rows,
                              cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                              cfg.squared_relu_tanh_clamp_scale, target_stream,
                              0u, nullptr, false, l_slot_map, false),
                    "mistral5: mtp moe routed exl3", __FILE__, __LINE__);
                if (!gst.ok()) return gst;
                if (pf_mode == 2) {
                    Status cold_gst = hip_check(
                        launch_moe_routed_exl3_forward(
                            m.routed.w1_exl3_cold_host, m.routed.w2_exl3_cold_host,
                            ws.latent_in, ws.topk_ids, ws.topk_weights,
                            ws.latent_acc, ws, work_rows,
                            cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                            cfg.squared_relu_tanh_clamp_scale, target_stream,
                            m.routed.cold_expert_offset, rr.cpu_moe->split_slots(), true, l_slot_map, true),
                        "mistral5: mtp moe routed exl3 cold split", __FILE__, __LINE__);
                    if (!cold_gst.ok()) return cold_gst;
                }
                if (m.routed.has_cpu_offload && rr.cpu_moe != nullptr) {
                    Status wst = rr.cpu_moe->wait(target_stream);
                    if (!wst.ok()) return wst;
                    return hip_check(
                        launch_add_f32_to_bf16(
                            ws.latent_acc, rr.cpu_moe->output(),
                            static_cast<std::size_t>(work_rows) * LD, target_stream),
                        "mistral5: mtp moe cpu add", __FILE__, __LINE__);
                }
                return Status::make_ok();
            };
            const bf16_t* router_in = ml.has_shortcut ? shortcut_in_ptr : ffn_in_ptr;

            bool fused_gd_done = false;
            if (use_mk && m.gate.format == MatrixStorageFormat::Bf16 &&
                m.down_proj.format == MatrixStorageFormat::Bf16 &&
                m.gate.cols == m.down_proj.cols) {
                const hipError_t gerr = launch_bf16_dual_mixed_linear(
                    static_cast<const bf16_t*>(m.gate.data), m.gate.rows, ws.router_logits,
                    static_cast<const bf16_t*>(m.down_proj.data), m.down_proj.rows, ws.latent_in,
                    router_in, work_rows, m.gate.cols, stream);
                if (gerr == hipSuccess) {
                    fused_gd_done = true;
                } else if (gerr != hipErrorNotSupported) {
                    return hip_check(gerr, "mistral5: mtp moe gate+down_proj", __FILE__, __LINE__);
                }
            }
            if (!fused_gd_done) {
                st = hip_check(launch_linear_matrix(m.gate, router_in, ws.router_logits, true, work_rows, ws, stream), "mistral5: mtp moe gate", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            st = hip_check(
                launch_router_sigmoid_topk(
                    ws.router_logits,
                    cfg.moe.use_load_balancing_bias ? static_cast<const float*>(m.router_biases.data) : nullptr,
                    ws.topk_ids, ws.topk_weights, work_rows,
                    cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.routed_scale, cfg.moe.router_bias_space, stream),
                "mistral5: mtp moe router", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (!fused_gd_done) {
                st = run_linear_single(m.down_proj, router_in, ws.latent_in, "mistral5: mtp moe down_proj");
                if (!st.ok()) return st;
            }

            const bool use_split_p2p =
                residency_->mk_enabled && work_rows >= 1u && work_rows <= kMistral5MaxBatchRows &&
                residency_->tp_size == 2u && residency_->p2p_enabled && LD <= 4096u &&
                static_cast<std::uint64_t>(work_rows) * LD <= residency_->p2p_comm_slot_elems;
            bool mk_routed_ok = false;
            const bool use_mtp_moe_exl3_mk =
                residency_->mk_enabled && work_rows >= 1u && work_rows <= 16u &&
                m.routed.format == RoutedExpertFormat::Exl3Int8;
            if (use_mtp_moe_exl3_mk || use_mk) {
                const hipError_t mk_err = (m.routed.format == RoutedExpertFormat::Exl3Int8)
                    ? launch_moe_routed_exl3_mk_forward(
                          m.routed.w1_exl3, m.routed.w2_exl3,
                          ws.latent_in, ws.topk_ids, ws.topk_weights,
                          ws.latent_acc, ws, work_rows,
                          cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                          cfg.squared_relu_tanh_clamp_scale, use_split_p2p, stream)
                    : launch_moe_routed_mxfp4_mk_forward(
                          m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                          ws.latent_in, ws.topk_ids, ws.topk_weights,
                          ws.latent_acc, ws, work_rows,
                          cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                          cfg.squared_relu_tanh_clamp_scale, use_split_p2p, stream);
                if (mk_err == hipSuccess) {
                    mk_routed_ok = true;
                } else if (mk_err != hipErrorNotSupported) {
                    return hip_check(mk_err, "mistral5: mtp moe routed mk", __FILE__, __LINE__);
                }
            }

            P2pSplitToken mtp_shared_tok{};
            if (use_split_p2p) {
                P2pSplitToken split_tok{};
                if (mk_routed_ok) {
                    st = team_->p2p_push_moe_combine_tp2(
                        rank, ws.moe_w2_out, ws.topk_weights, ws.latent_acc,
                        work_rows, cfg.moe.num_experts_per_tok, LD, split_tok);
                    if (!st.ok()) return st;
                } else {
                    if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                        st = run_mtp_routed_exl3(stream);
                    } else {
                        st = hip_check(
                            launch_moe_routed_mxfp4_forward(
                                m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                                ws.latent_in, ws.topk_ids, ws.topk_weights,
                                ws.latent_acc, ws, work_rows,
                                cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                                cfg.squared_relu_tanh_clamp_scale, stream),
                            "mistral5: mtp moe routed mxfp4", __FILE__, __LINE__);
                    }
                    if (!st.ok()) return st;
                    st = team_->p2p_push_bf16_tp2(
                        rank, ws.latent_acc, static_cast<std::uint64_t>(work_rows) * LD, split_tok, work_rows);
                    if (!st.ok()) return st;
                }

                st = run_linear_single(m.shared_w1, ffn_in_ptr, ws.shared_mid, "mistral5: mtp shared w1", true);
                if (!st.ok()) return st;
                st = run_linear_single(m.shared_w2, ws.shared_mid, ws.shared_out, "mistral5: mtp shared w2");
                if (!st.ok()) return st;

                const bool overlap_mtp_shared = is_last_layer && use_tp2_p2p_mtp;
                const bf16_t* norm_w = cfg.moe.expert_latent_rms_norm
                    ? static_cast<const bf16_t*>(m.latent_norm.data)
                    : nullptr;
                bf16_t* norm_dst = cfg.moe.expert_latent_rms_norm ? ws.latent_normed : nullptr;
                st = team_->p2p_acquire_reduce_rmsnorm_tp2(
                    rank, split_tok, ws.latent_acc, norm_w, norm_dst, work_rows, LD, cfg.norm_eps,
                    overlap_mtp_shared ? ws.shared_out : nullptr,
                    overlap_mtp_shared ? D : 0u,
                    overlap_mtp_shared ? &mtp_shared_tok : nullptr);
                if (!st.ok()) return st;

                const bf16_t* up_in = cfg.moe.expert_latent_rms_norm ? ws.latent_normed : ws.latent_acc;
                st = run_linear_single(m.up_proj, up_in, ws.routed_out, "mistral5: mtp moe up_proj");
                if (!st.ok()) return st;
            } else {
                if (!mk_routed_ok) {
                    if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                        st = run_mtp_routed_exl3(stream);
                    } else {
                        st = hip_check(
                            launch_moe_routed_mxfp4_forward(
                                m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                                ws.latent_in, ws.topk_ids, ws.topk_weights,
                                ws.latent_acc, ws, work_rows,
                                cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                                cfg.squared_relu_tanh_clamp_scale, stream),
                            "mistral5: mtp moe routed mxfp4", __FILE__, __LINE__);
                    }
                    if (!st.ok()) return st;
                }

                const bool overlap_shared =
                    !capturing && (rr.aux_stream != nullptr && rr.aux_start_ev != nullptr && rr.aux_done_ev != nullptr);
                hipStream_t shared_stream = overlap_shared ? rr.aux_stream : stream;
                if (overlap_shared) {
                    st = hip_check(hipEventRecord(rr.aux_start_ev, stream), "mistral5: mtp aux_start record", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(hipStreamWaitEvent(rr.aux_stream, rr.aux_start_ev, 0u), "mistral5: mtp aux_start wait", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(m.shared_w1, ffn_in_ptr, ws.shared_mid, false, work_rows, ws, shared_stream), "mistral5: mtp shared w1", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_clamped_relu2_bf16(ws.shared_mid, ws.shared_mid, static_cast<std::uint64_t>(work_rows) * tp.local_shared_hidden, cfg.squared_relu_tanh_clamp_scale, shared_stream), "mistral5: mtp shared act", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_linear_matrix(m.shared_w2, ws.shared_mid, ws.shared_out, false, work_rows, ws, shared_stream), "mistral5: mtp shared w2", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(hipEventRecord(rr.aux_done_ev, shared_stream), "mistral5: mtp aux_done record", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }

                st = team_->all_reduce_bf16(rank, ws.latent_acc, static_cast<std::uint64_t>(work_rows) * LD);
                if (!st.ok()) return st;

                const bf16_t* up_in = ws.latent_acc;
                if (cfg.moe.expert_latent_rms_norm) {
                    st = hip_check(
                        launch_rmsnorm_bf16(
                            ws.latent_acc, static_cast<const bf16_t*>(m.latent_norm.data),
                            ws.latent_normed, work_rows, LD, cfg.norm_eps, stream),
                        "mistral5: mtp moe latent_norm", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    up_in = ws.latent_normed;
                }
                if (overlap_shared && m.up_proj.format != MatrixStorageFormat::Bf16) {
                    st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: mtp aux_done wait pre-up", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
                st = run_linear_single(m.up_proj, up_in, ws.routed_out, "mistral5: mtp moe up_proj");
                if (!st.ok()) return st;

                if (overlap_shared) {
                    if (m.up_proj.format == MatrixStorageFormat::Bf16) {
                        st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: mtp aux_done wait", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }
                } else {
                    st = run_linear_single(m.shared_w1, ffn_in_ptr, ws.shared_mid, "mistral5: mtp shared w1", true);
                    if (!st.ok()) return st;
                    st = run_linear_single(m.shared_w2, ws.shared_mid, ws.shared_out, "mistral5: mtp shared w2");
                    if (!st.ok()) return st;
                }
            }

            if (is_last_layer && use_tp2_p2p_mtp) {
                st = team_->all_reduce_bf16_mtp_add_rmsnorm_tp2(
                    rank, ws.shared_out, residual_in, ws.routed_out,
                    static_cast<const bf16_t*>(mtp.norm.data),
                    nullptr, hidden_out, work_rows, D, cfg.norm_eps,
                    mtp_shared_tok.active ? &mtp_shared_tok : nullptr);
            } else {
                st = team_->all_reduce_bf16(rank, ws.shared_out, static_cast<std::uint64_t>(work_rows) * D);
                if (!st.ok()) return st;

                if (is_last_layer) {
                    st = hip_check(
                        launch_mtp_add_rmsnorm_bf16(
                            residual_in, ws.routed_out, ws.shared_out,
                            static_cast<const bf16_t*>(mtp.norm.data),
                            nullptr, hidden_out, work_rows, D, cfg.norm_eps, stream),
                        "mistral5: mtp final add+rmsnorm", __FILE__, __LINE__);
                } else {
                    st = hip_check(launch_add_bf16(ws.routed_out, ws.shared_out, ws.ffn_out, static_cast<std::uint64_t>(work_rows) * D, stream), "mistral5: mtp ffn sum", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                    st = hip_check(launch_add_bf16(residual_in, ws.ffn_out, ws.mtp_x, static_cast<std::uint64_t>(work_rows) * D, stream), "mistral5: mtp layer residual", __FILE__, __LINE__);
                }
            }
            if (!st.ok()) return st;
        } else {
            const auto& f = ml.dense_ffn;
            st = run_linear_single(f.w1, ffn_in_ptr, ws.dense_mid, "mistral5: mtp dense w1", true);
            if (!st.ok()) return st;
            st = run_linear_single(f.w2, ws.dense_mid, ws.ffn_out, "mistral5: mtp dense w2");
            if (!st.ok()) return st;
            st = team_->all_reduce_bf16(rank, ws.ffn_out, static_cast<std::uint64_t>(work_rows) * D);
            if (!st.ok()) return st;

            if (is_last_layer) {
                st = hip_check(
                    launch_mtp_add_rmsnorm_bf16(
                        residual_in, ws.ffn_out, nullptr,
                        static_cast<const bf16_t*>(mtp.norm.data),
                        nullptr, hidden_out, work_rows, D, cfg.norm_eps, stream),
                    "mistral5: mtp dense final add+rmsnorm", __FILE__, __LINE__);
            } else {
                st = hip_check(launch_add_bf16(residual_in, ws.ffn_out, ws.mtp_x, static_cast<std::uint64_t>(work_rows) * D, stream), "mistral5: mtp dense layer residual", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;
        }
        if (prune_downstream) {
            const std::uint32_t* row_indices = batch_desc != nullptr ? batch_desc->lane_last_row : nullptr;
            const std::uint32_t first_row = rows - proposal_rows;
            st = hip_check(
                launch_mtp_scatter_rows_bf16(
                    hidden_out, row_indices, first_row, ws.mtp_hidden_out, proposal_rows, D, stream),
                "mistral5: mtp proposal scatter", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }
    }

    if (compute_last_logits) {
        if (batch_desc != nullptr && gather_last_per_lane) {
            const bf16_t* lm_in = ws.mtp_hidden_out;
            if (rows != num_lanes) {
                st = hip_check(
                    launch_mtp_gather_rows_bf16(
                        ws.mtp_hidden_out, batch_desc->lane_last_row, ws.mtp_x, num_lanes, D, stream),
                    "mistral5: mtp gather_last_rows", __FILE__, __LINE__);
                if (!st.ok()) return st;
                lm_in = ws.mtp_x;
            }
            bool mtp_lm_fused = false;
            if (skip_logits_store && residency_->mk_enabled && num_lanes >= 1u && num_lanes <= kMistral5MaxConcurrentRequests) {
                const std::size_t scratch_floats =
                    static_cast<std::size_t>(ws.logits_max_rows) * tp.local_vocab_size;
                float* dst_vals = compute_last_top2 ? ws.mtp_top2_vals : ws.batch_argmax->values;
                std::int32_t* dst_ids = compute_last_top2 ? ws.mtp_top2_ids : ws.batch_argmax->ids;
                const hipError_t lm_err = launch_lm_head_fused_top2(
                    rr.weights.output_weight, lm_in, ws.logits_f32, scratch_floats,
                    dst_vals, dst_ids, num_lanes, tp.vocab_offset, compute_last_top2, stream);
                if (lm_err == hipSuccess) {
                    mtp_lm_fused = true;
                } else if (lm_err != hipErrorNotSupported) {
                    return hip_check(lm_err, "mistral5: mtp lm_head fused batched", __FILE__, __LINE__);
                }
            }
            if (!mtp_lm_fused) {
                st = hip_check(
                    launch_linear_matrix(rr.weights.output_weight, lm_in, ws.logits_f32, true, num_lanes, ws, stream,
                                         rr.weights.output_weight.format == MatrixStorageFormat::Bf16),
                    "mistral5: mtp lm_head batched", __FILE__, __LINE__);
                if (!st.ok()) return st;
                const std::size_t red_bytes =
                    static_cast<std::size_t>(ws.max_batch_rows) *
                    std::max<std::size_t>(D, cfg.moe.expert_latent_dim) * sizeof(bf16_t);
                if (compute_last_top2) {
                    st = hip_check(
                        launch_top2_f32(
                            ws.logits_f32, ws.mtp_top2_vals, ws.mtp_top2_ids,
                            num_lanes, tp.local_vocab_size, tp.vocab_offset, stream,
                            ws.tp_reduce_buf, red_bytes, true),
                        "mistral5: mtp top2 batched", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                } else if (skip_logits_store) {
                    st = hip_check(
                        launch_argmax_f32(
                            ws.logits_f32, ws.batch_argmax->values, ws.batch_argmax->ids,
                            num_lanes, tp.local_vocab_size, tp.vocab_offset, stream,
                            ws.tp_reduce_buf, red_bytes),
                        "mistral5: mtp argmax batched", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            }
        } else {
            const bf16_t* last_h = ws.mtp_hidden_out + static_cast<std::size_t>(rows - 1u) * D;
            bool mtp_lm_fused = false;
            if (compute_last_top2 && skip_logits_store && residency_->mk_enabled) {
                const std::size_t scratch_floats =
                    static_cast<std::size_t>(ws.logits_max_rows) * tp.local_vocab_size;
                const hipError_t lm_err = launch_lm_head_fused_top2(
                    rr.weights.output_weight, last_h, ws.logits_f32, scratch_floats,
                    ws.mtp_top2_vals, ws.mtp_top2_ids, 1u, tp.vocab_offset, true, stream);
                if (lm_err == hipSuccess) {
                    mtp_lm_fused = true;
                } else if (lm_err != hipErrorNotSupported) {
                    return hip_check(lm_err, "mistral5: mtp lm_head fused top2", __FILE__, __LINE__);
                }
            }
            if (!mtp_lm_fused) {
                st = hip_check(
                    launch_linear_matrix(rr.weights.output_weight, last_h, ws.logits_f32, true, 1u, ws, stream),
                    "mistral5: mtp lm_head", __FILE__, __LINE__);
                if (!st.ok()) return st;
                if (compute_last_top2) {
                    const std::size_t red_bytes =
                        static_cast<std::size_t>(ws.max_batch_rows) *
                        std::max<std::size_t>(D, cfg.moe.expert_latent_dim) * sizeof(bf16_t);
                    st = hip_check(
                        launch_top2_f32(
                            ws.logits_f32, ws.mtp_top2_vals, ws.mtp_top2_ids,
                            1u, tp.local_vocab_size, tp.vocab_offset, stream,
                            ws.tp_reduce_buf, red_bytes, true),
                        "mistral5: mtp top2", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            }
        }
    }
    if (needs_p2p_chunk_barrier(residency_->tp_size, batch_desc != nullptr,
                                compute_last_logits && gather_last_per_lane)) {
        return team_->finish_p2p_chunk(rank);
    }
    return Status::make_ok();
}

Status Executor::forward_mtp_chunk(
    std::span<const std::int32_t> tokens,
    bool compute_last_logits,
    bool compute_last_top2,
    bool use_target_final_hidden_as_prev,
    std::uint32_t slot_id,
    bool skip_logits_store, ImageRows images) {
    const std::uint32_t rows = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t base_mtp_pos = !slot_pool_.uses_page_table()
        ? residency_->ranks[0].state.mtp_seq_len
        : slot_pool_.slot(slot_id).mtp_seq_len;
    const auto& rr0 = residency_->ranks[0];
    if (tokens.empty() || tokens.size() > rr0.ws.max_batch_rows || base_mtp_pos > rr0.state.max_seq_len ||
        tokens.size() > rr0.state.max_seq_len - base_mtp_pos) {
        return Status::invalid_argument("mistral5: invalid MTP chunk size", __FILE__, __LINE__);
    }
    if (slot_pool_.uses_page_table()) {
        Status sync_st = sync_page_tables();
        if (!sync_st.ok()) return sync_st;
    }
    mcu_hip_stream_dirty_ = true;
    const DsaConfig& mdsa = residency_->config.mtp.dsa.enabled
        ? residency_->config.mtp.dsa
        : residency_->config.dsa;
    const std::uint32_t topk = std::min(mdsa.topk, residency_->ranks[0].state.max_seq_len);
    const bool sparse_topk_active = (base_mtp_pos + rows > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, base_mtp_pos + rows - 1u);

    const bool can_graph =
        images.positions.empty() && slot_id == 0u &&
        residency_->max_concurrent_requests == 1u &&
        residency_->graph_enabled &&
        graph_cache_ != nullptr &&
        !graph_cache_->is_capture_disabled() &&
        !use_target_final_hidden_as_prev &&
        rows >= 1u &&
        rows <= kMistral5GraphMaxRows &&
        rows <= 1u &&
        rows <= residency_->ranks[0].ws.dsa_score_rows &&
        !(residency_->tp_size > 1u && !residency_->p2p_enabled);

    if (can_graph) {
        const Mistral5GraphKey key = make_graph_key(
            rows, compute_last_logits, false, residency_->dcp_enabled, sparse_topk_active,
            false, true, compute_last_top2, 1u, false, false, skip_logits_store, dcp_packed_topk);
        Mistral5GraphEntry* entry = graph_cache_->find(key);
        if (entry != nullptr) {
            Status replay_st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(tokens, base_mtp_pos, rr.dcp, topk, key.graph_mode);
                Status st = upload_step_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(entry->exec[rank], rr.stream),
                    "mistral5: mtp hipGraphLaunch replay", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.mtp_seq_len = base_mtp_pos + rows;
                return Status::make_ok();
            });
            if (!replay_st.ok()) return replay_st;
            graph_cache_->record_replay(*entry);
            return Status::make_ok();
        }

        graph_cache_->prepare_insert();
        std::array<hipGraphExec_t, kMaxTpRanks> cap_exec{};
        std::array<int, kMaxTpRanks> cap_devs{};
        std::array<bool, kMaxTpRanks> cap_ok{};
        Status cap_run = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            cap_devs[rank] = rr.device_id;
            if (rr.cpu_moe) rr.cpu_moe->warm_up();
            cap_exec[rank] = capture_graph(rr.stream, [&] {
                return run_mtp_rank_chunk(
                    rank, rows, base_mtp_pos, compute_last_logits, compute_last_top2,
                    false, true, rr.ws.step_desc, sparse_topk_active,
                    nullptr, 1u, 0u, false, false, skip_logits_store, dcp_packed_topk);
            });
            cap_ok[rank] = cap_exec[rank] != nullptr;
            return Status::make_ok();
        });

        bool all_captured = cap_run.ok();
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!cap_ok[r]) all_captured = false;
        }
        if (all_captured) {
            Mistral5GraphEntry new_entry{};
            new_entry.key = key;
            new_entry.exec = cap_exec;
            new_entry.device_ids = cap_devs;
            new_entry.tp_size = residency_->tp_size;
            Mistral5GraphEntry& stored = graph_cache_->insert(std::move(new_entry));

            Status first_launch = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(tokens, base_mtp_pos, rr.dcp, topk, key.graph_mode);
                Status st = upload_step_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(stored.exec[rank], rr.stream),
                    "mistral5: mtp hipGraphLaunch initial", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.mtp_seq_len = base_mtp_pos + rows;
                return Status::make_ok();
            });
            if (!first_launch.ok()) return first_launch;
            return Status::make_ok();
        }

        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (cap_exec[r] != nullptr) {
                (void)hipSetDevice(cap_devs[r]);
                (void)hipGraphExecDestroy(cap_exec[r]);
                cap_exec[r] = nullptr;
            }
        }
        if (!cap_run.ok()) return cap_run;
        graph_cache_->disable_capture();
        graph_cache_->record_fallback();
    }

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = hip_check(
            hipMemcpyAsync(rr.ws.token_ids, tokens.data(), rows * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, rr.stream),
            "mistral5: mtp H2D token_ids", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = run_mtp_rank_chunk(
            rank, rows, base_mtp_pos, compute_last_logits, compute_last_top2,
            use_target_final_hidden_as_prev, false, nullptr, sparse_topk_active,
            nullptr, 1u, slot_id, false, false, skip_logits_store, dcp_packed_topk, images);
        if (!st.ok()) return st;
        if (slot_id == 0u) rr.state.mtp_seq_len = base_mtp_pos + rows;
        return Status::make_ok();
    });
}

Status Executor::forward_mtp_batch(
    const Mistral5BatchDescriptor& host_desc,
    bool compute_last_logits,
    bool compute_last_top2,
    bool gather_last_per_lane,
    bool gather_slot_prev_hidden,
    bool skip_logits_store) {
    const std::uint32_t rows = host_desc.num_rows;
    const std::uint32_t num_lanes = host_desc.num_lanes;
    if (rows == 0u || num_lanes == 0u || rows > residency_->ranks[0].ws.max_batch_rows ||
        rows > kMistral5MaxBatchRows || num_lanes > kMistral5MaxConcurrentRequests) {
        return Status::invalid_argument("mistral5: invalid MTP batch dimensions", __FILE__, __LINE__);
    }
    Status sync_st = sync_page_tables();
    if (!sync_st.ok()) return sync_st;
    mcu_hip_stream_dirty_ = true;

    const DsaConfig& mdsa = residency_->config.mtp.dsa.enabled
        ? residency_->config.mtp.dsa
        : residency_->config.dsa;
    const std::uint32_t topk = std::min(mdsa.topk, residency_->ranks[0].state.max_seq_len);
    const bool sparse_topk_active = (host_desc.max_row_pos + 1u > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, host_desc.max_row_pos);
    mcu_hip_stream_dirty_ = true;

    const bool can_graph =
        residency_->graph_enabled &&
        graph_cache_ != nullptr &&
        !graph_cache_->is_capture_disabled() &&
        rows == num_lanes &&
        rows <= residency_->ranks[0].ws.dsa_score_rows &&
        !(residency_->tp_size > 1u && !residency_->p2p_enabled);

    if (can_graph) {
        const Mistral5GraphKey key = make_graph_key(
            rows, compute_last_logits, gather_slot_prev_hidden, residency_->dcp_enabled, sparse_topk_active,
            false, true, compute_last_top2, num_lanes, true, gather_last_per_lane,
            skip_logits_store, dcp_packed_topk);
        Mistral5GraphEntry* entry = graph_cache_->find(key);
        if (entry != nullptr) {
            Status replay_st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status st = upload_batch_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(entry->exec[rank], rr.stream),
                    "mistral5: mtp batch hipGraphLaunch replay", __FILE__, __LINE__);
                return finish_batch(*team_, rr, skip_logits_store && !compute_last_top2, std::move(st));
            });
            if (!replay_st.ok()) return replay_st;
            graph_cache_->record_replay(*entry);
            return Status::make_ok();
        }

        graph_cache_->prepare_insert();
        std::array<hipGraphExec_t, kMaxTpRanks> cap_exec{};
        std::array<int, kMaxTpRanks> cap_devs{};
        std::array<bool, kMaxTpRanks> cap_ok{};
        Status cap_run = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            cap_devs[rank] = rr.device_id;
            if (rr.cpu_moe) rr.cpu_moe->warm_up();
            cap_exec[rank] = capture_graph(rr.stream, [&] {
                return run_mtp_rank_chunk(
                    rank, rows, 0u, compute_last_logits, compute_last_top2,
                    false, true, nullptr, sparse_topk_active,
                    rr.ws.batch_desc, num_lanes, 0u, gather_last_per_lane, gather_slot_prev_hidden,
                    skip_logits_store, dcp_packed_topk);
            });
            cap_ok[rank] = cap_exec[rank] != nullptr;
            return Status::make_ok();
        });

        bool all_captured = cap_run.ok();
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!cap_ok[r]) all_captured = false;
        }
        if (all_captured) {
            Mistral5GraphEntry new_entry{};
            new_entry.key = key;
            new_entry.exec = cap_exec;
            new_entry.device_ids = cap_devs;
            new_entry.tp_size = residency_->tp_size;
            Mistral5GraphEntry& stored = graph_cache_->insert(std::move(new_entry));

            Status first_launch = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status st = upload_batch_descriptor(rr, host_desc);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(stored.exec[rank], rr.stream),
                    "mistral5: mtp batch hipGraphLaunch initial", __FILE__, __LINE__);
                return finish_batch(*team_, rr, skip_logits_store && !compute_last_top2, std::move(st));
            });
            if (!first_launch.ok()) return first_launch;
            return Status::make_ok();
        }

        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (cap_exec[r] != nullptr) {
                (void)hipSetDevice(cap_devs[r]);
                (void)hipGraphExecDestroy(cap_exec[r]);
                cap_exec[r] = nullptr;
            }
        }
        if (!cap_run.ok()) return cap_run;
        graph_cache_->disable_capture();
        graph_cache_->record_fallback();
    }

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = upload_batch_descriptor(rr, host_desc);
        if (!st.ok()) return st;
        st = run_mtp_rank_chunk(
            rank, rows, 0u, compute_last_logits, compute_last_top2,
            false, false, nullptr, sparse_topk_active,
            rr.ws.batch_desc, num_lanes, 0u, gather_last_per_lane, gather_slot_prev_hidden,
            skip_logits_store, dcp_packed_topk);
        return finish_batch(*team_, rr, skip_logits_store && !compute_last_top2, std::move(st));
    });
}

Status Executor::commit_verify_state(
    std::uint32_t base_pos,
    std::uint32_t total_rows,
    std::uint32_t accepted_drafts) {
    const Mistral5Config& cfg = residency_->config;
    const bool need_gdp_rollback = (accepted_drafts + 1u < total_rows) && cfg.gdp.enabled;
    const std::uint32_t committed_seq_len = base_pos + accepted_drafts + 1u;
    const std::uint32_t hist = cfg.gdp.conv_kernel_size > 1u ? (cfg.gdp.conv_kernel_size - 1u) : 1u;
    mcu_hip_stream_dirty_ = true;

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        if (need_gdp_rollback) {
            const std::size_t ssm_elems =
                static_cast<std::size_t>(rr.tp.local_gdp_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
            const std::size_t q_elems =
                static_cast<std::size_t>(rr.tp.local_gdp_qk_heads) * cfg.gdp.qk_head_dim * hist;
            const std::size_t k_elems = q_elems * cfg.gdp.num_householder;
            const std::size_t v_elems =
                static_cast<std::size_t>(rr.tp.local_gdp_v_heads) * cfg.gdp.num_householder * cfg.gdp.v_head_dim * hist;
            for (std::size_t gi = 0u; gi < rr.state.gdp_ssm_states.size(); ++gi) {
                Status st = hip_check(
                    launch_gdp_commit_snapshot_f32(
                        rr.state.gdp_ssm_snapshots[gi], rr.state.gdp_ssm_states[gi],
                        ssm_elems, accepted_drafts, rr.stream),
                    "mistral5: commit gdp ssm snapshot", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    launch_gdp_commit_snapshot_bf16(
                        rr.state.gdp_q_conv_snapshots[gi], rr.state.gdp_q_conv_states[gi],
                        q_elems, accepted_drafts, rr.stream),
                    "mistral5: commit gdp q_conv snapshot", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    launch_gdp_commit_snapshot_bf16(
                        rr.state.gdp_k_conv_snapshots[gi], rr.state.gdp_k_conv_states[gi],
                        k_elems, accepted_drafts, rr.stream),
                    "mistral5: commit gdp k_conv snapshot", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    launch_gdp_commit_snapshot_bf16(
                        rr.state.gdp_v_conv_snapshots[gi], rr.state.gdp_v_conv_states[gi],
                        v_elems, accepted_drafts, rr.stream),
                    "mistral5: commit gdp v_conv snapshot", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
        }
        // O(1) MQA KV & DSA Indexer rollback (valid for both dcp=0 and dcp=1).
        rr.state.seq_len = committed_seq_len;
        return Status::make_ok();
    });
}

Status Executor::rollback_mtp_seq_len(std::uint32_t committed_mtp_len) {
    for (auto& rr : residency_->ranks) {
        rr.state.mtp_seq_len = committed_mtp_len;
    }
    return Status::make_ok();
}

bool gpu_gumbel_row_eligible_for_topology(
    const scheduling::SamplingConfig& sampling,
    std::uint32_t tp_size,
    bool p2p_enabled) noexcept {
    if (sampling.presence_penalty != 0.0f) return false;
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) return false;
    if (!(sampling.top_p > 0.0f && sampling.top_p <= 1.0f) ||
        !(sampling.min_p >= 0.0f && sampling.min_p <= 1.0f)) return false;
    if (sampling.temperature == 0.0f) return true;
    if (sampling.top_p < 1.0f && tp_size != 1u && !(tp_size == 2u && p2p_enabled)) return false;
    return sampling.top_k == 0u;
}

bool Executor::gpu_gumbel_row_eligible(const scheduling::SamplingConfig& sampling) noexcept {
    if (residency_ == nullptr) return false;
    return gpu_gumbel_row_eligible_for_topology(
        sampling, residency_->tp_size, residency_->p2p_enabled);
}

Status Executor::sample_rows_gpu_gumbel_coupled(
    std::uint32_t rows,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax,
    std::span<const std::int32_t> precomputed_first_id) {
    if (rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        samplings.size() < rows || sample_indices.size() < rows || out_tokens.size() < rows ||
        (!precomputed_lmax.empty() && precomputed_lmax.size() != rows) ||
        (!precomputed_first_id.empty() && precomputed_first_id.size() != rows)) {
        return Status::invalid_argument("mistral5: invalid GPU sampling batch", __FILE__, __LINE__);
    }
    const auto top_p_row = [&](std::uint32_t r) {
        return samplings[r].temperature > 0.0f && samplings[r].top_p < 1.0f;
    };
    for (std::uint32_t start = 0u; start < rows;) {
        const bool top_p = top_p_row(start);
        std::uint32_t end = start + 1u;
        while (end < rows && top_p_row(end) == top_p) ++end;
        const auto count = end - start;
        const auto configs = samplings.subspan(start, count);
        const auto indices = sample_indices.subspan(start, count);
        auto tokens = out_tokens.subspan(start, count);
        const auto lmax_sub = precomputed_lmax.empty()
            ? precomputed_lmax
            : precomputed_lmax.subspan(start, count);
        const auto first_sub = precomputed_first_id.empty()
            ? precomputed_first_id
            : precomputed_first_id.subspan(start, count);
        const Status st = top_p
            ? sample_rows_gpu_top_p(count, configs, indices, tokens, lmax_sub, first_sub, start)
            : sample_rows_gpu_gumbel_coupled_legacy(
                  count, configs, indices, tokens, lmax_sub, start);
        if (!st.ok()) return st;
        start = end;
    }
    return Status::make_ok();
}

Status Executor::ensure_top_p_workspace(std::uint32_t rows) {
    if (residency_->tp_size == 1u) return Status::make_ok();
    if (rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        rows > residency_->ranks[0].ws.max_batch_rows) {
        return Status::invalid_argument("mistral5: invalid Top-P workspace rows", __FILE__, __LINE__);
    }
    if (residency_->top_p_logits_f32 != nullptr && residency_->top_p_logits_rows >= rows) {
        return Status::make_ok();
    }
    RankResidency& rr = residency_->ranks[0];
    Status st = hip_check(hipSetDevice(rr.device_id), "mistral5: Top-P device select", __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = hip_check(hipStreamSynchronize(rr.stream), "mistral5: Top-P workspace drain", __FILE__, __LINE__);
    if (!st.ok()) return st;
    const std::size_t bytes = static_cast<std::size_t>(rows) * residency_->config.vocab_size * sizeof(float);
    void* allocation = nullptr;
    const hipError_t alloc_err = hipExtMallocWithFlags(&allocation, bytes, hipDeviceMallocFinegrained);
    if (alloc_err != hipSuccess) {
        return Status::hip_error("mistral5: fine-grained Top-P logits allocation failed", hipGetErrorString(alloc_err), __FILE__, __LINE__);
    }
    if (residency_->top_p_logits_f32 != nullptr) {
        if (mcu_v2_) mcu_v2_->invalidate_top_p_plans();
        const hipError_t free_err = hipFree(residency_->top_p_logits_f32);
        if (free_err != hipSuccess) {
            (void)hipFree(allocation);
            return Status::hip_error("mistral5: hipFree old Top-P logits failed", hipGetErrorString(free_err), __FILE__, __LINE__);
        }
    }
    residency_->top_p_logits_f32 = static_cast<float*>(allocation);
    residency_->top_p_logits_rows = rows;
    return Status::make_ok();
}

Status Executor::sample_rows_gpu_top_p(
    std::uint32_t rows,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax,
    std::span<const std::int32_t> precomputed_first_id,
    std::uint32_t row_offset) {
    if (rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        row_offset > residency_->ranks[0].ws.logits_max_rows ||
        rows > residency_->ranks[0].ws.logits_max_rows - row_offset ||
        samplings.size() < rows || sample_indices.size() < rows || out_tokens.size() < rows) {
        return Status::invalid_argument("mistral5: invalid GPU Top-P batch size", __FILE__, __LINE__);
    }
    const std::uint32_t tp_size = residency_->tp_size;
    if (tp_size == 0u || tp_size > kMaxTpRanks) {
        return Status::invalid_state("mistral5: invalid Top-P topology", __FILE__, __LINE__);
    }
    std::array<TopPDistributedRankView, kMaxTpRanks> rank_views{};
    for (std::uint32_t rk = 0u; rk < tp_size; ++rk) {
        const RankResidency& rr = residency_->ranks[rk];
        if (row_offset > rr.ws.logits_max_rows || rows > rr.ws.logits_max_rows - row_offset ||
            rr.ws.top_p_scratch == nullptr) {
            return Status::invalid_state("mistral5: invalid Top-P rank shard", __FILE__, __LINE__);
        }
        rank_views[rk] = TopPDistributedRankView{
            rr.device_id,
            rr.stream,
            rr.ws.logits_f32 + static_cast<std::size_t>(row_offset) * rr.tp.local_vocab_size,
            rr.tp.local_vocab_size,
            rr.tp.vocab_offset,
            rr.ws.top_p_scratch,
            kMistral5TopPScratchBytes,
            rk < residency_->host_top_p_staging.size() ? residency_->host_top_p_staging[rk] : nullptr,
            kMistral5TopPHostStagingBytes};
    }
    return sample_rows_top_p_distributed(
        std::span<const TopPDistributedRankView>(rank_views.data(), tp_size),
        team_.get(),
        rows,
        residency_->config.vocab_size,
        samplings,
        sample_indices,
        out_tokens,
        precomputed_lmax,
        precomputed_first_id);
}

Status Executor::sample_rows_gpu_gumbel_coupled_legacy(
    std::uint32_t rows,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax,
    std::uint32_t row_offset) {
    if (rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        row_offset > residency_->ranks[0].ws.logits_max_rows ||
        rows > residency_->ranks[0].ws.logits_max_rows - row_offset ||
        samplings.size() < rows || sample_indices.size() < rows || out_tokens.size() < rows) {
        return Status::invalid_argument("mistral5: invalid GPU gumbel batch size", __FILE__, __LINE__);
    }

    const std::size_t scratch_bytes =
        static_cast<std::size_t>(residency_->ranks[0].ws.max_batch_rows) *
        std::max<std::size_t>(residency_->config.dim, residency_->config.moe.expert_latent_dim) *
        sizeof(bf16_t);
    if (!precomputed_lmax.empty() && precomputed_lmax.size() != rows) {
        return Status::invalid_argument("mistral5: invalid precomputed maximum count", __FILE__, __LINE__);
    }
    const bool use_precomputed = !precomputed_lmax.empty();
    GumbelCoupledBatchParams params{};
    if (use_precomputed) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (!std::isfinite(precomputed_lmax[r])) {
                return Status::invalid_argument("no finite logits available for sampling", __FILE__, __LINE__);
            }
            params.lmax[r] = precomputed_lmax[r];
        }
    } else {
        std::array<std::array<float, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_max{};
        std::array<std::array<std::int32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_stat{};
        Status st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const float* logits = rr.ws.logits_f32 +
                static_cast<std::size_t>(row_offset) * rr.tp.local_vocab_size;
            Status s = hip_check(
                launch_row_max_validate_f32(
                    logits, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                    rows, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes),
                "mistral5: row_max_validate_f32", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(
                hipMemcpyAsync(rank_max[rank].data(), rr.ws.tp_argmax_vals,
                               rows * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H row max", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(
                hipMemcpyAsync(rank_stat[rank].data(), rr.ws.tp_argmax_ids,
                               rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H row status", __FILE__, __LINE__);
            if (!s.ok()) return s;
            return hip_check(hipStreamSynchronize(rr.stream), "mistral5: row max sync", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;

        for (std::uint32_t r = 0u; r < rows; ++r) {
            bool any_fin = false;
            float gmax = -3.402823466e+38f;
            for (std::uint32_t rk = 0u; rk < residency_->tp_size; ++rk) {
                if (rank_stat[rk][r] < 0) {
                    return Status::invalid_argument("NaN or positive infinity in logits", __FILE__, __LINE__);
                }
                if (rank_stat[rk][r] > 0) {
                    if (!any_fin || rank_max[rk][r] > gmax) {
                        gmax = rank_max[rk][r];
                        any_fin = true;
                    }
                }
            }
            if (!any_fin || !std::isfinite(gmax)) {
                return Status::invalid_argument("no finite logits available for sampling", __FILE__, __LINE__);
            }
            params.lmax[r] = gmax;
        }
    }

    for (std::uint32_t r = 0u; r < rows; ++r) {
        params.temperature[r] = samplings[r].temperature;
        params.min_delta[r] = samplings[r].temperature > 0.0f
            ? runtime::min_p_logit_delta_floor(samplings[r].temperature, samplings[r].min_p)
            : 0.0f;
        params.seed[r] = samplings[r].seed;
        params.sample_index[r] = sample_indices[r];
    }
    std::array<std::array<float, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_score{};
    std::array<std::array<std::int32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_id{};
    Status st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        const float* logits = rr.ws.logits_f32 +
            static_cast<std::size_t>(row_offset) * rr.tp.local_vocab_size;
        Status s = hip_check(
            launch_gumbel_coupled_sample_f32(
                logits, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                rows, rr.tp.local_vocab_size, rr.tp.vocab_offset, params, rr.stream,
                rr.ws.tp_reduce_buf, scratch_bytes),
            "mistral5: gumbel_coupled_sample_f32", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(
            hipMemcpyAsync(rank_score[rank].data(), rr.ws.tp_argmax_vals,
                           rows * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
            "mistral5: D2H gumbel score", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(
            hipMemcpyAsync(rank_id[rank].data(), rr.ws.tp_argmax_ids,
                           rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream),
            "mistral5: D2H gumbel id", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check(hipStreamSynchronize(rr.stream), "mistral5: gumbel sync", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    for (std::uint32_t r = 0u; r < rows; ++r) {
        float best_s = -3.402823466e+38f;
        std::int32_t best_id = -1;
        for (std::uint32_t rk = 0u; rk < residency_->tp_size; ++rk) {
            const std::int32_t cid = rank_id[rk][r];
            if (cid < 0) continue;
            const float cs = rank_score[rk][r];
            if (best_id < 0 || cs > best_s || (cs == best_s && cid < best_id)) {
                best_s = cs;
                best_id = cid;
            }
        }
        if (best_id < 0) {
            return Status::invalid_state("mistral5: GPU gumbel sampling selected no token", __FILE__, __LINE__);
        }
        out_tokens[r] = best_id;
    }
    return Status::make_ok();
}

Result<std::int32_t> Executor::prefill_speculative(
    std::span<const std::int32_t> prompt,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t sample_index, SamplingContext context, ImageRows images) {
    const Status valid = validate_tokens(prompt);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    if (!images.valid_for(prompt, residency_->config) || (!images.positions.empty() && seq_len())) {
        return Status::invalid_argument("mistral5: invalid image embeddings", __FILE__, __LINE__);
    }
    if (mtp_enabled() && (seq_len() != 0u || mtp_seq_len() != 0u)) {
        return Status::invalid_state("mistral5: reset before speculative prefill", __FILE__, __LINE__);
    }
    const bool sync_mtp = mtp_enabled();
    const bool is_greedy = sampling.temperature <= 0.0f && sampling.presence_penalty == 0.0f && context.mask.empty();
    const std::uint32_t D = residency_->config.dim;

    std::size_t off = 0u;
    while (off < prompt.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, prompt.size() - off);
        const bool is_last = (off + n == prompt.size());
        Status st = forward_chunk(
            prompt.subspan(off, n),
            false,
            is_last && is_greedy,
            false,
            0u,
            is_last, images);
        if (!st.ok()) return st;

        if (sync_mtp) {
            if (!is_last) {
                st = forward_mtp_chunk(
                    prompt.subspan(off + 1u, n), false, false, true, 0u, false, images);
                if (!st.ok()) return st;
            } else {
                if (n > 1u) {
                    st = forward_mtp_chunk(
                        prompt.subspan(off + 1u, n - 1u), false, false, true, 0u, false, images);
                    if (!st.ok()) return st;
                }
                st = team_->run([&](std::uint32_t rank) -> Status {
                    RankResidency& rr = residency_->ranks[rank];
                    const bf16_t* src = rr.ws.final_hidden + static_cast<std::size_t>(n - 1u) * D;
                    return hip_check(
                        hipMemcpyAsync(rr.ws.mtp_prev_hidden, src, D * sizeof(bf16_t),
                                       hipMemcpyDeviceToDevice, rr.stream),
                        "mistral5: D2D prefill mtp_prev_hidden", __FILE__, __LINE__);
                });
                if (!st.ok()) return st;
            }
        }
        off += n;
    }

    std::int32_t first_tok = 0;
    if (is_greedy) {
        Status st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            float val = 0.0f;
            std::int32_t id = 0;
            Status s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H prefill argmax val", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipMemcpyAsync(&id, rr.ws.tp_argmax_ids, sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H prefill argmax id", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: prefill argmax sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            std::int32_t out_id = 0;
            s = team_->all_reduce_argmax(rank, val, id, out_id);
            if (!s.ok()) return s;
            if (rank == 0u) first_tok = out_id;
            return Status::make_ok();
        });
        if (!st.ok()) return st;
    } else if (context.mask.empty() && gpu_gumbel_row_eligible(sampling)) {
        const std::array<scheduling::SamplingConfig, 1u> sc{sampling};
        const std::array<std::uint64_t, 1u> si{sample_index};
        std::array<std::int32_t, 1u> out_t{0};
        Status st = sample_rows_gpu_gumbel_coupled(1u, sc, si, out_t);
        if (!st.ok()) return st;
        first_tok = out_t[0];
    } else {
        std::vector<float> full_logits(residency_->config.vocab_size, 0.0f);
        Status st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            Status s = hip_check(
                hipMemcpyAsync(full_logits.data() + rr.tp.vocab_offset, rr.ws.logits_f32,
                               rr.tp.local_vocab_size * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H prefill logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            return hip_check(hipStreamSynchronize(rr.stream), "mistral5: prefill logits sync", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;
        st = context.apply(full_logits, sampling.presence_penalty, {}, logit_scratch_words_);
        if (!st.ok()) return st;
        Status sst = runtime::sample_gumbel_coupled_host(
            full_logits.data(), residency_->config.vocab_size, sampling, sample_index, first_tok);
        if (!sst.ok()) return sst;
    }

    pending_mtp_tokens_.clear();
    if (sync_mtp) {
        pending_mtp_tokens_.push_back(first_tok);
        mtp_synced_ = true;
    }
    if (ngram_enabled_) {
        ngram_matcher_.reset();
        ngram_matcher_.ingest_span(prompt);
        ngram_matcher_.ingest(first_tok);
    }
    return first_tok;
}

namespace {

std::uint32_t resolve_mcu_v2_sampling_mode(
    const scheduling::SamplingConfig& sampling,
    std::uint32_t tp_size,
    bool p2p_enabled,
    bool allow_top_p) noexcept {
    if (sampling.presence_penalty != 0.0f) return 0xFFFFFFFFu;
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) return 0xFFFFFFFFu;
    if (!(sampling.top_p > 0.0f && sampling.top_p <= 1.0f) ||
        !(sampling.min_p >= 0.0f && sampling.min_p <= 1.0f)) {
        return 0xFFFFFFFFu;
    }
    if (sampling.temperature == 0.0f) return mcu_v2::kM5SamplingModeGreedy;
    if (sampling.top_k != 0u) return 0xFFFFFFFFu;
    if (sampling.top_p == 1.0f) return mcu_v2::kM5SamplingModeGumbel;
    if (allow_top_p && (tp_size == 1u || (tp_size == 2u && p2p_enabled))) {
        return mcu_v2::kM5SamplingModeTopP;
    }
    return 0xFFFFFFFFu;
}

void fill_mcu_v2_gumbel_lane(
    mcu_v2::M5GumbelDynParams& p,
    std::uint32_t lane,
    const scheduling::SamplingConfig& sc,
    std::uint64_t sample_index) noexcept {
    p.lane_temperature[lane] = sc.temperature;
    p.lane_min_delta[lane] = sc.temperature > 0.0f
        ? runtime::min_p_logit_delta_floor(sc.temperature, sc.min_p) : 0.0f;
    p.lane_top_p[lane] = sc.top_p;
    p.lane_min_p[lane] = sc.min_p;
    p.lane_seed[lane] = sc.seed;
    p.lane_base_sample_index[lane] = sample_index;
    p.temperature[lane] = sc.temperature;
    p.min_delta[lane] = p.lane_min_delta[lane];
    p.top_p[lane] = sc.top_p;
    p.min_p[lane] = sc.min_p;
    p.seed[lane] = sc.seed;
    p.sample_index[lane] = sample_index;
}

}

Result<bool> Executor::try_mcu_v2_single_slot_ar(
    std::int32_t pending_token,
    std::uint32_t max_remaining_tokens,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t base_sample_index,
    bool ignore_eos,
    bool allow_burst,
    SpeculativeRoundResult& out) {
    if (mcu_v2_ == nullptr || !mcu_v2_->available() || p2p_aborted()) return false;
    if (residency_->max_concurrent_requests != 1u || slot_pool_.uses_page_table()) return false;
    if (residency_->tp_size > 1u && !residency_->p2p_enabled) return false;
    if (residency_->ranks[0].ws.dsa_score_rows < 1u) return false;

    const std::uint32_t sampling_mode = resolve_mcu_v2_sampling_mode(
        sampling, residency_->tp_size, residency_->p2p_enabled, true);
    if (sampling_mode == 0xFFFFFFFFu) return false;
    const bool is_greedy = (sampling_mode == mcu_v2::kM5SamplingModeGreedy);
    if (!is_greedy && residency_->ranks[0].ws.logits_max_rows < 1u) return false;
    if (sampling_mode == mcu_v2::kM5SamplingModeTopP) {
        if (residency_->tp_size == 2u && (residency_->config.vocab_size % 2u != 0u)) return false;
        Status wst = ensure_top_p_workspace(1u);
        if (!wst.ok()) return false;
    }

    const std::uint32_t cur_seq = seq_len();
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    const std::uint32_t topk = std::min(residency_->config.dsa.topk, max_seq);
    const bool sparse_topk_active = (cur_seq + 1u > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, cur_seq);

    std::uint32_t min_boundary = max_seq - cur_seq;
    if (!sparse_topk_active && topk >= cur_seq) {
        min_boundary = std::min(min_boundary, topk - cur_seq);
    }
    if (residency_->dcp_enabled && cur_seq < 65536u) {
        min_boundary = std::min(min_boundary, 65536u - cur_seq);
    }
    const std::uint32_t burst_limit = mcu_v2::compute_ar_burst_limit(
        mcu_v2_->configured_max_burst_steps(), max_remaining_tokens, min_boundary, allow_burst);

    mcu_v2::M5McuPlanKey key{};
    key.rows = 1u;
    key.num_lanes = 1u;
    key.batched = false;
    key.sparse_topk_active = sparse_topk_active;
    key.dcp_packed_topk = dcp_packed_topk;
    key.sampling_mode = sampling_mode;
    key.plan_kind = static_cast<std::uint32_t>(mcu_v2::M5PlanKind::Ar);

    bool need_build = false;
    for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
        if (!mcu_v2_->has_plan(r, key)) need_build = true;
    }
    const std::size_t scratch_bytes =
        static_cast<std::size_t>(residency_->ranks[0].ws.max_batch_rows) *
        std::max<std::size_t>(residency_->config.dim, residency_->config.moe.expert_latent_dim) *
        sizeof(bf16_t);
    const std::uint32_t vocab = residency_->config.vocab_size;

    if (need_build) {
        std::array<bool, kMaxTpRanks> rank_ok{};
        Status bst = team_->run([&](std::uint32_t rank) -> Status {
            if (mcu_v2_->has_plan(rank, key)) {
                rank_ok[rank] = true;
                return Status::make_ok();
            }
            RankResidency& rr = residency_->ranks[rank];
            runtime::gpu_mcu::KernelLaunchRecorder rec;
            runtime::gpu_mcu::KernelLaunchRecorder top_p_prep;
            rec.launches.reserve(1024u);
            {
                runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                Status rst = run_rank_chunk(
                    rank, 1u, cur_seq, false, is_greedy, true,
                    rr.ws.step_desc, sparse_topk_active, false,
                    nullptr, 1u, 0u, true, dcp_packed_topk);
                if (!rst.ok()) return rst;
                if (sampling_mode == mcu_v2::kM5SamplingModeGumbel) {
                    const hipError_t err = launch_row_max_validate_f32(
                        rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                        1u, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                    if (err != hipSuccess) return hip_check(err, "mistral5 mcu_v2 row_max", __FILE__, __LINE__);
                } else if (sampling_mode == mcu_v2::kM5SamplingModeTopP && residency_->tp_size == 2u) {
                    const hipError_t err = launch_gather_logits(
                        residency_->top_p_logits_f32, rr.ws.logits_f32, 1u, 0u,
                        rr.ws.logits_max_rows, residency_->top_p_logits_rows, vocab,
                        rr.tp.local_vocab_size, rr.tp.vocab_offset, rr.stream);
                    if (err != hipSuccess) return hip_check(err, "mistral5 mcu_v2 gather_logits", __FILE__, __LINE__);
                }
            }
            if (sampling_mode == mcu_v2::kM5SamplingModeTopP && rank == 0u) {
                const float* full_logits = (residency_->tp_size == 1u)
                    ? rr.ws.logits_f32 : residency_->top_p_logits_f32;
                runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&top_p_prep);
                const hipError_t e1 = launch_row_max_validate_f32(
                    full_logits, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                    1u, vocab, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                if (e1 != hipSuccess) return hip_check(e1, "mistral5 mcu_v2 top_p row_max", __FILE__, __LINE__);
                float* av = reinterpret_cast<float*>(rr.ws.tp_reduce_buf);
                std::int32_t* ai = reinterpret_cast<std::int32_t*>(av + 1u);
                const hipError_t e2 = launch_argmax_f32(full_logits, av, ai, 1u, vocab, 0u, rr.stream);
                if (e2 != hipSuccess) return hip_check(e2, "mistral5 mcu_v2 top_p argmax", __FILE__, __LINE__);
            }
            if (rec.unsupported || rec.launches.empty() || top_p_prep.unsupported) {
                std::fprintf(stderr, "mistral5 mcu_v2 plan fallback (rank=%u): unsupported=%d launches=%zu\n",
                             rank, (rec.unsupported || top_p_prep.unsupported) ? 1 : 0, rec.launches.size());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            Status pst = mcu_v2_->build_and_cache_plan(
                rank, key, rr, rec.launches, top_p_prep.launches, residency_->top_p_logits_f32);
            if (!pst.ok()) {
                if (pst.code() != Status::Code::unsupported) return pst;
                std::fprintf(stderr, "mistral5 mcu_v2 plan fallback (rank=%u): %s\n",
                             rank, pst.message().c_str());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            rank_ok[rank] = true;
            return Status::make_ok();
        });
        if (!bst.ok()) return bst;
        bool all_ok = true;
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!rank_ok[r]) all_ok = false;
        }
        if (!all_ok) {
            mcu_v2_->record_fallback();
            return false;
        }
    }

    const Mistral5GraphKey gkey = make_graph_key(
        1u, false, is_greedy, residency_->dcp_enabled, sparse_topk_active,
        false, false, false, 1u, false, false, false, dcp_packed_topk);
    const std::array<std::int32_t, 1u> tok_arr{pending_token};
    const bool sync_hip = mcu_hip_stream_dirty_;
    mcu_v2::M5GumbelDynParams gp{};
    if (!is_greedy) fill_mcu_v2_gumbel_lane(gp, 0u, sampling, base_sample_index);
    std::array<mcu_v2::M5McuHostOutput, kMaxTpRanks> rank_out{};

    Status est = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        const Mistral5StepDescriptor desc =
            make_step_descriptor(tok_arr, cur_seq, rr.dcp, topk, gkey.graph_mode);
        return mcu_v2_->execute_single_slot(
            rank, key, rr, desc, topk, burst_limit, ignore_eos,
            kMistral5EosTokenId, sync_hip, rank_out[rank], is_greedy ? nullptr : &gp);
    });
    if (!est.ok()) return est;
    mcu_hip_stream_dirty_ = false;

    const std::uint32_t steps = rank_out[0].steps_completed;
    if (steps == 0u || steps > burst_limit) {
        return Status::invalid_state("mistral5 mcu_v2: invalid single-slot step count",
                                     __FILE__, __LINE__);
    }
    out = SpeculativeRoundResult{};
    out.emitted_tokens.reserve(steps);
    for (std::uint32_t s = 0u; s < steps; ++s) {
        out.emitted_tokens.push_back(rank_out[0].emitted[s * mcu_v2::kM5CtrlMaxLanes]);
    }
    for (auto& rr : residency_->ranks) {
        rr.state.seq_len = cur_seq + steps;
    }
    mtp_synced_ = false;
    pending_mtp_tokens_.clear();
    if (mtp_enabled()) {
        for (std::uint32_t s = 0u; s < steps; ++s) {
            budget_state_.observe_round(0u, 0u);
            mtp_stats_.record_round(0u, 0u, 0u, 1u, false);
        }
    }
    return true;
}

Result<bool> Executor::try_mcu_v2_single_slot_mtp(
    std::int32_t pending_token,
    std::uint32_t max_remaining_tokens,
    std::uint32_t planned_k,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t base_sample_index,
    bool ignore_eos,
    bool allow_burst,
    SpeculativeRoundResult& out) {
    if (mcu_v2_ == nullptr || !mcu_v2_->available() || p2p_aborted()) return false;
    if (residency_->max_concurrent_requests != 1u || slot_pool_.uses_page_table()) return false;
    if (residency_->tp_size > 1u && !residency_->p2p_enabled) return false;
    if (!mtp_enabled() || !mtp_synced_ || planned_k == 0u || planned_k > 3u) return false;

    const std::uint32_t sampling_mode = resolve_mcu_v2_sampling_mode(
        sampling, residency_->tp_size, residency_->p2p_enabled, false);
    if (sampling_mode == 0xFFFFFFFFu) return false;
    const bool is_greedy = (sampling_mode == mcu_v2::kM5SamplingModeGreedy);

    const Mistral5Config& cfg = residency_->config;
    const std::uint32_t cur_seq = seq_len();
    const std::uint32_t cur_mtp_seq = mtp_seq_len();
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    const std::uint32_t max_k = std::min<std::uint32_t>(resolved_mtp_drafts_, kMistral5MaxMtpDepth);
    if (max_k == 0u || max_k + 1u > residency_->ranks[0].ws.logits_max_rows) return false;
    if (cur_mtp_seq > cur_seq) return false;

    if (pending_mtp_tokens_.empty()) {
        pending_mtp_tokens_.push_back(pending_token);
    } else {
        pending_mtp_tokens_.back() = pending_token;
    }
    const std::uint32_t pending_cnt = static_cast<std::uint32_t>(pending_mtp_tokens_.size());
    if (pending_cnt == 0u || pending_cnt > 4u || pending_cnt != cur_seq - cur_mtp_seq) return false;

    const std::uint32_t dsa_topk = std::min(cfg.dsa.topk, max_seq);
    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
    const std::uint32_t mtp_dsa_topk = std::min(mdsa.topk, max_seq);

    const bool sparse_topk_active = (cur_seq + max_k + 1u > dsa_topk);
    const bool mtp_sparse_topk = (cur_mtp_seq + pending_cnt + max_k > mtp_dsa_topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, cur_seq + max_k);

    std::uint32_t stop_seq_limit = max_seq;
    if (!sparse_topk_active && dsa_topk > cur_seq) {
        stop_seq_limit = std::min(stop_seq_limit, dsa_topk);
    }
    if (!mtp_sparse_topk && mtp_dsa_topk > cur_mtp_seq) {
        stop_seq_limit = std::min(stop_seq_limit, mtp_dsa_topk);
    }
    if (residency_->dcp_enabled && cur_seq < 65536u) {
        stop_seq_limit = std::min(stop_seq_limit, 65536u);
    }
    const std::uint32_t min_boundary = (stop_seq_limit > cur_seq) ? (stop_seq_limit - cur_seq) : 0u;
    const std::uint32_t burst_rounds = mcu_v2::compute_mtp_burst_limit(
        mcu_v2_->configured_max_burst_steps(), max_remaining_tokens, min_boundary,
        max_k + 1u, allow_burst);

    mcu_v2::M5McuPlanKey key{};
    key.rows = max_k + 1u;
    key.num_lanes = 1u;
    key.batched = false;
    key.sparse_topk_active = sparse_topk_active;
    key.dcp_packed_topk = dcp_packed_topk;
    key.sampling_mode = sampling_mode;
    key.plan_kind = static_cast<std::uint32_t>(mcu_v2::M5PlanKind::SingleSlotMtp);
    key.mtp_sparse_topk = mtp_sparse_topk;
    key.use_top2_margin = true;
    key.max_k = max_k;

    bool need_build = false;
    for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
        if (!mcu_v2_->has_plan(r, key)) need_build = true;
    }
    const std::size_t scratch_bytes =
        static_cast<std::size_t>(residency_->ranks[0].ws.max_batch_rows) *
        std::max<std::size_t>(cfg.dim, cfg.moe.expert_latent_dim) *
        sizeof(bf16_t);

    if (need_build) {
        std::array<bool, kMaxTpRanks> rank_ok{};
        Status bst = team_->run([&](std::uint32_t rank) -> Status {
            if (mcu_v2_->has_plan(rank, key)) {
                rank_ok[rank] = true;
                return Status::make_ok();
            }
            RankResidency& rr = residency_->ranks[rank];
            mcu_v2::M5SingleMtpRecordedSubplans sp{};
            bool any_unsupported = false;

            for (std::uint32_t r = 0u; r < 4u; ++r) {
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(96u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_mtp_rank_chunk(
                        rank, r + 1u, cur_mtp_seq, true, true, false, true,
                        rr.ws.step_desc, mtp_sparse_topk, nullptr, 1u, 0u,
                        false, false, is_greedy, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.draft0[r] = std::move(rec.launches);
            }
            for (std::uint32_t d = 1u; !any_unsupported && d < max_k; ++d) {
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(96u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_mtp_rank_chunk(
                        rank, 1u, cur_mtp_seq, true, true, false, true,
                        rr.ws.step_desc, mtp_sparse_topk, nullptr, 1u, 0u,
                        false, false, is_greedy, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.draft_next[d - 1u] = std::move(rec.launches);
            }
            for (std::uint32_t k = 1u; !any_unsupported && k <= max_k; ++k) {
                const std::uint32_t m_rows = k + 1u;
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(1024u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_rank_chunk(
                        rank, m_rows, cur_seq, true, is_greedy, true,
                        rr.ws.step_desc, sparse_topk_active, true,
                        nullptr, 1u, 0u, true, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                    if (sampling_mode == mcu_v2::kM5SamplingModeGumbel) {
                        const hipError_t err = launch_row_max_validate_f32(
                            rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                            m_rows, rr.tp.local_vocab_size, rr.stream,
                            rr.ws.tp_reduce_buf, scratch_bytes);
                        if (err != hipSuccess) return hip_check(err, "mistral5 mcu_v2 mtp row_max", __FILE__, __LINE__);
                    }
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.verify[k - 1u] = std::move(rec.launches);
            }
            if (any_unsupported) {
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            Status pst = mcu_v2_->build_and_cache_single_mtp_plan(rank, key, rr, sp);
            if (!pst.ok()) {
                if (pst.code() != Status::Code::unsupported) return pst;
                std::fprintf(stderr, "mistral5 mcu_v2 single mtp plan fallback (rank=%u): %s\n",
                             rank, pst.message().c_str());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            rank_ok[rank] = true;
            return Status::make_ok();
        });
        if (!bst.ok()) return bst;
        bool all_ok = true;
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!rank_ok[r]) all_ok = false;
        }
        if (!all_ok) {
            mcu_v2_->record_fallback();
            return false;
        }
    }

    const Mistral5GraphKey mtp_gkey = make_graph_key(
        pending_cnt, false, false, residency_->dcp_enabled, mtp_sparse_topk,
        false, true, true, 1u, false, false, is_greedy, dcp_packed_topk);
    const bool sync_hip = mcu_hip_stream_dirty_;
    std::array<mcu_v2::M5McuHostOutput, kMaxTpRanks> rank_out{};

    Status est = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        mcu_v2::M5SingleMtpExecParams ep{};
        ep.init_step_desc = make_step_descriptor(
            pending_mtp_tokens_, cur_mtp_seq, rr.dcp, mtp_dsa_topk, mtp_gkey.graph_mode);
        ep.pending_cnt = pending_cnt;
        ep.pending_token = pending_token;
        ep.planned_k = planned_k;
        ep.cur_seq = cur_seq;
        ep.committed_mtp_len = cur_mtp_seq;
        ep.stop_seq_limit = stop_seq_limit;
        ep.max_remaining_tokens = max_remaining_tokens;
        ep.max_draft_cap = max_k;
        ep.verify_budget_cap = verify_budget_;
        ep.dsa_topk = dsa_topk;
        ep.mtp_dsa_topk = mtp_dsa_topk;
        ep.burst_rounds_limit = burst_rounds;
        ep.gdp_enabled = cfg.gdp.enabled;
        ep.ignore_eos = ignore_eos;
        ep.eos_token_id = kMistral5EosTokenId;
        ep.dyn_k_policy = dyn_k_policy_;
        ep.budget_state = budget_state_;
        ep.sampling_mode = sampling_mode;
        if (!is_greedy) fill_mcu_v2_gumbel_lane(ep.gumbel_params, 0u, sampling, base_sample_index);
        return mcu_v2_->execute_single_mtp(rank, key, rr, ep, sync_hip, rank_out[rank]);
    });
    if (!est.ok()) return est;
    mcu_hip_stream_dirty_ = false;

    const auto& ho = rank_out[0];
    const std::uint32_t n_rounds = ho.steps_completed;
    const std::uint32_t tot_emitted = ho.lane_total_emitted[0];
    if (n_rounds == 0u || n_rounds > burst_rounds ||
        tot_emitted == 0u || tot_emitted > mcu_v2::kM5MtpMaxEmittedPerLane) {
        return Status::invalid_state("mistral5 mcu_v2: invalid single MTP burst output",
                                     __FILE__, __LINE__);
    }

    out = SpeculativeRoundResult{};
    out.emitted_tokens.reserve(tot_emitted);
    for (std::uint32_t i = 0u; i < tot_emitted; ++i) {
        out.emitted_tokens.push_back(ho.mtp_emitted[i]);
    }
    out.round_summaries.reserve(n_rounds);
    for (std::uint32_t r = 0u; r < n_rounds; ++r) {
        const auto& rs = ho.round_summaries[r];
        out.round_summaries.push_back(MtpRoundSummaryRecord{
            rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped != 0u});
        budget_state_.observe_round(rs.accepted, rs.drafted);
        mtp_stats_.record_round(rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped != 0u);
    }
    const auto& last_rs = ho.round_summaries[n_rounds - 1u];
    out.planned_k = last_rs.planned_k;
    out.drafted = last_rs.drafted;
    out.accepted = last_rs.accepted;
    out.early_stopped = (last_rs.early_stopped != 0u);

    for (auto& rr : residency_->ranks) {
        rr.state.seq_len = ho.cur_seq;
        rr.state.mtp_seq_len = ho.committed_mtp_len;
    }
    pending_mtp_tokens_.clear();
    const std::uint32_t next_pend = ho.lane_pending_cnt[0] <= 4u ? ho.lane_pending_cnt[0] : 0u;
    for (std::uint32_t i = 0u; i < next_pend; ++i) {
        pending_mtp_tokens_.push_back(ho.lane_pending_tokens[i]);
    }
    mtp_synced_ = (next_pend > 0u);
    return true;
}

Result<SpeculativeRoundResult> Executor::speculative_decode_round(
    std::int32_t pending_token,
    std::uint32_t max_remaining_tokens,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t base_sample_index,
    SamplingContext context,
    bool ignore_eos,
    bool allow_burst) {
    if (const Status st = check_ready(); !st.ok()) return st;
    if (max_remaining_tokens == 0u) {
        return Status::invalid_argument("mistral5: zero max_remaining_tokens", __FILE__, __LINE__);
    }
    if (pending_token < 0 || static_cast<std::uint32_t>(pending_token) >= residency_->config.vocab_size) {
        return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
    }
    const std::uint32_t cur_seq = seq_len();
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    if (cur_seq >= max_seq) {
        return Status::invalid_argument("mistral5: sequence at max_seq_len", __FILE__, __LINE__);
    }

    const bool is_greedy = sampling.temperature <= 0.0f && sampling.presence_penalty == 0.0f && context.mask.empty();
    const std::uint32_t D = residency_->config.dim;
    const std::uint32_t vocab = residency_->config.vocab_size;

    // 1. Unified Host Dyn-K draft planning via allocate_spec_draft_budget.
    const std::uint32_t ngram_draft_cap = std::min<std::uint32_t>({
        max_remaining_tokens > 1u ? (max_remaining_tokens - 1u) : 0u,
        max_seq > cur_seq + 1u ? (max_seq - cur_seq - 1u) : 0u,
        residency_->ranks[0].ws.logits_max_rows > 1u
            ? (residency_->ranks[0].ws.logits_max_rows - 1u)
            : 0u,
        ngram_enabled_ ? q105_ngram_max_k() : (kMistral5GraphMaxRows - 1u)});
    std::uint32_t max_fit = ngram_draft_cap;
    if (verify_budget_ > 0u) max_fit = std::min(max_fit, verify_budget_ - 1u);
    if (!context.mask.empty()) max_fit = 0u;

    std::uint32_t planned_k = 0u;
    if (mtp_enabled() && mtp_synced_ && max_fit > 0u) {
        const std::array<runtime::SpecSessionBudgetState, 1u> sess_arr{budget_state_};
        const DynKPlan plan = plan_mistral5_dyn_k(
            sess_arr, dyn_k_policy_, residency_->ranks[0].ws.logits_max_rows);
        planned_k = plan.per_session_k[0];
        const std::uint32_t max_fit = std::min<std::uint32_t>({
            resolved_mtp_drafts_,
            max_remaining_tokens - 1u,
            max_seq - cur_seq - 1u,
            residency_->ranks[0].ws.logits_max_rows > 1u
                ? (residency_->ranks[0].ws.logits_max_rows - 1u)
                : 0u,
            kMistral5MaxMtpDepth});
        planned_k = std::min(planned_k, max_fit);
        if (verify_budget_) planned_k = std::min(planned_k, verify_budget_ - 1u);
        if (!context.mask.empty()) planned_k = 0u;
    }

    // Online N-gram consultation (when enabled and verify slots available).
    const bool ng_active = ngram_enabled_ && max_fit > 0u && context.mask.empty();
    const bool ng_stochastic = !is_greedy;
    runtime::OnlineNgramHybridPrep ng_prep{};
    bool ng_consulted = false;
    bool ng_k0_direct = false;
    std::vector<std::int32_t> ng_k0_drafts;
    if (ng_active && planned_k > 0u) {
        ng_consulted = true;
        ng_prep = ngram_matcher_.prepare_single_mtp_copy(max_fit, planned_k, ng_stochastic);
    } else if (ng_active && planned_k == 0u) {
        ng_consulted = true;
        const auto prop = ngram_matcher_.propose(max_fit, ng_stochastic);
        if (prop.count > 0u) {
            ng_k0_direct = true;
            ng_k0_drafts.assign(prop.tokens.begin(), prop.tokens.begin() + prop.count);
        }
    }

    // 2. Fallback to standard T=1 AR decode if K == 0.
    if (planned_k == 0u && !ng_k0_direct) {
        if (context.mask.empty() && mcu_v2_ != nullptr && mcu_v2_->available()) {
            SpeculativeRoundResult mcu_res{};
            auto mr = try_mcu_v2_single_slot_ar(
                pending_token, max_remaining_tokens, sampling, base_sample_index,
                ignore_eos, allow_burst, mcu_res);
            if (!mr.ok()) return mr.status();
            if (mr.value()) return mcu_res;
        }
        const bool keep_mtp_synced = mtp_enabled() && mtp_synced_;
        if (keep_mtp_synced) {
            if (pending_mtp_tokens_.empty()) {
                pending_mtp_tokens_.push_back(pending_token);
            } else {
                pending_mtp_tokens_.back() = pending_token;
            }
            if (mtp_seq_len() > cur_seq || pending_mtp_tokens_.size() != cur_seq - mtp_seq_len()) {
                return Status::invalid_state("mistral5: MTP history is out of sync", __FILE__, __LINE__);
            }
            Status mtp_st = forward_mtp_chunk(
                pending_mtp_tokens_, false, false, false, 0u, true);
            if (!mtp_st.ok()) return mtp_st;
        }
        const std::array<std::int32_t, 1u> tok_arr{pending_token};
        Status st = forward_chunk(
            tok_arr, false, is_greedy, false);
        if (!st.ok()) return st;

        std::int32_t next_tok = 0;
        if (is_greedy) {
            st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                float val = 0.0f;
                std::int32_t id = 0;
                Status s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H ar argmax val", __FILE__, __LINE__);
                if (!s.ok()) return s;
                s = hip_check(hipMemcpyAsync(&id, rr.ws.tp_argmax_ids, sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H ar argmax id", __FILE__, __LINE__);
                if (!s.ok()) return s;
                s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: ar argmax sync", __FILE__, __LINE__);
                if (!s.ok()) return s;
                std::int32_t out_id = 0;
                s = team_->all_reduce_argmax(rank, val, id, out_id);
                if (!s.ok()) return s;
                if (rank == 0u) next_tok = out_id;
                return Status::make_ok();
            });
            if (!st.ok()) return st;
        } else if (context.mask.empty() && gpu_gumbel_row_eligible(sampling)) {
            const std::array<scheduling::SamplingConfig, 1u> sc{sampling};
            const std::array<std::uint64_t, 1u> si{base_sample_index};
            std::array<std::int32_t, 1u> out_t{0};
            st = sample_rows_gpu_gumbel_coupled(1u, sc, si, out_t);
            if (!st.ok()) return st;
            next_tok = out_t[0];
        } else {
            std::vector<float> full_logits(vocab, 0.0f);
            st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status s = hip_check(
                    hipMemcpyAsync(full_logits.data() + rr.tp.vocab_offset, rr.ws.logits_f32,
                                   rr.tp.local_vocab_size * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                    "mistral5: D2H ar logits", __FILE__, __LINE__);
                if (!s.ok()) return s;
                return hip_check(hipStreamSynchronize(rr.stream), "mistral5: ar logits sync", __FILE__, __LINE__);
            });
            if (!st.ok()) return st;
            st = context.apply(full_logits, sampling.presence_penalty, {}, logit_scratch_words_);
            if (!st.ok()) return st;
            st = runtime::sample_gumbel_coupled_host(
                full_logits.data(), vocab, sampling, base_sample_index, next_tok);
            if (!st.ok()) return st;
        }

        if (keep_mtp_synced) {
            st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                return hip_check(
                    hipMemcpyAsync(rr.ws.mtp_prev_hidden, rr.ws.final_hidden,
                                   static_cast<std::size_t>(D) * sizeof(bf16_t),
                                   hipMemcpyDeviceToDevice, rr.stream),
                    "mistral5: D2D ar final_hidden->mtp_prev", __FILE__, __LINE__);
            });
            if (!st.ok()) return st;
            pending_mtp_tokens_.clear();
            pending_mtp_tokens_.push_back(next_tok);
            mtp_synced_ = true;
        } else {
            mtp_synced_ = false;
            pending_mtp_tokens_.clear();
        }
        if (ngram_enabled_) {
            ngram_matcher_.ingest(next_tok);
        }
        budget_state_.observe_round(0u, 0u);
        mtp_stats_.record_round(0u, 0u, 0u, 1u, false, 0u, 0u, 0u, 0u, ng_consulted, false, false, false, false);

        SpeculativeRoundResult res{};
        res.emitted_tokens.push_back(next_tok);
        res.planned_k = 0u;
        res.ngram_consulted = ng_consulted;
        return res;
    }

    // 3. Draft up to planned_k tokens using mtp_layers.0 with margin early-stop.
    if (context.mask.empty() && mcu_v2_ != nullptr && mcu_v2_->available()) {
        SpeculativeRoundResult mcu_res{};
        auto mr = try_mcu_v2_single_slot_mtp(
            pending_token, max_remaining_tokens, planned_k, sampling, base_sample_index,
            ignore_eos, allow_burst, mcu_res);
        if (!mr.ok()) return mr.status();
        if (mr.value()) return mcu_res;
    }
    // First step combines any pending ground-truth catch-up pairs with Draft 1 in 1 forward!
    const bool run_mtp_sync = (planned_k > 0u) || (ng_k0_direct && mtp_enabled() && mtp_synced_);
    if (run_mtp_sync) {
        if (pending_mtp_tokens_.empty()) {
            pending_mtp_tokens_.push_back(pending_token);
        } else {
            pending_mtp_tokens_.back() = pending_token;
        }
    }

    std::vector<std::int32_t> drafts;
    drafts.reserve(planned_k);
    auto sample_mtp_step = [&](std::uint32_t draft_idx, std::int32_t& out_tok, float& out_margin) -> Status {
        std::array<float, kMaxTpRanks> v0{}, v1{};
        std::array<std::int32_t, kMaxTpRanks> i0{}, i1{};
        Status st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            float vals[2]{};
            std::int32_t ids[2]{};
            Status s = hip_check(hipMemcpyAsync(vals, rr.ws.mtp_top2_vals, 2u * sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H mtp top2 vals", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipMemcpyAsync(ids, rr.ws.mtp_top2_ids, 2u * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H mtp top2 ids", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: mtp top2 sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            v0[rank] = vals[0];
            v1[rank] = vals[1];
            i0[rank] = ids[0];
            i1[rank] = ids[1];
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        float gv0 = 0.0f, gv1 = 0.0f;
        std::int32_t gi0 = 0, gi1 = 0;
        merge_tp_top2(
            std::span<const float>(v0.data(), residency_->tp_size),
            std::span<const std::int32_t>(i0.data(), residency_->tp_size),
            std::span<const float>(v1.data(), residency_->tp_size),
            std::span<const std::int32_t>(i1.data(), residency_->tp_size),
            gv0, gi0, gv1, gi1);
        if (gi0 < 0 || !std::isfinite(gv0) ||
            std::any_of(v0.begin(), v0.begin() + residency_->tp_size, [](float v) { return !std::isfinite(v); })) {
            return Status::invalid_argument("mistral5: invalid draft logits", __FILE__, __LINE__);
        }
        out_margin = (gi1 >= 0 && std::isfinite(gv0) && std::isfinite(gv1)) ? (gv0 - gv1) : 0.0f;

        if (is_greedy) {
            out_tok = gi0;
            return Status::make_ok();
        }
        if (context.mask.empty() && gpu_gumbel_row_eligible(sampling)) {
            const std::array<scheduling::SamplingConfig, 1u> sc{sampling};
            const std::array<std::uint64_t, 1u> si{
                runtime::spec_step_sample_index(base_sample_index, draft_idx)};
            std::array<std::int32_t, 1u> out_t{0};
            const std::array<float, 1u> lmax_arr{gv0};
            const std::array<std::int32_t, 1u> first_arr{gi0};
            Status gst = sample_rows_gpu_gumbel_coupled(
                1u, sc, si, out_t, lmax_arr, first_arr);
            if (!gst.ok()) return gst;
            out_tok = out_t[0];
            return Status::make_ok();
        }
        std::vector<float> mtp_logits(vocab, 0.0f);
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            Status s = hip_check(
                hipMemcpyAsync(mtp_logits.data() + rr.tp.vocab_offset, rr.ws.logits_f32,
                               rr.tp.local_vocab_size * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H mtp logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            return hip_check(hipStreamSynchronize(rr.stream), "mistral5: mtp logits sync", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;
        st = context.apply(mtp_logits, sampling.presence_penalty, drafts, logit_scratch_words_);
        if (!st.ok()) return st;
        return runtime::sample_gumbel_coupled_host(
            mtp_logits.data(), vocab, sampling,
            runtime::spec_step_sample_index(base_sample_index, draft_idx), out_tok);
    };

    bool early_stopped = false;
    bool ng_hit = false;
    bool ng_skip_mtp = false;
    bool ng_tail_ext = false;
    bool ng_replace = false;
    std::array<std::uint8_t, kMistral5NgramVerifyMaxRows> draft_is_ngram{};
    std::uint32_t committed_mtp_len = 0u;
    Status st = Status::make_ok();

    if (ng_k0_direct) {
        if (run_mtp_sync) {
            if (mtp_seq_len() > cur_seq || pending_mtp_tokens_.size() != cur_seq - mtp_seq_len()) {
                return Status::invalid_state("mistral5: MTP history is out of sync", __FILE__, __LINE__);
            }
            st = forward_mtp_chunk(
                pending_mtp_tokens_, false, false, false, 0u, true);
            if (!st.ok()) return st;
            committed_mtp_len = mtp_seq_len();
        }
        drafts = ng_k0_drafts;
        ng_hit = true;
        ng_skip_mtp = true;
        for (std::size_t i = 0u; i < drafts.size(); ++i) draft_is_ngram[i] = 1u;
    } else {
        // Depth 1 (with any ground-truth catch-up pairs from previous round).
        if (mtp_seq_len() > cur_seq || pending_mtp_tokens_.size() != cur_seq - mtp_seq_len()) {
            return Status::invalid_state("mistral5: MTP history is out of sync", __FILE__, __LINE__);
        }
        const std::uint32_t first_rows = static_cast<std::uint32_t>(pending_mtp_tokens_.size());
        st = forward_mtp_chunk(
            pending_mtp_tokens_, true, true, false, 0u, is_greedy);
        if (!st.ok()) return st;
        committed_mtp_len = mtp_seq_len();

        if (ng_consulted && ng_prep.skip_drafter && ng_prep.direct.count > 0u) {
            ngram_matcher_.note_drafter_skipped();
            const std::uint32_t skip_cap = (q108_ngram_min_match_len() > 0u && ng_prep.direct.match_len < q108_ngram_min_match_len())
                ? std::min<std::uint32_t>(max_fit, kMistral5GraphMaxRows - 1u) : max_fit;
            const std::uint32_t cnt = std::min<std::uint32_t>(ng_prep.direct.count, skip_cap);
            drafts.assign(ng_prep.direct.tokens.begin(), ng_prep.direct.tokens.begin() + cnt);
            ng_hit = true;
            ng_skip_mtp = true;
            for (std::uint32_t i = 0u; i < cnt; ++i) draft_is_ngram[i] = 1u;
        } else {
            std::int32_t d_tok = 0;
            float margin = 0.0f;
            st = sample_mtp_step(0u, d_tok, margin);
            if (!st.ok()) return st;
            drafts.push_back(d_tok);

            // Depths 2..planned_k (speculative autoregressive MTP steps).
            for (std::uint32_t depth = 1u; depth < planned_k; ++depth) {
                if (should_early_stop_draft_margin(depth, planned_k, margin, dyn_k_policy_)) {
                    early_stopped = true;
                    break;
                }
                const std::uint32_t prev_row_idx = (depth == 1u) ? (first_rows - 1u) : 0u;
                st = team_->run([&](std::uint32_t rank) -> Status {
                    RankResidency& rr = residency_->ranks[rank];
                    const bf16_t* src = rr.ws.mtp_hidden_out + static_cast<std::size_t>(prev_row_idx) * D;
                    return hip_check(
                        hipMemcpyAsync(rr.ws.mtp_prev_hidden, src, D * sizeof(bf16_t),
                                       hipMemcpyDeviceToDevice, rr.stream),
                        "mistral5: D2D mtp_hidden_out->prev", __FILE__, __LINE__);
                });
                if (!st.ok()) return st;

                const std::array<std::int32_t, 1u> d_in{d_tok};
                st = forward_mtp_chunk(
                    d_in, true, true, false, 0u, is_greedy);
                if (!st.ok()) return st;

                st = sample_mtp_step(depth, d_tok, margin);
                if (!st.ok()) return st;
                drafts.push_back(d_tok);
            }

            if (ng_consulted && !drafts.empty() && max_fit >= drafts.size()) {
                const std::uint32_t mtp_cnt = static_cast<std::uint32_t>(drafts.size());
                std::vector<std::int32_t> mtp_orig = drafts;
                std::array<std::int32_t, kMistral5NgramVerifyMaxRows> ext_buf{};
                for (std::uint32_t i = 0u; i < mtp_cnt; ++i) ext_buf[i] = drafts[i];
                const std::uint32_t ext_cap = (q108_ngram_min_match_len() > 0u && ng_prep.direct.match_len < q108_ngram_min_match_len())
                    ? std::min<std::uint32_t>(max_fit, kMistral5GraphMaxRows - 1u) : max_fit;
                const std::uint32_t new_cnt = ngram_matcher_.extend_draft_from(
                    ng_prep, std::span<std::int32_t>(ext_buf.data(), ext_cap), mtp_cnt, ng_stochastic);
                drafts.assign(ext_buf.begin(), ext_buf.begin() + new_cnt);
                for (std::uint32_t i = 0u; i < new_cnt; ++i) {
                    if (i >= mtp_cnt) {
                        draft_is_ngram[i] = 1u;
                        ng_tail_ext = true;
                        ng_hit = true;
                    } else if (drafts[i] != mtp_orig[i]) {
                        draft_is_ngram[i] = 1u;
                        ng_replace = true;
                        ng_hit = true;
                    }
                }
            }
        }
    }

    // 4. Target Verify (T = drafted + 1 <= 4 rows) with GDP Snapshot Ring + wide_readout save.
    const std::uint32_t num_drafts = static_cast<std::uint32_t>(drafts.size());
    const std::uint32_t verify_rows = num_drafts + 1u;
    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(verify_rows);
    verify_tokens.push_back(pending_token);
    for (const std::int32_t dt : drafts) verify_tokens.push_back(dt);

    const std::uint32_t base_pos = cur_seq;
    st = forward_chunk(
        verify_tokens, true, is_greedy, true);
    if (!st.ok()) return st;

    // 5. Exact unbiased verification (Greedy OR Gumbel-Max Coupling).
    std::uint32_t accepted = 0u;
    std::int32_t bonus_or_corr = 0;
    if (is_greedy) {
        std::array<std::array<float, kMistral5NgramVerifyMaxRows>, kMaxTpRanks> r_vals{};
        std::array<std::array<std::int32_t, kMistral5NgramVerifyMaxRows>, kMaxTpRanks> r_ids{};
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            Status s = hip_check(
                hipMemcpyAsync(r_vals[rank].data(), rr.ws.tp_argmax_vals,
                               verify_rows * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H verify argmax vals", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(
                hipMemcpyAsync(r_ids[rank].data(), rr.ws.tp_argmax_ids,
                               verify_rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H verify argmax ids", __FILE__, __LINE__);
            if (!s.ok()) return s;
            return hip_check(hipStreamSynchronize(rr.stream), "mistral5: verify argmax sync", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;

        std::array<std::int32_t, kMistral5NgramVerifyMaxRows> target_toks{};
        for (std::uint32_t r = 0u; r < verify_rows; ++r) {
            std::int32_t best_id;
            st = merge_rank_argmax(residency_->tp_size, best_id, [&](std::uint32_t rank) {
                return std::pair{r_vals[rank][r], r_ids[rank][r]};
            });
            if (!st.ok()) return st;
            target_toks[r] = best_id;
        }
        while (accepted < num_drafts && drafts[accepted] == target_toks[accepted]) {
            ++accepted;
        }
        bonus_or_corr = target_toks[accepted];
    } else if (gpu_gumbel_row_eligible(sampling) && verify_rows <= kMistral5GpuGumbelMaxRows) {
        std::array<scheduling::SamplingConfig, kMistral5GpuGumbelMaxRows> sc{};
        std::array<std::uint64_t, kMistral5GpuGumbelMaxRows> si{};
        std::array<std::int32_t, kMistral5GpuGumbelMaxRows> target_toks{};
        for (std::uint32_t r = 0u; r < verify_rows; ++r) {
            sc[r] = sampling;
            si[r] = runtime::spec_step_sample_index(base_sample_index, r);
        }
        st = sample_rows_gpu_gumbel_coupled(verify_rows, sc, si, target_toks);
        if (!st.ok()) return st;
        while (accepted < num_drafts && drafts[accepted] == target_toks[accepted]) {
            ++accepted;
        }
        bonus_or_corr = target_toks[accepted];
    } else {
        std::vector<float> all_target_logits(static_cast<std::size_t>(verify_rows) * vocab, 0.0f);
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            std::vector<float> tmp(static_cast<std::size_t>(verify_rows) * local_v, 0.0f);
            Status s = hip_check(
                hipMemcpyAsync(tmp.data(), rr.ws.logits_f32, tmp.size() * sizeof(float),
                               hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H verify all logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: verify all logits sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            for (std::uint32_t r = 0u; r < verify_rows; ++r) {
                std::copy_n(
                    tmp.data() + static_cast<std::size_t>(r) * local_v, local_v,
                    all_target_logits.data() + static_cast<std::size_t>(r) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        for (std::uint32_t r = 0; r < verify_rows; ++r) {
            st = context.apply(std::span(all_target_logits).subspan(std::size_t(r) * vocab, vocab),
                               sampling.presence_penalty, std::span(drafts).first(r),
                               logit_scratch_words_);
            if (!st.ok()) return st;
        }
        runtime::SpecVerifyResult vres{};
        st = runtime::verify_gumbel_coupled_chain_host(
            drafts.data(), num_drafts, all_target_logits.data(), vocab, vocab,
            sampling, base_sample_index, /*bonus_token_enabled=*/true, vres);
        if (!st.ok()) return st;
        accepted = vres.num_accepted_drafts;
        bonus_or_corr = vres.emitted_tokens.back();
    }

    // 6. Zero-replay GDP snapshot commit + O(1) Target KV/DSA & MTP KV/DSA rollback.
    st = commit_verify_state(base_pos, verify_rows, accepted);
    if (!st.ok()) return st;

    const std::uint32_t next_mtp_rows = accepted + 1u;
    if (run_mtp_sync) {
        st = rollback_mtp_seq_len(committed_mtp_len);
        if (!st.ok()) return st;
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            return hip_check(
                hipMemcpyAsync(rr.ws.mtp_prev_hidden, rr.ws.final_hidden,
                               static_cast<std::size_t>(next_mtp_rows) * D * sizeof(bf16_t),
                               hipMemcpyDeviceToDevice, rr.stream),
                "mistral5: D2D verify final_hidden->mtp_prev", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;
    } else {
        mtp_synced_ = false;
    }

    std::uint32_t mtp_d = 0u, mtp_a = 0u, ng_d = 0u, ng_a = 0u;
    for (std::uint32_t i = 0u; i < num_drafts; ++i) {
        if (draft_is_ngram[i]) {
            ++ng_d;
            if (i < accepted) ++ng_a;
        } else {
            ++mtp_d;
            if (i < accepted) ++mtp_a;
        }
    }

    pending_mtp_tokens_.clear();
    if (run_mtp_sync) pending_mtp_tokens_.reserve(next_mtp_rows);
    SpeculativeRoundResult out{};
    out.planned_k = planned_k;
    out.drafted = num_drafts;
    out.accepted = accepted;
    out.early_stopped = early_stopped;
    out.mtp_src_drafted = mtp_d;
    out.mtp_src_accepted = mtp_a;
    out.ngram_src_drafted = ng_d;
    out.ngram_src_accepted = ng_a;
    out.ngram_consulted = ng_consulted;
    out.ngram_hit = ng_hit;
    out.ngram_skip_mtp = ng_skip_mtp;
    out.ngram_tail_ext = ng_tail_ext;
    out.ngram_replace = ng_replace;
    out.emitted_tokens.reserve(next_mtp_rows);
    for (std::uint32_t i = 0u; i < accepted; ++i) {
        out.emitted_tokens.push_back(drafts[i]);
        if (run_mtp_sync) pending_mtp_tokens_.push_back(drafts[i]);
    }
    out.emitted_tokens.push_back(bonus_or_corr);
    if (run_mtp_sync) pending_mtp_tokens_.push_back(bonus_or_corr);

    if (ngram_enabled_) {
        if (ng_hit) {
            ngram_matcher_.record_outcome(ng_a);
        }
        for (const std::int32_t tok : out.emitted_tokens) {
            ngram_matcher_.ingest(tok);
        }
    }

    budget_state_.observe_round(accepted, num_drafts);
    mtp_stats_.record_round(planned_k, num_drafts, accepted, next_mtp_rows, early_stopped,
                            mtp_d, mtp_a, ng_d, ng_a,
                            ng_consulted, ng_hit, ng_skip_mtp, ng_tail_ext, ng_replace);
    return out;
}

Status Executor::validate_tokens(std::span<const std::int32_t> tokens) const {
    if (const Status st = check_ready(); !st.ok()) return st;
    if (slot_pool_.uses_page_table()) {
        return Status::invalid_state("mistral5: standalone forward requires idle slots", __FILE__, __LINE__);
    }
    if (tokens.empty()) {
        return Status::invalid_argument("mistral5: empty token span", __FILE__, __LINE__);
    }
    for (const auto id : tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= residency_->config.vocab_size) {
            return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
        }
    }
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    if (tokens.size() > max_seq - seq_len()) {
        return Status::invalid_argument("mistral5: sequence exceeds max_seq_len", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::vector<float>> Executor::forward_all_logits(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = std::min(
        residency_->ranks[0].ws.max_batch_rows,
        std::min(16u, residency_->ranks[0].ws.logits_max_rows));
    const std::size_t vocab = residency_->config.vocab_size;
    std::vector<float> all_logits(tokens.size() * vocab, 0.0f);
    std::vector<std::vector<float>> staging(residency_->tp_size);
    for (const auto& rr : residency_->ranks) {
        staging[rr.tp_rank].resize(std::min<std::size_t>(tokens.size(), max_rows) * rr.tp.local_vocab_size);
    }
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        Status st = forward_chunk(tokens.subspan(off, n), true);
        if (!st.ok()) return st;

        Status gather_st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            auto& tmp = staging[rank];
            const hipError_t cpy = hipMemcpyAsync(
                tmp.data(), rr.ws.logits_f32, n * local_v * sizeof(float),
                hipMemcpyDeviceToHost, rr.stream);
            if (cpy != hipSuccess) {
                return Status::hip_error("mistral5: D2H all logits failed",
                                         hipGetErrorString(cpy), __FILE__, __LINE__);
            }
            const Status sync_st = hip_check(
                hipStreamSynchronize(rr.stream), "mistral5: all logits sync", __FILE__, __LINE__);
            if (!sync_st.ok()) return sync_st;
            for (std::size_t r = 0u; r < n; ++r) {
                std::copy_n(
                    tmp.data() + r * local_v, local_v,
                    all_logits.data() + (off + r) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!gather_st.ok()) return gather_st;
        off += n;
    }
    return all_logits;
}

Result<std::vector<float>> Executor::forward_last_logits(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        const bool is_last = (off + n == tokens.size());
        Status st = forward_chunk(tokens.subspan(off, n), false, false, false, 0u, is_last);
        if (!st.ok()) return st;
        off += n;
    }

    std::vector<float> full_logits(residency_->config.vocab_size, 0.0f);
    Status gather_st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        const hipError_t cpy = hipMemcpyAsync(
            full_logits.data() + rr.tp.vocab_offset,
            rr.ws.logits_f32,
            rr.tp.local_vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, rr.stream);
        if (cpy != hipSuccess) {
            return Status::hip_error("mistral5: D2H logits failed", hipGetErrorString(cpy), __FILE__, __LINE__);
        }
        return hip_check(hipStreamSynchronize(rr.stream), "mistral5: logits sync", __FILE__, __LINE__);
    });
    if (!gather_st.ok()) return gather_st;
    return full_logits;
}

Result<std::int32_t> Executor::forward_last_argmax(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        const bool is_last = (off + n == tokens.size());
        Status st = forward_chunk(tokens.subspan(off, n), false, is_last, false, 0u, is_last);
        if (!st.ok()) return st;
        off += n;
    }

    std::int32_t global_id = 0;
    Status st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        float val = 0.0f;
        std::int32_t id = 0;
        Status s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H argmax val", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(hipMemcpyAsync(&id, rr.ws.tp_argmax_ids, sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H argmax id", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: argmax sync", __FILE__, __LINE__);
        if (!s.ok()) return s;
        std::int32_t out_id = 0;
        s = team_->all_reduce_argmax(rank, val, id, out_id);
        if (!s.ok()) return s;
        if (rank == 0u) global_id = out_id;
        return Status::make_ok();
    });
    if (!st.ok()) return st;
    return global_id;
}

namespace {

template<class Visit>
void visit_prefix_state(RankResidency& rr, std::uint32_t slot, std::uint8_t gdp_ring_idx, std::uint32_t dim,
                        bool mtp, std::size_t hidden_row, Visit visit) {
    auto& s = rr.state;
    auto gdp_layers = [&](const auto& states, const auto& snaps, std::size_t stride) {
        for (std::size_t gi = 0u; gi < states.size(); ++gi) {
            auto* data = (gdp_ring_idx == 0u || gi >= snaps.size() || snaps[gi] == nullptr)
                ? (states[gi] + static_cast<std::size_t>(slot) * stride)
                : (snaps[gi] + (static_cast<std::size_t>(slot) * kGdpSnapshotSlots + (gdp_ring_idx - 1u)) * stride);
            visit(data, stride * sizeof(*data));
        }
    };
    auto layers = [&](const auto& ptrs, std::size_t stride) {
        for (auto* data : ptrs) visit(data + slot * stride, stride * sizeof(*data));
    };
    gdp_layers(s.gdp_ssm_states, s.gdp_ssm_snapshots, s.gdp_ssm_slot_stride);
    gdp_layers(s.gdp_q_conv_states, s.gdp_q_conv_snapshots, s.gdp_q_conv_slot_stride);
    gdp_layers(s.gdp_k_conv_states, s.gdp_k_conv_snapshots, s.gdp_k_conv_slot_stride);
    gdp_layers(s.gdp_v_conv_states, s.gdp_v_conv_snapshots, s.gdp_v_conv_slot_stride);
    const auto heads = static_cast<std::size_t>(rr.tp.local_attn_kv_heads);
    const auto main_sink = heads * 256 * s.kv_format.rotg4.sink_tokens;
    layers(s.mqa_k_sink, main_sink);
    layers(s.mqa_v_sink, main_sink);
    if (mtp) {
        const auto draft_sink = heads * 256 * s.mtp_kv_format.rotg4.sink_tokens;
        layers(s.mtp_mqa_k_sink, draft_sink);
        layers(s.mtp_mqa_v_sink, draft_sink);
        visit(rr.ws.final_hidden + hidden_row * dim, dim * sizeof(bf16_t));
    }
}

}

Status Executor::transfer_prefix(std::uint32_t slot, bool mtp, std::size_t hidden_row,
                                 std::span<const std::int32_t> prompt, const PrefixCheckpoint* hit) {
    std::array<std::size_t, kMaxTpRanks + 1> offsets{};
    const auto dim = config().dim;
    const auto position = slot_pool_.slot(slot).seq_len;
    const std::uint8_t ring_idx = hit ? 0u : slot_pool_.slot(slot).gdp_ring_idx;
    for (auto& rr : residency_->ranks) {
        auto& end = offsets[rr.tp_rank + 1];
        end = offsets[rr.tp_rank];
        visit_prefix_state(rr, slot, ring_idx, dim, mtp, hidden_row, [&](void*, std::size_t bytes) { end += bytes; });
    }
    const auto size = offsets[residency_->tp_size];
    std::vector<std::byte> snapshot;
    if (hit) {
        if (hit->state.size() != size)
            return Status::invalid_state("mistral5: prefix state layout mismatch", __FILE__, __LINE__);
    } else {
        if (!slot_pool_.reserve_prefix(prompt.first(position), size, &snapshot)) return Status::make_ok();
        try {
            snapshot.resize(size);
        } catch (const std::bad_alloc&) {
            return Status::make_ok();
        }
    }
    mcu_hip_stream_dirty_ = true;
    const auto status = team_->run([&](std::uint32_t rank) {
        auto& rr = residency_->ranks[rank];
        auto offset = offsets[rank];
        auto err = hipSuccess;
        visit_prefix_state(rr, slot, ring_idx, dim, mtp, hidden_row, [&](void* data, std::size_t bytes) {
            if (err != hipSuccess) return;
            err = hit ? hipMemcpyAsync(data, hit->state.data() + offset, bytes, hipMemcpyHostToDevice, rr.stream)
                      : hipMemcpyAsync(snapshot.data() + offset, data, bytes, hipMemcpyDeviceToHost, rr.stream);
            offset += bytes;
        });
        const auto sync = hipStreamSynchronize(rr.stream);
        return hip_check(err == hipSuccess ? sync : err, "mistral5: prefix transfer", __FILE__, __LINE__);
    });
    if (!status.ok()) return status;
    if (hit) {
        slot_pool_.slot(slot).gdp_ring_idx = 0u;
    } else {
        const auto next = position < prompt.size() ? prompt[position] : -1;
        slot_pool_.save_prefix(slot, prompt.first(position), next, std::move(snapshot));
    }
    return Status::make_ok();
}

Status Executor::detach_mtp_tail(std::uint32_t slot) {
    auto result = slot_pool_.make_tail_writable(slot);
    if (!result.ok()) return result.status();
    const auto page = result.value();
    if (page.src < 0) return Status::make_ok();
    return team_->run([&](std::uint32_t rank) {
        auto& rr = residency_->ranks[rank];
        if (rr.dcp.enabled && rr.dcp.dcp_rank != page.rank) return Status::make_ok();
        auto& s = rr.state;
        const auto heads = rr.tp.local_attn_kv_heads;
        const auto& cfg = config();
        const auto& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
        auto err = hipSuccess;
        auto copy = [&](const auto& ptrs, std::size_t width) {
            const auto stride = width * rr.dcp.page_size;
            for (auto* data : ptrs) {
                if (err != hipSuccess) return;
                err = hipMemcpyAsync(data + page.dst * stride, data + page.src * stride,
                                     stride * sizeof(*data), hipMemcpyDeviceToDevice, rr.stream);
            }
        };
        copy(s.mqa_k_rotg4, heads * kernel::rotg4_k_slot_bytes(s.kv_format.rotg4));
        copy(s.mqa_v_rotg4, heads * kernel::rotg4_v_slot_bytes(s.kv_format.rotg4));
        copy(s.mqa_kv_fp8, heads * kFp8KvRowBytes);
        copy(s.mqa_k_bf16, heads * cfg.head_dim);
        copy(s.mqa_v_bf16, heads * cfg.head_dim);
        copy(s.dsa_k_fp8, cfg.dsa.head_dim);
        copy(s.dsa_k_fp8_scales, 1);
        copy(s.dsa_k_bf16, cfg.dsa.head_dim);
        copy(s.mtp_mqa_k_rotg4, heads * kernel::rotg4_k_slot_bytes(s.mtp_kv_format.rotg4));
        copy(s.mtp_mqa_v_rotg4, heads * kernel::rotg4_v_slot_bytes(s.mtp_kv_format.rotg4));
        copy(s.mtp_mqa_kv_fp8, heads * kFp8KvRowBytes);
        copy(s.mtp_mqa_k_bf16, heads * cfg.head_dim);
        copy(s.mtp_mqa_v_bf16, heads * cfg.head_dim);
        copy(s.mtp_dsa_k_fp8, mdsa.head_dim);
        copy(s.mtp_dsa_k_fp8_scales, 1);
        copy(s.mtp_dsa_k_bf16, mdsa.head_dim);
        return hip_check(err, "mistral5: prefix tail copy", __FILE__, __LINE__);
    });
}

Result<std::uint32_t> Executor::acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens) {
    if (const Status st = check_ready(); !st.ok()) return st;
    auto slot_res = slot_pool_.acquire_slot(prompt_len, max_new_tokens);
    if (!slot_res.ok()) return slot_res.status();
    const std::uint32_t slot_id = slot_res.value();
    if (slot_pool_.prefix_config().max_entries) return slot_id;
    mcu_hip_stream_dirty_ = true;
    Status st = residency_->reset_slot_state(slot_id);
    if (!st.ok()) {
        (void)slot_pool_.release_slot(slot_id);
        return st;
    }
    st = sync_page_tables();
    if (!st.ok()) {
        (void)slot_pool_.release_slot(slot_id);
        return st;
    }
    return slot_id;
}

Status Executor::release_slot(std::uint32_t slot_id) {
    if (const Status st = check_ready(); !st.ok()) return st;
    Status st = slot_pool_.release_slot(slot_id);
    if (!st.ok()) return st;
    return sync_page_tables();
}

Result<std::int32_t> Executor::prefill_slot(
    std::uint32_t slot_id,
    std::span<const std::int32_t> prompt,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t sample_index,
    bool sync_mtp,
    std::vector<float>* last_logits, SamplingContext context, ImageRows images) {
    if (const Status st = check_ready(); !st.ok()) return st;
    if (slot_id >= slot_pool_.max_slots() || !slot_pool_.slot(slot_id).active) {
        return Status::invalid_argument("mistral5: slot is not active", __FILE__, __LINE__);
    }
    if (prompt.empty()) {
        return Status::invalid_argument("mistral5: empty prompt", __FILE__, __LINE__);
    }
    for (const auto id : prompt) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= residency_->config.vocab_size) {
            return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
        }
    }
    SlotState& slot = slot_pool_.slot(slot_id);
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    if (slot.seq_len != 0u || prompt.size() != slot.prompt_len || prompt.size() > max_seq) {
        return Status::invalid_argument("mistral5: invalid slot prefill length", __FILE__, __LINE__);
    }
    if (!images.valid_for(prompt, residency_->config)) {
        return Status::invalid_argument("mistral5: invalid image embeddings", __FILE__, __LINE__);
    }
    const bool do_mtp = sync_mtp && mtp_enabled();
    const auto& cache = slot_pool_.prefix_config();
    Status st = Status::make_ok();
    if (const auto* hit = images.positions.empty() ? slot_pool_.attach_prefix(slot_id, prompt) : nullptr) {
        const bool reseed = do_mtp && hit->next_token != prompt[slot.seq_len];
        st = transfer_prefix(slot_id, do_mtp, 0, prompt, hit);
        if (!st.ok()) return st;
        if (do_mtp) slot.mtp_seq_len = slot.seq_len;
        if (reseed) {
            st = detach_mtp_tail(slot_id);
            if (!st.ok()) return st;
            --slot.mtp_seq_len;
            st = forward_mtp_chunk(prompt.subspan(slot.seq_len, 1), false, false, true, slot_id);
            if (!st.ok()) return st;
            ++slot.mtp_seq_len;
        }
    } else if (cache.max_entries) {
        st = residency_->reset_slot_state(slot_id);
        if (!st.ok()) return st;
        mcu_hip_stream_dirty_ = true;
    }
    st = slot_pool_.ensure_pages(slot_id, static_cast<std::uint32_t>(prompt.size()));
    if (!st.ok()) return st;
    st = sync_page_tables();
    if (!st.ok()) return st;

    const bool is_greedy = !last_logits && sampling.temperature <= 0.0f &&
                           sampling.presence_penalty == 0.0f && context.mask.empty();
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    const std::uint32_t D = residency_->config.dim;

    const auto page = slot_pool_.page_size();
    const auto tail = prompt.size() / page * page;
    std::size_t off = slot.seq_len;
    while (off < prompt.size()) {
        auto end = std::min<std::size_t>(off + max_rows, prompt.size());
        bool save = false;
        if (images.positions.empty() && cache.max_entries && off < tail) {
            auto boundary = tail;
            if (cache.save_interval)
                boundary = std::min(tail, (off / cache.save_interval + 1) * cache.save_interval);
            end = std::min(end, boundary);
            save = end == boundary;
        }
        const auto n = end - off;
        const bool is_last = end == prompt.size();
        st = forward_chunk(
            prompt.subspan(off, n),
            false,
            is_last && is_greedy,
            false,
            slot_id,
            is_last, images);
        if (!st.ok()) return st;
        slot.seq_len += static_cast<std::uint32_t>(n);

        if (do_mtp) {
            if (!is_last) {
                st = forward_mtp_chunk(
                    prompt.subspan(off + 1u, n), false, false, true, slot_id, false, images);
                if (!st.ok()) return st;
                slot.mtp_seq_len += static_cast<std::uint32_t>(n);
            } else {
                if (n > 1u) {
                    st = forward_mtp_chunk(
                        prompt.subspan(off + 1u, n - 1u), false, false, true, slot_id, false, images);
                    if (!st.ok()) return st;
                    slot.mtp_seq_len += static_cast<std::uint32_t>(n - 1u);
                }
                st = team_->run([&](std::uint32_t rank) -> Status {
                    RankResidency& rr = residency_->ranks[rank];
                    const bf16_t* src = rr.ws.final_hidden + static_cast<std::size_t>(n - 1u) * D;
                    bf16_t* dst = rr.state.slot_mtp_prev_hidden +
                        static_cast<std::size_t>(slot_id) * kGdpSnapshotSlots * D;
                    return hip_check(
                        hipMemcpyAsync(dst, src, D * sizeof(bf16_t),
                                       hipMemcpyDeviceToDevice, rr.stream),
                        "mistral5: D2D slot prefill mtp_prev_hidden", __FILE__, __LINE__);
                });
                if (!st.ok()) return st;
            }
        }
        if (save) {
            st = transfer_prefix(slot_id, do_mtp, n - 1, prompt, nullptr);
            if (!st.ok()) return st;
            if (do_mtp && is_last && slot.max_new_tokens > 1) {
                st = detach_mtp_tail(slot_id);
                if (!st.ok()) return st;
            }
        }
        off += n;
    }

    std::int32_t first_tok = 0;
    if (is_greedy) {
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            float val = 0.0f;
            std::int32_t id = 0;
            Status s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H slot prefill argmax val", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipMemcpyAsync(&id, rr.ws.tp_argmax_ids, sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H slot prefill argmax id", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: slot prefill argmax sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            std::int32_t out_id = 0;
            s = team_->all_reduce_argmax(rank, val, id, out_id);
            if (!s.ok()) return s;
            if (rank == 0u) first_tok = out_id;
            return Status::make_ok();
        });
        if (!st.ok()) return st;
    } else if (!last_logits && context.mask.empty() && gpu_gumbel_row_eligible(sampling)) {
        const std::array<scheduling::SamplingConfig, 1u> sc{sampling};
        const std::array<std::uint64_t, 1u> si{sample_index};
        std::array<std::int32_t, 1u> out_t{0};
        st = sample_rows_gpu_gumbel_coupled(1u, sc, si, out_t);
        if (!st.ok()) return st;
        first_tok = out_t[0];
    } else {
        std::vector<float> full_logits(residency_->config.vocab_size, 0.0f);
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            Status s = hip_check(
                hipMemcpyAsync(full_logits.data() + rr.tp.vocab_offset, rr.ws.logits_f32,
                               rr.tp.local_vocab_size * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H slot prefill logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            return hip_check(hipStreamSynchronize(rr.stream), "mistral5: slot prefill logits sync", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;
        if (last_logits) {
            *last_logits = std::move(full_logits);
            return 0;
        }
        st = context.apply(full_logits, sampling.presence_penalty, {}, logit_scratch_words_);
        if (!st.ok()) return st;
        st = runtime::sample_gumbel_coupled_host(
            full_logits.data(), residency_->config.vocab_size, sampling, sample_index, first_tok);
        if (!st.ok()) return st;
    }

    slot.pending_mtp_tokens.clear();
    if (do_mtp) {
        slot.pending_mtp_tokens.push_back(first_tok);
        slot.mtp_synced = true;
    } else {
        slot.mtp_synced = false;
    }
    return first_tok;
}

Result<bool> Executor::try_mcu_v2_batched_ar(
    std::span<const BatchDecodeLaneInput> lanes,
    bool allow_burst,
    std::vector<BatchDecodeLaneOutput>& out) {
    if (mcu_v2_ == nullptr || !mcu_v2_->available() || p2p_aborted()) return false;
    if (residency_->tp_size > 1u && !residency_->p2p_enabled) return false;
    const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
    if (B == 0u || B > kMistral5MaxConcurrentRequests ||
        B > residency_->ranks[0].ws.dsa_score_rows) {
        return false;
    }
    std::uint32_t sampling_mode = 0xFFFFFFFFu;
    for (std::uint32_t l = 0u; l < B; ++l) {
        if (!lanes[l].context.mask.empty()) return false;
        const std::uint32_t lm = resolve_mcu_v2_sampling_mode(
            lanes[l].sampling, residency_->tp_size, residency_->p2p_enabled, true);
        if (lm == 0xFFFFFFFFu) return false;
        if (l == 0u) sampling_mode = lm;
        else if (lm != sampling_mode) return false;
    }
    const bool is_greedy = (sampling_mode == mcu_v2::kM5SamplingModeGreedy);
    if (!is_greedy && B > residency_->ranks[0].ws.logits_max_rows) return false;
    if (sampling_mode == mcu_v2::kM5SamplingModeTopP) {
        if (residency_->tp_size == 2u && (residency_->config.vocab_size % 2u != 0u)) return false;
        Status wst = ensure_top_p_workspace(B);
        if (!wst.ok()) return false;
    }

    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    const std::uint32_t topk = std::min(residency_->config.dsa.topk, max_seq);
    Mistral5BatchDescriptor desc{};
    desc.num_rows = B;
    desc.num_lanes = B;
    std::uint32_t max_pos = 0u;
    std::uint32_t min_rem = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t min_boundary = max_seq;
    std::uint32_t ignore_eos_mask = 0u;
    mcu_v2::M5GumbelDynParams gp{};

    for (std::uint32_t l = 0u; l < B; ++l) {
        const auto& in = lanes[l];
        const SlotState& slot = slot_pool_.slot(in.slot_id);
        desc.token_ids[l] = in.pending_token;
        desc.row_slot[l] = in.slot_id;
        desc.row_pos[l] = slot.seq_len;
        desc.lane_slot[l] = in.slot_id;
        desc.lane_row_start[l] = l;
        desc.lane_row_count[l] = 1u;
        desc.lane_last_row[l] = l;
        desc.lane_gdp_ring_idx[l] = slot.gdp_ring_idx;
        if (slot.seq_len > max_pos) max_pos = slot.seq_len;
        if (in.max_remaining_tokens < min_rem) min_rem = in.max_remaining_tokens;
        if (max_seq - slot.seq_len < min_boundary) min_boundary = max_seq - slot.seq_len;
        if (in.ignore_eos) ignore_eos_mask |= (1u << l);
        if (!is_greedy) fill_mcu_v2_gumbel_lane(gp, l, in.sampling, in.sample_index);
    }
    desc.max_row_pos = max_pos;

    const bool sparse_topk_active = (max_pos + 1u > topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, max_pos);
    if (!sparse_topk_active && topk >= max_pos) {
        min_boundary = std::min(min_boundary, topk - max_pos);
    }
    if (residency_->dcp_enabled && max_pos < 65536u) {
        min_boundary = std::min(min_boundary, 65536u - max_pos);
    }
    std::uint32_t burst_limit = mcu_v2::compute_ar_burst_limit(
        mcu_v2_->configured_max_burst_steps(), min_rem, min_boundary, allow_burst);

    Status pages_err = Status::make_ok();
    for (std::uint32_t l = 0u; l < B; ++l) {
        const SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        Status pst = slot_pool_.ensure_pages(lanes[l].slot_id, slot.seq_len + burst_limit);
        if (!pst.ok()) {
            pages_err = std::move(pst);
            break;
        }
    }
    if (!pages_err.ok() && burst_limit > 1u) {
        burst_limit = 1u;
        for (std::uint32_t l = 0u; l < B; ++l) {
            const SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
            Status pst = slot_pool_.ensure_pages(lanes[l].slot_id, slot.seq_len + 1u);
            if (!pst.ok()) return pst;
        }
    } else if (!pages_err.ok()) {
        return pages_err;
    }

    Status sync_st = sync_page_tables();
    if (!sync_st.ok()) return sync_st;

    mcu_v2::M5McuPlanKey key{};
    key.rows = B;
    key.num_lanes = B;
    key.batched = true;
    key.sparse_topk_active = sparse_topk_active;
    key.dcp_packed_topk = dcp_packed_topk;
    key.sampling_mode = sampling_mode;
    key.plan_kind = static_cast<std::uint32_t>(mcu_v2::M5PlanKind::Ar);

    bool need_build = false;
    for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
        if (!mcu_v2_->has_plan(r, key)) need_build = true;
    }
    const std::size_t scratch_bytes =
        static_cast<std::size_t>(residency_->ranks[0].ws.max_batch_rows) *
        std::max<std::size_t>(residency_->config.dim, residency_->config.moe.expert_latent_dim) *
        sizeof(bf16_t);
    const std::uint32_t vocab = residency_->config.vocab_size;

    if (need_build) {
        std::array<bool, kMaxTpRanks> rank_ok{};
        Status bst = team_->run([&](std::uint32_t rank) -> Status {
            if (mcu_v2_->has_plan(rank, key)) {
                rank_ok[rank] = true;
                return Status::make_ok();
            }
            RankResidency& rr = residency_->ranks[rank];
            runtime::gpu_mcu::KernelLaunchRecorder rec;
            runtime::gpu_mcu::KernelLaunchRecorder top_p_prep;
            rec.launches.reserve(1024u);
            {
                runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                Status rst = run_rank_chunk(
                    rank, B, 0u, true, is_greedy, true, nullptr,
                    sparse_topk_active, false, rr.ws.batch_desc,
                    B, 0u, true, dcp_packed_topk);
                if (!rst.ok()) return rst;
                if (sampling_mode == mcu_v2::kM5SamplingModeGumbel) {
                    const hipError_t err = launch_row_max_validate_f32(
                        rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                        B, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                    if (err != hipSuccess) return hip_check(err, "mistral5 mcu_v2 batch row_max", __FILE__, __LINE__);
                } else if (sampling_mode == mcu_v2::kM5SamplingModeTopP && residency_->tp_size == 2u) {
                    const hipError_t err = launch_gather_logits(
                        residency_->top_p_logits_f32, rr.ws.logits_f32, B, 0u,
                        rr.ws.logits_max_rows, residency_->top_p_logits_rows, vocab,
                        rr.tp.local_vocab_size, rr.tp.vocab_offset, rr.stream);
                    if (err != hipSuccess) return hip_check(err, "mistral5 mcu_v2 batch gather_logits", __FILE__, __LINE__);
                }
            }
            if (sampling_mode == mcu_v2::kM5SamplingModeTopP && rank == 0u) {
                const float* full_logits = (residency_->tp_size == 1u)
                    ? rr.ws.logits_f32 : residency_->top_p_logits_f32;
                runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&top_p_prep);
                const hipError_t e1 = launch_row_max_validate_f32(
                    full_logits, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                    B, vocab, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                if (e1 != hipSuccess) return hip_check(e1, "mistral5 mcu_v2 batch top_p row_max", __FILE__, __LINE__);
                float* av = reinterpret_cast<float*>(rr.ws.tp_reduce_buf);
                std::int32_t* ai = reinterpret_cast<std::int32_t*>(av + B);
                const hipError_t e2 = launch_argmax_f32(full_logits, av, ai, B, vocab, 0u, rr.stream);
                if (e2 != hipSuccess) return hip_check(e2, "mistral5 mcu_v2 batch top_p argmax", __FILE__, __LINE__);
            }
            if (rec.unsupported || rec.launches.empty() || top_p_prep.unsupported) {
                std::fprintf(stderr, "mistral5 mcu_v2 plan fallback (rank=%u): unsupported=%d launches=%zu\n",
                             rank, (rec.unsupported || top_p_prep.unsupported) ? 1 : 0, rec.launches.size());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            Status pst = mcu_v2_->build_and_cache_plan(
                rank, key, rr, rec.launches, top_p_prep.launches, residency_->top_p_logits_f32);
            if (!pst.ok()) {
                if (pst.code() != Status::Code::unsupported) return pst;
                std::fprintf(stderr, "mistral5 mcu_v2 plan fallback (rank=%u): %s\n",
                             rank, pst.message().c_str());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            rank_ok[rank] = true;
            return Status::make_ok();
        });
        if (!bst.ok()) return bst;
        bool all_ok = true;
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!rank_ok[r]) all_ok = false;
        }
        if (!all_ok) {
            mcu_v2_->record_fallback();
            return false;
        }
    }

    const bool sync_hip = mcu_hip_stream_dirty_;
    std::array<mcu_v2::M5McuHostOutput, kMaxTpRanks> rank_out{};
    Status est = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Mistral5BatchDescriptor desc_r = desc;
        desc_r.max_local_len = dcp_local_valid_len(
            max_pos + 1u, rr.dcp.dcp_rank, rr.dcp.dcp_world, rr.dcp.page_size);
        return mcu_v2_->execute_batch(
            rank, key, rr, desc_r, burst_limit, ignore_eos_mask,
            kMistral5EosTokenId, sync_hip, rank_out[rank], is_greedy ? nullptr : &gp);
    });
    if (!est.ok()) return est;
    mcu_hip_stream_dirty_ = false;

    const std::uint32_t steps = rank_out[0].steps_completed;
    if (steps == 0u || steps > burst_limit) {
        return Status::invalid_state("mistral5 mcu_v2: invalid batched step count",
                                     __FILE__, __LINE__);
    }
    out.assign(B, BatchDecodeLaneOutput{});
    for (std::uint32_t l = 0u; l < B; ++l) {
        out[l].slot_id = lanes[l].slot_id;
        out[l].emitted_tokens.reserve(steps);
        for (std::uint32_t s = 0u; s < steps; ++s) {
            out[l].emitted_tokens.push_back(
                rank_out[0].emitted[s * mcu_v2::kM5CtrlMaxLanes + l]);
        }
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        slot.seq_len += steps;
        slot.mtp_synced = false;
        slot.pending_mtp_tokens.clear();
        if (lanes[l].slot_id == 0u) {
            for (auto& rr : residency_->ranks) rr.state.seq_len = slot.seq_len;
        }
    }
    return true;
}

Result<bool> Executor::try_mcu_v2_batched_mtp(
    std::span<const BatchDecodeLaneInput> lanes,
    std::uint32_t uniform_k,
    bool allow_burst,
    std::vector<BatchDecodeLaneOutput>& out) {
    if (mcu_v2_ == nullptr || !mcu_v2_->available() || p2p_aborted()) return false;
    if (residency_->tp_size > 1u && !residency_->p2p_enabled) return false;
    const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
    if (B == 0u || B > kMistral5MaxConcurrentRequests || uniform_k == 0u || uniform_k > 3u) {
        return false;
    }

    std::uint32_t sampling_mode = 0xFFFFFFFFu;
    for (std::uint32_t l = 0u; l < B; ++l) {
        if (!lanes[l].context.mask.empty()) return false;
        const std::uint32_t lm = resolve_mcu_v2_sampling_mode(
            lanes[l].sampling, residency_->tp_size, residency_->p2p_enabled, false);
        if (lm == 0xFFFFFFFFu) return false;
        if (l == 0u) sampling_mode = lm;
        else if (lm != sampling_mode) return false;
    }
    const bool is_greedy = (sampling_mode == mcu_v2::kM5SamplingModeGreedy);
    const Mistral5Config& cfg = residency_->config;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    const std::uint32_t max_batch_rows = std::min(
        residency_->ranks[0].ws.max_batch_rows, kMistral5MaxBatchRows);
    const bool use_top2_margin = (B == 1u && dyn_k_policy_.enabled);
    const std::uint32_t max_k = use_top2_margin
        ? std::min<std::uint32_t>({resolved_mtp_drafts_, kMistral5MaxMtpDepth,
                                   mistral5_draft_k_cap(B, max_batch_rows)})
        : uniform_k;
    if (max_k == 0u || B * (max_k + 1u) > max_batch_rows) return false;
    if (!is_greedy && B * (max_k + 1u) > residency_->ranks[0].ws.logits_max_rows) return false;

    const std::uint32_t dsa_topk = std::min(cfg.dsa.topk, max_seq);
    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
    const std::uint32_t mtp_dsa_topk = std::min(mdsa.topk, max_seq);

    Mistral5BatchDescriptor init_d1{};
    std::uint32_t d1_row = 0u;
    std::uint32_t d1_max_pos = 0u;
    std::uint32_t max_target_pos = 0u;
    std::uint32_t min_rem = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t min_boundary = max_seq;
    std::uint32_t ignore_eos_mask = 0u;

    mcu_v2::M5BatchMtpExecParams ep{};
    ep.num_lanes = B;
    ep.planned_k = uniform_k;
    ep.eos_token_id = kMistral5EosTokenId;
    ep.gdp_enabled = cfg.gdp.enabled && !residency_->ranks[0].state.gdp_ssm_snapshots.empty();
    ep.max_batch_rows = max_batch_rows;
    ep.max_draft_cap = max_k;
    ep.verify_budget_cap = verify_budget_;
    ep.dyn_k_policy = dyn_k_policy_;
    ep.lane0_budget_state = slot_pool_.slot(lanes[0].slot_id).budget_state;
    ep.sampling_mode = sampling_mode;

    for (std::uint32_t l = 0u; l < B; ++l) {
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        if (!slot.mtp_synced) return false;
        if (slot.pending_mtp_tokens.empty()) {
            slot.pending_mtp_tokens.push_back(lanes[l].pending_token);
        } else {
            slot.pending_mtp_tokens.back() = lanes[l].pending_token;
        }
        const std::uint32_t cnt = static_cast<std::uint32_t>(slot.pending_mtp_tokens.size());
        if (cnt == 0u || cnt > kGdpSnapshotSlots || slot.mtp_seq_len > slot.seq_len ||
            cnt != slot.seq_len - slot.mtp_seq_len || d1_row + cnt > max_batch_rows) {
            return false;
        }
        init_d1.lane_slot[l] = lanes[l].slot_id;
        init_d1.lane_row_start[l] = d1_row;
        init_d1.lane_row_count[l] = cnt;
        init_d1.lane_last_row[l] = d1_row + cnt - 1u;
        init_d1.lane_gdp_ring_idx[l] = slot.gdp_ring_idx;
        for (std::uint32_t t = 0u; t < cnt; ++t) {
            const std::uint32_t pos = slot.mtp_seq_len + t;
            init_d1.token_ids[d1_row + t] = slot.pending_mtp_tokens[t];
            init_d1.row_slot[d1_row + t] = lanes[l].slot_id;
            init_d1.row_pos[d1_row + t] = pos;
            if (pos > d1_max_pos) d1_max_pos = pos;
        }
        d1_row += cnt;

        ep.lane_slot[l] = lanes[l].slot_id;
        ep.lane_seq_len[l] = slot.seq_len;
        ep.lane_committed_mtp_len[l] = slot.mtp_seq_len;
        ep.lane_max_remaining[l] = lanes[l].max_remaining_tokens;
        ep.lane_gdp_ring_idx[l] = slot.gdp_ring_idx;
        ep.lane_pending_cnt[l] = cnt;
        ep.lane_pending_token[l] = lanes[l].pending_token;
        if (!is_greedy) fill_mcu_v2_gumbel_lane(ep.gumbel_params, l, lanes[l].sampling, lanes[l].sample_index);
        if (lanes[l].ignore_eos) ignore_eos_mask |= (1u << l);
        if (slot.seq_len > max_target_pos) max_target_pos = slot.seq_len;
        if (lanes[l].max_remaining_tokens < min_rem) min_rem = lanes[l].max_remaining_tokens;
    }

    std::uint32_t padded_d1_rows = d1_row;
    if (B > 4u) {
        padded_d1_rows = std::min<std::uint32_t>(max_batch_rows, ((d1_row + 3u) / 4u) * 4u);
        for (std::uint32_t r = d1_row; r < padded_d1_rows; ++r) {
            init_d1.token_ids[r] = 0;
            init_d1.row_slot[r] = 0xffffffffu;
            init_d1.row_pos[r] = 0u;
        }
    }
    init_d1.num_rows = padded_d1_rows;
    init_d1.num_lanes = B;
    init_d1.max_row_pos = d1_max_pos;

    const bool sparse_topk_active = (max_target_pos + max_k + 1u > dsa_topk);
    const bool mtp_sparse_topk = (d1_max_pos + max_k + 1u > mtp_dsa_topk);
    const bool dcp_packed_topk =
        use_packed_dcp_topk(residency_->dcp_enabled, sparse_topk_active, max_target_pos + max_k);

    for (std::uint32_t l = 0u; l < B; ++l) {
        std::uint32_t lim = max_seq;
        if (!sparse_topk_active && dsa_topk > ep.lane_seq_len[l]) lim = std::min(lim, dsa_topk);
        if (!mtp_sparse_topk && mtp_dsa_topk > ep.lane_committed_mtp_len[l]) lim = std::min(lim, mtp_dsa_topk);
        if (residency_->dcp_enabled && ep.lane_seq_len[l] < 65536u) lim = std::min(lim, 65536u);
        ep.lane_seq_limit[l] = lim;
        const std::uint32_t bnd = (lim > ep.lane_seq_len[l]) ? (lim - ep.lane_seq_len[l]) : 0u;
        if (bnd < min_boundary) min_boundary = bnd;
    }

    std::uint32_t burst_rounds = mcu_v2::compute_mtp_burst_limit(
        mcu_v2_->configured_max_burst_steps(), min_rem, min_boundary, max_k + 1u, allow_burst);

    Status pages_err = Status::make_ok();
    for (std::uint32_t l = 0u; l < B; ++l) {
        const SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        const std::uint32_t need_toks =
            (burst_rounds > 1u) ? (burst_rounds * (max_k + 1u)) : (uniform_k + 1u);
        Status pst = slot_pool_.ensure_pages(lanes[l].slot_id, slot.seq_len + need_toks);
        if (!pst.ok()) {
            pages_err = std::move(pst);
            break;
        }
    }
    if (!pages_err.ok() && burst_rounds > 1u) {
        burst_rounds = 1u;
        for (std::uint32_t l = 0u; l < B; ++l) {
            const SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
            Status pst = slot_pool_.ensure_pages(lanes[l].slot_id, slot.seq_len + uniform_k + 1u);
            if (!pst.ok()) return pst;
        }
    } else if (!pages_err.ok()) {
        return pages_err;
    }
    Status sync_st = sync_page_tables();
    if (!sync_st.ok()) return sync_st;

    ep.burst_rounds_limit = burst_rounds;
    ep.ignore_eos_mask = ignore_eos_mask;

    mcu_v2::M5McuPlanKey key{};
    key.rows = B * (max_k + 1u);
    key.num_lanes = B;
    key.batched = true;
    key.sparse_topk_active = sparse_topk_active;
    key.dcp_packed_topk = dcp_packed_topk;
    key.sampling_mode = sampling_mode;
    key.plan_kind = static_cast<std::uint32_t>(mcu_v2::M5PlanKind::BatchedMtp);
    key.mtp_sparse_topk = mtp_sparse_topk;
    key.use_top2_margin = use_top2_margin;
    key.max_k = max_k;

    bool need_build = false;
    for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
        if (!mcu_v2_->has_plan(r, key)) need_build = true;
    }
    const std::size_t scratch_bytes =
        static_cast<std::size_t>(residency_->ranks[0].ws.max_batch_rows) *
        std::max<std::size_t>(D, cfg.moe.expert_latent_dim) *
        sizeof(bf16_t);

    if (need_build) {
        std::vector<std::uint32_t> bucket_sizes;
        const std::uint32_t max_d1 = std::min<std::uint32_t>(max_batch_rows, B * kGdpSnapshotSlots);
        for (std::uint32_t r = B; r <= max_d1; ++r) {
            const std::uint32_t p = (B > 4u)
                ? std::min<std::uint32_t>(max_batch_rows, ((r + 3u) / 4u) * 4u) : r;
            if (bucket_sizes.empty() || bucket_sizes.back() != p) {
                bucket_sizes.push_back(p);
            }
        }
        std::array<bool, kMaxTpRanks> rank_ok{};
        Status bst = team_->run([&](std::uint32_t rank) -> Status {
            if (mcu_v2_->has_plan(rank, key)) {
                rank_ok[rank] = true;
                return Status::make_ok();
            }
            RankResidency& rr = residency_->ranks[rank];
            mcu_v2::M5BatchMtpRecordedSubplans sp{};
            bool any_unsupported = false;

            for (const std::uint32_t r_d1 : bucket_sizes) {
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(96u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_mtp_rank_chunk(
                        rank, r_d1, 0u, true, use_top2_margin, false, true,
                        nullptr, mtp_sparse_topk, rr.ws.batch_desc, B, 0u,
                        true, true, is_greedy, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                    if (max_k >= 2u) {
                        const hipError_t ge = launch_mtp_gather_rows_bf16(
                            rr.ws.mtp_hidden_out, rr.ws.batch_desc->lane_last_row,
                            rr.ws.mtp_prev_hidden, B, D, rr.stream);
                        if (ge != hipSuccess) return hip_check(ge, "mistral5 mcu_v2 mtp gather0", __FILE__, __LINE__);
                    }
                    if (sampling_mode == mcu_v2::kM5SamplingModeGumbel && !use_top2_margin) {
                        const hipError_t re = launch_row_max_validate_f32(
                            rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                            B, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                        if (re != hipSuccess) return hip_check(re, "mistral5 mcu_v2 mtp d0 row_max", __FILE__, __LINE__);
                    }
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.d1_buckets.emplace_back(r_d1, std::move(rec.launches));
            }
            for (std::uint32_t d = 1u; !any_unsupported && d < max_k; ++d) {
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(96u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_mtp_rank_chunk(
                        rank, B, 0u, true, use_top2_margin, false, true,
                        nullptr, mtp_sparse_topk, rr.ws.batch_desc, B, 0u,
                        true, false, is_greedy, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                    if (d + 1u < max_k) {
                        const hipError_t ge = launch_mtp_gather_rows_bf16(
                            rr.ws.mtp_hidden_out, rr.ws.batch_desc->lane_last_row,
                            rr.ws.mtp_prev_hidden, B, D, rr.stream);
                        if (ge != hipSuccess) return hip_check(ge, "mistral5 mcu_v2 mtp gatherk", __FILE__, __LINE__);
                    }
                    if (sampling_mode == mcu_v2::kM5SamplingModeGumbel && !use_top2_margin) {
                        const hipError_t re = launch_row_max_validate_f32(
                            rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                            B, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                        if (re != hipSuccess) return hip_check(re, "mistral5 mcu_v2 mtp dk row_max", __FILE__, __LINE__);
                    }
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.draft_next[d - 1u] = std::move(rec.launches);
            }
            const std::uint32_t k_begin = use_top2_margin ? 1u : max_k;
            for (std::uint32_t k = k_begin; !any_unsupported && k <= max_k; ++k) {
                const std::uint32_t v_rows = B * (k + 1u);
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                rec.launches.reserve(1024u);
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    Status rst = run_rank_chunk(
                        rank, v_rows, 0u, true, is_greedy, true, nullptr,
                        sparse_topk_active, true, rr.ws.batch_desc,
                        B, 0u, true, dcp_packed_topk);
                    if (!rst.ok()) return rst;
                    if (sampling_mode == mcu_v2::kM5SamplingModeGumbel) {
                        const hipError_t re = launch_row_max_validate_f32(
                            rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                            v_rows, rr.tp.local_vocab_size, rr.stream, rr.ws.tp_reduce_buf, scratch_bytes);
                        if (re != hipSuccess) return hip_check(re, "mistral5 mcu_v2 batch verify row_max", __FILE__, __LINE__);
                    }
                }
                if (rec.unsupported || rec.launches.empty()) { any_unsupported = true; break; }
                sp.verify[k - 1u] = std::move(rec.launches);
            }
            if (!any_unsupported) {
                runtime::gpu_mcu::KernelLaunchRecorder rec;
                {
                    runtime::gpu_mcu::ScopedKernelLaunchRecorder scope(&rec);
                    const hipError_t se = launch_mtp_scatter_slot_prev_hidden_bf16(
                        rr.ws.final_hidden,
                        rr.ws.batch_desc->lane_slot,
                        rr.ws.batch_desc->lane_row_start,
                        rr.state.keep_counts_dev,
                        rr.state.slot_mtp_prev_hidden,
                        B, D, rr.stream);
                    if (se != hipSuccess) return hip_check(se, "mistral5 mcu_v2 mtp scatter", __FILE__, __LINE__);
                }
                if (rec.unsupported || rec.launches.empty()) any_unsupported = true;
                else sp.scatter_prev_hidden = std::move(rec.launches);
            }

            if (any_unsupported) {
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            Status pst = mcu_v2_->build_and_cache_batch_mtp_plan(rank, key, rr, sp);
            if (!pst.ok()) {
                if (pst.code() != Status::Code::unsupported) return pst;
                std::fprintf(stderr, "mistral5 mcu_v2 batch mtp plan fallback (rank=%u): %s\n",
                             rank, pst.message().c_str());
                rank_ok[rank] = false;
                return Status::make_ok();
            }
            rank_ok[rank] = true;
            return Status::make_ok();
        });
        if (!bst.ok()) return bst;
        bool all_ok = true;
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!rank_ok[r]) all_ok = false;
        }
        if (!all_ok) {
            mcu_v2_->record_fallback();
            return false;
        }
    }

    const bool sync_hip = mcu_hip_stream_dirty_;
    std::array<mcu_v2::M5McuHostOutput, kMaxTpRanks> rank_out{};
    Status est = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        mcu_v2::M5BatchMtpExecParams ep_r = ep;
        ep_r.init_d1_desc = init_d1;
        ep_r.init_d1_desc.max_local_len = dcp_local_valid_len(
            d1_max_pos + 1u, rr.dcp.dcp_rank, rr.dcp.dcp_world, rr.dcp.page_size);
        return mcu_v2_->execute_batch_mtp(rank, key, rr, ep_r, sync_hip, rank_out[rank]);
    });
    if (!est.ok()) return est;
    mcu_hip_stream_dirty_ = false;

    const auto& ho = rank_out[0];
    const std::uint32_t n_rounds = ho.steps_completed;
    if (n_rounds == 0u || n_rounds > burst_rounds) {
        return Status::invalid_state("mistral5 mcu_v2: invalid batched MTP round count",
                                     __FILE__, __LINE__);
    }
    out.assign(B, BatchDecodeLaneOutput{});
    for (std::uint32_t l = 0u; l < B; ++l) {
        const std::uint32_t tot = ho.lane_total_emitted[l];
        if (tot == 0u || tot > mcu_v2::kM5MtpMaxEmittedPerLane) {
            return Status::invalid_state("mistral5 mcu_v2: invalid batched MTP emitted count",
                                         __FILE__, __LINE__);
        }
        auto& lo = out[l];
        lo.slot_id = lanes[l].slot_id;
        lo.emitted_tokens.reserve(tot);
        for (std::uint32_t i = 0u; i < tot; ++i) {
            lo.emitted_tokens.push_back(ho.mtp_emitted[l * mcu_v2::kM5MtpMaxEmittedPerLane + i]);
        }
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        lo.round_summaries.reserve(n_rounds);
        for (std::uint32_t r = 0u; r < n_rounds; ++r) {
            const auto& rs = ho.batch_round_summaries[l * mcu_v2::kM5MtpMaxBurstRounds + r];
            lo.round_summaries.push_back(MtpRoundSummaryRecord{
                rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped != 0u});
            slot.budget_state.observe_round(rs.accepted, rs.drafted);
            mtp_stats_.record_round(rs.planned_k, rs.drafted, rs.accepted, rs.emitted_n, rs.early_stopped != 0u);
        }
        const auto& last_rs = ho.batch_round_summaries[l * mcu_v2::kM5MtpMaxBurstRounds + (n_rounds - 1u)];
        lo.planned_k = last_rs.planned_k;
        lo.drafted = last_rs.drafted;
        lo.accepted = last_rs.accepted;
        lo.early_stopped = (last_rs.early_stopped != 0u);

        slot.seq_len = ho.lane_seq_len[l];
        slot.mtp_seq_len = ho.lane_committed_mtp_len[l];
        slot.gdp_ring_idx = static_cast<std::uint8_t>(ho.lane_gdp_ring_idx[l]);
        slot.pending_mtp_tokens.clear();
        const std::uint32_t pcnt = ho.lane_pending_cnt[l] <= 4u ? ho.lane_pending_cnt[l] : 0u;
        for (std::uint32_t i = 0u; i < pcnt; ++i) {
            slot.pending_mtp_tokens.push_back(ho.lane_pending_tokens[l * 4u + i]);
        }
        slot.mtp_synced = (pcnt > 0u);
        if (lanes[l].slot_id == 0u) {
            for (auto& rr : residency_->ranks) {
                rr.state.seq_len = slot.seq_len;
                rr.state.mtp_seq_len = slot.mtp_seq_len;
            }
        }
    }
    return true;
}

Result<std::vector<BatchDecodeLaneOutput>> Executor::batched_ar_decode_step(
    std::span<const BatchDecodeLaneInput> lanes,
    bool allow_burst) {
    if (const Status st = check_ready(); !st.ok()) return st;
    const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
    if (lanes.empty() || lanes.size() > slot_pool_.max_slots()) {
        return Status::invalid_argument("mistral5: invalid batch lane count", __FILE__, __LINE__);
    }
    const std::uint32_t vocab = residency_->config.vocab_size;
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    bool all_greedy = true;
    std::uint32_t seen = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        const auto& in = lanes[l];
        if (!slot_pool_.valid_decode_lane(in.slot_id, in.max_remaining_tokens, seen)) {
            return Status::invalid_argument("mistral5: invalid or duplicate slot in batch", __FILE__, __LINE__);
        }
        seen |= 1u << in.slot_id;
        if (in.pending_token < 0 || static_cast<std::uint32_t>(in.pending_token) >= vocab) {
            return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
        }
        if (slot_pool_.slot(in.slot_id).seq_len >= max_seq) {
            return Status::invalid_argument("mistral5: slot at max_seq_len", __FILE__, __LINE__);
        }
        if (in.sampling.temperature > 0.0f || in.sampling.presence_penalty != 0.0f ||
            !in.context.mask.empty()) all_greedy = false;
    }

    if (mcu_v2_ != nullptr && mcu_v2_->available()) {
        std::vector<BatchDecodeLaneOutput> mcu_out;
        auto mr = try_mcu_v2_batched_ar(lanes, allow_burst, mcu_out);
        if (!mr.ok()) return mr.status();
        if (mr.value()) return mcu_out;
    }

    Mistral5BatchDescriptor desc{};
    desc.num_rows = B;
    desc.num_lanes = B;
    std::uint32_t max_pos = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        const auto& in = lanes[l];
        SlotState& slot = slot_pool_.slot(in.slot_id);
        Status st = slot_pool_.ensure_pages(in.slot_id, slot.seq_len + 1u);
        if (!st.ok()) return st;
        desc.token_ids[l] = in.pending_token;
        desc.row_slot[l] = in.slot_id;
        desc.row_pos[l] = slot.seq_len;
        desc.lane_slot[l] = in.slot_id;
        desc.lane_row_start[l] = l;
        desc.lane_row_count[l] = 1u;
        desc.lane_last_row[l] = l;
        desc.lane_gdp_ring_idx[l] = slot.gdp_ring_idx;
        if (slot.seq_len > max_pos) max_pos = slot.seq_len;
    }
    desc.max_row_pos = max_pos;

    Status st = forward_batch(desc, true, all_greedy, false);
    if (!st.ok()) return st;

    std::vector<BatchDecodeLaneOutput> outputs(B);
    if (all_greedy) {
        for (std::uint32_t l = 0u; l < B; ++l) {
            std::int32_t best_id;
            st = merge_batch_argmax(*residency_, l, best_id);
            if (!st.ok()) return st;
            outputs[l].slot_id = lanes[l].slot_id;
            outputs[l].emitted_tokens.push_back(best_id);
        }
    } else if (B <= kMistral5GpuGumbelMaxRows &&
               std::all_of(lanes.begin(), lanes.end(), [this](const auto& lane) {
                   return lane.context.mask.empty() && gpu_gumbel_row_eligible(lane.sampling);
               })) {
        std::array<scheduling::SamplingConfig, kMistral5GpuGumbelMaxRows> sc{};
        std::array<std::uint64_t, kMistral5GpuGumbelMaxRows> si{};
        std::array<std::int32_t, kMistral5GpuGumbelMaxRows> tokens{};
        for (std::uint32_t l = 0u; l < B; ++l) {
            sc[l] = lanes[l].sampling;
            si[l] = lanes[l].sample_index;
        }
        st = sample_rows_gpu_gumbel_coupled(B, sc, si, tokens);
        if (!st.ok()) return st;
        for (std::uint32_t l = 0u; l < B; ++l) {
            outputs[l].slot_id = lanes[l].slot_id;
            outputs[l].emitted_tokens.push_back(tokens[l]);
        }
    } else {
        std::vector<float> all_logits(static_cast<std::size_t>(B) * vocab, 0.0f);
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            std::vector<float> tmp(static_cast<std::size_t>(B) * local_v, 0.0f);
            Status s = hip_check(
                hipMemcpyAsync(tmp.data(), rr.ws.logits_f32, tmp.size() * sizeof(float),
                               hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H batch ar logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: batch ar logits sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            for (std::uint32_t l = 0u; l < B; ++l) {
                std::copy_n(
                    tmp.data() + static_cast<std::size_t>(l) * local_v, local_v,
                    all_logits.data() + static_cast<std::size_t>(l) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        for (std::uint32_t l = 0u; l < B; ++l) {
            float* row_ptr = all_logits.data() + static_cast<std::size_t>(l) * vocab;
            st = lanes[l].context.apply({row_ptr, vocab}, lanes[l].sampling.presence_penalty,
                                        {}, logit_scratch_words_);
            if (!st.ok()) return st;
            std::int32_t tok = -1;
            st = runtime::sample_gumbel_coupled_host(
                row_ptr, vocab, lanes[l].sampling, lanes[l].sample_index, tok);
            if (!st.ok()) return st;
            outputs[l].slot_id = lanes[l].slot_id;
            outputs[l].emitted_tokens.push_back(tok);
        }
    }

    for (std::uint32_t l = 0u; l < B; ++l) {
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        slot.seq_len += 1u;
        slot.mtp_synced = false;
        slot.pending_mtp_tokens.clear();
        if (lanes[l].slot_id == 0u) {
            for (auto& rr : residency_->ranks) rr.state.seq_len = slot.seq_len;
        }
    }
    return outputs;
}

Result<std::vector<BatchDecodeLaneOutput>> Executor::batched_speculative_decode_round(
    std::span<const BatchDecodeLaneInput> lanes,
    bool allow_burst) {
    if (const Status st = check_ready(); !st.ok()) return st;
    const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
    if (lanes.empty() || lanes.size() > slot_pool_.max_slots()) {
        return Status::invalid_argument("mistral5: invalid batch lane count", __FILE__, __LINE__);
    }
    if (!mtp_enabled()) {
        return batched_ar_decode_step(lanes, allow_burst);
    }

    const Mistral5Config& cfg = residency_->config;
    const std::uint32_t vocab = cfg.vocab_size;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    bool all_greedy = true;
    std::uint32_t seen = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        const auto& in = lanes[l];
        if (!slot_pool_.valid_decode_lane(in.slot_id, in.max_remaining_tokens, seen)) {
            return Status::invalid_argument("mistral5: invalid or duplicate slot in speculative batch", __FILE__, __LINE__);
        }
        seen |= 1u << in.slot_id;
        if (in.pending_token < 0 || static_cast<std::uint32_t>(in.pending_token) >= vocab) {
            return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
        }
        if (slot_pool_.slot(in.slot_id).seq_len >= max_seq) {
            return Status::invalid_argument("mistral5: slot at max_seq_len", __FILE__, __LINE__);
        }
        if (in.sampling.temperature > 0.0f || in.sampling.presence_penalty != 0.0f ||
            !in.context.mask.empty()) all_greedy = false;
    }

    const std::uint32_t max_verify_rows = all_greedy
        ? std::min(residency_->ranks[0].ws.max_batch_rows, kMistral5MaxBatchRows)
        : std::min({residency_->ranks[0].ws.max_batch_rows, kMistral5MaxBatchRows,
                    residency_->ranks[0].ws.logits_max_rows});
    const std::uint32_t max_k_by_batch = mistral5_draft_k_cap(B, max_verify_rows);
    std::uint32_t target_k = resolved_mtp_drafts_;
    if (B >= 2u && dyn_k_policy_.enabled) {
        target_k = std::min(resolved_mtp_drafts_, (B == 2u || (B >= 6u && B <= 8u)) ? 1u : 2u);
    }
    target_k = std::min(target_k, max_k_by_batch);

    std::array<std::uint32_t, kMistral5MaxConcurrentRequests> lane_k{};
    std::uint32_t max_lane_k = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        std::uint32_t pk = 0u;
        if (slot.mtp_synced && lanes[l].context.mask.empty() && lanes[l].max_remaining_tokens > 1u && slot.seq_len + 1u < max_seq) {
            if (B == 1u && dyn_k_policy_.enabled) {
                const std::array<runtime::SpecSessionBudgetState, 1u> sess_arr{slot.budget_state};
                pk = plan_mistral5_dyn_k(sess_arr, dyn_k_policy_, max_verify_rows).per_session_k[0];
            } else {
                pk = target_k;
            }
            const std::uint32_t max_fit = std::min<std::uint32_t>({
                resolved_mtp_drafts_,
                max_k_by_batch,
                lanes[l].max_remaining_tokens - 1u,
                max_seq - slot.seq_len - 1u,
                kMistral5MaxMtpDepth});
            pk = std::min(pk, max_fit);
        }
        lane_k[l] = pk;
    }
    std::array<bool, kMistral5MaxConcurrentRequests> catch_up{};
    if (verify_budget_) {
        std::array<runtime::SpecBudgetSession, kMistral5MaxConcurrentRequests> sessions{};
        for (std::uint32_t l = 0; l < B; ++l) {
            const auto& state = slot_pool_.slot(lanes[l].slot_id).budget_state;
            sessions[l] = {lane_k[l], 1u, state.acc_ema, state.spec_rounds != 0u,
                           state.was_active, state.active_streak, state.idle_streak,
                           lane_k[l] != 0u, lanes[l].slot_id};
        }
        runtime::SpecBudgetConfig policy{};
        policy.verify_row_budget = std::min(verify_budget_, max_verify_rows);
        policy.policy = budget_policy_;
        runtime::allocate_spec_draft_budget(std::span(sessions).first(B), policy, std::span(lane_k).first(B));
        for (std::uint32_t l = 0; l < B; ++l) {
            catch_up[l] = verify_budget_ > 1 && sessions[l].eligible && !lane_k[l];
        }
    }
    std::uint32_t history_rows = 0;
    for (std::uint32_t l = 0; l < B; ++l) {
        const auto& slot = slot_pool_.slot(lanes[l].slot_id);
        if (lane_k[l] || catch_up[l]) {
            const auto pending = std::max<std::size_t>(1u, slot.pending_mtp_tokens.size());
            if (mistral5_mtp_history_fits(history_rows, pending, residency_->ranks[0].ws.max_batch_rows)) {
                history_rows += static_cast<std::uint32_t>(pending);
            } else {
                lane_k[l] = 0;
                catch_up[l] = false;
            }
        }
        max_lane_k = std::max(max_lane_k, lane_k[l]);
        Status st = slot_pool_.ensure_pages(lanes[l].slot_id, slot.seq_len + lane_k[l] + 1u);
        if (!st.ok()) return st;
    }

    if (max_lane_k == 0u &&
        std::none_of(catch_up.begin(), catch_up.end(), [](bool v) { return v; })) {
        auto ar_res = batched_ar_decode_step(lanes, allow_burst);
        if (!ar_res.ok()) return ar_res.status();
        for (std::uint32_t l = 0u; l < B; ++l) {
            slot_pool_.slot(lanes[l].slot_id).budget_state.observe_round(0u, 0u);
            mtp_stats_.record_round(0u, 0u, 0u, 1u, false);
        }
        return ar_res;
    }

    if (mcu_v2_ != nullptr && mcu_v2_->available() && max_lane_k > 0u) {
        bool uniform_k_ok = true;
        for (std::uint32_t l = 0u; l < B; ++l) {
            if (lane_k[l] != max_lane_k || catch_up[l]) {
                uniform_k_ok = false;
                break;
            }
        }
        if (uniform_k_ok) {
            std::vector<BatchDecodeLaneOutput> mcu_out;
            auto mr = try_mcu_v2_batched_mtp(lanes, max_lane_k, allow_burst, mcu_out);
            if (!mr.ok()) return mr.status();
            if (mr.value()) return mcu_out;
        }
    }

    std::array<std::vector<std::int32_t>, kMistral5MaxConcurrentRequests> lane_drafts{};
    auto sample_mtp_lanes = [&](
        const std::vector<std::uint32_t>& active_lanes,
        std::uint32_t depth,
        bool use_top2,
        std::vector<std::int32_t>& out_toks,
        std::vector<float>& out_margins) -> Status {
        const std::uint32_t M = static_cast<std::uint32_t>(active_lanes.size());
        out_toks.assign(M, 0);
        out_margins.assign(M, 0.0f);
        std::array<float, kMistral5MaxConcurrentRequests> top2_lmax{};
        std::array<std::int32_t, kMistral5MaxConcurrentRequests> top2_first_id{};
        if (use_top2) {
            std::array<std::array<float, kMistral5MaxConcurrentRequests * 2u>, kMaxTpRanks> rv{};
            std::array<std::array<std::int32_t, kMistral5MaxConcurrentRequests * 2u>, kMaxTpRanks> ri{};
            Status st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                Status s = hip_check(
                    hipMemcpyAsync(rv[rank].data(), rr.ws.mtp_top2_vals,
                                   M * 2u * sizeof(float), hipMemcpyDeviceToHost, rr.stream),
                    "mistral5: D2H batch mtp top2 vals", __FILE__, __LINE__);
                if (!s.ok()) return s;
                s = hip_check(
                    hipMemcpyAsync(ri[rank].data(), rr.ws.mtp_top2_ids,
                                   M * 2u * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream),
                    "mistral5: D2H batch mtp top2 ids", __FILE__, __LINE__);
                if (!s.ok()) return s;
                return hip_check(hipStreamSynchronize(rr.stream), "mistral5: batch mtp top2 sync", __FILE__, __LINE__);
            });
            if (!st.ok()) return st;
            for (std::uint32_t idx = 0u; idx < M; ++idx) {
                std::array<float, kMaxTpRanks> v0{}, v1{};
                std::array<std::int32_t, kMaxTpRanks> i0{}, i1{};
                for (std::uint32_t rk = 0u; rk < residency_->tp_size; ++rk) {
                    v0[rk] = rv[rk][idx * 2u + 0u];
                    v1[rk] = rv[rk][idx * 2u + 1u];
                    i0[rk] = ri[rk][idx * 2u + 0u];
                    i1[rk] = ri[rk][idx * 2u + 1u];
                    if (!std::isfinite(v0[rk])) {
                        return Status::invalid_argument("mistral5: invalid draft logits", __FILE__, __LINE__);
                    }
                }
                float gv0 = 0.0f, gv1 = 0.0f;
                std::int32_t gi0 = 0, gi1 = 0;
                merge_tp_top2(
                    std::span<const float>(v0.data(), residency_->tp_size),
                    std::span<const std::int32_t>(i0.data(), residency_->tp_size),
                    std::span<const float>(v1.data(), residency_->tp_size),
                    std::span<const std::int32_t>(i1.data(), residency_->tp_size),
                    gv0, gi0, gv1, gi1);
                out_toks[idx] = gi0;
                out_margins[idx] = (gi1 >= 0 && std::isfinite(gv0) && std::isfinite(gv1)) ? (gv0 - gv1) : 0.0f;
                top2_lmax[idx] = gv0;
                top2_first_id[idx] = gi0;
                if (gi0 < 0 || !std::isfinite(gv0)) {
                    return Status::invalid_argument("mistral5: no finite draft logits", __FILE__, __LINE__);
                }
            }
            if (all_greedy) return Status::make_ok();
        } else if (all_greedy) {
            for (std::uint32_t idx = 0u; idx < M; ++idx) {
                std::int32_t best_id;
                const auto st = merge_batch_argmax(*residency_, idx, best_id);
                if (!st.ok()) return st;
                out_toks[idx] = best_id;
            }
            return Status::make_ok();
        }

        bool all_gpu_eligible = (M <= kMistral5GpuGumbelMaxRows);
        for (std::uint32_t idx = 0u; all_gpu_eligible && idx < M; ++idx) {
            if (!gpu_gumbel_row_eligible(lanes[active_lanes[idx]].sampling)) {
                all_gpu_eligible = false;
            }
        }
        if (all_gpu_eligible) {
            std::array<scheduling::SamplingConfig, kMistral5GpuGumbelMaxRows> sc{};
            std::array<std::uint64_t, kMistral5GpuGumbelMaxRows> si{};
            for (std::uint32_t idx = 0u; idx < M; ++idx) {
                const std::uint32_t l = active_lanes[idx];
                sc[idx] = lanes[l].sampling;
                si[idx] = runtime::spec_step_sample_index(lanes[l].sample_index, depth);
            }
            return sample_rows_gpu_gumbel_coupled(
                M, sc, si, out_toks,
                use_top2 ? std::span<const float>(top2_lmax.data(), M) : std::span<const float>{},
                use_top2 ? std::span<const std::int32_t>(top2_first_id.data(), M) : std::span<const std::int32_t>{});
        }

        std::vector<float> mtp_logits(static_cast<std::size_t>(M) * vocab, 0.0f);
        Status st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            std::vector<float> tmp(static_cast<std::size_t>(M) * local_v, 0.0f);
            Status s = hip_check(
                hipMemcpyAsync(tmp.data(), rr.ws.logits_f32, tmp.size() * sizeof(float),
                               hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H batch mtp logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: batch mtp logits sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            for (std::uint32_t idx = 0u; idx < M; ++idx) {
                std::copy_n(
                    tmp.data() + static_cast<std::size_t>(idx) * local_v, local_v,
                    mtp_logits.data() + static_cast<std::size_t>(idx) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;
        for (std::uint32_t idx = 0u; idx < M; ++idx) {
            const std::uint32_t l = active_lanes[idx];
            float* row_ptr = mtp_logits.data() + static_cast<std::size_t>(idx) * vocab;
            Status sst = lanes[l].context.apply({row_ptr, vocab}, lanes[l].sampling.presence_penalty,
                                                lane_drafts[l], logit_scratch_words_);
            if (!sst.ok()) return sst;
            sst = runtime::sample_gumbel_coupled_host(
                row_ptr, vocab, lanes[l].sampling,
                runtime::spec_step_sample_index(lanes[l].sample_index, depth), out_toks[idx]);
            if (!sst.ok()) return sst;
        }
        return Status::make_ok();
    };

    std::array<std::uint32_t, kMistral5MaxConcurrentRequests> committed_mtp_len{};
    std::array<bool, kMistral5MaxConcurrentRequests> lane_early_stopped{};
    std::vector<std::uint32_t> prev_active_lanes;
    prev_active_lanes.reserve(B);

    Mistral5BatchDescriptor d1_desc{};
    std::uint32_t d1_row = 0u;
    std::uint32_t d1_max_pos = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        committed_mtp_len[l] = slot.mtp_seq_len;
        if (lane_k[l] == 0u && !catch_up[l]) continue;
        if (slot.pending_mtp_tokens.empty()) {
            slot.pending_mtp_tokens.push_back(lanes[l].pending_token);
        } else {
            slot.pending_mtp_tokens.back() = lanes[l].pending_token;
        }
        if (slot.mtp_seq_len > slot.seq_len ||
            slot.pending_mtp_tokens.size() != slot.seq_len - slot.mtp_seq_len) {
            return Status::invalid_state("mistral5: slot MTP history is out of sync", __FILE__, __LINE__);
        }
        const std::uint32_t cnt = static_cast<std::uint32_t>(slot.pending_mtp_tokens.size());
        if (cnt > kGdpSnapshotSlots || d1_row + cnt > kMistral5MaxBatchRows ||
            d1_row + cnt > residency_->ranks[0].ws.max_batch_rows) {
            return Status::invalid_state("mistral5: MTP batch exceeds max rows", __FILE__, __LINE__);
        }
        const std::uint32_t ml = static_cast<std::uint32_t>(prev_active_lanes.size());
        d1_desc.lane_slot[ml] = lanes[l].slot_id;
        d1_desc.lane_row_start[ml] = d1_row;
        d1_desc.lane_row_count[ml] = cnt;
        d1_desc.lane_last_row[ml] = d1_row + cnt - 1u;
        for (std::uint32_t t = 0u; t < cnt; ++t) {
            const std::uint32_t pos = slot.mtp_seq_len + t;
            d1_desc.token_ids[d1_row + t] = slot.pending_mtp_tokens[t];
            d1_desc.row_slot[d1_row + t] = lanes[l].slot_id;
            d1_desc.row_pos[d1_row + t] = pos;
            if (pos > d1_max_pos) d1_max_pos = pos;
        }
        d1_row += cnt;
        committed_mtp_len[l] = slot.mtp_seq_len + cnt;
        prev_active_lanes.push_back(l);
    }
    const std::uint32_t d1_lanes = static_cast<std::uint32_t>(prev_active_lanes.size());
    std::uint32_t padded_d1_rows = d1_row;
    if (d1_lanes > 4u) {
        padded_d1_rows = std::min<std::uint32_t>(
            std::min(kMistral5MaxBatchRows, residency_->ranks[0].ws.max_batch_rows),
            ((d1_row + 3u) / 4u) * 4u);
        for (std::uint32_t r = d1_row; r < padded_d1_rows; ++r) {
            d1_desc.token_ids[r] = 0;
            d1_desc.row_slot[r] = 0xffffffffu;
            d1_desc.row_pos[r] = 0u;
        }
    }
    d1_desc.num_rows = padded_d1_rows;
    d1_desc.num_lanes = d1_lanes;
    d1_desc.max_row_pos = d1_max_pos;

    const bool use_top2_margin = (B == 1u && dyn_k_policy_.enabled);
    Status st = Status::make_ok();
    if (d1_lanes > 0u) st = forward_mtp_batch(d1_desc, true, use_top2_margin, true, true, all_greedy);
    if (!st.ok()) return st;

    std::vector<std::int32_t> step_toks;
    std::vector<float> step_margins;
    if (d1_lanes > 0u) st = sample_mtp_lanes(prev_active_lanes, 0u, use_top2_margin, step_toks, step_margins);
    if (!st.ok()) return st;
    for (std::size_t idx = 0u; idx < prev_active_lanes.size(); ++idx) {
        const auto l = prev_active_lanes[idx];
        if (lane_k[l]) lane_drafts[l].push_back(step_toks[idx]);
    }

    Mistral5BatchDescriptor prev_mtp_desc = d1_desc;
    for (std::uint32_t depth = 1u; depth < max_lane_k; ++depth) {
        if (use_top2_margin && prev_active_lanes.size() == 1u &&
            should_early_stop_draft_margin(depth, lane_k[prev_active_lanes[0]], step_margins[0], dyn_k_policy_)) {
            lane_early_stopped[prev_active_lanes[0]] = true;
            break;
        }
        std::vector<std::uint32_t> next_active_lanes;
        next_active_lanes.reserve(prev_active_lanes.size());
        std::uint32_t gather_count = 0u;
        for (std::size_t idx = 0u; idx < prev_active_lanes.size(); ++idx) {
            const std::uint32_t l = prev_active_lanes[idx];
            if (depth < lane_k[l]) {
                host_gather_rows_[gather_count++] = prev_mtp_desc.lane_last_row[idx];
                next_active_lanes.push_back(l);
            }
        }
        if (next_active_lanes.empty()) break;

        const bool same_lane_set = (next_active_lanes.size() == prev_active_lanes.size());
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::uint32_t* row_idx_dev = rr.ws.batch_desc->lane_last_row;
            if (!same_lane_set) {
                Status s = hip_check(
                    hipMemcpyAsync(rr.state.rollback_snap_idx_dev, host_gather_rows_.data(),
                                   gather_count * sizeof(std::uint32_t), hipMemcpyHostToDevice, rr.stream),
                    "mistral5: H2D mtp gather rows", __FILE__, __LINE__);
                if (!s.ok()) return s;
                row_idx_dev = rr.state.rollback_snap_idx_dev;
            }
            return hip_check(
                launch_mtp_gather_rows_bf16(
                    rr.ws.mtp_hidden_out, row_idx_dev, rr.ws.mtp_prev_hidden,
                    gather_count, D, rr.stream),
                "mistral5: mtp gather prev_hidden", __FILE__, __LINE__);
        });
        if (!st.ok()) return st;

        Mistral5BatchDescriptor dk_desc{};
        dk_desc.num_rows = gather_count;
        dk_desc.num_lanes = gather_count;
        std::uint32_t dk_max_pos = 0u;
        for (std::uint32_t idx = 0u; idx < gather_count; ++idx) {
            const std::uint32_t l = next_active_lanes[idx];
            const std::uint32_t pos = committed_mtp_len[l] + (depth - 1u);
            dk_desc.token_ids[idx] = lane_drafts[l].back();
            dk_desc.row_slot[idx] = lanes[l].slot_id;
            dk_desc.row_pos[idx] = pos;
            dk_desc.lane_slot[idx] = lanes[l].slot_id;
            dk_desc.lane_row_start[idx] = idx;
            dk_desc.lane_row_count[idx] = 1u;
            dk_desc.lane_last_row[idx] = idx;
            if (pos > dk_max_pos) dk_max_pos = pos;
        }
        dk_desc.max_row_pos = dk_max_pos;

        st = forward_mtp_batch(dk_desc, true, use_top2_margin, true, false, all_greedy);
        if (!st.ok()) return st;

        st = sample_mtp_lanes(next_active_lanes, depth, use_top2_margin, step_toks, step_margins);
        if (!st.ok()) return st;
        for (std::size_t idx = 0u; idx < next_active_lanes.size(); ++idx) {
            lane_drafts[next_active_lanes[idx]].push_back(step_toks[idx]);
        }
        prev_active_lanes = std::move(next_active_lanes);
        prev_mtp_desc = dk_desc;
    }

    Mistral5BatchDescriptor verify_desc{};
    std::uint32_t v_row = 0u;
    std::uint32_t v_max_pos = 0u;
    for (std::uint32_t l = 0u; l < B; ++l) {
        const SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        const std::uint32_t n_d = static_cast<std::uint32_t>(lane_drafts[l].size());
        const std::uint32_t cnt = n_d + 1u;
        if (cnt > max_verify_rows - v_row) {
            return Status::invalid_state("mistral5: verify descriptor exceeds row capacity", __FILE__, __LINE__);
        }
        verify_desc.lane_slot[l] = lanes[l].slot_id;
        verify_desc.lane_row_start[l] = v_row;
        verify_desc.lane_row_count[l] = cnt;
        verify_desc.lane_last_row[l] = v_row + n_d;
        verify_desc.lane_gdp_ring_idx[l] = slot.gdp_ring_idx;
        verify_desc.token_ids[v_row] = lanes[l].pending_token;
        verify_desc.row_slot[v_row] = lanes[l].slot_id;
        verify_desc.row_pos[v_row] = slot.seq_len;
        if (slot.seq_len > v_max_pos) v_max_pos = slot.seq_len;
        for (std::uint32_t d = 0u; d < n_d; ++d) {
            const std::uint32_t pos = slot.seq_len + 1u + d;
            verify_desc.token_ids[v_row + 1u + d] = lane_drafts[l][d];
            verify_desc.row_slot[v_row + 1u + d] = lanes[l].slot_id;
            verify_desc.row_pos[v_row + 1u + d] = pos;
            if (pos > v_max_pos) v_max_pos = pos;
        }
        v_row += cnt;
    }
    verify_desc.num_rows = v_row;
    verify_desc.num_lanes = B;
    verify_desc.max_row_pos = v_max_pos;

    st = forward_batch(verify_desc, true, all_greedy, true);
    if (!st.ok()) return st;

    std::vector<BatchDecodeLaneOutput> outputs(B);
    const auto emit_verified = [&](std::span<const std::int32_t> target_toks) {
        for (std::uint32_t l = 0u; l < B; ++l) {
            const std::uint32_t r0 = verify_desc.lane_row_start[l];
            const std::uint32_t n_d = static_cast<std::uint32_t>(lane_drafts[l].size());
            std::uint32_t acc = 0u;
            while (acc < n_d && lane_drafts[l][acc] == target_toks[r0 + acc]) {
                ++acc;
            }
            auto& out = outputs[l];
            out.slot_id = lanes[l].slot_id;
            out.planned_k = lane_k[l];
            out.drafted = n_d;
            out.accepted = acc;
            out.early_stopped = lane_early_stopped[l];
            out.emitted_tokens.reserve(acc + 1u);
            for (std::uint32_t i = 0u; i < acc; ++i) out.emitted_tokens.push_back(lane_drafts[l][i]);
            out.emitted_tokens.push_back(target_toks[r0 + acc]);
        }
    };
    if (all_greedy) {
        std::array<std::int32_t, kMistral5MaxBatchRows> target_toks{};
        for (std::uint32_t r = 0u; r < v_row; ++r) {
            std::int32_t best_id;
            st = merge_batch_argmax(*residency_, r, best_id);
            if (!st.ok()) return st;
            target_toks[r] = best_id;
        }

        emit_verified(target_toks);
    } else if (v_row <= kMistral5GpuGumbelMaxRows && [&]() {
        for (std::uint32_t l = 0u; l < B; ++l) {
            if (!lanes[l].context.mask.empty() || !gpu_gumbel_row_eligible(lanes[l].sampling)) return false;
        }
        return true;
    }()) {
        std::array<scheduling::SamplingConfig, kMistral5GpuGumbelMaxRows> sc{};
        std::array<std::uint64_t, kMistral5GpuGumbelMaxRows> si{};
        std::array<std::int32_t, kMistral5GpuGumbelMaxRows> target_toks{};
        for (std::uint32_t l = 0u; l < B; ++l) {
            const std::uint32_t r0 = verify_desc.lane_row_start[l];
            const std::uint32_t n_d = static_cast<std::uint32_t>(lane_drafts[l].size());
            for (std::uint32_t i = 0u; i <= n_d; ++i) {
                sc[r0 + i] = lanes[l].sampling;
                si[r0 + i] = runtime::spec_step_sample_index(lanes[l].sample_index, i);
            }
        }
        st = sample_rows_gpu_gumbel_coupled(v_row, sc, si, target_toks);
        if (!st.ok()) return st;

        emit_verified(target_toks);
    } else {
        std::vector<float> all_target_logits(static_cast<std::size_t>(v_row) * vocab, 0.0f);
        st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            std::vector<float> tmp(static_cast<std::size_t>(v_row) * local_v, 0.0f);
            Status s = hip_check(
                hipMemcpyAsync(tmp.data(), rr.ws.logits_f32, tmp.size() * sizeof(float),
                               hipMemcpyDeviceToHost, rr.stream),
                "mistral5: D2H batch verify logits", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: batch verify logits sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            for (std::uint32_t r = 0u; r < v_row; ++r) {
                std::copy_n(
                    tmp.data() + static_cast<std::size_t>(r) * local_v, local_v,
                    all_target_logits.data() + static_cast<std::size_t>(r) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        for (std::uint32_t l = 0u; l < B; ++l) {
            const std::uint32_t r0 = verify_desc.lane_row_start[l];
            const std::uint32_t n_d = static_cast<std::uint32_t>(lane_drafts[l].size());
            auto& out = outputs[l];
            out.slot_id = lanes[l].slot_id;
            out.planned_k = lane_k[l];
            out.drafted = n_d;
            out.early_stopped = lane_early_stopped[l];
            float* rows = all_target_logits.data() + static_cast<std::size_t>(r0) * vocab;
            for (std::uint32_t i = 0; i <= n_d; ++i) {
                st = lanes[l].context.apply({rows + std::size_t(i) * vocab, vocab},
                    lanes[l].sampling.presence_penalty, std::span(lane_drafts[l]).first(i),
                    logit_scratch_words_);
                if (!st.ok()) return st;
            }
            runtime::SpecVerifyResult vres{};
            st = runtime::verify_gumbel_coupled_chain_host(
                lane_drafts[l].data(), n_d, rows, vocab, vocab, lanes[l].sampling,
                lanes[l].sample_index, true, vres);
            if (!st.ok()) return st;
            out.accepted = vres.num_accepted_drafts;
            out.emitted_tokens = std::move(vres.emitted_tokens);
        }
    }

    for (std::uint32_t l = 0u; l < B; ++l) {
        host_keep_counts_[l] = outputs[l].accepted + 1u;
    }

    st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status s = hip_check(
            hipMemcpyAsync(rr.state.keep_counts_dev, host_keep_counts_.data(),
                           B * sizeof(std::uint32_t), hipMemcpyHostToDevice, rr.stream),
            "mistral5: H2D mtp keep counts", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check(
            launch_mtp_scatter_slot_prev_hidden_bf16(
                rr.ws.final_hidden,
                rr.ws.batch_desc->lane_slot,
                rr.ws.batch_desc->lane_row_start,
                rr.state.keep_counts_dev,
                rr.state.slot_mtp_prev_hidden,
                B, D, rr.stream),
            "mistral5: batch scatter mtp_prev_hidden", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    const bool gdp_ring_active =
        cfg.gdp.enabled && !residency_->ranks[0].state.gdp_ssm_snapshots.empty();
    for (std::uint32_t l = 0u; l < B; ++l) {
        SlotState& slot = slot_pool_.slot(lanes[l].slot_id);
        const std::uint32_t emitted_n = static_cast<std::uint32_t>(outputs[l].emitted_tokens.size());
        slot.seq_len += emitted_n;
        if (gdp_ring_active) {
            slot.gdp_ring_idx = static_cast<std::uint8_t>(
                (static_cast<std::uint32_t>(slot.gdp_ring_idx) + 1u + outputs[l].accepted) %
                (kGdpSnapshotSlots + 1u));
        }
        slot.mtp_seq_len = committed_mtp_len[l];
        slot.pending_mtp_tokens = outputs[l].emitted_tokens;
        slot.mtp_synced = lane_k[l] > 0u || catch_up[l];
        slot.budget_state.observe_round(outputs[l].accepted, outputs[l].drafted);
        mtp_stats_.record_round(
            outputs[l].planned_k, outputs[l].drafted, outputs[l].accepted,
            emitted_n, outputs[l].early_stopped);
        if (lanes[l].slot_id == 0u) {
            for (auto& rr : residency_->ranks) {
                rr.state.seq_len = slot.seq_len;
                rr.state.mtp_seq_len = slot.mtp_seq_len;
            }
        }
    }
    return outputs;
}

}
