#include <shelf/models/qwen4/runner.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/alignment.h>
#include <shelf/kernels/arch/gdn/conv1d.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/arch/hyper_connection/mean_streams.h>
#include <shelf/kernels/arch/hyper_connection/repeat_streams.h>
#include <shelf/kernels/arch/ple/ple.h>
#include <shelf/kernels/arch/ple/ple_conv.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/fused/silu_scale.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/l2_normalize.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/model_classification.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_bf16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::qwen4 {

namespace {

Status hip_check(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) {
        return Status::make_ok();
    }
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

__global__ void qwen4_bf16_expert_gemv(const __hip_bfloat16* weight, const __hip_bfloat16* input,
                                       __hip_bfloat16* output, const int32_t* expert,
                                       const int32_t* slot_row, uint32_t n, uint32_t k,
                                       uint32_t sx, uint32_t sy, uint32_t top_k, bool token_rows) {
    const uint32_t slot = blockIdx.y;
    const int32_t row = slot_row[slot];
    const uint32_t col = blockIdx.x * 8u + threadIdx.x / 32u;
    if (row < 0 || col >= n) {
        return;
    }
    const auto* w = weight + (static_cast<std::size_t>(expert[slot]) * n + col) * k;
    const auto* x = input + static_cast<std::size_t>(token_rows ? slot / top_k : row) * sx;
    const uint32_t lane = threadIdx.x % 32u;
    float sum = 0.0f;
    for (uint32_t i = lane; i < k; i += 32u) {
        sum = fmaf(static_cast<float>(w[i]), static_cast<float>(x[i]), sum);
    }
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_down(sum, delta, 32);
    }
    if (lane == 0u) {
        output[static_cast<std::size_t>(row) * sy + col] = __hip_bfloat16(sum);
    }
}

__global__ void qwen4_copy_strided_bf16(const bf16_t* src, uint32_t src_stride,
                                        uint32_t src_col_off, bf16_t* dst, uint32_t dst_stride,
                                        uint32_t dst_col_off, uint32_t rows, uint32_t cols) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= rows || col >= cols) {
        return;
    }
    dst[static_cast<std::size_t>(row) * dst_stride + dst_col_off + col] =
        src[static_cast<std::size_t>(row) * src_stride + src_col_off + col];
}

uint32_t compute_rotary_dim(const Qwen4TextConfig& cfg) noexcept {
    const double raw = static_cast<double>(cfg.attention_head_dim) *
                       static_cast<double>(cfg.partial_rotary_factor);
    uint32_t rd = static_cast<uint32_t>(std::floor(raw));
    rd &= ~1u;
    if (rd == 0u || rd > cfg.attention_head_dim) {
        rd = static_cast<uint32_t>(cfg.attention_head_dim);
    }
    return rd;
}

uint64_t align256(uint64_t n) noexcept {
    return (n + 255ull) & ~255ull;
}

std::size_t compute_moe_plan_bytes(uint32_t max_rows, uint32_t experts, uint32_t top_k,
                                   uint32_t& out_group_cap, uint32_t& out_row_cap,
                                   uint32_t& out_tile_counts_elems) noexcept {
    const uint32_t tiles = kernel::moe_slot_tile_count(max_rows);
    const uint32_t gcap = kernel::moe_group_count_upper_bound(max_rows, experts, top_k);
    const uint32_t rcap = kernel::moe_group_row_capacity(max_rows, experts, top_k);
    const uint32_t slots = max_rows * top_k;
    out_group_cap = gcap;
    out_row_cap = rcap;
    out_tile_counts_elems = experts * tiles;

    uint64_t off = 0u;
    auto push = [&](uint64_t elems) {
        off = align256(off);
        off += elems * sizeof(uint32_t);
    };
    push(slots);
    push(slots);
    push(out_tile_counts_elems);
    push(experts + 1u);
    push(out_tile_counts_elems);
    push(experts + 1u);
    push(gcap);
    push(gcap);
    push(1u);
    push(rcap);
    push(slots);
    push(gcap);
    push(gcap);
    push(gcap);
    push(1u);
    push(gcap);
    push(gcap);
    push(gcap);
    push(1u);
    push(experts + 1u);
    push(experts + 1u);
    return static_cast<std::size_t>(align256(off));
}

void bind_moe_plan_arrays(uint8_t* base, uint32_t max_rows, uint32_t experts, uint32_t top_k,
                          kernel::MoePlanArrays& a) noexcept {
    const uint32_t tiles = kernel::moe_slot_tile_count(max_rows);
    const uint32_t gcap = kernel::moe_group_count_upper_bound(max_rows, experts, top_k);
    const uint32_t rcap = kernel::moe_group_row_capacity(max_rows, experts, top_k);
    const uint32_t slots = max_rows * top_k;
    const uint32_t tc = experts * tiles;

    uint64_t off = 0u;
    auto take = [&](uint64_t elems) -> void* {
        off = align256(off);
        void* p = base + off;
        off += elems * sizeof(uint32_t);
        return p;
    };
    a.sel_expert = static_cast<int32_t*>(take(slots));
    a.sel_weight = static_cast<float*>(take(slots));
    a.tile_counts = static_cast<uint32_t*>(take(tc));
    a.expert_row_begin = static_cast<uint32_t*>(take(experts + 1u));
    a.tile_base = static_cast<uint32_t*>(take(tc));
    a.expert_group_begin = static_cast<uint32_t*>(take(experts + 1u));
    a.group_expert = static_cast<uint32_t*>(take(gcap));
    a.group_rows = static_cast<uint32_t*>(take(gcap));
    a.group_count = static_cast<uint32_t*>(take(1u));
    a.row_token = static_cast<int32_t*>(take(rcap));
    a.slot_row_of = static_cast<int32_t*>(take(slots));
    a.hit_slot = static_cast<uint32_t*>(take(gcap));
    a.hit_rows = static_cast<uint32_t*>(take(gcap));
    a.hit_base = static_cast<uint32_t*>(take(gcap));
    a.hit_count = static_cast<uint32_t*>(take(1u));
    a.miss_slot = static_cast<uint32_t*>(take(gcap));
    a.miss_rows = static_cast<uint32_t*>(take(gcap));
    a.miss_base = static_cast<uint32_t*>(take(gcap));
    a.miss_count = static_cast<uint32_t*>(take(1u));
    a.hit_expert_group_begin = static_cast<uint32_t*>(take(experts + 1u));
    a.miss_expert_group_begin = static_cast<uint32_t*>(take(experts + 1u));
}

std::size_t estimate_arena_bytes(const Qwen4TextConfig& cfg, uint32_t num_gdn, uint32_t num_attn,
                                 uint32_t num_ple, uint32_t max_seqs, uint32_t max_seq_len,
                                 uint32_t max_batch_tokens, uint32_t page_tokens,
                                 kernel::KVCacheDType kv_dtype, bool load_mtp,
                                 std::size_t override_bytes) {
    if (override_bytes != 0u) {
        return override_bytes;
    }
    const uint64_t h = cfg.hidden_size;
    const uint64_t hc = std::max<uint64_t>(cfg.hc_count, 1u);
    const uint64_t width = hc * h;
    const uint64_t q = cfg.num_attention_heads * cfg.attention_head_dim;
    const uint64_t kv = cfg.num_key_value_heads * cfg.attention_head_dim;
    const uint64_t experts = std::max<uint64_t>(cfg.ffn.num_experts, 1u);
    const uint64_t moe_inter = std::max<uint64_t>(cfg.ffn.moe_intermediate_size, 1u);
    const uint64_t shared_inter = cfg.ffn.shared_expert_intermediate_size;
    const uint64_t v = cfg.vocab_size;
    const uint64_t qk = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    const uint64_t val = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const uint64_t conv_dim = 2u * qk + val;
    const uint64_t per_layer_attn =
        std::max(h * q * 2u + h * kv * 2u + q * h, h * (conv_dim + val * 2u)) * 2u;
    const uint64_t per_layer_moe = (experts * moe_inter * h * 3u + shared_inter * h * 3u) * 2u;
    const uint64_t per_layer_hc = width * cfg.hc_lowrank * 8u;
    const uint64_t weights_bytes =
        (per_layer_attn + per_layer_moe + per_layer_hc) *
            (cfg.num_hidden_layers + (load_mtp ? 1u : 0u)) +
        v * h * 4u + 128ull * 1024ull * 1024ull;

    const uint32_t kv_layers = std::max(num_attn + (load_mtp ? 1u : 0u), 1u);
    const uint32_t pages_per_seq = (max_seq_len + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(max_seqs * pages_per_seq + 8u, 16u);
    const uint64_t kv_bytes =
        state::PagedKVPool::page_bytes(page_tokens, kv_layers,
                                       static_cast<uint32_t>(cfg.num_key_value_heads),
                                       static_cast<uint32_t>(cfg.attention_head_dim), kv_dtype) *
        num_pages;

    const uint32_t conv_hist =
        cfg.linear_conv_kernel_dim > 0u ? static_cast<uint32_t>(cfg.linear_conv_kernel_dim - 1u)
                                        : 3u;
    const uint64_t gdn_bytes =
        static_cast<uint64_t>(max_seqs) * num_gdn *
        (((conv_dim + 7u) & ~7ull) * conv_hist * 2u +
         cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4u +
         512u);
    const uint32_t comp = std::max<uint32_t>(static_cast<uint32_t>(cfg.indexer.compress_ratio), 1u);
    const uint32_t idx_blocks = 1u + (max_seq_len - 1u) / comp;
    const uint32_t idx_hd = std::max<uint32_t>(static_cast<uint32_t>(cfg.indexer.head_dim), 1u);
    const uint64_t qsa_bytes =
        static_cast<uint64_t>(max_seqs) * num_attn *
        ((static_cast<uint64_t>(idx_blocks) + comp) * idx_hd * 2u + 1024u);
    const uint64_t ple_bytes =
        static_cast<uint64_t>(max_seqs) * num_ple *
        (((width + 7u) & ~7ull) * kernel::kPleConvHistory * 2u + 512u);

    const uint32_t top_k = std::max<uint32_t>(static_cast<uint32_t>(cfg.ffn.num_experts_per_tok), 1u);
    const uint32_t row_cap = kernel::moe_group_row_capacity(
        max_batch_tokens, static_cast<uint32_t>(experts), top_k);
    const uint64_t ws_bytes =
        static_cast<uint64_t>(max_batch_tokens) *
            (width * 24u + h * 16u + q * 24u + kv * 16u + conv_dim * 12u + val * 16u +
             shared_inter * 8u) +
        static_cast<uint64_t>(row_cap) * (moe_inter * 8u + h * 4u) +
        static_cast<uint64_t>(max_seqs) * v * 8u + 128ull * 1024ull * 1024ull;
    return static_cast<std::size_t>(weights_bytes + kv_bytes + gdn_bytes + qsa_bytes + ple_bytes +
                                    ws_bytes);
}

}

Qwen4Runner::~Qwen4Runner() {
    (void)shutdown();
}

const moe::Qwen4MoeRankWeights& Qwen4Runner::weights() const noexcept {
    if (is_exp_model_) {
        return exp_model_->weights();
    }
    return moe_model_->weights();
}

const std::shared_ptr<const PleTable>& Qwen4Runner::ple_table() const noexcept {
    if (is_exp_model_) {
        return exp_model_->ple_table();
    }
    return moe_model_->ple_table();
}

engine::RunnerCapabilities Qwen4Runner::capabilities() const noexcept {
    engine::RunnerCapabilities caps{};
    caps.supports_speculative_decode = has_mtp_;
    caps.supports_tree_verify = false;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot =
        num_gdn_layers_ > 0u || num_attn_layers_ > 0u || num_ple_layers_ > 0u;
    caps.supports_multimodal = false;
    caps.max_tp_size = 1u;
    return caps;
}

std::vector<state::StateSlotSpec> Qwen4Runner::state_specs() const {
    std::vector<state::StateSlotSpec> specs;
    if (num_gdn_layers_ > 0u) {
        specs.push_back(state::StateSlotSpec{
            .channel_id = kQwen4GdnConvChannelId,
            .bytes_per_slot = gdn_layout_.conv_bytes(),
            .alignment = kQwen4StateSubplaneAlign,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = true,
        });
        specs.push_back(state::StateSlotSpec{
            .channel_id = kQwen4GdnRecurrentChannelId,
            .bytes_per_slot = gdn_layout_.recurrent_bytes(),
            .alignment = kQwen4StateSubplaneAlign,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = true,
        });
    }
    if (num_attn_layers_ > 0u && qsa_layout_.total_bytes > 0u) {
        specs.push_back(state::StateSlotSpec{
            .channel_id = kQwen4QsaKeysChannelId,
            .bytes_per_slot = qsa_layout_.total_bytes,
            .alignment = kQwen4StateSubplaneAlign,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = true,
        });
    }
    if (num_ple_layers_ > 0u && ple_layout_.total_bytes > 0u) {
        specs.push_back(state::StateSlotSpec{
            .channel_id = kQwen4PleConvChannelId,
            .bytes_per_slot = ple_layout_.total_bytes,
            .alignment = kQwen4StateSubplaneAlign,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = true,
        });
    }
    return specs;
}

Status Qwen4Runner::bind_resources(state::OpaqueStatePool* state_pool,
                                   engine::tp::P2pRingGroup*,
                                   std::span<const int>) {
    if (state_pool != nullptr &&
        (num_gdn_layers_ > 0u || num_attn_layers_ > 0u || num_ple_layers_ > 0u)) {
        state_pool_ = state_pool;
    }
    return Status::make_ok();
}

void Qwen4Runner::set_target_hidden_taps(std::span<const uint32_t> layers,
                                         std::span<bf16_t* const> dst_buffers) {
    tap_layers_.assign(layers.begin(), layers.end());
    tap_dsts_.assign(dst_buffers.begin(), dst_buffers.end());
}

Status Qwen4Runner::shutdown() noexcept {
    Status first_err = Status::make_ok();
    if (!initialized_) {
        return first_err;
    }
    initialized_ = false;
    if (kv_pool_) {
        slots_.release_all(*kv_pool_);
    }
    slots_.reset();
    linear_ws_.reset();
    rope_inv_freq_ = {};
    ws_emb_ = {};
    ws_hyper_a_ = {};
    ws_hyper_b_ = {};
    ws_hc_norm_ = {};
    ws_hc_down_ = {};
    ws_hc_down_act_ = {};
    ws_hc_up_ = {};
    ws_hc_inject_raw_ = {};
    ws_hc_inject_ = {};
    ws_mixed_ = {};
    ws_sublayer_out_ = {};
    ws_ple_emb_ = {};
    ws_ple_key_ = {};
    ws_ple_key_norm_ = {};
    ws_ple_query_norm_ = {};
    ws_ple_dot_ = {};
    ws_ple_scaled_ = {};
    ws_ple_gate_ = {};
    ws_ple_val_ = {};
    ws_ple_gated_ = {};
    ws_ple_gated_norm_ = {};
    ws_ple_conv_ = {};
    ws_ple_sum_ = {};
    ws_qkv_gdn_ = {};
    ws_z_gdn_ = {};
    ws_a_gdn_ = {};
    ws_b_gdn_ = {};
    ws_conv_f32_ = {};
    ws_act_bf16_ = {};
    ws_nq_f32_ = {};
    ws_nk_f32_ = {};
    ws_sq_f32_ = {};
    ws_rec_f32_ = {};
    ws_gdn_rms_f32_ = {};
    ws_gdn_z_f32_ = {};
    ws_gdn_gated_ = {};
    ws_idx_qk_ = {};
    ws_idx_q_norm_ = {};
    ws_idx_mask_ = {};
    ws_qproj_ = {};
    ws_q_ = {};
    ws_gate_ = {};
    ws_k_ = {};
    ws_v_ = {};
    ws_qn_f32_ = {};
    ws_kn_f32_ = {};
    ws_qr_ = {};
    ws_kr_ = {};
    ws_ctx_f32_ = {};
    ws_gs_f32_ = {};
    ws_att_ = {};
    ws_router_logits_ = {};
    ws_moe_plan_buf_ = {};
    moe_plan_ = {};
    ws_moe_gate_ = {};
    ws_moe_up_ = {};
    ws_moe_act_ = {};
    ws_moe_down_ = {};
    ws_moe_quant_codes_ = {};
    ws_moe_quant_scales_ = {};
    ws_shared_logit_ = {};
    ws_shared_weight_ = {};
    ws_shared_gate_ = {};
    ws_shared_up_ = {};
    ws_shared_act_ = {};
    ws_shared_out_ = {};
    ws_selected_ = {};
    ws_logits_ = {};
    ws_mtp_emb_ = {};
    ws_mtp_emb_norm_ = {};
    ws_mtp_emb_proj_ = {};
    ws_mtp_hid_norm_ = {};
    ws_mtp_hid_proj_ = {};
    ws_mtp_stream_sum_ = {};
    ws_mtp_hyper_ = {};
    ws_mtp_last_hyper_ = {};
    ple_slot_tails_.clear();
    ple_host_scratch_.clear();
    state_pool_ = nullptr;
    if (owned_state_pool_) {
        Status st = owned_state_pool_->shutdown();
        if (!st.ok() && first_err.ok()) {
            first_err = st;
        }
        owned_state_pool_.reset();
    }
    moe_model_.reset();
    exp_model_.reset();
    kv_pool_.reset();
    if (stream_ != nullptr) {
        (void)hipSetDevice(device_id_);
        const hipError_t err = hipStreamDestroy(stream_);
        stream_ = nullptr;
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, "qwen4: destroy stream", __FILE__, __LINE__);
        }
    }
    if (arena_) {
        Status st = arena_->shutdown();
        if (!st.ok() && first_err.ok()) {
            first_err = st;
        }
        arena_.reset();
    }
    return first_err;
}

Result<std::unique_ptr<Qwen4Runner>> Qwen4Runner::open(const engine::RunnerOpenConfig& cfg) {
    if (cfg.model_dir.empty()) {
        return Status::invalid_argument("qwen4: model_dir is empty", __FILE__, __LINE__);
    }
    auto cls_res = models::classify_model_dir(cfg.model_dir);
    if (!cls_res.ok()) {
        return cls_res.status();
    }
    if (cls_res.value().architecture != models::ModelArchitecture::Qwen4) {
        return Status::invalid_argument("qwen4: checkpoint is not Qwen4", __FILE__, __LINE__);
    }
    auto cfg_res = read_qwen4_text_config(cfg.model_dir);
    if (!cfg_res.ok()) {
        return cfg_res.status();
    }
    const Qwen4TextConfig config = cfg_res.release();
    const auto topo = count_layer_topology(config);
    if (config.num_hidden_layers == 0u || config.hidden_size == 0u || config.vocab_size == 0u ||
        config.hc_count == 0u || config.hc_lowrank == 0u) {
        return Status::invalid_argument("qwen4: invalid config geometry", __FILE__, __LINE__);
    }

    auto runner = std::unique_ptr<Qwen4Runner>(new Qwen4Runner());
    runner->config_ = config;
    runner->is_exp_model_ = cls_res.value().checkpoint != models::CheckpointContract::Qwen4Moe;
    runner->device_id_ = cfg.devices.empty() ? 0 : cfg.devices.front();
    runner->max_seqs_ = std::max(cfg.max_concurrent_requests, 1u);
    runner->max_seq_len_ = cfg.max_seq_len != 0u ? cfg.max_seq_len : 4096u;
    runner->max_batch_tokens_ = std::min(runner->max_seq_len_, 512u);
    runner->num_gdn_layers_ = static_cast<uint32_t>(topo.gdn_layers);
    runner->num_attn_layers_ = static_cast<uint32_t>(topo.attention_layers);
    runner->num_ple_layers_ = static_cast<uint32_t>(config.ple.layer_ids.size());
    runner->rotary_dim_ = compute_rotary_dim(config);

    const uint32_t compress =
        std::max<uint32_t>(static_cast<uint32_t>(config.indexer.compress_ratio), 1u);
    if ((compress & (compress - 1u)) != 0u) {
        return Status::invalid_argument("qwen4: indexer compress_ratio must be power of two",
                                        __FILE__, __LINE__);
    }
    runner->index_block_shift_ = static_cast<uint32_t>(std::countr_zero(compress));
    runner->index_blocks_ = 1u + (runner->max_seq_len_ - 1u) / compress;
    runner->index_mask_bytes_ = ((runner->index_blocks_ + 31u) / 32u) * 4u;
    const uint32_t raw_top_k =
        compress != 0u ? static_cast<uint32_t>(config.indexer.budget / compress) : 0u;
    runner->index_top_k_ = std::min(raw_top_k, runner->index_blocks_);

    const uint32_t page_tokens = cfg.page_tokens != 0u ? cfg.page_tokens : 16u;
    const auto kv_dtype = models::parse_kv_cache_dtype(cfg.kv_cache_dtype);

    auto scoped_res = gpu::ScopedDevice::create(runner->device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    Status st = hip_check(hipStreamCreateWithFlags(&runner->stream_, hipStreamNonBlocking),
                          "qwen4: create stream", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    const std::size_t arena_bytes = estimate_arena_bytes(
        config, runner->num_gdn_layers_, runner->num_attn_layers_, runner->num_ple_layers_,
        runner->max_seqs_, runner->max_seq_len_, runner->max_batch_tokens_, page_tokens, kv_dtype,
        cfg.enable_mtp, cfg.arena_bytes);
    auto arena_res = gpu::GpuArena::create(runner->device_id_, arena_bytes);
    if (!arena_res.ok()) {
        (void)runner->shutdown();
        return arena_res.status();
    }
    runner->arena_ = std::make_unique<gpu::GpuArena>(arena_res.release());

    if (runner->is_exp_model_) {
        exp::Qwen4ExpLoadOptions opts{};
        opts.load_mtp = cfg.enable_mtp;
        opts.quantize_lm_head_int8_w32 = false;
        auto m_res = exp::Qwen4ExpModel::load_from_safetensors(
            cfg.model_dir, 1u, 0u, *runner->arena_, runner->stream_, opts);
        if (!m_res.ok()) {
            (void)runner->shutdown();
            return m_res.status();
        }
        runner->exp_model_ = std::make_unique<exp::Qwen4ExpModel>(m_res.release());
    } else {
        moe::LoadOptions opts{};
        opts.load_mtp = cfg.enable_mtp;
        opts.quantize_lm_head_int8_w32 = false;
        auto m_res = moe::Qwen4MoeModel::load_from_safetensors(
            cfg.model_dir, 1u, 0u, *runner->arena_, runner->stream_, opts);
        if (!m_res.ok()) {
            (void)runner->shutdown();
            return m_res.status();
        }
        runner->moe_model_ = std::make_unique<moe::Qwen4MoeModel>(m_res.release());
    }

    const auto& w = runner->weights();
    runner->has_mtp_ = w.mtp.present;

    const uint32_t h = static_cast<uint32_t>(config.hidden_size);
    const uint32_t hc = static_cast<uint32_t>(config.hc_count);
    const uint32_t lowrank = static_cast<uint32_t>(config.hc_lowrank);
    const uint32_t width = hc * h;
    const uint32_t d = static_cast<uint32_t>(config.attention_head_dim);
    const uint32_t q = static_cast<uint32_t>(config.num_attention_heads * d);
    const uint32_t kv = static_cast<uint32_t>(config.num_key_value_heads * d);
    const uint32_t experts = static_cast<uint32_t>(config.ffn.num_experts);
    const uint32_t top_k = static_cast<uint32_t>(config.ffn.num_experts_per_tok);
    const uint32_t moe_inter = static_cast<uint32_t>(config.ffn.moe_intermediate_size);
    const uint32_t shared_inter =
        static_cast<uint32_t>(config.ffn.shared_expert_intermediate_size);
    const uint32_t qk =
        static_cast<uint32_t>(config.linear_num_key_heads * config.linear_key_head_dim);
    const uint32_t val =
        static_cast<uint32_t>(config.linear_num_value_heads * config.linear_value_head_dim);
    const uint32_t conv_dim = 2u * qk + val;
    const uint32_t conv_hist =
        config.linear_conv_kernel_dim > 0u ? static_cast<uint32_t>(config.linear_conv_kernel_dim - 1u)
                                           : 3u;
    const uint32_t idx_heads = static_cast<uint32_t>(config.indexer.n_heads);
    const uint32_t idx_hd = static_cast<uint32_t>(config.indexer.head_dim);
    const uint32_t idx_q_width = idx_heads * idx_hd;
    const uint32_t ple_embed_dim = static_cast<uint32_t>(config.ple.embed_dim);
    const uint32_t v = w.lm_head.rows;

    runner->layer_state_index_.resize(config.num_hidden_layers, 0u);
    runner->layer_ple_index_.resize(config.num_hidden_layers, UINT32_MAX);
    uint32_t gdn_cursor = 0u;
    uint32_t attn_cursor = 0u;
    uint32_t ple_cursor = 0u;
    for (std::size_t i = 0u; i < config.num_hidden_layers; ++i) {
        if (w.layers[i].attention.is_gdn) {
            runner->layer_state_index_[i] = gdn_cursor++;
        } else {
            runner->layer_state_index_[i] = attn_cursor++;
        }
        if (w.layers[i].ple.present) {
            runner->layer_ple_index_[i] = ple_cursor++;
        }
    }
    runner->num_ple_layers_ = ple_cursor;

    if (runner->num_gdn_layers_ > 0u) {
        runner->gdn_layout_ = GdnSlotLayout::make(
            runner->num_gdn_layers_, conv_dim, conv_hist,
            static_cast<uint32_t>(config.linear_num_value_heads),
            static_cast<uint32_t>(config.linear_key_head_dim),
            static_cast<uint32_t>(config.linear_value_head_dim));
    }
    if (runner->num_attn_layers_ > 0u && idx_hd > 0u) {
        Qwen4QsaOpaqueLayout ql{};
        ql.num_attn_layers = runner->num_attn_layers_;
        ql.max_blocks = runner->index_blocks_;
        ql.compress_ratio = compress;
        ql.head_dim = idx_hd;
        ql.pooled_layer_stride = static_cast<uint64_t>(ql.max_blocks) * ql.head_dim;
        ql.partial_layer_stride = static_cast<uint64_t>(ql.compress_ratio) * ql.head_dim;
        ql.off_pooled = 0u;
        const uint64_t pooled_bytes =
            static_cast<uint64_t>(ql.num_attn_layers) * ql.pooled_layer_stride * sizeof(bf16_t);
        ql.off_partial = align256(pooled_bytes);
        const uint64_t partial_bytes =
            static_cast<uint64_t>(ql.num_attn_layers) * ql.partial_layer_stride * sizeof(bf16_t);
        ql.off_counts = align256(ql.off_partial + partial_bytes);
        const uint64_t counts_bytes =
            static_cast<uint64_t>(ql.num_attn_layers) * 2u * sizeof(uint32_t);
        ql.total_bytes = align256(ql.off_counts + counts_bytes);
        runner->qsa_layout_ = ql;
    }
    if (runner->num_ple_layers_ > 0u) {
        Qwen4PleOpaqueLayout pl{};
        pl.num_ple_layers = runner->num_ple_layers_;
        pl.channels = width;
        pl.history_stride = (static_cast<uint64_t>(width) + 7ull) & ~7ull;
        pl.layer_stride = static_cast<uint64_t>(kernel::kPleConvHistory) * pl.history_stride;
        pl.total_bytes = align256(
            static_cast<uint64_t>(pl.num_ple_layers) * pl.layer_stride * sizeof(bf16_t));
        runner->ple_layout_ = pl;
        runner->ple_slot_tails_.resize(runner->max_seqs_);
    }

    const auto specs = runner->state_specs();
    if (!specs.empty()) {
        auto sp_res =
            state::OpaqueStatePool::create(*runner->arena_, specs, runner->max_seqs_);
        if (!sp_res.ok()) {
            (void)runner->shutdown();
            return sp_res.status();
        }
        runner->owned_state_pool_ = std::make_unique<state::OpaqueStatePool>(sp_res.release());
        runner->state_pool_ = runner->owned_state_pool_.get();
    }

    const uint32_t total_kv_layers =
        std::max(runner->num_attn_layers_ + (runner->has_mtp_ ? 1u : 0u), 1u);
    const uint32_t pages_per_seq = (runner->max_seq_len_ + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(runner->max_seqs_ * pages_per_seq + 8u, 16u);
    auto kv_res = models::direct_create_kv_pool(
        *runner->arena_, num_pages, page_tokens, total_kv_layers,
        static_cast<uint32_t>(config.num_key_value_heads), d, kv_dtype);
    if (!kv_res.ok()) {
        (void)runner->shutdown();
        return kv_res.status();
    }
    runner->kv_pool_ = kv_res.release();

    st = runner->slots_.init(*runner->arena_, runner->max_seqs_, runner->max_seq_len_,
                             runner->max_batch_tokens_, page_tokens);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t max_k = std::max({width, h, q, val, shared_inter, moe_inter, ple_embed_dim, lowrank});
    const uint32_t max_n =
        std::max({width, h, 2u * q, kv, conv_dim, val, shared_inter, moe_inter, experts, v,
                  idx_q_width + idx_hd, lowrank});
    st = runner->linear_ws_.init(*runner->arena_, runner->max_batch_tokens_, max_k, max_n);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t rope_stride = std::max(runner->rotary_dim_ / 2u, 64u);
    auto r_rope = models::direct_alloc_1d<double>(*runner->arena_, rope_stride, 256u);
    if (!r_rope.ok()) {
        (void)runner->shutdown();
        return r_rope.status();
    }
    runner->rope_inv_freq_ = r_rope.release();
    st = models::direct_init_rope_table_default(runner->rope_inv_freq_.data<double>(),
                                                runner->rotary_dim_, config.rope_theta, false,
                                                runner->stream_);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const std::size_t mb = runner->max_batch_tokens_;
    const std::size_t ms = runner->max_seqs_;
    const uint32_t v_heads = static_cast<uint32_t>(config.linear_num_value_heads);

    const std::size_t moe_plan_bytes = compute_moe_plan_bytes(
        runner->max_batch_tokens_, experts, top_k, runner->moe_max_group_cap_,
        runner->moe_max_row_cap_, runner->moe_tile_counts_elems_);
    const std::size_t moe_rcap = runner->moe_max_row_cap_;
    const uint32_t moe_max_k = std::max(h, moe_inter);
    const uint32_t moe_max_kp = (moe_max_k + 127u) & ~127u;

    auto alloc_bf16 = [&](gpu::Tensor& dst, std::size_t elems) -> Status {
        auto r = models::direct_alloc_1d<bf16_t>(*runner->arena_, std::max<std::size_t>(elems, 1u), 256u);
        if (!r.ok()) {
            return r.status();
        }
        dst = r.release();
        return Status::make_ok();
    };
    auto alloc_f32 = [&](gpu::Tensor& dst, std::size_t elems) -> Status {
        auto r = models::direct_alloc_1d<float>(*runner->arena_, std::max<std::size_t>(elems, 1u), 256u);
        if (!r.ok()) {
            return r.status();
        }
        dst = r.release();
        return Status::make_ok();
    };
    auto alloc_u8 = [&](gpu::Tensor& dst, std::size_t elems) -> Status {
        auto r = models::direct_alloc_1d<uint8_t>(*runner->arena_, std::max<std::size_t>(elems, 1u), 256u);
        if (!r.ok()) {
            return r.status();
        }
        dst = r.release();
        return Status::make_ok();
    };

    if (!(st = alloc_bf16(runner->ws_emb_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_hyper_a_, mb * width)).ok() ||
        !(st = alloc_bf16(runner->ws_hyper_b_, mb * width)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_norm_, mb * width)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_down_, mb * lowrank)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_down_act_, mb * lowrank)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_up_, mb * width)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_inject_raw_, mb * hc)).ok() ||
        !(st = alloc_bf16(runner->ws_hc_inject_, mb * hc)).ok() ||
        !(st = alloc_bf16(runner->ws_mixed_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_sublayer_out_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_qkv_gdn_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_z_gdn_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_a_gdn_, mb * std::max(v_heads, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_b_gdn_, mb * std::max(v_heads, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_conv_f32_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_act_bf16_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_nq_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_nk_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_sq_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_rec_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_gdn_rms_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_gdn_z_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_gdn_gated_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_idx_qk_, mb * std::max(idx_q_width + idx_hd, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_idx_q_norm_, mb * std::max(idx_q_width, 1u))).ok() ||
        !(st = alloc_u8(runner->ws_idx_mask_, mb * std::max(runner->index_mask_bytes_, 4u))).ok() ||
        !(st = alloc_bf16(runner->ws_qproj_, mb * 2u * q)).ok() ||
        !(st = alloc_bf16(runner->ws_q_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_gate_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_k_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_v_, mb * kv)).ok() ||
        !(st = alloc_f32(runner->ws_qn_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_kn_f32_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qr_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kr_, mb * kv)).ok() ||
        !(st = alloc_f32(runner->ws_ctx_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_gs_f32_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_att_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_router_logits_, mb * experts)).ok() ||
        !(st = alloc_u8(runner->ws_moe_plan_buf_, moe_plan_bytes)).ok() ||
        !(st = alloc_bf16(runner->ws_moe_gate_, moe_rcap * moe_inter)).ok() ||
        !(st = alloc_bf16(runner->ws_moe_up_, moe_rcap * moe_inter)).ok() ||
        !(st = alloc_bf16(runner->ws_moe_act_, moe_rcap * moe_inter)).ok() ||
        !(st = alloc_bf16(runner->ws_moe_down_, moe_rcap * h)).ok() ||
        !(st = alloc_u8(runner->ws_moe_quant_codes_, moe_rcap * moe_max_kp)).ok() ||
        !(st = alloc_f32(runner->ws_moe_quant_scales_,
                         moe_rcap * (((moe_max_kp >> 7u) + 3u) & ~3u)))
             .ok() ||
        !(st = alloc_f32(runner->ws_shared_logit_, mb)).ok() ||
        !(st = alloc_f32(runner->ws_shared_weight_, mb)).ok() ||
        !(st = alloc_bf16(runner->ws_shared_gate_, mb * std::max(shared_inter, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_shared_up_, mb * std::max(shared_inter, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_shared_act_, mb * std::max(shared_inter, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_shared_out_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_selected_, ms * h)).ok() ||
        !(st = alloc_f32(runner->ws_logits_, ms * v)).ok()) {
        (void)runner->shutdown();
        return st;
    }

    bind_moe_plan_arrays(runner->ws_moe_plan_buf_.data<uint8_t>(), runner->max_batch_tokens_,
                         experts, top_k, runner->moe_plan_);

    if (runner->num_ple_layers_ > 0u) {
        if (!(st = alloc_bf16(runner->ws_ple_emb_, mb * std::max(ple_embed_dim, 1u))).ok() ||
            !(st = alloc_bf16(runner->ws_ple_key_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_key_norm_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_query_norm_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_dot_, mb * hc)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_scaled_, mb * hc)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_gate_, mb * hc)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_val_, mb * h)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_gated_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_gated_norm_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_conv_, mb * width)).ok() ||
            !(st = alloc_bf16(runner->ws_ple_sum_, mb * width)).ok()) {
            (void)runner->shutdown();
            return st;
        }
    }

    if (runner->has_mtp_) {
        if (!(st = alloc_bf16(runner->ws_mtp_emb_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_emb_norm_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_emb_proj_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_hid_norm_, ms * width)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_hid_proj_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_stream_sum_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_hyper_, ms * width)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_last_hyper_, ms * width)).ok()) {
            (void)runner->shutdown();
            return st;
        }
    }

    st = hip_check(hipStreamSynchronize(runner->stream_), "qwen4: sync init", __FILE__, __LINE__);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    runner->runtime_info_.vocab_size = static_cast<uint32_t>(config.vocab_size);
    runner->runtime_info_.hidden_size = h;
    runner->runtime_info_.num_layers = static_cast<uint32_t>(config.num_hidden_layers);
    runner->runtime_info_.num_full_attention_layers = runner->num_attn_layers_;
    runner->runtime_info_.num_attention_heads = static_cast<uint32_t>(config.num_attention_heads);
    runner->runtime_info_.num_kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    runner->runtime_info_.head_dim = d;
    runner->runtime_info_.page_size = page_tokens;
    runner->runtime_info_.max_position_embeddings = runner->max_seq_len_;
    runner->runtime_info_.stop_tokens = config.stop_tokens;
    runner->runtime_info_.mtp_num_heads = runner->has_mtp_ ? 1u : 0u;
    runner->runtime_info_.has_recurrent_state =
        runner->num_gdn_layers_ > 0u || runner->num_ple_layers_ > 0u;
    runner->initialized_ = true;
    return runner;
}

Status Qwen4Runner::ensure_slot_states(const engine::StepBatch& batch) {
    if (state_pool_ == nullptr) {
        return Status::make_ok();
    }
    for (uint32_t s = 0u; s < batch.num_seqs; ++s) {
        const uint32_t slot = batch.slot_ids[s];
        if (!state_pool_->is_allocated(slot)) {
            Status st = state_pool_->allocate(slot);
            if (!st.ok()) {
                return st;
            }
            st = state_pool_->reset_slot(slot, stream_);
            if (!st.ok()) {
                return st;
            }
            if (slot < ple_slot_tails_.size()) {
                ple_slot_tails_[slot].clear();
            }
        }
    }
    return Status::make_ok();
}

Status Qwen4Runner::prepare_ple_embeddings(const engine::StepBatch& batch) {
    if (num_ple_layers_ == 0u) {
        return Status::make_ok();
    }
    const uint32_t rows = batch.total_tokens;
    const uint32_t dim = static_cast<uint32_t>(config_.ple.embed_dim);
    const auto& table = ple_table();
    if (!table) {
        return hip_check(
            hipMemsetAsync(ws_ple_emb_.data<bf16_t>(), 0,
                           static_cast<std::size_t>(rows) * dim * sizeof(bf16_t), stream_),
            "qwen4: zero ple_emb", __FILE__, __LINE__);
    }
    ple_host_scratch_.resize(static_cast<std::size_t>(rows) * dim);
    uint32_t row_cursor = 0u;
    for (uint32_t s = 0u; s < batch.num_seqs; ++s) {
        const uint32_t slot = batch.slot_ids[s];
        const uint32_t beg = batch.seq_offsets[s];
        const uint32_t n = batch.seq_offsets[s + 1u] - beg;
        const uint32_t pos = batch.positions[beg];
        if (slot >= ple_slot_tails_.size()) {
            return Status::invalid_argument("qwen4: ple slot out of range", __FILE__, __LINE__);
        }
        auto& history = ple_slot_tails_[slot];
        if (pos == 0u) {
            history.clear();
        } else if (history.size() > pos) {
            history.resize(pos);
        }
        const std::span<const int32_t> toks(batch.token_ids + beg, n);
        const std::span<bf16_t> dst(
            ple_host_scratch_.data() + static_cast<std::size_t>(row_cursor) * dim,
            static_cast<std::size_t>(n) * dim);
        Status st = table->gather_bf16_batch_into(history, toks, dst);
        if (!st.ok()) {
            return st;
        }
        history.insert(history.end(), toks.begin(), toks.end());
        row_cursor += n;
    }
    return hip_check(
        hipMemcpyAsync(ws_ple_emb_.data<bf16_t>(), ple_host_scratch_.data(),
                       static_cast<std::size_t>(rows) * dim * sizeof(bf16_t),
                       hipMemcpyHostToDevice, stream_),
        "qwen4: copy ple_emb", __FILE__, __LINE__);
}

Status Qwen4Runner::run_hyper_mix(const Qwen4HyperConnectionWeights& hc_w, const bf16_t* hyper_in,
                                  bf16_t* mixed_out, bf16_t* inject_out, bool with_inject,
                                  uint32_t rows) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t hc = static_cast<uint32_t>(config_.hc_count);
    const uint32_t lowrank = static_cast<uint32_t>(config_.hc_lowrank);
    const uint32_t width = hc * h;
    const float eps = config_.rms_norm_eps != 0.0f ? config_.rms_norm_eps : 1e-6f;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    Status st = hip_check(
        kernel::launch_rmsnorm(hyper_in, kernel::RmsNormDataType::BF16, hc_w.hc_norm.data(),
                               kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_hc_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, rows, width, h, width, width, eps,
                               stream_),
        "qwen4: hc_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    st = models::direct_linear(hc_w.input_mix_down, ws_hc_norm_.data<bf16_t>(),
                               ws_hc_down_.data<bf16_t>(), false, rows, width, lowrank, linear_ws_,
                               stream_);
    if (!st.ok()) {
        return st;
    }

    if (with_inject) {
        st = models::direct_linear(hc_w.block_inject, ws_hc_norm_.data<bf16_t>(),
                                   ws_hc_inject_raw_.data<bf16_t>(), false, rows, width, hc,
                                   linear_ws_, stream_);
        if (!st.ok()) {
            return st;
        }
    }

    st = hip_check(kernel::launch_silu_bf16(ws_hc_down_.data<bf16_t>(), lowrank,
                                            ws_hc_down_act_.data<bf16_t>(), lowrank, rows, lowrank,
                                            inv_hc, stream_),
                   "qwen4: hc_down_silu", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    st = models::direct_linear(hc_w.input_mix_up, ws_hc_down_act_.data<bf16_t>(),
                               ws_hc_up_.data<bf16_t>(), false, rows, lowrank, width, linear_ws_,
                               stream_);
    if (!st.ok()) {
        return st;
    }

    kernel::HyperMixArgs margs{};
    margs.gate = ws_hc_up_.data<bf16_t>();
    margs.normed = ws_hc_norm_.data<bf16_t>();
    margs.output = mixed_out;
    margs.rows = rows;
    margs.hc = hc;
    margs.hidden = h;
    margs.gate_stride = width;
    margs.normed_stride = width;
    margs.output_stride = h;
    margs.sigmoid_gate = 1u;
    st = hip_check(kernel::launch_hyper_mix(margs, stream_), "qwen4: hyper_mix", __FILE__,
                   __LINE__);
    if (!st.ok()) {
        return st;
    }

    if (with_inject && inject_out != nullptr) {
        kernel::HyperInjectArgs iargs{};
        iargs.input = ws_hc_inject_raw_.data<bf16_t>();
        iargs.output = inject_out;
        iargs.rows = rows;
        iargs.hc = hc;
        iargs.input_stride = hc;
        iargs.output_stride = hc;
        iargs.scale = 2.0f;
        iargs.inverse_hc = inv_hc;
        st = hip_check(kernel::launch_hyper_inject(iargs, stream_), "qwen4: hyper_inject",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
    }
    return Status::make_ok();
}

Status Qwen4Runner::run_ple_layer(const Qwen4PleWeights& ple_w, uint32_t ple_idx,
                                  const bf16_t* hyper_in, bf16_t* hyper_out, uint32_t rows,
                                  uint32_t num_requests) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t hc = static_cast<uint32_t>(config_.hc_count);
    const uint32_t width = hc * h;
    const uint32_t embed_dim = static_cast<uint32_t>(config_.ple.embed_dim);
    const float eps = config_.rms_norm_eps != 0.0f ? config_.rms_norm_eps : 1e-6f;
    const float gate_scale = 1.0f / std::sqrt(static_cast<float>(h));

    const auto* ple_ch = state_pool_->find_channel(kQwen4PleConvChannelId);
    if (ple_ch == nullptr) {
        return Status::invalid_state("qwen4: missing opaque PLE conv channel", __FILE__, __LINE__);
    }
    const auto ple_h0 = state_pool_->slot_handle(kQwen4PleConvChannelId, 0u);

    Status st = models::direct_linear(ple_w.key_proj, ws_ple_emb_.data<bf16_t>(),
                                      ws_ple_key_.data<bf16_t>(), false, rows, embed_dim, width,
                                      linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }

    if (!(st = hip_check(
              kernel::launch_rmsnorm(ws_ple_key_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                     ple_w.norm_key.data(), kernel::RmsNormDataType::BF16,
                                     kernel::RmsNormWeightLayout::PER_FEATURE,
                                     kernel::RmsNormWeightMode::ONE_PLUS,
                                     ws_ple_key_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                     rows, width, h, width, width, eps, stream_),
              "qwen4: ple_norm_key", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(
              kernel::launch_rmsnorm(hyper_in, kernel::RmsNormDataType::BF16,
                                     ple_w.norm_query.data(), kernel::RmsNormDataType::BF16,
                                     kernel::RmsNormWeightLayout::PER_FEATURE,
                                     kernel::RmsNormWeightMode::ONE_PLUS,
                                     ws_ple_query_norm_.data<bf16_t>(),
                                     kernel::RmsNormDataType::BF16, rows, width, h, width, width,
                                     eps, stream_),
              "qwen4: ple_norm_query", __FILE__, __LINE__))
             .ok()) {
        return st;
    }

    kernel::PleStreamDotArgs dargs{};
    dargs.key = ws_ple_key_norm_.data<bf16_t>();
    dargs.query = ws_ple_query_norm_.data<bf16_t>();
    dargs.output = ws_ple_dot_.data<bf16_t>();
    dargs.rows = rows;
    dargs.hc = hc;
    dargs.hidden = h;
    dargs.key_stride = width;
    dargs.query_stride = width;
    dargs.output_stride = hc;

    kernel::PleGateArgs gargs{};
    gargs.input = ws_ple_scaled_.data<bf16_t>();
    gargs.output = ws_ple_gate_.data<bf16_t>();
    gargs.rows = rows;
    gargs.hidden = hc;
    gargs.input_stride = hc;
    gargs.output_stride = hc;

    kernel::PleBroadcastMulArgs bargs{};
    bargs.gate = ws_ple_gate_.data<bf16_t>();
    bargs.value = ws_ple_val_.data<bf16_t>();
    bargs.output = ws_ple_gated_.data<bf16_t>();
    bargs.rows = rows;
    bargs.hc = hc;
    bargs.hidden = h;
    bargs.gate_stride = hc;
    bargs.value_stride = h;
    bargs.output_stride = width;

    kernel::PleConvArgs cargs{};
    cargs.input = ws_ple_gated_norm_.data<bf16_t>();
    cargs.output = ws_ple_conv_.data<bf16_t>();
    cargs.weight = ple_w.conv1d.data<bf16_t>();
    cargs.state = static_cast<bf16_t*>(ple_h0.device_ptr);
    cargs.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
    cargs.num_requests = num_requests;
    cargs.actual_rows = rows;
    cargs.channels = width;
    cargs.max_sequences = state_pool_->max_sequences();
    cargs.state_index = ple_idx;
    cargs.input_row_stride = width;
    cargs.output_row_stride = width;
    cargs.state_slot_stride = ple_ch->slot_stride_bytes / sizeof(bf16_t);
    cargs.state_layer_stride = ple_layout_.layer_stride;
    cargs.state_history_stride = ple_layout_.history_stride;

    if (!(st = hip_check(kernel::launch_ple_stream_dot(dargs, stream_), "qwen4: ple_dot", __FILE__,
                         __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_scale_bf16(ws_ple_dot_.data<bf16_t>(), hc,
                                                   ws_ple_scaled_.data<bf16_t>(), hc, rows, hc,
                                                   gate_scale, stream_),
                         "qwen4: ple_scale", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_ple_gate(gargs, stream_), "qwen4: ple_gate", __FILE__,
                         __LINE__))
             .ok() ||
        !(st = models::direct_linear(ple_w.value_proj, ws_ple_emb_.data<bf16_t>(),
                                     ws_ple_val_.data<bf16_t>(), false, rows, embed_dim, h,
                                     linear_ws_, stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_ple_broadcast_mul(bargs, stream_), "qwen4: ple_bcast",
                         __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(
              kernel::launch_rmsnorm(ws_ple_gated_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                     ple_w.norm_conv.data(), kernel::RmsNormDataType::BF16,
                                     kernel::RmsNormWeightLayout::PER_FEATURE,
                                     kernel::RmsNormWeightMode::ONE_PLUS,
                                     ws_ple_gated_norm_.data<bf16_t>(),
                                     kernel::RmsNormDataType::BF16, rows, width, h, width, width,
                                     eps, stream_),
              "qwen4: ple_norm_conv", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_ple_conv(cargs, stream_), "qwen4: ple_conv", __FILE__,
                         __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_residual_add_bf16(
                             ws_ple_gated_.data<bf16_t>(), width, ws_ple_conv_.data<bf16_t>(),
                             width, ws_ple_sum_.data<bf16_t>(), width, rows, width, stream_),
                         "qwen4: ple_sum", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_residual_add_bf16(
                             hyper_in, width, ws_ple_sum_.data<bf16_t>(), width, hyper_out, width,
                             rows, width, stream_),
                         "qwen4: ple_residual", __FILE__, __LINE__))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen4Runner::run_gdn_layer(const Qwen4AttentionWeights& attn_w, uint32_t gdn_idx,
                                  const bf16_t* mixed_in, bf16_t* attn_out, uint32_t rows,
                                  uint32_t num_requests) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t k_heads = static_cast<uint32_t>(config_.linear_num_key_heads);
    const uint32_t v_heads = static_cast<uint32_t>(config_.linear_num_value_heads);
    const uint32_t kd = static_cast<uint32_t>(config_.linear_key_head_dim);
    const uint32_t vd = static_cast<uint32_t>(config_.linear_value_head_dim);
    const uint32_t qk = k_heads * kd;
    const uint32_t val = v_heads * vd;
    const uint32_t conv_dim = 2u * qk + val;
    const float eps = config_.rms_norm_eps != 0.0f ? config_.rms_norm_eps : 1e-6f;

    Status st = Status::make_ok();
    if (!(st = models::direct_linear(attn_w.in_proj_qkv, mixed_in, ws_qkv_gdn_.data<bf16_t>(),
                                     false, rows, h, conv_dim, linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(attn_w.in_proj_z, mixed_in, ws_z_gdn_.data<bf16_t>(), false,
                                     rows, h, val, linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(attn_w.in_proj_b, mixed_in, ws_b_gdn_.data<bf16_t>(), false,
                                     rows, h, v_heads, linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(attn_w.in_proj_a, mixed_in, ws_a_gdn_.data<bf16_t>(), false,
                                     rows, h, v_heads, linear_ws_, stream_))
             .ok()) {
        return st;
    }

    const auto* conv_ch = state_pool_->find_channel(kQwen4GdnConvChannelId);
    const auto* rec_ch = state_pool_->find_channel(kQwen4GdnRecurrentChannelId);
    if (conv_ch == nullptr || rec_ch == nullptr) {
        return Status::invalid_state("qwen4: missing opaque GDN channels", __FILE__, __LINE__);
    }
    const auto conv_h0 = state_pool_->slot_handle(kQwen4GdnConvChannelId, 0u);
    const auto rec_h0 = state_pool_->slot_handle(kQwen4GdnRecurrentChannelId, 0u);

    kernel::GdnConv1dArgs cargs{};
    cargs.input = ws_qkv_gdn_.data<bf16_t>();
    cargs.output = ws_conv_f32_.data<float>();
    cargs.conv_weight = attn_w.conv1d.data<bf16_t>();
    cargs.conv_state = static_cast<bf16_t*>(conv_h0.device_ptr);
    cargs.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
    cargs.num_requests = num_requests;
    cargs.actual_rows = rows;
    cargs.max_request_rows = slots_.last_max_request_rows;
    cargs.input_row_stride = conv_dim;
    cargs.output_row_stride = conv_dim;
    cargs.conv_dim = conv_dim;
    cargs.conv_history = gdn_layout_.conv_history;
    cargs.state_index = gdn_idx;
    cargs.max_sequences = state_pool_->max_sequences();
    cargs.conv_slot_stride = conv_ch->slot_stride_bytes / sizeof(bf16_t);
    cargs.conv_layer_stride = gdn_layout_.conv_layer_elems();
    cargs.conv_history_stride = gdn_layout_.conv_history_stride;

    const float q_scale = kd > 0u ? (1.0f / std::sqrt(static_cast<float>(kd))) : 1.0f;
    if (!(st = hip_check(kernel::launch_gdn_conv1d_bf16_f32(cargs, stream_), "qwen4: gdn_conv1d",
                         __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_silu_f32_bf16(ws_conv_f32_.data<float>(), conv_dim,
                                                      ws_act_bf16_.data<bf16_t>(), conv_dim, rows,
                                                      conv_dim, stream_),
                         "qwen4: gdn_silu", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_l2_normalize_bf16_f32(
                             ws_act_bf16_.data<bf16_t>(), conv_dim, ws_nq_f32_.data<float>(), qk,
                             rows, qk, kd, 1e-6f, stream_),
                         "qwen4: gdn_l2_q", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_l2_normalize_bf16_f32(
                             ws_act_bf16_.data<bf16_t>() + qk, conv_dim, ws_nk_f32_.data<float>(),
                             qk, rows, qk, kd, 1e-6f, stream_),
                         "qwen4: gdn_l2_k", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_scale_f32(ws_nq_f32_.data<float>(), qk,
                                                  ws_sq_f32_.data<float>(), qk, rows, qk, q_scale,
                                                  stream_),
                         "qwen4: gdn_q_scale", __FILE__, __LINE__))
             .ok()) {
        return st;
    }

    kernel::GdnRecurrenceArgs rargs{};
    rargs.q = ws_sq_f32_.data<float>();
    rargs.k = ws_nk_f32_.data<float>();
    rargs.v = ws_act_bf16_.data<bf16_t>() + 2u * qk;
    rargs.a = ws_a_gdn_.data<bf16_t>();
    rargs.b = ws_b_gdn_.data<bf16_t>();
    rargs.dt_bias = attn_w.dt_bias.data<bf16_t>();
    rargs.a_log = attn_w.a_log.data<bf16_t>();
    rargs.recurrent_state = static_cast<state::GdnStateScalar*>(rec_h0.device_ptr);
    rargs.output = ws_rec_f32_.data<float>();
    rargs.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
    rargs.num_requests = num_requests;
    rargs.actual_rows = rows;
    rargs.max_request_rows = slots_.last_max_request_rows;
    rargs.q_row_stride = qk;
    rargs.k_row_stride = qk;
    rargs.v_row_stride = conv_dim;
    rargs.a_row_stride = v_heads;
    rargs.b_row_stride = v_heads;
    rargs.output_row_stride = val;
    rargs.state_index = gdn_idx;
    rargs.max_sequences = state_pool_->max_sequences();
    rargs.num_gdn_states = num_gdn_layers_;
    rargs.key_heads = k_heads;
    rargs.num_v_heads = v_heads;
    rargs.head_k = kd;
    rargs.head_v = vd;
    rargs.recurrent_slot_stride = rec_ch->slot_stride_bytes / sizeof(state::GdnStateScalar);
    rargs.recurrent_layer_stride = gdn_layout_.recurrent_layer_elems();

    if (!(st = hip_check(kernel::launch_gdn_recurrence_f32(rargs, stream_), "qwen4: gdn_rec",
                         __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_rec_f32_.data<float>(), kernel::RmsNormDataType::F32,
                             attn_w.norm.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::DIRECT, ws_gdn_rms_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, val, vd, val, val, eps, stream_),
                         "qwen4: gdn_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_sigmoid_bf16_f32(ws_z_gdn_.data<bf16_t>(), val,
                                                         ws_gdn_z_f32_.data<float>(), val, rows,
                                                         val, stream_),
                         "qwen4: gdn_z_sigmoid", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_mul_f32_f32_bf16(ws_gdn_rms_f32_.data<float>(), val,
                                                         ws_gdn_z_f32_.data<float>(), val,
                                                         ws_gdn_gated_.data<bf16_t>(), val, rows,
                                                         val, stream_),
                         "qwen4: gdn_gated", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_linear(attn_w.out_proj, ws_gdn_gated_.data<bf16_t>(), attn_out,
                                     false, rows, val, h, linear_ws_, stream_))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen4Runner::run_qsa_layer(const Qwen4AttentionWeights& attn_w, uint32_t attn_idx,
                                  const bf16_t* mixed_in, bf16_t* attn_out, uint32_t rows,
                                  uint32_t num_requests, bool is_decode_only, bool use_indexer) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t d = static_cast<uint32_t>(config_.attention_head_dim);
    const uint32_t q = static_cast<uint32_t>(config_.num_attention_heads * d);
    const uint32_t kv = static_cast<uint32_t>(config_.num_key_value_heads * d);
    const float eps = config_.rms_norm_eps != 0.0f ? config_.rms_norm_eps : 1e-6f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    const uint8_t* block_mask = nullptr;
    uint32_t mask_stride = 0u;
    uint32_t mask_blocks = 0u;
    uint32_t mask_shift = 0u;

    Status st = Status::make_ok();
    if (use_indexer && index_top_k_ > 0u && config_.indexer.head_dim == kernel::kQsaHeadDim &&
        attn_w.index_qk_proj.rows != 0u) {
        const uint32_t idx_heads = static_cast<uint32_t>(config_.indexer.n_heads);
        const uint32_t idx_hd = static_cast<uint32_t>(config_.indexer.head_dim);
        const uint32_t idx_q_width = idx_heads * idx_hd;
        const uint32_t idx_total = idx_q_width + idx_hd;

        const auto* qsa_ch = state_pool_->find_channel(kQwen4QsaKeysChannelId);
        if (qsa_ch == nullptr) {
            return Status::invalid_state("qwen4: missing opaque QSA keys channel", __FILE__,
                                         __LINE__);
        }
        const auto qsa_h0 = state_pool_->slot_handle(kQwen4QsaKeysChannelId, 0u);
        auto* qsa_base = static_cast<uint8_t*>(qsa_h0.device_ptr);
        auto* pooled_base = reinterpret_cast<bf16_t*>(qsa_base + qsa_layout_.off_pooled);
        auto* partial_base = reinterpret_cast<bf16_t*>(qsa_base + qsa_layout_.off_partial);
        auto* counts_base = reinterpret_cast<uint32_t*>(qsa_base + qsa_layout_.off_counts);

        st = models::direct_linear(attn_w.index_qk_proj, mixed_in, ws_idx_qk_.data<bf16_t>(),
                                   false, rows, h, idx_total, linear_ws_, stream_);
        if (!st.ok()) {
            return st;
        }
        st = hip_check(
            kernel::launch_rmsnorm(ws_idx_qk_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                   attn_w.index_q_layernorm.data(), kernel::RmsNormDataType::BF16,
                                   kernel::RmsNormWeightLayout::PER_GROUP,
                                   kernel::RmsNormWeightMode::ONE_PLUS,
                                   ws_idx_q_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                   rows, idx_q_width, idx_hd, idx_total, idx_q_width, eps, stream_),
            "qwen4: index_q_norm", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        kernel::QsaRopeArgs qr_args{};
        qr_args.x = ws_idx_q_norm_.data<bf16_t>();
        qr_args.positions = slots_.dev_row_positions.data<uint32_t>();
        qr_args.inv_freq = rope_inv_freq_.data<double>();
        qr_args.rows = rows;
        qr_args.heads = idx_heads;
        qr_args.head_dim = idx_hd;
        qr_args.rotary_dim = rotary_dim_;
        qr_args.theta = config_.rope_theta;
        qr_args.position_scale = 1.0f;
        qr_args.attention_factor = 1.0f;
        st = hip_check(kernel::launch_qsa_rope(qr_args, stream_), "qwen4: index_q_rope", __FILE__,
                       __LINE__);
        if (!st.ok()) {
            return st;
        }

        kernel::QsaKeyCacheBatchArgs kc_args{};
        kc_args.raw_keys = ws_idx_qk_.data<bf16_t>() + idx_q_width;
        kc_args.norm_weight = attn_w.index_k_layernorm.data<bf16_t>();
        kc_args.positions = slots_.dev_row_positions.data<uint32_t>();
        kc_args.requests =
            reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
        kc_args.pooled_base = pooled_base;
        kc_args.partial_base = partial_base;
        kc_args.pool_count_base = counts_base;
        kc_args.partial_count_base = counts_base + 1u;
        kc_args.num_requests = num_requests;
        kc_args.actual_rows = rows;
        kc_args.max_sequences = state_pool_->max_sequences();
        kc_args.state_index = attn_idx;
        kc_args.max_blocks = qsa_layout_.max_blocks;
        kc_args.head_dim = idx_hd;
        kc_args.compress_ratio = qsa_layout_.compress_ratio;
        kc_args.rotary_dim = rotary_dim_;
        kc_args.raw_row_stride = idx_total;
        kc_args.pooled_slot_stride = qsa_ch->slot_stride_bytes / sizeof(bf16_t);
        kc_args.pooled_layer_stride = qsa_layout_.pooled_layer_stride;
        kc_args.partial_slot_stride = qsa_ch->slot_stride_bytes / sizeof(bf16_t);
        kc_args.partial_layer_stride = qsa_layout_.partial_layer_stride;
        kc_args.count_slot_stride = qsa_ch->slot_stride_bytes / sizeof(uint32_t);
        kc_args.count_layer_stride = 2u;
        kc_args.index_dtype = 0u;
        kc_args.theta = config_.rope_theta;
        kc_args.position_scale = 1.0f;
        kc_args.inv_freq = rope_inv_freq_.data<double>();
        kc_args.eps = eps;
        st = hip_check(kernel::launch_qsa_key_cache_batch(kc_args, stream_),
                       "qwen4: index_key_cache", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        kernel::QsaSelectBatchArgs sel_args{};
        sel_args.q = ws_idx_q_norm_.data<bf16_t>();
        sel_args.pooled_base = pooled_base;
        sel_args.block_mask = ws_idx_mask_.data<uint8_t>();
        sel_args.row_sequence_slots = slots_.dev_row_slots.data<uint32_t>();
        sel_args.positions = slots_.dev_row_positions.data<uint32_t>();
        sel_args.rows = rows;
        sel_args.blocks = index_blocks_;
        sel_args.n_heads = idx_heads;
        sel_args.head_dim = idx_hd;
        sel_args.compress_ratio = qsa_layout_.compress_ratio;
        sel_args.state_index = attn_idx;
        sel_args.max_sequences = state_pool_->max_sequences();
        sel_args.top_k = index_top_k_;
        sel_args.q_row_stride = idx_q_width;
        sel_args.mask_row_bytes = index_mask_bytes_;
        sel_args.pooled_slot_stride = qsa_ch->slot_stride_bytes / sizeof(bf16_t);
        sel_args.pooled_layer_stride = qsa_layout_.pooled_layer_stride;
        sel_args.index_dtype = 0u;
        sel_args.scale = 1.0f / std::sqrt(static_cast<float>(idx_hd));
        st = hip_check(kernel::launch_qsa_select_batch(sel_args, stream_), "qwen4: index_select",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        block_mask = ws_idx_mask_.data<uint8_t>();
        mask_stride = index_mask_bytes_;
        mask_blocks = index_blocks_;
        mask_shift = index_block_shift_;
    }

    if (!(st = models::direct_linear(attn_w.q_proj, mixed_in, ws_qproj_.data<bf16_t>(), false, rows,
                                     h, 2u * q, linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(attn_w.k_proj, mixed_in, ws_k_.data<bf16_t>(), false, rows, h,
                                     kv, linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(attn_w.v_proj, mixed_in, ws_v_.data<bf16_t>(), false, rows, h,
                                     kv, linear_ws_, stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_split_bf16(
                             ws_qproj_.data<bf16_t>(), 2u * q, ws_q_.data<bf16_t>(), q,
                             ws_gate_.data<bf16_t>(), q, rows, q,
                             kernel::ElementwiseSplitLayout::InterleavedHeads, d, stream_),
                         "qwen4: q_gate_split", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_q_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                             attn_w.q_norm.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::ONE_PLUS, ws_qn_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, q, d, q, q, eps, stream_),
                         "qwen4: q_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rope_f32_bf16(
                             ws_qn_f32_.data<float>(), q, ws_qr_.data<bf16_t>(), q,
                             slots_.dev_row_positions.data<uint32_t>(), rows, q, d, rotary_dim_,
                             config_.rope_theta, rope_inv_freq_.data<double>(), 1.0f, stream_),
                         "qwen4: q_rope", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_k_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                             attn_w.k_norm.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::ONE_PLUS, ws_kn_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, kv, d, kv, kv, eps, stream_),
                         "qwen4: k_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rope_f32_bf16(
                             ws_kn_f32_.data<float>(), kv, ws_kr_.data<bf16_t>(), kv,
                             slots_.dev_row_positions.data<uint32_t>(), rows, kv, d, rotary_dim_,
                             config_.rope_theta, rope_inv_freq_.data<double>(), 1.0f, stream_),
                         "qwen4: k_rope", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_kv_append(*kv_pool_, attn_idx, ws_kr_.data<bf16_t>(), kv,
                                        ws_v_.data<bf16_t>(), kv, slots_, rows, stream_))
             .ok() ||
        !(st = models::direct_paged_attention(
              *kv_pool_, attn_idx, ws_qr_.data<bf16_t>(), q, ws_ctx_f32_.data<float>(), q, true,
              static_cast<uint32_t>(config_.num_attention_heads), scale, 0u, slots_, rows,
              is_decode_only, linear_ws_, stream_, block_mask, mask_stride, mask_blocks,
              mask_shift))
             .ok() ||
        !(st = hip_check(kernel::launch_sigmoid_bf16_f32(ws_gate_.data<bf16_t>(), q,
                                                         ws_gs_f32_.data<float>(), q, rows, q,
                                                         stream_),
                         "qwen4: attn_gate", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_mul_f32_f32_bf16(ws_ctx_f32_.data<float>(), q,
                                                         ws_gs_f32_.data<float>(), q,
                                                         ws_att_.data<bf16_t>(), q, rows, q,
                                                         stream_),
                         "qwen4: attn_gated", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_linear(attn_w.o_proj, ws_att_.data<bf16_t>(), attn_out, false, rows,
                                     q, h, linear_ws_, stream_))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen4Runner::run_moe_grouped_proj(const weights::MatrixWeight& weight, const bf16_t* input,
                                         uint32_t in_stride, bool token_rows, bf16_t* output,
                                         uint32_t out_stride, uint32_t rows, uint32_t group_cap,
                                         uint32_t row_cap) {
    const uint32_t experts = static_cast<uint32_t>(config_.ffn.num_experts);
    const uint32_t top_k = static_cast<uint32_t>(config_.ffn.num_experts_per_tok);
    const int32_t* row_idx = token_rows ? moe_plan_.row_token : nullptr;

    if (weight.encoding == weights::MatrixEncoding::Bf16) {
        const void* w_ptr = weights::matrix_payload(weight);
        if (w_ptr == nullptr) {
            return Status::invalid_state("qwen4: bf16 expert payload missing", __FILE__, __LINE__);
        }
        qwen4_bf16_expert_gemv<<<dim3((weight.rows + 7u) / 8u, rows * top_k), 256, 0, stream_>>>(
            static_cast<const __hip_bfloat16*>(w_ptr),
            reinterpret_cast<const __hip_bfloat16*>(input),
            reinterpret_cast<__hip_bfloat16*>(output), moe_plan_.sel_expert, moe_plan_.slot_row_of,
            weight.rows, weight.cols, in_stride, out_stride, top_k, token_rows);
        return hip_check(hipGetLastError(), "qwen4: bf16_expert_gemv", __FILE__, __LINE__);
    }

    if (weight.encoding == weights::MatrixEncoding::Fp8Finegrained) {
        const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        const uint32_t scale_stride_bytes = (((kp >> 7u) * sizeof(float)) + 15u) & ~15u;
        Status st = hip_check(
            kernel::launch_activation_quantize_fp8_finegrained(
                input, ws_moe_quant_codes_.data<uint8_t>(), ws_moe_quant_scales_.data<float>(),
                row_cap, weight.cols, kp, in_stride, kp, scale_stride_bytes, stream_, nullptr,
                row_idx),
            "qwen4: moe_quant_fp8", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        return hip_check(
            kernel::launch_gemm_fp8_finegrained_w8a8_grouped(
                static_cast<const uint8_t*>(weight.codes.data()),
                static_cast<const float*>(weight.scales.data()),
                ws_moe_quant_codes_.data<uint8_t>(), ws_moe_quant_scales_.data<float>(), output,
                kernel::Fp8FinegrainedGemmOutputDType::BF16, weight.rows, kp,
                weight.codes_batch_stride_bytes, weight.scales_batch_stride_bytes,
                weight.scale_row_stride_bytes, kp, scale_stride_bytes, out_stride,
                moe_plan_.hit_slot, moe_plan_.hit_rows, moe_plan_.hit_base, moe_plan_.hit_count,
                group_cap, stream_),
            "qwen4: moe_grouped_fp8", __FILE__, __LINE__);
    }

    if (weight.encoding == weights::MatrixEncoding::Mxfp4) {
        const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        const uint32_t scale_stride_bytes = (((kp >> 7u) * sizeof(float)) + 15u) & ~15u;
        Status st = hip_check(
            kernel::launch_activation_quantize_mxfp4_rowref(
                input, ws_moe_quant_codes_.data<uint8_t>(), ws_moe_quant_scales_.data<float>(),
                row_cap, weight.cols, kp, in_stride, kp, scale_stride_bytes, row_idx, stream_),
            "qwen4: moe_quant_mxfp4", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        return hip_check(
            kernel::launch_gemm_mxfp4_w4a8_grouped_split(
                static_cast<const uint8_t*>(weight.codes.data()),
                static_cast<const uint8_t*>(weight.scales.data()),
                weight.row_ref_exact && weight.row_ref.ndim() != 0u
                    ? static_cast<const uint8_t*>(weight.row_ref.data())
                    : nullptr,
                reinterpret_cast<const int8_t*>(ws_moe_quant_codes_.data<uint8_t>()),
                ws_moe_quant_scales_.data<float>(), output, kernel::Mxfp4GemmOutputDType::BF16,
                weight.rows, kp, weight.rows, weight.codes_batch_stride_bytes,
                weight.scales_batch_stride_bytes, weight.scale_row_stride_bytes, kp,
                scale_stride_bytes, out_stride, moe_plan_.hit_slot, moe_plan_.hit_rows,
                moe_plan_.hit_base, moe_plan_.hit_count, group_cap, stream_),
            "qwen4: moe_grouped_mxfp4", __FILE__, __LINE__);
    }

    if (weight.encoding == weights::MatrixEncoding::Exl3) {
        kernel::Exl3GroupedArgs args{};
        args.nmajor = weight.cpu_moe_nmajor;
        args.trellis = weight.codes.data();
        args.suh = weight.exl3_suh.data();
        args.svh = weight.exl3_svh.data();
        args.input = input;
        args.output = output;
        args.out_features = weight.rows;
        args.k = weight.cols;
        args.input_row_stride = in_stride;
        args.output_row_stride = out_stride;
        args.output_dtype = 0u;
        args.ka = weight.exl3_ka;
        args.expert_rates =
            weight.exl3_rate_blocks.ndim() != 0u
                ? static_cast<const quantization::exl3::RateBlock*>(weight.exl3_rate_blocks.data())
                : nullptr;
        args.half = weight.exl3_half ? 1u : 0u;
        args.trellis_batch_stride = weight.codes_batch_stride_bytes;
        args.suh_batch_stride = weight.exl3_suh_batch_stride_bytes;
        args.svh_batch_stride = weight.exl3_svh_batch_stride_bytes;
        args.exl3_mod4_packed = weight.exl3_mod4_packed;
        args.group_expert = moe_plan_.hit_slot;
        args.group_rows = moe_plan_.hit_rows;
        args.group_count = moe_plan_.hit_count;
        args.group_row_base = moe_plan_.hit_base;
        args.expert_group_begin = rows <= 16u ? nullptr : moe_plan_.expert_group_begin;
        args.row_token = row_idx;
        args.group_capacity = group_cap;
        const uint64_t total_slots = static_cast<uint64_t>(rows) * top_k;
        args.avg_expert_rows =
            static_cast<uint32_t>((total_slots + experts - 1u) / std::max(experts, 1u));
        return hip_check(kernel::launch_gemm_exl3_int8_grouped(args, stream_),
                         "qwen4: moe_grouped_exl3", __FILE__, __LINE__);
    }

    return Status::unsupported("qwen4: unsupported MoE grouped weight encoding", __FILE__,
                               __LINE__);
}

Status Qwen4Runner::run_moe_layer(const moe::Qwen4MoeWeights& moe_w, const bf16_t* mixed_in,
                                  bf16_t* moe_out, uint32_t rows) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t experts = static_cast<uint32_t>(config_.ffn.num_experts);
    const uint32_t top_k = static_cast<uint32_t>(config_.ffn.num_experts_per_tok);
    const uint32_t moe_inter = static_cast<uint32_t>(config_.ffn.moe_intermediate_size);
    const uint32_t shared_inter =
        static_cast<uint32_t>(config_.ffn.shared_expert_intermediate_size);
    const uint32_t group_cap = kernel::moe_group_count_upper_bound(rows, experts, top_k);
    const uint32_t row_cap = kernel::moe_group_row_capacity(rows, experts, top_k);
    const uint32_t tiles = kernel::moe_slot_tile_count(rows);

    Status st = models::direct_linear(moe_w.router, mixed_in, ws_router_logits_.data<float>(), true,
                                      rows, h, experts, linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }

    if (!(st = hip_check(
              hipMemsetAsync(moe_plan_.tile_counts, 0,
                             static_cast<std::size_t>(experts) * tiles * sizeof(uint32_t), stream_),
              "qwen4: zero moe tile_counts", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(
              kernel::launch_moe_router(ws_router_logits_.data<float>(), experts,
                                        moe_plan_.sel_expert, moe_plan_.sel_weight,
                                        moe_plan_.tile_counts, rows, experts, top_k,
                                        linear_ws_.error_word.data<uint32_t>(), stream_, nullptr),
              "qwen4: moe_router", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(
              kernel::launch_moe_slot_scan_split(
                  moe_plan_.tile_counts, moe_plan_.expert_row_begin, moe_plan_.tile_base,
                  moe_plan_.expert_group_begin, moe_plan_.group_expert, moe_plan_.group_rows,
                  moe_plan_.group_count, moe_plan_.row_token, nullptr, moe_plan_.hit_slot,
                  moe_plan_.hit_rows, moe_plan_.hit_base, moe_plan_.hit_count, moe_plan_.miss_slot,
                  moe_plan_.miss_rows, moe_plan_.miss_base, moe_plan_.miss_count,
                  moe_plan_.hit_expert_group_begin, moe_plan_.miss_expert_group_begin, rows,
                  experts, top_k, stream_),
              "qwen4: moe_scan", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(
              kernel::launch_moe_slot_scatter(moe_plan_.sel_expert, moe_plan_.tile_base,
                                              moe_plan_.expert_row_begin,
                                              moe_plan_.expert_group_begin, moe_plan_.row_token,
                                              moe_plan_.slot_row_of, rows, experts, top_k, stream_),
              "qwen4: moe_scatter", __FILE__, __LINE__))
             .ok()) {
        return st;
    }

    if (!(st = run_moe_grouped_proj(moe_w.gate_experts, mixed_in, h, true,
                                    ws_moe_gate_.data<bf16_t>(), moe_inter, rows, group_cap,
                                    row_cap))
             .ok() ||
        !(st = run_moe_grouped_proj(moe_w.up_experts, mixed_in, h, true, ws_moe_up_.data<bf16_t>(),
                                    moe_inter, rows, group_cap, row_cap))
             .ok() ||
        !(st = hip_check(kernel::launch_swiglu_bf16(ws_moe_gate_.data<bf16_t>(), moe_inter,
                                                    ws_moe_up_.data<bf16_t>(), moe_inter,
                                                    ws_moe_act_.data<bf16_t>(), moe_inter, row_cap,
                                                    moe_inter, stream_, false),
                         "qwen4: moe_swiglu", __FILE__, __LINE__))
             .ok() ||
        !(st = run_moe_grouped_proj(moe_w.down_experts, ws_moe_act_.data<bf16_t>(), moe_inter,
                                    false, ws_moe_down_.data<bf16_t>(), h, rows, group_cap,
                                    row_cap))
             .ok()) {
        return st;
    }

    const bf16_t* shared_out_ptr = nullptr;
    const float* shared_weight_ptr = nullptr;
    if (moe_w.shared_gate.rows != 0u && shared_inter != 0u) {
        if (!(st = models::direct_linear(moe_w.shared_gate, mixed_in,
                                         ws_shared_logit_.data<float>(), true, rows, h, 1u,
                                         linear_ws_, stream_))
                 .ok() ||
            !(st = hip_check(kernel::launch_sigmoid_f32(ws_shared_logit_.data<float>(), 1u,
                                                        ws_shared_weight_.data<float>(), 1u, rows,
                                                        1u, stream_),
                             "qwen4: shared_sigmoid", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(moe_w.shared_gate_proj, mixed_in,
                                         ws_shared_gate_.data<bf16_t>(), false, rows, h,
                                         shared_inter, linear_ws_, stream_))
                 .ok() ||
            !(st = models::direct_linear(moe_w.shared_up_proj, mixed_in,
                                         ws_shared_up_.data<bf16_t>(), false, rows, h, shared_inter,
                                         linear_ws_, stream_))
                 .ok() ||
            !(st = hip_check(kernel::launch_swiglu_bf16(ws_shared_gate_.data<bf16_t>(),
                                                        shared_inter, ws_shared_up_.data<bf16_t>(),
                                                        shared_inter, ws_shared_act_.data<bf16_t>(),
                                                        shared_inter, rows, shared_inter, stream_,
                                                        false),
                             "qwen4: shared_swiglu", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(moe_w.shared_down_proj, ws_shared_act_.data<bf16_t>(),
                                         ws_shared_out_.data<bf16_t>(), false, rows, shared_inter,
                                         h, linear_ws_, stream_))
                 .ok()) {
            return st;
        }
        shared_out_ptr = ws_shared_out_.data<bf16_t>();
        shared_weight_ptr = ws_shared_weight_.data<float>();
    }

    return hip_check(
        kernel::launch_moe_combine(moe_out, ws_moe_down_.data<bf16_t>(), moe_plan_.sel_weight,
                                   moe_plan_.slot_row_of, shared_out_ptr, shared_weight_ptr, rows,
                                   top_k, h, h, h, 1u, true, stream_),
        "qwen4: moe_combine", __FILE__, __LINE__);
}

Status Qwen4Runner::forward_step(const engine::StepBatch& batch, engine::StepOutput& output) {
    if (!initialized_) {
        return Status::invalid_state("qwen4: runner not initialized", __FILE__, __LINE__);
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    Status st = ensure_slot_states(batch);
    if (!st.ok()) {
        return st;
    }
    st = slots_.prepare_batch(batch, *kv_pool_, stream_);
    if (!st.ok()) {
        return st;
    }
    st = prepare_ple_embeddings(batch);
    if (!st.ok()) {
        return st;
    }

    const uint32_t rows = batch.total_tokens;
    const uint32_t num_outputs = batch.num_seqs;
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t hc = static_cast<uint32_t>(config_.hc_count);
    const uint32_t width = hc * h;
    const auto& w = weights();
    const uint32_t v = w.lm_head.rows;

    bool is_decode_only = batch.is_decode_only;
    if (!is_decode_only && batch.seq_offsets != nullptr) {
        is_decode_only = true;
        for (uint32_t s = 0u; s < batch.num_seqs; ++s) {
            if (batch.seq_offsets[s + 1u] - batch.seq_offsets[s] > 1u) {
                is_decode_only = false;
                break;
            }
        }
    }

    st = models::direct_embedding(w.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                  ws_emb_.data<bf16_t>(), rows, h, h,
                                  linear_ws_.error_word.data<uint32_t>(), stream_);
    if (!st.ok()) {
        return st;
    }

    kernel::RepeatStreamsArgs rep{};
    rep.input = ws_emb_.data<bf16_t>();
    rep.output = ws_hyper_a_.data<bf16_t>();
    rep.rows = rows;
    rep.hc = hc;
    rep.hidden = h;
    rep.input_stride = h;
    rep.output_stride = width;
    st = hip_check(kernel::launch_repeat_streams(rep, stream_), "qwen4: repeat_streams", __FILE__,
                   __LINE__);
    if (!st.ok()) {
        return st;
    }

    bf16_t* cur_hyper = ws_hyper_a_.data<bf16_t>();
    bf16_t* next_hyper = ws_hyper_b_.data<bf16_t>();

    for (uint32_t li = 0u; li < static_cast<uint32_t>(w.layers.size()); ++li) {
        const auto& lw = w.layers[li];
        const auto& ffn = w.ffn[li];

        if (lw.ple.present) {
            st = run_ple_layer(lw.ple, layer_ple_index_[li], cur_hyper, next_hyper, rows,
                               batch.num_seqs);
            if (!st.ok()) {
                return st;
            }
            std::swap(cur_hyper, next_hyper);
        }

        st = run_hyper_mix(lw.attn_hyper_connection, cur_hyper, ws_mixed_.data<bf16_t>(),
                           ws_hc_inject_.data<bf16_t>(), true, rows);
        if (!st.ok()) {
            return st;
        }

        if (lw.attention.is_gdn) {
            st = run_gdn_layer(lw.attention, layer_state_index_[li], ws_mixed_.data<bf16_t>(),
                               ws_sublayer_out_.data<bf16_t>(), rows, batch.num_seqs);
        } else {
            st = run_qsa_layer(lw.attention, layer_state_index_[li], ws_mixed_.data<bf16_t>(),
                               ws_sublayer_out_.data<bf16_t>(), rows, batch.num_seqs,
                               is_decode_only, true);
        }
        if (!st.ok()) {
            return st;
        }

        kernel::HyperApplyArgs apply_attn{};
        apply_attn.raw = cur_hyper;
        apply_attn.y = ws_sublayer_out_.data<bf16_t>();
        apply_attn.injection = ws_hc_inject_.data<bf16_t>();
        apply_attn.output = next_hyper;
        apply_attn.rows = rows;
        apply_attn.hc = hc;
        apply_attn.hidden = h;
        apply_attn.raw_stride = width;
        apply_attn.y_stride = h;
        apply_attn.injection_stride = hc;
        apply_attn.output_stride = width;
        st = hip_check(kernel::launch_hyper_apply(apply_attn, stream_), "qwen4: hyper_apply_attn",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        std::swap(cur_hyper, next_hyper);

        st = run_hyper_mix(lw.mlp_hyper_connection, cur_hyper, ws_mixed_.data<bf16_t>(),
                           ws_hc_inject_.data<bf16_t>(), true, rows);
        if (!st.ok()) {
            return st;
        }

        st = run_moe_layer(ffn, ws_mixed_.data<bf16_t>(), ws_sublayer_out_.data<bf16_t>(), rows);
        if (!st.ok()) {
            return st;
        }

        kernel::HyperApplyArgs apply_mlp{};
        apply_mlp.raw = cur_hyper;
        apply_mlp.y = ws_sublayer_out_.data<bf16_t>();
        apply_mlp.injection = ws_hc_inject_.data<bf16_t>();
        apply_mlp.output = next_hyper;
        apply_mlp.rows = rows;
        apply_mlp.hc = hc;
        apply_mlp.hidden = h;
        apply_mlp.raw_stride = width;
        apply_mlp.y_stride = h;
        apply_mlp.injection_stride = hc;
        apply_mlp.output_stride = width;
        st = hip_check(kernel::launch_hyper_apply(apply_mlp, stream_), "qwen4: hyper_apply_mlp",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        std::swap(cur_hyper, next_hyper);

        for (std::size_t t = 0u; t < tap_layers_.size() && t < tap_dsts_.size(); ++t) {
            if (tap_layers_[t] == li && tap_dsts_[t] != nullptr) {
                kernel::MeanStreamsArgs ma{};
                ma.input = cur_hyper;
                ma.output = tap_dsts_[t];
                ma.rows = rows;
                ma.hc = hc;
                ma.hidden = h;
                ma.input_stride = width;
                ma.output_stride = h;
                st = hip_check(kernel::launch_mean_streams_bf16(ma, stream_), "qwen4: hidden_tap",
                               __FILE__, __LINE__);
                if (!st.ok()) {
                    return st;
                }
            }
        }
    }

    if (has_mtp_) {
        st = hip_check(
            kernel::launch_output_gather(cur_hyper, width, ws_mtp_last_hyper_.data<bf16_t>(),
                                         width, slots_.device_batch_ctx(), num_outputs, width,
                                         runtime::ValueDType::BF16, stream_),
            "qwen4: gather_mtp_hyper", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
    }

    st = run_hyper_mix(w.mixer, cur_hyper, ws_mixed_.data<bf16_t>(), nullptr, false, rows);
    if (!st.ok()) {
        return st;
    }

    st = hip_check(
        kernel::launch_output_gather(ws_mixed_.data<bf16_t>(), h, ws_selected_.data<bf16_t>(), h,
                                     slots_.device_batch_ctx(), num_outputs, h,
                                     runtime::ValueDType::BF16, stream_),
        "qwen4: output_gather", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    st = models::direct_linear(w.lm_head, ws_selected_.data<bf16_t>(), ws_logits_.data<float>(),
                               true, num_outputs, h, v, linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }

    return models::direct_select_tokens(ws_logits_.data<float>(), num_outputs, v, v, batch, slots_,
                                        linear_ws_, output, stream_);
}

Status Qwen4Runner::draft_propose(const engine::StepBatch& batch, uint32_t num_draft_tokens,
                                  int32_t* out_draft_tokens_host) {
    if (!initialized_) {
        return Status::invalid_state("qwen4: runner not initialized", __FILE__, __LINE__);
    }
    if (!has_mtp_) {
        return Status::unsupported("qwen4: checkpoint has no MTP head", __FILE__, __LINE__);
    }
    if (batch.num_seqs == 0u || num_draft_tokens == 0u || out_draft_tokens_host == nullptr) {
        return Status::invalid_argument("qwen4: invalid draft_propose args", __FILE__, __LINE__);
    }

    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t hc = static_cast<uint32_t>(config_.hc_count);
    const uint32_t width = hc * h;
    const float eps = config_.rms_norm_eps != 0.0f ? config_.rms_norm_eps : 1e-6f;
    const auto& w = weights();
    const auto& mtp = w.mtp;
    const uint32_t v = w.lm_head.rows;
    const uint32_t num_seqs = batch.num_seqs;
    const uint32_t mtp_kv_layer = num_attn_layers_;

    std::vector<int32_t> cur_tokens(num_seqs);
    std::vector<uint32_t> cur_positions(num_seqs);
    std::vector<uint32_t> seq_offsets(num_seqs + 1u);
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const uint32_t end = batch.seq_offsets[s + 1u];
        cur_tokens[s] = batch.token_ids[end - 1u];
        cur_positions[s] = batch.positions[end - 1u] + 1u;
        seq_offsets[s] = s;
    }
    seq_offsets[num_seqs] = num_seqs;

    bf16_t* prev_hyper = ws_mtp_last_hyper_.data<bf16_t>();
    for (uint32_t step = 0u; step < num_draft_tokens; ++step) {
        engine::StepBatch step_batch{};
        step_batch.slot_ids = batch.slot_ids;
        step_batch.token_ids = cur_tokens.data();
        step_batch.positions = cur_positions.data();
        step_batch.seq_offsets = seq_offsets.data();
        step_batch.num_seqs = num_seqs;
        step_batch.total_tokens = num_seqs;
        step_batch.is_decode_only = true;
        step_batch.sampling = nullptr;

        Status st = slots_.prepare_batch(step_batch, *kv_pool_, stream_);
        if (!st.ok()) {
            return st;
        }
        st = models::direct_embedding(w.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                      ws_mtp_emb_.data<bf16_t>(), num_seqs, h, h,
                                      linear_ws_.error_word.data<uint32_t>(), stream_);
        if (!st.ok()) {
            return st;
        }
        if (!(st = hip_check(
                  kernel::launch_rmsnorm(ws_mtp_emb_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         mtp.pre_fc_norm_embedding.data(),
                                         kernel::RmsNormDataType::BF16,
                                         kernel::RmsNormWeightLayout::PER_FEATURE,
                                         kernel::RmsNormWeightMode::ONE_PLUS,
                                         ws_mtp_emb_norm_.data<bf16_t>(),
                                         kernel::RmsNormDataType::BF16, num_seqs, h, h, h, h, eps,
                                         stream_),
                  "qwen4: mtp_enorm", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(
                  kernel::launch_rmsnorm(prev_hyper, kernel::RmsNormDataType::BF16,
                                         mtp.pre_fc_norm_hidden.data(),
                                         kernel::RmsNormDataType::BF16,
                                         kernel::RmsNormWeightLayout::PER_FEATURE,
                                         kernel::RmsNormWeightMode::ONE_PLUS,
                                         ws_mtp_hid_norm_.data<bf16_t>(),
                                         kernel::RmsNormDataType::BF16, num_seqs, width, h, width,
                                         width, eps, stream_),
                  "qwen4: mtp_hnorm", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(mtp.fc_embedding, ws_mtp_emb_norm_.data<bf16_t>(),
                                         ws_mtp_emb_proj_.data<bf16_t>(), false, num_seqs, h, h,
                                         linear_ws_, stream_))
                 .ok()) {
            return st;
        }

        for (uint32_t stream_idx = 0u; stream_idx < hc; ++stream_idx) {
            st = models::direct_linear(mtp.fc_hidden,
                                       ws_mtp_hid_norm_.data<bf16_t>() + stream_idx * h,
                                       ws_mtp_hid_proj_.data<bf16_t>(), false, num_seqs, width, h,
                                       linear_ws_, stream_);
            if (!st.ok()) {
                return st;
            }
            st = hip_check(
                kernel::launch_residual_add_bf16(ws_mtp_emb_proj_.data<bf16_t>(), h,
                                                 ws_mtp_hid_proj_.data<bf16_t>(), h,
                                                 ws_mtp_stream_sum_.data<bf16_t>(), h, num_seqs, h,
                                                 stream_),
                "qwen4: mtp_stream_sum", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
            qwen4_copy_strided_bf16<<<dim3((h + 255u) / 256u, num_seqs), 256, 0, stream_>>>(
                ws_mtp_stream_sum_.data<bf16_t>(), h, 0u, ws_mtp_hyper_.data<bf16_t>(), width,
                stream_idx * h, num_seqs, h);
            st = hip_check(hipGetLastError(), "qwen4: mtp_copy_stream", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }
        }

        st = run_hyper_mix(mtp.layer.attn_hyper_connection, ws_mtp_hyper_.data<bf16_t>(),
                           ws_mixed_.data<bf16_t>(), ws_hc_inject_.data<bf16_t>(), true, num_seqs);
        if (!st.ok()) {
            return st;
        }
        st = run_qsa_layer(mtp.layer.attention, mtp_kv_layer, ws_mixed_.data<bf16_t>(),
                           ws_sublayer_out_.data<bf16_t>(), num_seqs, num_seqs, true, false);
        if (!st.ok()) {
            return st;
        }

        kernel::HyperApplyArgs apply_attn{};
        apply_attn.raw = ws_mtp_hyper_.data<bf16_t>();
        apply_attn.y = ws_sublayer_out_.data<bf16_t>();
        apply_attn.injection = ws_hc_inject_.data<bf16_t>();
        apply_attn.output = ws_hyper_b_.data<bf16_t>();
        apply_attn.rows = num_seqs;
        apply_attn.hc = hc;
        apply_attn.hidden = h;
        apply_attn.raw_stride = width;
        apply_attn.y_stride = h;
        apply_attn.injection_stride = hc;
        apply_attn.output_stride = width;
        st = hip_check(kernel::launch_hyper_apply(apply_attn, stream_), "qwen4: mtp_apply_attn",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        st = run_hyper_mix(mtp.layer.mlp_hyper_connection, ws_hyper_b_.data<bf16_t>(),
                           ws_mixed_.data<bf16_t>(), ws_hc_inject_.data<bf16_t>(), true, num_seqs);
        if (!st.ok()) {
            return st;
        }
        st = run_moe_layer(w.mtp_ffn, ws_mixed_.data<bf16_t>(), ws_sublayer_out_.data<bf16_t>(),
                           num_seqs);
        if (!st.ok()) {
            return st;
        }

        kernel::HyperApplyArgs apply_mlp{};
        apply_mlp.raw = ws_hyper_b_.data<bf16_t>();
        apply_mlp.y = ws_sublayer_out_.data<bf16_t>();
        apply_mlp.injection = ws_hc_inject_.data<bf16_t>();
        apply_mlp.output = ws_mtp_last_hyper_.data<bf16_t>();
        apply_mlp.rows = num_seqs;
        apply_mlp.hc = hc;
        apply_mlp.hidden = h;
        apply_mlp.raw_stride = width;
        apply_mlp.y_stride = h;
        apply_mlp.injection_stride = hc;
        apply_mlp.output_stride = width;
        st = hip_check(kernel::launch_hyper_apply(apply_mlp, stream_), "qwen4: mtp_apply_mlp",
                       __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        st = run_hyper_mix(mtp.mixer, ws_mtp_last_hyper_.data<bf16_t>(), ws_selected_.data<bf16_t>(),
                           nullptr, false, num_seqs);
        if (!st.ok()) {
            return st;
        }
        st = models::direct_linear(w.lm_head, ws_selected_.data<bf16_t>(), ws_logits_.data<float>(),
                                   true, num_seqs, h, v, linear_ws_, stream_);
        if (!st.ok()) {
            return st;
        }

        std::vector<int32_t> step_toks(num_seqs, -1);
        engine::StepOutput step_out{};
        step_out.sampled_tokens_host = step_toks.data();
        st = models::direct_select_tokens(ws_logits_.data<float>(), num_seqs, v, v, step_batch,
                                          slots_, linear_ws_, step_out, stream_);
        if (!st.ok()) {
            return st;
        }
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            out_draft_tokens_host[static_cast<std::size_t>(s) * num_draft_tokens + step] =
                step_toks[s];
            cur_tokens[s] = step_toks[s];
            cur_positions[s] += 1u;
        }
        prev_hyper = ws_mtp_last_hyper_.data<bf16_t>();
    }
    return Status::make_ok();
}

Status Qwen4Runner::commit_or_rollback(const engine::CommitPlan& plan) {
    if (!initialized_ || !kv_pool_) {
        return Status::make_ok();
    }
    Status st = slots_.commit_or_rollback(plan, *kv_pool_);
    if (!st.ok()) {
        return st;
    }
    if (state_pool_ != nullptr && plan.slot_ids != nullptr && plan.new_seq_lengths != nullptr) {
        for (uint32_t s = 0u; s < plan.num_seqs; ++s) {
            if (plan.new_seq_lengths[s] == 0u) {
                const uint32_t slot = plan.slot_ids[s];
                if (state_pool_->is_allocated(slot)) {
                    st = state_pool_->release(slot);
                    if (!st.ok()) {
                        return st;
                    }
                }
                if (slot < ple_slot_tails_.size()) {
                    ple_slot_tails_[slot].clear();
                }
            }
        }
    }
    return Status::make_ok();
}

Status Qwen4Runner::export_slot_state(uint32_t slot_id, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (!initialized_ || state_pool_ == nullptr) {
        return Status::make_ok();
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    const uint64_t bytes = state_pool_->prefix_cache_export_bytes();
    out_blob.resize(static_cast<std::size_t>(bytes));
    if (bytes == 0u) {
        return Status::make_ok();
    }
    Status st = state_pool_->export_slot_to_host(slot_id, out_blob.data(), out_blob.size(),
                                                 stream_);
    if (!st.ok()) {
        return st;
    }
    return hip_check(hipStreamSynchronize(stream_), "qwen4: export sync", __FILE__, __LINE__);
}

Status Qwen4Runner::import_slot_state(uint32_t slot_id, std::span<const uint8_t> blob) {
    if (!initialized_ || state_pool_ == nullptr || blob.empty()) {
        return Status::make_ok();
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    if (!state_pool_->is_allocated(slot_id)) {
        Status st = state_pool_->allocate(slot_id);
        if (!st.ok()) {
            return st;
        }
    }
    Status st = state_pool_->import_slot_from_host(slot_id, blob.data(), blob.size(), stream_);
    if (!st.ok()) {
        return st;
    }
    return hip_check(hipStreamSynchronize(stream_), "qwen4: import sync", __FILE__, __LINE__);
}

Status register_qwen4_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("qwen4")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg{};
    reg.key = "qwen4";
    reg.dir_matcher = [](const std::string& model_dir) {
        auto cls = models::classify_model_dir(model_dir);
        return cls.ok() && cls.value().architecture == models::ModelArchitecture::Qwen4;
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto res = Qwen4Runner::open(cfg);
        if (!res.ok()) {
            return res.status();
        }
        return std::unique_ptr<engine::IModelRunner>(res.release().release());
    };
    return registry.register_model(std::move(reg));
}

}
