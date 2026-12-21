#include "support/model_executor.h"
#include "support/qwen35_tp_fixture.h"
#include <shelf/core/gpu/cleanup.h>
#include <shelf/models/qwen35/model/mtp_draft_geometry.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace shelf;

using ::shelf::kernel::KVCacheDType;
using ::shelf::qwen35::Qwen35LoadOptions;
using ::shelf::qwen35::Qwen35Model;
using ::shelf::qwen35::Qwen35ModelWeights;
using ::shelf::qwen35::Qwen35TextConfig;
using ::shelf::runtime::Executor;
using ::shelf::runtime::ExecutorConfig;
using ::shelf::runtime::PrefixCache;
using ::shelf::runtime::PrefixCacheConfig;
using ::shelf::runtime::PrefixHit;
using ::shelf::scheduling::SamplingConfig;
using ::shelf::runtime::mtp::MtpDraftSnapshot;
using ::shelf::runtime::mtp::MtpDrafter;
using ::shelf::runtime::mtp::MtpDrafterConfig;
using ::shelf::runtime::mtp::MtpDrafterInput;
using ::shelf::runtime::mtp::MtpPrefillBoundary;
using ::shelf::state::GdnStatePool;
using ::shelf::state::PagedKVPool;
using ::shelf::state::PagedSequenceState;
using ::shelf::state::SequenceSlotPool;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

uint32_t count_attention_layers(const Qwen35TextConfig& tc) {
    uint32_t n = 0;
    for (int lt : tc.layer_types) {
        if (lt == 1) ++n;
    }
    return n;
}

Result<gpu::Tensor> alloc_bf16_filled(gpu::GpuArena& arena,
                                      const std::vector<std::size_t>& shape,
                                      uint32_t seed,
                                      bool norm_one) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(uint16_t), 128);
    if (!view.ok()) return view.status();
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 0;) {
        if (i + 1 < shape.size()) strides[i] = strides[i + 1] * shape[i + 1];
    }
    auto t = gpu::Tensor::create<bf16_t>(view.release(), shape, strides);
    if (!t.ok()) return t.status();
    std::vector<uint16_t> host(count);
    for (std::size_t i = 0; i < count; ++i) {
        host[i] = norm_one
            ? static_cast<uint16_t>(0x3C00u)
            : static_cast<uint16_t>(0x3D40u + ((seed + static_cast<uint32_t>(i)) % 64u));
    }
    const hipError_t err = hipMemcpy(
        t.value().data<void>(), host.data(), count * sizeof(uint16_t),
        hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        return Status::hip_error("mtp test weight upload", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return t;
}

weights::MatrixWeight make_matrix(gpu::Tensor t, uint32_t rows, uint32_t cols) {
    weights::MatrixWeight w;
    w.bf16 = std::move(t);
    w.rows = rows;
    w.cols = cols;
    return w;
}

struct DraftHook final : runtime::TpBatchHook {
    hipStream_t peer_stream = nullptr;
    unsigned attached = 0;
    unsigned forwards = 0;

    Status attach_aux_executor(Executor& ex, uint32_t rank) override {
        check(rank == attached++, "補助 executor の rank");
        check(ex.is_tp_active(), "各行数に分割実行計画がある");
        if (ex.direct_only) {
            check(ex.config.direct_forward.plan_spec.tp_has_vocab_argmax,
                  "TP の加算と TP の語彙 argmax が計画にある");
        } else {
            for (const auto& schedule : ex.tp_schedules) {
                bool tp = false, tp_argmax = false;
                for (const auto& seg : schedule.segments) {
                    tp |= seg.barrier_after == runtime::TpBarrierKind::SumHidden;
                    tp_argmax |= seg.argmax_dispatch != UINT32_MAX;
                }
                check(tp && tp_argmax, "TP の加算と TP の語彙 argmax が計画にある");
            }
        }
        return Status::make_ok();
    }

    Result<runtime::BatchExecutionOutput> on_execute_aux(
        const scheduling::ScheduledBatch& batch, std::span<const runtime::TpAuxRank> ranks,
        const runtime::ExecuteBatchOptions*) override {
        check(ranks.size() == 2, "両 rank が draft を実行する");
        check(hipStreamQuery(peer_stream) == hipSuccess, "peer のマスク転送が完了した");
        for (const auto& rank : ranks) {
            auto& ex = *rank.executor;
            uint8_t mask = 0;
            check(hipMemcpy(&mask, ex.input_mask.data<void>(), 1, hipMemcpyDeviceToHost)
                      == hipSuccess && mask == 1, "窓マスクの先頭ブロック");
            if (forwards == 0) {
                auto* hidden = ex.normed_token_hidden.data<uint16_t>();
                const size_t row_bytes = ex.normed_token_hidden.dim(1) * sizeof(uint16_t);
                check(hipMemset(hidden, 0, row_bytes) == hipSuccess &&
                      hipMemset(hidden + ex.normed_token_hidden.dim(1), 3, row_bytes)
                          == hipSuccess, "行ごとに異なる hidden を設定");
            } else {
                uint16_t first = 0;
                check(hipMemcpy(&first, ex.input_hidden.data<void>(), sizeof(first),
                                hipMemcpyDeviceToHost) == hipSuccess && first == 0x0303,
                      "次の深さが prefix 最終行の hidden を使う");
            }
            rank.sequences.front()->position += batch.num_tokens;
        }
        ++forwards;
        runtime::BatchExecutionOutput out;
        out.sampled_tokens = ranks.front().executor->sampled_tokens;
        check(hipMemset(out.sampled_tokens.data<void>(), 0, sizeof(int32_t)) == hipSuccess,
              "サンプルを設定");
        return out;
    }

    Status on_sequence_created(const PagedSequenceState&) override { return Status::make_ok(); }
    Status on_sequence_released(const PagedSequenceState&) override { return Status::make_ok(); }
    Result<runtime::BatchExecutionOutput> on_execute(const scheduling::ScheduledBatch&) override {
        return Status::invalid_state("unexpected target forward", __FILE__, __LINE__);
    }
    Result<runtime::BatchExecutionOutput> on_execute(const scheduling::ScheduledBatch& batch,
        const runtime::ExecuteBatchOptions*) override { return on_execute(batch); }
};

static Status dummy_split_draft_tp_run(
    void*, execution::HostExecutionContext&, hipStream_t, runtime::TpBarrierHook*, int) {
    return Status::make_ok();
}

void check_split_draft(MtpDrafterInput input, MtpDrafterConfig cfg,
                       GdnStatePool& pool, gpu::GpuArena& arena, hipStream_t stream) {
    input.wide_hidden = true;
    cfg.max_batch_rows = 4;
    cfg.max_seq_len = 64;
    cfg.window_tokens = 4;
    cfg.sink_tokens = 0;
    if (input.direct_forward.active()) {
        input.direct_forward.plan_spec.external_input_count = 3u;
        input.direct_forward.plan_spec.tp_has_vocab_argmax = true;
        input.direct_forward.run_tp = &dummy_split_draft_tp_run;
    } else {
        auto& graph = input.lowered.graph;
        graph.external_inputs.push_back(graph.alloc_value(4, runtime::ValueDType::U8));
        for (auto& node : input.lowered.graph.nodes) {
            if (node.debug_name == "final_norm") node.tp_combine = 1;
            if (node.debug_name == "logits") {
                node.tp_combine = 1;
                node.tp_combine_local_cols = input.geometry.vocab_size / 2;
            }
        }
    }
    runtime::TensorParallelContext contexts[2];
    Executor targets[2];
    for (unsigned r = 0; r < 2; ++r) {
        contexts[r].tp_size = 2;
        contexts[r].tp_rank = r;
        contexts[r].local_gdn_key_heads = 1;
        targets[r].config.tp = &contexts[r];
    }
    DraftHook hook;
    if (hipStreamCreateWithFlags(&hook.peer_stream, hipStreamNonBlocking) != hipSuccess) {
        check(false, "peer stream の作成");
        return;
    }
    std::vector<runtime::mtp::MtpGdnRankBinding> ranks{
        {&pool, &arena, hook.peer_stream, 0, &targets[1], &input, 0u, 1u}};
    auto cli = runtime::mtp::create_mtp_drafter(input, &targets[0], pool, arena, stream,
                                                cfg, &ranks, &hook);
    check(cli.ok(), "単発の分割 drafter を作成 " + cli.status().message());
    if (cli.ok()) {
        auto& draft = *cli.value();
        check(draft.gdn_key_heads == 1, "GDN は rank 内の head 数を使う");
        draft.last_tokens = {1, 2};
        PagedSequenceState target_sequence;
        target_sequence.position = 2;
        auto plan = runtime::mtp::mtp_draft(draft, targets[0], target_sequence, 3, 4);
        check(plan.ok() && hook.forwards == 2 && hook.attached == 2,
              "2 行の prefix から 2 段の draft を実行 " + plan.status().message());
        check(runtime::mtp::mtp_drafter_reset_sequence(draft, stream).ok() &&
              draft.peers.size() == 1 && draft.peers.front().sequence->position == 0,
              "両 rank の sequence をリセット");
        check(runtime::mtp::mtp_drafter_shutdown(draft, stream).ok(), "単発の分割 drafter を解放");
    }
    hook.attached = 0;
    auto batch = runtime::mtp::create_mtp_spec_batch_context(
        targets[0], input, pool, arena, stream, cfg, 2u, &ranks, &hook);
    check(batch.ok() && hook.attached == 2, "共有 executor を各 rank に一つ作成 " +
          batch.status().message());
    if (batch.ok())
        check(runtime::mtp::shutdown_mtp_spec_batch_context(batch.value()).ok(),
              "共有 executor を解放");
    check(hipStreamDestroy(hook.peer_stream) == hipSuccess, "peer stream を解放");
}

std::vector<uint8_t> target_state_bytes(const PagedSequenceState& seq, const GdnStatePool& gdn,
                                        const PagedKVPool& kv, hipStream_t stream) {
    std::vector<uint8_t> bytes;
    check(hipStreamSynchronize(stream) == hipSuccess, "target state synchronized");
    auto append = [&](const void* device, std::size_t count) {
        const auto offset = bytes.size();
        bytes.resize(offset + count);
        check(hipMemcpy(bytes.data() + offset, device, count, hipMemcpyDeviceToHost) == hipSuccess,
              "read target state");
    };
    const auto view = gdn.device_view();
    append(view.conv_base + seq.slot * view.conv_slot_stride,
           view.conv_slot_stride * sizeof(*view.conv_base));
    append(view.recurrent_base + seq.slot * view.recurrent_slot_stride,
           view.recurrent_slot_stride * sizeof(*view.recurrent_base));
    for (uint32_t layer = 0; layer < kv.num_attention_layers(); ++layer) {
        for (uint32_t begin = 0; begin < seq.position; begin += kv.page_tokens()) {
            const auto page = seq.block_table[begin / kv.page_tokens()];
            const auto rows = std::min(kv.page_tokens(), seq.position - begin);
            const auto size = static_cast<std::size_t>(rows) * kv.kv_heads() * kv.head_dim() * sizeof(bf16_t);
            append(kv.k_view(layer, page).data<void>(), size);
            append(kv.v_view(layer, page).data<void>(), size);
        }
    }
    return bytes;
}

struct BoundaryCtx {
    PrefixCache* cache = nullptr;
    PagedSequenceState* target_seq = nullptr;
    MtpDrafter* drafter = nullptr;
    const std::vector<int32_t>* prompt = nullptr;
    uint32_t target_pos = 0u;
    bool saved = false;
    MtpDraftSnapshot snapshot;
};

Status save_boundary_cb(void* opaque, uint32_t position, hipStream_t stream) {
    auto* ctx = static_cast<BoundaryCtx*>(opaque);
    if (ctx == nullptr || position != ctx->target_pos) return Status::make_ok();
    std::vector<uint32_t> tokens(position);
    for (uint32_t i = 0u; i < position; ++i) {
        tokens[i] = static_cast<uint32_t>((*ctx->prompt)[i]);
    }
    Status st = ctx->cache->save_input_boundary(
        *ctx->target_seq, tokens, position, stream, nullptr);
    if (!st.ok()) return st;
    auto snap = runtime::mtp::mtp_save_draft_snapshot(*ctx->drafter, position, stream);
    if (!snap.ok()) return snap.status();
    ctx->snapshot = snap.release();
    ctx->saved = true;
    return Status::make_ok();
}

Result<std::vector<int32_t>> decode_steps(
    MtpDrafter& drafter,
    Executor& executor,
    PagedSequenceState& seq,
    int32_t pending,
    uint32_t max_new_tokens) {
    std::vector<int32_t> out{pending};
    while (out.size() < max_new_tokens) {
        const uint32_t rem = max_new_tokens - static_cast<uint32_t>(out.size());
        auto step = runtime::mtp::mtp_spec_step(drafter, executor, seq, pending, rem);
        if (!step.ok()) return step.status();
        for (uint32_t i = 0u; i < step.value().emitted_count; ++i) {
            out.push_back(step.value().emitted[i]);
        }
        pending = step.value().pending_token;
        if (step.value().finished) break;
    }
    return out;
}

}  // namespace

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1) {
        std::printf("SKIP: mtp prefill 1tok test requires 1 GPU\n");
        return 77;
    }

    std::error_code ec;
    const fs::path dir =
        fs::temp_directory_path(ec) / ("qwen35_mtp_1tok_" + std::to_string(::getpid()));
    fs::remove_all(dir, ec);
    tp_fixture::FixtureShape shape;
    shape.linear_key_heads = 8u;
    const Status fixture = tp_fixture::build_fixture(dir, shape);
    if (!fixture.ok()) {
        std::printf("FAIL fixture: %s\n", fixture.message().c_str());
        fs::remove_all(dir, ec);
        return 1;
    }

    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL hipSetDevice\n");
        fs::remove_all(dir, ec);
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        fs::remove_all(dir, ec);
        return 1;
    }

    const uint32_t page_tokens = 16u;
    const uint32_t max_seq_len = 512u;
    const uint32_t max_batch_rows = 256u;
    const uint32_t max_scheduled_requests = 2u;

    auto arena_result = gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("FAIL arena: %s\n", arena_result.status().message().c_str());
        fs::remove_all(dir, ec);
        return 1;
    }
    gpu::GpuArena arena = arena_result.release();

    for (const uint32_t width : {4u, 16u, 32u}) {
        const uint32_t pinned = (16u + width - 1u) / width;
        MtpDrafter d;
        d.target_device = 0;
        d.max_seq_len = 256u;
        d.ring_pages = pinned + 2u;
        auto pool = PagedKVPool::create(arena, 16u, width, 1u, 2u, 256u, KVCacheDType::ROTG4);
        auto slots = SequenceSlotPool::create(arena, 2u, d.max_seq_len / width);
        auto gdn = GdnStatePool::create(arena, 2u, state::GdnStatePoolLayout{});
        check(pool.ok() && slots.ok() && gdn.ok(), "RotG4 snapshot pools");
        if (!pool.ok() || !slots.ok() || !gdn.ok()) continue;
        d.kv_pool = std::make_unique<PagedKVPool>(pool.release());
        d.slot_pool = std::make_unique<SequenceSlotPool>(slots.release());
        d.gdn_pool = std::make_unique<GdnStatePool>(gdn.release());
        d.initialized = true;
        auto& kv = *d.kv_pool;
        const auto reset = runtime::mtp::mtp_drafter_reset_sequence(d, stream);
        check(reset.ok(), "RotG4 ring reset: " + reset.message());
        if (reset.ok()) {
            const auto& ids = d.sequence->block_table;
            check(ids[d.ring_pages] == ids[pinned], "ring wraps after protected pages");
            const auto original_slot = kv.page_sink_slot(ids.front());
            const auto bytes = kv.sink_plane_bytes();
            std::vector<uint8_t> keys(bytes), values(bytes);
            for (std::size_t i = 0; i < bytes; ++i) {
                keys[i] = static_cast<uint8_t>(i * 17u + i / 256u);
                values[i] = static_cast<uint8_t>(keys[i] ^ 0x5au);
            }
            check(kv.load_sink(ids, keys, values, stream).ok(), "seed draft sink");
            d.sequence->position = 128u;
            auto saved = runtime::mtp::mtp_save_draft_snapshot(d, 128u, stream);
            check(saved.ok(), "save RotG4 snapshot: " + saved.status().message());
            if (saved.ok()) {
                const auto size = d.ring_pages * kv.bytes_per_page() + 2u * bytes;
                check(saved.value().payload_bytes() == size, "snapshot includes FP16 K/V once");
                runtime::mtp::MtpSnapshotCache cache;
                saved.value().key = 1u;
                cache.store(saved.value(), 1u, size - 1u);
                check(!cache.lookup(1u), "snapshot enforces sink byte budget");
                cache.store(saved.release(), 1u, size);
                const auto* snapshot = cache.lookup(1u);
                check(snapshot != nullptr, "exact snapshot budget");
                check(state::release_paged_sequence_state(*d.sequence, stream).ok(), "release draft ring");
                d.sequence.reset();
                auto held = kv.allocate();
                check(held.ok() && kv.ensure_sink_page(held.value(), stream).ok(), "occupy released slot");
                for (const auto* plane : {&kv.k_sink_pool(), &kv.v_sink_pool()})
                    check(hipMemsetAsync(plane->data<void>(), 0, plane->dim(0) * sizeof(uint16_t), stream) == hipSuccess,
                          "clear draft sinks");
                const auto fresh = runtime::mtp::mtp_drafter_reset_sequence(d, stream);
                check(fresh.ok() && kv.page_sink_slot(d.sequence->block_table.front()) != original_slot,
                      "new draft ring uses a different sink slot");
                if (fresh.ok() && snapshot) {
                    auto truncated = *snapshot;
                    truncated.ring_k[0].pop_back();
                    check(!runtime::mtp::mtp_restore_draft_snapshot(d, truncated, stream).ok(),
                          "reject incomplete draft sink");
                    std::vector<uint8_t> k(bytes), v(bytes);
                    check(runtime::mtp::mtp_restore_draft_snapshot(d, *snapshot, stream).ok() &&
                          d.sequence->position == 128u &&
                          kv.save_sink(d.sequence->block_table, k, v, stream).ok() &&
                          hipStreamSynchronize(stream) == hipSuccess && k == keys && v == values,
                          "restore draft sink bits after remapping");
                }
                if (held.ok()) check(kv.release(held.value()).ok(), "release temporary sink");
            }
        }
        check(runtime::mtp::mtp_drafter_shutdown(d, stream).ok(), "RotG4 ring shutdown");
    }

    Qwen35LoadOptions load_options;
    auto model_result = Qwen35Model::load_from_safetensors(
        dir.string(), arena, stream, load_options);
    if (!model_result.ok()) {
        std::printf("FAIL model load: %s\n", model_result.status().message().c_str());
        (void)arena.shutdown();
        fs::remove_all(dir, ec);
        return 1;
    }
    Qwen35Model model = model_result.release();
    const Qwen35TextConfig& tc = model.text_config();

    const uint32_t max_blocks = ceil_div_u32(max_seq_len + 1u, page_tokens) + 1u;
    const uint32_t kv_pages = max_blocks * 4u;

    auto seq_result = SequenceSlotPool::create(arena, max_scheduled_requests, max_blocks);
    check(seq_result.ok(), "seq pool create");
    SequenceSlotPool seq_pool = seq_result.release();

    auto gdn_layout = qwen35::make_qwen35_gdn_state_layout(tc);
    auto gdn_result = GdnStatePool::create(arena, max_scheduled_requests, gdn_layout);
    check(gdn_result.ok(), "gdn pool create");
    GdnStatePool gdn_pool = gdn_result.release();

    auto kv_result = PagedKVPool::create(
        arena, kv_pages, page_tokens, count_attention_layers(tc),
        static_cast<uint32_t>(tc.num_key_value_heads),
        static_cast<uint32_t>(tc.attention_head_dim), KVCacheDType::BF16);
    check(kv_result.ok(), "kv pool create");
    PagedKVPool kv_pool = kv_result.release();

    ExecutorConfig exec_config;
    exec_config.max_batch_rows = max_batch_rows;
    exec_config.max_scheduled_requests = max_scheduled_requests;
    exec_config.max_scheduled_output_rows = 8u;
    exec_config.emit_normed_token_hidden = true;
    exec_config.normed_token_hidden_width = static_cast<uint32_t>(tc.hidden_size);
    auto exec_result = shelf_test::create_model_executor(
        model, seq_pool, gdn_pool, kv_pool, arena, exec_config);
    check(exec_result.ok(), "executor create");
    Executor executor = exec_result.release();

    const uint32_t H = static_cast<uint32_t>(tc.hidden_size);
    const uint32_t I = static_cast<uint32_t>(tc.ffn.intermediate_size);
    const uint32_t Q = static_cast<uint32_t>(tc.num_attention_heads);
    const uint32_t KV = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t Hd = static_cast<uint32_t>(tc.attention_head_dim);

    Qwen35ModelWeights mtp_weights;
    mtp_weights.embed_tokens = model.weights().embed_tokens;
    mtp_weights.lm_head = model.weights().lm_head;
    mtp_weights.lm_head_tied = false;
    mtp_weights.mtp.present = true;

    bool weight_ok = true;
    auto alloc = [&](const std::vector<std::size_t>& shape, uint32_t seed,
                     bool norm_one) -> gpu::Tensor {
        auto r = alloc_bf16_filled(arena, shape, seed, norm_one);
        if (!r.ok()) {
            weight_ok = false;
            return gpu::Tensor{};
        }
        return r.release();
    };
    mtp_weights.mtp.fc = make_matrix(alloc({H, 2u * H}, 1u, false), H, 2u * H);
    mtp_weights.mtp.layer.attn_q_proj =
        make_matrix(alloc({2u * Q * Hd, H}, 2u, false), 2u * Q * Hd, H);
    mtp_weights.mtp.layer.attn_k_proj =
        make_matrix(alloc({KV * Hd, H}, 3u, false), KV * Hd, H);
    mtp_weights.mtp.layer.attn_v_proj =
        make_matrix(alloc({KV * Hd, H}, 4u, false), KV * Hd, H);
    mtp_weights.mtp.layer.attn_o_proj =
        make_matrix(alloc({H, Q * Hd}, 5u, false), H, Q * Hd);
    mtp_weights.mtp.layer.ffn.gate = make_matrix(alloc({I, H}, 6u, false), I, H);
    mtp_weights.mtp.layer.ffn.up = make_matrix(alloc({I, H}, 7u, false), I, H);
    mtp_weights.mtp.layer.ffn.down = make_matrix(alloc({H, I}, 8u, false), H, I);
    mtp_weights.mtp.pre_fc_norm_embedding_weight = alloc({H}, 9u, true);
    mtp_weights.mtp.pre_fc_norm_hidden_weight = alloc({H}, 10u, true);
    mtp_weights.mtp.final_norm_weight = alloc({H}, 11u, true);
    mtp_weights.mtp.layer.input_layernorm_weight = alloc({H}, 12u, true);
    mtp_weights.mtp.layer.post_attention_layernorm_weight = alloc({H}, 13u, true);
    mtp_weights.mtp.layer.attn_q_norm_weight = alloc({Hd}, 14u, true);
    mtp_weights.mtp.layer.attn_k_norm_weight = alloc({Hd}, 15u, true);
    check(weight_ok, "mtp weight alloc");

    auto direct_mtp = qwen35::build_qwen35_mtp_direct_forward(
        tc, mtp_weights, {}, &model.weights().lm_head, max_batch_rows, 4u);
    check(direct_mtp.ok(), "direct mtp build");
    auto built_mtp = direct_mtp.release();

    MtpDrafterConfig drafter_cfg;
    drafter_cfg.serial_verify = true;
    drafter_cfg.num_drafts = 2u;
    drafter_cfg.max_seq_len = max_seq_len;
    drafter_cfg.page_tokens = page_tokens;
    drafter_cfg.max_batch_rows = max_batch_rows;
    drafter_cfg.window_tokens = 256u;
    drafter_cfg.sink_tokens = 16u;
    drafter_cfg.kv_dtype = KVCacheDType::BF16;

    MtpDrafterInput drafter_input;
    drafter_input.geometry = shelf::qwen35::make_mtp_draft_geometry(tc);
    drafter_input.embed_tokens = &model.weights().embed_tokens;
    drafter_input.lowered.weights = std::move(built_mtp.weights);
    drafter_input.lowered.parameters = std::move(built_mtp.parameters);
    drafter_input.direct_forward = std::move(built_mtp.hooks);
    drafter_input.token_row_intermediate = I;
    drafter_input.hidden_width = H;
    drafter_input.wide_hidden = false;

    auto drafter_res = runtime::mtp::create_mtp_drafter(
        drafter_input, &executor, gdn_pool, arena, stream, drafter_cfg);
    check(drafter_res.ok(), "create mtp drafter");
    std::unique_ptr<MtpDrafter> drafter = drafter_res.release();

    PrefixCacheConfig prefix_cfg;
    prefix_cfg.capture_slots = max_scheduled_requests;
    auto bindings = runtime::make_prefix_state_bindings(executor);
    check(bindings.ok(), "prefix state bindings");
    auto cache_res = PrefixCache::create(arena, bindings.value(), prefix_cfg);
    check(cache_res.ok(), "prefix cache create");
    PrefixCache cache = cache_res.release();

    const SamplingConfig sampling{};

    {
        auto seq_res = state::create_paged_sequence_state(
            seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
        check(seq_res.ok(), "1tok seq create");
        PagedSequenceState seq = seq_res.release();
        check(runtime::mtp::mtp_drafter_reset_sequence(*drafter, stream).ok(),
              "1tok drafter reset");
        const int32_t single_prompt[1] = {7};
        auto pre = runtime::mtp::mtp_spec_prefill(
            *drafter, executor, seq, single_prompt, 1u, sampling);
        check(pre.ok(), "1-token prompt prefill ok: " + pre.status().message());
        if (pre.ok()) {
            auto gen = decode_steps(*drafter, executor, seq, pre.value().pending_token, 4u);
            check(gen.ok(), "1-token prompt decode ok: " + gen.status().message());
        }
        check(state::release_paged_sequence_state(seq, stream).ok(), "1tok seq release");
    }

    {
        std::vector<int32_t> prompt65(65u);
        for (uint32_t i = 0u; i < 65u; ++i) {
            prompt65[i] = static_cast<int32_t>((i * 19u + 3u) % 128u);
        }
        std::vector<int32_t> cold_tokens;
        std::vector<uint8_t> cold_target;
        MtpDraftSnapshot cold_draft;
        BoundaryCtx bctx;
        bctx.cache = &cache;
        bctx.drafter = drafter.get();
        bctx.prompt = &prompt65;
        bctx.target_pos = 64u;
        MtpPrefillBoundary boundary{&bctx, save_boundary_cb, [](void* opaque, uint32_t pos) {
            return pos == static_cast<BoundaryCtx*>(opaque)->target_pos;
        }};

        {
            auto seq_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(seq_res.ok(), "cold seq create");
            PagedSequenceState seq = seq_res.release();
            bctx.target_seq = &seq;
            check(runtime::mtp::mtp_drafter_reset_sequence(*drafter, stream).ok(),
                  "cold drafter reset");
            auto pre = runtime::mtp::mtp_spec_prefill(
                *drafter, executor, seq, prompt65.data(), 65u, sampling, nullptr,
                &boundary, 0u, 64u);
            check(pre.ok(), "cold 65-tok prefill ok: " + pre.status().message());
            check(bctx.saved, "cold prefill saved boundary at 64");
            if (pre.ok()) {
                cold_target = target_state_bytes(seq, gdn_pool, kv_pool, stream);
                auto snap = runtime::mtp::mtp_save_draft_snapshot(*drafter, 65u, stream);
                check(snap.ok(), "cold draft state");
                if (snap.ok()) cold_draft = snap.release();
                auto gen = decode_steps(
                    *drafter, executor, seq, pre.value().pending_token, 5u);
                check(gen.ok(), "cold decode ok: " + gen.status().message());
                if (gen.ok()) cold_tokens = gen.value();
            }
            check(state::release_paged_sequence_state(seq, stream).ok(),
                  "cold seq release");
        }

        {
            auto other = prompt65;
            other.back() = (other.back() + 1) % 128;
            auto result = state::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(result.ok(), "sibling sequence");
            auto seq = result.release();
            bctx.saved = false;
            bctx.target_seq = &seq;
            bctx.prompt = &other;
            check(runtime::mtp::mtp_drafter_reset_sequence(*drafter, stream).ok(), "sibling drafter reset");
            auto pre = runtime::mtp::mtp_spec_prefill(*drafter, executor, seq, other.data(), 65u,
                                                      sampling, nullptr, &boundary, 0u, 0u, 64u);
            check(pre.ok() && bctx.saved && bctx.snapshot.prefix_position == 64u &&
                      bctx.snapshot.mtp_position == 63u && bctx.snapshot.last_position == 63u &&
                      bctx.snapshot.last_tokens == std::vector<int32_t>{prompt65[63]} &&
                      !bctx.snapshot.hidden.empty(), "junction excludes first sibling token");
            check(state::release_paged_sequence_state(seq, stream).ok(), "sibling release");
            bctx.prompt = &prompt65;
        }

        {
            std::vector<uint32_t> lookup_tokens(65u);
            for (uint32_t i = 0u; i < 65u; ++i) {
                lookup_tokens[i] = static_cast<uint32_t>(prompt65[i]);
            }
            const PrefixHit hit = cache.lookup(lookup_tokens, 64u);
            check(hit.hit() && hit.state_position == 64u,
                  "prefix cache hits boundary 64");

            auto seq_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(seq_res.ok(), "warm seq create");
            PagedSequenceState seq = seq_res.release();
            check(cache.restore(hit.entry_id, seq, stream).ok(), "prefix restore");
            check(runtime::mtp::mtp_drafter_reset_sequence(*drafter, stream).ok(),
                  "warm drafter reset");
            check(runtime::mtp::mtp_restore_draft_snapshot(
                      *drafter, bctx.snapshot, stream)
                      .ok(),
                  "mtp snapshot restore");
            auto restored = runtime::mtp::mtp_save_draft_snapshot(*drafter, 64u, stream);
            check(restored.ok() && restored.value().mtp_position == 63u &&
                      restored.value().hidden == bctx.snapshot.hidden &&
                      restored.value().ring_k == bctx.snapshot.ring_k &&
                      restored.value().ring_v == bctx.snapshot.ring_v,
                  "junction draft hidden and full ring restore byte-for-byte");

            auto pre = runtime::mtp::mtp_spec_prefill(
                *drafter, executor, seq, prompt65.data(), 65u, sampling, nullptr,
                nullptr, 64u, 64u);
            check(pre.ok(), "warm 1-token tail prefill ok: " + pre.status().message());
            if (pre.ok()) {
                check(target_state_bytes(seq, gdn_pool, kv_pool, stream) == cold_target,
                      "restored suffix target KV and GDN match cold recomputation");
                auto warm = runtime::mtp::mtp_save_draft_snapshot(*drafter, 65u, stream);
                const std::size_t valid = 64u * tc.num_key_value_heads * Hd * sizeof(bf16_t);
                auto same_rows = [valid](const auto& a, const auto& b) {
                    return a.size() == 1u && b.size() == 1u && a[0].size() >= valid && b[0].size() >= valid &&
                           std::equal(a[0].begin(), a[0].begin() + valid, b[0].begin());
                };
                check(warm.ok() && warm.value().mtp_position == 64u && cold_draft.mtp_position == 64u &&
                          warm.value().hidden == cold_draft.hidden && warm.value().last_tokens == cold_draft.last_tokens &&
                          same_rows(warm.value().ring_k, cold_draft.ring_k) &&
                          same_rows(warm.value().ring_v, cold_draft.ring_v),
                      "suffix reseeds draft hidden and valid KV rows exactly");

                auto gen = decode_steps(
                    *drafter, executor, seq, pre.value().pending_token, 5u);
                check(gen.ok(), "warm decode ok: " + gen.status().message());
                if (gen.ok()) {
                    check(gen.value() == cold_tokens,
                          "warm 1-token tail matches cold greedy tokens");
                }
            }
            check(state::release_paged_sequence_state(seq, stream).ok(),
                  "warm seq release");
        }

        {
            auto seq_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(seq_res.ok(), "ckpt seq create");
            PagedSequenceState seq = seq_res.release();
            check(runtime::mtp::mtp_drafter_reset_sequence(*drafter, stream).ok(),
                  "ckpt drafter reset");
            auto pre = runtime::mtp::mtp_spec_prefill(
                *drafter, executor, seq, prompt65.data(), 65u, sampling, nullptr,
                nullptr, 0u, 1u);
            check(pre.ok(), "non-final 1-token checkpoint prefill ok: " +
                                pre.status().message());
            if (pre.ok()) {
                auto gen = decode_steps(
                    *drafter, executor, seq, pre.value().pending_token, 5u);
                check(gen.ok(), "ckpt decode ok: " + gen.status().message());
                if (gen.ok()) {
                    check(gen.value() == cold_tokens,
                          "non-final 1-token checkpoint matches cold greedy tokens");
                }
            }
            check(state::release_paged_sequence_state(seq, stream).ok(),
                  "ckpt seq release");
        }
    }

    {
        MtpDrafterConfig batch_cfg = drafter_cfg;
        batch_cfg.serial_verify = false;
        auto batch_res = runtime::mtp::create_mtp_spec_batch_context(
            executor, drafter_input, gdn_pool, arena, stream, batch_cfg, 2u);
        check(batch_res.ok(), "create budget batch context");
        if (batch_res.ok()) {
            runtime::mtp::MtpSpecBatchContext batch_ctx = batch_res.release();
            auto s0_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            auto s1_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(s0_res.ok() && s1_res.ok(), "budget batch seqs create");
            if (s0_res.ok() && s1_res.ok()) {
                PagedSequenceState s0 = s0_res.release();
                PagedSequenceState s1 = s1_res.release();
                std::vector<int32_t> p0 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
                std::vector<int32_t> p1 = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
                auto pre0 = runtime::mtp::mtp_spec_prefill(
                    *batch_ctx.drafters[0], executor, s0, p0.data(),
                    static_cast<uint32_t>(p0.size()), sampling);
                auto pre1 = runtime::mtp::mtp_spec_prefill(
                    *batch_ctx.drafters[1], executor, s1, p1.data(),
                    static_cast<uint32_t>(p1.size()), sampling);
                check(pre0.ok() && pre1.ok(), "budget batch prefills ok");
                if (pre0.ok() && pre1.ok()) {
                    int32_t pend0 = pre0.value().pending_token;
                    int32_t pend1 = pre1.value().pending_token;
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        std::array<runtime::mtp::MtpSpecBatchSlot, 2> slots{};
                        slots[0].drafter = batch_ctx.drafters[0].get();
                        slots[0].sequence = &s0;
                        slots[0].pending_token = pend0;
                        slots[0].num_drafts = 0u;
                        slots[0].use_slot_drafts = true;
                        slots[0].remaining_tokens = 16u;
                        slots[0].ignore_eos = true;
                        slots[1].drafter = batch_ctx.drafters[1].get();
                        slots[1].sequence = &s1;
                        slots[1].pending_token = pend1;
                        slots[1].num_drafts = 0u;
                        slots[1].use_slot_drafts = true;
                        slots[1].remaining_tokens = 16u;
                        slots[1].ignore_eos = true;
                        auto stepped = runtime::mtp::mtp_spec_step_batch(batch_ctx, slots);
                        check(stepped.ok(), "budget K=0 batched decode ok: " +
                                                stepped.status().message());
                        if (!stepped.ok()) break;
                        check(stepped.value().draft_forwards == 0u,
                              "budget K=0 runs zero draft forwards");
                        check(stepped.value().verify_chunks == 1u,
                              "budget K=0 batches decode into one forward");
                        check(stepped.value().slots[0].emitted_count == 1u &&
                                  stepped.value().slots[1].emitted_count == 1u,
                              "budget K=0 emits 1 token per slot");
                        pend0 = stepped.value().slots[0].pending_token;
                        pend1 = stepped.value().slots[1].pending_token;
                    }
                    check(batch_ctx.drafters[0]->kv_valid_from > 0u &&
                              batch_ctx.drafters[0]->needs_block_align,
                          "budget K=0 records kv_valid_from and block align flag");
                    auto& d = *batch_ctx.drafters[0];
                    auto snapshot = runtime::mtp::mtp_save_draft_snapshot(d, s0.position, stream);
                    check(snapshot.ok(), "save budget KV gap");
                    if (snapshot.ok()) {
                        const auto expected_from = d.kv_valid_from;
                        check(runtime::mtp::mtp_drafter_reset_sequence(d, stream).ok(),
                              "reset budget drafter");
                        check(runtime::mtp::mtp_restore_draft_snapshot(d, snapshot.value(), stream).ok() &&
                                  d.kv_valid_from == expected_from && d.needs_block_align && !d.sink_valid,
                              "restore budget KV gap");
                    }
                    runtime::mtp::MtpSpecBatchSlot slot{};
                    slot.drafter = &d;
                    slot.sequence = &s0;
                    slot.pending_token = pend0;
                    slot.remaining_tokens = 8u;
                    slot.use_slot_drafts = true;
                    slot.num_drafts = 1u;
                    slot.ignore_eos = true;
                    for (unsigned round = 0; round < 4u; ++round) {
                        const bool aligned = d.last_position % 4u == 0u;
                        auto resumed = runtime::mtp::mtp_spec_step_batch(batch_ctx, {&slot, 1u});
                        check(resumed.ok(), "budget resume: " + resumed.status().message());
                        if (!resumed.ok()) break;
                        check((resumed.value().draft_forwards != 0u) == aligned,
                              "budget resume follows four-token boundary");
                        if (aligned) break;
                        slot.pending_token = resumed.value().slots[0].pending_token;
                    }
                }
                check(state::release_paged_sequence_state(s0, stream).ok(), "budget s0 release");
                check(state::release_paged_sequence_state(s1, stream).ok(), "budget s1 release");
            }
            check(runtime::mtp::shutdown_mtp_spec_batch_context(batch_ctx).ok(),
                  "budget batch shutdown");
        }
    }

    {
        MtpDrafterConfig mix_cfg = drafter_cfg;
        mix_cfg.serial_verify = false;
        mix_cfg.kv_dtype = KVCacheDType::FP8_E4M3;
        mix_cfg.window_tokens = 128u;
        mix_cfg.sink_tokens = 16u;
        auto mix_res = runtime::mtp::create_mtp_spec_batch_context(
            executor, drafter_input, gdn_pool, arena, stream, mix_cfg, 2u);
        check(mix_res.ok(), "create mixed boundary fp8 batch context");
        if (mix_res.ok()) {
            runtime::mtp::MtpSpecBatchContext mix_ctx = mix_res.release();
            auto s0_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            auto s1_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(s0_res.ok() && s1_res.ok(), "mixed boundary seqs create");
            if (s0_res.ok() && s1_res.ok()) {
                PagedSequenceState s0 = s0_res.release();
                PagedSequenceState s1 = s1_res.release();
                std::vector<int32_t> p0 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
                std::vector<int32_t> p1 = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
                auto pre0 = runtime::mtp::mtp_spec_prefill(
                    *mix_ctx.drafters[0], executor, s0, p0.data(),
                    static_cast<uint32_t>(p0.size()), sampling);
                auto pre1 = runtime::mtp::mtp_spec_prefill(
                    *mix_ctx.drafters[1], executor, s1, p1.data(),
                    static_cast<uint32_t>(p1.size()), sampling);
                check(pre0.ok() && pre1.ok(), "mixed boundary fp8 prefills ok");
                if (pre0.ok() && pre1.ok()) {
                    std::array<runtime::mtp::MtpSpecBatchSlot, 2> slots{};
                    slots[0].drafter = mix_ctx.drafters[0].get();
                    slots[0].sequence = &s0;
                    slots[0].pending_token = pre0.value().pending_token;
                    slots[0].num_drafts = 2u;
                    slots[0].use_slot_drafts = true;
                    slots[0].remaining_tokens = 16u;
                    slots[0].ignore_eos = true;
                    slots[1].drafter = mix_ctx.drafters[1].get();
                    slots[1].sequence = &s1;
                    slots[1].pending_token = pre1.value().pending_token;
                    slots[1].num_drafts = 0u;
                    slots[1].use_slot_drafts = true;
                    slots[1].remaining_tokens = 16u;
                    slots[1].ignore_eos = true;
                    auto stepped = runtime::mtp::mtp_spec_step_batch(mix_ctx, slots);
                    check(stepped.ok(), "mixed boundary step ok: " + stepped.status().message());
                    if (stepped.ok()) {
                        check(stepped.value().verify_chunks == 1u,
                              "mixed boundary piggybacks decode_only into single verify chunk");
                        check(stepped.value().slots[0].emitted_count >= 1u &&
                                  stepped.value().slots[1].emitted_count == 1u,
                              "mixed boundary emits tokens for both speculative and decode_only slots");
                        check(mix_ctx.drafters[1]->kv_valid_from > 0u &&
                                  mix_ctx.drafters[1]->needs_block_align,
                              "mixed boundary decode_only slot records kv gap");
                    }
                    auto snap = runtime::mtp::mtp_save_draft_snapshot(
                        *mix_ctx.drafters[0], s0.position, stream);
                    check(snap.ok(), "fp8 drafter snapshot save ok");
                    if (snap.ok()) {
                        auto& saved = snap.value();
                        auto& draft = *mix_ctx.drafters[0];
                        const auto& table = draft.sequence->block_table;
                        bool sink_is_pinned = table.size() > draft.ring_pages;
                        for (size_t page = draft.ring_pages; page < table.size(); ++page) {
                            sink_is_pinned = sink_is_pinned && table[page] != table[0] &&
                                table[page] == table[1u + (page - 1u) % (draft.ring_pages - 1u)];
                        }
                        check(sink_is_pinned, "rolling KV pages preserve the sink page");
                        const size_t scale_bytes = page_tokens * tc.num_key_value_heads * sizeof(float);
                        const size_t page_bytes = page_tokens * tc.num_key_value_heads * Hd + scale_bytes;
                        check(saved.ring_k.front().size() == draft.ring_pages * page_bytes &&
                                  saved.ring_v.front().size() == draft.ring_pages * page_bytes,
                              "FP8 ring includes a scale per token and head");
                        for (auto& byte : saved.ring_k.front()) byte ^= 0x55;
                        for (auto& byte : saved.ring_v.front()) byte ^= 0xaa;
                        check(runtime::mtp::mtp_drafter_reset_sequence(
                                  *mix_ctx.drafters[0], stream).ok(),
                              "fp8 drafter reset ok");
                        check(runtime::mtp::mtp_restore_draft_snapshot(
                                  *mix_ctx.drafters[0], snap.value(), stream).ok(),
                              "fp8 drafter snapshot restore ok");
                        auto again = runtime::mtp::mtp_save_draft_snapshot(draft, s0.position, stream);
                        check(again.ok() && again.value().ring_k == saved.ring_k &&
                                  again.value().ring_v == saved.ring_v && again.value().hidden == saved.hidden,
                              "restored FP8 ring, scales and hidden rows match byte for byte");
                    }
                }
                check(state::release_paged_sequence_state(s0, stream).ok(), "mixed s0 release");
                check(state::release_paged_sequence_state(s1, stream).ok(), "mixed s1 release");
            }
            check(runtime::mtp::shutdown_mtp_spec_batch_context(mix_ctx).ok(),
                  "mixed boundary batch shutdown");
        }
    }

    {
        const auto layout = state::PleConvStatePoolLayout::make(1u, H);
        auto ple = state::PleConvStatePool::create(arena, max_scheduled_requests, layout);
        check(ple.ok(), "hybrid PLE pool");
        if (!ple.ok()) return 1;
        executor.ple_conv_state_pool = std::make_unique<state::PleConvStatePool>(ple.release());
        for (uint32_t slot = 0; slot < max_scheduled_requests; ++slot)
            check(executor.ple_conv_state_pool->initialize(slot, stream).ok(), "hybrid PLE init");
        MtpDrafterInput shared_input = drafter_input;
        shared_input.wide_hidden = true;
        MtpDrafterConfig hyb_cfg = drafter_cfg;
        hyb_cfg.serial_verify = false;
        hyb_cfg.num_drafts = 2u;
        hyb_cfg.copy_drafts = 15u;
        hyb_cfg.kv_dtype = KVCacheDType::FP8_E4M3;
        hyb_cfg.window_tokens = 128u;
        hyb_cfg.sink_tokens = 16u;
        auto run_pair = [&](bool enable_ngram, bool both_repeat,
                            std::vector<int32_t>& out0, std::vector<int32_t>& out1,
                            uint32_t& verify_chunks_sum, uint32_t& draft_forwards_sum) {
            auto ctx_res = runtime::mtp::create_mtp_spec_batch_context(
                executor, shared_input, gdn_pool, arena, stream, hyb_cfg, 2u);
            check(ctx_res.ok(), "hybrid multi-slot context create");
            if (!ctx_res.ok()) return;
            auto ctx = ctx_res.release();
            check(ctx.shared_draft != nullptr, "hybrid shared executor");
            auto s0_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            auto s1_res = state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_seq_len, stream);
            check(s0_res.ok() && s1_res.ok(), "hybrid multi-slot seqs");
            if (s0_res.ok() && s1_res.ok()) {
                auto s0 = s0_res.release();
                auto s1 = s1_res.release();
                std::vector<int32_t> p0 = {
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
                std::vector<int32_t> p1 = both_repeat
                    ? p0
                    : std::vector<int32_t>{
                        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
                auto pre0 = runtime::mtp::mtp_spec_prefill(
                    *ctx.drafters[0], executor, s0, p0.data(),
                    static_cast<uint32_t>(p0.size()), sampling);
                auto pre1 = runtime::mtp::mtp_spec_prefill(
                    *ctx.drafters[1], executor, s1, p1.data(),
                    static_cast<uint32_t>(p1.size()), sampling);
                check(pre0.ok() && pre1.ok(), "hybrid multi-slot prefill");
                if (pre0.ok() && pre1.ok()) {
                    int32_t pend0 = pre0.value().pending_token;
                    int32_t pend1 = pre1.value().pending_token;
                    runtime::OnlineNgramConfig ncfg{};
                    ncfg.enabled = enable_ngram;
                    runtime::OnlineNgramMatcher m0(ncfg), m1(ncfg);
                    if (enable_ngram) {
                        auto seed = [](runtime::OnlineNgramMatcher& matcher, int32_t pending, bool repeat) {
                            const std::array<int32_t, 9> prefix{1, 2, 3, 4, 5, 6, 7, 8, pending};
                            if (repeat) {
                                matcher.ingest_span(prefix);
                                matcher.ingest_span(std::array<int32_t, 4>{17, 18, 19, 20});
                            }
                            matcher.ingest_span(prefix);
                        };
                        seed(m0, pend0, both_repeat);
                        seed(m1, pend1, true);
                    }
                    out0.push_back(pend0);
                    out1.push_back(pend1);
                    for (uint32_t r = 0u; r < 3u; ++r) {
                        std::array<runtime::mtp::MtpSpecBatchSlot, 2> slots{};
                        slots[0].drafter = ctx.drafters[0].get();
                        slots[0].sequence = &s0;
                        slots[0].pending_token = pend0;
                        slots[0].num_drafts = 2u;
                        slots[0].use_slot_drafts = true;
                        slots[0].remaining_tokens = 16u;
                        slots[0].ignore_eos = true;
                        slots[0].matcher = enable_ngram ? &m0 : nullptr;
                        slots[1].drafter = ctx.drafters[1].get();
                        slots[1].sequence = &s1;
                        slots[1].pending_token = pend1;
                        slots[1].num_drafts = 2u;
                        slots[1].use_slot_drafts = true;
                        slots[1].remaining_tokens = 16u;
                        slots[1].ignore_eos = true;
                        slots[1].matcher = enable_ngram ? &m1 : nullptr;
                        const uint64_t h0 = m0.stats().hits;
                        const uint64_t h1 = m1.stats().hits;
                        auto stepped = runtime::mtp::mtp_spec_step_batch(ctx, slots);
                        check(stepped.ok(), "hybrid multi-slot step: " + stepped.status().message());
                        if (!stepped.ok()) break;
                        if (enable_ngram && r == 0u) {
                            check(m1.stats().hits == 1u, "second slot supplies a verified copy");
                            check(m0.stats().hits == static_cast<uint64_t>(both_repeat), "first slot match");
                            check(m1.stats().dflash_skipped == static_cast<uint64_t>(both_repeat),
                                  "skip only when every drafting slot matches");
                        }
                        verify_chunks_sum += stepped.value().verify_chunks;
                        draft_forwards_sum += stepped.value().draft_forwards;
                        if (enable_ngram && m0.stats().hits != h0)
                            m0.record_outcome(stepped.value().slots[0].num_accepted);
                        if (enable_ngram && m1.stats().hits != h1)
                            m1.record_outcome(stepped.value().slots[1].num_accepted);
                        for (uint32_t j = 0u; j < stepped.value().slots[0].emitted_count; ++j) {
                            const int32_t tok = stepped.value().slots[0].emitted[j];
                            out0.push_back(tok);
                            if (enable_ngram) m0.ingest(tok);
                        }
                        for (uint32_t j = 0u; j < stepped.value().slots[1].emitted_count; ++j) {
                            const int32_t tok = stepped.value().slots[1].emitted[j];
                            out1.push_back(tok);
                            if (enable_ngram) m1.ingest(tok);
                        }
                        pend0 = stepped.value().slots[0].pending_token;
                        pend1 = stepped.value().slots[1].pending_token;
                    }
                }
                check(state::release_paged_sequence_state(s0, stream).ok(), "hybrid s0 release");
                check(state::release_paged_sequence_state(s1, stream).ok(), "hybrid s1 release");
            }
            check(runtime::mtp::shutdown_mtp_spec_batch_context(ctx).ok(), "hybrid ctx shutdown");
        };
        std::vector<int32_t> ref0, ref1, ng0, ng1;
        uint32_t vc_ref = 0u, df_ref = 0u, vc_ng = 0u, df_ng = 0u;
        run_pair(false, false, ref0, ref1, vc_ref, df_ref);
        run_pair(true, false, ng0, ng1, vc_ng, df_ng);
        const std::size_t n0 = std::min(ref0.size(), ng0.size());
        const std::size_t n1 = std::min(ref1.size(), ng1.size());
        check(n0 >= 4u && n1 >= 4u &&
                  std::equal(ref0.begin(), ref0.begin() + static_cast<std::ptrdiff_t>(n0), ng0.begin()) &&
                  std::equal(ref1.begin(), ref1.begin() + static_cast<std::ptrdiff_t>(n1), ng1.begin()),
              "multi-slot hybrid ngram matches reference greedy tokens");
        check(vc_ng == 3u, "multi-slot hybrid ngram never splits verify chunk");

        std::vector<int32_t> bref0, bref1, bng0, bng1;
        uint32_t bvc_ref = 0u, bdf_ref = 0u, bvc_ng = 0u, bdf_ng = 0u;
        run_pair(false, true, bref0, bref1, bvc_ref, bdf_ref);
        run_pair(true, true, bng0, bng1, bvc_ng, bdf_ng);
        const std::size_t bn0 = std::min(bref0.size(), bng0.size());
        const std::size_t bn1 = std::min(bref1.size(), bng1.size());
        check(bn0 >= 4u && bn1 >= 4u &&
                  std::equal(bref0.begin(), bref0.begin() + static_cast<std::ptrdiff_t>(bn0), bng0.begin()) &&
                  std::equal(bref1.begin(), bref1.begin() + static_cast<std::ptrdiff_t>(bn1), bng1.begin()),
              "multi-slot all-skip hybrid ngram matches reference greedy tokens");
        check(bvc_ng == 3u, "multi-slot all-skip hybrid ngram never splits verify chunk");
        executor.ple_conv_state_pool.reset();
    }

    check(runtime::mtp::mtp_drafter_shutdown(*drafter, stream).ok(), "drafter shutdown");
    drafter.reset();
    check(cache.shutdown().ok(), "cache shutdown");
    check_split_draft(drafter_input, drafter_cfg, gdn_pool, arena, stream);
    check(runtime::executor_shutdown(executor).ok(), "executor shutdown");
    (void)hipStreamDestroy(stream);
    (void)arena.shutdown();
    fs::remove_all(dir, ec);

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mtp prefill 1tok ok\n");
    return 0;
}
