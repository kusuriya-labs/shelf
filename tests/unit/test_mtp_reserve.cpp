#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/qwen4/model/mtp_verify.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/kv_pages.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/core/runtime_tuning.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

using shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes;
using shelf::runtime::mtp::mtp_spec_rows;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static shelf::qwen_hybrid::QwenHybridConfig reference_config() {
    shelf::qwen_hybrid::QwenHybridConfig config;
    config.vocab_size = 248320;
    config.hidden_size = 2560;
    config.num_hidden_layers = 48;
    config.full_attention_interval = 4;
    config.linear_num_key_heads = 16;
    config.linear_num_value_heads = 48;
    config.linear_key_head_dim = 128;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;
    config.num_key_value_heads = 2;
    config.attention_head_dim = 256;
    return config;
}

int main() {
    {
        const auto saved = shelf::core::process_runtime_tuning();
        auto tuning = saved;
        tuning.mtp_fused_verify = true;
        shelf::core::set_process_runtime_tuning(tuning);
        check(!shelf::runtime::mtp::mtp_fused_verify_enabled_for_target(true),
              "host experts override explicit fused verify");
        check(shelf::runtime::mtp::mtp_fused_verify_enabled_for_target(false),
              "resident experts retain explicit fused verify");
        tuning.mtp_fused_verify = false;
        shelf::core::set_process_runtime_tuning(tuning);
        check(!shelf::runtime::mtp::mtp_fused_verify_enabled_for_target(true),
              "host experts keep serial verify when fusion is disabled");
        check(!shelf::runtime::mtp::mtp_fused_verify_enabled_for_target(false),
              "resident experts honor disabled fused verify");
        shelf::core::set_process_runtime_tuning(saved);
    }
    using shelf::runtime::mtp::AsyncVerifyProfile;
    {
        int shutdowns = 0;
        int replaced = 0;
        const auto release = [](void* counter) noexcept {
            ++*static_cast<int*>(counter);
            return shelf::Status::make_ok();
        };
        {
            shelf::runtime::Executor source;
            source.mcu_mtp_runtime = &shutdowns;
            source.config.destroy_mcu_mtp = release;
            shelf::runtime::Executor moved(std::move(source));
            check(source.mcu_mtp_runtime == nullptr, "MCU move clears source");
            shelf::runtime::Executor destination;
            destination.mcu_mtp_runtime = &replaced;
            destination.config.destroy_mcu_mtp = release;
            destination = std::move(moved);
            check(replaced == 1 && moved.mcu_mtp_runtime == nullptr,
                  "MCU move assignment releases previous runtime");
            check(executor_shutdown(source).ok() && executor_shutdown(moved).ok() && shutdowns == 0,
                  "moved-from executors leave live MCU runtime alone");
            check(executor_shutdown(destination).ok() && shutdowns == 1,
                  "MCU runtime released by final owner");
        }
        check(shutdowns == 1 && replaced == 1, "MCU shutdown is idempotent");
    }
    check(mtp_spec_rows(1u, 4u) == 5u, "one slot reserves one verify round");
    check(mtp_spec_rows(3u, 7u) == 24u, "every slot reserves its own verify round");
    check(mtp_spec_rows(0u, 4u) == 0u, "no slots reserve nothing");

    check(mtp_spec_rows(1, 2, 15) == 16u, "single hybrid grows past the neural depth");
    check(mtp_spec_rows(8, 2, 15) == 24u, "copies share the batch row budget");
    check(mtp_spec_rows(0, 2, 15) == 0u, "empty hybrid batch");

    const auto full = reference_config();
    const auto draft_geometry = shelf::qwen_hybrid::make_mtp_draft_geometry(full);
    const auto gdn_full = shelf::qwen35::make_qwen35_gdn_state_layout(full);
    const auto gdn_local = shelf::qwen35::make_qwen35_gdn_state_layout_local(
        full, 36u, 8u, 24u);

    const std::size_t rows = 5u;
    const std::size_t history = rows * gdn_full.num_gdn_states *
        gdn_full.conv_history_stride * gdn_full.conv_history * sizeof(shelf::bf16_t);
    const std::size_t vdim =
        static_cast<std::size_t>(gdn_full.num_v_heads) * gdn_full.head_v;
    const std::size_t qkdim =
        static_cast<std::size_t>(gdn_full.num_v_heads) * gdn_full.head_k;
    const std::size_t compact = gdn_full.num_gdn_states * rows *
        (vdim + qkdim + gdn_full.num_v_heads) * sizeof(float);
    check(mtp_batch_rank_state_reserve_bytes(gdn_full, static_cast<std::uint32_t>(rows)) ==
              history + compact,
          "batch rank state covers the history and compact log without snapshot copy");

    const std::size_t small = mtp_batch_rank_state_reserve_bytes(gdn_full, 5u);
    const std::size_t prefill_rows = mtp_batch_rank_state_reserve_bytes(gdn_full, 512u);
    check(small < prefill_rows,
          "batch rank state follows the verify rows, not the prefill row limit");

    check(mtp_batch_rank_state_reserve_bytes(gdn_local, 5u) < small,
          "a tp rank reserves its local gdn geometry");

    check(mtp_batch_rank_state_reserve_bytes(gdn_full, 0u) == 0u,
          "no verify rows reserve nothing");

    shelf::runtime::mtp::MtpDrafterConfig options;
    options.num_drafts = 4u;
    options.max_seq_len = 524288u;
    options.page_tokens = 16u;
    options.max_batch_rows = 512u;
    options.kv_dtype = shelf::kernel::KVCacheDType::FP8_E4M3;

    const std::size_t drafter_full = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, options, 640u, 0u, true, {}, &gdn_full);
    const std::size_t drafter_local = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, options, 640u, 0u, true, {}, &gdn_local);
    check(drafter_local < drafter_full,
          "a tp rank reserves its local target gdn snapshot");

    shelf::weights::Exl3LinearShape mtp_shape;
    mtp_shape.max_k = 2560u;
    mtp_shape.max_out_features = 6144u;
    mtp_shape.max_dense_bytes = 2560u * 6144u * 2u;
    const std::size_t drafter_shaped = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, options, 640u, 0u, true, mtp_shape, &gdn_local);
    check(drafter_shaped < drafter_local,
          "the drafter reserves its own exl3 staging planes, not the generic bound");

    {
        shelf::qwen_hybrid::QwenHybridConfig q4;
        q4.vocab_size = 248320;
        q4.hidden_size = 2048;
        q4.num_hidden_layers = 40;
        q4.full_attention_interval = 4;
        q4.linear_num_key_heads = 16;
        q4.linear_num_value_heads = 32;
        q4.linear_key_head_dim = 128;
        q4.linear_value_head_dim = 128;
        q4.linear_conv_kernel_dim = 4;
        q4.num_attention_heads = 16;
        q4.num_key_value_heads = 2;
        q4.attention_head_dim = 256;
        const auto q4_geometry = shelf::qwen_hybrid::make_mtp_draft_geometry(q4);

        shelf::runtime::mtp::MtpDrafterConfig shared_opts;
        shared_opts.num_drafts = 4u;
        shared_opts.max_seq_len = 524288u;
        shared_opts.page_tokens = 16u;
        shared_opts.max_batch_rows = 512u;
        shared_opts.kv_dtype = shelf::kernel::KVCacheDType::BF16;
        shared_opts.window_tokens = 0u;
        shared_opts.sink_tokens = 64u;

        constexpr std::uint32_t kRequests = 4u;
        constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;
        constexpr std::size_t kMiB = 1024ull * 1024ull;

        const std::size_t shared_full =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        check(shared_full > 4ull * kGiB,
              "window=0 reserves full max_seq_len KV across all concurrent slots (>4 GiB)");

        shared_opts.window_tokens = 4096u;
        const std::size_t shared_windowed =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        check(shared_windowed < shared_full,
              "window=4096 reduces shared drafter reserve below full max_seq_len");
        check(shared_full - shared_windowed > 3ull * kGiB,
              "window=4096 saves over 3 GiB at 512K context c=4");

        const std::size_t page_bytes = shelf::state::PagedKVPool::page_bytes(
            16u, 1u, 2u, 256u, shelf::kernel::KVCacheDType::BF16);
        const std::uint32_t full_pages =
            shelf::runtime::kv_pages_for_context(524288u, 16u);
        const std::uint32_t ring_pages =
            ((64u + 4096u + 4u + 1u + 15u) / 16u) + 1u;
        const std::size_t expected_kv_saved =
            page_bytes * (static_cast<std::size_t>(full_pages) * kRequests -
                          static_cast<std::size_t>(ring_pages) * (kRequests + 1u));
        check(shared_full - shared_windowed == expected_kv_saved,
              "shared reserve difference matches exact full vs ring*(c+1) KV page delta");

        shared_opts.window_tokens = 0u;
        const std::size_t single_full =
            shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true);
        shared_opts.window_tokens = 4096u;
        const std::size_t single_windowed =
            shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true);
        check(single_full - single_windowed ==
                  page_bytes * (static_cast<std::size_t>(full_pages) - ring_pages),
              "single drafter reserve matches exact full vs ring KV page delta");

        for (auto dtype : {shelf::kernel::KVCacheDType::FP8_E4M3,
                           shelf::kernel::KVCacheDType::ROTG4}) {
            auto options = shared_opts;
            options.kv_dtype = dtype;
            const auto kv_bytes = shelf::state::PagedKVPool::page_bytes(
                16u, 1u, 2u, 256u, dtype);
            const auto overhead = [&](uint32_t pages) {
                return shelf::state::PagedKVPool::sink_overhead_bytes(pages, 16u, 1u, 2u, 256u, dtype);
            };
            const auto delta = (page_bytes - kv_bytes) * ring_pages;
            check(single_windowed + overhead(ring_pages) - shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                      q4_geometry, options, 512u, 0u, true) == delta,
                  "single compressed KV reserve follows physical ring layout");
            check(shared_windowed + overhead(ring_pages * (kRequests + 1u)) -
                      shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                      q4_geometry, options, 512u, 0u, true, {}, kRequests) == delta * (kRequests + 1u),
                  "shared compressed KV reserve includes reset ring");
        }
        shared_opts.max_seq_len = 2048u;
        shared_opts.window_tokens = 4096u;
        shared_opts.sink_tokens = 64u;
        const std::uint32_t small_logical =
            shelf::runtime::kv_pages_for_context(2048u, 16u);
        const std::size_t clamped_single =
            shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true);
        shared_opts.window_tokens = 0u;
        const std::size_t unwindowed_small =
            shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true);
        check(clamped_single == unwindowed_small,
              "single drafter clamps ring_pages to logical pages when window+sink > max_seq_len");

        shared_opts.window_tokens = 4096u;
        const std::size_t clamped_shared =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        shared_opts.window_tokens = 0u;
        const std::size_t unwindowed_shared_small =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        check(clamped_shared == unwindowed_shared_small + page_bytes * small_logical,
              "shared drafter clamps ring_pages to logical pages with ring_scale=c+1");

        shelf::runtime::mtp::MtpDrafterConfig zero_opts = shared_opts;
        zero_opts.max_seq_len = 0u;
        check(shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                  q4_geometry, zero_opts, 512u, 0u, true, {}, kRequests) == 0u,
              "max_seq_len=0 returns 0");
        check(shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                  q4_geometry, shared_opts, 512u, 0u, true, {}, 0u) == 0u,
              "max_requests=0 returns 0");

        shared_opts.max_seq_len = 524288u;
        shared_opts.window_tokens = 4096u;
        shared_opts.kv_dtype = shelf::kernel::KVCacheDType::BF16;
        const std::size_t bf16_windowed =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        shared_opts.kv_dtype = shelf::kernel::KVCacheDType::FP8_E4M3;
        const std::size_t fp8_windowed =
            shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                q4_geometry, shared_opts, 512u, 0u, true, {}, kRequests);
        check(fp8_windowed < bf16_windowed &&
                  bf16_windowed - fp8_windowed > 10ull * kMiB,
              "kv_dtype=FP8_E4M3 reduces windowed drafter KV footprint");

        shelf::models::MtpReserveRequest policy_req;
        policy_req.window_tokens = 4096u;
        policy_req.sink_tokens = 64u;
        shelf::runtime::MtpBatchReserveConfig tp_req;
        tp_req.window_tokens = 4096u;
        tp_req.sink_tokens = 64u;
        check(policy_req.window_tokens == 4096u && policy_req.sink_tokens == 64u &&
                  tp_req.window_tokens == 4096u && tp_req.sink_tokens == 64u,
              "reserve request structs preserve window_tokens and sink_tokens");

        shelf::runtime::mtp::MtpDrafterConfig single_opts;
        single_opts.num_drafts = 2u;
        single_opts.max_seq_len = 8192u;
        single_opts.page_tokens = 16u;
        single_opts.max_batch_rows = 512u;
        single_opts.window_tokens = 4096u;
        single_opts.sink_tokens = 64u;
        const auto q4_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(q4);
        const std::size_t base_reserve = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
            q4_geometry, single_opts, 512u, 0u, true, {}, &q4_gdn);
        const std::size_t wide_reserve = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
            q4_geometry, single_opts, 512u, 0u, true, {}, &q4_gdn, 8192u, true, 4ull * kMiB);
        check(wide_reserve > base_reserve + 4ull * kMiB,
              "single drafter reserve accounts for wide external hidden, emit_normed and extra spec buffers");

        const std::size_t shared_base = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
            q4_geometry, single_opts, 512u, 0u, true, {}, 4u);
        const std::size_t shared_wide = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
            q4_geometry, single_opts, 512u, 0u, true, {}, 4u, 8192u, true);
        check(shared_wide > shared_base,
              "shared drafter reserve accounts for wide external hidden and emit_normed");

        struct FakeQsaTpRankModel final : shelf::runtime::TpRankModel {
            shelf::runtime::ModelGeometry geom{};
            shelf::runtime::TensorParallelContext ctx{};
            shelf::runtime::KvGeometry kv{};
            shelf::state::GdnStatePoolLayout gdn{};
            shelf::scheduling::StopTokens stops{};
            shelf::runtime::mtp::MtpDraftGeometry draft{};
            shelf::weights::Exl3LinearShape shape{};
            bool per_rank = false;
            std::uint64_t host_bytes = 0u;
            std::uint64_t host_offload_expert_bytes() const override { return host_bytes; }

            const shelf::runtime::ModelGeometry& geometry() const override { return geom; }
            const shelf::runtime::TensorParallelContext& context() const override { return ctx; }
            const shelf::runtime::KvGeometry& kv_geometry() const override { return kv; }
            const shelf::state::GdnStatePoolLayout& gdn_layout() const override { return gdn; }
            const shelf::scheduling::StopTokens& stop_tokens() const override { return stops; }
            std::uint64_t weight_bytes() const override { return 0u; }
            std::size_t token_row_ffn_size() const override { return 512u; }
            bool uses_exl3_linear() const override { return true; }
            shelf::weights::Exl3LinearShape mtp_exl3_linear_shape() const override {
                return shape;
            }
            shelf::runtime::mtp::MtpDraftGeometry mtp_draft_geometry() const override {
                return draft;
            }
            bool uses_qsa_state() const override { return true; }
            std::uint32_t normed_token_hidden_width() const override { return 8192u; }
            shelf::Result<shelf::runtime::ModelDefinition> build_model_definition(
                const shelf::runtime::ExecutorConfig&) const override {
                return shelf::Status::unsupported("unused", __FILE__, __LINE__);
            }
            bool mtp_uses_per_rank_input() const override { return per_rank; }
        };

        FakeQsaTpRankModel unsplit_model;
        unsplit_model.ctx.tp_size = 2u;
        unsplit_model.ctx.local_key_value_heads = 1u;
        unsplit_model.draft = q4_geometry;
        unsplit_model.gdn = gdn_local;
        unsplit_model.shape.max_k = 2048u;
        unsplit_model.shape.max_out_features = 4096u;
        unsplit_model.shape.max_dense_bytes = 2048u * 4096u * 2u;
        unsplit_model.per_rank = false;

        shelf::runtime::MtpBatchReserveConfig tp_cfg;
        tp_cfg.enabled = true;
        tp_cfg.num_drafts = 2u;
        tp_cfg.max_seq_len = 524288u;
        tp_cfg.page_tokens = 16u;
        tp_cfg.max_batch_rows = 512u;
        tp_cfg.kv_dtype = shelf::kernel::KVCacheDType::BF16;
        tp_cfg.max_requests = 1u;

        const std::size_t unsplit_r0 = shelf::models::mtp_batch_reserve_bytes(
            unsplit_model, q4_geometry, tp_cfg, gdn_local, 0u);
        const std::size_t unsplit_r1 = shelf::models::mtp_batch_reserve_bytes(
            unsplit_model, q4_geometry, tp_cfg, gdn_local, 1u);
        check(unsplit_r1 > 0u && unsplit_r0 > unsplit_r1 + 512ull * kMiB,
              "unsplit qsa mtp tp reserve puts drafter on rank 0 only and full kv on rank 0");

        const auto saved = shelf::core::process_runtime_tuning();
        auto tuning = saved;
        tuning.mtp_fused_verify = true;
        shelf::core::set_process_runtime_tuning(tuning);
        unsplit_model.per_rank = true;
        const std::size_t split_r0 = shelf::models::mtp_batch_reserve_bytes(
            unsplit_model, q4_geometry, tp_cfg, gdn_local, 0u);
        const std::size_t split_r1 = shelf::models::mtp_batch_reserve_bytes(
            unsplit_model, q4_geometry, tp_cfg, gdn_local, 1u);
        check(split_r0 == split_r1 && unsplit_r0 > split_r0,
              "split qsa mtp tp reserve matches across ranks and uses local kv heads");
        unsplit_model.host_bytes = 4096u;
        const auto offloaded = shelf::models::mtp_batch_reserve_bytes(
            unsplit_model, q4_geometry, tp_cfg, gdn_local, 0u);
        const auto history = shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
            gdn_local, shelf::runtime::mtp::mtp_spec_rows(tp_cfg.max_requests, tp_cfg.num_drafts));
        check(history > 0u && split_r0 == offloaded + history,
              "resident QSA retains fused history while offloaded experts skip it");
        tuning.mtp_fused_verify = false;
        shelf::core::set_process_runtime_tuning(tuning);
        unsplit_model.host_bytes = 0u;
        check(shelf::models::mtp_batch_reserve_bytes(
                  unsplit_model, q4_geometry, tp_cfg, gdn_local, 0u) == offloaded,
              "explicit serial verify also omits QSA rank history");
        shelf::core::set_process_runtime_tuning(saved);
    }

    {
        shelf::qwen4::Qwen4TextConfig cfg;
        cfg.hidden_size = 2560u;
        cfg.num_hidden_layers = 48u;
        cfg.ffn.num_experts = 512u;
        cfg.ffn.num_experts_per_tok = 10u;
        const auto flash = shelf::qwen4::mtp_async_verify_profile(cfg);
        check(flash == AsyncVerifyProfile::FlashNext, "Flash-Next geometry");
        cfg.ffn.num_experts_per_tok = 8u;
        check(shelf::qwen4::mtp_async_verify_profile(cfg) == AsyncVerifyProfile::Extended,
              "different routing keeps extended defaults");
        cfg.hidden_size = 2048u;
        cfg.num_hidden_layers = 40u;
        cfg.ffn.num_experts = 256u;
        const auto qwen4 = shelf::qwen4::mtp_async_verify_profile(cfg);
        check(qwen4 == AsyncVerifyProfile::Extended, "Qwen4-35B geometry");
    }

    {
        using shelf::kernel::KVCacheDType;
        using shelf::runtime::mtp::mtp_drafter_kv_dtype;
        ::unsetenv("SHELF_MTP_KV_DTYPE");
        check(mtp_drafter_kv_dtype(KVCacheDType::ROTG4) == KVCacheDType::FP8_E4M3,
              "rotg4 target defaults drafter KV to FP8_E4M3");
        check(mtp_drafter_kv_dtype(KVCacheDType::FP8_E4M3) == KVCacheDType::FP8_E4M3,
              "fp8 target preserves drafter FP8_E4M3");
        check(mtp_drafter_kv_dtype(KVCacheDType::BF16) == KVCacheDType::BF16,
              "bf16 target preserves drafter BF16");
        ::setenv("SHELF_MTP_KV_DTYPE", "bf16", 1);
        check(mtp_drafter_kv_dtype(KVCacheDType::ROTG4) == KVCacheDType::BF16,
              "env bf16 overrides drafter KV");
        ::setenv("SHELF_MTP_KV_DTYPE", "rotg4", 1);
        check(mtp_drafter_kv_dtype(KVCacheDType::ROTG4) == KVCacheDType::ROTG4,
              "env rotg4 overrides drafter KV");
        ::setenv("SHELF_MTP_KV_DTYPE", "fp8", 1);
        check(mtp_drafter_kv_dtype(KVCacheDType::BF16) == KVCacheDType::FP8_E4M3,
              "env fp8 overrides drafter KV");
        ::setenv("SHELF_MTP_KV_DTYPE", "invalid", 1);
        check(mtp_drafter_kv_dtype(KVCacheDType::BF16) == KVCacheDType::BF16 &&
                  mtp_drafter_kv_dtype(KVCacheDType::ROTG4) == KVCacheDType::FP8_E4M3,
              "unknown drafter dtype uses the target-dependent default");
        ::unsetenv("SHELF_MTP_KV_DTYPE");
    }

    {
        using shelf::runtime::mtp::mtp_sharded_head_screen_eligible;
        using shelf::runtime::mtp::mtp_sharded_head_screen_hot;
        check(shelf::kernel::head_screen_table_bytes(62080u, 2560u, shelf::kernel::HeadScreenMode::Bit3) == 62080000u,
              "aligned codes and scales fit the per-rank table reservation");
        check(mtp_sharded_head_screen_hot(32u, 62080u, 4u) == 8u,
              "4-way sharded head screen splits 32 hot blocks to 8 per rank");
        check(mtp_sharded_head_screen_hot(32u, 62080u, 1u) == 32u,
              "1-way sharded head screen keeps 32 hot blocks");
        check(mtp_sharded_head_screen_hot(0u, 62080u, 4u) == 0u,
              "zero hot blocks stays zero");
        check(mtp_sharded_head_screen_hot(1u, 62080u, 4u) == 1u,
              "positive global hot guarantees at least 1 hot block per rank");
        check(mtp_sharded_head_screen_hot(64u, 256u, 1u) == 2u,
              "hot blocks clamp to local vocab block count");
        check(mtp_sharded_head_screen_hot(32u, 64u, 4u) == 0u,
              "sub-block vocab disables hot blocks");
        check(mtp_sharded_head_screen_eligible(62080u, 248320u, 2560u, 6u, false, false),
              "Qwen3.8-Flash-Next 4-way 6-bit EXL3 lm_head is eligible");
        check(!mtp_sharded_head_screen_eligible(248320u, 248320u, 2560u, 6u, false, false),
              "unsharded vocab is not sharded-eligible");
        check(!mtp_sharded_head_screen_eligible(62000u, 248000u, 2560u, 6u, false, false),
              "unaligned local vocab is rejected");
        check(!mtp_sharded_head_screen_eligible(62080u, 248320u, 2500u, 6u, false, false),
              "unaligned hidden size is rejected");
        check(!mtp_sharded_head_screen_eligible(62080u, 248320u, 2560u, 4u, false, false),
              "non-6-bit EXL3 is rejected");
        check(!mtp_sharded_head_screen_eligible(62080u, 248320u, 2560u, 6u, true, false),
              "half-rate EXL3 is rejected");
        check(!mtp_sharded_head_screen_eligible(62080u, 248320u, 2560u, 6u, false, true),
              "mixed-rate EXL3 is rejected");
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mtp reserve ok\n");
    return 0;
}
