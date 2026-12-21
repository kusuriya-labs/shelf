#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/dflash2_footprint.h>
#include <shelf/kernels/optimized/linear/head_screen.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <string>

using ::shelf::runtime::DFlash2Config;
using shelf::runtime::DFlash2Footprint;
using shelf::runtime::dflash2_context_state_bytes;
using shelf::runtime::dflash2_draft_scratch_bytes;
using shelf::runtime::dflash2_prefill_rows;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static DFlash2Config dflash2_reference_config() {
    DFlash2Config config;
    config.vocab_size = 248320;
    config.hidden_size = 5120;
    config.intermediate_size = 17408;
    config.num_hidden_layers = 5;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    config.sliding_window = 2048;
    config.is_causal = true;
    config.block_size = 8;
    config.conv_group_size = 16;
    config.conv_kernel_size = 2;
    config.selector_rank = 256;
    config.selector_top_k = 16;
    config.num_target_layers = 64;
    config.target_layer_ids = {5, 19, 33, 47, 61};
    config.num_target_layer_ids = 5;
    return config;
}

static void test_chain_commit() {
    for (bool deferred : {false, true}) {
        float live = 0.314159f;
        float reference = live;
        for (uint32_t k = 1u; k <= 15u; ++k) {
            for (uint32_t accepted = 0u; accepted <= k; ++accepted) {
                const float anchor = live;
                const auto update = [=](float state, uint32_t row) {
                    return std::fma(state, 0.917f, 0.013f * static_cast<float>(row + k));
                };
                for (uint32_t i = 0; i <= accepted; ++i) reference = update(reference, i);
                if (!deferred)
                    for (uint32_t i = 0; i <= k; ++i) live = update(live, i);
                const auto commit = shelf::runtime::gdn_chain_commit(deferred, k, accepted);
                check(!deferred || !commit.restore_anchor, "deferred verify keeps its anchor");
                if (commit.restore_anchor) live = anchor;
                for (uint32_t i = 0; i < commit.replay_rows; ++i) live = update(live, i);
                check(std::bit_cast<uint32_t>(live) == std::bit_cast<uint32_t>(reference),
                      "chain commit reproduces the accepted prefix");
            }
        }
    }
}

int main() {
    using namespace shelf::kernel;
    constexpr uint32_t vocab = kHeadScreenMaxBlocks * 128u;
    check(head_screen_scratch_bytes(kHeadScreenMaxRows, vocab, 128, kHeadScreenMaxHot) > 0 &&
          head_screen_scratch_bytes(kHeadScreenMaxRows + 1, vocab, 128, kHeadScreenMaxHot) == 0 &&
          head_screen_scratch_bytes(kHeadScreenMaxRows, vocab + 128, 128, kHeadScreenMaxHot) == 0 &&
          head_screen_scratch_bytes(kHeadScreenMaxRows, vocab, 128, kHeadScreenMaxHot + 1) == 0,
          "head screen workspace at row, vocabulary and hot-block limits");
    for (const auto mode : {HeadScreenMode::Off, HeadScreenMode::Bit3}) {
        check(parse_head_screen_mode("", mode) == mode && parse_head_screen_mode("3bit ", mode) == mode,
              "empty or malformed head screen mode preserves caller fallback");
    }
    const auto deferred = shelf::runtime::gdn_chain_commit(true, 0, 0);
    const auto eager = shelf::runtime::gdn_chain_commit(false, 0, 0);
    check(!deferred.restore_anchor && deferred.replay_rows == 1 &&
          !eager.restore_anchor && eager.replay_rows == 0,
          "anchor-only round replays exactly once across verify and commit");
    test_chain_commit();
    using shelf::runtime::dflash2_batch_max_rows;
    check(dflash2_batch_max_rows(8, 3, 1, 1, 0, 15) == 16, "lone copy verify capacity");
    check(dflash2_batch_max_rows(8, 3, 8, 8, 0, 15) == 32, "shared verify capacity");
    check(dflash2_batch_max_rows(8, 3, 1, 1, 0, shelf::runtime::kDFlash2SpecMaxVerifyRows + 16u) ==
              shelf::runtime::kDFlash2SpecMaxVerifyRows,
          "copy verify capacity clamps to verify max");
    const DFlash2Config config = dflash2_reference_config();
    using shelf::runtime::dflash2_session_rows;
    check(dflash2_session_rows(8u, 7u) == 8u, "default chain capacity");
    check(dflash2_session_rows(8u, 3u, 0u) == 4u, "zero budget retains chain capacity");
    check(dflash2_session_rows(8u, 7u, 10u) == 10u, "tree budget increases verify rows");
    check(dflash2_session_rows(8u, 7u, 6u) == 8u, "tree capacity never shrinks chain");

    uint32_t rows = 0u;
    check(dflash2_prefill_rows(config, 1u, nullptr, rows) && rows == 256u,
          "serving defaults to 256 feature rows");
    check(dflash2_prefill_rows(config, 1u, "8", rows) && rows == 0u,
          "8 restores legacy feature rows");
    check(dflash2_prefill_rows(config, 1u, "256", rows) && rows == 256u,
          "256 explicitly enables feature rows");
    check(dflash2_prefill_rows(config, 2u, nullptr, rows) && rows == 256u,
          "tensor parallel defaults to 256 feature rows");
    check(dflash2_prefill_rows(config, 2u, "256", rows) && rows == 256u,
          "tensor parallel explicitly enables 256 feature rows");
    check(dflash2_prefill_rows(config, 2u, "8", rows) && rows == 0u,
          "tensor parallel honors legacy 8-row override");
    DFlash2Config unsupported = config;
    unsupported.sliding_window = 255u;
    check(dflash2_prefill_rows(unsupported, 1u, nullptr, rows) && rows == 0u,
          "small sliding window falls back");
    DFlash2Config wide = config;
    wide.block_size = 16u;
    check(dflash2_session_rows(16u, 15u) == 16u, "full verify fits one page");
    check(dflash2_prefill_rows(wide, 1u, nullptr, rows) && rows == 256u,
          "wide block defaults to 256 feature rows");
    check(dflash2_prefill_rows(wide, 1u, "16", rows) && rows == 0u,
          "wide block accepts native prefill capacity");
    for (const char* invalid : {"", "0", "9", "16", "257", "-1", " 8", "8x"}) {
        check(!dflash2_prefill_rows(config, 1u, invalid, rows), "invalid value is rejected");
    }

    shelf::weights::MatrixWeight head;
    head.encoding = shelf::weights::MatrixEncoding::Exl3;
    head.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    head.rows = config.vocab_size;
    head.k_padded = head.cols = config.hidden_size;
    head.exl3_ka = 6;
    const auto expected_screen_bytes = shelf::kernel::head_screen_table_bytes(
        head.rows, head.cols, shelf::kernel::default_head_screen_mode());
    check(shelf::runtime::dflash2_coarse_head_bytes(head) == expected_screen_bytes,
          "head screen bytes match configured mode");
    head.exl3_ka = 4;
    check(shelf::runtime::dflash2_coarse_head_bytes(head) == 0u,
          "unsupported trellis uses the full head");

    const std::size_t context = dflash2_context_state_bytes(config);
    check(context == 2u * 5u * 2048u * (8u * 128u) * sizeof(shelf::bf16_t),
          "context state bytes match the ring geometry");
    check(config.context_ring_bytes() == context,
          "context state bytes stay aligned to the config accessor");

    DFlash2Config rolling = config;
    rolling.prefix_tail_rows = 15u;
    const std::size_t tail_bytes = 2u * config.num_hidden_layers * 15u *
        config.attention_kv_rows() * sizeof(shelf::bf16_t);
    check(rolling.ring_capacity() == config.sliding_window + 15u &&
          dflash2_context_state_bytes(rolling) == context + tail_bytes,
          "rolling prefix retains a page tail beyond the attention window");

    const std::size_t scratch = dflash2_draft_scratch_bytes(config, 8u, 0u);
    check(scratch > 0u, "draft scratch is positive");
    check((scratch % 256u) == 0u, "draft scratch is alignment padded");
    const std::size_t scratch_bf16 = dflash2_draft_scratch_bytes(config, 8u, 0u, 0u, false, false);
    check(scratch > scratch_bf16, "quantized drafter adds linear workspace");
    const std::size_t linear_ws =
        ((2048u * config.tap_feature_size() + 255u) / 256u) * 256u +
        ((2048u * (config.tap_feature_size() / 128u) * sizeof(float) + 255u) / 256u) * 256u +
        ((2048u * config.intermediate_size * sizeof(float) + 255u) / 256u) * 256u;
    check(scratch - scratch_bf16 == linear_ws,
          "quantized drafter delta matches linear workspace");
    const std::size_t scratch_mul24 = dflash2_draft_scratch_bytes(config, 8u, 0u, 0u, true);
    const std::size_t logits_buffer =
        ((8u * config.vocab_size * sizeof(float) + 255u) / 256u) * 256u;
    check(scratch_mul24 - scratch == logits_buffer,
          "mul24 head adds exactly one logits buffer for the EXL3 accumulator");
    const std::size_t prefill_scratch = dflash2_draft_scratch_bytes(config, 8u, 0u, 256u);
    const std::size_t feature_delta = (256u - 8u) *
        (config.tap_feature_size() + 2u * config.hidden_size) * sizeof(shelf::bf16_t);
    check(prefill_scratch - scratch == feature_delta,
          "prefill scratch accounts for exactly the additional feature rows");
    const std::size_t batch_scratch = dflash2_draft_scratch_bytes(config, 32u, 0u);
    const std::size_t batch_prefill = dflash2_draft_scratch_bytes(config, 32u, 0u, 256u);
    check(batch_prefill - batch_scratch == (256u - 32u) *
              (config.tap_feature_size() + 2u * config.hidden_size) * sizeof(shelf::bf16_t),
          "prefill scratch accounts for the existing batched row capacity");
    check(dflash2_draft_scratch_bytes(config, 8u, 0u, 4096u) ==
              dflash2_draft_scratch_bytes(config, 8u, 0u, 2048u),
          "prefill scratch is capped to context capacity");

    DFlash2Config small_vocab = config;
    small_vocab.vocab_size = config.vocab_size / 2u;
    const std::size_t small_scratch = dflash2_draft_scratch_bytes(small_vocab, 8u, 0u);
    const std::size_t small_scratch_mul24 =
        dflash2_draft_scratch_bytes(small_vocab, 8u, 0u, 0u, true);
    const std::size_t logits_delta = 8u * (config.vocab_size - small_vocab.vocab_size) *
                                     sizeof(float);
    check(scratch > small_scratch, "draft scratch grows with the vocabulary");
    check(scratch - small_scratch >= logits_delta,
          "draft scratch covers the proposal logits");
    check(scratch_mul24 - small_scratch_mul24 >= 2u * logits_delta,
          "mul24 draft scratch covers the proposal logits and EXL3 accumulator");

    const std::size_t wide_rows = dflash2_draft_scratch_bytes(config, 64u, 0u);
    check(wide_rows > scratch, "draft scratch grows with the row count");
    check(wide_rows - scratch >= (64u - 8u) * config.vocab_size * sizeof(float),
          "batched logits cover all rows");
    const std::size_t wide_rows_mul24 =
        dflash2_draft_scratch_bytes(config, 64u, 0u, 0u, true);
    check(wide_rows_mul24 - scratch_mul24 >=
              2u * (64u - 8u) * config.vocab_size * sizeof(float),
          "batched logits and EXL3 accumulator cover all rows");

    using shelf::runtime::dflash2_batch_tree_metadata_bytes;
    check(dflash2_batch_tree_metadata_bytes(16u, 0u) == 0u,
          "zero tree budget adds no batch metadata");
    check(dflash2_batch_tree_metadata_bytes(16u, 10u) == 6u * 256u + 768u + 768u,
          "tree metadata footprint accounts for aligned arrays");

    DFlash2Footprint footprint;
    footprint.draft_weights = 1024u;
    footprint.draft_scratch = 2048u;
    footprint.session_slot = 512u;
    footprint.sessions = 3u;
    check(footprint.total() == 1024u + 2048u + 512u * 3u,
          "footprint total sums weights, scratch and slots");

    const std::size_t bf16_cb = shelf::runtime::dflash2_codebook_bytes(config, false);
    const std::size_t int8_cb = shelf::runtime::dflash2_codebook_bytes(config, true);
    check(bf16_cb == 254279680ull, "bf16 codebook bytes match 242.5 MiB");
    check(int8_cb == 135086080ull, "int8_w32 codebook bytes match 128.8 MiB");
    check(bf16_cb - int8_cb == 119193600ull, "codebook savings match 113.7 MiB");
    DFlash2Config unaligned_cb = config;
    unaligned_cb.selector_rank = 4u;
    check(shelf::runtime::dflash2_codebook_bytes(unaligned_cb, false) ==
              2ull * config.vocab_size * 4u * 2u,
          "bf16 codebook supports rank 4");
    check(shelf::runtime::dflash2_codebook_bytes(unaligned_cb, true) == 0u,
          "int8_w32 codebook rejects rank not divisible by 32");

    const auto gdn_layout =
        shelf::state::GdnStatePoolLayout::make(30u, 8192u, 3u, 32u, 128u, 128u);
    const auto gdn_view = gdn_layout.geometry_view();
    shelf::runtime::DFlash2SpecDecoderConfig gdn_spec;
    gdn_spec.num_drafts = 7u;
    const DFlash2Footprint no_gdn = shelf::runtime::dflash2_footprint(
        config, gdn_spec, shelf::state::GdnStatePoolDeviceView{}, 0u, config.hidden_size,
        1u, 256u, true, true, 1u);
    const DFlash2Footprint with_gdn = shelf::runtime::dflash2_footprint(
        config, gdn_spec, gdn_view, 0u, config.hidden_size,
        1u, 256u, true, true, 1u);
    check(with_gdn.spec_batch > no_gdn.spec_batch &&
              with_gdn.session_slot > no_gdn.session_slot &&
              with_gdn.total() > no_gdn.total(),
          "gdn geometry view reserves spec snapshot and batch context buffers");

    shelf::runtime::ExecutorPlan target;
    target.uses_qsa_state = true;
    target.qsa_layers = 3u;
    target.qsa_compress_ratio = 4u;
    target.qsa_head_dim = 64u;
    target.uses_ple_conv_state = true;
    target.ple_conv_layers = 2u;
    target.ple_conv_channels = 128u;
    gdn_spec.num_drafts = 6u;
    for (uint32_t sessions : {8u, 16u}) {
        const std::size_t batch_rows = 7u * sessions + (16u - sessions);
        const auto plain = shelf::runtime::dflash2_footprint(
            config, gdn_spec, gdn_view, 0u, config.hidden_size, sessions, 256u, true, true, 16u);
        const auto hybrid = shelf::runtime::dflash2_footprint(
            config, gdn_spec, gdn_view, 0u, config.hidden_size, sessions, 256u, true, true, 16u,
            &target);
        const auto aligned = [](std::size_t bytes) { return (bytes + 255u) / 256u * 256u; };
        const std::size_t history = aligned(batch_rows * 3u * 4u * 64u * sizeof(shelf::bf16_t)) +
            aligned(batch_rows * 3u * 2u * sizeof(uint32_t)) +
            aligned(batch_rows * 3u * 64u * sizeof(shelf::bf16_t)) +
            aligned(batch_rows * 2u * 128u * shelf::kernel::kPleConvHistory * sizeof(shelf::bf16_t));
        check(hybrid.spec_batch == plain.spec_batch + history,
              "target history covers QSA partials, counts, journal and PLE rows");
        check(hybrid.draft_scratch == dflash2_draft_scratch_bytes(
            config, batch_rows, config.hidden_size, 256u, true, true),
            "mixed decode and verify rows share the executor capacity");
    }

    auto hybrid_copy = gdn_spec;
    hybrid_copy.copy_drafts = 15u;
    const auto short_chain = shelf::runtime::dflash2_footprint(
        config, gdn_spec, gdn_view, 0u, config.hidden_size, 1u, 256u, true, true, 1u, &target);
    const auto long_copy = shelf::runtime::dflash2_footprint(
        config, hybrid_copy, gdn_view, 0u, config.hidden_size, 1u, 256u, true, true, 1u, &target);
    check(long_copy.draft_scratch == short_chain.draft_scratch &&
          long_copy.spec_batch > short_chain.spec_batch,
          "copy rows grow verify history without growing drafter logits");
    auto tree = gdn_spec;
    tree.tree = true;
    tree.tree_extra = 4u;
    const auto tree_only = shelf::runtime::dflash2_footprint(
        config, tree, gdn_view, 0u, config.hidden_size, 1u, 256u, true, true, 1u);
    const auto tree_qsa = shelf::runtime::dflash2_footprint(
        config, tree, gdn_view, 0u, config.hidden_size, 1u, 256u, true, true, 1u, &target);
    const std::size_t tree_rows = 11u;
    const auto aligned = [](std::size_t bytes) { return (bytes + 255u) / 256u * 256u; };
    const std::size_t tree_history = aligned(tree_rows * 3u * 4u * 64u * sizeof(shelf::bf16_t)) +
        aligned(tree_rows * 3u * 2u * sizeof(uint32_t)) + aligned(tree_rows * 3u * 64u * sizeof(shelf::bf16_t)) +
        aligned(tree_rows * 2u * 128u * shelf::kernel::kPleConvHistory * sizeof(shelf::bf16_t));
    check(tree_qsa.spec_batch == tree_only.spec_batch + tree_history,
          "single tree step accounts for every state history row");

    if (g_fail != 0) {
        std::printf("dflash2 footprint: failed=%d\n", g_fail);
        return 1;
    }
    std::printf("dflash2 footprint: ok\n");
    return 0;
}
