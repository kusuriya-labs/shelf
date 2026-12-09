#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/weights/model_weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <unistd.h>
#include <cstdio>
#include <shelf/core/memory/types.h>
#include <cstring>
#include <string>

#include "support/qwen35_tp_fixture.h"

namespace fs = std::filesystem;

static int g_fail = 0;

static void fail(const std::string& msg) {
    g_fail++;
    std::printf("FAIL %s\n", msg.c_str());
}

static void check(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

static void check_partition(const shelf::weights::MatrixWeight& w, std::uint32_t axis,
                            std::uint32_t index, std::vector<int64_t> global_shape,
                            std::vector<shelf::weights::TensorPartitionRange> ranges,
                            const std::string& tag) {
    if (!w.partition.has_value()) {
        fail(tag + " missing partition");
        return;
    }
    const shelf::weights::TensorPartitionDesc& d = *w.partition;
    check(d.axis == static_cast<int32_t>(axis), tag + " axis");
    check(d.index == index, tag + " index");
    check(d.count == 2, tag + " count");
    check(d.global_shape == global_shape, tag + " global_shape");
    check(d.ranges == ranges, tag + " ranges");
}

static void check_head_fixture(const fs::path& dir, const std::string& tag,
                               const tp_fixture::FixtureShape& shape,
                               bool want_shard, shelf::gpu::GpuArena& arena,
                               hipStream_t stream) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    shelf::Status built = tp_fixture::build_fixture(dir, shape);
    if (!built.ok()) {
        fail(tag + " fixture: " + built.message());
        return;
    }

    shelf::qwen35::Qwen35LoadOptions options;
    options.verify_quantized_payload_crc = true;
    auto rank0 = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
        dir.string(), 2, 0, arena, stream, options);
    auto rank1 = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
        dir.string(), 2, 1, arena, stream, options);
    if (!rank0.ok() || !rank1.ok()) {
        fail(tag + " load: " +
             (rank0.ok() ? rank1.status().message() : rank0.status().message()));
        return;
    }

    const shelf::weights::MatrixWeight& head0 = rank0.value().lm_head;
    const shelf::weights::MatrixWeight& head1 = rank1.value().lm_head;
    const std::uint64_t local = shape.vocab / 2u;
    if (!want_shard) {
        check(head0.rows == shape.vocab && !head0.partition.has_value(),
              tag + " head stays replicated on rank0");
        check(head1.rows == shape.vocab && !head1.partition.has_value(),
              tag + " head stays replicated on rank1");
        return;
    }

    check(head0.encoding == shelf::weights::MatrixEncoding::Exl3,
          tag + " head keeps the EXL3 encoding");
    check(head0.rows == local && head0.cols == shape.hidden,
          tag + " head rows are the local vocabulary");
    check(head0.k_padded == head0.cols, tag + " head k_padded matches K");
    check_partition(head0, 0, 0,
                    {static_cast<int64_t>(shape.vocab),
                     static_cast<int64_t>(shape.hidden)},
                    {{0, local}}, tag + " head rank0");
    check_partition(head1, 0, 1,
                    {static_cast<int64_t>(shape.vocab),
                     static_cast<int64_t>(shape.hidden)},
                    {{local, local}}, tag + " head rank1");

    auto config_result = shelf::qwen35::read_qwen35_text_config(dir.string());
    check(config_result.ok(), tag + " config");
    if (config_result.ok()) {
        check(shelf::qwen35::validate_qwen35_weights(rank0.value(), config_result.value()).ok(),
              tag + " rank0 weights pass the model invariants");
        check(shelf::qwen35::validate_qwen35_weights(rank1.value(), config_result.value()).ok(),
              tag + " rank1 weights pass the model invariants");
    }
}


static std::vector<uint8_t> unique_bf16_bytes(uint64_t n, uint32_t seed) {
    std::vector<uint8_t> out(n * 2u);
    auto* u = reinterpret_cast<uint16_t*>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
        u[i] = static_cast<uint16_t>(0x3C00u + ((seed * 131u + static_cast<uint32_t>(i)) & 0x03FFu));
    }
    return out;
}

static std::vector<uint8_t> unique_f32_bytes(uint64_t n, uint32_t seed) {
    std::vector<uint8_t> out(n * 4u);
    auto* f = reinterpret_cast<float*>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
        f[i] = 0.0625f * static_cast<float>((seed + static_cast<uint32_t>(i)) % 31u + 1u);
    }
    return out;
}

static std::vector<uint16_t> copy_gpu_bf16(const void* ptr, std::size_t elems) {
    std::vector<uint16_t> out(elems);
    if (elems != 0) {
        check(hipMemcpy(out.data(), ptr, elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "hipMemcpy D2H");
    }
    return out;
}

static void check_plain_bf16_tp(const fs::path& dir, std::uint32_t tp_size,
                                shelf::gpu::GpuArena& arena, hipStream_t stream) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    tp_fixture::FixtureShape shape;
    shape.vocab = 128;
    shape.hidden = 64;
    shape.intermediate = 128;
    shape.linear_key_heads = 4;

    const std::string p = "model.language_model.";
    const std::string l0 = p + "layers.0.";
    const std::string l1 = p + "layers.1.";
    const std::string l2 = p + "layers.2.";
    const std::string l3 = p + "layers.3.";

    struct RawTensor {
        std::string name;
        shelf::io::SType dtype;
        std::vector<std::size_t> dims;
        std::vector<uint8_t> bytes;
    };
    std::vector<RawTensor> tensors;
    auto add_bf16 = [&](const std::string& name, std::vector<std::size_t> dims, uint32_t seed) {
        uint64_t n = 1;
        for (std::size_t d : dims) n *= d;
        tensors.push_back({name, shelf::io::SType::BF16, std::move(dims), unique_bf16_bytes(n, seed)});
    };
    auto add_f32 = [&](const std::string& name, std::vector<std::size_t> dims, uint32_t seed) {
        uint64_t n = 1;
        for (std::size_t d : dims) n *= d;
        tensors.push_back({name, shelf::io::SType::F32, std::move(dims), unique_f32_bytes(n, seed)});
    };

    add_bf16(p + "embed_tokens.weight", {shape.vocab, shape.hidden}, 1);
    add_bf16("lm_head.weight", {shape.vocab, shape.hidden}, 2);
    add_bf16(p + "norm.weight", {shape.hidden}, 3);

    uint32_t seed = 10;
    for (const std::string& layer : {l0, l1, l2, l3}) {
        add_bf16(layer + "input_layernorm.weight", {shape.hidden}, seed++);
        add_bf16(layer + "post_attention_layernorm.weight", {shape.hidden}, seed++);
        add_bf16(layer + "mlp.gate_proj.weight", {shape.intermediate, shape.hidden}, seed++);
        add_bf16(layer + "mlp.up_proj.weight", {shape.intermediate, shape.hidden}, seed++);
        add_bf16(layer + "mlp.down_proj.weight", {shape.hidden, shape.intermediate}, seed++);
    }
    const std::size_t value_heads = 2u * shape.linear_key_heads;
    const std::size_t value_width = 128u * value_heads;
    const std::size_t conv_width = 128u * (2u * shape.linear_key_heads + value_heads);
    for (const std::string& lp : {l0, l2}) {
        add_bf16(lp + "linear_attn.in_proj_qkv.weight", {conv_width, shape.hidden}, seed++);
        add_bf16(lp + "linear_attn.in_proj_z.weight", {value_width, shape.hidden}, seed++);
        add_bf16(lp + "linear_attn.in_proj_a.weight", {value_heads, shape.hidden}, seed++);
        add_bf16(lp + "linear_attn.in_proj_b.weight", {value_heads, shape.hidden}, seed++);
        add_bf16(lp + "linear_attn.out_proj.weight", {shape.hidden, value_width}, seed++);
        add_bf16(lp + "linear_attn.conv1d.weight", {conv_width, 1, 4}, seed++);
        add_bf16(lp + "linear_attn.norm.weight", {128}, seed++);
        add_f32(lp + "linear_attn.dt_bias", {value_heads}, seed++);
        add_bf16(lp + "linear_attn.A_log", {value_heads}, seed++);
    }
    for (const std::string& lp : {l1, l3}) {
        add_bf16(lp + "self_attn.q_proj.weight", {128, shape.hidden}, seed++);
        add_bf16(lp + "self_attn.k_proj.weight", {32, shape.hidden}, seed++);
        add_bf16(lp + "self_attn.v_proj.weight", {32, shape.hidden}, seed++);
        add_bf16(lp + "self_attn.o_proj.weight", {shape.hidden, 64}, seed++);
        add_bf16(lp + "self_attn.q_norm.weight", {16}, seed++);
        add_bf16(lp + "self_attn.k_norm.weight", {16}, seed++);
    }

    auto writer_result = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    check(writer_result.ok(), "plain bf16 writer create");
    if (!writer_result.ok()) return;
    shelf::io::SafetensorsWriter writer = writer_result.release();
    for (const auto& t : tensors) {
        check(writer.plan_tensor(t.name, t.dtype, t.dims).ok(), "plain bf16 plan " + t.name);
    }
    check(writer.write_header().ok(), "plain bf16 write_header");
    for (const auto& t : tensors) {
        check(writer.write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok(),
              "plain bf16 write " + t.name);
    }
    check(writer.finish().ok(), "plain bf16 finish");

    const std::string cfg_text =
        std::string("{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,\"text_config\":{") +
        "\"model_type\":\"qwen3_5_text\",\"vocab_size\":" + std::to_string(shape.vocab) +
        ",\"hidden_size\":" + std::to_string(shape.hidden) +
        ",\"intermediate_size\":" + std::to_string(shape.intermediate) +
        ",\"num_hidden_layers\":4,\"full_attention_interval\":2," +
        "\"layer_types\":[\"linear_attention\",\"full_attention\",\"linear_attention\",\"full_attention\"]," +
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"rms_norm_eps\":1e-6," +
        "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}," +
        "\"linear_num_key_heads\":" + std::to_string(shape.linear_key_heads) +
        ",\"linear_num_value_heads\":" + std::to_string(value_heads) +
        ",\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4," +
        "\"tie_word_embeddings\":false}}";
    std::ofstream cf((dir / "config.json").string(), std::ios::binary | std::ios::trunc);
    cf << cfg_text;
    cf.close();

    auto find_raw = [&](const std::string& name) -> const RawTensor& {
        for (const auto& t : tensors) {
            if (t.name == name) return t;
        }
        return tensors.front();
    };

    auto cfg_res = shelf::qwen35::read_qwen35_text_config(dir.string());
    check(cfg_res.ok(), "plain bf16 config");
    if (!cfg_res.ok()) return;
    const shelf::qwen35::Qwen35TextConfig& cfg = cfg_res.value();

    shelf::qwen35::Qwen35LoadOptions options;
    const std::uint64_t local_vocab = shape.vocab / tp_size;
    const std::uint64_t local_inter = shape.intermediate / tp_size;
    const std::uint64_t local_qk = (shape.linear_key_heads * 128u) / tp_size;
    const std::uint64_t local_val = (value_heads * 128u) / tp_size;
    const std::uint64_t local_conv = 2u * local_qk + local_val;
    const std::uint64_t local_vheads = value_heads / tp_size;

    for (std::uint32_t rank = 0; rank < tp_size; ++rank) {
        const std::string tag = "plain bf16 tp" + std::to_string(tp_size) + " r" + std::to_string(rank);
        auto res = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
            dir.string(), tp_size, rank, arena, stream, options);
        check(res.ok(), tag + " load" + (res.ok() ? "" : ": " + res.status().message()));
        if (!res.ok()) continue;
        const auto& w = res.value();
        check(shelf::qwen35::validate_qwen35_weights(w, cfg).ok(), tag + " validate");

        check(w.embed_tokens.host_resident && w.embed_tokens.host_payload != nullptr,
              tag + " embed pinned host");
        check(w.embed_tokens.rows == local_vocab && w.embed_tokens.cols == shape.hidden,
              tag + " embed shape");
        check(w.embed_tokens.partition.has_value() && w.embed_tokens.partition->index == rank,
              tag + " embed partition");
        const auto& raw_embed = find_raw(p + "embed_tokens.weight");
        const std::size_t embed_off = static_cast<std::size_t>(rank * local_vocab * shape.hidden * 2u);
        const std::size_t embed_bytes = static_cast<std::size_t>(local_vocab * shape.hidden * 2u);
        check(std::memcmp(w.embed_tokens.host_payload, raw_embed.bytes.data() + embed_off, embed_bytes) == 0,
              tag + " embed payload");

        check(!w.lm_head.host_resident && w.lm_head.encoding == shelf::weights::MatrixEncoding::Bf16,
              tag + " lm_head vram bf16");
        check(w.lm_head.rows == local_vocab && w.lm_head.cols == shape.hidden, tag + " lm_head shape");
        check(w.lm_head.partition.has_value() && w.lm_head.partition->index == rank,
              tag + " lm_head partition");
        const auto& raw_head = find_raw("lm_head.weight");
        auto got_head = copy_gpu_bf16(w.lm_head.bf16.data<void>(), local_vocab * shape.hidden);
        check(std::memcmp(got_head.data(), raw_head.bytes.data() + embed_off, embed_bytes) == 0,
              tag + " lm_head payload");

        check(w.layers[0].ffn.gate.rows == local_inter && w.layers[0].ffn.down.cols == local_inter,
              tag + " ffn local dims");
        const auto& raw_down = find_raw(l0 + "mlp.down_proj.weight");
        auto got_down = copy_gpu_bf16(w.layers[0].ffn.down.bf16.data<void>(), shape.hidden * local_inter);
        const auto* raw_down16 = reinterpret_cast<const uint16_t*>(raw_down.bytes.data());
        bool down_ok = true;
        for (std::size_t r = 0; r < shape.hidden; ++r) {
            for (std::size_t c = 0; c < local_inter; ++c) {
                if (got_down[r * local_inter + c] !=
                    raw_down16[r * shape.intermediate + rank * local_inter + c]) {
                    down_ok = false;
                }
            }
        }
        check(down_ok, tag + " ffn down col slice payload");

        check(w.layers[0].attn_in_proj_qkv.rows == local_conv, tag + " gdn qkv rows");
        check(w.layers[0].attn_conv1d_weight.ndim() == 3 &&
                  w.layers[0].attn_conv1d_weight.dim(0) == local_conv &&
                  w.layers[0].attn_conv1d_weight.dim(1) == 1 &&
                  w.layers[0].attn_conv1d_weight.dim(2) == 4,
              tag + " gdn conv1d shape");
        const auto& raw_conv = find_raw(l0 + "linear_attn.conv1d.weight");
        auto got_conv = copy_gpu_bf16(w.layers[0].attn_conv1d_weight.data<void>(), local_conv * 4u);
        const uint64_t qk = shape.linear_key_heads * 128u;
        const uint64_t q_off = rank * local_qk;
        const uint64_t k_off = qk + q_off;
        const uint64_t v_off = 2u * qk + rank * local_val;
        const bool conv_ok =
            std::memcmp(got_conv.data(), raw_conv.bytes.data() + q_off * 8u, local_qk * 8u) == 0 &&
            std::memcmp(got_conv.data() + local_qk * 4u, raw_conv.bytes.data() + k_off * 8u,
                        local_qk * 8u) == 0 &&
            std::memcmp(got_conv.data() + 2u * local_qk * 4u, raw_conv.bytes.data() + v_off * 8u,
                        local_val * 8u) == 0;
        check(conv_ok, tag + " gdn conv1d 3-segment payload");

        check(w.layers[0].attn_dt_bias.ndim() == 1 &&
                  w.layers[0].attn_dt_bias.dim(0) == local_vheads,
              tag + " gdn dt_bias shape");
        const auto& raw_dt = find_raw(l0 + "linear_attn.dt_bias");
        auto got_dt = copy_gpu_bf16(w.layers[0].attn_dt_bias.data<void>(), local_vheads);
        const auto* raw_dt_f = reinterpret_cast<const float*>(raw_dt.bytes.data());
        bool dt_ok = true;
        for (std::size_t i = 0; i < local_vheads; ++i) {
            if (got_dt[i] != shelf::f32_to_bf16_rne(raw_dt_f[rank * local_vheads + i])) {
                dt_ok = false;
            }
        }
        check(dt_ok, tag + " gdn dt_bias f32->bf16 slice payload");

        check(w.layers[0].attn_A_log.ndim() == 1 &&
                  w.layers[0].attn_A_log.dim(0) == local_vheads,
              tag + " gdn A_log shape");
        const auto& raw_alog = find_raw(l0 + "linear_attn.A_log");
        auto got_alog = copy_gpu_bf16(w.layers[0].attn_A_log.data<void>(), local_vheads);
        check(std::memcmp(got_alog.data(), raw_alog.bytes.data() + rank * local_vheads * 2u,
                          local_vheads * 2u) == 0,
              tag + " gdn A_log slice payload");

        const std::uint64_t expected_kv_rows = (2u >= tp_size) ? (32u / tp_size) : 16u;
        check(w.layers[1].attn_k_proj.rows == expected_kv_rows, tag + " attn k_proj local rows");
        check(w.layers[1].attn_o_proj.cols == 64u / tp_size, tag + " attn o_proj local cols");
    }

    fs::remove_all(dir, ec);
}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL hipSetDevice\n");
        return 1;
    }

    std::error_code ec;
    const fs::path dir =
        fs::temp_directory_path(ec) / ("qwen35_tp_weight_load_" + std::to_string(::getpid()));
    fs::remove_all(dir, ec);
    shelf::Status fixture = tp_fixture::build_fixture(dir);
    if (!fixture.ok()) {
        fail("fixture: " + fixture.message());
        fs::remove_all(dir, ec);
        std::printf("FAIL (%d)\n", g_fail);
        return 1;
    }

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        fail("stream create");
        return 1;
    }
    auto arena_result = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        fail("arena");
        return 1;
    }
    shelf::gpu::GpuArena arena = arena_result.release();

    shelf::qwen35::Qwen35LoadOptions options;
    options.verify_quantized_payload_crc = true;

    auto rank0_result = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
        dir.string(), 2, 0, arena, stream, options);
    if (!rank0_result.ok()) {
        fail("rank0 load: " + rank0_result.status().message());
    }
    auto rank1_result = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
        dir.string(), 2, 1, arena, stream, options);
    if (!rank1_result.ok()) {
        fail("rank1 load: " + rank1_result.status().message());
    }

    if (rank0_result.ok() && rank1_result.ok()) {
        const shelf::qwen35::Qwen35ModelWeights& r0 = rank0_result.value();
        const shelf::qwen35::Qwen35ModelWeights& r1 = rank1_result.value();
        check(r0.layers.size() == 4 && r1.layers.size() == 4, "layer count");

        check(r0.layers[0].ffn.gate.rows == 64, "rank0 gate rows local");
        check(r1.layers[0].ffn.gate.rows == 64, "rank1 gate rows local");
        check_partition(r0.layers[0].ffn.gate, 0, 0, {128, 64}, {{0, 64}},
                        "rank0 gate");
        check_partition(r1.layers[0].ffn.gate, 0, 1, {128, 64}, {{64, 64}},
                        "rank1 gate");
        check(r0.layers[0].ffn.down.cols == 64, "rank0 down cols local");
        check_partition(r0.layers[0].ffn.down, 1, 0, {64, 128}, {{0, 64}},
                        "rank0 down");
        check_partition(r1.layers[0].ffn.down, 1, 1, {64, 128}, {{64, 64}},
                        "rank1 down");

        check(r0.layers[1].attn_q_proj.rows == 64, "rank0 q rows local");
        check(r1.layers[1].attn_q_proj.rows == 64, "rank1 q rows local");
        check_partition(r0.layers[1].attn_q_proj, 0, 0, {128, 64}, {{0, 64}}, "rank0 q");
        check_partition(r1.layers[1].attn_q_proj, 0, 1, {128, 64}, {{64, 64}}, "rank1 q");
        check(r0.layers[1].attn_k_proj.rows == 16, "rank0 kv rows local");
        check_partition(r0.layers[1].attn_k_proj, 0, 0, {32, 64}, {{0, 16}}, "rank0 k");
        check_partition(r1.layers[1].attn_k_proj, 0, 1, {32, 64}, {{16, 16}}, "rank1 k");
        check(r0.layers[1].attn_o_proj.cols == 32, "rank0 o cols local");
        check_partition(r0.layers[1].attn_o_proj, 1, 0, {64, 64}, {{0, 32}}, "rank0 o");

        check(r0.layers[0].attn_in_proj_qkv.rows == 1024, "rank0 gdn qkv rows local");
        check(r0.layers[0].attn_in_proj_qkv.partition.has_value() &&
                  r0.layers[0].attn_in_proj_qkv.partition->ranges.size() == 3,
              "rank0 gdn qkv segmented ranges");
        check(r1.layers[0].attn_in_proj_qkv.partition.has_value() &&
                  r1.layers[0].attn_in_proj_qkv.partition->ranges.size() == 3,
              "rank1 gdn qkv segmented ranges");
        check(r0.layers[0].attn_in_proj_qkv.partition !=
                  r1.layers[0].attn_in_proj_qkv.partition,
              "rank0 and rank1 gdn qkv partitions differ");
        check(r0.layers[0].attn_conv1d_weight.dim(0) == 1024,
              "rank0 conv1d channels local");
        check(r1.layers[0].attn_conv1d_weight.dim(0) == 1024,
              "rank1 conv1d channels local");
        check(r0.layers[0].attn_dt_bias.dim(0) == 4, "rank0 dt_bias local");
        check(r1.layers[0].attn_dt_bias.dim(0) == 4, "rank1 dt_bias local");
        check(r0.layers[0].attn_norm_weight.dim(0) == 128, "gdn norm replicated");
        check(r0.embed_tokens.rows == 64 && r0.embed_tokens.cols == 64,
              "rank0 embedding is the low half of the vocabulary");
        check(r0.embed_tokens.partition.has_value() &&
                  r0.embed_tokens.partition->index == 0u,
              "rank0 embedding carries its partition");
        check(r1.embed_tokens.rows == 64 && r1.embed_tokens.partition.has_value() &&
                  r1.embed_tokens.partition->index == 1u,
              "rank1 embedding carries the other half");
        check(r0.lm_head.rows == 64 && r0.lm_head.cols == 64,
              "rank0 lm_head is the low half of the vocabulary");
        check_partition(r0.lm_head, 0, 0, {128, 64}, {{0, 64}}, "rank0 lm_head");
        check(r1.lm_head.rows == 64 && r1.lm_head.partition.has_value(),
              "rank1 lm_head is the high half of the vocabulary");
        check_partition(r1.lm_head, 0, 1, {128, 64}, {{64, 64}}, "rank1 lm_head");
        check(r0.layers[0].input_layernorm_weight.dim(0) == 64, "input norm replicated");

        // The model invariants are stated for the model, not for one rank: a rank holds an
        // equal slice of a sharded axis, and validate has to accept that and reject a slice
        // that does not add back up.
        auto config_result = shelf::qwen35::read_qwen35_text_config(dir.string());
        check(config_result.ok(), "dense config for the TP fixture");
        if (config_result.ok()) {
            const shelf::qwen35::Qwen35TextConfig& cfg = config_result.value();
            check(shelf::qwen35::validate_qwen35_weights(r0, cfg).ok(),
                  "rank0 weights pass the model invariants (partition aware)");
            check(shelf::qwen35::validate_qwen35_weights(r1, cfg).ok(),
                  "rank1 weights pass the model invariants (partition aware)");

            shelf::qwen35::Qwen35ModelWeights wrong_ffn = r0;
            wrong_ffn.layers[0].ffn.gate.rows = 33;
            check(!shelf::qwen35::validate_qwen35_weights(wrong_ffn, cfg).ok(),
                  "an FFN slice that does not add back up to intermediate_size is rejected");

            shelf::qwen35::Qwen35ModelWeights missing_attn = r0;
            missing_attn.layers[1].attn_q_proj = {};
            check(!shelf::qwen35::validate_qwen35_weights(missing_attn, cfg).ok(),
                  "an attention layer that lost q_proj is rejected");

            shelf::qwen35::Qwen35ModelWeights both_attns = r0;
            both_attns.layers[1].attn_in_proj_a = r0.layers[0].attn_in_proj_a;
            check(!shelf::qwen35::validate_qwen35_weights(both_attns, cfg).ok(),
                  "a layer carrying both attentions is rejected");
        }
    }

    check_head_fixture(dir / "exl3_sharded", "exl3 sharded head",
                       tp_fixture::FixtureShape{256, 128, 128, true, 4}, true, arena,
                       stream);
    check_head_fixture(dir / "exl3_unaligned", "exl3 unaligned head",
                       tp_fixture::FixtureShape{384, 128, 128, true, 4}, false, arena,
                       stream);

    check_plain_bf16_tp(dir / "plain_bf16_tp2", 2, arena, stream);
    check_plain_bf16_tp(dir / "plain_bf16_tp4", 4, arena, stream);

    {
        shelf::qwen35::Qwen35LoadOptions bad;
        bad.weights.partition_plan = new shelf::weights::TensorPartitionPlan();
        auto rejected = shelf::qwen35::load_qwen35_weights_tensor_parallel_rank(
            dir.string(), 2, 0, arena, stream, bad);
        delete bad.weights.partition_plan;
        check(!rejected.ok(), "explicit partition plan is rejected");
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    arena.shutdown();
    fs::remove_all(dir, ec);

    if (tp_fixture::g_fail != 0) g_fail += tp_fixture::g_fail;
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
