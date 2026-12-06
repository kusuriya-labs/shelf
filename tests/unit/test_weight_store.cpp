#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/fp8/fp8.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/quant_codec.h>
#include <shelf/weights/weight_store.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace shelf;
using namespace shelf::weights;
using shelf::quantization::WeightFormat;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

static void write_text(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

struct TensorEntry {
    std::string name;
    io::SType dtype;
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> bytes;
};

static bool write_safetensors_dir(const fs::path& dir,
                                  const std::string& config_json,
                                  const std::vector<TensorEntry>& tensors) {
    fs::create_directories(dir);
    write_text(dir / "config.json", config_json);
    auto writer_res = io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!writer_res.ok()) return false;
    auto writer = writer_res.release();
    for (const auto& t : tensors) {
        if (!writer.plan_tensor(t.name, t.dtype, t.shape).ok()) return false;
    }
    if (!writer.write_header().ok()) return false;
    for (const auto& t : tensors) {
        if (!writer.write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) return false;
    }
    return writer.finish().ok();
}

static std::vector<std::uint8_t> make_bf16(std::size_t n, std::uint16_t base = 0x3F80u) {
    std::vector<std::uint8_t> out(n * 2u);
    auto* p = reinterpret_cast<std::uint16_t*>(out.data());
    for (std::size_t i = 0; i < n; ++i) {
        p[i] = static_cast<std::uint16_t>(base + (i % 32u));
    }
    return out;
}

static std::vector<std::uint8_t> make_f32(std::size_t n, float scale = 0.25f) {
    std::vector<std::uint8_t> out(n * 4u);
    auto* p = reinterpret_cast<float*>(out.data());
    for (std::size_t i = 0; i < n; ++i) {
        p[i] = scale * static_cast<float>((i % 31u) + 1u);
    }
    return out;
}

static void test_raw_bf16_and_sharding(const fs::path& root,
                                       gpu::GpuArena& arena,
                                       PinnedHostArena& host_arena,
                                       hipStream_t stream) {
    const fs::path dir = root / "raw_bf16";
    std::vector<TensorEntry> entries;
    entries.push_back({"model.norm.weight", io::SType::F32, {128}, make_f32(128)});
    entries.push_back({"model.proj.weight", io::SType::BF16, {256, 128}, make_bf16(256u * 128u)});
    entries.push_back({"lm_head.weight", io::SType::BF16, {128, 128}, make_bf16(128u * 128u)});
    entries.push_back({"model.experts.weight", io::SType::BF16, {4, 64, 128},
                       make_bf16(4u * 64u * 128u)});
    check(write_safetensors_dir(dir, R"({"model_type":"qwen3_5"})", entries),
          "write raw_bf16 fixture");

    auto store_res = WeightStore::open(dir.string());
    check(store_res.ok(), "open raw_bf16 store");
    if (!store_res.ok()) return;
    WeightStore store = store_res.release();
    check(!store.is_quantized(), "raw_bf16 is_quantized == false");
    check(store.has_tensor("model.proj.weight"), "has model.proj.weight");
    check(store.has_tensor("model.language_model.lm_head.weight"), "lm_head alias resolved");
    check(!store.has_tensor("missing.weight"), "missing tensor returns false");

    auto probe = store.probe("model.proj.weight");
    check(probe.ok() && probe.value().format == WeightFormat::Bf16 &&
              probe.value().shape.size() == 2u && probe.value().shape[0] == 256u &&
              probe.value().shape[1] == 128u,
          "probe bf16 matrix");

    auto vec_f32 = store.load_vector("model.norm.weight", arena, stream, {}, true);
    check(vec_f32.ok() && vec_f32.value().element_size() == 4u &&
              vec_f32.value().dim(0) == 128u,
          "load_vector preserve_f32");

    ShardSpec vec_shard;
    vec_shard.axis = PartitionAxis::ColParallel;
    vec_shard.rank = 1u;
    vec_shard.world_size = 2u;
    auto vec_part = store.load_vector("model.norm.weight", arena, stream, vec_shard, true);
    check(vec_part.ok() && vec_part.value().element_size() == 4u &&
              vec_part.value().dim(0) == 64u,
          "load_vector preserve_f32 sharded");

    MatrixLoadRequest int8_req;
    int8_req.logical_name = "model.language_model.lm_head.weight";
    int8_req.expected_rows = 128u;
    int8_req.expected_cols = 128u;
    int8_req.placement.allow_int8_w32_compress = true;
    auto int8_res = store.load_matrix(int8_req, arena, &host_arena, stream);
    check(int8_res.ok() && int8_res.value().format() == WeightFormat::Int8W32 &&
              int8_res.value().encoding == MatrixEncoding::Int8W32 &&
              int8_res.value().rows == 128u && int8_res.value().cols == 128u,
          "raw bf16 allow_int8_w32_compress");

    MatrixLoadRequest col_req;
    col_req.logical_name = "model.proj.weight";
    col_req.expected_rows = 256u;
    col_req.expected_cols = 128u;
    col_req.shard.axis = PartitionAxis::ColParallel;
    col_req.shard.rank = 1u;
    col_req.shard.world_size = 2u;
    auto col_res = store.load_matrix(col_req, arena, &host_arena, stream);
    check(col_res.ok() && col_res.value().rows == 128u && col_res.value().cols == 128u &&
              col_res.value().partition.has_value(),
          "load_matrix ColParallel");

    MatrixLoadRequest qkv_req;
    qkv_req.logical_name = "model.proj.weight";
    qkv_req.shard.axis = PartitionAxis::QkvInterleavedCol;
    qkv_req.shard.rank = 0u;
    qkv_req.shard.world_size = 2u;
    qkv_req.shard.group_sizes = {128u, 64u, 64u};
    auto qkv_res = store.load_matrix(qkv_req, arena, &host_arena, stream);
    check(qkv_res.ok() && qkv_res.value().rows == 128u && qkv_res.value().cols == 128u &&
              qkv_res.value().partition.has_value() &&
              qkv_res.value().partition->ranges.size() == 3u,
          "load_matrix QkvInterleavedCol");

    MatrixLoadRequest pin_req;
    pin_req.logical_name = "lm_head.weight";
    pin_req.placement.primary = ResidencyKind::PinnedHostUnified;
    auto pin_res = store.load_matrix(pin_req, arena, &host_arena, stream);
    check(pin_res.ok() && pin_res.value().host_resident &&
              pin_res.value().residency == ResidencyKind::PinnedHostUnified &&
              pin_res.value().host_payload != nullptr,
          "load_matrix PinnedHostUnified");

    ExpertGroupLoadRequest exp_req;
    exp_req.logical_prefix = "model.experts.weight";
    exp_req.total_experts = 4u;
    exp_req.expert_begin = 1u;
    exp_req.expert_count = 3u;
    exp_req.vram_expert_count = 2u;
    auto exp_res = store.load_expert_group(exp_req, arena, &host_arena, stream);
    check(exp_res.ok() && exp_res.value().vram_plane.experts == 2u &&
              exp_res.value().host_plane.has_value() &&
              exp_res.value().host_plane->experts == 1u,
          "load_expert_group bf16 rank-3 split");

    const auto ws = WeightStore::workspace_requirement(int8_res.value(), 4u);
    check(ws.format == WeightFormat::Int8W32 && ws.staging_bytes == 4u * 128u * 2u,
          "workspace_requirement int8_w32");
}

static void test_hf_fp8_block128(const fs::path& root,
                                 gpu::GpuArena& arena,
                                 PinnedHostArena& host_arena,
                                 hipStream_t stream) {
    const fs::path dir = root / "hf_fp8";
    const std::string cfg =
        R"({"model_type":"qwen3_5","quantization_config":{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}})";
    std::vector<TensorEntry> entries;
    std::vector<std::uint8_t> codes(256u * 256u, 0x38u);
    std::vector<std::uint8_t> scales = make_f32(2u * 2u, 1.0f);
    entries.push_back({"model.w.weight", io::SType::F8_E4M3, {256, 256}, codes});
    entries.push_back({"model.w.weight_scale_inv", io::SType::F32, {2, 2}, scales});
    for (int e = 0; e < 2; ++e) {
        const std::string p = "model.e." + std::to_string(e) + ".gate_proj.weight";
        entries.push_back({p, io::SType::F8_E4M3, {256, 256}, codes});
        entries.push_back({p + "_scale_inv", io::SType::F32, {2, 2}, scales});
    }
    check(write_safetensors_dir(dir, cfg, entries), "write hf_fp8 fixture");

    auto store_res = WeightStore::open(dir.string());
    check(store_res.ok(), "open hf_fp8 store");
    if (!store_res.ok()) return;
    WeightStore store = store_res.release();
    check(store.is_quantized(), "hf_fp8 is_quantized");

    auto fmt = store.probe_format("model.w.weight");
    check(fmt.ok() && fmt.value() == WeightFormat::Fp8Block128, "probe fp8 format");

    MatrixLoadRequest req;
    req.logical_name = "model.w.weight";
    req.expected_rows = 256u;
    req.expected_cols = 256u;
    req.shard.axis = PartitionAxis::ColParallel;
    req.shard.rank = 0u;
    req.shard.world_size = 2u;
    auto mat = store.load_matrix(req, arena, &host_arena, stream);
    check(mat.ok() && mat.value().format() == WeightFormat::Fp8Block128 &&
              mat.value().preshuffled && mat.value().rows == 128u && mat.value().cols == 256u,
          "load_matrix fp8 TP preshuffle");

    ExpertGroupLoadRequest exp_req;
    exp_req.per_expert_names = {"model.e.0.gate_proj.weight", "model.e.1.gate_proj.weight"};
    exp_req.tp_shard.axis = PartitionAxis::ColParallel;
    exp_req.tp_shard.rank = 1u;
    exp_req.tp_shard.world_size = 2u;
    auto exp = store.load_expert_group(exp_req, arena, &host_arena, stream);
    check(exp.ok() && exp.value().vram_plane.format() == WeightFormat::Fp8Block128 &&
              exp.value().vram_plane.experts == 2u && exp.value().vram_plane.rows == 128u &&
              exp.value().vram_plane.preshuffled,
          "load_expert_group fp8 TP preshuffle");
}

static void test_hf_mxfp4_fused_and_offload(const fs::path& root,
                                            gpu::GpuArena& arena,
                                            PinnedHostArena& host_arena,
                                            hipStream_t stream) {
    const fs::path dir = root / "hf_mxfp4";
    const std::string cfg =
        R"({"model_type":"qwen3_5_moe","quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"fp4","qscheme":"per_group","group_size":32,"scale_format":"e8m0","is_dynamic":false}}}})";
    std::vector<TensorEntry> entries;
    std::vector<std::uint8_t> codes(64u * 64u, 0x22u);
    std::vector<std::uint8_t> scales(64u * 4u, 127u);
    for (int e = 0; e < 3; ++e) {
        const std::string g = "model.e." + std::to_string(e) + ".gate_proj.weight";
        const std::string u = "model.e." + std::to_string(e) + ".up_proj.weight";
        entries.push_back({g, io::SType::U8, {64, 64}, codes});
        entries.push_back({g + "_scale", io::SType::U8, {64, 4}, scales});
        entries.push_back({u, io::SType::U8, {64, 64}, codes});
        entries.push_back({u + "_scale", io::SType::U8, {64, 4}, scales});
    }
    check(write_safetensors_dir(dir, cfg, entries), "write hf_mxfp4 fixture");

    auto store_res = WeightStore::open(dir.string());
    check(store_res.ok(), "open hf_mxfp4 store");
    if (!store_res.ok()) return;
    WeightStore store = store_res.release();
    auto probe = store.probe("model.e.0.gate_proj.weight");
    check(probe.ok() && probe.value().format == WeightFormat::Mxfp4G32 &&
              probe.value().shape[0] == 64u && probe.value().shape[1] == 128u,
          "probe mxfp4 logical shape");

    ExpertGroupLoadRequest req;
    req.per_expert_names = {"model.e.0.gate_proj.weight", "model.e.1.gate_proj.weight",
                            "model.e.2.gate_proj.weight"};
    req.fused_second_expert_names = {"model.e.0.up_proj.weight", "model.e.1.up_proj.weight",
                                     "model.e.2.up_proj.weight"};
    req.vram_expert_count = 2u;
    auto exp = store.load_expert_group(req, arena, &host_arena, stream);
    check(exp.ok() && exp.value().vram_plane.format() == WeightFormat::Mxfp4G32 &&
              exp.value().vram_plane.experts == 2u && exp.value().vram_plane.rows == 128u &&
              exp.value().vram_plane.cols == 128u && exp.value().vram_plane.preshuffled &&
              exp.value().vram_plane.row_ref_exact && exp.value().host_plane.has_value() &&
              exp.value().host_plane->experts == 1u &&
              exp.value().host_plane->host_row_ref != nullptr,
          "load_expert_group mxfp4 fused W13 + host offload");
}

static void test_hf_exl3_and_cpu_nmajor(const fs::path& root,
                                        gpu::GpuArena& arena,
                                        PinnedHostArena& host_arena,
                                        hipStream_t stream) {
    const fs::path dir = root / "hf_exl3";
    const std::string cfg =
        R"({"model_type":"qwen3_5_moe","quantization_config":{"quant_method":"exl3"}})";
    const std::size_t n = 128u;
    const std::size_t k = 128u;
    const std::size_t ka = 4u;
    const std::size_t words = 16u * ka;
    std::vector<std::uint8_t> trellis((k / 16u) * (n / 16u) * words * 2u, 0x11u);
    std::vector<std::uint8_t> suh(k * 2u, 0x00u);
    std::vector<std::uint8_t> svh(n * 2u, 0x00u);
    std::vector<std::uint8_t> marker(4u);
    const std::uint32_t mul24 = quantization::exl3::kExl3Mul24Multiplier;
    std::memcpy(marker.data(), &mul24, 4u);

    std::vector<TensorEntry> entries;
    for (int e = 0; e < 3; ++e) {
        const std::string p = "model.e." + std::to_string(e) + ".down_proj";
        entries.push_back({p + ".trellis", io::SType::I16, {k / 16u, n / 16u, words}, trellis});
        entries.push_back({p + ".suh", io::SType::F16, {k}, suh});
        entries.push_back({p + ".svh", io::SType::F16, {n}, svh});
        entries.push_back({p + ".mul1", io::SType::I32, {}, marker});
    }
    check(write_safetensors_dir(dir, cfg, entries), "write hf_exl3 fixture");

    auto store_res = WeightStore::open(dir.string());
    check(store_res.ok(), "open hf_exl3 store");
    if (!store_res.ok()) return;
    WeightStore store = store_res.release();
    check(store.has_tensor("model.e.0.down_proj.weight"), "has exl3 logical weight");
    auto probe = store.probe("model.e.0.down_proj.weight");
    check(probe.ok() && probe.value().format == WeightFormat::Exl3Mul24 &&
              probe.value().exl3_ka == 4u && !probe.value().exl3_half_rate,
          "probe exl3 rate");

    MatrixLoadRequest mreq;
    mreq.logical_name = "model.e.0.down_proj.weight";
    auto mat = store.load_matrix(mreq, arena, &host_arena, stream);
    check(mat.ok() && mat.value().format() == WeightFormat::Exl3Mul24 &&
              mat.value().exl3_ka == 4u && mat.value().rows == 128u && mat.value().cols == 128u,
          "load_matrix exl3");

    ExpertGroupLoadRequest creq;
    creq.per_expert_names = {"model.e.0.down_proj.weight", "model.e.1.down_proj.weight",
                             "model.e.2.down_proj.weight"};
    creq.vram_expert_count = 2u;
    creq.vram_policy.repack_cpu_moe_nmajor = true;
    creq.host_policy.primary = ResidencyKind::CpuHostOnly;
    creq.host_policy.repack_cpu_moe_nmajor = true;
    auto exp = store.load_expert_group(creq, arena, &host_arena, stream);
    check(exp.ok() && exp.value().vram_plane.experts == 2u &&
              exp.value().vram_plane.cpu_moe_nmajor &&
              !exp.value().host_plane.has_value() && exp.value().cpu_plane.has_value() &&
              exp.value().cpu_plane->experts == 1u &&
              exp.value().cpu_plane->residency == ResidencyKind::CpuHostOnly &&
              exp.value().cpu_plane->host_exl3_suh != nullptr &&
              exp.value().cpu_plane->host_exl3_svh != nullptr &&
              exp.value().cpu_plane->host_exl3_marker != nullptr,
          "load_expert_group exl3 cpu_moe_nmajor");
}

static void test_fp8_per_channel_codec(gpu::GpuArena& arena,
                                       PinnedHostArena& host_arena,
                                       hipStream_t stream) {
    const auto& codec = quant_codec_for(WeightFormat::Fp8PerChannel);
    for (const std::uint64_t k : {std::uint64_t{128u}, std::uint64_t{256u}}) {
        const std::uint64_t m = 32u;
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(m * k), 0x38u);
        std::vector<float> scales(static_cast<std::size_t>(m), 1.0f);
        quantization::bundle::QuantizedTensorView v;
        v.name = "test.fp8_pc.weight";
        v.logical_shape = {static_cast<std::int64_t>(m), static_cast<std::int64_t>(k)};
        v.k_padded = k;
        v.codes = {codes.data(), codes.size()};
        v.metadata1 = {scales.data(), scales.size() * sizeof(float)};
        auto loaded = codec.load_matrix(v, PlacementPolicy{}, arena, &host_arena, stream);
        check(loaded.ok() && loaded.value().format() == WeightFormat::Fp8PerChannel &&
                  loaded.value().preshuffled && loaded.value().rows == m &&
                  loaded.value().cols == k,
              "fp8 per-channel load_matrix k=" + std::to_string(k));
    }
}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        return 77;
    }

    auto arena_res = gpu::GpuArena::create(0, 64ull << 20);
    if (!arena_res.ok()) {
        std::printf("FAIL: GpuArena create: %s\n", arena_res.status().message().c_str());
        return 1;
    }
    auto arena = arena_res.release();
    PinnedHostArena host_arena;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    const fs::path root =
        fs::temp_directory_path() / ("shelf_test_weight_store_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);

    test_raw_bf16_and_sharding(root, arena, host_arena, stream);
    test_hf_fp8_block128(root, arena, host_arena, stream);
    test_hf_mxfp4_fused_and_offload(root, arena, host_arena, stream);
    test_hf_exl3_and_cpu_nmajor(root, arena, host_arena, stream);
    test_fp8_per_channel_codec(arena, host_arena, stream);

    (void)hipStreamSynchronize(stream);
    (void)hipStreamDestroy(stream);
    (void)host_arena.release();
    (void)arena.shutdown();
    fs::remove_all(root, ec);

    if (g_fail != 0) {
        std::printf("test_weight_store failed: %d errors\n", g_fail);
        return 1;
    }
    std::printf("all weight_store checks passed\n");
    return 0;
}
