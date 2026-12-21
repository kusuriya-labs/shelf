#include "cvec_fixture.h"
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h>
#include <shelf/runtime/cvec.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace rt = shelf::runtime;
namespace ex = shelf::execution;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", msg);
    }
}

float bf16_to_f32(shelf::bf16_t b) {
    uint32_t u = static_cast<uint32_t>(b.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

shelf::bf16_t f32_to_bf16(float f) {
    shelf::bf16_t out{};
    out.data = shelf::f32_to_bf16_rne(f);
    return out;
}

void write_u32(std::ofstream& f, uint32_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

void write_u64(std::ofstream& f, uint64_t v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, static_cast<uint64_t>(s.size()));
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string make_unique_tmp_path() {
    char tmpl[] = "/tmp/shelf_test_cvec_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd >= 0) {
        close(fd);
        return std::string(tmpl);
    }
    return "/tmp/shelf_test_cvec_" + std::to_string(static_cast<long>(getpid())) + ".gguf";
}

void create_test_gguf(const std::string& path, uint32_t hidden) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write("GGUF", 4);
    write_u32(f, 3u);
    write_u64(f, 3ull);
    write_u64(f, 1ull);
    write_str(f, "general.architecture");
    write_u32(f, 8u);
    write_str(f, "controlvector");
    const uint64_t bytes_per_tensor = static_cast<uint64_t>(hidden) * sizeof(float);
    write_str(f, "direction.12");
    write_u32(f, 1u);
    write_u64(f, hidden);
    write_u32(f, 0u);
    write_u64(f, 0ull);
    write_str(f, "direction.12");
    write_u32(f, 1u);
    write_u64(f, hidden);
    write_u32(f, 0u);
    write_u64(f, bytes_per_tensor);
    write_str(f, "direction.15");
    write_u32(f, 1u);
    write_u64(f, hidden);
    write_u32(f, 0u);
    write_u64(f, bytes_per_tensor * 2ull);
    const uint64_t pos = static_cast<uint64_t>(f.tellp());
    const uint64_t aligned = ((pos + 31ull) / 32ull) * 32ull;
    for (uint64_t i = pos; i < aligned; ++i) f.put(0);
    std::vector<float> v12_first(hidden, 0.0f);
    v12_first[0] = 1.0f;
    std::vector<float> v12_unit(hidden, 0.0f);
    v12_unit[0] = 0.6f;
    v12_unit[1] = 0.8f;
    std::vector<float> v15_scaled(hidden, 0.0f);
    v15_scaled[2] = 2.0f;
    f.write(reinterpret_cast<const char*>(v12_first.data()), static_cast<std::streamsize>(bytes_per_tensor));
    f.write(reinterpret_cast<const char*>(v12_unit.data()), static_cast<std::streamsize>(bytes_per_tensor));
    f.write(reinterpret_cast<const char*>(v15_scaled.data()), static_cast<std::streamsize>(bytes_per_tensor));
    f.close();
}

void test_gguf_loader_cpu(shelf::cvec::CvecHostTable& filtered_out,
                          shelf::cvec::CvecHostTable& full_out) {
    const std::string path = make_unique_tmp_path();
    create_test_gguf(path, 2048u);

    const auto full = shelf::cvec::load_from_file(path.c_str(), 0u, UINT32_MAX, 1.0f, false);
    check(full.loaded, "full load succeeds");
    check(full.hidden == 2048u, "hidden == 2048");
    check(full.num_layers == 16u, "num_layers == 16");
    check(full.covers(12u) && full.covers(15u), "covers layers 12 and 15");
    check(full.covers_for_hidden(12u, 2048u) && !full.covers_for_hidden(12u, 1024u),
          "covers_for_hidden checks hidden");
    check(!full.covers(13u) && !full.covers(0u), "does not cover absent layers");
    check(std::fabs(full.scales[12] - 1.0f) < 1e-5f, "unit direction.12 has effective scale 1.0");
    check(std::fabs(full.scales[15] - 2.0f) < 1e-5f, "non-unit direction.15 preserves norm as scale");
    check(std::fabs(full.dirs[12u * 2048u + 0u] - 0.6f) < 1e-5f, "layer 12 dir[0] unit normalized");
    check(std::fabs(full.dirs[12u * 2048u + 1u] - 0.8f) < 1e-5f, "layer 12 dir[1] unit normalized");

    const auto filtered = shelf::cvec::load_from_file(path.c_str(), 12u, 13u, 0.5f, false);
    check(filtered.loaded, "filtered load succeeds");
    check(filtered.covers(12u) && !filtered.covers(15u), "layer filter restricts active set");
    check(std::fabs(filtered.scales[12] - 0.5f) < 1e-5f, "global scale multiplies norm");

    const auto zero_scale = shelf::cvec::load_from_file(path.c_str(), 0u, UINT32_MAX, 0.0f, false);
    check(!zero_scale.loaded, "scale == 0 leaves table unloaded");

    uint32_t r0 = 0, r1 = 0;
    check(shelf::cvec::parse_layer_range("12:29", r0, r1) && r0 == 12u && r1 == 29u,
          "parse range 12:29");
    check(shelf::cvec::parse_layer_range("12-29", r0, r1) && r0 == 12u && r1 == 29u,
          "parse range 12-29");
    check(shelf::cvec::parse_layer_range("18", r0, r1) && r0 == 18u && r1 == 18u,
          "parse single layer 18");
    check(!shelf::cvec::parse_layer_range("12,29", r0, r1), "reject comma-separated list");
    check(!shelf::cvec::parse_layer_range("29:12", r0, r1), "reject inverted range");

    std::remove(path.c_str());
    filtered_out = filtered;
    full_out = full;
}

void test_mixed_device_vectors() {
    const auto host = cvec_test::load({{"direction.0", 1}, {"direction.1", 30}});
    shelf::cvec::CvecDeviceTable table;
    check(shelf::cvec::upload_device_table_from(host, table, 0).ok() && table.valid(),
          "upload F16 and BF16 vectors");
    if (!table.valid()) return;
    shelf::bf16_t* data = nullptr;
    check(hipMalloc(&data, 2048u * sizeof(*data)) == hipSuccess, "allocate residual");
    if (!data) return;
    for (uint32_t layer = 0; layer < 2u; ++layer) {
        std::vector<shelf::bf16_t> h(2048u);
        h[0] = f32_to_bf16(-3.0f);
        h[1] = f32_to_bf16(4.0f);
        float scale = 0.0f;
        check(hipMemcpy(&scale, table.d_scales + layer, sizeof(scale), hipMemcpyDeviceToHost) == hipSuccess &&
              scale == 5.0f, "F16/BF16 device scale");
        check(hipMemcpy(data, h.data(), h.size() * sizeof(*data), hipMemcpyHostToDevice) == hipSuccess &&
              shelf::kernel::launch_cvec_project_bf16(data, 1u, 1u, 2048u, 2048u,
                  table.d_dirs + layer * 2048u, scale, nullptr) == hipSuccess &&
              hipMemcpy(h.data(), data, h.size() * sizeof(*data), hipMemcpyDeviceToHost) == hipSuccess &&
              bf16_to_f32(h[0]) == 12.0f && bf16_to_f32(h[1]) == -16.0f, "F16/BF16 projection");
    }
    check(hipFree(data) == hipSuccess, "release residual");
    check(shelf::cvec::destroy_device_table(table).ok(), "release mixed vectors");
}

void test_device_table_lifecycle(const shelf::cvec::CvecHostTable& filtered,
                                 const shelf::cvec::CvecHostTable& full) {
    {
        shelf::cvec::CvecDeviceTable dev_table;
        const auto up_st = shelf::cvec::upload_device_table_from(filtered, dev_table, 0);
        check(up_st.ok(), "upload_device_table_from succeeds");
        check(dev_table.valid() && dev_table.device_id == 0,
              "uploaded device table is valid on target device 0");
        const auto view = dev_table.view();
        check(view.covers(12u, 2048u) && !view.covers(15u, 2048u) && !view.covers(12u, 1024u),
              "device view covers check matches filtered table");

        float h_scale12 = 0.0f;
        check(hipMemcpy(&h_scale12, view.scales + 12u, sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "D2H readback of uploaded scale succeeds");
        check(std::fabs(h_scale12 - 0.5f) < 1e-5f, "uploaded device scale matches host table");

        shelf::cvec::CvecDeviceTable other;
        check(shelf::cvec::upload_device_table_from(full, other, 0).ok(),
              "upload second device table succeeds");
        dev_table = std::move(other);
        check(!other.valid() && other.d_dirs == nullptr && other.d_scales == nullptr &&
                  other.device_id == -1,
              "move-assigned source table is cleared");
        check(dev_table.valid() && dev_table.view().covers(15u, 2048u),
              "move-assigned target holds moved table");
        float h_scale15 = 0.0f;
        check(hipMemcpy(&h_scale15, dev_table.d_scales + 15u, sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "D2H readback after move assignment succeeds");
        check(std::fabs(h_scale15 - 2.0f) < 1e-5f, "moved device scale matches full table");

        const auto dn_st = shelf::cvec::destroy_device_table(dev_table);
        check(dn_st.ok() && !dev_table.valid(), "destroy_device_table frees and clears table");
        const auto dn_st2 = shelf::cvec::destroy_device_table(dev_table);
        check(dn_st2.ok(), "second destroy_device_table is idempotent");

        float* stray = nullptr;
        check(hipMalloc(&stray, sizeof(float) * 16u) == hipSuccess, "allocate stray partial buffer");
        dev_table.d_dirs = stray;
        dev_table.device_id = 0;
        check(!dev_table.valid(), "partial table is not valid");
        check(shelf::cvec::upload_device_table_from(filtered, dev_table, 0).ok(),
              "upload cleans up partial allocation before re-upload");
        check(dev_table.valid() && dev_table.d_dirs != nullptr && dev_table.d_scales != nullptr,
              "re-uploaded table after partial cleanup is valid");
    }
    check(hipDeviceSynchronize() == hipSuccess, "destructor cleanup leaves device healthy");
}

void run_gpu_project_case(float scale, uint32_t stride_pad) {
    constexpr uint32_t rows = 2u;
    constexpr uint32_t hc = 4u;
    constexpr uint32_t hidden = 2048u;
    const uint32_t row_stride = hc * hidden + stride_pad;
    const size_t total = static_cast<size_t>(rows) * row_stride;

    std::vector<float> h_dir(hidden, 0.0f);
    double norm2 = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) {
        h_dir[i] = std::sin(static_cast<float>(i) * 0.013f + 0.25f);
        norm2 += static_cast<double>(h_dir[i]) * static_cast<double>(h_dir[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
    for (uint32_t i = 0; i < hidden; ++i) h_dir[i] *= inv;

    std::vector<shelf::bf16_t> h_in(total);
    for (size_t i = 0; i < total; ++i) {
        const float v = std::cos(static_cast<float>(i) * 0.0071f - 0.4f) * 2.0f;
        h_in[i] = f32_to_bf16(v);
    }

    float* d_dir = nullptr;
    shelf::bf16_t* d_hyper = nullptr;
    check(hipMalloc(&d_dir, hidden * sizeof(float)) == hipSuccess, "hipMalloc dir");
    check(hipMalloc(&d_hyper, total * sizeof(shelf::bf16_t)) == hipSuccess, "hipMalloc hyper");
    if (d_dir == nullptr || d_hyper == nullptr) {
        if (d_dir != nullptr) (void)hipFree(d_dir);
        if (d_hyper != nullptr) (void)hipFree(d_hyper);
        return;
    }

    const bool h2d_ok =
        hipMemcpy(d_dir, h_dir.data(), hidden * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_hyper, h_in.data(), total * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess;
    check(h2d_ok, "hipMemcpy H2D");
    if (!h2d_ok) {
        (void)hipFree(d_dir);
        (void)hipFree(d_hyper);
        return;
    }

    const hipError_t launch_err = shelf::kernel::launch_cvec_project_bf16(
        d_hyper, rows, hc, hidden, row_stride, d_dir, scale, nullptr);
    check(launch_err == hipSuccess, "launch_cvec_project_bf16 succeeds");
    check(hipDeviceSynchronize() == hipSuccess, "hipDeviceSynchronize");

    std::vector<shelf::bf16_t> h_out(total);
    check(hipMemcpy(h_out.data(), d_hyper, total * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
          "hipMemcpy hyper D2H");

    float max_abs_err = 0.0f;
    float max_dot_err = 0.0f;
    bool pad_intact = true;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < hc; ++h) {
            const size_t base = static_cast<size_t>(r) * row_stride + static_cast<size_t>(h) * hidden;
            float dot_in = 0.0f;
            float dot_out = 0.0f;
            for (uint32_t i = 0; i < hidden; ++i) {
                dot_in += bf16_to_f32(h_in[base + i]) * h_dir[i];
                dot_out += bf16_to_f32(h_out[base + i]) * h_dir[i];
            }
            const float expected_dot = (1.0f - scale) * dot_in;
            max_dot_err = std::fmax(max_dot_err, std::fabs(dot_out - expected_dot));
            for (uint32_t i = 0; i < hidden; ++i) {
                const float ref = bf16_to_f32(h_in[base + i]) - scale * dot_in * h_dir[i];
                const float got = bf16_to_f32(h_out[base + i]);
                max_abs_err = std::fmax(max_abs_err, std::fabs(got - ref));
            }
        }
        const size_t pad_base = static_cast<size_t>(r) * row_stride + static_cast<size_t>(hc) * hidden;
        for (uint32_t p = 0; p < stride_pad; ++p) {
            if (h_out[pad_base + p].data != h_in[pad_base + p].data) pad_intact = false;
        }
    }
    check(max_abs_err < 0.05f, "BF16 projected elements match FP32 reference");
    check(max_dot_err < 0.05f, "projected streams match expected residual dot product");
    check(pad_intact, "row_stride padding remains unmodified");

    (void)hipFree(d_dir);
    (void)hipFree(d_hyper);
}

rt::Program build_hyper_apply_rmsnorm_program(uint32_t cvec_layer) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kWidth = kHc * kHidden;
    rt::PrimitiveGraph g;
    g.grouped_row_shape = rt::GroupedRowShape{0u, 0u};
    const rt::ValueId raw = g.alloc_value(kWidth);
    const rt::ValueId y_in = g.alloc_value(kHidden);
    const rt::ValueId inj = g.alloc_value(kHc);
    g.external_inputs = {raw, y_in, inj};
    const rt::ValueId applied = g.alloc_value(kWidth);
    {
        rt::HyperApplyNode n;
        n.shape = rt::RowwiseShapeKey{kWidth};
        n.hc = kHc;
        n.hidden = kHidden;
        n.cvec_layer = cvec_layer;
        auto& node = g.add_node(rt::PrimitiveNode{n});
        node.inputs = {raw, y_in, inj};
        node.outputs = {applied};
    }
    const rt::ValueId normed = g.alloc_value(kWidth);
    {
        rt::RmsNormNode n;
        n.shape = rt::RowwiseShapeKey{kWidth};
        n.eps = 1e-6f;
        n.group_size = kHidden;
        n.parameter_index = 0u;
        n.weight_mode = rt::RmsNormWeightMode::ONE_PLUS;
        auto& node = g.add_node(rt::PrimitiveNode{n});
        node.inputs = {applied};
        node.outputs = {normed};
    }
    g.external_outputs = {applied, normed};
    const std::vector<rt::WeightSlot> weights;
    const rt::WeightTableView view{weights.data(), weights.size()};
    auto built = rt::build_program(g, view, rt::RowBucket::R16,
                                   rt::ExecutionClass::DECODE,
                                   rt::ProgramBuildOptions{});
    if (!built.ok()) {
        std::printf("FAIL build_program: %s\n", built.status().message().c_str());
        std::exit(1);
    }
    return built.release();
}

void test_hyper_apply_rmsnorm_fusion_bypass(const shelf::cvec::CvecHostTable& filtered) {
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kWidth = kHc * kHidden;
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kBucketRows = 16u;
    constexpr float kEps = 1e-6f;

    const rt::Program prog_active = build_hyper_apply_rmsnorm_program(12u);
    const rt::Program prog_inactive = build_hyper_apply_rmsnorm_program(15u);

    std::vector<shelf::bf16_t> h_raw(static_cast<size_t>(kBucketRows) * kWidth);
    std::vector<shelf::bf16_t> h_y(static_cast<size_t>(kBucketRows) * kHidden);
    std::vector<shelf::bf16_t> h_inj(static_cast<size_t>(kBucketRows) * kHc);
    std::vector<shelf::bf16_t> h_w(kWidth);
    for (size_t i = 0; i < h_raw.size(); ++i) {
        h_raw[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.011f) * 1.5f);
    }
    for (size_t i = 0; i < h_y.size(); ++i) {
        h_y[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.017f) * 0.75f);
    }
    for (size_t i = 0; i < h_inj.size(); ++i) {
        h_inj[i] = f32_to_bf16(0.25f + 0.1f * static_cast<float>(i % kHc));
    }
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.005f) * 0.2f);
    }

    shelf::bf16_t* d_raw = nullptr;
    shelf::bf16_t* d_y = nullptr;
    shelf::bf16_t* d_inj = nullptr;
    shelf::bf16_t* d_w = nullptr;
    shelf::bf16_t* d_apply = nullptr;
    shelf::bf16_t* d_norm = nullptr;
    uint8_t* d_ws = nullptr;
    uint32_t* d_err = nullptr;
    rt::StaticParameterSlot* d_params = nullptr;
    const size_t ws_bytes = prog_active.workspace.total_bytes > 0u ? prog_active.workspace.total_bytes : 256u;
    check(hipMalloc(&d_raw, h_raw.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc raw");
    check(hipMalloc(&d_y, h_y.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc y");
    check(hipMalloc(&d_inj, h_inj.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc inj");
    check(hipMalloc(&d_w, h_w.size() * sizeof(shelf::bf16_t)) == hipSuccess, "malloc w");
    check(hipMalloc(&d_apply, static_cast<size_t>(kBucketRows) * kWidth * sizeof(shelf::bf16_t)) == hipSuccess, "malloc apply");
    check(hipMalloc(&d_norm, static_cast<size_t>(kBucketRows) * kWidth * sizeof(shelf::bf16_t)) == hipSuccess, "malloc norm");
    check(hipMalloc(&d_ws, ws_bytes) == hipSuccess, "malloc ws");
    check(hipMalloc(&d_err, sizeof(uint32_t)) == hipSuccess, "malloc err");
    check(hipMalloc(&d_params, sizeof(rt::StaticParameterSlot)) == hipSuccess, "malloc params");

    check(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d raw");
    check(hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d y");
    check(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d inj");
    check(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d w");

    rt::StaticParameterSlot param_slot{};
    param_slot.device_ptr = d_w;
    param_slot.elements = kWidth;
    param_slot.dtype = rt::ValueDType::BF16;
    check(hipMemcpy(d_params, &param_slot, sizeof(param_slot), hipMemcpyHostToDevice) == hipSuccess, "h2d params");

    shelf::cvec::CvecDeviceTable dev_table;
    check(shelf::cvec::upload_device_table_from(filtered, dev_table, 0).ok(), "upload table for bypass test");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "stream create");

    const void* inputs[3] = {d_raw, d_y, d_inj};
    void* outputs[2] = {d_apply, d_norm};
    ex::HostExecutionContext ctx{};
    ctx.host_parameters = &param_slot;
    ctx.parameters = d_params;
    ctx.host_parameter_count = 1u;
    ctx.parameter_count = 1u;
    ctx.workspace = d_ws;
    ctx.workspace_bytes = prog_active.workspace.total_bytes;
    ctx.error_word = d_err;
    ctx.actual_rows = kRows;
    ctx.bucket_m = kBucketRows;
    ctx.external_inputs = inputs;
    ctx.external_input_count = 3u;
    ctx.external_outputs = outputs;
    ctx.external_output_count = 2u;

    {
        ctx.cvec = {};
        auto res = ex::try_launch_hyper_apply_rmsnorm(prog_active, 0u, 2u, ctx, stream);
        check(res.ok() && res.value().kind == ex::OptimizedLaunchKind::Launched &&
                  res.value().dispatch_count == 2u,
              "cvec off allows fused hyper_apply_rmsnorm launch");
    }

    {
        ctx.cvec = dev_table.view();
        auto res = ex::try_launch_hyper_apply_rmsnorm(prog_inactive, 0u, 2u, ctx, stream);
        check(res.ok() && res.value().kind == ex::OptimizedLaunchKind::Launched &&
                  res.value().dispatch_count == 2u,
              "cvec inactive layer allows fused hyper_apply_rmsnorm launch");
    }

    {
        ctx.cvec = dev_table.view();
        auto res = ex::try_launch_hyper_apply_rmsnorm(prog_active, 0u, 2u, ctx, stream);
        check(res.ok() && res.value().kind == ex::OptimizedLaunchKind::NotApplicable,
              "cvec active layer bypasses fused hyper_apply_rmsnorm");

        ex::perf_stats_reset();
        const shelf::Status st = ex::execute_program(prog_active, ctx, stream);
        check(st.ok(), "execute_program with active cvec succeeds");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync active cvec program");
        check(ex::perf_stats_instance().physical_kernel_launches == 3u,
              "active cvec program runs 3 unfused launches (apply + cvec + rmsnorm)");

        const size_t elems = static_cast<size_t>(kRows) * kWidth;
        std::vector<shelf::bf16_t> got_apply(elems);
        std::vector<shelf::bf16_t> got_norm(elems);
        check(hipMemcpy(got_apply.data(), d_apply, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "d2h apply");
        check(hipMemcpy(got_norm.data(), d_norm, elems * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "d2h norm");

        const float* dir12 = filtered.dirs.data() + static_cast<size_t>(12u) * kHidden;
        const float scale12 = filtered.scales[12u];
        float max_apply_err = 0.0f;
        float max_norm_err = 0.0f;
        for (uint32_t r = 0u; r < kRows; ++r) {
            for (uint32_t h = 0u; h < kHc; ++h) {
                std::vector<float> applied_f(kHidden);
                float dot = 0.0f;
                const float inj_v = bf16_to_f32(h_inj[static_cast<size_t>(r) * kHc + h]);
                for (uint32_t i = 0u; i < kHidden; ++i) {
                    const size_t idx = static_cast<size_t>(r) * kWidth + static_cast<size_t>(h) * kHidden + i;
                    const float a = bf16_to_f32(h_raw[idx]) +
                                    bf16_to_f32(h_y[static_cast<size_t>(r) * kHidden + i]) * inj_v;
                    const float abf = bf16_to_f32(f32_to_bf16(a));
                    applied_f[i] = abf;
                    dot += abf * dir12[i];
                }
                double ss = 0.0;
                std::vector<float> proj_f(kHidden);
                for (uint32_t i = 0u; i < kHidden; ++i) {
                    const size_t idx = static_cast<size_t>(r) * kWidth + static_cast<size_t>(h) * kHidden + i;
                    const float p = bf16_to_f32(f32_to_bf16(applied_f[i] - scale12 * dot * dir12[i]));
                    proj_f[i] = p;
                    max_apply_err = std::fmax(max_apply_err, std::fabs(bf16_to_f32(got_apply[idx]) - p));
                    ss += static_cast<double>(p) * static_cast<double>(p);
                }
                const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(kHidden) + kEps));
                for (uint32_t i = 0u; i < kHidden; ++i) {
                    const size_t idx = static_cast<size_t>(r) * kWidth + static_cast<size_t>(h) * kHidden + i;
                    const float w = 1.0f + bf16_to_f32(h_w[static_cast<size_t>(h) * kHidden + i]);
                    const float ref_n = bf16_to_f32(f32_to_bf16(proj_f[i] * inv_rms * w));
                    max_norm_err = std::fmax(max_norm_err, std::fabs(bf16_to_f32(got_norm[idx]) - ref_n));
                }
            }
        }
        check(max_apply_err < 0.05f, "bypassed hyper_apply+cvec matches CPU reference");
        check(max_norm_err < 0.05f, "post-cvec rmsnorm matches CPU reference");
    }

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_params);
    (void)hipFree(d_err);
    (void)hipFree(d_ws);
    (void)hipFree(d_norm);
    (void)hipFree(d_apply);
    (void)hipFree(d_w);
    (void)hipFree(d_inj);
    (void)hipFree(d_y);
    (void)hipFree(d_raw);
}

}


struct TestCvecInRegsSmem {
    float red[8];
};

__global__ __launch_bounds__(256) void test_megakernel_cvec_in_regs_kernel(
    const shelf::bf16_t* in_hidden,
    const shelf::bf16_t* norm_w,
    shelf::bf16_t* out_projected,
    shelf::bf16_t* out_normed,
    uint32_t* out_active_flags,
    shelf::kernel::Qwen4_35bCvecArgs args,
    uint32_t layer_idx,
    float eps) {
    using namespace shelf::kernel;
    __shared__ TestCvecInRegsSmem s;
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t b0 = tid * 4u;
    const uint32_t b1 = b0 + 256u * 4u;
    const shelf::bf16_t* row_in = in_hidden + static_cast<size_t>(row) * kH;
    short4_t n0 = *reinterpret_cast<const short4_t*>(row_in + b0);
    short4_t n1 = *reinterpret_cast<const short4_t*>(row_in + b1);

    float cvec_s = 0.0f;
    const bool active = cvec_layer_active_uniform(args, layer_idx, cvec_s);
    if (tid == 0u) out_active_flags[row] = active ? 1u : 0u;
    if (active) {
        const float* const cvec_v = args.cvec_dirs + static_cast<size_t>(layer_idx) * kH;
        cvec_project_2048_in_regs(n0, n1, b0, b1, cvec_v, cvec_s, s, tid);
    }

    shelf::bf16_t* row_proj = out_projected + static_cast<size_t>(row) * kH;
    *reinterpret_cast<short4_t*>(row_proj + b0) = n0;
    *reinterpret_cast<short4_t*>(row_proj + b1) = n1;

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float x0 = bf16_short(n0[j]);
        const float x1 = bf16_short(n1[j]);
        sum += x0 * x0 + x1 * x1;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_down(sum, off, 32);
    if (lane == 0u) s.red[wave] = sum;
    lds_barrier();
    if (wave == 0u) {
        float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
        if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + eps);
    }
    lds_barrier();
    const float inv = s.red[0];
    const short4_t wv0 = *reinterpret_cast<const short4_t*>(norm_w + b0);
    const short4_t wv1 = *reinterpret_cast<const short4_t*>(norm_w + b1);
    short4_t ov0, ov1;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        ov0[j] = static_cast<short>(to_bf16((bf16_short(n0[j]) * inv) * (1.0f + bf16_short(wv0[j]))).data);
        ov1[j] = static_cast<short>(to_bf16((bf16_short(n1[j]) * inv) * (1.0f + bf16_short(wv1[j]))).data);
    }
    shelf::bf16_t* row_norm = out_normed + static_cast<size_t>(row) * kH;
    *reinterpret_cast<short4_t*>(row_norm + b0) = ov0;
    *reinterpret_cast<short4_t*>(row_norm + b1) = ov1;
}

void test_megakernel_in_regs_helper(bool unit_axis) {
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kLayers = 4u;
    constexpr float kEps = 1e-6f;
    const size_t total = static_cast<size_t>(kRows) * kH;

    std::vector<shelf::bf16_t> h_in(total);
    std::vector<shelf::bf16_t> h_nw(kH);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t i = 0u; i < kH; ++i) {
            const float v = std::sin(static_cast<float>(r * 131u + i) * 0.017f) * 1.3f;
            h_in[static_cast<size_t>(r) * kH + i] = f32_to_bf16(v);
        }
    }
    for (uint32_t i = 0u; i < kH; ++i) {
        h_nw[i] = f32_to_bf16(0.15f * std::cos(static_cast<float>(i) * 0.011f));
    }

    std::vector<float> h_dirs(static_cast<size_t>(kLayers) * kH, 0.0f);
    double nsq = 0.0;
    for (uint32_t i = 0u; i < kH; ++i) {
        const float d = std::cos(static_cast<float>(i) * 0.029f + 0.4f);
        h_dirs[static_cast<size_t>(2u) * kH + i] = d;
        nsq += static_cast<double>(d) * static_cast<double>(d);
    }
    const float inv_n = static_cast<float>(1.0 / std::sqrt(nsq));
    for (uint32_t i = 0u; i < kH; ++i) {
        h_dirs[static_cast<size_t>(2u) * kH + i] *= inv_n;
    }
    std::vector<float> h_scales(kLayers, 0.0f);
    h_scales[0] = 0.0f;
    h_scales[1] = -0.0f;
    h_scales[2] = 0.85f;
    h_scales[3] = 0.0f;
    if (unit_axis) {
        h_dirs.assign(h_dirs.size(), 0.0f);
        h_dirs[2u * kH] = 1.0f;
        h_scales[2] = 1.0f;
    }

    shelf::bf16_t* d_in = nullptr;
    shelf::bf16_t* d_nw = nullptr;
    shelf::bf16_t* d_proj = nullptr;
    shelf::bf16_t* d_norm = nullptr;
    shelf::bf16_t* d_prim = nullptr;
    float* d_dirs = nullptr;
    float* d_scales = nullptr;
    uint32_t* d_flags = nullptr;

    check(hipMalloc(&d_in, total * sizeof(shelf::bf16_t)) == hipSuccess, "in_regs malloc d_in");
    check(hipMalloc(&d_nw, kH * sizeof(shelf::bf16_t)) == hipSuccess, "in_regs malloc d_nw");
    check(hipMalloc(&d_proj, total * sizeof(shelf::bf16_t)) == hipSuccess, "in_regs malloc d_proj");
    check(hipMalloc(&d_norm, total * sizeof(shelf::bf16_t)) == hipSuccess, "in_regs malloc d_norm");
    check(hipMalloc(&d_prim, total * sizeof(shelf::bf16_t)) == hipSuccess, "in_regs malloc d_prim");
    check(hipMalloc(&d_dirs, h_dirs.size() * sizeof(float)) == hipSuccess, "in_regs malloc d_dirs");
    check(hipMalloc(&d_scales, h_scales.size() * sizeof(float)) == hipSuccess, "in_regs malloc d_scales");
    check(hipMalloc(&d_flags, kRows * sizeof(uint32_t)) == hipSuccess, "in_regs malloc d_flags");

    check(hipMemcpy(d_in, h_in.data(), total * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "in_regs h2d in");
    check(hipMemcpy(d_nw, h_nw.data(), kH * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "in_regs h2d nw");
    check(hipMemcpy(d_prim, h_in.data(), total * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess, "in_regs h2d prim");
    check(hipMemcpy(d_dirs, h_dirs.data(), h_dirs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "in_regs h2d dirs");
    check(hipMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "in_regs h2d scales");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "in_regs stream create");

    shelf::kernel::Qwen4_35bCvecArgs args{};
    args.cvec_dirs = d_dirs;
    args.cvec_scales = d_scales;
    args.cvec_layer_count = kLayers;

    hipLaunchKernelGGL(test_megakernel_cvec_in_regs_kernel, dim3(kRows), dim3(256u), 0, stream,
                       d_in, d_nw, d_proj, d_norm, d_flags, args, 2u, kEps);
    check(shelf::kernel::launch_cvec_project_bf16(
              d_prim, kRows, 1u, kH, kH, d_dirs + static_cast<size_t>(2u) * kH, h_scales[2], stream) == hipSuccess,
          "in_regs launch primitive cvec");
    check(hipStreamSynchronize(stream) == hipSuccess, "in_regs sync active");

    std::vector<shelf::bf16_t> got_proj(total), got_norm(total), got_prim(total);
    std::vector<uint32_t> got_flags(kRows, 0u);
    check(hipMemcpy(got_proj.data(), d_proj, total * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "in_regs d2h proj");
    check(hipMemcpy(got_norm.data(), d_norm, total * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "in_regs d2h norm");
    check(hipMemcpy(got_prim.data(), d_prim, total * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, "in_regs d2h prim");
    check(hipMemcpy(got_flags.data(), d_flags, kRows * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "in_regs d2h flags");

    for (uint32_t r = 0u; r < kRows; ++r) {
        check(got_flags[r] == 1u, "in_regs active layer flag == 1");
    }
    if (unit_axis) {
        for (size_t i = 0; i < total; ++i) {
            const auto expected = i % kH == 0 ? 0u : h_in[i].data;
            check(got_proj[i].data == expected && got_prim[i].data == expected,
                  "both projections zero only the first coordinate exactly");
        }
    }
    float max_prim_diff = 0.0f;
    for (size_t i = 0u; i < total; ++i) {
        const float e = std::fabs(bf16_to_f32(got_proj[i]) - bf16_to_f32(got_prim[i]));
        if (e > max_prim_diff) max_prim_diff = e;
    }
    check(max_prim_diff < 1e-2f, "in_regs cvec matches primitive cvec_project_bf16");

    float max_norm_err = 0.0f;
    for (uint32_t r = 0u; r < kRows; ++r) {
        double sq = 0.0;
        for (uint32_t i = 0u; i < kH; ++i) {
            const double x = static_cast<double>(bf16_to_f32(got_proj[static_cast<size_t>(r) * kH + i]));
            sq += x * x;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(kH) + static_cast<double>(kEps)));
        for (uint32_t i = 0u; i < kH; ++i) {
            const float x = bf16_to_f32(got_proj[static_cast<size_t>(r) * kH + i]);
            const float w = 1.0f + bf16_to_f32(h_nw[i]);
            const float ref = bf16_to_f32(f32_to_bf16((x * inv) * w));
            const float got = bf16_to_f32(got_norm[static_cast<size_t>(r) * kH + i]);
            const float e = std::fabs(got - ref);
            if (e > max_norm_err) max_norm_err = e;
        }
    }
    check(max_norm_err < 2e-2f, "in_regs subsequent rmsnorm reusing s.red matches reference");

    auto check_skip = [&](const char* label, shelf::kernel::Qwen4_35bCvecArgs a, uint32_t li) {
        hipLaunchKernelGGL(test_megakernel_cvec_in_regs_kernel, dim3(kRows), dim3(256u), 0, stream,
                           d_in, d_nw, d_proj, d_norm, d_flags, a, li, kEps);
        check(hipStreamSynchronize(stream) == hipSuccess, label);
        check(hipMemcpy(got_proj.data(), d_proj, total * sizeof(shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess, label);
        check(hipMemcpy(got_flags.data(), d_flags, kRows * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, label);
        bool all_zero = true;
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (got_flags[r] != 0u) all_zero = false;
        }
        check(all_zero, label);
        bool exact = true;
        for (size_t i = 0u; i < total; ++i) {
            if (got_proj[i].data != h_in[i].data) {
                exact = false;
                break;
            }
        }
        check(exact, label);
    };

    check_skip("cvec_layer_active_uniform skips scale == +0.0f", args, 0u);
    check_skip("cvec_layer_active_uniform skips scale == -0.0f", args, 1u);
    check_skip("cvec_layer_active_uniform skips li >= cvec_layer_count", args, kLayers);
    shelf::kernel::Qwen4_35bCvecArgs null_dirs = args;
    null_dirs.cvec_dirs = nullptr;
    check_skip("cvec_layer_active_uniform skips dirs == nullptr", null_dirs, 2u);

    (void)hipStreamDestroy(stream);
    (void)hipFree(d_flags);
    (void)hipFree(d_scales);
    (void)hipFree(d_dirs);
    (void)hipFree(d_prim);
    (void)hipFree(d_norm);
    (void)hipFree(d_proj);
    (void)hipFree(d_nw);
    (void)hipFree(d_in);
}

int main() {
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    shelf::cvec::CvecHostTable filtered;
    shelf::cvec::CvecHostTable full;
    test_gguf_loader_cpu(filtered, full);
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        if (g_failures != 0) {
            std::printf("test_cvec: %d CPU failure(s)\n", g_failures);
            return 1;
        }
        std::printf("SKIP: no HIP device available\n");
        return 77;
    }
    test_mixed_device_vectors();
    test_device_table_lifecycle(filtered, full);
    run_gpu_project_case(1.0f, 0u);
    run_gpu_project_case(0.5f, 64u);
    test_hyper_apply_rmsnorm_fusion_bypass(filtered);
    test_megakernel_in_regs_helper(false);
    test_megakernel_in_regs_helper(true);
    if (g_failures != 0) {
        std::printf("test_cvec: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_cvec: PASS\n");
    return 0;
}
