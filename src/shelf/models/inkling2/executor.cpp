#include <shelf/models/inkling2/executor.h>
#include <shelf/models/inkling2/exl3_decode.h>
#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/gpu/staged_upload.h>
#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace shelf::inkling2 {
namespace {

constexpr int chunk_size = 2048;
constexpr int logits_tile = 8;

Status invalid(const char* message) {
    return Status::invalid_argument(message, __FILE__, __LINE__);
}

Status hip_status(hipError_t result, const char* operation) {
    return result == hipSuccess ? Status::make_ok()
                                : Status::hip_error(operation, hipGetErrorString(result), __FILE__, __LINE__);
}

Status execution_status(hipStream_t stream) {
    const auto launch = hipGetLastError();
    const auto finish = hipStreamSynchronize(stream);
    return launch == hipSuccess ? hip_status(finish, "inkling2 stream")
                                : hip_status(launch, "inkling2 kernel launch");
}

}

DecodeGraph::~DecodeGraph() { shutdown(); }

Status DecodeGraph::shutdown() {
    if (!exec && !capture) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(device);
    if (!scope.ok()) return scope.status();
    auto status = Status::make_ok();
    auto merge = [&](hipError_t error, const char* operation) {
        auto next = hip_status(error, operation);
        if (!next.ok()) status = status.ok() ? next : status.with_context(next.message());
    };
    if (exec) merge(hipGraphExecDestroy(exec), "inkling2 destroy decode graph");
    if (capture) merge(hipStreamDestroy(capture), "inkling2 destroy capture stream");
    exec = nullptr;
    capture = nullptr;
    return status;
}

Result<ModelWeights> ModelWeights::load(const std::string& dir, gpu::GpuArena& arena,
                                        hipStream_t stream) {
    auto ckpt = HostCheckpoint::open(dir);
    if (!ckpt.ok()) return ckpt.status();
    const auto& host = ckpt.value();
    ModelWeights out;
    out.config_ = host.config();
    out.device_ = arena.device();
    const auto& c = out.config_;
    auto supported = [](Heads h) { return h.query <= 128 && h.dim <= 128; };
    if (!supported(c.full) || !supported(c.swa) || c.hidden > 16384 ||
        c.intermediate > 16384 || c.experts > 1024 || c.top_k > 32 || c.kernel > 32 ||
        c.d_rel > 128 || c.extent > 1048576 || c.max_length > 1048576 || c.vocab > 1048576)
        return Status::unsupported("inkling2: GPU geometry outside supported bounds", __FILE__, __LINE__);

    auto device = gpu::ScopedDevice::create(arena.device());
    if (!device.ok()) return device.status();
    hipDeviceProp_t props{};
    auto device_status = hip_status(hipGetDeviceProperties(&props, arena.device()), "inkling2 GPU properties");
    if (!device_status.ok()) return device_status;
    if (!gpu::is_rdna4_arch_name(props.gcnArchName))
        return Status::unsupported("inkling2: requires RDNA4 (gfx1201 / gfx1200)", __FILE__, __LINE__);
    auto kernels = hip_status(gpu_ops::prepare(), "inkling2 prepare kernels");
    if (!kernels.ok()) return kernels;
    const std::string root = "model.llm.";
    std::map<std::string, gpu::DeviceAllocationView> allocations;
    for (const auto& [name, spec] : host.plan()) {
        if (spec.scheme == Scheme::Exl3) continue;
        auto bytes = host.bytes(name);
        if (!bytes.ok()) return bytes.status();
        if (spec.scheme == Scheme::Nvfp4 &&
            (name.ends_with("_amax") || name.ends_with("_outer_scale_denominator"))) {
            const bool denom = name.ends_with("_outer_scale_denominator");
            for (std::size_t i = 0; i < bytes.value().size(); i += sizeof(float)) {
                float x;
                std::memcpy(&x, bytes.value().data() + i, sizeof(x));
                if (!std::isfinite(x) || x < 0 || (denom && x == 0))
                    return invalid("inkling2: invalid NVFP4 outer scale").with_context(name);
            }
        }
        if (spec.scheme == Scheme::Int8W32) {
            if (spec.shape.size() != 2u || spec.shape[0] == 0u || spec.shape[1] == 0u) {
                return invalid("inkling2: invalid int8_w32 shape").with_context(name);
            }
            if (name.ends_with(".int8_w32")) {
                const std::string partner = name + "_scales";
                if (spec.dtype != io::SType::I8 || (spec.shape[1] % 32u) != 0u ||
                    bytes.value().size() != spec.shape[0] * spec.shape[1] ||
                    !host.plan().contains(partner) ||
                    host.plan().at(partner).shape != std::vector<std::size_t>{spec.shape[0], spec.shape[1] / 32u}) {
                    return invalid("inkling2: invalid int8_w32 codes tensor").with_context(name);
                }
            } else if (name.ends_with(".int8_w32_scales")) {
                const std::string partner = name.substr(0, name.size() - std::string_view("_scales").size());
                if (spec.dtype != io::SType::F16 ||
                    bytes.value().size() != spec.shape[0] * spec.shape[1] * sizeof(std::uint16_t) ||
                    !host.plan().contains(partner) ||
                    host.plan().at(partner).shape != std::vector<std::size_t>{spec.shape[0], spec.shape[1] * 32u}) {
                    return invalid("inkling2: invalid int8_w32 scales tensor").with_context(name);
                }
                for (std::size_t i = 0; i < bytes.value().size(); i += sizeof(std::uint16_t)) {
                    std::uint16_t bits;
                    std::memcpy(&bits, bytes.value().data() + i, sizeof(bits));
                    if ((bits & 0x7C00u) == 0x7C00u ||
                        ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u)) {
                        return invalid("inkling2: invalid int8_w32 scale").with_context(name);
                    }
                }
            } else {
                return invalid("inkling2: unexpected int8_w32 tensor").with_context(name);
            }
        }
        auto view = arena.allocate_aligned(bytes.value().size(), 16);
        if (!view.ok()) return view.status().with_context(name);
        allocations.emplace(name, view.value());
    }
    gpu::ScopedStagedH2DUploader upload_scope;
    for (const auto& [name, view] : allocations) {
        const auto bytes = host.bytes(name).value();
        auto status = gpu::staged_upload_h2d(view.data(), bytes.data(), bytes.size(), stream);
        if (!status.ok()) {
            const auto drained = hip_status(hipStreamSynchronize(stream), "inkling2 upload drain");
            return drained.ok() ? status.with_context(name) : drained.with_context(status.message());
        }
    }
    auto synced = execution_status(stream);
    if (!synced.ok()) return synced;

    auto matrix = [&](const char* name, weights::MatrixWeight& w) -> Status {
        auto view = gpu::Tensor::create<bf16_t>(allocations.at(root + name), {c.vocab, c.hidden}, {c.hidden, 1});
        if (!view.ok()) return view.status();
        w.bf16 = view.release();
        w.rows = c.vocab;
        w.cols = w.k_padded = c.hidden;
        return Status::make_ok();
    };
    Status status = Status::make_ok();
    if (host.plan().contains(root + "embed.int8_w32")) {
        auto codes = gpu::Tensor::create<std::int8_t>(
            allocations.at(root + "embed.int8_w32"), {c.vocab, c.hidden}, {c.hidden, 1});
        if (!codes.ok()) return codes.status();
        auto scales = gpu::Tensor::create<std::uint16_t>(
            allocations.at(root + "embed.int8_w32_scales"), {c.vocab, c.hidden / 32},
            {c.hidden / 32, 1});
        if (!scales.ok()) return scales.status();
        out.embedding_.encoding = weights::MatrixEncoding::Int8W32;
        out.embedding_.codes = codes.release();
        out.embedding_.scales = scales.release();
        out.embedding_.rows = c.vocab;
        out.embedding_.cols = out.embedding_.k_padded = c.hidden;
        out.embedding_.codes_row_stride_bytes = c.hidden;
        out.embedding_.scale_row_stride_bytes = static_cast<std::uint32_t>((c.hidden / 32) * 2u);
        out.embedding_.storage_scale_stride_bytes = out.embedding_.scale_row_stride_bytes;
        weights::apply_default_compute_spec(out.embedding_);
    } else {
        status = matrix("embed.weight", out.embedding_);
        if (!status.ok()) return status;
    }
    auto exl_matrix = [&](const std::string& stem, weights::MatrixWeight& w) -> Status {
        auto load = [&](const char* suffix, gpu::Tensor& dst) -> Status {
            const auto name = root + stem + suffix;
            const auto& shape = host.plan().at(name).shape;
            const auto bytes = host.bytes(name).value();
            auto view = arena.allocate_aligned(bytes.size(), 16);
            if (!view.ok()) return view.status();
            auto tensor = gpu::Tensor::create<std::uint16_t>(view.value(), {bytes.size() / 2}, {1});
            if (!tensor.ok()) return tensor.status();
            dst = tensor.release();
            std::vector<std::uint16_t> packed;
            const void* src = bytes.data();
            if (shape.size() == 3) {
                w.cols = w.k_padded = shape[0] * 16;
                w.rows = shape[1] * 16;
                w.exl3_ka = shape[2] / 16;
                packed.resize(bytes.size() / 2);
                if (!quantization::exl3::exl3_tiles_to_nmajor(
                        reinterpret_cast<const std::uint16_t*>(src), shape[0], shape[1], w.exl3_ka,
                        packed.data(), 4)) return invalid("inkling2: invalid trellis");
                src = packed.data();
            }
            return gpu::staged_upload_h2d_blocking(dst.data<void>(), src, bytes.size(), stream)
                .with_context("inkling2 EXL3 upload");
        };
        w.encoding = weights::MatrixEncoding::Exl3;
        weights::apply_default_compute_spec(w);
        auto st = load(".trellis", w.codes);
        if (st.ok()) st = load(".suh", w.exl3_suh);
        if (st.ok()) st = load(".svh", w.exl3_svh);
        if (st.ok()) st = load(".mul1", w.exl3_marker);
        return st;
    };
    status = c.exl3 ? exl_matrix("unembed", out.lm_head_) : matrix("unembed.weight", out.lm_head_);
    if (!status.ok()) return status;
    auto ptr = [&](const std::string& name) { return allocations.at(root + name).data(); };
    auto fp = [&](const std::string& name) { return static_cast<const float*>(ptr(name)); };
    auto bf = [&](const std::string& name) { return static_cast<const bf16_t*>(ptr(name)); };
    auto i8 = [&](const std::string& name) { return static_cast<const std::int8_t*>(ptr(name)); };
    auto f16 = [&](const std::string& name) { return static_cast<const fp16_t*>(ptr(name)); };
    out.embed_norm_ = bf("embed_norm.weight");
    out.norm_ = bf("norm.weight");
    out.output_query_ = fp("attn_res.output_query");
    const auto* am = fp("middle_cycle_cross_pass_queries");
    const auto* km = fp("middle_cycle_cross_pass_kv_queries");
    for (std::size_t i = 0; i < c.layers; ++i) {
        auto& l = out.layers_[i];
        const std::string prefix = "layers." + std::to_string(i) + ".";
        auto b = [&](const std::string& name) { return bf(prefix + name); };
        if (i > 0) {
            const auto* q = fp("attn_res.attn_queries." + std::to_string(i - 1));
            for (std::size_t s = 0; s < 3; ++s) l.attn_query[s] = q + (c.local[i] ? 0 : s * c.hidden);
        }
        l.mlp_query = fp("attn_res.mlp_queries." + std::to_string(i));
        if (c.local[i]) l.attn_norm.fill(b("attn_norm.weight"));
        else l.attn_norm = {b("q_input_norm.weight"), b("k_input_norm.weight"), b("v_input_norm.weight")};
        l.mlp_norm = b("mlp_norm.weight");
        if (c.exl3) {
            const std::array names{"wq_du", "wk_dv", "wv_dv", "wo_ud"};
            for (unsigned j = 0; j < names.size(); ++j) {
                status = exl_matrix(prefix + "attn." + names[j], l.projections[j]);
                if (!status.ok()) return status;
            }
        } else {
            l.q = b("attn.wq_du.weight"); l.k = b("attn.wk_dv.weight"); l.v = b("attn.wv_dv.weight");
            l.o = b("attn.wo_ud.weight");
        }
        l.r = b("attn.wr_du.weight");
        if (host.plan().contains(root + prefix + "attn.gate_attn.int8_w32")) {
            l.gate = nullptr;
            l.gate_codes = i8(prefix + "attn.gate_attn.int8_w32");
            l.gate_scales = f16(prefix + "attn.gate_attn.int8_w32_scales");
        } else {
            l.gate = b("attn.gate_attn.weight");
            l.gate_codes = nullptr;
            l.gate_scales = nullptr;
        }
        l.sink = b("attn.attn_sink_proj.weight");
        l.q_scale = b("attn.q_l2_clip.scale"); l.r_scale = b("attn.rel_l2_clip.scale");
        l.relative = b("attn.rel_logits_proj.proj");
        l.attn_conv = b("attn_sconv.weight"); l.mlp_conv = b("mlp_sconv.weight");
        if (c.local[i]) {
            l.k_conv = b("attn.k_sconv.weight"); l.v_conv = b("attn.v_sconv.weight");
        } else {
            l.k_conv = b("attn.k_sconv.static_w"); l.v_conv = b("attn.v_sconv.static_w");
            l.k_taps = b("attn.k_sconv.weight_proj"); l.v_taps = b("attn.v_sconv.weight_proj");
        }
        l.router = b("mlp.gate.weight");
        l.router_bias = fp(prefix + "mlp.gate.bias");
        if (i >= c.core_start && i < c.core_end) {
            l.attn_message = am + 2 * (i - c.core_start) * c.hidden;
            l.kv_message = km + 2 * (i - c.core_start) * c.hidden;
            const std::array<std::string, 4> streams{"attn", "k", "v", "mlp"};
            for (std::size_t s = 0; s < streams.size(); ++s) {
                const auto p = "controllers." + streams[s] + ".";
                auto& ctrl = l.controllers[s];
                ctrl = {};
                ctrl.norm = s == 3 ? l.mlp_norm : l.attn_norm[s];
                auto bind_ctrl = [&](const char* part, const bf16_t*& bf_dst,
                                     const std::int8_t*& i8_dst, const fp16_t*& f16_dst) {
                    const std::string stem = prefix + p + part;
                    if (host.plan().contains(root + stem + ".int8_w32")) {
                        bf_dst = nullptr;
                        i8_dst = i8(stem + ".int8_w32");
                        f16_dst = f16(stem + ".int8_w32_scales");
                    } else {
                        bf_dst = bf(stem);
                        i8_dst = nullptr;
                        f16_dst = nullptr;
                    }
                };
                bind_ctrl("down_weight", ctrl.down, ctrl.down_codes, ctrl.down_scales);
                bind_ctrl("gain_weight", ctrl.gain, ctrl.gain_codes, ctrl.gain_scales);
                bind_ctrl("forget_weight", ctrl.forget, ctrl.forget_codes, ctrl.forget_scales);
            }
        }
        auto packed = [&](const char* part, int rows, int cols) {
            const auto name = prefix + "mlp.experts." + part + "_weight";
            const bool nv = host.plan().at(root + name).scheme == Scheme::Nvfp4;
            return gpu_ops::Packed{static_cast<const std::uint8_t*>(ptr(name)),
                                   static_cast<const std::uint8_t*>(ptr(name + "_scale")),
                                   nv ? fp(name + "_amax") : nullptr,
                                   nv ? fp(name + "_outer_scale_denominator") : nullptr, rows, cols};
        };
        if (!c.exl3) {
            l.gate_up = packed("w13", 2 * c.intermediate, c.hidden);
            l.down = packed("w2", c.hidden, c.intermediate);
        } else for (unsigned j = 0; j < 2; ++j) {
            auto& w = l.exl_experts[j];
            w.k = j ? c.intermediate : c.hidden;
            w.n = j ? c.hidden : 2 * c.intermediate;
            for (const std::string part : {"trellis", "suh", "svh"}) {
                auto name = [&](unsigned e) {
                    return root + prefix + "mlp.experts." + std::to_string(e) + (j ? ".w2." : ".w13.") + part;
                };
                const auto stride = host.bytes(name(0)).value().size();
                auto view = arena.allocate_aligned(c.experts * stride, 16);
                if (!view.ok()) return view.status();
                auto* dest = static_cast<std::byte*>(view.value().data());
                (part == "suh" ? w.suh : part == "svh" ? w.svh : w.trellis) = dest;
                for (unsigned e = 0; e < c.experts; ++e) {
                    const auto bytes = host.bytes(name(e)).value();
                    status = gpu::staged_upload_h2d(dest + e * stride, bytes.data(), stride, stream)
                                 .with_context("inkling2 expert upload");
                    if (!status.ok()) return status;
                }
            }
        }
    }
    status = execution_status(stream);
    if (!status.ok()) return status;
    status = upload_scope.shutdown();
    if (!status.ok()) return status;
    return out;
}

Result<Executor> Executor::create(std::shared_ptr<const ModelWeights> weights, gpu::GpuArena& arena,
                                 std::size_t max_tokens, hipStream_t stream, KvCacheDtype kv_dtype) {
    if (!weights || weights->device_ != arena.device() || !max_tokens || max_tokens > weights->config_.max_length)
        return invalid("inkling2: invalid state device or context length");
    auto device = gpu::ScopedDevice::create(arena.device());
    if (!device.ok()) return device.status();
    Executor out;
    const int weights_device = weights->device_;
    out.weights_ = std::move(weights);
    out.stream_ = stream;
    out.limit_ = max_tokens;
    out.kv_dtype_ = kv_dtype;
    if (const char* kv_env = std::getenv("SHELF_INKLING2_KV_DTYPE")) {
        const std::string_view v(kv_env);
        if (v == "bf16") out.kv_dtype_ = KvCacheDtype::Bf16;
        else if (v == "rotg4" || v == "rotg4:k4v4") out.kv_dtype_ = KvCacheDtype::RotG4;
        else return invalid("inkling2: invalid SHELF_INKLING2_KV_DTYPE");
    }
    const char* path = std::getenv("SHELF_INKLING2_EXPERTS");
    if (!path || std::string_view(path) == "fast") out.fast_experts_ = true;
    else if (std::string_view(path) != "reference") return invalid("inkling2: invalid SHELF_INKLING2_EXPERTS");
    const auto& c = out.weights_->config_;
    out.decode_ = out.fast_experts_ && decode_ops::supports(c);
    const char* graph = std::getenv("SHELF_INKLING2_GRAPH");
    if (graph && std::string_view(graph) != "0" && std::string_view(graph) != "1")
        return invalid("inkling2: invalid SHELF_INKLING2_GRAPH");
    if (out.decode_ && (!graph || std::string_view(graph) == "1")) {
        out.graph_ = std::make_unique<DecodeGraph>();
        out.graph_->device = weights_device;
    }
    if (const char* mode = std::getenv("SHELF_INKLING2_EXL3_EXPERTS")) {
        const std::string_view value(mode);
        if (value == "plain") out.exl_experts_mode_ = 0;
        else if (value == "fused") out.exl_experts_mode_ = 1;
        else if (value == "rotated") out.exl_experts_mode_ = 2;
        else return invalid("inkling2: invalid SHELF_INKLING2_EXL3_EXPERTS");
    }
    if (const char* trace = std::getenv("SHELF_INKLING2_FEATURES")) {
        out.host_trace_ = std::string_view(trace) == "1";
        out.trace_ = out.host_trace_ || std::string_view(trace) == "device";
    }
    if (const char* splits = std::getenv("SHELF_INKLING2_EXL3_SPLITS")) {
        int a, b, c2, d2;
        if (std::sscanf(splits, "%d,%d,%d,%d", &a, &b, &c2, &d2) != 4 || std::min({a, b, c2, d2}) < 1 ||
            std::max({a, b, c2, d2}) > 4)
            return invalid("inkling2: invalid SHELF_INKLING2_EXL3_SPLITS");
        out.exl_splits_ = {a, b, c2, d2};
    }
    if (const char* value = std::getenv("SHELF_INKLING2_GROUPED_MIN")) {
        const int rows = std::atoi(value);
        if (rows < 2 || rows > 2048) return invalid("inkling2: invalid SHELF_INKLING2_GROUPED_MIN");
        out.grouped_min_ = rows;
    }
    out.batch_ = std::min<std::size_t>(max_tokens, chunk_size);
    out.plan_ = visits(c);
    auto layout = [&](std::byte* memory) {
        std::size_t offset = 0;
        auto take = [&]<class T>(T*& dst, std::size_t count) {
            offset = (offset + 15) & ~std::size_t{15};
            dst = memory ? reinterpret_cast<T*>(memory + offset) : nullptr;
            offset += count * sizeof(T);
        };
        const std::size_t b = out.batch_;
        const auto d = c.hidden;
        const auto heads = std::max(c.full.query, c.swa.query);
        const auto head_dim = std::max(c.full.dim, c.swa.dim);
        const auto q = std::max(c.full.query * c.full.dim, c.swa.query * c.swa.dim);
        const auto kv = std::max(c.full.kv * c.full.dim, c.swa.kv * c.swa.dim);
        const auto r = heads * c.d_rel;
        auto& w = out.work_;
        take(w.tokens, b);
        take(w.control, 2); take(w.counter, 1);
        take(w.decode_mixed, decode_ops::max_streams * d); take(w.decode_message, decode_ops::max_streams * d);
        take(w.decode_rank, decode_ops::max_streams * decode_ops::gate_rank);
        take(w.decode_pair, decode_ops::max_streams * 2 * d);
        take(w.stack, b * gpu_ops::stack_rows * d);
        take(w.prelude, b * d); take(w.bank, 2 * b * d); take(w.attn, 3 * b * d); take(w.mlp, b * d);
        take(w.mixed, b * d); take(w.message, b * d); take(w.pair, 2 * b * d); take(w.rank, b * c.gate_rank);
        take(w.q, b * q); take(w.k, b * kv); take(w.v, b * kv); take(w.r, b * r);
        take(w.gate, b * q); take(w.sink, b * heads); take(w.attended, b * q);
        take(w.k_taps, b * c.full.kv * c.kernel); take(w.v_taps, b * c.full.kv * c.kernel);
        take(w.kv_conv, b * kv); take(w.chunk_keys, b * kv); take(w.chunk_values, b * kv);
        take(w.attention_partial, std::min<std::size_t>(b, gpu_ops::attention_batch - 1)
                                  * heads * gpu_ops::attention_splits * (head_dim + 2));
        take(w.attn_out, b * d); take(w.conv_out, b * d); take(w.mlp_out, b * d);
        take(w.router, b * c.experts); take(w.experts, b * c.top_k); take(w.routes, b * c.top_k);
        take(w.expert_counts, c.experts); take(w.expert_routes, b * c.experts);
        take(w.expert_tiles, 1 + c.experts + b * c.top_k / gpu_ops::expert_tile);
        const bool wide = !c.exl3 && out.fast_experts_ && d % 64 == 0 && c.intermediate % 64 == 0;
        if (wide && b >= 64) take(w.expert_slots, b * d * c.top_k);
        take(w.expert_out, (wide ? std::min<std::size_t>(b, 63) : b)
                           * std::max(2 * c.intermediate, d) * c.top_k);
        take(w.active, b * c.intermediate * c.top_k);
        if (c.exl3) {
            const std::size_t k = std::max(q, d), rows = out.weights_->lm_head_.rows, tiles = c.experts + b * c.top_k / 16 + 1;
            take(w.codes, b * k); take(w.scales, b * k / 128);
            out.exl_accum_ = std::max(b * k, std::min<std::size_t>(b, logits_tile) * rows);
            take(w.accum, out.exl_accum_);
            take(w.grouped, tiles * 16 * std::max<std::size_t>(d, 2 * c.intermediate));
            take(w.group_expert, tiles); take(w.group_rows, tiles); take(w.group_count, 1); take(w.group_begin, c.experts);
            if (out.exl_experts_mode_ > 1) { take(w.pre_codes, tiles * 16 * std::max<std::size_t>(d, 2 * c.intermediate)); take(w.pre_scales, tiles * 16 * std::max<std::size_t>(d, 2 * c.intermediate) / 128); }
            take(w.row_token, tiles * 16); take(w.route_token, tiles * 16); take(w.route_row, b * c.top_k);
            take(w.exl_tiles, tiles + 1);
            take(w.exl_partial, 4 * 8 * 3072);
            if (b >= 256) {
                const auto layout = kernel::exl3_detail::mul24::make_workspace_layout(
                    static_cast<std::uint32_t>(b), 3072, 3072, std::uint64_t{1} << 40, std::uint64_t{1} << 40,
                    std::uint64_t{1} << 40);
                out.exl_xrot_bytes_ = layout.xrot_bytes;
                out.exl_acc_bytes_ = layout.accum_bytes;
                take(w.exl_xrot, layout.xrot_bytes); take(w.exl_acc, layout.accum_bytes);
                take(w.exl_plane, std::size_t{3072} * 3072); take(w.exl_rowscale, b);
            }
        }
        if (out.trace_) take(w.feat, b * 4 * d);
        take(w.logits, std::min<std::size_t>(b, logits_tile) * (c.exl3 ? out.weights_->lm_head_.rows : c.unpadded_vocab));
        out.kv_bytes_ = 0;
        auto take64 = [&]<class T>(T*& dst, std::size_t count) {
            offset = (offset + 63) & ~std::size_t{63};
            dst = memory ? reinterpret_cast<T*>(memory + offset) : nullptr;
            offset += count * sizeof(T);
        };
        for (const Visit& visit : out.plan_) {
            auto& state = out.state_[visit.cache_slot];
            const auto h = visit.sliding ? c.swa : c.full;
            const auto width = h.kv * h.dim;
            state.capacity = visit.sliding
                ? std::min(max_tokens, c.window + static_cast<std::size_t>(kInkling2SwaRewindMargin))
                : max_tokens;
            state.window = visit.sliding ? static_cast<int>(std::min(max_tokens, c.window)) : 0;
            const bool use_rot = (!visit.sliding && out.kv_dtype_ == KvCacheDtype::RotG4 && h.dim == 128);
            if (use_rot) {
                state.key = nullptr;
                state.value = nullptr;
                const std::size_t slots = static_cast<std::size_t>(state.capacity) * h.kv;
                const std::size_t code_u16 = slots * 32u;
                const std::size_t scale_u16 = slots * 4u;
                out.kv_bytes_ += 2u * (code_u16 + scale_u16) * sizeof(std::uint16_t);
                take64(state.k_rot_codes, code_u16);
                take64(state.k_rot_scales, scale_u16);
                take64(state.v_rot_codes, code_u16);
                take64(state.v_rot_scales, scale_u16);
            } else {
                state.k_rot_codes = nullptr;
                state.k_rot_scales = nullptr;
                state.v_rot_codes = nullptr;
                state.v_rot_scales = nullptr;
                out.kv_bytes_ += 2 * width * state.capacity * sizeof(bf16_t);
                take(state.key, width * state.capacity); take(state.value, width * state.capacity);
            }
            take(state.k_conv, gpu_ops::history_ring * width); take(state.v_conv, gpu_ops::history_ring * width);
            take(state.attn_conv, gpu_ops::history_ring * d); take(state.mlp_conv, gpu_ops::history_ring * d);
        }
        return offset;
    };
    auto bytes = layout(nullptr);
    const auto used = (arena.used() + 63) & ~std::size_t{63};
    const auto remaining = used < arena.capacity() ? arena.capacity() - used : 0;
    while (out.batch_ > 1 && bytes > remaining) {
        out.batch_ /= 2;
        bytes = layout(nullptr);
    }
    auto view = arena.allocate_aligned(bytes, 64);
    if (!view.ok()) return view.status();
    layout(static_cast<std::byte*>(view.value().data()));
    auto cleared = hip_status(hipMemsetAsync(out.work_.counter, 0, sizeof(unsigned), stream), "inkling2 clear counter");
    if (!cleared.ok()) return cleared;
    if (c.exl3 && out.decode_ && !out.trace_ && inkling2_mcu_decode_enabled(out.weights_->device())) {
        const auto& mw_ref = *out.weights_;
        Inkling2McuInitDesc init{};
        init.device = mw_ref.device();
        std::array<Inkling2McuLayerDesc, Config::layers> mcu_layers{};
        for (std::size_t i = 0; i < Config::layers; ++i) {
            const auto& src = mw_ref.layers_[i];
            auto& dst = mcu_layers[i];
            for (std::size_t s_i = 0; s_i < 3u; ++s_i) {
                dst.attn_query[s_i] = src.attn_query[s_i];
                dst.attn_norm[s_i] = src.attn_norm[s_i];
            }
            dst.mlp_query = src.mlp_query;
            dst.attn_message = src.attn_message;
            dst.kv_message = src.kv_message;
            dst.router_bias = src.router_bias;
            dst.mlp_norm = src.mlp_norm;
            dst.r = src.r;
            dst.gate = src.gate;
            dst.gate_codes = src.gate_codes;
            dst.gate_scales = src.gate_scales;
            dst.sink = src.sink;
            dst.q_scale = src.q_scale;
            dst.r_scale = src.r_scale;
            dst.relative = src.relative;
            dst.attn_conv = src.attn_conv;
            dst.mlp_conv = src.mlp_conv;
            dst.k_conv = src.k_conv;
            dst.v_conv = src.v_conv;
            dst.k_taps = src.k_taps;
            dst.v_taps = src.v_taps;
            dst.router = src.router;
            for (std::size_t c_i = 0; c_i < 4u; ++c_i) dst.controllers[c_i] = src.controllers[c_i];
            auto fill_dense = [](const weights::MatrixWeight& mw) {
                return Inkling2McuExl3DenseDesc{
                    reinterpret_cast<const uint32_t*>(mw.codes.data<std::uint16_t>()),
                    mw.exl3_suh.data<std::uint16_t>(),
                    mw.exl3_svh.data<std::uint16_t>(),
                    mw.rows,
                    mw.cols,
                };
            };
            dst.proj_q = fill_dense(src.projections[0]);
            dst.proj_k = fill_dense(src.projections[1]);
            dst.proj_v = fill_dense(src.projections[2]);
            dst.proj_o = fill_dense(src.projections[3]);
            auto fill_exp = [](const gpu_ops::ExpertPlanes& ep) {
                return Inkling2McuExl3ExpertDesc{
                    static_cast<const uint32_t*>(ep.trellis),
                    static_cast<const uint16_t*>(ep.suh),
                    static_cast<const uint16_t*>(ep.svh),
                    static_cast<uint64_t>(ep.k) * ep.n / 8u,
                    ep.n,
                    ep.k,
                };
            };
            dst.exp_w13 = fill_exp(src.exl_experts[0]);
            dst.exp_w2 = fill_exp(src.exl_experts[1]);
        }
        std::array<Inkling2McuVisitDesc, 48> mcu_visits{};
        std::array<Inkling2McuStateDesc, 48> mcu_states{};
        for (std::size_t i = 0; i < 48u; ++i) {
            const auto& v = out.plan_[i];
            mcu_visits[i] = Inkling2McuVisitDesc{
                static_cast<uint32_t>(v.physical),
                static_cast<uint32_t>(v.pass),
                static_cast<uint32_t>(v.cache_slot),
                static_cast<uint8_t>(v.sliding ? 1u : 0u),
                static_cast<uint8_t>(v.starts_block ? 1u : 0u),
                static_cast<uint8_t>(v.restart ? 1u : 0u),
                0u,
            };
            const auto& st = out.state_[i];
            mcu_states[i] = Inkling2McuStateDesc{
                st.key, st.value,
                st.k_rot_codes, st.k_rot_scales, st.v_rot_codes, st.v_rot_scales,
                st.k_conv, st.v_conv, st.attn_conv, st.mlp_conv,
                st.capacity, st.window,
            };
        }
        init.layers = mcu_layers.data();
        init.visits = mcu_visits.data();
        init.states = mcu_states.data();
        if (mw_ref.embedding_.encoding == weights::MatrixEncoding::Int8W32) {
            init.embed_codes = mw_ref.embedding_.codes.data<std::int8_t>();
            init.embed_scales = mw_ref.embedding_.scales.data<fp16_t>();
        } else {
            init.embed_bf16 = mw_ref.embedding_.bf16.data<bf16_t>();
        }
        init.embed_norm = mw_ref.embed_norm_;
        init.final_norm = mw_ref.norm_;
        init.output_query = mw_ref.output_query_;
        init.unembed_trellis = reinterpret_cast<const uint32_t*>(mw_ref.lm_head_.codes.data<std::uint16_t>());
        init.unembed_suh = mw_ref.lm_head_.exl3_suh.data<std::uint16_t>();
        init.unembed_svh = mw_ref.lm_head_.exl3_svh.data<std::uint16_t>();
        init.vocab = mw_ref.lm_head_.rows;
        init.unpadded_vocab = static_cast<uint32_t>(c.unpadded_vocab);
        init.norm_eps = c.norm_eps;
        init.log_scaling_alpha = c.log_scaling_alpha;
        init.log_scaling_floor = static_cast<float>(c.log_scaling_floor);
        init.qk_clip = c.qk_clip;
        init.rel_clip = c.rel_clip;
        init.gate_softcap = c.gate_softcap;
        init.up_softcap = c.up_softcap;
        init.logit_softcap = c.logit_softcap;
        init.route_scale = c.route_scale;
        init.kernel_size = static_cast<int32_t>(c.kernel);
        init.window = static_cast<int32_t>(c.window);
        init.extent = static_cast<int32_t>(c.extent);
        init.normalize_values = c.normalize_values;
        init.logits_dev = out.work_.logits;
        auto mcu_res = Inkling2McuDecodeRuntime::create(init, stream);
        if (mcu_res.ok()) {
            out.mcu_ = mcu_res.release();
        }
    }
    return out;
}

Status Executor::step(std::span<const std::uint32_t> tokens, int pos, Output output, float* logits) {
    if (tokens.size() == 1 && decode_) return decode(tokens[0], pos, logits);
    if (mcu_ && mcu_->valid()) {
        const Status pst = mcu_->pause();
        if (!pst.ok()) return pst;
    }
    using namespace gpu_ops;
    const auto& c = weights_->config_;
    auto& w = work_;
    const int d = c.hidden, mid = c.intermediate, top = c.top_k, b = tokens.size(), stride = b * d;
    const auto s = stream_;
    auto row = [&](int i) { return w.stack + i * stride; };
    auto copy = [&](float* to, const float* from, std::size_t n) {
        return hip_status(hipMemcpyAsync(to, from, n * sizeof(float), hipMemcpyDeviceToDevice, s),
                          "inkling2 copy stack");
    };
    hipError_t launch = hipSuccess;
    auto project = [&](const bf16_t* x, const bf16_t* matrix, float* out, int n, int k, bool round = true) {
        if (launch == hipSuccess) launch = linear(x, matrix, out, n, k, round, 0, s, b);
    };
    auto exl = [&](const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap = 0, int rows = -1) {
        return exl_linear(x, m, dst, cap, rows < 0 ? b : rows, s);
    };
    auto mixed = [&](int n, const float* add, const float* query, const bf16_t* norm, bf16_t* out) {
        mix(w.stack, n, add, query, w.mixed, norm, out, d, c.normalize_values, c.norm_eps, s, b);
    };
    auto blend_stream = [&](const ModelWeights::Layer& l, int stream, bf16_t* dest) {
        const float* query = stream == 0 ? l.attn_message : stream == 3 ? l.attn_message + d
                                                                    : l.kv_message + (stream - 1) * d;
        if (launch != hipSuccess) return;
        mix(w.bank, 2, nullptr, query, w.message, nullptr, nullptr, d, true, c.norm_eps, s, b);
        launch = blend(w.mixed, w.message, l.controllers[stream], w.pair, w.rank, dest, d, c.norm_eps, s, b);
    };
    auto status = hip_status(hipMemcpyAsync(w.tokens, tokens.data(), tokens.size_bytes(),
                                           hipMemcpyHostToDevice, s), "inkling2 upload token IDs");
    if (!status.ok()) return status;
    if (weights_->embedding_.encoding == weights::MatrixEncoding::Int8W32) {
        embed_int8_w32(weights_->embedding_.codes.data<std::int8_t>(),
                       weights_->embedding_.scales.data<fp16_t>(),
                       w.tokens, weights_->embed_norm_, row(0), d, c.norm_eps, s, b);
    } else {
        embed(weights_->embedding_.bf16.data<bf16_t>(), w.tokens, weights_->embed_norm_, row(0), d, c.norm_eps, s, b);
    }
    int block = 0;
    const bool grouped = b >= grouped_min_ && fast_experts_ && !c.exl3;
    for (const auto& v : plan_) {
        const int visit = static_cast<int>(&v - plan_.data());
        const auto& l = weights_->layers_[v.physical];
        auto& state = state_[v.cache_slot];
        constexpr int prelude_block = Config::core_start / Config::block_layers;
        if (v.restart) {
            status = copy(w.bank, row(prelude_block + 1), 2 * stride);
            if (!status.ok()) return status;
            block = prelude_block;
            status = copy(row(block), w.prelude, stride);
            if (!status.ok()) return status;
        } else if (v.physical == c.core_start) {
            status = copy(w.prelude, row(block), stride);
            if (!status.ok()) return status;
        }
        const bf16_t* const xq = w.attn;
        const bf16_t* xk = xq;
        const bf16_t* xv = xq;
        for (int j = 0; j < (v.sliding && !v.pass ? 1 : 3); ++j) {
            bf16_t* dest = w.attn + j * stride;
            if (!v.physical) rms(row(0), l.attn_norm[j], dest, d, c.norm_eps, s, b);
            else mixed(block + 1, nullptr, l.attn_query[j], v.pass ? nullptr : l.attn_norm[j], dest);
            if (v.pass) blend_stream(l, j, dest);
            if (j == 1) xk = dest;
            if (j == 2) xv = dest;
        }
        const Heads h = v.sliding ? c.swa : c.full;
        const int qwidth = h.query * h.dim, kvwidth = h.kv * h.dim;
        if (c.exl3) {
            auto st = exl(xq, l.projections[0], w.q);
            if (!st.ok()) return st;
        } else project(xq, l.q, w.q, qwidth, d);
        project(xq, l.r, w.r, h.query * c.d_rel, d);
        if (l.gate_codes) {
            if (launch == hipSuccess)
                launch = linear_int8_w32(xq, l.gate_codes, l.gate_scales, w.gate, qwidth, d, true, 0, s, b);
        } else {
            project(xq, l.gate, w.gate, qwidth, d);
        }
        project(xq, l.sink, w.sink, h.query, d);
        if (c.exl3) {
            auto st = exl(xk, l.projections[1], w.k);
            if (st.ok()) st = exl(xv, l.projections[2], w.v);
            if (!st.ok()) return st;
        } else {
            project(xk, l.k, w.k, kvwidth, d);
            project(xv, l.v, w.v, kvwidth, d);
        }
        if (!v.sliding) {
            project(xk, l.k_taps, w.k_taps, h.kv * c.kernel, d);
            project(xv, l.v_taps, w.v_taps, h.kv * c.kernel, d);
        }
        if (launch != hipSuccess) return hip_status(launch, "inkling2 attention projection");
        const bool rot_kv = state.k_rot_codes != nullptr;
        const auto offset = (!rot_kv && b == 1) ? static_cast<std::size_t>(pos % state.capacity) * kvwidth : 0;
        auto* keys = (!rot_kv && b == 1) ? state.key : w.chunk_keys;
        auto* values = (!rot_kv && b == 1) ? state.value : w.chunk_values;
        conv(w.k, {l.k_conv, v.sliding ? nullptr : w.k_taps, state.k_conv, kvwidth,
                   static_cast<int>(c.kernel), static_cast<int>(h.dim)}, pos, nullptr, nullptr, w.kv_conv, s, b);
        cache(w.kv_conv, keys, h.kv, h.dim, offset, c.qk_clip, c.norm_eps, s, b);
        conv(w.v, {l.v_conv, v.sliding ? nullptr : w.v_taps, state.v_conv, kvwidth,
                   static_cast<int>(c.kernel), static_cast<int>(h.dim)}, pos, nullptr, nullptr, w.kv_conv, s, b);
        cache(w.kv_conv, values, h.kv, h.dim, offset, 0, c.norm_eps, s, b);
        const float alpha = v.sliding ? 0.f : c.log_scaling_alpha;
        clip(w.q, l.q_scale, h.query, h.dim, c.qk_clip, pos, alpha, c.log_scaling_floor, s, b);
        clip(w.r, l.r_scale, h.query, c.d_rel, c.rel_clip, pos, alpha, c.log_scaling_floor, s, b);
        attend({w.q, w.r, w.gate, w.sink, l.relative, state.key, state.value,
                (!rot_kv && b == 1) ? nullptr : keys, (!rot_kv && b == 1) ? nullptr : values, static_cast<int>(h.query),
                static_cast<int>(h.kv), static_cast<int>(h.dim), static_cast<int>(c.d_rel),
                static_cast<int>(v.sliding ? c.window : c.extent), state.capacity,
                state.window, pos,
                state.k_rot_codes, state.k_rot_scales, state.v_rot_codes, state.v_rot_scales},
               w.attended, w.attention_partial, s, b);
        if (rot_kv) {
            commit_cache_rotg4(keys, values, state.k_rot_codes, state.k_rot_scales,
                               state.v_rot_codes, state.v_rot_scales,
                               static_cast<int>(h.kv), pos, state.capacity, s, b);
        } else if (b > 1) {
            commit_cache(keys, values, state.key, state.value, kvwidth, pos, state.capacity, s, b);
        }
        if (c.exl3) {
            auto st = exl(w.attended, l.projections[3], w.attn_out);
            if (!st.ok()) return st;
        } else project(w.attended, l.o, w.attn_out, d, qwidth);
        float* attn_conv = v.starts_block ? row(++block) : w.conv_out;
        conv(w.attn_out, {l.attn_conv, nullptr, state.attn_conv, d, static_cast<int>(c.kernel), 0},
             pos, nullptr, nullptr, attn_conv, s, b);
        mixed(block + 1, v.starts_block ? nullptr : attn_conv, l.mlp_query, v.pass ? nullptr : l.mlp_norm, w.mlp);
        if (v.pass) blend_stream(l, 3, w.mlp);
        project(w.mlp, l.router, w.router, c.experts, d, false);
        if (launch != hipSuccess) return hip_status(launch, "inkling2 block projection");
        route(w.router, l.router_bias, w.experts, w.routes, c.experts, top, c.route_scale, s, b);
        if (c.exl3) {
            group_experts(w.experts, w.expert_routes, w.expert_counts, w.exl_tiles, c.experts, b, top, 16, s);
            exl_plan(w.exl_tiles, w.expert_routes, w.expert_counts, w.group_expert, w.group_rows, w.group_count,
                     w.group_begin, w.row_token, w.route_token, w.route_row, b, top, c.experts, s);
            const ExpertPlan plan{w.group_expert, w.group_rows, w.group_count, w.group_begin, w.row_token, w.route_token,
                                  w.route_row, w.pre_codes, w.pre_scales,
                                  static_cast<int>(c.experts + b * top / 16 + 1), b >= 32 ? exl_experts_mode_ : 0};
            auto st = hip_status(exl_experts(w.mlp, l.exl_experts[0], plan, w.grouped, w.expert_out, b, top, true, s),
                                 "inkling2 mul24 w13");
            if (!st.ok()) return st;
            swiglu(w.expert_out, w.routes, w.active, mid, top, c.gate_softcap, c.up_softcap, s, b);
            st = hip_status(exl_experts(w.active, l.exl_experts[1], plan, w.grouped, w.expert_out, b, top, false, s),
                            "inkling2 mul24 w2");
            if (!st.ok()) return st;
            combine(w.expert_out, w.mlp_out, d, top, s, b);
        } else {
            const bool wide = grouped && b >= 64 && w.expert_slots;
            const int tile_rows = wide && b >= 1024 ? 128 : expert_tile;
            if (grouped)
                group_experts(w.experts, w.expert_routes, w.expert_counts, w.expert_tiles, c.experts, b, top, tile_rows, s);
            if (wide) {
                grouped_moe(w.mlp, l.gate_up, l.down, w.expert_routes, w.expert_counts, w.expert_tiles, w.routes,
                            w.active, w.expert_slots, w.mlp_out, c.experts, b, top, tile_rows,
                            c.gate_softcap, c.up_softcap, s);
            } else {
                auto experts = [&](const bf16_t* x, Packed weight, bool broadcast) {
                    if (grouped)
                        grouped_linear(x, weight, w.expert_routes, w.expert_counts, w.expert_tiles, w.expert_out,
                                       c.experts, b, top, tile_rows, broadcast, s);
                    else packed_linear(x, weight, w.experts, w.expert_out, top, broadcast, s, fast_experts_, b);
                };
                experts(w.mlp, l.gate_up, true);
                swiglu(w.expert_out, w.routes, w.active, mid, top, c.gate_softcap, c.up_softcap, s, b);
                experts(w.active, l.down, false);
                combine(w.expert_out, w.mlp_out, d, top, s, b);
            }
        }
        conv(w.mlp_out, {l.mlp_conv, nullptr, state.mlp_conv, d, static_cast<int>(c.kernel), 0},
             pos, attn_conv, v.starts_block ? nullptr : row(block), row(block), s, b);
        if (trace_ && (visit == 4 || visit == 22 || visit == 40))
            tap(row(block), w.feat + (visit == 4 ? 0 : visit == 22 ? 1 : 2) * d, b, 4 * d, d, s);
    }
    if (trace_)
        for (int base = 0; base < b; base += logits_tile) {
            const int count = std::min(logits_tile, b - base);
            mix(w.stack + base * d, block + 1, nullptr, weights_->output_query_, w.mixed,
                weights_->norm_, w.mlp, d, c.normalize_values, c.norm_eps, s, count, stride);
            status = hip_status(hipMemcpy2DAsync(w.feat + base * 4 * d + 3 * d, 4 * d * sizeof(bf16_t), w.mlp,
                                                 d * sizeof(bf16_t), d * sizeof(bf16_t), count,
                                                 hipMemcpyDeviceToDevice, s), "inkling2 tap final norm");
            if (!status.ok()) return status;
        }
    if (!logits) return Status::make_ok();
    const int first = output == Output::All ? 0 : b - 1;
    for (int base = first; base < b; base += logits_tile) {
        const int count = std::min(logits_tile, b - base);
        mix(w.stack + base * d, block + 1, nullptr, weights_->output_query_, w.mixed,
            weights_->norm_, w.mlp, d, c.normalize_values, c.norm_eps, s, count, stride);
        if (c.exl3) {
            status = exl(w.mlp, weights_->lm_head_, w.logits, c.logit_softcap, count);
            if (!status.ok()) return status;
            status = hip_status(hipMemcpy2DAsync(logits + (base - first) * c.unpadded_vocab,
                                                 c.unpadded_vocab * sizeof(float), w.logits,
                                                 weights_->lm_head_.rows * sizeof(float),
                                                 c.unpadded_vocab * sizeof(float), count,
                                                 hipMemcpyDeviceToHost, s), "inkling2 download EXL3 logits");
            if (!status.ok()) return status;
            continue;
        }
        status = hip_status(linear(w.mlp, weights_->lm_head_.bf16.data<bf16_t>(), w.logits, c.unpadded_vocab,
                                   d, false, c.logit_softcap, s, count), "inkling2 vocabulary projection");
        if (!status.ok()) return status;
        status = hip_status(hipMemcpyAsync(logits + (base - first) * c.unpadded_vocab, w.logits,
                                          count * c.unpadded_vocab * sizeof(float), hipMemcpyDeviceToHost, s),
                            "inkling2 download logits");
        if (!status.ok()) return status;
    }
    return Status::make_ok();
}

Status Executor::exl_linear(const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap, int rows,
                            hipStream_t s) {
    auto& w = work_;
    const auto k = m.cols, n = m.rows, r = static_cast<std::uint32_t>(rows);
    if (rows >= 256 && w.exl_plane && n % 256 == 0 && k % 64 == 0) return exl_dense(x, m, dst, cap, rows, s);
    auto err = kernel::launch_exl3_mul24_rotate_quantize(x, k, m.exl3_suh.data<uint16_t>(),
        w.codes, w.scales, r, k, k, k / 128 * sizeof(float), s);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_gemm(w.codes, w.scales, k,
        k / 128 * sizeof(float), m.codes.data<uint16_t>(), m.exl3_ka, w.accum, r, n, k, 1, s);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_rotate_out(w.accum, m.exl3_svh.data<uint16_t>(),
        dst, kernel::Exl3OutputDType::F32, r, n, n, 1, s);
    if (err == hipSuccess) gpu_ops::finish_linear(dst, static_cast<int>(r * n), cap, s);
    return hip_status(err, "inkling2 mul24 projection");
}

// Prefill-sized rows: one activation scale per row (rows with a dominant group keep their per-group codes), the
// trellis is expanded once into a dense INT8 plane and an INT8 WMMA tile multiplies all rows.
Status Executor::exl_dense(const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap, int rows,
                           hipStream_t s) {
    namespace mul24 = kernel::exl3_detail::mul24;
    auto& w = work_;
    const std::uint32_t k = m.cols, n = m.rows, r = rows;
    const auto layout = mul24::make_workspace_layout(r, n, k, exl_xrot_bytes_, exl_acc_bytes_, std::size_t{3072} * 3072);
    if (!layout.fits || layout.chunk_rows < r) return invalid("inkling2: EXL3 dense workspace");
    auto* codes = reinterpret_cast<std::int8_t*>(w.exl_xrot + layout.codes_offset);
    auto* scales = reinterpret_cast<float*>(w.exl_xrot + layout.scales_offset);
    auto* slots = reinterpret_cast<std::int32_t*>(w.exl_xrot + layout.slots_offset);
    auto* count = reinterpret_cast<std::uint32_t*>(w.exl_xrot + layout.count_offset);
    auto* codes_f = reinterpret_cast<std::int8_t*>(w.exl_xrot + layout.flagged_codes_offset);
    auto* scales_f = reinterpret_cast<float*>(w.exl_xrot + layout.flagged_scales_offset);
    auto* acc = reinterpret_cast<std::int32_t*>(w.exl_acc + layout.yprime_offset);
    auto* flagged = reinterpret_cast<float*>(w.exl_acc + layout.flagged_yprime_offset);
    const std::uint32_t cap_rows = static_cast<std::uint32_t>(kernel::exl3_mul24_flag_cap(r));
    const auto* trellis = m.codes.data<std::uint16_t>();
    const auto* svh = m.exl3_svh.data<std::uint16_t>();
    auto err = kernel::launch_exl3_mul24_rotate_quantize(x, k, m.exl3_suh.data<std::uint16_t>(), codes, scales, r, k,
        layout.code_stride, layout.scale_stride_bytes, s, count, slots);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_rowscale_fused(codes, scales, w.exl_rowscale, slots, count,
        codes_f, scales_f, r, cap_rows, k, layout.code_stride, layout.scale_stride_bytes, .5f, s);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_recon_super64(trellis, m.exl3_ka, w.exl_plane, n, k, s);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_prefill_super64(codes, w.exl_plane, acc, r, n, k, s);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_gemm(codes_f, scales_f, layout.code_stride,
        layout.scale_stride_bytes, trellis, m.exl3_ka, flagged, cap_rows, n, k, 1, s, count);
    if (err == hipSuccess) err = kernel::launch_exl3_mul24_rotate_out_i32(acc, w.exl_rowscale, slots, flagged, svh,
        dst, kernel::Exl3OutputDType::F32, r, n, n, s);
    if (err == hipSuccess) gpu_ops::finish_linear(dst, static_cast<int>(r * n), cap, s);
    return hip_status(err, "inkling2 mul24 dense projection");
}

Status Executor::decode(std::uint32_t token, int pos, float* logits) {
    if (mcu_ && mcu_->valid()) {
        return mcu_->run_logits(token, static_cast<uint32_t>(pos), logits, stream_);
    }
    const std::array<std::uint32_t, 2> control{token, static_cast<std::uint32_t>(pos)};
    auto status = hip_status(hipMemcpyAsync(work_.control, control.data(), sizeof(control),
                                            hipMemcpyHostToDevice, stream_), "inkling2 upload decode control");
    if (!status.ok()) return status;
    if (!graph_) {
        status = record(stream_);
    } else {
        if (!graph_->exec) status = capture();
        if (!status.ok()) return status;
        status = hip_status(hipGraphLaunch(graph_->exec, stream_), "inkling2 launch decode graph");
    }
    if (!status.ok() || !logits) return status;
    return hip_status(hipMemcpyAsync(logits, work_.logits, weights_->config_.unpadded_vocab * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_), "inkling2 download logits");
}

Status Executor::capture() {
    auto status = hip_status(hipStreamCreateWithFlags(&graph_->capture, hipStreamNonBlocking),
                             "inkling2 create capture stream");
    if (!status.ok()) return status;
    status = hip_status(hipStreamBeginCapture(graph_->capture, hipStreamCaptureModeThreadLocal),
                        "inkling2 begin decode capture");
    if (!status.ok()) return status;
    const auto recorded = record(graph_->capture);
    hipGraph_t graph{};
    const auto ended = hip_status(hipStreamEndCapture(graph_->capture, &graph), "inkling2 end decode capture");
    if (!recorded.ok() || !ended.ok()) {
        if (graph) static_cast<void>(hipGraphDestroy(graph));
        return recorded.ok() ? ended : recorded;
    }
    status = hip_status(hipGraphInstantiate(&graph_->exec, graph, nullptr, nullptr, 0), "inkling2 instantiate decode graph");
    const auto destroyed = hip_status(hipGraphDestroy(graph), "inkling2 destroy captured graph");
    return status.ok() ? destroyed : status;
}

Status Executor::record(hipStream_t s) {
    namespace dec = decode_ops;
    const auto& c = weights_->config_;
    auto& w = work_;
    constexpr int d = dec::hidden;
    const int* const position = reinterpret_cast<const int*>(w.control + 1);
    auto row = [&](int i) { return w.stack + i * d; };
    auto copy = [&](float* to, const float* from, std::size_t n) {
        return hip_status(hipMemcpyAsync(to, from, n * sizeof(float), hipMemcpyDeviceToDevice, s),
                          "inkling2 copy stack");
    };
    auto exl_task = [&](const bf16_t* x, const weights::MatrixWeight& m, float* out, float* partial, int splits) {
        return exl3_decode::Task{x, m.exl3_suh.data<std::uint16_t>(), m.exl3_svh.data<std::uint16_t>(),
                                 reinterpret_cast<const std::uint32_t*>(m.codes.data<std::uint16_t>()), nullptr, 0, 0, 0,
                                 partial, out, static_cast<int>(m.rows), static_cast<int>(m.cols), splits, 0.f};
    };
    auto exl_expert = [&](const bf16_t* x, const gpu_ops::ExpertPlanes& plane, const int* id, float* partial, int splits) {
        return exl3_decode::Task{x, static_cast<const std::uint16_t*>(plane.suh), static_cast<const std::uint16_t*>(plane.svh),
                                 static_cast<const std::uint32_t*>(plane.trellis), id,
                                 static_cast<std::uint64_t>(plane.k) * plane.n / 8, plane.k, plane.n, partial, nullptr,
                                 static_cast<int>(plane.n), static_cast<int>(plane.k), splits, 0.f};
    };
    if (weights_->embedding_.encoding == weights::MatrixEncoding::Int8W32) {
        gpu_ops::embed_int8_w32(weights_->embedding_.codes.data<std::int8_t>(),
                                weights_->embedding_.scales.data<fp16_t>(),
                                w.control, weights_->embed_norm_, row(0), d, c.norm_eps, s, 1);
    } else {
        gpu_ops::embed(weights_->embedding_.bf16.data<bf16_t>(), w.control, weights_->embed_norm_, row(0), d,
                       c.norm_eps, s, 1);
    }
    int block = 0;
    for (const auto& v : plan_) {
        const int visit = static_cast<int>(&v - plan_.data());
        const auto& l = weights_->layers_[v.physical];
        auto& state = state_[v.cache_slot];
        constexpr int prelude_block = Config::core_start / Config::block_layers;
        if (v.restart) {
            auto status = copy(w.bank, row(prelude_block + 1), 2 * d);
            if (!status.ok()) return status;
            block = prelude_block;
            status = copy(row(block), w.prelude, d);
            if (!status.ok()) return status;
        } else if (v.physical == c.core_start) {
            auto status = copy(w.prelude, row(block), d);
            if (!status.ok()) return status;
        }
        auto stream_of = [&](int slot, int controller, const float* message_query, const bf16_t* norm,
                             const float* query, bf16_t* out) {
            return dec::Stream{query, message_query, v.pass ? nullptr : norm, out, w.decode_mixed + slot * d,
                               w.decode_message + slot * d, w.decode_rank + slot * dec::gate_rank,
                               w.decode_pair + 2 * slot * d, l.controllers[controller]};
        };
        auto mixing = [&](const dec::Streams& streams, const float* addend) {
            if (!v.pass) {
                dec::mix(w.stack, block + 1, d, addend, streams, c.normalize_values, c.norm_eps, s);
                return;
            }
            dec::mix_controlled(w.stack, block + 1, d, addend, w.bank, streams, c.normalize_values, c.norm_eps, s);
            dec::controller_rank(streams, s);
            dec::controller_blend(streams, c.norm_eps, s);
        };
        const int count = v.sliding && !v.pass ? 1 : 3;
        dec::Streams attn{};
        attn.count = count;
        for (int j = 0; j < count; ++j)
            attn.item[j] = stream_of(j, j, !v.pass ? nullptr : j == 0 ? l.attn_message : l.kv_message + (j - 1) * d,
                                     l.attn_norm[j], l.attn_query[j], w.attn + j * d);
        if (!v.physical)
            for (int j = 0; j < count; ++j) gpu_ops::rms(row(0), l.attn_norm[j], w.attn + j * d, d, c.norm_eps, s, 1);
        else mixing(attn, nullptr);
        const bf16_t* const xq = w.attn;
        const bf16_t* const xk = count == 3 ? w.attn + d : xq;
        const bf16_t* const xv = count == 3 ? w.attn + 2 * d : xq;
        dec::Tasks tasks;
        if (!c.exl3) tasks.add(l.q, xq, w.q, dec::q_width, d, true);
        tasks.add(l.r, xq, w.r, dec::q_heads * dec::d_rel, d, true);
        if (l.gate_codes) tasks.add_int8_w32(l.gate_codes, l.gate_scales, xq, w.gate, dec::q_width, d, true);
        else tasks.add(l.gate, xq, w.gate, dec::q_width, d, true);
        tasks.add(l.sink, xq, w.sink, dec::q_heads, d, true);
        if (!c.exl3) {
            tasks.add(l.k, xk, w.k, dec::kv_width, d, true);
            tasks.add(l.v, xv, w.v, dec::kv_width, d, true);
        }
        if (!v.sliding) {
            tasks.add(l.k_taps, xk, w.k_taps, dec::kv_heads * dec::taps, d, true);
            tasks.add(l.v_taps, xv, w.v_taps, dec::kv_heads * dec::taps, d, true);
        }
        dec::project(tasks, s);
        if (c.exl3) {
            exl3_decode::Tasks qkv;
            qkv.add(exl_task(xq, l.projections[0], w.q, w.exl_partial, exl_splits_[0]));
            qkv.add(exl_task(xk, l.projections[1], w.k, w.exl_partial + 4 * dec::q_width, exl_splits_[0]));
            qkv.add(exl_task(xv, l.projections[2], w.v, w.exl_partial + 4 * (dec::q_width + dec::kv_width), exl_splits_[0]));
            auto status = hip_status(exl3_decode::gemm(qkv, false, s), "inkling2 EXL3 qkv gemm");
            if (!status.ok()) return status;
            status = hip_status(exl3_decode::project(qkv, s), "inkling2 EXL3 qkv output");
            if (!status.ok()) return status;
        }
        const float alpha = v.sliding ? 0.f : c.log_scaling_alpha;
        dec::prepare({w.k, w.v, v.sliding ? nullptr : w.k_taps, v.sliding ? nullptr : w.v_taps, w.q, w.r,
                      l.k_conv, l.v_conv, l.q_scale, l.r_scale, state.k_conv, state.v_conv, state.key,
                      state.value, position, state.capacity, static_cast<int>(c.kernel), c.qk_clip, c.rel_clip, c.norm_eps, alpha,
                      static_cast<float>(c.log_scaling_floor),
                      state.k_rot_codes, state.k_rot_scales, state.v_rot_codes, state.v_rot_scales}, s);
        dec::attend({w.q, w.r, w.gate, w.sink, l.relative, state.key, state.value, w.attention_partial,
                     w.attended, position, state.capacity, state.window,
                     static_cast<int>(v.sliding ? c.window : c.extent), dec::head_dim,
                     state.k_rot_codes, state.k_rot_scales, state.v_rot_codes, state.v_rot_scales}, s);
        float* const attn_conv = v.starts_block ? row(++block) : w.conv_out;
        if (c.exl3) {
            exl3_decode::Tasks o;
            o.add(exl_task(w.attended, l.projections[3], attn_conv, w.exl_partial, exl_splits_[1]));
            auto status = hip_status(exl3_decode::gemm(o, false, s), "inkling2 EXL3 o gemm");
            if (!status.ok()) return status;
            status = hip_status(exl3_decode::project_conv(o, {l.attn_conv, state.attn_conv, position,
                                                            static_cast<int>(c.kernel)}, s), "inkling2 EXL3 o output");
            if (!status.ok()) return status;
        } else dec::output_projection(l.o, w.attended, attn_conv, {l.attn_conv, state.attn_conv, position, static_cast<int>(c.kernel)}, s);
        dec::Streams mlp{};
        mlp.count = 1;
        mlp.item[0] = stream_of(0, 3, v.pass ? l.attn_message + d : nullptr, l.mlp_norm, l.mlp_query, w.mlp);
        mixing(mlp, v.starts_block ? nullptr : attn_conv);
        dec::route({l.router, w.mlp, l.router_bias, w.router, w.experts, w.routes, w.counter, c.route_scale}, s);
        const dec::Conv tail_conv{l.mlp_conv, state.mlp_conv, position, static_cast<int>(c.kernel)};
        const float* const residual = v.starts_block ? nullptr : row(block);
        if (c.exl3) {
            exl3_decode::Tasks gate_up, down;
            for (int slot = 0; slot < dec::top_k; ++slot) {
                gate_up.add(exl_expert(w.mlp, l.exl_experts[0], w.experts + slot, w.exl_partial + slot * 4 * dec::hidden, exl_splits_[2]));
                down.add(exl_expert(w.active + slot * dec::intermediate, l.exl_experts[1], w.experts + slot,
                                    w.exl_partial + slot * 4 * dec::hidden, exl_splits_[3]));
            }
            auto status = hip_status(exl3_decode::gemm(gate_up, true, s), "inkling2 EXL3 w13 gemm");
            if (!status.ok()) return status;
            status = hip_status(exl3_decode::project_swiglu(gate_up, w.routes, w.active, c.gate_softcap, c.up_softcap, s),
                                "inkling2 EXL3 w13 output");
            if (!status.ok()) return status;
            status = hip_status(exl3_decode::gemm(down, true, s), "inkling2 EXL3 w2 gemm");
            if (!status.ok()) return status;
            status = hip_status(exl3_decode::project_combine(down, {residual, attn_conv, row(block), tail_conv}, s),
                                "inkling2 EXL3 w2 output");
            if (!status.ok()) return status;
        } else {
            dec::expert_gate_up(w.mlp, l.gate_up, w.experts, w.routes, w.active, c.gate_softcap, c.up_softcap, s);
            dec::expert_down(w.active, l.down, w.experts, {residual, attn_conv, row(block), tail_conv}, s);
        }
        if (trace_ && (visit == 4 || visit == 22 || visit == 40))
            gpu_ops::tap(row(block), w.feat + (visit == 4 ? 0 : visit == 22 ? 1 : 2) * d, 1, 4 * d, d, s);
    }
    dec::Streams head{};
    head.count = 1;
    head.item[0].query = weights_->output_query_;
    head.item[0].norm = weights_->norm_;
    head.item[0].out = w.mlp;
    dec::mix(w.stack, block + 1, d, nullptr, head, c.normalize_values, c.norm_eps, s);
    if (trace_) {
        auto status = hip_status(hipMemcpyAsync(w.feat + 3 * d, w.mlp, d * sizeof(bf16_t), hipMemcpyDeviceToDevice, s),
                                 "inkling2 tap final norm");
        if (!status.ok()) return status;
    }
    if (c.exl3) {
        auto status = exl_linear(w.mlp, weights_->lm_head_, w.logits, c.logit_softcap, 1, s);
        if (!status.ok()) return status;
    } else {
        dec::Tasks logits;
        logits.add(weights_->lm_head_.bf16.data<bf16_t>(), w.mlp, w.logits, static_cast<int>(c.unpadded_vocab), d,
                   false, c.logit_softcap);
        dec::project(logits, s);
    }
    return hip_status(hipGetLastError(), "inkling2 decode launch");
}

Status Executor::configure_meta_guard(const Inkling2McuMetaPolicy& policy,
                                      std::span<const std::uint32_t> epistemic_token_ids) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_meta_guard(policy, epistemic_token_ids, stream_);
}

Status Executor::configure_mid_probe(std::span<const float> probe_weights,
                                     float probe_bias,
                                     float probe_threshold,
                                     std::uint32_t min_steps) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_mid_probe(probe_weights, probe_bias, probe_threshold, min_steps, stream_);
}

Status Executor::configure_recov_probe(std::span<const float> probe_weights,
                                       float probe_bias,
                                       float probe_threshold) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_recov_probe(probe_weights, probe_bias, probe_threshold, stream_);
}

Status Executor::configure_latent_loop(const Inkling2McuLatentPolicy& policy,
                                       std::span<const float> probe_weights) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_latent_loop(policy, probe_weights, stream_);
}

Status Executor::configure_sidecar(const Inkling2McuSidecarPolicy& policy,
                                   const Inkling2McuSidecarWeights* weights) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_sidecar(policy, weights, stream_);
}

Status Executor::configure_sidecar_v5(const Inkling2McuSidecarPolicy& policy,
                                      const Inkling2McuSidecarV5Weights* weights) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    return mcu_->configure_sidecar_v5(policy, weights, stream_);
}

Status Executor::capture_rewind_snapshot(std::uint32_t slot) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    if (slot >= kInkling2McuMaxSnapshots) {
        return invalid("inkling2: snapshot slot out of range");
    }
    const Status st = mcu_->capture_conv_snapshot(slot, static_cast<uint32_t>(position_), stream_);
    if (!st.ok()) return st;
    snap_positions_[slot] = position_;
    snap_valid_[slot] = true;
    return Status::make_ok();
}

Status Executor::restore_rewind_snapshot(std::uint32_t slot) {
    if (!mcu_ || !mcu_->valid()) {
        return Status::invalid_state("inkling2: GPU-MCU decode inactive", __FILE__, __LINE__);
    }
    if (slot >= kInkling2McuMaxSnapshots || !snap_valid_[slot]) {
        return invalid("inkling2: snapshot slot invalid or empty");
    }
    const std::size_t snap_pos = snap_positions_[slot];
    if (position_ < snap_pos) {
        return invalid("inkling2: current position precedes snapshot");
    }
    const std::size_t win = weights_->config_.window;
    const std::size_t swa_cap = std::min(limit_, win + static_cast<std::size_t>(kInkling2SwaRewindMargin));
    const std::size_t oldest_needed = (snap_pos > win) ? (snap_pos - win) : 0u;
    if (position_ > oldest_needed + swa_cap) {
        return Status::invalid_state("inkling2: rewind distance exceeds SWA ring margin",
                                     __FILE__, __LINE__);
    }
    const Status st = mcu_->restore_conv_snapshot(slot, static_cast<uint32_t>(snap_pos), stream_);
    if (!st.ok()) return st;
    position_ = snap_pos;
    if (host_trace_) features_.resize(position_ * 4 * config().hidden);
    return Status::make_ok();
}

Status Executor::reset_meta_guard() {
    if (!mcu_ || !mcu_->valid()) return Status::make_ok();
    return mcu_->reset_meta_guard(stream_);
}

Inkling2McuMetaState Executor::meta_snapshot() const noexcept {
    if (!mcu_ || !mcu_->valid()) return Inkling2McuMetaState{};
    return mcu_->meta_snapshot();
}

Inkling2McuLatentState Executor::latent_loop_snapshot() const noexcept {
    if (!mcu_ || !mcu_->valid()) return Inkling2McuLatentState{};
    return mcu_->latent_loop_snapshot();
}

Inkling2McuSidecarState Executor::sidecar_snapshot() const noexcept {
    if (!mcu_ || !mcu_->valid()) return Inkling2McuSidecarState{};
    return mcu_->sidecar_snapshot();
}

Status Executor::sidecar_trace_snapshot(std::vector<float>& out_meta, std::vector<float>& out_du) const {
    out_meta.clear();
    out_du.clear();
    if (!mcu_ || !mcu_->valid()) return Status::make_ok();
    return mcu_->sidecar_trace_snapshot(out_meta, out_du, stream_);
}

Result<std::vector<Inkling2McuMetaFrame>> Executor::meta_ring_snapshot() const {
    std::vector<Inkling2McuMetaFrame> out;
    if (!mcu_ || !mcu_->valid()) return out;
    const Status st = mcu_->meta_ring_snapshot(out, stream_);
    if (!st.ok()) return st;
    return out;
}

Result<std::vector<float>> Executor::mid_v40_mean_snapshot() const {
    std::vector<float> out;
    if (!mcu_ || !mcu_->valid()) return out;
    const Status st = mcu_->mid_v40_mean_snapshot(out, stream_);
    if (!st.ok()) return st;
    return out;
}

bool Executor::meta_guard_enabled() const noexcept {
    return mcu_ != nullptr && mcu_->meta_guard_enabled();
}

bool Executor::mid_probe_enabled() const noexcept {
    return mcu_ != nullptr && mcu_->mid_probe_enabled();
}

bool Executor::recov_probe_enabled() const noexcept {
    return mcu_ != nullptr && mcu_->recov_probe_enabled();
}

bool Executor::latent_loop_enabled() const noexcept {
    return mcu_ != nullptr && mcu_->latent_loop_enabled();
}

bool Executor::sidecar_enabled() const noexcept {
    return mcu_ != nullptr && mcu_->sidecar_enabled();
}

std::uint32_t Executor::swa_rewind_margin() const noexcept {
    return mcu_ != nullptr ? mcu_->swa_rewind_margin() : 0u;
}

Status Executor::shutdown() {
    Status st = Status::make_ok();
    std::optional<gpu::ScopedDevice> scope;
    if (weights_) {
        auto sc = gpu::ScopedDevice::create(weights_->device_);
        if (sc.ok()) {
            scope.emplace(sc.release());
        } else {
            st = sc.status();
        }
    }
    if (mcu_) {
        Status mcu_st = mcu_->shutdown();
        if (!mcu_st.ok() && st.ok()) st = mcu_st;
    }
    if (graph_) {
        Status g_st = graph_->shutdown();
        if (!g_st.ok() && st.ok()) st = g_st;
    }
    return st;
}

Result<std::vector<std::uint32_t>> Executor::decode_burst(
    std::uint32_t first_token,
    const Inkling2McuBurstOptions& options) {
    if (!weights_ || failed_) {
        return Status::invalid_state("inkling2: inactive executor", __FILE__, __LINE__);
    }
    const auto& c = weights_->config_;
    if (options.max_steps == 0u) return std::vector<std::uint32_t>{};
    if (first_token >= c.unpadded_vocab) {
        return invalid("inkling2: token outside unpadded vocabulary");
    }
    if (position_ >= limit_) {
        return invalid("inkling2: request exceeds context");
    }
    const std::size_t avail = std::min<std::size_t>(options.max_steps, limit_ - position_);
    auto device = gpu::ScopedDevice::create(weights_->device_);
    if (!device.ok()) return device.status();
    if (mcu_ && mcu_->valid() && !trace_) {
        const auto eos = options.stop_on_eos ? c.eos_token : std::nullopt;
        std::vector<std::uint32_t> out;
        out.reserve(avail);
        std::uint32_t cur = first_token;
        uint64_t rng_state = options.seed;
        bool first_chunk = true;
        while (out.size() < avail) {
            const std::size_t rem = avail - out.size();
            Inkling2McuBurstOptions chunk_opts = options;
            if (!first_chunk) {
                chunk_opts.initial_ban_count = 0u;
                chunk_opts.initial_temp_boost = 0.0f;
            }
            first_chunk = false;
            chunk_opts.max_steps = static_cast<uint32_t>(
                std::min<std::size_t>(rem, kInkling2McuMaxBurst));
            auto res = mcu_->run_burst(
                cur, static_cast<uint32_t>(position_),
                chunk_opts, eos, static_cast<uint32_t>(limit_), rng_state, stream_);
            if (!res.ok()) {
                failed_ = true;
                return res.status();
            }
            const auto& toks = res.value();
            if (toks.empty()) break;
            position_ += toks.size();
            out.insert(out.end(), toks.begin(), toks.end());
            cur = toks.back();
            if (eos.has_value() && cur == *eos) break;
            if (options.stop_on_meta_decision && mcu_->meta_guard_enabled() &&
                mcu_->meta_snapshot().decision != kInkling2McuMetaDecisionContinue) {
                break;
            }
        }
        return out;
    }
    if (options.temperature > 0.0f) {
        return Status::unsupported("inkling2: sampled decode_burst requires GPU-MCU decode", __FILE__, __LINE__);
    }
    std::vector<std::uint32_t> out;
    out.reserve(avail);
    std::uint32_t cur = first_token;
    for (std::size_t i = 0; i < avail; ++i) {
        auto logits = forward(std::span<const std::uint32_t>(&cur, 1u), Output::Last);
        if (!logits.ok()) return logits.status();
        const auto& v = logits.value();
        if (std::any_of(v.begin(), v.end(), [](float x) { return !std::isfinite(x); })) {
            return Status::invalid_state("inkling2: non-finite logits", __FILE__, __LINE__);
        }
        const auto next = static_cast<std::uint32_t>(
            std::max_element(v.begin(), v.end()) - v.begin());
        out.push_back(next);
        cur = next;
        if (options.stop_on_eos && c.eos_token && next == *c.eos_token) break;
    }
    return out;
}

Result<std::vector<std::uint32_t>> Executor::decode_greedy_burst(
    std::uint32_t first_token,
    std::size_t max_steps,
    bool stop_on_eos) {
    Inkling2McuBurstOptions opts{};
    opts.max_steps = static_cast<uint32_t>(std::min<std::size_t>(max_steps, UINT32_MAX));
    opts.temperature = 0.0f;
    opts.top_p = 1.0f;
    opts.top_k = 0u;
    opts.stop_on_eos = stop_on_eos;
    opts.stop_on_meta_decision = true;
    return decode_burst(first_token, opts);
}

Result<std::vector<float>> Executor::forward(std::span<const std::uint32_t> tokens, Output output) {
    if (!weights_ || failed_) return Status::invalid_state("inkling2: inactive executor", __FILE__, __LINE__);
    const auto& c = weights_->config_;
    if (tokens.empty() || tokens.size() > limit_ - position_)
        return invalid("inkling2: request exceeds context or has no tokens");
    if (std::any_of(tokens.begin(), tokens.end(), [&](auto id) { return id >= c.unpadded_vocab; }))
        return invalid("inkling2: token outside unpadded vocabulary");
    const bool all = output == Output::All;
    const auto rows = all ? tokens.size() : 1;
    if (rows > std::vector<float>().max_size() / c.unpadded_vocab)
        return Status::overflow("inkling2: logits size", __FILE__, __LINE__);
    auto device = gpu::ScopedDevice::create(weights_->device_);
    if (!device.ok()) return device.status();
    std::vector<float> result(rows * c.unpadded_vocab);
    for (std::size_t i = 0; i < tokens.size(); i += batch_) {
        const auto chunk = tokens.subspan(i, std::min<std::size_t>(batch_, tokens.size() - i));
        auto* logits = all ? result.data() + i * c.unpadded_vocab
                          : i + chunk.size() == tokens.size() ? result.data() : nullptr;
        auto status = step(chunk, position_ + i, output, logits);
        if (status.ok() && host_trace_) {
            const auto at = features_.size();
            features_.resize(at + chunk.size() * 4 * c.hidden);
            status = hip_status(hipMemcpyAsync(features_.data() + at, work_.feat, chunk.size() * 4 * c.hidden * sizeof(bf16_t),
                                               hipMemcpyDeviceToHost, stream_), "inkling2 download features");
            if (status.ok()) status = hip_status(hipStreamSynchronize(stream_), "inkling2 features");
        }
        if (!status.ok()) {
            failed_ = true;
            const auto drained = execution_status(stream_);
            return drained.ok() ? status : drained.with_context(status.message());
        }
    }
    const auto done = execution_status(stream_);
    if (!done.ok()) {
        failed_ = true;
        return done;
    }
    position_ += tokens.size();
    return result;
}

}
