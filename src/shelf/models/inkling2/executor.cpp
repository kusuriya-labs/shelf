#include <shelf/models/inkling2/executor.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace shelf::inkling2 {
namespace {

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
    if (!std::string_view(props.gcnArchName).starts_with("gfx1201"))
        return Status::unsupported("inkling2: requires gfx1201", __FILE__, __LINE__);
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
        auto view = arena.allocate_aligned(bytes.value().size(), 16);
        if (!view.ok()) return view.status().with_context(name);
        allocations.emplace(name, view.value());
    }
    for (const auto& [name, view] : allocations) {
        const auto bytes = host.bytes(name).value();
        auto status = hip_status(hipMemcpyAsync(view.data(), bytes.data(), bytes.size(),
                                                hipMemcpyHostToDevice, stream), "inkling2 upload");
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
    auto status = matrix("embed.weight", out.embedding_);
    if (!status.ok()) return status;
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
            return hip_status(hipMemcpy(dst.data<void>(), src, bytes.size(), hipMemcpyHostToDevice),
                              "inkling2 EXL3 upload");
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
        l.gate = b("attn.gate_attn.weight"); l.sink = b("attn.attn_sink_proj.weight");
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
                l.controllers[s] = {b(p + "down_weight"), b(p + "gain_weight"), b(p + "forget_weight"),
                                    s == 3 ? l.mlp_norm : l.attn_norm[s]};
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
                    status = hip_status(hipMemcpy(dest + e * stride, bytes.data(), stride, hipMemcpyHostToDevice),
                                        "inkling2 expert upload");
                    if (!status.ok()) return status;
                }
            }
        }
    }
    return out;
}

Result<Executor> Executor::create(std::shared_ptr<const ModelWeights> weights, gpu::GpuArena& arena,
                                 std::size_t max_tokens, hipStream_t stream) {
    if (!weights || weights->device_ != arena.device() || !max_tokens || max_tokens > weights->config_.max_length)
        return invalid("inkling2: invalid state device or context length");
    auto device = gpu::ScopedDevice::create(arena.device());
    if (!device.ok()) return device.status();
    Executor out;
    out.weights_ = std::move(weights);
    out.stream_ = stream;
    out.limit_ = max_tokens;
    const char* path = std::getenv("SHELF_INKLING2_EXPERTS");
    if (!path || std::string_view(path) == "fast") out.fast_experts_ = true;
    else if (std::string_view(path) != "reference") return invalid("inkling2: invalid SHELF_INKLING2_EXPERTS");
    const auto& c = out.weights_->config_;
    out.plan_ = visits(c);
    auto layout = [&](std::byte* memory) {
        std::size_t offset = 0;
        auto take = [&]<class T>(T*& dst, std::size_t count) {
            offset = (offset + alignof(T) - 1) & ~(alignof(T) - 1);
            dst = memory ? reinterpret_cast<T*>(memory + offset) : nullptr;
            offset += count * sizeof(T);
        };
        const auto d = c.hidden;
        const auto q = std::max(c.full.query * c.full.dim, c.swa.query * c.swa.dim);
        const auto kv = std::max(c.full.kv * c.full.dim, c.swa.kv * c.swa.dim);
        const auto r = std::max(c.full.query, c.swa.query) * c.d_rel;
        auto& w = out.work_;
        take(w.stack, gpu_ops::stack_rows * d);
        take(w.prelude, d); take(w.bank, 2 * d); take(w.attn, 3 * d); take(w.mlp, d);
        take(w.mixed, d); take(w.message, d); take(w.pair, 2 * d); take(w.rank, c.gate_rank);
        take(w.q, q); take(w.k, kv); take(w.v, kv); take(w.r, r);
        take(w.gate, q); take(w.sink, std::max(c.full.query, c.swa.query)); take(w.attended, q);
        take(w.k_taps, c.full.kv * c.kernel); take(w.v_taps, c.full.kv * c.kernel);
        take(w.attn_out, d); take(w.conv_out, d); take(w.mlp_out, d);
        take(w.router, c.experts); take(w.experts, c.top_k); take(w.routes, c.top_k);
        take(w.gate_up, 2 * c.intermediate * c.top_k); take(w.active, c.intermediate * c.top_k);
        take(w.down, d * c.top_k);
        if (c.exl3) {
            const auto k = std::max(q, d);
            take(w.codes, k); take(w.scales, k / 128);
            take(w.accum, std::max<std::size_t>(out.weights_->lm_head_.rows, k));
            take(w.grouped, kernel::kExl3W16A16RowTile * c.top_k * std::max(d, 2 * c.intermediate));
            take(w.group_rows, c.top_k + 1); take(w.row_token, kernel::kExl3W16A16RowTile * c.top_k);
        }
        take(w.logits, c.exl3 ? out.weights_->lm_head_.rows : c.unpadded_vocab);
        out.kv_bytes_ = 0;
        for (const Visit& visit : out.plan_) {
            auto& state = out.state_[visit.cache_slot];
            const auto h = visit.sliding ? c.swa : c.full;
            const auto width = h.kv * h.dim;
            state.capacity = visit.sliding ? std::min(max_tokens, c.window) : max_tokens;
            out.kv_bytes_ += 2 * width * state.capacity * sizeof(bf16_t);
            take(state.key, width * state.capacity); take(state.value, width * state.capacity);
            take(state.k_conv, c.kernel * width); take(state.v_conv, c.kernel * width);
            take(state.attn_conv, c.kernel * d); take(state.mlp_conv, c.kernel * d);
        }
        return offset;
    };
    auto view = arena.allocate_aligned(layout(nullptr), 64);
    if (!view.ok()) return view.status();
    layout(static_cast<std::byte*>(view.value().data()));
    return out;
}

Status Executor::step(std::uint32_t token, int pos, bool emit) {
    using namespace gpu_ops;
    const auto& c = weights_->config_;
    auto& w = work_;
    const int d = c.hidden, mid = c.intermediate, top = c.top_k;
    const auto s = stream_;
    auto row = [&](int i) { return w.stack + i * d; };
    auto copy = [&](float* to, const float* from, std::size_t n) {
        return hip_status(hipMemcpyAsync(to, from, n * sizeof(float), hipMemcpyDeviceToDevice, s),
                          "inkling2 copy stack");
    };
    auto project = [&](const bf16_t* x, const bf16_t* matrix, float* out, int n, int k) {
        linear(x, matrix, out, n, k, true, 0, s);
    };
    auto exl = [&](const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap = 0) {
        const auto k = m.cols, n = m.rows;
        auto err = kernel::launch_exl3_mul24_rotate_quantize(x, k, m.exl3_suh.data<uint16_t>(),
            w.codes, w.scales, 1, k, k, k / 128 * sizeof(float), s);
        if (err == hipSuccess) err = kernel::launch_exl3_mul24_gemm(w.codes, w.scales, k,
            k / 128 * sizeof(float), m.codes.data<uint16_t>(), m.exl3_ka, w.accum, 1, n, k, 1, s);
        if (err == hipSuccess) err = kernel::launch_exl3_mul24_rotate_out(w.accum, m.exl3_svh.data<uint16_t>(),
            dst, kernel::Exl3OutputDType::F32, 1, n, n, 1, s);
        if (err == hipSuccess) finish_linear(dst, n, cap, s);
        return hip_status(err, "inkling2 mul24 projection");
    };
    auto mixed = [&](int n, const float* add, const float* query, const bf16_t* norm, bf16_t* out) {
        mix(w.stack, n, add, query, w.mixed, norm, out, d, c.normalize_values, c.norm_eps, s);
    };
    auto blend_stream = [&](const ModelWeights::Layer& l, int stream, bf16_t* dest) {
        const float* query = stream == 0 ? l.attn_message : stream == 3 ? l.attn_message + d
                                                                    : l.kv_message + (stream - 1) * d;
        mix(w.bank, 2, nullptr, query, w.message, nullptr, nullptr, d, true, c.norm_eps, s);
        blend(w.mixed, w.message, l.controllers[stream], w.pair, w.rank, dest, d, c.norm_eps, s);
    };
    embed(weights_->embedding_.bf16.data<bf16_t>(), token, row(0), d, s);
    rms(row(0), weights_->embed_norm_, row(0), d, c.norm_eps, s);
    int block = 0;
    const float tau = 1.f + c.log_scaling_alpha * std::log(std::max(1.f, (pos + 1.f) / c.log_scaling_floor));
    for (const auto& v : plan_) {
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
        const bf16_t* const xq = w.attn;
        const bf16_t* xk = xq;
        const bf16_t* xv = xq;
        for (int j = 0; j < (v.sliding && !v.pass ? 1 : 3); ++j) {
            bf16_t* dest = w.attn + j * d;
            if (!v.physical) rms(row(0), l.attn_norm[j], dest, d, c.norm_eps, s);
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
        project(xq, l.gate, w.gate, qwidth, d);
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
        conv(w.k, {l.k_conv, v.sliding ? nullptr : w.k_taps, state.k_conv, kvwidth,
                   static_cast<int>(c.kernel), static_cast<int>(h.dim)}, pos, nullptr, nullptr, w.k, s);
        conv(w.v, {l.v_conv, v.sliding ? nullptr : w.v_taps, state.v_conv, kvwidth,
                   static_cast<int>(c.kernel), static_cast<int>(h.dim)}, pos, nullptr, nullptr, w.v, s);
        const auto offset = static_cast<std::size_t>(pos % state.capacity) * kvwidth;
        cache(w.k, state.key + offset, h.kv, h.dim, c.qk_clip, c.norm_eps, s);
        cache(w.v, state.value + offset, h.kv, h.dim, 0, c.norm_eps, s);
        clip(w.q, l.q_scale, h.query, h.dim, c.qk_clip, v.sliding ? 1.f : tau, s);
        clip(w.r, l.r_scale, h.query, c.d_rel, c.rel_clip, v.sliding ? 1.f : tau, s);
        attend({w.q, w.r, w.gate, w.sink, l.relative, state.key, state.value, static_cast<int>(h.query),
                static_cast<int>(h.kv), static_cast<int>(h.dim), static_cast<int>(c.d_rel),
                static_cast<int>(v.sliding ? c.window : c.extent), state.capacity,
                v.sliding ? state.capacity : 0, pos}, w.attended, s);
        if (c.exl3) {
            auto st = exl(w.attended, l.projections[3], w.attn_out);
            if (!st.ok()) return st;
        } else project(w.attended, l.o, w.attn_out, d, qwidth);
        float* attn_conv = v.starts_block ? row(++block) : w.conv_out;
        conv(w.attn_out, {l.attn_conv, nullptr, state.attn_conv, d, static_cast<int>(c.kernel), 0},
             pos, nullptr, nullptr, attn_conv, s);
        mixed(block + 1, v.starts_block ? nullptr : attn_conv, l.mlp_query, v.pass ? nullptr : l.mlp_norm, w.mlp);
        if (v.pass) blend_stream(l, 3, w.mlp);
        linear(w.mlp, l.router, w.router, c.experts, d, false, 0, s);
        route(w.router, l.router_bias, w.experts, w.routes, c.experts, top, c.route_scale, s);
        if (c.exl3) {
            auto st = hip_status(exl_experts(w.mlp, l.exl_experts[0], w.experts, w.group_rows, w.row_token,
                                             w.grouped, w.gate_up, top, true, s), "inkling2 mul24 w13");
            if (!st.ok()) return st;
        } else packed_linear(w.mlp, l.gate_up, w.experts, w.gate_up, top, true, s, fast_experts_);
        swiglu(w.gate_up, w.routes, w.active, mid, top, c.gate_softcap, c.up_softcap, s);
        if (c.exl3) {
            auto st = hip_status(exl_experts(w.active, l.exl_experts[1], w.experts, w.group_rows, w.row_token,
                                             w.grouped, w.down, top, false, s), "inkling2 mul24 w2");
            if (!st.ok()) return st;
        } else packed_linear(w.active, l.down, w.experts, w.down, top, false, s, fast_experts_);
        combine(w.down, w.mlp_out, d, top, s);
        conv(w.mlp_out, {l.mlp_conv, nullptr, state.mlp_conv, d, static_cast<int>(c.kernel), 0},
             pos, attn_conv, v.starts_block ? nullptr : row(block), row(block), s);
    }
    if (emit) {
        mixed(block + 1, nullptr, weights_->output_query_, weights_->norm_, w.mlp);
        if (c.exl3) return exl(w.mlp, weights_->lm_head_, w.logits, c.logit_softcap);
        linear(w.mlp, weights_->lm_head_.bf16.data<bf16_t>(), w.logits, c.unpadded_vocab, d, false, c.logit_softcap, s);
    }
    return Status::make_ok();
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
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const bool emit = all || i + 1 == tokens.size();
        auto status = step(tokens[i], position_ + i, emit);
        if (status.ok() && emit) {
            status = hip_status(hipMemcpyAsync(result.data() + (all ? i : 0) * c.unpadded_vocab, work_.logits,
                c.unpadded_vocab * sizeof(float), hipMemcpyDeviceToHost, stream_), "inkling2 download logits");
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
