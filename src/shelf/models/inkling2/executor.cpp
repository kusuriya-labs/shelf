#include <shelf/models/inkling2/executor.h>

#include <algorithm>
#include <cmath>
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
    auto kernels = hip_status(gpu_ops::prepare(), "inkling2 prepare kernels");
    if (!kernels.ok()) return kernels;
    const std::string root = "model.llm.";
    std::map<std::string, gpu::DeviceAllocationView> allocations;
    for (const auto& [name, spec] : host.plan()) {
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
    status = matrix("unembed.weight", out.lm_head_);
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
        l.q = b("attn.wq_du.weight"); l.k = b("attn.wk_dv.weight"); l.v = b("attn.wv_dv.weight");
        l.r = b("attn.wr_du.weight"); l.o = b("attn.wo_ud.weight");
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
        l.gate_up = packed("w13", 2 * c.intermediate, c.hidden);
        l.down = packed("w2", c.hidden, c.intermediate);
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
        const bool wide = out.fast_experts_ && d % 64 == 0 && c.intermediate % 64 == 0;
        if (wide && b >= 64) take(w.expert_slots, b * d * c.top_k);
        take(w.expert_out, (wide ? std::min<std::size_t>(b, 63) : b)
                           * std::max(2 * c.intermediate, d) * c.top_k);
        take(w.active, b * c.intermediate * c.top_k);
        take(w.logits, std::min<std::size_t>(b, logits_tile) * c.unpadded_vocab);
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
    return out;
}

Status Executor::step(std::span<const std::uint32_t> tokens, int pos, Output output, float* logits) {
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
    embed(weights_->embedding_.bf16.data<bf16_t>(), w.tokens, weights_->embed_norm_, row(0), d, c.norm_eps, s, b);
    int block = 0;
    const bool grouped = b >= 16 && fast_experts_;
    for (const auto& v : plan_) {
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
        project(xq, l.q, w.q, qwidth, d);
        project(xq, l.r, w.r, h.query * c.d_rel, d);
        project(xq, l.gate, w.gate, qwidth, d);
        project(xq, l.sink, w.sink, h.query, d);
        project(xk, l.k, w.k, kvwidth, d);
        project(xv, l.v, w.v, kvwidth, d);
        if (!v.sliding) {
            project(xk, l.k_taps, w.k_taps, h.kv * c.kernel, d);
            project(xv, l.v_taps, w.v_taps, h.kv * c.kernel, d);
        }
        if (launch != hipSuccess) return hip_status(launch, "inkling2 attention projection");
        const auto offset = b == 1 ? static_cast<std::size_t>(pos % state.capacity) * kvwidth : 0;
        auto* keys = b == 1 ? state.key : w.chunk_keys;
        auto* values = b == 1 ? state.value : w.chunk_values;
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
                b == 1 ? nullptr : keys, b == 1 ? nullptr : values, static_cast<int>(h.query),
                static_cast<int>(h.kv), static_cast<int>(h.dim), static_cast<int>(c.d_rel),
                static_cast<int>(v.sliding ? c.window : c.extent), state.capacity,
                v.sliding ? state.capacity : 0, pos}, w.attended, w.attention_partial, s, b);
        if (b > 1) commit_cache(keys, values, state.key, state.value, kvwidth, pos, state.capacity, s, b);
        project(w.attended, l.o, w.attn_out, d, qwidth);
        float* attn_conv = v.starts_block ? row(++block) : w.conv_out;
        conv(w.attn_out, {l.attn_conv, nullptr, state.attn_conv, d, static_cast<int>(c.kernel), 0},
             pos, nullptr, nullptr, attn_conv, s, b);
        mixed(block + 1, v.starts_block ? nullptr : attn_conv, l.mlp_query, v.pass ? nullptr : l.mlp_norm, w.mlp);
        if (v.pass) blend_stream(l, 3, w.mlp);
        project(w.mlp, l.router, w.router, c.experts, d, false);
        if (launch != hipSuccess) return hip_status(launch, "inkling2 block projection");
        route(w.router, l.router_bias, w.experts, w.routes, c.experts, top, c.route_scale, s, b);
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
        conv(w.mlp_out, {l.mlp_conv, nullptr, state.mlp_conv, d, static_cast<int>(c.kernel), 0},
             pos, attn_conv, v.starts_block ? nullptr : row(block), row(block), s, b);
    }
    if (!logits) return Status::make_ok();
    const int first = output == Output::All ? 0 : b - 1;
    for (int base = first; base < b; base += logits_tile) {
        const int count = std::min(logits_tile, b - base);
        mix(w.stack + base * d, block + 1, nullptr, weights_->output_query_, w.mixed,
            weights_->norm_, w.mlp, d, c.normalize_values, c.norm_eps, s, count, stride);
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
        const auto status = step(chunk, position_ + i, output, logits);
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
