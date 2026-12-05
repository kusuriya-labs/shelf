#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/model_weights_factory.h>

#include <cstdio>
#include <string_view>

using namespace shelf::inkling2;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1];
    const bool int8_mode = argc >= 3 && std::string_view(argv[2]) == "int8";
    auto ckpt = HostCheckpoint::open(dir);
    if (!ckpt.ok()) {
        std::fprintf(stderr, "%s\n", ckpt.status().message().c_str());
        return 1;
    }
    auto family = shelf::models::probe_model_dir(dir);
    if (!family.ok() || family.value() != shelf::models::ModelFamily::Inkling2) return 2;
    auto runtime = shelf::models::resolve_model_options({.model_dir = dir});
    if (runtime.status().code() != shelf::Status::Code::unsupported) return 2;
    const auto& host = ckpt.value();
    const auto plan = visits(host.config());
    for (std::size_t i = 0; i < 48; ++i) {
        const auto& v = plan[i];
        const auto p = i < 6 ? i : i >= 42 ? i - 24 : 6 + (i - 6) % 12;
        if (v.physical != p || v.pass != (i < 6 || i >= 42 ? 0 : (i - 6) / 12) ||
            v.cache_slot != i || v.sliding != (p % 6 != 5) || v.starts_block != (i % 6 == 0) ||
            v.restart != (i == 18 || i == 30)) return 2;
    }
    const std::size_t expected_plan = int8_mode ? 990 : 822;
    if (host.plan().size() != expected_plan || host.bytes("model.visual.patch.weight").ok() ||
        host.bytes("mtp.mask_embed").ok()) return 2;
    if (int8_mode) {
        if (host.plan().at("model.llm.layers.0.attn.gate_attn.int8_w32").scheme != Scheme::Int8W32 ||
            host.plan().at("model.llm.layers.0.attn.gate_attn.int8_w32_scales").scheme != Scheme::Int8W32 ||
            host.plan().at("model.llm.layers.6.controllers.attn.down_weight.int8_w32").scheme != Scheme::Int8W32 ||
            host.plan().at("model.llm.layers.6.controllers.attn.down_weight.int8_w32_scales").scheme != Scheme::Int8W32) {
            return 2;
        }
    }
    std::size_t total = 0;
    for (const auto& [name, spec] : host.plan()) {
        auto data = host.bytes(name);
        if (!data.ok() || data.value().empty()) return 2;
        if (argc == 2 && !name.ends_with("_outer_scale_denominator") &&
            data.value()[0] != std::byte{0x5a}) return 2;
        total += data.value().size();
    }
    std::printf("%zu tensors, %zu bytes\n", host.plan().size(), total);
    const std::string base = "model.llm.layers.";
    const std::string w = ".mlp.experts.w13_weight";
    if (host.plan().at(base + "19" + w).scheme != Scheme::Nvfp4 ||
        host.plan().at(base + "20" + w).scheme != Scheme::Mxfp8) return 2;
    if (argc == 2) {
        auto nv = host.expert_row(base + "19" + w, 1, 3);
        auto mx = host.expert_row(base + "20" + w, 1, 3);
        if (!nv.ok() || !mx.ok() || nv.value().size() != 64 || mx.value().size() != 64) return 2;
        constexpr float scale[] = {1, 2, .5f, 1};
        for (unsigned j = 0; j < 64; ++j) {
            if (nv.value()[j].data != shelf::f32_to_bf16_rne((j % 2 ? -1.5f : 1) * 3 * scale[j / 16]) ||
                mx.value()[j].data != shelf::f32_to_bf16_rne(j < 32 ? -2 : -.5f)) return 2;
        }
        if (host.expert_row(base + "19" + w, 3, 0).ok()) return 2;
    }
    return 0;
}
