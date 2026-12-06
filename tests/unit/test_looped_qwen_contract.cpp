#include <shelf/io/safetensors_reader.h>
#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/runtime/loop_gate.h>
#include "support/temp_dir.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL: %s\n", name);
        ++g_failures;
    }
}

void test_slot_clamping() {
    using shelf::runtime::clamp_loop_slot;
    using shelf::runtime::resolve_loop_pass_slots;

    check(clamp_loop_slot(0, 7u, 4u) == 0u, "clamp idx 0");
    check(clamp_loop_slot(1, 7u, 4u) == 1u, "clamp idx 1");
    check(clamp_loop_slot(2, 7u, 4u) == 2u, "clamp idx 2");
    check(clamp_loop_slot(5, 7u, 4u) == 2u, "clamp idx 5 capped at Tmax-2=2");
    check(clamp_loop_slot(-1, 7u, 4u) == 0u, "clamp negative idx to 0");

    auto p2 = resolve_loop_pass_slots(0u, 2u, 7u, 7u, 4u);
    check(p2.pass_idx == 0u && p2.rem_idx == 0u, "T=2 slot pair");

    const std::vector<std::pair<std::uint32_t, std::uint32_t>> expected_t3 = {{0u, 1u}, {1u, 0u}};
    for (std::uint32_t e = 0u; e < 2u; ++e) {
        auto p = resolve_loop_pass_slots(e, 3u, 7u, 7u, 4u);
        check(p.pass_idx == expected_t3[e].first && p.rem_idx == expected_t3[e].second, "T=3 slot pair");
    }

    const std::vector<std::pair<std::uint32_t, std::uint32_t>> expected_t4 = {{0u, 2u}, {1u, 1u}, {2u, 0u}};
    for (std::uint32_t e = 0u; e < 3u; ++e) {
        auto p = resolve_loop_pass_slots(e, 4u, 7u, 7u, 4u);
        check(p.pass_idx == expected_t4[e].first && p.rem_idx == expected_t4[e].second, "T=4 slot pair");
    }

    const std::vector<std::pair<std::uint32_t, std::uint32_t>> expected_t6 = {
        {0u, 2u}, {1u, 2u}, {2u, 2u}, {2u, 1u}, {2u, 0u}
    };
    for (std::uint32_t e = 0u; e < 5u; ++e) {
        auto p = resolve_loop_pass_slots(e, 6u, 7u, 7u, 4u);
        check(p.pass_idx == expected_t6[e].first && p.rem_idx == expected_t6[e].second, "T=6 slot pair");
    }

    const std::vector<std::pair<std::uint32_t, std::uint32_t>> expected_t10 = {
        {0u, 2u}, {1u, 2u}, {2u, 2u}, {2u, 2u}, {2u, 2u}, {2u, 2u}, {2u, 2u}, {2u, 1u}, {2u, 0u}
    };
    for (std::uint32_t e = 0u; e < 9u; ++e) {
        auto p = resolve_loop_pass_slots(e, 10u, 7u, 7u, 4u);
        check(p.pass_idx == expected_t10[e].first && p.rem_idx == expected_t10[e].second, "T=10 slot pair");
    }
}

void test_loop_cd_alpha_and_gate_parsing() {
    using shelf::runtime::LoopGateMode;
    using shelf::runtime::parse_loop_gate_mode;
    using shelf::runtime::resolve_effective_loop_cd_alpha;

    LoopGateMode mode = LoopGateMode::Off;
    check(parse_loop_gate_mode("think", mode) && mode == LoopGateMode::Think, "parse think");
    check(parse_loop_gate_mode("always", mode) && mode == LoopGateMode::Always, "parse always");
    check(parse_loop_gate_mode("off", mode) && mode == LoopGateMode::Off, "parse off");
    check(!parse_loop_gate_mode("bad", mode), "reject invalid mode");

    check(resolve_effective_loop_cd_alpha(1u, LoopGateMode::Think, -1.0f) == 0.0f, "T=1 alpha=0");
    check(resolve_effective_loop_cd_alpha(2u, LoopGateMode::Think, -1.0f) == 0.0f, "T=2 auto alpha=0");
    check(resolve_effective_loop_cd_alpha(3u, LoopGateMode::Think, -1.0f) > 0.149f &&
          resolve_effective_loop_cd_alpha(3u, LoopGateMode::Think, -1.0f) < 0.151f, "T=3 auto alpha=0.15");
    check(resolve_effective_loop_cd_alpha(4u, LoopGateMode::Always, -1.0f) > 0.149f &&
          resolve_effective_loop_cd_alpha(4u, LoopGateMode::Always, -1.0f) < 0.151f, "T=4 auto alpha=0.15");
    check(resolve_effective_loop_cd_alpha(3u, LoopGateMode::Off, 0.25f) == 0.0f, "gate off zeros alpha");
    check(resolve_effective_loop_cd_alpha(2u, LoopGateMode::Always, 0.2f) > 0.199f, "explicit alpha at T=2");
}

void test_think_state_machine() {
    using shelf::runtime::scan_loop_think_state;
    using shelf::runtime::step_loop_think_state;
    constexpr std::int32_t kStart = 248068;
    constexpr std::int32_t kEnd = 248069;

    check(step_loop_think_state(0u, 100, kStart, kEnd) == 0u, "outside stays 0");
    check(step_loop_think_state(0u, kStart, kStart, kEnd) == 1u, "think start sets 1");
    check(step_loop_think_state(1u, 100, kStart, kEnd) == 1u, "inside stays 1");
    check(step_loop_think_state(1u, kEnd, kStart, kEnd) == 0u, "think end excludes end token");

    const std::vector<std::int32_t> seq = {1, 2, kStart, 3, 4, kEnd, 5, kStart, 6};
    check(scan_loop_think_state(seq, 0u, kStart, kEnd) == 1u, "scan reopens second think");
    const std::vector<std::int32_t> closed = {1, kStart, 2, kEnd, 3};
    check(scan_loop_think_state(closed, 0u, kStart, kEnd) == 0u, "scan closes think");
    const std::vector<std::int32_t> cont = {10, 11};
    check(scan_loop_think_state(cont, 1u, kStart, kEnd) == 1u, "scan keeps active state across suffix");
    const std::vector<std::int32_t> close_cont = {10, kEnd, 11};
    check(scan_loop_think_state(close_cont, 1u, kStart, kEnd) == 0u, "scan closes active state across suffix");
}

void test_adapter_metadata_io() {
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_looped_adapter_");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& tmp = temp_dir.path();
    const fs::path st = tmp / "ckpt_200.safetensors";
    const fs::path js = tmp / "ckpt_200.json";
    {
        std::ofstream f(st, std::ios::binary);
        f << "dummy";
    }
    {
        std::ofstream f(js);
        f << R"({"version":2,"T_max":4,"loop_config":{"core_start":24,"core_end":40,"entry_rank":128,"mixer_rank":128,"lora_rank":16,"lora_alpha":32.0,"coda_lora_rank":16,"coda_lora_layers":12,"per_pass_conditioning":true}})";
    }
    auto resolved = shelf::qwen35::resolve_looped_adapter_files(tmp.string());
    check(resolved.ok(), "resolve adapter directory");
    check(resolved.value().first == st.string(), "resolved safetensors path");
    check(resolved.value().second == js.string(), "resolved json path");
    auto meta = shelf::qwen35::read_looped_adapter_metadata(js.string());
    check(meta.ok(), "read metadata ok");
    check(meta.value().core_start == 24u && meta.value().core_end == 40u, "core_start/end");
    check(meta.value().t_max == 4u && meta.value().lora_rank == 16u, "t_max and lora_rank");

    {
        std::ofstream f(js);
        f << R"({"version":"two","loop_config":{"core_start":24}})";
    }
    check(!shelf::qwen35::read_looped_adapter_metadata(js.string()).ok(), "reject malformed metadata");

    const fs::path st_null_meta = tmp / "null_meta.safetensors";
    {
        const std::string hdr = R"({"__metadata__":null,"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        const std::uint64_t hlen = hdr.size();
        const float payload[2] = {1.5f, -2.5f};
        std::ofstream f(st_null_meta, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(payload), sizeof(payload));
    }
    auto reader = shelf::io::SafetensorsReader::open(st_null_meta.string());
    check(reader.ok(), "safetensors open with null __metadata__");
}

}

int main() {
    test_slot_clamping();
    test_loop_cd_alpha_and_gate_parsing();
    test_think_state_machine();
    test_adapter_metadata_io();
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
