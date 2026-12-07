#include "fixture.h"
#include "../../support/temp_dir.h"

namespace hy4_graph_test {

void check_packed_kv() {
    constexpr int rows = 4;
    std::vector<uint8_t> records(rows * 294);
    for (int r = 0; r < rows; ++r) {
        for (int sub = 0; sub < 2; ++sub) {
            auto* data = records.data() + 294 * r + 130 * sub;
            for (int i = 0; i < 128; ++i) data[i] = uint8_t(r * 13 + sub * 31 + i * 7);
            data[128] = 0;
            data[129] = 0x38;
        }
    }
    auto arena = gpu::GpuArena::create(0, 1 << 20);
    if (!arena.ok()) throw std::runtime_error(arena.status().message());
    auto allocate = [&](size_t bytes) { return arena.value().allocate_aligned(bytes, 128).value().data(); };
    auto* data = static_cast<uint8_t*>(allocate(records.size()));
    auto* suh = static_cast<uint16_t*>(allocate(512 * sizeof(uint16_t)));
    auto* pos = static_cast<int*>(allocate(sizeof(int)));
    auto* single = static_cast<_Float16*>(allocate(rows * 512 * sizeof(_Float16)));
    auto* batch = static_cast<_Float16*>(allocate(rows * 512 * sizeof(_Float16)));
    std::vector<uint16_t> scale(512, 0x3c00);
    checked(hipMemcpy(data, records.data(), records.size(), hipMemcpyHostToDevice));
    checked(hipMemcpy(suh, scale.data(), scale.size() * 2, hipMemcpyHostToDevice));
    checked(hipMemset(pos, 0, sizeof(int)));
    unpack_attention_kv(data, data, nullptr, 0, 0, rows, suh, single, nullptr, true, 0, rows,
                        nullptr, rows, nullptr, nullptr);
    unpack_attention_kv_batch(data, data, pos, pos, rows, rows, suh, batch, true, rows, nullptr, 0, 1, nullptr);
    std::vector<uint16_t> a(rows * 512), b(rows * 512);
    checked(hipMemcpy(a.data(), single, a.size() * 2, hipMemcpyDeviceToHost));
    checked(hipMemcpy(b.data(), batch, b.size() * 2, hipMemcpyDeviceToHost));
    if (a != b || std::all_of(a.begin(), a.end(), [](auto x) { return x == 0; }))
        throw std::runtime_error("KV の単一要求とバッチ復号の結果が一致しません");
}

void check_dump_logits(const Path& model_dir, int tp) {
    setenv("SHELF_HY4_LM_HEAD_TP", "1", 1);
    Checkpoint model(model_dir, resolve_engram(model_dir), {}, make_tp_owners(tp == 4 ? 4 : 1), 1, tp);
    share_tp_weights(model);
    Residency gpu(model, 64);
    if (tp == 2) {
        auto reserve = gpu.reserve();
        if (!reserve.ok()) throw std::runtime_error(reserve.message());
        gpu.upload();
    } else {
        reserve_logical(gpu);
    }
    if (!gpu.lm_head_tp) throw std::runtime_error("語彙分割が無効です");
    shelf_test::ScopedTempDir temp;
    if (!temp.ok()) throw std::runtime_error("一時ディレクトリを作成できません");
    const Path path = temp.child("logits.bin");
    const std::vector<int> prompt{802, 8778, 299};
    for (int chunk : {2, 3}) {
        std::vector<float> reference;
        for (auto graph : {"0", "1"}) {
            setenv("SHELF_HY4_GRAPH", graph, 1);
            auto expected = generate(gpu, prompt, 1, chunk, 0.f, 0, {});
            auto actual = generate(gpu, prompt, 1, chunk, 0.f, 0, path);
            std::vector<float> logits(120832);
            std::ifstream in(path, std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(logits.data()), logits.size() * sizeof(float)) ||
                in.peek() != std::ifstream::traits_type::eof() || actual != expected ||
                actual.front() != argmax_of(logits) || (!reference.empty() && logits != reference))
                throw std::runtime_error("保存した logits と生成 ID が一致しません");
            reference = std::move(logits);
            std::filesystem::remove(path);
        }
    }
    gpu.shutdown();
}

}
