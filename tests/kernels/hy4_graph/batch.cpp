#include "fixture.h"

namespace hy4_graph_test {

void compare_batches(const Path &body, const Path &draft, int ranks) {
    Checkpoint model(body, resolve_engram(body), draft, Owners{}, 1, 1);
    share_expert_weights(model);
    const std::vector<std::vector<int>> prompts{{802, 15063}, {12286, 859, 444}, {401, 82, 44, 276}, {120000}};
    constexpr int count = 4;
    for (auto [speculate, slots] : {std::pair{false, 32}, std::pair{true, 32}, std::pair{true, 4}}) {
        for (auto &owners : model.owners)
            owners.fill(0);
        setenv("SHELF_HY4_BATCH_DFLY", speculate ? "1" : "0", 1);
        Residency gpu(model, 32, slots);
        if (gpu.batch_draft != speculate) throw std::runtime_error("バッチ DFly2 の設定が異なります");
        auto status = gpu.reserve();
        if (!status.ok()) throw std::runtime_error(status.message());
        gpu.upload();
        logical_ranks(gpu, ranks);
        std::vector<std::vector<int>> baseline;
        model.has_draft = speculate;
        for (const auto &prompt : prompts)
            baseline.push_back(generate_batch(gpu, {prompt}, {count}, {}).front());
        model.has_draft = true;
        for (int batch = 2; slots == 32 && batch <= 32; ++batch) {
            if (batch > 16 && batch != 24 && batch != 32) continue;
            if (ranks != 1 && batch != 2 && batch != 4 && batch != 8 && batch != 16 && batch != 32) continue;
            std::vector<std::vector<int>> inputs;
            for (int i = 0; i < batch; ++i)
                inputs.push_back(prompts[i % prompts.size()]);
            for (bool graph : {false, true}) {
                setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
                setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
                auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
                auto results = generate_batch(gpu, inputs, std::vector<int>(batch, count), {});
                for (int i = 0; i < batch; ++i)
                    if (results.at(i) != baseline[i % prompts.size()])
                        throw std::runtime_error("バッチ生成が単独実行と異なります: B=" + std::to_string(batch) +
                                                 " slot=" + std::to_string(i));
                bool active = graph && graph_topology(ranks, 1, gpu.push, gpu.graph_room, gpu.peer);
                if ((gpu.target_replays > target_before) != active ||
                    (gpu.draft_replays > draft_before) != (active && speculate))
                    throw std::runtime_error("バッチ Graph の起動条件が異なります");
                printf("ep=%d draft=%d graph=%d batch=%d greedy=%d/%d\n", ranks, speculate, graph, batch, batch, batch);
                fflush(stdout);
            }
        }
        if (slots == 4) {
            std::vector<int> near_end(29, 802);
            auto tail = generate_batch(gpu, {near_end}, {3}, {}).front();
            std::array<std::vector<int>, 7> streamed;
            std::array<std::string, 7> reason;
            std::vector<int> started;
            Hy4BatchSession session(gpu, [&](int id, int token) {
                if (streamed[id].empty()) started.push_back(id);
                streamed[id].push_back(token);
            }, [&](int id, const std::vector<int> &ids, const char *finish) {
                if (ids != streamed[id]) throw std::runtime_error("配信した ID と終了通知が異なります");
                reason[id] = finish;
            });
            for (int id = 0; id < 6; ++id)
                session.admit({id, id == 5 ? near_end : prompts[id % 4], id == 5 ? 3 : count, {}});
            session.admit({6, prompts[2], count, {}});
            session.cancel(6);
            if (session.active() != 4 || session.queued() != 2)
                throw std::runtime_error("待機列の件数が異なります");
            for (int i = 0; i < 5; ++i) session.step();
            session.cancel(1);
            for (int i = 0; session.active() || session.queued(); ++i) {
                if (i > 64) throw std::runtime_error("バッチ処理が完了しません");
                session.step();
            }
            if (started != std::vector<int>{0, 1, 2, 3, 4, 5} || !session.draft_rounds() ||
                reason[1] != "cancelled" || reason[6] != "cancelled" || streamed[5] != tail)
                throw std::runtime_error("FIFO、キャンセルまたは KV 残量の検証に失敗しました");
            for (int id : {0, 2, 3, 4})
                if (streamed[id] != baseline[id % 4])
                    throw std::runtime_error("スロット再利用後の生成 ID が異なります");
            printf("ep=%d session=pass draft_rounds=%zu\n", ranks, session.draft_rounds());
        }
        if (slots == 4 && gpu.push) {
            std::vector<std::vector<int>> inputs{prompts[0], prompts[1]};
            std::vector<std::vector<int>> expected{baseline[0], baseline[1]};
            for (bool draft_only : {true, false}) {
                setenv("SHELF_HY4_GRAPH", draft_only ? "0" : "1", 1);
                setenv("SHELF_HY4_DRAFT_GRAPH", draft_only ? "1" : "0", 1);
                auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
                if (generate_batch(gpu, inputs, {count, count}, {}) != expected ||
                    (gpu.target_replays > target_before) == draft_only ||
                    (gpu.draft_replays > draft_before) != draft_only)
                    throw std::runtime_error("バッチ Graph の個別切り替えが異なります");
            }
            if (ranks == 1) {
                Hy4BatchOptions options{16, 0.7f, 0, 20, 0.95f};
                for (uint64_t seed : {117, 277}) {
                    options.seed = seed;
                    std::vector<std::vector<int>> sampled;
                    for (bool graph : {false, true}) {
                        setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
                        setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
                        auto ids = generate_batch(gpu, inputs, {6, 6}, options);
                        if (!graph) sampled = ids;
                        else if (ids != sampled)
                            throw std::runtime_error("バッチ Graph のサンプリング結果が異なります");
                    }
                }
            }
            for (bool fail_draft : {true, false}) {
                setenv("SHELF_HY4_GRAPH", fail_draft ? "0" : "1", 1);
                setenv("SHELF_HY4_DRAFT_GRAPH", fail_draft ? "1" : "0", 1);
                std::string errors;
                for (auto &plan : gpu.target_graphs) plan.release(gpu, errors);
                for (auto &plan : gpu.draft_graphs) plan.release(gpu, errors);
                if (!errors.empty()) throw std::runtime_error(errors);
                remaining_instantiations = fail_draft ? 1 : (ranks == 1 ? 2 : 3);
                auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
                if (generate_batch(gpu, inputs, {count, count}, {}) != expected ||
                    !(fail_draft ? gpu.draft_capture_failed : gpu.target_capture_failed) ||
                    gpu.target_replays != target_before || gpu.draft_replays != draft_before)
                    throw std::runtime_error("バッチ capture 失敗後の eager 復帰が異なります");
            }
        }
        gpu.shutdown();
    }
    setenv("SHELF_HY4_BATCH_DFLY", "1", 1);
    for (auto &owners : model.owners) owners.fill(0);
    Residency gpu(model, 2070, 2);
    auto status = gpu.reserve();
    if (!status.ok()) throw std::runtime_error(status.message());
    gpu.upload();
    logical_ranks(gpu, ranks);
    Hy4BatchOptions options{128};
    std::vector<std::vector<int>> inputs{std::vector<int>(2047), std::vector<int>(2053)};
    for (auto &input : inputs)
        for (size_t i = 0; i < input.size(); ++i) input[i] = 100 + int(i % 7);
    std::vector<std::vector<int>> expected;
    for (bool graph : {false, true}) {
        setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
        if (!graph)
            for (auto &input : inputs)
                expected.push_back(generate_batch(gpu, {input}, {6}, options).front());
        auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
        std::vector<std::vector<int>> generated(2);
        Hy4BatchSession session(gpu, [&](int id, int token) { generated[id].push_back(token); },
                                 [](int, const auto &, const char *) {});
        for (int i = 0; i < 2; ++i) session.admit({i, inputs[i], 6, options});
        while (session.active() || session.queued()) session.step();
        if (generated != expected)
            throw std::runtime_error("位置 2047・2053 混在時の生成 ID が異なります");
        if (graph && gpu.push && (gpu.target_replays == target_before || gpu.draft_replays == draft_before))
            throw std::runtime_error("疎な attention でバッチ Graph が起動しませんでした");
    }
    gpu.shutdown();
    if (ranks == 1) {
        auto make_prompt = [](int len, int salt) {
            std::vector<int> p(len);
            for (int i = 0; i < len; ++i) p[i] = 100 + (i + salt) % 13;
            return p;
        };
        std::vector<std::vector<int>> mix_prompts{
            make_prompt(128, 0), make_prompt(2045, 3), make_prompt(2099, 5), make_prompt(50, 7)};
        std::vector<std::vector<int>> sparse32(32, make_prompt(2099, 11));
        for (bool speculate : {false, true}) {
            setenv("SHELF_HY4_BATCH_DFLY", speculate ? "1" : "0", 1);
            for (auto &owners : model.owners) owners.fill(0);
            Residency mix_gpu(model, 2120, 32);
            auto mix_status = mix_gpu.reserve();
            if (!mix_status.ok()) throw std::runtime_error(mix_status.message());
            mix_gpu.upload();
            model.has_draft = speculate;
            std::vector<std::vector<int>> mix_ref;
            for (const auto &p : mix_prompts)
                mix_ref.push_back(generate_batch(mix_gpu, {p}, {16}, {1024, 0, 0, 0, 1}).front());
            std::vector<int> s32_ref = generate_batch(mix_gpu, {sparse32[0]}, {8}, {1024, 0, 0, 0, 1}).front();
            model.has_draft = true;
            for (bool graph : {false, true}) {
                setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
                setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
                auto got_mix = generate_batch(mix_gpu, mix_prompts, std::vector<int>(4, 16), {1024, 0, 0, 0, 1});
                for (size_t i = 0; i < mix_prompts.size(); ++i)
                    if (got_mix[i] != mix_ref[i])
                        throw std::runtime_error("長短混在バッチ生成が単独実行と異なります: draft=" +
                                                 std::to_string(speculate) + " graph=" + std::to_string(graph) +
                                                 " slot=" + std::to_string(i));
                auto got_32 = generate_batch(mix_gpu, sparse32, std::vector<int>(32, 8), {1024, 0, 0, 0, 1});
                for (int i = 0; i < 32; ++i)
                    if (got_32[i] != s32_ref)
                        throw std::runtime_error("c=32 長文バッチ生成が単独実行と異なります: draft=" +
                                                 std::to_string(speculate) + " graph=" + std::to_string(graph) +
                                                 " slot=" + std::to_string(i));
            }
            printf("mixed_sparse=pass c32_sparse=pass draft=%d\n", speculate);
            fflush(stdout);
            mix_gpu.shutdown();
        }
        setenv("SHELF_HY4_BATCH_DFLY", "1", 1);
    }
}

std::vector<float> prefill_logits(Residency &gpu, const std::vector<int> &prompt, int chunk) {
    Target target(gpu, 0.f, 0, 0, 1.f);
    for (size_t i = 0; i < prompt.size(); i += chunk) {
        size_t end = std::min(i + chunk, prompt.size());
        target.forward({prompt.begin() + i, prompt.begin() + end}, false, end == prompt.size());
    }
    auto device = target.head_logits(target.state.row(0));
    std::vector<float> logits(120832);
    target.op.copy(logits.data(), device, logits.size() * sizeof(float), hipMemcpyDeviceToHost);
    return logits;
}

void check_prefill(Residency &gpu, const std::vector<int> &prompt) {
    std::vector<float> reference;
    for (int pattern : {0x7f, 0xff}) {
        for (int chunk : {1, 6, 8, 15, 16, 20, 32}) {
            for (int r = 0; r < gpu.ranks; ++r) {
                checked(hipSetDevice(gpu.physical[r]));
                checked(hipMemsetAsync(gpu.workspace[r].base, pattern, gpu.workspace[r].size, gpu.compute[r]));
            }
            checked(hipSetDevice(gpu.physical[0]));
            gpu.release_slot_pages(0);
            if (!gpu.allocate_slot_pages(0, gpu.tokens))
                throw std::runtime_error("KV ページ割当に失敗しました");
            for (int layer = 0; layer < 42; ++layer) {
                if (!Residency::is_sparse_layer(layer)) {
                    auto slots = std::min(gpu.tokens, size_t(518));
                    checked(hipMemsetAsync(gpu.cache[0][layer], pattern, slots * 294, gpu.compute[0]));
                } else {
                    checked(hipMemsetAsync(gpu.cache[0][layer], pattern,
                                           gpu.kv_pages_total * kv_page_tokens * 294, gpu.compute[0]));
                    checked(hipMemsetAsync(gpu.index_keys[0][layer], pattern,
                                           gpu.kv_pages_total * kv_page_groups * 256, gpu.compute[0]));
                    checked(hipMemsetAsync(gpu.index_pending[0][layer], pattern, 12 * 256, gpu.compute[0]));
                }
            }
            auto logits = prefill_logits(gpu, prompt, chunk);
            if (reference.empty()) {
                if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("prefill logits に非有限値があります");
                reference = logits;
            }
            if (!same_bits(reference, logits))
                throw std::runtime_error("初期値またはチャンク長によって prefill logits が変化しました: chunk=" +
                                         std::to_string(chunk));
        }
    }
}

}
