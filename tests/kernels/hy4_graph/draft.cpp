#include "fixture.h"

namespace hy4_graph_test {

void compare_ragged(const Path &body, const Path &draft) {
    const std::vector<int> short_prompt{802, 15063, 2576, 12286};
    std::vector<std::vector<int>> prompts{short_prompt, std::vector<int>(2047),
                                         std::vector<int>(2053), {401, 82, 44, 276}};
    for (int lane : {1, 2})
        for (size_t i = 0; i < prompts[lane].size(); ++i)
            prompts[lane][i] = 100 + int((i * 7 + lane) % 101);
    constexpr int count = 12, adaptive_count = 48;
    setenv("SHELF_HY4_BATCH_DFLY", "1", 1);
    setenv("SHELF_HY4_LM_HEAD_TP", "1", 1);
    Checkpoint sharded(body, body, draft, make_tp_owners(4), 4);
    for (int ranks : {1, 4}) {
        setenv("SHELF_HY4_TP_TRANSPORT", "push", 1);
        std::vector<std::vector<int>> reference;
        std::vector<int> adaptive_ref;
        {
            Checkpoint model(body, body, draft, Owners{}, 1);
            share_expert_weights(model);
            model.has_draft = false;
            Residency gpu(model, 2112, 1);
            auto status = gpu.reserve();
            if (!status.ok()) throw std::runtime_error(status.message());
            gpu.upload();
            if (ranks == 4) {
                logical_head_ranks(gpu, ranks);
                logical_lm_head_tp(gpu, sharded);
            }
            for (const auto &prompt : prompts)
                reference.push_back(generate(gpu, prompt, count, 1024, 0, 0, {}, 0, 1, {}, true));
            adaptive_ref = generate(gpu, short_prompt, adaptive_count, 1024, 0, 0, {}, 0, 1, {}, true);
            gpu.shutdown();
        }
        for (const char *transport : {"push", "peer", "host"}) {
            if (ranks == 1 && std::string_view(transport) != "push") continue;
            setenv("SHELF_HY4_TP_TRANSPORT", transport, 1);
            Checkpoint model(body, body, draft, Owners{}, 1);
            share_expert_weights(model);
            Residency gpu(model, 2112, 4);
            auto status = gpu.reserve();
            if (!status.ok()) throw std::runtime_error(status.message());
            gpu.upload();
            if (ranks == 4) {
                logical_head_ranks(gpu, ranks);
                logical_lm_head_tp(gpu, sharded);
            }
            {
                std::vector<std::vector<int>> output(4);
                Hy4BatchSession session(gpu, {}, [&](int id, const auto &ids, const char *) { output[id] = ids; });
                session.set_prefill_decode_interval(0);
                for (int id = 0; id < 4; ++id)
                    session.admit({id, prompts[id], count, {1024, 0, 0, 0, 1, true, 2 + id}});
                while (session.draft_rounds() == 0 && session.active()) session.step();
                if (session.draft_rounds() != 4)
                    throw std::runtime_error("最初のラウンドで 4 スロットを同時検証できませんでした");
                for (int id = 0; id < 4; ++id) {
                    auto slot = session.slot_stats(id);
                    if (!slot || slot->draft_tokens != 2 + id || slot->draft_rounds != 1)
                        throw std::runtime_error("スロット別の検証幅またはラウンド数が不正です");
                }
                while (session.active()) session.step();
                for (int id = 0; id < 4; ++id) {
                    auto mismatch = std::mismatch(output[id].begin(), output[id].end(),
                                                  reference[id].begin(), reference[id].end());
                    if (mismatch.first != output[id].end() || mismatch.second != reference[id].end())
                        throw std::runtime_error("混在 K の greedy ID が不一致: slot=" + std::to_string(id) +
                            " token=" + std::to_string(mismatch.first - output[id].begin()) +
                            " lm_head_tp=" + std::to_string(ranks) + " transport=" + transport);
                }
            }
            {
                std::vector<std::vector<int>> output(2);
                size_t completed_switches = 0;
                Hy4BatchSession session(gpu, {}, [&](int id, const auto &ids, const char *) {
                    output[id] = ids;
                    completed_switches += session.last_request_stats().k_switches;
                }, default_draft_tokens, true);
                Hy4BatchOptions options;
                options.ignore_eos = true;
                session.admit({0, short_prompt, adaptive_count, options});
                while (session.active() && session.k_switches() == 0) session.step();
                session.admit({1, short_prompt, adaptive_count, options});
                bool verified = false;
                while (session.active()) {
                    auto a = session.slot_stats(0), b = session.slot_stats(1);
                    auto before = session.draft_rounds();
                    session.step();
                    if (a && b && a->draft_tokens != b->draft_tokens && session.draft_rounds() == before + 2)
                        verified = true;
                }
                if (!verified || session.k_switches() != completed_switches ||
                    output[0] != adaptive_ref || output[1] != adaptive_ref)
                    throw std::runtime_error("要求別の Adaptive K 検証結果が不正です");
            }
            gpu.shutdown();
            printf("ragged lm_head_tp=%d transport=%s K=2,3,4,5 sparse=2047,2053 adaptive=pass\n", ranks, transport);
            fflush(stdout);
        }
    }
    unsetenv("SHELF_HY4_TP_TRANSPORT");
}
void compare_draft_counts(const Path &body, const Path &draft) {
    Checkpoint model(body, resolve_engram(body), draft, Owners{}, 1);
    share_expert_weights(model);
    for (auto &owners : model.owners)
        owners.fill(0);
    std::vector<int> prompt_short{802, 15063, 2576, 12286};
    std::vector<int> prompt_512(510);
    std::vector<int> prompt_2048(2046);
    for (size_t i = 0; i < prompt_512.size(); ++i)
        prompt_512[i] = 100 + int(i * 13 % 97);
    for (size_t i = 0; i < prompt_2048.size(); ++i)
        prompt_2048[i] = 100 + int(i * 7 % 101);
    const std::vector<std::vector<int>> cases{prompt_short, prompt_512, prompt_2048};
    const std::vector<int> counts{12, 10, 10};
    constexpr int adaptive_count = 48;
    std::vector<std::vector<int>> baselines;
    std::vector<int> adaptive_baseline;
    {
        Residency single_gpu(model, 2100, 1);
        auto status = single_gpu.reserve();
        if (!status.ok())
            throw std::runtime_error(status.message());
        single_gpu.upload();
        model.has_draft = false;
        setenv("SHELF_HY4_GRAPH", "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", "0", 1);
        for (size_t c = 0; c < cases.size(); ++c)
            baselines.push_back(generate(single_gpu, cases[c], counts[c], 1024, 0.f, 0, {}));
        adaptive_baseline = generate(single_gpu, prompt_short, adaptive_count, 1024, 0.f, 0, {});
        model.has_draft = true;
        for (int k : {2, 3, 4, 5}) {
            single_gpu.draft_tokens = k;
            for (bool graph : {false, true}) {
                setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
                setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
                for (size_t c = 0; c < cases.size(); ++c) {
                    auto target_before = single_gpu.target_replays, draft_before = single_gpu.draft_replays;
                    auto got = generate(single_gpu, cases[c], counts[c], 1024, 0.f, 0, {}, 0, 1.f, {}, false, nullptr,
                                        nullptr, nullptr, k);
                    if (got != baselines[c])
                        throw std::runtime_error("単一スロット greedy 不一致: k=" + std::to_string(k) +
                                                 " case=" + std::to_string(c) + " graph=" + std::to_string(graph));
                    if (graph && (single_gpu.target_replays == target_before || single_gpu.draft_replays == draft_before))
                        throw std::runtime_error("単一スロット Graph が起動しませんでした: k=" + std::to_string(k));
                }
            }
            printf("k_parity_single k=%d=pass\n", k);
            fflush(stdout);
        }
        single_gpu.draft_tokens = default_draft_tokens;
        for (bool graph : {false, true}) {
            setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
            setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
            auto target_before = single_gpu.target_replays, draft_before = single_gpu.draft_replays;
            Hy4DflyStats adaptive_stats;
            auto got = generate(single_gpu, prompt_short, adaptive_count, 1024, 0.f, 0, {}, 0, 1.f, {},
                                false, nullptr, nullptr, nullptr, default_draft_tokens, true, &adaptive_stats);
            if (got != adaptive_baseline)
                throw std::runtime_error("単一スロット Adaptive K greedy 不一致: graph=" + std::to_string(graph));
            if (graph && (single_gpu.target_replays == target_before || single_gpu.draft_replays == draft_before))
                throw std::runtime_error("単一スロット Adaptive K Graph が起動しませんでした");
            printf("k_adaptive_single graph=%d rounds=%zu k_final=%d switches=%zu=pass\n",
                   graph, adaptive_stats.draft_rounds, adaptive_stats.draft_tokens, adaptive_stats.k_switches);
            fflush(stdout);
        }
        single_gpu.shutdown();
    }
    setenv("SHELF_HY4_BATCH_DFLY", "1", 1);
    Residency gpu(model, 2100, 16);
    auto status = gpu.reserve();
    if (!status.ok())
        throw std::runtime_error(status.message());
    gpu.upload();
    model.has_draft = true;
    for (int k : {2, 3, 4, 5}) {
        gpu.draft_tokens = k;
        for (bool graph : {false, true}) {
            setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
            setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
            for (int batch : {1, 2, 4, 8, 16}) {
                Hy4BatchOptions opts{1024, 0.f, 0, 0, 1.f, false, k};
                std::vector<std::vector<int>> inputs(batch, prompt_short);
                auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
                auto results = generate_batch(gpu, inputs, std::vector<int>(batch, counts[0]), opts);
                for (int i = 0; i < batch; ++i)
                    if (results[i] != baselines[0])
                        throw std::runtime_error("バッチ greedy 不一致: k=" + std::to_string(k) +
                                                 " B=" + std::to_string(batch) + " graph=" + std::to_string(graph));
                if (graph && batch == 1) {
                    std::vector<int> one_out;
                    auto sess_target_before = gpu.target_replays, sess_draft_before = gpu.draft_replays;
                    Hy4BatchSession one_session(
                        gpu, [&](int, int token) { one_out.push_back(token); }, [](int, const auto &, const char *) {}, k);
                    one_session.admit({0, prompt_short, counts[0], opts});
                    while (one_session.active() || one_session.queued())
                        one_session.step();
                    if (one_out != baselines[0])
                        throw std::runtime_error("単一セッション greedy 不一致: k=" + std::to_string(k));
                    if (gpu.target_replays == sess_target_before || gpu.draft_replays == sess_draft_before)
                        throw std::runtime_error("B=1 バッチセッション Graph が起動しませんでした: k=" + std::to_string(k));
                }
                if (graph && batch >= 2 && (gpu.target_replays == target_before || gpu.draft_replays == draft_before))
                    throw std::runtime_error("バッチ Graph が起動しませんでした: k=" + std::to_string(k));
                if (batch == 2 || batch == 4 || batch == 8 || batch == 16) {
                    std::vector<std::vector<int>> mixed_inputs;
                    std::vector<int> mixed_counts;
                    for (int i = 0; i < batch; ++i) {
                        size_t idx = (batch <= 4) ? ((i % 2) + 1) : (i % 3);
                        mixed_inputs.push_back(cases[idx]);
                        mixed_counts.push_back(counts[idx]);
                    }
                    auto mixed = generate_batch(gpu, mixed_inputs, mixed_counts, opts);
                    for (int i = 0; i < batch; ++i) {
                        size_t idx = (batch <= 4) ? ((i % 2) + 1) : (i % 3);
                        if (mixed[i] != baselines[idx])
                            throw std::runtime_error("境界混在バッチ greedy 不一致: k=" + std::to_string(k) +
                                                     " B=" + std::to_string(batch) + " graph=" + std::to_string(graph));
                    }
                }
            }
        }
        printf("k_parity k=%d single_and_batch(1,2,4,8,16)_512_2048=pass\n", k);
        fflush(stdout);
    }
    setenv("SHELF_HY4_GRAPH", "1", 1);
    setenv("SHELF_HY4_DRAFT_GRAPH", "1", 1);
    std::vector<std::vector<int>> session_out(4);
    Hy4BatchSession session(gpu, [&](int id, int token) { session_out[id].push_back(token); },
                            [](int, const auto &, const char *) {}, 2);
    for (int i = 0; i < 4; ++i)
        session.admit({i, cases[i % 3], counts[i % 3], {1024}});
    int step_idx = 0;
    while (session.active() || session.queued()) {
        session.set_draft_tokens(2 + (step_idx++ % 4));
        session.step();
    }
    for (int i = 0; i < 4; ++i)
        if (session_out[i] != baselines[i % 3])
            throw std::runtime_error("動的 K 切替 Hy4BatchSession が非投機と一致しません");
    printf("k_dynamic_session=pass\n");
    gpu.draft_tokens = default_draft_tokens;
    for (bool graph : {false, true}) {
        setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
        auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
        std::vector<std::vector<int>> adaptive_out(2);
        Hy4BatchSession adaptive_sess(
            gpu, [&](int id, int token) { adaptive_out[id].push_back(token); },
            [](int, const auto &, const char *) {}, default_draft_tokens, true);
        for (int i = 0; i < 2; ++i)
            adaptive_sess.admit({i, prompt_short, adaptive_count, {1024}});
        while (adaptive_sess.active() || adaptive_sess.queued())
            adaptive_sess.step();
        for (int i = 0; i < 2; ++i)
            if (adaptive_out[i] != adaptive_baseline)
                throw std::runtime_error("バッチ Adaptive K Hy4BatchSession が非投機と一致しません");
        if (graph && (gpu.target_replays == target_before || gpu.draft_replays == draft_before))
            throw std::runtime_error("バッチ Adaptive K Graph が起動しませんでした");
        printf("k_adaptive_batch graph=%d rounds=%zu k_final=%d switches=%zu=pass\n",
               graph, adaptive_sess.draft_rounds(), adaptive_sess.draft_tokens(), adaptive_sess.k_switches());
        fflush(stdout);
    }
    gpu.shutdown();
}

}
