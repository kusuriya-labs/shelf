#include "fixture.h"

namespace hy4_graph_test {

void compare_tp(const Path &body, const Path &engram, const Path &draft) {
    const std::vector<int> prompt20{802, 8778, 299, 9480, 341, 39144, 13, 360, 46544, 52315,
                                    533, 10044, 565, 1823, 269, 7370, 587, 269, 10575, 2417};
    const std::vector<std::vector<int>> batch_prompts{{802, 15063}, {12286, 859, 444}, {401, 82, 44, 276}, {120000}};
    std::vector<float> ref_logits20;
    std::vector<int> ref_gen_nodraft, ref_gen_draft;
    std::vector<std::vector<int>> ref_batch_nodraft, ref_batch_draft;
    {
        Checkpoint ref_model(body, engram, draft, Owners{}, 1, 1);
        share_tp_weights(ref_model);
        Residency ref_gpu(ref_model, 2080);
        auto st = ref_gpu.reserve();
        if (!st.ok())
            throw std::runtime_error(st.message());
        ref_gpu.upload();
        ref_logits20 = prefill_logits(ref_gpu, prompt20, 20);
        ref_model.has_draft = false;
        ref_gen_nodraft = generate(ref_gpu, prompt20, 4, 20, 0.f, 0, {});
        for (const auto &bp : batch_prompts)
            ref_batch_nodraft.push_back(generate(ref_gpu, bp, 4, 20, 0.f, 0, {}));
        ref_model.has_draft = true;
        ref_gen_draft = generate(ref_gpu, prompt20, 4, 20, 0.f, 0, {});
        for (const auto &bp : batch_prompts)
            ref_batch_draft.push_back(generate(ref_gpu, bp, 4, 20, 0.f, 0, {}));
        ref_gpu.shutdown();
    }
    const char *filter = std::getenv("SHELF_HY4_TP_FILTER");
    for (auto [ep, tp] : {std::pair{4, 1}, std::pair{2, 2}, std::pair{1, 4}}) {
        if (filter && std::string_view(filter) != (std::to_string(ep) + "," + std::to_string(tp)))
            continue;
        Owners owners = make_tp_owners(tp == 4 ? 4 : ep);
        Checkpoint model(body, engram, draft, owners, ep, tp);
        share_tp_weights(model);
        check_prefill_workspace(model);
        if (tp == 1) {
            setenv("SHELF_HY4_EP_TRANSPORT", "push", 1);
            model.has_draft = true;
            Residency gpu(model, 2080);
            reserve_logical(gpu);
            auto logits = prefill_logits(gpu, prompt20, 20);
            double rel = 0.0;
            double l2 = logits_l2(logits, ref_logits20, &rel);
            int r_arg = argmax_of(ref_logits20), t_arg = argmax_of(logits);
            printf("ep=%d tp=%d transport=push prefill20_l2=%.6f rel=%.6e ref_arg=%d(%.4f) tp_arg=%d(%.4f)\n",
                   ep, tp, l2, rel, r_arg, ref_logits20[r_arg], t_arg, logits[t_arg]);
            fflush(stdout);
            gpu.shutdown();
        }
        if (tp > 1) {
            std::vector<float> push_logits;
            std::vector<int> tp_gen_nodraft, tp_gen_draft;
            for (const char *transport : {"push", "peer", "host"}) {
                setenv("SHELF_HY4_EP_TRANSPORT", transport, 1);
                model.has_draft = true;
                Residency gpu(model, 2080);
                reserve_logical(gpu);
                auto logits = tp_prefill_logits(gpu, prompt20, 20);
                double rel = 0.0;
                double l2 = logits_l2(logits, ref_logits20, &rel);
                int r_arg = argmax_of(ref_logits20), t_arg = argmax_of(logits);
                printf("ep=%d tp=%d transport=%s prefill20_l2=%.6f rel=%.6e ref_arg=%d(%.4f) tp_arg=%d(%.4f) s0=%.3f/%.3f\n",
                       ep, tp, transport, l2, rel, r_arg, ref_logits20[r_arg], t_arg, logits[t_arg],
                       ref_logits20[0], logits[0]);
                fflush(stdout);
                if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }) || rel > 0.35)
                    throw std::runtime_error("TP prefill logits が許容誤差を超えました");
                if (push_logits.empty())
                    push_logits = logits;
                else if (logits_l2(logits, push_logits) > 1e-4)
                    throw std::runtime_error("TP transport 間で logits が異なります");
                for (bool speculate : {false, true}) {
                    model.has_draft = speculate;
                    for (bool graphs : {false, true}) {
                        setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
                        setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
                        auto &expected = speculate ? tp_gen_draft : tp_gen_nodraft;
                        const bool repeat = !graphs && (std::string_view(transport) == "push" ||
                                                       (tp == 4 && std::string_view(transport) == "peer"));
                        const int runs = repeat ? 5 : 1;
                        for (int i = 0; i < runs; ++i) {
                            auto ids = generate(gpu, prompt20, 4, 20, 0.f, 0, {});
                            if (ids.empty())
                                throw std::runtime_error("TP generate の出力が空です");
                            if (expected.empty())
                                expected = ids;
                            else if (ids != expected)
                                throw std::runtime_error("TP generate の生成 ID が一致しません");
                        }
                        if (repeat) {
                            printf("ep=%d tp=%d transport=%s draft=%d deterministic=%d/%d ids=",
                                   ep, tp, transport, speculate, runs, runs);
                            for (size_t i = 0; i < expected.size(); ++i)
                                printf("%s%d", i ? "," : "", expected[i]);
                            printf("\n");
                        }
                        if (!graphs && std::string_view(transport) == "push") {
                            const auto &ref_bp = speculate ? ref_batch_draft : ref_batch_nodraft;
                            int bp_matches = 0;
                            for (size_t bi = 0; bi < batch_prompts.size(); ++bi) {
                                auto bids = generate(gpu, batch_prompts[bi], 4, 20, 0.f, 0, {});
                                if (bids == ref_bp[bi])
                                    ++bp_matches;
                            }
                            printf("ep=%d tp=%d draft=%d short_prompt_ref_match=%d/%zu\n", ep, tp, speculate, bp_matches,
                                   batch_prompts.size());
                            fflush(stdout);
                        }
                    }
                }
                if (std::string_view(transport) == "push") {
                    model.has_draft = true;
                    check_tp_replay(gpu);
                }
                gpu.shutdown();
            }
            if (tp == 4) {
                setenv("SHELF_HY4_EP_TRANSPORT", "push", 1);
                model.has_draft = true;
                Residency gpu(model, 2080);
                reserve_logical(gpu);
                std::vector<int> prompt1536(1536);
                for (size_t i = 0; i < prompt1536.size(); ++i)
                    prompt1536[i] = 100 + int((i * 37) % 1024);
                auto l_big = tp_prefill_logits(gpu, prompt1536, 1536);
                auto l_chunk = tp_prefill_logits(gpu, prompt1536, 512);
                if (!std::all_of(l_big.begin(), l_big.end(), [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("TP=4 1536 token prefill に非有限値があります");
                double rel = 0.0;
                double l2 = logits_l2(l_big, l_chunk, &rel);
                if (argmax_of(l_big) != argmax_of(l_chunk))
                    throw std::runtime_error("TP=4 1536 token prefill の argmax が分割時と一致しません");
                printf("ep=%d tp=%d chunk1536_vs_512_l2=%.6f rel=%.6e argmax=match\n", ep, tp, l2, rel);
                gpu.shutdown();
            }
        }
        for (auto [speculate, slots] : {std::pair{false, 16}, std::pair{true, 16}, std::pair{true, 4}}) {
            setenv("SHELF_HY4_EP_TRANSPORT", "push", 1);
            setenv("SHELF_HY4_BATCH_DFLY", speculate ? "1" : "0", 1);
            model.has_draft = true;
            Residency gpu(model, 64, slots);
            reserve_logical(gpu);
            std::vector<std::vector<int>> baseline;
            model.has_draft = speculate;
            for (const auto &prompt : batch_prompts)
                baseline.push_back(generate_batch(gpu, {prompt}, {4}, {}).front());
            model.has_draft = true;
            for (int batch : {2, 4, 8, 16}) {
                if (slots < batch)
                    continue;
                std::vector<std::vector<int>> inputs;
                for (int i = 0; i < batch; ++i)
                    inputs.push_back(batch_prompts[i % batch_prompts.size()]);
                for (bool graph : {false, true}) {
                    setenv("SHELF_HY4_GRAPH", graph ? "1" : "0", 1);
                    setenv("SHELF_HY4_DRAFT_GRAPH", graph ? "1" : "0", 1);
                    auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
                    auto results = generate_batch(gpu, inputs, std::vector<int>(batch, 4), {});
                    for (int i = 0; i < batch; ++i)
                        if (results.at(i) != baseline[i % batch_prompts.size()])
                            throw std::runtime_error("TP バッチ生成が単独実行と異なります");
                    bool active = graph && graph_topology(ep, tp, gpu.push, gpu.graph_room, gpu.peer);
                    if ((gpu.target_replays > target_before) != active ||
                        (gpu.draft_replays > draft_before) != (active && speculate))
                        throw std::runtime_error("TP バッチ Graph の起動条件が異なります");
                    printf("ep=%d tp=%d draft=%d graph=%d batch=%d greedy=%d/%d\n", ep, tp, speculate, graph, batch,
                           batch, batch);
                    fflush(stdout);
                }
            }
            if (slots == 4 && tp > 1) {
                std::vector<int> near_end(61, 802);
                auto tail = generate_batch(gpu, {near_end}, {3}, {}).front();
                std::array<std::vector<int>, 7> streamed;
                std::array<std::string, 7> reason;
                std::vector<int> started;
                Hy4BatchSession session(gpu, [&](int id, int token) {
                    if (streamed[id].empty())
                        started.push_back(id);
                    streamed[id].push_back(token);
                }, [&](int id, const std::vector<int> &ids, const char *finish) {
                    if (ids != streamed[id])
                        throw std::runtime_error("TP セッション配信 ID と終了通知が異なります");
                    reason[id] = finish;
                });
                for (int id = 0; id < 6; ++id)
                    session.admit({id, id == 5 ? near_end : batch_prompts[id % 4], id == 5 ? 3 : 4, {}});
                session.admit({6, batch_prompts[2], 4, {}});
                session.cancel(6);
                for (int i = 0; i < 5; ++i)
                    session.step();
                session.cancel(1);
                for (int i = 0; session.active() || session.queued(); ++i) {
                    if (i > 64)
                        throw std::runtime_error("TP セッションが完了しません");
                    session.step();
                }
                if (started != std::vector<int>{0, 1, 2, 3, 4, 5} || !session.draft_rounds() ||
                    reason[1] != "cancelled" || reason[6] != "cancelled" || streamed[5] != tail)
                    throw std::runtime_error("TP セッションの FIFO/キャンセル検証に失敗しました");
                for (int id : {0, 2, 3, 4})
                    if (streamed[id] != baseline[id % 4])
                        throw std::runtime_error("TP スロット再利用後の生成 ID が異なります");
                printf("ep=%d tp=%d session=pass draft_rounds=%zu\n", ep, tp, session.draft_rounds());
            }
            gpu.shutdown();
        }
        if (tp > 1) {
            setenv("SHELF_HY4_BATCH_DFLY", "1", 1);
            model.has_draft = true;
            Residency gpu(model, 2070, 2);
            reserve_logical(gpu);
            Hy4BatchOptions options{128};
            std::vector<std::vector<int>> inputs{std::vector<int>(2047), std::vector<int>(2053)};
            for (auto &input : inputs)
                for (size_t i = 0; i < input.size(); ++i)
                    input[i] = 100 + int(i % 7);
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
                for (int i = 0; i < 2; ++i) {
                    options.draft_tokens = graph ? default_draft_tokens : (i == 0 ? 2 : 5);
                    session.admit({i, inputs[i], 6, options});
                }
                session.set_prefill_decode_interval(0);
                while (session.active() || session.queued())
                    session.step();
                if (generated != expected) {
                    for (size_t i = 0; i < 2; ++i) {
                        fprintf(stderr, "graph=%d slot=%zu expected:", int(graph), i);
                        for (int id : expected[i]) fprintf(stderr, " %d", id);
                        fprintf(stderr, "\ngraph=%d slot=%zu generated:", int(graph), i);
                        for (int id : generated[i]) fprintf(stderr, " %d", id);
                        fprintf(stderr, "\n");
                    }
                    throw std::runtime_error("TP 位置 2047・2053 混在時の生成 ID が異なります");
                }
                if (graph && (gpu.target_replays == target_before || gpu.draft_replays == draft_before))
                    throw std::runtime_error("TP 疎な attention でバッチ Graph が起動しませんでした");
            }
            auto free_pages = gpu.kv_free_pages;
            std::sort(free_pages.begin(), free_pages.end());
            if (free_pages.size() != gpu.kv_pages_total)
                throw std::runtime_error("TP セッションの終了後に未解放の KV ページがあります");
            for (size_t i = 0; i < free_pages.size(); ++i)
                if (free_pages[i] != int32_t(i) || gpu.kv_page_refs[i] != 0)
                    throw std::runtime_error("TP セッションの終了後に KV ページの所有状態が一致しません");
            gpu.shutdown();
            printf("ep=%d tp=%d sparse_2047_2053=pass ids0=", ep, tp);
            for (size_t i = 0; i < expected[0].size(); ++i)
                printf("%s%d", i ? "," : "", expected[0][i]);
            printf(" ids1=");
            for (size_t i = 0; i < expected[1].size(); ++i)
                printf("%s%d", i ? "," : "", expected[1][i]);
            printf("\n");
        }
        fflush(stdout);
    }
}

}
