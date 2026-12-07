#include "fixture.h"

namespace hy4_graph_test {

void compare_transports(const Path &body, const Path &draft, int ranks, const Owners *placement) {
    Checkpoint model(body, resolve_engram(body), draft, placement ? *placement : Owners{}, placement ? ranks : 1, 1);
    if (!placement)
        share_expert_weights(model);
    const std::vector<int> prompt32{802, 8778, 299, 9480, 341, 39144, 13, 360, 46544, 52315, 533,
                                    10044, 565, 1823, 269, 7370, 587, 269, 10575, 2417, 18221, 302,
                                    269, 18212, 13, 44635, 269, 1419, 4782, 269, 46544, 2929};
    const std::vector<int> prompt(prompt32.begin(), prompt32.begin() + 20);
    std::vector<int> reference;
    std::vector<float> reference_logits;
    for (bool speculate : {false, true}) {
        model.has_draft = speculate;
        for (const char *transport : {"push", "peer", "host"}) {
            setenv("SHELF_HY4_EP_TRANSPORT", transport, 1);
            setenv("SHELF_HY4_BATCH_DFLY", speculate ? "1" : "0", 1);
            for (int slots : {1, 16}) {
                if (!placement)
                    for (auto &owners : model.owners)
                        owners.fill(0);
                Residency gpu(model, 64, slots);
                auto status = gpu.reserve();
                if (!status.ok())
                    throw std::runtime_error(status.message());
                gpu.upload();
                if (!placement)
                    logical_ranks(gpu, ranks);
                if (slots == 16 && !speculate && std::string_view(transport) == "host")
                    check_prefill(gpu, prompt32);
                if (slots == 1) {
                    auto logits = prefill_logits(gpu, prompt, 20);
                    if (reference_logits.empty())
                        reference_logits = logits;
                    if (!same_bits(logits, reference_logits))
                        throw std::runtime_error("転送方式によって prefill logits が変化しました");
                    for (bool graphs : {false, true}) {
                        setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
                        setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
                        auto ids = generate(gpu, prompt, 4, 20, 0, 0, {});
                        if (reference.empty())
                            reference = ids;
                        if (ids != reference)
                            throw std::runtime_error("転送方式、投機または Graph 設定によって生成 ID が変化しました");
                    }
                } else {
                    for (int batch : {1, 2, 4, 8, 16}) {
                        auto ids = generate_batch(gpu, std::vector<std::vector<int>>(batch, prompt),
                                                  std::vector<int>(batch, 4), {});
                        for (const auto &lane : ids)
                            if (lane != reference)
                                throw std::runtime_error("転送方式またはバッチ件数によって生成 ID が変化しました");
                        printf("ep=%d transport=%s draft=%d batch=%d greedy=%d/%d\n",
                               ranks, transport, speculate, batch, batch, batch);
                        fflush(stdout);
                    }
                }
                gpu.shutdown();
            }
        }
    }
}

void compare_lm_head_tp(const Path &body, const Path &draft) {
    const Path engram = resolve_engram(body);
    setenv("SHELF_HY4_LM_HEAD_TP", "0", 1);
    Checkpoint model_off(body, engram, draft, Owners{}, 4, 1);
    if (model_off.split_lm_head)
        throw std::runtime_error("SHELF_HY4_LM_HEAD_TP=0 でも split_lm_head が有効になりました");
    setenv("SHELF_HY4_LM_HEAD_TP", "1", 1);
    Checkpoint model_on(body, engram, draft, Owners{}, 4, 1);
    if (!model_on.split_lm_head)
        throw std::runtime_error("4 rank 時に split_lm_head が有効になりませんでした");
    Checkpoint model_ep3(body, engram, draft, Owners{}, 3, 1);
    if (model_ep3.split_lm_head)
        throw std::runtime_error("割り切れない 3 rank で split_lm_head が有効になりました");
    const size_t saved = model_off.bytes[0] - model_on.bytes[0];
    if (saved < 200000000)
        throw std::runtime_error("rank 0 の lm_head 削減量が期待未満です: " + std::to_string(saved));
    printf("lm_head_tp_rank0_saved_bytes=%zu lm_head_rank0_bytes=%zu\n",
           saved, model_on.at("lm_head.trellis", 0).bytes + model_on.at("lm_head.suh", 0).bytes +
                      model_on.at("lm_head.svh", 0).bytes);
    fflush(stdout);

    const std::vector<int> prompt{802, 8778, 299, 9480, 341, 39144, 13, 360, 46544, 52315, 533,
                                  10044, 565, 1823, 269, 7370, 587, 269, 10575, 2417};
    std::vector<float> ref_logits;
    std::vector<int> ref_greedy, ref_sample;
    std::vector<std::vector<int>> ref_batch;
    {
        Checkpoint base_model(body, engram, draft, Owners{}, 1, 1);
        share_expert_weights(base_model);
        Residency gpu(base_model, 64, 1);
        auto st = gpu.reserve();
        if (!st.ok())
            throw std::runtime_error(st.message());
        gpu.upload();
        logical_ranks(gpu, 4);
        setenv("SHELF_HY4_GRAPH", "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", "0", 1);
        ref_logits = prefill_logits(gpu, prompt, 20);
        ref_greedy = generate(gpu, prompt, 8, 20, 0.f, 0, {}, 0, 1.f, {}, true, nullptr, nullptr, nullptr, 4);
        ref_sample = generate(gpu, prompt, 6, 20, 0.8f, 42, {}, 0, 1.f, {}, true, nullptr, nullptr, nullptr, 4);
        gpu.shutdown();
    }
    {
        Checkpoint base_model(body, engram, draft, Owners{}, 1, 1);
        share_expert_weights(base_model);
        Residency gpu(base_model, 64, 4);
        auto st = gpu.reserve();
        if (!st.ok())
            throw std::runtime_error(st.message());
        gpu.upload();
        logical_ranks(gpu, 4);
        setenv("SHELF_HY4_GRAPH", "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", "0", 1);
        ref_batch = generate_batch(gpu, std::vector<std::vector<int>>(4, prompt), std::vector<int>(4, 6),
                                   {1024, 0.f, 0, 0, 1.f, true, 4});
        gpu.shutdown();
    }
    for (const char *transport : {"push", "peer", "host"}) {
        setenv("SHELF_HY4_EP_TRANSPORT", transport, 1);
        for (int slots : {1, 4}) {
            Checkpoint base_model(body, engram, draft, Owners{}, 1, 1);
            share_expert_weights(base_model);
            Residency gpu(base_model, 64, slots);
            auto st = gpu.reserve();
            if (!st.ok())
                throw std::runtime_error(st.message());
            gpu.upload();
            logical_ranks(gpu, 4);
            logical_lm_head_tp(gpu, model_on);
            if (slots == 1) {
                auto got_logits = prefill_logits(gpu, prompt, 20);
                for (size_t i = 0; i < ref_logits.size(); ++i)
                    if (std::fabs(got_logits[i] - ref_logits[i]) > 1e-4f)
                        throw std::runtime_error("lm_head TP prefill logits が基準と一致しません");
                for (bool graphs : {false, true}) {
                    if (graphs && std::string_view(transport) != "push")
                        continue;
                    setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
                    setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
                    for (int k : {2, 4, 5}) {
                        auto got_g =
                            generate(gpu, prompt, 8, 20, 0.f, 0, {}, 0, 1.f, {}, true, nullptr, nullptr, nullptr, k);
                        if (got_g != ref_greedy)
                            throw std::runtime_error("lm_head TP greedy 生成が基準と一致しません: k=" +
                                                     std::to_string(k) + " graph=" + std::to_string(graphs));
                    }
                    auto got_s =
                        generate(gpu, prompt, 6, 20, 0.8f, 42, {}, 0, 1.f, {}, true, nullptr, nullptr, nullptr, 4);
                    if (got_s != ref_sample)
                        throw std::runtime_error("lm_head TP sample 生成が基準と一致しません");
                }
            } else {
                for (bool graphs : {false, true}) {
                    if (graphs && std::string_view(transport) != "push")
                        continue;
                    setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
                    setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
                    auto got_b = generate_batch(gpu, std::vector<std::vector<int>>(4, prompt), std::vector<int>(4, 6),
                                                {1024, 0.f, 0, 0, 1.f, true, 4});
                    if (got_b != ref_batch)
                        throw std::runtime_error("lm_head TP バッチ生成が基準と一致しません");
                }
            }
            printf("lm_head_tp ep=4 transport=%s slots=%d pass\n", transport, slots);
            fflush(stdout);
            gpu.shutdown();
        }
    }
    unsetenv("SHELF_HY4_EP_TRANSPORT");
    setenv("SHELF_HY4_GRAPH", "1", 1);
    setenv("SHELF_HY4_DRAFT_GRAPH", "1", 1);
}

}
