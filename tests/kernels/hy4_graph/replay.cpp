#include "fixture.h"

namespace hy4_graph_test {

void check_sliding_chunks(Residency &gpu) {
    Ops op(gpu);
    std::vector<int> ids(20);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<uint16_t> reference;
    for (int chunk : {1, 8, 15, 20}) {
        reset_history(gpu);
        checked(hipMemsetAsync(op.arena.base, 0xff, op.arena.size, op.stream));
        std::vector<uint16_t> output(ids.size() * 3072);
        for (int i = 0; i < int(ids.size()); i += chunk) {
            int rows = std::min(chunk, int(ids.size()) - i);
            op.arena.cursor = 0;
            Mat x = op.embed({ids.begin() + i, ids.begin() + i + rows}, false);
            Selection selection;
            Mat result = attention(op, "model.layers.2.", 2, 511 + i, x, selection, false);
            op.copy(output.data() + size_t(i) * 3072, result.p, result.bytes(), hipMemcpyDeviceToHost);
        }
        if (reference.empty())
            reference = output;
        if (output != reference)
            throw std::runtime_error("sliding window の境界でチャンク間の出力が異なります");
    }
}

std::vector<Output> run(Residency &gpu, bool graphs) {
    setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
    setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
    reset_history(gpu);
    Target target(gpu, 0.8f, 42, 0, 1);
    target.history.assign(7, 120000);
    const int drafts = gpu.draft_tokens;
    const int block_rows = drafts + 1;
    const std::vector<int> full_verify{802, 15063, 2576, 12286, 859, 444};
    std::vector<Output> results;
    for (int raw_keep : {0, 3, 0, 0, 4, 2, 5}) {
        int keep = raw_keep ? std::min(raw_keep, block_rows) : 0;
        if (results.size() == 2) {
            reset_history(gpu);
            target.history.assign(2044, 120000);
        }
        int start = target.history.size();
        std::vector<int> ids = keep ? std::vector<int>(full_verify.begin(), full_verify.begin() + block_rows)
                                    : std::vector<int>{start};
        Output out;
        out.ids = target.forward(ids, keep != 0);
        out.state.resize(ids.size() * 3072);
        target.op.copy(out.state.data(), target.state.p, out.state.size() * 2, hipMemcpyDeviceToHost);
        if (keep) {
            out.target_probs.resize(block_rows * 120832);
            target.op.copy(out.target_probs.data(), target.target_probs, out.target_probs.size() * 4, hipMemcpyDeviceToHost);
            target.accept(keep, block_rows);
        }
        out.draft = target.propose(500 + start);
        if (int(out.draft.size()) != drafts)
            throw std::runtime_error("DFly2 の候補数が設定と一致しません");
        out.draft_probs.resize(drafts * 120832);
        target.op.copy(out.draft_probs.data(), target.draft_probs, out.draft_probs.size() * 4, hipMemcpyDeviceToHost);
        results.push_back(std::move(out));
    }
    return results;
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void check_capture_failure(Residency &gpu) {
    const auto before_target = gpu.target_replays, before_draft = gpu.draft_replays;
    const int block_rows = gpu.draft_tokens + 1;
    const std::vector<int> full_verify{850, 401, 82, 44, 276, 903};
    const std::vector<int> verify_ids(full_verify.begin(), full_verify.begin() + block_rows);
    const int keep = std::min(3, block_rows);
    std::vector<int> expected_ids, expected_draft;
    for (bool inject : {false, true}) {
        setenv("SHELF_HY4_GRAPH", inject ? "1" : "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", inject ? "1" : "0", 1);
        reset_history(gpu);
        Target target(gpu, 0.f, 177, 0, 1.f);
        target.history.assign(2047, 120000);
        remaining_instantiations = inject ? 3 : 0;
        auto ids = target.forward(verify_ids, true);
        target.accept(keep, block_rows);
        remaining_instantiations = inject ? 1 : 0;
        auto draft = target.propose(ids[keep - 1]);
        if (!inject) {
            expected_ids = ids;
            expected_draft = draft;
        } else if (ids != expected_ids || draft != expected_draft || !gpu.target_capture_failed ||
                   !gpu.draft_capture_failed || gpu.target_replays != before_target || gpu.draft_replays != before_draft)
            throw std::runtime_error("capture 失敗後の eager 実行が基準と一致しません");
    }
}

void compare(const Path &body, const Path &draft, int ranks) {
    Checkpoint model(body, resolve_engram(body), draft, Owners{}, 1, 1);
    share_expert_weights(model);
    Residency gpu(model, 2080);
    auto status = gpu.reserve();
    if (!status.ok())
        throw std::runtime_error(status.message());
    gpu.upload();
    logical_ranks(gpu, ranks);
    if (ranks == 1)
        check_sliding_chunks(gpu);
    auto verify_run = [&](int k) {
        gpu.draft_tokens = k;
        auto target_before = gpu.target_replays, draft_before = gpu.draft_replays;
        auto eager = run(gpu, false);
        if (gpu.target_replays != target_before || gpu.draft_replays != draft_before)
            throw std::runtime_error("無効化した Graph が起動しました");
        auto graph = run(gpu, true);
        for (size_t i = 0; i < eager.size(); ++i) {
            if (eager[i].ids != graph[i].ids || eager[i].state != graph[i].state || !same_bits(eager[i].target_probs, graph[i].target_probs))
                throw std::runtime_error("Target の照合失敗: k=" + std::to_string(k) + " step=" + std::to_string(i));
            if (eager[i].draft != graph[i].draft || !same_bits(eager[i].draft_probs, graph[i].draft_probs))
                throw std::runtime_error("DFly2 の照合失敗: k=" + std::to_string(k) + " step=" + std::to_string(i));
        }
        if (gpu.target_replays - target_before != 7 || gpu.draft_replays - draft_before != 7)
            throw std::runtime_error("Graph の replay 回数が異なります");
    };
    verify_run(gpu.draft_tokens);
    if (gpu.target_victim != 4 || gpu.draft_victim != 2)
        throw std::runtime_error("Graph の capture 回数が異なります");
    if (ranks == 1) {
        for (int k : {2, 3, 5})
            verify_run(k);
        gpu.draft_tokens = default_draft_tokens;
    }
    check_capture_failure(gpu);
    printf("ep=%d k=%d target=7/7 draft=7/7 target_captures=4 draft_captures=2 capture_fallback=pass\n", ranks, gpu.draft_tokens);
    gpu.shutdown();
}

}
