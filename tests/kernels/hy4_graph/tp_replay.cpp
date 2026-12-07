#include "fixture.h"

namespace hy4_graph_test {

std::vector<Output> run_tp(Residency &gpu, bool graphs) {
    setenv("SHELF_HY4_GRAPH", graphs ? "1" : "0", 1);
    setenv("SHELF_HY4_DRAFT_GRAPH", graphs ? "1" : "0", 1);
    reset_history(gpu);
    std::vector<Output> rank0_results;
    TpTeam(gpu).run([&](int rank) {
        Target target(gpu, 0.8f, 42, 0, 1, rank, 5);
        target.history.assign(7, 120000);
        std::vector<Output> results;
        for (int keep : {0, 3, 0, 0, 4, 2, 5}) {
            if (results.size() == 2) {
                gpu.all_barrier->arrive_and_wait();
                if (rank == 0)
                    reset_history(gpu);
                gpu.all_barrier->arrive_and_wait();
                target.history.assign(2044, 120000);
            }
            int start = target.history.size();
            std::vector<int> ids = keep ? std::vector<int>{802, 15063, 2576, 12286, 859, 444} : std::vector<int>{start};
            Output out;
            out.ids = target.forward(ids, keep != 0);
            if (rank == 0) {
                out.state.resize(ids.size() * 3072);
                target.op.copy(out.state.data(), target.state.p, out.state.size() * 2, hipMemcpyDeviceToHost);
                if (keep) {
                    out.target_probs.resize(6 * 120832);
                    target.op.copy(out.target_probs.data(), target.target_probs, out.target_probs.size() * 4,
                                   hipMemcpyDeviceToHost);
                }
            }
            if (keep)
                target.accept(keep, 6);
            out.draft = target.propose(500 + start);
            if (rank == 0) {
                out.draft_probs.resize(5 * 120832);
                target.op.copy(out.draft_probs.data(), target.draft_probs, out.draft_probs.size() * 4,
                               hipMemcpyDeviceToHost);
                results.push_back(std::move(out));
            } else {
                results.emplace_back();
            }
        }
        if (rank == 0)
            rank0_results = std::move(results);
    });
    return rank0_results;
}

void check_tp_capture_failure(Residency &gpu) {
    const auto before_target = gpu.target_replays, before_draft = gpu.draft_replays;
    std::vector<int> expected_ids, expected_draft;
    for (bool inject : {false, true}) {
        setenv("SHELF_HY4_GRAPH", inject ? "1" : "0", 1);
        setenv("SHELF_HY4_DRAFT_GRAPH", inject ? "1" : "0", 1);
        reset_history(gpu);
        std::vector<int> rank0_ids, rank0_draft;
        TpTeam(gpu).run([&](int rank) {
            Target target(gpu, 0.f, 177, 0, 1.f, rank, 5);
            target.history.assign(2047, 120000);
            if (rank == 0)
                remaining_instantiations = inject ? 3 : 0;
            gpu.all_barrier->arrive_and_wait();
            auto ids = target.forward({850, 401, 82, 44, 276, 903}, true);
            target.accept(3, 6);
            gpu.all_barrier->arrive_and_wait();
            if (rank == 0)
                remaining_instantiations = inject ? 1 : 0;
            gpu.all_barrier->arrive_and_wait();
            auto draft = target.propose(ids[2]);
            if (rank == 0) {
                rank0_ids = std::move(ids);
                rank0_draft = std::move(draft);
            }
        });
        if (!inject) {
            expected_ids = rank0_ids;
            expected_draft = rank0_draft;
        } else if (rank0_ids != expected_ids || rank0_draft != expected_draft || !gpu.target_capture_failed ||
                   !gpu.draft_capture_failed || gpu.target_replays != before_target || gpu.draft_replays != before_draft)
            throw std::runtime_error("TP capture 失敗後の eager 実行が基準と一致しません");
    }
}

void check_tp_replay(Residency &gpu) {
    const auto before_target = gpu.target_replays, before_draft = gpu.draft_replays;
    auto eager = run_tp(gpu, false);
    auto graph = run_tp(gpu, true);
    for (size_t i = 0; i < eager.size(); ++i) {
        if (eager[i].ids != graph[i].ids || eager[i].state != graph[i].state ||
            !same_bits(eager[i].target_probs, graph[i].target_probs))
            throw std::runtime_error("TP Target eager/graph が一致しません (step=" + std::to_string(i) + ")");
        if (eager[i].draft != graph[i].draft)
            throw std::runtime_error("TP DFly2 の候補 ID が一致しません (step=" + std::to_string(i) + ")");
        if (!same_bits(eager[i].draft_probs, graph[i].draft_probs)) {
            const auto &p = eager[i].draft_probs;
            auto diff = std::mismatch(p.begin(), p.end(), graph[i].draft_probs.begin(),
                                      [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); });
            throw std::runtime_error("TP DFly2 の確率が一致しません (step=" + std::to_string(i) +
                                     ", index=" + std::to_string(diff.first - p.begin()) + ")");
        }
    }
    if (gpu.target_replays - before_target != 7 || gpu.draft_replays - before_draft != 7)
        throw std::runtime_error("TP Graph の replay 回数が不正です");
    check_tp_capture_failure(gpu);
    printf("ep=%d tp=%d graph_parity=pass target=7/7 draft=7/7 capture_fallback=pass\n", gpu.ep_size, gpu.tp_size);
}

std::vector<float> tp_prefill_logits(Residency &gpu, const std::vector<int> &prompt, int chunk, int *head_arg) {
    std::vector<float> logits(120832);
    int argmax_id = -1;
    TpTeam(gpu).run([&](int rank) {
        Target target(gpu, 0.f, 0, 0, 1.f, rank);
        for (size_t i = 0; i < prompt.size(); i += chunk) {
            size_t end = std::min(i + chunk, prompt.size());
            target.forward({prompt.begin() + i, prompt.begin() + end}, false, end == prompt.size());
        }
        auto mark = target.op.arena.cursor;
        int *arg_dev = static_cast<int *>(target.op.arena.next(sizeof(int)));
        target.head_argmax(target.state.row(0), arg_dev);
        if (rank == 0)
            target.op.copy(&argmax_id, arg_dev, sizeof(int), hipMemcpyDeviceToHost);
        target.op.arena.cursor = mark;
        auto device = target.head_logits(target.state.row(0));
        if (rank == 0)
            target.op.copy(logits.data(), device, logits.size() * sizeof(float), hipMemcpyDeviceToHost);
    });
    if (head_arg)
        *head_arg = argmax_id;
    if (argmax_id != int(std::max_element(logits.begin(), logits.end()) - logits.begin()))
        throw std::runtime_error("TP head_argmax が head_logits の argmax と一致しません");
    return logits;
}

double logits_l2(const std::vector<float> &a, const std::vector<float> &b, double *rel) {
    double sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        sq += d * d;
        ref_sq += double(b[i]) * double(b[i]);
    }
    double l2 = std::sqrt(sq);
    if (rel)
        *rel = ref_sq > 0.0 ? l2 / std::sqrt(ref_sq) : 0.0;
    return l2;
}

int argmax_of(const std::vector<float> &logits) {
    return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void check_prefill_workspace(Checkpoint &model) {
    setenv("SHELF_HY4_EP_TRANSPORT", "push", 1);
    setenv("SHELF_HY4_GRAPH", "1", 1);
    model.has_draft = true;
    Residency gpu(model, max_prefill_chunk + 1);
    reserve_logical(gpu);
    if (gpu.prefill_rows() != max_prefill_chunk)
        throw std::runtime_error("最大チャンク用の領域が予約されていません");
    if (gpu.tp_size > 1) {
        auto &arena = gpu.workspace[1];
        const size_t size = arena.size;
        arena.size = 0;
        for (bool batch : {false, true}) {
            bool caught = false;
            try {
                if (batch)
                    generate_batch(gpu, {{802}}, {1}, {});
                else
                    generate(gpu, {802}, 1, 1, 0, 0, {});
            } catch (const std::runtime_error &e) {
                caught = std::string_view(e.what()).find("rank 1: 作業域の容量が不足しています") != std::string_view::npos;
                if (!caught) throw;
            }
            if (!caught)
                throw std::runtime_error("rank 1 の作業域エラーを呼び出し元で捕捉できません");
        }
        arena.size = size;
        printf("ep=%d tp=%d worker_exception=pass\n", gpu.ep_size, gpu.tp_size);
    }
    std::vector<int> prompt(max_prefill_chunk);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = 100 + int((i * 37) % 1024);
    int split = gpu.tp_size == 4 ? 2752 : (gpu.tp_size == 2 ? 3328 : 1024);
    auto expected = generate(gpu, prompt, 1, split, 0, 0, {});
    auto actual = generate(gpu, prompt, 1, max_prefill_chunk, 0, 0, {});
    if (actual.size() != 1 || actual != expected)
        throw std::runtime_error("最大チャンクの生成 ID が分割時と一致しません");
    printf("ep=%d tp=%d chunk=%d/%d argmax=%d workspace_peak=%zu workspace_limit=%zu\n",
           gpu.ep_size, gpu.tp_size, split, max_prefill_chunk, actual.front(),
           gpu.workspace[0].peak, gpu.workspace[0].size);
    fflush(stdout);
    gpu.shutdown();
}

}
