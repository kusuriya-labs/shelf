#pragma once

#include "../../support/hy4_logical_ranks.h"
#include <shelf/models/hy4_flash/exec/target.h>
#include <shelf/models/hy4_flash/generate.h>
#include <shelf/models/hy4_flash/kernels/attention.h>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <shelf/models/hy4_flash/exec/tp_team.h>

namespace shelf::hy4 {
void benchmark_hy4_decode(Residency &gpu);
void benchmark_hy4_index(Residency &gpu);
void check_hy4_prefill_capacity(Residency &gpu, int rows);
void benchmark_hy4_prefill(Residency &gpu, int rows);
void benchmark_hy4_moe(Residency &gpu);
void check_hy4_persistent(Checkpoint &model);
void benchmark_hy4_router(Residency &gpu);
void benchmark_hy4_steps(Residency &gpu);
void benchmark_hy4_ctx(Residency &gpu, int ctx);
void benchmark_hy4_bits3(Residency &gpu);
}

namespace hy4_graph_test {
inline std::atomic<int> remaining_instantiations{0};
using namespace shelf;
using namespace shelf::hy4;

struct Output {
    std::vector<int> ids, draft;
    std::vector<uint16_t> state;
    std::vector<float> target_probs, draft_probs;
};

void share_expert_weights(Checkpoint &model, bool allow_mixed = false);
void logical_lm_head_tp(Residency &gpu, Checkpoint &sharded);
void share_tp_weights(Checkpoint &model);
Owners make_tp_owners(int mg);
Path resolve_engram(const Path &body);
void reserve_logical(Residency &gpu);
void reset_history(Residency &gpu);
std::vector<Output> run(Residency &gpu, bool graphs);
bool same_bits(const std::vector<float> &a, const std::vector<float> &b);
void compare(const Path &body, const Path &draft, int ranks);
void compare_ragged(const Path &body, const Path &draft);
void compare_draft_counts(const Path &body, const Path &draft);
void compare_batches(const Path &body, const Path &draft, int ranks);
std::vector<float> prefill_logits(Residency &gpu, const std::vector<int> &prompt, int chunk);
void check_prefill(Residency &gpu, const std::vector<int> &prompt);
void compare_transports(const Path &body, const Path &draft, int ranks, const Owners *placement);
void compare_lm_head_tp(const Path &body, const Path &draft);
void check_tp_replay(Residency &gpu);
std::vector<float> tp_prefill_logits(Residency &gpu, const std::vector<int> &prompt, int chunk, int *head_arg = nullptr);
double logits_l2(const std::vector<float> &a, const std::vector<float> &b, double *rel = nullptr);
int argmax_of(const std::vector<float> &logits);
void check_prefill_workspace(Checkpoint &model);
void check_packed_kv();
void check_dump_logits(const Path& model_dir, int tp);
void compare_tp(const Path &body, const Path &engram, const Path &draft);

}
