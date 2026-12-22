#pragma once

#include <shelf/runtime/dflash2/dflash2_tree.h>

#include <cmath>
#include <queue>
#include <utility>

namespace shelf::runtime {

inline constexpr uint32_t auto_dflash2_tree_budget(uint32_t speculative, uint32_t decoding) noexcept {
    return speculative == 1u && decoding == 1u ? 10u : 8u;
}

// A probability is conditional on the candidate's parent token. The caller
// supplies the full-vocabulary normalization; top-k-only normalization can
// overestimate the probability of a branch.
struct DFlash2TreeCandidate {
    int32_t token;
    double probability;
};

// `candidates(depth, parent_token)` yields the tokens for the next depth.
// Expanding only selected nodes makes every returned path prefix-closed.
// The anchor is included in node_budget. A false result rejects malformed
// probabilities or duplicate siblings instead of constructing an invalid tree.
template <class Candidates>
bool make_budgeted_dflash2_tree_with_chain(int32_t anchor, uint32_t node_budget,
                                           uint32_t max_depth, uint32_t position,
                                           std::span<const int32_t> forced_chain,
                                           Candidates candidates, DFlash2Tree& tree) {
    tree = {};
    if (node_budget == 0u) return false;
    struct Edge {
        double log_probability;
        uint32_t parent;
        int32_t token;
    };
    struct Compare {
        bool operator()(const Edge& a, const Edge& b) const {
            if (a.log_probability != b.log_probability)
                return a.log_probability < b.log_probability;
            if (a.parent != b.parent) return a.parent > b.parent;
            return a.token > b.token;
        }
    };
    std::priority_queue<Edge, std::vector<Edge>, Compare> pending;
    tree.tokens.push_back(anchor);
    tree.parent.push_back(-1);
    tree.depth.push_back(0u);
    const auto expand = [&](uint32_t row, double prefix_log_probability, int32_t skip_token,
                            double* forced_edge_log_prob) {
        if (tree.depth[row] >= max_depth) return true;
        const auto options = candidates(tree.depth[row], tree.tokens[row]);
        double probability_sum = 0.0;
        bool matched_skip = false;
        for (size_t i = 0; i < options.size(); ++i) {
            const auto& option = options[i];
            if (option.token < 0 || !std::isfinite(option.probability) ||
                option.probability < 0.0 || option.probability > 1.0) return false;
            probability_sum += option.probability;
            if (probability_sum > 1.0 + 1e-6) return false;
            for (size_t j = 0; j < i; ++j)
                if (options[j].token == option.token) return false;
            if (option.token == skip_token) {
                matched_skip = true;
                if (forced_edge_log_prob != nullptr && option.probability > 0.0) {
                    *forced_edge_log_prob = std::log(option.probability);
                }
                continue;
            }
            if (option.probability > 0.0)
                pending.push({prefix_log_probability + std::log(option.probability),
                              row, option.token});
        }
        if (skip_token >= 0 && !matched_skip && forced_edge_log_prob != nullptr) {
            const double residual = std::max(1e-6, 1.0 - probability_sum);
            *forced_edge_log_prob = std::log(residual);
        }
        return true;
    };
    const uint32_t chain_len = static_cast<uint32_t>(
        std::min<std::size_t>(forced_chain.size(), node_budget - 1u));
    if (chain_len == 0u) {
        if (node_budget > 1u && !expand(0u, 0.0, -1, nullptr)) return false;
    } else {
        double prefix_log_prob = 0.0;
        for (uint32_t i = 0u; i < chain_len; ++i) {
            const int32_t tok = forced_chain[i];
            if (tok < 0) return false;
            double step_log_prob = -1e-6;
            if (tree.tokens.size() < node_budget) {
                if (!expand(i, prefix_log_prob, tok, &step_log_prob)) return false;
            }
            tree.tokens.push_back(tok);
            tree.parent.push_back(static_cast<int32_t>(i));
            tree.depth.push_back(i + 1u);
            prefix_log_prob += step_log_prob;
        }
        if (tree.tokens.size() < node_budget && !expand(chain_len, prefix_log_prob, -1, nullptr)) {
            return false;
        }
    }
    while (tree.tokens.size() < node_budget && !pending.empty()) {
        const Edge edge = pending.top();
        pending.pop();
        const uint32_t row = static_cast<uint32_t>(tree.tokens.size());
        tree.tokens.push_back(edge.token);
        tree.parent.push_back(static_cast<int32_t>(edge.parent));
        tree.depth.push_back(tree.depth[edge.parent] + 1u);
        if (tree.tokens.size() < node_budget && !expand(row, edge.log_probability, -1, nullptr)) {
            return false;
        }
    }
    tree.ancestor_offsets.push_back(0u);
    for (uint32_t row = 0; row < tree.tokens.size(); ++row) {
        std::vector<uint32_t> path;
        for (int32_t node = static_cast<int32_t>(row); node >= 0; node = tree.parent[node])
            path.push_back(position + static_cast<uint32_t>(node));
        std::reverse(path.begin(), path.end());
        tree.ancestor_positions.insert(tree.ancestor_positions.end(), path.begin(), path.end());
        tree.ancestor_offsets.push_back(static_cast<uint32_t>(tree.ancestor_positions.size()));
        tree.rope_positions.push_back(position + tree.depth[row]);
    }
    return true;
}

template <class Candidates>
bool make_budgeted_dflash2_tree(int32_t anchor, uint32_t node_budget,
                                uint32_t max_depth, uint32_t position,
                                Candidates candidates, DFlash2Tree& tree) {
    return make_budgeted_dflash2_tree_with_chain(
        anchor, node_budget, max_depth, position, {}, candidates, tree);
}

}  // namespace shelf::runtime
