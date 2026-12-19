#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/engine/inkling2_generation.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/inkling2/executor.h>

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace shelf::app {
namespace {

bool parse_positive(std::string_view arg, std::size_t& n) {
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), n);
    return parsed.ec == std::errc{} && parsed.ptr == arg.data() + arg.size() && n > 0;
}

bool load_f32_vector(const std::string& path, std::size_t expected_count, std::vector<float>& out) {
    out.clear();
    if (path.empty()) return true;
    if (path == "zeros") {
        out.assign(expected_count, 0.0f);
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    out.resize(expected_count);
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(expected_count * sizeof(float)));
    return in.gcount() == static_cast<std::streamsize>(expected_count * sizeof(float));
}

bool save_f32_vector(const std::string& path, const std::vector<float>& vec) {
    if (path.empty() || vec.empty()) return true;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(float)));
    return out.good();
}

inkling2::Inkling2McuMetaPolicy parse_policy(const nlohmann::json& j) {
    inkling2::Inkling2McuMetaPolicy pol{};
    if (!j.is_object()) return pol;
    auto u32 = [&](const char* k, uint32_t& dst) {
        if (j.contains(k) && j[k].is_number_unsigned()) dst = j[k].get<uint32_t>();
        else if (j.contains(k) && j[k].is_number_integer()) dst = static_cast<uint32_t>(j[k].get<int64_t>());
    };
    auto f32 = [&](const char* k, float& dst) {
        if (j.contains(k) && j[k].is_number()) dst = j[k].get<float>();
    };
    u32("enabled", pol.enabled);
    u32("tok_thinking", pol.tok_thinking);
    u32("tok_text", pol.tok_text);
    u32("tok_end_msg", pol.tok_end_msg);
    u32("s1_start", pol.s1_start);
    u32("s1_t_cap", pol.s1_t_cap);
    u32("s1_rep_cap", pol.s1_rep_cap);
    u32("end_min_t", pol.end_min_t);
    f32("s1_h_th", pol.s1_h_th);
    f32("s1_h3cos_th", pol.s1_h3cos_th);
    f32("s1_ep_th", pol.s1_ep_th);
    f32("end_h_th", pol.end_h_th);
    f32("end_h3cos_th", pol.end_h3cos_th);
    f32("end_ep_th", pol.end_ep_th);
    u32("stop_on_decision", pol.stop_on_decision);
    u32("mid_enabled", pol.mid_enabled);
    u32("mid_min_t", pol.mid_min_t);
    f32("mid_probe_th", pol.mid_probe_th);
    f32("mid_probe_bias", pol.mid_probe_bias);
    u32("recov_enabled", pol.recov_enabled);
    f32("recov_probe_th", pol.recov_probe_th);
    f32("recov_probe_bias", pol.recov_probe_bias);
    u32("rewind_enabled", pol.rewind_enabled);
    u32("max_rewinds", pol.max_rewinds);
    u32("snap_interval", pol.snap_interval);
    u32("branch_max_ban", pol.branch_max_ban);
    f32("branch_temp_boost", pol.branch_temp_boost);
    return pol;
}

nlohmann::json meta_state_to_json(const inkling2::Inkling2McuMetaState& st) {
    nlohmann::json j;
    j["in_thinking"] = st.in_thinking;
    j["think_steps"] = st.think_steps;
    j["h3cos_count"] = st.h3cos_count;
    j["ep_count"] = st.ep_count;
    j["rep8_max"] = st.rep8_max;
    j["flagged"] = st.flagged;
    j["decision"] = st.decision;
    j["total_steps"] = st.total_steps;
    j["mid_probe_count"] = st.mid_probe_count;
    j["h_mean"] = st.think_steps > 0u ? (st.h_sum / static_cast<float>(st.think_steps)) : 0.0f;
    j["margin_mean"] = st.think_steps > 0u ? (st.margin_sum / static_cast<float>(st.think_steps)) : 0.0f;
    j["h3cos_mean"] = st.h3cos_count > 0u ? (st.h3cos_sum / static_cast<float>(st.h3cos_count)) : 1.0f;
    j["mid_probe_mean"] = st.mid_probe_count > 0u ? (st.mid_probe_sum / static_cast<float>(st.mid_probe_count)) : 0.0f;
    j["recov_probe_mean"] = st.mid_probe_count > 0u ? (st.recov_probe_sum / static_cast<float>(st.mid_probe_count)) : 0.0f;
    j["last_h"] = st.last_h;
    j["last_margin"] = st.last_margin;
    j["last_h3cos"] = st.last_h3cos;
    j["last_ep_rate"] = st.last_ep_rate;
    j["last_aux"] = st.last_aux;
    j["last_mid_cos"] = st.last_mid_cos;
    j["last_recov"] = st.last_recov;
    j["rewind_count"] = st.rewind_count;
    j["snap_count"] = st.snap_count;
    return j;
}

uint32_t select_first_token(const std::vector<float>& logits,
                            uint32_t unpadded_vocab,
                            float temperature,
                            float top_p,
                            uint32_t top_k,
                            uint64_t seed) {
    const std::size_t n = std::min<std::size_t>(logits.size(), unpadded_vocab);
    if (n == 0u) return 0u;
    if (temperature <= 0.0f) {
        return static_cast<uint32_t>(
            std::max_element(logits.begin(), logits.begin() + static_cast<std::ptrdiff_t>(n)) - logits.begin());
    }
    std::vector<std::pair<float, uint32_t>> cands;
    cands.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(logits[i])) cands.emplace_back(logits[i], static_cast<uint32_t>(i));
    }
    if (cands.empty()) return 0u;
    const std::size_t k = (top_k > 0u && top_k < cands.size()) ? top_k : std::min<std::size_t>(cands.size(), 256u);
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                      [](const auto& a, const auto& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    cands.resize(k);
    const float max_v = cands[0].first;
    const float inv_t = 1.0f / temperature;
    std::vector<float> probs(k);
    float z = 0.0f;
    for (std::size_t i = 0; i < k; ++i) {
        const float d = (cands[i].first - max_v) * inv_t;
        probs[i] = d > -20.0f ? std::exp(d) : 0.0f;
        z += probs[i];
    }
    if (!(z > 0.0f)) return cands[0].second;
    const float tp = std::clamp(top_p, 1e-6f, 1.0f);
    float cum = 0.0f;
    std::size_t cut = 0u;
    for (std::size_t i = 0; i < k; ++i) {
        cum += probs[i];
        cut = i + 1u;
        if (cum >= z * tp) break;
    }
    uint64_t rng = seed + 0x9e3779b97f4a7c15ull;
    rng = (rng ^ (rng >> 30u)) * 0xbf58476d1ce4e5b9ull;
    rng = (rng ^ (rng >> 27u)) * 0x94d049bb133111ebull;
    rng ^= (rng >> 31u);
    const float u = static_cast<float>(rng >> 40u) * (1.0f / 16777216.0f);
    const float thresh = u * cum;
    float acc = 0.0f;
    for (std::size_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (thresh <= acc) return cands[i].second;
    }
    return cands[0].second;
}

int run_inkling2_meta_batch(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: shelf-compute inkling2 --meta-batch MODEL_DIR SPEC_JSONL OUT_JSONL "
                     "[--arena-mib N] [--max-seq N]\n");
        return 2;
    }
    const std::string model_dir = argv[2];
    const std::string spec_path = argv[3];
    const std::string out_path = argv[4];
    std::size_t arena_mib = 26000u;
    std::size_t max_seq = 8192u;
    for (int i = 5; i < argc; ++i) {
        const std::string_view opt = argv[i];
        if (opt == "--arena-mib" && i + 1 < argc) {
            if (!parse_positive(argv[++i], arena_mib)) return 2;
        } else if (opt == "--max-seq" && i + 1 < argc) {
            if (!parse_positive(argv[++i], max_seq)) return 2;
        } else {
            std::fprintf(stderr, "inkling2 --meta-batch: unknown option %s\n", argv[i]);
            return 2;
        }
    }

    auto dev_res = gpu::ScopedDevice::create(0);
    if (!dev_res.ok()) {
        std::fprintf(stderr, "%s\n", dev_res.status().message().c_str());
        return 1;
    }
    auto arena_res = gpu::GpuArena::create(0, arena_mib * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        std::fprintf(stderr, "%s\n", arena_res.status().message().c_str());
        return 1;
    }
    auto arena = arena_res.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        (void)arena.shutdown();
        std::fprintf(stderr, "inkling2: hipStreamCreate failed\n");
        return 1;
    }
    auto weights_res = inkling2::ModelWeights::load(model_dir, arena, stream);
    if (!weights_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        std::fprintf(stderr, "%s\n", weights_res.status().message().c_str());
        return 1;
    }
    auto weights = std::make_shared<const inkling2::ModelWeights>(weights_res.release());
    auto exec_res = inkling2::Executor::create(
        weights, arena, max_seq, stream, inkling2::Executor::KvCacheDtype::RotG4);
    if (!exec_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        std::fprintf(stderr, "%s\n", exec_res.status().message().c_str());
        return 1;
    }
    auto exec = exec_res.release();
    if (!exec.mcu_decode()) {
        (void)exec.shutdown();
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        std::fprintf(stderr, "inkling2 --meta-batch: GPU-MCU decode is inactive\n");
        return 1;
    }

    std::ifstream in(spec_path);
    if (!in.is_open()) {
        (void)exec.shutdown();
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        std::fprintf(stderr, "inkling2 --meta-batch: failed to open %s\n", spec_path.c_str());
        return 1;
    }
    std::ofstream out(out_path, std::ios::trunc);
    if (!out.is_open()) {
        (void)exec.shutdown();
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        std::fprintf(stderr, "inkling2 --meta-batch: failed to open %s\n", out_path.c_str());
        return 1;
    }

    int exit_code = 0;
    std::string line;
    const auto eos_tok = exec.config().eos_token;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        nlohmann::json job;
        try {
            job = nlohmann::json::parse(line);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "inkling2 --meta-batch: json parse error: %s\n", e.what());
            exit_code = 1;
            break;
        }
        const std::string job_id = job.value("id", std::string(""));
        const std::string mode = job.value("mode", std::string("single"));
        const auto prompt_ids = job.at("prompt_ids").get<std::vector<uint32_t>>();
        const uint32_t max_tokens = job.value("max_tokens", 512u);
        const float temperature = job.value("temperature", 0.0f);
        const float top_p = job.value("top_p", 1.0f);
        const uint32_t top_k = job.value("top_k", 0u);
        const uint64_t seed = job.value("seed", 42ull);
        const bool stop_on_meta = job.value("stop_on_meta_decision", true);
        const std::string v40_out_path = job.value("v40_out_path", std::string(""));
        const bool include_ring = job.value("include_ring", false);

        inkling2::Inkling2McuMetaPolicy pol =
            job.contains("policy") ? parse_policy(job["policy"]) : inkling2::Inkling2McuMetaPolicy{};
        std::vector<uint32_t> ep_ids;
        if (job.contains("epistemic_token_ids") && job["epistemic_token_ids"].is_array()) {
            ep_ids = job["epistemic_token_ids"].get<std::vector<uint32_t>>();
        }
        std::vector<float> mid_w;
        std::vector<float> recov_w;
        const std::string mid_path = job.value("mid_probe_path", std::string(""));
        const std::string recov_path = job.value("recov_probe_path", std::string(""));
        if (!load_f32_vector(mid_path, inkling2::kInkling2McuHidden, mid_w) ||
            !load_f32_vector(recov_path, inkling2::kInkling2McuHidden, recov_w)) {
            std::fprintf(stderr, "inkling2 --meta-batch: failed to load probe weights for %s\n", job_id.c_str());
            exit_code = 1;
            break;
        }

        exec.reset();
        Status st = exec.configure_meta_guard(pol, ep_ids);
        if (st.ok()) {
            if (!mid_w.empty()) {
                st = exec.configure_mid_probe(mid_w, pol.mid_probe_bias, pol.mid_probe_th, pol.mid_min_t);
            } else {
                st = exec.configure_mid_probe({}, 0.0f, 0.0f, 0u);
            }
        }
        if (st.ok()) {
            if (!recov_w.empty()) {
                st = exec.configure_recov_probe(recov_w, pol.recov_probe_bias, pol.recov_probe_th);
            } else {
                st = exec.configure_recov_probe({}, 0.0f, 0.0f);
            }
        }
        if (!st.ok()) {
            std::fprintf(stderr, "inkling2 --meta-batch: config failed on %s: %s\n",
                         job_id.c_str(), st.message().c_str());
            exit_code = 1;
            break;
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto prefill = exec.forward(prompt_ids, inkling2::Executor::Output::Last);
        if (!prefill.ok()) {
            std::fprintf(stderr, "inkling2 --meta-batch: prefill failed on %s: %s\n",
                         job_id.c_str(), prefill.status().message().c_str());
            exit_code = 1;
            break;
        }
        const uint32_t first_tok = select_first_token(
            prefill.value(), static_cast<uint32_t>(exec.config().unpadded_vocab),
            temperature, top_p, top_k, seed);

        nlohmann::json res;
        res["id"] = job_id;
        res["mode"] = mode;
        res["prompt_len"] = prompt_ids.size();

        if (mode == "branch_probe") {
            const uint32_t prefix_steps = job.value("prefix_steps", 24u);
            const uint32_t num_branches = std::min<uint32_t>(job.value("num_branches", 2u), inkling2::kInkling2McuMaxBranchBan);
            const float branch_temp_boost = job.value("branch_temp_boost", 0.0f);

            std::vector<uint32_t> prefix_toks{first_tok};
            bool prefix_eos = (eos_tok.has_value() && first_tok == *eos_tok);
            if (!prefix_eos && prefix_steps > 1u) {
                inkling2::Inkling2McuBurstOptions popts{};
                popts.max_steps = prefix_steps - 1u;
                popts.temperature = temperature;
                popts.top_p = top_p;
                popts.top_k = top_k;
                popts.seed = seed;
                popts.stop_on_eos = true;
                popts.stop_on_meta_decision = false;
                auto pres = exec.decode_burst(first_tok, popts);
                if (!pres.ok()) {
                    std::fprintf(stderr, "inkling2 --meta-batch: prefix failed on %s: %s\n",
                                 job_id.c_str(), pres.status().message().c_str());
                    exit_code = 1;
                    break;
                }
                const auto& pt = pres.value();
                prefix_toks.insert(prefix_toks.end(), pt.begin(), pt.end());
                if (!pt.empty() && eos_tok.has_value() && pt.back() == *eos_tok) {
                    prefix_eos = true;
                }
            }
            const auto snap_meta = exec.meta_snapshot();
            res["prefix_tokens"] = prefix_toks;
            res["snap_pos"] = exec.position();
            res["snap_meta"] = meta_state_to_json(snap_meta);
            if (!v40_out_path.empty()) {
                auto v40_res = exec.mid_v40_mean_snapshot();
                if (v40_res.ok() && !v40_res.value().empty()) {
                    (void)save_f32_vector(v40_out_path, v40_res.value());
                    res["v40_saved"] = true;
                } else {
                    res["v40_saved"] = false;
                }
            }

            nlohmann::json trajectories = nlohmann::json::array();
            if (prefix_eos || prefix_toks.size() >= max_tokens) {
                nlohmann::json tr;
                tr["branch_idx"] = 0;
                tr["tokens"] = prefix_toks;
                tr["meta"] = meta_state_to_json(snap_meta);
                tr["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t0).count();
                trajectories.push_back(std::move(tr));
            } else {
                const Status cap_st = exec.capture_rewind_snapshot(0u);
                if (!cap_st.ok()) {
                    std::fprintf(stderr, "inkling2 --meta-batch: snapshot failed on %s: %s\n",
                                 job_id.c_str(), cap_st.message().c_str());
                    exit_code = 1;
                    break;
                }
                const uint32_t branch_in_tok = prefix_toks.back();
                const uint32_t rem_steps = max_tokens - static_cast<uint32_t>(prefix_toks.size());
                std::vector<uint32_t> banned;

                for (uint32_t b = 0u; b <= num_branches; ++b) {
                    bool restored_via_mcu = true;
                    if (b > 0u) {
                        const Status rst = exec.restore_rewind_snapshot(0u);
                        if (!rst.ok()) {
                            restored_via_mcu = false;
                            exec.reset();
                            if (!exec.configure_meta_guard(pol, ep_ids).ok()) {
                                exit_code = 1;
                                break;
                            }
                            if (!mid_w.empty()) {
                                (void)exec.configure_mid_probe(mid_w, pol.mid_probe_bias, pol.mid_probe_th, pol.mid_min_t);
                            }
                            if (!recov_w.empty()) {
                                (void)exec.configure_recov_probe(recov_w, pol.recov_probe_bias, pol.recov_probe_th);
                            }
                            std::vector<uint32_t> replay = prompt_ids;
                            if (prefix_toks.size() > 1u) {
                                replay.insert(replay.end(), prefix_toks.begin(), prefix_toks.end() - 1);
                            }
                            auto rpre = exec.forward(replay, inkling2::Executor::Output::Last);
                            if (!rpre.ok()) {
                                exit_code = 1;
                                break;
                            }
                        }
                    }
                    const auto bt0 = std::chrono::steady_clock::now();
                    inkling2::Inkling2McuBurstOptions bopts{};
                    bopts.max_steps = rem_steps;
                    bopts.temperature = temperature;
                    bopts.top_p = top_p;
                    bopts.top_k = top_k;
                    bopts.seed = seed + static_cast<uint64_t>(b) * 1009ull;
                    bopts.stop_on_eos = true;
                    bopts.stop_on_meta_decision = stop_on_meta;
                    bopts.initial_ban_count = static_cast<uint32_t>(
                        std::min<std::size_t>(banned.size(), inkling2::kInkling2McuMaxBranchBan));
                    for (uint32_t k = 0u; k < bopts.initial_ban_count; ++k) {
                        bopts.initial_ban_tokens[k] = banned[k];
                    }
                    bopts.initial_temp_boost = b > 0u ? branch_temp_boost : 0.0f;
                    auto bres = exec.decode_burst(branch_in_tok, bopts);
                    const double bms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - bt0).count();
                    if (!bres.ok()) {
                        std::fprintf(stderr, "inkling2 --meta-batch: branch %u failed on %s: %s\n",
                                     b, job_id.c_str(), bres.status().message().c_str());
                        exit_code = 1;
                        break;
                    }
                    const auto& suf = bres.value();
                    std::vector<uint32_t> full_toks = prefix_toks;
                    full_toks.insert(full_toks.end(), suf.begin(), suf.end());
                    uint32_t chosen_branch_tok = 0u;
                    if (!suf.empty()) {
                        chosen_branch_tok = suf[0];
                        if (std::find(banned.begin(), banned.end(), chosen_branch_tok) == banned.end() &&
                            banned.size() < inkling2::kInkling2McuMaxBranchBan) {
                            banned.push_back(chosen_branch_tok);
                        }
                    }
                    nlohmann::json tr;
                    tr["branch_idx"] = b;
                    tr["branch_tok"] = chosen_branch_tok;
                    tr["restored_via_mcu"] = restored_via_mcu;
                    tr["tokens"] = full_toks;
                    tr["suffix_len"] = suf.size();
                    tr["meta"] = meta_state_to_json(exec.meta_snapshot());
                    tr["elapsed_ms"] = bms;
                    trajectories.push_back(std::move(tr));
                }
                if (exit_code != 0) break;
            }
            res["trajectories"] = std::move(trajectories);
            res["total_elapsed_ms"] = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0).count();
        } else {
            std::vector<uint32_t> toks{first_tok};
            const bool first_eos = (eos_tok.has_value() && first_tok == *eos_tok);
            if (!first_eos && max_tokens > 1u) {
                inkling2::Inkling2McuBurstOptions bopts{};
                bopts.max_steps = max_tokens - 1u;
                bopts.temperature = temperature;
                bopts.top_p = top_p;
                bopts.top_k = top_k;
                bopts.seed = seed;
                bopts.stop_on_eos = true;
                bopts.stop_on_meta_decision = stop_on_meta;
                auto bres = exec.decode_burst(first_tok, bopts);
                if (!bres.ok()) {
                    std::fprintf(stderr, "inkling2 --meta-batch: decode failed on %s: %s\n",
                                 job_id.c_str(), bres.status().message().c_str());
                    exit_code = 1;
                    break;
                }
                const auto& bt = bres.value();
                toks.insert(toks.end(), bt.begin(), bt.end());
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            res["tokens"] = toks;
            res["meta"] = meta_state_to_json(exec.meta_snapshot());
            res["elapsed_ms"] = ms;
            if (!v40_out_path.empty()) {
                auto v40_res = exec.mid_v40_mean_snapshot();
                if (v40_res.ok() && !v40_res.value().empty()) {
                    (void)save_f32_vector(v40_out_path, v40_res.value());
                    res["v40_saved"] = true;
                } else {
                    res["v40_saved"] = false;
                }
            }
            if (include_ring) {
                auto rres = exec.meta_ring_snapshot();
                if (rres.ok()) {
                    nlohmann::json rj = nlohmann::json::array();
                    for (const auto& fr : rres.value()) {
                        rj.push_back({
                            {"step", fr.step},
                            {"token", fr.token},
                            {"flags", fr.flags},
                            {"decision", fr.decision},
                            {"entropy", fr.entropy},
                            {"margin", fr.margin},
                            {"h3cos", fr.h3cos},
                            {"aux", fr.aux},
                        });
                    }
                    res["ring"] = std::move(rj);
                }
            }
        }
        out << res.dump() << '\n';
        out.flush();
    }

    (void)exec.shutdown();
    (void)hipStreamDestroy(stream);
    (void)arena.shutdown();
    return exit_code;
}

}

int run_inkling2_compute(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--meta-batch") {
        return run_inkling2_meta_batch(argc, argv);
    }
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    if (help || argc != 5) {
        std::fprintf(help ? stdout : stderr,
            "usage: shelf-compute inkling2 MODEL_DIR INPUT_IDS_FILE NEW_TOKENS ARENA_MIB\n"
            "       shelf-compute inkling2 --meta-batch MODEL_DIR SPEC_JSONL OUT_JSONL [--arena-mib N] [--max-seq N]\n");
        return help ? 0 : 2;
    }
    constexpr std::size_t mib = 1024 * 1024;
    std::size_t count = 0, capacity_mib = 0;
    if (!parse_positive(argv[3], count) || !parse_positive(argv[4], capacity_mib) || capacity_mib > SIZE_MAX / mib) {
        std::fprintf(stderr, "inkling2: invalid generation length or arena size\n");
        return 2;
    }
    const auto ids = io::read_input_ids(argv[2]);
    auto result = engine::generate_inkling2(argv[1], ids, count, capacity_mib * mib);
    if (!result.ok()) {
        std::fprintf(stderr, "%s\n", result.status().message().c_str());
        return 1;
    }
    const auto& tokens = result.value();
    std::printf("GENERATED_IDS=");
    for (std::size_t i = 0; i < tokens.size(); ++i)
        std::printf("%s%u", i ? "," : "", tokens[i]);
    std::printf("\nGENERATED_TOKENS=%zu\n", tokens.size());
    return 0;
}

}
