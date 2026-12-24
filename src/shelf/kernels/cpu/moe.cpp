#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <shelf/kernels/cpu/moe.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <thread>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "moe_isa.h"

namespace shelf::cpu_moe {
bool has_avx512_isa() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi");
}

DecodeSplitDecision resolve_decode_split_mode(const DecodeSplitConfig& cfg) {
    const char* v = cfg.decode_split_env;
    if (v && *v && std::strcmp(v, "auto") != 0) {
        if (std::strcmp(v, "cpu") == 0 || std::strcmp(v, "0") == 0)
            return {0, true, false, "explicit_cpu"};
        if (std::strcmp(v, "gpu") == 0 || std::strcmp(v, "1") == 0)
            return {1, true, false, "explicit_gpu"};
        return {1, true, false, "invalid_env_fallback_gpu"};
    }
    if (cfg.cpu_moe_isa_env && std::strcmp(cfg.cpu_moe_isa_env, "avx2") == 0)
        return {1, false, false, "auto_gpu_isa_forced_avx2"};
    if (!cfg.has_avx512)
        return {1, false, false, "auto_gpu_no_avx512"};
    if (cfg.contention_detected)
        return {1, false, false, "auto_gpu_contention_guard"};
    const bool warn_env = (!cfg.topology_ok || cfg.phys_cores < 12u);
    return {0, false, warn_env, warn_env ? "auto_cpu_avx512_warn" : "auto_cpu_avx512"};
}

static bool read_sysfs_string(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::getline(f, out);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
        out.pop_back();
    return !out.empty();
}

static bool read_sysfs_int(const std::string& path, int& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str()) return false;
    out = static_cast<int>(v);
    return true;
}

CpuTopology detect_cpu_topology() {
    CpuTopology topo;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &allowed)) topo.allowed_cpus.push_back(c);
    }
    if (topo.allowed_cpus.empty()) return topo;

    std::map<std::pair<int, int>, PhysicalCoreInfo> core_map;
    std::map<std::pair<int, int>, std::string> core_l3;
    for (int c : topo.allowed_cpus) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        int pkg = 0, core = c;
        if (!read_sysfs_int(base + "/topology/physical_package_id", pkg) ||
            !read_sysfs_int(base + "/topology/core_id", core)) {
            topo.physical_cores.clear();
            topo.l3_domains.clear();
            return topo;
        }
        auto key = std::make_pair(pkg, core);
        auto& info = core_map[key];
        if (info.primary_cpu < 0 || c < info.primary_cpu) info.primary_cpu = c;
        info.siblings.push_back(c);
        if (core_l3.find(key) == core_l3.end()) {
            std::string l3;
            if (!read_sysfs_string(base + "/cache/index3/shared_cpu_list", l3))
                l3 = "pkg" + std::to_string(pkg);
            core_l3[key] = std::to_string(pkg) + ":" + l3;
        }
    }
    std::map<std::string, std::vector<PhysicalCoreInfo>> dom_map;
    for (auto& [key, info] : core_map) {
        std::sort(info.siblings.begin(), info.siblings.end());
        topo.physical_cores.push_back(info);
        dom_map[core_l3[key]].push_back(info);
    }
    std::sort(topo.physical_cores.begin(), topo.physical_cores.end(),
              [](const PhysicalCoreInfo& a, const PhysicalCoreInfo& b) { return a.primary_cpu < b.primary_cpu; });
    for (auto& [dkey, vec] : dom_map) {
        std::sort(vec.begin(), vec.end(),
                  [](const PhysicalCoreInfo& a, const PhysicalCoreInfo& b) { return a.primary_cpu < b.primary_cpu; });
        topo.l3_domains.push_back(std::move(vec));
    }
    std::sort(topo.l3_domains.begin(), topo.l3_domains.end(),
              [](const auto& a, const auto& b) { return a.front().primary_cpu < b.front().primary_cpu; });
    return topo;
}

static bool read_proc_stat_cpus(std::map<int, std::pair<uint64_t, uint64_t>>& out) {
    std::ifstream f("/proc/stat");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < 4 || line.compare(0, 3, "cpu") != 0 || line[3] < '0' || line[3] > '9')
            continue;
        std::istringstream iss(line);
        std::string label;
        iss >> label;
        int id = std::atoi(label.c_str() + 3);
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        iss >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal;
        uint64_t total = user + nice + sys + idle + iowait + irq + softirq + steal;
        uint64_t idle_all = idle + iowait;
        out[id] = {total, idle_all};
    }
    return !out.empty();
}

CpuBusySample measure_cpus_busy_pct(const std::vector<int>& cpus, unsigned sample_ms) {
    CpuBusySample res;
    if (cpus.empty()) return res;
    std::map<int, std::pair<uint64_t, uint64_t>> s0, s1;
    if (!read_proc_stat_cpus(s0)) return res;
    std::this_thread::sleep_for(std::chrono::milliseconds(std::clamp(sample_ms, 20u, 500u)));
    if (!read_proc_stat_cpus(s1)) return res;
    for (int c : cpus) {
        auto it0 = s0.find(c), it1 = s1.find(c);
        if (it0 == s0.end() || it1 == s1.end()) continue;
        uint64_t dt = (it1->second.first >= it0->second.first) ? (it1->second.first - it0->second.first) : 0;
        uint64_t di = (it1->second.second >= it0->second.second) ? (it1->second.second - it0->second.second) : 0;
        if (dt == 0) continue;
        double busy = 100.0 * static_cast<double>(dt > di ? (dt - di) : 0) / static_cast<double>(dt);
        res.ok = true;
        if (busy > res.max_busy_pct) {
            res.max_busy_pct = busy;
            res.busiest_cpu = c;
        }
    }
    return res;
}

namespace detail {
const IsaOps& select_isa_ops() {
    const char* env = std::getenv("SHELF_CPU_MOE_ISA");
    if (env && *env) {
        if (std::strcmp(env, "avx2") == 0) return get_avx2_ops();
        if (std::strcmp(env, "avx512") == 0) return has_avx512_isa() ? get_avx512_ops() : get_avx2_ops();
    }
    return has_avx512_isa() ? get_avx512_ops() : get_avx2_ops();
}
} // namespace detail

namespace {
using namespace shelf::quantization::exl3;
using detail::Activation;
using detail::effective_rate_x2;
using detail::kRowGroup;
constexpr unsigned kDecodeThreads = 32;
constexpr unsigned kDecodeRoutes = 128;
inline Matrix select(Matrix m, unsigned expert) {
    const unsigned r = effective_rate_x2(m);
    const size_t tiles = size_t(m.n) * m.k * r / 32;
    return {m.tiles + size_t(expert) * tiles, m.suh + size_t(expert) * m.k,
            m.svh + size_t(expert) * m.n, m.n, m.k, m.bits, m.rate_x2};
}

inline float bf16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits = (bits + ((bits >> 16) & 1u) + 0x7fffu) & 0xffff0000u;
    return std::bit_cast<float>(bits);
}
struct Batch {
    unsigned begin, count;
    Expert expert;
};

inline void wait_for(const std::atomic<unsigned>& value, unsigned target) {
    unsigned spins = 0;
    while (value.load(std::memory_order_acquire) < target) {
        _mm_pause();
        if (++spins >= 2048u && (spins & 255u) == 0u)
            std::this_thread::yield();
    }
}

struct Counters {
    std::unique_ptr<std::atomic<unsigned>[]> data;
    size_t capacity = 0;
    void reset(size_t count) {
        if (capacity < count) {
            data = std::make_unique<std::atomic<unsigned>[]>(count);
            capacity = count;
        }
        for (size_t i = 0; i < count; ++i)
            data[i].store(0, std::memory_order_relaxed);
    }
    std::atomic<unsigned>& operator[](size_t i) { return data[i]; }
};
}

struct Engine::Impl {
    unsigned threads;
    const detail::IsaOps* ops = nullptr;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<unsigned> epoch{};
    alignas(64) std::atomic<unsigned> pending{};
    alignas(64) std::atomic<unsigned> parked{};
    alignas(64) std::atomic<unsigned> next{};
    alignas(64) std::atomic<unsigned> down_done{};
    unsigned active = 1;
    bool stop = false;

    const Route* routes = nullptr;
    const uint16_t* input = nullptr;
    float* output = nullptr;
    uint16_t* weighted_picks = nullptr;
    unsigned top_k = 0;
    float swiglu_limit = 0.f;
    bool two_matrix = false;
    float clamp_scale = 0.f;
    unsigned count = 0, tokens = 0, h = 0, f = 0, hb = 0, fb = 0;
    unsigned end_prep = 0, end_gate_up = 0, end_swiglu = 0, end_down = 0, end_reduce = 0, reduce_units = 0;
    std::vector<Batch> batches;
    std::vector<unsigned> route_batch, token_begin, token_routes, cursor;
    Counters prepared, projected, activated;
    std::vector<Activation> x_gate, x_up, x_down;
    std::vector<float> gate, up, down;
    std::vector<std::vector<float>> scratch;

    explicit Impl(unsigned n, std::vector<int> pinned_cpus)
        : threads(std::clamp(n, 1u, 128u)), ops(&detail::select_isa_ops()) {
        std::vector<int> cores = std::move(pinned_cpus);
        if (cores.empty()) {
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            sched_getaffinity(0, sizeof(allowed), &allowed);
            for (int group = 0; group < CPU_SETSIZE; group += 64)
                for (int offset = 0; offset < 4; ++offset)
                    for (int c = group + offset; c < group + 64; c += 4)
                        if (CPU_ISSET(c, &allowed))
                            cores.push_back(c);
        }
        if (!cores.empty())
            threads = std::min<unsigned>(threads, cores.size());
        scratch.resize(threads);
        try {
            for (unsigned i = 1; i < threads; ++i) {
                const int cpu = cores.empty() ? -1 : cores[i];
                workers.emplace_back([this, i, cpu] {
                    if (cpu >= 0) {
                        cpu_set_t mask;
                        CPU_ZERO(&mask);
                        CPU_SET(cpu, &mask);
                        pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
                    }
                    unsigned seen = 0;
                    for (;;) {
                        const auto spin_until =
                            std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                        while (epoch.load(std::memory_order_acquire) == seen &&
                               std::chrono::steady_clock::now() < spin_until) {
                            for (int s = 0; s < 128 && epoch.load(std::memory_order_relaxed) == seen; ++s)
                                _mm_pause();
                        }
                        if (epoch.load(std::memory_order_acquire) == seen) {
                            parked.fetch_add(1, std::memory_order_seq_cst);
                            epoch.wait(seen, std::memory_order_seq_cst);
                            parked.fetch_sub(1, std::memory_order_relaxed);
                        }
                        seen = epoch.load(std::memory_order_acquire);
                        if (stop)
                            return;
                        if (i < active)
                            work(i);
                        pending.fetch_sub(1, std::memory_order_acq_rel);
                    }
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    void shutdown() {
        stop = true;
        epoch.fetch_add(1, std::memory_order_seq_cst);
        epoch.notify_all();
        for (auto& w : workers)
            w.join();
        workers.clear();
    }
    ~Impl() { shutdown(); }

    // 1 層を 1 回の起床・合流で処理する。タスク列は依存順に並び、先行タスクの完了だけをスピン待ちする。
    void dispatch() {
        next.store(0, std::memory_order_relaxed);
        down_done.store(0, std::memory_order_relaxed);
        pending.store(threads - 1, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst))
            epoch.notify_all();
        work(0);
        unsigned spins = 0;
        while (pending.load(std::memory_order_acquire)) {
            _mm_pause();
            if (++spins >= 2048u && (spins & 255u) == 0u)
                std::this_thread::yield();
        }
    }

    void work(unsigned worker) {
        for (;;) {
            const unsigned t = next.fetch_add(1, std::memory_order_relaxed);
            if (t >= end_reduce)
                return;
            if (t < end_prep) {
                const unsigned i = t;
                const auto& b = batches[route_batch[i]];
                float* row = scratch[worker].data();
                const uint16_t* src = input + size_t(routes[i].token) * h;
                for (unsigned j = 0; j < h; ++j)
                    row[j] = std::bit_cast<float>(uint32_t(src[j]) << 16);
                ops->prepare(b.expert.gate, row, x_gate[i], !two_matrix && swiglu_limit > 0.f);
                if (!two_matrix)
                    ops->prepare(b.expert.up, row, x_up[i], swiglu_limit > 0.f);
                prepared[route_batch[i]].fetch_add(1, std::memory_order_release);
            } else if (t < end_gate_up) {
                const unsigned j = t - end_prep;
                const unsigned stride = two_matrix ? fb : 2 * fb;
                const unsigned bi = j / stride, r = j % stride;
                const auto& b = batches[bi];
                wait_for(prepared[bi], b.count);
                const bool is_gate = two_matrix || r < fb;
                ops->project(is_gate ? b.expert.gate : b.expert.up, (is_gate ? x_gate : x_up).data() + b.begin,
                        b.count, (is_gate ? gate : up).data() + size_t(b.begin) * f, r % fb * 128,
                        scratch[worker].data(), !two_matrix && swiglu_limit > 0.f);
                projected[bi].fetch_add(1, std::memory_order_release);
            } else if (t < end_swiglu) {
                const unsigned i = t - end_gate_up, bi = route_batch[i];
                wait_for(projected[bi], two_matrix ? fb : 2 * fb);
                float* row = scratch[worker].data();
                const float* g = gate.data() + size_t(i) * f;
                if (two_matrix) {
                    const float inv_clamp = 1.f / clamp_scale;
                    for (unsigned j = 0; j < f; ++j) {
                        if (g[j] > 0.f) {
                            const float c = clamp_scale * std::tanh(g[j] * inv_clamp);
                            row[j] = bf16(c * c);
                        } else {
                            row[j] = 0.f;
                        }
                    }
                } else {
                    const float* u = up.data() + size_t(i) * f;
                    if (swiglu_limit > 0.f) {
                        for (unsigned j = 0; j < f; ++j) {
                            const float gc = std::min(bf16(g[j]), swiglu_limit);
                            const float uc = std::clamp(bf16(u[j]), -swiglu_limit, swiglu_limit);
                            row[j] = bf16(bf16(gc / (1.f + std::exp(-gc))) * uc);
                        }
                    } else {
                        for (unsigned j = 0; j < f; ++j)
                            row[j] = bf16((g[j] / (1.f + std::exp(-g[j]))) * u[j]);
                    }
                }
                ops->prepare(batches[bi].expert.down, row, x_down[i], !two_matrix && swiglu_limit > 0.f);
                activated[bi].fetch_add(1, std::memory_order_release);
            } else if (t < end_down) {
                const unsigned j = t - end_swiglu, bi = j / hb;
                const auto& b = batches[bi];
                wait_for(activated[bi], b.count);
                ops->project(b.expert.down, x_down.data() + b.begin, b.count, down.data() + size_t(b.begin) * h,
                        j % hb * 128, scratch[worker].data(), swiglu_limit > 0.f);
                down_done.fetch_add(1, std::memory_order_release);
            } else {
                wait_for(down_done, end_down - end_swiglu);
                const unsigned task = t - end_down, tasks = end_reduce - end_down;
                const unsigned first = unsigned(uint64_t(reduce_units) * task / tasks);
                const unsigned last = unsigned(uint64_t(reduce_units) * (task + 1) / tasks);
                for (unsigned u = first; u < last; ++u) {
                    const unsigned token = u / hb, col = u % hb * 128;
                    float* y = output + size_t(token) * h + col;
                    if (weighted_picks) {
                        for (unsigned p = token_begin[token]; p < token_begin[token + 1]; ++p) {
                            const unsigned i = token_routes[p];
                            const Route& route = routes[i];
                            auto* dest = weighted_picks + (size_t(token) * top_k + route.pick) * h + col;
                            const float* d = down.data() + size_t(i) * h + col;
                            for (unsigned j = 0; j < 128; ++j)
                                dest[j] = std::bit_cast<uint32_t>(bf16(route.weight * d[j])) >> 16;
                        }
                        continue;
                    }
                    float acc[128]{};
                    for (unsigned p = token_begin[token]; p < token_begin[token + 1]; ++p) {
                        const unsigned i = token_routes[p];
                        const float w = routes[i].weight;
                        const float* d = down.data() + size_t(i) * h + col;
                        for (int c = 0; c < 128; ++c)
                            acc[c] = std::fmaf(w, d[c], acc[c]);
                    }
                    std::memcpy(y, acc, sizeof(acc));
                }
            }
        }
    }
};

Engine::Engine(unsigned threads, std::vector<int> pinned_cpus)
    : impl_(std::make_unique<Impl>(threads, std::move(pinned_cpus))) {}
Engine::~Engine() = default;
unsigned Engine::threads() const { return impl_->threads; }
const char* Engine::isa_name() const { return impl_->ops ? impl_->ops->name : "unknown"; }
void Engine::warm_up() {
    auto& w = *impl_;
    if (w.threads <= 1) return;
    w.active = 0;
    w.pending.store(w.threads - 1, std::memory_order_relaxed);
    w.epoch.fetch_add(1, std::memory_order_seq_cst);
    if (w.parked.load(std::memory_order_seq_cst))
        w.epoch.notify_all();
    while (w.pending.load(std::memory_order_acquire))
        _mm_pause();
}

Status Engine::run(const Expert& planes, unsigned expert_count, const Route* routes, unsigned count,
                   const uint16_t* input, unsigned tokens, float* output, float swiglu_limit,
                   uint16_t* weighted_picks, unsigned top_k) {
    auto& w = *impl_;
    unsigned h = planes.gate.k, f = planes.gate.n;
    const auto valid = [](const Matrix& m) {
        const unsigned r = effective_rate_x2(m);
        return m.tiles && m.suh && m.svh && (r == 6 || r == 7 || r == 8) && m.k && m.n && !(m.k % 128) &&
               !(m.n % 128);
    };
    if (!valid(planes.gate) || !valid(planes.up) || !valid(planes.down) || !input || !output ||
        (count && !routes) || planes.up.k != h || planes.up.n != f || planes.down.k != f ||
        planes.down.n != h)
        return Status::invalid_argument("CPU MoE expert geometry or buffer", __FILE__, __LINE__);
    for (unsigned i = 0; i < count; ++i)
        if (routes[i].expert >= expert_count || routes[i].token >= tokens || (weighted_picks && routes[i].pick >= top_k) ||
            (i && routes[i].expert < routes[i - 1].expert))
            return Status::out_of_range("CPU MoE route", __FILE__, __LINE__);
    if (!count) {
        std::fill_n(output, size_t(tokens) * h, 0.f);
        return Status::make_ok();
    }
    w.batches.clear();
    w.route_batch.resize(count);
    for (unsigned i = 0; i < count;) {
        unsigned end = i + 1;
        while (end < count && routes[end].expert == routes[i].expert)
            ++end;
        const auto e = routes[i].expert;
        for (unsigned j = i; j < end; ++j)
            w.route_batch[j] = w.batches.size();
        w.batches.push_back(
            {i, end - i, {select(planes.gate, e), select(planes.up, e), select(planes.down, e)}});
        i = end;
    }
    w.token_begin.assign(tokens + 1, 0);
    for (unsigned i = 0; i < count; ++i)
        ++w.token_begin[routes[i].token + 1];
    for (unsigned t = 0; t < tokens; ++t)
        w.token_begin[t + 1] += w.token_begin[t];
    w.token_routes.resize(count);
    w.cursor.assign(w.token_begin.begin(), w.token_begin.end() - 1);
    for (unsigned i = 0; i < count; ++i)
        w.token_routes[w.cursor[routes[i].token]++] = i;
    if (w.x_gate.size() < count) {
        w.x_gate.resize(count);
    }
    if (w.x_up.size() < count) w.x_up.resize(count);
    if (w.x_down.size() < count) w.x_down.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        w.x_gate[i].resize(h);
        w.x_up[i].resize(h);
        w.x_down[i].resize(f);
    }
    if (w.gate.size() < size_t(count) * f) {
        w.gate.resize(size_t(count) * f);
    }
    if (w.up.size() < size_t(count) * f) w.up.resize(size_t(count) * f);
    if (w.down.size() < size_t(count) * h)
        w.down.resize(size_t(count) * h);
    const unsigned batches = w.batches.size();
    w.prepared.reset(batches);
    w.projected.reset(batches);
    w.activated.reset(batches);
    w.routes = routes;
    w.input = input;
    w.output = output;
    w.weighted_picks = weighted_picks;
    w.top_k = top_k;
    w.swiglu_limit = swiglu_limit;
    w.two_matrix = false;
    w.clamp_scale = 0.f;
    w.count = count;
    w.tokens = tokens;
    w.h = h;
    w.f = f;
    w.hb = h / 128;
    w.fb = f / 128;
    w.active = count <= kDecodeRoutes ? std::min(w.threads, kDecodeThreads) : w.threads;
    w.reduce_units = tokens * w.hb;
    w.end_prep = count;
    w.end_gate_up = w.end_prep + batches * 2 * w.fb;
    w.end_swiglu = w.end_gate_up + count;
    w.end_down = w.end_swiglu + batches * w.hb;
    w.end_reduce = w.end_down + std::min(w.reduce_units, 4 * w.active);
    // ワーカーの依存待ちに入る前に割り当てを完了し、確保失敗を呼び出し側へ返せるようにする。
    size_t workspace = std::max(h, f);
    for (const auto& batch : w.batches)
        workspace = std::max(workspace, size_t(batch.count) * 128);
    for (unsigned i = 0; i < w.active; ++i)
        if (w.scratch[i].size() < workspace) w.scratch[i].resize(workspace);
    w.dispatch();
    return Status::make_ok();
}

Status Engine::run_two_matrix(const Matrix& w1, const Matrix& w2, unsigned expert_count, const Route* routes,
                              unsigned count, const uint16_t* input, unsigned tokens, float* output,
                              float clamp_scale, uint16_t* weighted_picks, unsigned top_k) {
    auto& w = *impl_;
    unsigned h = w1.k, f = w1.n;
    const auto valid = [](const Matrix& m) {
        const unsigned r = effective_rate_x2(m);
        return m.tiles && m.suh && m.svh && (r == 6 || r == 7 || r == 8) && m.k && m.n && !(m.k % 128) &&
               !(m.n % 128);
    };
    if (!valid(w1) || !valid(w2) || !input || !output || (count && !routes) || w2.k != f || w2.n != h ||
        !(clamp_scale > 0.f))
        return Status::invalid_argument("CPU MoE 2-matrix geometry or buffer", __FILE__, __LINE__);
    for (unsigned i = 0; i < count; ++i)
        if (routes[i].expert >= expert_count || routes[i].token >= tokens || (weighted_picks && routes[i].pick >= top_k) ||
            (i && routes[i].expert < routes[i - 1].expert))
            return Status::out_of_range("CPU MoE route", __FILE__, __LINE__);
    if (!count) {
        std::fill_n(output, size_t(tokens) * h, 0.f);
        return Status::make_ok();
    }
    w.batches.clear();
    w.route_batch.resize(count);
    for (unsigned i = 0; i < count;) {
        unsigned end = i + 1;
        while (end < count && routes[end].expert == routes[i].expert)
            ++end;
        const auto e = routes[i].expert;
        for (unsigned j = i; j < end; ++j)
            w.route_batch[j] = w.batches.size();
        w.batches.push_back({i, end - i, {select(w1, e), Matrix{}, select(w2, e)}});
        i = end;
    }
    w.token_begin.assign(tokens + 1, 0);
    for (unsigned i = 0; i < count; ++i)
        ++w.token_begin[routes[i].token + 1];
    for (unsigned t = 0; t < tokens; ++t)
        w.token_begin[t + 1] += w.token_begin[t];
    w.token_routes.resize(count);
    w.cursor.assign(w.token_begin.begin(), w.token_begin.end() - 1);
    for (unsigned i = 0; i < count; ++i)
        w.token_routes[w.cursor[routes[i].token]++] = i;
    if (w.x_gate.size() < count) w.x_gate.resize(count);
    if (w.x_down.size() < count) w.x_down.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        w.x_gate[i].resize(h);
        w.x_down[i].resize(f);
    }
    if (w.gate.size() < size_t(count) * f) w.gate.resize(size_t(count) * f);
    if (w.down.size() < size_t(count) * h) w.down.resize(size_t(count) * h);
    const unsigned batches = w.batches.size();
    w.prepared.reset(batches);
    w.projected.reset(batches);
    w.activated.reset(batches);
    w.routes = routes;
    w.input = input;
    w.output = output;
    w.weighted_picks = weighted_picks;
    w.top_k = top_k;
    w.swiglu_limit = 0.f;
    w.two_matrix = true;
    w.clamp_scale = clamp_scale;
    w.count = count;
    w.tokens = tokens;
    w.h = h;
    w.f = f;
    w.hb = h / 128;
    w.fb = f / 128;
    w.active = count <= kDecodeRoutes ? std::min(w.threads, kDecodeThreads) : w.threads;
    w.reduce_units = tokens * w.hb;
    w.end_prep = count;
    w.end_gate_up = w.end_prep + batches * w.fb;
    w.end_swiglu = w.end_gate_up + count;
    w.end_down = w.end_swiglu + batches * w.hb;
    w.end_reduce = w.end_down + std::min(w.reduce_units, 4 * w.active);
    size_t workspace = std::max(h, f);
    for (const auto& batch : w.batches)
        workspace = std::max(workspace, size_t(batch.count) * 128);
    for (unsigned i = 0; i < w.active; ++i)
        if (w.scratch[i].size() < workspace) w.scratch[i].resize(workspace);
    w.dispatch();
    return Status::make_ok();
}
}
