#include <shelf/models/muse_glimmer/sidecar_v6.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace shelf::muse_glimmer {
namespace {

inline float clampf(float v, float lo, float hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

inline float sigmoidf(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float siluf(float x) noexcept {
    return x * sigmoidf(x);
}

void layer_norm_inplace(
    std::array<float, kSidecarV6HidDim>& x,
    const std::array<float, kSidecarV6HidDim>& g,
    const std::array<float, kSidecarV6HidDim>& b) noexcept {
    float mean = 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) mean += x[i];
    mean /= static_cast<float>(kSidecarV6HidDim);
    float var = 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(var / static_cast<float>(kSidecarV6HidDim) + 1e-5f);
    for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) {
        x[i] = (x[i] - mean) * inv * g[i] + b[i];
    }
}

float cosine_sim_64(
    const std::array<float, kSidecarV6ProjDim>& a,
    const std::array<float, kSidecarV6ProjDim>& b) noexcept {
    float dot = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6ProjDim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const float denom = std::sqrt(na * nb);
    return (denom > 1e-7f) ? clampf(dot / denom, -1.0f, 1.0f) : 1.0f;
}

template <typename T>
bool read_pod(std::ifstream& ifs, T& out) {
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

template <typename T>
bool read_vec(std::ifstream& ifs, std::vector<T>& out, std::size_t n) {
    out.resize(n);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()),
                                      static_cast<std::streamsize>(n * sizeof(T))));
}

}

Status SidecarV6LoraBuffer::load_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("sidecar_v6: failed to open lora file", __FILE__, __LINE__);
    }
    std::uint32_t magic = 0u;
    std::uint32_t version = 0u;
    std::uint32_t h = 0u;
    std::uint32_t r = 0u;
    std::uint32_t slots = 0u;
    float scale = 0.0f;
    if (!read_pod(ifs, magic) || !read_pod(ifs, version) ||
        !read_pod(ifs, h) || !read_pod(ifs, r) ||
        !read_pod(ifs, slots) || !read_pod(ifs, scale)) {
        return Status::invalid_argument("sidecar_v6: truncated lora header", __FILE__, __LINE__);
    }
    if (magic != kSidecarV6LoraMagic || (version != 1u && version != 2u) ||
        h != kMuseMcuHidden || r == 0u || r > kMuseMcuMaxLoraRank ||
        slots == 0u || slots > 32u || !std::isfinite(scale)) {
        return Status::invalid_argument("sidecar_v6: invalid lora header values", __FILE__, __LINE__);
    }
    const std::size_t elems = static_cast<std::size_t>(slots) * r * h;
    std::vector<bf16_t> a;
    std::vector<bf16_t> b;
    if (!read_vec(ifs, a, elems) || !read_vec(ifs, b, elems)) {
        return Status::invalid_argument("sidecar_v6: truncated lora payload", __FILE__, __LINE__);
    }
    const Status st = shutdown();
    if (!st.ok()) return st;
    hidden_size = h;
    rank = r;
    num_slots = slots;
    default_scale = scale;
    host_a = std::move(a);
    host_b = std::move(b);
    return Status::make_ok();
}

Status SidecarV6LoraBuffer::upload_device(int device_id) {
    if (host_a.empty() || host_b.empty() || rank == 0u || num_slots == 0u) {
        return Status::make_ok();
    }
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("sidecar_v6: invalid device_id", __FILE__, __LINE__);
    }
    auto& slot = devs_[static_cast<std::size_t>(device_id)];
    if (slot.dev_a != nullptr && slot.dev_b != nullptr) {
        return Status::make_ok();
    }
    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (hipSetDevice(device_id) != hipSuccess) {
        return Status::hip_error("hipSetDevice(sidecar_v6 lora)", "set device failed", __FILE__, __LINE__);
    }
    const std::size_t bytes = host_a.size() * sizeof(bf16_t);
    bf16_t* pa = nullptr;
    bf16_t* pb = nullptr;
    hipError_t e1 = hipMalloc(reinterpret_cast<void**>(&pa), bytes);
    hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(reinterpret_cast<void**>(&pb), bytes) : hipSuccess;
    hipError_t e3 = (e1 == hipSuccess && e2 == hipSuccess)
                        ? hipMemcpy(pa, host_a.data(), bytes, hipMemcpyHostToDevice)
                        : hipSuccess;
    hipError_t e4 = (e1 == hipSuccess && e2 == hipSuccess && e3 == hipSuccess)
                        ? hipMemcpy(pb, host_b.data(), bytes, hipMemcpyHostToDevice)
                        : hipSuccess;
    if (prev_dev >= 0 && prev_dev != device_id) {
        (void)hipSetDevice(prev_dev);
    }
    if (e1 != hipSuccess || e2 != hipSuccess || e3 != hipSuccess || e4 != hipSuccess) {
        if (pa != nullptr) (void)hipFree(pa);
        if (pb != nullptr) (void)hipFree(pb);
        return Status::hip_error("sidecar_v6 lora upload", "hipMalloc/hipMemcpy failed", __FILE__, __LINE__);
    }
    slot.dev_a = pa;
    slot.dev_b = pb;
    return Status::make_ok();
}

SidecarV6LoraBuffer::DeviceCopy SidecarV6LoraBuffer::device_copy(int device_id) const noexcept {
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        return devs_[static_cast<std::size_t>(device_id)];
    }
    for (const auto& s : devs_) {
        if (s.dev_a != nullptr && s.dev_b != nullptr) return s;
    }
    return DeviceCopy{};
}

Status SidecarV6LoraBuffer::shutdown() noexcept {
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& slot = devs_[d];
        if (slot.dev_a == nullptr && slot.dev_b == nullptr) continue;
        (void)hipSetDevice(static_cast<int>(d));
        if (slot.dev_a != nullptr) {
            if (hipFree(slot.dev_a) != hipSuccess) {
                note(Status::hip_error("hipFree(sidecar_v6 lora_a)", "free failed", __FILE__, __LINE__));
            }
            slot.dev_a = nullptr;
        }
        if (slot.dev_b != nullptr) {
            if (hipFree(slot.dev_b) != hipSuccess) {
                note(Status::hip_error("hipFree(sidecar_v6 lora_b)", "free failed", __FILE__, __LINE__));
            }
            slot.dev_b = nullptr;
        }
    }
    if (prev_dev >= 0) {
        (void)hipSetDevice(prev_dev);
    }
    return first;
}

Status SidecarV6Controller::load_weights_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("sidecar_v6: failed to open weights file", __FILE__, __LINE__);
    }
    std::uint32_t magic = 0u;
    std::uint32_t version = 0u;
    std::uint32_t dims[5]{};
    if (!read_pod(ifs, magic) || !read_pod(ifs, version) || !read_pod(ifs, dims)) {
        return Status::invalid_argument("sidecar_v6: truncated weights header", __FILE__, __LINE__);
    }
    if (magic != kSidecarV6WeightsMagic || version != 1u ||
        dims[0] != kSidecarV6MetaDim || dims[1] != kSidecarV6ProjDim ||
        dims[2] != kSidecarV6HidDim || dims[3] != kSidecarV6ConvK ||
        dims[4] != kSidecarV6OutDim) {
        return Status::invalid_argument("sidecar_v6: incompatible weights header", __FILE__, __LINE__);
    }
    SidecarV6Weights w{};
    if (!read_pod(ifs, w.meta_mean) || !read_pod(ifs, w.meta_inv_std) ||
        !read_vec(ifs, w.w_u, kSidecarV6HidDim * kSidecarV6ProjDim) ||
        !read_pod(ifs, w.b_u) || !read_pod(ifs, w.ln_u_g) || !read_pod(ifs, w.ln_u_b) ||
        !read_vec(ifs, w.w_in, kSidecarV6HidDim * kSidecarV6InDim) ||
        !read_pod(ifs, w.b_in) || !read_pod(ifs, w.ln_in_g) || !read_pod(ifs, w.ln_in_b) ||
        !read_vec(ifs, w.w_conv, kSidecarV6HidDim * kSidecarV6HidDim * kSidecarV6ConvK) ||
        !read_pod(ifs, w.b_conv) || !read_pod(ifs, w.ln_c_g) || !read_pod(ifs, w.ln_c_b) ||
        !read_vec(ifs, w.w_out, kSidecarV6OutDim * kSidecarV6HidDim) ||
        !read_pod(ifs, w.b_out)) {
        return Status::invalid_argument("sidecar_v6: truncated weights body", __FILE__, __LINE__);
    }
    w.loaded = true;
    std::lock_guard<std::mutex> lock(mu_);
    weights_ = std::move(w);
    return Status::make_ok();
}

Status SidecarV6Controller::load_loop_lora_files(const std::string& path, const std::vector<int>& device_ids) {
    std::lock_guard<std::mutex> lock(mu_);
    Status st = loop_lora_.load_file(path);
    if (!st.ok()) return st;
    for (int d : device_ids) {
        if (d < 0) continue;
        st = loop_lora_.upload_device(d);
        if (!st.ok()) return st;
    }
    if (cfg_.loop_lora_scale == 0.0f) {
        cfg_.loop_lora_scale = loop_lora_.default_scale;
    }
    update_active_flag_locked();
    return Status::make_ok();
}

Status SidecarV6Controller::load_sleep_lora_files(const std::string& path, const std::vector<int>& device_ids) {
    std::lock_guard<std::mutex> lock(mu_);
    Status st = sleep_lora_.load_file(path);
    if (!st.ok()) return st;
    for (int d : device_ids) {
        if (d < 0) continue;
        st = sleep_lora_.upload_device(d);
        if (!st.ok()) return st;
    }
    if (cfg_.sleep_lora_scale == 0.0f) {
        cfg_.sleep_lora_scale = sleep_lora_.default_scale;
    }
    update_active_flag_locked();
    return Status::make_ok();
}

Status SidecarV6Controller::load_loop_lora_file(const std::string& path, int device_id) {
    std::vector<int> devs;
    if (device_id >= 0) devs.push_back(device_id);
    return load_loop_lora_files(path, devs);
}

Status SidecarV6Controller::load_sleep_lora_file(const std::string& path, int device_id) {
    std::vector<int> devs;
    if (device_id >= 0) devs.push_back(device_id);
    return load_sleep_lora_files(path, devs);
}

void SidecarV6Controller::update_active_flag_locked() {
    const bool has_mod = cfg_.neuromod_auto || cfg_.trace_capture || cfg_.dynamic_loop_auto ||
                         cfg_.surgical_loop_mode || cfg_.autonomous_fsm ||
                         cfg_.kv_mask_span_count > 0u ||
                         cfg_.ach_prompt_bias != 0.0f ||
                         cfg_.global_attn_scale_mult != 1.0f ||
                         cfg_.loop_extra_passes > 0u ||
                         (sleep_lora_.rank > 0u && cfg_.sleep_lora_scale != 0.0f);
    active_flag_.store(has_mod, std::memory_order_release);
    route_flag_.store(has_mod, std::memory_order_release);
}

SidecarV6ControlConfig SidecarV6Controller::config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
}

void SidecarV6Controller::set_config(const SidecarV6ControlConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    cfg_.kv_mask_span_count = std::min(cfg_.kv_mask_span_count, kMuseMcuMaxKvMaskSpans);
    cfg_.loop_extra_passes = std::min(cfg_.loop_extra_passes, kMuseMcuMaxLoopExtraPasses);
    cfg_.global_attn_scale_mult = clampf(cfg_.global_attn_scale_mult, 0.70f, 1.30f);
    cfg_.ach_prompt_bias = clampf(cfg_.ach_prompt_bias, -2.0f, 3.0f);
    cfg_.surgical_margin_th = clampf(cfg_.surgical_margin_th, 0.0f, 10.0f);
    cfg_.surgical_tap_cos_th = clampf(cfg_.surgical_tap_cos_th, -1.0f, 1.0f);
    cfg_.loop_cooldown_steps = std::min(cfg_.loop_cooldown_steps, 1024u);
    cfg_.loop_budget_cutoff = clampf(cfg_.loop_budget_cutoff, 0.05f, 1.0f);
    cfg_.loop_max_extra_passes = std::min(cfg_.loop_max_extra_passes, kMuseMcuMaxLoopExtraPasses);
    active_scale_mult_ = cfg_.global_attn_scale_mult;
    active_ach_bias_ = cfg_.ach_prompt_bias;
    active_loop_extra_passes_ = cfg_.loop_extra_passes;
    if (!cfg_.surgical_loop_mode) {
        next_surgical_loop_passes_ = 0u;
        surgical_cooldown_left_ = 0u;
    }
    update_active_flag_locked();
}

void SidecarV6Controller::set_reasoning_context(
    bool in_thinking, std::uint32_t generated_tokens, std::uint32_t max_new_tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    ctx_valid_ = true;
    ctx_in_thinking_ = in_thinking;
    ctx_generated_tokens_ = generated_tokens;
    ctx_max_new_tokens_ = max_new_tokens;
    if (generated_tokens == 0u) {
        ctx_steps_in_episode_ = 0u;
        surgical_cooldown_left_ = 0u;
        next_surgical_loop_passes_ = 0u;
        active_loop_extra_passes_ = 0u;
    }
}

void SidecarV6Controller::set_neuromod_state(const SidecarV6NeuromodState& st) {
    std::lock_guard<std::mutex> lock(mu_);
    neuro_ = st;
    neuro_.ne = clampf(neuro_.ne, 0.02f, 0.99f);
    neuro_.da = clampf(neuro_.da, 0.02f, 0.99f);
    neuro_.ht5 = clampf(neuro_.ht5, 0.02f, 0.99f);
    neuro_.ach = clampf(neuro_.ach, 0.02f, 0.99f);
    neuro_.cort = clampf(neuro_.cort, 0.01f, 0.99f);
}

void SidecarV6Controller::reset_episode_locked(bool keep_inertia) {
    if (keep_inertia) {
        neuro_.ne = clampf(0.25f + 0.35f * (neuro_.ne - 0.25f), 0.10f, 0.80f);
        neuro_.da = clampf(0.45f + 0.35f * (neuro_.da - 0.45f), 0.10f, 0.85f);
        neuro_.ht5 = clampf(0.45f + 0.45f * (neuro_.ht5 - 0.45f), 0.15f, 0.92f);
        neuro_.ach = clampf(0.35f + 0.45f * (neuro_.ach - 0.35f), 0.15f, 0.92f);
        neuro_.cort = 0.05f;
        neuro_.repeat_streak = 0u;
        neuro_.step_count = 0u;
        neuro_.peak_ne = neuro_.ne;
        neuro_.peak_da = neuro_.da;
    } else {
        neuro_ = SidecarV6NeuromodState{};
    }
    u_sum_.fill(0.0f);
    prev_u_.fill(0.0f);
    for (auto& h : u_hist_) h.fill(0.0f);
    u_count_ = 0u;
    recent_tok_count_ = 0u;
    for (auto& c : conv_ring_) c.fill(0.0f);
    conv_pos_ = 0u;
    last_scores_ = SidecarV6Scores{};
    abstain_after16_sum_ = 0.0;
    abstain_after16_count_ = 0u;
    abstain_after16_max_ = 0.0f;
    ep_rewind_count_ = 0u;
    last_rewind_step_ = 0u;
    ctx_steps_in_episode_ = 0u;
    surgical_cooldown_left_ = 0u;
    next_surgical_loop_passes_ = 0u;
    active_loop_extra_passes_ = 0u;
    anchor_valid_ = false;
    last_action_ = SidecarV6AutonomousAction::Continue;
}

void SidecarV6Controller::capture_anchor_snapshot() {
    std::lock_guard<std::mutex> lock(mu_);
    anchor_valid_ = true;
    anchor_neuro_ = neuro_;
    anchor_scores_ = last_scores_;
    anchor_u_sum_ = u_sum_;
    anchor_prev_u_ = prev_u_;
    anchor_u_hist_ = u_hist_;
    anchor_u_count_ = u_count_;
    anchor_recent_tokens_ = recent_tokens_;
    anchor_recent_tok_count_ = recent_tok_count_;
    anchor_conv_ring_ = conv_ring_;
    anchor_conv_pos_ = conv_pos_;
    anchor_abstain_sum_ = abstain_after16_sum_;
    anchor_abstain_count_ = abstain_after16_count_;
    anchor_abstain_max_ = abstain_after16_max_;
    anchor_surgical_cooldown_ = surgical_cooldown_left_;
    anchor_next_surgical_loop_ = next_surgical_loop_passes_;
}

void SidecarV6Controller::restore_anchor_snapshot() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!anchor_valid_) return;
    neuro_ = anchor_neuro_;
    last_scores_ = anchor_scores_;
    u_sum_ = anchor_u_sum_;
    prev_u_ = anchor_prev_u_;
    u_hist_ = anchor_u_hist_;
    u_count_ = anchor_u_count_;
    recent_tokens_ = anchor_recent_tokens_;
    recent_tok_count_ = anchor_recent_tok_count_;
    conv_ring_ = anchor_conv_ring_;
    conv_pos_ = anchor_conv_pos_;
    abstain_after16_sum_ = anchor_abstain_sum_;
    abstain_after16_count_ = anchor_abstain_count_;
    abstain_after16_max_ = anchor_abstain_max_;
    surgical_cooldown_left_ = anchor_surgical_cooldown_;
    next_surgical_loop_passes_ = anchor_next_surgical_loop_;
}

void SidecarV6Controller::reset_episode(bool keep_inertia) {
    std::lock_guard<std::mutex> lock(mu_);
    reset_episode_locked(keep_inertia);
}

void SidecarV6Controller::reset_all() {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = SidecarV6ControlConfig{};
    reset_episode_locked(false);
    steps_observed_ = 0u;
    loop_extra_steps_ = 0u;
    surgical_loop_fires_ = 0u;
    ctx_valid_ = false;
    ctx_in_thinking_ = false;
    ctx_generated_tokens_ = 0u;
    ctx_max_new_tokens_ = 0u;
    stop_triggers_ = 0u;
    rewind_triggers_ = 0u;
    abstain_triggers_ = 0u;
    ep_rewind_count_ = 0u;
    last_rewind_step_ = 0u;
    last_action_ = SidecarV6AutonomousAction::Continue;
    last_min_margin_ = 0.0f;
    last_top1_val_ = 0.0f;
    last_top2_val_ = 0.0f;
    last_approx_entropy_ = 0.0f;
    last_top1_id_ = 0;
    tap_l2_mid_ = 0.0f;
    tap_l2_deep_ = 0.0f;
    tap_cos_mid_deep_ = 1.0f;
    active_loop_extra_passes_ = 0u;
    active_scale_mult_ = 1.0f;
    active_ach_bias_ = 0.0f;
    trace_.clear();
    update_active_flag_locked();
}

void SidecarV6Controller::apply_feedback(bool passed, bool oracle_error, bool user_correction) {
    std::lock_guard<std::mutex> lock(mu_);
    if (oracle_error || user_correction || !passed) {
        neuro_.error_streak += 1u;
        neuro_.success_streak = 0u;
        neuro_.ach = clampf(neuro_.ach + 0.35f, 0.05f, 0.96f);
        neuro_.ht5 = clampf(neuro_.ht5 + 0.30f, 0.05f, 0.96f);
        neuro_.ne = clampf(neuro_.ne + 0.25f, 0.05f, 0.95f);
        neuro_.da = clampf(neuro_.da - 0.25f, 0.05f, 0.95f);
        neuro_.last_salience = clampf(0.45f + 0.35f * neuro_.peak_ne + (user_correction ? 0.20f : 0.0f), 0.0f, 1.0f);
    } else {
        neuro_.success_streak += 1u;
        neuro_.error_streak = 0u;
        const float struggle = clampf((neuro_.peak_ne - 0.25f) / 0.55f, 0.0f, 1.0f);
        neuro_.da = clampf(neuro_.da + 0.30f, 0.05f, 0.96f);
        neuro_.ne = clampf(neuro_.ne - 0.18f, 0.05f, 0.95f);
        neuro_.ht5 = clampf(0.75f * neuro_.ht5 + 0.25f * 0.45f, 0.05f, 0.95f);
        neuro_.ach = clampf(0.75f * neuro_.ach + 0.25f * 0.35f, 0.05f, 0.95f);
        neuro_.last_salience = clampf(0.25f + 0.50f * struggle + 0.25f * neuro_.da, 0.0f, 1.0f);
    }
}

SidecarV6AppliedParams SidecarV6Controller::resolve_step_params(int device_id) {
    SidecarV6AppliedParams out{};
    if (!fast_active()) return out;
    std::lock_guard<std::mutex> lock(mu_);
    if (loop_lora_.rank > 0u && device_id >= 0 && loop_lora_.device_copy(device_id).dev_a == nullptr) {
        (void)loop_lora_.upload_device(device_id);
    }
    if (sleep_lora_.rank > 0u && device_id >= 0 && sleep_lora_.device_copy(device_id).dev_a == nullptr) {
        (void)sleep_lora_.upload_device(device_id);
    }
    out.ach_prompt_end = cfg_.ach_prompt_end;
    out.kv_mask_span_count = cfg_.kv_mask_span_count;
    out.kv_mask_begin = cfg_.kv_mask_begin;
    out.kv_mask_end = cfg_.kv_mask_end;
    out.tap_telemetry_enabled = (cfg_.enabled || cfg_.trace_capture || cfg_.neuromod_auto || cfg_.surgical_loop_mode) ? 1u : 0u;

    if (cfg_.neuromod_auto) {
        const float sm = clampf(
            1.0f + 0.07f * (neuro_.da - 0.45f) - 0.10f * (neuro_.ne - 0.25f),
            0.88f, 1.08f);
        const float ach_b = clampf(
            cfg_.ach_prompt_bias + 0.85f * std::max(0.0f, neuro_.ach - 0.30f),
            0.0f, 1.25f);
        out.global_attn_scale_mult = sm;
        out.ach_prompt_bias = (cfg_.ach_prompt_end > 0u) ? ach_b : 0.0f;
    } else {
        out.global_attn_scale_mult = cfg_.global_attn_scale_mult;
        out.ach_prompt_bias = cfg_.ach_prompt_bias;
    }

    std::uint32_t loop_passes = cfg_.loop_extra_passes;
    if (cfg_.surgical_loop_mode) {
        const float budget_frac = (ctx_valid_ && ctx_max_new_tokens_ > 0u)
            ? (static_cast<float>(ctx_generated_tokens_) / static_cast<float>(ctx_max_new_tokens_))
            : (static_cast<float>(neuro_.step_count) /
               static_cast<float>(std::max<std::uint32_t>(1u, cfg_.budget_tokens)));
        const bool thinking_ok = (!ctx_valid_) || ctx_in_thinking_;
        const bool budget_ok = (budget_frac <= cfg_.loop_budget_cutoff);
        if (ctx_steps_in_episode_ > 0u && thinking_ok && budget_ok) {
            loop_passes = std::min(next_surgical_loop_passes_, cfg_.loop_max_extra_passes);
        } else {
            loop_passes = 0u;
        }
    } else if (cfg_.dynamic_loop_auto) {
        const float gate = weights_.loaded
            ? last_scores_.loop_depth
            : clampf(0.50f * neuro_.ne + 0.35f * (1.0f - clampf(last_min_margin_ / 4.0f, 0.0f, 1.0f)) +
                         0.25f * std::max(0.0f, 0.90f - tap_cos_mid_deep_),
                     0.0f, 1.0f);
        if (gate >= cfg_.loop_trigger_th + 0.15f) {
            loop_passes = 2u;
        } else if (gate >= cfg_.loop_trigger_th) {
            loop_passes = 1u;
        } else {
            loop_passes = 0u;
        }
    }
    out.loop_extra_passes = std::min(loop_passes, kMuseMcuMaxLoopExtraPasses);
    active_loop_extra_passes_ = out.loop_extra_passes;
    active_scale_mult_ = out.global_attn_scale_mult;
    active_ach_bias_ = out.ach_prompt_bias;

    if (loop_lora_.rank > 0u && device_id >= 0 && loop_lora_.device_copy(device_id).dev_a == nullptr) {
        (void)loop_lora_.upload_device(device_id);
    }
    const auto loop_dc = loop_lora_.device_copy(device_id);
    if (loop_dc.dev_a != nullptr && loop_dc.dev_b != nullptr &&
        loop_lora_.rank > 0u && cfg_.loop_lora_scale != 0.0f) {
        out.loop_lora_a = loop_dc.dev_a;
        out.loop_lora_b = loop_dc.dev_b;
        out.loop_lora_rank = loop_lora_.rank;
        out.loop_lora_slots = loop_lora_.num_slots;
        out.loop_lora_scale = cfg_.loop_lora_scale;
    }
    if (sleep_lora_.rank > 0u && device_id >= 0 && sleep_lora_.device_copy(device_id).dev_a == nullptr) {
        (void)sleep_lora_.upload_device(device_id);
    }
    const auto sleep_dc = sleep_lora_.device_copy(device_id);
    if (sleep_dc.dev_a != nullptr && sleep_dc.dev_b != nullptr &&
        sleep_lora_.rank > 0u && cfg_.sleep_lora_scale != 0.0f) {
        out.sleep_lora_a = sleep_dc.dev_a;
        out.sleep_lora_b = sleep_dc.dev_b;
        out.sleep_lora_rank = sleep_lora_.rank;
        out.sleep_lora_slots = sleep_lora_.num_slots;
        out.sleep_lora_scale = cfg_.sleep_lora_scale;
    }
    return out;
}

SidecarV6Scores SidecarV6Controller::eval_weights(
    const SidecarV6Weights& w,
    const std::array<float, kSidecarV6MetaDim>& meta,
    const std::array<float, kSidecarV6ProjDim>& delta_u,
    std::array<std::array<float, kSidecarV6HidDim>, kSidecarV6ConvK>& conv_ring,
    std::uint32_t& conv_pos) {
    SidecarV6Scores sc{};
    if (!w.loaded) return sc;

    std::array<float, kSidecarV6HidDim> u_h{};
    for (std::uint32_t o = 0u; o < kSidecarV6HidDim; ++o) {
        float acc = w.b_u[o];
        const float* row = &w.w_u[static_cast<std::size_t>(o) * kSidecarV6ProjDim];
        for (std::uint32_t i = 0u; i < kSidecarV6ProjDim; ++i) {
            acc += row[i] * delta_u[i];
        }
        u_h[o] = acc;
    }
    layer_norm_inplace(u_h, w.ln_u_g, w.ln_u_b);
    for (float& v : u_h) v = siluf(v);

    std::array<float, kSidecarV6InDim> cat{};
    for (std::uint32_t i = 0u; i < kSidecarV6MetaDim; ++i) {
        cat[i] = (meta[i] - w.meta_mean[i]) * w.meta_inv_std[i];
    }
    for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) {
        cat[kSidecarV6MetaDim + i] = u_h[i];
    }

    std::array<float, kSidecarV6HidDim> h_in{};
    for (std::uint32_t o = 0u; o < kSidecarV6HidDim; ++o) {
        float acc = w.b_in[o];
        const float* row = &w.w_in[static_cast<std::size_t>(o) * kSidecarV6InDim];
        for (std::uint32_t i = 0u; i < kSidecarV6InDim; ++i) {
            acc += row[i] * cat[i];
        }
        h_in[o] = acc;
    }
    layer_norm_inplace(h_in, w.ln_in_g, w.ln_in_b);
    for (float& v : h_in) v = siluf(v);

    const std::uint32_t slot = conv_pos % kSidecarV6ConvK;
    conv_ring[slot] = h_in;
    conv_pos += 1u;

    std::array<float, kSidecarV6HidDim> h_c{};
    for (std::uint32_t o = 0u; o < kSidecarV6HidDim; ++o) {
        float acc = w.b_conv[o];
        for (std::uint32_t k = 0u; k < kSidecarV6ConvK; ++k) {
            const std::uint32_t ring_idx = (slot + kSidecarV6ConvK - k) % kSidecarV6ConvK;
            const auto& hist = conv_ring[ring_idx];
            const std::size_t base =
                (static_cast<std::size_t>(o) * kSidecarV6HidDim) * kSidecarV6ConvK +
                static_cast<std::size_t>(k);
            for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) {
                acc += w.w_conv[(static_cast<std::size_t>(o) * kSidecarV6HidDim + i) * kSidecarV6ConvK + k] * hist[i];
            }
            (void)base;
        }
        h_c[o] = acc + h_in[o];
    }
    layer_norm_inplace(h_c, w.ln_c_g, w.ln_c_b);
    for (float& v : h_c) v = siluf(v);

    std::array<float, kSidecarV6OutDim> logits{};
    for (std::uint32_t o = 0u; o < kSidecarV6OutDim; ++o) {
        float acc = w.b_out[o];
        const float* row = &w.w_out[static_cast<std::size_t>(o) * kSidecarV6HidDim];
        for (std::uint32_t i = 0u; i < kSidecarV6HidDim; ++i) {
            acc += row[i] * h_c[i];
        }
        logits[o] = acc;
    }
    sc.prm_survive = sigmoidf(logits[0]);
    sc.fork_risk = sigmoidf(logits[1]);
    sc.stop = sigmoidf(logits[2]);
    sc.abstain = sigmoidf(logits[3]);
    sc.loop_depth = sigmoidf(logits[4]);
    sc.ne_drive = sigmoidf(logits[5]);
    return sc;
}

void SidecarV6Controller::on_step_completed(const MuseMcuControlState& ctrl) {
    if (!fast_active()) return;
    if (ctrl.last_top1_val == 0.0f && ctrl.last_top2_val == 0.0f && ctrl.last_top1_id == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    steps_observed_ += 1u;
    ctx_steps_in_episode_ += 1u;
    if (active_loop_extra_passes_ > 0u) {
        loop_extra_steps_ += 1u;
    }
    if (cfg_.surgical_loop_mode) {
        if (active_loop_extra_passes_ > 0u) {
            surgical_loop_fires_ += 1u;
            surgical_cooldown_left_ = cfg_.loop_cooldown_steps;
        } else if (surgical_cooldown_left_ > 0u) {
            surgical_cooldown_left_ -= 1u;
        }
        const float step_margin = clampf(ctrl.last_min_margin, 0.0f, 20.0f);
        if (surgical_cooldown_left_ == 0u &&
            cfg_.loop_max_extra_passes > 0u &&
            step_margin <= cfg_.surgical_margin_th &&
            ctrl.tap_cos_mid_deep <= cfg_.surgical_tap_cos_th) {
            next_surgical_loop_passes_ =
                std::min(cfg_.loop_max_extra_passes, kMuseMcuMaxLoopExtraPasses);
        } else {
            next_surgical_loop_passes_ = 0u;
        }
    }
    last_min_margin_ = ctrl.last_min_margin;
    last_top1_val_ = ctrl.last_top1_val;
    last_top2_val_ = ctrl.last_top2_val;
    last_approx_entropy_ = ctrl.last_approx_entropy;
    last_top1_id_ = ctrl.last_top1_id;
    tap_l2_mid_ = ctrl.tap_l2_mid;
    tap_l2_deep_ = ctrl.tap_l2_deep;
    tap_cos_mid_deep_ = ctrl.tap_cos_mid_deep;

    std::array<float, kSidecarV6ProjDim> u_cur{};
    float norm_sq = 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6ProjDim; ++i) {
        u_cur[i] = ctrl.tap_proj_deep[i];
        norm_sq += u_cur[i] * u_cur[i];
    }
    const float inv_n = (norm_sq > 1e-8f) ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6ProjDim; ++i) {
        u_cur[i] *= inv_n;
    }

    const float prev_cos = (u_count_ > 0u) ? cosine_sim_64(u_cur, prev_u_) : 1.0f;
    const float h3_cos = (u_count_ >= 3u) ? cosine_sim_64(u_cur, u_hist_[(u_count_ - 3u) & 3u]) : prev_cos;
    u_count_ += 1u;
    const float inv_cnt = 1.0f / static_cast<float>(u_count_);
    std::array<float, kSidecarV6ProjDim> delta_u{};
    float delta_norm_sq = 0.0f;
    for (std::uint32_t i = 0u; i < kSidecarV6ProjDim; ++i) {
        u_sum_[i] += u_cur[i];
        delta_u[i] = u_cur[i] - u_sum_[i] * inv_cnt;
        delta_norm_sq += delta_u[i] * delta_u[i];
    }
    prev_u_ = u_cur;
    u_hist_[u_count_ & 3u] = u_cur;

    bool rep_hit = false;
    const std::uint32_t check_n = std::min<std::uint32_t>(recent_tok_count_, 64u);
    if (check_n >= 4u) {
        const std::int32_t t0 = recent_tokens_[(recent_tok_count_ - 1u) & 63u];
        const std::int32_t t1 = recent_tokens_[(recent_tok_count_ - 2u) & 63u];
        const std::int32_t t2 = recent_tokens_[(recent_tok_count_ - 3u) & 63u];
        for (std::uint32_t k = 4u; k + 2u < check_n; ++k) {
            const std::uint32_t idx = (recent_tok_count_ - 1u - k) & 63u;
            if (recent_tokens_[idx] == ctrl.last_top1_id &&
                recent_tokens_[(idx + 63u) & 63u] == t0 &&
                recent_tokens_[(idx + 62u) & 63u] == t1 &&
                recent_tokens_[(idx + 61u) & 63u] == t2) {
                rep_hit = true;
                break;
            }
        }
    }
    recent_tokens_[recent_tok_count_ & 63u] = ctrl.last_top1_id;
    recent_tok_count_ += 1u;
    if (rep_hit) {
        neuro_.repeat_streak = std::min<std::uint32_t>(20u, neuro_.repeat_streak + 1u);
    } else if (neuro_.repeat_streak > 0u) {
        neuro_.repeat_streak -= 1u;
    }

    neuro_.step_count += 1u;
    const float budget = static_cast<float>(std::max<std::uint32_t>(1u, cfg_.budget_tokens));
    const float budget_frac = clampf(static_cast<float>(neuro_.step_count) / budget, 0.0f, 1.5f);
    const float repeat_rate = clampf(static_cast<float>(neuro_.repeat_streak) / 6.0f, 0.0f, 1.0f);
    const float ent = clampf(ctrl.last_approx_entropy, 0.0f, 6.0f);
    const float margin = clampf(ctrl.last_min_margin, 0.0f, 20.0f);

    const float rpe = (neuro_.ema_entropy - ent) * 0.35f + (margin - neuro_.ema_margin) * 0.06f;
    neuro_.ema_entropy = 0.90f * neuro_.ema_entropy + 0.10f * ent;
    neuro_.ema_margin = 0.90f * neuro_.ema_margin + 0.10f * margin;

    const float u_high = clampf((ent - 0.50f) / 1.80f, 0.0f, 1.0f);
    const float mid_div = clampf((0.95f - ctrl.tap_cos_mid_deep) * 2.5f, 0.0f, 1.0f);
    const float ne_t = 0.20f + 0.55f * repeat_rate + 0.22f * u_high + 0.18f * mid_div - 0.25f * neuro_.cort;
    const float da_t = 0.45f + clampf(rpe, -0.35f, 0.45f) - 0.30f * repeat_rate;
    const float ach_t = 0.30f + 0.40f * u_high + 0.20f * clampf(budget_frac * 1.4f, 0.0f, 1.0f) + 0.18f * repeat_rate;
    const float ht5_t = 0.45f + 0.30f * u_high + 0.15f * mid_div - 0.50f * neuro_.cort;
    const float cort_t = (budget_frac < 0.60f)
        ? 0.04f
        : clampf(std::pow((budget_frac - 0.60f) / 0.35f, 1.5f), 0.04f, 1.0f);

    neuro_.ne = clampf(0.84f * neuro_.ne + 0.16f * ne_t, 0.05f, 0.98f);
    neuro_.da = clampf(0.86f * neuro_.da + 0.14f * da_t, 0.05f, 0.98f);
    neuro_.ach = clampf(0.88f * neuro_.ach + 0.12f * ach_t, 0.05f, 0.98f);
    neuro_.ht5 = clampf(0.90f * neuro_.ht5 + 0.10f * ht5_t, 0.05f, 0.98f);
    neuro_.cort = clampf(0.80f * neuro_.cort + 0.20f * cort_t, 0.02f, 0.99f);
    neuro_.peak_ne = std::max(neuro_.peak_ne, neuro_.ne);
    neuro_.peak_da = std::max(neuro_.peak_da, neuro_.da);

    const float rel_l2 = (ctrl.tap_l2_mid > 1e-6f) ? (ctrl.tap_l2_deep / ctrl.tap_l2_mid) : 1.0f;
    std::array<float, kSidecarV6MetaDim> meta{
        budget_frac,
        ent,
        neuro_.ema_entropy,
        margin,
        neuro_.ema_margin,
        ctrl.tap_cos_mid_deep,
        clampf(rel_l2, 0.0f, 5.0f),
        prev_cos,
        h3_cos,
        std::sqrt(delta_norm_sq),
        repeat_rate,
        neuro_.ne,
        neuro_.da,
        neuro_.ht5,
        neuro_.ach,
        neuro_.cort,
    };

    if (weights_.loaded) {
        last_scores_ = eval_weights(weights_, meta, delta_u, conv_ring_, conv_pos_);
        if (cfg_.neuromod_auto) {
            neuro_.ne = clampf(0.85f * neuro_.ne + 0.15f * last_scores_.ne_drive, 0.05f, 0.98f);
        }
    } else {
        last_scores_.prm_survive = clampf(0.55f + 0.35f * (neuro_.da - neuro_.ne) - 0.25f * repeat_rate, 0.0f, 1.0f);
        last_scores_.fork_risk = clampf(0.50f * neuro_.ne + 0.35f * u_high + 0.25f * mid_div, 0.0f, 1.0f);
        last_scores_.stop = clampf(0.65f * neuro_.cort + 0.35f * repeat_rate, 0.0f, 1.0f);
        last_scores_.abstain = clampf(0.45f * u_high + 0.35f * mid_div - 0.30f * clampf(margin / 4.0f, 0.0f, 1.0f), 0.0f, 1.0f);
        last_scores_.loop_depth = clampf(0.45f * neuro_.ne + 0.35f * u_high + 0.25f * mid_div, 0.0f, 1.0f);
        last_scores_.ne_drive = neuro_.ne;
    }

    if (neuro_.step_count >= 16u) {
        abstain_after16_sum_ += static_cast<double>(last_scores_.abstain);
        abstain_after16_count_ += 1u;
        abstain_after16_max_ = std::max(abstain_after16_max_, last_scores_.abstain);
    }

    if (cfg_.trace_capture && trace_.size() < 4096u) {
        SidecarV6TraceRow row{};
        row.step = neuro_.step_count;
        row.token_id = ctrl.last_top1_id;
        row.margin = margin;
        row.entropy = ent;
        row.tap_cos_mid_deep = ctrl.tap_cos_mid_deep;
        row.tap_l2_mid = ctrl.tap_l2_mid;
        row.tap_l2_deep = ctrl.tap_l2_deep;
        row.meta = meta;
        row.delta_u = delta_u;
        row.neuromod = neuro_;
        row.scores = last_scores_;
        trace_.push_back(row);
    }
}

SidecarV6StepDecision SidecarV6Controller::evaluate_autonomous_decision(bool in_thinking) {
    std::lock_guard<std::mutex> lock(mu_);
    SidecarV6StepDecision dec{};
    dec.recommended_loop_passes = active_loop_extra_passes_;
    dec.stop_triggers = stop_triggers_;
    dec.rewind_triggers = rewind_triggers_;
    dec.abstain_triggers = abstain_triggers_;
    if (!cfg_.autonomous_fsm) {
        last_action_ = SidecarV6AutonomousAction::Continue;
        return dec;
    }

    const float abstain_mean = (abstain_after16_count_ > 0u)
        ? static_cast<float>(abstain_after16_sum_ / static_cast<double>(abstain_after16_count_))
        : 0.0f;
    if (abstain_after16_count_ > 0u && abstain_mean >= cfg_.abstain_trigger_th) {
        dec.action = SidecarV6AutonomousAction::FlagAbstain;
        dec.confidence = abstain_mean;
        abstain_triggers_ += 1u;
        dec.abstain_triggers = abstain_triggers_;
        last_action_ = dec.action;
        return dec;
    }

    if (in_thinking && neuro_.step_count >= cfg_.min_think_steps_for_stop) {
        const bool stop_by_score = (last_scores_.stop >= cfg_.stop_trigger_th);
        const bool stop_by_loop_fatigue = (neuro_.cort >= 0.85f && neuro_.repeat_streak >= 3u);
        if (stop_by_score || stop_by_loop_fatigue) {
            dec.action = SidecarV6AutonomousAction::ForceStopThinking;
            dec.confidence = stop_by_score ? last_scores_.stop : neuro_.cort;
            stop_triggers_ += 1u;
            dec.stop_triggers = stop_triggers_;
            last_action_ = dec.action;
            return dec;
        }
    }

    if (!cfg_.harness_guard && in_thinking &&
        ep_rewind_count_ < cfg_.max_rewind_events &&
        neuro_.step_count >= 32u &&
        (neuro_.step_count - last_rewind_step_) >= 48u &&
        last_scores_.fork_risk >= cfg_.fork_trigger_th &&
        last_scores_.prm_survive < 0.45f) {
        dec.action = SidecarV6AutonomousAction::RequestRewindFork;
        dec.confidence = last_scores_.fork_risk;
        ep_rewind_count_ += 1u;
        last_rewind_step_ = neuro_.step_count;
        rewind_triggers_ += 1u;
        dec.rewind_triggers = rewind_triggers_;
        last_action_ = dec.action;
        return dec;
    }

    last_action_ = SidecarV6AutonomousAction::Continue;
    return dec;
}

SidecarV6Snapshot SidecarV6Controller::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    SidecarV6Snapshot s{};
    s.enabled = cfg_.enabled;
    s.surgical_loop_mode = cfg_.surgical_loop_mode;
    s.autonomous_fsm = cfg_.autonomous_fsm;
    s.harness_guard = cfg_.harness_guard;
    s.weights_loaded = weights_.loaded;
    s.loop_lora_loaded = (loop_lora_.rank > 0u);
    s.sleep_lora_loaded = (sleep_lora_.rank > 0u);
    s.steps_observed = steps_observed_;
    s.loop_extra_steps = loop_extra_steps_;
    s.surgical_loop_fires = surgical_loop_fires_;
    s.stop_triggers = stop_triggers_;
    s.rewind_triggers = rewind_triggers_;
    s.abstain_triggers = abstain_triggers_;
    s.last_action = last_action_;
    s.last_min_margin = last_min_margin_;
    s.last_top1_val = last_top1_val_;
    s.last_top2_val = last_top2_val_;
    s.last_approx_entropy = last_approx_entropy_;
    s.last_top1_id = last_top1_id_;
    s.tap_l2_mid = tap_l2_mid_;
    s.tap_l2_deep = tap_l2_deep_;
    s.tap_cos_mid_deep = tap_cos_mid_deep_;
    s.active_loop_extra_passes = active_loop_extra_passes_;
    s.active_global_attn_scale_mult = active_scale_mult_;
    s.active_ach_prompt_bias = active_ach_bias_;
    s.neuromod = neuro_;
    s.scores = last_scores_;
    s.abstain_after16_mean = (abstain_after16_count_ > 0u)
        ? static_cast<float>(abstain_after16_sum_ / static_cast<double>(abstain_after16_count_))
        : 0.0f;
    s.abstain_after16_max = abstain_after16_max_;
    s.trace_size = trace_.size();
    return s;
}

std::vector<SidecarV6TraceRow> SidecarV6Controller::drain_trace() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SidecarV6TraceRow> out;
    out.swap(trace_);
    return out;
}

Status SidecarV6Controller::shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    Status first = Status::make_ok();
    auto note = [&](Status s) {
        if (!s.ok() && first.ok()) first = s;
    };
    note(loop_lora_.shutdown());
    note(sleep_lora_.shutdown());
    cfg_ = SidecarV6ControlConfig{};
    update_active_flag_locked();
    return first;
}

SidecarV6Controller& global_muse_sidecar_v6() noexcept {
    static SidecarV6Controller instance;
    return instance;
}

}
