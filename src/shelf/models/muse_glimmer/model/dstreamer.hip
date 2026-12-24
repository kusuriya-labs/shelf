#include <shelf/models/muse_glimmer/dstreamer.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace shelf::muse_glimmer {
namespace {

constexpr const char kSfdsMagic[8] = {'S', 'F', 'D', 'S', '0', '0', '0', '1'};

Status parse_sfds_file(
    const std::string& path,
    DStreamerHeader& out_hdr,
    std::vector<bf16_t>& out_pos,
    std::vector<bf16_t>& out_ca,
    std::vector<bf16_t>& out_cb,
    std::vector<bf16_t>& out_la,
    std::vector<bf16_t>& out_lb) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("dstreamer: failed to open file", __FILE__, __LINE__);
    }
    DStreamerHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return Status::invalid_argument("dstreamer: truncated header", __FILE__, __LINE__);
    }
    if (std::memcmp(hdr.magic, kSfdsMagic, 8u) != 0 || hdr.version != 1u ||
        hdr.hidden_size == 0u || hdr.hidden_size > 16384u ||
        hdr.num_layers == 0u || hdr.num_layers > kDStreamerMaxLayers ||
        hdr.max_draft_tokens == 0u || hdr.max_draft_tokens > kDStreamerMaxDrafts ||
        hdr.lora_rank == 0u || hdr.lora_rank > kDStreamerMaxRank ||
        hdr.cond_rank == 0u || hdr.cond_rank > kDStreamerMaxRank ||
        !std::isfinite(hdr.default_alpha)) {
        return Status::invalid_argument("dstreamer: invalid header values", __FILE__, __LINE__);
    }
    const std::size_t pos_elems = static_cast<std::size_t>(hdr.max_draft_tokens) * hdr.hidden_size;
    const std::size_t cond_elems = static_cast<std::size_t>(hdr.cond_rank) * hdr.hidden_size;
    const std::size_t lora_elems =
        static_cast<std::size_t>(hdr.num_layers) * 2u * hdr.lora_rank * hdr.hidden_size;
    std::vector<bf16_t> pos(pos_elems), ca(cond_elems), cb(cond_elems), la(lora_elems), lb(lora_elems);
    auto read_v = [&](std::vector<bf16_t>& v) {
        return static_cast<bool>(ifs.read(
            reinterpret_cast<char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(bf16_t))));
    };
    if (!read_v(pos) || !read_v(ca) || !read_v(cb) || !read_v(la) || !read_v(lb)) {
        return Status::invalid_argument("dstreamer: truncated payload", __FILE__, __LINE__);
    }
    out_hdr = hdr;
    out_pos = std::move(pos);
    out_ca = std::move(ca);
    out_cb = std::move(cb);
    out_la = std::move(la);
    out_lb = std::move(lb);
    return Status::make_ok();
}

}

void MuseDStreamerController::update_active_locked() noexcept {
    const bool act = cfg_.enabled && loaded_ && num_layers_ > 0u &&
                     max_draft_tokens_ > 0u && cfg_.draft_tokens > 0u;
    active_flag_.store(act, std::memory_order_release);
}

Status MuseDStreamerController::upload_device_locked(int device_id) {
    if (!loaded_ || device_id < 0 ||
        static_cast<std::size_t>(device_id) >= kDStreamerMaxDevices) {
        return Status::invalid_argument("dstreamer: invalid device_id", __FILE__, __LINE__);
    }
    auto& slot = devs_[static_cast<std::size_t>(device_id)];
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    if (hipSetDevice(device_id) != hipSuccess) {
        return Status::hip_error("hipSetDevice(dstreamer)", "set device failed", __FILE__, __LINE__);
    }
    const bool same_shape = (slot.pos_emb != nullptr && slot.cond_a != nullptr &&
                             slot.cond_b != nullptr && slot.lora_a != nullptr &&
                             slot.lora_b != nullptr && slot.anchor_hidden != nullptr &&
                             slot.alloc_hidden == hidden_size_ &&
                             slot.alloc_layers == num_layers_ &&
                             slot.alloc_drafts == max_draft_tokens_ &&
                             slot.alloc_lora_rank == lora_rank_ &&
                             slot.alloc_cond_rank == cond_rank_);
    const std::size_t pos_b = host_pos_emb_.size() * sizeof(bf16_t);
    const std::size_t cond_b = host_cond_a_.size() * sizeof(bf16_t);
    const std::size_t lora_b = host_lora_a_.size() * sizeof(bf16_t);
    const std::size_t anch_b =
        static_cast<std::size_t>(kDStreamerMaxSlots) * hidden_size_ * sizeof(bf16_t);

    auto free_slot = [&]() {
        if (slot.pos_emb != nullptr) { (void)hipFree(slot.pos_emb); slot.pos_emb = nullptr; }
        if (slot.cond_a != nullptr) { (void)hipFree(slot.cond_a); slot.cond_a = nullptr; }
        if (slot.cond_b != nullptr) { (void)hipFree(slot.cond_b); slot.cond_b = nullptr; }
        if (slot.lora_a != nullptr) { (void)hipFree(slot.lora_a); slot.lora_a = nullptr; }
        if (slot.lora_b != nullptr) { (void)hipFree(slot.lora_b); slot.lora_b = nullptr; }
        if (slot.anchor_hidden != nullptr) { (void)hipFree(slot.anchor_hidden); slot.anchor_hidden = nullptr; }
        slot.alloc_hidden = 0u;
        slot.alloc_layers = 0u;
        slot.alloc_drafts = 0u;
        slot.alloc_lora_rank = 0u;
        slot.alloc_cond_rank = 0u;
    };

    hipError_t err = hipSuccess;
    if (!same_shape) {
        free_slot();
        err = hipMalloc(reinterpret_cast<void**>(&slot.pos_emb), pos_b);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.cond_a), cond_b);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.cond_b), cond_b);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.lora_a), lora_b);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.lora_b), lora_b);
        if (err == hipSuccess) err = hipMalloc(reinterpret_cast<void**>(&slot.anchor_hidden), anch_b);
        if (err == hipSuccess) err = hipMemset(slot.anchor_hidden, 0, anch_b);
        if (err != hipSuccess) {
            free_slot();
            if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
            return Status::hip_error("hipMalloc(dstreamer)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        slot.alloc_hidden = hidden_size_;
        slot.alloc_layers = num_layers_;
        slot.alloc_drafts = max_draft_tokens_;
        slot.alloc_lora_rank = lora_rank_;
        slot.alloc_cond_rank = cond_rank_;
    }

    err = hipMemcpy(slot.pos_emb, host_pos_emb_.data(), pos_b, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.cond_a, host_cond_a_.data(), cond_b, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.cond_b, host_cond_b_.data(), cond_b, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.lora_a, host_lora_a_.data(), lora_b, hipMemcpyHostToDevice);
    if (err == hipSuccess) err = hipMemcpy(slot.lora_b, host_lora_b_.data(), lora_b, hipMemcpyHostToDevice);
    if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    if (err != hipSuccess) {
        return Status::hip_error("hipMemcpy(dstreamer)", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseDStreamerController::load_file_cpu_only(const std::string& path) {
    DStreamerHeader hdr{};
    std::vector<bf16_t> pos, ca, cb, la, lb;
    const Status st = parse_sfds_file(path, hdr, pos, ca, cb, la, lb);
    if (!st.ok()) return st;
    std::lock_guard<std::mutex> lock(mu_);
    hidden_size_ = hdr.hidden_size;
    num_layers_ = hdr.num_layers;
    max_draft_tokens_ = hdr.max_draft_tokens;
    lora_rank_ = hdr.lora_rank;
    cond_rank_ = hdr.cond_rank;
    mask_token_id_ = hdr.mask_token_id;
    default_alpha_ = hdr.default_alpha;
    if (cfg_.alpha == 1.0f && hdr.default_alpha != 0.0f) cfg_.alpha = hdr.default_alpha;
    cfg_.draft_tokens = std::clamp(cfg_.draft_tokens, 1u, max_draft_tokens_);
    host_pos_emb_ = std::move(pos);
    host_cond_a_ = std::move(ca);
    host_cond_b_ = std::move(cb);
    host_lora_a_ = std::move(la);
    host_lora_b_ = std::move(lb);
    loaded_ = true;
    update_active_locked();
    return Status::make_ok();
}

Status MuseDStreamerController::load_file(
    const std::string& path,
    const std::vector<int>& device_ids) {
    DStreamerHeader hdr{};
    std::vector<bf16_t> pos, ca, cb, la, lb;
    const Status st = parse_sfds_file(path, hdr, pos, ca, cb, la, lb);
    if (!st.ok()) return st;
    std::lock_guard<std::mutex> lock(mu_);
    hidden_size_ = hdr.hidden_size;
    num_layers_ = hdr.num_layers;
    max_draft_tokens_ = hdr.max_draft_tokens;
    lora_rank_ = hdr.lora_rank;
    cond_rank_ = hdr.cond_rank;
    mask_token_id_ = hdr.mask_token_id;
    default_alpha_ = hdr.default_alpha;
    if (cfg_.alpha == 1.0f && hdr.default_alpha != 0.0f) cfg_.alpha = hdr.default_alpha;
    cfg_.draft_tokens = std::clamp(cfg_.draft_tokens, 1u, max_draft_tokens_);
    host_pos_emb_ = std::move(pos);
    host_cond_a_ = std::move(ca);
    host_cond_b_ = std::move(cb);
    host_lora_a_ = std::move(la);
    host_lora_b_ = std::move(lb);
    loaded_ = true;
    for (int d : device_ids) {
        if (d < 0) continue;
        const Status ust = upload_device_locked(d);
        if (!ust.ok()) return ust;
    }
    update_active_locked();
    return Status::make_ok();
}

void MuseDStreamerController::set_config(const DStreamerConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    const std::uint32_t cap = loaded_ ? max_draft_tokens_ : kDStreamerMaxDrafts;
    cfg_.draft_tokens = std::clamp(cfg_.draft_tokens, 1u, cap);
    if (!std::isfinite(cfg_.alpha)) cfg_.alpha = 1.0f;
    cfg_.alpha = std::clamp(cfg_.alpha, -4.0f, 4.0f);
    update_active_locked();
}

DStreamerConfig MuseDStreamerController::config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
}

DStreamerDeviceView MuseDStreamerController::device_view(int device_id) {
    std::lock_guard<std::mutex> lock(mu_);
    DStreamerDeviceView v{};
    if (!loaded_ || device_id < 0 ||
        static_cast<std::size_t>(device_id) >= kDStreamerMaxDevices) {
        return v;
    }
    auto& slot = devs_[static_cast<std::size_t>(device_id)];
    if (slot.pos_emb == nullptr) {
        if (!upload_device_locked(device_id).ok()) return v;
    }
    v.pos_emb = slot.pos_emb;
    v.cond_a = slot.cond_a;
    v.cond_b = slot.cond_b;
    v.lora_a = slot.lora_a;
    v.lora_b = slot.lora_b;
    v.anchor_hidden = slot.anchor_hidden;
    v.num_layers = num_layers_;
    v.max_draft_tokens = max_draft_tokens_;
    v.lora_rank = lora_rank_;
    v.cond_rank = cond_rank_;
    v.mask_token_id = mask_token_id_;
    v.alpha = cfg_.alpha;
    return v;
}

DStreamerStats MuseDStreamerController::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    DStreamerStats s{};
    s.loaded = loaded_;
    s.active = active_flag_.load(std::memory_order_acquire);
    s.hidden_size = hidden_size_;
    s.num_layers = num_layers_;
    s.max_draft_tokens = max_draft_tokens_;
    s.draft_tokens = cfg_.draft_tokens;
    s.lora_rank = lora_rank_;
    s.cond_rank = cond_rank_;
    s.alpha = cfg_.alpha;
    s.rounds = rounds_;
    s.proposed_tokens = proposed_tokens_;
    s.accepted_tokens = accepted_tokens_;
    s.total_draft_ms = total_draft_ms_;
    s.total_verify_ms = total_verify_ms_;
    return s;
}

void MuseDStreamerController::record_round_stats(
    std::uint32_t proposed,
    std::uint32_t accepted,
    double draft_ms,
    double verify_ms) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    rounds_ += 1u;
    proposed_tokens_ += proposed;
    accepted_tokens_ += accepted;
    total_draft_ms_ += draft_ms;
    total_verify_ms_ += verify_ms;
}

void MuseDStreamerController::reset_stats() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    rounds_ = 0u;
    proposed_tokens_ = 0u;
    accepted_tokens_ = 0u;
    total_draft_ms_ = 0.0;
    total_verify_ms_ = 0.0;
}

Status MuseDStreamerController::shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    Status first = Status::make_ok();
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    auto free_p = [&](bf16_t*& p, const char* tag) {
        if (p != nullptr) {
            if (hipFree(p) != hipSuccess && first.ok()) {
                first = Status::hip_error(tag, "free failed", __FILE__, __LINE__);
            }
            p = nullptr;
        }
    };
    for (std::size_t d = 0u; d < kDStreamerMaxDevices; ++d) {
        auto& slot = devs_[d];
        if (slot.pos_emb == nullptr && slot.cond_a == nullptr && slot.cond_b == nullptr &&
            slot.lora_a == nullptr && slot.lora_b == nullptr && slot.anchor_hidden == nullptr) {
            continue;
        }
        (void)hipSetDevice(static_cast<int>(d));
        free_p(slot.pos_emb, "hipFree(dstreamer pos_emb)");
        free_p(slot.cond_a, "hipFree(dstreamer cond_a)");
        free_p(slot.cond_b, "hipFree(dstreamer cond_b)");
        free_p(slot.lora_a, "hipFree(dstreamer lora_a)");
        free_p(slot.lora_b, "hipFree(dstreamer lora_b)");
        free_p(slot.anchor_hidden, "hipFree(dstreamer anchor_hidden)");
        slot.alloc_hidden = 0u;
        slot.alloc_layers = 0u;
        slot.alloc_drafts = 0u;
        slot.alloc_lora_rank = 0u;
        slot.alloc_cond_rank = 0u;
    }
    if (have_prev && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    loaded_ = false;
    hidden_size_ = 0u;
    num_layers_ = 0u;
    max_draft_tokens_ = 0u;
    lora_rank_ = 0u;
    cond_rank_ = 0u;
    cfg_ = DStreamerConfig{};
    host_pos_emb_.clear();
    host_cond_a_.clear();
    host_cond_b_.clear();
    host_lora_a_.clear();
    host_lora_b_.clear();
    update_active_locked();
    return first;
}

MuseDStreamerController& global_muse_dstreamer() noexcept {
    static MuseDStreamerController instance;
    return instance;
}

}
