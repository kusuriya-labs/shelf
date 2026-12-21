#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/kernels/arch/ple/ple_gather.h>

#include <algorithm>
#include <utility>

namespace shelf {
namespace qwen_backbone {

std::shared_ptr<PleInputRuntime> PleInputRuntime::create(
    std::shared_ptr<const PleTable> table, std::uint32_t hidden) {
    if (table == nullptr || hidden == 0u) return nullptr;
    return std::shared_ptr<PleInputRuntime>(
        new PleInputRuntime(std::move(table), hidden));
}

void PleInputRuntime::reset_sequence(std::uint32_t slot) {
    history_.erase(slot);
}

Status PleInputRuntime::seed(std::uint32_t slot,
                             std::span<const std::int32_t> tokens) {
    if (table_ == nullptr) {
        return Status::invalid_state("PLE input runtime is empty", __FILE__, __LINE__);
    }
    std::vector<std::int32_t>& history = history_[slot];
    history.assign(tokens.begin(), tokens.end());
    return Status::make_ok();
}

bool PleInputRuntime::copy_history_tail(std::uint32_t slot, std::uint32_t position,
                                        std::int32_t* out, std::uint32_t max_len,
                                        std::uint32_t& out_len) const noexcept {
    out_len = 0u;
    if (table_ == nullptr || out == nullptr) return false;
    auto it = history_.find(slot);
    if (it == history_.end()) {
        return position == 0u;
    }
    const auto& history = it->second;
    if (history.size() < position) return false;
    const std::uint32_t want = std::min<std::uint32_t>(
        std::min<std::uint32_t>(position, table_->history_tokens()), max_len);
    for (std::uint32_t i = 0u; i < want; ++i) {
        out[i] = history[position - want + i];
    }
    out_len = want;
    return true;
}

void PleInputRuntime::advance_history(std::uint32_t slot, std::uint32_t base_position,
                                      std::span<const std::int32_t> tokens) {
    auto& history = history_[slot];
    if (base_position == 0u && !history.empty()) history.clear();
    if (history.size() > base_position) history.resize(base_position);
    if (history.size() == base_position) {
        history.insert(history.end(), tokens.begin(), tokens.end());
    }
}

Status PleInputRuntime::prepare(const ::shelf::scheduling::ScheduledBatch& batch,
                                std::vector<bf16_t>& out) {
    if (table_ == nullptr || batch.num_requests > batch.requests.size() ||
        batch.token_ids == nullptr || batch.num_requests == 0u) {
        return Status::invalid_argument("PLE input batch is empty", __FILE__, __LINE__);
    }
    if (batch.token_ids_location != ::shelf::scheduling::TokenIdsLocation::Host) {
        return Status::unsupported(
            "the PLE input gather needs host token ids", __FILE__, __LINE__);
    }
    out.resize(static_cast<std::size_t>(batch.num_tokens) * hidden_);
    std::uint32_t row_offset = 0;
    for (std::uint32_t i = 0; i < batch.num_requests; ++i) {
        const auto& request = batch.requests[i];
        if (request.sequence == nullptr) {
            return Status::invalid_argument("PLE request has no sequence", __FILE__,
                                            __LINE__);
        }
        const std::uint32_t slot = request.sequence->slot;
        const std::uint32_t position = request.sequence->position;
        auto& history = history_[slot];
        if (position == 0u && !history.empty()) history.clear();
        if (history.size() > position) history.resize(position);
        if (history.size() < position) {
            return Status::invalid_state(
                "PLE token history does not cover the request prefix", __FILE__,
                __LINE__);
        }
        if (request.token_begin > batch.num_tokens ||
            request.num_tokens > batch.num_tokens - request.token_begin ||
            request.num_tokens > batch.num_tokens - row_offset) {
            return Status::invalid_argument("PLE token range exceeds the batch", __FILE__,
                                            __LINE__);
        }
        const std::size_t count = request.num_tokens;
        const std::span<const std::int32_t> tokens(
            batch.token_ids + request.token_begin, count);
        const std::span<bf16_t> dst_slice(
            out.data() + static_cast<std::size_t>(row_offset) * hidden_,
            count * hidden_);
        Status gathered = table_->gather_bf16_batch_into(history, tokens, dst_slice);
        if (!gathered.ok()) return gathered;
        history.insert(history.end(), tokens.begin(), tokens.end());
        row_offset += request.num_tokens;
    }
    if (row_offset != batch.num_tokens) {
        return Status::invalid_state("PLE input row count mismatch", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status PleInputRuntime::prepare_row_ids(
    const ::shelf::scheduling::ScheduledBatch& batch,
    std::uint64_t* out_row_ids,
    std::size_t capacity) {
    if (table_ == nullptr || batch.num_requests > batch.requests.size() ||
        batch.token_ids == nullptr || batch.num_requests == 0u ||
        out_row_ids == nullptr) {
        return Status::invalid_argument("PLE input batch is empty", __FILE__, __LINE__);
    }
    if (batch.token_ids_location != ::shelf::scheduling::TokenIdsLocation::Host) {
        return Status::unsupported(
            "the PLE input gather needs host token ids", __FILE__, __LINE__);
    }
    const std::size_t head_count = table_->head_count();
    const std::size_t required = static_cast<std::size_t>(batch.num_tokens) * head_count;
    if (head_count == 0u || capacity < required) {
        return Status::invalid_argument("PLE row id buffer is too small", __FILE__, __LINE__);
    }
    std::uint32_t row_offset = 0;
    for (std::uint32_t i = 0; i < batch.num_requests; ++i) {
        const auto& request = batch.requests[i];
        if (request.sequence == nullptr) {
            return Status::invalid_argument("PLE request has no sequence", __FILE__,
                                            __LINE__);
        }
        const std::uint32_t slot = request.sequence->slot;
        const std::uint32_t position = request.sequence->position;
        auto& history = history_[slot];
        if (position == 0u && !history.empty()) history.clear();
        if (history.size() > position) history.resize(position);
        if (history.size() < position) {
            return Status::invalid_state(
                "PLE token history does not cover the request prefix", __FILE__,
                __LINE__);
        }
        if (request.token_begin > batch.num_tokens ||
            request.num_tokens > batch.num_tokens - request.token_begin ||
            request.num_tokens > batch.num_tokens - row_offset) {
            return Status::invalid_argument("PLE token range exceeds the batch", __FILE__,
                                            __LINE__);
        }
        const std::size_t count = request.num_tokens;
        const std::span<const std::int32_t> tokens(
            batch.token_ids + request.token_begin, count);
        const std::span<std::uint64_t> dst_slice(
            out_row_ids + static_cast<std::size_t>(row_offset) * head_count,
            count * head_count);
        Status filled = table_->fill_row_ids_into(history, tokens, dst_slice);
        if (!filled.ok()) return filled;
        history.insert(history.end(), tokens.begin(), tokens.end());
        row_offset += request.num_tokens;
    }
    if (row_offset != batch.num_tokens) {
        return Status::invalid_state("PLE input row count mismatch", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status PleInputRuntime::prepare_device_slices(
    const ::shelf::scheduling::ScheduledBatch& batch,
    void* out_slices,
    std::size_t capacity) {
    if (table_ == nullptr || batch.num_requests > batch.requests.size() ||
        batch.token_ids == nullptr || batch.num_requests == 0u ||
        out_slices == nullptr) {
        return Status::invalid_argument("PLE device slice batch is empty", __FILE__, __LINE__);
    }
    if (batch.token_ids_location != ::shelf::scheduling::TokenIdsLocation::Device) {
        return Status::unsupported("PLE device slice expects device token ids", __FILE__, __LINE__);
    }
    if (capacity < batch.num_requests) {
        return Status::invalid_argument("PLE device slice buffer is too small", __FILE__, __LINE__);
    }
    const std::uint32_t hist_len = table_->history_tokens();
    if (hist_len >= ::shelf::kernel::kPleDeviceMaxNgram) {
        return Status::unsupported("PLE history length exceeds device limit", __FILE__, __LINE__);
    }
    auto* slices = static_cast<::shelf::kernel::PleDeviceReqSlice*>(out_slices);
    std::uint32_t row_offset = 0u;
    for (std::uint32_t i = 0u; i < batch.num_requests; ++i) {
        const auto& request = batch.requests[i];
        if (request.sequence == nullptr) {
            return Status::invalid_argument("PLE request has no sequence", __FILE__, __LINE__);
        }
        const std::uint32_t slot = request.sequence->slot;
        const std::uint32_t position = request.sequence->position;
        auto& history = history_[slot];
        if (position == 0u && !history.empty()) history.clear();
        if (history.size() > position) history.resize(position);
        if (history.size() < position) {
            return Status::invalid_state(
                "PLE token history does not cover the request prefix", __FILE__, __LINE__);
        }
        if (request.token_begin > batch.num_tokens ||
            request.num_tokens > batch.num_tokens - request.token_begin ||
            request.num_tokens > batch.num_tokens - row_offset) {
            return Status::invalid_argument("PLE token range exceeds the batch", __FILE__, __LINE__);
        }
        const std::uint32_t tail = static_cast<std::uint32_t>(
            std::min<std::size_t>(history.size(), hist_len));
        ::shelf::kernel::PleDeviceReqSlice slice{};
        slice.token_begin = request.token_begin;
        slice.num_tokens = request.num_tokens;
        slice.row_offset = row_offset;
        slice.tail_count = tail;
        for (std::uint32_t t = 0u; t < tail; ++t) {
            slice.tail[t] = history[history.size() - tail + t];
        }
        slices[i] = slice;
        row_offset += request.num_tokens;
    }
    if (row_offset != batch.num_tokens) {
        return Status::invalid_state("PLE input row count mismatch", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status PleInputRuntime::append_history(std::uint32_t slot,
                                       std::uint32_t position,
                                       std::span<const std::int32_t> tokens) {
    auto& history = history_[slot];
    if (position == 0u && !history.empty()) history.clear();
    if (history.size() > position) history.resize(position);
    if (history.size() < position) {
        return Status::invalid_state(
            "PLE token history does not cover append position", __FILE__, __LINE__);
    }
    history.insert(history.end(), tokens.begin(), tokens.end());
    return Status::make_ok();
}

}  // namespace qwen_backbone
}  // namespace shelf
