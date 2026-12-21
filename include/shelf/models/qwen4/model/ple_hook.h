#pragma once

#include <shelf/core/status.h>
#include <shelf/kernels/arch/ple/ple_gather.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4/model/ple_prefetch_worker.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf {
namespace qwen4 {

// The PLE pre-embedding hook every Qwen4 checkpoint installs on its executor. It is the
// same gather / prefix-restore / stateless path for every checkpoint, so it lives here
// rather than in each Definition producer.
inline void install_ple_input_hook(
    ::shelf::runtime::ModelDefinition& definition,
    const std::shared_ptr<const ::shelf::qwen_backbone::PleTable>& ple_table,
    std::uint32_t hidden) {
    definition.post_create = [ple_table, hidden](::shelf::runtime::Executor& ex) -> Status {
        auto runtime = ::shelf::qwen_backbone::PleInputRuntime::create(ple_table, hidden);
        if (runtime == nullptr) {
            return Status::invalid_state("PLE input runtime is empty", __FILE__, __LINE__);
        }
        ex.external_input_preparer =
            [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                      std::vector<bf16_t>& out) { return runtime->prepare(batch, out); };
        ex.external_prefix_restore = [runtime](::shelf::state::SequenceSlotId slot,
                                               std::span<const int32_t> tokens) {
            return runtime->seed(slot, tokens);
        };
        ex.external_input_history_tokens = ple_table->history_tokens();
        if (ex.input_hidden.data<void>() != nullptr &&
            (static_cast<std::uint64_t>(ple_table->head_count()) * ple_table->row_width() != hidden ||
             ex.input_hidden.dim(1) != hidden)) {
            return Status::invalid_state("PLE embedding width differs from input tensor", __FILE__, __LINE__);
        }
        const int ex_device = ex.input_hidden.physical_device();
        if (ex.input_hidden.data<void>() != nullptr &&
            ple_table->gpu_gather_ready_for_device(ex_device)) {
            auto view = ple_table->resolve_gpu_gather_view(ex_device);
            if (view.ok()) {
                const auto gather_view = view.value();
                ex.external_input_row_id_stride = ple_table->head_count();
                ex.external_input_device_preparer =
                    [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                              std::uint64_t* row_ids_host, std::size_t capacity) {
                        return runtime->prepare_row_ids(batch, row_ids_host, capacity);
                    };
                ex.external_input_device_launcher =
                    [ple_table, gather_view](const std::uint64_t* row_ids_device,
                                             bf16_t* output_device,
                                             std::uint32_t rows, hipStream_t stream) {
                        return ple_table->launch_gpu_gather_with_view(
                            gather_view, row_ids_device, output_device, rows, stream);
                    };
                if (ple_table->device_row_id_hash_supported()) {
                    ex.external_input_device_slice_bytes =
                        static_cast<std::uint32_t>(sizeof(::shelf::kernel::PleDeviceReqSlice));
                    ex.external_input_device_slice_preparer =
                        [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                                  void* slices_host, std::size_t capacity) {
                            return runtime->prepare_device_slices(batch, slices_host, capacity);
                        };
                    ex.external_input_device_row_id_launcher =
                        [ple_table](const void* slices_device, std::uint32_t request_count,
                                    const std::int32_t* token_ids_device,
                                    std::uint64_t* row_ids_device, hipStream_t stream) {
                            return ple_table->launch_gpu_fill_row_ids(
                                slices_device, request_count, token_ids_device,
                                row_ids_device, stream);
                        };
                    ex.external_input_append_history =
                        [runtime](::shelf::state::SequenceSlotId slot, std::uint32_t position,
                                  std::span<const std::int32_t> tokens) {
                            return runtime->append_history(slot, position, tokens);
                        };
                }
                if (ple_table->is_ngram4_vec16() &&
                    gather_view.ngram_heads != nullptr &&
                    ple_table->head_count() <= 64u &&
                    ple_table->ngram_size() >= 2u && ple_table->ngram_size() <= 8u) {
                    ex.external_input_mcu_ple_provider =
                        [runtime, ple_table, gather_view](
                            std::uint32_t slot, std::uint32_t position,
                            ::shelf::execution::McuPleGatherDesc& out) -> bool {
                            out = {};
                            out.ngram_heads = gather_view.ngram_heads;
                            out.head_count = ple_table->head_count();
                            out.row_width = ple_table->row_width();
                            out.ngram_size = ple_table->ngram_size();
                            out.heads_per_ngram = ple_table->heads_per_ngram();
                            out.eos_token_id = ple_table->eos_token_id();
                            const auto& mults = ple_table->layer_multipliers();
                            const auto& vsizes = ple_table->head_vocab_sizes();
                            if (mults.size() < out.ngram_size || vsizes.size() < out.head_count) {
                                return false;
                            }
                            for (std::uint32_t i = 0u; i < out.ngram_size; ++i) {
                                out.layer_multipliers[i] = mults[i];
                            }
                            for (std::uint32_t i = 0u; i < out.head_count; ++i) {
                                out.head_vocab_sizes[i] = vsizes[i];
                            }
                            return runtime->copy_history_tail(
                                slot, position, out.prefix_tail, 8u, out.prefix_tail_len);
                        };
                    ex.external_input_mcu_ple_advance =
                        [runtime](std::uint32_t slot, std::uint32_t base_position,
                                  std::span<const std::int32_t> tokens) {
                            runtime->advance_history(slot, base_position, tokens);
                        };
                }
            }
        }
        ex.external_input_stateless = [ple_table](std::span<const std::int32_t> prefix_tail,
                                                  std::span<const std::int32_t> tokens,
                                                  std::vector<bf16_t>& out) {
            std::vector<std::int32_t> tail(prefix_tail.begin(), prefix_tail.end());
            auto rows = ple_table->gather_bf16_stateless(tail, tokens);
            if (!rows.ok()) return rows.status();
            out = std::move(rows.value());
            return Status::make_ok();
        };
        ex.token_prefetch_enabled = &::shelf::qwen4::ple_prefetch_enabled;
        ex.token_prefetcher_factory =
            [](::shelf::runtime::TokenPrefetchStatelessFn fn)
            -> std::unique_ptr<::shelf::runtime::ITokenPrefetcher> {
            return std::make_unique<::shelf::qwen4::PlePrefetchWorker>(std::move(fn));
        };
        return Status::make_ok();
    };
}

}  // namespace qwen4
}  // namespace shelf
