#pragma once

#include <shelf/models/hy4_flash/kernels/ops.h>
#include <span>

namespace shelf::hy4 {
void unpack_attention_kv(const uint8_t* cache, const uint8_t* fresh, const int* ids, int first,
                         int start, int slots, const uint16_t* suh, _Float16* out,
                         const Hy4StepParams* params, bool sliding, int row_offset,
                         int chunk_rows, const int* meta, int rows, const int32_t* pages,
                         hipStream_t stream, uint16_t* rot_out = nullptr);
void unpack_attention_kv_batch(const uint8_t* cache, const uint8_t* fresh, const int* slots,
                               const int* positions, int cache_slots, int stride, const uint16_t* suh,
                               _Float16* out, bool sliding, int block_rows, const int32_t* pages,
                               int page_stride, int blocks, hipStream_t stream,
                               uint16_t* rot_out = nullptr);
using Selection = std::vector<std::vector<int>>;
inline size_t index_workspace_floats(int rows, int stride) { return size_t(rows) * (stride + 2) + 1; }
void index_select(Mat q, Mat weights, const uint16_t *groups, int first, int rows, int start, int stride,
                  float *scores, int *selected, const Hy4StepParams *params, bool wmma, hipStream_t stream,
                  const unsigned *shared_peak = nullptr, const int32_t *page_table = nullptr);
void copy_dsa_page_prefix(Residency &gpu, int rank, int32_t dst_page, int32_t src_page, int tokens, hipStream_t stream);
Mat attention_batch(Ops &op, const std::string &prefix, int layer, const std::vector<int> &slots,
                    const std::vector<int> &positions, const int *device_slots,
                    const int *device_positions, Mat hidden, int block_rows = 1, bool draft = false,
                    std::span<const int> row_offsets = {}, const int *row_starts = nullptr);
Mat attention(Ops &op, const std::string &prefix, int layer, int start, Mat hidden, Selection &selected,
              bool draft);
}
