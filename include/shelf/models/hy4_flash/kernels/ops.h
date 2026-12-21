#pragma once

#include <shelf/models/hy4_flash/state/residency.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <array>
#include <future>
#include <optional>
#include <span>

namespace shelf::hy4 {
struct Mat {
    uint16_t *p;
    int rows, cols;
    size_t bytes() const { return size_t(rows) * cols * 2; }
    Mat row(int i, int count = 1) const { return {p + size_t(i) * cols, count, cols}; }
};
struct Param {
    const void *p;
    io::SType type;
};

void gather_engram_into(const Checkpoint &model, int layer, int rows, std::span<const int> ids,
                        const std::vector<int> &prior, uint8_t *dst);
void gather_engram_layers_for_rank(const Checkpoint &model, int rank, int ranks, int rows,
                                   std::span<const int> ids, const std::vector<int> &prior,
                                   std::array<std::vector<uint8_t>, 4> &out);
std::vector<uint8_t> gather_engram(const Checkpoint &model, int layer, int rows, const std::vector<int> &ids,
                                   const std::vector<int> &prior);

class Ops {
  public:
    Residency &gpu;
    int rank;
    int slot = 0;
    bool batch_decode = false;
    bool slot_draft = false;
    Region &arena;
    struct EngramResult {
        std::array<std::vector<uint8_t>, 4> data;
        WorkerError error;
    };
    std::future<EngramResult> engram_future;
    std::optional<std::array<std::vector<uint8_t>, 4>> engram_data;
    const std::array<std::vector<uint8_t>, 4> *shared_engram = nullptr;
    bool use_shared_engram_prefetch = false;
    const int *prefill_ids = nullptr;
    hipStream_t stream = nullptr;
    const Hy4StepParams *params = nullptr;
    GraphCapture *capture = nullptr;
    Mat embed_device(const int *ids, int rows, bool expand);
    int max_kv_len = 0;
    explicit Ops(Residency &g, int r = 0) : gpu(g), rank(r), arena(g.workspace.at(r)), stream(g.compute.at(r)) {}
    ~Ops();
    Ops(Residency &g, int r, Region &a, hipStream_t s) : gpu(g), rank(r), arena(a), stream(s) {}
    void prefetch_engram(const std::vector<int> &ids, const std::vector<int> &prior);
    std::vector<uint8_t> take_engram(int group);
    Mat mat(int rows, int cols);
    Param param(const std::string &key) const;
    Mat linear(const std::string &name, Mat input);
    Mat norm(Mat x, const std::string &key, float eps = 1e-5f);
    Mat norm_from(Mat x, int first, int width, const std::string &key, float eps = 1e-5f);
    Mat norm_sum(Mat a, Mat b, const std::string &key);
    Mat norm_bias(Mat x, const uint16_t *bias, const std::string &key, float eps = 1e-5f);
    Mat norm_slice(Mat x, int first, int width, const std::string &key, float eps = 1e-5f);
    Mat slice(Mat x, int first, int width);
    Mat join(Mat a, Mat b);
    Mat add(Mat a, Mat b);
    void add_into(Mat a, Mat b, Mat out);
    Mat swiglu(Mat gate, Mat up, bool clip);
    Mat embed(const std::vector<int> &ids, bool expand);
    Mat collapse(Mat x, const std::string &prefix, float *&post);
    Mat collapse_norm(Mat x, const std::string &prefix, float *&post, const std::string &key, float eps = 1e-5f);
    Mat expand(Mat x, Mat y, const float *post);
    Mat rope(Mat x, int heads, int start, float theta);
    Mat rope_batch(Mat x, int heads, float theta, const int *row_positions);
    Mat rope_from_batch(Mat x, int first, int width, int heads, float theta, const int *row_positions);
    Mat rope_from(Mat x, int first, int width, int heads, int start, float theta);
    void copy(void *dest, const void *src, size_t bytes, hipMemcpyKind kind);
    int *indices(const std::vector<int> &ids);
    void *reserve_persistent(size_t bytes);
    int sparse_last_layer[42]{};
};
void checked(hipError_t status);
}
