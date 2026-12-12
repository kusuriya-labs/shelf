#pragma once

#include <shelf/io/safetensors_reader.h>
#include <array>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace shelf::hy4 {
using Path = std::filesystem::path;
using Owners = std::array<std::array<int, 512>, 41>;

struct Weight {
    io::StTensorSpec spec;
    const void *host;
    size_t bytes;
    int rank;
    size_t offset;
    bool expert_trellis = false;
    size_t host_row_bytes = 0;
    size_t host_row_stride = 0;
    size_t file_index = ~size_t(0);
};

struct WeightFile {
    Path path;
    const void *base = nullptr;
    size_t size = 0;
};

void copy_weight_host(const Weight &weight, size_t byte_offset, size_t count, void *dst);

int resolve_linear_bits(std::string_view name, const io::StTensorSpec &trellis_spec, bool expert, bool mixed,
                        std::optional<int> declared_bits = std::nullopt);

Weight split_weight_view(const std::string &key, const Weight &source, int tp_rank, int tp_size,
                         bool split_lm_head = false, bool dfly_single_gpu = false);

inline int shared_expert_owner_lane(int layer, int tp_size) {
    return tp_size > 1 ? (layer - 1) % tp_size : 0;
}

inline int shared_expert_owner_rank(int layer, int rank, int tp_size) {
    if (tp_size <= 1)
        return 0;
    return (rank / tp_size) * tp_size + shared_expert_owner_lane(layer, tp_size);
}

inline bool shared_expert_owned(int layer, int rank, int tp_size) {
    return rank == shared_expert_owner_rank(layer, rank, tp_size);
}

struct Checkpoint {
    Checkpoint() = default;
    Checkpoint(const Path &model, const Path &engram, const Path &draft, const Owners &owners, int ep_size,
               int tp_size, int host_experts = 0, bool moe_cpu = false,
               const std::vector<int> &requested_devices = {});
    const Weight &at(const std::string &key, int rank) const;
    const Weight *find(const std::string &key, int rank) const;
    const std::array<int, 2> *shape_of(const std::string &key, int rank) const;
    bool row_parallel(const std::string &key, int rank) const;
    int moe_groups() const { return tp == 4 ? 4 : ep; }
    void populate_engram(bool lock) const;
    void report_engram_residency(const char *phase) const;
    void drop_weight_file_cache(size_t index) const;
    void drop_weight_page_cache() const;
    void load(const Path &directory, bool draft);
    std::vector<io::SafetensorsReader> files;
    std::vector<WeightFile> weight_files;
    std::array<std::vector<int32_t>, 4> engram_lookup_tables;
    std::array<size_t, 4> engram_files{};
    std::map<std::string, Weight> source;
    std::array<std::map<std::string, Weight>, 4> local;
    std::array<std::vector<Weight *>, 4> upload_order;
    std::array<size_t, 4> bytes{};
    std::map<std::string, std::array<int, 2>> shape;
    std::array<std::map<std::string, std::array<int, 2>>, 4> local_shape;
    std::array<std::set<std::string>, 4> row_split;
    std::array<std::array<int, 16>, 4> moduli{};
    std::array<std::array<uint8_t, 512>, 41> expert_bits{};
    bool mixed = false;
    bool split_lm_head = false;
    bool dfly_single_gpu = false;
    int lm_head_ranks() const { return split_lm_head ? ranks : 1; }
    static bool resolve_dfly_single_gpu(int tp_size, bool has_draft);
    Owners owners{};
    bool has_draft = false;
    int ep = 1;
    int tp = 1;
    int ranks = 1;
    std::array<int, 4> devices{0, 1, 2, 3};
    int host_experts = 0;
    bool moe_cpu = false;
    std::vector<std::string> deferred_expert_keys;
};

Owners read_owners(const Path &file);
}
