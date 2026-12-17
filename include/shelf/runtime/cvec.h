#pragma once

#include <shelf/core/status.h>
#include <cstdint>
#include <utility>
#include <vector>

namespace shelf::cvec {

struct CvecHostTable {
    bool loaded = false;
    uint32_t num_layers = 0;
    uint32_t hidden = 0;
    uint32_t first_layer = 0;
    uint32_t last_layer = 0;
    float global_scale = 1.0f;
    std::vector<float> dirs;
    std::vector<float> scales;
    std::vector<uint8_t> active;

    bool covers(uint32_t layer) const noexcept {
        return loaded && layer < active.size() && active[layer] != 0u;
    }

    template <typename Programs>
    bool intersects(const Programs& programs, uint32_t model_layers) const noexcept {
        if (!loaded) return false;
        for (const auto& prog : programs) {
            for (const auto& d : prog.dispatches) {
                if (d.cvec_layer < model_layers && covers(d.cvec_layer)) return true;
            }
        }
        return false;
    }

    bool covers_for_hidden(uint32_t layer, uint32_t expected_hidden) const noexcept {
        return covers(layer) && hidden == expected_hidden;
    }
};

struct CvecDeviceView {
    const float* dirs = nullptr;
    const float* scales = nullptr;
    const float* host_scales = nullptr;
    uint32_t num_layers = 0;
    uint32_t hidden = 0;

    bool valid() const noexcept {
        return dirs != nullptr && scales != nullptr && host_scales != nullptr &&
               num_layers > 0u && hidden > 0u;
    }

    bool covers(uint32_t layer, uint32_t expected_hidden) const noexcept {
        return valid() && layer < num_layers && hidden == expected_hidden &&
               host_scales[layer] != 0.0f;
    }
};

struct CvecDeviceTable;

Status destroy_device_table(CvecDeviceTable& table) noexcept;

struct CvecDeviceTable {
    float* d_dirs = nullptr;
    float* d_scales = nullptr;
    std::vector<float> host_scales;
    uint32_t num_layers = 0;
    uint32_t hidden = 0;
    int device_id = -1;

    CvecDeviceTable() = default;
    CvecDeviceTable(const CvecDeviceTable&) = delete;
    CvecDeviceTable& operator=(const CvecDeviceTable&) = delete;

    ~CvecDeviceTable() noexcept {
        (void)destroy_device_table(*this);
    }

    CvecDeviceTable(CvecDeviceTable&& other) noexcept
        : d_dirs(std::exchange(other.d_dirs, nullptr)),
          d_scales(std::exchange(other.d_scales, nullptr)),
          host_scales(std::move(other.host_scales)),
          num_layers(std::exchange(other.num_layers, 0u)),
          hidden(std::exchange(other.hidden, 0u)),
          device_id(std::exchange(other.device_id, -1)) {}

    CvecDeviceTable& operator=(CvecDeviceTable&& other) noexcept {
        if (this != &other) {
            std::swap(d_dirs, other.d_dirs);
            std::swap(d_scales, other.d_scales);
            host_scales.swap(other.host_scales);
            std::swap(num_layers, other.num_layers);
            std::swap(hidden, other.hidden);
            std::swap(device_id, other.device_id);
            (void)destroy_device_table(other);
        }
        return *this;
    }

    bool valid() const noexcept {
        return d_dirs != nullptr && d_scales != nullptr &&
               host_scales.size() >= num_layers && num_layers > 0u &&
               hidden > 0u && device_id >= 0;
    }

    CvecDeviceView view() const noexcept {
        if (!valid()) return {};
        return {d_dirs, d_scales, host_scales.data(), num_layers, hidden};
    }
};

namespace detail {

template <typename Select, typename Free>
Status release_table(CvecDeviceTable& table, Select select, Free release) noexcept {
    if (table.d_dirs || table.d_scales) {
        auto device = select(table.device_id);
        if (!device.ok()) return device.status();
        Status first = Status::make_ok();
        for (float** ptr : {&table.d_scales, &table.d_dirs}) {
            if (*ptr == nullptr) continue;
            Status st = release(*ptr);
            if (st.ok()) *ptr = nullptr;
            else if (first.ok()) first = std::move(st);
        }
        if (!first.ok()) return first;
    }
    table.host_scales.clear();
    table.num_layers = 0u;
    table.hidden = 0u;
    table.device_id = -1;
    return Status::make_ok();
}

}

bool parse_layer_range(const char* spec, uint32_t& first_out, uint32_t& last_out) noexcept;

CvecHostTable load_from_file(const char* path,
                             uint32_t filter_first = 0u,
                             uint32_t filter_last = UINT32_MAX,
                             float scale = 1.0f,
                             bool log_status = false);

const CvecHostTable& host_table() noexcept;

bool covers_host(uint32_t layer, uint32_t expected_hidden) noexcept;

Status upload_device_table_from(const CvecHostTable& table,
                                CvecDeviceTable& out,
                                int target_device = -1) noexcept;
Status upload_device_table(CvecDeviceTable& out, int target_device = -1) noexcept;

}
