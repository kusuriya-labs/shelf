#pragma once

#include <hip/hip_runtime.h>

#if !defined(SHELF_GPU_MCU_HSACO)
#include <cxxabi.h>
#include <cstdlib>
#include <typeinfo>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(SHELF_GPU_MCU_HSACO)
#define SHELF_M5_KERNEL_NS_BEGIN namespace mcu_hsaco {
#define SHELF_M5_KERNEL_NS_END } using namespace mcu_hsaco;
#define SHELF_M5_LAUNCH(fn, grid, block, smem, stream, ...) \
    hipLaunchKernelGGL(fn, grid, block, smem, stream, __VA_ARGS__)
#define SHELF_M5_TRIPLE_LAUNCH(fn, grid, block, smem, stream, ...) \
    fn<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#define SHELF_M5_KERNEL_NS_BEGIN namespace {
#define SHELF_M5_KERNEL_NS_END }
#define SHELF_M5_LAUNCH(fn, grid, block, smem, stream, ...) \
    do { \
        if (__builtin_expect(::shelf::runtime::gpu_mcu::launch_recorder_active(), 0)) { \
            ::shelf::runtime::gpu_mcu::record_kernel_launch<fn>( \
                dim3(grid), dim3(block), static_cast<std::uint32_t>(smem), __VA_ARGS__); \
        } else { \
            hipLaunchKernelGGL(fn, grid, block, smem, stream, __VA_ARGS__); \
        } \
    } while (false)
#define SHELF_M5_TRIPLE_LAUNCH(fn, grid, block, smem, stream, ...) \
    do { \
        if (__builtin_expect(::shelf::runtime::gpu_mcu::launch_recorder_active(), 0)) { \
            ::shelf::runtime::gpu_mcu::record_kernel_launch<fn>( \
                dim3(grid), dim3(block), static_cast<std::uint32_t>(smem), __VA_ARGS__); \
        } else { \
            fn<<<grid, block, smem, stream>>>(__VA_ARGS__); \
        } \
    } while (false)
#endif

namespace shelf::runtime::gpu_mcu {

struct RecordedKernelLaunch {
    std::string kernel_key;
    dim3 grid{1u, 1u, 1u};
    dim3 block{1u, 1u, 1u};
    std::uint32_t dynamic_smem_bytes = 0u;
    std::vector<std::uint8_t> kernargs;
};

struct KernelLaunchRecorder {
    std::vector<RecordedKernelLaunch> launches;
    bool unsupported = false;
    std::string unsupported_reason;

    void mark_unsupported(std::string_view reason) {
        if (!unsupported) {
            unsupported = true;
            unsupported_reason = std::string(reason);
        }
    }
};

inline KernelLaunchRecorder*& active_launch_recorder_slot() noexcept {
    static thread_local KernelLaunchRecorder* slot = nullptr;
    return slot;
}

inline bool launch_recorder_active() noexcept {
    return active_launch_recorder_slot() != nullptr;
}

class ScopedKernelLaunchRecorder {
public:
    explicit ScopedKernelLaunchRecorder(KernelLaunchRecorder* rec) noexcept
        : prev_(active_launch_recorder_slot()) {
        active_launch_recorder_slot() = rec;
    }
    ~ScopedKernelLaunchRecorder() noexcept {
        active_launch_recorder_slot() = prev_;
    }
    ScopedKernelLaunchRecorder(const ScopedKernelLaunchRecorder&) = delete;
    ScopedKernelLaunchRecorder& operator=(const ScopedKernelLaunchRecorder&) = delete;

private:
    KernelLaunchRecorder* prev_ = nullptr;
};

inline std::string canonicalize_kernel_symbol_key(std::string_view raw) {
    if (const std::size_t kt = raw.find("KernelTag<&"); kt != std::string_view::npos) {
        std::size_t s = kt + 11u;
        const bool had_paren = (s < raw.size() && raw[s] == '(');
        if (had_paren) ++s;
        std::size_t e = raw.rfind('>');
        if (e != std::string_view::npos && e > s) {
            if (had_paren && e > s && raw[e - 1u] == ')') --e;
            raw = raw.substr(s, e - s);
        }
    } else if (const std::size_t lb = raw.find("[Fn = "); lb != std::string_view::npos) {
        std::size_t s = lb + 6u;
        if (s < raw.size() && raw[s] == '&') ++s;
        const std::size_t rb = raw.rfind(']');
        if (rb != std::string_view::npos && rb > s) {
            raw = raw.substr(s, rb - s);
        }
    }
    int depth = 0;
    std::size_t paren_pos = std::string_view::npos;
    for (std::size_t i = 0u; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '<') ++depth;
        else if (c == '>') {
            if (depth > 0) --depth;
        } else if (c == '(' && depth == 0) {
            if (raw.substr(i).starts_with("(anonymous namespace)")) {
                i += 20u;
                continue;
            }
            paren_pos = i;
            break;
        }
    }
    if (paren_pos != std::string_view::npos) {
        raw = raw.substr(0u, paren_pos);
    }
    depth = 0;
    std::size_t last_colon = std::string_view::npos;
    std::size_t last_space = std::string_view::npos;
    for (std::size_t i = 0u; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '<') ++depth;
        else if (c == '>') {
            if (depth > 0) --depth;
        } else if (depth == 0) {
            if (c == ':' && i + 1u < raw.size() && raw[i + 1u] == ':') {
                last_colon = i + 2u;
                ++i;
            } else if (c == ' ' || c == '\t') {
                last_space = i + 1u;
            }
        }
    }
    if (last_colon != std::string_view::npos) {
        raw = raw.substr(last_colon);
    } else if (last_space != std::string_view::npos) {
        raw = raw.substr(last_space);
    }
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0u; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == ' ' || c == '\t') continue;
        if ((c == 'U' || c == 'u' || c == 'L' || c == 'l') && !out.empty() &&
            out.back() >= '0' && out.back() <= '9') {
            continue;
        }
        out.push_back(c);
    }
    return out;
}

#if !defined(SHELF_GPU_MCU_HSACO)
template <auto Fn>
struct KernelTag {};

template <auto Fn>
inline const std::string& cached_kernel_key() {
    static const std::string key = []() -> std::string {
        const char* tn = typeid(KernelTag<Fn>).name();
        int status = 0;
        char* dem = abi::__cxa_demangle(tn, nullptr, nullptr, &status);
        std::string res;
        if (status == 0 && dem != nullptr) {
            res = canonicalize_kernel_symbol_key(dem);
        } else {
            res = canonicalize_kernel_symbol_key(__PRETTY_FUNCTION__);
        }
        if (dem != nullptr) std::free(dem);
        return res;
    }();
    return key;
}
#endif

template <typename... Params>
inline std::vector<std::uint8_t> pack_amdhsa_kernargs_exact(const Params&... params) {
    std::vector<std::uint8_t> buf;
    buf.reserve(256u);
    auto append = [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t align = alignof(T);
        const std::size_t off = (buf.size() + align - 1u) & ~(align - 1u);
        buf.resize(off + sizeof(T), 0u);
        std::memcpy(buf.data() + off, &v, sizeof(T));
    };
    (append(params), ...);
    return buf;
}

template <typename... Params, typename... Args>
inline std::vector<std::uint8_t> pack_for_fn_ptr(void (*)(Params...), Args&&... args) {
    return pack_amdhsa_kernargs_exact<Params...>(static_cast<Params>(args)...);
}

#if !defined(SHELF_GPU_MCU_HSACO)
template <auto Fn, typename... Args>
inline void record_kernel_launch(
    dim3 grid,
    dim3 block,
    std::uint32_t dynamic_smem_bytes,
    Args&&... args) {
    auto* rec = active_launch_recorder_slot();
    if (rec == nullptr || rec->unsupported) return;
    RecordedKernelLaunch item{};
    item.kernel_key = cached_kernel_key<Fn>();
    item.grid = grid;
    item.block = block;
    item.dynamic_smem_bytes = dynamic_smem_bytes;
    item.kernargs = pack_for_fn_ptr(Fn, std::forward<Args>(args)...);
    rec->launches.push_back(std::move(item));
}
#endif

}
