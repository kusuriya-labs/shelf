#include <shelf/models/mistral5/mcu_v2/runtime.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/wall_clock.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include "worker_images.h"

#include <cxxabi.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace shelf::mistral5::mcu_v2 {

namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;

constexpr std::uint32_t kM5ModuleCount = 8u;
constexpr std::uint32_t kM5MaxPlanNodes = mcu::kMcuMaxNodes;
constexpr std::uint32_t kM5MaxVariants = mcu::kMcuMaxVariants;
constexpr std::uint32_t kM5KernargSlots = 256u;
constexpr std::size_t kM5KernargSlotStride = 512u;
constexpr std::size_t kM5ArgArenaBytes = 6u * 1024u * 1024u;
constexpr std::uint32_t kM5DefaultBurstSteps = 8u;
constexpr std::uint32_t kM5DefaultQueueAhead = 128u;
constexpr std::uint32_t kM5DefaultDoorbellBatch = 16u;
constexpr std::uint32_t kM5DefaultHostTimeoutMs = 30000u;
constexpr std::uint32_t kM5DefaultMaxPolls = 100000000u;

enum CtrlVarIdx : std::uint16_t {
    kVarTp2Merge = 0u,
    kVarArAdvance = 1u,
    kVarGumbelStage1 = 2u,
    kVarGumbelStage2 = 3u,
    kVarGumbel1Stage = 4u,
    kVarTopPDyn = 5u,
    kVarGdpCommitAll = 6u,
    kVarCopyBf16Rows = 7u,
    kVarMtpSingleDraft = 8u,
    kVarMtpSingleVerify = 9u,
    kVarMtpBatchDraft = 10u,
    kVarMtpBatchVerify = 11u,
    kVarMtpBatchCommitDesc = 12u,
    kVarFirstDynamic = 13u,
};

constexpr std::array<const char*, kVarFirstDynamic> kCtrlSymbols = {
    kM5Tp2Top2MergeSymbol,
    kM5ArStepAdvanceSymbol,
    kM5GumbelSampleStage1Symbol,
    kM5GumbelSampleStage2Symbol,
    kM5GumbelSample1StageSymbol,
    kM5TopPSampleDynSymbol,
    kM5GdpCommitAllSymbol,
    kM5CopyBf16RowsSymbol,
    kM5MtpSingleDraftDecideSymbol,
    kM5MtpSingleVerifyAcceptSymbol,
    kM5MtpBatchDraftDecideSymbol,
    kM5MtpBatchVerifyAcceptSymbol,
    kM5MtpBatchCommitNextDescSymbol,
};

constexpr std::array<std::uint32_t, kVarFirstDynamic> kCtrlBlockX = {
    64u,   // Tp2Merge
    64u,   // ArAdvance
    256u,  // GumbelStage1
    64u,   // GumbelStage2
    256u,  // Gumbel1Stage
    256u,  // TopPDyn
    256u,  // GdpCommitAll
    256u,  // CopyBf16Rows
    64u,   // MtpSingleDraft
    64u,   // MtpSingleVerify
    64u,   // MtpBatchDraft
    64u,   // MtpBatchVerify
    64u,   // MtpBatchCommitDesc
};

std::array<mcu::GpuMcuWorkerImage, kM5ModuleCount> m5_hsaco_images() noexcept {
    return {
        gpu_mcu_m5_ops_image(),
        gpu_mcu_m5_moe_image(),
        gpu_mcu_m5_gdp_image(),
        gpu_mcu_m5_dsa_image(),
        gpu_mcu_m5_tp_image(),
        gpu_mcu_m5_mtp_image(),
        gpu_mcu_m5_ext_linear_image(),
        gpu_mcu_m5_ctrl_image(),
    };
}

constexpr std::uint32_t kCtrlModuleIdx = 7u;

std::string demangle_symbol(const char* sym) {
    if (sym == nullptr) return {};
    if (sym[0] != '_' || sym[1] != 'Z') return std::string(sym);
    int status = 0;
    char* dem = abi::__cxa_demangle(sym, nullptr, nullptr, &status);
    if (status == 0 && dem != nullptr) {
        std::string out(dem);
        std::free(dem);
        return out;
    }
    if (dem != nullptr) std::free(dem);
    return std::string(sym);
}

void index_elf_symbols(
    const unsigned char* data,
    std::size_t bytes,
    std::uint32_t module_index,
    std::unordered_map<std::string, M5HsacoSymbolEntry>& out) {
    if (data == nullptr || bytes < 64u) return;
    if (data[0] != 0x7fu || data[1] != 'E' || data[2] != 'L' || data[3] != 'F') return;
    std::uint64_t shoff = 0u;
    std::uint16_t shentsize = 0u;
    std::uint16_t shnum = 0u;
    std::uint16_t shstrndx = 0u;
    std::memcpy(&shoff, data + 40u, sizeof(shoff));
    std::memcpy(&shentsize, data + 58u, sizeof(shentsize));
    std::memcpy(&shnum, data + 60u, sizeof(shnum));
    std::memcpy(&shstrndx, data + 62u, sizeof(shstrndx));
    if (shentsize < 64u || shnum == 0u || shstrndx >= shnum) return;
    if (shoff > bytes || static_cast<std::size_t>(shnum) * shentsize > bytes - shoff) return;

    struct Shdr {
        std::uint32_t name;
        std::uint32_t type;
        std::uint64_t flags;
        std::uint64_t addr;
        std::uint64_t offset;
        std::uint64_t size;
        std::uint32_t link;
        std::uint32_t info;
        std::uint64_t addralign;
        std::uint64_t entsize;
    };
    auto read_shdr = [&](std::uint16_t idx) -> Shdr {
        Shdr sh{};
        std::memcpy(&sh, data + shoff + static_cast<std::size_t>(idx) * shentsize, sizeof(Shdr));
        return sh;
    };

    for (std::uint16_t i = 0u; i < shnum; ++i) {
        const Shdr sh = read_shdr(i);
        if (sh.type != 2u || sh.entsize < 24u || sh.link >= shnum) continue;
        if (sh.offset > bytes || sh.size > bytes - sh.offset) continue;
        const Shdr str_sh = read_shdr(static_cast<std::uint16_t>(sh.link));
        if (str_sh.offset > bytes || str_sh.size > bytes - str_sh.offset) continue;
        const char* strtab = reinterpret_cast<const char*>(data + str_sh.offset);
        const std::size_t str_len = static_cast<std::size_t>(str_sh.size);

        const std::size_t count = static_cast<std::size_t>(sh.size / sh.entsize);
        for (std::size_t si = 0u; si < count; ++si) {
            const unsigned char* entry = data + sh.offset + si * static_cast<std::size_t>(sh.entsize);
            std::uint32_t st_name = 0u;
            std::uint8_t st_info = 0u;
            std::memcpy(&st_name, entry, sizeof(st_name));
            st_info = entry[4];
            const std::uint8_t bind = st_info >> 4u;
            if (bind != 1u && bind != 2u) continue;
            if (st_name >= str_len) continue;
            const char* raw_name = strtab + st_name;
            const std::size_t max_n = str_len - st_name;
            const std::size_t nlen = ::strnlen(raw_name, max_n);
            if (nlen < 4u) continue;
            const std::string_view sv(raw_name, nlen);
            if (!sv.ends_with(".kd")) continue;
            const std::string mangled(sv.substr(0u, nlen - 3u));
            const std::string dem = demangle_symbol(mangled.c_str());
            const std::string key = mcu::canonicalize_kernel_symbol_key(dem);
            if (!key.empty()) {
                out.emplace(key, M5HsacoSymbolEntry{module_index, mangled});
            }
        }
    }
}

std::uint32_t read_u32_env(const char* name, std::uint32_t fallback, std::uint32_t lo, std::uint32_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<std::uint32_t>(parsed);
}

bool read_bool_env(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return fallback;
}

std::size_t align_up_16(std::size_t v) noexcept {
    return (v + 15u) & ~std::size_t{15u};
}

bool is_linear_compute_key(std::string_view k) noexcept {
    return k.find("exl3") != std::string_view::npos ||
           k.find("bf16") != std::string_view::npos ||
           k.find("mxfp") != std::string_view::npos ||
           k.find("gemm") != std::string_view::npos ||
           k.find("linear") != std::string_view::npos;
}

bool can_omit_barrier_between(std::string_view prev_key, std::string_view cur_key) noexcept {
    if ((prev_key.find("p2p_push_moe_combine_tp2") != std::string_view::npos ||
         prev_key.find("p2p_push_bf16_signal_tp2") != std::string_view::npos) &&
        cur_key.find("p2p") == std::string_view::npos &&
        is_linear_compute_key(cur_key)) {
        return true;
    }
    if (prev_key.find("kv_write_") != std::string_view::npos &&
        cur_key.find("kv_write_") == std::string_view::npos &&
        cur_key.find("p2p") == std::string_view::npos &&
        is_linear_compute_key(cur_key)) {
        return true;
    }
    if (prev_key.find("dsa_k_write_") != std::string_view::npos &&
        cur_key.find("layernorm_bf16") != std::string_view::npos) {
        return true;
    }
    return false;
}

struct CachedPlanSlice {
    std::uint32_t entry_pc = 0u;
    std::uint32_t stop_pc = 0u;
    std::uint32_t node_count = 0u;
    std::array<std::uint32_t, 4u> pc_draft0{0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    std::array<std::uint32_t, 3u> pc_draft_next{0xFFFFu, 0xFFFFu, 0xFFFFu};
    std::array<std::uint32_t, 4u> pc_verify{0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    std::array<std::uint32_t, kM5CtrlMaxRows + 1u> pc_d1_bucket{};
};

struct VariantKey {
    std::string mangled;
    std::uint32_t block_x = 0u;
    bool operator==(const VariantKey&) const noexcept = default;
};

struct VariantKeyHash {
    std::size_t operator()(const VariantKey& k) const noexcept {
        return std::hash<std::string>{}(k.mangled) ^ (static_cast<std::size_t>(k.block_x) * 2654435761ull);
    }
};

struct RankMcuV2 {
    int device_id = -1;
    std::uint32_t tp_rank = 0u;
    std::uint32_t tp_size = 1u;
    std::uint32_t model_dim = 0u;
    std::uint32_t vocab_size = 0u;
    std::uint32_t expert_latent_dim = 0u;
    bool initialized = false;
    bool gdp_table_valid = false;
    bool poisoned = false;
    P2pAbort* abort_host = nullptr;

    void poison() noexcept {
        poisoned = true;
        if (abort_host != nullptr) {
            std::uint32_t expected = 0u;
            std::atomic_ref(abort_host->flag).compare_exchange_strong(
                expected, 1u, std::memory_order_release, std::memory_order_relaxed);
        }
    }

    mcu::GpuMcuPersistentSession session;
    std::array<mcu::GpuMcuAqlCodeObject, kM5ModuleCount> mods{};
    std::array<bool, kM5ModuleCount> mod_loaded{};

    std::array<mcu::GpuAqlKernelMetadata, kVarFirstDynamic> ctrl_meta{};
    std::uint32_t next_variant_id = kVarFirstDynamic;
    std::uint32_t variant_gen = 1u;

    std::unordered_map<VariantKey, std::uint16_t, VariantKeyHash> variant_map;
    std::unordered_map<std::uint16_t, mcu::GpuAqlKernelMetadata> variant_meta;
    std::unordered_map<M5McuPlanKey, CachedPlanSlice, M5McuPlanKeyHash> plans;
    std::uint32_t plan_cursor = 0u;

    std::uint8_t* dev_arg_arena = nullptr;
    std::size_t arg_arena_used = 0u;
    M5FgCtrlAux* fg_ctrl_aux = nullptr;
    M5FgCtrlAux* peer_fg_ctrl_aux = nullptr;
    M5McuLoopState* dev_loop_state = nullptr;
    M5GumbelDynParams* dev_gumbel_params = nullptr;
    M5GdpCommitTable* dev_gdp_table = nullptr;
    std::uint32_t* dev_aux_epoch = nullptr;
    M5McuHostOutput* host_out = nullptr;
    M5McuHostOutput* dev_host_out = nullptr;
    mcu::McuPtrArg* dev_continue_flag_ptr_arg = nullptr;
    mcu::McuPtrArg* dev_next_branch_pc_ptr_arg = nullptr;

    std::uint64_t dev_timeout_ticks = 0u;
    std::uint64_t vram_bytes = 0u;
    std::uint64_t epochs = 0u;
    std::uint64_t burst_steps = 0u;
    std::uint64_t mtp_epochs = 0u;
    std::uint64_t mtp_rounds = 0u;
    std::uint64_t sampling_epochs = 0u;
    std::uint64_t plan_builds = 0u;
    std::uint64_t plan_hits = 0u;

    Status release_resources() noexcept {
        auto guard = gpu::ScopedDevice::create(device_id);
        if (!guard.ok()) return guard.status();
        Status first = Status::make_ok();
        auto note = [&](Status s) {
            if (!s.ok() && first.ok()) first = s;
        };
        const bool safe = session.safe_to_free();
        if (safe) {
            note(session.release_resources());
            for (std::uint32_t i = 0u; i < kM5ModuleCount; ++i) {
                if (mod_loaded[i]) {
                    note(mods[i].shutdown());
                    mod_loaded[i] = false;
                }
            }
            auto free_dev = [&](auto*& ptr) {
                if (ptr != nullptr) {
                    if (hipFree(ptr) != hipSuccess) {
                        note(Status::hip_error("hipFree(m5 mcu_v2)", "free failed", __FILE__, __LINE__));
                    }
                    ptr = nullptr;
                }
            };
            free_dev(dev_arg_arena);
            free_dev(fg_ctrl_aux);
            free_dev(dev_loop_state);
            free_dev(dev_gumbel_params);
            free_dev(dev_gdp_table);
            free_dev(dev_aux_epoch);
            free_dev(dev_continue_flag_ptr_arg);
            free_dev(dev_next_branch_pc_ptr_arg);
            if (host_out != nullptr) {
                if (hipHostFree(host_out) != hipSuccess) {
                    note(Status::hip_error("hipHostFree(m5 mcu_v2)", "free failed", __FILE__, __LINE__));
                }
                host_out = nullptr;
                dev_host_out = nullptr;
            }
        }
        peer_fg_ctrl_aux = nullptr;
        plans.clear();
        variant_map.clear();
        variant_meta.clear();
        initialized = false;
        return first;
    }

    Result<std::uint16_t> get_or_register_variant(
        const M5HsacoSymbolEntry& sym,
        std::uint32_t block_x) {
        const VariantKey vk{sym.mangled_name, block_x};
        auto it = variant_map.find(vk);
        if (it != variant_map.end()) return it->second;
        if (next_variant_id >= kM5MaxVariants) {
            return Status::unsupported(
                "mistral5 mcu_v2: active variant count exceeded kMcuMaxVariants",
                __FILE__, __LINE__);
        }
        const std::uint32_t mid = sym.module_index;
        if (mid >= kM5ModuleCount || !mod_loaded[mid]) {
            return Status::invalid_state("mistral5 mcu_v2: HSACO module not loaded", __FILE__, __LINE__);
        }
        auto km_r = mods[mid].resolve_symbol(session.queue(), sym.mangled_name.c_str());
        if (!km_r.ok()) return km_r.status();
        const mcu::GpuAqlKernelMetadata& meta = km_r.value();
        if (mcu::aql_kernarg_slot_stride(meta.kernarg_segment_size) > kM5KernargSlotStride) {
            return Status::unsupported("mistral5 mcu_v2: kernel kernarg exceeds 512 B stride", __FILE__, __LINE__);
        }
        const std::uint16_t vid = static_cast<std::uint16_t>(next_variant_id);
        const mcu::McuKernelVariantDesc var = mcu::make_kernel_variant(
            vid, meta, 0u, block_x, 1u, mcu::kMcuAgentAqlPolicy,
            mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u);
        Status up = session.upload_variant_slot(vid, var, var.packet);
        if (!up.ok()) {
            poison();
            return up;
        }
        ++next_variant_id;
        ++variant_gen;
        if (auto* hs = session.fsm().host_state(); hs != nullptr) {
            std::atomic_ref<std::uint32_t>(hs->reserved5).store(variant_gen, std::memory_order_release);
        }
        variant_map.emplace(vk, vid);
        variant_meta.emplace(vid, meta);
        return vid;
    }

    void reset_plan_cache() noexcept {
        plans.clear();
        plan_cursor = 0u;
        arg_arena_used = 0u;
        variant_map.clear();
        variant_meta.clear();
        next_variant_id = kVarFirstDynamic;
        ++variant_gen;
        if (auto* hs = session.fsm().host_state(); hs != nullptr) {
            std::atomic_ref<std::uint32_t>(hs->reserved5).store(variant_gen, std::memory_order_release);
        }
    }

    const mcu::GpuAqlKernelMetadata& meta_for_variant(std::uint16_t vid) const noexcept {
        if (vid < kVarFirstDynamic) return ctrl_meta[vid];
        return variant_meta.at(vid);
    }
};

struct PlanBuilder {
    RankMcuV2& rk;
    const std::unordered_map<std::string, M5HsacoSymbolEntry>& catalog;
    bool enable_nobarrier = true;
    std::uint32_t entry_pc = 0u;
    std::uint64_t arena_slice_base = 0ull;
    std::vector<mcu::McuPlanNode> h_plan;
    std::vector<mcu::McuKernargSourceDesc> h_srcs;
    std::vector<mcu::McuRuntimeNodeBinding> h_bind;
    std::vector<std::uint8_t> host_args;

    std::uint32_t cur_pc() const noexcept {
        return entry_pc + static_cast<std::uint32_t>(h_plan.size());
    }

    std::uint64_t append_blob(const void* src, std::size_t len) {
        const std::size_t off = align_up_16(host_args.size());
        host_args.resize(off + len, 0u);
        std::memcpy(host_args.data() + off, src, len);
        return arena_slice_base + off;
    }

    std::uint64_t append_direct_kernarg(
        const mcu::GpuAqlKernelMetadata& meta,
        dim3 grid,
        dim3 block,
        const void* explicit_ptr,
        std::size_t explicit_len) {
        const std::size_t stride = mcu::aql_kernarg_slot_stride(meta.kernarg_segment_size);
        const std::size_t off = align_up_16(host_args.size());
        host_args.resize(off + stride, 0u);
        std::uint8_t* slot = host_args.data() + off;
        std::memcpy(slot, explicit_ptr, explicit_len);
        mcu::GpuAqlDispatchDesc desc{};
        desc.global_work_items_x = grid.x * block.x;
        desc.global_work_items_y = grid.y * block.y;
        desc.global_work_items_z = grid.z * block.z;
        desc.workgroup_size_x = static_cast<std::uint16_t>(block.x);
        desc.workgroup_size_y = static_cast<std::uint16_t>(block.y);
        desc.workgroup_size_z = static_cast<std::uint16_t>(block.z);
        (void)mcu::build_aql_hidden_args(
            slot, explicit_len, meta.kernarg_segment_size,
            mcu::AqlHiddenArgsPolicy::IfFits, desc);
        mcu::build_aql_launch_metadata(
            slot, meta.kernarg_segment_size, grid.x, grid.y, grid.z, block.x);
        return arena_slice_base + off;
    }

    Status emit_recorded(
        const std::vector<mcu::RecordedKernelLaunch>& recorded,
        bool allow_nobarrier = true) {
        for (std::size_t i = 0u; i < recorded.size(); ++i) {
            const auto& rec = recorded[i];
            if (rec.block.y != 1u || rec.block.z != 1u || rec.kernargs.empty() ||
                rec.kernargs.size() > kM5KernargSlotStride) {
                return Status::unsupported(
                    "mistral5 mcu_v2: unsupported block dims or kernarg size",
                    __FILE__, __LINE__);
            }
            auto cat_it = catalog.find(rec.kernel_key);
            if (cat_it == catalog.end()) {
                const std::string msg = "mistral5 mcu_v2: missing HSACO symbol for " + rec.kernel_key;
                return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
            }
            auto vid_r = rk.get_or_register_variant(cat_it->second, rec.block.x);
            if (!vid_r.ok()) return vid_r.status();
            const std::uint16_t vid = vid_r.value();
            const auto& meta = rk.meta_for_variant(vid);
            if (rec.kernargs.size() > meta.kernarg_segment_size) {
                return Status::unsupported(
                    "mistral5 mcu_v2: recorded kernargs exceed metadata segment size",
                    __FILE__, __LINE__);
            }
            const std::uint64_t ka_dev = append_direct_kernarg(
                meta, rec.grid, rec.block, rec.kernargs.data(), rec.kernargs.size());

            const std::uint32_t pc = cur_pc();
            const bool no_barrier =
                enable_nobarrier && allow_nobarrier && i > 0u &&
                can_omit_barrier_between(recorded[i - 1u].kernel_key, rec.kernel_key);

            mcu::McuPlanNode node{};
            node.variant_id = vid;
            node.next = static_cast<std::uint16_t>(pc + 1u);
            node.completion_slot = 0u;
            node.flags = mcu::kMcuNodeDispatch |
                (no_barrier ? mcu::kMcuNodeNoBarrier : mcu::kMcuNodeForceBarrier);

            mcu::McuKernargSourceDesc src{};
            src.source = ka_dev;
            src.explicit_args_bytes = static_cast<std::uint32_t>(rec.kernargs.size());
            src.flags = mcu::kMcuKernargSourceDirect;

            mcu::McuRuntimeNodeBinding bind{};
            bind.enabled = 1u;
            bind.variant_id = vid;
            bind.workgroup_count_x = rec.grid.x;
            bind.workgroup_count_y = rec.grid.y;
            bind.workgroup_count_z = rec.grid.z;
            bind.variant_override = 0xFFFFFFFFu;
            if (rec.dynamic_smem_bytes > 0u) {
                bind.group_segment_size = meta.static_group_segment_size + rec.dynamic_smem_bytes;
            }
            h_plan.push_back(node);
            h_srcs.push_back(src);
            h_bind.push_back(bind);
        }
        return Status::make_ok();
    }

    template <typename ArgT>
    void emit_ctrl_direct(std::uint16_t vid, dim3 grid, const ArgT& arg_val) {
        const std::uint64_t arg_dev = append_blob(&arg_val, sizeof(ArgT));
        const mcu::McuPtrArg ptr_arg{arg_dev};
        const auto& meta = rk.ctrl_meta[vid];
        const dim3 block(kCtrlBlockX[vid], 1u, 1u);
        const std::uint64_t ka_dev = append_direct_kernarg(
            meta, grid, block, &ptr_arg, sizeof(ptr_arg));
        const std::uint32_t pc = cur_pc();

        mcu::McuPlanNode node{};
        node.variant_id = vid;
        node.next = static_cast<std::uint16_t>(pc + 1u);
        node.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeForceBarrier;

        mcu::McuKernargSourceDesc src{ka_dev, sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourceDirect};
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        bind.variant_id = vid;
        bind.workgroup_count_x = grid.x;
        bind.workgroup_count_y = grid.y;
        bind.workgroup_count_z = grid.z;
        bind.variant_override = 0xFFFFFFFFu;

        h_plan.push_back(node);
        h_srcs.push_back(src);
        h_bind.push_back(bind);
    }

    template <typename ArgT>
    void emit_ctrl_chained(std::uint16_t vid, dim3 grid, const ArgT& arg_val) {
        const std::uint64_t arg_dev = append_blob(&arg_val, sizeof(ArgT));
        const mcu::McuPtrArg ptr_arg{arg_dev};
        const std::uint64_t ptr_dev = append_blob(&ptr_arg, sizeof(ptr_arg));
        const std::uint32_t pc = cur_pc();

        mcu::McuPlanNode node{};
        node.variant_id = vid;
        node.next = static_cast<std::uint16_t>(pc + 1u);
        node.flags =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeForceBarrier |
            mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainSignal;

        mcu::McuKernargSourceDesc src{ptr_dev, sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        bind.variant_id = vid;
        bind.workgroup_count_x = grid.x;
        bind.workgroup_count_y = grid.y;
        bind.workgroup_count_z = grid.z;
        bind.variant_override = 0xFFFFFFFFu;

        h_plan.push_back(node);
        h_srcs.push_back(src);
        h_bind.push_back(bind);
    }

    void emit_wait_chain() {
        const std::uint32_t pc = cur_pc();
        mcu::McuPlanNode node{};
        node.next = static_cast<std::uint16_t>(pc + 1u);
        node.flags = mcu::kMcuNodeWaitChain;
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        h_plan.push_back(node);
        h_srcs.push_back(mcu::McuKernargSourceDesc{});
        h_bind.push_back(bind);
    }

    void emit_branch_binary(std::uint32_t target_pc, const mcu::McuPtrArg* ptr_arg_dev) {
        const std::uint32_t pc = cur_pc();
        mcu::McuPlanNode node{};
        node.variant_id = static_cast<std::uint16_t>(target_pc);
        node.next = static_cast<std::uint16_t>(pc + 1u);
        node.flags = mcu::kMcuNodeMtpLoopBranch;
        mcu::McuKernargSourceDesc src{
            reinterpret_cast<std::uint64_t>(ptr_arg_dev),
            sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        h_plan.push_back(node);
        h_srcs.push_back(src);
        h_bind.push_back(bind);
    }

    void emit_branch_indirect(const mcu::McuPtrArg* ptr_arg_dev, std::uint32_t fallthrough_pc) {
        mcu::McuPlanNode node{};
        node.variant_id = mcu::kMcuNoNext;
        node.value = entry_pc;
        node.next = static_cast<std::uint16_t>(fallthrough_pc);
        node.flags = mcu::kMcuNodeMtpLoopBranch;
        mcu::McuKernargSourceDesc src{
            reinterpret_cast<std::uint64_t>(ptr_arg_dev),
            sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        h_plan.push_back(node);
        h_srcs.push_back(src);
        h_bind.push_back(bind);
    }

    void emit_end() {
        mcu::McuPlanNode node{};
        node.flags = mcu::kMcuNodeEnd;
        mcu::McuRuntimeNodeBinding bind{};
        bind.enabled = 1u;
        h_plan.push_back(node);
        h_srcs.push_back(mcu::McuKernargSourceDesc{});
        h_bind.push_back(bind);
    }

    void emit_tp2_merge(
        const RankResidency& rr,
        const float* vals,
        const std::int32_t* ids,
        std::uint32_t rows,
        std::uint32_t merge_mode,
        std::uint32_t sample_depth = 0u,
        std::uint32_t rows_per_lane = 1u,
        bool bind_gumbel = false) {
        M5Tp2Top2MergeArgs margs{};
        margs.local_vals = vals;
        margs.local_ids = ids;
        margs.self_aux = rk.fg_ctrl_aux;
        margs.peer_aux = rk.peer_fg_ctrl_aux;
        margs.loop_state = rk.dev_loop_state;
        margs.gumbel_params = bind_gumbel ? rk.dev_gumbel_params : nullptr;
        margs.abort_device = rr.abort_device;
        margs.aux_epoch = rk.dev_aux_epoch;
        margs.dev_timeout_ticks = rk.dev_timeout_ticks;
        margs.max_polls = kM5DefaultMaxPolls;
        margs.rows = rows;
        margs.self_rank = rk.tp_rank;
        margs.merge_mode = merge_mode;
        margs.sample_depth = sample_depth;
        margs.tp_size = rk.tp_size;
        margs.rows_per_lane = rows_per_lane;
        emit_ctrl_direct(kVarTp2Merge, dim3(1u, 1u, 1u), margs);
    }

    void emit_gumbel_sample_ops(
        const RankResidency& rr,
        std::uint32_t rows,
        float* out_vals,
        std::int32_t* out_ids) {
        const std::uint32_t local_vocab = rr.tp.local_vocab_size;
        const std::size_t scratch_bytes =
            static_cast<std::size_t>(rr.ws.max_batch_rows) *
            std::max<std::size_t>(rk.model_dim, rk.expert_latent_dim) *
            sizeof(bf16_t);
        std::uint32_t chunks = 64u;
        if (rows > 16u) chunks = 8u;
        else if (rows > 8u) chunks = 16u;
        else if (rows > 4u) chunks = 32u;
        const std::size_t need_bytes = static_cast<std::size_t>(rows) * chunks * (2u * sizeof(std::uint32_t));
        const bool use_2stage =
            (rr.ws.tp_reduce_buf != nullptr) &&
            ((reinterpret_cast<std::uintptr_t>(rr.ws.tp_reduce_buf) & 3u) == 0u) &&
            (local_vocab >= 8192u) && (scratch_bytes >= need_bytes);

        M5GumbelSampleDynArgs ga{};
        ga.logits = rr.ws.logits_f32;
        ga.out_vals = out_vals;
        ga.out_ids = out_ids;
        ga.params = rk.dev_gumbel_params;
        ga.local_vocab = local_vocab;
        ga.vocab_offset = rr.tp.vocab_offset;
        ga.chunks = chunks;
        if (use_2stage) {
            float* p_vals = reinterpret_cast<float*>(rr.ws.tp_reduce_buf);
            std::int32_t* p_ids = reinterpret_cast<std::int32_t*>(
                p_vals + static_cast<std::size_t>(rows) * chunks);
            ga.part_vals = p_vals;
            ga.part_ids = p_ids;
            emit_ctrl_direct(kVarGumbelStage1, dim3(chunks, rows, 1u), ga);
            emit_ctrl_direct(kVarGumbelStage2, dim3(rows, 1u, 1u), ga);
        } else {
            emit_ctrl_direct(kVarGumbel1Stage, dim3(rows, 1u, 1u), ga);
        }
    }

    void emit_sampling_epilogue(
        const RankResidency& rr,
        std::uint32_t rows,
        std::uint32_t sampling_mode,
        float* argmax_vals,
        std::int32_t* argmax_ids,
        bool is_draft,
        bool use_top2_margin,
        std::uint32_t sample_depth,
        std::uint32_t rows_per_lane) {
        if (sampling_mode == kM5SamplingModeGreedy) {
            if (is_draft && use_top2_margin) {
                if (rk.tp_size == 2u) {
                    emit_tp2_merge(
                        rr, rr.ws.mtp_top2_vals, rr.ws.mtp_top2_ids, rows,
                        kM5MergeModeTop2Margin, sample_depth, 1u, false);
                }
            } else if (rk.tp_size == 2u) {
                emit_tp2_merge(rr, argmax_vals, argmax_ids, rows, kM5MergeModeTop1);
            }
            return;
        }
        if (sampling_mode == kM5SamplingModeGumbel) {
            if (is_draft && use_top2_margin) {
                emit_tp2_merge(
                    rr, rr.ws.mtp_top2_vals, rr.ws.mtp_top2_ids, rows,
                    kM5MergeModeTop2Margin, sample_depth, 1u, true);
            } else {
                emit_tp2_merge(
                    rr, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids, rows,
                    kM5MergeModeMaxValidate, sample_depth, rows_per_lane, true);
            }
            emit_gumbel_sample_ops(rr, rows, argmax_vals, argmax_ids);
            if (rk.tp_size == 2u) {
                emit_tp2_merge(rr, argmax_vals, argmax_ids, rows, kM5MergeModeTop1);
            }
        }
    }

    Status commit(const M5McuPlanKey& key, CachedPlanSlice slice) {
        const std::uint32_t total_nodes = static_cast<std::uint32_t>(h_plan.size());
        if (total_nodes == 0u || entry_pc + total_nodes > kM5MaxPlanNodes) {
            return Status::unsupported("mistral5 mcu_v2: plan exceeds kMcuMaxNodes", __FILE__, __LINE__);
        }
        if (rk.arg_arena_used + host_args.size() > kM5ArgArenaBytes) {
            return Status::unsupported("mistral5 mcu_v2: plan exceeds arg arena budget", __FILE__, __LINE__);
        }
        if (!host_args.empty()) {
            if (hipMemcpyAsync(rk.dev_arg_arena + rk.arg_arena_used, host_args.data(), host_args.size(),
                               hipMemcpyHostToDevice, rk.session.copy_stream()) != hipSuccess) {
                rk.poison();
                return Status::hip_error("hipMemcpyAsync(m5 mcu_v2 arg arena)", "upload failed", __FILE__, __LINE__);
            }
        }
        Status st = rk.session.upload_plan_slice(
            entry_pc, h_plan.data(), h_srcs.data(), h_bind.data(), total_nodes);
        if (!st.ok()) {
            rk.poison();
            return st;
        }

        slice.entry_pc = entry_pc;
        slice.stop_pc = entry_pc + total_nodes;
        slice.node_count = total_nodes;
        rk.arg_arena_used += align_up_16(host_args.size());
        rk.plan_cursor += total_nodes;
        rk.plans.emplace(key, slice);
        ++rk.plan_builds;
        return Status::make_ok();
    }
};

Status run_epoch_and_read_output(
    RankMcuV2& rk,
    std::uint32_t active_rows,
    std::uint32_t entry_pc,
    std::uint32_t stop_pc,
    std::uint32_t host_timeout_ms,
    M5McuHostOutput& out_result) {
    auto* sig = rk.session.signals_host();
    const std::uint32_t epoch = rk.session.next_epoch();
    std::atomic_ref<std::uint32_t>(sig[2]).store(0u, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(sig[3]).store(active_rows, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(sig[4]).store(entry_pc, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(sig[5]).store(stop_pc, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(sig[0]).store(epoch, std::memory_order_release);

    std::uint32_t kicks = 0u;
    Status est = rk.session.wait_epoch_done(epoch, host_timeout_ms, &kicks);
    if (!est.ok()) {
        rk.poison();
        return est;
    }
    const std::uint32_t res_code = std::atomic_ref<std::uint32_t>(sig[2]).load(std::memory_order_acquire);
    if (res_code != 0u) {
        rk.poison();
        const std::string msg = "mistral5 mcu_v2: FSM fault code " + std::to_string(res_code);
        return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    out_result = *rk.host_out;
    if (out_result.stop_reason == static_cast<std::uint32_t>(M5StopReason::Timeout) ||
        out_result.stop_reason == static_cast<std::uint32_t>(M5StopReason::Abort)) {
        rk.poison();
        return Status::invalid_state("mistral5: P2P team aborted (GPU-MCU v2 watchdog)",
                                     __FILE__, __LINE__);
    }
    if (out_result.stop_reason == static_cast<std::uint32_t>(M5StopReason::NanInf)) {
        return Status::invalid_state("mistral5 mcu_v2: non-finite logits or argmax detected",
                                     __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}

std::unordered_map<std::string, M5HsacoSymbolEntry> build_m5_hsaco_symbol_catalog() {
    std::unordered_map<std::string, M5HsacoSymbolEntry> catalog;
    const auto imgs = m5_hsaco_images();
    for (std::uint32_t i = 0u; i < kM5ModuleCount; ++i) {
        index_elf_symbols(imgs[i].data, imgs[i].bytes, i, catalog);
    }
    return catalog;
}

bool resolve_mistral5_mcu_env_enabled(Mistral5McuMode mode) noexcept {
    if (mode == Mistral5McuMode::On) return true;
    if (mode == Mistral5McuMode::Off) return false;
    const char* env = std::getenv("SHELF_MISTRAL5_MCU");
    if (env == nullptr || env[0] == '\0') {
        return resolve_mistral5_mcu_enabled_from(mode, std::nullopt);
    }
    return resolve_mistral5_mcu_enabled_from(mode, std::string_view(env));
}

struct Mistral5McuV2Runtime::Impl {
    std::uint32_t tp_size = 1u;
    std::uint32_t max_burst_steps = kM5DefaultBurstSteps;
    std::uint32_t queue_ahead_depth = kM5DefaultQueueAhead;
    std::uint32_t doorbell_batch = kM5DefaultDoorbellBatch;
    std::uint32_t host_timeout_ms = kM5DefaultHostTimeoutMs;
    bool enable_nobarrier = true;
    std::unordered_map<std::string, M5HsacoSymbolEntry> catalog;
    std::vector<std::unique_ptr<RankMcuV2>> ranks;
    std::atomic<std::uint64_t> fallbacks{0u};
    bool shut_down = false;
    bool safe = false;

    Status shutdown() noexcept {
        if (shut_down) return Status::make_ok();
        shut_down = true;
        Status first = Status::make_ok();
        safe = true;
        for (auto& r : ranks) {
            if (!r || r->device_id < 0) continue;
            r->initialized = false;
            auto guard = gpu::ScopedDevice::create(r->device_id);
            const Status st = guard.ok() ? r->session.stop_and_drain_for_shutdown() : guard.status();
            if (!st.ok() && first.ok()) first = st;
            if (!guard.ok() || !r->session.safe_to_free()) safe = false;
        }
        if (!safe) {
            for (auto& r : ranks) (void)r.release();
            return first.ok() ? Status::invalid_state(
                "mistral5 mcu_v2: rank drain incomplete, retaining GPU resources", __FILE__, __LINE__) : first;
        }
        for (auto& r : ranks) {
            if (!r || r->device_id < 0) continue;
            const Status st = r->release_resources();
            if (!st.ok() && first.ok()) first = st;
        }
        return first;
    }
};

Mistral5McuV2Runtime::Mistral5McuV2Runtime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

Mistral5McuV2Runtime::~Mistral5McuV2Runtime() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<Mistral5McuV2Runtime>> Mistral5McuV2Runtime::create(
    const Residency& residency) {
    if (residency.ranks.size() != residency.tp_size || residency.tp_size == 0u || residency.tp_size > 2u) {
        return Status::unsupported("mistral5 mcu_v2: supports TP=1 or TP=2", __FILE__, __LINE__);
    }
    if (residency.tp_size == 2u && (!residency.p2p_enabled || !residency.abort_host)) {
        return Status::unsupported("mistral5 mcu_v2: TP=2 requires P2P", __FILE__, __LINE__);
    }

    auto impl = std::make_unique<Impl>();
    impl->tp_size = residency.tp_size;
    impl->max_burst_steps = read_u32_env("SHELF_MISTRAL5_MCU_BURST", kM5DefaultBurstSteps, 1u, kM5ArMaxBurstSteps);
    impl->queue_ahead_depth = read_u32_env("SHELF_MISTRAL5_MCU_QUEUE_AHEAD", kM5DefaultQueueAhead, 16u, 512u);
    impl->doorbell_batch = read_u32_env("SHELF_MISTRAL5_MCU_DB_BATCH", kM5DefaultDoorbellBatch, 1u, 64u);
    impl->host_timeout_ms = read_u32_env("SHELF_MISTRAL5_MCU_TIMEOUT_MS", kM5DefaultHostTimeoutMs, 1000u, 300000u);
    impl->enable_nobarrier = read_bool_env("SHELF_MISTRAL5_MCU_NOBARRIER", true);
    impl->catalog = build_m5_hsaco_symbol_catalog();
    impl->ranks.reserve(residency.tp_size);
    for (std::uint32_t r = 0u; r < residency.tp_size; ++r) {
        impl->ranks.push_back(std::make_unique<RankMcuV2>());
    }

    const auto imgs = m5_hsaco_images();
    std::array<std::string, kM5ModuleCount> anchor_syms{};
    for (const auto& [k, e] : impl->catalog) {
        if (e.module_index < kM5ModuleCount && anchor_syms[e.module_index].empty()) {
            anchor_syms[e.module_index] = e.mangled_name;
        }
    }
    anchor_syms[kCtrlModuleIdx] = kM5ArStepAdvanceSymbol;

    auto cleanup_all = [&]() {
        const Status st = impl->shutdown();
        if (!st.ok()) std::fprintf(stderr, "mistral5 mcu_v2: %s\n", st.message().c_str());
    };

    const Mistral5Config& cfg = residency.config;
    const std::uint32_t hist = cfg.gdp.conv_kernel_size > 1u ? (cfg.gdp.conv_kernel_size - 1u) : 1u;

    for (std::uint32_t r = 0u; r < residency.tp_size; ++r) {
        auto& rk = *impl->ranks[r];
        const auto& rr = residency.ranks[r];
        rk.device_id = rr.device_id;
        rk.abort_host = residency.abort_host;
        rk.tp_rank = r;
        rk.tp_size = residency.tp_size;
        rk.model_dim = cfg.dim;
        rk.vocab_size = cfg.vocab_size;
        rk.expert_latent_dim = cfg.moe.expert_latent_dim;
        auto guard_r = gpu::ScopedDevice::create(rk.device_id);
        if (!guard_r.ok()) {
            cleanup_all();
            return guard_r.status();
        }

        Status st = rk.session.init_noncoop_substrate(rk.device_id, 1u, mcu::kAqlDefaultQueueSize);
        if (!st.ok()) {
            cleanup_all();
            return st;
        }
        auto& q = rk.session.queue();
        for (std::uint32_t m = 0u; m < kM5ModuleCount; ++m) {
            if (imgs[m].data == nullptr || imgs[m].bytes == 0u || anchor_syms[m].empty()) {
                cleanup_all();
                return Status::invalid_state("mistral5 mcu_v2: missing HSACO module or anchor symbol",
                                             __FILE__, __LINE__);
            }
            auto mod_r = mcu::GpuMcuAqlCodeObject::load_memory(
                q, imgs[m].data, imgs[m].bytes, anchor_syms[m].c_str());
            if (!mod_r.ok()) {
                cleanup_all();
                return mod_r.status();
            }
            rk.mods[m] = mod_r.release();
            rk.mod_loaded[m] = true;
        }
        for (std::uint16_t ci = 0u; ci < kVarFirstDynamic; ++ci) {
            auto km_r = rk.mods[kCtrlModuleIdx].resolve_symbol(q, kCtrlSymbols[ci]);
            if (!km_r.ok()) {
                cleanup_all();
                return km_r.status();
            }
            rk.ctrl_meta[ci] = km_r.value();
        }

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = kM5MaxPlanNodes;
        tspec.variant_count = kM5MaxVariants;
        tspec.ptr_slots = 4u;
        tspec.kernarg_slots = kM5KernargSlots;
        tspec.kernarg_slot_stride = kM5KernargSlotStride;
        tspec.completion_count = 4u;
        st = rk.session.allocate_tables(tspec);
        if (!st.ok()) {
            cleanup_all();
            return st;
        }

        hipError_t aerr = hipSuccess;
        if ((aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_arg_arena), kM5ArgArenaBytes)) != hipSuccess ||
            (aerr = hipExtMallocWithFlags(reinterpret_cast<void**>(&rk.fg_ctrl_aux), sizeof(M5FgCtrlAux),
                                          hipDeviceMallocFinegrained)) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_loop_state), sizeof(M5McuLoopState))) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_gumbel_params), sizeof(M5GumbelDynParams))) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_gdp_table), sizeof(M5GdpCommitTable))) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_aux_epoch), sizeof(std::uint32_t))) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_continue_flag_ptr_arg), sizeof(mcu::McuPtrArg))) != hipSuccess ||
            (aerr = hipMalloc(reinterpret_cast<void**>(&rk.dev_next_branch_pc_ptr_arg), sizeof(mcu::McuPtrArg))) != hipSuccess ||
            (aerr = hipHostMalloc(reinterpret_cast<void**>(&rk.host_out), sizeof(M5McuHostOutput),
                                  hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (aerr = hipHostGetDevicePointer(reinterpret_cast<void**>(&rk.dev_host_out), rk.host_out, 0u)) != hipSuccess) {
            cleanup_all();
            return Status::hip_error("hipMalloc(m5 mcu_v2)", hipGetErrorString(aerr), __FILE__, __LINE__);
        }

        const mcu::McuPtrArg cont_ptr{reinterpret_cast<std::uint64_t>(&rk.dev_loop_state->continue_flag)};
        const mcu::McuPtrArg br_ptr{reinterpret_cast<std::uint64_t>(&rk.dev_loop_state->next_branch_pc)};
        M5GdpCommitTable h_gdp{};
        if (cfg.gdp.enabled && !rr.state.gdp_ssm_states.empty() &&
            rr.state.gdp_ssm_snapshots.size() == rr.state.gdp_ssm_states.size() &&
            rr.state.gdp_ssm_states.size() <= kM5MaxGdpLayers) {
            h_gdp.num_layers = static_cast<std::uint32_t>(rr.state.gdp_ssm_states.size());
            h_gdp.ssm_elems =
                static_cast<std::uint64_t>(rr.tp.local_gdp_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
            h_gdp.q_elems =
                static_cast<std::uint64_t>(rr.tp.local_gdp_qk_heads) * cfg.gdp.qk_head_dim * hist;
            h_gdp.k_elems = h_gdp.q_elems * cfg.gdp.num_householder;
            h_gdp.v_elems =
                static_cast<std::uint64_t>(rr.tp.local_gdp_v_heads) * cfg.gdp.num_householder * cfg.gdp.v_head_dim * hist;
            for (std::uint32_t gi = 0u; gi < h_gdp.num_layers; ++gi) {
                h_gdp.ssm_snaps[gi] = rr.state.gdp_ssm_snapshots[gi];
                h_gdp.ssm_states[gi] = rr.state.gdp_ssm_states[gi];
                h_gdp.q_snaps[gi] = rr.state.gdp_q_conv_snapshots[gi];
                h_gdp.q_states[gi] = rr.state.gdp_q_conv_states[gi];
                h_gdp.k_snaps[gi] = rr.state.gdp_k_conv_snapshots[gi];
                h_gdp.k_states[gi] = rr.state.gdp_k_conv_states[gi];
                h_gdp.v_snaps[gi] = rr.state.gdp_v_conv_snapshots[gi];
                h_gdp.v_states[gi] = rr.state.gdp_v_conv_states[gi];
            }
            rk.gdp_table_valid = true;
        }

        if (hipMemsetAsync(rk.fg_ctrl_aux, 0, sizeof(M5FgCtrlAux), rk.session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(rk.dev_loop_state, 0, sizeof(M5McuLoopState), rk.session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(rk.dev_gumbel_params, 0, sizeof(M5GumbelDynParams), rk.session.copy_stream()) != hipSuccess ||
            hipMemcpyAsync(rk.dev_gdp_table, &h_gdp, sizeof(h_gdp),
                           hipMemcpyHostToDevice, rk.session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(rk.dev_aux_epoch, 0, sizeof(std::uint32_t), rk.session.copy_stream()) != hipSuccess ||
            hipMemcpyAsync(rk.dev_continue_flag_ptr_arg, &cont_ptr, sizeof(cont_ptr),
                           hipMemcpyHostToDevice, rk.session.copy_stream()) != hipSuccess ||
            hipMemcpyAsync(rk.dev_next_branch_pc_ptr_arg, &br_ptr, sizeof(br_ptr),
                           hipMemcpyHostToDevice, rk.session.copy_stream()) != hipSuccess) {
            cleanup_all();
            return Status::hip_error("init mem(m5 mcu_v2)", "memset/memcpy failed", __FILE__, __LINE__);
        }
        std::memset(rk.host_out, 0, sizeof(M5McuHostOutput));

        std::vector<mcu::McuPtrArg> h_ptrs(tspec.ptr_slots);
        h_ptrs[0] = cont_ptr;
        h_ptrs[1] = br_ptr;
        std::vector<mcu::McuPlanNode> h_plan(tspec.plan_nodes);
        std::vector<mcu::McuKernargSourceDesc> h_srcs(tspec.plan_nodes);
        std::vector<mcu::McuRuntimeNodeBinding> h_bind(tspec.plan_nodes);
        for (std::uint32_t i = 0u; i < tspec.plan_nodes; ++i) {
            h_plan[i].flags = mcu::kMcuNodeEnd;
            h_bind[i].enabled = 1u;
        }

        std::vector<mcu::McuKernelVariantDesc> h_vars(tspec.variant_count);
        std::vector<mcu::GpuMcuRetainedPacket> h_ret(tspec.variant_count);
        for (std::uint16_t ci = 0u; ci < kVarFirstDynamic; ++ci) {
            const auto var = mcu::make_kernel_variant(
                ci, rk.ctrl_meta[ci], 0u, kCtrlBlockX[ci], 1u,
                mcu::kMcuAgentAqlPolicy, mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u);
            h_vars[ci] = var;
            h_ret[ci] = var.packet;
        }
        for (std::uint32_t v = kVarFirstDynamic; v < tspec.variant_count; ++v) {
            auto dummy = h_vars[kVarArAdvance];
            dummy.variant_id = static_cast<std::uint16_t>(v);
            h_vars[v] = dummy;
            h_ret[v] = dummy.packet;
        }

        st = rk.session.upload_tables(
            h_ptrs.data(), h_ptrs.size(),
            h_plan.data(), h_plan.size(),
            h_vars.data(), h_vars.size(),
            h_ret.data(), h_ret.size(),
            h_srcs.data(), h_srcs.size(),
            h_bind.data(), h_bind.size());
        if (!st.ok()) {
            cleanup_all();
            return st;
        }

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x4D350001u + r;
        fspec.variant_count = kM5MaxVariants;
        fspec.lds_budget_bytes = kM5MaxVariants * static_cast<std::uint32_t>(sizeof(mcu::GpuMcuRetainedPacket));
        fspec.template_source = 2u;
        fspec.chain_max_rows = kMistral5MaxBatchRows;
        fspec.queue_ahead_depth = impl->queue_ahead_depth;
        fspec.doorbell_batch = impl->doorbell_batch;
        st = rk.session.create_and_configure_fsm(fspec);
        if (!st.ok()) {
            cleanup_all();
            return st;
        }
        st = rk.session.ensure_started(rk.session.copy_stream());
        if (!st.ok()) {
            cleanup_all();
            return st;
        }
        if (auto* hs = rk.session.fsm().host_state(); hs != nullptr) {
            std::atomic_ref<std::uint32_t>(hs->reserved5).store(rk.variant_gen, std::memory_order_release);
        }

        const auto rate_khz = mcu::gpu_wall_clock_rate_khz(rk.device_id);
        const std::uint64_t ticks_per_ms = (rate_khz.ok() && rate_khz.value() > 0)
            ? static_cast<std::uint64_t>(rate_khz.value()) : 100000ull;
        const std::uint64_t host_ticks =
            ticks_per_ms * static_cast<std::uint64_t>(impl->host_timeout_ms);
        rk.dev_timeout_ticks = compute_device_timeout_ticks(host_ticks);

        rk.vram_bytes =
            kM5ArgArenaBytes +
            sizeof(M5FgCtrlAux) +
            sizeof(M5McuLoopState) +
            sizeof(M5GumbelDynParams) +
            sizeof(M5GdpCommitTable) +
            kM5KernargSlots * kM5KernargSlotStride +
            kM5MaxPlanNodes * (sizeof(mcu::McuPlanNode) + sizeof(mcu::McuKernargSourceDesc) +
                               sizeof(mcu::McuRuntimeNodeBinding)) +
            kM5MaxVariants * (sizeof(mcu::McuKernelVariantDesc) + sizeof(mcu::GpuMcuRetainedPacket)) +
            mcu::kAqlDefaultQueueSize * mcu::kAqlPacketBytes;
        rk.initialized = true;
    }

    if (residency.tp_size == 2u) {
        impl->ranks[0]->peer_fg_ctrl_aux = impl->ranks[1]->fg_ctrl_aux;
        impl->ranks[1]->peer_fg_ctrl_aux = impl->ranks[0]->fg_ctrl_aux;
    }

    return std::unique_ptr<Mistral5McuV2Runtime>(new Mistral5McuV2Runtime(std::move(impl)));
}

Status Mistral5McuV2Runtime::shutdown() noexcept {
    return impl_ ? impl_->shutdown() : Status::make_ok();
}

bool Mistral5McuV2Runtime::safe_to_free() const noexcept {
    return !impl_ || impl_->safe;
}

void Mistral5McuV2Runtime::invalidate_top_p_plans() noexcept {
    if (!available()) return;
    for (auto& r : impl_->ranks) {
        std::erase_if(r->plans, [](const auto& item) {
            return item.first.sampling_mode == kM5SamplingModeTopP;
        });
    }
}

bool Mistral5McuV2Runtime::available() const noexcept {
    if (!impl_ || impl_->shut_down || impl_->ranks.empty()) return false;
    for (const auto& r : impl_->ranks) {
        if (!r || !r->initialized || r->poisoned) return false;
    }
    return true;
}

bool Mistral5McuV2Runtime::poisoned() const noexcept {
    if (!impl_) return false;
    for (const auto& r : impl_->ranks) {
        if (r && r->poisoned) return true;
    }
    return false;
}

std::uint32_t Mistral5McuV2Runtime::configured_max_burst_steps() const noexcept {
    return impl_ ? impl_->max_burst_steps : 1u;
}

bool Mistral5McuV2Runtime::has_plan(std::uint32_t rank, const M5McuPlanKey& key) const noexcept {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) return false;
    return impl_->ranks[rank]->plans.find(key) != impl_->ranks[rank]->plans.end();
}

Status Mistral5McuV2Runtime::build_and_cache_plan(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const std::vector<mcu::RecordedKernelLaunch>& recorded,
    const std::vector<mcu::RecordedKernelLaunch>& top_p_prep_recorded,
    const float* top_p_full_logits) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    if (recorded.empty()) {
        return Status::invalid_argument("mistral5 mcu_v2: empty recorded plan", __FILE__, __LINE__);
    }

    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    const std::uint32_t est_nodes =
        static_cast<std::uint32_t>(recorded.size() + top_p_prep_recorded.size()) + 16u;
    const std::size_t est_arena = static_cast<std::size_t>(est_nodes) * kM5KernargSlotStride + 16384u;
    if (rk.plan_cursor + est_nodes > kM5MaxPlanNodes ||
        rk.arg_arena_used + est_arena > kM5ArgArenaBytes ||
        rk.next_variant_id + 48u > kM5MaxVariants) {
        rk.reset_plan_cache();
    }

    PlanBuilder pb{rk, impl_->catalog, impl_->enable_nobarrier, rk.plan_cursor,
                   reinterpret_cast<std::uint64_t>(rk.dev_arg_arena) + rk.arg_arena_used,
                   {}, {}, {}, {}};
    pb.h_plan.reserve(est_nodes);
    pb.h_srcs.reserve(est_nodes);
    pb.h_bind.reserve(est_nodes);
    pb.host_args.reserve(std::min<std::size_t>(est_arena, 1024u * 1024u));

    Status st = pb.emit_recorded(recorded, true);
    if (!st.ok()) return st;

    float* argmax_vals = key.batched ? rr.ws.batch_argmax->values : rr.ws.tp_argmax_vals;
    std::int32_t* argmax_ids = key.batched ? rr.ws.batch_argmax->ids : rr.ws.tp_argmax_ids;

    if (key.sampling_mode == kM5SamplingModeTopP) {
        if (rk.tp_size == 2u) {
            pb.emit_tp2_merge(rr, nullptr, nullptr, key.rows, kM5MergeModeBarrierOnly);
        }
        if (rk.tp_rank == 0u) {
            if (!top_p_prep_recorded.empty()) {
                st = pb.emit_recorded(top_p_prep_recorded, false);
                if (!st.ok()) return st;
            }
            const float* full_logits = (rk.tp_size == 1u) ? rr.ws.logits_f32 : top_p_full_logits;
            if (full_logits == nullptr) {
                return Status::invalid_argument("mistral5 mcu_v2: null top_p full_logits", __FILE__, __LINE__);
            }
            float* first_vals = reinterpret_cast<float*>(rr.ws.tp_reduce_buf);
            const std::int32_t* first_ids = reinterpret_cast<const std::int32_t*>(first_vals + key.rows);
            M5TopPSampleDynArgs ta{};
            ta.full_logits = full_logits;
            ta.row_max = rr.ws.tp_argmax_vals;
            ta.row_status = rr.ws.tp_argmax_ids;
            ta.first_ids = first_ids;
            ta.out_vals = argmax_vals;
            ta.out_ids = argmax_ids;
            ta.params = rk.dev_gumbel_params;
            ta.loop_state = rk.dev_loop_state;
            ta.vocab_size = rk.vocab_size;
            pb.emit_ctrl_direct(kVarTopPDyn, dim3(key.rows, 1u, 1u), ta);
        }
        if (rk.tp_size == 2u) {
            pb.emit_tp2_merge(rr, argmax_vals, argmax_ids, key.rows, kM5MergeModeBcastTokens);
        }
    } else {
        pb.emit_sampling_epilogue(
            rr, key.rows, key.sampling_mode, argmax_vals, argmax_ids,
            false, false, 0u, 1u);
    }

    M5ArStepAdvanceArgs aargs{};
    aargs.local_vals = argmax_vals;
    aargs.local_ids = argmax_ids;
    aargs.step_desc = key.batched ? nullptr : rr.ws.step_desc;
    aargs.batch_desc = key.batched ? rr.ws.batch_desc : nullptr;
    aargs.loop_state = rk.dev_loop_state;
    aargs.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
    aargs.host_out = rk.dev_host_out;
    aargs.abort_device = rr.abort_device;
    pb.emit_ctrl_chained(kVarArAdvance, dim3(1u, 1u, 1u), aargs);
    pb.emit_wait_chain();
    pb.emit_branch_binary(pb.entry_pc, rk.dev_continue_flag_ptr_arg);
    pb.emit_end();

    CachedPlanSlice slice{};
    slice.pc_d1_bucket.fill(0xFFFFu);
    return pb.commit(key, slice);
}

Status Mistral5McuV2Runtime::build_and_cache_single_mtp_plan(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const M5SingleMtpRecordedSubplans& subplans) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    if (key.max_k == 0u || key.max_k > 3u) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid single MTP max_k", __FILE__, __LINE__);
    }
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    std::size_t est_nodes = 64u;
    for (const auto& v : subplans.draft0) est_nodes += v.size() + 10u;
    for (const auto& v : subplans.draft_next) est_nodes += v.size() + 12u;
    for (const auto& v : subplans.verify) est_nodes += v.size() + 14u;
    const std::size_t est_arena = est_nodes * kM5KernargSlotStride + 32768u;
    if (rk.plan_cursor + est_nodes > kM5MaxPlanNodes ||
        rk.arg_arena_used + est_arena > kM5ArgArenaBytes ||
        rk.next_variant_id + 48u > kM5MaxVariants) {
        rk.reset_plan_cache();
    }

    PlanBuilder pb{rk, impl_->catalog, impl_->enable_nobarrier, rk.plan_cursor,
                   reinterpret_cast<std::uint64_t>(rk.dev_arg_arena) + rk.arg_arena_used,
                   {}, {}, {}, {}};
    pb.h_plan.reserve(est_nodes);
    pb.h_srcs.reserve(est_nodes);
    pb.h_bind.reserve(est_nodes);
    pb.host_args.reserve(std::min<std::size_t>(est_arena, 2u * 1024u * 1024u));

    CachedPlanSlice slice{};
    slice.pc_d1_bucket.fill(0xFFFFu);
    std::vector<std::size_t> branch_patch_indices;

    std::vector<std::size_t> draft0_last_nodes;
    for (std::uint32_t r = 0u; r < 4u; ++r) {
        if (subplans.draft0[r].empty()) continue;
        slice.pc_draft0[r] = pb.cur_pc();
        Status st = pb.emit_recorded(subplans.draft0[r], true);
        if (!st.ok()) return st;
        draft0_last_nodes.push_back(pb.h_plan.size() - 1u);
    }
    const std::uint32_t pc_d0_epi = pb.cur_pc();
    for (const std::size_t idx : draft0_last_nodes) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_d0_epi);
    }
    pb.emit_sampling_epilogue(
        rr, 1u, key.sampling_mode, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
        true, true, 0u, 1u);
    {
        M5MtpSingleDraftDecideArgs da{};
        da.local_vals = (key.sampling_mode == kM5SamplingModeGreedy)
            ? rr.ws.mtp_top2_vals : rr.ws.tp_argmax_vals;
        da.local_ids = (key.sampling_mode == kM5SamplingModeGreedy)
            ? rr.ws.mtp_top2_ids : rr.ws.tp_argmax_ids;
        da.step_desc = rr.ws.step_desc;
        da.loop_state = rk.dev_loop_state;
        da.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        da.host_out = rk.dev_host_out;
        da.abort_device = rr.abort_device;
        da.depth = 0u;
        pb.emit_ctrl_chained(kVarMtpSingleDraft, dim3(1u, 1u, 1u), da);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    for (std::uint32_t d = 1u; d < key.max_k; ++d) {
        if (subplans.draft_next[d - 1u].empty()) continue;
        slice.pc_draft_next[d - 1u] = pb.cur_pc();
        M5CopyBf16RowsArgs ca{};
        ca.src = rr.ws.mtp_hidden_out;
        ca.dst = rr.ws.mtp_prev_hidden;
        ca.loop_state = rk.dev_loop_state;
        ca.dim = rk.model_dim;
        ca.mode = 0u;
        ca.signal_chain = 0u;
        pb.emit_ctrl_direct(kVarCopyBf16Rows, dim3(16u, 1u, 1u), ca);

        Status st = pb.emit_recorded(subplans.draft_next[d - 1u], true);
        if (!st.ok()) return st;

        pb.emit_sampling_epilogue(
            rr, 1u, key.sampling_mode, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
            true, true, d, 1u);

        M5MtpSingleDraftDecideArgs da{};
        da.local_vals = (key.sampling_mode == kM5SamplingModeGreedy)
            ? rr.ws.mtp_top2_vals : rr.ws.tp_argmax_vals;
        da.local_ids = (key.sampling_mode == kM5SamplingModeGreedy)
            ? rr.ws.mtp_top2_ids : rr.ws.tp_argmax_ids;
        da.step_desc = rr.ws.step_desc;
        da.loop_state = rk.dev_loop_state;
        da.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        da.host_out = rk.dev_host_out;
        da.abort_device = rr.abort_device;
        da.depth = d;
        pb.emit_ctrl_chained(kVarMtpSingleDraft, dim3(1u, 1u, 1u), da);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    std::vector<std::size_t> verify_last_nodes;
    for (std::uint32_t k = 1u; k <= key.max_k; ++k) {
        if (subplans.verify[k - 1u].empty()) continue;
        slice.pc_verify[k] = pb.cur_pc();
        Status st = pb.emit_recorded(subplans.verify[k - 1u], true);
        if (!st.ok()) return st;
        const std::uint32_t m_rows = k + 1u;
        pb.emit_sampling_epilogue(
            rr, m_rows, key.sampling_mode, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
            false, false, 0u, m_rows);
        verify_last_nodes.push_back(pb.h_plan.size() - 1u);
    }
    const std::uint32_t pc_verify_epi = pb.cur_pc();
    for (const std::size_t idx : verify_last_nodes) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_verify_epi);
    }
    {
        M5MtpSingleVerifyAcceptArgs va{};
        va.local_vals = rr.ws.tp_argmax_vals;
        va.local_ids = rr.ws.tp_argmax_ids;
        va.step_desc = rr.ws.step_desc;
        va.loop_state = rk.dev_loop_state;
        va.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        va.host_out = rk.dev_host_out;
        va.abort_device = rr.abort_device;
        pb.emit_ctrl_direct(kVarMtpSingleVerify, dim3(1u, 1u, 1u), va);
    }
    if (rk.gdp_table_valid) {
        M5GdpCommitAllArgs ga{};
        ga.table = rk.dev_gdp_table;
        ga.loop_state = rk.dev_loop_state;
        pb.emit_ctrl_direct(kVarGdpCommitAll, dim3(128u, 1u, 1u), ga);
    }
    {
        M5CopyBf16RowsArgs ca{};
        ca.src = rr.ws.final_hidden;
        ca.dst = rr.ws.mtp_prev_hidden;
        ca.loop_state = rk.dev_loop_state;
        ca.dim = rk.model_dim;
        ca.mode = 1u;
        ca.signal_chain = 1u;
        pb.emit_ctrl_chained(kVarCopyBf16Rows, dim3(16u, 1u, 1u), ca);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    const std::uint32_t pc_end = pb.cur_pc();
    pb.emit_end();
    for (const std::size_t idx : branch_patch_indices) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_end);
    }
    return pb.commit(key, slice);
}

Status Mistral5McuV2Runtime::build_and_cache_batch_mtp_plan(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const M5BatchMtpRecordedSubplans& subplans) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    if (key.max_k == 0u || key.max_k > 3u || subplans.d1_buckets.empty() ||
        subplans.scatter_prev_hidden.empty()) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid batch MTP subplans", __FILE__, __LINE__);
    }
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    std::size_t est_nodes = 64u;
    for (const auto& [r_d1, v] : subplans.d1_buckets) est_nodes += v.size() + 2u;
    for (const auto& v : subplans.draft_next) est_nodes += v.size() + 10u;
    for (const auto& v : subplans.verify) est_nodes += v.size() + 12u;
    est_nodes += subplans.scatter_prev_hidden.size();
    const std::size_t est_arena = est_nodes * kM5KernargSlotStride + 32768u;
    if (rk.plan_cursor + est_nodes > kM5MaxPlanNodes ||
        rk.arg_arena_used + est_arena > kM5ArgArenaBytes ||
        rk.next_variant_id + 48u > kM5MaxVariants) {
        rk.reset_plan_cache();
    }

    PlanBuilder pb{rk, impl_->catalog, impl_->enable_nobarrier, rk.plan_cursor,
                   reinterpret_cast<std::uint64_t>(rk.dev_arg_arena) + rk.arg_arena_used,
                   {}, {}, {}, {}};
    pb.h_plan.reserve(est_nodes);
    pb.h_srcs.reserve(est_nodes);
    pb.h_bind.reserve(est_nodes);
    pb.host_args.reserve(std::min<std::size_t>(est_arena, 2u * 1024u * 1024u));

    CachedPlanSlice slice{};
    slice.pc_d1_bucket.fill(0xFFFFu);
    std::vector<std::size_t> branch_patch_indices;
    const std::uint32_t B = key.num_lanes;

    std::vector<std::size_t> d1_last_nodes;
    for (const auto& [r_d1, launches] : subplans.d1_buckets) {
        if (r_d1 == 0u || r_d1 > kM5CtrlMaxRows || launches.empty()) continue;
        slice.pc_d1_bucket[r_d1] = pb.cur_pc();
        Status st = pb.emit_recorded(launches, true);
        if (!st.ok()) return st;
        d1_last_nodes.push_back(pb.h_plan.size() - 1u);
    }
    const std::uint32_t pc_d1_epi = pb.cur_pc();
    for (const std::size_t idx : d1_last_nodes) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_d1_epi);
    }
    pb.emit_sampling_epilogue(
        rr, B, key.sampling_mode, rr.ws.batch_argmax->values, rr.ws.batch_argmax->ids,
        true, key.use_top2_margin, 0u, 1u);
    {
        M5MtpBatchDraftDecideArgs da{};
        da.local_vals = (key.sampling_mode == kM5SamplingModeGreedy && key.use_top2_margin)
            ? rr.ws.mtp_top2_vals : rr.ws.batch_argmax->values;
        da.local_ids = (key.sampling_mode == kM5SamplingModeGreedy && key.use_top2_margin)
            ? rr.ws.mtp_top2_ids : rr.ws.batch_argmax->ids;
        da.batch_desc = rr.ws.batch_desc;
        da.loop_state = rk.dev_loop_state;
        da.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        da.host_out = rk.dev_host_out;
        da.abort_device = rr.abort_device;
        da.depth = 0u;
        da.use_top2_margin = key.use_top2_margin ? 1u : 0u;
        pb.emit_ctrl_chained(kVarMtpBatchDraft, dim3(1u, 1u, 1u), da);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    for (std::uint32_t d = 1u; d < key.max_k; ++d) {
        if (subplans.draft_next[d - 1u].empty()) continue;
        slice.pc_draft_next[d - 1u] = pb.cur_pc();
        Status st = pb.emit_recorded(subplans.draft_next[d - 1u], true);
        if (!st.ok()) return st;
        pb.emit_sampling_epilogue(
            rr, B, key.sampling_mode, rr.ws.batch_argmax->values, rr.ws.batch_argmax->ids,
            true, key.use_top2_margin, d, 1u);
        M5MtpBatchDraftDecideArgs da{};
        da.local_vals = (key.sampling_mode == kM5SamplingModeGreedy && key.use_top2_margin)
            ? rr.ws.mtp_top2_vals : rr.ws.batch_argmax->values;
        da.local_ids = (key.sampling_mode == kM5SamplingModeGreedy && key.use_top2_margin)
            ? rr.ws.mtp_top2_ids : rr.ws.batch_argmax->ids;
        da.batch_desc = rr.ws.batch_desc;
        da.loop_state = rk.dev_loop_state;
        da.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        da.host_out = rk.dev_host_out;
        da.abort_device = rr.abort_device;
        da.depth = d;
        da.use_top2_margin = key.use_top2_margin ? 1u : 0u;
        pb.emit_ctrl_chained(kVarMtpBatchDraft, dim3(1u, 1u, 1u), da);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    std::vector<std::size_t> verify_last_nodes;
    for (std::uint32_t k = 1u; k <= key.max_k; ++k) {
        if (subplans.verify[k - 1u].empty()) continue;
        slice.pc_verify[k] = pb.cur_pc();
        Status st = pb.emit_recorded(subplans.verify[k - 1u], true);
        if (!st.ok()) return st;
        const std::uint32_t v_rows = B * (k + 1u);
        pb.emit_sampling_epilogue(
            rr, v_rows, key.sampling_mode, rr.ws.batch_argmax->values, rr.ws.batch_argmax->ids,
            false, false, 0u, k + 1u);
        verify_last_nodes.push_back(pb.h_plan.size() - 1u);
    }
    const std::uint32_t pc_verify_epi = pb.cur_pc();
    for (const std::size_t idx : verify_last_nodes) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_verify_epi);
    }
    {
        M5MtpBatchVerifyAcceptArgs va{};
        va.local_vals = rr.ws.batch_argmax->values;
        va.local_ids = rr.ws.batch_argmax->ids;
        va.keep_counts_dev = rr.state.keep_counts_dev;
        va.loop_state = rk.dev_loop_state;
        va.gumbel_params = (key.sampling_mode != kM5SamplingModeGreedy) ? rk.dev_gumbel_params : nullptr;
        va.host_out = rk.dev_host_out;
        va.abort_device = rr.abort_device;
        pb.emit_ctrl_direct(kVarMtpBatchVerify, dim3(1u, 1u, 1u), va);
    }
    {
        Status st = pb.emit_recorded(subplans.scatter_prev_hidden, false);
        if (!st.ok()) return st;
    }
    {
        M5MtpBatchCommitNextDescArgs ca{};
        ca.batch_desc = rr.ws.batch_desc;
        ca.loop_state = rk.dev_loop_state;
        pb.emit_ctrl_chained(kVarMtpBatchCommitDesc, dim3(1u, 1u, 1u), ca);
        pb.emit_wait_chain();
        branch_patch_indices.push_back(pb.h_plan.size());
        pb.emit_branch_indirect(rk.dev_next_branch_pc_ptr_arg, 0u);
    }

    const std::uint32_t pc_end = pb.cur_pc();
    pb.emit_end();
    for (const std::size_t idx : branch_patch_indices) {
        pb.h_plan[idx].next = static_cast<std::uint16_t>(pc_end);
    }
    return pb.commit(key, slice);
}

Status Mistral5McuV2Runtime::execute_single_slot(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const Mistral5StepDescriptor& init_desc,
    std::uint32_t dsa_topk,
    std::uint32_t burst_limit,
    bool ignore_eos,
    std::int32_t eos_token_id,
    bool sync_hip_stream,
    M5McuHostOutput& out_result,
    const M5GumbelDynParams* gumbel_params) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    auto pit = rk.plans.find(key);
    if (pit == rk.plans.end()) {
        return Status::invalid_state("mistral5 mcu_v2: plan not cached", __FILE__, __LINE__);
    }
    const CachedPlanSlice& slice = pit->second;
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    M5McuLoopState init_ls{};
    init_ls.max_burst_steps = std::max(1u, std::min(burst_limit, kM5ArMaxBurstSteps));
    init_ls.num_lanes = 1u;
    init_ls.ignore_eos_mask = ignore_eos ? 1u : 0u;
    init_ls.eos_token_id = eos_token_id;
    init_ls.dcp_rank = rr.dcp.dcp_rank;
    init_ls.dcp_world = rr.dcp.dcp_world;
    init_ls.dcp_page_size = rr.dcp.page_size;
    init_ls.dsa_topk = dsa_topk;
    init_ls.single_slot_mode = 1u;
    init_ls.tp_size = rk.tp_size;
    init_ls.sampling_mode = key.sampling_mode;

    hipStream_t prep_stream = sync_hip_stream ? rr.stream : rk.session.copy_stream();
    if (hipMemcpyAsync(rr.ws.step_desc, &init_desc, sizeof(Mistral5StepDescriptor),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        hipMemcpyAsync(rk.dev_loop_state, &init_ls, sizeof(M5McuLoopState),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        (gumbel_params != nullptr &&
         hipMemcpyAsync(rk.dev_gumbel_params, gumbel_params, sizeof(M5GumbelDynParams),
                        hipMemcpyHostToDevice, prep_stream) != hipSuccess)) {
        rk.poison();
        return Status::hip_error("hipMemcpyAsync(m5 mcu_v2 prep)", "H2D failed", __FILE__, __LINE__);
    }
    Status wst = rk.session.wait_stream(prep_stream, impl_->host_timeout_ms);
    if (!wst.ok()) {
        std::fprintf(stderr, "mistral5 mcu_v2: wait_stream failed (rank=%u mode=single_ar sync_hip=%u rows=%u samp=%u): %s\n",
                     rank, sync_hip_stream ? 1u : 0u, key.rows, key.sampling_mode, wst.message().c_str());
        rk.poison();
        return wst;
    }

    Status st = run_epoch_and_read_output(
        rk, key.rows, slice.entry_pc, slice.stop_pc, impl_->host_timeout_ms, out_result);
    if (!st.ok()) return st;
    ++rk.epochs;
    ++rk.plan_hits;
    rk.burst_steps += out_result.steps_completed;
    if (key.sampling_mode != kM5SamplingModeGreedy) ++rk.sampling_epochs;
    return Status::make_ok();
}

Status Mistral5McuV2Runtime::execute_batch(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const Mistral5BatchDescriptor& init_desc,
    std::uint32_t burst_limit,
    std::uint32_t ignore_eos_mask,
    std::int32_t eos_token_id,
    bool sync_hip_stream,
    M5McuHostOutput& out_result,
    const M5GumbelDynParams* gumbel_params) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    auto pit = rk.plans.find(key);
    if (pit == rk.plans.end()) {
        return Status::invalid_state("mistral5 mcu_v2: plan not cached", __FILE__, __LINE__);
    }
    const CachedPlanSlice& slice = pit->second;
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    M5McuLoopState init_ls{};
    init_ls.max_burst_steps = std::max(1u, std::min(burst_limit, kM5ArMaxBurstSteps));
    init_ls.num_lanes = init_desc.num_lanes;
    init_ls.ignore_eos_mask = ignore_eos_mask;
    init_ls.eos_token_id = eos_token_id;
    init_ls.dcp_rank = rr.dcp.dcp_rank;
    init_ls.dcp_world = rr.dcp.dcp_world;
    init_ls.dcp_page_size = rr.dcp.page_size;
    init_ls.single_slot_mode = 0u;
    init_ls.tp_size = rk.tp_size;
    init_ls.sampling_mode = key.sampling_mode;

    hipStream_t prep_stream = sync_hip_stream ? rr.stream : rk.session.copy_stream();
    if (hipMemcpyAsync(rr.ws.batch_desc, &init_desc, sizeof(Mistral5BatchDescriptor),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        hipMemcpyAsync(rk.dev_loop_state, &init_ls, sizeof(M5McuLoopState),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        (gumbel_params != nullptr &&
         hipMemcpyAsync(rk.dev_gumbel_params, gumbel_params, sizeof(M5GumbelDynParams),
                        hipMemcpyHostToDevice, prep_stream) != hipSuccess)) {
        rk.poison();
        return Status::hip_error("hipMemcpyAsync(m5 mcu_v2 batch prep)", "H2D failed", __FILE__, __LINE__);
    }
    Status wst = rk.session.wait_stream(prep_stream, impl_->host_timeout_ms);
    if (!wst.ok()) {
        std::fprintf(stderr, "mistral5 mcu_v2: wait_stream failed (rank=%u mode=batch_ar sync_hip=%u rows=%u samp=%u): %s\n",
                     rank, sync_hip_stream ? 1u : 0u, key.rows, key.sampling_mode, wst.message().c_str());
        rk.poison();
        return wst;
    }

    Status st = run_epoch_and_read_output(
        rk, key.rows, slice.entry_pc, slice.stop_pc, impl_->host_timeout_ms, out_result);
    if (!st.ok()) return st;
    ++rk.epochs;
    ++rk.plan_hits;
    rk.burst_steps += out_result.steps_completed;
    if (key.sampling_mode != kM5SamplingModeGreedy) ++rk.sampling_epochs;
    return Status::make_ok();
}

Status Mistral5McuV2Runtime::execute_single_mtp(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const M5SingleMtpExecParams& p,
    bool sync_hip_stream,
    M5McuHostOutput& out_result) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    auto pit = rk.plans.find(key);
    if (pit == rk.plans.end()) {
        return Status::invalid_state("mistral5 mcu_v2: single MTP plan not cached", __FILE__, __LINE__);
    }
    const CachedPlanSlice& slice = pit->second;
    if (p.pending_cnt == 0u || p.pending_cnt > 4u || slice.pc_draft0[p.pending_cnt - 1u] >= 0xFFFFu) {
        return Status::invalid_state("mistral5 mcu_v2: missing draft0 entry PC", __FILE__, __LINE__);
    }
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    M5McuLoopState init_ls{};
    init_ls.max_burst_steps = std::max(1u, std::min(p.burst_rounds_limit, kM5MtpMaxBurstRounds));
    init_ls.num_lanes = 1u;
    init_ls.ignore_eos_mask = p.ignore_eos ? 1u : 0u;
    init_ls.eos_token_id = p.eos_token_id;
    init_ls.dcp_rank = rr.dcp.dcp_rank;
    init_ls.dcp_world = rr.dcp.dcp_world;
    init_ls.dcp_page_size = rr.dcp.page_size;
    init_ls.dsa_topk = p.dsa_topk;
    init_ls.mtp_dsa_topk = p.mtp_dsa_topk;
    init_ls.single_slot_mode = 1u;
    init_ls.tp_size = rk.tp_size;
    init_ls.sampling_mode = p.sampling_mode;
    init_ls.mtp_mode = 1u;
    init_ls.mtp_planned_k = p.planned_k;
    init_ls.mtp_pending_cnt = p.pending_cnt;
    init_ls.mtp_pending_token = p.pending_token;
    init_ls.cur_seq = p.cur_seq;
    init_ls.committed_mtp_len = p.committed_mtp_len;
    init_ls.stop_seq_limit = p.stop_seq_limit;
    init_ls.max_remaining_tokens = p.max_remaining_tokens;
    init_ls.max_draft_cap = p.max_draft_cap;
    init_ls.verify_budget_cap = p.verify_budget_cap;
    init_ls.gdp_enabled = p.gdp_enabled ? 1u : 0u;
    init_ls.dyn_k_enabled = p.dyn_k_policy.enabled ? 1u : 0u;
    init_ls.dyn_k_spec_rounds = p.budget_state.spec_rounds;
    init_ls.dyn_k_min_rounds_k0 = p.dyn_k_policy.min_rounds_for_k0_fallback;
    init_ls.dyn_k_min_rounds_scale = p.dyn_k_policy.min_rounds_for_k_scale;
    init_ls.dyn_k_acc_ema = p.budget_state.acc_ema;
    init_ls.dyn_k_ema_alpha = p.budget_state.ema_alpha;
    init_ls.dyn_k_min_acc_any = p.dyn_k_policy.min_acc_ema_for_any_k;
    init_ls.dyn_k_min_acc_full = p.dyn_k_policy.min_acc_ema_for_full_k;
    init_ls.dyn_k_margin_thresh = p.dyn_k_policy.margin_stop_threshold;
    for (std::uint32_t i = 0u; i < 4u; ++i) init_ls.pc_draft0[i] = slice.pc_draft0[i];
    for (std::uint32_t i = 0u; i < 3u; ++i) init_ls.pc_draft_next[i] = slice.pc_draft_next[i];
    for (std::uint32_t i = 0u; i < 4u; ++i) init_ls.pc_verify[i] = slice.pc_verify[i];

    hipStream_t prep_stream = sync_hip_stream ? rr.stream : rk.session.copy_stream();
    if (hipMemcpyAsync(rr.ws.step_desc, &p.init_step_desc, sizeof(Mistral5StepDescriptor),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        hipMemcpyAsync(rk.dev_loop_state, &init_ls, sizeof(M5McuLoopState),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        (p.sampling_mode != kM5SamplingModeGreedy &&
         hipMemcpyAsync(rk.dev_gumbel_params, &p.gumbel_params, sizeof(M5GumbelDynParams),
                        hipMemcpyHostToDevice, prep_stream) != hipSuccess)) {
        rk.poison();
        return Status::hip_error("hipMemcpyAsync(m5 mcu_v2 single mtp prep)", "H2D failed", __FILE__, __LINE__);
    }
    Status wst = rk.session.wait_stream(prep_stream, impl_->host_timeout_ms);
    if (!wst.ok()) {
        std::fprintf(stderr, "mistral5 mcu_v2: wait_stream failed (rank=%u mode=single_mtp sync_hip=%u rows=%u samp=%u): %s\n",
                     rank, sync_hip_stream ? 1u : 0u, key.rows, key.sampling_mode, wst.message().c_str());
        rk.poison();
        return wst;
    }

    const std::uint32_t entry_pc = slice.pc_draft0[p.pending_cnt - 1u];
    Status st = run_epoch_and_read_output(
        rk, p.planned_k + 1u, entry_pc, slice.stop_pc, impl_->host_timeout_ms, out_result);
    if (!st.ok()) return st;
    ++rk.epochs;
    ++rk.mtp_epochs;
    ++rk.plan_hits;
    rk.mtp_rounds += out_result.steps_completed;
    rk.burst_steps += out_result.steps_completed;
    if (p.sampling_mode != kM5SamplingModeGreedy) ++rk.sampling_epochs;
    return Status::make_ok();
}

Status Mistral5McuV2Runtime::execute_batch_mtp(
    std::uint32_t rank,
    const M5McuPlanKey& key,
    const RankResidency& rr,
    const M5BatchMtpExecParams& p,
    bool sync_hip_stream,
    M5McuHostOutput& out_result) {
    if (!impl_ || rank >= impl_->ranks.size() || !impl_->ranks[rank]) {
        return Status::invalid_argument("mistral5 mcu_v2: invalid rank", __FILE__, __LINE__);
    }
    auto& rk = *impl_->ranks[rank];
    if (!rk.initialized || rk.poisoned) {
        return Status::invalid_state("mistral5 mcu_v2: rank unavailable", __FILE__, __LINE__);
    }
    auto pit = rk.plans.find(key);
    if (pit == rk.plans.end()) {
        return Status::invalid_state("mistral5 mcu_v2: batch MTP plan not cached", __FILE__, __LINE__);
    }
    const CachedPlanSlice& slice = pit->second;
    if (p.init_d1_desc.num_rows == 0u || p.init_d1_desc.num_rows > kM5CtrlMaxRows ||
        slice.pc_d1_bucket[p.init_d1_desc.num_rows] >= 0xFFFFu) {
        return Status::invalid_state("mistral5 mcu_v2: missing d1 bucket entry PC", __FILE__, __LINE__);
    }
    auto guard_r = gpu::ScopedDevice::create(rk.device_id);
    if (!guard_r.ok()) return guard_r.status();

    M5McuLoopState init_ls{};
    init_ls.max_burst_steps = std::max(1u, std::min(p.burst_rounds_limit, kM5MtpMaxBurstRounds));
    init_ls.num_lanes = p.num_lanes;
    init_ls.ignore_eos_mask = p.ignore_eos_mask;
    init_ls.eos_token_id = p.eos_token_id;
    init_ls.dcp_rank = rr.dcp.dcp_rank;
    init_ls.dcp_world = rr.dcp.dcp_world;
    init_ls.dcp_page_size = rr.dcp.page_size;
    init_ls.single_slot_mode = 0u;
    init_ls.tp_size = rk.tp_size;
    init_ls.sampling_mode = p.sampling_mode;
    init_ls.mtp_mode = 2u;
    init_ls.mtp_planned_k = p.planned_k;
    init_ls.gdp_enabled = p.gdp_enabled ? 1u : 0u;
    init_ls.mtp_batch_max_rows = p.max_batch_rows;
    init_ls.max_draft_cap = p.max_draft_cap;
    init_ls.verify_budget_cap = p.verify_budget_cap;
    init_ls.stop_seq_limit = p.lane_seq_limit[0];
    init_ls.dyn_k_enabled = p.dyn_k_policy.enabled ? 1u : 0u;
    init_ls.dyn_k_spec_rounds = p.lane0_budget_state.spec_rounds;
    init_ls.dyn_k_min_rounds_k0 = p.dyn_k_policy.min_rounds_for_k0_fallback;
    init_ls.dyn_k_min_rounds_scale = p.dyn_k_policy.min_rounds_for_k_scale;
    init_ls.dyn_k_acc_ema = p.lane0_budget_state.acc_ema;
    init_ls.dyn_k_ema_alpha = p.lane0_budget_state.ema_alpha;
    init_ls.dyn_k_min_acc_any = p.dyn_k_policy.min_acc_ema_for_any_k;
    init_ls.dyn_k_min_acc_full = p.dyn_k_policy.min_acc_ema_for_full_k;
    init_ls.dyn_k_margin_thresh = p.dyn_k_policy.margin_stop_threshold;

    for (std::uint32_t i = 0u; i < 3u; ++i) init_ls.pc_draft_next[i] = slice.pc_draft_next[i];
    for (std::uint32_t i = 0u; i < 4u; ++i) init_ls.pc_verify[i] = slice.pc_verify[i];
    for (std::uint32_t i = 0u; i <= kM5CtrlMaxRows; ++i) init_ls.pc_d1_bucket[i] = slice.pc_d1_bucket[i];
    for (std::uint32_t l = 0u; l < p.num_lanes; ++l) {
        init_ls.lane_slot[l] = p.lane_slot[l];
        init_ls.lane_seq_len[l] = p.lane_seq_len[l];
        init_ls.lane_committed_mtp_len[l] = p.lane_committed_mtp_len[l];
        init_ls.lane_seq_limit[l] = p.lane_seq_limit[l];
        init_ls.lane_max_remaining[l] = p.lane_max_remaining[l];
        init_ls.lane_gdp_ring_idx[l] = p.lane_gdp_ring_idx[l];
        init_ls.lane_pending_cnt[l] = p.lane_pending_cnt[l];
        init_ls.lane_pending_token[l] = p.lane_pending_token[l];
    }

    hipStream_t prep_stream = sync_hip_stream ? rr.stream : rk.session.copy_stream();
    if (hipMemcpyAsync(rr.ws.batch_desc, &p.init_d1_desc, sizeof(Mistral5BatchDescriptor),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        hipMemcpyAsync(rk.dev_loop_state, &init_ls, sizeof(M5McuLoopState),
                       hipMemcpyHostToDevice, prep_stream) != hipSuccess ||
        (p.sampling_mode != kM5SamplingModeGreedy &&
         hipMemcpyAsync(rk.dev_gumbel_params, &p.gumbel_params, sizeof(M5GumbelDynParams),
                        hipMemcpyHostToDevice, prep_stream) != hipSuccess)) {
        rk.poison();
        return Status::hip_error("hipMemcpyAsync(m5 mcu_v2 batch mtp prep)", "H2D failed", __FILE__, __LINE__);
    }
    Status wst = rk.session.wait_stream(prep_stream, impl_->host_timeout_ms);
    if (!wst.ok()) {
        std::fprintf(stderr, "mistral5 mcu_v2: wait_stream failed (rank=%u mode=batch_mtp sync_hip=%u rows=%u samp=%u): %s\n",
                     rank, sync_hip_stream ? 1u : 0u, key.rows, key.sampling_mode, wst.message().c_str());
        rk.poison();
        return wst;
    }

    const std::uint32_t entry_pc = slice.pc_d1_bucket[p.init_d1_desc.num_rows];
    Status st = run_epoch_and_read_output(
        rk, p.num_lanes * (p.planned_k + 1u), entry_pc, slice.stop_pc,
        impl_->host_timeout_ms, out_result);
    if (!st.ok()) return st;
    ++rk.epochs;
    ++rk.mtp_epochs;
    ++rk.plan_hits;
    rk.mtp_rounds += out_result.steps_completed;
    rk.burst_steps += out_result.steps_completed;
    if (p.sampling_mode != kM5SamplingModeGreedy) ++rk.sampling_epochs;
    return Status::make_ok();
}

void Mistral5McuV2Runtime::record_fallback() noexcept {
    if (impl_) impl_->fallbacks.fetch_add(1u, std::memory_order_relaxed);
}

M5McuStats Mistral5McuV2Runtime::stats() const noexcept {
    M5McuStats s{};
    if (!impl_ || impl_->ranks.empty() || !impl_->ranks[0]) return s;
    const auto& r0 = *impl_->ranks[0];
    s.epochs = r0.epochs;
    s.burst_steps = r0.burst_steps;
    s.mtp_epochs = r0.mtp_epochs;
    s.mtp_rounds = r0.mtp_rounds;
    s.sampling_epochs = r0.sampling_epochs;
    s.plan_builds = r0.plan_builds;
    s.plan_hits = r0.plan_hits;
    s.fallbacks = impl_->fallbacks.load(std::memory_order_relaxed);
    s.active_variants = r0.next_variant_id;
    s.vram_bytes_per_rank = r0.vram_bytes;
    s.shared_wgp = r0.session.shared_wgp();
    for (const auto& r : impl_->ranks) {
        if (r) s.kicks += r->session.host_doorbell_kicks();
    }
    return s;
}

}
