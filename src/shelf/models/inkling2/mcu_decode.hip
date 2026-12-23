#include <shelf/models/inkling2/mcu_decode.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace shelf::inkling2 {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;

constexpr uint32_t kInklingPlanNodes = 56u;
constexpr uint32_t kInklingVariants = 5u;
constexpr uint32_t kInklingPtrSlots = 17u;
constexpr uint32_t kInklingKernargSlots = 56u;
constexpr std::size_t kInklingSlotStride = 512u;
constexpr uint32_t kInklingLogitsStartPc = 0u;
constexpr uint32_t kInklingBurstStartPc = 3u;
constexpr uint32_t kInklingLogitsMetaStartPc = 12u;
constexpr uint32_t kInklingMidBurstStartPc = 16u;
constexpr uint32_t kInklingConvSnapStartPc = 34u;
constexpr uint32_t kInklingLatentBurstStartPc = 36u;
constexpr uint32_t kInklingEndPc = 55u;

struct alignas(64) Inkling2McuHostShared {
    uint32_t output_ring[kInkling2McuMaxBurst];
    uint32_t steps_done;
    uint32_t error_word;
    uint64_t rng_state;
    Inkling2McuMetaState meta;
    Inkling2McuLatentState latent;
    Inkling2McuSidecarState sidecar;
};

struct alignas(64) Inkling2McuDevicePayload {
    Inkling2McuDecodeArgs decode_args{};
    Inkling2McuDecodeArgs decode_front_args{};
    Inkling2McuDecodeArgs decode_tail_args{};
    Inkling2McuDecodeArgs decode_core_args{};
    Inkling2McuDecodeArgs decode_extra_args{};
    Inkling2McuDecodeArgs decode_coda_args{};
    Inkling2McuLmHeadArgs lm_args{};
    Inkling2McuLoopStepArgs loop_args{};
    Inkling2McuConvSnapArgs conv_snap_args{};
    mcu::McuMetaGuardArgs meta_args{};
    mcu::McuMetaGuardArgs meta_mid_args{};
    mcu::McuMetaGuardArgs meta_latent_args{};
    Inkling2McuMetaPolicy meta_policy{};
    Inkling2McuLatentPolicy latent_policy{};
    Inkling2McuSidecarPolicy sidecar_policy{};
    uint32_t control_dev[2]{};
    uint32_t loop_continue_flag = 0u;
    uint32_t mid_continue_flag = 1u;
    uint32_t latent_continue_flag = 0u;
    uint32_t branch_ban_tokens[kInkling2McuMaxBranchBan]{};
    uint32_t branch_ban_count = 0u;
    float branch_temp_boost = 0.0f;
    uint32_t branch_boost_rem = 0u;
    uint32_t last_input_token = 0u;
    uint32_t last_pos = 0u;
    uint32_t conv_snap_req_flag = 0u;
    uint32_t conv_snap_mode = 0u;
    uint32_t conv_snap_slot = 0u;
    uint32_t conv_snap_pos = 0u;
    uint32_t mid_rewind_req_flag = 0u;
};

constexpr std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

bool parse_bool_env(const char* raw, bool& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string s(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) s.pop_back();
    if (s.empty()) return false;
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "1" || s == "on" || s == "true") {
        out = true;
        return true;
    }
    if (s == "0" || s == "off" || s == "false") {
        out = false;
        return true;
    }
    return false;
}

std::atomic<uint32_t>* active_fsms_for_device(int device) noexcept {
    static std::array<std::atomic<uint32_t>, 64u> per_device{};
    static std::atomic<uint32_t> overflow_device{};
    if (device >= 0 && static_cast<std::size_t>(device) < per_device.size()) {
        return &per_device[static_cast<std::size_t>(device)];
    }
    return &overflow_device;
}

bool validate_init_desc(const Inkling2McuInitDesc& desc) noexcept {
    if (desc.device < 0 ||
        desc.layers == nullptr || desc.visits == nullptr || desc.states == nullptr ||
        desc.embed_norm == nullptr || desc.final_norm == nullptr || desc.output_query == nullptr ||
        desc.unembed_trellis == nullptr || desc.unembed_suh == nullptr ||
        desc.unembed_svh == nullptr || desc.logits_dev == nullptr) {
        return false;
    }
    const bool has_bf16_embed = desc.embed_bf16 != nullptr;
    const bool has_i8_embed = desc.embed_codes != nullptr && desc.embed_scales != nullptr;
    if (!has_bf16_embed && !has_i8_embed) return false;
    if (desc.vocab == 0u || (desc.vocab % 128u) != 0u ||
        desc.unpadded_vocab == 0u || desc.unpadded_vocab > desc.vocab) {
        return false;
    }
    if (desc.kernel_size != static_cast<int32_t>(kInkling2McuTaps) ||
        desc.window <= 0 || desc.extent <= 0 ||
        !std::isfinite(desc.norm_eps) || !(desc.norm_eps > 0.0f) ||
        !std::isfinite(desc.logit_softcap) || !(desc.logit_softcap > 0.0f) ||
        !std::isfinite(desc.gate_softcap) || !(desc.gate_softcap > 0.0f) ||
        !std::isfinite(desc.up_softcap) || !(desc.up_softcap > 0.0f) ||
        !std::isfinite(desc.log_scaling_floor) || !(desc.log_scaling_floor > 0.0f)) {
        return false;
    }
    for (uint32_t i = 0u; i < kInkling2McuVisits; ++i) {
        const auto& v = desc.visits[i];
        if (v.physical >= kInkling2McuLayers || v.cache_slot >= kInkling2McuVisits) return false;
        const auto& st = desc.states[i];
        const bool has_bf16 = (st.key != nullptr && st.value != nullptr);
        const bool has_rot = (st.k_rot_codes != nullptr && st.k_rot_scales != nullptr &&
                              st.v_rot_codes != nullptr && st.v_rot_scales != nullptr);
        if (st.capacity <= 0 || (!has_bf16 && !has_rot) ||
            st.k_conv == nullptr || st.v_conv == nullptr ||
            st.attn_conv == nullptr || st.mlp_conv == nullptr) {
            return false;
        }
    }
    return true;
}

}

bool inkling2_mcu_decode_enabled(int device) noexcept {
    bool explicit_val = false;
    if (parse_bool_env(std::getenv("SHELF_INKLING2_MCU"), explicit_val)) {
        return explicit_val;
    }
    const auto policy = mcu::resolve_runtime_mcu_policy(device, true);
    return policy.master_enabled || policy.mcu_batch_decode || (policy.mcu_mtp_mode != 0u);
}

uint32_t inkling2_mcu_burst_cap() noexcept {
    const char* raw = std::getenv("SHELF_INKLING2_MCU_BURST");
    if (raw != nullptr && raw[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(raw, &end, 10);
        if (end != raw && *end == '\0' && v >= 1ul && v <= kInkling2McuMaxBurst) {
            return static_cast<uint32_t>(v);
        }
    }
    return kInkling2McuDefaultBurst;
}

struct Inkling2McuDecodeRuntime::Impl {
    int device = -1;
    bool initialized = false;
    mcu::GpuMcuPersistentSession session;
    mcu::GpuMcuAqlCodeObject mod;
    mcu::GpuAqlKernelMetadata km_backbone{};
    mcu::GpuAqlKernelMetadata km_lm_logits{};
    mcu::GpuAqlKernelMetadata km_lm_argmax{};
    mcu::GpuAqlKernelMetadata km_loop_step{};
    mcu::GpuAqlKernelMetadata km_conv_snap{};

    Inkling2McuDevicePayload* dev_payload = nullptr;
    Inkling2McuCtrl* dev_ctrl = nullptr;
    Inkling2McuLayerDesc* dev_layers = nullptr;
    Inkling2McuVisitDesc* dev_visits = nullptr;
    Inkling2McuStateDesc* dev_states = nullptr;
    uint8_t* dev_scratch = nullptr;
    float* dev_block_max_val = nullptr;
    int32_t* dev_block_max_id = nullptr;
    Inkling2McuHostShared* host_shared = nullptr;
    Inkling2McuHostShared* dev_shared = nullptr;

    Inkling2McuDevicePayload host_payload{};
    uint32_t unpadded_vocab = 0u;
    uint32_t lm_grid = kInkling2McuLmHeadBlocks;
    uint32_t swa_rewind_margin = 0u;
    uint32_t swa_capacity = 0u;
    bool meta_enabled = false;
    bool mid_probe_enabled = false;
    bool recov_probe_enabled = false;
    bool latent_loop_enabled = false;
    bool sidecar_enabled = false;
    float* dev_block_z = nullptr;
    float* dev_block_s = nullptr;
    float* dev_meta_h3_cur = nullptr;
    float* dev_meta_v22_cur = nullptr;
    float* dev_meta_v40_cur = nullptr;
    float* dev_mid_probe_w = nullptr;
    float* dev_recov_probe_w = nullptr;
    float* dev_latent_probe_w = nullptr;
    float* dev_meta_h3_ring = nullptr;
    float* dev_meta_h3_sum = nullptr;
    uint32_t* dev_meta_tok_hist = nullptr;
    uint32_t* dev_meta_ep_bitmap = nullptr;
    Inkling2McuMetaState* dev_meta_state = nullptr;
    Inkling2McuLatentState* dev_latent_state = nullptr;
    Inkling2McuMetaFrame* dev_meta_ring = nullptr;
    Inkling2McuSnapshotMeta* dev_snap_meta = nullptr;
    float* dev_snap_h3_ring = nullptr;
    float* dev_snap_h3_sum = nullptr;
    uint32_t* dev_snap_tok_hist = nullptr;
    bf16_t* dev_snap_conv_buf = nullptr;
    float* dev_mid_v40_sum = nullptr;
    Inkling2McuSidecarState* dev_sidecar_state = nullptr;
    Inkling2McuSidecarWeights* dev_sidecar_weights = nullptr;
    Inkling2McuSidecarV5Weights* dev_sidecar_v5_weights = nullptr;
    float* dev_sidecar_u_sum = nullptr;
    float* dev_sidecar_trace_meta = nullptr;
    float* dev_sidecar_trace_du = nullptr;
    float* dev_sidecar_v5_hist = nullptr;
    Inkling2McuSidecarState* dev_snap_sidecar_state = nullptr;
    float* dev_snap_sidecar_u_sum = nullptr;
    float* dev_snap_sidecar_v5_hist = nullptr;

    Status init(const Inkling2McuInitDesc& desc, hipStream_t stream) {
        if (initialized) return Status::make_ok();
        if (!validate_init_desc(desc)) {
            return Status::invalid_argument("invalid inkling2 GPU-MCU init descriptor",
                                            __FILE__, __LINE__);
        }
        auto scope = gpu::ScopedDevice::create(desc.device);
        if (!scope.ok()) return scope.status();
        device = desc.device;
        unpadded_vocab = desc.unpadded_vocab;
        if (!mcu::gpu_mcu_device_supported(device)) {
            return Status::unsupported("inkling2 GPU-MCU requires supported RDNA4 GPU",
                                       __FILE__, __LINE__);
        }

        const mcu::GpuMcuWorkerImage img = mcu::gpu_mcu_inkling2_exl3_decode_image();
        constexpr std::array coop_syms{
            kGpuMcuInkling2Exl3BackboneSymbol,
        };
        const std::array reqs{
            mcu::GpuMcuCoopImageRequirement{img, coop_syms},
        };
        if (const Status st = session.init_substrate(device, reqs); !st.ok()) {
            (void)shutdown();
            return st;
        }

        const uint32_t active_grid = session.active_grid();
        lm_grid = std::min<uint32_t>(kInkling2McuLmHeadBlocks, active_grid);
        auto& queue = session.queue();

        auto mod_res = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, kGpuMcuInkling2Exl3BackboneSymbol);
        if (!mod_res.ok()) {
            (void)shutdown();
            return mod_res.status();
        }
        mod = mod_res.release();
        km_backbone = mod.metadata();

        auto resolve = [&](const char* sym, mcu::GpuAqlKernelMetadata& dst) -> Status {
            auto r = mod.resolve_symbol(queue, sym);
            if (!r.ok()) return r.status().with_context(sym);
            dst = r.value();
            return Status::make_ok();
        };
        if (const Status st = resolve(kGpuMcuInkling2Exl3LmHeadLogitsSymbol, km_lm_logits); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = resolve(kGpuMcuInkling2Exl3LmHeadArgmaxSymbol, km_lm_argmax); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = resolve(kGpuMcuInkling2Exl3LoopStepSymbol, km_loop_step); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = resolve(kGpuMcuInkling2Exl3ConvSnapSymbol, km_conv_snap); !st.ok()) {
            (void)shutdown();
            return st;
        }

        uint32_t min_swa_margin = UINT32_MAX;
        uint32_t min_swa_cap = UINT32_MAX;
        bool has_swa = false;
        for (uint32_t i = 0u; i < kInkling2McuVisits; ++i) {
            if (desc.visits[i].sliding != 0u) {
                has_swa = true;
                const auto& st = desc.states[i];
                const uint32_t m = (st.capacity > st.window && st.window > 0)
                    ? static_cast<uint32_t>(st.capacity - st.window)
                    : 0u;
                min_swa_margin = std::min(min_swa_margin, m);
                min_swa_cap = std::min(min_swa_cap, static_cast<uint32_t>(st.capacity));
            }
        }
        swa_rewind_margin = has_swa ? min_swa_margin : kInkling2SwaRewindMargin;
        swa_capacity = has_swa ? min_swa_cap : UINT32_MAX;

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = kInklingPlanNodes;
        tspec.variant_count = kInklingVariants;
        tspec.ptr_slots = kInklingPtrSlots;
        tspec.kernarg_slots = kInklingKernargSlots;
        tspec.kernarg_slot_stride = kInklingSlotStride;
        tspec.completion_count = 4u;
        if (const Status st = session.allocate_tables(tspec); !st.ok()) {
            (void)shutdown();
            return st;
        }

        std::size_t cur = 0u;
        auto reserve = [&](std::size_t bytes) -> std::size_t {
            const std::size_t off = cur;
            cur = align_up_256(cur + bytes);
            return off;
        };
        const std::size_t off_stack = reserve(kInkling2McuStackRows * kInkling2McuHidden * sizeof(float));
        const std::size_t off_prelude = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_bank = reserve(2u * kInkling2McuHidden * sizeof(float));
        const std::size_t off_dmixed = reserve(3u * kInkling2McuHidden * sizeof(float));
        const std::size_t off_dmsg = reserve(3u * kInkling2McuHidden * sizeof(float));
        const std::size_t off_drank = reserve(3u * kInkling2McuGateRank * sizeof(float));
        const std::size_t off_dpair = reserve(6u * kInkling2McuHidden * sizeof(bf16_t));
        const std::size_t off_bdest = reserve(3u * kInkling2McuHidden * sizeof(float));
        const std::size_t off_attn = reserve(3u * kInkling2McuHidden * sizeof(bf16_t));
        const std::size_t off_mlp = reserve(kInkling2McuHidden * sizeof(bf16_t));
        const std::size_t off_q = reserve(kInkling2McuQWidth * sizeof(float));
        const std::size_t off_k = reserve(kInkling2McuKvWidth * sizeof(float));
        const std::size_t off_v = reserve(kInkling2McuKvWidth * sizeof(float));
        const std::size_t off_r = reserve(kInkling2McuQHeads * kInkling2McuDRel * sizeof(float));
        const std::size_t off_gate = reserve(kInkling2McuQWidth * sizeof(float));
        const std::size_t off_sink = reserve(kInkling2McuQHeads * sizeof(float));
        const std::size_t off_ktaps = reserve(kInkling2McuKvHeads * kInkling2McuTaps * sizeof(float));
        const std::size_t off_vtaps = reserve(kInkling2McuKvHeads * kInkling2McuTaps * sizeof(float));
        const std::size_t off_ap = reserve(
            kInkling2McuQHeads * kInkling2McuAttnSplits * (kInkling2McuHeadDim + 2u) * sizeof(float));
        const std::size_t off_att = reserve(kInkling2McuQWidth * sizeof(bf16_t));
        const std::size_t off_conv = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_act = reserve(kInkling2McuTopK * kInkling2McuInter * sizeof(bf16_t));
        const std::size_t off_eout = reserve(kInkling2McuTopK * kInkling2McuHidden * sizeof(float));
        const std::size_t off_yprime = reserve(110592u * sizeof(float));
        const std::size_t off_qc = reserve(160u * 32u * sizeof(uint32_t));
        const std::size_t off_qs = reserve(160u * sizeof(float));
        const std::size_t off_hqc = reserve(18u * 32u * sizeof(uint32_t));
        const std::size_t off_hqs = reserve(18u * sizeof(float));
        const std::size_t off_bz = reserve(kInkling2McuLmHeadBlocks * sizeof(float));
        const std::size_t off_bs = reserve(kInkling2McuLmHeadBlocks * sizeof(float));
        const std::size_t off_mh3 = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_mv22 = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_mv40 = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_mpw = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_rpw = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_mh3r = reserve(kInkling2McuMetaH3Win * kInkling2McuHidden * sizeof(float));
        const std::size_t off_mh3s = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_mhist = reserve(kInkling2McuMetaRepHist * sizeof(uint32_t));
        const std::size_t off_mep = reserve(kInkling2McuMetaBitmapWords * sizeof(uint32_t));
        const std::size_t off_mst = reserve(sizeof(Inkling2McuMetaState));
        const std::size_t off_mring = reserve(kInkling2McuMetaRingCap * sizeof(Inkling2McuMetaFrame));
        const std::size_t off_smeta = reserve(kInkling2McuMaxSnapshots * sizeof(Inkling2McuSnapshotMeta));
        const std::size_t off_sh3r = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * kInkling2McuMetaH3Win * kInkling2McuHidden * sizeof(float));
        const std::size_t off_sh3s = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * kInkling2McuHidden * sizeof(float));
        const std::size_t off_shist = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * kInkling2McuMetaRepHist * sizeof(uint32_t));
        const std::size_t off_sconv = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * kInkling2McuConvSnapSlotElems * sizeof(bf16_t));
        const std::size_t off_mv40s = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_lpw = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_lst = reserve(sizeof(Inkling2McuLatentState));
        const std::size_t off_scst = reserve(sizeof(Inkling2McuSidecarState));
        const std::size_t off_scw = reserve(sizeof(Inkling2McuSidecarWeights));
        const std::size_t off_scus = reserve(kInkling2McuHidden * sizeof(float));
        const std::size_t off_sctm = reserve(
            static_cast<std::size_t>(mcu::kMcuSidecarTraceCap) * mcu::kMcuSidecarTraceMetaCols * sizeof(float));
        const std::size_t off_sctd = reserve(
            static_cast<std::size_t>(mcu::kMcuSidecarTraceCap) * kInkling2McuHidden * sizeof(float));
        const std::size_t off_scv5w = reserve(sizeof(Inkling2McuSidecarV5Weights));
        const std::size_t off_scv5h = reserve(
            static_cast<std::size_t>(mcu::kMcuSidecarV5ConvK) * mcu::kMcuSidecarV5HidDim * sizeof(float));
        const std::size_t off_sscst = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * sizeof(Inkling2McuSidecarState));
        const std::size_t off_sscus = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * kInkling2McuHidden * sizeof(float));
        const std::size_t off_sscvh = reserve(
            static_cast<std::size_t>(kInkling2McuMaxSnapshots) * mcu::kMcuSidecarV5ConvK * mcu::kMcuSidecarV5HidDim * sizeof(float));
        const std::size_t scratch_bytes = cur;

        hipError_t err = hipSuccess;
        const std::size_t lm_cand_cap =
            static_cast<std::size_t>(kInkling2McuLmHeadBlocks) * kInkling2McuLmTopKPerBlock;
        if ((err = hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(Inkling2McuDevicePayload))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_ctrl), sizeof(Inkling2McuCtrl))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_layers), kInkling2McuLayers * sizeof(Inkling2McuLayerDesc))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_visits), kInkling2McuVisits * sizeof(Inkling2McuVisitDesc))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_states), kInkling2McuVisits * sizeof(Inkling2McuStateDesc))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_scratch), scratch_bytes)) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_block_max_val), lm_cand_cap * sizeof(float))) != hipSuccess ||
            (err = hipMalloc(reinterpret_cast<void**>(&dev_block_max_id), lm_cand_cap * sizeof(int32_t))) != hipSuccess ||
            (err = hipHostMalloc(reinterpret_cast<void**>(&host_shared), sizeof(Inkling2McuHostShared),
                                 hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_shared), host_shared, 0u)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(inkling2 mcu runtime)", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }

        hipStream_t cs = session.copy_stream();
        if (hipMemsetAsync(dev_ctrl, 0, sizeof(Inkling2McuCtrl), cs) != hipSuccess ||
            hipMemcpyAsync(dev_layers, desc.layers, kInkling2McuLayers * sizeof(Inkling2McuLayerDesc),
                           hipMemcpyHostToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(dev_visits, desc.visits, kInkling2McuVisits * sizeof(Inkling2McuVisitDesc),
                           hipMemcpyHostToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(dev_states, desc.states, kInkling2McuVisits * sizeof(Inkling2McuStateDesc),
                           hipMemcpyHostToDevice, cs) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("upload(inkling2 mcu descriptors)", "upload failed",
                                     __FILE__, __LINE__);
        }
        *host_shared = Inkling2McuHostShared{};

        auto ptr_at = [&](std::size_t off) -> void* { return dev_scratch + off; };
        auto& da = host_payload.decode_args;
        da.layers = dev_layers;
        da.visits = dev_visits;
        da.states = dev_states;
        da.embed_bf16 = desc.embed_bf16;
        da.embed_codes = desc.embed_codes;
        da.embed_scales = desc.embed_scales;
        da.embed_norm = desc.embed_norm;
        da.final_norm = desc.final_norm;
        da.output_query = desc.output_query;
        da.unembed_suh = desc.unembed_suh;
        da.control = dev_payload->control_dev;
        da.ctrl = dev_ctrl;

        da.stack = static_cast<float*>(ptr_at(off_stack));
        da.prelude = static_cast<float*>(ptr_at(off_prelude));
        da.bank = static_cast<float*>(ptr_at(off_bank));
        da.decode_mixed = static_cast<float*>(ptr_at(off_dmixed));
        da.decode_message = static_cast<float*>(ptr_at(off_dmsg));
        da.decode_rank = static_cast<float*>(ptr_at(off_drank));
        da.decode_pair = static_cast<bf16_t*>(ptr_at(off_dpair));
        da.blend_dest = static_cast<float*>(ptr_at(off_bdest));
        da.attn = static_cast<bf16_t*>(ptr_at(off_attn));
        da.mlp = static_cast<bf16_t*>(ptr_at(off_mlp));
        da.q = static_cast<float*>(ptr_at(off_q));
        da.k = static_cast<float*>(ptr_at(off_k));
        da.v = static_cast<float*>(ptr_at(off_v));
        da.r = static_cast<float*>(ptr_at(off_r));
        da.gate = static_cast<float*>(ptr_at(off_gate));
        da.sink = static_cast<float*>(ptr_at(off_sink));
        da.k_taps = static_cast<float*>(ptr_at(off_ktaps));
        da.v_taps = static_cast<float*>(ptr_at(off_vtaps));
        da.attention_partial = static_cast<float*>(ptr_at(off_ap));
        da.attended = static_cast<bf16_t*>(ptr_at(off_att));
        da.conv_out = static_cast<float*>(ptr_at(off_conv));
        da.active = static_cast<bf16_t*>(ptr_at(off_act));
        da.expert_out = static_cast<float*>(ptr_at(off_eout));
        da.yprime_split = static_cast<float*>(ptr_at(off_yprime));
        da.q_codes = static_cast<uint32_t*>(ptr_at(off_qc));
        da.q_scales = static_cast<float*>(ptr_at(off_qs));
        da.head_q_codes = static_cast<uint32_t*>(ptr_at(off_hqc));
        da.head_q_scales = static_cast<float*>(ptr_at(off_hqs));

        da.norm_eps = desc.norm_eps;
        da.log_scaling_alpha = desc.log_scaling_alpha;
        da.log_scaling_floor = desc.log_scaling_floor;
        da.qk_clip = desc.qk_clip;
        da.rel_clip = desc.rel_clip;
        da.gate_softcap = desc.gate_softcap;
        da.up_softcap = desc.up_softcap;
        da.route_scale = desc.route_scale;
        da.kernel_size = desc.kernel_size;
        da.window = desc.window;
        da.extent = desc.extent;
        da.normalize_values = desc.normalize_values ? 1u : 0u;
        da.unpadded_vocab = desc.unpadded_vocab;
        da.step_begin = 0u;
        da.step_end = kInkling2McuTotalBackboneSteps;
        da.meta_h3_cur = nullptr;
        da.meta_v22_cur = nullptr;
        da.meta_v40_cur = nullptr;

        dev_block_z = static_cast<float*>(ptr_at(off_bz));
        dev_block_s = static_cast<float*>(ptr_at(off_bs));
        dev_meta_h3_cur = static_cast<float*>(ptr_at(off_mh3));
        dev_meta_v22_cur = static_cast<float*>(ptr_at(off_mv22));
        dev_meta_v40_cur = static_cast<float*>(ptr_at(off_mv40));
        dev_mid_probe_w = static_cast<float*>(ptr_at(off_mpw));
        dev_recov_probe_w = static_cast<float*>(ptr_at(off_rpw));
        dev_meta_h3_ring = static_cast<float*>(ptr_at(off_mh3r));
        dev_meta_h3_sum = static_cast<float*>(ptr_at(off_mh3s));
        dev_meta_tok_hist = static_cast<uint32_t*>(ptr_at(off_mhist));
        dev_meta_ep_bitmap = static_cast<uint32_t*>(ptr_at(off_mep));
        dev_meta_state = static_cast<Inkling2McuMetaState*>(ptr_at(off_mst));
        dev_meta_ring = static_cast<Inkling2McuMetaFrame*>(ptr_at(off_mring));
        dev_snap_meta = static_cast<Inkling2McuSnapshotMeta*>(ptr_at(off_smeta));
        dev_snap_h3_ring = static_cast<float*>(ptr_at(off_sh3r));
        dev_snap_h3_sum = static_cast<float*>(ptr_at(off_sh3s));
        dev_snap_tok_hist = static_cast<uint32_t*>(ptr_at(off_shist));
        dev_snap_conv_buf = static_cast<bf16_t*>(ptr_at(off_sconv));
        dev_mid_v40_sum = static_cast<float*>(ptr_at(off_mv40s));
        dev_latent_probe_w = static_cast<float*>(ptr_at(off_lpw));
        dev_latent_state = static_cast<Inkling2McuLatentState*>(ptr_at(off_lst));
        dev_sidecar_state = static_cast<Inkling2McuSidecarState*>(ptr_at(off_scst));
        dev_sidecar_weights = static_cast<Inkling2McuSidecarWeights*>(ptr_at(off_scw));
        dev_sidecar_u_sum = static_cast<float*>(ptr_at(off_scus));
        dev_sidecar_trace_meta = static_cast<float*>(ptr_at(off_sctm));
        dev_sidecar_trace_du = static_cast<float*>(ptr_at(off_sctd));
        dev_sidecar_v5_weights = static_cast<Inkling2McuSidecarV5Weights*>(ptr_at(off_scv5w));
        dev_sidecar_v5_hist = static_cast<float*>(ptr_at(off_scv5h));
        dev_snap_sidecar_state = static_cast<Inkling2McuSidecarState*>(ptr_at(off_sscst));
        dev_snap_sidecar_u_sum = static_cast<float*>(ptr_at(off_sscus));
        dev_snap_sidecar_v5_hist = static_cast<float*>(ptr_at(off_sscvh));

        host_payload.decode_front_args = da;
        host_payload.decode_front_args.step_begin = 0u;
        host_payload.decode_front_args.step_end = kInkling2McuMidSplitStep;
        host_payload.decode_front_args.meta_v22_cur = dev_meta_v22_cur;
        host_payload.decode_front_args.meta_v40_cur = dev_meta_v40_cur;

        host_payload.decode_tail_args = da;
        host_payload.decode_tail_args.step_begin = kInkling2McuMidSplitStep;
        host_payload.decode_tail_args.step_end = kInkling2McuTotalBackboneSteps;

        host_payload.decode_core_args = da;
        host_payload.decode_core_args.step_begin = 0u;
        host_payload.decode_core_args.step_end = kInkling2McuCoreEndStep;

        host_payload.decode_extra_args = da;
        host_payload.decode_extra_args.step_begin = kInkling2McuCorePass2BeginStep;
        host_payload.decode_extra_args.step_end = kInkling2McuCoreEndStep;

        host_payload.decode_coda_args = da;
        host_payload.decode_coda_args.step_begin = kInkling2McuCoreEndStep;
        host_payload.decode_coda_args.step_end = kInkling2McuTotalBackboneSteps;

        if (hipMemsetAsync(dev_meta_h3_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_mid_probe_w, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_recov_probe_w, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_latent_probe_w, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_meta_ep_bitmap, 0, kInkling2McuMetaBitmapWords * sizeof(uint32_t), cs) != hipSuccess ||
            hipMemsetAsync(dev_meta_state, 0, sizeof(Inkling2McuMetaState), cs) != hipSuccess ||
            hipMemsetAsync(dev_latent_state, 0, sizeof(Inkling2McuLatentState), cs) != hipSuccess ||
            hipMemsetAsync(dev_meta_ring, 0, kInkling2McuMetaRingCap * sizeof(Inkling2McuMetaFrame), cs) != hipSuccess ||
            hipMemsetAsync(dev_snap_meta, 0, kInkling2McuMaxSnapshots * sizeof(Inkling2McuSnapshotMeta), cs) != hipSuccess ||
            hipMemsetAsync(dev_mid_v40_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_sidecar_state, 0, sizeof(Inkling2McuSidecarState), cs) != hipSuccess ||
            hipMemsetAsync(dev_sidecar_weights, 0, sizeof(Inkling2McuSidecarWeights), cs) != hipSuccess ||
            hipMemsetAsync(dev_sidecar_v5_weights, 0, sizeof(Inkling2McuSidecarV5Weights), cs) != hipSuccess ||
            hipMemsetAsync(dev_sidecar_u_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_sidecar_v5_hist, 0,
                           static_cast<std::size_t>(mcu::kMcuSidecarV5ConvK) * mcu::kMcuSidecarV5HidDim * sizeof(float), cs) != hipSuccess ||
            hipMemsetAsync(dev_snap_sidecar_state, 0,
                           static_cast<std::size_t>(kInkling2McuMaxSnapshots) * sizeof(Inkling2McuSidecarState), cs) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemsetAsync(inkling2 mcu meta)", "clear failed",
                                     __FILE__, __LINE__);
        }

        auto& la = host_payload.lm_args;
        la.trellis = desc.unembed_trellis;
        la.svh = desc.unembed_svh;
        la.q_codes = da.head_q_codes;
        la.q_scales = da.head_q_scales;
        la.logits_out = desc.logits_dev;
        la.block_max_val = dev_block_max_val;
        la.block_max_id = dev_block_max_id;
        la.block_z = nullptr;
        la.block_s = nullptr;
        la.vocab = desc.vocab;
        la.unpadded_vocab = desc.unpadded_vocab;
        la.hidden = kInkling2McuHidden;
        la.num_blocks = lm_grid;
        la.logit_softcap = desc.logit_softcap;

        auto& lo = host_payload.loop_args;
        lo.block_max_val = dev_block_max_val;
        lo.block_max_id = dev_block_max_id;
        lo.control_dev = dev_payload->control_dev;
        lo.output_ring = dev_shared->output_ring;
        lo.steps_done = &dev_shared->steps_done;
        lo.loop_continue_flag = &dev_payload->loop_continue_flag;
        lo.error_word = &dev_shared->error_word;
        lo.rng_state = &dev_shared->rng_state;
        lo.branch_ban_tokens = dev_payload->branch_ban_tokens;
        lo.branch_ban_count = &dev_payload->branch_ban_count;
        lo.branch_temp_boost = &dev_payload->branch_temp_boost;
        lo.branch_boost_rem = &dev_payload->branch_boost_rem;
        lo.last_input_token = &dev_payload->last_input_token;
        lo.last_pos = &dev_payload->last_pos;
        lo.num_blocks = lm_grid;
        lo.max_steps = 1u;
        lo.eos_token = 0u;
        lo.has_eos = 0u;
        lo.pos_limit = 0u;
        lo.unpadded_vocab = desc.unpadded_vocab;
        lo.temperature = 0.0f;
        lo.top_p = 1.0f;
        lo.top_k = 0u;
        lo.pad = 0u;

        auto& csa = host_payload.conv_snap_args;
        csa.states = dev_states;
        csa.snap_conv_buf = dev_snap_conv_buf;
        csa.mode_ptr = &dev_payload->conv_snap_mode;
        csa.slot_ptr = &dev_payload->conv_snap_slot;
        csa.pos_ptr = &dev_payload->conv_snap_pos;
        csa.max_snapshots = kInkling2McuMaxSnapshots;
        csa.pad = 0u;

        auto& mg = host_payload.meta_args;
        mg.block_max_val = dev_block_max_val;
        mg.block_second_val = dev_block_max_val + lm_grid;
        mg.block_z = dev_block_z;
        mg.block_s = dev_block_s;
        mg.h3_cur = dev_meta_h3_cur;
        mg.h3_ring = dev_meta_h3_ring;
        mg.h3_sum = dev_meta_h3_sum;
        mg.tok_hist = dev_meta_tok_hist;
        mg.ep_bitmap = dev_meta_ep_bitmap;
        mg.policy = &dev_payload->meta_policy;
        mg.state = dev_meta_state;
        mg.host_mirror = &dev_shared->meta;
        mg.meta_ring = dev_meta_ring;
        mg.obs_token_ptr = dev_payload->control_dev;
        mg.burst_steps_done = &dev_shared->steps_done;
        mg.burst_output_ring = dev_shared->output_ring;
        mg.loop_continue_flag = &dev_payload->loop_continue_flag;
        mg.mid_v_prev = dev_meta_v22_cur;
        mg.mid_v_cur = dev_meta_v40_cur;
        mg.mid_probe_w = dev_mid_probe_w;
        mg.mid_continue_flag = &dev_payload->mid_continue_flag;
        mg.recov_probe_w = dev_recov_probe_w;
        mg.control_dev = dev_payload->control_dev;
        mg.steps_done_mut = &dev_shared->steps_done;
        mg.rng_state_ptr = &dev_shared->rng_state;
        mg.last_input_token_ptr = &dev_payload->last_input_token;
        mg.last_pos_ptr = &dev_payload->last_pos;
        mg.branch_ban_tokens = dev_payload->branch_ban_tokens;
        mg.branch_ban_count = &dev_payload->branch_ban_count;
        mg.branch_temp_boost_ptr = &dev_payload->branch_temp_boost;
        mg.conv_snap_req_flag = &dev_payload->conv_snap_req_flag;
        mg.conv_snap_mode_ptr = &dev_payload->conv_snap_mode;
        mg.conv_snap_slot_ptr = &dev_payload->conv_snap_slot;
        mg.conv_snap_pos_ptr = &dev_payload->conv_snap_pos;
        mg.mid_rewind_req_flag = &dev_payload->mid_rewind_req_flag;
        mg.snap_meta = dev_snap_meta;
        mg.snap_h3_ring = dev_snap_h3_ring;
        mg.snap_h3_sum = dev_snap_h3_sum;
        mg.snap_tok_hist = dev_snap_tok_hist;
        mg.mid_v40_sum = dev_mid_v40_sum;
        mg.latent_policy = &dev_payload->latent_policy;
        mg.latent_state = dev_latent_state;
        mg.latent_host_mirror = &dev_shared->latent;
        mg.latent_stack_core = da.stack + 2u * kInkling2McuHidden;
        mg.latent_bank = da.bank;
        mg.latent_probe_w = dev_latent_probe_w;
        mg.latent_continue_flag = &dev_payload->latent_continue_flag;
        mg.sidecar_policy = &dev_payload->sidecar_policy;
        mg.sidecar_state = dev_sidecar_state;
        mg.sidecar_host_mirror = &dev_shared->sidecar;
        mg.sidecar_weights = dev_sidecar_weights;
        mg.sidecar_u_sum = dev_sidecar_u_sum;
        mg.sidecar_trace_meta = dev_sidecar_trace_meta;
        mg.sidecar_trace_du = dev_sidecar_trace_du;
        mg.sidecar_v5_weights = dev_sidecar_v5_weights;
        mg.sidecar_v5_hist = dev_sidecar_v5_hist;
        mg.snap_sidecar_state = dev_snap_sidecar_state;
        mg.snap_sidecar_u_sum = dev_snap_sidecar_u_sum;
        mg.snap_sidecar_v5_hist = dev_snap_sidecar_v5_hist;
        mg.branch_boost_rem_ptr = &dev_payload->branch_boost_rem;
        mg.hidden_dim = kInkling2McuHidden;
        mg.num_blocks = lm_grid;
        mg.obs_mode = 0u;
        mg.ring_cap = kInkling2McuMetaRingCap;
        mg.first_token = 0u;
        mg.max_snapshots = kInkling2McuMaxSnapshots;
        mg.swa_rewind_margin = swa_rewind_margin;
        mg.swa_capacity = swa_capacity;

        host_payload.meta_mid_args = mg;
        host_payload.meta_mid_args.obs_mode = 2u;

        host_payload.meta_latent_args = mg;
        host_payload.meta_latent_args.obs_mode = 3u;

        std::array<mcu::McuPtrArg, kInklingPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->lm_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_continue_flag);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->meta_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_front_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_payload->meta_mid_args);
        h_ptrs[7].ptr = reinterpret_cast<uint64_t>(&dev_payload->mid_continue_flag);
        h_ptrs[8].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_tail_args);
        h_ptrs[9].ptr = reinterpret_cast<uint64_t>(&dev_payload->conv_snap_args);
        h_ptrs[10].ptr = reinterpret_cast<uint64_t>(&dev_payload->conv_snap_req_flag);
        h_ptrs[11].ptr = reinterpret_cast<uint64_t>(&dev_payload->mid_rewind_req_flag);
        h_ptrs[12].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_core_args);
        h_ptrs[13].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_extra_args);
        h_ptrs[14].ptr = reinterpret_cast<uint64_t>(&dev_payload->decode_coda_args);
        h_ptrs[15].ptr = reinterpret_cast<uint64_t>(&dev_payload->meta_latent_args);
        h_ptrs[16].ptr = reinterpret_cast<uint64_t>(&dev_payload->latent_continue_flag);

        std::array<mcu::McuPlanNode, kInklingPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kInklingPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kInklingPlanNodes> h_bind{};

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(session.ptr_args() + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const uint32_t kHwBar = mcu::kMcuNodeDispatch | mcu::kMcuNodeForceBarrier;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;

        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                       uint32_t gx, uint16_t next_pc = 0xFFFFu) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) set_src(pc, static_cast<uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = gx;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 0u, kHwBar, 0, active_grid, 1u);
        def(1u, 1u, kHwBarSig, 1, lm_grid, 2u);
        def(2u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, kInklingEndPc);

        def(3u, 0u, kHwBar, 0, active_grid, 4u);
        def(4u, 2u, kHwBar, 1, lm_grid, 5u);
        def(5u, 3u, kHwBarSig, 2, 1u, 6u);
        def(6u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 7u);
        def(7u, 0u, mcu::kMcuNodeInWgpMetaGuard, 4, 1u, 8u);
        def(8u, 9u, mcu::kMcuNodeMtpLoopBranch, 10, 1u, 11u);
        def(9u, 4u, kHwBarSig, 9, active_grid, 10u);
        def(10u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 11u);
        def(11u, static_cast<uint16_t>(kInklingBurstStartPc), mcu::kMcuNodeMtpLoopBranch, 3, 1u, kInklingEndPc);

        def(12u, 0u, kHwBar, 0, active_grid, 13u);
        def(13u, 1u, kHwBarSig, 1, lm_grid, 14u);
        def(14u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 15u);
        def(15u, 0u, mcu::kMcuNodeInWgpMetaGuard, 4, 1u, kInklingEndPc);

        def(16u, 0u, kHwBarSig, 5, active_grid, 17u);
        def(17u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 18u);
        def(18u, 0u, mcu::kMcuNodeInWgpMetaGuard, 6, 1u, 19u);
        def(19u, 20u, mcu::kMcuNodeMtpLoopBranch, 7, 1u, 30u);
        def(20u, 0u, kHwBar, 8, active_grid, 21u);
        def(21u, 2u, kHwBar, 1, lm_grid, 22u);
        def(22u, 3u, kHwBarSig, 2, 1u, 23u);
        def(23u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 24u);
        def(24u, 0u, mcu::kMcuNodeInWgpMetaGuard, 4, 1u, 25u);
        def(25u, 26u, mcu::kMcuNodeMtpLoopBranch, 10, 1u, 28u);
        def(26u, 4u, kHwBarSig, 9, active_grid, 27u);
        def(27u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 28u);
        def(28u, static_cast<uint16_t>(kInklingMidBurstStartPc), mcu::kMcuNodeMtpLoopBranch, 3, 1u, kInklingEndPc);
        h_plan[29u].flags = mcu::kMcuNodeEnd;
        h_bind[29u].enabled = 1u;
        def(30u, 31u, mcu::kMcuNodeMtpLoopBranch, 11, 1u, kInklingEndPc);
        def(31u, 4u, kHwBarSig, 9, active_grid, 32u);
        def(32u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 33u);
        def(33u, static_cast<uint16_t>(kInklingMidBurstStartPc), mcu::kMcuNodeMtpLoopBranch, 3, 1u, kInklingEndPc);

        def(34u, 4u, kHwBarSig, 9, active_grid, 35u);
        def(35u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, kInklingEndPc);

        def(36u, 0u, kHwBarSig, 12, active_grid, 37u);
        def(37u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 38u);
        def(38u, 0u, mcu::kMcuNodeInWgpMetaGuard, 15, 1u, 39u);
        def(39u, 40u, mcu::kMcuNodeMtpLoopBranch, 16, 1u, 42u);
        def(40u, 0u, kHwBarSig, 13, active_grid, 41u);
        def(41u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 38u);
        def(42u, 0u, kHwBar, 14, active_grid, 43u);
        def(43u, 2u, kHwBar, 1, lm_grid, 44u);
        def(44u, 3u, kHwBarSig, 2, 1u, 45u);
        def(45u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 46u);
        def(46u, 0u, mcu::kMcuNodeInWgpMetaGuard, 4, 1u, 47u);
        def(47u, 48u, mcu::kMcuNodeMtpLoopBranch, 10, 1u, 50u);
        def(48u, 4u, kHwBarSig, 9, active_grid, 49u);
        def(49u, 0u, mcu::kMcuNodeWaitChain, -1, 1u, 50u);
        def(50u, static_cast<uint16_t>(kInklingLatentBurstStartPc), mcu::kMcuNodeMtpLoopBranch, 3, 1u, kInklingEndPc);

        for (uint32_t pc = 51u; pc < kInklingPlanNodes; ++pc) {
            h_plan[pc].flags = mcu::kMcuNodeEnd;
            h_bind[pc].enabled = 1u;
        }

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kInklingVariants> h_vars{
            mcu::make_kernel_variant(0u, km_backbone, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(1u, km_lm_logits, 0u, 256u, lm_grid, wp),
            mcu::make_kernel_variant(2u, km_lm_argmax, 0u, 256u, lm_grid, wp),
            mcu::make_kernel_variant(3u, km_loop_step, 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(4u, km_conv_snap, 0u, 256u, active_grid, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kInklingVariants> h_ret{};
        for (uint32_t i = 0u; i < kInklingVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (const Status st = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                h_bind.data(), h_bind.size());
            !st.ok()) {
            (void)shutdown();
            return st;
        }

        if (const Status st = session.wait_stream(cs, 10000u); !st.ok()) {
            (void)shutdown();
            return st;
        }

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x494e4b32u;
        fspec.variant_count = kInklingVariants;
        fspec.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
        fspec.chain_max_rows = 32u;
        fspec.queue_ahead_depth = 16u;
        fspec.doorbell_batch = 8u;
        fspec.active_fsms = active_fsms_for_device(device);
        fspec.max_resident_fsms = 1u;
        if (const Status st = session.create_and_configure_fsm(fspec); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = session.ensure_started(stream ? stream : cs); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status launch_epoch(uint32_t start_pc, hipStream_t stream, uint32_t timeout_ms) {
        if (!initialized) {
            return Status::invalid_state("inkling2 MCU runtime not initialized", __FILE__, __LINE__);
        }
        auto scope = gpu::ScopedDevice::create(device);
        if (!scope.ok()) return scope.status();
        if (const Status st = session.wait_stream(stream, 10000u); !st.ok()) {
            initialized = false;
            (void)session.stop_resident();
            return st;
        }
        hipStream_t cs = session.copy_stream();
        if (hipMemcpyAsync(dev_payload, &host_payload, sizeof(host_payload),
                           hipMemcpyHostToDevice, cs) != hipSuccess) {
            initialized = false;
            (void)session.wait_stream(cs, 10000u);
            return Status::hip_error("hipMemcpyAsync(inkling2 mcu payload)", "upload failed",
                                     __FILE__, __LINE__);
        }
        if (const Status st = session.wait_stream(cs, 10000u); !st.ok()) {
            initialized = false;
            (void)session.stop_resident();
            return st;
        }
        if (const Status st = session.ensure_started(cs); !st.ok()) {
            initialized = false;
            return st;
        }

        const uint32_t epoch = session.next_epoch();
        uint32_t* sig = session.signals_host();
        sig[3] = 1u;
        sig[4] = start_pc;
        sig[5] = kInklingPlanNodes;
        sig[6] = 0u;
        std::atomic_ref<uint32_t>(sig[0]).store(epoch, std::memory_order_release);

        if (const Status st = session.wait_epoch_done(epoch, timeout_ms); !st.ok()) {
            std::fprintf(stderr,
                         "inkling2 MCU timeout: grid=%u epoch=%u start_pc=%u wait_pc=%u "
                         "read=%llu write=%llu fault=%u\n",
                         session.active_grid(), epoch, start_pc, session.fsm().last_wait_pc(),
                         static_cast<unsigned long long>(session.queue().host_consumed_index()),
                         static_cast<unsigned long long>(session.queue().host_queued_index()),
                         static_cast<unsigned>(session.fsm().fault_code()));
            initialized = false;
            if (const Status stop_st = session.stop_resident(); !stop_st.ok()) {
                return stop_st;
            }
            return Status::invalid_state("inkling2 MCU decode timed out", __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        std::optional<gpu::ScopedDevice> scope;
        if (device >= 0) {
            auto sc = gpu::ScopedDevice::create(device);
            if (sc.ok()) {
                scope.emplace(sc.release());
            } else {
                note(sc.status());
            }
        }
        initialized = false;
        note(session.stop_and_drain_for_shutdown());
        if (!session.safe_to_free()) return first;
        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(inkling2 mcu)", "free failed",
                                           __FILE__, __LINE__));
                }
                p = nullptr;
            }
        };
        free_dev(dev_payload);
        free_dev(dev_ctrl);
        free_dev(dev_layers);
        free_dev(dev_visits);
        free_dev(dev_states);
        free_dev(dev_scratch);
        free_dev(dev_block_max_val);
        free_dev(dev_block_max_id);
        if (host_shared != nullptr) {
            if (hipHostFree(host_shared) != hipSuccess) {
                note(Status::hip_error("hipHostFree(inkling2 mcu shared)", "free failed",
                                       __FILE__, __LINE__));
            }
            host_shared = nullptr;
            dev_shared = nullptr;
        }
        note(mod.shutdown());
        note(session.release_resources());
        return first;
    }

    ~Impl() noexcept { (void)shutdown(); }
};

Inkling2McuDecodeRuntime::Inkling2McuDecodeRuntime(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

Inkling2McuDecodeRuntime::~Inkling2McuDecodeRuntime() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<Inkling2McuDecodeRuntime>> Inkling2McuDecodeRuntime::create(
    const Inkling2McuInitDesc& desc, hipStream_t stream) {
    auto impl = std::make_unique<Impl>();
    const Status st = impl->init(desc, stream);
    if (!st.ok()) return st;
    return std::unique_ptr<Inkling2McuDecodeRuntime>(
        new Inkling2McuDecodeRuntime(std::move(impl)));
}

Status Inkling2McuDecodeRuntime::run_logits(
    uint32_t token, uint32_t pos, float* host_logits, hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    if (token >= impl_->unpadded_vocab) {
        return Status::invalid_argument("inkling2 MCU token outside unpadded vocabulary",
                                        __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    impl_->host_payload.control_dev[0] = token;
    impl_->host_payload.control_dev[1] = pos;
    impl_->host_payload.loop_continue_flag = 0u;
    impl_->host_payload.meta_args.obs_mode = 0u;
    const uint32_t start_pc = impl_->meta_enabled ? kInklingLogitsMetaStartPc : kInklingLogitsStartPc;
    const Status st = impl_->launch_epoch(start_pc, stream, 15000u);
    if (!st.ok()) return st;
    if (host_logits != nullptr) {
        hipStream_t cs = impl_->session.copy_stream();
        if (hipMemcpyAsync(host_logits, impl_->host_payload.lm_args.logits_out,
                           static_cast<std::size_t>(impl_->unpadded_vocab) * sizeof(float),
                           hipMemcpyDeviceToHost, cs) != hipSuccess) {
            impl_->initialized = false;
            (void)impl_->session.wait_stream(cs, 10000u);
            return Status::hip_error("hipMemcpyAsync(inkling2 mcu logits)", "download failed",
                                     __FILE__, __LINE__);
        }
        const Status wst = impl_->session.wait_stream(cs, 10000u);
        if (!wst.ok()) {
            impl_->initialized = false;
            return wst;
        }
    }
    return Status::make_ok();
}

Result<std::vector<uint32_t>> Inkling2McuDecodeRuntime::run_burst(
    uint32_t first_token,
    uint32_t start_pos,
    const Inkling2McuBurstOptions& options,
    std::optional<uint32_t> eos_token,
    uint32_t pos_limit,
    uint64_t& rng_state,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    if (options.max_steps == 0u) return std::vector<uint32_t>{};
    if (first_token >= impl_->unpadded_vocab) {
        return Status::invalid_argument("inkling2 MCU token outside unpadded vocabulary",
                                        __FILE__, __LINE__);
    }
    if (start_pos >= pos_limit) {
        return Status::invalid_argument("inkling2 MCU position exceeds context limit",
                                        __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    const uint32_t capped = std::min<uint32_t>(
        options.max_steps, std::min<uint32_t>(kInkling2McuMaxBurst, pos_limit - start_pos));
    impl_->host_shared->steps_done = 0u;
    impl_->host_shared->error_word = 0u;
    impl_->host_shared->rng_state = rng_state;
    impl_->host_payload.control_dev[0] = first_token;
    impl_->host_payload.control_dev[1] = start_pos;
    impl_->host_payload.loop_continue_flag = 0u;
    impl_->host_payload.mid_continue_flag = 1u;
    impl_->host_payload.latent_continue_flag = 0u;
    impl_->host_payload.conv_snap_req_flag = 0u;
    impl_->host_payload.mid_rewind_req_flag = 0u;
    const uint32_t init_ban_n = std::min<uint32_t>(options.initial_ban_count, kInkling2McuMaxBranchBan);
    impl_->host_payload.branch_ban_count = init_ban_n;
    for (uint32_t i = 0u; i < init_ban_n; ++i) {
        impl_->host_payload.branch_ban_tokens[i] = options.initial_ban_tokens[i];
    }
    impl_->host_payload.branch_temp_boost = init_ban_n > 0u ? options.initial_temp_boost : 0.0f;
    impl_->host_payload.branch_boost_rem = (init_ban_n > 0u && options.initial_temp_boost > 0.0f) ? 1u : 0u;
    impl_->host_payload.loop_args.max_steps = capped;
    impl_->host_payload.loop_args.eos_token = eos_token.value_or(0u);
    impl_->host_payload.loop_args.has_eos = eos_token.has_value() ? 1u : 0u;
    impl_->host_payload.loop_args.pos_limit = pos_limit;
    impl_->host_payload.loop_args.temperature = options.temperature;
    impl_->host_payload.loop_args.top_p = options.top_p;
    impl_->host_payload.loop_args.top_k = options.top_k;
    impl_->host_payload.meta_args.obs_mode = 1u;
    impl_->host_payload.meta_args.first_token = first_token;
    impl_->host_payload.meta_mid_args.first_token = first_token;
    impl_->host_payload.meta_latent_args.first_token = first_token;
    impl_->host_payload.meta_policy.stop_on_decision = options.stop_on_meta_decision ? 1u : 0u;

    const uint32_t start_pc = (impl_->latent_loop_enabled || impl_->sidecar_enabled)
        ? kInklingLatentBurstStartPc
        : ((impl_->meta_enabled && impl_->mid_probe_enabled)
               ? kInklingMidBurstStartPc
               : kInklingBurstStartPc);
    const uint32_t rewind_extra =
        (impl_->meta_enabled && impl_->host_payload.meta_policy.rewind_enabled != 0u)
            ? impl_->host_payload.meta_policy.max_rewinds * 10000u
            : 0u;
    const uint32_t latent_mult = impl_->latent_loop_enabled
        ? (1u + impl_->host_payload.latent_policy.max_extra_passes)
        : 1u;
    const uint32_t timeout_ms = std::max<uint32_t>(20000u, capped * 250u * latent_mult + rewind_extra);
    const Status st = impl_->launch_epoch(start_pc, stream, timeout_ms);
    if (!st.ok()) return st;

    const uint32_t err = std::atomic_ref<uint32_t>(impl_->host_shared->error_word)
                             .load(std::memory_order_acquire);
    const uint32_t done = std::atomic_ref<uint32_t>(impl_->host_shared->steps_done)
                              .load(std::memory_order_acquire);
    rng_state = impl_->host_shared->rng_state;
    const uint32_t dec = meta_snapshot().decision;
    const bool mid_aborted =
        impl_->meta_enabled &&
        impl_->mid_probe_enabled &&
        (dec == kInkling2McuMetaDecisionMidProbeAbort || dec == kInkling2McuMetaDecisionRewindBranch);
    if (err != 0u || done > capped || (done == 0u && !mid_aborted)) {
        std::fprintf(stderr,
                     "inkling2 MCU burst diag: err=%u done=%u capped=%u pos=%u tok=%u dec=%u start_pc=%u\n",
                     err, done, capped, start_pos, first_token, dec, start_pc);
        return Status::invalid_state("inkling2 MCU burst produced invalid token or error",
                                     __FILE__, __LINE__);
    }
    std::vector<uint32_t> out(done);
    for (uint32_t i = 0u; i < done; ++i) {
        out[i] = impl_->host_shared->output_ring[i];
    }
    return out;
}

Result<std::vector<uint32_t>> Inkling2McuDecodeRuntime::run_greedy_burst(
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t max_steps,
    std::optional<uint32_t> eos_token,
    uint32_t pos_limit,
    hipStream_t stream) {
    Inkling2McuBurstOptions opts{};
    opts.max_steps = max_steps;
    opts.temperature = 0.0f;
    opts.top_p = 1.0f;
    opts.top_k = 0u;
    opts.stop_on_eos = eos_token.has_value();
    opts.stop_on_meta_decision = true;
    uint64_t dummy_rng = 0u;
    return run_burst(first_token, start_pos, opts, eos_token, pos_limit, dummy_rng, stream);
}

Status Inkling2McuDecodeRuntime::configure_meta_guard(
    const Inkling2McuMetaPolicy& policy,
    std::span<const uint32_t> epistemic_token_ids,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    std::vector<uint32_t> bm(kInkling2McuMetaBitmapWords, 0u);
    for (uint32_t tid : epistemic_token_ids) {
        const uint32_t w = tid >> 5u;
        const uint32_t b = tid & 31u;
        if (w < kInkling2McuMetaBitmapWords) {
            bm[w] |= (1u << b);
        }
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(impl_->dev_meta_ep_bitmap, bm.data(),
                       bm.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice, cs) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync(inkling2 meta bitmap)", "upload failed",
                                 __FILE__, __LINE__);
    }
    impl_->meta_enabled = (policy.enabled != 0u);
    const uint32_t prev_mid_en = impl_->host_payload.meta_policy.mid_enabled;
    const uint32_t prev_mid_min = impl_->host_payload.meta_policy.mid_min_t;
    const float prev_mid_th = impl_->host_payload.meta_policy.mid_probe_th;
    const float prev_mid_bias = impl_->host_payload.meta_policy.mid_probe_bias;
    const uint32_t prev_recov_en = impl_->host_payload.meta_policy.recov_enabled;
    const float prev_recov_th = impl_->host_payload.meta_policy.recov_probe_th;
    const float prev_recov_bias = impl_->host_payload.meta_policy.recov_probe_bias;
    impl_->host_payload.meta_policy = policy;
    if (impl_->mid_probe_enabled && policy.mid_enabled == 0u) {
        impl_->host_payload.meta_policy.mid_enabled = prev_mid_en;
        impl_->host_payload.meta_policy.mid_min_t = prev_mid_min;
        impl_->host_payload.meta_policy.mid_probe_th = prev_mid_th;
        impl_->host_payload.meta_policy.mid_probe_bias = prev_mid_bias;
    }
    if (impl_->recov_probe_enabled && policy.recov_enabled == 0u) {
        impl_->host_payload.meta_policy.recov_enabled = prev_recov_en;
        impl_->host_payload.meta_policy.recov_probe_th = prev_recov_th;
        impl_->host_payload.meta_policy.recov_probe_bias = prev_recov_bias;
    }
    if (impl_->meta_enabled && impl_->host_payload.meta_policy.stop_on_decision == 0u) {
        impl_->host_payload.meta_policy.stop_on_decision = 1u;
    }
    impl_->host_payload.decode_args.meta_h3_cur = impl_->meta_enabled ? impl_->dev_meta_h3_cur : nullptr;
    impl_->host_payload.decode_tail_args.meta_h3_cur = impl_->meta_enabled ? impl_->dev_meta_h3_cur : nullptr;
    impl_->host_payload.decode_coda_args.meta_h3_cur = impl_->meta_enabled ? impl_->dev_meta_h3_cur : nullptr;
    impl_->host_payload.lm_args.block_z = impl_->meta_enabled ? impl_->dev_block_z : nullptr;
    impl_->host_payload.lm_args.block_s = impl_->meta_enabled ? impl_->dev_block_s : nullptr;
    return reset_meta_guard(cs);
}

Status Inkling2McuDecodeRuntime::configure_mid_probe(
    std::span<const float> probe_weights,
    float probe_bias,
    float probe_threshold,
    uint32_t min_steps,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    if (probe_weights.empty()) {
        impl_->mid_probe_enabled = false;
        impl_->host_payload.meta_policy.mid_enabled = 0u;
        impl_->host_payload.meta_policy.mid_min_t = 0u;
        impl_->host_payload.meta_policy.mid_probe_th = 0.0f;
        impl_->host_payload.meta_policy.mid_probe_bias = 0.0f;
        return Status::make_ok();
    }
    if (probe_weights.size() != kInkling2McuHidden) {
        return Status::invalid_argument("inkling2 MCU mid-probe weights size mismatch",
                                        __FILE__, __LINE__);
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(impl_->dev_mid_probe_w, probe_weights.data(),
                       probe_weights.size() * sizeof(float),
                       hipMemcpyHostToDevice, cs) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync(inkling2 mid probe)", "upload failed",
                                 __FILE__, __LINE__);
    }
    impl_->mid_probe_enabled = true;
    impl_->host_payload.meta_policy.mid_enabled = 1u;
    impl_->host_payload.meta_policy.mid_min_t = min_steps;
    impl_->host_payload.meta_policy.mid_probe_th = probe_threshold;
    impl_->host_payload.meta_policy.mid_probe_bias = probe_bias;
    return impl_->session.wait_stream(cs, 10000u);
}

Status Inkling2McuDecodeRuntime::configure_recov_probe(
    std::span<const float> probe_weights,
    float probe_bias,
    float probe_threshold,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    if (probe_weights.empty()) {
        impl_->recov_probe_enabled = false;
        impl_->host_payload.meta_policy.recov_enabled = 0u;
        impl_->host_payload.meta_policy.recov_probe_th = 0.0f;
        impl_->host_payload.meta_policy.recov_probe_bias = 0.0f;
        return Status::make_ok();
    }
    if (probe_weights.size() != kInkling2McuHidden) {
        return Status::invalid_argument("inkling2 MCU recov-probe weights size mismatch",
                                        __FILE__, __LINE__);
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(impl_->dev_recov_probe_w, probe_weights.data(),
                       probe_weights.size() * sizeof(float),
                       hipMemcpyHostToDevice, cs) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync(inkling2 recov probe)", "upload failed",
                                 __FILE__, __LINE__);
    }
    impl_->recov_probe_enabled = true;
    impl_->host_payload.meta_policy.recov_enabled = 1u;
    impl_->host_payload.meta_policy.recov_probe_th = probe_threshold;
    impl_->host_payload.meta_policy.recov_probe_bias = probe_bias;
    return impl_->session.wait_stream(cs, 10000u);
}

Status Inkling2McuDecodeRuntime::configure_latent_loop(
    const Inkling2McuLatentPolicy& policy,
    std::span<const float> probe_weights,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (!probe_weights.empty()) {
        if (probe_weights.size() != kInkling2McuHidden) {
            return Status::invalid_argument("inkling2 MCU latent-probe weights size mismatch",
                                            __FILE__, __LINE__);
        }
        if (hipMemcpyAsync(impl_->dev_latent_probe_w, probe_weights.data(),
                           probe_weights.size() * sizeof(float),
                           hipMemcpyHostToDevice, cs) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(inkling2 latent probe)", "upload failed",
                                     __FILE__, __LINE__);
        }
    }
    impl_->host_payload.latent_policy = policy;
    impl_->latent_loop_enabled = (policy.mode != 0u);
    if (hipMemsetAsync(impl_->dev_latent_state, 0, sizeof(Inkling2McuLatentState), cs) != hipSuccess) {
        return Status::hip_error("hipMemsetAsync(inkling2 latent reset)", "clear failed",
                                 __FILE__, __LINE__);
    }
    impl_->host_shared->latent = Inkling2McuLatentState{};
    return impl_->session.wait_stream(cs, 10000u);
}

Status Inkling2McuDecodeRuntime::configure_sidecar(
    const Inkling2McuSidecarPolicy& policy,
    const Inkling2McuSidecarWeights* weights,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (weights != nullptr) {
        if (hipMemcpyAsync(impl_->dev_sidecar_weights, weights, sizeof(Inkling2McuSidecarWeights),
                           hipMemcpyHostToDevice, cs) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(inkling2 sidecar weights)", "upload failed",
                                     __FILE__, __LINE__);
        }
    }
    impl_->host_payload.sidecar_policy = policy;
    impl_->sidecar_enabled = (policy.enabled != 0u);
    if (hipMemsetAsync(impl_->dev_sidecar_state, 0, sizeof(Inkling2McuSidecarState), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_u_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess) {
        return Status::hip_error("hipMemsetAsync(inkling2 sidecar reset)", "clear failed",
                                 __FILE__, __LINE__);
    }
    impl_->host_shared->sidecar = Inkling2McuSidecarState{};
    return impl_->session.wait_stream(cs, 10000u);
}

Status Inkling2McuDecodeRuntime::configure_sidecar_v5(
    const Inkling2McuSidecarPolicy& policy,
    const Inkling2McuSidecarV5Weights* weights,
    hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
        return wst;
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (weights != nullptr) {
        if (hipMemcpyAsync(impl_->dev_sidecar_v5_weights, weights, sizeof(Inkling2McuSidecarV5Weights),
                           hipMemcpyHostToDevice, cs) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(inkling2 sidecar v5 weights)", "upload failed",
                                     __FILE__, __LINE__);
        }
    }
    impl_->host_payload.sidecar_policy = policy;
    impl_->sidecar_enabled = (policy.enabled != 0u);
    if (hipMemsetAsync(impl_->dev_sidecar_state, 0, sizeof(Inkling2McuSidecarState), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_u_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_v5_hist, 0,
                       static_cast<std::size_t>(mcu::kMcuSidecarV5ConvK) * mcu::kMcuSidecarV5HidDim * sizeof(float), cs) != hipSuccess) {
        return Status::hip_error("hipMemsetAsync(inkling2 sidecar v5 reset)", "clear failed",
                                 __FILE__, __LINE__);
    }
    impl_->host_shared->sidecar = Inkling2McuSidecarState{};
    return impl_->session.wait_stream(cs, 10000u);
}

Status Inkling2McuDecodeRuntime::capture_conv_snapshot(
    uint32_t slot, uint32_t pos, hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    if (slot >= kInkling2McuMaxSnapshots) {
        return Status::invalid_argument("inkling2 MCU snapshot slot out of range",
                                        __FILE__, __LINE__);
    }
    impl_->host_payload.conv_snap_mode = 0u;
    impl_->host_payload.conv_snap_slot = slot;
    impl_->host_payload.conv_snap_pos = pos;
    const Status st = impl_->launch_epoch(kInklingConvSnapStartPc, stream, 10000u);
    if (!st.ok()) return st;
    if (impl_->meta_enabled) {
        auto scope = gpu::ScopedDevice::create(impl_->device);
        if (!scope.ok()) return scope.status();
        hipStream_t cs = impl_->session.copy_stream();
        const std::size_t ring_bytes =
            static_cast<std::size_t>(kInkling2McuMetaH3Win) * kInkling2McuHidden * sizeof(float);
        const std::size_t sum_bytes = static_cast<std::size_t>(kInkling2McuHidden) * sizeof(float);
        const std::size_t hist_bytes = static_cast<std::size_t>(kInkling2McuMetaRepHist) * sizeof(uint32_t);
        if (hipMemcpyAsync(&impl_->dev_snap_meta[slot].state, impl_->dev_meta_state,
                           sizeof(Inkling2McuMetaState), hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_snap_h3_ring + static_cast<std::size_t>(slot) * kInkling2McuMetaH3Win * kInkling2McuHidden,
                           impl_->dev_meta_h3_ring, ring_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_snap_h3_sum + static_cast<std::size_t>(slot) * kInkling2McuHidden,
                           impl_->dev_meta_h3_sum, sum_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_snap_tok_hist + static_cast<std::size_t>(slot) * kInkling2McuMetaRepHist,
                           impl_->dev_meta_tok_hist, hist_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(capture meta snapshot)", "copy failed",
                                     __FILE__, __LINE__);
        }
        return impl_->session.wait_stream(cs, 10000u);
    }
    return Status::make_ok();
}

Status Inkling2McuDecodeRuntime::restore_conv_snapshot(
    uint32_t slot, uint32_t pos, hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    if (slot >= kInkling2McuMaxSnapshots) {
        return Status::invalid_argument("inkling2 MCU snapshot slot out of range",
                                        __FILE__, __LINE__);
    }
    impl_->host_payload.conv_snap_mode = 1u;
    impl_->host_payload.conv_snap_slot = slot;
    impl_->host_payload.conv_snap_pos = pos;
    const Status st = impl_->launch_epoch(kInklingConvSnapStartPc, stream, 10000u);
    if (!st.ok()) return st;
    if (impl_->meta_enabled) {
        auto scope = gpu::ScopedDevice::create(impl_->device);
        if (!scope.ok()) return scope.status();
        hipStream_t cs = impl_->session.copy_stream();
        const std::size_t ring_bytes =
            static_cast<std::size_t>(kInkling2McuMetaH3Win) * kInkling2McuHidden * sizeof(float);
        const std::size_t sum_bytes = static_cast<std::size_t>(kInkling2McuHidden) * sizeof(float);
        const std::size_t hist_bytes = static_cast<std::size_t>(kInkling2McuMetaRepHist) * sizeof(uint32_t);
        if (hipMemcpyAsync(impl_->dev_meta_state, &impl_->dev_snap_meta[slot].state,
                           sizeof(Inkling2McuMetaState), hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(&impl_->dev_shared->meta, &impl_->dev_snap_meta[slot].state,
                           sizeof(Inkling2McuMetaState), hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_meta_h3_ring,
                           impl_->dev_snap_h3_ring + static_cast<std::size_t>(slot) * kInkling2McuMetaH3Win * kInkling2McuHidden,
                           ring_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_meta_h3_sum,
                           impl_->dev_snap_h3_sum + static_cast<std::size_t>(slot) * kInkling2McuHidden,
                           sum_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess ||
            hipMemcpyAsync(impl_->dev_meta_tok_hist,
                           impl_->dev_snap_tok_hist + static_cast<std::size_t>(slot) * kInkling2McuMetaRepHist,
                           hist_bytes, hipMemcpyDeviceToDevice, cs) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(restore meta snapshot)", "copy failed",
                                     __FILE__, __LINE__);
        }
        return impl_->session.wait_stream(cs, 10000u);
    }
    return Status::make_ok();
}

Status Inkling2McuDecodeRuntime::reset_meta_guard(hipStream_t stream) {
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (stream != impl_->session.copy_stream()) {
        if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
            return wst;
        }
    }
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemsetAsync(impl_->dev_meta_h3_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_meta_state, 0, sizeof(Inkling2McuMetaState), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_latent_state, 0, sizeof(Inkling2McuLatentState), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_meta_ring, 0, kInkling2McuMetaRingCap * sizeof(Inkling2McuMetaFrame), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_snap_meta, 0, kInkling2McuMaxSnapshots * sizeof(Inkling2McuSnapshotMeta), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_mid_v40_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_state, 0, sizeof(Inkling2McuSidecarState), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_u_sum, 0, kInkling2McuHidden * sizeof(float), cs) != hipSuccess ||
        hipMemsetAsync(impl_->dev_sidecar_v5_hist, 0,
                       static_cast<std::size_t>(mcu::kMcuSidecarV5ConvK) * mcu::kMcuSidecarV5HidDim * sizeof(float), cs) != hipSuccess) {
        return Status::hip_error("hipMemsetAsync(inkling2 meta reset)", "clear failed",
                                 __FILE__, __LINE__);
    }
    impl_->host_shared->meta = Inkling2McuMetaState{};
    impl_->host_shared->latent = Inkling2McuLatentState{};
    impl_->host_shared->sidecar = Inkling2McuSidecarState{};
    return impl_->session.wait_stream(cs, 10000u);
}

Inkling2McuMetaState Inkling2McuDecodeRuntime::meta_snapshot() const noexcept {
    if (!impl_ || !impl_->host_shared) return Inkling2McuMetaState{};
    std::atomic_thread_fence(std::memory_order_acquire);
    return impl_->host_shared->meta;
}

Inkling2McuLatentState Inkling2McuDecodeRuntime::latent_loop_snapshot() const noexcept {
    if (!impl_ || !impl_->host_shared) return Inkling2McuLatentState{};
    std::atomic_thread_fence(std::memory_order_acquire);
    return impl_->host_shared->latent;
}

Inkling2McuSidecarState Inkling2McuDecodeRuntime::sidecar_snapshot() const noexcept {
    if (!impl_ || !impl_->host_shared) return Inkling2McuSidecarState{};
    std::atomic_thread_fence(std::memory_order_acquire);
    return impl_->host_shared->sidecar;
}

Status Inkling2McuDecodeRuntime::sidecar_trace_snapshot(
    std::vector<float>& out_meta,
    std::vector<float>& out_du,
    hipStream_t stream) const {
    out_meta.clear();
    out_du.clear();
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    const Inkling2McuSidecarState ss = sidecar_snapshot();
    const uint32_t count = std::min<uint32_t>(ss.trace_count, mcu::kMcuSidecarTraceCap);
    if (count == 0u) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (stream != impl_->session.copy_stream()) {
        if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
            return wst;
        }
    }
    out_meta.resize(static_cast<std::size_t>(count) * mcu::kMcuSidecarTraceMetaCols);
    out_du.resize(static_cast<std::size_t>(count) * kInkling2McuHidden);
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(out_meta.data(), impl_->dev_sidecar_trace_meta,
                       out_meta.size() * sizeof(float), hipMemcpyDeviceToHost, cs) != hipSuccess ||
        hipMemcpyAsync(out_du.data(), impl_->dev_sidecar_trace_du,
                       out_du.size() * sizeof(float), hipMemcpyDeviceToHost, cs) != hipSuccess) {
        out_meta.clear();
        out_du.clear();
        return Status::hip_error("hipMemcpyAsync(inkling2 sidecar trace)", "download failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wst = impl_->session.wait_stream(cs, 10000u); !wst.ok()) {
        out_meta.clear();
        out_du.clear();
        return wst;
    }
    return Status::make_ok();
}

Status Inkling2McuDecodeRuntime::meta_ring_snapshot(
    std::vector<Inkling2McuMetaFrame>& out, hipStream_t stream) const {
    out.clear();
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    const Inkling2McuMetaState st = meta_snapshot();
    const uint32_t wpos = st.ring_write_pos;
    const uint32_t count = std::min<uint32_t>(wpos, kInkling2McuMetaRingCap);
    if (count == 0u) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (stream != impl_->session.copy_stream()) {
        if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
            return wst;
        }
    }
    std::vector<Inkling2McuMetaFrame> raw(kInkling2McuMetaRingCap);
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(raw.data(), impl_->dev_meta_ring,
                       raw.size() * sizeof(Inkling2McuMetaFrame),
                       hipMemcpyDeviceToHost, cs) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync(inkling2 meta ring)", "download failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wst = impl_->session.wait_stream(cs, 10000u); !wst.ok()) {
        return wst;
    }
    out.resize(count);
    const uint32_t start = (wpos >= kInkling2McuMetaRingCap) ? (wpos & (kInkling2McuMetaRingCap - 1u)) : 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        out[i] = raw[(start + i) & (kInkling2McuMetaRingCap - 1u)];
    }
    return Status::make_ok();
}

Status Inkling2McuDecodeRuntime::mid_v40_mean_snapshot(
    std::vector<float>& out, hipStream_t stream) const {
    out.clear();
    if (!impl_ || !impl_->initialized) {
        return Status::invalid_state("inkling2 MCU runtime inactive", __FILE__, __LINE__);
    }
    const Inkling2McuMetaState st = meta_snapshot();
    if (st.mid_probe_count == 0u) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(impl_->device);
    if (!scope.ok()) return scope.status();
    if (stream != impl_->session.copy_stream()) {
        if (const Status wst = impl_->session.wait_stream(stream, 10000u); !wst.ok()) {
            return wst;
        }
    }
    out.resize(kInkling2McuHidden);
    hipStream_t cs = impl_->session.copy_stream();
    if (hipMemcpyAsync(out.data(), impl_->dev_mid_v40_sum,
                       out.size() * sizeof(float),
                       hipMemcpyDeviceToHost, cs) != hipSuccess) {
        out.clear();
        return Status::hip_error("hipMemcpyAsync(inkling2 mid_v40_sum)", "download failed",
                                 __FILE__, __LINE__);
    }
    if (const Status wst = impl_->session.wait_stream(cs, 10000u); !wst.ok()) {
        out.clear();
        return wst;
    }
    const float inv_n = 1.0f / static_cast<float>(st.mid_probe_count);
    for (float& v : out) v *= inv_n;
    return Status::make_ok();
}

bool Inkling2McuDecodeRuntime::meta_guard_enabled() const noexcept {
    return impl_ && impl_->initialized && impl_->meta_enabled;
}

bool Inkling2McuDecodeRuntime::mid_probe_enabled() const noexcept {
    return impl_ && impl_->initialized && impl_->mid_probe_enabled;
}

bool Inkling2McuDecodeRuntime::recov_probe_enabled() const noexcept {
    return impl_ && impl_->initialized && impl_->recov_probe_enabled;
}

bool Inkling2McuDecodeRuntime::latent_loop_enabled() const noexcept {
    return impl_ && impl_->initialized && impl_->latent_loop_enabled;
}

bool Inkling2McuDecodeRuntime::sidecar_enabled() const noexcept {
    return impl_ && impl_->initialized && impl_->sidecar_enabled;
}

uint32_t Inkling2McuDecodeRuntime::swa_rewind_margin() const noexcept {
    return impl_ ? impl_->swa_rewind_margin : 0u;
}

Status Inkling2McuDecodeRuntime::pause() noexcept {
    if (!impl_) return Status::make_ok();
    std::optional<gpu::ScopedDevice> scope;
    if (impl_->device >= 0) {
        auto sc = gpu::ScopedDevice::create(impl_->device);
        if (!sc.ok()) return sc.status();
        scope.emplace(sc.release());
    }
    const Status st = impl_->session.stop_resident();
    if (!st.ok()) impl_->initialized = false;
    return st;
}

Status Inkling2McuDecodeRuntime::shutdown() noexcept {
    if (!impl_) return Status::make_ok();
    return impl_->shutdown();
}

bool Inkling2McuDecodeRuntime::valid() const noexcept {
    return impl_ && impl_->initialized;
}

bool Inkling2McuDecodeRuntime::shared_wgp() const noexcept {
    return impl_ && impl_->session.shared_wgp();
}

uint32_t Inkling2McuDecodeRuntime::active_grid() const noexcept {
    return impl_ ? impl_->session.active_grid() : 0u;
}

}
