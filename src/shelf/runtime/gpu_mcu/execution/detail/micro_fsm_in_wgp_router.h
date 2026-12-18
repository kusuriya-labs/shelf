struct alignas(64) McuWgpMailbox {
    uint32_t cmd;
    uint32_t out_active_groups;
    uint32_t out_max_rows;
    uint32_t runtime_binding_count;
    const McuMoeDecodePlanArgs* router_args;
    const ::shelf::kernel::MoeCombineHyperApplyArgs* combine_args;
    const McuMtpAcceptArgs* mtp_accept_args;
    const McuMtpDraftStepArgs* mtp_draft_step_args;
    const McuMetaGuardArgs* meta_guard_args;
    McuRuntimeNodeBinding* runtime_bindings;
    uint32_t wait_ema[64];
};

__device__ __noinline__ void mcu_in_wgp_moe_decode_plan(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const McuMoeDecodePlanArgs* args = mb->router_args;
    if (args == nullptr) return;
    const float* logits = args->logits;
    const uint32_t stride = args->stride;
    const ::shelf::kernel::MoePlanArrays p = args->plan;
    const uint32_t rows = args->rows;
    const uint32_t capacity = args->capacity;
    uint32_t* error_word = args->error_word;
    uint32_t* route_freq = args->route_freq;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned wave = tid >> 5u;

    __shared__ unsigned masks[256];
    __shared__ unsigned first_group[256];
    __shared__ unsigned wave_rows[8];
    __shared__ unsigned wave_groups[8];
    __shared__ unsigned wave_max_n[8];
    __shared__ unsigned selected[16 * 8];

    if (tid < 256u) masks[tid] = 0u;
    for (unsigned r = tid; r < capacity; r += 256u) p.row_token[r] = -1;
    __syncthreads();

    for (unsigned token = wave; token < rows; token += 8u) {
        float x[8];
        float peak = -INFINITY;
        unsigned invalid = 0u;
#pragma unroll
        for (unsigned j = 0u; j < 8u; ++j) {
            const float v = logits[static_cast<size_t>(token) * stride + j * 32u + lane];
            invalid |= !isfinite(v);
            x[j] = isfinite(v) ? v : -INFINITY;
            peak = fmaxf(peak, x[j]);
        }
        if (__ballot(invalid) != 0ULL && lane == 0u && error_word != nullptr) {
            atomicCAS(error_word, 0u, 1u);
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            peak = fmaxf(peak, __shfl_xor(peak, off));
        }
        if (!isfinite(peak)) peak = 0.0f;
        float lo = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j += 2u) {
            x[j] = expf(x[j] - peak);
            x[j + 1u] = expf(x[j + 1u] - peak);
            lo += x[j];
            hi += x[j + 1u];
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            lo += __shfl_xor(lo, off);
            hi += __shfl_xor(hi, off);
        }
        const float sum = __shfl(lo + hi, 0);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; ++j) x[j] *= inv;
        float chosen_sum = 0.0f;
        float weight = 0.0f;
        unsigned expert = 0u;
        for (unsigned k = 0u; k < 8u; ++k) {
            float best = -1.0f;
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) best = fmaxf(best, x[j]);
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) {
                best = fmaxf(best, __shfl_xor(best, off));
            }
            unsigned idx = 256u;
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                if (x[j] == best) idx = min(idx, j * 32u + lane);
            }
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) {
                idx = min(idx, __shfl_xor(idx, off));
            }
#pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                if (idx == j * 32u + lane) x[j] = -1.0f;
            }
            chosen_sum += best;
            if (lane == k) {
                expert = idx;
                weight = best;
            }
        }
        if (lane < 8u) {
            const unsigned slot = token * 8u + lane;
            selected[slot] = expert;
            p.sel_expert[slot] = static_cast<int32_t>(expert);
            p.sel_weight[slot] = chosen_sum > 0.0f ? weight / chosen_sum : 0.0f;
            atomicOr(&masks[expert], 1u << token);
        }
    }
    __syncthreads();

    unsigned n = 0u;
    unsigned row = 0u;
    unsigned group = 0u;
    if (tid < 256u) {
        n = __popc(masks[tid]);
        const unsigned active = __ballot(n != 0u);
        row = n;
        unsigned max_n = n;
#pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1u) {
            const unsigned other = __shfl_up(row, off);
            if (lane >= off) row += other;
            max_n = max(max_n, __shfl_xor(max_n, off));
        }
        if (lane == 31u) {
            wave_rows[wave] = row;
            wave_groups[wave] = __popc(active);
            wave_max_n[wave] = max_n;
        }
        row -= n;
        group = __popc(active & ((1u << lane) - 1u));
    }
    __syncthreads();

    if (tid < 256u) {
        for (unsigned w = 0u; w < wave; ++w) {
            row += wave_rows[w];
            group += wave_groups[w];
        }
        first_group[tid] = group;
        p.expert_row_begin[tid] = p.tile_base[tid] = row;
        p.expert_group_begin[tid] = group;
        if (n != 0u) {
            p.group_rows[group] = p.hit_rows[group] = n;
            p.hit_slot[group] = p.group_expert[group] = tid;
            p.hit_base[group] = p.hit_expert_group_begin[tid] = group;
            if (route_freq != nullptr) atomicAdd(route_freq + tid, n);
        }
        if (tid == 255u) {
            const unsigned total_groups = group + (n != 0u ? 1u : 0u);
            p.expert_row_begin[256] = row + n;
            p.expert_group_begin[256] = *p.group_count = *p.hit_count = total_groups;
            *p.miss_count = 0u;
            unsigned overall_max = 0u;
#pragma unroll
            for (unsigned w = 0u; w < 8u; ++w) {
                overall_max = max(overall_max, wave_max_n[w]);
            }
            mb->out_active_groups = total_groups;
            mb->out_max_rows = overall_max;
        }
    }
    __syncthreads();

    if (tid < rows * 8u) {
        const unsigned e = selected[tid];
        const unsigned t = tid / 8u;
        const unsigned r = first_group[e] * 16u + __popc(masks[e] & ((1u << t) - 1u));
        p.row_token[r] = static_cast<int32_t>(t);
        p.slot_row_of[tid] = static_cast<int32_t>(r);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

__device__ __noinline__ void mcu_in_wgp_moe_combine_hc4(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const ::shelf::kernel::MoeCombineHyperApplyArgs* argp = mb->combine_args;
    if (argp == nullptr) return;
    const ::shelf::kernel::MoeCombineHyperApplyArgs args = *argp;
    if (args.rows == 0u || args.hc != 4u) return;

    auto bf16_bits_f32 = [](uint32_t bits) -> float {
        return __uint_as_float(bits << 16u);
    };
    auto bf16_f32 = [](::shelf::bf16_t v) -> float {
        return __uint_as_float(static_cast<uint32_t>(v.data) << 16u);
    };
    auto f32_bf16_bits = [](float v) -> uint32_t {
        return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v)));
    };
    auto fma_bf16x8 = [&](uint4 packed, float w, float (&acc)[8]) {
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            acc[2u * p + 0u] = __fmaf_rn(w, bf16_bits_f32(words[p] & 0xFFFFu), acc[2u * p + 0u]);
            acc[2u * p + 1u] = __fmaf_rn(w, bf16_bits_f32(words[p] >> 16u), acc[2u * p + 1u]);
        }
    };
    auto pack_bf16x8 = [&](const float (&v)[8]) -> uint4 {
        uint32_t words[4];
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            words[p] = f32_bf16_bits(v[2u * p + 0u]) | (f32_bf16_bits(v[2u * p + 1u]) << 16u);
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    };
    auto unpack_bf16x8 = [&](uint4 packed, float (&v)[8]) {
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            v[2u * p + 0u] = bf16_bits_f32(words[p] & 0xFFFFu);
            v[2u * p + 1u] = bf16_bits_f32(words[p] >> 16u);
        }
    };
    auto apply_bf16x8 = [&](uint4 rv, const float (&yv)[8], float inj) -> uint4 {
        const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        uint32_t ow[4];
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float a0 = bf16_bits_f32(rw[p] & 0xFFFFu);
            const float a1 = bf16_bits_f32(rw[p] >> 16u);
            ow[p] = f32_bf16_bits(__fmaf_rn(inj, yv[2u * p + 0u], a0)) |
                    (f32_bf16_bits(__fmaf_rn(inj, yv[2u * p + 1u], a1)) << 16u);
        }
        return make_uint4(ow[0], ow[1], ow[2], ow[3]);
    };
    auto norm_bf16x8 = [&](uint4 av, uint4 wv, float inv) -> uint4 {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ow[4];
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float x0 = bf16_bits_f32(aw[p] & 0xFFFFu);
            const float x1 = bf16_bits_f32(aw[p] >> 16u);
            const float w0 = bf16_bits_f32(ww[p] & 0xFFFFu);
            const float w1 = bf16_bits_f32(ww[p] >> 16u);
            ow[p] = f32_bf16_bits((x0 * inv) * (1.0f + w0)) |
                    (f32_bf16_bits((x1 * inv) * (1.0f + w1)) << 16u);
        }
        return make_uint4(ow[0], ow[1], ow[2], ow[3]);
    };

    constexpr uint32_t kHc = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t f = tid * 8u;
    const bool active = f < args.hidden;

    __shared__ int32_t s_row[16];
    __shared__ float s_weight[16];
    __shared__ float wave_sums[kHc][8];
    __shared__ float s_inv[kHc];

    for (uint32_t t = 0u; t < args.rows; ++t) {
        if (tid < 32u) {
            int32_t r = INT32_MAX;
            float w = 0.0f;
            if (tid < args.top_k) {
                const size_t at = static_cast<size_t>(t) * args.top_k + tid;
                r = args.slot_row_of[at];
                w = args.sel_weight[at];
            }
            uint32_t order = tid;
            auto cas = [&](uint32_t xor_mask, bool ascending) {
                const int32_t orow = __shfl_xor_sync(0xffffffffULL, r, xor_mask);
                const float ow = __shfl_xor_sync(0xffffffffULL, w, xor_mask);
                const uint32_t other_order = __shfl_xor_sync(0xffffffffULL, order, xor_mask);
                const bool partner_hi = (tid & xor_mask) != 0u;
                const bool less = r < orow || (r == orow && order < other_order);
                const bool take_larger = ascending == partner_hi;
                if (take_larger ? less : !less) {
                    order = other_order;
                    r = orow;
                    w = ow;
                }
            };
            cas(1u, (tid & 2u) == 0u);
            cas(2u, (tid & 4u) == 0u);
            cas(1u, (tid & 4u) == 0u);
            cas(4u, true);
            cas(2u, true);
            cas(1u, true);
            if (tid < args.top_k) {
                s_row[tid] = r;
                s_weight[tid] = w;
            }
        }
        __syncthreads();

        float gate = 0.0f;
        if (args.shared_output != nullptr) {
            if (args.gate_bf16) {
                const auto* gb = static_cast<const ::shelf::bf16_t*>(args.shared_gate_weight);
                gate = bf16_f32(gb[static_cast<size_t>(t) * args.shared_gate_row_stride]);
            } else {
                const auto* gf = static_cast<const float*>(args.shared_gate_weight);
                gate = gf[static_cast<size_t>(t) * args.shared_gate_row_stride];
            }
            if (args.gate_sigmoid) gate = 1.0f / (1.0f + __expf(-gate));
        }

        float yv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (args.include_experts) {
                for (uint32_t j = 0u; j < args.top_k; ++j) {
                    const int32_t r = s_row[j];
                    if (r < 0) continue;
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        args.expert_output + static_cast<size_t>(r) * args.expert_row_stride + f);
                    fma_bf16x8(v, s_weight[j], acc);
                }
            }
            if (args.shared_output != nullptr) {
                const uint4 sv = *reinterpret_cast<const uint4*>(
                    args.shared_output + static_cast<size_t>(t) * args.shared_row_stride + f);
                fma_bf16x8(sv, gate, acc);
            }
            unpack_bf16x8(pack_bf16x8(acc), yv);
        }

        const ::shelf::bf16_t* raw_row = args.raw + static_cast<size_t>(t) * args.raw_stride;
        const ::shelf::bf16_t* inj_row = args.injection + static_cast<size_t>(t) * args.injection_stride;
        ::shelf::bf16_t* apply_row =
            args.apply_output + static_cast<size_t>(t) * args.apply_output_stride;

        float inj[kHc];
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            inj[h] = bf16_f32(inj_row[h]);
        }

        uint4 av[kHc];
        float sum0[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum1[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint4 rv = *reinterpret_cast<const uint4*>(
                    raw_row + static_cast<size_t>(h) * args.hidden + f);
                av[h] = apply_bf16x8(rv, yv, inj[h]);
                *reinterpret_cast<uint4*>(
                    apply_row + static_cast<size_t>(h) * args.hidden + f) = av[h];
                if (args.with_rmsnorm) {
                    const uint32_t words[4] = {av[h].x, av[h].y, av[h].z, av[h].w};
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const float v0 = bf16_bits_f32(words[p] & 0xFFFFu);
                        const float v1 = bf16_bits_f32(words[p] >> 16u);
                        sum0[h] = __fmaf_rn(v0, v0, sum0[h]);
                        sum1[h] = __fmaf_rn(v1, v1, sum1[h]);
                    }
                }
            }
        }

        if (args.with_rmsnorm) {
            auto wave_sum = [](float v) -> float {
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    v += __shfl_xor(v, off);
                }
                return v;
            };
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const float wsum = wave_sum(sum0[h] + sum1[h]);
                if (lane == 0u) wave_sums[h][wave] = wsum;
            }
            __syncthreads();
            if (wave == 0u) {
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    float total = lane < 8u ? wave_sums[h][lane] : 0.0f;
                    total = wave_sum(total);
                    if (lane == 0u) {
                        s_inv[h] = rsqrtf(total / static_cast<float>(args.hidden) + args.eps);
                    }
                }
            }
            __syncthreads();
            if (active) {
                ::shelf::bf16_t* norm_row =
                    args.norm_output + static_cast<size_t>(t) * args.norm_output_stride;
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        args.norm_weight + static_cast<size_t>(h) * args.hidden + f);
                    const uint4 nv = norm_bf16x8(av[h], wv, s_inv[h]);
                    *reinterpret_cast<uint4*>(
                        norm_row + static_cast<size_t>(h) * args.hidden + f) = nv;
                }
            }
        }
        if (t + 1u < args.rows) {
            __syncthreads();
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

__device__ __forceinline__ void mcu_in_wgp_copy_u16(
    uint16_t* dst, const uint16_t* src, uint64_t n, uint32_t tid);
__device__ __forceinline__ void mcu_in_wgp_kv_copy_token(
    const McuMtpRollbackArgs* a, uint32_t tid);
__device__ __noinline__ void mcu_in_wgp_mtp_accept_top2_fixup(
    const McuMtpAcceptArgs* a, uint32_t b, uint32_t is_exit, uint32_t bank, uint32_t tid);
__device__ __forceinline__ void mcu_draft_hot_vocab_touch_impl(
    McuDraftHotVocabState* hv, int32_t tok) {
    if (hv == nullptr || hv->enabled == 0u || tok < 0) return;
    const uint32_t blk = static_cast<uint32_t>(tok) >> 7u;
    if (blk >= hv->vocab_blocks) return;
    const uint32_t cap = hv->max_blocks <= kMcuDraftHotMaxBlocks
        ? hv->max_blocks
        : kMcuDraftHotMaxBlocks;
    if (cap == 0u) return;
    const uint32_t cnt = hv->count < cap ? hv->count : cap;
    uint32_t found = cnt;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (hv->blocks[i] == static_cast<int32_t>(blk)) {
            found = i;
            break;
        }
    }
    if (found == 0u) return;
    if (found < cnt) {
        for (uint32_t i = found; i > 0u; --i) {
            hv->blocks[i] = hv->blocks[i - 1u];
        }
        hv->blocks[0] = static_cast<int32_t>(blk);
        return;
    }
    const uint32_t new_cnt = (cnt < cap) ? (cnt + 1u) : cap;
    for (uint32_t i = new_cnt - 1u; i > 0u; --i) {
        hv->blocks[i] = hv->blocks[i - 1u];
    }
    hv->blocks[0] = static_cast<int32_t>(blk);
    hv->count = new_cnt;
}

__device__ __noinline__ void mcu_draft_hot_vocab_touch_batch(
    McuDraftHotVocabState* hv, const int32_t* toks, uint32_t cnt) {
    if (hv == nullptr || hv->enabled == 0u || toks == nullptr) return;
    for (uint32_t i = 0u; i < cnt && i < 8u; ++i) {
        mcu_draft_hot_vocab_touch_impl(hv, toks[i]);
    }
}

__device__ __forceinline__ void mcu_draft_hot_vocab_prepare(
    const McuMtpDraftStepArgs* a, McuWgpMailbox* mb, uint32_t tid) {
    if (a == nullptr) return;
    McuDraftHotVocabState* hv = a->hot_vocab;
    const bool dfa_on = (a->sampling_state != nullptr && a->sampling_state->dfa.enabled != 0u);
    const bool in_cooldown = (hv != nullptr && hv->cooldown > 0u);
    if (in_cooldown && tid == 0u) {
        hv->cooldown -= 1u;
    }
    const bool use_hot =
        hv != nullptr && hv->enabled != 0u && !dfa_on && !in_cooldown &&
        hv->count > 0u && hv->count <= kMcuDraftHotMaxBlocks &&
        hv->ema_top1 > 0.0f &&
        a->hs_unique_blocks != nullptr &&
        a->hs_row_masks != nullptr &&
        a->hs_unique_count != nullptr;
    if (use_hot) {
        if (tid < hv->count) {
            a->hs_unique_blocks[tid] = hv->blocks[tid];
            a->hs_row_masks[tid] = 1ull;
        }
        if (tid == 0u) {
            *a->hs_unique_count = hv->count;
            hv->active_pass = 1u;
            if (mb->runtime_bindings != nullptr) {
                if (a->hs_fwd_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[a->hs_fwd_pc].enabled = 0u;
                }
                if (a->hs_pick_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[a->hs_pick_pc].enabled = 0u;
                }
                if (a->hs_refine_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[a->hs_refine_pc].workgroup_count_x = hv->count;
                }
            }
        }
    } else if (tid == 0u) {
        if (hv != nullptr) hv->active_pass = 0u;
        if (mb->runtime_bindings != nullptr) {
            if (a->hs_fwd_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->hs_fwd_pc].enabled = 1u;
            }
            if (a->hs_pick_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->hs_pick_pc].enabled = 1u;
            }
            if (a->hs_refine_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->hs_refine_pc].workgroup_count_x = a->draft_hot_fallback;
            }
        }
    }
}
__device__ __noinline__ void mcu_in_wgp_mtp_accept_copy_hidden(
    const McuMtpCopyHiddenArgs* ch, uint32_t tid) {
    if (ch == nullptr || ch->rows == 0u || ch->src == nullptr || ch->dst == nullptr) {
        return;
    }
    const uint32_t total_bytes = ch->rows * ch->row_bytes;
    const uint32_t vec_count = total_bytes >> 4u;
    if ((reinterpret_cast<uintptr_t>(ch->dst) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ch->src) & 15u) == 0u) {
        auto* d16 = reinterpret_cast<uint4*>(ch->dst);
        const auto* s16 = reinterpret_cast<const uint4*>(ch->src);
        for (uint32_t i = tid; i < vec_count; i += 256u) {
            d16[i] = s16[i];
        }
        for (uint32_t i = (vec_count << 4u) + tid; i < total_bytes; i += 256u) {
            ch->dst[i] = ch->src[i];
        }
    } else {
        for (uint32_t i = tid; i < total_bytes; i += 256u) {
            ch->dst[i] = ch->src[i];
        }
    }
}
__device__ __forceinline__ void mcu_shadow_ngram_ingest_pending(McuShadowNgramState* ng);
__device__ __noinline__ void mcu_in_wgp_mtp_accept_tree_m13_fixup(
    const McuMtpAcceptArgs* a,
    uint32_t p1,
    uint32_t p2,
    uint32_t committed,
    uint32_t is_exit,
    uint32_t bank,
    uint32_t trace_base,
    uint32_t tid);

__device__ __noinline__ bool mcu_in_wgp_sample_from_multi_wgp(
    const McuMultiWgpSamplingArgs* mw,
    const sampling::InWgpSamplingState* s,
    uint32_t row,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    sampling::InWgpSamplingStepResult* out_res) noexcept {
    __shared__ float s_wval[9];
    __shared__ int32_t s_wid[9];
    __shared__ uint32_t s_wflg[8];
    __shared__ uint32_t s_wcnt[9];
    __shared__ double s_wacc[9];
    __shared__ float s_topk_val[kMcuMultiWgpTopKCap];
    __shared__ int32_t s_topk_id[kMcuMultiWgpTopKCap];
    __shared__ uint32_t s_take[kMcuMultiWgpTopKCap];
    __shared__ uint32_t s_head_idx[kMcuMultiWgpTopKParts];
    __shared__ uint32_t s_head_cnt[kMcuMultiWgpTopKParts];
    __shared__ int32_t s_chosen;

    if (mw == nullptr || mw->enabled == 0u || mw->scratch == nullptr || s == nullptr ||
        row >= kMcuMultiWgpMaxRows || row >= s->max_rows || s->cand_logits == nullptr) {
        return false;
    }
    const McuMultiWgpSamplingScratch* sc = mw->scratch;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t parts = mw->parts;
    const uint32_t vocab_size = s->vocab_size;

    auto block_argmax = [&](float& bv, int32_t& bi) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            const bool ov_ok = (oi != INT32_MAX) && sampling::in_wgp_is_finite_f32(ov);
            const bool bv_ok = (bi != INT32_MAX) && sampling::in_wgp_is_finite_f32(bv);
            if (ov_ok && (!bv_ok || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[wave] = bv;
            s_wid[wave] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float fv = -INFINITY;
            int32_t fi = INT32_MAX;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float wv = s_wval[w];
                const int32_t wi = s_wid[w];
                if (wi == INT32_MAX || !sampling::in_wgp_is_finite_f32(wv)) continue;
                if (fi == INT32_MAX || wv > fv || (wv == fv && wi < fi)) {
                    fv = wv;
                    fi = wi;
                }
            }
            s_wval[8] = fv;
            s_wid[8] = fi;
        }
        __syncthreads();
        bv = s_wval[8];
        bi = s_wid[8];
    };

    auto block_sum_u32 = [&](uint32_t v) -> uint32_t {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0u) s_wcnt[wave] = v;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
            s_wcnt[8] = tot;
        }
        __syncthreads();
        return s_wcnt[8];
    };

    auto block_sum_f64 = [&](double v) -> double {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
            const uint32_t lo = __shfl_xor(static_cast<uint32_t>(bits & 0xFFFFFFFFull), o, 32);
            const uint32_t hi = __shfl_xor(static_cast<uint32_t>(bits >> 32u), o, 32);
            const uint64_t obits = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
            v += __longlong_as_double(static_cast<long long>(obits));
        }
        if (lane == 0u) s_wacc[wave] = v;
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_wacc[w];
            s_wacc[8] = tot;
        }
        __syncthreads();
        return s_wacc[8];
    };

    auto write_chosen = [&](int32_t chosen, bool budget_exhausted) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = sampling::InWgpSamplingStepResult{};
            out_res->next_dfa_state = s->dfa_current_state;
            if (chosen < 0 || static_cast<uint32_t>(chosen) >= vocab_size) {
                out_res->fallback_to_host = 1u;
                out_res->fallback_reason = static_cast<uint32_t>(
                    budget_exhausted ? sampling::InWgpSamplingFallbackReason::SamplingBudgetExceeded
                                     : sampling::InWgpSamplingFallbackReason::NoFiniteCandidate);
            } else {
                const uint32_t base_row = s->trace_rows != 0u ? s->steps_executed : 0u;
                const float* row_base = s->cand_logits + static_cast<size_t>(base_row + row) * vocab_size;
                float val = row_base[static_cast<uint32_t>(chosen)];
                uint32_t pres_hit = 0u;
                const bool has_presence =
                    s->presence.presence_penalty != 0.0f ||
                    s->presence.frequency_penalty != 0.0f ||
                    s->presence.repetition_penalty != 1.0f;
                if (has_presence) {
                    bool present = false;
                    uint32_t count = 0u;
                    sampling::lookup_token_history_stats(
                        chosen, s->history_ring, s->history_ring_len, s->history_total_steps,
                        s->presence_bitset, s->presence_bitset_words,
                        spec_tokens, spec_count, s->presence.penalty_last_n,
                        false, present, count);
                    if (present) {
                        pres_hit = 1u;
                        val = sampling::apply_presence_freq_rep_penalties(val, s->presence, true, count);
                    }
                }
                out_res->token_id = chosen;
                out_res->best_logit = val;
                out_res->fallback_to_host = 0u;
                out_res->fallback_reason = 0u;
                out_res->presence_applied = pres_hit;
                out_res->dry_applied = 0u;
            }
        }
        __syncthreads();
    };

    if (mw->mode == 0u) {
        float bv = (tid < parts) ? sc->part_lmax[row][tid] : -INFINITY;
        int32_t bi = (tid < parts) ? sc->part_lmax_id[row][tid] : INT32_MAX;
        uint32_t bf = (tid < parts) ? sc->part_lmax_flags[row][tid] : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            const uint32_t of = __shfl_xor(bf, o, 32);
            const bool ov_ok = (oi != INT32_MAX) && sampling::in_wgp_is_finite_f32(ov);
            const bool bv_ok = (bi != INT32_MAX) && sampling::in_wgp_is_finite_f32(bv);
            if (ov_ok && (!bv_ok || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
                bf = of;
            }
        }
        if (lane == 0u) {
            s_wval[wave] = bv;
            s_wid[wave] = bi;
            s_wflg[wave] = bf;
        }
        __syncthreads();
        if (tid == 0u && out_res != nullptr) {
            float fv = -INFINITY;
            int32_t fi = INT32_MAX;
            uint32_t ff = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float wv = s_wval[w];
                const int32_t wi = s_wid[w];
                if (wi == INT32_MAX || !sampling::in_wgp_is_finite_f32(wv)) continue;
                if (fi == INT32_MAX || wv > fv || (wv == fv && wi < fi)) {
                    fv = wv;
                    fi = wi;
                    ff = s_wflg[w];
                }
            }
            *out_res = sampling::InWgpSamplingStepResult{};
            out_res->next_dfa_state = s->dfa_current_state;
            if (fi == INT32_MAX) {
                out_res->fallback_to_host = 1u;
                out_res->fallback_reason =
                    static_cast<uint32_t>(sampling::InWgpSamplingFallbackReason::NoFiniteCandidate);
            } else {
                out_res->token_id = fi;
                out_res->best_logit = fv;
                out_res->presence_applied = (ff & 1u) != 0u ? 1u : 0u;
            }
        }
        __syncthreads();
        return true;
    }

    if (mw->mode == 1u) {
        const uint32_t ov_local = (tid < parts) ? sc->part_topk_overflow[row][tid] : 0u;
        const uint32_t any_ov = block_sum_u32(ov_local);
        if (any_ov != 0u) return false;

        const uint32_t fin_local = (tid < parts) ? sc->part_finite[row][tid] : 0u;
        const uint32_t total_finite = block_sum_u32(fin_local);
        if (total_finite == 0u) {
            write_chosen(-1, false);
            return true;
        }
        const uint32_t top_k = s->stochastic.top_k;
        const uint32_t eff_k = top_k < total_finite ? top_k : total_finite;
        if (eff_k == 0u || eff_k > kMcuMultiWgpTopKCap) return false;

        if (tid < parts) {
            s_head_idx[tid] = 0u;
            s_head_cnt[tid] = sc->part_topk_cnt[row][tid];
        }
        __syncthreads();

        if (wave == 0u) {
            uint32_t idx = (lane < parts) ? s_head_idx[lane] : 0u;
            const uint32_t cnt = (lane < parts) ? s_head_cnt[lane] : 0u;
            float cv = (lane < parts && idx < cnt) ? sc->part_topk_val[row][lane][idx] : -INFINITY;
            int32_t ci = (lane < parts && idx < cnt) ? sc->part_topk_id[row][lane][idx] : INT32_MAX;
            for (uint32_t it = 0u; it < eff_k; ++it) {
                float bv = cv;
                int32_t bi = ci;
                uint32_t bp = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(bv, o, 32);
                    const int32_t oi = __shfl_xor(bi, o, 32);
                    const uint32_t op = __shfl_xor(bp, o, 32);
                    const bool ov_ok = (oi != INT32_MAX) && sampling::in_wgp_is_finite_f32(ov);
                    const bool bv_ok = (bi != INT32_MAX) && sampling::in_wgp_is_finite_f32(bv);
                    if (ov_ok && (!bv_ok || ov > bv || (ov == bv && oi < bi))) {
                        bv = ov;
                        bi = oi;
                        bp = op;
                    }
                }
                if (lane == 0u) {
                    s_topk_val[it] = bv;
                    s_topk_id[it] = bi;
                }
                if (lane == bp && lane < parts && idx < cnt) {
                    ++idx;
                    cv = (idx < cnt) ? sc->part_topk_val[row][lane][idx] : -INFINITY;
                    ci = (idx < cnt) ? sc->part_topk_id[row][lane][idx] : INT32_MAX;
                }
            }
        }
        __syncthreads();

        const float temp = s->stochastic.temperature;
        const float top_p = s->stochastic.top_p;
        const float min_p = s->stochastic.min_p;
        const float lmax = s_topk_val[0];
        bool usable = sampling::in_wgp_is_finite_f32(lmax);
        double z = 0.0;
        if (usable && top_p < 1.0f) {
            const double term = tid < eff_k
                ? static_cast<double>(::expf((s_topk_val[tid] - lmax) / temp))
                : 0.0;
            z = block_sum_f64(term);
            usable = (isfinite(z) != 0) && z > 0.0;
        }
        if (tid == 0u) s_chosen = -1;
        __syncthreads();
        if (usable) {
            if (tid == 0u) {
                const bool top_p_active = top_p < 1.0f;
                const bool min_p_active = min_p > 0.0f;
                const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
                double prefix = 0.0;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    const float weight = ::expf((s_topk_val[i] - lmax) / temp);
                    const bool take =
                        (!top_p_active || prefix < top_p_mass) &&
                        (!min_p_active || weight >= min_p);
                    s_take[i] = take ? 1u : 0u;
                    prefix += static_cast<double>(weight);
                }
            }
            __syncthreads();

            const uint64_t row_sidx = s->stochastic.sample_index +
                static_cast<uint64_t>(mw->tree_m13_mode != 0u
                    ? (row == 0u ? 0u : (row <= 3u ? 1u : 2u))
                    : row);
            const uint64_t att_base = sampling::in_wgp_rng_attempt_base(s->stochastic.seed, row_sidx, 0u);
            float g_best = -INFINITY;
            int32_t g_tok = INT32_MAX;
            if (tid < eff_k && s_take[tid] != 0u) {
                const int32_t tok = s_topk_id[tid];
                const float u = sampling::in_wgp_uniform_from_base(att_base, static_cast<uint64_t>(tok));
                const float g = (s_topk_val[tid] - lmax) / temp + sampling::in_wgp_gumbel(u);
                if (sampling::in_wgp_is_finite_f32(g)) {
                    g_best = g;
                    g_tok = tok;
                }
            }
            block_argmax(g_best, g_tok);
            if (tid == 0u && g_tok != INT32_MAX) s_chosen = g_tok;
            __syncthreads();
        }
        write_chosen(s_chosen, false);
        return true;
    }

    if (mw->mode == 2u) {
        const uint32_t top_k = s->stochastic.top_k;
        const float top_p = s->stochastic.top_p;
        const float min_p = s->stochastic.min_p;
        const float temp = s->stochastic.temperature;
        if (top_k > 0u && top_p < 1.0f) return false;

        float lmax = (tid < parts) ? sc->part_lmax[row][tid] : -INFINITY;
        int32_t lmax_id = (tid < parts) ? sc->part_lmax_id[row][tid] : INT32_MAX;
        const uint32_t fin_in = (tid < parts) ? sc->part_finite[row][tid] : 0u;
        block_argmax(lmax, lmax_id);
        const uint32_t total_finite = block_sum_u32(fin_in);
        if (total_finite == 0u || lmax_id == INT32_MAX || !sampling::in_wgp_is_finite_f32(lmax)) {
            write_chosen(-1, false);
            return true;
        }
        double z = 0.0;
        if (top_p < 1.0f) {
            const double zp = (tid < parts) ? sc->part_z[row][tid] : 0.0;
            z = block_sum_f64(zp);
            if (isfinite(z) == 0 || !(z > 0.0)) {
                write_chosen(-1, false);
                return true;
            }
        }
        const double top_p_mass = static_cast<double>(top_p) * z;
        if (tid == 0u) s_chosen = -1;
        __syncthreads();

        for (uint32_t att = 0u; att < kMcuMultiWgpGumbelAttempts; ++att) {
            const int32_t cand = sc->row_cand_id[row][att];
            const float cand_logit = sc->row_cand_logit[row][att];
            if (cand == INT32_MAX || !sampling::in_wgp_is_finite_f32(cand_logit)) continue;
            if (top_k == 0u && top_p >= 1.0f && min_p <= 0.0f) {
                if (tid == 0u) s_chosen = cand;
                __syncthreads();
                break;
            }
            const float cand_w = ::expf((cand_logit - lmax) / temp);
            if (min_p > 0.0f && cand_w < min_p) continue;
            if (top_k > 0u || top_p < 1.0f) {
                const uint32_t bcp = (tid < parts) ? sc->part_bc[row][att][tid] : 0u;
                const double bmp = (tid < parts) ? sc->part_bm[row][att][tid] : 0.0;
                const uint32_t better_count = block_sum_u32(bcp);
                const double better_mass = block_sum_f64(bmp);
                const bool top_k_ok = (top_k == 0u) || (better_count < top_k);
                const bool top_p_ok = (top_p >= 1.0f) || (better_mass < top_p_mass);
                if (!top_k_ok || !top_p_ok) continue;
            }
            if (tid == 0u) s_chosen = cand;
            __syncthreads();
            break;
        }
        if (s_chosen < 0) return false;
        write_chosen(s_chosen, false);
        return true;
    }

    return false;
}

__device__ __noinline__ void mcu_in_wgp_mtp_accept_tree_m13_set_rb(
    const McuMtpAcceptArgs* a,
    uint32_t p0,
    uint32_t p1,
    uint32_t p2,
    uint32_t committed,
    uint32_t last_tree_node) {
    McuMtpRollbackArgs* rb = a->rollback_args;
    if (rb == nullptr) return;
    rb->tree_commit_mode = 1u;
    rb->tree_commit_count = committed;
    rb->tree_commit_base_pos = a->cur_target_pos;
    rb->tree_commit_nodes[0] = p0;
    rb->tree_commit_nodes[1] = committed >= 2u ? p1 : 0u;
    rb->tree_commit_nodes[2] = committed >= 3u ? p2 : 0u;
    rb->gdn_conv_row = last_tree_node;
    rb->qsa_row = last_tree_node;
    uint32_t kvc = 0u;
    if (committed >= 2u && p1 != 1u) {
        rb->kv_copy_src_pos = a->cur_target_pos + p1;
        rb->kv_copy_dst_pos = a->cur_target_pos + 1u;
        kvc = 1u;
    }
    if (committed >= 3u && p2 != 2u) {
        if (kvc == 0u) {
            rb->kv_copy_src_pos = a->cur_target_pos + p2;
            rb->kv_copy_dst_pos = a->cur_target_pos + 2u;
            kvc = 1u;
        } else {
            rb->kv_copy_src_pos2 = a->cur_target_pos + p2;
            rb->kv_copy_dst_pos2 = a->cur_target_pos + 2u;
            kvc = 2u;
        }
    }
    rb->kv_copy_count = kvc;
    rb->kv_copy_pending = (kvc > 0u) ? 1u : 0u;
}

__device__ __noinline__ void mcu_in_wgp_mtp_accept_tree_m13_next_round(
    const McuMtpAcceptArgs* a,
    McuWgpMailbox* mb,
    uint32_t next_pos,
    uint32_t rem_after) {
    McuTreeM13State* t13 = a->tree_m13;
    if (t13 == nullptr || t13->enabled == 0u) return;
    const bool next_m13 =
        t13->kv_copy_eligible != 0u &&
        next_pos + 13u <= a->max_target_pos &&
        next_pos + 12u <= a->max_draft_pos &&
        next_pos >= t13->sink_tokens &&
        rem_after >= 3u;
    t13->active = next_m13 ? 1u : 0u;
    if (a->multi_wgp_sampling != nullptr) {
        a->multi_wgp_sampling->tree_m13_mode = next_m13 ? 1u : 0u;
    }
    if (next_m13) {
        if (t13->draft0_hs_full_logits_ptr != nullptr) {
            *t13->draft0_hs_full_logits_ptr = t13->draft_cand_logits;
        }
        if (t13->draft0_hs_full_screen_ptr != nullptr) {
            *t13->draft0_hs_full_screen_ptr = 1u;
        }
        if (t13->draft1_hs_full_logits_ptr != nullptr) {
            *t13->draft1_hs_full_logits_ptr = t13->draft_cand_logits;
        }
        if (t13->draft1_hs_full_screen_ptr != nullptr) {
            *t13->draft1_hs_full_screen_ptr = 1u;
        }
        if (t13->draft1_hs_rows_ptr != nullptr) {
            *t13->draft1_hs_rows_ptr = 3u;
        }
        if (t13->draft1_hs_max_unique_ptr != nullptr) {
            *t13->draft1_hs_max_unique_ptr = t13->draft1_hs_max_unique;
        }
        return;
    }
    const bool def_gc = t13->default_draft_gumbel_coupling != 0u;
    if (t13->draft0_hs_full_logits_ptr != nullptr) {
        *t13->draft0_hs_full_logits_ptr = def_gc ? t13->draft_cand_logits : nullptr;
    }
    if (t13->draft0_hs_full_screen_ptr != nullptr) {
        *t13->draft0_hs_full_screen_ptr = def_gc ? 1u : 0u;
    }
    if (t13->draft1_hs_full_logits_ptr != nullptr) {
        *t13->draft1_hs_full_logits_ptr = def_gc ? t13->draft_cand_logits : nullptr;
    }
    if (t13->draft1_hs_full_screen_ptr != nullptr) {
        *t13->draft1_hs_full_screen_ptr = def_gc ? 1u : 0u;
    }
    if (t13->draft1_hs_rows_ptr != nullptr) {
        *t13->draft1_hs_rows_ptr = 1u;
    }
    if (t13->draft1_hs_max_unique_ptr != nullptr) {
        *t13->draft1_hs_max_unique_ptr = t13->draft1_hs_hot;
    }
    if (mb->runtime_bindings != nullptr) {
        if (t13->draft1_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_pc].variant_id =
                static_cast<uint16_t>(t13->draft_var_single);
        }
        if (t13->draft1_hs_rot_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_hs_rot_pc].enabled =
                t13->draft_fuse_rot != 0u ? 0u : 1u;
            mb->runtime_bindings[t13->draft1_hs_rot_pc].workgroup_count_x = 1u;
        }
        if (t13->draft1_hs_fwd_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_hs_fwd_pc].variant_id =
                static_cast<uint16_t>(t13->draft1_hs_fwd_var_r1);
        }
        if (t13->draft1_hs_pick_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_hs_pick_pc].workgroup_count_x = 1u;
        }
        if (t13->draft1_hs_dedup_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_hs_dedup_pc].enabled = 0u;
        }
        if (t13->draft1_hs_refine_pc < mb->runtime_binding_count) {
            mb->runtime_bindings[t13->draft1_hs_refine_pc].workgroup_count_x =
                t13->draft1_hs_hot;
        }
    }
}

__device__ __forceinline__ void mcu_in_wgp_mtp_accept(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMtpAcceptArgs* a = mb->mtp_accept_args;
    if (a == nullptr || a->output == nullptr || a->verify_tokens == nullptr ||
        a->refine_max_val == nullptr || a->refine_max_id == nullptr) {
        return;
    }
    const uint32_t drafts = a->drafts;
    const uint32_t rows = drafts + 1u;
    const uint32_t ucnt =
        a->unique_count != nullptr ? (*a->unique_count) : a->max_unique;
    const uint32_t n = ucnt < a->max_unique ? ucnt : a->max_unique;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ int32_t s_sampled[16];
    __shared__ int32_t s_tmp_hist[24];
    __shared__ alignas(16) unsigned char s_step_res_bytes[sizeof(sampling::InWgpSamplingStepResult)];
    __shared__ uint32_t s_dfa_states[16];
    __shared__ uint32_t s_row_fallback;
    __shared__ uint32_t s_row_fallback_reason;
    __shared__ uint32_t s_eval_rows;
    __shared__ uint32_t s_pres_hits;
    __shared__ uint32_t s_dry_hits;
    __shared__ uint32_t s_path_nodes[3];
    __shared__ uint32_t s_is_tree_m13;
    __shared__ uint32_t s_tree_m13_meta[6];
    auto* s_step_res = reinterpret_cast<sampling::InWgpSamplingStepResult*>(s_step_res_bytes);

    if (tid == 0u) {
        s_is_tree_m13 = (a->tree_m13 != nullptr && a->tree_m13->active != 0u && rows == 13u) ? 1u : 0u;
    }
    __syncthreads();
    sampling::InWgpSamplingState* samp = a->sampling_state;
    if (samp == nullptr) {
        for (uint32_t row = wave; row < rows && row < 16u; row += 8u) {
            const float* vr = a->refine_max_val + static_cast<size_t>(row) * a->max_unique;
            const int32_t* ir = a->refine_max_id + static_cast<size_t>(row) * a->max_unique;
            float bv = -INFINITY;
            int32_t bi = INT32_MAX;
            for (uint32_t i = lane; i < n; i += 32u) {
                const float v = vr[i];
                const int32_t id = ir[i];
                if (v > bv || (v == bv && id < bi)) {
                    bv = v;
                    bi = id;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int32_t oi = __shfl_xor(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                s_sampled[row] = (bi == INT32_MAX) ? 0 : bi;
            }
        }
        if (tid == 0u) {
            s_row_fallback = 0u;
            s_row_fallback_reason = 0u;
            s_eval_rows = rows < 16u ? rows : 16u;
            s_pres_hits = 0u;
            s_dry_hits = 0u;
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            s_row_fallback = 0u;
            s_row_fallback_reason = 0u;
            s_eval_rows = 0u;
            s_pres_hits = 0u;
            s_dry_hits = 0u;
            s_path_nodes[0] = 0u;
            s_path_nodes[1] = 0u;
            s_path_nodes[2] = 0u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                s_sampled[i] = -1;
                s_dfa_states[i] = samp->dfa_current_state;
            }
        }
        __syncthreads();

        __shared__ uint32_t s_step_cont;
        for (uint32_t step = 0u; step < (s_is_tree_m13 != 0u ? 3u : (rows < 16u ? rows : 16u)); ++step) {
            if (tid == 0u) {
                const uint32_t r0 = s_is_tree_m13 != 0u ? s_path_nodes[step] : step;
                s_tree_m13_meta[5] = r0;
                if (s_is_tree_m13 != 0u) {
                    if (step == 1u) {
                        a->tree_m13->tree_spec_scratch[0] = a->verify_tokens[r0];
                    } else if (step == 2u) {
                        a->tree_m13->tree_spec_scratch[0] = a->verify_tokens[s_path_nodes[1]];
                        a->tree_m13->tree_spec_scratch[1] = a->verify_tokens[r0];
                    }
                }
            }
            __syncthreads();
            const bool fast_done =
                (a->multi_wgp_sampling != nullptr && a->multi_wgp_sampling->enabled != 0u &&
                 samp->dfa.enabled == 0u && samp->dry.enabled == 0u &&
                 mcu_in_wgp_sample_from_multi_wgp(
                     a->multi_wgp_sampling, samp, s_tree_m13_meta[5],
                     s_is_tree_m13 != 0u ? a->tree_m13->tree_spec_scratch : (a->verify_tokens + 1u),
                     step, s_step_res));
            if (!fast_done) {
                sampling::in_wgp_sample_block_candidates_wgp(
                    samp, s_tree_m13_meta[5],
                    (step == 0u) ? samp->dfa_current_state : s_dfa_states[step - 1u],
                    s_is_tree_m13 != 0u ? a->tree_m13->tree_spec_scratch : (a->verify_tokens + 1u),
                    step, samp->max_unique, s_step_res, step);
            }
            if (tid == 0u) {
                const uint32_t r = s_tree_m13_meta[5];
                s_step_cont = 0u;
                if (s_step_res->fallback_to_host != 0u) {
                    s_row_fallback = 1u;
                    s_row_fallback_reason = s_step_res->fallback_reason;
                    s_sampled[r] = -1;
                } else {
                    const int32_t tok = s_step_res->token_id;
                    s_sampled[r] = tok;
                    s_dfa_states[step] = s_step_res->next_dfa_state;
                    s_eval_rows = step + 1u;
                    s_pres_hits += s_step_res->presence_applied;
                    s_dry_hits += s_step_res->dry_applied;
                    if (s_is_tree_m13 != 0u) {
                        if (step == 0u && 1u < a->remaining_tokens) {
                            for (uint32_t c = 1u; c <= 3u; ++c) {
                                if (tok == a->verify_tokens[c]) {
                                    s_path_nodes[1] = c;
                                    s_step_cont = 1u;
                                    break;
                                }
                            }
                        } else if (step == 1u && 2u < a->remaining_tokens) {
                            const uint32_t base_c = 4u + (r - 1u) * 3u;
                            for (uint32_t c = 0u; c < 3u; ++c) {
                                if (tok == a->verify_tokens[base_c + c]) {
                                    s_path_nodes[2] = base_c + c;
                                    s_step_cont = 1u;
                                    break;
                                }
                            }
                        }
                    } else if (step + 1u < a->remaining_tokens && step < drafts &&
                               tok == a->verify_tokens[step + 1u]) {
                        s_step_cont = 1u;
                    }
                }
            }
            __syncthreads();
            if (s_row_fallback != 0u || s_step_cont == 0u) break;
        }
    }

    __shared__ uint32_t s_top2_picked;
    __shared__ uint32_t s_top2_b;
    __shared__ uint32_t s_top2_exit;
    __shared__ uint32_t s_top2_bank;
    __shared__ uint32_t s_do_copy_hidden;
    __shared__ int32_t s_emit_toks[16];
    if (tid == 0u) {
        s_top2_picked = 0u;
        s_top2_b = 0u;
        s_top2_exit = 0u;
        s_top2_bank = 0u;
        s_do_copy_hidden = 0u;
        s_tree_m13_meta[0] = 0u;
        s_tree_m13_meta[1] = 0u;
        s_tree_m13_meta[2] = 0u;
        s_tree_m13_meta[3] = 0u;
        s_tree_m13_meta[4] = 0u;
        McuMtpAcceptOutput* out = a->output;
        if (samp != nullptr && s_row_fallback != 0u && s_eval_rows == 0u) {
            samp->fallback_to_host = 1u;
            samp->fallback_reason = s_row_fallback_reason;
            samp->fallback_row = 0u;
            out->accepted_drafts = 0u;
            out->committed = 0u;
            out->emitted_count = 0u;
            out->finished = 0u;
            out->pending_token = -1;
            out->fallback_to_host = 1u;
            out->fallback_reason = s_row_fallback_reason;
            out->dfa_final_state = samp->dfa_current_state;
            out->sampling_steps = samp->steps_executed;
            if (a->commit_args != nullptr) {
                a->commit_args->compact_rows = 0u;
                a->commit_args->actual_rows = 0u;
            }
            if (a->copy_hidden_args != nullptr) {
                a->copy_hidden_args->rows = 0u;
            }
            if (mb->runtime_bindings != nullptr) {
                if (a->rollback_node_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[a->rollback_node_pc].enabled = 0u;
                }
                if (a->exit_rollback_node_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[a->exit_rollback_node_pc].enabled = 0u;
                }
            }
            if (a->loop_continue_flag != nullptr) {
                __scoped_atomic_store_n(a->loop_continue_flag, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        } else {
            auto is_stop = [&](int32_t tok) -> bool {
                for (uint32_t k = 0u; k < a->stop_token_count && k < 8u; ++k) {
                    if (a->stop_tokens[k] == tok) return true;
                }
                return false;
            };
            const bool is_tree_m13 = (s_is_tree_m13 != 0u);
            const bool is_tree =
                (!is_tree_m13 && samp == nullptr && a->top2_tree != nullptr &&
                 a->top2_tree->tree_active != 0u && rows >= 3u);
            const uint32_t max_accept_from_eval =
                (s_eval_rows > 0u) ? (s_eval_rows - 1u) : 0u;
            const uint32_t accept_limit =
                drafts < max_accept_from_eval ? drafts : max_accept_from_eval;
            uint32_t accepted = 0u;
            bool top2_picked = false;
            uint32_t branch_b = 0u;
            if (is_tree_m13) {
                if (samp == nullptr) {
                    s_path_nodes[0] = 0u;
                    s_path_nodes[1] = 0u;
                    s_path_nodes[2] = 0u;
                    s_emit_toks[0] = s_sampled[0];
                    uint32_t r1 = 0u;
                    for (uint32_t c = 1u; c <= 3u; ++c) {
                        if (s_sampled[0] == a->verify_tokens[c]) {
                            r1 = c;
                            break;
                        }
                    }
                    if (r1 != 0u) {
                        accepted = 1u;
                        s_path_nodes[1] = r1;
                        s_emit_toks[1] = s_sampled[r1];
                        const uint32_t base_c = 4u + (r1 - 1u) * 3u;
                        uint32_t r2 = 0u;
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            if (s_sampled[r1] == a->verify_tokens[base_c + c]) {
                                r2 = base_c + c;
                                break;
                            }
                        }
                        if (r2 != 0u) {
                            accepted = 2u;
                            s_path_nodes[2] = r2;
                            s_emit_toks[2] = s_sampled[r2];
                        }
                    }
                } else {
                    accepted = (s_eval_rows > 0u) ? (s_eval_rows - 1u) : 0u;
                    if (accepted > 2u) accepted = 2u;
                    for (uint32_t i = 0u; i <= accepted; ++i) {
                        s_emit_toks[i] = s_sampled[s_path_nodes[i]];
                    }
                }
            } else if (is_tree) {
                branch_b = rows - 2u;
                while (accepted + 1u < branch_b &&
                       s_sampled[accepted] == a->verify_tokens[accepted + 1u]) {
                    ++accepted;
                }
                if (accepted + 1u == branch_b) {
                    const int32_t btok = s_sampled[branch_b - 1u];
                    if (btok == a->verify_tokens[branch_b]) {
                        accepted = branch_b;
                    } else if (btok == a->verify_tokens[branch_b + 1u]) {
                        accepted = branch_b;
                        top2_picked = true;
                    }
                }
                for (uint32_t i = 0u; i < accepted && i < 16u; ++i) {
                    s_emit_toks[i] = s_sampled[i];
                }
                s_emit_toks[accepted] = top2_picked ? s_sampled[branch_b + 1u] : s_sampled[accepted];
            } else {
                while (accepted < accept_limit &&
                       s_sampled[accepted] == a->verify_tokens[accepted + 1u]) {
                    ++accepted;
                }
                for (uint32_t i = 0u; i <= accepted && i < 16u; ++i) {
                    s_emit_toks[i] = s_sampled[i];
                }
            }
            if (a->stop_after_token >= 0) {
                for (uint32_t i = 0u; i <= accepted; ++i) {
                    if (s_emit_toks[i] == a->stop_after_token) {
                        accepted = i;
                        break;
                    }
                }
            }
            uint32_t emitted_count = accepted + 1u;
            bool stopped = false;
            if (a->remaining_tokens < emitted_count) {
                emitted_count = a->remaining_tokens;
                stopped = true;
            }
            for (uint32_t i = 0u; i < emitted_count; ++i) {
                if (is_stop(s_emit_toks[i])) {
                    emitted_count = i + 1u;
                    stopped = true;
                    break;
                }
            }
            if (emitted_count == 0u) {
                accepted = 0u;
                stopped = true;
            } else {
                accepted = emitted_count - 1u;
            }
            if (top2_picked && accepted < branch_b) {
                top2_picked = false;
            }
            if (is_tree && top2_picked && a->top2_tree != nullptr) {
                if (branch_b == 1u) a->top2_tree->tree_d0_rescues += 1u;
                else a->top2_tree->tree_d1_rescues += 1u;
            }
            const uint32_t committed = accepted + 1u;
            const int32_t pending = s_emit_toks[accepted];
            if (is_stop(pending)) stopped = true;
            const uint32_t last_tree_node = is_tree_m13 ? s_path_nodes[committed - 1u] : accepted;
            const bool need_rollback = is_tree_m13 ? true : (!top2_picked && (accepted < drafts));
            uint32_t gdn_row_mask = 1u;
            if (is_tree_m13) {
                gdn_row_mask = 1u;
                if (committed >= 2u) gdn_row_mask |= (1u << s_path_nodes[1]);
                if (committed >= 3u) gdn_row_mask |= (1u << s_path_nodes[2]);
                McuTreeM13State* t13 = a->tree_m13;
                t13->rounds += 1u;
                if (accepted >= 1u) {
                    t13->d1_hits += 1u;
                    if (s_path_nodes[1] > 1u) t13->d1_non_top1_rescues += 1u;
                }
                if (accepted >= 2u) {
                    t13->d2_hits += 1u;
                    if (((s_path_nodes[2] - 4u) % 3u) > 0u) t13->d2_non_top1_rescues += 1u;
                }
            } else if (top2_picked) {
                gdn_row_mask = ((1u << branch_b) - 1u) | (1u << (branch_b + 1u));
            } else {
                gdn_row_mask = (1u << committed) - 1u;
            }
            const uint32_t trace_base_before = samp != nullptr ? samp->steps_executed : 0u;

            bool force_fallback = false;
            uint32_t force_reason = 0u;
            if (samp != nullptr) {
                for (uint32_t i = 0u; i < emitted_count; ++i) {
                    sampling::in_wgp_history_ring_push(
                        samp->history_ring, samp->history_ring_len,
                        samp->history_total_steps, s_emit_toks[i]);
                    sampling::presence_bitset_set(
                        samp->presence_bitset, samp->presence_bitset_words,
                        samp->vocab_size, s_emit_toks[i]);
                }
                if (samp->dfa.enabled != 0u && emitted_count > 0u) {
                    samp->dfa_current_state = s_dfa_states[emitted_count - 1u];
                    samp->dfa_transitions_taken += emitted_count;
                }
                samp->steps_executed += emitted_count;
                if (samp->stochastic.temperature > 0.0f) {
                    samp->stochastic.sample_index += static_cast<uint64_t>(rows);
                }
                samp->presence_penalties_applied += s_pres_hits;
                samp->dry_penalties_applied += s_dry_hits;

                if (s_row_fallback != 0u) {
                    force_fallback = true;
                    force_reason = s_row_fallback_reason;
                } else if (samp->dfa.enabled != 0u && !stopped &&
                           !sampling::dfa_state_has_outgoing(samp->dfa, samp->dfa_current_state)) {
                    force_fallback = true;
                    force_reason =
                        static_cast<uint32_t>(sampling::InWgpSamplingFallbackReason::DfaDeadEnd);
                }
                if (force_fallback) {
                    samp->fallback_to_host = 1u;
                    samp->fallback_reason = force_reason;
                    samp->fallback_row = emitted_count;
                }
                out->fallback_to_host = force_fallback ? 1u : 0u;
                out->fallback_reason = force_reason;
                out->dfa_final_state = samp->dfa_current_state;
                out->sampling_steps = samp->steps_executed;
            }

            out->accepted_drafts = accepted;
            out->committed = committed;
            out->emitted_count = emitted_count;
            out->finished = stopped ? 1u : 0u;
            out->pending_token = pending;
            for (uint32_t i = 0u; i < emitted_count && i < 16u; ++i) {
                out->emitted[i] = s_emit_toks[i];
            }
            for (uint32_t i = 0u; i < rows && i < 16u; ++i) {
                out->sampled[i] = s_sampled[i];
            }

            if (a->rollback_args != nullptr) {
                if (is_tree_m13) {
                    mcu_in_wgp_mtp_accept_tree_m13_set_rb(
                        a, s_path_nodes[0], s_path_nodes[1], s_path_nodes[2],
                        committed, last_tree_node);
                } else {
                    a->rollback_args->tree_commit_mode = 0u;
                    a->rollback_args->gdn_conv_row = accepted;
                    a->rollback_args->qsa_row = accepted + 1u;
                    a->rollback_args->kv_copy_pending = 0u;
                    a->rollback_args->kv_copy_count = 0u;
                }
            }
            if (a->commit_args != nullptr) {
                a->commit_args->compact_rows = committed;
                a->commit_args->actual_rows = committed;
            }
            if (a->copy_hidden_args != nullptr) {
                a->copy_hidden_args->rows = committed;
            }
            if (mb->runtime_bindings != nullptr &&
                a->rollback_node_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->rollback_node_pc].enabled =
                    need_rollback ? 1u : 0u;
            }

            if (a->loop_mode != 0u) {
                if (a->top2_tree != nullptr && a->top2_tree->enabled != 0u) {
                    McuTop2TreeState* t2 = a->top2_tree;
                    if (t2->d0_top2_tok >= 0 && drafts >= 1u) {
                        t2->probe_d0_total += 1u;
                        const bool h1 = (s_sampled[0] == a->verify_tokens[1]);
                        const bool h2 = (!h1 && s_sampled[0] == t2->d0_top2_tok);
                        if (h1) t2->probe_d0_top1 += 1u;
                        if (h2) t2->probe_d0_top2 += 1u;
                        if (t2->d0_margin < t2->margin_thresh) {
                            t2->probe_d0_low_total += 1u;
                            if (h1) t2->probe_d0_low_top1 += 1u;
                            if (h2) t2->probe_d0_low_top2 += 1u;
                        }
                        if (h1 && t2->d1_top2_tok >= 0 && drafts >= 2u && !(is_tree && branch_b == 1u)) {
                            t2->probe_d1_total += 1u;
                            const bool d1_h1 = (s_sampled[1] == a->verify_tokens[2]);
                            const bool d1_h2 = (!d1_h1 && s_sampled[1] == t2->d1_top2_tok);
                            if (d1_h1) t2->probe_d1_top1 += 1u;
                            if (d1_h2) t2->probe_d1_top2 += 1u;
                            if (t2->d1_margin < t2->margin_thresh_d1) {
                                t2->probe_d1_low_total += 1u;
                                if (d1_h1) t2->probe_d1_low_top1 += 1u;
                                if (d1_h2) t2->probe_d1_low_top2 += 1u;
                            }
                        }
                    }
                    t2->d0_top2_tok = -1;
                    t2->d1_top2_tok = -1;
                    t2->tree_active = 0u;
                }
                if (is_tree_m13) {
                    if (committed >= 2u) a->verify_tokens[1] = a->verify_tokens[s_path_nodes[1]];
                    if (committed >= 3u) a->verify_tokens[2] = a->verify_tokens[s_path_nodes[2]];
                    if (committed >= 2u &&
                        (s_path_nodes[1] != 1u || (committed >= 3u && s_path_nodes[2] != 2u))) {
                        s_tree_m13_meta[0] = 1u;
                        s_tree_m13_meta[1] = committed;
                        s_tree_m13_meta[3] = a->gdn_pp_bank;
                        s_tree_m13_meta[4] = trace_base_before;
                    }
                } else if (top2_picked) {
                    a->verify_tokens[branch_b] = a->verify_tokens[branch_b + 1u];
                    s_top2_picked = 1u;
                    s_top2_b = branch_b;
                    s_top2_bank = a->gdn_pp_bank;
                }
                out->loop_rounds += 1u;
                out->loop_verify_rows += rows;
                if (is_tree_m13 ? (accepted == 2u) : (accepted == drafts || (is_tree && accepted == branch_b))) {
                    out->loop_full_accepts += 1u;
                } else {
                    out->loop_partial_accepts += 1u;
                }
                out->loop_accepted_drafts += accepted;
                if (a->emitted_ring != nullptr) {
                    const uint32_t base_emit = out->loop_total_emitted;
                    for (uint32_t i = 0u; i < emitted_count; ++i) {
                        if (base_emit + i < a->emitted_ring_capacity) {
                            a->emitted_ring[base_emit + i] = s_emit_toks[i];
                        }
                    }
                }
                out->loop_total_emitted += emitted_count;
                const uint32_t rem_after = a->remaining_tokens > emitted_count
                    ? (a->remaining_tokens - emitted_count) : 0u;
                const uint32_t prev_pos = a->cur_target_pos;
                const uint32_t next_pos = prev_pos + committed;
                out->final_target_pos = next_pos;
                out->final_last_pos = prev_pos;
                out->final_last_len = committed;
                for (uint32_t i = 0u; i < committed && i < 16u; ++i) {
                    out->final_last_tokens[i] = a->verify_tokens[i];
                }
                if (top2_picked && a->rollback_args != nullptr) {
                    a->rollback_args->kv_copy_src_pos = prev_pos + branch_b + 1u;
                    a->rollback_args->kv_copy_dst_pos = prev_pos + branch_b;
                }

                const uint32_t max_drafts = a->max_drafts != 0u ? a->max_drafts : drafts;
                const bool can_continue =
                    !stopped &&
                    !force_fallback &&
                    rem_after > 0u &&
                    out->loop_rounds < a->max_rounds &&
                    out->loop_total_emitted < a->emitted_ring_capacity &&
                    next_pos + max_drafts + 1u <= a->max_target_pos &&
                    next_pos + max_drafts <= a->max_draft_pos &&
                    a->draft0_args != nullptr &&
                    a->draft0_tokens_dev != nullptr &&
                    a->draft0_positions_dev != nullptr &&
                    a->verify_positions_dev != nullptr;
                if (can_continue) {
                    for (uint32_t i = 0u; i + 1u < committed; ++i) {
                        a->draft0_tokens_dev[i] = a->verify_tokens[i + 1u];
                    }
                    a->draft0_tokens_dev[committed - 1u] = pending;
                    for (uint32_t i = 0u; i < committed; ++i) {
                        a->draft0_positions_dev[i] = prev_pos + i;
                    }
                    a->draft0_args->rows = committed;
                    if (a->verify_wide_hidden != nullptr) {
                        a->draft0_args->hidden_in = a->verify_wide_hidden;
                    }
                    if (a->ple_gather_args != nullptr) {
                        McuPleGatherArgs* pg = a->ple_gather_args;
                        const uint32_t keep_max = pg->ngram_size > 1u ? (pg->ngram_size - 1u) : 0u;
                        uint32_t hlen = 0u;
                        for (uint32_t i = 0u; i < pg->prefix_tail_len && hlen < 8u; ++i) {
                            s_tmp_hist[hlen++] = pg->prefix_tail[i];
                        }
                        for (uint32_t i = 0u; i < committed && hlen < 24u; ++i) {
                            s_tmp_hist[hlen++] = a->verify_tokens[i];
                        }
                        const uint32_t new_len = hlen > keep_max ? keep_max : hlen;
                        const uint32_t off = hlen - new_len;
                        for (uint32_t i = 0u; i < new_len; ++i) {
                            pg->prefix_tail[i] = s_tmp_hist[off + i];
                        }
                        pg->prefix_tail_len = new_len;
                    }
                    if (a->shadow_ngram != nullptr && a->shadow_ngram->enabled != 0u) {
                        if (a->shadow_ngram->last_used_ngram != 0u) {
                            const uint32_t base_d = a->base_drafts != 0u ? a->base_drafts : drafts;
                            const bool ngram_ok =
                                (drafts > 0u) &&
                                (accepted == drafts || (drafts > base_d && accepted >= base_d && accepted >= 4u));
                            if (ngram_ok) {
                                if (a->shadow_ngram->copy_streak < 8u) {
                                    a->shadow_ngram->copy_streak += 1u;
                                }
                                if (a->shadow_ngram->copy_streak >= 2u) {
                                    a->shadow_ngram->copy_mode = 1u;
                                    a->shadow_ngram->fail_streak = 0u;
                                }
                            } else {
                                a->shadow_ngram->copy_mode = 0u;
                                a->shadow_ngram->copy_streak = 0u;
                                if (a->shadow_ngram->fail_streak < 8u) {
                                    a->shadow_ngram->fail_streak += 1u;
                                }
                            }
                            a->shadow_ngram->last_used_ngram = 0u;
                        } else {
                            a->shadow_ngram->copy_mode = 0u;
                            a->shadow_ngram->copy_streak = 0u;
                        }
                        const uint32_t n_pend = committed < 16u ? committed : 16u;
                        for (uint32_t i = 0u; i < n_pend; ++i) {
                            a->shadow_ngram->pending_tokens[i] = a->verify_tokens[i];
                        }
                        a->shadow_ngram->pending_count = n_pend;
                    }
                    if (a->hot_vocab != nullptr) {
                        mcu_draft_hot_vocab_touch_batch(a->hot_vocab, s_emit_toks, emitted_count);
                    }
                    if (a->draft_loop_step_ptr != nullptr) {
                        *a->draft_loop_step_ptr = 1u;
                    }
                    if (a->prev_full_accept_ptr != nullptr) {
                        const uint32_t base_d = a->base_drafts != 0u ? a->base_drafts : drafts;
                        *a->prev_full_accept_ptr = (is_tree_m13 ? (accepted >= 2u) : (accepted >= base_d)) ? 1u : 0u;
                    }
                    if (a->tree_m13 != nullptr && a->tree_m13->enabled != 0u) {
                        mcu_in_wgp_mtp_accept_tree_m13_next_round(a, mb, next_pos, rem_after);
                    }
                    a->verify_tokens[0] = pending;
                    uint32_t pos_fill = a->max_verify_rows > (max_drafts + 1u)
                        ? a->max_verify_rows : (max_drafts + 1u);
                    if (pos_fill > 16u) pos_fill = 16u;
                    for (uint32_t i = 0u; i < pos_fill; ++i) {
                        a->verify_positions_dev[i] = next_pos + i;
                        if (a->verify_rope_positions_dev != nullptr) {
                            a->verify_rope_positions_dev[i] = next_pos + i;
                        }
                    }
                    auto* mut_a = const_cast<McuMtpAcceptArgs*>(a);
                    mut_a->remaining_tokens = rem_after;
                    mut_a->cur_target_pos = next_pos;
                    mut_a->drafts = a->base_drafts;
                    if (a->gdn_pp_enabled != 0u && a->verify_gdn_defer_ptr != nullptr) {
                        const uint32_t next_bank = a->gdn_pp_bank ^ 1u;
                        mut_a->gdn_pp_bank = next_bank;
                        __scoped_atomic_store_n(
                            a->verify_gdn_defer_ptr,
                            1u | (next_bank << 4u) | ((gdn_row_mask & 0xFFFFu) << 16u),
                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    } else if (mb->runtime_bindings != nullptr &&
                               a->commit_node_pc < mb->runtime_binding_count) {
                        mb->runtime_bindings[a->commit_node_pc].enabled =
                            (a->commit_args != nullptr && a->commit_args->recurrent_state != nullptr) ? 1u : 0u;
                    }
                    if (a->rollback_args != nullptr && top2_picked) {
                        a->rollback_args->kv_copy_pending = 1u;
                    }
                    if (a->rollback_pending_ptr != nullptr) {
                        __scoped_atomic_store_n(
                            a->rollback_pending_ptr,
                            need_rollback ? 1u : 0u,
                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                    if (a->loop_continue_flag != nullptr) {
                        __scoped_atomic_store_n(a->loop_continue_flag, 1u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                } else {
                    if (is_tree_m13) s_tree_m13_meta[2] = 1u;
                    if (top2_picked) s_top2_exit = 1u;
                    if (a->gdn_pp_enabled != 0u && a->commit_args != nullptr &&
                        a->gdn_pp_delta_base != nullptr && a->gdn_pp_k_base != nullptr &&
                        a->gdn_pp_a_base != nullptr) {
                        const uint64_t row_off = static_cast<uint64_t>(a->gdn_pp_bank) * 16ull;
                        a->commit_args->compact_delta =
                            a->gdn_pp_delta_base + row_off * a->gdn_pp_vdim;
                        a->commit_args->compact_k =
                            a->gdn_pp_k_base + row_off * a->gdn_pp_vdim;
                        a->commit_args->compact_a =
                            a->gdn_pp_a_base + row_off * a->gdn_pp_vheads;
                    }
                    if (mb->runtime_bindings != nullptr &&
                        a->exit_rollback_node_pc < mb->runtime_binding_count) {
                        mb->runtime_bindings[a->exit_rollback_node_pc].enabled =
                            need_rollback ? 1u : 0u;
                    }
                    if (a->shadow_ngram != nullptr) {
                        McuShadowNgramState* ng = a->shadow_ngram;
                        if (ng->enabled != 0u) {
                            if (ng->last_used_ngram != 0u) {
                                const uint32_t base_d = a->base_drafts != 0u ? a->base_drafts : drafts;
                                const bool ngram_ok =
                                    (drafts > 0u) &&
                                    (accepted == drafts || (drafts > base_d && accepted >= base_d && accepted >= 4u));
                                if (ngram_ok) {
                                    if (ng->copy_streak < 8u) ng->copy_streak += 1u;
                                    if (ng->copy_streak >= 2u) {
                                        ng->copy_mode = 1u;
                                        ng->fail_streak = 0u;
                                    }
                                } else {
                                    ng->copy_mode = 0u;
                                    ng->copy_streak = 0u;
                                    if (ng->fail_streak < 8u) ng->fail_streak += 1u;
                                }
                                ng->last_used_ngram = 0u;
                            } else {
                                ng->copy_mode = 0u;
                                ng->copy_streak = 0u;
                            }
                            if (ng->pending_count > 0u) {
                                mcu_shadow_ngram_ingest_pending(ng);
                            }
                            const uint32_t n_pend = committed < 16u ? committed : 16u;
                            for (uint32_t i = 0u; i < n_pend; ++i) {
                                ng->pending_tokens[i] = a->verify_tokens[i];
                            }
                            ng->pending_count = n_pend;
                            mcu_shadow_ngram_ingest_pending(ng);
                        }
                        out->loop_ngram_replace_hits = ng->hits_replace;
                        out->loop_ngram_extend_hits = ng->hits_extend;
                        out->loop_ngram_full_skip_hits = ng->hits_full_skip;
                        out->final_ngram_total_tokens = ng->total_tokens;
                        out->final_ngram_copy_mode = ng->copy_mode;
                        out->final_ngram_copy_streak = ng->copy_streak;
                        out->final_ngram_fail_streak = ng->fail_streak;
                    }
                    if (a->top2_tree != nullptr) {
                        out->top2_d0_total = a->top2_tree->probe_d0_total;
                        out->top2_d0_top1 = a->top2_tree->probe_d0_top1;
                        out->top2_d0_top2 = a->top2_tree->probe_d0_top2;
                        out->top2_d0_low_total = a->top2_tree->probe_d0_low_total;
                        out->top2_d0_low_top1 = a->top2_tree->probe_d0_low_top1;
                        out->top2_d0_low_top2 = a->top2_tree->probe_d0_low_top2;
                        out->top2_d1_total = a->top2_tree->probe_d1_total;
                        out->top2_d1_top1 = a->top2_tree->probe_d1_top1;
                        out->top2_d1_top2 = a->top2_tree->probe_d1_top2;
                        out->top2_d1_low_total = a->top2_tree->probe_d1_low_total;
                        out->top2_d1_low_top1 = a->top2_tree->probe_d1_low_top1;
                        out->top2_d1_low_top2 = a->top2_tree->probe_d1_low_top2;
                        out->top2_tree_d0_triggers = a->top2_tree->tree_d0_triggers;
                        out->top2_tree_d1_triggers = a->top2_tree->tree_d1_triggers;
                        out->top2_tree_d0_rescues = a->top2_tree->tree_d0_rescues;
                        out->top2_tree_d1_rescues = a->top2_tree->tree_d1_rescues;
                    }
                    if (a->hot_vocab != nullptr) {
                        out->draft_hot_hits = a->hot_vocab->hits;
                        out->draft_hot_misses = a->hot_vocab->misses;
                    }
                    if (a->tree_m13 != nullptr) {
                        out->tree_m13_rounds = a->tree_m13->rounds;
                        out->tree_m13_d1_hits = a->tree_m13->d1_hits;
                        out->tree_m13_d2_hits = a->tree_m13->d2_hits;
                        out->tree_m13_d1_non_top1_rescues = a->tree_m13->d1_non_top1_rescues;
                        out->tree_m13_d2_non_top1_rescues = a->tree_m13->d2_non_top1_rescues;
                    }
                    if (a->loop_continue_flag != nullptr) {
                        __scoped_atomic_store_n(a->loop_continue_flag, 0u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                    if (a->copy_hidden_args != nullptr && a->copy_hidden_args->rows != 0u &&
                        a->copy_hidden_args->src != nullptr && a->copy_hidden_args->dst != nullptr) {
                        s_do_copy_hidden = 1u;
                    }
                }
            } else {
                if (a->copy_hidden_args != nullptr && a->copy_hidden_args->rows != 0u &&
                    a->copy_hidden_args->src != nullptr && a->copy_hidden_args->dst != nullptr) {
                    s_do_copy_hidden = 1u;
                }
            }
        }
        __threadfence_block();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (s_tree_m13_meta[0] != 0u) {
        mcu_in_wgp_mtp_accept_tree_m13_fixup(
            a, s_path_nodes[1], s_path_nodes[2], s_tree_m13_meta[1], s_tree_m13_meta[2],
            s_tree_m13_meta[3], s_tree_m13_meta[4], tid);
        __syncthreads();
    }
    if (s_top2_picked != 0u) {
        mcu_in_wgp_mtp_accept_top2_fixup(a, s_top2_b, s_top2_exit, s_top2_bank, tid);
        __syncthreads();
    }
    if (s_do_copy_hidden != 0u) {
        mcu_in_wgp_mtp_accept_copy_hidden(a->copy_hidden_args, tid);
        __syncthreads();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
}

__device__ __forceinline__ uint16_t mcu_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint4 mcu_unpack_8_nibbles_bf16(
    uint32_t pack, float s, const float* __restrict__ codebook) {
    const uint16_t b0 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 0u) & 15u]);
    const uint16_t b1 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 4u) & 15u]);
    const uint16_t b2 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 8u) & 15u]);
    const uint16_t b3 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 12u) & 15u]);
    const uint16_t b4 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 16u) & 15u]);
    const uint16_t b5 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 20u) & 15u]);
    const uint16_t b6 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 24u) & 15u]);
    const uint16_t b7 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 28u) & 15u]);
    return make_uint4(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u),
        static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u),
        static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u));
}

__device__ __forceinline__ void mcu_in_wgp_ple_gather_row(
    const McuPleGatherArgs* a, uint32_t tok, uint32_t tid,
    bool skip_prev_sib = false, bool tree_m13 = false) {
    if (a == nullptr || a->ngram_heads == nullptr || a->verify_tokens == nullptr ||
        a->output == nullptr || a->head_count == 0u || tok >= a->num_tokens) {
        return;
    }
    const uint32_t sub = tid & 3u;
    const uint32_t h_lane = tid >> 2u;
    const uint32_t tail = a->prefix_tail_len < (a->ngram_size - 1u)
        ? a->prefix_tail_len : (a->ngram_size - 1u);
    const uint32_t logical_tok = tree_m13
        ? (tok == 0u ? 0u : (tok <= 3u ? 1u : 2u))
        : ((skip_prev_sib && tok > 0u) ? (tok - 1u) : tok);
    const uint32_t pos = tail + logical_tok;
    auto hist_at = [&](uint32_t idx) -> int32_t {
        if (idx < tail) return a->prefix_tail[a->prefix_tail_len - tail + idx];
        const uint32_t vi = idx - tail;
        if (tree_m13) {
            if (vi == 0u) return a->verify_tokens[0];
            if (tok <= 3u) return a->verify_tokens[tok];
            if (vi == 1u) return a->verify_tokens[1u + (tok - 4u) / 3u];
            return a->verify_tokens[tok];
        }
        if (skip_prev_sib && vi == logical_tok) return a->verify_tokens[tok];
        return a->verify_tokens[vi];
    };
    const uint32_t chunks16 = a->row_width >> 5u;
    for (uint32_t h = h_lane; h < a->head_count; h += 64u) {
        const uint32_t ngram = 2u + (h / a->heads_per_ngram);
        uint64_t mixed = 0u;
        for (uint32_t shift = 0u; shift < ngram; ++shift) {
            int32_t tval = a->eos_token_id;
            if (pos >= shift) {
                bool in_seg = true;
                for (uint32_t i = pos - shift; i < pos; ++i) {
                    if (hist_at(i) == a->eos_token_id) {
                        in_seg = false;
                        break;
                    }
                }
                if (in_seg) tval = hist_at(pos - shift);
            }
            const uint64_t weighted =
                static_cast<uint64_t>(static_cast<int64_t>(tval)) *
                static_cast<uint64_t>(a->layer_multipliers[shift]);
            if (shift == 0u) mixed = weighted;
            else mixed ^= weighted;
        }
        const int64_t sz = a->head_vocab_sizes[h];
        int64_t rem = sz > 0 ? (static_cast<int64_t>(mixed) % sz) : 0;
        if (rem < 0) rem += sz;
        const uint64_t r = static_cast<uint64_t>(rem);
        const ::shelf::kernel::PleGatherNgramHead& hd = a->ngram_heads[h];
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(
            a->output + static_cast<uint64_t>(tok) * a->output_row_stride +
            static_cast<uint64_t>(h) * a->row_width);
        const bool has_interleaved = hd.interleaved_stride != 0u;
        if (r >= hd.rows || hd.codes == nullptr || (!has_interleaved && hd.scales == nullptr)) {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t c = sub; c < chunks16; c += 4u) {
                uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
            }
        } else {
            const uint8_t* row_codes =
                hd.codes + r * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
            const uint8_t* row_scale =
                has_interleaved ? (row_codes + hd.row_bytes) : (hd.scales + r * 2u);
            uint16_t scale_bits = 0u;
            if (sub == 0u) __builtin_memcpy(&scale_bits, row_scale, sizeof(scale_bits));
            uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
            if (sub < chunks16) __builtin_memcpy(&chunk0, row_codes + sub * 16u, sizeof(chunk0));
            const int base_lane = static_cast<int>(tid & 28u);
            scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
            const float s = __half2float(__ushort_as_half(scale_bits));
            if (s == 0.0f) {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = sub; c < chunks16; c += 4u) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
                }
            } else {
                if (sub < chunks16) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + sub * 32u);
                    d4[0] = mcu_unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
                    d4[1] = mcu_unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
                    d4[2] = mcu_unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
                    d4[3] = mcu_unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
                }
                for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
                    uint4 chunk;
                    __builtin_memcpy(&chunk, row_codes + c * 16u, sizeof(chunk));
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = mcu_unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
                    d4[1] = mcu_unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
                    d4[2] = mcu_unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
                    d4[3] = mcu_unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
                }
            }
        }
    }
}

__device__ __forceinline__ void mcu_in_wgp_copy_u16(
    uint16_t* dst, const uint16_t* src, uint64_t n, uint32_t tid) {
    if ((n & 7u) == 0u && ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const uint64_t n8 = n >> 3u;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint64_t i = tid; i < n8; i += 256u) d4[i] = s4[i];
    } else {
        for (uint64_t i = tid; i < n; i += 256u) dst[i] = src[i];
    }
}

__device__ __forceinline__ void mcu_in_wgp_kv_copy_token_pos(
    const McuMtpRollbackArgs* a, uint32_t src_pos, uint32_t dst_pos, uint32_t tid) {
    if (a == nullptr || a->kv_block_table == nullptr || a->kv_k_pool == nullptr ||
        a->kv_v_pool == nullptr || a->kv_copy_page_tokens == 0u || a->kv_copy_num_layers == 0u ||
        src_pos == dst_pos) {
        return;
    }
    const uint32_t pt = a->kv_copy_page_tokens;
    const uint32_t src_pg = src_pos / pt;
    const uint32_t src_tok = src_pos % pt;
    const uint32_t dst_pg = dst_pos / pt;
    const uint32_t dst_tok = dst_pos % pt;
    if (src_pg >= a->kv_block_table_stride || dst_pg >= a->kv_block_table_stride) return;
    const uint32_t* bt = a->kv_block_table + static_cast<size_t>(a->slot) * a->kv_block_table_stride;
    const uint32_t src_phys = bt[src_pg];
    const uint32_t dst_phys = bt[dst_pg];
    if (src_phys >= a->kv_copy_num_pages || dst_phys >= a->kv_copy_num_pages) return;
    const uint32_t nlayers = a->kv_copy_num_layers;
    const uint32_t kvh = a->kv_copy_kv_heads;
    const uint32_t num_pages = a->kv_copy_num_pages;
    if (a->kv_copy_dtype == 1u) {
        for (uint32_t l = 0u; l < nlayers; ++l) {
            const size_t lbase = static_cast<size_t>(l) * num_pages;
            for (uint32_t h = 0u; h < kvh; ++h) {
                const size_t s_si = ((lbase + src_phys) * pt + src_tok) * kvh + h;
                const size_t d_si = ((lbase + dst_phys) * pt + dst_tok) * kvh + h;
                a->kv_k_pool[d_si * 256u + tid] = a->kv_k_pool[s_si * 256u + tid];
                a->kv_v_pool[d_si * 256u + tid] = a->kv_v_pool[s_si * 256u + tid];
                if (tid == 0u) {
                    if (a->kv_k_scales != nullptr) a->kv_k_scales[d_si] = a->kv_k_scales[s_si];
                    if (a->kv_v_scales != nullptr) a->kv_v_scales[d_si] = a->kv_v_scales[s_si];
                }
            }
        }
    } else if (a->kv_copy_dtype == 0u) {
        auto* kp = reinterpret_cast<uint16_t*>(a->kv_k_pool);
        auto* vp = reinterpret_cast<uint16_t*>(a->kv_v_pool);
        for (uint32_t l = 0u; l < nlayers; ++l) {
            const size_t lbase = static_cast<size_t>(l) * a->kv_bf16_elems_per_layer;
            const size_t s_base = lbase + static_cast<size_t>(src_phys) * a->kv_bf16_elems_per_page +
                static_cast<size_t>(src_tok) * a->kv_bf16_elems_per_token;
            const size_t d_base = lbase + static_cast<size_t>(dst_phys) * a->kv_bf16_elems_per_page +
                static_cast<size_t>(dst_tok) * a->kv_bf16_elems_per_token;
            for (uint32_t h = 0u; h < kvh; ++h) {
                kp[d_base + static_cast<size_t>(h) * 256u + tid] =
                    kp[s_base + static_cast<size_t>(h) * 256u + tid];
                vp[d_base + static_cast<size_t>(h) * 256u + tid] =
                    vp[s_base + static_cast<size_t>(h) * 256u + tid];
            }
        }
    } else if (a->kv_copy_dtype == 2u) {
        const uint32_t kb = a->kv_copy_k_bytes;
        const uint32_t vb = a->kv_copy_v_bytes != 0u ? a->kv_copy_v_bytes : 136u;
        for (uint32_t l = 0u; l < nlayers; ++l) {
            const size_t lbase = static_cast<size_t>(l) * num_pages;
            for (uint32_t h = 0u; h < kvh; ++h) {
                const size_t s_gv = ((lbase + src_phys) * pt + src_tok) * kvh + h;
                const size_t d_gv = ((lbase + dst_phys) * pt + dst_tok) * kvh + h;
                for (uint32_t b = tid; b < kb; b += 256u) {
                    a->kv_k_pool[d_gv * kb + b] = a->kv_k_pool[s_gv * kb + b];
                }
                for (uint32_t b = tid; b < vb; b += 256u) {
                    a->kv_v_pool[d_gv * vb + b] = a->kv_v_pool[s_gv * vb + b];
                }
            }
        }
    }
}

__device__ __forceinline__ void mcu_in_wgp_kv_copy_token(
    const McuMtpRollbackArgs* a, uint32_t tid) {
    if (a == nullptr) return;
    const uint32_t cnt = a->kv_copy_count != 0u ? a->kv_copy_count : 1u;
    if (cnt >= 1u) {
        mcu_in_wgp_kv_copy_token_pos(a, a->kv_copy_src_pos, a->kv_copy_dst_pos, tid);
    }
    if (cnt >= 2u) {
        __syncthreads();
        mcu_in_wgp_kv_copy_token_pos(a, a->kv_copy_src_pos2, a->kv_copy_dst_pos2, tid);
    }
}

__device__ __noinline__ void mcu_in_wgp_qsa_commit_tree(
    const McuMtpRollbackArgs* a, uint32_t tid) {
    __shared__ float s_red[256];
    __shared__ float s_norm[128];
    if (a == nullptr || a->qsa_partial_base == nullptr || a->qsa_hist_partial == nullptr ||
        a->qsa_pool_count_base == nullptr || a->qsa_partial_count_base == nullptr ||
        a->qsa_pooled_base == nullptr || a->qsa_compress_ratio == 0u ||
        a->tree_commit_count == 0u) {
        return;
    }
    const uint32_t slot = a->slot;
    const uint32_t ratio = a->qsa_compress_ratio;
    const uint32_t elems = a->qsa_partial_elems;
    const uint32_t count = a->tree_commit_count < 3u ? a->tree_commit_count : 3u;
    const uint32_t nstates = a->qsa_num_states < 16u ? a->qsa_num_states : 16u;

    for (uint32_t st = 0u; st < nstates; ++st) {
        const ::shelf::bf16_t* kw = a->qsa_idx_k_norm[st];
        if (kw == nullptr) continue;
        uint16_t* partial = a->qsa_partial_base +
            static_cast<uint64_t>(slot) * a->qsa_partial_slot_stride +
            static_cast<uint64_t>(st) * a->qsa_partial_layer_stride;
        const uint64_t count_off =
            static_cast<uint64_t>(slot) * a->qsa_count_slot_stride +
            static_cast<uint64_t>(st) * a->qsa_count_layer_stride;
        uint32_t pool_cnt = a->qsa_pool_count_base[count_off];
        uint32_t part_cnt = a->qsa_partial_count_base[count_off];

        for (uint32_t step = 0u; step < count; ++step) {
            const uint32_t node = a->tree_commit_nodes[step];
            const uint32_t ps = a->tree_commit_base_pos + step;
            const uint16_t* src_k = a->qsa_hist_partial +
                static_cast<uint64_t>(st) * a->qsa_hist_partial_state_stride +
                static_cast<uint64_t>(node) * elems;
            if (tid < 128u) {
                partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = src_k[tid];
            }
            ++part_cnt;
            __syncthreads();
            if (part_cnt == ratio) {
                float mean = 0.0f;
                if (tid < 128u) {
                    for (uint32_t i = 0u; i < ratio; ++i) {
                        const uint16_t bits = partial[static_cast<uint64_t>(i) * 128u + tid];
                        mean += __uint_as_float(static_cast<uint32_t>(bits) << 16u);
                    }
                    mean /= static_cast<float>(ratio);
                }
                s_red[tid] = (tid < 128u) ? (mean * mean) : 0.0f;
                __syncthreads();
                for (uint32_t s_st = 128u; s_st > 0u; s_st >>= 1u) {
                    if (tid < s_st) s_red[tid] += s_red[tid + s_st];
                    __syncthreads();
                }
                const float inv = ::shelf::kernel::detail::qsa::qsa_pooled_key_inv_rms(
                    s_red[0], 128u, ::shelf::kernel::kQsaKeyCacheEps);
                const float k_normed = tid < 128u
                    ? ::shelf::kernel::detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                    : 0.0f;
                if (tid < 128u) s_norm[tid] = k_normed;
                __syncthreads();
                if (pool_cnt < a->qsa_max_blocks) {
                    float val = 0.0f;
                    if (tid < 128u) {
                        if (tid < 64u) {
                            const uint32_t start = ps >= (ratio - 1u) ? (ps - (ratio - 1u)) : 0u;
                            const uint32_t j = tid & 31u;
                            const float freq = (a->rope_has_inv_freq != 0u && a->rope_inv_freq != nullptr)
                                ? static_cast<float>(a->rope_inv_freq[j])
                                : powf(a->rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                            const float angle = static_cast<float>(start) * freq;
                            const float c = cosf(angle);
                            const float fsn = sinf(angle);
                            val = tid < 32u
                                ? (s_norm[tid] * c - s_norm[tid + 32u] * fsn)
                                : (s_norm[tid] * c + s_norm[tid - 32u] * fsn);
                        } else {
                            val = k_normed;
                        }
                    }
                    const uint64_t blk_idx =
                        (static_cast<uint64_t>(slot) * a->qsa_num_states + st) *
                            a->qsa_max_blocks + pool_cnt;
                    if (a->qsa_index_dtype == ::shelf::kernel::detail::qsa::kQsaIndexBf16) {
                        if (tid < 128u) {
                            a->qsa_pooled_base[blk_idx * 128u + tid] =
                                ::shelf::kernel::detail::qsa::bf16_from(val);
                        }
                    } else {
                        const float fv = isfinite(val) ? val : 0.0f;
                        s_red[tid] = tid < 128u ? fabsf(fv) : 0.0f;
                        __syncthreads();
                        for (uint32_t s_st = 128u; s_st > 0u; s_st >>= 1u) {
                            if (tid < s_st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s_st]);
                            __syncthreads();
                        }
                        if (tid < 128u) {
                            uint16_t scale_bits = 0u;
                            float inv_scale = 1.0f;
                            ::shelf::kernel::detail::qsa::qsa_make_fp16_scale(
                                s_red[0], scale_bits, inv_scale);
                            uint8_t* dst_u8 =
                                reinterpret_cast<uint8_t*>(a->qsa_pooled_base) + blk_idx * 128u;
                            dst_u8[tid] = ::shelf::kernel::detail::qsa::qsa_encode_int8(fv * inv_scale);
                            if (tid == 0u && a->qsa_pooled_scales_base != nullptr) {
                                a->qsa_pooled_scales_base[blk_idx] = scale_bits;
                            }
                        }
                    }
                    ++pool_cnt;
                    if (a->qsa_coarse_base != nullptr && (pool_cnt & 15u) == 0u) {
                        const uint32_t cg = (pool_cnt >> 4u) - 1u;
                        if (cg < a->qsa_max_coarse_blocks) {
                            __threadfence_block();
                            __syncthreads();
                            if (tid < 128u) {
                                const uint64_t pooled_elem_off =
                                    static_cast<uint64_t>(slot) * a->qsa_pooled_slot_stride +
                                    static_cast<uint64_t>(st) * a->qsa_pooled_layer_stride;
                                const ::shelf::bf16_t* pooled =
                                    a->qsa_index_dtype == ::shelf::kernel::detail::qsa::kQsaIndexBf16
                                        ? (a->qsa_pooled_base + pooled_elem_off)
                                        : reinterpret_cast<const ::shelf::bf16_t*>(
                                              reinterpret_cast<const uint8_t*>(a->qsa_pooled_base) +
                                              pooled_elem_off);
                                const uint16_t* scales_layer = a->qsa_pooled_scales_base != nullptr
                                    ? (a->qsa_pooled_scales_base +
                                       (static_cast<uint64_t>(slot) * a->qsa_num_states + st) *
                                           a->qsa_max_blocks)
                                    : nullptr;
                                ::shelf::bf16_t* coarse_layer = a->qsa_coarse_base +
                                    static_cast<uint64_t>(slot) * a->qsa_coarse_slot_stride +
                                    static_cast<uint64_t>(st) * a->qsa_coarse_layer_stride;
                                const uint32_t b0 = cg << 4u;
                                float kmax = ::shelf::kernel::detail::qsa::qsa_load_pooled_elem(
                                    pooled, scales_layer, b0, 128u, a->qsa_index_dtype, tid);
                                float kmin = kmax;
                                for (uint32_t bi = 1u; bi < 16u; ++bi) {
                                    const float kv = ::shelf::kernel::detail::qsa::qsa_load_pooled_elem(
                                        pooled, scales_layer, b0 + bi, 128u, a->qsa_index_dtype, tid);
                                    kmax = fmaxf(kmax, kv);
                                    kmin = fminf(kmin, kv);
                                }
                                ::shelf::bf16_t* cdst = coarse_layer + static_cast<uint64_t>(cg) * 256u;
                                cdst[tid] = ::shelf::kernel::detail::qsa::bf16_from(kmax);
                                cdst[128u + tid] = ::shelf::kernel::detail::qsa::bf16_from(kmin);
                            }
                        }
                    }
                }
                part_cnt = 0u;
            }
            __syncthreads();
        }
        if (tid == 0u) {
            a->qsa_partial_count_base[count_off] = part_cnt;
            a->qsa_pool_count_base[count_off] = pool_cnt;
        }
        __syncthreads();
    }
}

__device__ __noinline__ void mcu_in_wgp_mtp_accept_tree_m13_fixup(
    const McuMtpAcceptArgs* a,
    uint32_t p1,
    uint32_t p2,
    uint32_t committed,
    uint32_t is_exit,
    uint32_t bank,
    uint32_t trace_base,
    uint32_t tid) {
    if (a->verify_wide_hidden != nullptr) {
        auto* wh = reinterpret_cast<uint16_t*>(
            const_cast<::shelf::bf16_t*>(a->verify_wide_hidden));
        if (committed >= 2u && p1 != 1u) {
            mcu_in_wgp_copy_u16(wh + 1ull * 8192ull,
                                wh + static_cast<uint64_t>(p1) * 8192ull, 8192ull, tid);
            __syncthreads();
        }
        if (committed >= 3u && p2 != 2u) {
            mcu_in_wgp_copy_u16(wh + 2ull * 8192ull,
                                wh + static_cast<uint64_t>(p2) * 8192ull, 8192ull, tid);
            __syncthreads();
        }
    }
    if (a->sampling_state != nullptr && a->sampling_state->trace_rows != 0u &&
        a->sampling_state->cand_logits != nullptr && a->sampling_state->vocab_size != 0u) {
        const uint32_t vocab = a->sampling_state->vocab_size;
        float* cl = a->sampling_state->cand_logits;
        if (committed >= 2u && p1 != 1u) {
            float* dst = cl + static_cast<size_t>(trace_base + 1u) * vocab;
            const float* src = cl + static_cast<size_t>(trace_base + p1) * vocab;
            for (uint32_t i = tid; i < vocab; i += 256u) dst[i] = src[i];
            __syncthreads();
        }
        if (committed >= 3u && p2 != 2u) {
            float* dst = cl + static_cast<size_t>(trace_base + 2u) * vocab;
            const float* src = cl + static_cast<size_t>(trace_base + p2) * vocab;
            for (uint32_t i = tid; i < vocab; i += 256u) dst[i] = src[i];
            __syncthreads();
        }
    }
    if (is_exit != 0u && a->gdn_pp_enabled != 0u && a->commit_args != nullptr &&
        a->gdn_pp_delta_base != nullptr && a->gdn_pp_k_base != nullptr &&
        a->gdn_pp_a_base != nullptr) {
        const uint32_t nlayers = a->commit_args->num_gdn_states;
        const uint64_t d_lstride = a->commit_args->compact_delta_layer_stride;
        const uint64_t k_lstride = a->commit_args->compact_k_layer_stride;
        const uint64_t a_lstride = a->commit_args->compact_a_layer_stride;
        const uint64_t vdim = a->gdn_pp_vdim;
        const uint64_t vheads = a->gdn_pp_vheads;
        const uint64_t row_off = static_cast<uint64_t>(bank) * 16ull;
        for (uint32_t l = 0u; l < nlayers; ++l) {
            if (committed >= 2u && p1 != 1u) {
                float* d_dst = a->gdn_pp_delta_base + l * d_lstride + (row_off + 1u) * vdim;
                const float* d_src = a->gdn_pp_delta_base + l * d_lstride + (row_off + p1) * vdim;
                float* k_dst = a->gdn_pp_k_base + l * k_lstride + (row_off + 1u) * vdim;
                const float* k_src = a->gdn_pp_k_base + l * k_lstride + (row_off + p1) * vdim;
                for (uint64_t i = tid; i < vdim; i += 256u) {
                    d_dst[i] = d_src[i];
                    k_dst[i] = k_src[i];
                }
                if (tid < vheads) {
                    a->gdn_pp_a_base[l * a_lstride + (row_off + 1u) * vheads + tid] =
                        a->gdn_pp_a_base[l * a_lstride + (row_off + p1) * vheads + tid];
                }
                __syncthreads();
            }
            if (committed >= 3u && p2 != 2u) {
                float* d_dst = a->gdn_pp_delta_base + l * d_lstride + (row_off + 2u) * vdim;
                const float* d_src = a->gdn_pp_delta_base + l * d_lstride + (row_off + p2) * vdim;
                float* k_dst = a->gdn_pp_k_base + l * k_lstride + (row_off + 2u) * vdim;
                const float* k_src = a->gdn_pp_k_base + l * k_lstride + (row_off + p2) * vdim;
                for (uint64_t i = tid; i < vdim; i += 256u) {
                    d_dst[i] = d_src[i];
                    k_dst[i] = k_src[i];
                }
                if (tid < vheads) {
                    a->gdn_pp_a_base[l * a_lstride + (row_off + 2u) * vheads + tid] =
                        a->gdn_pp_a_base[l * a_lstride + (row_off + p2) * vheads + tid];
                }
                __syncthreads();
            }
        }
    }
}

__device__ __noinline__ void mcu_in_wgp_mtp_accept_top2_fixup(
    const McuMtpAcceptArgs* a, uint32_t b, uint32_t is_exit, uint32_t bank, uint32_t tid) {
    if (a->verify_wide_hidden != nullptr) {
        auto* wh = reinterpret_cast<uint16_t*>(
            const_cast<::shelf::bf16_t*>(a->verify_wide_hidden));
        mcu_in_wgp_copy_u16(wh + static_cast<uint64_t>(b) * 8192ull,
                            wh + static_cast<uint64_t>(b + 1u) * 8192ull, 8192ull, tid);
    }
    if (is_exit != 0u) {
        mcu_in_wgp_kv_copy_token(a->rollback_args, tid);
        if (a->gdn_pp_enabled != 0u && a->commit_args != nullptr &&
            a->gdn_pp_delta_base != nullptr && a->gdn_pp_k_base != nullptr &&
            a->gdn_pp_a_base != nullptr) {
            const uint32_t nlayers = a->commit_args->num_gdn_states;
            const uint64_t d_lstride = a->commit_args->compact_delta_layer_stride;
            const uint64_t k_lstride = a->commit_args->compact_k_layer_stride;
            const uint64_t a_lstride = a->commit_args->compact_a_layer_stride;
            const uint64_t vdim = a->gdn_pp_vdim;
            const uint64_t vheads = a->gdn_pp_vheads;
            const uint64_t row_off = static_cast<uint64_t>(bank) * 16ull;
            for (uint32_t l = 0u; l < nlayers; ++l) {
                float* d_dst = a->gdn_pp_delta_base + l * d_lstride + (row_off + b) * vdim;
                const float* d_src = a->gdn_pp_delta_base + l * d_lstride + (row_off + b + 1u) * vdim;
                float* k_dst = a->gdn_pp_k_base + l * k_lstride + (row_off + b) * vdim;
                const float* k_src = a->gdn_pp_k_base + l * k_lstride + (row_off + b + 1u) * vdim;
                for (uint64_t i = tid; i < vdim; i += 256u) {
                    d_dst[i] = d_src[i];
                    k_dst[i] = k_src[i];
                }
                if (tid < vheads) {
                    a->gdn_pp_a_base[l * a_lstride + (row_off + b) * vheads + tid] =
                        a->gdn_pp_a_base[l * a_lstride + (row_off + b + 1u) * vheads + tid];
                }
            }
        }
    }
}

__device__ __forceinline__ void mcu_in_wgp_mtp_rollback(
    const McuMtpRollbackArgs* a, uint32_t tid) {
    if (a == nullptr) return;
    if (a->gdn_conv_base != nullptr && a->gdn_hist_conv_base != nullptr &&
        a->gdn_conv_slot_stride != 0u) {
        auto* dst = reinterpret_cast<uint16_t*>(
            a->gdn_conv_base + static_cast<uint64_t>(a->slot) * a->gdn_conv_slot_stride);
        const auto* src = reinterpret_cast<const uint16_t*>(
            a->gdn_hist_conv_base +
            static_cast<uint64_t>(a->gdn_conv_row) * a->gdn_hist_row_stride);
        mcu_in_wgp_copy_u16(dst, src, a->gdn_conv_slot_stride, tid);
    }
    if (a->tree_commit_mode != 0u) {
    } else if (a->qsa_partial_base != nullptr && a->qsa_hist_partial != nullptr &&
               a->qsa_pool_count_base != nullptr && a->qsa_partial_count_base != nullptr &&
               a->qsa_hist_counts != nullptr) {
        const uint32_t elems = a->qsa_partial_elems;
        for (uint32_t st = 0u; st < a->qsa_num_states; ++st) {
            const uint16_t* src_partial =
                a->qsa_hist_partial +
                static_cast<uint64_t>(st) * a->qsa_hist_partial_state_stride +
                static_cast<uint64_t>(a->qsa_row) * elems;
            uint16_t* dst_partial =
                a->qsa_partial_base +
                static_cast<uint64_t>(a->slot) * a->qsa_partial_slot_stride +
                static_cast<uint64_t>(st) * a->qsa_partial_layer_stride;
            mcu_in_wgp_copy_u16(dst_partial, src_partial, elems, tid);
            if (tid == 0u) {
                const uint32_t* src_counts =
                    a->qsa_hist_counts +
                    static_cast<uint64_t>(st) * a->qsa_hist_count_state_stride +
                    static_cast<uint64_t>(a->qsa_row) * 2u;
                const uint64_t count_off =
                    static_cast<uint64_t>(a->slot) * a->qsa_count_slot_stride +
                    static_cast<uint64_t>(st) * a->qsa_count_layer_stride;
                a->qsa_pool_count_base[count_off] = src_counts[0];
                a->qsa_partial_count_base[count_off] = src_counts[1];
            }
        }
    }
    if (a->ple_base != nullptr && a->ple_hist_store != nullptr && a->ple_history_elems != 0u) {
        const uint32_t elems = a->ple_history_elems;
        for (uint32_t p = 0u; p < a->ple_num_states; ++p) {
            const uint16_t* src =
                a->ple_hist_store +
                static_cast<uint64_t>(p) * a->ple_hist_state_stride +
                static_cast<uint64_t>(a->qsa_row) * elems;
            uint16_t* dst =
                a->ple_base +
                static_cast<uint64_t>(a->slot) * a->ple_slot_stride +
                static_cast<uint64_t>(p) * a->ple_layer_stride;
            mcu_in_wgp_copy_u16(dst, src, elems, tid);
        }
    }
}

__device__ __forceinline__ void mcu_shadow_ngram_ingest_pending(McuShadowNgramState* ng) {
    shadow_ngram_ingest_pending(ng);
}

__device__ __forceinline__ uint32_t mcu_shadow_ngram_match(
    const McuShadowNgramState* ng,
    const int32_t* vtoks,
    uint32_t vlen,
    uint32_t& out_cand_pos,
    uint32_t& out_avail_fwd) {
    return shadow_ngram_match(ng, vtoks, vlen, out_cand_pos, out_avail_fwd);
}

__device__ __noinline__ void mcu_in_wgp_mtp_draft_step_tree_m13(
    const McuMtpDraftStepArgs* a, McuWgpMailbox* mb, uint32_t tid) {
    McuTreeM13State* t13 = a->tree_m13;
    if (t13 == nullptr || a->verify_tokens_dev == nullptr || t13->draft_cand_logits == nullptr) {
        return;
    }
    const sampling::InWgpSamplingState* ds = a->sampling_state;
    const uint32_t vocab = (ds != nullptr && ds->vocab_size != 0u) ? ds->vocab_size : t13->draft_vocab;
    const bool use_stoch =
        ds != nullptr &&
        ds->stochastic.temperature > 0.0f &&
        ds->dfa.enabled == 0u &&
        ds->dry.enabled == 0u;
    const float pres_pen =
        (use_stoch &&
         ds->presence.frequency_penalty == 0.0f &&
         ds->presence.penalty_last_n == 0u &&
         ds->presence.repetition_penalty == 1.0f &&
         ds->presence_bitset != nullptr)
            ? ds->presence.presence_penalty
            : 0.0f;

    if (a->step_idx == 0u) {
        const uint32_t ucnt = a->hs_unique_count != nullptr ? (*a->hs_unique_count) : a->max_unique;
        const uint32_t n_blocks = ucnt < a->max_unique ? ucnt : a->max_unique;
        int32_t d1_t0 = 0, d1_t1 = 1, d1_t2 = 2;
        bool ok = false;
        if (use_stoch) {
            ok = sampling::in_wgp_sample_screened_topk_gumbel_top3_wgp(
                t13->draft_cand_logits, vocab, a->hs_unique_blocks, nullptr, n_blocks, 1ull,
                ds->stochastic.temperature, ds->stochastic.top_p, ds->stochastic.min_p,
                ds->stochastic.top_k, ds->stochastic.seed, ds->stochastic.sample_index,
                pres_pen, ds->presence_bitset, ds->presence_bitset_words,
                nullptr, 0u, d1_t0, d1_t1, d1_t2);
        }
        if (!ok) {
            const uint32_t dfa_st = (ds != nullptr && ds->dfa.enabled != 0u) ? ds->dfa_current_state : 0u;
            sampling::in_wgp_sample_screened_greedy_top3_wgp(
                t13->draft_cand_logits, vocab, a->hs_unique_blocks, nullptr, n_blocks, 1ull,
                ds, dfa_st, nullptr, 0u, d1_t0, d1_t1, d1_t2);
        }
        if (a->cur_draft_args != nullptr && a->cur_draft_args->wide_hidden_out != nullptr &&
            t13->draft1_hidden_in != nullptr) {
            const uint32_t prev_rows = a->cur_draft_args->rows;
            const auto* src_h = reinterpret_cast<const uint16_t*>(
                a->cur_draft_args->wide_hidden_out +
                static_cast<size_t>(prev_rows > 0u ? (prev_rows - 1u) : 0u) * 8192u);
            auto* dst_h = reinterpret_cast<uint16_t*>(t13->draft1_hidden_in);
            for (uint32_t b = 0u; b < 3u; ++b) {
                mcu_in_wgp_copy_u16(dst_h + static_cast<uint64_t>(b) * 8192ull, src_h, 8192ull, tid);
            }
            __syncthreads();
        }
        if (tid == 0u) {
            a->verify_tokens_dev[1] = d1_t0;
            a->verify_tokens_dev[2] = d1_t1;
            a->verify_tokens_dev[3] = d1_t2;
            if (a->next_draft_args != nullptr && a->next_draft_tokens_dev != nullptr &&
                a->next_draft_positions_dev != nullptr && a->verify_positions_dev != nullptr) {
                const uint32_t d1_pos = a->verify_positions_dev[0];
                a->next_draft_tokens_dev[0] = d1_t0;
                a->next_draft_tokens_dev[1] = d1_t1;
                a->next_draft_tokens_dev[2] = d1_t2;
                a->next_draft_positions_dev[0] = d1_pos;
                a->next_draft_positions_dev[1] = d1_pos;
                a->next_draft_positions_dev[2] = d1_pos;
                a->next_draft_args->hidden_in = t13->draft1_hidden_in;
                a->next_draft_args->rows = 3u;
            }
            if (t13->draft1_hs_rows_ptr != nullptr) *t13->draft1_hs_rows_ptr = 3u;
            if (t13->draft1_hs_max_unique_ptr != nullptr) *t13->draft1_hs_max_unique_ptr = t13->draft1_hs_max_unique;
            if (t13->draft1_hs_full_logits_ptr != nullptr) *t13->draft1_hs_full_logits_ptr = t13->draft_cand_logits;
            if (t13->draft1_hs_full_screen_ptr != nullptr) *t13->draft1_hs_full_screen_ptr = 1u;
            if (mb->runtime_bindings != nullptr) {
                if (t13->draft1_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_pc].variant_id =
                        static_cast<uint16_t>(t13->draft_var_tree_d2);
                }
                if (t13->draft1_hs_rot_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_hs_rot_pc].enabled = 1u;
                    mb->runtime_bindings[t13->draft1_hs_rot_pc].workgroup_count_x = 3u;
                }
                if (t13->draft1_hs_fwd_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_hs_fwd_pc].enabled = 1u;
                    mb->runtime_bindings[t13->draft1_hs_fwd_pc].variant_id =
                        static_cast<uint16_t>(t13->draft1_hs_fwd_var_r4);
                }
                if (t13->draft1_hs_pick_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_hs_pick_pc].enabled = 1u;
                    mb->runtime_bindings[t13->draft1_hs_pick_pc].workgroup_count_x = 3u;
                }
                if (t13->draft1_hs_dedup_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_hs_dedup_pc].enabled = 1u;
                    mb->runtime_bindings[t13->draft1_hs_dedup_pc].workgroup_count_x = 1u;
                }
                if (t13->draft1_hs_refine_pc < mb->runtime_binding_count) {
                    mb->runtime_bindings[t13->draft1_hs_refine_pc].workgroup_count_x =
                        t13->draft1_hs_max_unique;
                }
            }
            if (a->hot_miss_flag_ptr != nullptr) {
                __scoped_atomic_store_n(a->hot_miss_flag_ptr, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            if (a->branch_flag_ptr != nullptr) {
                __scoped_atomic_store_n(a->branch_flag_ptr, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __threadfence_block();
        }
        __syncthreads();
        return;
    }

    const uint32_t ucnt3 = t13->hs3_unique_count != nullptr
        ? (*t13->hs3_unique_count)
        : t13->draft1_hs_max_unique;
    const uint32_t n_blocks3 = ucnt3 < t13->draft1_hs_max_unique ? ucnt3 : t13->draft1_hs_max_unique;
    for (uint32_t b = 0u; b < 3u; ++b) {
        const float* row_logits = t13->draft_cand_logits + static_cast<size_t>(b) * vocab;
        const uint64_t row_bit = 1ull << b;
        const int32_t* spec_ptr = a->verify_tokens_dev + 1u + b;
        const int32_t spec_tok = *spec_ptr;
        int32_t d2_t0 = 0, d2_t1 = 1, d2_t2 = 2;
        bool ok = false;
        if (use_stoch) {
            ok = sampling::in_wgp_sample_screened_topk_gumbel_top3_wgp(
                row_logits, vocab, t13->hs3_unique_blocks, t13->hs3_row_masks, n_blocks3, row_bit,
                ds->stochastic.temperature, ds->stochastic.top_p, ds->stochastic.min_p,
                ds->stochastic.top_k, ds->stochastic.seed, ds->stochastic.sample_index + 1ull,
                pres_pen, ds->presence_bitset, ds->presence_bitset_words,
                spec_ptr, 1u, d2_t0, d2_t1, d2_t2);
        }
        if (!ok) {
            uint32_t dfa_b = 0u;
            if (ds != nullptr && ds->dfa.enabled != 0u) {
                dfa_b = sampling::dfa_token_next_state(ds->dfa, ds->dfa_current_state, spec_tok);
            }
            sampling::in_wgp_sample_screened_greedy_top3_wgp(
                row_logits, vocab, t13->hs3_unique_blocks, t13->hs3_row_masks, n_blocks3, row_bit,
                ds, dfa_b, spec_ptr, 1u, d2_t0, d2_t1, d2_t2);
        }
        if (tid == 0u) {
            a->verify_tokens_dev[4u + b * 3u + 0u] = d2_t0;
            a->verify_tokens_dev[4u + b * 3u + 1u] = d2_t1;
            a->verify_tokens_dev[4u + b * 3u + 2u] = d2_t2;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        if (a->verify_tree_branch_leaf_ptr != nullptr) {
            *a->verify_tree_branch_leaf_ptr = 0u;
        }
        if (a->top2_tree != nullptr) a->top2_tree->tree_active = 0u;
        if (a->verify_rope_positions_dev != nullptr && a->verify_positions_dev != nullptr) {
            const uint32_t base_pos = a->verify_positions_dev[0];
            a->verify_rope_positions_dev[0] = base_pos;
            a->verify_rope_positions_dev[1] = base_pos + 1u;
            a->verify_rope_positions_dev[2] = base_pos + 1u;
            a->verify_rope_positions_dev[3] = base_pos + 1u;
            for (uint32_t m = 4u; m < 13u; ++m) {
                a->verify_rope_positions_dev[m] = base_pos + 2u;
            }
        }
        if (a->verify_rows_ptr != nullptr) *a->verify_rows_ptr = 13u;
        if (a->head_rows_ptr != nullptr) *a->head_rows_ptr = 13u;
        if (a->accept_args != nullptr) {
            a->accept_args->drafts = 12u;
            if (a->verify_uc_ptrs[12] != nullptr) {
                a->accept_args->unique_count = a->verify_uc_ptrs[12];
            }
        }
        if (a->multi_wgp_sampling != nullptr) {
            a->multi_wgp_sampling->tree_m13_mode = 1u;
        }
        if (mb->runtime_bindings != nullptr) {
            if (a->verify_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->verify_pc].variant_id =
                    static_cast<uint16_t>(t13->verify_var_tree_m13);
            }
            if (a->verify_rot_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->verify_rot_pc].variant_id = 17u;
                mb->runtime_bindings[a->verify_rot_pc].workgroup_count_x = 13u;
            }
            if (a->verify_fwd_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->verify_fwd_pc].variant_id = 18u;
            }
            if (a->verify_pick_pc < mb->runtime_binding_count) {
                mb->runtime_bindings[a->verify_pick_pc].workgroup_count_x = 13u;
            }
            if (a->verify_refine_pc < mb->runtime_binding_count) {
                uint32_t rx = 13u * a->verify_hot;
                if (rx > a->verify_max_unique) rx = a->verify_max_unique;
                if (ds != nullptr && a->verify_refine_full_vocab != 0u) rx = ds->max_unique;
                mb->runtime_bindings[a->verify_refine_pc].workgroup_count_x = rx;
            }
        }
        if (a->hot_miss_flag_ptr != nullptr) {
            __scoped_atomic_store_n(a->hot_miss_flag_ptr, 0u,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        if (a->branch_flag_ptr != nullptr) {
            __scoped_atomic_store_n(a->branch_flag_ptr, 0u,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        __threadfence_block();
    }
    __syncthreads();
    if (a->ple_gather_args != nullptr) {
        for (uint32_t r = 4u; r < 13u; ++r) {
            mcu_in_wgp_ple_gather_row(a->ple_gather_args, r, tid, false, true);
        }
        __syncthreads();
    }
}

__device__ __noinline__ void mcu_in_wgp_mtp_draft_step(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMtpDraftStepArgs* a = mb->mtp_draft_step_args;
    if (a == nullptr) return;
    const uint32_t tid = threadIdx.x;
    if (a->step_idx == 2u) {
        __shared__ uint32_t s_bg0_skip;
        const bool bg0_tree_m13 = (a->tree_m13 != nullptr && a->tree_m13->active != 0u);
        if (tid == 0u) {
            uint32_t skip_hs0 = 0u;
            if (!bg0_tree_m13 && a->shadow_ngram != nullptr) {
                McuShadowNgramState* ng = a->shadow_ngram;
                mcu_shadow_ngram_ingest_pending(ng);
                ng->last_used_ngram = 0u;
                ng->bg_cand_valid = 0u;
                ng->bg_cand_mlen = 0u;
                ng->bg_pred_len = 0u;
                const bool allow_ngram_draft =
                    a->draft_gumbel_coupling == 0u &&
                    (a->sampling_state == nullptr || a->sampling_state->dfa.enabled == 0u);
                if (ng->enabled != 0u && allow_ngram_draft &&
                    a->verify_tokens_dev != nullptr && a->max_drafts > 0u) {
                    uint32_t cand_pos = 0u;
                    uint32_t avail_fwd = 0u;
                    const uint32_t mlen = mcu_shadow_ngram_match(
                        ng, a->verify_tokens_dev, 1u, cand_pos, avail_fwd);
                    const uint32_t bg_target_drafts =
                        (a->elastic_max_drafts > a->max_drafts && a->sampling_state == nullptr &&
                         (a->prev_full_accept_ptr == nullptr || *a->prev_full_accept_ptr != 0u))
                            ? a->elastic_max_drafts
                            : a->max_drafts;
                    uint32_t dyn_max_drafts =
                        (a->sampling_state == nullptr && a->draft_gumbel_coupling == 0u &&
                         a->ngram_max_drafts > 0u)
                            ? a->ngram_max_drafts
                            : bg_target_drafts;
                    if (dyn_max_drafts > 15u) dyn_max_drafts = 15u;
                    if (a->accept_args != nullptr) {
                        const uint32_t cur_pos = a->accept_args->cur_target_pos;
                        const uint32_t t_room = a->accept_args->max_target_pos > cur_pos
                            ? (a->accept_args->max_target_pos - cur_pos) : 0u;
                        const uint32_t d_room = a->accept_args->max_draft_pos > cur_pos
                            ? (a->accept_args->max_draft_pos - cur_pos) : 0u;
                        const uint32_t rem = a->accept_args->remaining_tokens;
                        uint32_t room = t_room < rem ? t_room : rem;
                        if (a->accept_args->output != nullptr &&
                            a->accept_args->emitted_ring_capacity > a->accept_args->output->loop_total_emitted) {
                            const uint32_t r_room =
                                a->accept_args->emitted_ring_capacity - a->accept_args->output->loop_total_emitted;
                            if (r_room < room) room = r_room;
                        }
                        uint32_t max_d_room = room > 1u ? (room - 1u) : 0u;
                        if (d_room < max_d_room) max_d_room = d_room;
                        if (dyn_max_drafts > max_d_room) dyn_max_drafts = max_d_room;
                    }
                    if (mlen >= 3u && avail_fwd >= 1u) {
                        uint32_t cap = dyn_max_drafts > bg_target_drafts ? dyn_max_drafts : bg_target_drafts;
                        if (cap > 15u) cap = 15u;
                        const uint32_t plen = avail_fwd < cap ? avail_fwd : cap;
                        for (uint32_t u = 0u; u < plen; ++u) {
                            ng->bg_pred[u] =
                                ng->ring[(cand_pos + 1u + u) & kMcuShadowNgramRingMask];
                        }
                        ng->bg_cand_valid = 1u;
                        ng->bg_cand_mlen = mlen;
                        ng->bg_pred_len = plen;
                    } else {
                        ng->copy_mode = 0u;
                        ng->copy_streak = 0u;
                    }
                    if (ng->copy_mode != 0u && ng->bg_cand_valid != 0u &&
                        mlen >= ng->min_match_full_skip && ng->bg_pred_len >= bg_target_drafts) {
                        uint32_t cur_drafts = bg_target_drafts;
                        if (a->sampling_state == nullptr && a->draft_gumbel_coupling == 0u &&
                            dyn_max_drafts > cur_drafts) {
                            const uint32_t want = ng->bg_pred_len < dyn_max_drafts ? ng->bg_pred_len : dyn_max_drafts;
                            if (want > cur_drafts) cur_drafts = want;
                        }
                        for (uint32_t u = 0u; u < cur_drafts; ++u) {
                            a->verify_tokens_dev[1u + u] = ng->bg_pred[u];
                        }
                        const uint32_t cur_rows = cur_drafts + 1u;
                        if (a->verify_tree_branch_leaf_ptr != nullptr) {
                            *a->verify_tree_branch_leaf_ptr = 0u;
                        }
                        if (a->top2_tree != nullptr) a->top2_tree->tree_active = 0u;
                        if (a->verify_rope_positions_dev != nullptr && a->verify_positions_dev != nullptr) {
                            for (uint32_t i = 0u; i < cur_rows; ++i) {
                                a->verify_rope_positions_dev[i] = a->verify_positions_dev[i];
                            }
                        }
                        if (a->verify_rows_ptr != nullptr) *a->verify_rows_ptr = cur_rows;
                        if (a->head_rows_ptr != nullptr) *a->head_rows_ptr = cur_rows;
                        if (a->accept_args != nullptr) {
                            a->accept_args->drafts = cur_drafts;
                            if (cur_rows >= 1u && cur_rows <= 16u &&
                                a->verify_uc_ptrs[cur_rows - 1u] != nullptr) {
                                a->accept_args->unique_count = a->verify_uc_ptrs[cur_rows - 1u];
                            }
                        }
                        if (mb->runtime_bindings != nullptr) {
                            if (a->verify_pc < mb->runtime_binding_count) {
                                mb->runtime_bindings[a->verify_pc].variant_id = static_cast<uint16_t>(
                                    cur_rows <= 4u ? a->verify_var_small
                                                   : (cur_rows == 5u ? a->verify_var_m5 : a->verify_var_m16));
                            }
                            if (a->verify_rot_pc < mb->runtime_binding_count) {
                                mb->runtime_bindings[a->verify_rot_pc].variant_id = cur_rows <= 4u ? 2u : 17u;
                                mb->runtime_bindings[a->verify_rot_pc].workgroup_count_x = cur_rows;
                            }
                            if (a->verify_fwd_pc < mb->runtime_binding_count) {
                                mb->runtime_bindings[a->verify_fwd_pc].variant_id = cur_rows <= 4u ? 3u : 18u;
                            }
                            if (a->verify_pick_pc < mb->runtime_binding_count) {
                                mb->runtime_bindings[a->verify_pick_pc].workgroup_count_x = cur_rows;
                            }
                            if (a->verify_refine_pc < mb->runtime_binding_count) {
                                uint32_t rx = cur_rows * a->verify_hot;
                                if (rx > a->verify_max_unique) rx = a->verify_max_unique;
                                if (a->sampling_state != nullptr && a->verify_refine_full_vocab != 0u) {
                                    rx = a->sampling_state->max_unique;
                                }
                                mb->runtime_bindings[a->verify_refine_pc].workgroup_count_x = rx;
                            }
                        }
                        ng->hits_full_skip += 1u;
                        ng->last_used_ngram = 2u;
                        skip_hs0 = 1u;
                    }
                }
            }
            s_bg0_skip = skip_hs0;
            if (a->branch_flag_ptr != nullptr) {
                __scoped_atomic_store_n(a->branch_flag_ptr, skip_hs0,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __threadfence_block();
        }
        __syncthreads();
        if (a->rollback_pending_ptr != nullptr && *a->rollback_pending_ptr != 0u) {
            mcu_in_wgp_mtp_rollback(a->rollback_args, tid);
            __syncthreads();
            if (tid == 0u) {
                if (a->rollback_args != nullptr) a->rollback_args->tree_commit_mode = 0u;
                *a->rollback_pending_ptr = 0u;
            }
            __syncthreads();
        }
        if (a->rollback_args != nullptr && a->rollback_args->kv_copy_pending != 0u) {
            mcu_in_wgp_kv_copy_token(a->rollback_args, tid);
            __syncthreads();
            if (tid == 0u) {
                a->rollback_args->kv_copy_pending = 0u;
                a->rollback_args->kv_copy_count = 0u;
            }
            __syncthreads();
        }
        const uint32_t ple_end = s_bg0_skip != 0u
            ? ((a->accept_args != nullptr && a->accept_args->drafts > 0u) ? a->accept_args->drafts : a->max_drafts)
            : 0u;
        for (uint32_t r = 0u; r <= ple_end; ++r) {
            mcu_in_wgp_ple_gather_row(a->ple_gather_args, r, tid, false, bg0_tree_m13);
        }
        if (s_bg0_skip == 0u && !bg0_tree_m13) {
            mcu_draft_hot_vocab_prepare(a, mb, tid);
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
        asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
        return;
    }
    if (a->step_idx == 3u || a->step_idx == 4u) {
        if (a->step_idx == 3u && a->tree_m13 != nullptr && a->tree_m13->active != 0u) {
            for (uint32_t r = 1u; r <= 3u; ++r) {
                mcu_in_wgp_ple_gather_row(a->ple_gather_args, r, tid, false, true);
            }
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
            asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
            return;
        }
        const uint32_t ple_row = (a->step_idx == 3u && a->loop_step_ptr != nullptr)
            ? (*a->loop_step_ptr)
            : (a->step_idx - 2u);
        mcu_in_wgp_ple_gather_row(a->ple_gather_args, ple_row, tid);
        mcu_draft_hot_vocab_prepare(a, mb, tid);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
        asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
        return;
    }
    if (a->refine_max_val == nullptr || a->refine_max_id == nullptr ||
        a->verify_tokens_dev == nullptr) {
        return;
    }
    __shared__ uint32_t s_go_verify;
    __shared__ uint32_t s_cur_drafts;
    __shared__ uint32_t s_tree_leaf;
    __shared__ uint32_t s_hot_miss;
    __shared__ uint32_t s_eff_step;
    __shared__ int32_t s_coupled_tok;
    __shared__ float s_coupled_margin;
    if (tid == 0u) {
        s_go_verify = 0u;
        s_cur_drafts = 1u;
        s_tree_leaf = 0u;
        s_hot_miss = 0u;
        s_coupled_tok = -1;
        s_coupled_margin = INFINITY;
        s_eff_step = (a->step_idx == 0u)
            ? 0u
            : ((a->step_idx == 5u) ? 2u : (a->loop_step_ptr != nullptr ? *a->loop_step_ptr : 1u));
    }
    __syncthreads();
    const uint32_t eff_step = s_eff_step;
    const bool use_coupled_draft =
        a->draft_gumbel_coupling != 0u &&
        a->draft_cand_logits != nullptr &&
        a->hs_unique_blocks != nullptr &&
        a->sampling_state != nullptr &&
        a->sampling_state->dfa.enabled == 0u &&
        a->sampling_state->stochastic.temperature > 0.0f &&
        a->sampling_state->stochastic.top_k >= 1u &&
        a->sampling_state->stochastic.top_k <= sampling::kInWgpGumbelCouplingMaxTopK;
    if (use_coupled_draft) {
        const sampling::InWgpSamplingState* ds_c = a->sampling_state;
        const uint32_t ucnt_c = a->hs_unique_count != nullptr ? (*a->hs_unique_count) : a->max_unique;
        const uint32_t n_blocks = ucnt_c < a->max_unique ? ucnt_c : a->max_unique;
        const uint64_t row_sidx = ds_c->stochastic.sample_index + static_cast<uint64_t>(eff_step);
        const float pres_pen =
            (ds_c->presence.frequency_penalty == 0.0f &&
             ds_c->presence.penalty_last_n == 0u &&
             ds_c->presence.repetition_penalty == 1.0f &&
             ds_c->presence_bitset != nullptr)
                ? ds_c->presence.presence_penalty
                : 0.0f;
        const int32_t ctok = sampling::in_wgp_sample_screened_topk_gumbel_wgp(
            a->draft_cand_logits, ds_c->vocab_size, a->hs_unique_blocks, n_blocks,
            ds_c->stochastic.temperature, ds_c->stochastic.top_p, ds_c->stochastic.min_p,
            ds_c->stochastic.top_k, ds_c->stochastic.seed, row_sidx, pres_pen,
            ds_c->presence_bitset, ds_c->presence_bitset_words,
            a->verify_tokens_dev + 1u, eff_step, &s_coupled_margin);
        if (tid == 0u) s_coupled_tok = ctok;
        __syncthreads();
    }
    if (tid < 32u) {
        const uint32_t ucnt = a->unique_count != nullptr ? (*a->unique_count) : a->max_unique;
        const uint32_t n = ucnt < a->max_unique ? ucnt : a->max_unique;
        sampling::InWgpSamplingState* ds = a->sampling_state;
        const bool use_dfa_draft = (ds != nullptr && ds->dfa.enabled != 0u);
        uint32_t draft_dfa_st = sampling::kInWgpDfaInvalidState;
        if (use_dfa_draft) {
            draft_dfa_st = ds->dfa_current_state;
            for (uint32_t s = 0u; s < eff_step && s < 16u; ++s) {
                draft_dfa_st = sampling::dfa_token_next_state(
                    ds->dfa, draft_dfa_st, a->verify_tokens_dev[1u + s]);
            }
        }
        float bv = -INFINITY;
        float bv2 = -INFINITY;
        int32_t bi = INT32_MAX;
        int32_t bi2 = INT32_MAX;
        float dbv = -INFINITY;
        int32_t dbi = INT32_MAX;
        if (use_coupled_draft) {
            bv = s_coupled_margin;
            bv2 = 0.0f;
            bi = (s_coupled_tok >= 0) ? s_coupled_tok : INT32_MAX;
        } else {
            for (uint32_t i = tid; i < n; i += 32u) {
                const float v = a->refine_max_val[i];
                const float v2 = a->refine_max_val[static_cast<size_t>(a->max_unique) + i];
                const int32_t id = a->refine_max_id[i];
                const int32_t id2 = a->refine_max_id[static_cast<size_t>(a->max_unique) + i];
                if (v > bv || (v == bv && id < bi)) {
                    if (v2 > bv || (v2 == bv && id2 < bi)) {
                        bv2 = v2;
                        bi2 = id2;
                    } else {
                        bv2 = bv;
                        bi2 = bi;
                    }
                    bv = v;
                    bi = id;
                } else if (v > bv2 || (v == bv2 && id < bi2)) {
                    bv2 = v;
                    bi2 = id;
                }
                if (use_dfa_draft && draft_dfa_st < ds->dfa.num_states &&
                    sampling::dfa_token_next_state(ds->dfa, draft_dfa_st, id) < ds->dfa.num_states) {
                    if (v > dbv || (v == dbv && id < dbi)) {
                        dbv = v;
                        dbi = id;
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const float ov2 = __shfl_xor(bv2, o, 32);
                const int32_t oi = __shfl_xor(bi, o, 32);
                const int32_t oi2 = __shfl_xor(bi2, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    if (ov2 > bv || (ov2 == bv && oi2 < bi)) {
                        bv2 = ov2;
                        bi2 = oi2;
                    } else {
                        bv2 = bv;
                        bi2 = bi;
                    }
                    bv = ov;
                    bi = oi;
                } else if (ov > bv2 || (ov == bv2 && oi < bi2)) {
                    bv2 = ov;
                    bi2 = oi;
                }
                if (use_dfa_draft) {
                    const float odv = __shfl_xor(dbv, o, 32);
                    const int32_t odi = __shfl_xor(dbi, o, 32);
                    if (odv > dbv || (odv == dbv && odi < dbi)) {
                        dbv = odv;
                        dbi = odi;
                    }
                }
            }
        }
        if (tid == 0u) {
            McuDraftHotVocabState* hv = a->hot_vocab;
            const float margin = bv - bv2;
            uint32_t hot_miss = 0u;
            if (hv != nullptr && hv->enabled != 0u && !use_dfa_draft && hv->active_pass == 1u) {
                const bool hit =
                    bi != INT32_MAX &&
                    margin >= hv->margin_thresh &&
                    bv >= (hv->ema_top1 - hv->floor_drop);
                uint32_t win_h = (hv->probe_stats >> 16u) + (hit ? 1u : 0u);
                uint32_t win_t = (hv->probe_stats & 0xFFFFu) + 1u;
                if (win_t >= 16u || (win_t >= 8u && win_h < 2u)) {
                    if (win_h * 5u < win_t * 2u) {
                        hv->cooldown = 32u;
                    }
                    win_h = 0u;
                    win_t = 0u;
                }
                hv->probe_stats = (win_h << 16u) | win_t;
                if (hit) {
                    hv->hits += 1u;
                    hv->active_pass = 0u;
                    if (a->hot_miss_flag_ptr != nullptr) {
                        __scoped_atomic_store_n(a->hot_miss_flag_ptr, 0u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                } else {
                    hv->misses += 1u;
                    hv->active_pass = 2u;
                    if (mb->runtime_bindings != nullptr) {
                        if (a->hs_fwd_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->hs_fwd_pc].enabled = 1u;
                        }
                        if (a->hs_pick_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->hs_pick_pc].enabled = 1u;
                        }
                        if (a->hs_refine_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->hs_refine_pc].workgroup_count_x =
                                a->draft_hot_fallback;
                        }
                    }
                    if (a->hot_miss_flag_ptr != nullptr) {
                        __scoped_atomic_store_n(a->hot_miss_flag_ptr, 1u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                    hot_miss = 1u;
                }
            } else {
                if (a->hot_miss_flag_ptr != nullptr) {
                    __scoped_atomic_store_n(a->hot_miss_flag_ptr, 0u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (hv != nullptr && hv->enabled != 0u && bi != INT32_MAX) {
                    hv->ema_top1 = (hv->ema_top1 == 0.0f)
                        ? bv
                        : (hv->ema_top1 * 0.75f + bv * 0.25f);
                    mcu_draft_hot_vocab_touch_impl(hv, bi);
                    hv->active_pass = 0u;
                }
            }
            s_hot_miss = hot_miss;
            if (hot_miss == 0u) {
                const int32_t chosen_id = (use_dfa_draft && dbi != INT32_MAX) ? dbi : bi;
                const int32_t tok = (chosen_id == INT32_MAX) ? 0 : chosen_id;
                const int32_t tok2 = (bi2 == INT32_MAX) ? -1 : bi2;
                uint32_t cur_drafts = eff_step + 1u;
                a->verify_tokens_dev[cur_drafts] = tok;
                if (a->top2_tree != nullptr && a->top2_tree->enabled != 0u) {
                    if (eff_step == 0u) {
                        a->top2_tree->d0_top2_tok = tok2;
                        a->top2_tree->d0_margin = margin;
                    } else if (eff_step == 1u) {
                        a->top2_tree->d1_top2_tok = tok2;
                        a->top2_tree->d1_margin = margin;
                    }
                }
                const bool elastic_ok =
                    a->elastic_max_drafts > a->max_drafts &&
                    (a->sampling_state == nullptr || (use_coupled_draft && s_coupled_tok >= 0)) &&
                    (a->prev_full_accept_ptr == nullptr || *a->prev_full_accept_ptr != 0u);
                uint32_t hard_cap = elastic_ok ? a->elastic_max_drafts : a->max_drafts;
                uint32_t dyn_room_cap = 15u;
                if (a->accept_args != nullptr) {
                    const uint32_t cur_pos = a->accept_args->cur_target_pos;
                    const uint32_t t_room = a->accept_args->max_target_pos > cur_pos
                        ? (a->accept_args->max_target_pos - cur_pos) : 0u;
                    const uint32_t d_room = a->accept_args->max_draft_pos > cur_pos
                        ? (a->accept_args->max_draft_pos - cur_pos) : 0u;
                    const uint32_t rem = a->accept_args->remaining_tokens;
                    uint32_t room = t_room < rem ? t_room : rem;
                    if (a->accept_args->output != nullptr &&
                        a->accept_args->emitted_ring_capacity > a->accept_args->output->loop_total_emitted) {
                        const uint32_t r_room =
                            a->accept_args->emitted_ring_capacity - a->accept_args->output->loop_total_emitted;
                        if (r_room < room) room = r_room;
                    }
                    uint32_t max_d_room = room > 1u ? (room - 1u) : 0u;
                    if (d_room < max_d_room) max_d_room = d_room;
                    if (max_d_room < dyn_room_cap) dyn_room_cap = max_d_room;
                }
                if (elastic_ok && hard_cap > dyn_room_cap) {
                    hard_cap = dyn_room_cap > a->max_drafts ? dyn_room_cap : a->max_drafts;
                }
                uint32_t go_verify = 0u;
                if (cur_drafts >= hard_cap) {
                    go_verify = 1u;
                } else if (cur_drafts >= a->max_drafts) {
                    if (a->elastic_margin_thresh <= 0.0f || margin < a->elastic_margin_thresh) {
                        go_verify = 1u;
                    }
                } else if (a->dyn_k_enabled != 0u && a->margin_thresh > 0.0f &&
                           margin < a->margin_thresh) {
                    go_verify = 1u;
                }
                uint32_t ngram_used = 0u;
                if (!use_dfa_draft && !use_coupled_draft && (eff_step == 0u || eff_step == 1u) &&
                    a->shadow_ngram != nullptr && a->shadow_ngram->enabled != 0u &&
                    a->shadow_ngram->bg_cand_valid != 0u) {
                    McuShadowNgramState* ng = a->shadow_ngram;
                    const uint32_t p_idx = eff_step;
                    if (p_idx < ng->bg_pred_len && tok == ng->bg_pred[p_idx]) {
                        const uint32_t eff_mlen = ng->bg_cand_mlen + cur_drafts;
                        uint32_t ng_cap = hard_cap;
                        if (a->sampling_state == nullptr && a->ngram_max_drafts > hard_cap &&
                            ng->fail_streak == 0u) {
                            uint32_t dyn_ng = a->ngram_max_drafts < dyn_room_cap
                                ? a->ngram_max_drafts : dyn_room_cap;
                            if (eff_mlen >= ng->min_match_full_skip) {
                                if (dyn_ng > ng_cap) ng_cap = dyn_ng;
                            } else if (eff_mlen >= ng->min_match_extend) {
                                const uint32_t m4 = hard_cap > 3u ? hard_cap : 3u;
                                const uint32_t tgt = dyn_ng < m4 ? dyn_ng : m4;
                                if (tgt > ng_cap) ng_cap = tgt;
                            }
                        }
                        const uint32_t rem_slots = ng_cap > cur_drafts ? (ng_cap - cur_drafts) : 0u;
                        const uint32_t avail_rem = ng->bg_pred_len > cur_drafts ? (ng->bg_pred_len - cur_drafts) : 0u;
                        const bool agree_enough = (eff_step == 1u) || (ng->fail_streak == 0u);
                        if (rem_slots > 0u && agree_enough &&
                            eff_mlen >= ng->min_match_replace && avail_rem >= 1u &&
                            (eff_step == 1u || cur_drafts + avail_rem >= a->max_drafts)) {
                            const uint32_t fill = avail_rem < rem_slots ? avail_rem : rem_slots;
                            for (uint32_t u = 0u; u < fill; ++u) {
                                a->verify_tokens_dev[cur_drafts + 1u + u] = ng->bg_pred[cur_drafts + u];
                            }
                            cur_drafts += fill;
                            go_verify = 1u;
                            if (eff_step == 0u) ng->hits_replace += 1u;
                            else ng->hits_extend += 1u;
                            ng->last_used_ngram = 1u;
                            ngram_used = 1u;
                        } else if (rem_slots > 0u && go_verify != 0u && agree_enough &&
                                   eff_mlen >= ng->min_match_extend && avail_rem >= 1u) {
                            const uint32_t ext = avail_rem < rem_slots ? avail_rem : rem_slots;
                            for (uint32_t u = 0u; u < ext; ++u) {
                                a->verify_tokens_dev[cur_drafts + 1u + u] = ng->bg_pred[cur_drafts + u];
                            }
                            cur_drafts += ext;
                            ng->hits_extend += 1u;
                            ng->last_used_ngram = 1u;
                            ngram_used = 1u;
                        } else if (eff_step == 1u && rem_slots == 0u &&
                                   eff_mlen >= ng->min_match_replace) {
                            ng->last_used_ngram = 1u;
                        }
                    } else {
                        ng->bg_cand_valid = 0u;
                    }
                }
                uint32_t tree_leaf = 0u;
                if (ngram_used == 0u &&
                    a->sampling_state == nullptr &&
                    (eff_step == 0u || eff_step == 1u) &&
                    a->top2_tree != nullptr && a->top2_tree->tree_enabled != 0u &&
                    a->top2_tree->kv_copy_eligible != 0u &&
                    tok2 >= 0 && tok2 != tok &&
                    a->max_drafts > cur_drafts &&
                    a->verify_positions_dev != nullptr) {
                    const float th = (eff_step == 0u)
                        ? a->top2_tree->margin_thresh
                        : a->top2_tree->margin_thresh_d1;
                    const uint32_t sib_pos = a->verify_positions_dev[cur_drafts];
                    const bool pos_ok = ((sib_pos & 15u) <= 13u) &&
                        (sib_pos >= a->top2_tree->sink_tokens);
                    if (th > 0.0f && margin < th && pos_ok) {
                        a->verify_tokens_dev[cur_drafts + 1u] = tok2;
                        cur_drafts += 1u;
                        go_verify = 1u;
                        tree_leaf = 1u;
                        if (eff_step == 0u) a->top2_tree->tree_d0_triggers += 1u;
                        else a->top2_tree->tree_d1_triggers += 1u;
                    }
                }
                s_go_verify = go_verify;
                s_cur_drafts = cur_drafts;
                s_tree_leaf = tree_leaf;
                if (go_verify != 0u) {
                    const uint32_t cur_rows = cur_drafts + 1u;
                    if (a->verify_tree_branch_leaf_ptr != nullptr) {
                        *a->verify_tree_branch_leaf_ptr = tree_leaf;
                    }
                    if (a->top2_tree != nullptr) {
                        a->top2_tree->tree_active = tree_leaf;
                    }
                    if (a->verify_rope_positions_dev != nullptr && a->verify_positions_dev != nullptr) {
                        for (uint32_t i = 0u; i < cur_rows; ++i) {
                            a->verify_rope_positions_dev[i] = a->verify_positions_dev[i];
                        }
                        if (tree_leaf != 0u && cur_rows >= 3u) {
                            a->verify_rope_positions_dev[cur_rows - 1u] =
                                a->verify_positions_dev[cur_rows - 2u];
                        }
                    }
                    if (a->verify_rows_ptr != nullptr) *a->verify_rows_ptr = cur_rows;
                    if (a->head_rows_ptr != nullptr) *a->head_rows_ptr = cur_rows;
                    if (a->accept_args != nullptr) {
                        a->accept_args->drafts = cur_drafts;
                        if (cur_rows >= 1u && cur_rows <= 16u &&
                            a->verify_uc_ptrs[cur_rows - 1u] != nullptr) {
                            a->accept_args->unique_count = a->verify_uc_ptrs[cur_rows - 1u];
                        }
                    }
                    if (mb->runtime_bindings != nullptr) {
                        if (a->verify_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->verify_pc].variant_id = static_cast<uint16_t>(
                                cur_rows <= 4u ? a->verify_var_small
                                               : (cur_rows == 5u ? a->verify_var_m5 : a->verify_var_m16));
                        }
                        if (a->verify_rot_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->verify_rot_pc].variant_id = cur_rows <= 4u ? 2u : 17u;
                            mb->runtime_bindings[a->verify_rot_pc].workgroup_count_x = cur_rows;
                        }
                        if (a->verify_fwd_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->verify_fwd_pc].variant_id = cur_rows <= 4u ? 3u : 18u;
                        }
                        if (a->verify_pick_pc < mb->runtime_binding_count) {
                            mb->runtime_bindings[a->verify_pick_pc].workgroup_count_x = cur_rows;
                        }
                        if (a->verify_refine_pc < mb->runtime_binding_count) {
                            uint32_t rx = cur_rows * a->verify_hot;
                            if (rx > a->verify_max_unique) rx = a->verify_max_unique;
                            if (ds != nullptr && a->verify_refine_full_vocab != 0u) rx = ds->max_unique;
                            mb->runtime_bindings[a->verify_refine_pc].workgroup_count_x = rx;
                        }
                    }
                    if (a->branch_flag_ptr != nullptr) {
                        const uint32_t bv_flag = (a->step_idx == 0u) ? 1u : 0u;
                        __scoped_atomic_store_n(a->branch_flag_ptr, bv_flag,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                } else {
                    if (a->step_idx == 0u) {
                        if (a->loop_step_ptr != nullptr) *a->loop_step_ptr = 1u;
                        if (a->next_draft_args != nullptr && a->next_draft_tokens_dev != nullptr &&
                            a->next_draft_positions_dev != nullptr && a->verify_positions_dev != nullptr &&
                            a->cur_draft_args != nullptr) {
                            a->next_draft_tokens_dev[0] = tok;
                            a->next_draft_positions_dev[0] = a->verify_positions_dev[0];
                            const uint32_t prev_rows = a->cur_draft_args->rows;
                            a->next_draft_args->hidden_in =
                                a->cur_draft_args->wide_hidden_out +
                                static_cast<size_t>(prev_rows > 0u ? (prev_rows - 1u) : 0u) * 8192u;
                            if (a->pong_wide_out != nullptr) {
                                a->next_draft_args->wide_hidden_out = a->pong_wide_out;
                            }
                            a->next_draft_args->rows = 1u;
                        }
                        if (a->branch_flag_ptr != nullptr) {
                            __scoped_atomic_store_n(a->branch_flag_ptr, 0u,
                                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                        }
                    } else {
                        if (a->loop_step_ptr != nullptr) *a->loop_step_ptr = eff_step + 1u;
                        if (a->cur_draft_args != nullptr && a->next_draft_tokens_dev != nullptr &&
                            a->next_draft_positions_dev != nullptr && a->verify_positions_dev != nullptr) {
                            a->next_draft_tokens_dev[0] = tok;
                            a->next_draft_positions_dev[0] = a->verify_positions_dev[0] + eff_step;
                            const ::shelf::bf16_t* cur_out = a->cur_draft_args->wide_hidden_out;
                            ::shelf::bf16_t* next_out =
                                (cur_out == a->ping_wide_out) ? a->pong_wide_out : a->ping_wide_out;
                            a->cur_draft_args->hidden_in = cur_out;
                            a->cur_draft_args->wide_hidden_out = next_out;
                            a->cur_draft_args->rows = 1u;
                        }
                        if (a->branch_flag_ptr != nullptr) {
                            __scoped_atomic_store_n(a->branch_flag_ptr, 1u,
                                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                        }
                    }
                }
            }
            __threadfence_block();
        }
    }
    __syncthreads();
    if (s_hot_miss == 0u && s_go_verify != 0u && a->ple_gather_args != nullptr) {
        const uint32_t ple_begin = eff_step + 1u;
        const uint32_t ple_end = s_cur_drafts;
        for (uint32_t r = ple_begin; r <= ple_end; ++r) {
            const bool skip_sib = (s_tree_leaf != 0u && r == ple_end);
            mcu_in_wgp_ple_gather_row(a->ple_gather_args, r, tid, skip_sib);
        }
        __syncthreads();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
}
