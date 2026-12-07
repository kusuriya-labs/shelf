#include "fixture.h"

namespace prefix_cache_test {

std::optional<PagedSequenceState> make_seq(Env& env, PagedKVPool& kv) {
    auto result = create_paged_sequence_state(
        *env.slots, *env.gdn, kv, kMaxSeqLen, env.stream);
    if (!result.ok()) {
        std::printf("create_paged_sequence_state failed: %s\n",
                    result.status().message().c_str());
        return std::nullopt;
    }
    return result.release();
}

std::optional<PrefixCache> make_cache(
    Env& env,
    PagedKVPool& kv,
    const PrefixCacheConfig& config) {
    PrefixStateBindings bindings{};
    bindings.kv = &kv;
    bindings.gdn = env.gdn;
    auto result = PrefixCache::create(*env.arena, bindings, config);
    if (!result.ok()) {
        std::printf("PrefixCache::create failed: %s\n",
                    result.status().message().c_str());
        return std::nullopt;
    }
    return result.release();
}

bool append_tokens(PagedSequenceState& seq, uint32_t count, hipStream_t stream) {
    const shelf::Status reserve_st = reserve_sequence_append(seq, count, stream);
    if (!reserve_st.ok()) return false;
    return commit_sequence_append(seq, seq.request_handle(), count).ok();
}

std::vector<uint32_t> make_tokens(uint32_t count, uint32_t base) {
    std::vector<uint32_t> tokens(count);
    for (uint32_t i = 0; i < count; ++i) {
        tokens[i] = base + i;
    }
    return tokens;
}

std::size_t kv_page_bytes(const PagedKVPool& pool) {
    if (pool.dtype() == KVCacheDType::ROTG4) {
        return static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() *
               shelf::kernel::rotg4_k_slot_bytes(pool.rotg4_format());
    }
    const std::size_t elems = static_cast<std::size_t>(pool.page_tokens())
        * pool.kv_heads() * pool.head_dim();
    return pool.dtype() == KVCacheDType::FP8_E4M3
               ? elems
               : elems * sizeof(bf16_t);
}

std::size_t scale_page_bytes(const PagedKVPool& pool) {
    if (pool.dtype() != KVCacheDType::FP8_E4M3) return 0;
    return static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads()
        * sizeof(float);
}

uint8_t kv_byte(uint32_t tag, uint32_t layer, uint32_t page, std::size_t i, bool is_v) {
    return static_cast<uint8_t>(
        (tag * 31u + layer * 97u + page * 13u
         + static_cast<uint32_t>(i) * (is_v ? 3u : 1u)) & 0xFFu);
}

uint8_t state_byte(uint32_t tag, uint32_t state_index, uint32_t part, std::size_t i) {
    return static_cast<uint8_t>(
        (tag * 131u + state_index * 41u + part * 7u
         + static_cast<uint32_t>(i)) & 0xFFu);
}

float scale_value(uint32_t tag, uint32_t layer, uint32_t page, std::size_t i) {
    return static_cast<float>(tag)
        + static_cast<float>(layer) * 0.25f
        + static_cast<float>(page) * 0.5f
        + static_cast<float>(i) * 0.125f;
}

bool seed_kv(
    PagedKVPool& pool,
    const PagedSequenceState& seq,
    uint32_t tag,
    hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    const std::size_t kbytes = kv_page_bytes(pool);
    const std::size_t sbytes = scale_page_bytes(pool);
    for (uint32_t layer = 0; layer < pool.num_attention_layers(); ++layer) {
        for (std::size_t p = 0; p < seq.block_table.size(); ++p) {
            const PageId page = seq.block_table[p];
            std::vector<uint8_t> kbuf(kbytes);
            std::vector<uint8_t> vbuf(kbytes);
            for (std::size_t i = 0; i < kbytes; ++i) {
                kbuf[i] = kv_byte(tag, layer, static_cast<uint32_t>(p), i, false);
                vbuf[i] = kv_byte(tag, layer, static_cast<uint32_t>(p), i, true);
            }
            if (hipMemcpy(pool.k_view(layer, page).data<bf16_t>(), kbuf.data(),
                          kbytes, hipMemcpyHostToDevice) != hipSuccess) {
                return false;
            }
            if (hipMemcpy(pool.v_view(layer, page).data<bf16_t>(), vbuf.data(),
                          kbytes, hipMemcpyHostToDevice) != hipSuccess) {
                return false;
            }
            if (sbytes > 0) {
                const std::size_t base =
                    (static_cast<std::size_t>(layer) * pool.num_pages() + page)
                    * pool.page_tokens() * pool.kv_heads();
                const std::size_t count = pool.page_tokens() * pool.kv_heads();
                std::vector<float> ks(count);
                std::vector<float> vs(count);
                for (std::size_t i = 0; i < count; ++i) {
                    ks[i] = scale_value(tag, layer, static_cast<uint32_t>(p), i);
                    vs[i] = ks[i] + 1.0f;
                }
                if (hipMemcpy(pool.k_scale_pool().data<float>() + base, ks.data(),
                              sbytes, hipMemcpyHostToDevice) != hipSuccess) {
                    return false;
                }
                if (hipMemcpy(pool.v_scale_pool().data<float>() + base, vs.data(),
                              sbytes, hipMemcpyHostToDevice) != hipSuccess) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool verify_kv(
    PagedKVPool& pool,
    const PagedSequenceState& seq,
    uint32_t tag,
    hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    const std::size_t kbytes = kv_page_bytes(pool);
    const std::size_t sbytes = scale_page_bytes(pool);
    for (uint32_t layer = 0; layer < pool.num_attention_layers(); ++layer) {
        for (std::size_t p = 0; p < seq.block_table.size(); ++p) {
            const PageId page = seq.block_table[p];
            std::vector<uint8_t> kbuf(kbytes);
            std::vector<uint8_t> vbuf(kbytes);
            if (hipMemcpy(kbuf.data(), pool.k_view(layer, page).data<bf16_t>(),
                          kbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            if (hipMemcpy(vbuf.data(), pool.v_view(layer, page).data<bf16_t>(),
                          kbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            for (std::size_t i = 0; i < kbytes; ++i) {
                if (kbuf[i] != kv_byte(tag, layer, static_cast<uint32_t>(p), i, false)) {
                    return false;
                }
                if (vbuf[i] != kv_byte(tag, layer, static_cast<uint32_t>(p), i, true)) {
                    return false;
                }
            }
            if (sbytes > 0) {
                const std::size_t base =
                    (static_cast<std::size_t>(layer) * pool.num_pages() + page)
                    * pool.page_tokens() * pool.kv_heads();
                const std::size_t count = pool.page_tokens() * pool.kv_heads();
                std::vector<float> ks(count);
                std::vector<float> vs(count);
                if (hipMemcpy(ks.data(), pool.k_scale_pool().data<float>() + base,
                              sbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return false;
                }
                if (hipMemcpy(vs.data(), pool.v_scale_pool().data<float>() + base,
                              sbytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return false;
                }
                for (std::size_t i = 0; i < count; ++i) {
                    const float expect_k =
                        scale_value(tag, layer, static_cast<uint32_t>(p), i);
                    if (ks[i] != expect_k) return false;
                    if (vs[i] != expect_k + 1.0f) return false;
                }
            }
        }
    }
    return true;
}

bool seed_state(
    GdnStatePool& pool,
    shelf::state::SequenceSlotId slot,
    uint32_t tag,
    hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    for (uint32_t s = 0; s < pool.num_gdn_states(); ++s) {
        const auto state = pool.gdn_state(slot, s);
        const std::size_t conv_count =
            static_cast<std::size_t>(pool.conv_history()) * pool.conv_history_stride();
        std::vector<uint8_t> conv_bytes(conv_count * sizeof(bf16_t));
        for (std::size_t i = 0; i < conv_bytes.size(); ++i) {
            conv_bytes[i] = state_byte(tag, s, 0, i);
        }
        if (hipMemcpy(state.conv_state.data<bf16_t>(), conv_bytes.data(),
                      conv_bytes.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        const std::size_t rec_count = static_cast<std::size_t>(pool.num_v_heads())
            * pool.head_k() * pool.head_v();
        std::vector<uint8_t> rec_bytes(rec_count * sizeof(shelf::fp16_t));
        for (std::size_t i = 0; i < rec_bytes.size(); ++i) {
            rec_bytes[i] = state_byte(tag, s, 1, i);
        }
        if (hipMemcpy(state.recurrent_state.data<shelf::fp16_t>(), rec_bytes.data(),
                      rec_bytes.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
    }
    return true;
}

bool verify_state(
    GdnStatePool& pool,
    shelf::state::SequenceSlotId slot,
    uint32_t tag,
    hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    for (uint32_t s = 0; s < pool.num_gdn_states(); ++s) {
        const auto state = pool.gdn_state(slot, s);
        const std::size_t conv_count =
            static_cast<std::size_t>(pool.conv_history()) * pool.conv_history_stride();
        std::vector<uint8_t> conv_bytes(conv_count * sizeof(bf16_t));
        if (hipMemcpy(conv_bytes.data(), state.conv_state.data<bf16_t>(),
                      conv_bytes.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < conv_bytes.size(); ++i) {
            if (conv_bytes[i] != state_byte(tag, s, 0, i)) return false;
        }
        const std::size_t rec_count = static_cast<std::size_t>(pool.num_v_heads())
            * pool.head_k() * pool.head_v();
        std::vector<uint8_t> rec_bytes(rec_count * sizeof(shelf::fp16_t));
        if (hipMemcpy(rec_bytes.data(), state.recurrent_state.data<shelf::fp16_t>(),
                      rec_bytes.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < rec_bytes.size(); ++i) {
            if (rec_bytes[i] != state_byte(tag, s, 1, i)) return false;
        }
    }
    return true;
}

void free_seq(std::optional<PagedSequenceState>& seq, hipStream_t stream) {
    if (seq.has_value()) {
        const shelf::Status st = release_paged_sequence_state(*seq, stream);
        if (!st.ok()) {
            std::printf("release_paged_sequence_state failed: %s\n",
                        st.message().c_str());
            ++result.failed;
        }
        seq.reset();
    }
}

}
