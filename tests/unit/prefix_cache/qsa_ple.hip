#include "fixture.h"

namespace prefix_cache_test {

uint8_t extra_byte(uint32_t tag, uint32_t part, std::size_t i) {
    return static_cast<uint8_t>(
        (tag * 197u + part * 29u + static_cast<uint32_t>(i * 3u)) & 0xFFu);
}

bool seed_extra(const shelf::state::QsaKeyStatePool* qsa,
                const shelf::state::PleConvStatePool* ple,
                shelf::state::SequenceSlotId slot, uint32_t tag,
                uint32_t position, uint32_t preserve_blocks = 0u) {
    if (qsa != nullptr) {
        const auto view = qsa->device_view();
        const std::size_t elem_bytes = shelf::state::qsa_index_elem_bytes(view.index_dtype);
        const std::size_t pooled_bytes =
            static_cast<std::size_t>(view.pooled_slot_stride) * elem_bytes;
        std::vector<uint8_t> pooled(pooled_bytes);
        for (std::size_t i = 0; i < pooled.size(); ++i) pooled[i] = extra_byte(tag, 0, i);
        const std::size_t pitch = view.pooled_layer_stride * elem_bytes;
        const std::size_t skip = preserve_blocks * view.head_dim * elem_bytes;
        auto* dst = reinterpret_cast<uint8_t*>(view.pooled_base) +
                    static_cast<std::size_t>(slot) * pooled_bytes;
        for (uint32_t layer = 0; layer < view.num_qsa_states; ++layer) {
            const auto offset = layer * pitch + skip;
            if (hipMemcpy(dst + offset, pooled.data() + offset, pitch - skip,
                          hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        if (shelf::state::qsa_index_has_scale(view.index_dtype) &&
            view.pooled_scales_base != nullptr) {
            const std::size_t scale_bytes =
                static_cast<std::size_t>(view.scale_slot_stride()) * sizeof(uint16_t);
            std::vector<uint8_t> scales(scale_bytes);
            for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = extra_byte(tag, 3, i);
            const std::size_t spitch = view.scale_layer_stride() * sizeof(uint16_t);
            const std::size_t sskip = preserve_blocks * sizeof(uint16_t);
            auto* sdst = reinterpret_cast<uint8_t*>(view.pooled_scales_base) +
                         static_cast<std::size_t>(slot) * scale_bytes;
            for (uint32_t layer = 0; layer < view.num_qsa_states; ++layer) {
                const auto offset = layer * spitch + sskip;
                if (hipMemcpy(sdst + offset, scales.data() + offset, spitch - sskip,
                              hipMemcpyHostToDevice) != hipSuccess) return false;
            }
        }
        const std::size_t partial_bytes =
            static_cast<std::size_t>(view.partial_slot_stride) * sizeof(bf16_t);
        std::vector<uint8_t> partial(partial_bytes);
        for (std::size_t i = 0; i < partial.size(); ++i) {
            partial[i] = extra_byte(tag, 1, i);
        }
        if (hipMemcpy(view.partial_base + static_cast<std::size_t>(slot) *
                          view.partial_slot_stride,
                      partial.data(), partial.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        std::vector<uint32_t> counts(static_cast<std::size_t>(view.count_slot_stride));
        for (std::size_t i = 0; i < counts.size(); ++i) {
            counts[i] = i % 2u == 0u ? std::min(position / view.compress_ratio, view.max_blocks)
                                     : position % view.compress_ratio;
        }
        if (hipMemcpy(view.pool_count_base + static_cast<std::size_t>(slot) *
                          view.count_slot_stride,
                      counts.data(), counts.size() * sizeof(uint32_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
    }
    if (ple != nullptr) {
        const auto view = ple->device_view();
        const std::size_t bytes =
            static_cast<std::size_t>(view.slot_stride) * sizeof(bf16_t);
        std::vector<uint8_t> data(bytes);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = extra_byte(tag, 2, i);
        if (hipMemcpy(view.base + static_cast<std::size_t>(slot) * view.slot_stride,
                      data.data(), data.size(), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
    }
    return true;
}

bool verify_extra(const shelf::state::QsaKeyStatePool* qsa,
                  const shelf::state::PleConvStatePool* ple,
                  shelf::state::SequenceSlotId slot, uint32_t tag,
                  uint32_t position, uint32_t dst_tag, hipStream_t stream) {
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    if (qsa != nullptr) {
        const auto view = qsa->device_view();
        const std::size_t elem_bytes = shelf::state::qsa_index_elem_bytes(view.index_dtype);
        const std::size_t pooled_bytes =
            static_cast<std::size_t>(view.pooled_slot_stride) * elem_bytes;
        std::vector<uint8_t> pooled(pooled_bytes);
        if (hipMemcpy(pooled.data(),
                      reinterpret_cast<const uint8_t*>(view.pooled_base) +
                          static_cast<std::size_t>(slot) * pooled_bytes,
                      pooled.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        const auto pitch = view.pooled_layer_stride * elem_bytes;
        const auto valid = std::min(position / view.compress_ratio, view.max_blocks) *
                           view.head_dim * elem_bytes;
        for (std::size_t i = 0; i < pooled.size(); ++i) {
            const uint32_t expected = i % pitch < valid ? tag : dst_tag;
            if (pooled[i] != extra_byte(expected, 0, i)) return false;
        }
        if (shelf::state::qsa_index_has_scale(view.index_dtype) &&
            view.pooled_scales_base != nullptr) {
            const std::size_t scale_bytes =
                static_cast<std::size_t>(view.scale_slot_stride()) * sizeof(uint16_t);
            std::vector<uint8_t> scales(scale_bytes);
            if (hipMemcpy(scales.data(),
                          reinterpret_cast<const uint8_t*>(view.pooled_scales_base) +
                              static_cast<std::size_t>(slot) * scale_bytes,
                          scales.size(), hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            const auto spitch = view.scale_layer_stride() * sizeof(uint16_t);
            const auto svalid = std::min(position / view.compress_ratio, view.max_blocks) *
                                sizeof(uint16_t);
            for (std::size_t i = 0; i < scales.size(); ++i) {
                const uint32_t expected = i % spitch < svalid ? tag : dst_tag;
                if (scales[i] != extra_byte(expected, 3, i)) return false;
            }
        }
        const std::size_t partial_bytes =
            static_cast<std::size_t>(view.partial_slot_stride) * sizeof(bf16_t);
        std::vector<uint8_t> partial(partial_bytes);
        if (hipMemcpy(partial.data(),
                      view.partial_base + static_cast<std::size_t>(slot) *
                          view.partial_slot_stride,
                      partial.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < partial.size(); ++i) {
            if (partial[i] != extra_byte(tag, 1, i)) return false;
        }
        std::vector<uint32_t> counts(static_cast<std::size_t>(view.count_slot_stride));
        if (hipMemcpy(counts.data(),
                      view.pool_count_base + static_cast<std::size_t>(slot) *
                          view.count_slot_stride,
                      counts.size() * sizeof(uint32_t),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            const uint32_t expected = i % 2u == 0u
                ? std::min(position / view.compress_ratio, view.max_blocks)
                : position % view.compress_ratio;
            if (counts[i] != expected) return false;
        }
    }
    if (ple != nullptr) {
        const auto view = ple->device_view();
        const std::size_t bytes =
            static_cast<std::size_t>(view.slot_stride) * sizeof(bf16_t);
        std::vector<uint8_t> data(bytes);
        if (hipMemcpy(data.data(),
                      view.base + static_cast<std::size_t>(slot) * view.slot_stride,
                      data.size(), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (data[i] != extra_byte(tag, 2, i)) return false;
        }
    }
    return true;
}

void test_qsa_ple(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 2;
    config.min_prefix_tokens = 4;
    config.capture_slots = 1u;
    auto qsa_result = shelf::state::QsaKeyStatePool::create(
        *env.arena, 12, shelf::state::QsaKeyStatePoolLayout::make(2, 8, 5, 4));
    auto ple_result = shelf::state::PleConvStatePool::create(
        *env.arena, 12, shelf::state::PleConvStatePoolLayout::make(2, 16));
    check(qsa_result.ok() && ple_result.ok(), "extra pools create");
    if (!qsa_result.ok() || !ple_result.ok()) return;
    shelf::state::QsaKeyStatePool qsa = qsa_result.release();
    shelf::state::PleConvStatePool ple = ple_result.release();

    PrefixStateBindings bindings{};
    bindings.kv = env.kv_bf16;
    bindings.gdn = env.gdn;
    bindings.qsa = &qsa;
    bindings.ple = &ple;
    bindings.model_uses_qsa = true;
    bindings.model_uses_ple_conv = true;
    bindings.needs_history_restore = true;
    auto cache_result = PrefixCache::create(*env.arena, bindings, config);
    check(cache_result.ok(), "extra cache create");
    if (!cache_result.ok()) return;
    PrefixCache cache = cache_result.release();

    GdnStatePool* cap_gdn = nullptr;
    shelf::state::QsaKeyStatePool* cap_qsa = nullptr;
    shelf::state::PleConvStatePool* cap_ple = nullptr;
    check(cache.capture_pools(0u, cap_gdn, cap_qsa, cap_ple).ok() && cap_qsa &&
          cap_qsa->device_view().pooled_base == nullptr &&
          cap_qsa->device_view().pooled_scales_base == nullptr,
          "QSA capture omits pooled keys and scales");
    const auto bytes = shelf::state::qsa_key_state_pool_bytes(config.capture_slots, qsa.layout());
    const auto plan = shelf::runtime::prefix_cache_bytes(config, env.gdn->layout(), &qsa.layout());
    check(cap_qsa && cap_qsa->reserved_bytes() == bytes.partial + bytes.counts &&
          plan.extra_state == cap_qsa->reserved_bytes(), "plan matches allocation of QSA tail");

    auto seq = make_seq(env, *env.kv_bf16);
    check(seq.has_value(), "extra seq");
    if (!seq.has_value()) return;
    check(append_tokens(*seq, 8, env.stream), "extra append");
    const std::vector<uint32_t> tokens = make_tokens(8, 50000);
    check(seed_kv(*env.kv_bf16, *seq, 61, env.stream), "extra seed kv");
    check(seed_state(*env.gdn, seq->slot, 61, env.stream), "extra seed gdn");
    check(seed_extra(&qsa, &ple, seq->slot, 61, 8u), "extra seed qsa ple");
    check(cache.save_input_boundary(*seq, tokens, 8, env.stream).ok(), "extra save");

    const PrefixHit hit = cache.lookup(tokens);
    check(hit.hit() && hit.state_position == 8, "extra hit");

    auto dst = make_seq(env, *env.kv_bf16);
    check(dst.has_value(), "extra dst");
    if (!dst.has_value()) return;
    check(seed_extra(&qsa, &ple, dst->slot, 62, 0u), "extra seed dst");
    check(cache.restore(hit.entry_id, *dst, env.stream).ok(), "extra restore");
    check(verify_kv(*env.kv_bf16, *dst, 61, env.stream), "extra restore kv");
    check(verify_state(*env.gdn, dst->slot, 61, env.stream), "extra restore gdn");
    check(verify_extra(&qsa, &ple, dst->slot, 61, 8u, 62, env.stream),
          "extra restore qsa ple");

    check(append_tokens(*dst, 4u, env.stream), "extend restored prefix");
    check(seed_extra(&qsa, &ple, dst->slot, 65, 12u), "seed second boundary");
    auto capture = cache.begin_capture(*dst, env.stream);
    check(capture.ok(), "capture QSA at page boundary inside compression block");
    if (!capture.ok()) return;
    check(append_tokens(*dst, 4u, env.stream), "advance past captured boundary");
    check(seed_extra(&qsa, &ple, dst->slot, 63, 16u, 2u), "append QSA keys and advance tail");
    const auto extension = make_tokens(16u, 50000);
    check(!cache.save_captured_boundary(capture.value(), *seq, extension, 12u, env.stream).ok(),
          "reject capture with different active slot");
    check(cache.save_captured_boundary(capture.value(), *dst, extension, 12u, env.stream).ok(),
          "save captured QSA with active pooled prefix");
    const auto old_slot = dst->slot;
    check(release_paged_sequence_state(*dst, env.stream).ok(), "release captured sequence");
    auto reused = make_seq(env, *env.kv_bf16);
    check(reused && reused->slot == old_slot, "reuse captured sequence slot");
    if (!reused) return;
    check(append_tokens(*reused, 12u, env.stream), "advance new slot owner");
    check(!cache.save_captured_boundary(capture.value(), *reused, extension, 12u, env.stream).ok(),
          "reject capture after slot generation changed");
    check(cache.cancel_capture(capture.value()).ok(), "release QSA capture");
    check(seed_extra(&qsa, &ple, reused->slot, 64, 12u), "overwrite previous owner state");
    check(release_paged_sequence_state(*reused, env.stream).ok(), "release reused slot");
    auto restored = make_seq(env, *env.kv_bf16);
    if (!restored) { check(false, "create final destination"); return; }
    check(seed_extra(&qsa, &ple, restored->slot, 64, 0u), "seed final destination");
    const auto captured = cache.lookup(extension);
    check(captured.hit() && captured.state_position == 12u, "hit captured QSA boundary");
    check(cache.restore(captured.entry_id, *restored, env.stream).ok(), "restore captured QSA");
    check(verify_extra(&qsa, &ple, restored->slot, 65, 12u, 64, env.stream),
          "restore captured tail and only completed keys in every layer");
    check(release_paged_sequence_state(*restored, env.stream).ok(), "release final destination");
    check(release_paged_sequence_state(*seq, env.stream).ok(), "extra release seq");
    dst.reset();
    seq.reset();
}

}
