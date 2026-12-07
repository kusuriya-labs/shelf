#pragma once

#include <shelf/inference/state/gdn_state_pool.h>

namespace shelf::runtime {

inline std::size_t gdn_checkpoint_packed_bytes(const state::GdnStatePoolDeviceView& view) noexcept {
    if (!view.head_v || !view.num_gdn_states) return 0;
    return view.recurrent_slot_stride + view.recurrent_slot_stride / view.head_v * sizeof(float);
}

Status transfer_gdn_checkpoint(const state::GdnStatePoolDeviceView& view,
                               state::SequenceSlotId slot, std::byte* host,
                               hipMemcpyKind direction, hipStream_t stream,
                               void* staging = nullptr);

}
