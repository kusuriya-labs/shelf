#pragma once

#include <shelf/core/memory/tensor.h>

#include <type_traits>

namespace shelf::state {

using GdnStateScalar = float;

struct GDNState {
    gpu::Tensor conv_state;
    gpu::Tensor recurrent_state;
};

static_assert(std::is_trivially_copyable_v<GDNState>);

}
