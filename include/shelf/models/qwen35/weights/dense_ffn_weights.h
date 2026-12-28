#pragma once
#include <shelf/weights/matrix_weight.h>

namespace shelf {
namespace qwen35 {

struct DenseFfnWeights {
    shelf::weights::MatrixWeight gate;
    shelf::weights::MatrixWeight up;
    shelf::weights::MatrixWeight down;
};

inline bool ffn_uses_exl3_linear(const DenseFfnWeights& ffn) noexcept {
    auto is_rotated = [](shelf::weights::MatrixEncoding enc) noexcept {
        return enc == shelf::weights::MatrixEncoding::Exl3 ||
               enc == shelf::weights::MatrixEncoding::Srd;
    };
    return is_rotated(ffn.gate.encoding) ||
           is_rotated(ffn.up.encoding) ||
           is_rotated(ffn.down.encoding);
}

inline void note_ffn_exl3_linear(const DenseFfnWeights& ffn,
                                 shelf::weights::Exl3LinearShape& shape) noexcept {
    shelf::weights::note_exl3_linear(ffn.gate, shape);
    shelf::weights::note_exl3_linear(ffn.up, shape);
    shelf::weights::note_exl3_linear(ffn.down, shape);
}

}
}
