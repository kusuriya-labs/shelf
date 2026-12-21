#pragma once

#include <shelf/runtime/program/program.h>
#include <shelf/weights/matrix_weight.h>

namespace shelf {
namespace models {

::shelf::runtime::WeightSlot make_weight_slot(const ::shelf::weights::MatrixWeight& w);

}
}
