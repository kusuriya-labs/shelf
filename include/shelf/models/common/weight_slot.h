#pragma once

#include <shelf/runtime/execution/weight_table.h>
#include <shelf/weights/matrix_weight.h>

namespace shelf {
namespace models {

::shelf::runtime::WeightSlot make_weight_slot(const ::shelf::weights::MatrixWeight& w);

}
}
