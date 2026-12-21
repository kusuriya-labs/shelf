#pragma once

#include <cstdint>

namespace shelf::runtime {

enum class ProgramStatus : uint32_t {
    COMPLETE = 0,
    INVALID_PROGRAM = 1,
    INVALID_OPCODE = 2,
    INVALID_BINDING = 3,
    DISPATCH_FAILED = 4,
    UNSUPPORTED_P2P = 5,
    NUMERIC_ERROR = 6,
};

}
