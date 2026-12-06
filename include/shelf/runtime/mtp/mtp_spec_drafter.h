#pragma once

#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/spec/spec_drafter.h>

#include <cstdint>
#include <memory>

namespace shelf::runtime::mtp {

std::unique_ptr<::shelf::runtime::spec::ISpecDrafter> create_mtp_spec_drafter(
    const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& config,
    uint32_t normed_hidden_width,
    bool wide_hidden = false,
    MtpDrafter* existing_drafter = nullptr);

}
