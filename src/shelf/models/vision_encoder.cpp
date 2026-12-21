#include <shelf/models/vision_encoder.h>

#include <shelf/models/muse_glimmer/vision/vision_encoder.h>
#include <shelf/models/muse_glimmer/vision/vision_weights.h>
#include <shelf/models/qwen4/vision/vision_encoder.h>
#include <shelf/models/qwen4/vision/vision_weights.h>

#include <utility>

namespace shelf::models {

struct VisionEncoderSession::Impl {
    std::unique_ptr<qwen4::vision::VisionEncoder> qwen4_encoder;
    std::unique_ptr<muse_glimmer::vision::VisionEncoder> muse_encoder;
};

VisionEncoderSession::VisionEncoderSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

VisionEncoderSession::~VisionEncoderSession() noexcept = default;

Result<VisionReservePlan> VisionEncoderSession::plan_reserve(
    const std::string& model_dir,
    uint32_t expected_out_hidden_size,
    uint32_t chunk_max_patches) {
    VisionReservePlan plan{};
    {
        auto cfg_res = qwen4::vision::detect_vision_config(model_dir, expected_out_hidden_size);
        if (!cfg_res.ok()) return cfg_res.status();
        if (cfg_res.value().has_value()) {
            const qwen4::vision::VisionConfig& cfg = *cfg_res.value();
            auto bytes_res = qwen4::vision::VisionEncoder::estimate_total_arena_bytes(
                model_dir, cfg, chunk_max_patches);
            if (!bytes_res.ok()) return bytes_res.status();

            plan.enabled = true;
            plan.uses_mrope = true;
            plan.patch_dim = cfg.patch_dim();
            plan.spatial_merge_size = cfg.spatial_merge_size;
            plan.out_hidden_size = cfg.out_hidden_size;
            plan.reserve_bytes = bytes_res.value();
            return plan;
        }
    }
    {
        auto cfg_res = muse_glimmer::vision::detect_vision_config(
            model_dir, expected_out_hidden_size);
        if (!cfg_res.ok()) return cfg_res.status();
        if (cfg_res.value().has_value()) {
            const muse_glimmer::vision::VisionConfig& cfg = *cfg_res.value();
            auto bytes_res = muse_glimmer::vision::VisionEncoder::estimate_total_arena_bytes(
                model_dir, cfg, chunk_max_patches);
            if (!bytes_res.ok()) return bytes_res.status();

            plan.enabled = true;
            plan.uses_mrope = false;
            plan.patch_dim = cfg.patch_dim();
            plan.spatial_merge_size = cfg.merge_size;
            plan.out_hidden_size = cfg.text_hidden_size;
            plan.reserve_bytes = bytes_res.value();
            return plan;
        }
    }
    return plan;
}

Result<std::unique_ptr<VisionEncoderSession>> VisionEncoderSession::create(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    uint32_t expected_out_hidden_size,
    uint32_t chunk_max_patches) {
    {
        auto cfg_res = qwen4::vision::detect_vision_config(model_dir, expected_out_hidden_size);
        if (!cfg_res.ok()) return cfg_res.status();
        if (cfg_res.value().has_value()) {
            auto enc_res = qwen4::vision::VisionEncoder::create(
                model_dir, *cfg_res.value(), arena, stream, chunk_max_patches);
            if (!enc_res.ok()) return enc_res.status();
            auto impl = std::make_unique<Impl>();
            impl->qwen4_encoder = enc_res.release();
            return std::unique_ptr<VisionEncoderSession>(
                new VisionEncoderSession(std::move(impl)));
        }
    }
    {
        auto cfg_res = muse_glimmer::vision::detect_vision_config(
            model_dir, expected_out_hidden_size);
        if (!cfg_res.ok()) return cfg_res.status();
        if (cfg_res.value().has_value()) {
            auto enc_res = muse_glimmer::vision::VisionEncoder::create(
                model_dir, *cfg_res.value(), arena, stream, chunk_max_patches);
            if (!enc_res.ok()) return enc_res.status();
            auto impl = std::make_unique<Impl>();
            impl->muse_encoder = enc_res.release();
            return std::unique_ptr<VisionEncoderSession>(
                new VisionEncoderSession(std::move(impl)));
        }
    }
    return Status::unsupported("model checkpoint has no supported vision encoder",
                               __FILE__, __LINE__);
}

bool VisionEncoderSession::uses_mrope() const noexcept {
    return impl_->qwen4_encoder != nullptr;
}

uint32_t VisionEncoderSession::patch_dim() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->config().patch_dim();
    return impl_->qwen4_encoder->config().patch_dim();
}

uint32_t VisionEncoderSession::spatial_merge_size() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->config().merge_size;
    return impl_->qwen4_encoder->config().spatial_merge_size;
}

uint32_t VisionEncoderSession::out_hidden_size() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->config().text_hidden_size;
    return impl_->qwen4_encoder->config().out_hidden_size;
}

std::size_t VisionEncoderSession::weights_arena_bytes() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->weights_arena_bytes();
    return impl_->qwen4_encoder->weights_arena_bytes();
}

std::size_t VisionEncoderSession::workspace_arena_bytes() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->workspace_arena_bytes();
    return impl_->qwen4_encoder->workspace_arena_bytes();
}

std::size_t VisionEncoderSession::total_arena_bytes() const noexcept {
    if (impl_->muse_encoder != nullptr) return impl_->muse_encoder->total_arena_bytes();
    return impl_->qwen4_encoder->total_arena_bytes();
}

Status VisionEncoderSession::encode(
    const bf16_t* pixel_values_host,
    uint32_t num_patches,
    const uint32_t* grid_thw_host,
    uint32_t num_images,
    bf16_t* out_embeds_dev,
    uint32_t out_embed_rows,
    hipStream_t stream,
    double* encode_ms_out) {
    if (impl_->muse_encoder != nullptr) {
        return impl_->muse_encoder->encode(
            pixel_values_host, num_patches, grid_thw_host, num_images,
            out_embeds_dev, out_embed_rows, stream, encode_ms_out);
    }
    return impl_->qwen4_encoder->encode(
        pixel_values_host, num_patches, grid_thw_host, num_images,
        out_embeds_dev, out_embed_rows, stream, encode_ms_out);
}

}  // namespace shelf::models
