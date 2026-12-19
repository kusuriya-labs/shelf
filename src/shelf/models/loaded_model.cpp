#include <shelf/models/loaded_model.h>

#include <shelf/models/tp_rank_model.h>

#include <utility>

namespace shelf::models {

namespace {

shelf::runtime::mtp::MtpDrafterConfig mtp_reserve_options(
    const IModelInstance& instance, const shelf::runtime::mtp::MtpDrafterConfig& options) {
    auto out = options;
    bool qsa_ple = false;
    const auto specs = instance.state_specs(options.max_seq_len == 0u ? 1u : options.max_seq_len);
    for (const auto& spec : specs) {
        if (spec.state_id == state::kStateIdQsaKey || spec.state_id == state::kStateIdPleConv) {
            qsa_ple = true;
            break;
        }
    }
    if (!shelf::runtime::mtp::mtp_fused_verify_enabled_for_target(qsa_ple))
        out.serial_verify = true;
    return out;
}

}

Result<LoadedModel> LoadedModel::load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    auto inst = load_model_instance(config, arena, nullptr, stream);
    if (!inst.ok()) return inst.status();
    return from_instance(inst.release());
}

Result<LoadedModel> LoadedModel::load(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    bool verify_payload_crc,
    bool load_mtp) {
    ModelLoadConfig config;
    config.model_dir = model_dir;
    config.verify_payload_crc = verify_payload_crc;
    config.load_embedded_drafter = load_mtp;
    return load(config, arena, stream);
}

LoadedModel LoadedModel::from_instance(std::unique_ptr<IModelInstance> instance) {
    LoadedModel out;
    out.instance_ = std::move(instance);
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen35::Qwen35Model& model) {
    return from_instance(borrow_model_instance(model));
}

LoadedModel LoadedModel::borrow(const shelf::qwen4::exp::Qwen4ExpModel& model) {
    return from_instance(borrow_model_instance(model));
}

LoadedModel LoadedModel::borrow(const shelf::qwen4::moe::Qwen4MoeModel& model) {
    return from_instance(borrow_model_instance(model));
}

LoadedModel LoadedModel::borrow_rank_model(const TpRankModel& model) {
    if (const auto* q4m = model.qwen4moe_model()) return borrow(*q4m);
    if (const auto* q4 = model.qwen4exp_model()) return borrow(*q4);
    return borrow(*model.dense_model());
}

Status LoadedModel::load_looped_adapter(
    const std::string& adapter_path,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    return instance_->load_looped_adapter(adapter_path, model_dir, loop_depth, arena, stream);
}

float LoadedModel::resolve_loop_cd_alpha(
    std::uint32_t loop_depth,
    shelf::runtime::LoopGateMode gate,
    float requested_alpha) const noexcept {
    return instance_->resolve_loop_cd_alpha(loop_depth, gate, requested_alpha);
}

std::uint32_t LoadedModel::effective_attention_layers(
    std::uint32_t loop_depth) const noexcept {
    return instance_->effective_attention_layers(loop_depth);
}

std::uint32_t LoadedModel::effective_gdn_layers(std::uint32_t loop_depth) const noexcept {
    return instance_->effective_gdn_layers(loop_depth);
}

shelf::weights::Exl3LinearShape LoadedModel::exl3_linear_shape() const {
    return instance_->exl3_linear_shape();
}

std::uint64_t LoadedModel::host_pinned_bytes() const noexcept {
    return instance_->memory_report().host_pinned_embedding_bytes;
}

HostMemoryBytes LoadedModel::host_memory_bytes() const noexcept {
    const ModelMemoryReport report = instance_->memory_report();
    HostMemoryBytes out;
    out.embedding = report.host_pinned_embedding_bytes;
    out.ple_table = report.host_pinned_table_bytes;
    out.offload_experts = report.host_offload_expert_bytes;
    return out;
}

std::size_t LoadedModel::prefix_capture_state_bytes(std::size_t, std::size_t) const {
    return 0u;
}

Result<shelf::runtime::ModelDefinition> LoadedModel::build_model_definition(
    const shelf::runtime::ExecutorConfig& config) const {
    return instance_->build_model_definition(config);
}

bool LoadedModel::has_mtp_block() const noexcept {
    return instance_->has_mtp_block();
}

std::uint32_t LoadedModel::mtp_token_hidden_width() const noexcept {
    return instance_->mtp_token_hidden_width();
}

Result<shelf::runtime::mtp::MtpDrafterInput> LoadedModel::mtp_drafter_input(
    const shelf::runtime::mtp::MtpDrafterConfig& options,
    const shelf::weights::MatrixWeight* lm_head_override) const {
    return instance_->mtp_drafter_input(options, lm_head_override);
}

std::size_t LoadedModel::mtp_drafter_reserve_bytes(
    const shelf::runtime::mtp::MtpDrafterConfig& options) const {
    return instance_->mtp_drafter_reserve_bytes(mtp_reserve_options(*instance_, options));
}

std::size_t LoadedModel::mtp_spec_batch_reserve_bytes(
    const shelf::runtime::mtp::MtpDrafterConfig& options,
    std::size_t max_requests) const {
    return instance_->mtp_spec_batch_reserve_bytes(
        mtp_reserve_options(*instance_, options), max_requests);
}

}
