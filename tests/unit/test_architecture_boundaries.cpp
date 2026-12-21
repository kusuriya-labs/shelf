#include "architecture/checks.h"

int main() {
    using namespace architecture_test;
    const fs::path root(SHELF_SOURCE_ROOT);

    const std::vector<fs::path> core_dirs = {
        root / "include/shelf/runtime",
        root / "src/shelf/runtime",
    };
    for (const auto& dir : core_dirs) {
        scan_clean(dir, {"qwen35", "Qwen35", "shelf/models/qwen35", "shelf/models/qwen",
                         "qwen_hybrid", "QwenHybrid", "declared_model_type",
                         "declared_text_model_type", "hy4_flash", "shelf_hy4_",
                         "Hy4Expert", "Hy4Route", "mistral5", "shelf_mistral5_"});
    }

    const std::vector<fs::path> generic_dirs = {
        root / "include/shelf/kernels",
        root / "src/shelf/kernels",
        root / "include/shelf/inference",
        root / "src/shelf/inference",
        root / "include/shelf/models/common",
        root / "src/shelf/models/common",
    };
    for (const auto& dir : generic_dirs) {
        scan_clean(dir, {"qwen35", "Qwen35", "shelf/models/qwen",
                         "hy4_flash", "shelf_hy4_", "Hy4Expert", "Hy4Route",
                         "mistral5", "shelf_mistral5_"});
    }
    for (const auto& dir : {root / "include/shelf/inference",
                            root / "src/shelf/inference"}) {
        scan_clean(dir, {"shelf/models/", "qwen_hybrid", "QwenHybrid",
                         "declared_model_type", "declared_text_model_type"});
    }

    scan_clean(root / "include/shelf/kernels/device",
               {"qwen", "Qwen", "mistral5", "hy4", "plamo3",
                "gdn", "qsa", "ple", "gdp", "hyper_connection"});

    for (const auto& file : {root / "include/shelf/inference/state/opaque_state_pool.h",
                             root / "src/shelf/inference/state/opaque_state_pool.cpp"}) {
        scan_clean(file, {"GdnStatePool", "QsaStatePool", "QsaKeyStatePool",
                          "PleConvStatePool", "shelf/models/"});
    }

    for (const auto& dir : {root / "include/shelf/models/mistral5",
                            root / "src/shelf/models/mistral5",
                            root / "include/shelf/models/hy4_flash",
                            root / "src/shelf/models/hy4_flash",
                            root / "include/shelf/models/inkling2",
                            root / "src/shelf/models/inkling2"}) {
        scan_clean(dir, {"GdnStatePool", "QsaStatePool", "QsaKeyStatePool",
                         "PleConvStatePool"});
    }

    for (const auto& dir : {root / "src/shelf/kernels/hy4_flash",
                            root / "include/shelf/kernels/hy4_flash",
                            root / "src/shelf/kernels/mistral5",
                            root / "include/shelf/kernels/mistral5"}) {
        if (fs::exists(dir)) fail(dir.string() + " must be model-local");
        else ++context.passed;
    }

    const std::vector<fs::path> weights_dirs = {
        root / "include/shelf/weights",
        root / "src/shelf/weights",
    };
    for (const auto& dir : weights_dirs) {
        scan_clean(dir, {"qwen35", "Qwen35", "shelf/models/"});
    }

    const std::vector<fs::path> format_dirs = {
        root / "include/shelf/quantization/manifest",
        root / "include/shelf/quantization/bundle",
        root / "include/shelf/quantization/codec",
        root / "include/shelf/quantization/ngram",
        root / "src/shelf/quantization/manifest",
        root / "src/shelf/quantization/bundle",
        root / "src/shelf/quantization/codec",
        root / "src/shelf/quantization/ngram",
        root / "include/shelf/quantization/quant_format.h",
        root / "include/shelf/quantization/quant_spec.h",
        root / "include/shelf/quantization/payload_descriptor.h",
        root / "include/shelf/quantization/quant_contract.h",
        root / "include/shelf/quantization/quantization_types.h",
        root / "include/shelf/quantization/quantized_compute_view.h",
        root / "include/shelf/core",
        root / "src/shelf/core",
        root / "include/shelf/io",
        root / "src/shelf/io",
    };
    for (const auto& dir : format_dirs) {
        scan_clean(dir, {"shelf/models/"});
    }

    const std::vector<fs::path> model_dirs = {
        root / "include/shelf/models/qwen35/model",
        root / "src/shelf/models/qwen35/model",
        root / "include/shelf/models/qwen35/weights",
        root / "src/shelf/models/qwen35/weights",
    };
    for (const auto& dir : model_dirs) {
        scan_clean(dir, {"models/qwen35/runtime", "ContinuousBatcher", "LocalRuntime",
                         "create_executor_from_plan(", "plan_executor(",
                         "SequenceSlotPool::create", "GdnStatePool::create",
                         "PagedKVPool::create"});
    }

    // The dense family uses models/common/qwen_hybrid for the shared backbone.
    const std::vector<fs::path> qwen35_dirs = {
        root / "include/shelf/models/qwen35",
        root / "src/shelf/models/qwen35",
    };
    // A family keeps no runtime/ directory: the Definition producer lives in model/ and the
    // rank / stage loaders in weights/. None of them owns an Executor or a state pool.
    for (const auto& dir : {root / "include/shelf/models/qwen4",
                            root / "src/shelf/models/qwen4",
                            root / "include/shelf/models/qwen35"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"qwen4/runtime/",
                                       "qwen4moe/runtime/", "SequenceSlotPool::create",
                                       "GdnStatePool::create", "PagedKVPool::create",
                                       "create_executor_from_plan(", "LocalRuntime"}) {
                if (contains(code, needle)) {
                    fail(file.string() + " uses " + needle);
                }
            }
            ++context.passed;
        }
    }

    // The Qwen4 logical checkpoint schema has a single source in qwen4/weights. Each
    // checkpoint adapter keeps only its encoding-specific plane.
    for (const auto& dir : {root / "src/shelf/models/qwen4/exp",
                            root / "src/shelf/models/qwen4/moe"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"std::string layer_prefix(",
                                       "std::vector<std::string> hyper_names(",
                                       "std::vector<std::string> attention_names(",
                                       "std::vector<std::string> moe_names(",
                                       "std::vector<std::string> ple_names(",
                                       "std::vector<std::string> mtp_names(",
                                       "Status load_qwen4_matrix(",
                                       "Status load_qwen4_small(",
                                       "Status load_qwen4_hyper(",
                                       "Status load_qwen4_attention(",
                                       "Status load_qwen4_ple(",
                                       "Status load_qwen4_embedding(",
                                       "Status load_qwen4_lm_head(",
                                       "Status load_qwen4_layer_body(",
                                       "Result<Qwen4RankReader> open_qwen4_rank_reader(",
                                       "gpu::Tensor qwen4_alloc_u8(",
                                       "gpu::Tensor qwen4_alloc_u16(",
                                       "gpu::Tensor qwen4_alloc_i32(",
                                       "gpu::Tensor qwen4_alloc_f32(",
                                       "Status qwen4_copy_async(",
                                       "Status qwen4_copy_from_staging("}) {
                if (contains(code, needle)) {
                    fail(file.string() + " duplicates the logical schema: " + needle);
                }
            }
            ++context.passed;
        }
    }

    for (const auto& dir : {root / "include/shelf/models/common",
                            root / "src/shelf/models/common"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"qwen", "Qwen", "ple_", "qsa_",
                                       "hyper_connection", "gdn_"}) {
                if (contains(code, needle)) {
                    fail(file.string() + " uses forbidden " + needle);
                }
            }
            ++context.passed;
        }
    }

    for (const auto& path : {
             root / "include/shelf/models/model_descriptor.h",
             root / "include/shelf/models/loaded_model.h",
             root / "include/shelf/models/tp_rank_model.h",
             root / "include/shelf/models/model_policy.h",
             root / "src/shelf/engine"}) {
        scan_clean(path, {"QwenHybridConfig", "hybrid_config("});
    }

    check_cmake_target_edges(root);
    check_no_orphan_model_sources(root);
    check_single_local_construction(root);
    check_family_definition_only(root);
    check_compute_app_boundaries(root);
    check_engine_boundaries(root);

    check_correctness_location(root);
    check_correctness_layout(root);
    check_no_server_deps(root);

    check_family_target_graph(root);
    check_family_include_graph(root);
    check_no_duplicate_sources(root);
    check_removed_family_surfaces(root);
    check_all_test_sources_registered(root);

    for (const auto& dir : {root / "src/shelf/models/qwen35",
                            root / "src/shelf/models/qwen4",
                            root / "src/shelf/models/plamo3",
                            root / "src/shelf/models/hunyuan_dense"}) {
        scan_clean(dir, {"preshuffle_fp8_native", "preshuffle_mxfp4_native",
                         "exl3_tiles_to_nmajor", "\".trellis\"",
                         "\".weight_scale_inv\"", "\".int8_w32\"", "\".mxfp4\""});
    }
    scan_clean(root / "src/apps/compute/compute_cli.cpp", {"setenv("});
    scan_clean(root / "include/shelf/models/loaded_model.h", {"inkling2"});
    scan_clean(root / "src/shelf/models/loaded_model.cpp", {"inkling2"});
    scan_clean(root / "src/shelf/models/private_target_weights.cpp",
               {"synthesize_hf_quantized_source"});
    scan_clean(root / "src/shelf/models/model_policy.cpp",
               {"ModelClass::Plamo3", "ModelClass::HunyuanDense"});
    scan_clean(root / "src/shelf/runtime/prefix_cache.cpp",
               {"gdn_slot_to_host", "qsa_slot_to_host", "ple_slot_to_host",
                "gdn_slot_from_host", "qsa_slot_from_host", "ple_slot_from_host"});
    scan_clean(root / "include/shelf/runtime/executor.h",
               {"plamo_megakernel", "qwen4_35b_megakernel",
                "hunyuan_decode_fusion", "plamo_hip_graph"});
    scan_clean(root / "src/shelf/runtime/executor.hip",
               {"qwen4_35b_megakernel", "plamo3_megakernel"});
    scan_clean(root / "src/shelf/inference/execution/selectors/linear_selector.cpp",
               {"kLinearShapeRules"});
    scan_clean(root / "src/shelf/inference/execution/selectors/paged_attention_selector.cpp",
               {"kPagedAttentionRules"});
    scan_clean(root / "src/shelf/inference/execution/optimized_dispatch.hip",
               {"hunyuan_decode.h", "try_hunyuan_decode"});
    scan_clean(root / "include/shelf/inference/execution",
               {"plamo3_megakernel", "qwen4_35b_megakernel", "hunyuan_decode"});
    scan_clean(root / "src/shelf/inference/execution",
               {"plamo3_megakernel", "qwen4_35b_megakernel", "hunyuan_decode"});
    scan_clean(root / "src/shelf/engine/compute_session.hip",
               {"declared_model_type"});
    scan_clean(root / "src/shelf/runtime/mtp/mtp_drafter.cpp",
               {"allocate_qsa_history", "allocate_ple_conv_history",
                "restore_rank_qsa", "restore_rank_ple"});
    for (const auto& file : {root / "include/shelf/components/sampling/logit_processor.h",
                             root / "src/shelf/components/sampling/logit_processor.cpp"}) {
        scan_clean(file, {"ScheduledRequest", "ScheduledBatch", "Executor",
                          "ContinuousBatcher", "shelf/models/"});
    }
    for (const auto& file : {root / "include/shelf/components/prefix/paged_radix_pool.h",
                             root / "src/shelf/components/prefix/paged_radix_pool.cpp"}) {
        scan_clean(file, {"PagedKVPool", "GpuArena", "hipStream_t", "Executor",
                          "ContinuousBatcher", "shelf/models/"});
    }
    for (const auto& dir : {root / "include/shelf/components/gpu_mcu",
                            root / "src/shelf/components/gpu_mcu"}) {
        scan_clean(dir, {"qwen4", "Qwen4", "qwen4_35b", "shelf/kernels/fused/qwen4",
                         "mistral5", "hy4_flash"});
    }
    {
        const std::string substrate_cmake = read_file(root / "cmake/gpu_mcu/substrate.cmake");
        for (const char* needle : {"qwen4", "Qwen4", "qwen4_35b",
                                   "shelf/kernels/fused/qwen4", "mistral5", "hy4_flash"}) {
            if (contains(substrate_cmake, needle)) {
                fail(std::string("cmake/gpu_mcu/substrate.cmake references ") + needle);
            } else {
                ++context.passed;
            }
        }
    }
    {
        const std::string cmake_text = read_file(root / "cmake/targets.cmake");
        const size_t pos = cmake_text.find("add_library(shelf_inference_execution");
        const size_t end = pos == std::string::npos ? std::string::npos
                                                    : cmake_text.find(")", pos);
        if (pos == std::string::npos || end == std::string::npos) {
            fail("cmake/targets.cmake missing shelf_inference_execution block");
        } else {
            const std::string block = cmake_text.substr(pos, end - pos);
            if (contains(block, "src/shelf/models/")) {
                fail("shelf_inference_execution compiles model-layer sources");
            } else {
                ++context.passed;
            }
        }
    }

    for (const auto& removed : {
             root / "include/shelf/runtime/execution_types.h",
             root / "include/shelf/runtime/scheduling_types.h",
             root / "include/shelf/runtime/state_types.h",
             root / "include/shelf/runtime/selector_types.h",
             root / "include/shelf/runtime/parallel",
             root / "src/shelf/runtime/parallel",
             root / "include/shelf/runtime/gpu_mcu",
             root / "src/shelf/runtime/gpu_mcu",
             root / "include/shelf/engine/inference_backend.h",
             root / "include/shelf/engine/inkling2_generation.h",
             root / "src/shelf/engine/inkling2_generation.cpp",
             root / "include/shelf/kernels/fused/qwen4_35b",
             root / "src/shelf/kernels/fused/qwen4_35b",
             root / "include/shelf/kernels/fused/qwen4_flashnext",
             root / "src/shelf/kernels/fused/qwen4_flashnext",
             root / "include/shelf/kernels/fused/plamo3",
             root / "src/shelf/kernels/fused/plamo3",
             root / "include/shelf/kernels/fused/hunyuan_dense",
             root / "src/shelf/kernels/fused/hunyuan_dense",
             root / "include/shelf/kernels/optimized/gdn",
             root / "src/shelf/kernels/optimized/gdn",
             root / "include/shelf/models/model_weights_factory.h",
             root / "src/shelf/models/model_weights_factory.cpp",
             root / "include/shelf/runtime/mtp/mtp_spec_drafter.h",
             root / "src/shelf/runtime/mtp/mtp_spec_drafter.cpp",
             root / "src/shelf/engine/inference_backend.cpp",
             root / "include/shelf/models/hy4_flash/backend.h",
             root / "src/shelf/models/hy4_flash/backend.cpp",
             root / "include/shelf/components/gpu_mcu/workers/moe_exl3_abi.h",
             root / "include/shelf/runtime/ple_prefetch_worker.h",
             root / "include/shelf/runtime/clef_types.h",
             root / "include/shelf/inference/execution/mcu_moe_dispatch.h",
             root / "src/shelf/inference/execution/mcu_moe_dispatch.hip",
             root / "include/shelf/kernels/model_dispatch_state.h",
             root / "include/shelf/runtime/graph",
             root / "src/shelf/runtime/graph",
             root / "include/shelf/runtime/program",
             root / "src/shelf/runtime/program",
             root / "include/shelf/inference/execution/program_executor.h",
             root / "src/shelf/inference/execution/program_executor.hip",
             root / "include/shelf/runtime/staging_layout.h",
             root / "include/shelf/models/common/emitter.h",
             root / "include/shelf/runtime/graph/value_type.h",
             root / "include/shelf/runtime/graph/grouped_row_shape.h",
             root / "include/shelf/inference/state/gdn_state.h",
             root / "include/shelf/models/common/qwen_backbone",
             root / "src/shelf/models/common/qwen_backbone",
             root / "include/shelf/models/common/qwen_hybrid",
             root / "src/shelf/models/common/qwen_hybrid",
             root / "include/shelf/runtime/inference_backend.h",
             root / "include/shelf/models/backend_factory.h",
             root / "src/shelf/models/inkling2/backend.cpp",
             root / "src/apps/compute/inkling2_compute.cpp",
             root / "include/shelf/models/hy4_flash/exec/tp_team.h",
             root / "include/shelf/models/hy4_flash/state/sync.h",
             root / "src/shelf/models/mistral5/state/tp_team.hip"}) {
        if (fs::exists(removed)) {
            fail(removed.string() + " is a removed legacy path");
        } else {
            ++context.passed;
        }
    }
    scan_clean(root / "src/apps/compute/main.hip",
               {"shelf/models/hy4_flash", "shelf/models/mistral5",
                "shelf/models/inkling2", "shelf/models/backend_factory.h"});
    for (const auto& dir : {root / "include/shelf/runtime",
                            root / "src/shelf/runtime"}) {
        scan_clean(dir, {"ple_prefetch_worker", "clef_types"});
    }
    scan_clean(root / "include/shelf/components/gpu_mcu/workers/moe_worker_abi.h",
               {"kernels/arch/", "hyper_connection", "qsa", "Qsa", "ple", "Ple"});
    for (const auto& dir : {root / "include/shelf/engine",
                            root / "src/shelf/engine"}) {
        scan_clean(dir, {"inkling2", "mistral5"});
    }

    return context.finish("test_architecture_boundaries");
}
