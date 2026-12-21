#include "checks.h"

namespace architecture_test {

// The libraries one CMake target links, as written in cmake/targets.cmake. The marker ends
std::vector<std::string> linked_targets(const std::string& text, const std::string& target) {
    std::vector<std::string> out;
    const std::string marker = "target_link_libraries(" + target + " ";
    std::size_t pos = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        const std::size_t begin = pos + marker.size();
        const std::size_t end = text.find(')', begin);
        if (end == std::string::npos) break;
        std::string token;
        for (std::size_t i = begin; i < end; ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (std::isspace(c) || c == ';') {
                if (!token.empty()) {
                    out.push_back(token);
                    token.clear();
                }
            } else {
                token.push_back(static_cast<char>(c));
            }
        }
        if (!token.empty()) out.push_back(token);
        pos = end;
    }
    return out;
}

void check_cmake_target_edges(const fs::path& root) {
    const std::string text = read_file(root / "cmake/targets.cmake");
    if (text.empty()) {
        fail("cmake/targets.cmake could not be read");
        return;
    }

    struct EdgeRule {
        const char* target;
        const char* forbidden;
    };
    const std::vector<EdgeRule> forbidden_edges = {
        {"shelf_qwen35", "shelf_qwen4"},
        {"shelf_qwen4", "shelf_qwen35"},
        {"shelf_weights", "shelf_qwen35"},
        {"shelf_runtime", "shelf_qwen35"},
        {"shelf_engine", "shelf_qwen35"},
        {"shelf_engine", "shelf_qwen35_runtime"},
        {"shelf_engine", "shelf_qwen4"},
        {"shelf_engine", "shelf_plamo3"},
        {"shelf_engine", "shelf_hunyuan_dense"},
        {"shelf_mtp", "shelf_qwen35"},
        {"shelf_mtp", "shelf_qwen35_runtime"},
        {"shelf_mtp", "shelf_qwen4"},
        {"shelf_mtp", "shelf_plamo3"},
        {"shelf_mtp", "shelf_hunyuan_dense"},
        {"shelf_mtp", "shelf_qwen_hybrid"},
        {"shelf_mtp", "shelf_qwen_backbone"},
        {"shelf_mtp", "shelf_dflash2"},
        {"shelf_runtime", "shelf_qwen_hybrid"},
        {"shelf_inference_execution", "shelf_qwen_hybrid"},
        {"shelf_inference_state", "shelf_qwen_hybrid"},
        {"shelf_moe", "shelf_qwen35"},
        {"shelf_moe", "shelf_qwen4"},
        {"shelf_model_common", "shelf_qwen35"},
        {"shelf_model_common", "shelf_qwen35_runtime"},
        {"shelf_model_common", "shelf_qwen4"},
        {"shelf_model_common", "shelf_qwen_backbone"},
        {"shelf_model_common", "shelf_qwen_hybrid"},
        {"shelf_model_common", "shelf_models"},
        {"shelf_model_common", "shelf_engine"},
        {"shelf_runtime", "shelf_qwen_backbone"},
        {"shelf_inference_state", "shelf_qwen_backbone"},
        {"shelf_inference_scheduling", "shelf_qwen_backbone"},
        {"shelf_inference_execution", "shelf_qwen_backbone"},
        {"shelf_weights", "shelf_qwen_backbone"},
        {"shelf_io", "shelf_qwen_backbone"},
        {"shelf_logit_processors", "shelf_runtime"},
        {"shelf_logit_processors", "shelf_qwen35"},
        {"shelf_logit_processors", "shelf_qwen4"},
        {"shelf_logit_processors", "shelf_mistral5_model"},
        {"shelf_logit_processors", "shelf_hy4_model"},
        {"shelf_prefix_radix", "shelf_runtime"},
        {"shelf_prefix_radix", "shelf_inference_state"},
        {"shelf_prefix_radix", "shelf_qwen35"},
        {"shelf_prefix_radix", "shelf_qwen4"},
        {"shelf_prefix_radix", "shelf_mistral5_model"},
        {"shelf_prefix_radix", "shelf_hy4_model"},
        {"shelf_tp_host", "shelf_runtime"},
        {"shelf_tp_host", "shelf_qwen35"},
        {"shelf_tp_host", "shelf_qwen4"},
        {"shelf_tp_host", "shelf_mistral5_model"},
        {"shelf_tp_host", "shelf_hy4_model"},
        {"shelf_quant_io", "shelf_runtime"},
        {"shelf_quant_io", "shelf_qwen35"},
        {"shelf_quant_io", "shelf_qwen4"},
        {"shelf_quant_io", "shelf_mistral5_model"},
        {"shelf_quant_io", "shelf_hy4_model"},
        {"shelf_kernels_device", "shelf_runtime"},
        {"shelf_kernels_device", "shelf_inference_state"},
        {"shelf_kernels_device", "shelf_inference_execution"},
        {"shelf_kernels_device", "shelf_models"},
        {"shelf_kernels_device", "shelf_qwen35"},
        {"shelf_kernels_device", "shelf_qwen4"},
        {"shelf_kernels_device", "shelf_mistral5_model"},
        {"shelf_kernels_device", "shelf_hy4_model"},
        {"shelf_opaque_state", "shelf_runtime"},
        {"shelf_opaque_state", "shelf_models"},
        {"shelf_opaque_state", "shelf_kernels_optimized"},
        {"shelf_opaque_state", "shelf_kernels_fused"},
        {"shelf_opaque_state", "shelf_kernels_arch"},
        {"shelf_engine_core", "shelf_runtime"},
        {"shelf_engine_core", "shelf_models"},
        {"shelf_engine_core", "shelf_qwen35"},
        {"shelf_engine_core", "shelf_qwen4"},
        {"shelf_engine_core", "shelf_mistral5_model"},
        {"shelf_engine_core", "shelf_hy4_model"},
        {"shelf_kernels_optimized", "shelf_runtime"},
        {"shelf_kernels_optimized", "shelf_inference_state"},
        {"shelf_kernels_fused", "shelf_runtime"},
        {"shelf_kernels_fused", "shelf_inference_state"},
        {"shelf_kernels_arch", "shelf_runtime"},
        {"shelf_kernels_arch", "shelf_inference_state"},
        {"shelf_mistral5_model", "shelf_kernels_arch"},
        {"shelf_hy4_model", "shelf_kernels_arch"},
    };
    for (const auto& rule : forbidden_edges) {
        const std::vector<std::string> links = linked_targets(text, rule.target);
        if (links.empty()) {
            fail(std::string("no target_link_libraries clause for ") + rule.target);
            continue;
        }
        for (const auto& lib : links) {
            if (lib == rule.forbidden) {
                fail(std::string(rule.target) + " links " + rule.forbidden);
            }
        }
        ++context.passed;
    }

    for (const char* removed_target : {"shelf_qwen_backbone", "shelf_qwen_hybrid"}) {
        if (contains(text, removed_target)) {
            fail(std::string("cmake/targets.cmake still defines or references ") + removed_target);
        } else {
            ++context.passed;
        }
    }

    for (const char* source : {
             "src/shelf/models/common/model_identity.cpp",
             "src/shelf/models/common/rope_profile.cpp",
             "src/shelf/models/common/weight_slot.cpp",
             "src/shelf/models/common/looped_adapter_io.cpp",
             "src/shelf/models/common/tensor_partition.cpp",
             "src/shelf/models/qwen4/hyper_connection/lowering.cpp",
             "src/shelf/models/qwen4/ple/lowering.cpp",
             "src/shelf/models/qwen4/ple/table.cpp",
             "src/shelf/models/qwen4/ple/input.cpp",
         }) {
        std::size_t occurrences = 0;
        std::size_t pos = 0;
        while ((pos = text.find(source, pos)) != std::string::npos) {
            ++occurrences;
            pos += 1;
        }
        if (occurrences != 1u) {
            fail(std::string(source) + " is registered " + std::to_string(occurrences) +
                 " times");
        } else {
            ++context.passed;
        }
    }

    // The compute application depends on the engine, not on a family or on shelf::models
    // directly. The aggregate target is not enough: it would silently propagate every
    // family library.
    const std::string apps = read_file(root / "cmake/apps.cmake");
    if (apps.empty()) {
        fail("cmake/apps.cmake could not be read");
        return;
    }
    bool engine_link = false;
    const std::vector<std::string> app_links = linked_targets(apps, "shelf-compute");
    for (const auto& lib : app_links) {
        if (lib == "shelf_engine") engine_link = true;
        if (lib == "shelf" || lib == "shelf_models" || lib == "shelf_qwen35" ||
            lib == "shelf_qwen4" || lib == "shelf_plamo3" ||
            lib == "shelf_hunyuan_dense") {
            fail("shelf-compute links " + lib + " directly");
        }
    }
    if (!engine_link) fail("shelf-compute does not link shelf_engine");
    else ++context.passed;
}

std::map<std::string, std::vector<std::string>> target_link_graph(const std::string& text) {
    std::map<std::string, std::vector<std::string>> graph;
    const std::string marker = "target_link_libraries(";
    std::size_t pos = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        std::size_t i = pos + marker.size();
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        const std::size_t name_begin = i;
        while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i])) &&
               text[i] != ')') {
            ++i;
        }
        const std::string target = text.substr(name_begin, i - name_begin);
        const std::size_t end = text.find(')', i);
        if (end == std::string::npos) break;
        const std::string body = text.substr(i, end - i);
        std::vector<std::string> libs;
        std::string token;
        for (const char c : body) {
            if (std::isspace(static_cast<unsigned char>(c)) || c == ';') {
                if (!token.empty()) {
                    libs.push_back(token);
                    token.clear();
                }
            } else {
                token.push_back(c);
            }
        }
        if (!token.empty()) libs.push_back(token);
        std::vector<std::string> cleaned;
        for (const auto& lib : libs) {
            if (lib == "PUBLIC" || lib == "PRIVATE" || lib == "INTERFACE" ||
                lib == "debug" || lib == "optimized") {
                continue;
            }
            if (lib.find("${") != std::string::npos) continue;
            cleaned.push_back(lib);
        }
        graph[target] = cleaned;
        pos = end;
    }
    return graph;
}

bool target_reaches(const std::map<std::string, std::vector<std::string>>& graph,
                    const std::string& from, const std::string& to,
                    std::set<std::string>& seen) {
    if (from == to) return true;
    if (!seen.insert(from).second) return false;
    const auto it = graph.find(from);
    if (it == graph.end()) return false;
    for (const auto& next : it->second) {
        if (target_reaches(graph, next, to, seen)) return true;
    }
    return false;
}

bool target_reaches(const std::map<std::string, std::vector<std::string>>& graph,
                    const std::string& from, const std::string& to) {
    std::set<std::string> seen;
    return target_reaches(graph, from, to, seen);
}

void check_family_target_graph(const fs::path& root) {
    const std::string text = read_file(root / "cmake/targets.cmake");
    if (text.empty()) {
        fail("cmake/targets.cmake could not be read");
        return;
    }
    const auto graph = target_link_graph(text);
    const std::vector<std::string> families = {
        "shelf_qwen35", "shelf_qwen4", "shelf_plamo3", "shelf_hunyuan_dense",
    };
    // Families are siblings: no family reaches another, directly or through a target.
    for (const auto& a : families) {
        for (const auto& b : families) {
            if (a == b) continue;
            if (target_reaches(graph, a, b)) {
                fail(a + " links (directly or transitively) " + b);
            } else {
                ++context.passed;
            }
        }
    }
    for (const char* layer : {
             "shelf_runtime", "shelf_weights", "shelf_io",
             "shelf_model_common", "shelf_moe", "shelf_mtp",
             "shelf_inference_state", "shelf_inference_execution",
             "shelf_inference_scheduling", "shelf_kernels_optimized"}) {
        for (const auto& family : families) {
            if (target_reaches(graph, layer, family)) {
                fail(std::string(layer) + " links (directly or transitively) " + family);
            } else {
                ++context.passed;
            }
        }
    }
    for (const auto& family : {std::string("shelf_qwen35"), std::string("shelf_qwen4")}) {
        if (!target_reaches(graph, "shelf_models", family)) {
            fail("shelf_models does not reach " + family);
        } else {
            ++context.passed;
        }
    }
    for (const auto& family : {std::string("shelf_qwen35"), std::string("shelf_qwen4")}) {
        if (!target_reaches(graph, family, "shelf_model_common")) {
            fail(family + " does not reach shelf_model_common");
        } else {
            ++context.passed;
        }
    }
    // The engine may reach families only through shelf_models.
    if (target_reaches(graph, "shelf_engine", "shelf_qwen35") ||
        target_reaches(graph, "shelf_engine", "shelf_qwen4")) {
        bool via_models = false;
        for (const auto& lib : graph.at("shelf_engine")) {
            if (lib == "shelf_models") via_models = true;
        }
        if (!via_models) {
            fail("shelf_engine reaches a family without shelf_models");
        } else {
            ++context.passed;
        }
    } else {
        ++context.passed;
    }
    for (const char* kernel_target : {"shelf_kernels_optimized", "shelf_kernels_fused",
                                      "shelf_kernels_arch"}) {
        for (const char* forbidden_upper : {"shelf_runtime", "shelf_inference_state"}) {
            if (target_reaches(graph, kernel_target, forbidden_upper)) {
                fail(std::string(kernel_target) + " links (directly or transitively) " +
                     forbidden_upper);
            } else {
                ++context.passed;
            }
        }
    }
    for (const char* standalone_model : {"shelf_mistral5_model", "shelf_hy4_model"}) {
        for (const char* forbidden_dep : {"shelf_kernels_arch", "shelf_runtime",
                                          "shelf_inference_state"}) {
            if (target_reaches(graph, standalone_model, forbidden_dep)) {
                fail(std::string(standalone_model) + " links (directly or transitively) " +
                     forbidden_dep);
            } else {
                ++context.passed;
            }
        }
    }
}

void check_no_duplicate_sources(const fs::path& root) {
    const std::string text = read_file(root / "cmake/targets.cmake");
    if (text.empty()) {
        fail("cmake/targets.cmake could not be read");
        return;
    }
    std::map<std::string, int> registrations;
    const std::function<void(std::size_t, std::size_t)> record =
        [&](std::size_t begin, std::size_t end) {
            const std::string body = text.substr(begin, end - begin);
            std::size_t i = 0;
            while (i < body.size()) {
                while (i < body.size() &&
                       std::isspace(static_cast<unsigned char>(body[i]))) {
                    ++i;
                }
                const std::size_t start = i;
                while (i < body.size() &&
                       !std::isspace(static_cast<unsigned char>(body[i])) &&
                       body[i] != ')' && body[i] != ';') {
                    ++i;
                }
                const std::string token = body.substr(start, i - start);
                if (token.rfind("src/shelf/models/", 0) == 0) ++registrations[token];
            }
        };
    // Only source lists count: `set_source_files_properties` names a file to add a
    // compile definition, it does not register a second compilation unit.
    for (const std::string marker : {std::string("add_library("), std::string("\nset(")}) {
        std::size_t pos = 0;
        while ((pos = text.find(marker, pos)) != std::string::npos) {
            const std::size_t end = text.find(')', pos);
            if (end == std::string::npos) break;
            record(pos + marker.size(), end);
            pos = end;
        }
    }
    for (const auto& entry : registrations) {
        if (entry.second > 1) {
            fail(entry.first + " is registered by " + std::to_string(entry.second) +
                 " source lists");
        } else {
            ++context.passed;
        }
    }
}

}
