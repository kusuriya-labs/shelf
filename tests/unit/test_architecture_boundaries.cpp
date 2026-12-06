#include <cstdio>
#include <cctype>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifndef SHELF_SOURCE_ROOT
#error "SHELF_SOURCE_ROOT must be defined"
#endif

namespace fs = std::filesystem;

namespace {

int passed = 0, failed = 0;

void fail(const std::string& msg) {
    ++failed;
    printf("FAIL: %s\n", msg.c_str());
}

bool contains(const std::string& haystack, const char* needle) {
    return haystack.find(needle) != std::string::npos;
}

std::string read_file(const fs::path& p) {
    std::string out;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f == nullptr) return out;
    char buf[8192];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}

// Keeps the code part of a translation unit and drops comments and string / character
// literals. A model name in a help string is not a dependency; a model name in code is.
std::string code_only(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    enum class State { Normal, LineComment, BlockComment, String, Character };
    State state = State::Normal;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const char next = i + 1 < text.size() ? text[i + 1] : '\0';
        switch (state) {
            case State::Normal:
                if (c == '/' && next == '/') {
                    state = State::LineComment;
                    ++i;
                } else if (c == '/' && next == '*') {
                    state = State::BlockComment;
                    ++i;
                } else if (c == '"') {
                    state = State::String;
                } else if (c == '\'') {
                    state = State::Character;
                } else {
                    out.push_back(c);
                }
                break;
            case State::LineComment:
                if (c == '\n') {
                    out.push_back('\n');
                    state = State::Normal;
                }
                break;
            case State::BlockComment:
                if (c == '*' && next == '/') {
                    state = State::Normal;
                    ++i;
                } else if (c == '\n') {
                    out.push_back('\n');
                }
                break;
            case State::String:
                if (c == '\\') {
                    ++i;
                } else if (c == '"') {
                    state = State::Normal;
                }
                break;
            case State::Character:
                if (c == '\\') {
                    ++i;
                } else if (c == '\'') {
                    state = State::Normal;
                }
                break;
        }
    }
    return out;
}

std::vector<std::string> included_paths(const std::string& text) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while ((pos = text.find("#include", pos)) != std::string::npos) {
        const std::size_t line_end = text.find('\n', pos);
        const std::string line =
            text.substr(pos, line_end == std::string::npos ? std::string::npos
                                                           : line_end - pos);
        const std::size_t open_angle = line.find('<');
        const std::size_t open_quote = line.find('"');
        std::size_t begin = std::string::npos;
        char close = '\0';
        if (open_angle != std::string::npos) {
            begin = open_angle + 1;
            close = '>';
        } else if (open_quote != std::string::npos) {
            begin = open_quote + 1;
            close = '"';
        }
        if (begin != std::string::npos) {
            const std::size_t end = line.find(close, begin);
            if (end != std::string::npos) out.push_back(line.substr(begin, end - begin));
        }
        pos = line_end == std::string::npos ? text.size() : line_end;
    }
    return out;
}

std::vector<fs::path> scan(const fs::path& root) {
    std::vector<fs::path> files;
    if (!fs::exists(root)) return files;
    for (auto it = fs::recursive_directory_iterator(root);
         it != fs::recursive_directory_iterator(); ++it) {
        if (!it->is_regular_file()) continue;
        const auto ext = it->path().extension().string();
        if (ext == ".h" || ext == ".hpp" || ext == ".cpp" || ext == ".cc" ||
            ext == ".hip") {
            files.push_back(it->path());
        }
    }
    return files;
}

void scan_clean(const fs::path& root, const std::vector<const char*>& forbidden) {
    if (fs::is_regular_file(root)) {
        const std::string text = read_file(root);
        for (const char* needle : forbidden) {
            if (contains(text, needle)) {
                fail(root.string() + std::string(" contains forbidden ") + needle);
            }
        }
        ++passed;
        return;
    }
    for (const auto& file : scan(root)) {
        const std::string text = read_file(file);
        for (const char* needle : forbidden) {
            if (contains(text, needle)) {
                fail(file.string() + std::string(" contains forbidden ") + needle);
            }
        }
        ++passed;
    }
}

void check_correctness_location(const fs::path& root) {
    struct RootPair {
        fs::path search;
        fs::path allowed;
    };
    const std::vector<RootPair> roots = {
        {root / "src/shelf/models/qwen35",
         root / "src/shelf/kernels/correctness"},
        {root / "include/shelf/models/qwen35",
         root / "include/shelf/kernels/correctness"},
    };
    for (const auto& rp : roots) {
        for (const auto& file : scan(rp.search)) {
            if (file.filename().string().find("_correctness.") == std::string::npos) {
                continue;
            }
            const std::string path = file.string();
            if (path.rfind(rp.allowed.string(), 0) != 0) {
                fail(path + " must live under kernels/correctness/");
            } else {
                ++passed;
            }
        }
    }
}

void check_correctness_layout(const fs::path& root) {
    const fs::path src = root / "src/shelf/kernels/correctness";
    const std::string dispatch = "model_dispatch_correctness.hip";
    for (const auto& file : scan(src)) {
        if (file.extension() != ".hip") continue;
        const std::string rel = fs::relative(file, src).string();
        if (rel == dispatch || rel.rfind("standalone/", 0) == 0) {
            ++passed;
        } else {
            fail(file.string() +
                 " must be model_dispatch_correctness.hip or under correctness/standalone/");
        }
    }
}

void check_no_server_deps(const fs::path& root) {
    const std::vector<const char*> forbidden = {
        "LocalAI", "localai", "protobuf", "Protobuf",
        "gRPC", "grpc", "OpenAI", "openai",
        "xgrammar", "XGrammar",
    };
    scan_clean(root / "src/shelf", forbidden);
    scan_clean(root / "include/shelf", forbidden);
}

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
        {"shelf_qwen_hybrid", "shelf_qwen35"},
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
        // MTP is a family-neutral drafter: it shares the runtime, not the DFlash2
        // decoder. The DFlash2 path reaches MTP through shelf_qwen35_runtime instead.
        {"shelf_mtp", "shelf_dflash2"},
        {"shelf_runtime", "shelf_qwen_hybrid"},
        {"shelf_inference_execution", "shelf_qwen_hybrid"},
        {"shelf_inference_state", "shelf_qwen_hybrid"},
        {"shelf_moe", "shelf_qwen35"},
        {"shelf_moe", "shelf_qwen4"},
        {"shelf_qwen_backbone", "shelf_qwen35"},
        {"shelf_qwen_backbone", "shelf_qwen35_runtime"},
        {"shelf_qwen_backbone", "shelf_qwen4"},
        {"shelf_qwen_backbone", "shelf_qwen_hybrid"},
        {"shelf_qwen_backbone", "shelf_models"},
        {"shelf_qwen_backbone", "shelf_engine"},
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
        ++passed;
    }

    for (const char* source : {
             "src/shelf/models/common/model_identity.cpp",
             "src/shelf/models/common/qwen_backbone/rope/profile.cpp",
             "src/shelf/models/common/qwen_backbone/hyper_connection/lowering.cpp",
             "src/shelf/models/common/qwen_backbone/ple/lowering.cpp",
             "src/shelf/models/common/qwen_backbone/ple/table.cpp",
             "src/shelf/models/common/qwen_backbone/ple/input.cpp",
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
            ++passed;
        }
    }

    // The Qwen35 target builds on the shared hybrid target.
    {
        const char* family = "shelf_qwen35";
        bool hybrid = false;
        for (const auto& lib : linked_targets(text, family)) {
            if (lib == "shelf_qwen_hybrid") hybrid = true;
        }
        if (!hybrid) fail(std::string(family) + " does not link shelf_qwen_hybrid");
        else ++passed;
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
    else ++passed;
}

// Every production .cpp/.hip under the model layer must be listed by a CMake target. A
// file left behind after a move is not compiled, but it is still edited and reviewed as
// if it were live code.
void check_no_orphan_model_sources(const fs::path& root) {
    const std::string cmake = read_file(root / "cmake/targets.cmake");
    if (cmake.empty()) {
        fail("cmake/targets.cmake could not be read");
        return;
    }
    for (const auto& file : scan(root / "src/shelf/models")) {
        const std::string extension = file.extension().string();
        if (extension != ".cpp" && extension != ".hip") continue;
        const std::string relative = fs::relative(file, root).generic_string();
        if (!contains(cmake, relative.c_str())) {
            fail(relative + " is not listed by any CMake target");
        } else {
            ++passed;
        }
    }
}

// src/apps/compute is a token-in / token-out driver. It may print a model name in a help
// string, but it may not include a family header or reach a concrete model / rank runtime.
void check_single_local_construction(const fs::path& root) {
    const std::vector<const char*> forbidden = {
        "SequenceSlotPool::create", "GdnStatePool::create", "PagedKVPool::create",
        "create_executor_from_plan(",
    };
    for (const auto& dir : {root / "src/shelf/engine", root / "src/shelf/runtime/tp"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : forbidden) {
                if (contains(code, needle)) {
                    fail(file.string() + " constructs " + needle);
                }
            }
            ++passed;
        }
    }
}

void check_family_definition_only(const fs::path& root) {
    const std::vector<const char*> forbidden = {
        "plan_model_executor(", "create_model_executor(",
        "plan_moe_model_executor(", "create_moe_model_executor(",
        "plan_qwen4exp_model_executor(", "create_qwen4exp_model_executor(",
        "create_executor_from_plan(", "SequenceSlotPool::create",
        "GdnStatePool::create", "PagedKVPool::create",
    };
    for (const auto& dir : {root / "include/shelf/models/qwen35",
                            root / "src/shelf/models/qwen35",
                            root / "include/shelf/models/qwen35/moe",
                            root / "src/shelf/models/qwen35/moe",
                            root / "include/shelf/models/qwen4",
                            root / "src/shelf/models/qwen4"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : forbidden) {
                if (contains(code, needle)) {
                    fail(file.string() + " defines or calls " + needle);
                }
            }
            ++passed;
        }
    }
}

void check_compute_app_boundaries(const fs::path& root) {
    const std::vector<std::string> forbidden_headers = {
        "shelf/models/qwen35", "shelf/models/qwen4", "shelf/models/plamo3",
        "shelf/models/hunyuan_dense",
        "shelf/models/loaded_model.h",
        "shelf/models/tp_rank_model.h", "shelf/models/pipeline_stage_model.h",
        "shelf/runtime/executor.h", "shelf/runtime/tp/tensor_parallel.h",
    };
    const std::vector<const char*> forbidden_code = {
        "qwen35::", "Qwen35", "qwen4::exp::", "Qwen4Exp", "plamo3::", "Plamo3",
        "hunyuan_dense::", "HunyuanDense",
        "runtime::Executor", "runtime::TpCoordinator",
        "TpRankRuntime", "PipelineStageRuntime", "LoadedModel", "hipStream_t",
        "hipMalloc", "hipMemcpy",
    };
    for (const auto& file : scan(root / "src/apps/compute")) {
        const std::string text = read_file(file);
        for (const auto& header : included_paths(text)) {
            for (const auto& forbidden : forbidden_headers) {
                if (header.rfind(forbidden, 0) == 0) {
                    fail(file.string() + " includes " + header);
                }
            }
        }
        const std::string code = code_only(text);
        for (const char* needle : forbidden_code) {
            if (contains(code, needle)) {
                fail(file.string() + std::string(" uses ") + needle);
            }
        }
        ++passed;
    }
}

// The engine may orchestrate models, but it may not include a family header or a serving
// schema. MTP lives in models/common/drafter and DFlash2 lives in shelf_runtime, so the
// engine has no family exception.
void check_engine_boundaries(const fs::path& root) {
    const std::vector<const char*> forbidden_generic = {
        "nlohmann", "OpenAI", "openai", "protobuf", "Protobuf", "gRPC", "grpc",
        "xgrammar", "XGrammar",
    };
    const std::vector<const char*> forbidden_family = {
        "shelf/models/qwen35", "shelf/models/qwen4", "shelf/models/plamo3",
        "shelf/models/hunyuan_dense",
        "qwen35::", "Qwen35",
        "qwen4::exp::", "Qwen4Exp", "plamo3::", "Plamo3",
        "hunyuan_dense::", "HunyuanDense",
    };

    // Public engine headers stay family neutral.
    for (const auto& file : scan(root / "include/shelf/engine")) {
        const std::string text = read_file(file);
        const std::string code = code_only(text);
        for (const char* needle : forbidden_generic) {
            if (contains(code, needle)) fail(file.string() + std::string(" uses ") + needle);
        }
        for (const auto& header : included_paths(text)) {
            for (const char* needle : forbidden_family) {
                if (header.rfind(needle, 0) == 0) {
                    fail(file.string() + " includes " + header);
                }
            }
        }
        ++passed;
    }

    for (const auto& file : scan(root / "src/shelf/engine")) {
        const std::string text = read_file(file);
        const std::string code = code_only(text);
        for (const char* needle : forbidden_generic) {
            if (contains(code, needle)) fail(file.string() + std::string(" uses ") + needle);
        }
        for (const auto& header : included_paths(text)) {
            for (const char* needle : forbidden_family) {
                if (header.rfind(needle, 0) == 0) {
                    fail(file.string() + " includes " + header);
                }
            }
        }
        for (const char* needle : forbidden_family) {
            if (contains(code, needle)) fail(file.string() + std::string(" uses ") + needle);
        }
        ++passed;
    }
}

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
                ++passed;
            }
        }
    }
    // Lower contract layers must not reach a concrete family through any target.
    for (const char* layer : {
             "shelf_runtime", "shelf_weights", "shelf_io", "shelf_qwen_backbone",
             "shelf_model_common", "shelf_qwen_hybrid", "shelf_moe", "shelf_mtp",
             "shelf_inference_state", "shelf_inference_execution",
             "shelf_inference_scheduling", "shelf_kernels_optimized"}) {
        for (const auto& family : families) {
            if (target_reaches(graph, layer, family)) {
                fail(std::string(layer) + " links (directly or transitively) " + family);
            } else {
                ++passed;
            }
        }
    }
    // The selection layer is the one place allowed to connect families.
    for (const auto& family : {std::string("shelf_qwen35"), std::string("shelf_qwen4")}) {
        if (!target_reaches(graph, "shelf_models", family)) {
            fail("shelf_models does not reach " + family);
        } else {
            ++passed;
        }
    }
    // Qwen families build on the shared backbone.
    for (const auto& family : {std::string("shelf_qwen35"), std::string("shelf_qwen4")}) {
        if (!target_reaches(graph, family, "shelf_qwen_backbone")) {
            fail(family + " does not reach shelf_qwen_backbone");
        } else {
            ++passed;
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
            ++passed;
        }
    } else {
        ++passed;
    }
}

void check_include_prefixes(const std::vector<fs::path>& dirs,
                            const std::vector<const char*>& forbidden) {
    for (const auto& dir : dirs) {
        for (const auto& file : scan(dir)) {
            const std::string text = read_file(file);
            for (const auto& header : included_paths(text)) {
                for (const char* prefix : forbidden) {
                    if (header.rfind(prefix, 0) == 0) {
                        fail(file.string() + " includes " + header + " (" + prefix + ")");
                    }
                }
            }
            ++passed;
        }
    }
}

void check_family_include_graph(const fs::path& root) {
    // Qwen35 and Qwen4 are separate architectures and never include each other.
    check_include_prefixes({root / "include/shelf/models/qwen35",
                            root / "src/shelf/models/qwen35"},
                           {"shelf/models/qwen4"});
    check_include_prefixes({root / "include/shelf/models/qwen4",
                            root / "src/shelf/models/qwen4"},
                           {"shelf/models/qwen35"});
    // Shared backbone / hybrid / drafter / moe layers never include a concrete family.
    check_include_prefixes({root / "include/shelf/models/common/qwen_backbone",
                            root / "src/shelf/models/common/qwen_backbone",
                            root / "include/shelf/models/common/qwen_hybrid",
                            root / "src/shelf/models/common/qwen_hybrid",
                            root / "include/shelf/models/common/moe",
                            root / "src/shelf/models/common/moe",
                            root / "include/shelf/models/common/drafter",
                            root / "src/shelf/models/common/drafter"},
                           {"shelf/models/qwen35", "shelf/models/qwen4",
                            "shelf/models/plamo3", "shelf/models/hunyuan_dense",
                            "shelf/models/inkling2"});
    // The neutral runtime / inference / common-model layers must not include a concrete
    // family header. They are what every family links; an include edge back to qwen35,
    // qwen4 or the shared backbone would recreate the dependency Gate 6/7 removed.
    check_include_prefixes({root / "include/shelf/runtime", root / "src/shelf/runtime",
                            root / "include/shelf/inference", root / "src/shelf/inference"},
                           {"shelf/models/qwen35", "shelf/models/qwen4",
                            "shelf/models/common/qwen_backbone",
                            "shelf/models/plamo3", "shelf/models/hunyuan_dense",
                            "shelf/models/inkling2", "shelf/models/loaded_model.h",
                            "shelf/models/tp_rank_model.h",
                            "shelf/models/pipeline_stage_model.h"});
    // The engine orchestrates models through the connection layer, so it may use
    // loaded_model / tp_rank_model / pipeline_stage_model, but never a family header.
    check_include_prefixes({root / "include/shelf/engine", root / "src/shelf/engine"},
                           {"shelf/models/qwen35", "shelf/models/qwen4",
                            "shelf/models/common/qwen_backbone",
                            "shelf/models/plamo3", "shelf/models/hunyuan_dense",
                            "shelf/models/inkling2"});
    // The shared model layer may include the backbone, but not a concrete family.
    check_include_prefixes({root / "include/shelf/models/common",
                            root / "src/shelf/models/common"},
                           {"shelf/models/qwen35", "shelf/models/qwen4",
                            "shelf/models/plamo3", "shelf/models/hunyuan_dense",
                            "shelf/models/inkling2"});
    // The backbone is the lowest shared model layer: it includes no model layer at all.
    check_include_prefixes({root / "include/shelf/models/common/qwen_backbone",
                            root / "src/shelf/models/common/qwen_backbone"},
                           {"shelf/models/qwen35", "shelf/models/qwen4",
                            "shelf/models/common/qwen_hybrid",
                            "shelf/models/plamo3", "shelf/models/hunyuan_dense",
                            "shelf/models/inkling2"});

    // The old qwen35::runtime facade carried ~200 re-exports of the neutral runtime types.
    // Gate 9 removed it; the family now names shelf::runtime directly.
    for (const auto& dir : {root / "include/shelf/models/qwen35",
                            root / "src/shelf/models/qwen35"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"qwen35::runtime", "namespace runtime {"}) {
                if (contains(code, needle)) {
                    fail(file.string() + std::string(" uses the removed facade ") + needle);
                }
            }
            ++passed;
        }
    }
    if (fs::exists(root / "include/shelf/models/qwen35/runtime")) {
        fail("include/shelf/models/qwen35/runtime is a removed facade directory");
    } else {
        ++passed;
    }
    if (fs::exists(root / "src/shelf/models/qwen35/runtime")) {
        fail("src/shelf/models/qwen35/runtime is a removed facade directory");
    } else {
        ++passed;
    }
    // The forwarding-only qwen_hybrid headers are gone; callers name the canonical owner.
    for (const char* gone : {"block_lowering", "emitter", "geometry_check", "head_lowering",
                             "weight_slot"}) {
        const std::string path =
            std::string("include/shelf/models/common/qwen_hybrid/") + gone + ".h";
        if (fs::exists(root / path)) {
            fail(path + " is a forwarding-only alias header");
        } else {
            ++passed;
        }
    }

    // The Qwen4 body weight / layer wiring stays independent of the FFN module.
    for (const auto& file : {root / "include/shelf/models/qwen4/model/layer_lowering.h",
                             root / "src/shelf/models/qwen4/model/layer_lowering.cpp",
                             root / "include/shelf/models/qwen4/model/weights.h"}) {
        std::size_t occurrences = 0;
        for (const auto& header : included_paths(read_file(file))) {
            if (header.rfind("shelf/models/qwen4/moe", 0) == 0) ++occurrences;
        }
        if (occurrences != 0u) {
            fail(file.string() + " includes the Qwen4 FFN module");
        } else {
            ++passed;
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
            ++passed;
        }
    }
}

void check_removed_family_surfaces(const fs::path& root) {
    for (const auto& dir : {
             root / "include/shelf/models/qwen4exp",
             root / "src/shelf/models/qwen4exp",
             root / "include/shelf/models/qwen4moe",
             root / "src/shelf/models/qwen4moe",
             root / "include/shelf/models/qwen35moe",
             root / "src/shelf/models/qwen35moe",
             root / "include/shelf/models/common/qwen4_hybrid",
             root / "src/shelf/models/common/qwen4_hybrid"}) {
        if (fs::exists(dir)) {
            fail(dir.string() + " is a removed family surface");
        } else {
            ++passed;
        }
    }
    const std::vector<const char*> forbidden = {
        "shelf_qwen4_hybrid", "shelf_qwen4exp", "shelf_qwen4moe",
        "shelf_qwen35moe",
        "models/qwen4exp/", "models/qwen4moe/", "models/qwen35moe/",
        "models/common/qwen4_hybrid/",
    };
    const std::vector<fs::path> dirs = {
        root / "cmake", root / "src/shelf", root / "include/shelf",
    };
    for (const auto& dir : dirs) {
        for (const auto& file : scan(dir)) {
            const std::string text = read_file(file);
            for (const char* needle : forbidden) {
                if (contains(text, needle)) {
                    fail(file.string() + " names the removed surface " + needle);
                }
            }
            ++passed;
        }
    }
    // The checkpoint identity strings stay valid; only the internal names are removed.
    const std::string identity = read_file(root / "src/shelf/models/common/model_identity.cpp");
    for (const char* needle : {"\"qwen4_exp\"", "\"qwen4_moe\"", "\"qwen3_5_moe\""}) {
        if (!contains(identity, needle)) {
            fail(std::string("identity allowlist lost ") + needle);
        } else {
            ++passed;
        }
    }
}

void check_all_test_sources_registered(const fs::path& root) {
    const std::string cmake = read_file(root / "cmake/tests.cmake");
    if (cmake.empty()) {
        fail("cmake/tests.cmake could not be read");
        return;
    }
    for (const auto& file : scan(root / "tests/unit")) {
        const std::string name = file.filename().string();
        if (name.rfind("test_", 0) != 0) continue;
        const std::string ext = file.extension().string();
        if (ext != ".cpp" && ext != ".hip") continue;
        if (!contains(cmake, name.c_str())) {
            fail("tests/unit/" + name + " is not registered by cmake/tests.cmake");
        } else {
            ++passed;
        }
    }
}

int main() {
    const fs::path root(SHELF_SOURCE_ROOT);

    const std::vector<fs::path> core_dirs = {
        root / "include/shelf/runtime",
        root / "src/shelf/runtime",
    };
    for (const auto& dir : core_dirs) {
        scan_clean(dir, {"qwen35", "Qwen35", "shelf/models/qwen35", "shelf/models/qwen",
                         "qwen_hybrid", "QwenHybrid", "declared_model_type",
                         "declared_text_model_type", "hy4_flash", "shelf_hy4_",
                         "Hy4Expert", "Hy4Route"});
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
                         "hy4_flash", "shelf_hy4_", "Hy4Expert", "Hy4Route"});
    }
    for (const auto& dir : {root / "include/shelf/inference",
                            root / "src/shelf/inference"}) {
        scan_clean(dir, {"shelf/models/", "qwen_hybrid", "QwenHybrid",
                         "declared_model_type", "declared_text_model_type"});
    }

    for (const auto& dir : {root / "src/shelf/kernels/hy4_flash", root / "include/shelf/kernels/hy4_flash"}) {
        if (fs::exists(dir)) fail(dir.string() + " must be model-local");
        else ++passed;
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

    // The dense family and the MoE family are siblings: neither names the other. Both use
    // models/common/qwen_hybrid for what they share, and the choice between the two
    // loaders lives in models/model_weights_factory, the only target that links both.
    const std::vector<fs::path> qwen35_dirs = {
        root / "include/shelf/models/qwen35",
        root / "src/shelf/models/qwen35",
    };
    // qwen35/moe is the MoE module of the same family: it may use qwen35's config and
    // weight vocabulary, but it may not reach into the qwen35 model lowering or the dense
    // FFN weights.
    for (const auto& dir : {root / "include/shelf/models/qwen35/moe",
                            root / "src/shelf/models/qwen35/moe"}) {
        scan_clean(dir, {"Qwen35TextConfig", "Qwen35MtpWeights", "DenseFfnConfig",
                         "DenseFfnWeights", "quantized_model_body",
                         "models/qwen35/model/lower_to_primitives"});
    }

    // A family keeps no runtime/ directory: the Definition producer lives in model/ and the
    // rank / stage loaders in weights/. None of them owns an Executor or a state pool.
    for (const auto& dir : {root / "include/shelf/models/qwen4",
                            root / "src/shelf/models/qwen4",
                            root / "include/shelf/models/qwen35/moe",
                            root / "src/shelf/models/qwen35/moe"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"qwen4/runtime/", "qwen35moe/runtime/",
                                       "qwen4moe/runtime/", "SequenceSlotPool::create",
                                       "GdnStatePool::create", "PagedKVPool::create",
                                       "create_executor_from_plan(", "LocalRuntime"}) {
                if (contains(code, needle)) {
                    fail(file.string() + " uses " + needle);
                }
            }
            ++passed;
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
            ++passed;
        }
    }

    // The hybrid module is the shared part, so it may not reach down into either family.
    scan_clean(root / "include/shelf/models/common/qwen_hybrid",
               {"Qwen35Moe", "qwen35moe", "Qwen35Text", "Qwen35Layer", "Qwen35Model",
                "MoeExpert", "MoeFfn", "load_qwen35"});
    scan_clean(root / "src/shelf/models/common/qwen_hybrid",
               {"Qwen35Moe", "qwen35moe", "Qwen35Text", "Qwen35Layer", "Qwen35Model",
                "MoeExpert", "MoeFfn", "load_qwen35"});

    scan_clean(root / "include/shelf/models/common/moe", {"qwen", "Qwen"});
    scan_clean(root / "src/shelf/models/common/moe", {"qwen", "Qwen"});

    const std::vector<fs::path> common_dirs = {
        root / "include/shelf/models/common",
        root / "src/shelf/models/common",
    };
    for (const auto& dir : common_dirs) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : {"qwen4exp", "qwen4moe"}) {
                if (contains(code, needle)) {
                    fail(file.string() + " uses " + needle);
                }
            }
            ++passed;
        }
    }

    const std::vector<fs::path> backbone_dirs = {
        root / "include/shelf/models/common/qwen_backbone",
        root / "src/shelf/models/common/qwen_backbone",
    };
    for (const auto& dir : backbone_dirs) {
        scan_clean(dir, {"qwen35", "qwen4exp", "qwen4moe", "plamo3",
                         "hunyuan_dense", "inkling2", "QwenHybridConfig",
                         "Qwen4TextConfig", "Executor", "ContinuousBatcher",
                         "LocalRuntime"});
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
    scan_clean(root / "include/shelf/runtime/program/program.h",
               {"plamo_exl3_linear", "plamo_exl3_split4"});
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
                ++passed;
            }
        }
    }

    printf("test_architecture_boundaries: passed=%d failed=%d\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
