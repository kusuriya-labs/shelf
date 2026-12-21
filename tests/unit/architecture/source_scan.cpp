#include "checks.h"

namespace architecture_test {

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
        ++context.passed;
        return;
    }
    for (const auto& file : scan(root)) {
        const std::string text = read_file(file);
        for (const char* needle : forbidden) {
            if (contains(text, needle)) {
                fail(file.string() + std::string(" contains forbidden ") + needle);
            }
        }
        ++context.passed;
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
                ++context.passed;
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
            ++context.passed;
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
            ++context.passed;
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
            ++context.passed;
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
                            root / "include/shelf/models/qwen4",
                            root / "src/shelf/models/qwen4"}) {
        for (const auto& file : scan(dir)) {
            const std::string code = code_only(read_file(file));
            for (const char* needle : forbidden) {
                if (contains(code, needle)) {
                    fail(file.string() + " defines or calls " + needle);
                }
            }
            ++context.passed;
        }
    }
}

void check_compute_app_boundaries(const fs::path& root) {
    const std::vector<std::string> forbidden_headers = {
        "shelf/models/qwen35", "shelf/models/qwen4", "shelf/models/plamo3",
        "shelf/models/hunyuan_dense",
        "shelf/models/loaded_model.h",
        "shelf/models/tp_rank_model.h",
        "shelf/runtime/executor.h", "shelf/runtime/tp/tensor_parallel.h",
    };
    const std::vector<const char*> forbidden_code = {
        "qwen35::", "Qwen35", "qwen4::exp::", "Qwen4Exp", "plamo3::", "Plamo3",
        "hunyuan_dense::", "HunyuanDense",
        "runtime::Executor", "runtime::TpCoordinator",
        "TpRankRuntime", "LoadedModel", "hipStream_t",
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
        ++context.passed;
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
        ++context.passed;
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
        ++context.passed;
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
            ++context.passed;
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
                            "shelf/models/tp_rank_model.h"});
    // The engine orchestrates models through the connection layer, so it may use
    // loaded_model / tp_rank_model, but never a family header.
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
            ++context.passed;
        }
    }
    if (fs::exists(root / "include/shelf/models/qwen35/runtime")) {
        fail("include/shelf/models/qwen35/runtime is a removed facade directory");
    } else {
        ++context.passed;
    }
    if (fs::exists(root / "src/shelf/models/qwen35/runtime")) {
        fail("src/shelf/models/qwen35/runtime is a removed facade directory");
    } else {
        ++context.passed;
    }
    // The forwarding-only qwen_hybrid headers are gone; callers name the canonical owner.
    for (const char* gone : {"block_lowering", "emitter", "geometry_check", "head_lowering",
                             "weight_slot"}) {
        const std::string path =
            std::string("include/shelf/models/common/qwen_hybrid/") + gone + ".h";
        if (fs::exists(root / path)) {
            fail(path + " is a forwarding-only alias header");
        } else {
            ++context.passed;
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
            ++context.passed;
        }
    }
    for (const auto& dir : {root / "include/shelf/components",
                            root / "src/shelf/components"}) {
        for (const auto& file : scan(dir)) {
            for (const auto& header : included_paths(read_file(file))) {
                const bool bad_runtime = header.rfind("shelf/runtime/", 0) == 0;
                const bool bad_engine = header.rfind("shelf/engine/", 0) == 0;
                const bool bad_models = header.rfind("shelf/models/", 0) == 0;
                const bool bad_inference =
                    header.rfind("shelf/inference/", 0) == 0 &&
                    header != "shelf/inference/scheduling/sampling_params.h";
                if (bad_runtime || bad_engine || bad_models || bad_inference) {
                    fail(file.string() + " (components layer) includes forbidden " + header);
                }
            }
            ++context.passed;
        }
    }
    check_include_prefixes({root / "src/apps"},
                           {"shelf/models/mistral5/state/",
                            "shelf/models/mistral5/kernels/",
                            "shelf/models/hy4_flash/state/",
                            "shelf/models/hy4_flash/kernels/",
                            "shelf/models/hy4_flash/exec/"});
    check_include_prefixes({root / "include/shelf/models/mistral5/state"},
                           {"shelf/models/mistral5/kernels/"});
    check_include_prefixes({root / "include/shelf/models/hy4_flash/state"},
                           {"shelf/models/hy4_flash/kernels/",
                            "shelf/models/hy4_flash/exec/"});
    check_include_prefixes({root / "src/shelf/models/hy4_flash/state"},
                           {"shelf/models/hy4_flash/exec/"});
    check_include_prefixes({root / "include/shelf/models/hy4_flash/kernels",
                            root / "src/shelf/models/hy4_flash/kernels"},
                           {"shelf/models/hy4_flash/exec/"});
    check_include_prefixes({root / "include/shelf/kernels/optimized",
                            root / "src/shelf/kernels/optimized",
                            root / "include/shelf/kernels/fused",
                            root / "src/shelf/kernels/fused"},
                           {"shelf/kernels/arch/", "shelf/models/"});
    check_include_prefixes({root / "include/shelf/kernels/types",
                            root / "include/shelf/kernels/optimized",
                            root / "src/shelf/kernels/optimized",
                            root / "include/shelf/kernels/fused",
                            root / "src/shelf/kernels/fused",
                            root / "include/shelf/kernels/arch",
                            root / "src/shelf/kernels/arch"},
                           {"shelf/runtime/", "shelf/inference/", "shelf/engine/",
                            "shelf/models/"});
    check_include_prefixes({root / "include/shelf/kernels/types"},
                           {"shelf/components/"});
    check_include_prefixes({root / "include/shelf/components/gpu_mcu"},
                           {"shelf/kernels/arch/"});
    check_include_prefixes({root / "src/shelf/models/plamo3",
                            root / "src/shelf/models/hunyuan_dense"},
                           {"shelf/kernels/arch/"});
}

void check_removed_family_surfaces(const fs::path& root) {
    for (const auto& dir : {
             root / "include/shelf/models/qwen4exp",
             root / "src/shelf/models/qwen4exp",
             root / "include/shelf/models/qwen4moe",
             root / "src/shelf/models/qwen4moe",
             root / "include/shelf/models/qwen35/moe",
             root / "src/shelf/models/qwen35/moe",
             root / "include/shelf/models/common/qwen4_hybrid",
             root / "src/shelf/models/common/qwen4_hybrid"}) {
        if (fs::exists(dir)) {
            fail(dir.string() + " is a removed family surface");
        } else {
            ++context.passed;
        }
    }
    const std::vector<const char*> forbidden = {
        "shelf_qwen4_hybrid", "shelf_qwen4exp", "shelf_qwen4moe", "shelf_qwen35moe",
        "models/qwen4exp/", "models/qwen4moe/", "models/qwen35moe/", "models/qwen35/moe/",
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
            ++context.passed;
        }
    }
    // The checkpoint identity strings stay valid; only the internal names are removed.
    const std::string identity = read_file(root / "src/shelf/models/common/model_identity.cpp");
    for (const char* needle : {"\"qwen4_exp\"", "\"qwen4_moe\""}) {
        if (!contains(identity, needle)) {
            fail(std::string("identity allowlist lost ") + needle);
        } else {
            ++context.passed;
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
            ++context.passed;
        }
    }
}

}
