#pragma once

#include "support/test_harness.h"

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

namespace architecture_test {

namespace fs = std::filesystem;

inline shelf_test::TestContext context;

inline void fail(const std::string& message) { context.check(false, message); }

void check_cmake_target_edges(const fs::path& root);
void check_family_target_graph(const fs::path& root);
void check_no_duplicate_sources(const fs::path& root);
bool contains(const std::string& haystack, const char* needle);
std::string read_file(const fs::path& p);
std::string code_only(const std::string& text);
std::vector<fs::path> scan(const fs::path& root);
void scan_clean(const fs::path& root, const std::vector<const char*>& forbidden);
void check_correctness_location(const fs::path& root);
void check_correctness_layout(const fs::path& root);
void check_no_server_deps(const fs::path& root);
void check_no_orphan_model_sources(const fs::path& root);
void check_single_local_construction(const fs::path& root);
void check_family_definition_only(const fs::path& root);
void check_compute_app_boundaries(const fs::path& root);
void check_engine_boundaries(const fs::path& root);
void check_family_include_graph(const fs::path& root);
void check_removed_family_surfaces(const fs::path& root);
void check_all_test_sources_registered(const fs::path& root);

}
