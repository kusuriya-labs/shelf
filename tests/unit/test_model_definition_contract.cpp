#include <shelf/runtime/executor.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <shelf/runtime/program/program.h>

#include <cstdio>
#include <utility>
#include <vector>

namespace rt = shelf::runtime;

namespace {

int g_failed = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_failed;
    }
}

rt::PrimitiveGraph make_silu_graph() {
    rt::PrimitiveGraph graph;
    const auto input =
        graph.alloc_value(64, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    const auto output =
        graph.alloc_value(64, rt::ValueDType::BF16, rt::ValueRowDomain::TOKEN_ROWS);
    graph.external_inputs.push_back(input);
    graph.external_outputs.push_back(output);

    rt::SiLUNode node{};
    node.shape = rt::RowwiseShapeKey{64};
    auto& graph_node = graph.add_node(node);
    graph_node.inputs = {input};
    graph_node.outputs = {output};
    return graph;
}

rt::ExecutorModelInput make_input() {
    rt::ExecutorModelInput input;
    input.model.geometry.hidden_size = 64;
    input.model.geometry.vocab_size = 128;
    input.model.geometry.num_layers = 2;
    input.lowered.graph = make_silu_graph();
    return input;
}

rt::ExecutorConfig make_config() {
    rt::ExecutorConfig config;
    config.max_batch_rows = 16;
    config.max_scheduled_requests = 2;
    config.max_scheduled_output_rows = 2;
    config.rope.rotary_dim = 64;
    config.rope.legacy_theta = 10000000.0f;
    config.kv.head_dim = 256;
    config.kv.kv_heads = 2;
    config.kv.num_attention_layers = 1;
    return config;
}

bool same_program(const rt::Program& a, const rt::Program& b) {
    if (a.dispatches.size() != b.dispatches.size()) return false;
    for (std::size_t i = 0; i < a.dispatches.size(); ++i) {
        if (a.dispatches[i].kernel_id != b.dispatches[i].kernel_id) return false;
        if (a.dispatches[i].workspace_slot != b.dispatches[i].workspace_slot) return false;
    }
    if (a.values.size() != b.values.size()) return false;
    for (std::size_t i = 0; i < a.values.size(); ++i) {
        if (a.values[i].bytes != b.values[i].bytes) return false;
        if (a.values[i].storage != b.values[i].storage) return false;
    }
    return true;
}

}  // namespace

int main() {
    auto legacy = rt::plan_executor(make_input(), 4u, make_config());
    check(legacy.ok(), "legacy plan builds");
    if (!legacy.ok()) {
        std::printf("legacy: %s\n", legacy.status().message().c_str());
        return 1;
    }

    rt::ModelDefinition definition;
    definition.input = make_input();
    definition.config = make_config();
    auto unified = rt::plan_executor(std::move(definition), 4u);
    check(unified.ok(), "definition plan builds");
    if (!unified.ok()) {
        std::printf("definition: %s\n", unified.status().message().c_str());
        return 1;
    }

    const rt::ExecutorPlan& a = legacy.value();
    const rt::ExecutorPlan& b = unified.value();
    check(a.max_batch_rows == b.max_batch_rows, "max_batch_rows");
    check(a.max_batch_rows_padded == b.max_batch_rows_padded, "max_batch_rows_padded");
    check(a.max_scheduled_requests == b.max_scheduled_requests, "max_scheduled_requests");
    check(a.max_scheduled_output_rows == b.max_scheduled_output_rows,
          "max_scheduled_output_rows");
    check(a.logits_width == b.logits_width, "logits_width");
    check(a.external_input_count == b.external_input_count, "external_input_count");
    check(a.external_output_count == b.external_output_count, "external_output_count");
    check(a.rope_half == b.rope_half, "rope_half");
    check(a.rope_table_count == b.rope_table_count, "rope_table_count");
    check(a.first_stage == b.first_stage, "first_stage");
    check(a.last_stage == b.last_stage, "last_stage");
    check(a.max_program_workspace_bytes == b.max_program_workspace_bytes,
          "max_program_workspace_bytes");
    check(a.exec_workspace_bytes == b.exec_workspace_bytes, "exec_workspace_bytes");
    check(a.max_staging_bytes == b.max_staging_bytes, "max_staging_bytes");
    check(a.arena_bytes == b.arena_bytes, "arena_bytes");
    check(a.host_weight_slots.size() == b.host_weight_slots.size(), "weight slot count");
    check(a.host_parameter_slots.size() == b.host_parameter_slots.size(),
          "parameter slot count");
    check(a.model.geometry.hidden_size == b.model.geometry.hidden_size, "geometry hidden");
    check(a.model.geometry.vocab_size == b.model.geometry.vocab_size, "geometry vocab");
    check(a.model.geometry.num_layers == b.model.geometry.num_layers, "geometry layers");

    for (std::size_t i = 0; i < rt::ProgramSet::kRowBucketCount; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "program bucket %zu parity", i);
        check(same_program(a.program_set.programs[i], b.program_set.programs[i]), name);
    }

    std::printf("test_model_definition_contract: %s\n",
                g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
