#include "apps/compute/stdio_capabilities.h"
#include "apps/compute/stdio_request_state.h"
#include "apps/compute/stdio_wire.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void test_capabilities_validation() {
    shelf::app::StdioModelCapabilities minimal{};
    std::string err;

    check(shelf::app::validate_stdio_request_capabilities(
              nlohmann::json{{"op", "generate"}, {"temperature", 0.0}}, minimal, err),
          "basic generate passes minimal capabilities");
    check(!shelf::app::validate_stdio_request_capabilities(
               nlohmann::json{{"op", "generate"}, {"grammar", true}}, minimal, err),
          "grammar rejected when unsupported");
    check(!shelf::app::validate_stdio_request_capabilities(
               nlohmann::json{{"op", "generate"}, {"presence_penalty", 0.5}}, minimal, err),
          "non-zero presence_penalty rejected when unsupported");
    check(shelf::app::validate_stdio_request_capabilities(
              nlohmann::json{{"op", "generate"}, {"presence_penalty", 0.0}}, minimal, err),
          "zero presence_penalty accepted when unsupported");
    check(!shelf::app::validate_stdio_request_capabilities(
               nlohmann::json{{"op", "generate"}, {"min_p", 0.05}}, minimal, err),
          "non-zero min_p rejected when unsupported");
    check(!shelf::app::validate_stdio_request_capabilities(
               nlohmann::json{{"op", "generate"}, {"post_thinking", {{"temperature", 0.1}}}}, minimal, err),
          "post_thinking rejected when unsupported");

    shelf::app::StdioModelCapabilities full{};
    full.supports_grammar = true;
    full.supports_delayed_grammar = true;
    full.supports_presence_penalty = true;
    full.supports_min_p = true;
    full.supports_post_thinking = true;
    full.supports_thinking_budget = true;
    full.supports_multimodal_payload = true;
    check(shelf::app::validate_stdio_request_capabilities(
              nlohmann::json{
                  {"op", "generate"},
                  {"grammar", true},
                  {"grammar_after_reasoning", true},
                  {"presence_penalty", 1.0},
                  {"min_p", 0.05},
                  {"post_thinking", {{"temperature", 0.2}}},
                  {"reasoning_budget_tokens", 16},
                  {"mm_payload_path", "/tmp/x.bin"},
              },
              full, err),
          "full capabilities accept all features");
}

void test_commit_token_state_machine() {
    shelf::app::StdioTokenState st{};
    st.max_new_tokens = 4u;
    st.thinking.tokens = 2u;
    st.thinking.close_token = 35;
    st.grammar = true;
    st.delayed_grammar = true;
    st.post_config.enabled = true;
    st.post_config.open_token = 34;
    st.post_config.close_token = 35;
    st.post_state.reset_for_prompt(st.post_config, nullptr, 0u);

    check(shelf::app::stdio_step_remaining(st) == 1u, "grammar/thinking clamps remaining to 1");

    auto ev0 = shelf::app::commit_stdio_token(st, nlohmann::json(7), true, 2, 100);
    check(ev0["token_id"] == 100 && ev0["request_id"] == 7, "first token emitted");
    check(ev0["need_mask"] == false && !st.waiting_mask, "delayed grammar does not wait before close");
    check(st.delayed_grammar, "still delayed before close token");

    auto ev1 = shelf::app::commit_stdio_token(st, nlohmann::json(7), true, 2, 35);
    check(ev1["token_id"] == 35, "close token emitted");
    check(!st.delayed_grammar, "close token clears delayed_grammar");
    check(ev1["need_mask"] == true && st.waiting_mask, "grammar waits for mask after close");
    check(st.post_state.active, "post_thinking becomes active after close token");

    auto ev2 = shelf::app::commit_stdio_token(st, nlohmann::json(7), true, 2, 2);
    check(ev2["need_mask"] == false && !st.waiting_mask, "eos clears waiting_mask");
    check(st.sample_index == 3u && st.generated.size() == 3u, "counters advanced");
}

void test_error_and_mask_helpers() {
    auto ev = shelf::app::make_stdio_error_event(nlohmann::json(42), "bad", "invalid_argument");
    check(ev["event"] == "error" && ev["request_id"] == 42 && ev["code"] == "invalid_argument",
          "request_id error event format");

    auto ev2 = shelf::app::make_stdio_error_event(nlohmann::json("r1"), "bad", {}, true, true);
    check(ev2["id"] == "r1" && ev2["request_id"] == "r1" && !ev2.contains("code"),
          "dual id/request_id error event format");

    std::vector<uint32_t> words;
    nlohmann::json ok_mask{{"bitmask", "AQAAAA=="}};
    check(shelf::app::read_grammar_bitmask_field(ok_mask, 5u, words) &&
              words.size() == 1u && words[0] == 1u,
          "valid base64 bitmask decoded and tail-masked");

    nlohmann::json tail_only{{"bitmask", "gAAAAA=="}};
    check(!shelf::app::read_grammar_bitmask_field(tail_only, 5u, words),
          "mask with only out-of-vocab bits rejected");
}

}

int main() {
    test_capabilities_validation();
    test_commit_token_state_machine();
    test_error_and_mask_helpers();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_stdio_protocol_cpu\n");
    return 0;
}
