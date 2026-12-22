#include "support/test_harness.h"

#include <shelf/models/mistral5/serve_state.h>
#include <shelf/models/mistral5/state/tp_team.h>

#include <cstdint>
#include <string>

namespace {

using namespace shelf::mistral5;
using shelf::Status;

}

int main() {
    shelf_test::TestContext ctx;

    ServeFatalState state;
    ctx.check(!state.fatal(), "fatal state starts clear");
    const auto ordinary = Status::invalid_argument("ordinary request error", __FILE__, __LINE__);
    ctx.check(!state.observe(ordinary, false) && !state.fatal(), "ordinary errors do not stop serve");
    const auto aborted = Status::invalid_state("mistral5: P2P team aborted", __FILE__, __LINE__);
    ctx.check(state.observe(aborted, false), "P2P error is fatal");
    ctx.check(state.fatal() && state.message().find("P2P team aborted") != std::string::npos,
              "fatal state preserves diagnostic");
    ctx.check(state.observe(Status::make_ok(), false) && state.fatal(),
              "fatal state remains latched for loop exit");

    ServeFatalState flagged;
    ctx.check(flagged.observe(ordinary, true) && flagged.fatal() &&
              flagged.message().find("P2P team aborted") != std::string::npos,
              "abort flag forces a fatal diagnostic");

    ServeFatalState poisoned;
    ctx.check(poisoned.observe(Status::make_ok(), false, true) &&
              poisoned.message().find("MCU poisoned") != std::string::npos,
              "TP=1 の MCU 障害を検出する");
    ctx.check(poisoned.observe(Status::make_ok(), false, false) && poisoned.fatal(),
              "MCU 障害後は実行を再開しない");

    Residency residency;
    residency.tp_size = 1u;
    residency.p2p_enabled = true;
    P2pAbort abort_state{};
    residency.abort_host = &abort_state;
    {
        TpTeam team(residency);
        abort_state.flag = 1u;
        ctx.check(team.p2p_aborted(), "host abort flag is visible");
        auto result = team.run([](std::uint32_t) { return Status::make_ok(); });
        ctx.check(!result.ok() && result.message().find("P2P team aborted") != std::string::npos,
                  "TpTeam refuses execution after abort");
    }
    residency.abort_host = nullptr;

    return ctx.finish("test_mistral5_p2p_abort_cpu");
}
