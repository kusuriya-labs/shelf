#include <shelf/engine/muse_kv_fork.h>

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    {
        std::vector<int32_t> trace;
        uint32_t streak = 0u;
        bool killed = false;
        for (int32_t t = 1; t <= 40; ++t) {
            const int32_t row[] = {
                100, t, 101, 200, t + 1, 201, 202, t % 5, 203, 204,
                300, t * 2, 301, 302, 303, 304, 305, 306, 307, 308,
                309, 310, 311, 312, 313, 314, 315, 316, 317, 318
            };
            for (int32_t tok : row) {
                trace.push_back(tok);
                if (shelf::engine::muse_kv_fork_check_repeat_kill(
                        trace, 32u, 64u, 0.40f, streak)) {
                    killed = true;
                }
            }
        }
        if (killed) {
            std::fprintf(stderr, "FAIL: tabular trace falsely triggered repeat_kill\n");
            return 1;
        }
    }

    {
        std::vector<int32_t> trace;
        uint32_t streak = 0u;
        bool killed = false;
        const int32_t loop_phrase[] = {
            501, 502, 503, 504, 505, 506, 507, 508, 509, 510,
            511, 512, 513, 514, 515, 516, 517, 518, 519, 520
        };
        for (int rep = 0; rep < 20 && !killed; ++rep) {
            for (int32_t tok : loop_phrase) {
                trace.push_back(tok);
                if (shelf::engine::muse_kv_fork_check_repeat_kill(
                        trace, 32u, 64u, 0.40f, streak)) {
                    killed = true;
                    break;
                }
            }
        }
        if (!killed) {
            std::fprintf(stderr, "FAIL: true repetition loop did not trigger repeat_kill\n");
            return 1;
        }
    }

    std::printf("test_muse_kv_fork_repeat_cpu: OK\n");
    return 0;
}
