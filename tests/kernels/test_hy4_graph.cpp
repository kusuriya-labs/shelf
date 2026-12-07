#include "hy4_graph/fixture.h"

using namespace hy4_graph_test;

extern "C" hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
extern "C" hipError_t __wrap_hipEventRecord(hipEvent_t event, hipStream_t stream) {
    if (std::getenv("SHELF_HY4_CHECK_EVENT_REUSE")) {
        auto status = hipEventQuery(event);
        if (status == hipErrorNotReady) {
            std::fprintf(stderr, "完了前の event が再使用されました\n");
            return hipErrorIllegalState;
        }
        if (status != hipSuccess)
            return status;
    }
    return __real_hipEventRecord(event, stream);
}
extern "C" hipError_t __real_hipGraphInstantiate(hipGraphExec_t *, hipGraph_t, hipGraphNode_t *, char *, size_t);
extern "C" hipError_t __wrap_hipGraphInstantiate(hipGraphExec_t *exec, hipGraph_t graph, hipGraphNode_t *node,
                                                 char *log, size_t length) {
    if (remaining_instantiations > 0 && --remaining_instantiations == 0)
        return hipErrorOutOfMemory;
    return __real_hipGraphInstantiate(exec, graph, node, log, length);
}
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "packed-kv") {
            check_packed_kv();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[2]) == "dump-logits") {
            check_dump_logits(argv[1], std::stoi(argv[3]));
            return 0;
        }
        bool micro = argc == 3 && std::string_view(argv[2]) == "microbench";
        bool moe = argc == 3 && std::string_view(argv[2]) == "moebench";
        if (argc == 3 && std::string_view(argv[2]) == "persistent") {
            Checkpoint model(argv[1], resolve_engram(argv[1]), {}, Owners{}, 1, 1);
            check_hy4_persistent(model);
            return 0;
        }
        bool bits3 = argc == 3 && std::string_view(argv[2]) == "bits3bench";
        bool router_b = argc == 3 && std::string_view(argv[2]) == "routerbench";
        bool steps = (argc == 5 || argc == 6) && std::string_view(argv[3]) == "stepbench";
        bool ctx_b = (argc == 6 || argc == 7) && std::string_view(argv[3]) == "ctxbench";
        if (argc == 7 && std::string_view(argv[2]) == "prefillbench") {
            int length = std::stoi(argv[3]), chunk = std::stoi(argv[4]), ranks = std::stoi(argv[5]);
            if (length < 1 || length > 131072 || chunk < 1 || chunk > max_prefill_chunk || ranks < 1 || ranks > 4)
                throw std::invalid_argument("prefill 計測の引数が範囲外です");
            Checkpoint model(argv[1], resolve_engram(argv[1]), {}, Owners{}, 1, 1);
            share_expert_weights(model);
            Residency gpu(model, length + 1);
            auto status = gpu.reserve();
            if (!status.ok()) throw std::runtime_error(status.message());
            gpu.upload();
            logical_ranks(gpu, ranks);
            if (std::string_view(argv[6]) == "index") {
                benchmark_hy4_index(gpu);
            } else if (std::string_view(argv[6]) == "capacity") {
                check_hy4_prefill_capacity(gpu, chunk);
            } else if (std::string_view(argv[6]) == "moe") {
                benchmark_hy4_prefill(gpu, chunk);
            } else {
                std::vector<int> ids(length);
                for (int i = 0; i < length; ++i) ids[i] = 100 + i * 37 % 128;
                generate(gpu, ids, 1, chunk, 0.f, 0, argv[6]);
            }
            gpu.shutdown();
            return 0;
        }
        if (micro || moe || bits3 || router_b || steps || ctx_b) {
            Path draft = (steps || ctx_b) && std::string_view(argv[2]) != "-" ? Path(argv[2]) : Path{};
            Checkpoint model(argv[1], resolve_engram(argv[1]), draft, Owners{}, 1, 1);
            share_expert_weights(model, bits3 || moe || steps || ctx_b);
            int slots = (steps || ctx_b) ? std::stoi(argv[4]) : 1;
            int ctx = ctx_b ? std::stoi(argv[5]) : 128;
            size_t reserve_tokens = ctx_b ? size_t(ctx + 128) : size_t(128);
            Residency gpu(model, reserve_tokens, slots);
            auto status = gpu.reserve();
            if (!status.ok()) throw std::runtime_error(status.message());
            gpu.upload();
            if (ctx_b) {
                int ranks = argc == 7 ? std::stoi(argv[6]) : 1;
                if (ranks < 1 || ranks > 4) throw std::invalid_argument("論理 EP は 1〜4 です");
                logical_ranks(gpu, ranks);
                benchmark_hy4_ctx(gpu, ctx);
            } else if (steps) {
                int ranks = argc == 6 ? std::stoi(argv[5]) : 3;
                if (ranks < 1 || ranks > 4) throw std::invalid_argument("論理 EP は 1〜4 です");
                logical_ranks(gpu, ranks);
                benchmark_hy4_steps(gpu);
            } else if (bits3) {
                benchmark_hy4_bits3(gpu);
            } else if (moe) {
                benchmark_hy4_moe(gpu);
            } else if (router_b) {
                benchmark_hy4_router(gpu);
            } else {
                benchmark_hy4_decode(gpu);
            }
            gpu.shutdown();
            return 0;
        }

        if (argc == 5 && std::string_view(argv[3]) == "physical-tp") {
            int tp = std::stoi(argv[4]);
            if (tp != 2 && tp != 4)
                throw std::invalid_argument("physical-tp は 2 または 4 を指定してください");
            int ep = 4 / tp;
            Checkpoint model(argv[1], resolve_engram(argv[1]), argv[2], make_tp_owners(tp == 4 ? 4 : ep), ep, tp);
            Residency gpu(model, 2080);
            auto st = gpu.reserve();
            if (!st.ok()) throw std::runtime_error(st.message());
            gpu.upload();
            check_tp_replay(gpu);
            gpu.shutdown();
            return 0;
        }
        if ((argc == 4 || argc == 5) && std::string_view(argv[3]) == "tp") {
            compare_tp(argv[1], argc == 5 ? Path(argv[4]) : resolve_engram(argv[1]), argv[2]);
            return 0;
        }
        if ((argc == 4 || argc == 5) && std::string_view(argv[3]) == "transport") {
            if (argc == 5) {
                int count = 0;
                checked(hipGetDeviceCount(&count));
                auto placement = read_owners(argv[4]);
                compare_transports(argv[1], argv[2], count, &placement);
            } else {
                for (int ranks : {3, 4})
                    compare_transports(argv[1], argv[2], ranks);
            }
            return 0;
        }
        if (argc == 4 && std::string_view(argv[3]) == "kparity") {
            compare_ragged(argv[1], argv[2]);
            compare_draft_counts(argv[1], argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[3]) == "lmhead") {
            compare_lm_head_tp(argv[1], argv[2]);
            return 0;
        }
        if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "batch"))
            return 2;
        if (argc == 4) {
            for (int ranks : {1, 2, 3, 4}) compare_batches(argv[1], argv[2], ranks);
        } else {
            for (int ranks : {1, 3, 4}) compare(argv[1], argv[2], ranks);
            compare_ragged(argv[1], argv[2]);
            compare_draft_counts(argv[1], argv[2]);
            compare_lm_head_tp(argv[1], argv[2]);
        }
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
