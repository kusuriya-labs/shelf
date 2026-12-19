#include <shelf/inference/state/qsa_state_pool.h>
#include <apps/compute/cli_help.h>
#include <iterator>
#include <cstdio>
#include <cstring>
#include <string>

int run_pp(int argc, char** argv);
int run_tp_reduce(int argc, char** argv);
int run_tg(int argc, char** argv);
int run_quality(int argc, char** argv);
int run_batch(int argc, char** argv);
int run_suite(int argc, char** argv);
int run_kv_tier(int argc, char** argv);
int run_multi_turn(int argc, char** argv);
int run_activation_quantize(int argc, char** argv);
int run_gemm(int argc, char** argv);
int run_exl3_int8(int argc, char** argv);
int run_rmsnorm(int argc, char** argv);
int run_l2_normalize(int argc, char** argv);
int run_kv_append(int argc, char** argv);
int run_paged_attention(int argc, char** argv);
int run_rope(int argc, char** argv);
int run_gdn_recurrence(int argc, char** argv);
int run_gdn_conv1d(int argc, char** argv);
int run_elementwise(int argc, char** argv);
int run_embedding(int argc, char** argv);
int run_sampling(int argc, char** argv);
int run_qsa_select(int argc, char** argv);
int run_qsa_attention(int argc, char** argv);
int run_qsa_key_cache(int argc, char** argv);
int run_gpu_memory(int argc, char** argv);

namespace {

void usage(bool all = false) {
    static constexpr shelf::app::CliHelpEntry entries[] = {
        {"pp", "prefill benchmark", shelf::app::CliHelpTier::Basic},
        {"tg", "decode / token-generation benchmark", shelf::app::CliHelpTier::Basic},
        {"batch", "continuous-batching / prefix-cache benchmark", shelf::app::CliHelpTier::Basic},
        {"suite", "single-load multi-case benchmark suite", shelf::app::CliHelpTier::Basic},
        {"kv-tier", "KV cache tiering benchmark", shelf::app::CliHelpTier::Basic},
        {"multi-turn", "multi-turn agentic serving benchmark", shelf::app::CliHelpTier::Basic},
        {"gemm", "linear GEMV/GEMM micro-benchmark", shelf::app::CliHelpTier::Basic},
        {"exl3-int8", "EXL3-INT8 decode linear micro-benchmark", shelf::app::CliHelpTier::Basic},
        {"quality", "teacher-forced logits dump / quality comparison", shelf::app::CliHelpTier::Basic},
        {"-h, --help", "show Basic subcommands", shelf::app::CliHelpTier::Basic},
        {"--help-all", "show Basic, Advanced, and Debug / experimental subcommands", shelf::app::CliHelpTier::Basic},
        {"rmsnorm", "RMSNorm micro-benchmark", shelf::app::CliHelpTier::Advanced},
        {"l2-normalize", "L2 normalize micro-benchmark", shelf::app::CliHelpTier::Advanced},
        {"kv-append", "KV append benchmark", shelf::app::CliHelpTier::Advanced},
        {"paged-attention", "paged-attention benchmark", shelf::app::CliHelpTier::Advanced},
        {"rope", "RoPE micro-benchmark", shelf::app::CliHelpTier::Advanced},
        {"activation-quantize", "A8 activation quantization micro-benchmark", shelf::app::CliHelpTier::Debug},
        {"gdn-recurrence", "GDN recurrence benchmark", shelf::app::CliHelpTier::Debug},
        {"gdn-conv1d", "GDN causal conv1d benchmark", shelf::app::CliHelpTier::Debug},
        {"elementwise", "Qwen elementwise benchmark", shelf::app::CliHelpTier::Debug},
        {"embedding", "embedding lookup benchmark", shelf::app::CliHelpTier::Debug},
        {"sampling", "greedy argmax sampling benchmark", shelf::app::CliHelpTier::Debug},
        {"qsa-select", "QSA score / top-k micro-benchmark", shelf::app::CliHelpTier::Debug},
        {"qsa-attention", "QSA sparse attention benchmark", shelf::app::CliHelpTier::Debug},
        {"qsa-key-cache", "QSA key cache benchmark", shelf::app::CliHelpTier::Debug},
        {"tp-reduce", "tp sum_hidden transport microbenchmark", shelf::app::CliHelpTier::Debug},
        {"gpu-memory", "global / LDS crossover sweep", shelf::app::CliHelpTier::Debug},
    };
    std::printf("usage:\n  shelf-bench <subcommand> [options]\n\n");
    shelf::app::print_cli_help_entries(stdout, entries, std::size(entries), all);
    std::printf("Run 'shelf-bench <subcommand> --help' for subcommand options.\n");
}

}  // namespace

int main(int argc, char** argv) {
    const auto qsa_dtype = shelf::state::resolve_qsa_index_dtype();
    if (!qsa_dtype.ok()) {
        std::fprintf(stderr, "%s\n", qsa_dtype.status().message().c_str());
        return 2;
    }
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string sub = argv[1];
    if (sub == "--help-all") {
        usage(true);
        return 0;
    }
    if (sub == "-h" || sub == "--help") {
        usage();
        return 0;
    }
    if (sub == "pp") return run_pp(argc - 1, argv + 1);
    if (sub == "tg") return run_tg(argc - 1, argv + 1);
    if (sub == "quality") return run_quality(argc - 1, argv + 1);
    if (sub == "batch") return run_batch(argc - 1, argv + 1);
    if (sub == "suite") return run_suite(argc - 1, argv + 1);
    if (sub == "kv-tier") return run_kv_tier(argc - 1, argv + 1);
    if (sub == "multi-turn") return run_multi_turn(argc - 1, argv + 1);
    if (sub == "activation-quantize") return run_activation_quantize(argc - 1, argv + 1);
    if (sub == "gemm") return run_gemm(argc - 1, argv + 1);
    if (sub == "exl3-int8") return run_exl3_int8(argc - 1, argv + 1);
    if (sub == "rmsnorm") return run_rmsnorm(argc - 1, argv + 1);
    if (sub == "l2-normalize") return run_l2_normalize(argc - 1, argv + 1);
    if (sub == "kv-append") return run_kv_append(argc - 1, argv + 1);
    if (sub == "paged-attention") return run_paged_attention(argc - 1, argv + 1);
    if (sub == "rope") return run_rope(argc - 1, argv + 1);
    if (sub == "gdn-recurrence") return run_gdn_recurrence(argc - 1, argv + 1);
    if (sub == "gdn-conv1d") return run_gdn_conv1d(argc - 1, argv + 1);
    if (sub == "elementwise") return run_elementwise(argc - 1, argv + 1);
    if (sub == "embedding") return run_embedding(argc - 1, argv + 1);
    if (sub == "sampling") return run_sampling(argc - 1, argv + 1);
    if (sub == "qsa-select") return run_qsa_select(argc - 1, argv + 1);
    if (sub == "qsa-attention") return run_qsa_attention(argc - 1, argv + 1);
    if (sub == "qsa-key-cache") return run_qsa_key_cache(argc - 1, argv + 1);
    if (sub == "gpu-memory") return run_gpu_memory(argc - 1, argv + 1);
    if (sub == "tp-reduce") return run_tp_reduce(argc - 1, argv + 1);
    std::fprintf(stderr, "unknown subcommand: %s\n", sub.c_str());
    usage();
    return 2;
}
