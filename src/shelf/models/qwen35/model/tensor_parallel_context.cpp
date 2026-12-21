#include <shelf/models/qwen35/model/tensor_parallel_context.h>

#include <shelf/models/common/tensor_partition.h>
#include <shelf/runtime/tp/parallel_topology.h>

namespace shelf {
namespace qwen35 {

Result<Qwen35TensorParallelContext> make_qwen35_tensor_parallel_context(
    const Qwen35TextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head) {
    if (!::shelf::runtime::is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument("tp_rank out of range", __FILE__, __LINE__);
    }

    Qwen35TensorParallelContext ctx;
    ctx.tp_size = tp_size;
    ctx.tp_rank = tp_rank;

    std::uint32_t kv_replication = 1u;
    std::uint32_t kv_rank = 0u;
    if (tp_size > 1u) {
        Status st = models::require_tp_divisible(
            config.num_attention_heads, tp_size,
            "qwen35 tp requires num_attention_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::resolve_kv_head_replication(
            config.num_key_value_heads, tp_size, tp_rank, kv_replication, kv_rank);
        if (!st.ok()) return st;
        st = models::require_tp_divisible(
            config.linear_num_key_heads, tp_size,
            "qwen35 tp requires linear_num_key_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::require_tp_divisible(
            config.linear_num_value_heads, tp_size,
            "qwen35 tp requires linear_num_value_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::require_tp_divisible(
            config.ffn.intermediate_size, tp_size,
            "qwen35 tp requires intermediate_size divisible by tp_size");
        if (!st.ok()) return st;
    }

    ctx.local_attention_heads = static_cast<std::uint32_t>(config.num_attention_heads / tp_size);
    ctx.local_key_value_heads =
        static_cast<std::uint32_t>((config.num_key_value_heads * kv_replication) / tp_size);
    ctx.local_gdn_key_heads = static_cast<std::uint32_t>(config.linear_num_key_heads / tp_size);
    ctx.local_gdn_value_heads = static_cast<std::uint32_t>(config.linear_num_value_heads / tp_size);
    ctx.local_intermediate_size =
        static_cast<std::uint32_t>(config.ffn.intermediate_size / tp_size);

    if (tp_size == 1u || config.tie_word_embeddings || !vocab_parallel_lm_head) {
        ctx.local_vocab_size = static_cast<std::uint32_t>(config.vocab_size);
        ctx.vocab_parallel_lm_head = false;
        return ctx;
    }

    if (config.vocab_size == 0u) {
        return Status::invalid_argument("qwen35 vocab_size must be non-zero", __FILE__, __LINE__);
    }
    Status vocab_status = models::require_tp_divisible(
        config.vocab_size, tp_size, "qwen35 tp requires vocab_size divisible by tp_size");
    if (!vocab_status.ok()) return vocab_status;

    ctx.local_vocab_size = static_cast<std::uint32_t>(config.vocab_size / tp_size);
    ctx.vocab_parallel_lm_head = true;
    return ctx;
}

}
}
