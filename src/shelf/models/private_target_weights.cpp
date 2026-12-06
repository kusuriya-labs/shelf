#include <shelf/models/private_target_weights.h>

#include <shelf/models/model_descriptor.h>
#include <shelf/weights/weight_store.h>

#include <string>

namespace shelf::models {

Status load_private_target_weights(const std::string& model_dir,
                                   gpu::GpuArena& arena,
                                   hipStream_t stream,
                                   shelf::weights::MatrixWeight& lm_head,
                                   shelf::weights::MatrixWeight& embed_tokens,
                                   bool load_lm_head,
                                   bool load_embed_tokens) {
    if (!load_lm_head && !load_embed_tokens) return Status::make_ok();

    std::string lm_head_name = "model.language_model.lm_head.weight";
    std::string embed_name = "model.language_model.embed_tokens.weight";
    auto probe = probe_model(model_dir);
    if (probe.ok()) {
        if (!probe.value().capabilities.lm_head_tensor_name.empty()) {
            lm_head_name = probe.value().capabilities.lm_head_tensor_name;
        }
        if (!probe.value().capabilities.embed_tensor_name.empty()) {
            embed_name = probe.value().capabilities.embed_tensor_name;
        }
    }

    auto store_res = shelf::weights::WeightStore::open(model_dir, false);
    if (!store_res.ok()) return store_res.status();
    const shelf::weights::WeightStore store = store_res.release();

    if (load_lm_head) {
        shelf::weights::MatrixLoadRequest req;
        req.logical_name = lm_head_name;
        auto lm = store.load_matrix(req, arena, nullptr, stream);
        if (!lm.ok()) return lm.status();
        lm_head = lm.release();
    }
    if (load_embed_tokens) {
        shelf::weights::MatrixLoadRequest req;
        req.logical_name = embed_name;
        auto embed = store.load_matrix(req, arena, nullptr, stream);
        if (!embed.ok()) return embed.status();
        embed_tokens = embed.release();
    }
    return Status::make_ok();
}

}
