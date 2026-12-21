#include <shelf/models/register_runners.h>

#include <shelf/models/hunyuan_dense/runner.h>
#include <shelf/models/hy4_flash/runner.h>
#include <shelf/models/inkling2/runner.h>
#include <shelf/models/mistral5/runner.h>
#include <shelf/models/muse_glimmer/runner.h>
#include <shelf/models/plamo3/runner.h>
#include <shelf/models/qwen35/runner.h>
#include <shelf/models/qwen4/runner.h>

namespace shelf::models {

Status register_builtin_runners(engine::ModelRegistry& registry) {
    Status st = mistral5::register_mistral5_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = hy4::register_hy4_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = inkling2::register_inkling2_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = hunyuan_dense::register_hunyuan_dense_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = plamo3::register_plamo3_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = muse_glimmer::register_muse_glimmer_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = qwen35::register_qwen35_runner(registry);
    if (!st.ok()) {
        return st;
    }
    st = qwen4::register_qwen4_runner(registry);
    if (!st.ok()) {
        return st;
    }
    return Status::make_ok();
}

}
