#include <shelf/models/register_runners.h>

#include <shelf/models/hy4_flash/runner.h>
#include <shelf/models/inkling2/runner.h>
#include <shelf/models/mistral5/runner.h>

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
    return Status::make_ok();
}

}
