#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/quantization/quant_contract.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/inference/execution/selectors/elementwise_selector.h>
#include <shelf/inference/execution/selectors/embedding_selector.h>
#include <shelf/inference/execution/selectors/gdn_conv_selector.h>
#include <shelf/inference/execution/selectors/gdn_recurrence_selector.h>
#include <shelf/inference/execution/selectors/kv_append_selector.h>
#include <shelf/inference/execution/selectors/l2_normalize_selector.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/execution/selectors/rmsnorm_selector.h>
#include <shelf/inference/execution/selectors/rope_selector.h>
#include <shelf/inference/execution/selectors/sampling_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>

namespace shelf::execution {

using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::ValueDType;

namespace {
}  // namespace

::shelf::kernel::RmsNormDataType rmsnorm_kd(ValueDType d) {
    return d == ValueDType::F32 ? ::shelf::kernel::RmsNormDataType::F32
                                : ::shelf::kernel::RmsNormDataType::BF16;
}

}  // namespace shelf::execution
