from .deepseek_v3 import DeepseekV3Model
from .deepseek_v4 import DeepseekV4Model
from .dflash import DFlashModel
from .dflash2 import DFlash2Model
from .gemma2 import Gemma2Model
from .gemma3 import Gemma3Model, Gemma3TextModel
from .gemma4 import Gemma4TextModel, Gemma4UnifiedTextModel
from .glm4 import Glm4Model
from .glm4_moe import Glm4MoeModel
from .glm4v import Glm4VModel
from .glm4v_moe import Glm4VMoeModel
from .glm4_moe_lite import Glm4MoeLiteModel
from .glm_moe_dsa import GlmMoeDsaModel
from .glm5_next import Glm5NextModel
from .hunyuan_v1_dense import HunYuanDenseV1Model
from .hy_v3 import HyV3Model
from .llama import LlamaModel
from .ministral3 import Ministral3Model
from .mistral import MistralModel
from .mistral3 import Mistral3Model
from .mistral5 import Mistral5Model
from .mixtral import MixtralModel
from .muse_glimmer import MuseGlimmerTextModel
from .muse_glimmer_assistant import MuseGlimmerAssistantModel
from .qwen2 import Qwen2Model
from .qwen2_5_vl import Qwen2_5VLModel
from .qwen2_vl import Qwen2VLModel
from .qwen3 import Qwen3Model
from .qwen3_5 import Qwen3_5Model, Qwen3_5VLModel
from .qwen4_exp import Qwen4ExpModel, Qwen4MoeModel
from .qwen3_moe import Qwen3MoeModel
from .qwen3_next import Qwen3NextModel
from .qwen3_vl import Qwen3VLModel
from .qwen3_vl_moe import Qwen3VLMoeModel

ARCHITECTURES = {
    m.config_class.arch_string: {
        "architecture": m.config_class.arch_string,
        "config_class": m.config_class,
        "model_class": m,
    } for m in [
        DeepseekV3Model,
        DeepseekV4Model,
        DFlashModel,
        DFlash2Model,
        Gemma2Model,
        Gemma3Model,
        Gemma3TextModel,
        Gemma4TextModel,
        Gemma4UnifiedTextModel,
        Glm4Model,
        Glm4MoeModel,
        Glm4VModel,
        Glm4VMoeModel,
        Glm4MoeLiteModel,
        GlmMoeDsaModel,
        Glm5NextModel,
        HunYuanDenseV1Model,
        HyV3Model,
        LlamaModel,
        Ministral3Model,
        MistralModel,
        Mistral3Model,
        Mistral5Model,
        MuseGlimmerTextModel,
        MuseGlimmerAssistantModel,
        MixtralModel,
        Qwen2Model,
        Qwen2_5VLModel,
        Qwen2VLModel,
        Qwen3Model,
        Qwen3_5Model,
        Qwen3_5VLModel,
        Qwen3MoeModel,
        Qwen3NextModel,
        Qwen3VLModel,
        Qwen3VLMoeModel,
        Qwen4ExpModel,
        Qwen4MoeModel,
    ]
}

def get_architectures():
    return ARCHITECTURES
