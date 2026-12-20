from .dflash import DFlashConfig, DFlashModel


class MuseGlimmerAssistantConfig(DFlashConfig):
    arch_string = "MuseGlimmerAssistantModel"
    tap_shift = 0

    def __init__(self, directory: str, **kwargs):
        super().__init__(
            directory,
            model_classes={"text": MuseGlimmerAssistantModel},
            **kwargs,
        )
        if self.is_causal is None:
            self.is_causal = False


class MuseGlimmerAssistantModel(DFlashModel):
    config_class = MuseGlimmerAssistantConfig
    key_fc = "encoder.fc"
    key_fc_norm = "encoder.output_norm_enc"
