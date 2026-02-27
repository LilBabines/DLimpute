import torch
from src.utils.builder import build_multimodule, build_trainer, build_multi_datamodule, \
                            build_imagemodule, build_image_datamodule, \
                            build_tabular_datamodule, build_tabularmodule

from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.3", config_path="config", config_name="config")
def main(cfg: DictConfig):
    print("OUTPUT DIR : ", HydraConfig.get().runtime.output_dir)
    modality = HydraConfig.get().runtime.choices.modality  # "multimodal", "image", "tabular"
    torch.set_float32_matmul_precision('medium')

    trainer = build_trainer(cfg)

    if modality=='multimodal':
        ltg_module = build_multimodule(cfg)
        datamodule = build_multi_datamodule(cfg)

    elif modality=='image':
        ltg_module = build_imagemodule(cfg)
        datamodule = build_image_datamodule(cfg)
    
    elif modality=="tabular":
        ltg_module=build_tabularmodule(cfg)
        datamodule=build_tabular_datamodule(cfg)
    else :
        raise Exception(f"Modality not implements : {modality}, mulimodal & image & tabular available")

    
    trainer.fit(ltg_module, datamodule=datamodule )


if __name__ == "__main__":
    main()

