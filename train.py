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

    if modality == 'multimodal':
        datamodule = build_multi_datamodule(cfg)
        ltg_module = build_multimodule(cfg, datamodule)
    elif modality == 'image':
        datamodule = build_image_datamodule(cfg)
        ltg_module = build_imagemodule(cfg, datamodule)
    elif modality == "tabular":
        datamodule = build_tabular_datamodule(cfg)
        ltg_module = build_tabularmodule(cfg, datamodule)
    else:
        raise Exception(f"Modality not implemented : {modality}, multimodal & image & tabular available")

    trainer.fit(ltg_module, datamodule=datamodule)


if __name__ == "__main__":
    main()