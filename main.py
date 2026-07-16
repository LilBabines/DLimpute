import torch
from src.dataset.predict_utils import impute_from_config, load_best_weights
from src.utils.builder import (
    build_trainer,
    build_multi_datamodule, build_image_datamodule, build_tabular_datamodule,
    build_multimodule, build_imagemodule, build_tabularmodule,
)
from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig


def build_datamodule(cfg: DictConfig, modality: str):
    if modality == "multimodal":
        return build_multi_datamodule(cfg)
    if modality == "image":
        return build_image_datamodule(cfg)
    if modality == "tabular":
        return build_tabular_datamodule(cfg)
    raise Exception(f"Modality not implemented : {modality}, multimodal & image & tabular available")


def build_module(cfg: DictConfig, modality: str, dm):
    if modality == "multimodal":
        return build_multimodule(cfg, dm)
    if modality == "image":
        return build_imagemodule(cfg, dm)
    if modality == "tabular":
        return build_tabularmodule(cfg, dm)
    raise Exception(f"Modality not implemented : {modality}")


@hydra.main(version_base="1.3", config_path="config", config_name="config")
def main(cfg: DictConfig):
    out = HydraConfig.get().runtime.output_dir
    print("OUTPUT DIR : ", out)
    modality = HydraConfig.get().runtime.choices.modality  # "multimodal" | "image" | "tabular"
    torch.set_float32_matmul_precision("medium")

    trainer = build_trainer(cfg)

    # ----------------------------------------------------------------- TRAIN
    # build_module charge déjà un ckpt si cfg.model.<modality>.ckpt_path est défini.
    datamodule = build_datamodule(cfg, modality)
    ltg_module = build_module(cfg, modality, datamodule)

    trainer.fit(ltg_module, datamodule=datamodule)

    # ---------------------------------------------------------------- IMPUTE
    # Charge les meilleurs poids (best checkpoint) puis impute selon cfg.prediction
    # (méthode marginal|conditional|none, n_mc, etc. -> config/prediction.yaml).
    load_best_weights(trainer, ltg_module)
    impute_from_config(cfg.prediction, datamodule, ltg_module, out, modality, trainer=trainer)


if __name__ == "__main__":
    main()