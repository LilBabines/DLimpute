import torch
from src.dataset.predict_utils import impute_dataframe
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
    

    try:
    
        trainer.fit(ltg_module, datamodule=datamodule)

    except KeyboardInterrupt:
        print("\n[CTRL+C] time to impute with best weights")

    # ---------------------------------------------------------------- IMPUTE
    # On impute avec les poids entraînés (en mémoire). Pour forcer le meilleur
    # checkpoint plutôt que la dernière époque, ajoute ckpt_path="best" si ta
    # fonction impute_dataframe le transmet à trainer.predict.
    datamodule.setup("predict")
    result = impute_dataframe(
        datamodule, ltg_module, trainer,
        n_mc=100,
        con_max_std=None,
        cat_min_agreement=None,
    )

    results = result if isinstance(result, dict) else {modality: result}
    for name, df in results.items():
        df.to_csv(f"{out}/predict_imputation_{name}.csv", index=False)
        if "confidence" in df.attrs:
            df.attrs["confidence"].to_csv(f"{out}/confidence_imputation_{name}.csv", index=False)
        print("Wrote:", f"{out}/predict_imputation_{name}.csv")


if __name__ == "__main__":
    main()