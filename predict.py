import torch
import pandas as pd
from src.dataset.predict_utils import impute_dataframe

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

    df_imputed = impute_dataframe(
        datamodule, ltg_module, trainer,
        n_mc=100,
        # con_max_std=0.3,
        # cat_min_agreement=0,
    )

    # accéder aux scores de confiance
    df_confidence = df_imputed.attrs["confidence"]

    df_imputed.to_csv(HydraConfig.get().runtime.output_dir+"/predict_imputation.csv", index=False)
    df_confidence.to_csv(HydraConfig.get().runtime.output_dir+"/confidence_imputation.csv", index=False)

if __name__ == "__main__":

    main()
    


