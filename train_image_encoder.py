import torch
from src.utils.builder import build_imagemodule, build_trainer, build_image_datamodule
from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.3", config_path="config", config_name="config_image")
def main(cfg: DictConfig):
    print("OUTPUT DIR : ", HydraConfig.get().runtime.output_dir)
    torch.set_float32_matmul_precision('medium')

    trainer = build_trainer(cfg)
    lightning_img = build_imagemodule(cfg)

    #same for multi img is trained on tabular reconstruction
    datamodule = build_image_datamodule(cfg)

    trainer.fit(lightning_img, datamodule=datamodule )


if __name__ == "__main__":
    main()

