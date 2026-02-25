import torch
from src.utils.builder import build_multimodule, build_trainer, build_multi_datamodule
from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.3", config_path="config", config_name="config_multi")
def main(cfg: DictConfig):
    print("OUTPUT DIR : ", HydraConfig.get().runtime.output_dir)
    torch.set_float32_matmul_precision('medium')

    trainer = build_trainer(cfg)
    lightning_multimodal = build_multimodule(cfg)
    datamodule = build_multi_datamodule(cfg)
    trainer.fit(lightning_multimodal, datamodule=datamodule )


if __name__ == "__main__":
    main()

