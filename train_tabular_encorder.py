import torch
from src.utils.builder import build_multimodule, build_trainer, build_multi_datamodule
from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig


@hydra.main(version_base="1.3", config_path="config", config_name="config_tabular")
def main(cfg: DictConfig):
    print("OUTPUT DIR : ", HydraConfig.get().runtime.output_dir)
    torch.set_float32_matmul_precision('medium')

    trainer = build_trainer(cfg)
    lightning_multimodal = build_multimodule(cfg)
    datamodule = build_multi_datamodule(cfg)
    trainer.fit(lightning_multimodal, datamodule=datamodule )


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    
    datamodule = Tabular_Datamodule(
        csv_file="datasets/larve/preprocessed_always_image_v0_perfect.csv",
        batch_size=256,
        copy_past_mask_augmentation=1,
        n_features=46,
    )

    args = {
        'field_lengths_tabular':  [2,2,3,3,5,3,5,2,2]+[1]*37,#  [1]*30,

        'order_num_classes': 49, #37, # #
        'family_num_classes': 278, #213, #
        'genus_num_classes': 1621, #1899, #
        'train_genus': True,
        'lr': 5.0e-05,
        'tabular_embedding_dim': 512,
        'embedding_dropout': 0.1,
        'drop_rate': 0.1,
        'n_transformer_blocks': 4,
    }

    lightning_model = TabularModule( **args, )

    training_name = "runs/larve/tabular/always_image_v0_perfect"

    logger1  = TensorBoardLogger(training_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(training_name, name="logs", version="csv_logs")

    callbacks = [
        ModelCheckpoint(
            monitor="val/r2_reconstruction",
            dirpath=f"{training_name}/checkpoints",
            filename="best-{epoch:02d}",
            save_top_k=1,
            mode="max",
            save_last=True,
        )
    ]

    trainer = Trainer(
        max_epochs=1000,
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
        callbacks=callbacks, # pyright: ignore[reportArgumentType]
    )

    #save hyperparameters config
    # trainer.logger.log_hyperparams(args)

    trainer.fit(lightning_model, datamodule=datamodule )