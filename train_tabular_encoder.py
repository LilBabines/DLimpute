import lightning as L
import torch

from src.dataset.tabular_dataset import Tabular_Datamodule
from src.models.tabular_models import TabularModule

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint

torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    
    datamodule = Tabular_Datamodule(
        csv_file="datasets/dataset_traits_selected__3_zscore.csv",
        batch_size=256,
        copy_past_mask_augmentation=0.5,
    )

    lightning_model = TabularModule( num_con=30, lr=5e-5
                                    )

    training_name = "runs/tabular_model_30features_250epochs_lr5e-5_cpma05_droptout01"

    logger1  = TensorBoardLogger(training_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(training_name, name="logs", version="csv_logs")

    callbacks = [
        ModelCheckpoint(
            monitor="val/loss_total",
            dirpath=f"{training_name}/checkpoints",
            filename="tabular_model_30features-{epoch:02d}-{val/loss_total:.2f}--lr{lr:.6f}",
            save_top_k=1,
            mode="min",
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

    trainer.fit(lightning_model, datamodule=datamodule )