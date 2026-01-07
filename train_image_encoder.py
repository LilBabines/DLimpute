import lightning as L
import torch

from src.dataset.image_dataset import Basic_Datamodule
from src.models.image_models import ImageRegClassifModule, model_builder

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from torchvision.transforms import (
    Compose,
    RandomVerticalFlip,
    RandomGrayscale,
    ColorJitter,
    RandomResizedCrop,
)

torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    # test dataset

  
    augment = Compose([
        RandomResizedCrop((224, 224), scale=(0.8, 1.0)),
        RandomVerticalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        RandomGrayscale(p=0.2),
    ])


    dataset = Basic_Datamodule(
        train_csv="datasets/v0_fishmorph_1_2_bodylenght_things/train.csv",
        val_csv="datasets/v0_fishmorph_1_2_bodylenght_things/val.csv",
        dir_image_path="datasets/v0_fishmorph_1_2_bodylenght_things/images_fishmorph_1_2",
        augment=augment,
        use_cache=True,
        batch_size=36,
    )

    lightning_model = ImageRegClassifModule(backbone_name="resnet34", mlp_hidden_dims=[], lr=1e-5) 

    # print(lightning_model)
    
    trainning_name = "runs/image_reg_classif_model_resnet34_genus_250epochs"

    logger1  = TensorBoardLogger(trainning_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(trainning_name, name="logs", version="csv_logs")

    callbacks = [
        ModelCheckpoint(
            monitor="val/loss",
            dirpath=f"{trainning_name}/checkpoints",
            filename="best-{epoch:02d}",
            save_top_k=1,
            mode="min",
            save_last=True,
        )
    ]

    trainer = Trainer(
        max_epochs=250,
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
        callbacks=callbacks, # pyright: ignore[reportArgumentType]
    )

    #save hyperparameters config

    trainer.fit(lightning_model, datamodule=dataset )