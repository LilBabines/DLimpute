import lightning as L
import torch

from src.dataset.multimodal_dataset import ImageTabularDatamodule
from src.models.multimodal import TIPCustomModule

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
    
    csv_path = "datasets/dataset_multimodal_v1/dataset_traits_selected__3_zscore.csv"
    dir_image_path = "datasets/dataset_multimodal_v1/preprocess_fishmorph_1_2"

    augment = Compose([
        RandomResizedCrop((224, 224), scale=(0.8, 1.0)),
        RandomVerticalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        RandomGrayscale(p=0.2),
    ])

    datamodule = ImageTabularDatamodule(
        csv_file=csv_path,
        dir_image_path=dir_image_path,
        augment=augment,
        batch_size=64,
        copy_past_mask_augmentation=0.5,
        num_workers=8,
    )

    # unit test
    args= {
        'image_model_name': 'vit_small_patch32_224',
        'embedding_dim': 512,
        'projection_dim': 128,
        'tabular_embedding_dim': 512,
        'multimodal_embedding_dim': 512,
        'multimodal_transformer_num_layers': 2,
        'temperature': 0.07,
        'lambda_0': 0.5,
        'num_con_tabular': 30,
        'embedding_dropout': 0.1,
        'drop_rate': 0.1,
        'n_transformer_blocks': 4,
        'lr': 1e-4,
        'n_epochs':500,
        'weight_decay': 1e-5,
        'l_clip_loss': 0.5,
        'l_recon_loss': 1.0,
        'l_taxa_loss': 1.0,
    }

    lightning_model = TIPCustomModule(args)


    training_name = "runs/multimodal/augment"

    logger1  = TensorBoardLogger(training_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(training_name, name="logs", version="csv_logs")

    callbacks = [
        ModelCheckpoint(
            monitor="val/total_loss",
            dirpath=f"{training_name}/checkpoints",
            filename="best-{epoch}",
            save_top_k=1,
            mode="min",
            save_last=True,
        )
    ]

    trainer = Trainer(
        max_epochs=args['n_epochs'],
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
        callbacks=callbacks, # pyright: ignore[reportArgumentType]
    )

    #save hyperparameters config

    trainer.fit(lightning_model, datamodule=datamodule )