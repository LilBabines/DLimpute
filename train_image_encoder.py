import lightning as L
import torch

from src.dataset.image_dataset import ImageTabularDatamodule #ImageTabularDatamodule
from src.models.image_models import ImageRegClassifModule #ImageModule # 

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from torchvision.transforms import (
    Compose,
    RandomVerticalFlip,
    RandomGrayscale,
    ColorJitter,
    RandomResizedCrop,
    Normalize,
    Resize
)
torch.autograd.set_detect_anomaly(True)
torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    # test dataset

    csv_path = "datasets/dataset_multimodal_v1/train_val_dataset_30_traits_zscore_preprocess.csv"
    dir_image_path = "datasets/dataset_multimodal_v1/preprocess_fishmorph_1_2"

    augment_train = Compose([
        RandomResizedCrop((224, 224), scale=(0.5, 1.0)),
        RandomVerticalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        RandomGrayscale(p=0.2),
        Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ])

    augment_val = Compose([
        Resize((224, 224)),
        Normalize(mean=(0.485, 0.456, 0.406),   
                std=(0.229, 0.224, 0.225)), 
    ])

    datamodule = ImageTabularDatamodule(
        csv_file=csv_path,
        dir_image_path=dir_image_path,
        augment_train=augment_train,
        augment_val=augment_val,
        # copy_past_mask_augmentation=1,
        # n_features=30,
        batch_size=64,
        num_workers=8,
    )

    lightning_model = ImageRegClassifModule(
        # field_lengths_tabular=[1]*30,  #[2,2,3,3,5,3,5,2,2]+[1]*37
        # order_num_classes=39,
        # family_num_classes=167,
        # genus_num_classes=498,
        lambda_reg=2,
        lambda_classif=1,
        lr=1e-5,
    )

    # print(lightning_model)
    
    trainning_name = "runs/image/test_gpt_magic_image_data_ok_model_main"
    logger1  = TensorBoardLogger(trainning_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(trainning_name, name="logs", version="csv_logs")

    # callbacks = [
    #     ModelCheckpoint(
    #         monitor="val/r2_reconstruction",
    #         dirpath=f"{trainning_name}/checkpoints",
    #         filename="best-{epoch:02d}",
    #         save_top_k=1,
    #         mode="min",
    #         save_last=True,
    #     )
    # ]

    trainer = Trainer(
        num_sanity_val_steps=-1,
        max_epochs=500,
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision=32,
        # callbacks=callbacks, # pyright: ignore[reportArgumentType]
        # gradient_clip_val=1.0,
        # gradient_clip_algorithm="norm",
    )

    #save hyperparameters config

    trainer.fit(lightning_model, datamodule=datamodule )