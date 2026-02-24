import lightning as L
import torch

from src.dataset.multimodal_dataset import ImageTabularDatamodule
from src.models.multimodal import MultimodalModule

from src.models.image_models import ImageModule # 
from src.models.tabular_models import TabularModule
from src.models.utils import load_state_dict_exclude

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from torchvision.transforms import (
    Compose,
    RandomVerticalFlip,
    RandomHorizontalFlip,
    RandomGrayscale,
    ColorJitter,
    RandomResizedCrop,
    Resize,
    Normalize,
)

torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    
    csv_path = "datasets/larve/preprocessed_always_image_v0_perfect.csv"
    dir_image_path = "datasets/larve"

    augment_train = Compose([
        RandomResizedCrop((224, 224), scale=(0.6, 1.0)),
        RandomVerticalFlip(p=0.5),
        RandomHorizontalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        RandomGrayscale(p=0.5),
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
        n_features=46,
        batch_size=124,
        copy_past_mask_augmentation=1,
        num_workers=8,
    )
    

    # img_lit = ImageModule(
    #     field_lengths_tabular= [1]*30,
    #     order_num_classes=37,
    #     family_num_classes=213,
    #     genus_num_classes=1899,
    #     train_genus=True,
    # )
    flt = [2,2,3,3,5,3,5,2,2]+[1]*37
    n_order = 33
    n_family = 113
    n_genus = 384

    img_lit = ImageModule(
        field_lengths_tabular= flt,
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=True,
    )
    load_state_dict_exclude(img_lit,ckpt_path="runs/larve/image/new_way_perfect__/checkpoints/best-epoch=0.ckpt",
                            exclude_keys=( "classifier_order.", "classifier_family.","classifier_genus."))


    tab_lit = TabularModule(
        field_lengths_tabular= flt,
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=True,
    )
    load_state_dict_exclude(tab_lit, ckpt_path="runs/larve/tabular/new_way_1/checkpoints/best-epoch=898.ckpt",
                            exclude_keys=("orderPredictor","familyPredictor","genusPredictor"))

    lightning_model = MultimodalModule(
        img_lit=img_lit,
        tab_lit=tab_lit,
        field_lengths_tabular= flt,
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=True,
        lr=1e-4,
        lambda_clip=0.5,
        lambda_classif=1.0,
        lambda_mask=3,
        freeze_encoders=False,
        lambda_encoders=1,
    )

    
    training_name = "runs/larve/multimodal/only_pair"

    logger1  = TensorBoardLogger(training_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(training_name, name="logs", version="csv_logs")

    callbacks = [
        ModelCheckpoint(
            monitor="val/r2_reconstruction",
            dirpath=f"{training_name}/checkpoints",
            filename="best-{epoch}",
            save_top_k=1,
            mode="min",
            save_last=True)]

    trainer = Trainer(
        max_epochs=500,
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
        callbacks=callbacks, # pyright: ignore[reportArgumentType]
    )

    #save hyperparameters config

    trainer.fit(lightning_model, datamodule=datamodule )