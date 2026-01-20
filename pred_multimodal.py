import lightning as L
import torch

from src.dataset.multimodal_dataset import ImageTabularDatamodule, ImageTabularDataset
from src.models.multimodal import TIPCustomModule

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
    Normalize,
)

torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    
    csv_path = "datasets/dataset_multimodal_v1/dataset_traits_zscore_fishmorph3.csv"
    dir_image_path = "datasets/dataset_multimodal_v1/test_preprocess_fishmorph_3"


    ckpt_best_path = "runs/multimodal/from_pretrained_1augment__norm_img/checkpoints/best-epoch=495.ckpt"

    augment = Compose([
        Normalize(mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)),
    ])
    
    dataset_pred = ImageTabularDataset(
        data_frame_path=csv_path,
        dir_image_path=dir_image_path,
        augment=augment,
        stage='test',
        copy_past_mask_augmentation=1,
    )

    def seed_worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        dataset_pred.set_seed(seed)


    dataloader_pred = torch.utils.data.DataLoader(
        dataset_pred,
        batch_size=64,
        shuffle=False,
        num_workers=8,
        worker_init_fn=seed_worker_init_fn,
        persistent_workers=True,
        drop_last=False,
    )


    args= {
        'image_model_name': 'vit_small_patch32_224',
        'img_embedding_dim': 384,
        'embedding_dim': 512,
        'projection_dim': 128,
        'tabular_embedding_dim': 512,
        'multimodal_embedding_dim': 512,
        'multimodal_transformer_num_layers': 2,
        'temperature': 0.07,
        'lambda_0': 0.5,
        'field_lengths_tabular': [1]*30,
        'embedding_dropout': 0.1,
        'drop_rate': 0.1,
        'n_transformer_blocks': 4,
        'lr': 1e-4,
        'n_epochs':500,
        'weight_decay': 1e-5,
        'lambda_classif': 1,
        'lambda_recon': 3.0,
        'lambda_clip': 0.5,
    }
    # lightning_model = TIPCustomModule( hparams=args)

    lightning_model = TIPCustomModule.load_from_checkpoint(ckpt_best_path, hparams=args, weights_only=True,strict=False)

    predict_name = "runs/multimodal/predict/from_pretrained_1augment__norm_img"

    logger1  = TensorBoardLogger(predict_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(predict_name, name="logs", version="csv_logs")


    trainer = Trainer(
        max_epochs=args['n_epochs'],
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
    )

    all_predictions = []

    for k in range(30):

        seed = 1234 + k

        dataset_pred = ImageTabularDataset(
        data_frame_path=csv_path,
        dir_image_path=dir_image_path,
        augment=augment,
        stage='test',
        copy_past_mask_augmentation=1,
        seed=seed,
        )

        def seed_worker_init_fn(worker_id):
            seed = torch.initial_seed() % 2**32
            dataset_pred.set_seed(seed)


        dataloader_pred = torch.utils.data.DataLoader(
            dataset_pred,
            batch_size=64,
            shuffle=False,
            num_workers=8,
            worker_init_fn=seed_worker_init_fn,
            persistent_workers=True,
            drop_last=False,
        )

        dataset_pred.set_seed(seed)

        preds = trainer.predict(
            lightning_model,
            dataloaders=dataloader_pred
        )

        all_predictions.append(preds)

        dataset_pred.save_mask_choose(f"{predict_name}/mask_choose_seed_{k}.pt")

