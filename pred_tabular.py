import lightning as L
import torch

from src.dataset.tabular_dataset import Tabular_Datamodule, TabularDataset
from src.models.tabular_models import TabularModule

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint

import pandas as pd

torch.set_float32_matmul_precision('medium')

if __name__ == "__main__":
    
    datamodule = Tabular_Datamodule(
        csv_file="datasets/dataset_traits_selected__3_zscore.csv",
        batch_size=256,
        copy_past_mask_augmentation=0.5,
    )

    lightning_model = TabularModule.load_from_checkpoint("runs/tabular/pt_tabular/checkpoints/best-epoch=186.ckpt", 
                                                         {"num_con": 30, "lr": 5e-5} )

    training_name = "runs/tabular/predict_tabular"

    logger1  = TensorBoardLogger(training_name, name="logs", version="tb_logs")
    logger2 = CSVLogger(training_name, name="logs", version="csv_logs")

    trainer = Trainer(
        max_epochs=1000,
        logger=[logger1, logger2],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=1,
        # precision="16-mixed",
    )

    #save hyperparameters config

    trainer.validate(lightning_model, datamodule=datamodule )

    df = pd.read_csv("datasets/dataset_multimodal_v1/dataset_traits_zscore_fishmorph3.csv")
    dataset_pred = TabularDataset(
        df,
        copy_past_mask_augmentation=1,
    )

    def seed_worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        dataset_pred.set_seed(seed)

    dataloader_pred = torch.utils.data.DataLoader(
        dataset_pred,
        batch_size=64,
        shuffle=False,
        worker_init_fn=seed_worker_init_fn,
        num_workers=8,
        persistent_workers=True,
        drop_last=False,
    )

    

    all_predictions = []

    for k in range(15):
        seed = 1234 + k
        dataset_pred.set_seed(seed)

        preds = trainer.predict(
            lightning_model,
            dataloaders=dataloader_pred
        )

        all_predictions.append(preds)

