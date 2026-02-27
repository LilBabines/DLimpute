import torch
import pandas as pd
from typing import  Optional
from torch.utils.data import DataLoader, Dataset
import lightning as L
import os
from tqdm import tqdm

def reconstruct(features, con_pred, cat_pred_list, mask, num_cat, num_con):
    imputed = features.clone()
    mask_cat = mask[:, :num_cat]
    mask_con = mask[:, num_cat:]

    con_flat = con_pred.squeeze(-1)
    for j in range(num_con):
        idx = mask_con[:, j]
        if idx.any():
            imputed[idx, num_cat + j] = con_flat[idx, j]

    for j, logits in enumerate(cat_pred_list):
        idx = mask_cat[:, j]
        if idx.any():
            imputed[idx, j] = logits[idx].argmax(dim=-1).float()

    return imputed


def impute_dataframe(
    datamodule : L.LightningDataModule,
    model: L.LightningModule,
    trainer: L.Trainer,
) -> pd.DataFrame:
    """
    Impute missing values in df using Trainer.predict().

    Args:
        df:             DataFrame (first n_features cols = features)
        model:          TabularModule or MultimodalModule with predict_step
        n_features:     number of feature columns
        batch_size:     batch size
        images:         (N,3,H,W) tensor for multimodal
        augment:        optional image transform for multimodal
        trainer_kwargs: extra kwargs for L.Trainer (e.g. accelerator, devices)
    """

    batches = trainer.predict(model, dataloaders=datamodule)  # list of (B, T) tensors

    imputed = torch.cat(batches, dim=0).numpy()

    # fill only NaN positions
    dataframe = datamodule.predict_dataset.data_frame
    feature_cols = dataframe.columns[:datamodule.n_features].tolist()
    missing_mask = datamodule.predict_dataset.mask
    df_out = dataframe.copy()
    for j, col in enumerate(feature_cols):
        m = missing_mask[:, j].numpy()
        if m.any():
            df_out.loc[m, col] = imputed[m, j]

    print(f"Filled {missing_mask.sum().item()} values. "
          f"Remaining NaN: {df_out[feature_cols].isna().sum().sum()}")
    return df_out