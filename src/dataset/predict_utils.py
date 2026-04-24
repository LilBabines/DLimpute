import torch
import pandas as pd
from typing import  Optional
from torch.utils.data import DataLoader, Dataset
import lightning as L
import os
from tqdm import tqdm
import numpy as np


def enable_mc_dropout(model: torch.nn.Module):
    """Set all Dropout layers to train mode (active), keep everything else in eval."""

    print(model.modules())
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            
            m.train()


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

def reconstruct_raw(con_pred, cat_pred_list, mask, num_cat, num_con):
    """
    Return raw predictions (no argmax for cat) as a single (B, T) tensor.
    For cat columns: probability of the top class (max softmax).
    For con columns: predicted value.
    Also returns a confidence tensor.
    """
    B, T = mask.shape
    mask_cat = mask[:, :num_cat]
    mask_con = mask[:, num_cat:]

    preds = torch.full((B, T), float("nan"), device=con_pred.device)
    confs = torch.full((B, T), float("nan"), device=con_pred.device)

    # continuous: value = prediction, confidence will come from variance across MC runs
    con_flat = con_pred.squeeze(-1)
    for j in range(num_con):
        idx = mask_con[:, j]
        if idx.any():
            preds[idx, num_cat + j] = con_flat[idx, j]
            confs[idx, num_cat + j] = 1.0  # placeholder, real conf from MC variance

    # categorical: value = argmax, confidence = max softmax prob
    for j, logits in enumerate(cat_pred_list):
        idx = mask_cat[:, j]
        if idx.any():
            probs = torch.softmax(logits[idx], dim=-1)
            max_prob, max_idx = probs.max(dim=-1)
            preds[idx, j] = max_idx.float()
            confs[idx, j] = max_prob

    return preds, confs

def impute_dataframe(
    datamodule: L.LightningDataModule,
    model: L.LightningModule,
    trainer: L.Trainer,
    n_mc: int = 1,
    con_max_std: float = None,
    cat_min_agreement: float = None,
) -> pd.DataFrame:
    """
    Impute missing values using Trainer.predict().

    Args:
        datamodule:        LightningDataModule with predict_dataset
        model:             LightningModule with predict_step
        trainer:           Lightning Trainer
        n_mc:              number of MC Dropout passes (1 = no MC, deterministic)
        con_max_std:       if set, reject continuous imputations with std > this threshold
        cat_min_agreement: if set, reject categorical imputations with agreement < this (e.g. 0.6)

    Returns:
        df_out: DataFrame with imputed values (rejected imputations stay NaN)
    """
    # configure MC dropout
    model.n_mc = n_mc
    if n_mc > 1:
        model.eval()
        enable_mc_dropout(model)

    batches = trainer.predict(model, dataloaders=datamodule)

    if n_mc <= 1:
        imputed = torch.cat(batches, dim=0).numpy()
        confidence = None
    else:
        results, confs = zip(*batches)
        imputed = torch.cat(results, dim=0).numpy()
        confidence = torch.cat(confs, dim=0).numpy()

    # fill DataFrame
    dataframe = datamodule.predict_dataset.data_frame
    feature_cols = dataframe.columns[:datamodule.n_features].tolist()
    missing_mask = datamodule.predict_dataset.mask.numpy()

    df_out = dataframe.copy()
    n_filled = 0
    n_rejected = 0
    num_cat = model.num_cat

    for j, col in enumerate(feature_cols):
        m = missing_mask[:, j]
        if not m.any():
            continue

        if confidence is not None:
            is_cat = j < num_cat
            conf_j = confidence[m, j]

            if is_cat and cat_min_agreement is not None:
                accept = conf_j >= cat_min_agreement
            elif not is_cat and con_max_std is not None:
                accept = conf_j <= con_max_std
            else:
                accept = np.ones_like(conf_j, dtype=bool)

            row_idx = np.where(m)[0]
            df_out.iloc[row_idx[accept], j] = imputed[row_idx[accept], j]
            n_filled += accept.sum()
            n_rejected += (~accept).sum()
        else:
            df_out.loc[m, col] = imputed[m, j]
            n_filled += m.sum()

    remaining = df_out[feature_cols].isna().sum().sum()
    print(f"Filled {n_filled} values. Rejected {n_rejected}. Remaining NaN: {remaining}")

    # save confidence map if MC was used
    if confidence is not None:
        df_conf = pd.DataFrame(confidence, columns=feature_cols, index=dataframe.index)
        df_out.attrs["confidence"] = df_conf

    return df_out