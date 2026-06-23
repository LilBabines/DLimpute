import torch
import pandas as pd
from typing import Optional
from torch.utils.data import DataLoader, Dataset
import lightning as L
import os
from tqdm import tqdm
import numpy as np


def enable_mc_dropout(model: torch.nn.Module):
    """Set all Dropout layers to train mode (active), keep everything else in eval."""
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

    con_flat = con_pred.squeeze(-1)
    for j in range(num_con):
        idx = mask_con[:, j]
        if idx.any():
            preds[idx, num_cat + j] = con_flat[idx, j]
            confs[idx, num_cat + j] = 1.0

    for j, logits in enumerate(cat_pred_list):
        idx = mask_cat[:, j]
        if idx.any():
            probs = torch.softmax(logits[idx], dim=-1)
            max_prob, max_idx = probs.max(dim=-1)
            preds[idx, j] = max_idx.float()
            confs[idx, j] = max_prob

    return preds, confs


def mc_aggregate(mc_preds: torch.Tensor, nan_mask: torch.Tensor, num_cat: int, num_con: int):
    """Aggregate multiple MC dropout passes into a single prediction + confidence.

    Args:
        mc_preds: (N_mc, B, T) stacked raw predictions from reconstruct_raw
        nan_mask: (B, T) boolean mask of originally missing values
        num_cat:  number of categorical columns (first num_cat cols)
        num_con:  number of continuous columns

    Returns:
        result:     (B, T) aggregated predictions (NaN where not missing)
        confidence: (B, T) confidence scores
                    - continuous: std across MC passes (lower = more confident)
                    - categorical: agreement ratio (higher = more confident)
    """
    B, T = nan_mask.shape
    device = mc_preds.device
    result = torch.full((B, T), float("nan"), device=device)
    confidence = torch.full((B, T), float("nan"), device=device)

    # continuous: mean prediction, std as uncertainty
    for j in range(num_con):
        col = num_cat + j
        idx = nan_mask[:, col]
        if idx.any():
            vals = mc_preds[:, idx, col]  # (N_mc, n_missing)
            result[idx, col] = vals.mean(dim=0)
            confidence[idx, col] = vals.std(dim=0)

    # categorical: majority vote, agreement ratio as confidence
    for j in range(num_cat):
        idx = nan_mask[:, j]
        if idx.any():
            votes = mc_preds[:, idx, j]  # (N_mc, n_missing)
            mode_val = votes.mode(dim=0).values
            agreement = (votes == mode_val.unsqueeze(0)).float().mean(dim=0)
            result[idx, j] = mode_val
            confidence[idx, j] = agreement

    return result, confidence


def predict_with_mc(
    forward_fn,
    features: torch.Tensor,
    nan_mask: torch.Tensor,
    num_cat: int,
    num_con: int,
    n_mc: int = 1,
):
    """Run prediction with optional MC dropout.

    Args:
        forward_fn: callable that returns a dict with 'con_mask_pred' and 'cat_mask_pred'
        features:   (B, T) input features
        nan_mask:   (B, T) boolean mask of NaN positions
        num_cat:    number of categorical columns
        num_con:    number of continuous columns
        n_mc:       number of MC passes (1 = deterministic)

    Returns:
        If n_mc <= 1: (B, T) reconstructed features
        If n_mc > 1:  ((B, T) result, (B, T) confidence)
    """
    if n_mc <= 1:
        out = forward_fn()
        return reconstruct(
            features, out["con_mask_pred"], out["cat_mask_pred"],
            nan_mask, num_cat, num_con,
        )

    mc_preds = []
    for _ in range(n_mc):
        out = forward_fn()
        preds, _ = reconstruct_raw(
            out["con_mask_pred"], out["cat_mask_pred"],
            nan_mask, num_cat, num_con,
        )
        mc_preds.append(preds)

    mc_preds = torch.stack(mc_preds)
    return mc_aggregate(mc_preds, nan_mask, num_cat, num_con)


def impute_dataframe(
    datamodule: L.LightningDataModule,
    model: L.LightningModule,
    trainer: L.Trainer,
    n_mc: int = 1,
    con_max_std: float = None,
    cat_min_agreement: float = None,
) -> pd.DataFrame:
    """Impute missing values with Trainer.predict() and write them back in the
    ORIGINAL units / labels (continuous de-standardised, categoricals decoded).
 
    Works with the preprocessor-based pipeline: feature column order comes from
    datamodule.preprocessor.feature_order (categoricals first, then continuous,
    NOT the raw CSV order), and predictions are inverse-transformed before being
    placed back into the dataframe at the missing cells only.
    """
    model.n_mc = n_mc
    if n_mc > 1:
        model.eval()
        enable_mc_dropout(model)
 
    batches = trainer.predict(model, dataloaders=datamodule, ckpt_path="best")
 
    if n_mc <= 1:
        imputed = torch.cat(batches, dim=0).numpy()       # (N, H) preprocessed space
        confidence = None
    else:
        results, confs = zip(*batches)
        imputed = torch.cat(results, dim=0).numpy()       # (N, H)
        confidence = torch.cat(confs, dim=0).numpy()       # (N, H)
 
    pre = datamodule.preprocessor
    feature_cols = pre.feature_order                       # tensor/model column order
    num_cat = pre.num_cat
 
    ds = datamodule.predict_dataset
    dataframe = ds.data_frame
    missing_mask = ds.mask.numpy()                         # (N, H) in feature_order
    observed = ds.features.numpy()                         # preprocessed inputs (NaN/-1 = missing)
 
    # complete preprocessed matrix (prediction at missing cells, observed elsewhere),
    # then invert to original units/labels in original column order.
    filled_pre = np.where(missing_mask, imputed, observed)
    df_back = pre.inverse_transform_features(
        torch.as_tensor(filled_pre, dtype=torch.float32)
    )
 
    df_out = dataframe.copy()
    n_filled = 0
    n_rejected = 0
    for j, col in enumerate(feature_cols):
        m = missing_mask[:, j]
        if not m.any():
            continue
        row_idx = np.where(m)[0]
 
        if confidence is not None:
            is_cat = j < num_cat
            conf_j = confidence[m, j]
            if is_cat and cat_min_agreement is not None:
                accept = conf_j >= cat_min_agreement
            elif (not is_cat) and con_max_std is not None:
                accept = conf_j <= con_max_std
            else:
                accept = np.ones_like(conf_j, dtype=bool)
        else:
            accept = np.ones(len(row_idx), dtype=bool)
 
        sel = row_idx[accept]
        df_out.iloc[sel, df_out.columns.get_loc(col)] = df_back[col].to_numpy()[sel]
        n_filled += int(accept.sum())
        n_rejected += int((~accept).sum())
 
    remaining = df_out[feature_cols].isna().sum().sum()
    print(f"Filled {n_filled} values. Rejected {n_rejected}. Remaining NaN: {remaining}")
 
    if confidence is not None:
        df_conf = pd.DataFrame(confidence, columns=feature_cols, index=dataframe.index)
        df_out.attrs["confidence"] = df_conf
 
    return df_out

