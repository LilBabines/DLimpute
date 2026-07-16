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


def predict_multi_with_mc(
    encode_fn,
    head_fns: dict,
    features: torch.Tensor,
    nan_mask: torch.Tensor,
    num_cat: int,
    num_con: int,
    n_mc: int = 1,
):
    """Comme ``predict_with_mc`` mais pour PLUSIEURS têtes partageant les encodeurs.

    encode_fn() -> contexte partagé (ex: tokens tabulaires + sortie image),
                   recalculé à CHAQUE passe MC (dropout actif dessus).
    head_fns    : {nom: ctx -> dict avec 'con_mask_pred' / 'cat_mask_pred'}.

    Les encodeurs ne tournent donc qu'une fois par passe (au lieu d'une fois par
    tête). Retour : {nom: même format que predict_with_mc}
      - n_mc <= 1 : {nom: (B, T)}
      - n_mc  > 1 : {nom: ((B, T) result, (B, T) confidence)}
    """
    names = list(head_fns.keys())

    if n_mc <= 1:
        ctx = encode_fn()
        out = {}
        for name in names:
            o = head_fns[name](ctx)
            out[name] = reconstruct(
                features, o["con_mask_pred"], o["cat_mask_pred"], nan_mask, num_cat, num_con,
            )
        return out

    mc = {name: [] for name in names}
    for _ in range(n_mc):
        ctx = encode_fn()                       # encodeurs recalculés une seule fois par passe
        for name in names:
            o = head_fns[name](ctx)
            preds, _ = reconstruct_raw(
                o["con_mask_pred"], o["cat_mask_pred"], nan_mask, num_cat, num_con,
            )
            mc[name].append(preds)

    return {name: mc_aggregate(torch.stack(mc[name]), nan_mask, num_cat, num_con) for name in names}


def impute_dataframe(
    datamodule: L.LightningDataModule,
    model: L.LightningModule,
    trainer: L.Trainer,
    n_mc: int = 1,
    con_max_std: float = None,
    cat_min_agreement: float = None,
    ckpt_path=None,
) -> pd.DataFrame:
    """Impute missing values with Trainer.predict() and write them back in the
    ORIGINAL units / labels (continuous de-standardised, categoricals decoded).

    ``ckpt_path`` is forwarded to ``trainer.predict``: use ``"best"`` right after
    a fit to load the best checkpoint, or ``None`` (default) to use the model's
    current in-memory weights (e.g. already loaded from a checkpoint).

    Works with the preprocessor-based pipeline: feature column order comes from
    datamodule.preprocessor.feature_order (categoricals first, then continuous,
    NOT the raw CSV order), and predictions are inverse-transformed before being
    placed back into the dataframe at the missing cells only.
    """
    model.n_mc = n_mc
    if n_mc > 1:
        model.eval()
        enable_mc_dropout(model)
 
    batches = trainer.predict(model, dataloaders=datamodule, ckpt_path=ckpt_path)

    # Multi-modalités : chaque batch est un dict {modality: result} -> un DataFrame par clé.
    if len(batches) > 0 and isinstance(batches[0], dict):
        keys = list(batches[0].keys())
        return {
            k: _assemble_imputation(datamodule, [b[k] for b in batches], n_mc,
                                    con_max_std, cat_min_agreement)
            for k in keys
        }
    return _assemble_imputation(datamodule, batches, n_mc, con_max_std, cat_min_agreement)


def _col_mode(cat_block: np.ndarray) -> np.ndarray:
    """Majority class per categorical column across rows of ``cat_block`` (NaN-safe)."""
    C = cat_block.shape[1]
    out = np.full(C, np.nan)
    for c in range(C):
        col = cat_block[:, c]
        col = col[~np.isnan(col)]
        if col.size:
            vals, counts = np.unique(col, return_counts=True)
            out[c] = vals[counts.argmax()]
    return out


def _aggregate_over_images(imputed, confidence, agg, num_cat, n_rows):
    """Pool the per-(row, image) predictions back to one row.

    ``agg[i]`` is the original row of item ``i``. Continuous columns are averaged
    over a row's images (equal MC budget per image => this is the pooled mean);
    categorical columns take the majority vote of the per-image classes.
    Confidence (only when n_mc>1):
      - continuous: total predictive std, sqrt(mean MC-var + across-image var);
      - categorical: fraction of images agreeing with the voted class.
    """
    import warnings
    T = imputed.shape[1]
    out = np.full((n_rows, T), np.nan, dtype=np.float64)
    out_conf = None if confidence is None else np.full((n_rows, T), np.nan, dtype=np.float64)

    for r in range(n_rows):
        sel = np.where(agg == r)[0]
        if sel.size == 0:
            continue
        block = imputed[sel]                                   # (k images, T)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN observed cols
            out[r, num_cat:] = np.nanmean(block[:, num_cat:], axis=0)
            if num_cat:
                out[r, :num_cat] = _col_mode(block[:, :num_cat])
            if out_conf is not None:
                cblock = confidence[sel]
                mc_var = np.nanmean(cblock[:, num_cat:] ** 2, axis=0)
                img_var = np.nanvar(block[:, num_cat:], axis=0)
                out_conf[r, num_cat:] = np.sqrt(mc_var + img_var)
                if num_cat:
                    match = (block[:, :num_cat] == out[r, :num_cat][None, :]).astype(np.float64)
                    match[np.isnan(block[:, :num_cat])] = np.nan
                    out_conf[r, :num_cat] = np.nanmean(match, axis=0)
    return out, out_conf


def _assemble_imputation(datamodule, batches, n_mc, con_max_std, cat_min_agreement):
 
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

    # Multi-image predict: dataset was exploded to one item per (row, image).
    # Pool the per-image imputations back to one row before writing back.
    agg = getattr(ds, "aggregate_index", None)
    if agg is not None:
        imputed, confidence = _aggregate_over_images(
            imputed, confidence, np.asarray(agg), num_cat, len(ds.data_frame))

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

# ----------------------------------------------------------------------------
# Conditional (greedy autoregressive) imputation
# ----------------------------------------------------------------------------

def _select_commits(score, mask_np, k):
    """Per row, pick the up-to-k currently-missing cells with the highest score.
    Returns a list of (row, col). Pure numpy (testable without torch)."""
    picks = []
    for r in range(mask_np.shape[0]):
        cols = np.where(mask_np[r])[0]
        if cols.size == 0:
            continue
        kk = min(k, cols.size)
        order = cols[np.argsort(score[r, cols])[::-1][:kk]]
        picks.extend((r, int(c)) for c in order)
    return picks


def _per_row_predict_dataset(datamodule):
    """One-item-per-row predict dataset (one image per row) for the conditional
    loop. Built from the datamodule's already-loaded preprocessor + paths."""
    import pandas as pd
    from src.dataset.multimodal_dataset import PredictImageTabularDataset
    df = pd.read_csv(datamodule.data_frame_path)
    return PredictImageTabularDataset(
        df, datamodule.preprocessor, datamodule.dir_image_path,
        aug=datamodule.aug_img_val, image_col=datamodule.image_col, explode=False,
    )


def impute_conditional(
    datamodule,
    model,
    n_mc: int = 30,
    modality: str = "multimodal",
    commit_per_iter: int = 1,
    batch_size: int | None = None,
    device=None,
    con_score=lambda std: 1.0 / (1.0 + std),   # continuous: lower std -> higher score
    cat_score=lambda agr: agr,                  # categorical: agreement is already a score
    predict_dataset=None,
    verbose: bool = True,
):
    """Greedy CONDITIONAL imputation, bucketed by missing-count (efficient).

    Rows are grouped by how many cells they miss: every row in a bucket has the
    SAME number of NaN ``k``, so a bucket is filled in exactly ``ceil(k / commit
    _per_iter)`` passes with ALL rows active on every pass -- no forward is ever
    wasted on an already-complete row, and there is no ``while``/mask re-check.
    Each pass predicts the batch with MC dropout, commits the most-confident
    cell(s) per row (they become observed inputs -> next pass is conditioned on
    them). Buckets are chunked to ``batch_size`` rows (rare k-values simply yield
    smaller batches).

    Requires ``n_mc > 1`` (confidence drives the commit order: continuous std /
    categorical agreement, unified to "higher = surer" via ``con_score`` /
    ``cat_score``). Uses one image per row. Returns a DataFrame in original
    units/labels with ``.attrs["confidence"]`` (native scale, at commit time).
    """
    if n_mc <= 1:
        raise ValueError("impute_conditional needs n_mc > 1 (confidence drives the commit order).")

    if getattr(datamodule, "preprocessor", None) is None:
        datamodule.setup("predict")
    pre = datamodule.preprocessor
    feature_cols = pre.feature_order
    num_cat = pre.num_cat

    ds = predict_dataset if predict_dataset is not None else _per_row_predict_dataset(datamodule)
    batch_size = batch_size or getattr(datamodule, "batch_size", 128)

    device = device or next(model.parameters()).device
    model.eval()
    model.n_mc = n_mc
    enable_mc_dropout(model)

    N, T = ds.mask.shape
    nan_count = ds.mask.sum(1).cpu().numpy().astype(int)     # NaN per row

    # Sort rows by missing-count, then cut into FULL batches. Each batch is then
    # near-homogeneous in k (so almost no forward is wasted on an early-finished
    # row -- _select_commits just skips it) WHILE staying full (GPU-efficient).
    order = np.argsort(nan_count, kind="stable")
    order = order[nan_count[order] > 0]
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

    final_feats = ds.features.clone().numpy()                # observed values, missing to be filled
    committed_conf = np.full((N, T), np.nan)

    total = int(nan_count.sum())
    if verbose:
        print(f"[conditional] {total} cells over {int((nan_count > 0).sum())} rows, "
              f"{len(chunks)} batches (n_mc={n_mc}, commit_per_iter={commit_per_iter}, modality={modality})")

    pbar = tqdm(total=total, desc="conditional impute", unit="cell", disable=not verbose)
    with torch.no_grad():
        for rows in chunks:
            rows = [int(r) for r in rows]
            items = [ds[r] for r in rows]
            imgs = torch.stack([it[0] for it in items]).to(device)
            feats = torch.stack([it[1] for it in items]).clone().to(device)
            m = torch.stack([it[2] for it in items]).clone().to(device)
            b = len(rows)
            conf_rec = np.full((b, T), np.nan)

            k_max = int(nan_count[rows].max())
            n_passes = (k_max + commit_per_iter - 1) // commit_per_iter   # ceil, known up front
            for _ in range(n_passes):
                out = model.predict_step((imgs, feats, m), 0)
                result_t, conf_t = out[modality] if isinstance(out, dict) else out
                conf_np = conf_t.detach().cpu().numpy()
                mask_np = m.detach().cpu().numpy()

                score = np.full((b, T), -np.inf)
                score[:, num_cat:] = con_score(conf_np[:, num_cat:])
                if num_cat:
                    score[:, :num_cat] = cat_score(conf_np[:, :num_cat])
                score[~mask_np] = -np.inf

                picks = _select_commits(score, mask_np, commit_per_iter)   # skips finished rows
                if not picks:
                    break
                pr = torch.tensor([p for p, _ in picks], device=device, dtype=torch.long)
                pc = torch.tensor([c for _, c in picks], device=device, dtype=torch.long)
                feats[pr, pc] = result_t[pr, pc]             # commit (preprocessed space)
                m[pr, pc] = False                            # observed -> conditions next pass
                for p, c in picks:
                    conf_rec[p, c] = conf_np[p, c]
                pbar.update(len(picks))

            ridx = np.asarray(rows)
            final_feats[ridx] = feats.cpu().numpy()
            committed_conf[ridx] = conf_rec
    pbar.close()

    # invert to original units/labels; write back at originally-missing cells only
    orig_missing = ds.mask.cpu().numpy()
    df_back = pre.inverse_transform_features(torch.as_tensor(final_feats, dtype=torch.float32))
    df_out = ds.data_frame.copy()
    for j, col in enumerate(feature_cols):
        mm = orig_missing[:, j]
        if mm.any():
            df_out.iloc[np.where(mm)[0], df_out.columns.get_loc(col)] = df_back[col].to_numpy()[mm]

    df_out.attrs["confidence"] = pd.DataFrame(committed_conf, columns=feature_cols, index=ds.data_frame.index)
    if verbose:
        print(f"[conditional] done. imputed {int(orig_missing.sum())} cells.")
    return df_out


# ----------------------------------------------------------------------------
# Config-driven imputation entry point (used by main.py / predict.py)
# ----------------------------------------------------------------------------

def load_best_weights(trainer, module):
    """Load the best checkpoint (from a ModelCheckpoint callback) into ``module``
    in place. No-op if there is no best checkpoint (e.g. predict-only run where
    the module already holds the weights loaded by the builder)."""
    cb = getattr(trainer, "checkpoint_callback", None)
    path = getattr(cb, "best_model_path", "") if cb is not None else ""
    if path and os.path.exists(path):
        state = torch.load(path, map_location="cpu")["state_dict"]
        module.load_state_dict(state)
        print(f"[predict] loaded best checkpoint: {path}")
    else:
        print("[predict] no best checkpoint found; using current in-memory weights.")
    return module


def impute_from_config(pred_cfg, datamodule, model, out_dir, modality, trainer=None):
    """Run imputation as configured by ``prediction.yaml`` and write the CSV(s).

    pred_cfg keys: method (marginal|conditional|none), n_mc, and per-method:
      - marginal:    con_max_std, cat_min_agreement
      - conditional: modality, commit_per_iter, batch_size
    Writes predict_imputation_<name>.csv (+ confidence_imputation_<name>.csv) to
    out_dir. For the multimodal marginal run <name> spans the three views
    (multimodal / image / tabular); otherwise it is the modality name.
    """
    def _g(key, default=None):
        return pred_cfg.get(key, default) if hasattr(pred_cfg, "get") else getattr(pred_cfg, key, default)

    method = str(_g("method", "marginal")).lower()
    if method in ("none", "off", "skip", "false"):
        print("[predict] prediction.method = none -> skipping imputation")
        return None

    n_mc = int(_g("n_mc", 100))
    datamodule.setup("predict")

    if method == "marginal":
        result = impute_dataframe(
            datamodule, model, trainer, n_mc=n_mc,
            con_max_std=_g("con_max_std", None),
            cat_min_agreement=_g("cat_min_agreement", None),
            ckpt_path=None,                    # weights already in memory (fit + load_best, or builder)
        )
    elif method == "conditional":
        result = impute_conditional(
            datamodule, model, n_mc=n_mc,
            modality=_g("modality", modality),
            commit_per_iter=int(_g("commit_per_iter", 1)),
            batch_size=_g("batch_size", None),
        )
    else:
        raise ValueError(f"prediction.method must be marginal|conditional|none, got: {method}")

    results = result if isinstance(result, dict) else {modality: result}
    for name, df in results.items():
        path = f"{out_dir}/predict_imputation_{name}.csv"
        df.to_csv(path, index=False)
        if "confidence" in df.attrs:
            df.attrs["confidence"].to_csv(f"{out_dir}/confidence_imputation_{name}.csv", index=False)
        print("[predict] wrote:", path)
    return result