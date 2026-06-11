'''
TabICL-based tabular encoder, drop-in for TabularTransformerEncoder.

* By Auguste, 2026
* Wraps the raw TabICLv2 backbone (soda-inria/tabicl) so it behaves like the
  BERT-style TabularTransformerEncoder used in your TIP-based framework.

Install:  pip install tabicl
Checkpoint is pulled from HuggingFace (repo "jingang/TabICL") on first use.

------------------------------------------------------------------------------
WHAT THIS DOES / DESIGN NOTES (read before using)
------------------------------------------------------------------------------
TabICL is an *in-context* model with 3 stages:
    col_embedder  (distribution-aware per-column Set-Transformer over the rows)
    row_interactor(attention across features within a row -> per-row vector)
    icl_predictor (the classification/regression head -- WE DO NOT USE IT)

We keep stages 1+2 only and expose them as a plain encoder.

Mapping of YOUR batch onto TabICL's (B_tables, T_rows, H_feats) layout:
    your x : (B_species, H_traits)   ->   TabICL X : (1, T=B_species, H=H_traits)
So the column Set-Transformer sees the distribution of each trait *across the
species in the batch* -- exactly the inter-species signal you want for trait
imputation. Batch composition therefore matters (bigger / representative
batches -> better column statistics).

Output layout matches TabularTransformerEncoder exactly:
    forward(x, mask, mask_special) -> (B_species, 1 + H_traits, D)
    index 0   = per-row (per-species) vector  -> your taxonomy CLS
    index 1:  = per-trait tokens (trait order preserved, cats first then cons)
               -> your TabularMaskPredictorHead
so it drops straight into your existing TabularModule / heads (D = 512 by
default, which equals TabICL's embed_dim(128) * row_num_cls(4)).

THREE caveats baked into the implementation:

1. target_aware embedding. TabICLv2 has col_target_aware=True, so the column
   embedder REQUIRES a label tensor `y_train` and mixes it into the embedding.
   For a generic encoder we feed a *constant dummy* y by default (`target_y=None
   -> zeros`). This is slightly out-of-distribution but harmless in practice.
   You MAY instead pass a low-cardinality grouping (e.g. family id) as
   `target_y` to give the column embedder a useful prior -- but note that
   leaks taxonomy into the encoder, which makes the taxonomy-classification
   objective easier/cheating. Keep the dummy if taxonomy accuracy is an eval.

2. Per-trait tokens. The stock row_interactor only returns the CLS vector and
   discards per-feature outputs. We re-run all row-transformer blocks with full
   self-attention so the per-trait tokens are *contextualised* (traits attend
   to each other), which is what makes them useful for imputation. The last
   block is normally CLS-query-only at inference; running it full-attention is
   fine mathematically (same per-query projection) and is the right choice when
   fine-tuning.

3. Preprocessing. The sklearn wrapper (OutlierRemover + StandardScaler + mean
   imputation) lives OUTSIDE the nn.Module. We replicate the essential part:
   per-batch z-score of every column + mean (=0 after z-score) imputation of
   hidden cells. Cells flagged by `mask`, `mask_special`, or natural invalids
   (-1 cats / non-finite cons) are hidden (set to NaN) before standardisation,
   exactly exploiting TabICL's native NaN handling. For maximum fidelity you can
   fit tabicl._sklearn.preprocessing.OutlierRemover on your TRAIN split and
   apply it here instead of the simple z-score.
------------------------------------------------------------------------------
'''
from typing import List, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# checkpoint loading
# ---------------------------------------------------------------------------
def load_tabicl_backbone(
    checkpoint_version: str = "tabicl-classifier-v2-20260212.ckpt",
    model_path: Optional[str] = None,
    repo_id: str = "jingang/TabICL",
):
    '''Instantiate the raw TabICL nn.Module and load pretrained weights.

    Returns (model, config_dict). Mirrors tabicl._sklearn.classifier loading.
    '''
    from huggingface_hub import hf_hub_download
    from tabicl._model.tabicl import TabICL

    path = model_path or hf_hub_download(repo_id=repo_id, filename=checkpoint_version)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert "config" in ckpt and "state_dict" in ckpt, "Unexpected checkpoint format."

    model = TabICL(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    # The ICL predictor (classification head) is unused; drop it to save memory.
    if hasattr(model, "icl_predictor"):
        model.icl_predictor = nn.Identity()
    return model, ckpt["config"]


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
class TabICLEncoder(nn.Module):
    '''Drop-in replacement for TabularTransformerEncoder backed by TabICLv2.

    Parameters
    ----------
    field_lengths_tabular : list[int]
        Same convention as your framework: 1 => continuous, >1 => categorical
        cardinality. Categorical columns are expected FIRST in x, then continuous
        (same ordering your TabularTransformerEncoder assumes).
    tabular_embedding_dim : int
        Output dim D expected by your heads (default 512).
    checkpoint_version / model_path : see load_tabicl_backbone.
    freeze_backbone : bool
        If True, the TabICL weights are frozen and kept in eval() mode (only the
        two projection layers train). Strongly recommended for the first phase;
        unfreeze later with .set_backbone_trainable(True).
    embed_with_test : bool
        If True (default) all rows inform the column statistics symmetrically
        (no train/test split) -- the correct setting for an encoder.
    standardize_input : bool
        Controls per-batch z-scoring inside the encoder, to AVOID duplicating
        the standardisation done by TabularPreprocessor.
        - True  : z-score ALL columns per batch (standalone use, raw input).
        - False : the continuous columns are assumed already standardised by
          TabularPreprocessor (train stats); only the categorical CODE columns
          are z-scored here (TabICL's col_embedder consumes every column as a
          standardised numeric scalar, but the preprocessor leaves cats as int
          codes). Use this when feeding preprocessor output.
    '''

    def __init__(
        self,
        field_lengths_tabular: List[int],
        tabular_embedding_dim: int = 512,
        checkpoint_version: str = "tabicl-classifier-v2-20260212.ckpt",
        model_path: Optional[str] = None,
        freeze_backbone: bool = True,
        embed_with_test: bool = True,
        standardize_input: bool = True,
    ) -> None:
        super().__init__()
        self.standardize_input = standardize_input

        # ---- mirror TabularTransformerEncoder bookkeeping ----
        self.field_lengths_tabular = field_lengths_tabular
        self.cat_lengths_tabular = [x for x in field_lengths_tabular if x != 1]
        self.con_lengths_tabular = [x for x in field_lengths_tabular if x == 1]
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_con = len(self.con_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)
        self.tabular_embedding_dim = tabular_embedding_dim
        self.embed_with_test = embed_with_test
        self.freeze_backbone = freeze_backbone

        # ---- TabICL backbone ----
        self.backbone, cfg = load_tabicl_backbone(checkpoint_version, model_path)
        self.embed_dim = cfg["embed_dim"]          # 128
        self.num_cls = cfg["row_num_cls"]          # 4
        self.row_repr_dim = self.embed_dim * self.num_cls  # 512

        # ---- projections to your framework dim ----
        self.token_proj = nn.Linear(self.embed_dim, tabular_embedding_dim)
        self.cls_proj = (
            nn.Identity()
            if self.row_repr_dim == tabular_embedding_dim
            else nn.Linear(self.row_repr_dim, tabular_embedding_dim)
        )

        if freeze_backbone:
            self.set_backbone_trainable(False)

    # -- freezing helpers -------------------------------------------------
    def set_backbone_trainable(self, trainable: bool) -> None:
        self.freeze_backbone = not trainable
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:          # keep backbone in eval (no dropout drift)
            self.backbone.eval()
        return self

    # -- preprocessing ----------------------------------------------------
    def _prepare_input(self, x, mask, mask_special):
        '''x:(B,H) -> standardised X:(1,B,H) with hidden cells mean-imputed.'''
        B, H = x.shape
        x = x.float().clone()

        # natural invalids in YOUR encoding: cats use -1, cons use non-finite
        invalid = torch.zeros_like(x, dtype=torch.bool)
        if self.num_cat > 0:
            invalid[:, : self.num_cat] = x[:, : self.num_cat] < 0
        invalid[:, self.num_cat :] = ~torch.isfinite(x[:, self.num_cat :])

        hide = invalid.clone()
        if mask is not None:
            hide |= mask.bool()
        if mask_special is not None:
            hide |= mask_special.bool()

        x = x.masked_fill(hide, float("nan"))

        # which columns to z-score here (avoid duplicating the preprocessor):
        #   standardize_input=True  -> all columns (raw input)
        #   standardize_input=False -> only the categorical code columns
        #                              (continuous already standardised upstream)
        sel = torch.zeros(H, dtype=torch.bool, device=x.device)
        if self.standardize_input:
            sel[:] = True
        elif self.num_cat > 0:
            sel[: self.num_cat] = True

        # per-column z-score over observed entries (nan-safe)
        obs = ~torch.isnan(x)
        cnt = obs.sum(0).clamp_min(1)
        mean = torch.where(obs, x, torch.zeros_like(x)).sum(0) / cnt
        var = torch.where(obs, (x - mean) ** 2, torch.zeros_like(x)).sum(0) / cnt
        std = var.sqrt().clamp_min(1e-6)
        x_scaled = (x - mean) / std
        x = torch.where(sel.unsqueeze(0), x_scaled, x)

        # impute hidden / missing cells with the (post-scaling) column mean = 0
        x = torch.nan_to_num(x, nan=0.0)

        return x.unsqueeze(0)  # (1, B, H)

    # -- core embed -------------------------------------------------------
    def _embed(self, X, target_y):
        '''X:(1,T,H) -> (cls_repr:(1,T,C*E), feat_tok:(1,T,H,E)).'''
        B, T, H = X.shape

        # column embedding (train path = symmetric set attention across rows)
        col = self.backbone.col_embedder(
            X, y_train=target_y, d=None, embed_with_test=self.embed_with_test
        )  # (1, T, H + C, E)

        ri = self.backbone.row_interactor
        C, E = self.num_cls, self.embed_dim
        emb = col.clone()
        emb[:, :, :C] = ri.cls_tokens.to(emb.dtype).expand(B, T, C, E)

        rope = ri.tf_row.rope
        for block in ri.tf_row.blocks:                       # full self-attention
            emb = block(emb, key_padding_mask=None, rope=rope)
        emb = ri.out_ln(emb)

        cls_repr = emb[:, :, :C, :].flatten(-2)              # (1, T, C*E)
        feat_tok = emb[:, :, C:, :]                          # (1, T, H, E)
        return cls_repr, feat_tok

    # -- public forward (matches TabularTransformerEncoder signature) -----
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        mask_special: torch.Tensor = None,
        target_y: torch.Tensor = None,
    ) -> torch.Tensor:
        '''x:(B,H) -> tokens:(B, 1+H, D). Index 0 = CLS, 1: = per-trait tokens.'''
        B, H = x.shape
        X = self._prepare_input(x, mask, mask_special).to(
            next(self.backbone.parameters()).device
        )

        if target_y is None:                                  # dummy constant label
            target_y = torch.zeros(1, B, dtype=torch.long, device=X.device)
        else:
            target_y = target_y.view(1, B).long().to(X.device)

        cls_repr, feat_tok = self._embed(X, target_y)
        cls_repr = cls_repr[0]                                # (B, C*E)
        feat_tok = feat_tok[0]                                # (B, H, E)

        cls = self.cls_proj(cls_repr).unsqueeze(1)            # (B, 1, D)
        tok = self.token_proj(feat_tok)                       # (B, H, D)
        return torch.cat([cls, tok], dim=1)                   # (B, 1 + H, D)


# ---------------------------------------------------------------------------
# Lightning module: reuses your TabularModule heads, swaps the encoder
# ---------------------------------------------------------------------------
# `tabular_models` is your existing file (TabularModule does taxonomy classif
# + masked-cell imputation). We only replace self.encoder.
from tabular_models import TabularModule  # noqa: E402


class TabICLTabularModule(TabularModule):
    '''Your TabularModule with the TabICLv2 encoder instead of the BERT one.

    All heads (order/family/genus classifiers + TabularMaskPredictorHead),
    losses, metrics, training/validation/predict steps are inherited unchanged.
    '''

    def __init__(
        self,
        field_lengths_tabular: List[int],
        backbone_lr: Optional[float] = None,
        freeze_backbone: bool = True,
        checkpoint_version: str = "tabicl-classifier-v2-20260212.ckpt",
        tabicl_model_path: Optional[str] = None,
        standardize_input: bool = False,  # preprocessor already standardises cons
        **kwargs,
    ) -> None:
        super().__init__(field_lengths_tabular=field_lengths_tabular, **kwargs)
        self.save_hyperparameters()

        # swap the encoder, keep heads/metrics/maskPredictor built by the parent
        self.encoder = TabICLEncoder(
            field_lengths_tabular=field_lengths_tabular,
            tabular_embedding_dim=self.hparams.tabular_embedding_dim,
            checkpoint_version=checkpoint_version,
            model_path=tabicl_model_path,
            freeze_backbone=freeze_backbone,
            standardize_input=standardize_input,
        )
        # re-sync counts (parent set them from the old encoder; values identical)
        self.num_cat = self.encoder.num_cat
        self.num_con = self.encoder.num_con
        self.num_unique_cat = self.encoder.num_unique_cat

    def configure_optimizers(self):
        '''Differential LR: small/zero LR for the pretrained backbone, normal LR
        for projections + heads. Recommended given the fine-tuning caveats.'''
        backbone_ids = {id(p) for p in self.encoder.backbone.parameters()}
        head_params = [p for p in self.parameters()
                       if p.requires_grad and id(p) not in backbone_ids]
        groups = [{"params": head_params, "lr": self.hparams.lr}]

        if not self.encoder.freeze_backbone:
            blr = self.hparams.backbone_lr or (self.hparams.lr * 0.1)
            groups.append({"params": [p for p in self.encoder.backbone.parameters()
                                      if p.requires_grad], "lr": blr})

        return {"optimizer": torch.optim.AdamW(groups)}
