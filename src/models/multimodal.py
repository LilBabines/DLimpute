import torch
import torch.nn.functional as F
import torch.nn as nn
import lightning as L
from lightly.models.modules import SimCLRProjectionHead
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import timm

import torchmetrics
from typing import Any, List, Tuple, Dict, Optional

from src.models.tabular_models import Block, TabularMaskPredictorHead
from src.models.utils import CLIPLoss, MLP, TargetHeadsMixin, build_token_attention_mask
from src.dataset.predict_utils import predict_with_mc, predict_multi_with_mc, enable_mc_dropout

from contextlib import nullcontext


class MultimodalTransformerEncoder(nn.Module):

    def __init__(self, img_dim, tab_dim, multi_dim, multi_transformer_num_layers) -> None:
        super(MultimodalTransformerEncoder, self).__init__()
        self.image_proj = nn.Linear(img_dim, multi_dim)
        self.image_norm = nn.LayerNorm(multi_dim)
        self.tabular_proj = nn.Linear(tab_dim, multi_dim) if tab_dim != multi_dim else nn.Identity()
        self.transformer_blocks = nn.ModuleList([
            Block(dim=multi_dim, is_cross_attention=True, encoder_dim=multi_dim)
            for _ in range(multi_transformer_num_layers)
        ])
        self.norm = nn.LayerNorm(multi_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=.02)
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()

    def forward(self, x, image_features, mask=None, visualize=False):
        if len(image_features.shape) == 4:
            B, C, H, W = image_features.shape
            image_features = image_features.reshape(B, C, H * W).permute(0, 2, 1)
        image_features = self.image_proj(image_features)
        image_features = self.image_norm(image_features)
        x = self.tabular_proj(x)

        if not visualize:
            for transformer_block in self.transformer_blocks:
                x = transformer_block(x, encoder_hidden_states=image_features, mask=mask)
            return self.norm(x)
        else:
            attns = []
            for transformer_block in self.transformer_blocks:
                x, attn = transformer_block(x, encoder_hidden_states=image_features, mask=mask, visualize=True)
                attns.append(attn)
            return self.norm(x), attns


class MultimodalModule(TargetHeadsMixin, L.LightningModule):
    """Multimodal (image + tabular) module: cross-attention fusion -> masked-cell
    imputation + CLIP contrastive + (optional) classification targets.

    ``target_info`` (OrderedDict {y_name: n_classes}) drives the classification
    heads on the fused representation; None/empty -> no classification."""

    def __init__(self, img_lit: L.LightningModule, tab_lit: L.LightningModule,
                 field_lengths_tabular: List[int], target_info=None,
                 target_weights: Optional[dict] = None,
                 lr: float = 1e-4, lr_backbone: float = 1e-5, weight_decay: float = 1e-5,
                 modality_dropout: float = 0.3, mask_fusion_attn: bool = True,
                 multimodal_embedding_dim=512, multimodal_transformer_num_layers=2,
                 projection_dim=128, temperature=0.07, lambda_0=0.5,
                 lambda_encoders=0, lambda_recon=1.0, lambda_clip=1.0,
                 lambda_classif=1.0, freeze_encoders=True) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["img_lit", "tab_lit"])

        self.img_lit = img_lit
        self.img_embed_dim = self.img_lit.backbone.num_features
        self.projector_cls_imaging = SimCLRProjectionHead(self.img_embed_dim, self.img_embed_dim, self.hparams.projection_dim)

        self.tab_lit = tab_lit
        self.tab_embed_dim = self.tab_lit.encoder.tabular_embedding_dim
        self.num_cat = self.tab_lit.encoder.num_cat
        self.num_con = self.tab_lit.encoder.num_con
        self.just_forward = self.hparams.freeze_encoders or (self.hparams.lambda_encoders == 0)

        self.projector_tabular = SimCLRProjectionHead(self.tab_embed_dim, self.tab_embed_dim, self.hparams.projection_dim)

        self.encoder_multimodal = MultimodalTransformerEncoder(
            self.img_embed_dim, self.tab_embed_dim,
            self.hparams.multimodal_embedding_dim, self.hparams.multimodal_transformer_num_layers,
        )
        self.predictor_tabular_multi = TabularMaskPredictorHead(
            self.hparams.field_lengths_tabular, input_embedding_dim=self.hparams.multimodal_embedding_dim,
        )

        self.n_mc = 1
        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
        self.criterion_contrastive = CLIPLoss(temperature=self.hparams.temperature, lambda_0=self.hparams.lambda_0)

        self.target_weights = target_weights or {}
        self.build_target_heads(self.hparams.multimodal_embedding_dim, target_info)

        self.stage_metrics = nn.ModuleDict({"tr": self._make_metrics(), "va": self._make_metrics()})
        self._reg_buf = {"tr": {"preds": [], "targs": []}, "va": {"preds": [], "targs": []}}

    def _make_metrics(self):
        cat_lengths = [self.hparams.field_lengths_tabular[i] for i in range(self.num_cat)]
        metrics = nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "cat_acc": nn.ModuleList([
                torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
                for card in cat_lengths
            ]),
        })
        metrics.update(self.make_target_metrics())
        return metrics

    def forward(self, tabular_features, image_tokens, attn_mask=None):
        y = self.encoder_multimodal(x=tabular_features, image_features=image_tokens, mask=attn_mask)
        y_cls = y[:, 0, :]
        y_tokens = y[:, 1:, :]
        con_z, cat_z = self.predictor_tabular_multi(y_tokens)
        return {
            "tokens": y,
            "con_mask_pred": con_z,
            "cat_mask_pred": cat_z,
            "target_logits": self.compute_target_logits(y_cls),
        }

    @staticmethod
    def _safe_r2(preds_1d, targets_1d):
        n = targets_1d.numel()
        if n < 2:
            return torch.tensor(float("nan"), device=targets_1d.device)
        y_mean = targets_1d.mean()
        ss_res = torch.sum((targets_1d - preds_1d) ** 2)
        ss_tot = torch.sum((targets_1d - y_mean) ** 2)
        if ss_tot <= 0:
            return torch.tensor(float("nan"), device=targets_1d.device)
        return 1.0 - (ss_res / ss_tot)

    def _con_mask_loss(self, x_con, con_pred, recon_mask_con, stage):
        if not recon_mask_con.any():
            return x_con.new_zeros(())
        x_target = x_con.unsqueeze(-1)[recon_mask_con]
        x_hat = con_pred[recon_mask_con]
        loss = self.reg_loss_fn(x_hat, x_target)
        self._reg_buf[stage[0:2]]["preds"].append(x_hat.detach())
        self._reg_buf[stage[0:2]]["targs"].append(x_target.detach())
        self.stage_metrics[stage[0:2]]["mask_mse"].update(x_hat, x_target)
        return loss

    def _cat_mask_loss(self, x_cat, cat_pred_list, recon_mask_cat, stage):
        total_loss = torch.tensor(0.0, device=x_cat.device)
        total_count = 0
        cat_acc_list = self.stage_metrics[stage[0:2]]["cat_acc"]
        for j in range(self.num_cat):
            idx = recon_mask_cat[:, j]
            if idx.sum() == 0:
                continue
            target = x_cat[idx, j].long()
            pred = cat_pred_list[j][idx]
            total_loss = total_loss + self.cls_loss_fn(pred, target)
            total_count += 1                       # moyenne par champ (cohérent avec le tabulaire)
            cat_acc_list[j].update(pred, target)
        if total_count == 0:
            return torch.tensor(0.0, device=x_cat.device)
        return total_loss / total_count

    def step(self, batch, stage):
        # agnostic batch: (x_image, x_tabular, mask_special, mask, targets)
        x_image, x_tabular, mask_special_tabular, mask_tabular = batch[0], batch[1], batch[2], batch[3]
        targets = batch[4] if len(batch) > 4 else {}

        # --- modality dropout (train only) : pour une fraction des lignes on
        #     masque TOUTES les features tabulaires -> ces lignes deviennent
        #     image-only, ce qui force la cross-attention image a porter le
        #     signal de reconstruction (contre le modality collapse).
        drop = torch.zeros(x_tabular.size(0), dtype=torch.bool, device=x_tabular.device)
        if self.training and self.hparams.modality_dropout > 0:
            drop = torch.rand(x_tabular.size(0), device=x_tabular.device) < self.hparams.modality_dropout
            if drop.any():
                mask_special_tabular = mask_special_tabular.clone()
                mask_special_tabular[drop] = True          # toutes les positions -> mask token

        valid_mask = ~torch.isnan(x_tabular)
        img_batch = (x_image, x_tabular, valid_mask, targets)
        tab_batch = (x_tabular, mask_special_tabular, mask_tabular, targets)

        ctx = torch.no_grad() if self.hparams.freeze_encoders else nullcontext()
        with ctx:
            out_img = self.img_lit.step(img_batch, stage, just_forward=self.just_forward)
            out_tab = self.tab_lit.step(tab_batch, stage, just_forward=self.just_forward)

        loss_total_img = out_img.get("loss", torch.tensor(0.0, device=x_image.device))
        loss_total_tab = out_tab.get("loss", torch.tensor(0.0, device=x_image.device))

        # masque d'attention de fusion : OFF par défaut. Les tokens entrant dans
        # la fusion sont deja contextualises par l'encodeur tabulaire (une position
        # manquante porte l'estimation d'imputation, pas un token vide), donc on
        # laisse tout s'attendre. Mettre mask_fusion_attn=True pour le comportement
        # aligne sur l'encodeur tabulaire (ne pas lire les positions manquantes).
        attn_mask = build_token_attention_mask(mask_tabular) if self.hparams.mask_fusion_attn else None
        out_multi = self.forward(out_tab["out"]["tokens"], out_img["out"]["tokens"][:, 1:, :], attn_mask=attn_mask)

        m = self.stage_metrics[stage[0:2]]
        con_loss = self._con_mask_loss(x_tabular[:, self.num_cat:], out_multi["con_mask_pred"], out_tab["recon_mask_con"], stage)
        cat_loss = self._cat_mask_loss(x_tabular[:, :self.num_cat], out_multi["cat_mask_pred"], out_tab["recon_mask_cat"], stage)
        mask_loss = con_loss + cat_loss

        clf_loss, clf_log_losses, clf_log_metrics = self.target_loss(out_multi["target_logits"], targets, m, stage)

        # CLIP uniquement sur les lignes bimodales : une ligne image-only n'a pas
        # de representation tabulaire informative a aligner.
        keep = ~drop
        if keep.sum() > 1:
            z_img = self.projector_cls_imaging(out_img["out"]["tokens"][keep, 0, :])
            z_tab = self.projector_tabular(out_tab["out"]["tokens"][keep, 0, :])
            contrastive_loss, _, _ = self.criterion_contrastive(z_img, z_tab)
        else:
            contrastive_loss = x_image.new_zeros(())

        total = self.hparams.lambda_classif * clf_loss
        total += self.hparams.lambda_recon * mask_loss
        total += self.hparams.lambda_clip * contrastive_loss
        total += self.hparams.lambda_encoders * (loss_total_img + loss_total_tab)

        log_losses_multi = {
            f"{stage}/loss_mask": mask_loss,
            f"{stage}/loss_con_mask": con_loss,
            f"{stage}/loss_cat_mask": cat_loss,
            f"{stage}/loss_clip": contrastive_loss,
            f"{stage}/total_loss": total,
            **clf_log_losses,
        }
        log_loss = {
            **log_losses_multi,
            **({f"tab/{k}": v for k, v in out_tab["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {}),
        }
        log_metrics = {
            f"{stage}/mask_mse": m["mask_mse"],
            **clf_log_metrics,
            **({f"tab/{k}": v for k, v in out_tab["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {}),
        }
        if self.num_cat > 0:
            for j, acc_metric in enumerate(m["cat_acc"]):
                log_metrics[f"{stage}/cat_acc_{j}"] = acc_metric


        return {"loss": total, "logs_losses": log_loss, "logs_metrics": log_metrics, "batch_size": x_image.size(0)}

    def training_step(self, batch, batch_idx):
        out = self.step(batch, stage="train")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"])
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        out = self.step(batch, stage="val")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"], sync_dist=True)
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=True, batch_size=out["batch_size"], sync_dist=True)
        return out["loss"]

    def predict_step(self, batch, batch_idx):
        x_image, x_tab, mask = batch
        n_mc = getattr(self, "n_mc", 1)
        if n_mc > 1:
            enable_mc_dropout(self)

        attn_mask = build_token_attention_mask(mask) if self.hparams.mask_fusion_attn else None

        # encodeurs calculés UNE fois par passe MC ; les trois têtes partagent ce contexte.
        def encode():
            tab_out = self.tab_lit(x_tab, mask=mask, mask_special=mask.clone())  # dict: tokens + con/cat
            img_out = self.img_lit(x_image)                                      # dict: tokens + con/cat
            return tab_out, img_out

        head_fns = {
            "multimodal": lambda ctx: self.forward(ctx[0]["tokens"], ctx[1]["tokens"][:, 1:, :], attn_mask=attn_mask),
            "image":      lambda ctx: ctx[1],   # tête image (con/cat déjà dans la sortie de img_lit)
            "tabular":    lambda ctx: ctx[0],   # tête tabulaire (con/cat déjà dans la sortie de tab_lit)
        }

        return predict_multi_with_mc(encode, head_fns, x_tab, mask, self.num_cat, self.num_con, n_mc)

    def _log_r2_and_clear(self, stage):
        buf = self._reg_buf[stage[0:2]]
        if len(buf["targs"]) == 0:
            r2, bs = torch.tensor(float("nan"), device=self.device), 1
        else:
            preds = torch.cat(buf["preds"]).flatten()
            targs = torch.cat(buf["targs"]).flatten()
            r2, bs = self._safe_r2(preds, targs), targs.size(0)
        self.log(f"{stage}/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=(stage == "val"), batch_size=bs)
        buf["preds"].clear()
        buf["targs"].clear()

    def on_train_epoch_end(self):
        self._log_r2_and_clear("train")

    def on_validation_epoch_end(self):
        self._log_r2_and_clear("val")

    def configure_optimizers(self):
        # LR différenciés : encodeurs pré-entraînés (img_lit / tab_lit) à lr_backbone,
        # modules de fusion neufs (encodeur multimodal, prédicteur, projecteurs,
        # têtes cibles) à lr, plus élevé pour qu'ils se forment vraiment.
        backbone_params, fusion_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("img_lit.") or name.startswith("tab_lit."):
                backbone_params.append(p)
            else:
                fusion_params.append(p)
        groups = [{"params": fusion_params, "lr": self.hparams.lr}]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": self.hparams.lr_backbone})
        optimizer = torch.optim.AdamW(groups, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        plateau = ReduceLROnPlateau(optimizer, mode="max", factor=0.75, patience=50, min_lr=1e-6)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": plateau, "monitor": "val/r2_reconstruction",
                             "interval": "epoch", "frequency": 1, "name": "plateau"},
        }