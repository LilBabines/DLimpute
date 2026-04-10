'''
* Licensed under the Apache License, Version 2.
* By Auguste, 2026
* Based on TIP by Siyi Du, 2024, https://github.com/siyi-wind/TIP
'''
from typing import Dict, Optional, Tuple, List
from timm.layers.weight_init import trunc_normal_

from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

import torch
import torch.nn as nn
import lightning as L
import torchmetrics

from src.models.utils import MLP, Block
from src.dataset.predict_utils import predict_with_mc, enable_mc_dropout


class TabularTransformerEncoder(nn.Module):
    '''
    Tabular Transformer Encoder based on BERT
    '''

    def __init__(self, field_lengths_tabular: List[int], tabular_embedding_dim=512, embedding_dropout=0.0, drop_rate=0.0, n_transformer_blocks=4) -> None:
        super(TabularTransformerEncoder, self).__init__()

        self.field_lengths_tabular = field_lengths_tabular
        self.cat_lengths_tabular = []
        self.con_lengths_tabular = []
        for x in self.field_lengths_tabular:
            if x == 1:
                self.con_lengths_tabular.append(x)
            else:
                self.cat_lengths_tabular.append(x)

        self.num_con = len(self.con_lengths_tabular)
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)

        self.tabular_embedding_dim = tabular_embedding_dim
        self.embedding_dropout = embedding_dropout
        self.drop_rate = drop_rate
        self.n_transformer_blocks = n_transformer_blocks
        self.checkpoint = None

        # categorical embedding
        cat_offsets = torch.tensor([0] + self.cat_lengths_tabular[:-1]).cumsum(0)
        self.register_buffer('cat_offsets', cat_offsets, persistent=False)
        self.cat_embedding = nn.Embedding(self.num_unique_cat, self.tabular_embedding_dim)

        # continuous embedding
        self.con_proj = nn.Linear(1, self.tabular_embedding_dim)

        # class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        self.mask_special_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        pos_ids = torch.arange(self.num_con + self.num_cat + 1).expand(1, -1)
        self.register_buffer('pos_ids', pos_ids, persistent=False)
        self.column_embedding = nn.Embedding(self.num_con + self.num_cat + 1, self.tabular_embedding_dim)

        self.norm = nn.LayerNorm(self.tabular_embedding_dim)
        self.dropout = nn.Dropout(self.embedding_dropout) if self.embedding_dropout > 0. else nn.Identity()

        # transformer
        self.transformer_blocks = nn.ModuleList([
            Block(dim=self.tabular_embedding_dim, drop=self.drop_rate, is_cross_attention=False)
            for _ in range(self.n_transformer_blocks)
        ])

        if self.checkpoint is None:
            trunc_normal_(self.cls_token, std=.02)
            trunc_normal_(self.mask_special_token, std=.02)
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=.02)
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()

    def embedding(self, x, mask_special=None, valid_mask=None):
        B, T = x.shape
        D = self.con_proj.out_features

        if mask_special is None:
            mask_special = torch.zeros((B, T), dtype=torch.bool, device=x.device)
        else:
            mask_special = mask_special.to(dtype=torch.bool, device=x.device)

        if valid_mask is None:
            x_cat_raw = x[:, :self.num_cat]
            x_con_raw = x[:, self.num_cat:]
            valid_cat = (x_cat_raw >= 0)
            valid_con = torch.isfinite(x_con_raw)
            valid_mask = torch.cat([valid_cat, valid_con], dim=1)
        else:
            valid_mask = valid_mask.to(dtype=torch.bool, device=x.device)

        mask_special_cat = mask_special[:, :self.num_cat]
        mask_special_con = mask_special[:, self.num_cat:]
        valid_mask_cat = valid_mask[:, :self.num_cat]
        valid_mask_con = valid_mask[:, self.num_cat:]

        cat_x = self.mask_special_token.view(1, 1, D).expand(B, self.num_cat, D).clone()
        x_cat = x[:, :self.num_cat].long()
        x_cat_idx = x_cat + self.cat_offsets.view(1, -1)
        idx_cat = valid_mask_cat & (~mask_special_cat)

        if idx_cat.any():
            cat_x[idx_cat] = self.cat_embedding(x_cat_idx[idx_cat])

        assert not torch.isnan(cat_x).any(), "NaN in cat_x embeddings"

        con_x = self.mask_special_token.view(1, 1, D).expand(B, self.num_con, D).clone()
        x_con = x[:, self.num_cat:]
        idx_con = valid_mask_con & (~mask_special_con)
        if idx_con.any():
            con_x[idx_con] = self.con_proj(x_con[idx_con].unsqueeze(-1))

        assert not torch.isnan(con_x).any(), "NaN in con_x embeddings"

        x = torch.cat([cat_x, con_x], dim=1)

        assert (x[mask_special] == self.mask_special_token.expand_as(x)[mask_special]).all(), "mask_special positions not correctly assigned"
        assert (x[~valid_mask] == self.mask_special_token.expand_as(x)[~valid_mask]).all(), "invalid positions not correctly assigned"

        cls_tokens = self.cls_token.expand(B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)

        column_embed = self.column_embedding(self.pos_ids)
        x = x + column_embed
        x = self.norm(x)
        x = self.dropout(x)

        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None, mask_special: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(x, mask_special=mask_special, valid_mask=~mask if mask is not None else None)

        if mask is not None:
            B, N = mask.shape
            cls_mask = torch.zeros(B, 1).bool().to(mask.device)
            mask = torch.cat([cls_mask, mask], dim=1)
            mask = mask[:, None, :].repeat(1, N + 1, 1)
            mask_eye = ~torch.eye(N + 1).bool().to(mask.device)
            mask_eye = mask_eye[None, :, :]
            mask = mask * mask_eye
            mask = mask[:, None, :, :]
            mask = mask * (-1e9)

        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask=mask)

        return x


class TabularMaskPredictorHead(nn.Module):

    def __init__(self, field_lengths_tabular: List[int], input_embedding_dim: int = 512) -> None:
        super(TabularMaskPredictorHead, self).__init__()

        self.tabular_embedding_dim = input_embedding_dim

        self.field_lengths_tabular = field_lengths_tabular
        self.cat_lengths_tabular = []
        self.con_lengths_tabular = []
        self.cat_classifiers_head = nn.ModuleList()

        for x in self.field_lengths_tabular:
            if x == 1:
                self.con_lengths_tabular.append(x)
            else:
                self.cat_lengths_tabular.append(x)
                self.cat_classifiers_head.append(nn.Linear(self.tabular_embedding_dim, x, bias=True))

        self.num_con = len(self.con_lengths_tabular)
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)

        self.con_regressor = nn.Linear(self.tabular_embedding_dim, 1, bias=True)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=.02)
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cat = x[:, :self.num_cat, :]
        x_con = x[:, self.num_cat:, :]
        con_x = self.con_regressor(x_con)
        cat_x = [head(x_cat[:, i, :]) for i, head in enumerate(self.cat_classifiers_head)]
        return con_x, cat_x


class NoTaxaTabularModule(L.LightningModule):
    def __init__(self, field_lengths_tabular: List[int], lr: float = 1e-5, tabular_embedding_dim: int = 512,
                 embedding_dropout: float = 0.1, drop_rate: float = 0.1, n_transformer_blocks=4,
                 ) -> None:

        super().__init__()
        self.save_hyperparameters()

        self.encoder = TabularTransformerEncoder(
            field_lengths_tabular=field_lengths_tabular,
            tabular_embedding_dim=tabular_embedding_dim,
            embedding_dropout=embedding_dropout, drop_rate=drop_rate,
            n_transformer_blocks=n_transformer_blocks,
        )

        self.num_con = self.encoder.num_con
        self.num_cat = self.encoder.num_cat
        self.num_unique_cat = self.encoder.num_unique_cat

        self.maskPredictor = TabularMaskPredictorHead(field_lengths_tabular=field_lengths_tabular)

        self.n_mc = 20

        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(field_lengths_tabular),
            "va": self._make_metrics(field_lengths_tabular),
        })

        self._reg_buf = {
            "tr": {"preds": [], "targs": []},
            "va": {"preds": [], "targs": []},
        }

    def _make_metrics(self, field_lengths_tabular):
        metrics = nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
        })

        if self.num_cat > 0:
            cat_lengths = [field_lengths_tabular[i] for i in range(self.encoder.num_cat)]
            cat_acc = nn.ModuleList([
                torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
                for card in cat_lengths
            ])
            metrics["cat_acc"] = cat_acc

        return metrics

    def forward(self, x, mask=None, mask_special=None) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(x, mask=mask, mask_special=mask_special)
        z_token = enc_out[:, 1:, :]
        con_mask_pred, cat_mask_pred = self.maskPredictor(z_token)

        return {
            "tokens": enc_out,
            "con_mask_pred": con_mask_pred,
            "cat_mask_pred": cat_mask_pred,
        }

    @staticmethod
    def _safe_r2(preds_1d: torch.Tensor, targets_1d: torch.Tensor) -> torch.Tensor:
        n = targets_1d.numel()
        if n < 2:
            return torch.tensor(float("nan"), device=targets_1d.device)
        y_mean = targets_1d.mean()
        ss_res = torch.sum((targets_1d - preds_1d) ** 2)
        ss_tot = torch.sum((targets_1d - y_mean) ** 2)
        if ss_tot <= 0:
            return torch.tensor(float("nan"), device=targets_1d.device)
        return 1.0 - (ss_res / ss_tot)

    def _con_mask_loss(self, x_con, con_pred, recon_mask_con, stage: str):
        if not recon_mask_con.any():
            return x_con.new_zeros(())
        x_target = x_con.unsqueeze(-1)[recon_mask_con]
        x_hat = con_pred[recon_mask_con]
        loss = self.reg_loss_fn(x_hat, x_target)

        self._reg_buf[stage[0:2]]["preds"].append(x_hat.detach())
        self._reg_buf[stage[0:2]]["targs"].append(x_target.detach())
        self.stage_metrics[stage[0:2]]["mask_mse"].update(x_hat, x_target)
        return loss

    def _cat_mask_loss(self, x_cat, cat_pred_list, recon_mask_cat, stage: str):
        total_loss = torch.tensor(0.0, device=x_cat.device)
        total_count = 0
        cat_acc_list = self.stage_metrics[stage[0:2]]["cat_acc"]

        for j in range(self.num_cat):
            idx = recon_mask_cat[:, j]
            n = idx.sum().item()
            if n == 0:
                continue
            target = x_cat[idx, j].long()
            pred = cat_pred_list[j][idx]
            loss_j = self.cls_loss_fn(pred, target)
            total_loss = total_loss + loss_j
            total_count += 1
            cat_acc_list[j].update(pred, target)

        if total_count == 0:
            return total_loss
        return total_loss / total_count

    def step(self, batch: Tuple[torch.Tensor, ...], stage: str, just_forward=False):
        x, mask_special, mask = batch
        out = self(x, mask=mask, mask_special=mask_special)

        recon_mask = mask_special & ~mask
        recon_mask_cat = recon_mask[:, :self.num_cat]
        recon_mask_con = recon_mask[:, self.num_cat:]

        if just_forward:
            return {"out": out, "recon_mask_cat": recon_mask_cat, "recon_mask_con": recon_mask_con}

        m = self.stage_metrics[stage[0:2]]

        con_loss = self._con_mask_loss(x[:, self.num_cat:], out["con_mask_pred"], recon_mask_con, stage)
        cat_loss = self._cat_mask_loss(x[:, :self.num_cat], out["cat_mask_pred"], recon_mask_cat, stage) if self.num_cat > 0 else torch.tensor(0.0, device=x.device)
        total = con_loss + cat_loss

        logs_losses = {
            f"{stage}/loss_total": total,
            f"{stage}/loss_con": con_loss,
            f"{stage}/loss_cat": cat_loss,
        }
        logs_metrics = {f"{stage}/mask_mse": m["mask_mse"]}
        if self.num_cat > 0:
            for j, acc_metric in enumerate(m["cat_acc"]):
                logs_metrics[f"{stage}/cat_acc_{j}"] = acc_metric

        return {
            "loss": total, "logs_losses": logs_losses, "logs_metrics": logs_metrics,
            "batch_size": x.size(0), "recon_mask_cat": recon_mask_cat,
            "recon_mask_con": recon_mask_con, "out": out,
        }

    def training_step(self, batch, batch_idx):
        out = self.step(batch, "train")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, logger=True, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=out["batch_size"])
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        out = self.step(batch, "val")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=out["batch_size"])
        return out["loss"]

    def predict_step(self, batch, batch_idx):
        x, mask = batch
        nan_mask = torch.isnan(x)
        n_mc = getattr(self, "n_mc", 1)

        if n_mc > 1:
            enable_mc_dropout(self)

        def _forward():
            return self(x, mask=mask, mask_special=mask.clone())

        return predict_with_mc(
            _forward, x, nan_mask,
            self.num_cat, self.num_con, n_mc,
        )

    def _log_r2_and_clear(self, stage: str):
        buf = self._reg_buf[stage[0:2]]
        if len(buf["targs"]) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
            bs = 1
        else:
            preds = torch.cat(buf["preds"]).flatten()
            targs = torch.cat(buf["targs"]).flatten()
            r2 = self._safe_r2(preds, targs)
            bs = targs.size(0)
        self.log(f"{stage}/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=(stage == "val"), batch_size=bs)
        buf["preds"].clear()
        buf["targs"].clear()

    def on_train_epoch_end(self):
        self._log_r2_and_clear("train")

    def on_validation_epoch_end(self):
        self._log_r2_and_clear("val")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        return {"optimizer": optimizer}


class TabularModule(NoTaxaTabularModule):
    def __init__(self, order_num_classes=37, family_num_classes=213, genus_num_classes=1899,
                 train_genus=True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.save_hyperparameters()

        self.classifier_order = MLP(input_dim=self.hparams.tabular_embedding_dim, output_dim=self.hparams.order_num_classes, hidden_dims=[])
        self.classifier_family = MLP(input_dim=self.hparams.tabular_embedding_dim, output_dim=self.hparams.family_num_classes, hidden_dims=[])
        self.classifier_genus = MLP(input_dim=self.hparams.tabular_embedding_dim, output_dim=self.hparams.genus_num_classes, hidden_dims=[])

        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(self.hparams.field_lengths_tabular),
            "va": self._make_metrics(self.hparams.field_lengths_tabular),
        })

        self._reg_buf = {
            "tr": {"preds": [], "targs": []},
            "va": {"preds": [], "targs": []},
        }

    def _make_metrics(self, field_lengths_tabular):
        metrics = nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "order_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.order_num_classes),
            "family_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.family_num_classes),
            "genus_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.genus_num_classes),
        })

        if self.num_cat > 0:
            cat_lengths = [field_lengths_tabular[i] for i in range(self.encoder.num_cat)]
            cat_acc = nn.ModuleList([
                torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
                for card in cat_lengths
            ])
            metrics["cat_acc"] = cat_acc

        return metrics

    def forward(self, x, mask=None, mask_special=None) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(x, mask=mask, mask_special=mask_special)
        z_cls = enc_out[:, 0, :]
        z_token = enc_out[:, 1:, :]
        con_mask_pred, cat_mask_pred = self.maskPredictor(z_token)

        return {
            "tokens": enc_out,
            "con_mask_pred": con_mask_pred,
            "cat_mask_pred": cat_mask_pred,
            "order_logits": self.classifier_order(z_cls),
            "family_logits": self.classifier_family(z_cls),
            "genus_logits": self.classifier_genus(z_cls),
        }

    def _cls_loss(self, logits, targets, metric):
        loss = self.cls_loss_fn(logits, targets)
        metric.update(logits, targets)
        return loss

    def step(self, batch: Tuple[torch.Tensor, ...], stage: str, just_forward=False):
        x, mask_special, mask, y_order, y_family, y_genus = batch
        out = self(x, mask=mask, mask_special=mask_special)

        recon_mask = mask_special & ~mask
        recon_mask_cat = recon_mask[:, :self.num_cat]
        recon_mask_con = recon_mask[:, self.num_cat:]

        if just_forward:
            return {"out": out, "recon_mask_cat": recon_mask_cat, "recon_mask_con": recon_mask_con}

        m = self.stage_metrics[stage[0:2]]

        con_loss = self._con_mask_loss(x[:, self.num_cat:], out["con_mask_pred"], recon_mask_con, stage)
        cat_loss = self._cat_mask_loss(x[:, :self.num_cat], out["cat_mask_pred"], recon_mask_cat, stage) if self.num_cat > 0 else torch.tensor(0.0, device=x.device)
        mask_loss = con_loss + cat_loss

        loss_order = self._cls_loss(out["order_logits"], y_order, m["order_acc"])
        loss_family = self._cls_loss(out["family_logits"], y_family, m["family_acc"])
        loss_genus = self._cls_loss(out["genus_logits"], y_genus, m["genus_acc"])

        total = loss_order + loss_family + loss_genus * self.hparams.train_genus + mask_loss

        logs_losses = {
            f"{stage}/loss_total": total,
            f"{stage}/loss_mask": mask_loss,
            f"{stage}/loss_order": loss_order,
            f"{stage}/loss_family": loss_family,
            f"{stage}/loss_genus": loss_genus,
        }
        logs_metrics = {
            f"{stage}/mask_mse": m["mask_mse"],
            f"{stage}/acc_order": m["order_acc"],
            f"{stage}/acc_family": m["family_acc"],
            f"{stage}/acc_genus": m["genus_acc"],
        }
        if self.num_cat > 0:
            for j, acc_metric in enumerate(m["cat_acc"]):
                logs_metrics[f"{stage}/cat_acc_{j}"] = acc_metric

        return {
            "loss": total, "logs_losses": logs_losses, "logs_metrics": logs_metrics,
            "batch_size": x.size(0), "recon_mask_cat": recon_mask_cat,
            "recon_mask_con": recon_mask_con, "out": out,
        }