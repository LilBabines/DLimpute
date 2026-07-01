import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torch.optim.lr_scheduler import CosineAnnealingLR

from typing import Dict, Optional, Tuple, List

from src.models.utils import MLP, TargetHeadsMixin
from src.dataset.predict_utils import predict_with_mc, enable_mc_dropout


class ImageModule(TargetHeadsMixin, L.LightningModule):
    """Image module: reconstruct tabular features from the image (imputation)
    + (optional) classification targets driven by ``target_info``."""

    def __init__(self, lr: float = 1e-4,
                 lr_backbone: float = 1e-5,
                 weight_decay: float = 1e-2,
                 field_lengths_tabular=[1]*30,
                 backbone_name="vit_small_patch32_224",
                 target_info=None, target_weights: Optional[dict] = None):
        super().__init__()
        self.save_hyperparameters()

        self.backbone = build_model_backbone(backbone_name=backbone_name)
        self.embedding_dim = self.backbone.num_features

        self.tabPredictorHead = ImageMaskPredictorHead(
            field_lengths_tabular=field_lengths_tabular, input_dim=self.embedding_dim,
        )
        self.num_cat = self.tabPredictorHead.num_cat
        self.num_con = self.tabPredictorHead.num_con

        self.lr = lr
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay
        self.n_mc = 1
        self.reg_loss_fn = torch.nn.MSELoss()
        self.cls_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1)

        self.target_weights = target_weights or {}
        self.build_target_heads(self.embedding_dim, target_info)

        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(field_lengths_tabular),
            "va": self._make_metrics(field_lengths_tabular),
        })
        self._reg_buf = {"tr": {"preds": [], "targs": []}, "va": {"preds": [], "targs": []}}

    def _make_metrics(self, field_lengths_tabular):
        cat_lengths = [field_lengths_tabular[i] for i in range(self.num_cat)]
        metrics = nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "cat_acc": nn.ModuleList([
                torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
                for card in cat_lengths
            ]),
        })
        metrics.update(self.make_target_metrics())
        return metrics

    def _con_mask_loss(self, y_true, y_pred, mask, stage: str):
        x_target = y_true[mask]
        x_hat = y_pred[mask]
        loss = self.reg_loss_fn(x_hat, x_target)
        self._reg_buf[stage[0:2]]["preds"].append(x_hat.detach())
        self._reg_buf[stage[0:2]]["targs"].append(x_target.detach())
        self.stage_metrics[stage[0:2]]["mask_mse"].update(x_hat, x_target)
        return loss

    def _cat_mask_loss(self, y_true, y_pred_list, mask, stage: str):
        total_loss = torch.tensor(0.0, device=y_true.device)
        total_count = 0
        cat_acc_modules = self.stage_metrics[stage[0:2]]["cat_acc"]
        for j in range(self.num_cat):
            idx = mask[:, j]
            if idx.sum() == 0:
                continue
            target = y_true[idx, j].long()
            pred = y_pred_list[j][idx]
            total_loss = total_loss + self.cls_loss_fn(pred, target)
            total_count += 1                       # moyenne par champ (cohérent avec le tabulaire)
            cat_acc_modules[j].update(pred, target)
        if total_count == 0:
            return torch.tensor(0.0, device=y_true.device)
        return total_loss / total_count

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

    def _log_r2_and_clear(self, stage: str):
        buf = self._reg_buf[stage[0:2]]
        if len(buf["targs"]) == 0:
            r2, bs = torch.tensor(float("nan"), device=self.device), 1
        else:
            preds = torch.cat(buf["preds"]).flatten()
            targs = torch.cat(buf["targs"]).flatten()
            r2, bs = self._safe_r2(preds, targs), targs.size(0)
        self.log(f"{stage}/r2_reconstruction", r2, on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=(stage == "val"), batch_size=bs)
        buf["preds"].clear()
        buf["targs"].clear()

    def forward(self, x) -> Dict[str, torch.Tensor]:
        tokens = self.backbone.forward_features(x)      # B, N+1, D
        z_cls = tokens[:, 0, :]                          # reservé au CLIP / classif
        z_reg = tokens[:, 1:, :].mean(dim=1)             # moyenne des patchs (mêmes tokens que la cross-attn)
        # le head de reconstruction lit la représentation par patchs (poolée),
        # exactement les tokens que la fusion multimodale interroge en attention.
        y_con, y_cat = self.tabPredictorHead(z_reg)
        return {
            "tokens": tokens,
            "con_mask_pred": y_con,
            "cat_mask_pred": y_cat,
            "target_logits": self.compute_target_logits(z_cls),
        }

    def step(self, batch, stage: str, just_forward=False):
        # agnostic batch: (image, features, valid_mask, targets)
        image, features, valid_mask = batch[0], batch[1], batch[2]
        targets = batch[3] if len(batch) > 3 else {}
        if valid_mask is None:
            valid_mask = ~torch.isnan(features)

        out = self(image)
        if just_forward:
            return {"out": out}

        mask_cat = valid_mask[:, :self.num_cat]
        mask_con = valid_mask[:, self.num_cat:]
        features_cat = features[:, :self.num_cat]
        features_con = features[:, self.num_cat:]

        loss_reg = self._con_mask_loss(features_con, out["con_mask_pred"], mask_con, stage) if mask_con.any() else features.new_zeros(())
        loss_cat = self._cat_mask_loss(features_cat, out["cat_mask_pred"], mask_cat, stage) if mask_cat.any() else features.new_zeros(())
        mask_loss = loss_reg + loss_cat

        m = self.stage_metrics[stage[0:2]]
        clf_loss, clf_log_losses, clf_log_metrics = self.target_loss(out["target_logits"], targets, m, stage)
        loss = mask_loss + clf_loss

        logs_losses = {f"{stage}/loss_con_mask": loss_reg, f"{stage}/loss_cat_mask": loss_cat,
                       f"{stage}/loss_mask": mask_loss, f"{stage}/total_loss": loss, **clf_log_losses}
        logs_metrics = {f"{stage}/mask_mse": m["mask_mse"], **clf_log_metrics}

        if self.num_cat > 0:
            for j, acc_metric in enumerate(m["cat_acc"]):
                logs_metrics[f"{stage}/cat_acc_{j}"] = acc_metric

        return {"loss": loss, "logs_losses": logs_losses, "logs_metrics": logs_metrics,
                "batch_size": features.size(0), "out": out}

    def training_step(self, batch, batch_idx):
        out = self.step(batch, stage="train")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=out["batch_size"])
        return out["loss"]

    def on_train_epoch_end(self):
        self._log_r2_and_clear("train")

    def validation_step(self, batch, batch_idx):
        out = self.step(batch, "val")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, sync_dist=True, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=out["batch_size"])
        return out["loss"]

    def on_validation_epoch_end(self):
        self._log_r2_and_clear("val")

    def predict_step(self, batch, batch_idx):
        image, features, mask = batch
        # nan_mask = torch.isnan(features)
        n_mc = getattr(self, "n_mc", 1)
        if n_mc > 1:
            enable_mc_dropout(self)

        def _forward():
            return self(image)

        return predict_with_mc(_forward, features, mask, self.num_cat, self.num_con, n_mc)

    def configure_optimizers(self):
        # LR différenciés : backbone pré-entraîné bas, tête neuve plus haut.
        backbone_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (backbone_params if name.startswith("backbone.") else head_params).append(p)
        groups = [{"params": head_params, "lr": self.lr}]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": self.lr_backbone})
        optimizer = torch.optim.AdamW(groups, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class ImageMaskPredictorHead(nn.Module):

    def __init__(self, field_lengths_tabular: List[int], input_dim: int) -> None:
        super(ImageMaskPredictorHead, self).__init__()
        self.input_dim = input_dim
        self.field_lengths_tabular = field_lengths_tabular
        self.cat_lengths_tabular = []
        self.con_lengths_tabular = []
        self.cat_classifiers_head = nn.ModuleList()

        for x in self.field_lengths_tabular:
            if x == 1:
                self.con_lengths_tabular.append(x)
            else:
                self.cat_lengths_tabular.append(x)
                self.cat_classifiers_head.append(nn.Linear(self.input_dim, x, bias=True))

        self.num_con = len(self.con_lengths_tabular)
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)
        self.con_regressor = MLP(input_dim=self.input_dim, output_dim=self.num_con, hidden_dims=[self.input_dim // 2])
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
        con_y = self.con_regressor(x)
        cat_y = [head(x) for _, head in enumerate(self.cat_classifiers_head)]
        return con_y, cat_y


def build_model_backbone(backbone_name: str = "vit_small_patch32_224") -> torch.nn.Module:
    if backbone_name.startswith("vit"):
        import timm
        backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="")
    else:
        raise ValueError(f"Backbone {backbone_name} not supported. Choose 'vitXX'.")
    return backbone


def load_backbone_from_ckpt(ckpt_path: str, backbone: nn.Module,
                            prefix: str = "model.backbone.", strict: bool = True) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"]
    backbone_state = {k.replace(prefix, ""): v for k, v in state_dict.items() if k.startswith(prefix)}
    missing_keys, unexpected_keys = backbone.load_state_dict(backbone_state, strict=strict)
    if missing_keys:
        print("=== Missing keys ===")
        for k in missing_keys:
            print(k)
    if unexpected_keys:
        print("\n=== Unexpected keys ===")
        for k in unexpected_keys:
            print(k)
    print(f"Loaded backbone weights from {ckpt_path}.")