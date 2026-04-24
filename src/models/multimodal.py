import torch
import torch.nn.functional as F
import torch.nn as nn
import lightning as L
from lightly.models.modules import SimCLRProjectionHead
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import timm

import torchmetrics
from typing import Any, List, Tuple, Dict

from src.models.tabular_models import Block,  TabularMaskPredictorHead
from src.models.utils import CLIPLoss, MLP
from src.dataset.predict_utils import reconstruct, reconstruct_raw

from contextlib import nullcontext


class MultimodalTransformerEncoder(nn.Module):
    '''
    Tabular Transformer Encoder based on BERT
    '''
    def __init__(self,img_dim, tab_dim, multi_dim, multi_transformer_num_layers) -> None:
        super(MultimodalTransformerEncoder, self).__init__()
        self.image_proj = nn.Linear(img_dim, multi_dim)
        self.image_norm = nn.LayerNorm(multi_dim)
        self.tabular_proj = nn.Linear(tab_dim, multi_dim) if tab_dim != multi_dim else nn.Identity()
        self.transformer_blocks = nn.ModuleList([
                            Block(dim=multi_dim, is_cross_attention=True, 
                                  encoder_dim=multi_dim) 
                            for i in range(multi_transformer_num_layers)
                            ])
        self.norm =  nn.LayerNorm(multi_dim)

        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=.02)
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()
    
    def forward(self, x: torch.Tensor, image_features: torch.Tensor, visualize=False) -> torch.Tensor:
        if len(image_features.shape) == 4:
            B,C,H,W = image_features.shape
            image_features = image_features.reshape(B,C,H*W).permute(0,2,1)
        image_features = self.image_proj(image_features)
        image_features = self.image_norm(image_features)
        x = self.tabular_proj(x)

        if visualize == False:
            for i, transformer_block in enumerate(self.transformer_blocks):
                x = transformer_block(x, encoder_hidden_states=image_features)
            x = self.norm(x)
            return x
        else:
            attns = []
            for i, transformer_block in enumerate(self.transformer_blocks):
                x, attn = transformer_block(x, encoder_hidden_states=image_features, visualize=visualize)
                attns.append(attn)
            x = self.norm(x)
            return x, attns


class NoTaxaMultimodalModule(L.LightningModule):
    """
    Base Module for Multimodal Models
    """

    def __init__(self, img_lit : L.LightningDataModule, tab_lit : L.LightningDataModule,
                 field_lengths_tabular: List[int],
                 lr: float = 1e-5, weight_decay: float = 1e-5,
                 multimodal_embedding_dim = 512, multimodal_transformer_num_layers=2,
                 projection_dim =128, temperature=0.07, lambda_0=0.5,
                 lambda_encoders=0, lambda_recon=1.0,
                 lambda_clip=1.0, freeze_encoders=True,
                 ) -> None:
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

        self.encoder_multimodal = MultimodalTransformerEncoder(self.img_embed_dim, self.tab_embed_dim, self.hparams.multimodal_embedding_dim, self.hparams.multimodal_transformer_num_layers)
        self.predictor_tabular_multi = TabularMaskPredictorHead(self.hparams.field_lengths_tabular, input_embedding_dim=self.hparams.multimodal_embedding_dim)

        # --- Metrics (par stage) ---
        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(),
            "va":   self._make_metrics(),
        })

        # buffers pour R2 reconstruction (par stage)
        self._reg_buf = {
            "tr": {"preds": [], "targs": []},
            "va":   {"preds": [], "targs": []},
        }

        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
        self.criterion_contrastive = CLIPLoss(temperature=self.hparams.temperature, lambda_0=self.hparams.lambda_0)

    def _make_metrics(self):
        # cat acc par colonne cat
        cat_lengths = [self.hparams.field_lengths_tabular[i] for i in range(self.num_cat)]
        cat_acc = nn.ModuleList([
            torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
            for card in cat_lengths
        ])

        return nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "cat_acc": cat_acc,
        })

    def forward(self, tabular_features: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction of tabular data.
        """
        y = self.encoder_multimodal(x=tabular_features, image_features=image_tokens)

        y_cls = y[:,0,:]  # CLS token
        y_tokens = y[:,1:,:]      # other tokens

        con_z, cat_z = self.predictor_tabular_multi(y_tokens)

        output = {
            "tokens": y,
            'con_mask_pred': con_z,
            'cat_mask_pred': cat_z,
        }
        
        return output
    
    # ---------- util: R2 safe ----------
    @staticmethod
    def _safe_r2(preds_1d: torch.Tensor, targets_1d: torch.Tensor) -> torch.Tensor:
        """R2 sur vecteurs 1D, retourne NaN si <2 samples ou variance nulle."""
        n = targets_1d.numel()
        if n < 2:
            return torch.tensor(float("nan"), device=targets_1d.device)

        y = targets_1d
        yhat = preds_1d
        y_mean = y.mean()

        ss_res = torch.sum((y - yhat) ** 2)
        ss_tot = torch.sum((y - y_mean) ** 2)

        # si ss_tot==0 (targets constantes), R2 n'est pas défini -> NaN (ou 0 selon ta préférence)
        if ss_tot <= 0:
            return torch.tensor(float("nan"), device=y.device)

        return 1.0 - (ss_res / ss_tot)
    
    # ---------- losses helpers ----------
    def _con_mask_loss(self, x_con, con_pred, recon_mask_con, stage: str):
        if not recon_mask_con.any():
            return x_con.new_zeros(())

        x_target = x_con.unsqueeze(-1)[recon_mask_con]  # (N,1)
        x_hat = con_pred[recon_mask_con]
        loss = self.reg_loss_fn(x_hat, x_target)

        # metrics + buffer R2
        self._reg_buf[stage[0:2]]["preds"].append(x_hat.detach())
        self._reg_buf[stage[0:2]]["targs"].append(x_target.detach())
        self.stage_metrics[stage[0:2]]["mask_mse"].update(x_hat, x_target)
        return loss

    def _cat_mask_loss(self, x_cat, cat_pred_list, recon_mask_cat, stage: str):
        total_loss = 0.0
        total_count = 0

        cat_acc_list = self.stage_metrics[stage[0:2]]["cat_acc"]

        for j in range(self.num_cat):
            idx = recon_mask_cat[:, j]
            if idx.sum() == 0:
                continue

            target = x_cat[idx, j].long()
            pred = cat_pred_list[j][idx]
            loss_j = self.cls_loss_fn(pred, target)

            total_loss += loss_j
            total_count += idx.sum()

            cat_acc_list[j].update(pred, target)

        if total_count == 0:
            return torch.tensor(0.0, device=x_cat.device)
        return total_loss / total_count
        
    def step(self, batch: Any, stage: str) -> torch.Tensor:
        x_image, x_tabular, mask_special_tabular, mask_tabular = batch

        # batching
        valid_mask = ~torch.isnan(x_tabular)
        img_batch = (x_image, x_tabular, valid_mask)
        tab_batch = (x_tabular, mask_special_tabular, mask_tabular)
        
        ctx = torch.no_grad() if self.hparams.freeze_encoders else nullcontext()
        
        with ctx:
            out_img = self.img_lit.step(img_batch, stage, just_forward=self.just_forward)
            out_tab = self.tab_lit.step(tab_batch, stage, just_forward=self.just_forward)
        
        loss_total_img = out_img.get("loss", torch.tensor(0.0, device=x_image.device))
        loss_total_tab = out_tab.get("loss", torch.tensor(0.0, device=x_image.device))

        # forward multimodal
        out_multi = self.forward(out_tab['out']['tokens'], out_img['out']['tokens'][:,1:,:])  # remove CLS token from image tokens

        # compute losses and metrics
        m = self.stage_metrics[stage[0:2]]
        
        # mask losses
        con_loss = self._con_mask_loss(x_tabular[:, self.num_cat:], out_multi["con_mask_pred"], out_tab["recon_mask_con"], stage)
        cat_loss = self._cat_mask_loss(x_tabular[:, :self.num_cat], out_multi["cat_mask_pred"], out_tab["recon_mask_cat"], stage)
        mask_loss = con_loss + cat_loss

        # CLIP loss
        z_img = self.projector_cls_imaging(out_img['out']['tokens'][:,0,:])  # CLS token imaging
        z_tab = self.projector_tabular(out_tab['out']['tokens'][:,0,:])  # CLS token tabulaire
        contrastive_loss, _, _ = self.criterion_contrastive(z_img, z_tab)

        
        total = self.hparams.lambda_recon * mask_loss # mask reconstruction
        total += self.hparams.lambda_clip * contrastive_loss # alignement contrastive des CLS tokens
        total += self.hparams.lambda_encoders * (loss_total_img + loss_total_tab) # encorders

        #TODO log catego metrics
        log_losses_multi = {
            f"{stage}/loss_mask": mask_loss,
            f"{stage}/loss_con_mask": con_loss,
            # f"{stage}/loss_cat_mask": cat_loss,
            f"{stage}/loss_clip": contrastive_loss,
            f"{stage}/total_loss": total,
        }
        log_loss = {
            **log_losses_multi,
            **({f"tab/{k}": v for k, v in out_tab["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {})
            }

        log_metrics_multi = {
            f"{stage}/mask_mse": m["mask_mse"],
        }

        log_metrics = {
            **log_metrics_multi,
            **({f"tab/{k}": v for k, v in out_tab["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {})
        }

        return {"loss": total, "logs_losses": log_loss, "logs_metrics": log_metrics, "batch_size": x_image.size(0)}

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        out = self.step(batch, stage="train")

        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"])
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"])

        return out["loss"]
    
    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        out = self.step(batch, stage="val")
        self.log_dict(out["logs_losses"], on_step=False, on_epoch=True, prog_bar=False, batch_size=out["batch_size"], sync_dist=True)
        self.log_dict(out["logs_metrics"], on_step=False, on_epoch=True, prog_bar=True, batch_size=out["batch_size"], sync_dist=True)
        return out["loss"]
    
    def predict_step(self, batch, batch_idx):
        x_image, x_tab, mask = batch
        n_mc = getattr(self, "n_mc", 1)

        print("==============",n_mc,"======================")
        if n_mc <= 1:
            # standard single pass
            out_tab = self.tab_lit(x_tab, mask=mask, mask_special=mask.clone())["tokens"]
            out_img = self.img_lit(x_image)["tokens"]
            out = self.forward(out_tab, out_img[:, 1:, :])
            return reconstruct(x_tab, out["con_mask_pred"], out["cat_mask_pred"],
                               torch.isnan(x_tab), self.num_cat, self.num_con)

        # --- MC Dropout: N forward passes with dropout active ---
        nan_mask = torch.isnan(x_tab)
        B, T = x_tab.shape

        mc_preds = []
        mc_confs = []

        for _ in range(n_mc):
            out_tab = self.tab_lit(x_tab, mask=mask, mask_special=mask.clone())["tokens"]
            out_img = self.img_lit(x_image)["tokens"]
            out = self.forward(out_tab, out_img[:, 1:, :])

            preds, confs = reconstruct_raw(
                out["con_mask_pred"], out["cat_mask_pred"],
                nan_mask, self.num_cat, self.num_con,
            )
            mc_preds.append(preds)
            mc_confs.append(confs)

        # stack: (N_mc, B, T)
        mc_preds = torch.stack(mc_preds)
        mc_confs = torch.stack(mc_confs)

        # --- Aggregate ---
        result = torch.full((B, T), float("nan"), device=x_tab.device)
        confidence = torch.full((B, T), float("nan"), device=x_tab.device)

        # continuous: mean prediction, std as uncertainty
        for j in range(self.num_con):
            col = self.num_cat + j
            idx = nan_mask[:, col]
            if idx.any():
                vals = mc_preds[:, idx, col]  # (N_mc, n_missing)
                result[idx, col] = vals.mean(dim=0)
                confidence[idx, col] = vals.std(dim=0)  # lower = more confident

        # categorical: majority vote, agreement ratio as confidence
        for j in range(self.num_cat):
            idx = nan_mask[:, j]
            if idx.any():
                votes = mc_preds[:, idx, j]  # (N_mc, n_missing)
                mode_val = votes.mode(dim=0).values
                agreement = (votes == mode_val.unsqueeze(0)).float().mean(dim=0)
                result[idx, j] = mode_val
                confidence[idx, j] = agreement  # higher = more confident

        return result, confidence


    def _log_r2_and_clear(self, stage: str):
        buf = self._reg_buf[stage[0:2]]
        if len(buf["targs"]) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(buf["preds"]).flatten()
            targs = torch.cat(buf["targs"]).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log(f"{stage}/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True, sync_dist=(stage=="val"), batch_size=targs.size(0))
        buf["preds"].clear()
        buf["targs"].clear()

    def on_train_epoch_end(self) -> None:
        self._log_r2_and_clear("train")
    
    def on_validation_epoch_end(self) -> None:
        self._log_r2_and_clear("val")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        # cosine = CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
        plateau = ReduceLROnPlateau(optimizer, mode="min", factor=0.75, patience=5, min_lr=1e-6)
        return {
            "optimizer": optimizer,
            "lr_scheduler": 
                {
                    "scheduler": plateau,
                    "monitor": "val/total_loss",  # obligatoire
                    "interval": "epoch",
                    "frequency": 1,
                    "name": "plateau",
                },
        }


class MultimodalModule(NoTaxaMultimodalModule):
    """
    Base Module for Multimodal Models
    """

    def __init__(self,order_num_classes, family_num_classes, genus_num_classes,
                 lambda_classif=1.0, train_genus=True,**kwargs
                 ) -> None:
        super().__init__(**kwargs)

        self.save_hyperparameters(ignore=["img_lit", "tab_lit"])

        self.classifier_order  = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.order_num_classes, hidden_dims=[])
        self.classifier_family = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.family_num_classes, hidden_dims=[])
        self.classifier_genus  = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.genus_num_classes, hidden_dims=[])

        # --- Metrics (par stage) ---
        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(),
            "va":   self._make_metrics(),
        })
        

    def _make_metrics(self):
        # cat acc par colonne cat
        cat_lengths = [self.hparams.field_lengths_tabular[i] for i in range(self.num_cat)]
        cat_acc = nn.ModuleList([
            torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
            for card in cat_lengths
        ])

        return nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "order_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.order_num_classes),
            "family_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.family_num_classes),
            "genus_acc": torchmetrics.Accuracy(task="multiclass", num_classes=self.hparams.genus_num_classes),
            "cat_acc": cat_acc,
        })

    def forward(self, tabular_features: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction of tabular data.
        """
        y = self.encoder_multimodal(x=tabular_features, image_features=image_tokens)

        y_cls = y[:,0,:]  # CLS token
        y_tokens = y[:,1:,:]      # other tokens

        con_z, cat_z = self.predictor_tabular_multi(y_tokens)

        z_order = self.classifier_order(y_cls)
        z_family = self.classifier_family(y_cls)
        z_genus = self.classifier_genus(y_cls)

        output = {
            "tokens": y,
            'con_mask_pred': con_z,
            'cat_mask_pred': cat_z,
            'order_logits': z_order,
            'family_logits': z_family,
            'genus_logits': z_genus
        }
        
        return output
    

    def _cls_loss(self, logits, targets, metric):
        loss = self.cls_loss_fn(logits, targets)
        metric.update(logits, targets)
        return loss

        
    def step(self, batch: Any, stage: str) -> torch.Tensor:
        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        # batching
        valid_mask = ~torch.isnan(x_tabular)
        img_batch = (x_image, x_tabular, valid_mask, y_order, y_family, y_genus)
        tab_batch = (x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus)
        

        ctx = torch.no_grad() if self.hparams.freeze_encoders else nullcontext()
        
        with ctx:
            out_img = self.img_lit.step(img_batch, stage, just_forward=self.just_forward)
            out_tab = self.tab_lit.step(tab_batch, stage, just_forward=self.just_forward)
        
        loss_total_img = out_img.get("loss", torch.tensor(0.0, device=x_image.device))
        loss_total_tab = out_tab.get("loss", torch.tensor(0.0, device=x_image.device))

        # forward multimodal
        out_multi = self.forward(out_tab['out']['tokens'], out_img['out']['tokens'][:,1:,:])  # remove CLS token from image tokens

        # compute losses and metrics
        m = self.stage_metrics[stage[0:2]]
        
        # mask losses
        con_loss = self._con_mask_loss(x_tabular[:, self.num_cat:], out_multi["con_mask_pred"], out_tab["recon_mask_con"], stage)
        cat_loss = self._cat_mask_loss(x_tabular[:, :self.num_cat], out_multi["cat_mask_pred"], out_tab["recon_mask_cat"], stage)
        mask_loss = con_loss + cat_loss

        # cls losses
        loss_order = self._cls_loss(out_multi["order_logits"], y_order, m["order_acc"])
        loss_family = self._cls_loss(out_multi["family_logits"], y_family, m["family_acc"])
        loss_genus = self._cls_loss(out_multi["genus_logits"], y_genus, m["genus_acc"]) 

        # CLIP loss
        z_img = self.projector_cls_imaging(out_img['out']['tokens'][:,0,:])  # CLS token imaging
        z_tab = self.projector_tabular(out_tab['out']['tokens'][:,0,:])  # CLS token tabulaire
        contrastive_loss, _, _ = self.criterion_contrastive(z_img, z_tab)

        total = self.hparams.lambda_classif* (loss_order + loss_family + loss_genus*self.hparams.train_genus)  # taxio classif
        total += self.hparams.lambda_recon * mask_loss # mask reconstruction
        total += self.hparams.lambda_clip * contrastive_loss # alignement contrastive des CLS tokens
        total += self.hparams.lambda_encoders * (loss_total_img + loss_total_tab) # encorders

        log_losses_multi = {
            f"{stage}/loss_order": loss_order,
            f"{stage}/loss_family": loss_family,
            f"{stage}/loss_genus": loss_genus,
            f"{stage}/loss_mask": mask_loss,
            f"{stage}/loss_con_mask": con_loss,
            # f"{stage}/loss_cat_mask": cat_loss,
            f"{stage}/loss_clip": contrastive_loss,
            f"{stage}/total_loss": total,
        }
        log_loss = {
            **log_losses_multi,
            **({f"tab/{k}": v for k, v in out_tab["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_losses"].items()} if self.hparams.lambda_encoders > 0 else {})
            }

        log_metrics_multi = {
            f"{stage}/mask_mse": m["mask_mse"],
            f"{stage}/top1_acc_order": m["order_acc"],
            f"{stage}/top1_acc_family": m["family_acc"],
            f"{stage}/top1_acc_genus": m["genus_acc"],
        }

        log_metrics = {
            **log_metrics_multi,
            **({f"tab/{k}": v for k, v in out_tab["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {}),
            **({f"img/{k}": v for k, v in out_img["logs_metrics"].items()} if self.hparams.lambda_encoders > 0 else {})
        }

        return {"loss": total, "logs_losses": log_loss, "logs_metrics": log_metrics, "batch_size": x_image.size(0)}
