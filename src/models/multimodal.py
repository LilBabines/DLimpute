import torch
import torch.nn.functional as F
import torch.nn as nn
import lightning as L
from lightly.models.modules import SimCLRProjectionHead
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import timm

import torchmetrics
from typing import Any, List, Tuple, Dict

from src.models.tabular_models import Block, TabularTransformerEncoder, TabularMaskPredictorHead, TabularCLSPredictorHead
from src.models.image_models import load_backbone_from_ckpt, build_model_backbone, ImageMaskPredictorHead
from src.models.utils import CLIPLoss, MLP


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


class MultimodalModule(L.LightningModule):
    """
    Base Module for Multimodal Models
    """

    def __init__(self, img_lit : L.LightningDataModule, tab_lit : L.LightningDataModule, hparams) -> None:
        super().__init__()
        
        self.img_lit = img_lit
        self.img_embed_dim = self.img_lit.backbone.num_features
        self.projector_cls_imaging = SimCLRProjectionHead(self.img_embed_dim, self.img_embed_dim, self.hparams.projection_dim)

        self.tab_lit = tab_lit
        self.tab_embed_dim = self.tab_lit.encoder.tabular_embedding_dim
        self.projector_tabular = SimCLRProjectionHead(self.tab_embed_dim, self.tab_embed_dim, self.hparams.projection_dim)

        self.encoder_multimodal = MultimodalTransformerEncoder(self.img_embed_dim, self.tab_embed_dim, self.hparams.multimodal_embedding_dim, self.hparams.multimodal_transformer_num_layers)
        self.predictor_tabular_multi = TabularMaskPredictorHead(self.hparams.field_lengths_tabular, input_embedding_dim=self.hparams.multimodal_embedding_dim)

        self.classifier_order  = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.order_num_classes, hidden_dims=[])
        self.classifier_family = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.family_num_classes, hidden_dims=[])
        self.classifier_genus  = MLP(input_dim=self.hparams.multimodal_embedding_dim, output_dim=self.hparams.genus_num_classes, hidden_dims=[])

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


        self.save_hyperparameters(hparams)

    def _make_metrics(self):
        # cat acc par colonne cat
        cat_lengths = [self.hparams.field_lengths_tabular[i] for i in range(self.encoder.num_cat)]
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


    # def load_pretrained_backbone_weights(self,imaging_pt_checkpoint, tabular_pt_checkpoint) -> None:

    #     if imaging_pt_checkpoint is not None:
    #         load_backbone_from_ckpt(backbone=self.encoder_imaging,ckpt_path=imaging_pt_checkpoint, prefix="model.backbone.", strict=False)
    #     if tabular_pt_checkpoint is not None:
    #         load_backbone_from_ckpt(backbone=self.encoder_tabular,ckpt_path=tabular_pt_checkpoint, prefix="encoder.", strict=False)


    def forward(self, tabular_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction of tabular data.
        """
        y = self.encoder_multimodal(x=tabular_features[:,1:], image_features=image_features[:,1:])

        con_z, cat_z = self.predictor_tabular_multi(y)

        z_order = self.orderPredictor(y)
        z_family = self.familyPredictor(y)
        z_genus = self.genusPredictor(y)

        output = {
            'masked_tabular': con_z,
            'masked_tabular_cat': cat_z,
            'order': z_order,
            'family': z_family,
            'genus': z_genus
        }
        
        return output, y[:,0,:]
    
    def _compute_cls_loss_and_update_metric(self, logits: torch.Tensor, targets: torch.Tensor, metrics: List[torchmetrics.Metric]) -> torch.Tensor:
        loss = self.criterion_cls(logits, targets)
        mask_target = targets != -1
        if mask_target.any():
            logits = logits[mask_target]
            targets = targets[mask_target]
            for metric in metrics:
                metric.update(logits, targets)
        return loss
    
    def _compute_reg_loss(self, y_true: torch.Tensor,
                          y_pred: torch.Tensor,
                          mask: torch.Tensor ) -> torch.Tensor:
        """
        Calcule une SmoothL1 (Huber) uniquement sur les targets valides (non-NaN).
        
        Args:
            y_true: (B, 30) ou (..., 30) - peut contenir des NaN
            y_pred: même shape que y_true
            mask: bool ou 0/1 même shape que y_true (True = on garde). Si None, on construit mask = ~isnan(y_true).
        
        Returns:
            loss scalaire (tensor)
        """
        if mask.any().item() == False:
            # pas d'éléments valides -> loss nulle
            return torch.tensor(0.0, device=y_true.device, dtype=y_true.dtype)
        
        # 1) Construire/normaliser le mask
        if mask is None:
            mask = ~torch.isnan(y_true)
        else:
            mask = mask.bool()


        # 2) Remplacer les NaN pour éviter des NaN dans le calcul (même si masqué)
        #    (important si quelqu'un fait des ops avant masking)
        y_true_safe = torch.nan_to_num(y_true, nan=0.0)

        # 3) Loss élément-par-élément (pas de réduction ici)
        #    smooth_l1_loss avec reduction="none" donne la loss par entrée
        per_elem = F.smooth_l1_loss( y_pred.squeeze(), y_true_safe,reduction="none", beta=1.0 )

        # 4) Appliquer le mask
        per_elem = per_elem * mask

        # 5) Réduction (mean = moyenne sur le nb d'éléments valides)
        denom = mask.sum().clamp_min(1)  # évite division par 0
        per_elem = per_elem.sum() / denom

        assert not torch.isnan(per_elem).any(), "NaN dans la loss de régression"
        assert torch.isfinite(per_elem).all(), "Inf dans la loss de régression"
        
        return per_elem
    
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
    

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

        # cosine = CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
        plateau = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7)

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


class TIPCustomModule(MultimodalBaseModule):
    '''
    TIP model for multimodal pretraining
    '''
    def __init__(self, hparams) -> None:
        super().__init__(hparams)
        
        self.save_hyperparameters(hparams)
        
        self.initialize_imaging_encoder_and_projector()
        self.initialize_tabular_encoder_and_projector()
        self.initialize_multimodal_encoder_and_predictor()

        self.initialize_metrics(n_orders=37, n_families=213, n_genus=1899)

        self.criterion_cls = nn.CrossEntropyLoss(ignore_index=-1)
        self.criterion_recon = nn.MSELoss()
        self.criterion_contrastive = CLIPLoss(temperature=self.hparams.temperature, lambda_0=self.hparams.lambda_0)
    

        
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        mask = mask_special_tabular & ~mask_tabular

        # forward pass
        z_image, image_features = self.forward_imaging(x_image)
        z_tabular, tabular_features = self.forward_tabular(x_tabular, mask=mask_tabular, mask_special=mask_special_tabular)
        outputs_multimodal, _ = self.forward_multimodal(tabular_features, image_features)

        assert not torch.isnan(z_image).any(), "NaN in image projection"
        assert not torch.isnan(z_tabular).any(), "NaN in tabular projection"
        assert not torch.isnan(image_features).any(), "NaN in image features"
        assert not torch.isnan(tabular_features).any(), "NaN in tabular features"


        assert outputs_multimodal['masked_tabular'].isnan().sum() == 0, "NaN in masked tabular output"
        assert outputs_multimodal['order'].isnan().sum() == 0, "NaN in order output"
        assert outputs_multimodal['family'].isnan().sum() == 0, "NaN in family output"
        assert outputs_multimodal['genus'].isnan().sum() == 0, "NaN in genus output"

        assert image_features.isnan().sum() == 0, "NaN in image features"
        assert tabular_features.isnan().sum() == 0, "NaN in tabular features"

        # compute losses
        loss_order = self._compute_cls_loss_and_update_metric(outputs_multimodal['order'], y_order, [self.top1_acc_order_train])
        loss_family = self._compute_cls_loss_and_update_metric(outputs_multimodal['family'], y_family, [self.top1_acc_family_train])
        loss_genus = self._compute_cls_loss_and_update_metric(outputs_multimodal['genus'], y_genus, [self.top1_acc_genus_train])


        loss_recon = self._compute_reg_loss(x_tabular, outputs_multimodal['masked_tabular'], mask=mask)
        # ---- (optionnel) R2 train sur epoch uniquement (accumuler)
        if mask.any():
            self._train_reg_preds.append(outputs_multimodal['masked_tabular'][mask].detach())
            self._train_reg_targets.append(x_tabular[mask].detach())

        loss_clip, _, _ = self.criterion_contrastive(z_image, z_tabular)

        total_loss = self.hparams.lambda_classif * (loss_order + loss_family + loss_genus) + self.hparams.lambda_recon * loss_recon + self.hparams.lambda_clip * loss_clip

        self.log_dict({
            'train/loss_order': loss_order,
            'train/loss_family': loss_family,
            'train/loss_genus': loss_genus,
            'train/loss_recon': loss_recon,
            'train/total_loss': total_loss,
            'train/loss_clip': loss_clip,
        }, on_step=True, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        self.log_dict({
            'train/top1_acc_order': self.top1_acc_order_train,
            'train/top1_acc_family': self.top1_acc_family_train,
            'train/top1_acc_genus': self.top1_acc_genus_train,
        }, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        return total_loss

    def on_train_epoch_end(self):
        if len(self._train_reg_targets) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._train_reg_preds).flatten()
            targs = torch.cat(self._train_reg_targets).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log("train/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True)

        self._train_reg_preds.clear()
        self._train_reg_targets.clear()
    
    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        
        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        mask = mask_special_tabular & ~mask_tabular

        # forward pass
        z_image, image_features = self.forward_imaging(x_image)
        z_tabular, tabular_features = self.forward_tabular(x_tabular, mask=mask_tabular, mask_special=mask_special_tabular)
        outputs_multimodal, _ = self.forward_multimodal(tabular_features, image_features)

        # compute losses
        loss_order = self._compute_cls_loss_and_update_metric(outputs_multimodal['order'], y_order, self.m_order_val)
        loss_family = self._compute_cls_loss_and_update_metric(outputs_multimodal['family'], y_family, self.m_family_val)
        loss_genus = self._compute_cls_loss_and_update_metric(outputs_multimodal['genus'], y_genus, self.m_genus_val)

        loss_recon = self._compute_reg_loss(x_tabular, outputs_multimodal['masked_tabular'], mask=mask)
        # ---- accumuler pour R2 epoch
        if mask.any():
            self._val_reg_preds.append(outputs_multimodal['masked_tabular'][mask].detach())
            self._val_reg_targets.append(x_tabular[mask].detach())

        loss_clip, _, _ = self.criterion_contrastive(z_image, z_tabular)

        total_loss = self.hparams.lambda_classif * (loss_order + loss_family + loss_genus) + self.hparams.lambda_recon * loss_recon + self.hparams.lambda_clip * loss_clip

        self.log_dict({
            'val/loss_order': loss_order,
            'val/loss_family': loss_family,
            'val/loss_genus': loss_genus,
            'val/loss_recon': loss_recon,
            'val/total_loss': total_loss,
            'val/loss_clip': loss_clip,
        }, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        self.log_dict({
            'val/top1_acc_order': self.top1_acc_order_val,
            'val/top1_acc_family': self.top1_acc_family_val,
            'val/top1_acc_genus': self.top1_acc_genus_val,
            'val/top3_acc_order': self.top3_acc_order_val,
            'val/top3_acc_family': self.top3_acc_family_val,
            'val/top3_acc_genus': self.top3_acc_genus_val,
        }, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        return total_loss

    def on_validation_epoch_end(self):
        # R2 safe
        if len(self._val_reg_targets) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._val_reg_preds).flatten()
            targs = torch.cat(self._val_reg_targets).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log("val/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True)

        self._val_reg_preds.clear()
        self._val_reg_targets.clear()

    def on_predict_epoch_start(self):
        self._pred_reg_preds = []
        self._pred_reg_target = []

        self.top1_acc_order_preds.reset()
        self.top1_acc_family_preds.reset()
        self.top1_acc_genus_preds.reset()
        self.top3_acc_order_preds.reset()
        self.top3_acc_family_preds.reset()
        self.top3_acc_genus_preds.reset()


        
    def predict_step(self, batch: Any):

        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        mask = mask_special_tabular & ~mask_tabular

        # forward pass
        z_image, image_features = self.forward_imaging(x_image)
        z_tabular, tabular_features = self.forward_tabular(x_tabular, mask=mask_tabular, mask_special=mask_special_tabular)
        outputs_multimodal, _ = self.forward_multimodal(tabular_features, image_features)

            # ---- accumuler pour R2 epoch
        if mask.any():
            self._pred_reg_preds.append(outputs_multimodal['masked_tabular'][mask].detach())
            self._pred_reg_target.append(x_tabular[mask].detach())

        

        loss_order = self._compute_cls_loss_and_update_metric(outputs_multimodal['order'], y_order, [self.top1_acc_order_preds, self.top3_acc_order_preds])
        loss_family = self._compute_cls_loss_and_update_metric(outputs_multimodal['family'], y_family, [self.top1_acc_family_preds, self.top3_acc_family_preds])
        loss_genus = self._compute_cls_loss_and_update_metric(outputs_multimodal['genus'], y_genus, [self.top1_acc_genus_preds, self.top3_acc_genus_preds])

        return  outputs_multimodal

    def on_predict_epoch_end(self):
        # R2 safe
        if len(self._pred_reg_target) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._pred_reg_preds).flatten()
            targs = torch.cat(self._pred_reg_target).flatten()
            r2 = self._safe_r2(preds, targs)

        self._pred_reg_preds.clear()
        self._pred_reg_target.clear()

        metrics = {
        "top1_acc_order":  self.top1_acc_order_preds.compute(),
        # "top3_acc_order":  self.top3_acc_order_preds.compute(),
        "top1_acc_family": self.top1_acc_family_preds.compute(),
        # "top3_acc_family": self.top3_acc_family_preds.compute(),
        "top1_acc_genus":  self.top1_acc_genus_preds.compute(),
        # "top3_acc_genus":  self.top3_acc_genus_preds.compute(),
        "r2_reconstruction": r2,
        }

        # Affichage propre (rank 0 si DDP)
        if self.trainer.is_global_zero:
            print({k: float(v) for k, v in metrics.items()})

        # reset si besoin
        for m in [
            self.top1_acc_order_preds, self.top3_acc_order_preds,
            self.top1_acc_family_preds, self.top3_acc_family_preds,
            self.top1_acc_genus_preds, self.top3_acc_genus_preds,
        ]:
            m.reset()
    

            
    
if __name__ == "__main__":

    # unit test
    args= {
        'model': 'bioclip',
        'embedding_dim': 512,
        'projection_dim': 128,
        'tabular_embedding_dim': 512,
        'multimodal_embedding_dim': 512,
        'multimodal_transformer_num_layers': 2,
        'temperature': 0.07,
        'lambda_0': 0.5,
        'field_lengths_tabular': [1]*15,
        'embedding_dropout': 0.1,
        'drop_rate': 0.1,
        'n_transformer_blocks': 4,
        'lr': 1e-3,
        'weight_decay': 1e-5,
        'lambda_classif': 1.0,
        'lambda_recon': 1.0,
        'lambda_clip': 1.0,
    }

    model = TIPCustomModule(args)
    model.initialize_imaging_encoder_and_projector()
    # model.load_pretrained_imaging_weights("/home/auguste/Desktop/Phenofish/runs/image_reg_classif_model_resnet34_genus_250epochs/checkpoints/last.ckpt")
    model.initialize_tabular_encoder_and_projector()
    model.initialize_multimodal_encoder_and_predictor()

    batch_size = 256

    x = torch.randn(batch_size,3,224,224)
    tabular = torch.randn(batch_size,15)
    mask = torch.zeros(batch_size,15).bool()
    mask_special = torch.ones(batch_size,15).bool()

    mask[:, :5] = 1  # mask first 5 features
    mask_special[:, :8] = 1  # only predict first 8 features

    y_order = torch.randint(0,37,(batch_size,))
    y_family = torch.randint(0,213,(batch_size,))
    y_genus = torch.randint(0,1899,(batch_size,))

    # move model and data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    x = x.to(device)
    tabular = tabular.to(device)
    mask = mask.to(device)
    mask_special = mask_special.to(device)
    y_order = y_order.to(device)
    y_family = y_family.to(device)
    y_genus = y_genus.to(device)
    batch = (x, tabular, mask_special, mask,  y_order, y_family, y_genus)

    output = model.training_step(batch, 0)
    print("Output training step:", output)
    output = model.validation_step(batch, 0)
    print("Output validation step:", output)
