import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import List, Tuple, Dict
from src.models.utils import CLSPredictorHead



class ImageModule(L.LightningModule):

    def __init__(self, field_lengths_tabular:List[int], lr: float = 1e-5, 
                 order_num_classes=37, family_num_classes=213, genus_num_classes=1899,
                 backbone_name: str = "vit_small_patch16_224",):
        super().__init__()
        self.save_hyperparameters()
        
        #-------------- Model ---------------
        self.model = build_model_backbone(backbone_name=backbone_name)
        self.output_img_dim = self.model.embed_dim  # timm: dimension embedding

        self.maskPredictor = ImageMaskPredictorHead(field_lengths_tabular=field_lengths_tabular, input_embedding_dim=self.output_img_dim)
        self.num_cat = self.maskPredictor.num_cat
        self.num_con = self.maskPredictor.num_con

        self.orderPredictor = CLSPredictorHead(num_classes=order_num_classes, input_dim=self.output_img_dim)
        self.familyPredictor = CLSPredictorHead(num_classes=family_num_classes, input_dim=self.output_img_dim+order_num_classes)
        self.genusPredictor = CLSPredictorHead(num_classes=genus_num_classes, input_dim=self.output_img_dim+order_num_classes+family_num_classes)


        # --- Losses ---
        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

        # --- Metrics (par stage) ---
        self.stage_metrics = nn.ModuleDict({
            "tr": self._make_metrics(field_lengths_tabular, order_num_classes, family_num_classes, genus_num_classes),
            "va":   self._make_metrics(field_lengths_tabular, order_num_classes, family_num_classes, genus_num_classes),
        })

        # buffers pour R2 reconstruction (par stage)
        self._reg_buf = {
            "tr": {"preds": [], "targs": []},
            "va":   {"preds": [], "targs": []},
        }

    def _make_metrics(self, field_lengths_tabular, order_c, family_c, genus_c):
        # cat acc par colonne cat
        cat_lengths = [field_lengths_tabular[i] for i in range(self.num_cat)]
        cat_acc = nn.ModuleList([
            torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
            for card in cat_lengths
        ])

        return nn.ModuleDict({
            "mask_mse": torchmetrics.MeanSquaredError(),
            "order_acc": torchmetrics.Accuracy(task="multiclass", num_classes=order_c),
            "family_acc": torchmetrics.Accuracy(task="multiclass", num_classes=family_c),
            "genus_acc": torchmetrics.Accuracy(task="multiclass", num_classes=genus_c),
            "cat_acc": cat_acc,
        })
    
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

        x_target = x_con[recon_mask_con]  # (N,1) .unsqueeze(-1)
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

    def _cls_loss(self, logits, targets, metric):
        valid_idx = targets != -1

        if valid_idx.sum() == 0:
            print("empty cls loss batch")
            return logits.new_zeros(())
        
        loss = self.cls_loss_fn(logits[valid_idx], targets[valid_idx])
        metric.update(logits[valid_idx], targets[valid_idx])
        return loss
    

    def forward(self, x):

        enc_out = self.model.forward_features(x)

        z_cls = enc_out[:, 0, :]                         # B, D
        z_reg = enc_out[:, 1:, :].mean(dim=1)
        # mask predictor
        con_mask_pred, cat_mask_pred = self.maskPredictor(z_reg)

        logits_order = self.orderPredictor(z_cls)
        logits_family = self.familyPredictor(torch.concat([z_cls, logits_order], dim=1))
        logits_genus = self.genusPredictor(torch.concat([z_cls, logits_order, logits_family], dim=1))

        return {"con_mask_pred": con_mask_pred, "cat_mask_pred": cat_mask_pred,
                "order_logits": logits_order,
                "family_logits": logits_family,
                "genus_logits": logits_genus, }

    def step(self, batch: Tuple[torch.Tensor, ...], stage: str):

        image,tabular, mask_special, mask, y_order, y_family, y_genus = batch
        out = self.forward(image)

        recon_mask = mask_special & ~mask
        recon_mask_cat = recon_mask[:, :self.num_cat]
        recon_mask_con = recon_mask[:, self.num_cat:]

        m = self.stage_metrics[stage[0:2]]

        # # mask losses
        # con_loss = self._con_mask_loss(tabular[:, self.num_cat:], out["con_mask_pred"], recon_mask_con, stage)
        # cat_loss = self._cat_mask_loss(tabular[:, :self.num_cat], out["cat_mask_pred"], recon_mask_cat, stage)
        # mask_loss = con_loss + cat_loss

        # cls losses
        loss_order = self._cls_loss(out["order_logits"], y_order, m["order_acc"])
        loss_family = self._cls_loss(out["family_logits"], y_family, m["family_acc"])
        loss_genus = self._cls_loss(out["genus_logits"], y_genus, m["genus_acc"])

        total = loss_order + loss_family + loss_genus #+ mask_loss

        logs_losses = {
            f"{stage}/loss_total": total,
            # f"{stage}/loss_mask": mask_loss,
            f"{stage}/loss_order": loss_order,
            f"{stage}/loss_family": loss_family,
            f"{stage}/loss_genus": loss_genus,
        }

        logs_metrics = {
            # f"{stage}/mask_mse": m["mask_mse"],
            f"{stage}/acc_order": m["order_acc"],
            f"{stage}/acc_family": m["family_acc"],
            f"{stage}/acc_genus": m["genus_acc"],
        }

        return total, logs_losses, logs_metrics, tabular.size(0)
    

    # ---------- Lightning hooks ----------
    def training_step(self, batch, batch_idx):
        loss, logs_losses, logs_metrics, bs = self.step(batch, "train")
        self.log_dict(logs_losses, on_step=False, on_epoch=True, logger=True, batch_size=bs)
        self.log_dict(logs_metrics, on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, logs_losses, logs_metrics, bs = self.step(batch, "val")
        self.log_dict(logs_losses, on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=bs)
        self.log_dict(logs_metrics, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=bs)
        return loss

    def _log_r2_and_clear(self, stage: str):
        buf = self._reg_buf[stage[0:2]]
        if len(buf["targs"]) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(buf["preds"]).flatten()
            targs = torch.cat(buf["targs"]).flatten()
            r2 = self._safe_r2(preds, targs)

        # self.log(f"{stage}/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True, sync_dist=(stage=="val"))
        buf["preds"].clear()
        buf["targs"].clear()

    def on_train_epoch_end(self):
        self._log_r2_and_clear("train")

    def on_validation_epoch_end(self):
        self._log_r2_and_clear("val")



    def configure_optimizers(self): # type: ignore

        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=10,   # nombre d'epochs pour un cycle complet
            eta_min=1e-6 )
        return { "optimizer": optimizer, "lr_scheduler": scheduler}


class ImageMaskPredictorHead(nn.Module):
    '''Masked Tabular Reconstruction from image embeddings CLS'''
    def __init__(self, field_lengths_tabular: List[int],input_embedding_dim: int = 384) -> None:
        super(ImageMaskPredictorHead, self).__init__()

        self.input_embedding_dim = input_embedding_dim  #args.tabular_embedding_dim
       
        self.field_lengths_tabular = field_lengths_tabular
        self.cat_lengths_tabular = []
        self.con_lengths_tabular = []
        self.cat_classifiers_head = nn.ModuleList()

        for x in self.field_lengths_tabular:
            if x == 1:
                self.con_lengths_tabular.append(x) 
            else:
                self.cat_lengths_tabular.append(x)
                #categorical classifier head
                self.cat_classifiers_head.append(nn.Linear(self.input_embedding_dim, x, bias=True))

        self.num_con = len(self.con_lengths_tabular)
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)
                
        # continuous regessor
        self.con_regressor = nn.Linear(self.input_embedding_dim, self.num_con, bias=True)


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
        # remove clstoken

        # x_cls = x[:,0,:]
        # x_mean_pool = x[:,1:,:].mean(dim=1)
        # x = torch.cat([x_cls, x_mean_pool], dim=1).unsqueeze(1)


        # continuous regessor
        con_x = self.con_regressor(x)

        # categorical classifier
        cat_x = [head(x) for i, head in enumerate(self.cat_classifiers_head)]
        return con_x, cat_x
   

def build_model_backbone(backbone_name: str = "vit_small_patch16_224") -> torch.nn.Module:

    # if backbone_name == "bioclip":
    #     import open_clip
    #     model, _, _ = open_clip.create_model_and_transforms(
    #         'hf-hub:imageomics/bioclip'
    #     )
    #     backbone = model.visual
    #     backbone_output_dim = model.visual.output_dim  # type: ignore

    # elif backbone_name.startswith("resnet"):
    #     from torchvision import models
    #     import torch.nn as nn

    #     resnet_map = {
    #         "resnet18":  (models.resnet18, 512),
    #         "resnet34":  (models.resnet34, 512),
    #         # "resnet50":  (models.resnet50, 2048),
    #         # "resnet101": (models.resnet101, 2048),
    #         # "resnet152": (models.resnet152, 2048),
    #     }

    #     if backbone_name not in resnet_map:
    #         raise ValueError(
    #             f"Backbone {backbone_name} not supported. "
    #             "Choose 'bioclip' or one of "
    #             f"{list(resnet_map.keys())}")

    #     print(f"Building {backbone_name} backbone...")

    #     resnet_fn, backbone_output_dim = resnet_map[backbone_name]
    #     backbone_full = resnet_fn(weights="IMAGENET1K_V1")
    #     backbone = nn.Sequential(
    #         *list(backbone_full.children())[:-1],  # remove fc
    #         nn.Flatten(1),                         # [B,C,1,1] -> [B,C]
    #     )

    if backbone_name.startswith("vit"):
        import timm
        backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="")
    else:
        raise ValueError( f"Backbone {backbone_name} not supported. " "Choose 'bioclip' or 'resnetXX'  or 'vitXX'." )
    
    return backbone


def load_backbone_from_ckpt(
    ckpt_path: str,
    backbone: nn.Module ,
    prefix: str = "model.backbone.",
    strict: bool = True,
) -> None:

    ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["state_dict"]

    # keep only backbone weights
    backbone_state = {
        k.replace(prefix, ""): v
        for k, v in state_dict.items()
        if k.startswith(prefix)
    }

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


if __name__ == "__main__":
    # Example usage
    
    backbone = build_model_backbone("vit_small_patch16_224")

    x = torch.randn(4, 3, 224, 224)
    features = backbone.forward_features(x)
    print("Backbone output shape:", features.shape)
