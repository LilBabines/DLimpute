import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torch.optim.lr_scheduler import CosineAnnealingLR



class ImageRegClassifModule(L.LightningModule):

    def __init__(self, lr: float = 1e-5, lambda_reg: float = 1.0, lambda_classif: float = 1.0, **model_kwargs):
        super().__init__()
        self.save_hyperparameters()
        
        self.model = model_builder(**model_kwargs)
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.lambda_classif = lambda_classif
        # self.criterion_reg = torch.nn.MSELoss()
        self.criterion_reg = torch.nn.SmoothL1Loss()
        self.criterion_clf = torch.nn.CrossEntropyLoss()

        self.metric_clf_genus = torchmetrics.Accuracy(task="multiclass", num_classes=1899)
        self.metric_clf_family = torchmetrics.Accuracy(task="multiclass", num_classes=213)
        self.metric_clf_order = torchmetrics.Accuracy(task="multiclass", num_classes=37)

        self.metric_reg_r2 = torchmetrics.R2Score()

        self._val_reg_preds = []
        self._val_reg_targets = []

        self._train_reg_preds = []
        self._train_reg_targets = []



    def _compute_reg_loss(self, y_true: torch.Tensor,
                          y_pred: torch.Tensor,
                          mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Calcule une SmoothL1 (Huber) uniquement sur les targets valides (non-NaN).
        
        Args:
            y_true: (B, 30) ou (..., 30) - peut contenir des NaN
            y_pred: même shape que y_true
            mask: bool ou 0/1 même shape que y_true (True = on garde). Si None, on construit mask = ~isnan(y_true).
        
        Returns:
            loss scalaire (tensor)
        """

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
        per_elem = F.smooth_l1_loss( y_pred, y_true_safe,reduction="none", beta=1.0 )

        # 4) Appliquer le mask
        per_elem = per_elem * mask

        # 5) Réduction (mean = moyenne sur le nb d'éléments valides)
        denom = mask.sum().clamp_min(1)  # évite division par 0
        per_elem = per_elem.sum() / denom
        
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
    
        

    def forward(self, x):
        return self.model(x)

    # ---------- steps ----------
    def training_step(self, batch, batch_idx):
        image, features, order, family, genus = batch
        y_clf_hat, y_reg_hat = self(image)

        mask = torch.isfinite(features)

        loss_reg = self._compute_reg_loss(features, y_reg_hat, mask)
        loss_clf_order  = self.criterion_clf(y_clf_hat["order"],  order)
        loss_clf_family = self.criterion_clf(y_clf_hat["family"], family)
        loss_clf_genus  = self.criterion_clf(y_clf_hat["genus"],  genus)
        loss_clf = ((loss_clf_order + loss_clf_family + loss_clf_genus) / 3.0) * self.lambda_classif

        loss = loss_clf + loss_reg * self.lambda_reg

        # ---- logs train : sur step + epoch (utile)
        self.log("train/loss_reg", loss_reg, on_step=True, on_epoch=True, prog_bar=True, batch_size=image.size(0))
        self.log("train/loss_clf", loss_clf, on_step=True, on_epoch=True, prog_bar=True, batch_size=image.size(0))
        self.log("train/loss",     loss,     on_step=True, on_epoch=True, prog_bar=True, batch_size=image.size(0))

        self.log("train/loss_clf_order",  loss_clf_order,  on_step=True, on_epoch=True, batch_size=image.size(0))
        self.log("train/loss_clf_family", loss_clf_family, on_step=True, on_epoch=True, batch_size=image.size(0))
        self.log("train/loss_clf_genus",  loss_clf_genus,  on_step=True, on_epoch=True, batch_size=image.size(0))

        # ---- (optionnel) R2 train sur epoch uniquement (accumuler)
        if mask.any():
            self._train_reg_preds.append(y_reg_hat[mask].detach())
            self._train_reg_targets.append(features[mask].detach())

        return loss

    def on_train_epoch_end(self):
        if len(self._train_reg_targets) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._train_reg_preds).flatten()
            targs = torch.cat(self._train_reg_targets).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log("train/r2_reg", r2, on_step=False, on_epoch=True, prog_bar=True)

        self._train_reg_preds.clear()
        self._train_reg_targets.clear()

    def validation_step(self, batch, batch_idx):
        image, features, order, family, genus = batch
        y_clf_hat, y_reg_hat = self(image)

        mask = torch.isfinite(features)

        loss_reg = self._compute_reg_loss(features, y_reg_hat, mask)
        loss_clf_order  = self.criterion_clf(y_clf_hat["order"],  order)
        loss_clf_family = self.criterion_clf(y_clf_hat["family"], family)
        loss_clf_genus  = self.criterion_clf(y_clf_hat["genus"],  genus)
        loss_clf = (loss_clf_order + loss_clf_family + loss_clf_genus) / 3.0

        loss = loss_clf + loss_reg

        # ---- logs val : plutôt on_epoch
        self.log("val/loss_reg", loss_reg, on_step=False, on_epoch=True, prog_bar=True, batch_size=image.size(0))
        self.log("val/loss_clf", loss_clf, on_step=False, on_epoch=True, prog_bar=True, batch_size=image.size(0))
        self.log("val/loss",     loss,     on_step=False, on_epoch=True, prog_bar=True, batch_size=image.size(0))

        self.log("val/loss_clf_order",  loss_clf_order,  on_step=False, on_epoch=True, batch_size=image.size(0))
        self.log("val/loss_clf_family", loss_clf_family, on_step=False, on_epoch=True, batch_size=image.size(0))
        self.log("val/loss_clf_genus",  loss_clf_genus,  on_step=False, on_epoch=True, batch_size=image.size(0))

        # ---- accumuler pour R2 epoch
        if mask.any():
            self._val_reg_preds.append(y_reg_hat[mask].detach())
            self._val_reg_targets.append(features[mask].detach())

        # classification metrics (si tu utilises torchmetrics pour accuracy, garde ça ici)
        self.metric_clf_order.update(y_clf_hat["order"], order)
        self.metric_clf_family.update(y_clf_hat["family"], family)
        self.metric_clf_genus.update(y_clf_hat["genus"], genus)

        return loss

    def on_validation_epoch_end(self):
        # R2 safe
        if len(self._val_reg_targets) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._val_reg_preds).flatten()
            targs = torch.cat(self._val_reg_targets).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log("val/r2_reg", r2, on_step=False, on_epoch=True, prog_bar=True)

        self._val_reg_preds.clear()
        self._val_reg_targets.clear()

        # log accuracies (torchmetrics gère compute/reset via Lightning)
        self.log("val/accuracy_order",  self.metric_clf_order,  on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/accuracy_family", self.metric_clf_family, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/accuracy_genus",  self.metric_clf_genus,  on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self): # type: ignore

        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=10,   # nombre d'epochs pour un cycle complet
            eta_min=1e-6 )
        return { "optimizer": optimizer, "lr_scheduler": scheduler}

class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims=(256,), dropout=0.1, act="gelu"):
        super().__init__()
        act_layer = nn.GELU if act == "gelu" else nn.ReLU

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                act_layer(),
                nn.Dropout(dropout),
            ]
            prev = h

        layers.append(nn.Linear(prev, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    

class ModelHeads_cls_reg(torch.nn.Module):
    def __init__(self, backbone, num_classes=(37,213,1899), num_regression_outputs=30):
        super().__init__()
        self.backbone = backbone

        D = backbone.num_features  # timm: dimension embedding

        # classif sur CLS
        self.classifier_order  = MLP(input_dim=D, output_dim=num_classes[0], hidden_dims=[])
        self.classifier_family = MLP(input_dim=D + num_classes[0], output_dim=num_classes[1], hidden_dims=[])
        self.classifier_genus  = MLP(input_dim=D + num_classes[0] + num_classes[1], output_dim=num_classes[2], hidden_dims=[])

        # régression sur mean-pool patchs (ou concat CLS+mean pour booster)
        self.regressor = MLP(input_dim=2*D, output_dim=num_regression_outputs, hidden_dims=[D])

    def forward(self, x):

        tokens = self.backbone.forward_features(x)      # B, N+1, D (cas ViT timm)

        z_cls = tokens[:, 0, :]                         # B, D
        z_reg = tokens[:, 1:, :].mean(dim=1)            # B, D  (mean patch tokens)

        # heads
        y_reg = self.regressor(torch.cat([z_cls, z_reg], dim=1))

        y_order  = self.classifier_order(z_cls)
        y_family = self.classifier_family(torch.cat([z_cls, y_order.detach()], dim=1))
        y_genus  = self.classifier_genus(torch.cat([z_cls, y_order.detach(), y_family.detach()], dim=1))


        return {"order": y_order, "family": y_family, "genus": y_genus}, y_reg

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



def model_builder(backbone_name="vit_small_patch16_224",num_classes: tuple = (37,213,1899), num_regression_outputs: int = 30) -> ModelHeads_cls_reg:

    backbone = build_model_backbone(backbone_name=backbone_name)

    return ModelHeads_cls_reg( backbone=backbone, #type: ignore
        num_classes=num_classes,
        num_regression_outputs=num_regression_outputs, )

if __name__ == "__main__":
    # Example usage
    
    backbone = build_model_backbone("vit_small_patch16_224")

    x = torch.randn(4, 3, 224, 224)
    features = backbone.forward_features(x)
    print("Backbone output shape:", features.shape)
