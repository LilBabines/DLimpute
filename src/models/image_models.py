import lightning as L
import torch
import torch.nn as nn
import torchmetrics
from torch.optim.lr_scheduler import CosineAnnealingLR


class ImageRegClassifModule(L.LightningModule):
    def __init__(self, lr: float = 1e-5, **model_kwargs):
        super().__init__()
        
        self.model = model_builder(**model_kwargs)
        self.lr = lr
        # self.criterion_reg = torch.nn.MSELoss()
        self.criterion_reg = torch.nn.L1Loss()
        self.criterion_clf = torch.nn.CrossEntropyLoss()

        self.metric_clf_genus = torchmetrics.Accuracy(task="multiclass", num_classes=1899)
        self.metric_clf_family = torchmetrics.Accuracy(task="multiclass", num_classes=213)
        self.metric_clf_order = torchmetrics.Accuracy(task="multiclass", num_classes=37)

        self.metric_reg_mae = torchmetrics.MeanAbsoluteError()
        self.metric_reg_r2 = torchmetrics.R2Score()



    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y_clf, y_reg = batch

        y_cls_order  = y_clf["order"]
        y_cls_family = y_clf["family"]
        y_cls_genus  = y_clf["genus"]

        y_clf_hat, y_reg_hat = self(x)

        y_reg_hat = y_reg_hat.squeeze(-1)
        y_reg     = y_reg.squeeze(-1)

        # --- mask: samples with a valid bodylength
        mask = torch.isfinite(y_reg)  # True where label exists

        # regression loss only on valid items
        if mask.any():
            loss_reg = self.criterion_reg(y_reg_hat[mask], y_reg[mask])
        else:
            # no regression labels in this batch -> no reg gradient
            loss_reg = torch.zeros((), device=self.device)

        self.log("train/loss_reg", loss_reg, prog_bar=True)

        # classification losses on full batch
        loss_clf_order  = self.criterion_clf(y_clf_hat["order"],  y_cls_order)
        loss_clf_family = self.criterion_clf(y_clf_hat["family"], y_cls_family)
        loss_clf_genus  = self.criterion_clf(y_clf_hat["genus"],  y_cls_genus)
        # loss_clf = (loss_clf_order + loss_clf_family) / 2
        loss_clf = (loss_clf_order + loss_clf_family + loss_clf_genus) / 3

        self.log("train/loss_clf", loss_clf, prog_bar=True)
        self.log("train/loss_clf_order",  loss_clf_order)
        self.log("train/loss_clf_family", loss_clf_family)
        self.log("train/loss_clf_genus",  loss_clf_genus)

        
        loss = loss_clf + loss_reg 

        # utile pour monitorer

        self.log("train/loss", loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y_clf, y_reg = batch
        y_clf_hat, y_reg_hat = self(x)

        y_reg_hat = y_reg_hat.squeeze(-1)
        y_reg     = y_reg.squeeze(-1)

        mask = torch.isfinite(y_reg)




        # regression loss / metrics only on labeled
        if mask.any():
            loss_reg = self.criterion_reg(y_reg_hat[mask], y_reg[mask])
            self.metric_reg_mae.update(y_reg_hat[mask], y_reg[mask])
            self.metric_reg_r2.update(y_reg_hat[mask], y_reg[mask])
        else:
            loss_reg = torch.zeros((), device=self.device)

        self.log("val/loss_reg", loss_reg, prog_bar=True)

        y_cls_order  = y_clf["order"]
        y_cls_family = y_clf["family"]
        y_cls_genus  = y_clf["genus"]

        loss_clf_order  = self.criterion_clf(y_clf_hat["order"],  y_cls_order)
        loss_clf_family = self.criterion_clf(y_clf_hat["family"], y_cls_family)
        loss_clf_genus  = self.criterion_clf(y_clf_hat["genus"],  y_cls_genus)
        # loss_clf = (loss_clf_order + loss_clf_family) / 2
        loss_clf = (loss_clf_order + loss_clf_family + loss_clf_genus) / 3

        self.log("val/loss_clf", loss_clf, prog_bar=True)
        self.log("val/loss_clf_order",  loss_clf_order)
        self.log("val/loss_clf_family", loss_clf_family)
        # self.log("val/loss_clf_genus",  loss_clf_genus)

        loss = loss_clf + loss_reg
        self.log("val/loss", loss, prog_bar=True)

        # classification metrics (full batch)
        self.metric_clf_order.update(y_clf_hat["order"], y_cls_order)
        self.metric_clf_family.update(y_clf_hat["family"], y_cls_family)
        self.metric_clf_genus.update(y_clf_hat["genus"], y_cls_genus)

        self.log("val/mae_reg", self.metric_reg_mae, on_step=False, on_epoch=True)
        self.log("val/r2_reg", self.metric_reg_r2, on_step=False, on_epoch=True)
        self.log("val/accuracy_order",  self.metric_clf_order,  on_step=False, on_epoch=True)
        self.log("val/accuracy_family", self.metric_clf_family, on_step=False, on_epoch=True)
        self.log("val/accuracy_genus",  self.metric_clf_genus,  on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self): # type: ignore

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=10,   # nombre d'epochs pour un cycle complet
            eta_min=1e-6 )
        return { "optimizer": optimizer, "lr_scheduler": scheduler}

class MLP(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = [512, 256]):
        super().__init__()
        layers = []
        layers.append(torch.nn.BatchNorm1d(input_dim))
        layers.append(torch.nn.ReLU())
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(torch.nn.Linear(prev_dim, h_dim))
            layers.append(torch.nn.ReLU())
            prev_dim = h_dim
        layers.append(torch.nn.Linear(prev_dim, output_dim))
        self.network = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    

class ModelHeads_cls_reg(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module, num_classes: tuple = (37,213,1899), mlp_hidden_dims: list = [], num_regression_outputs: int = 1): # , backbone_output_dim: int = 512
        super().__init__()
        self.backbone = backbone
        self.classifier_order = MLP(input_dim=512, output_dim=num_classes[0], hidden_dims=mlp_hidden_dims)
        self.classifier_family = MLP(input_dim=512+num_classes[0], output_dim=num_classes[1], hidden_dims=mlp_hidden_dims)
        self.classifier_genus = MLP(input_dim=512+num_classes[0]+num_classes[1], output_dim=num_classes[2], hidden_dims=mlp_hidden_dims)
        self.regressor = MLP(input_dim=512, output_dim=num_regression_outputs, hidden_dims=mlp_hidden_dims)
        
    def forward(self, x):
        features = self.backbone(x)
        
        y_reg = self.regressor(features)
        y_clf_order = self.classifier_order(features)
        y_clf_family = self.classifier_family(torch.cat([features, y_clf_order], dim=1))
        y_clf_genus = self.classifier_genus(torch.cat([features, y_clf_order, y_clf_family], dim=1))

        y_clf = {
            "order": y_clf_order,
            "family": y_clf_family,
            "genus": y_clf_genus
        }

        return y_clf, y_reg

def build_model_backbone(backbone_name: str = "bioclip") -> torch.nn.Module:
    if backbone_name == "bioclip":
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(
            'hf-hub:imageomics/bioclip'
        )
        backbone = model.visual
        backbone_output_dim = model.visual.output_dim  # type: ignore

    elif backbone_name.startswith("resnet"):
        from torchvision import models
        import torch.nn as nn

        resnet_map = {
            "resnet18":  (models.resnet18, 512),
            "resnet34":  (models.resnet34, 512),
            # "resnet50":  (models.resnet50, 2048),
            # "resnet101": (models.resnet101, 2048),
            # "resnet152": (models.resnet152, 2048),
        }

        if backbone_name not in resnet_map:
            raise ValueError(
                f"Backbone {backbone_name} not supported. "
                "Choose 'bioclip' or one of "
                f"{list(resnet_map.keys())}")

        print(f"Building {backbone_name} backbone...")

        resnet_fn, backbone_output_dim = resnet_map[backbone_name]
        backbone_full = resnet_fn(weights="IMAGENET1K_V1")
        backbone = nn.Sequential(
            *list(backbone_full.children())[:-1],  # remove fc
            nn.Flatten(1),                         # [B,C,1,1] -> [B,C]
        )

    else:
        raise ValueError( f"Backbone {backbone_name} not supported. " "Choose 'bioclip' or 'resnetXX'." )
    

    return backbone


def load_backbone_from_ckpt(
    ckpt_path: str,
    backbone: nn.Module ,
    prefix: str = "model.backbone."
) -> None:

    ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["state_dict"]

    # keep only backbone weights
    backbone_state = {
        k.replace(prefix, ""): v
        for k, v in state_dict.items()
        if k.startswith(prefix)
    }

    missing_keys, unexpected_keys = backbone.load_state_dict(backbone_state, strict=True)

    if missing_keys:
        print("=== Missing keys ===")
        for k in missing_keys:
            print(k)
    if unexpected_keys:
        print("\n=== Unexpected keys ===")
        for k in unexpected_keys:
            print(k)


    print(f"Loaded backbone weights from {ckpt_path}.")



def model_builder(backbone_name="bioclip", mlp_hidden_dims: list = [],num_classes: tuple = (37,213,1899), num_regression_outputs: int = 1) -> ModelHeads_cls_reg:

    backbone = build_model_backbone(backbone_name=backbone_name)

    return ModelHeads_cls_reg( backbone=backbone, #type: ignore
        num_classes=num_classes,
        num_regression_outputs=num_regression_outputs,
        mlp_hidden_dims=mlp_hidden_dims )

if __name__ == "__main__":
    # Example usage
    
    pass
    # lightning_model = ImageRegClassifModule(modelWrapper(model.visual), lr=1e-4 )

    # print(lightning_model)

    # x = torch.randn(2, 3, 224, 224)
    # y_reg, y_clf = lightning_model(x)

    # print("Regression output shape:", y_reg.shape)
    # print("Min Max Regression output:", y_reg.min().item(), y_reg.max().item())
    # print("Classification output shape:", y_clf.shape)
    # print("Min Max Classification output:", y_clf.min().item(), y_clf.max().item())