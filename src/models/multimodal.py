import torch
import torch.nn.functional as F
import torch.nn as nn
import lightning as L
from lightly.models.modules import SimCLRProjectionHead
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm

import torchmetrics
from typing import Any, List, Tuple, Dict

from src.models.tabular_models import Block, TabularTransformerEncoder, TabularMaskPredictorHead, TabularCLSPredictorHead
from src.models.image_models import load_backbone_from_ckpt, build_model_backbone
from src.models.utils import CLIPLoss


class MultimodalTransformerEncoder(nn.Module):
    '''
    Tabular Transformer Encoder based on BERT
    '''
    def __init__(self, args: Dict) -> None:
        super(MultimodalTransformerEncoder, self).__init__()
        self.image_proj = nn.Linear(args.img_embedding_dim, args.multimodal_embedding_dim)
        self.image_norm = nn.LayerNorm(args.multimodal_embedding_dim)
        self.tabular_proj = nn.Linear(args.tabular_embedding_dim, args.multimodal_embedding_dim) if args.tabular_embedding_dim != args.multimodal_embedding_dim else nn.Identity()
        self.transformer_blocks = nn.ModuleList([
                            Block(dim=args.multimodal_embedding_dim, is_cross_attention=True, 
                                  encoder_dim=args.multimodal_embedding_dim) 
                            for i in range(args.multimodal_transformer_num_layers)
                            ])
        self.norm =  nn.LayerNorm(args.multimodal_embedding_dim)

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


class MultimodalBaseModule(L.LightningModule):
    """
    Base Module for Multimodal Models
    """

    def __init__(self, hparams) -> None:
        super().__init__()
        self.save_hyperparameters(hparams)

    def initialize_imaging_encoder_and_projector(self) -> None:


        # self.encoder_imaging = build_model_backbone(self.hparams.model)
        self.encoder_imaging = timm.create_model(
                                    "vit_small_patch32_224",
                                    pretrained=True,
                                    num_classes=0, 
                                    global_pool=""      
                                )
        self.pooled_dim = self.encoder_imaging.embed_dim 

        # self.projector_embedding_imaging = nn.Linear(self.pooled_dim, self.hparams.embedding_dim)

        self.projector_cls_imaging = SimCLRProjectionHead(self.pooled_dim, self.hparams.embedding_dim, self.hparams.projection_dim)

    def initialize_tabular_encoder_and_projector(self) -> None:

        self.encoder_tabular = TabularTransformerEncoder(
                                    num_con=self.hparams.num_con_tabular,
                                    tabular_embedding_dim=self.hparams.tabular_embedding_dim,
                                    embedding_dropout=self.hparams.embedding_dropout,
                                    drop_rate=self.hparams.drop_rate,
                                    n_transformer_blocks=self.hparams.n_transformer_blocks,)

        self.projector_tabular = SimCLRProjectionHead(self.hparams.tabular_embedding_dim, self.hparams.tabular_embedding_dim, self.hparams.projection_dim)

    def initialize_multimodal_encoder_and_predictor(self) -> None:

        self.encoder_multimodal = MultimodalTransformerEncoder(self.hparams)
        self.predictor_tabular = TabularMaskPredictorHead(self.hparams.num_con_tabular)

        self.orderPredictor = TabularCLSPredictorHead(num_classes=37, input_dim=self.hparams.tabular_embedding_dim)
        self.familyPredictor = TabularCLSPredictorHead(num_classes=213, input_dim=self.hparams.tabular_embedding_dim)
        self.genusPredictor = TabularCLSPredictorHead(num_classes=1899, input_dim=self.hparams.tabular_embedding_dim)


    def initialize_metrics(self, n_orders: int, n_families: int, n_genus: int) -> None:
        """
        Initializes classifier and metrics. Takes care to set correct number of classes for embedding similarity metric depending on loss.
        """

        # Accuracy calculated against all others in batch of same view except for self (i.e. -1) and all of the other view
        self.top1_acc_order_train = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_orders)
        self.top1_acc_order_val = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_orders)
        self.top1_acc_family_train = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_families)
        self.top1_acc_family_val = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_families)
        self.top1_acc_genus_train = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_genus)
        self.top1_acc_genus_val = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=n_genus)

        self.top3_acc_order_val = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=n_orders)
        self.top3_acc_family_val = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=n_families)
        self.top3_acc_genus_val = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=n_genus)
        self.m_order_val = [self.top1_acc_order_val, self.top3_acc_order_val]
        self.m_family_val = [self.top1_acc_family_val, self.top3_acc_family_val]
        self.m_genus_val = [self.top1_acc_genus_val, self.top3_acc_genus_val]

        self.r2_reconstruction_train = torchmetrics.R2Score()
        self.r2_reconstruction_val = torchmetrics.R2Score()


    def load_pretrained_imaging_weights(self,imaging_pretrain_checkpoint) -> None:

        load_backbone_from_ckpt(backbone=self.encoder_imaging,ckpt_path=imaging_pretrain_checkpoint)


    def forward(self, x: torch.Tensor, tabular: torch.tensor) -> torch.Tensor:
        """
        Generates encoding of multimodal data. Pick Clstoken
        """
        _, image_features = self.forward_imaging(x)
        _, tabular_features = self.forward_tabular(tabular)

        multimodal_features = self.encoder_multimodal(x=tabular_features, image_features=image_features)
        return multimodal_features[:,0,:]

    def forward_imaging(self, x: torch.Tensor) -> torch.Tensor:

        tokens = self.encoder_imaging.forward_features(x)  # [B, N+1, D]
        z = tokens[:, 0]          # CLS token
        y = tokens[:, 1:]         # patch tokens
        z = self.projector_cls_imaging(z)
        y = self.projector_embedding_imaging(y)
        return z, y


    def forward_tabular(self, x: torch.Tensor, mask: torch.Tensor=None, mask_special: torch.Tensor=None) -> torch.Tensor:
        """
        Generates projection and encoding of tabular data.
        """
        # (B,N,D)
        y = self.encoder_tabular(x, mask=mask, mask_special=mask_special)
        # (B,N1,C) and (B,N2,1)
        z = self.projector_tabular(y[:,0,:])
        # projected feature, original feature
        return z, y

    def forward_multimodal(self, tabular_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Generates prediction of tabular data.
        """
        y = self.encoder_multimodal(x=tabular_features, image_features=image_features)
        z = self.predictor_tabular(y)

        z_order = self.orderPredictor(y)
        z_family = self.familyPredictor(y)
        z_genus = self.genusPredictor(y)

        output = {
            'masked_tabular': z,
            'order': z_order,
            'family': z_family,
            'genus': z_genus
        }
        
        return output, y[:,0,:]

    def forward_multimodal_feature(self, tabular_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Generates feature of tabular data.
        """
        y = self.encoder_multimodal(x=tabular_features, image_features=image_features)
        return y[:,0,:]


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=10,   # nombre d'epochs pour un cycle complet
            eta_min=1e-6 )
        
        return { "optimizer": optimizer, "lr_scheduler": scheduler}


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

        self.criterion_cls = nn.CrossEntropyLoss()
        self.criterion_recon = nn.MSELoss()
        self.criterion_constrastive = CLIPLoss(temperature=self.hparams.temperature, lambda_0=self.hparams.lambda_0)
    
    def _compute_cls_loss_and_update_metric(self, logits: torch.Tensor, targets: torch.Tensor, metrics: List[torchmetrics.Metric]) -> torch.Tensor:
        loss = self.criterion_cls(logits, targets)
        for metric in metrics:
            metric.update(logits, targets)
        return loss
    
    def _compute_recon_loss_and_update_metric(self, x: torch.Tensor, mask: torch.Tensor, mask_special: torch.Tensor, pred: torch.Tensor, metric: torchmetrics.Metric) -> torch.Tensor:
        mask_reconstuction = mask_special & ~mask  # (B, F)
        if mask_reconstuction.any():
            x_target = x.unsqueeze(-1)[mask_reconstuction]
            pred_target = pred[mask_reconstuction]
            loss = self.criterion_recon(pred_target, x_target)
            metric.update(pred_target, x_target)
            return loss
        else:
            return torch.tensor(0.0, device=x.device)
        
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        # forward pass
        z_image, image_features = self.forward_imaging(x_image)
        z_tabular, tabular_features = self.forward_tabular(x_tabular, mask=mask_tabular, mask_special=mask_special_tabular)
        outputs_multimodal, _ = self.forward_multimodal(tabular_features, image_features)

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
        loss_recon = self._compute_recon_loss_and_update_metric(x_tabular, mask_tabular, mask_special_tabular, outputs_multimodal['masked_tabular'], self.r2_reconstruction_train)
        loss_clip, _, _ = self.criterion_constrastive(z_image, z_tabular)

        total_loss = self.hparams.l_taxa_loss * (loss_order + loss_family + loss_genus) + self.hparams.l_recon_loss * loss_recon + self.hparams.l_clip_loss * loss_clip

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
            'train/r2_reconstruction': self.r2_reconstruction_train,
        }, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        return total_loss
    
    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x_image, x_tabular, mask_special_tabular, mask_tabular, y_order, y_family, y_genus = batch

        # forward pass
        z_image, image_features = self.forward_imaging(x_image)
        z_tabular, tabular_features = self.forward_tabular(x_tabular, mask=mask_tabular, mask_special=mask_special_tabular)
        outputs_multimodal, _ = self.forward_multimodal(tabular_features, image_features)

        # compute losses
        loss_order = self._compute_cls_loss_and_update_metric(outputs_multimodal['order'], y_order, self.m_order_val)
        loss_family = self._compute_cls_loss_and_update_metric(outputs_multimodal['family'], y_family, self.m_family_val)
        loss_genus = self._compute_cls_loss_and_update_metric(outputs_multimodal['genus'], y_genus, self.m_genus_val)
        loss_recon = self._compute_recon_loss_and_update_metric(x_tabular, mask_tabular, mask_special_tabular, outputs_multimodal['masked_tabular'], self.r2_reconstruction_val)
        loss_clip, _, _ = self.criterion_constrastive(z_image, z_tabular)

        total_loss = loss_order + loss_family + loss_genus + loss_recon + loss_clip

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
            'val/r2_reconstruction': self.r2_reconstruction_val,
        }, on_step=False, on_epoch=True, prog_bar=True, batch_size=x_image.size(0))

        return total_loss

    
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
        'num_con_tabular': 15,
        'embedding_dropout': 0.1,
        'drop_rate': 0.1,
        'n_transformer_blocks': 4,
        'lr': 1e-3,
        'weight_decay': 1e-5,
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
