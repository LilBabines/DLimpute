'''
* Licensed under the Apache License, Version 2.
* By Auguste, 2026
* Based on TIP by Siyi Du, 2024, https://github.com/siyi-wind/TIP
'''
from typing import Dict, Optional, Tuple, List
from timm.layers.drop import DropPath 
from timm.layers.weight_init import trunc_normal_

from torch.optim.lr_scheduler import CosineAnnealingLR

import torch
import torch.nn as nn
import lightning as L
import torchmetrics



class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., with_qkv=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.with_qkv = with_qkv
        if self.with_qkv:
           self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
           self.proj = nn.Linear(dim, dim)
           self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.save_attention = False
        self.save_gradients = False

    def save_attn_gradients(self, attn_gradients):
        self.attn_gradients = attn_gradients
        
    def get_attn_gradients(self):
        return self.attn_gradients
    
    def save_attention_map(self, attention_map):
        self.attention_map = attention_map
        
    def get_attention_map(self):
        return self.attention_map

    def forward(self, x, mask=None, visualize=False):
        B, N, C = x.shape
        if self.with_qkv:
           qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
           q, k, v = qkv[0], qkv[1], qkv[2]
        else:
           qkv = x.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
           q, k, v  = qkv, qkv, qkv

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn + mask

        attn = attn.softmax(dim=-1)
        if self.save_attention:
            self.save_attention_map(attn)
        if self.save_gradients:
            attn.register_hook(self.save_attn_gradients)
        attn = self.attn_drop(attn)
        # print(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        if self.with_qkv:
           x = self.proj(x)
           x = self.proj_drop(x)
        if visualize == False:
            return x
        else:
            return x, attn


class CrossAttention(nn.Module):
    def __init__(self, q_dim, k_dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., with_qkv=True):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        head_dim = k_dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.with_qkv = with_qkv
        self.kv_proj = nn.Linear(k_dim,k_dim*2,bias=qkv_bias)
        self.q_proj = nn.Linear(q_dim,k_dim)
        self.proj = nn.Linear(k_dim, k_dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.save_attention = False
        self.save_gradients = False

    def save_attn_gradients(self, attn_gradients):
        self.attn_gradients = attn_gradients
        
    def get_attn_gradients(self):
        return self.attn_gradients
    
    def save_attention_map(self, attention_map):
        self.attention_map = attention_map
        
    def get_attention_map(self):
        return self.attention_map

    def forward(self, q, k, visualize=False):
        B,N_k,K = k.shape
        _,N_q,_ = q.shape
        kv = self.kv_proj(k).reshape(B,N_k,2,self.num_heads,K//self.num_heads).permute(2, 0, 3, 1, 4)  # 
        k,v = kv[0], kv[1]  # (B,H,N,C)
        q = self.q_proj(q).reshape(B,N_q,self.num_heads,K//self.num_heads).permute(0,2,1,3)  # (B,H,N,C)
        attn = (q @ k.transpose(-2,-1))*self.scale
        attn = attn.softmax(dim=-1)
        if self.save_attention:
            self.save_attention_map(attn)
        if self.save_gradients:
            attn.register_hook(self.save_attn_gradients)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N_q, K)
        out = self.proj(out)
        out = self.proj_drop(out)
        if visualize == False:
            return out
        else:
            return out, attn


class Block(nn.Module):
    def __init__(self, dim, num_heads=8, is_cross_attention=False, encoder_dim=None, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.scale = 0.5
        self.norm1 = norm_layer(dim)
        self.is_cross_attention = is_cross_attention
        self.attn = Attention(
        dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        if self.is_cross_attention:
           self.cross_attn = CrossAttention(
               q_dim=dim, k_dim=encoder_dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
           self.cross_norm = norm_layer(dim)

        ## drop path
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, encoder_hidden_states=None, mask=None, visualize=False):
        if visualize==False:
            # self attention
            x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
            # cross attention
            if self.is_cross_attention:
                assert encoder_hidden_states is not None
                x = x + self.drop_path(self.cross_attn(self.cross_norm(x), encoder_hidden_states))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x
        else:
            tmp, self_attn = self.attn(self.norm1(x), mask=mask, visualize=visualize)
            x = x+self.drop_path(tmp)
            if self.is_cross_attention:
                assert encoder_hidden_states is not None      
                tmp, cross_attn = self.cross_attn(self.cross_norm(x), encoder_hidden_states, visualize=visualize)
                x = x+self.drop_path(tmp)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x, {'self_attn':self_attn, 'cross_attn': cross_attn if self.is_cross_attention else None} # pyright: ignore[reportPossiblyUnboundVariable]


class TabularTransformerEncoder(nn.Module):
    '''
    Tabular Transformer Encoder based on BERT
    con_lengths_tabular: continuous feature length list, e.g., [1,1]
    '''

    def __init__(self, num_con: int, tabular_embedding_dim=512, embedding_dropout=0.0, drop_rate=0.0, n_transformer_blocks=4) -> None:
        super(TabularTransformerEncoder, self).__init__()

        

        self.num_con = num_con
        self.tabular_embedding_dim = tabular_embedding_dim
        self.embedding_dropout = embedding_dropout
        self.drop_rate = drop_rate
        self.n_transformer_blocks = n_transformer_blocks
        self.checkpoint = None  #args.checkpoint


        print('TabularTransformerEncoder uses Mask Attention')
        # print('TabularTransformerEncoder No Mask Attention')

        # continuous embedding
        self.con_proj = nn.Linear(1, self.tabular_embedding_dim)
        # class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        self.mask_special_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        pos_ids = torch.arange(self.num_con+1).expand(1, -1)
        self.register_buffer('pos_ids', pos_ids, persistent=False)
        # print('TabularTransformerEncoder No Column Embedding')
        self.column_embedding = nn.Embedding(self.num_con+1, self.tabular_embedding_dim)

        self.norm = nn.LayerNorm(self.tabular_embedding_dim)
        self.dropout = nn.Dropout(self.embedding_dropout) if self.embedding_dropout > 0. else nn.Identity()

        # transformer
        self.transformer_blocks = nn.ModuleList([
                            Block(dim=self.tabular_embedding_dim, drop=self.drop_rate, is_cross_attention=False) 
                            for i in range(self.n_transformer_blocks)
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
        # x: (B,T)
        B, T = x.shape
        D = self.con_proj.out_features

        if mask_special is None:
            mask_special = torch.zeros((B, T), dtype=torch.bool, device=x.device)
        else:
            mask_special = mask_special.to(dtype=torch.bool, device=x.device)

        if valid_mask is None:
            # si tu veux: considérer "valide" tout ce qui est fini
            valid_mask = torch.isfinite(x)
        else:
            valid_mask = valid_mask.to(dtype=torch.bool, device=x.device)

        # on part d'un tenseur rempli de mask token
        con_x = self.mask_special_token.view(1, 1, D).expand(B, T, D).clone()

        assert torch.isnan(con_x).any().sum().item() == 0, "NaN dans mask_special_token"

        # on projette seulement là où c'est valide ET pas special
        idx = valid_mask & (~mask_special)

        assert idx.sum().item() > 0, "Aucun index valide pour la projection dans TabularTransformerEncoder.embedding"
        con_x[idx] = self.con_proj(x[idx].unsqueeze(-1))

        # asserts utiles
        assert torch.isnan(con_x).any().sum().item() == 0, "NaN dans con_x après projection"



        assert torch.isnan(con_x).any(dim=-1).sum().item() == 0, "NaN dans con_x après embedding"

        x = con_x
    
        
        # concat
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        column_embed = self.column_embedding(self.pos_ids)
        
        x = x+column_embed
        x = self.norm(x)
        x = self.dropout(x)

        
        return x
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor=None, mask_special: torch.Tensor=None) -> torch.Tensor: # pyright: ignore[reportArgumentType]
        x = self.embedding(x, mask_special=mask_special)

        
        if mask is not None:
            B, N = mask.shape
            cls_mask = torch.zeros(B, 1).bool().to(mask.device)
            mask = torch.cat([cls_mask, mask], dim=1)
            mask = mask[:,None,:].repeat(1, N+1, 1)
            mask_eye = ~torch.eye(N+1).bool().to(mask.device)
            mask_eye = mask_eye[None,:,:]
            mask = mask * mask_eye
            mask = mask[:,None,:,:]
            mask = mask*(-1e9)

        

        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask=mask)
            # x = transformer_block(x)

        
        return x

class TabularMaskPredictorHead(nn.Module):
    '''Masked Tabular Reconstruction'''
    def __init__(self, num_con: int) -> None:
        super(TabularMaskPredictorHead, self).__init__()

        self.tabular_embedding_dim = 512  #args.tabular_embedding_dim
       
        self.num_con = num_con
        
        # continuous regessor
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
        # remove clstoken
        x = x[:,1:,:]

        # continuous regessor
        con_x = self.con_regressor(x)
        return con_x
    
class TabularCLSPredictorHead(nn.Module):
    '''Tabular Classification using CLS token'''
    def __init__(self, num_classes: int, input_dim : int = 512) -> None:
        super(TabularCLSPredictorHead, self).__init__()

        self.input_dim = input_dim
       
        self.num_classes = num_classes
        
        # classifier or regressor
        self.predictor = nn.Linear(self.input_dim, self.num_classes, bias=True)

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
        # use clstoken
        cls_x = x[:,0,:]

        # classifier
        logits = self.predictor(cls_x)
        return logits
    

class TabularModule(L.LightningModule):
    def __init__(self, num_con: int, lr: float = 1e-5, tabular_embedding_dim: int = 512, embedding_dropout: float = 0.1, drop_rate: float = 0.1, n_transformer_blocks=4) -> None:
        super().__init__()
        self.save_hyperparameters()

        # --- Model ---
        self.encoder = TabularTransformerEncoder(num_con=num_con, tabular_embedding_dim=tabular_embedding_dim, 
                                                 embedding_dropout=embedding_dropout, drop_rate=drop_rate, 
                                                 n_transformer_blocks=n_transformer_blocks)
        self.maskPredictor = TabularMaskPredictorHead(num_con=num_con)

        self.orderPredictor = TabularCLSPredictorHead(num_classes=37, input_dim=tabular_embedding_dim)
        self.familyPredictor = TabularCLSPredictorHead(num_classes=213, input_dim=tabular_embedding_dim)
        self.genusPredictor = TabularCLSPredictorHead(num_classes=1899, input_dim=tabular_embedding_dim)

        # --- Losses ---
        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

        # --- Metrics (IMPORTANT: séparer train/val pour éviter de partager l'état) ---
        # Mask recon
        self.train_mask_mse = torchmetrics.MeanSquaredError()
        self.train_mask_r2 = torchmetrics.R2Score()
        self.val_mask_mse = torchmetrics.MeanSquaredError()
        self.val_mask_r2 = torchmetrics.R2Score()

        # Classification acc
        self.train_order_acc = torchmetrics.Accuracy(task="multiclass", num_classes=37)
        self.train_family_acc = torchmetrics.Accuracy(task="multiclass", num_classes=213)
        self.train_genus_acc = torchmetrics.Accuracy(task="multiclass", num_classes=1899)

        self.val_order_acc = torchmetrics.Accuracy(task="multiclass", num_classes=37)
        self.val_family_acc = torchmetrics.Accuracy(task="multiclass", num_classes=213)
        self.val_genus_acc = torchmetrics.Accuracy(task="multiclass", num_classes=1899)

        self.top1_acc_order_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=37)
        self.top1_acc_family_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=213)
        self.top1_acc_genus_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=1899)

        self.top3_acc_order_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=37)
        self.top3_acc_family_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=213)
        self.top3_acc_genus_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=1899)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_special: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(x, mask=mask, mask_special=mask_special)

        mask_pred = self.maskPredictor(enc_out)
        order_logits = self.orderPredictor(enc_out)
        family_logits = self.familyPredictor(enc_out)
        genus_logits = self.genusPredictor(enc_out)

        return {
            "mask_pred": mask_pred,
            "order_logits": order_logits,
            "family_logits": family_logits,
            "genus_logits": genus_logits, }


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
    
    def _compute_mask_loss_and_update_metric(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mask_special: torch.Tensor,
        mask_pred: torch.Tensor,
        metrics: List[torchmetrics.Metric],
    ) -> torch.Tensor:

        mask_reconstruction = mask_special & ~mask  # (B, F)

        if mask_reconstruction.any():
            
            # x: (B, F) -> (B, F, 1) pour matcher mask_pred
            x_target = x.unsqueeze(-1)[mask_reconstruction]          # (N, 1)
            x_hat = mask_pred[mask_reconstruction]                   # (N, 1)

            mask_loss = self.reg_loss_fn(x_hat, x_target)
            
            for metric in metrics:
                metric.update(x_hat, x_target)
                
            return mask_loss

        # Pas de reconstruction dans ce batch
        return x.new_zeros(())
    
    def _compute_classification_loss_and_update_metric(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        metric: torchmetrics.Metric,
    ) -> torch.Tensor:
        """
        Compute classification loss and update metric.
        """
        loss = self.cls_loss_fn(logits, targets)
        metric.update(logits, targets)
        return loss

    def training_step(self, batch: Tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
        x, mask_special, mask, y_order, y_family, y_genus = batch
        outputs = self(x, mask=mask, mask_special=mask_special)

        # --- Mask loss + metric ---
        mask_loss = self._compute_mask_loss_and_update_metric(
            x=x, mask=mask, mask_special=mask_special,mask_pred=outputs["mask_pred"],
            metrics=[self.train_mask_mse, self.train_mask_r2],
        )

        # --- Classification losses ---
        loss_order = self._compute_classification_loss_and_update_metric(
            logits=outputs["order_logits"], targets=y_order,metric=self.train_order_acc, )
        
        loss_family = self._compute_classification_loss_and_update_metric(
            logits=outputs["family_logits"], targets=y_family, metric=self.train_family_acc,)
        
        loss_genus = self._compute_classification_loss_and_update_metric(
            logits=outputs["genus_logits"],targets=y_genus, metric=self.train_genus_acc,)

        total_loss = loss_order + loss_family + loss_genus + mask_loss

        # --- Logging ---
        # Losses: log step + epoch (Lightning fera la moyenne sur l'epoch)
        self.log_dict({
                "train/loss_total": total_loss,
                "train/loss_mask": mask_loss,
                "train/loss_order": loss_order,
                "train/loss_family": loss_family,
                "train/loss_genus": loss_genus, },
            on_step=True, on_epoch=True, prog_bar=False,logger=True,batch_size=x.size(0),)

        # Metrics: seulement epoch (plus propre, moins bruité)
        self.log_dict({
                "train/mask_mse": self.train_mask_mse,
                "train/mask_r2": self.train_mask_r2,
                "train/acc_order": self.train_order_acc,
                "train/acc_family": self.train_family_acc,
                "train/acc_genus": self.train_genus_acc, },
            on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=x.size(0),)

        return total_loss

    def validation_step(self, batch: Tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
        x, mask_special, mask, y_order, y_family, y_genus = batch
        outputs = self(x, mask=mask, mask_special=mask_special)

        # --- Mask loss + metric ---
        mask_loss = self._compute_mask_loss_and_update_metric(
            x=x,
            mask=mask,
            mask_special=mask_special,
            mask_pred=outputs["mask_pred"],
            metrics=[self.val_mask_mse,self.val_mask_r2],
        )

        # --- Classification losses ---
        loss_order = self._compute_classification_loss_and_update_metric(
            logits=outputs["order_logits"], targets=y_order, metric=self.val_order_acc, )
        loss_family = self._compute_classification_loss_and_update_metric(
            logits=outputs["family_logits"], targets=y_family, metric=self.val_family_acc, )
        loss_genus = self._compute_classification_loss_and_update_metric(
            logits=outputs["genus_logits"], targets=y_genus, metric=self.val_genus_acc, )
        
        total_loss = loss_order + loss_family + loss_genus + mask_loss


        # --- Logging ---
        # En DDP: sync_dist=True pour agréger correctement entre GPUs
        self.log_dict( {
                "val/loss_total": total_loss,
                "val/loss_mask": mask_loss,
                "val/loss_order": loss_order,
                "val/loss_family": loss_family,
                "val/loss_genus": loss_genus,  },
            on_step=False, on_epoch=True, prog_bar=False, logger=True,  sync_dist=True, batch_size=x.size(0))

        self.log_dict({
                "val/mask_mse": self.val_mask_mse,
                "val/mask_r2": self.val_mask_r2,
                "val/acc_order": self.val_order_acc,
                "val/acc_family": self.val_family_acc,
                "val/acc_genus": self.val_genus_acc, },
            on_step=False,on_epoch=True,prog_bar=True,logger=True, sync_dist=True,batch_size=x.size(0),)

        return total_loss
    

    def on_predict_epoch_start(self):
        self._pred_reg_preds = []
        self._pred_reg_target = []

        self.top1_acc_order_preds.reset()
        self.top1_acc_family_preds.reset()
        self.top1_acc_genus_preds.reset()
        self.top3_acc_order_preds.reset()
        self.top3_acc_family_preds.reset()
        self.top3_acc_genus_preds.reset()


        
    def predict_step(self, batch):

        x, mask_special, mask, y_order, y_family, y_genus = batch
        outputs = self(x, mask=mask, mask_special=mask_special)

        # --- Classification losses ---
        _ = self._compute_classification_loss_and_update_metric(
            logits=outputs["order_logits"], targets=y_order,metric=self.top1_acc_order_preds, )
        
        _ = self._compute_classification_loss_and_update_metric(
            logits=outputs["family_logits"], targets=y_family, metric=self.top1_acc_family_preds,)
        
        _ = self._compute_classification_loss_and_update_metric(
            logits=outputs["genus_logits"],targets=y_genus, metric=self.top1_acc_genus_preds,)
    
        mask_reconstruction = mask_special & ~mask  # (B, F)
            # ---- accumuler pour R2 epoch
        if mask_reconstruction.any():
            self._pred_reg_preds.append(outputs['mask_pred'][mask_reconstruction].detach())
            self._pred_reg_target.append(x[mask_reconstruction].detach())

        return  outputs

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


    def configure_optimizers(self): # type: ignore

        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=10,   # nombre d'epochs pour un cycle complet
            eta_min=1e-6 )
        
        return { "optimizer": optimizer, "lr_scheduler": scheduler}

if __name__ == "__main__":

    trainer = L.Trainer(max_epochs=2, accelerator="gpu", devices=1)
    tabular_module = TabularModule(num_con=20)
    dummy_x = torch.randn(16,20)
    dummy_mask_special = torch.zeros(16,20).bool()
    dummy_mask_special[:,3] = 1
    dummy_mask_special[:,7] = 1
    dummy_mask = dummy_mask_special.clone()
    # dummy_mask = torch.zeros(16,20).bool()

    dummy_x[dummy_mask] = torch.nan
    dummy_y_taxo_order = torch.randint(0,37,(16,))
    dummy_y_taxo_family = torch.randint(0,213,(16,))
    dummy_batch = (dummy_x, dummy_mask_special, dummy_mask, dummy_y_taxo_order, dummy_y_taxo_family)
    dummy_dataset = torch.utils.data.TensorDataset(*dummy_batch)
    dummy_dataloader = torch.utils.data.DataLoader(dummy_dataset, batch_size=4) 
    trainer.fit(tabular_module, dummy_dataloader, dummy_dataloader)
