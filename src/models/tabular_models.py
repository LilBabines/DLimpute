'''
* Licensed under the Apache License, Version 2.
* By Auguste, 2026
* Based on TIP by Siyi Du, 2024, https://github.com/siyi-wind/TIP
'''
from typing import Dict, Optional, Tuple, List
from timm.layers.drop import DropPath 
from timm.layers.weight_init import trunc_normal_

from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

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
        self.checkpoint = None  #args.checkpoint


        print('TabularTransformerEncoder uses Mask Attention')
        # print('TabularTransformerEncoder No Mask Attention')

        #categorical embedding
        cat_offsets = torch.tensor([0] + self.cat_lengths_tabular[:-1]).cumsum(0)
        self.register_buffer('cat_offsets', cat_offsets, persistent=False)
        self.cat_embedding = nn.Embedding(self.num_unique_cat, self.tabular_embedding_dim)

        # continuous embedding
        self.con_proj = nn.Linear(1, self.tabular_embedding_dim)

        # class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        self.mask_special_token = nn.Parameter(torch.zeros(1, 1, self.tabular_embedding_dim))
        pos_ids = torch.arange(self.num_con+self.num_cat+1).expand(1, -1)
        self.register_buffer('pos_ids', pos_ids, persistent=False)
        # print('TabularTransformerEncoder No Column Embedding')
        self.column_embedding = nn.Embedding(self.num_con+self.num_cat+1, self.tabular_embedding_dim)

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

        assert mask_special is not None
        
        # x: (B,T)
        B, T = x.shape
        D = self.con_proj.out_features

        assert T == self.num_cat + self.num_con, f"T={T} != num_cat+num_con={self.num_cat+self.num_con}"

        if mask_special is None:
            mask_special = torch.zeros((B, T), dtype=torch.bool, device=x.device)
        else:
            mask_special = mask_special.to(dtype=torch.bool, device=x.device)

        if valid_mask is None:
            # si tu veux: considérer "valide" tout ce qui est fini
            x_cat_raw = x[:, :self.num_cat]
            x_con_raw = x[:, self.num_cat:]
            valid_cat = (x_cat_raw >= 0)
            valid_con = torch.isfinite(x_con_raw)

            assert torch.isfinite(x_con_raw).all() == (~torch.isnan(x_con_raw)).all(), "validity mask for continuous features incorrect"
            valid_mask = torch.cat([valid_cat, valid_con], dim=1)
        else:
            valid_mask = valid_mask.to(dtype=torch.bool, device=x.device)

        # Split masques cat / con
        mask_special_cat = mask_special[:, :self.num_cat]
        mask_special_con = mask_special[:, self.num_cat:]
        valid_mask_cat = valid_mask[:, :self.num_cat]
        valid_mask_con = valid_mask[:, self.num_cat:]
        
        cat_x = self.mask_special_token.view(1, 1, D).expand(B, self.num_cat, D).clone()
        # indices globaux (embedding) : x_cat + offsets
        # attention: x_cat peut être float -> cast long
        x_cat = x[:, :self.num_cat].long()
        x_cat_idx = x_cat + self.cat_offsets.view(1, -1)

        idx_cat = valid_mask_cat & (~mask_special_cat)
        if idx_cat.any():
            cat_x[idx_cat] = self.cat_embedding(x_cat_idx[idx_cat])
        
        # sanity checks
        assert not torch.isnan(cat_x).any(), "NaN in cat_x embeddings"

        # ---- 2) Embedding continu ----
        con_x = self.mask_special_token.view(1, 1, D).expand(B, self.num_con, D).clone()

        x_con = x[:, self.num_cat:]
        idx_con = valid_mask_con & (~mask_special_con)
        if idx_con.any():
            con_x[idx_con] = self.con_proj(x_con[idx_con].unsqueeze(-1))
 

        assert not torch.isnan(con_x).any(), "NaN in con_x embeddings"

        # ---- 3) Concat cat + con ----
        x = torch.cat([cat_x, con_x], dim=1)  # (B, T, D)

        assert (x[mask_special]==self.mask_special_token.expand_as(x)[mask_special]).all(), "mask_special positions not correctly assigned"
        assert (x[~valid_mask]==self.mask_special_token.expand_as(x)[~valid_mask]).all(), "invalid positions not correctly assigned"

        # ---- 4) Concat [CLS] + positions ----
        cls_tokens = self.cls_token.expand(B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 1+T, D)

        # ---- 5) Column embedding + norm + dropout ----
        column_embed = self.column_embedding(self.pos_ids)  # (1, 1+T, D)
        x = x + column_embed
        x = self.norm(x)
        x = self.dropout(x)

        return x

    
    def forward(self, x: torch.Tensor, mask: torch.Tensor=None, mask_special: torch.Tensor=None) -> torch.Tensor: # pyright: ignore[reportArgumentType]
        assert torch.isnan(x[mask]).all()  # mask: true for missing positions

        x = self.embedding(x, mask_special=mask_special, valid_mask=~mask)

        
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
    def __init__(self, field_lengths_tabular: List[int]) -> None:
        super(TabularMaskPredictorHead, self).__init__()

        self.tabular_embedding_dim = 512  #args.tabular_embedding_dim
       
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
                self.cat_classifiers_head.append(nn.Linear(self.tabular_embedding_dim, x, bias=True))

        self.num_con = len(self.con_lengths_tabular)
        self.num_cat = len(self.cat_lengths_tabular)
        self.num_unique_cat = sum(self.cat_lengths_tabular)
                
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

        x_cat = x[:, :self.num_cat, :]
        x_con = x[:, self.num_cat:, :]

        # continuous regessor
        con_x = self.con_regressor(x_con)

        # categorical classifier
        cat_x = [head(x_cat[:, i, :]) for i, head in enumerate(self.cat_classifiers_head)]
        return con_x, cat_x
    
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
    def __init__(self, field_lengths_tabular: List[int], lr: float = 1e-5, tabular_embedding_dim: int = 512, 
                 embedding_dropout: float = 0.1, drop_rate: float = 0.1, n_transformer_blocks=4, order_num_classes=37, family_num_classes=213, genus_num_classes=1899) -> None:
        
        super().__init__()
        self.save_hyperparameters()

        # --- Model ---
        self.encoder = TabularTransformerEncoder(field_lengths_tabular=field_lengths_tabular, tabular_embedding_dim=tabular_embedding_dim, 
                                                 embedding_dropout=embedding_dropout, drop_rate=drop_rate, 
                                                 n_transformer_blocks=n_transformer_blocks)
        
        self.num_con = self.encoder.num_con
        self.num_cat = self.encoder.num_cat
        self.num_unique_cat = self.encoder.num_unique_cat

        self.maskPredictor = TabularMaskPredictorHead(field_lengths_tabular=field_lengths_tabular)

        self.orderPredictor = TabularCLSPredictorHead(num_classes=order_num_classes, input_dim=tabular_embedding_dim)
        self.familyPredictor = TabularCLSPredictorHead(num_classes=family_num_classes, input_dim=tabular_embedding_dim)
        self.genusPredictor = TabularCLSPredictorHead(num_classes=genus_num_classes, input_dim=tabular_embedding_dim)

        # --- Losses ---
        self.reg_loss_fn = nn.MSELoss()
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

        # --- Metrics (IMPORTANT: séparer train/val pour éviter de partager l'état) ---
        # Mask recon
        self.train_mask_mse = torchmetrics.MeanSquaredError()
        self.val_mask_mse = torchmetrics.MeanSquaredError()
        self.mask_r2 = torchmetrics.R2Score()

        self._val_reg_preds = []
        self._val_reg_targets = []

        self._train_reg_preds = []
        self._train_reg_targets = []

        self.cat_lenghts_tabular = [field_lengths_tabular[i] for i in range(self.num_cat)]
        # Accuracy par colonne cat (multiclass)
        self.cat_acc = nn.ModuleList([
            torchmetrics.Accuracy(task="multiclass", num_classes=card, average="micro")
            for card in self.cat_lenghts_tabular
        ])
        


        # Classification acc
        self.train_order_acc = torchmetrics.Accuracy(task="multiclass", num_classes=order_num_classes)
        self.train_family_acc = torchmetrics.Accuracy(task="multiclass", num_classes=family_num_classes)
        self.train_genus_acc = torchmetrics.Accuracy(task="multiclass", num_classes=genus_num_classes)

        self.val_order_acc = torchmetrics.Accuracy(task="multiclass", num_classes=order_num_classes)
        self.val_family_acc = torchmetrics.Accuracy(task="multiclass", num_classes=family_num_classes)
        self.val_genus_acc = torchmetrics.Accuracy(task="multiclass", num_classes=genus_num_classes)
        self.top1_acc_order_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=order_num_classes)
        self.top1_acc_family_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=family_num_classes)
        self.top1_acc_genus_preds = torchmetrics.Accuracy(task='multiclass', top_k=1, num_classes=genus_num_classes)

        self.top3_acc_order_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=order_num_classes)
        self.top3_acc_family_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=family_num_classes)
        self.top3_acc_genus_preds = torchmetrics.Accuracy(task='multiclass', top_k=3, num_classes=genus_num_classes)



    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_special: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(x, mask=mask, mask_special=mask_special)

        con_mask_pred, cat_mask_pred = self.maskPredictor(enc_out)
        order_logits = self.orderPredictor(enc_out)
        family_logits = self.familyPredictor(enc_out)
        genus_logits = self.genusPredictor(enc_out)

        return {
            "con_mask_pred": con_mask_pred,
            "cat_mask_pred": cat_mask_pred,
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
    
    def _compute_con_mask_loss_and_metric(
        self,
        x: torch.Tensor,
        mask_pred: torch.Tensor,
        mask_recon : torch.Tensor,
        stage: str = "train",
    ) -> torch.Tensor:

        if mask_recon.any():
            
            # x: (B, F) -> (B, F, 1) pour matcher mask_pred
            x_target = x.unsqueeze(-1)[mask_recon]          # (N, 1)
            x_hat = mask_pred[mask_recon]                   # (N, 1)
            mask_loss = self.reg_loss_fn(x_hat, x_target)

            if stage == "train":
                self._train_reg_preds.append(x_hat.detach())
                self._train_reg_targets.append(x_target.detach())
                self.train_mask_mse.update(x_hat, x_target)
            elif stage == "val":
                self._val_reg_preds.append(x_hat.detach())
                self._val_reg_targets.append(x_target.detach())
                self.val_mask_mse.update(x_hat, x_target)

           

            return mask_loss

        # Pas de reconstruction dans ce batch
        return x.new_zeros(())
    
    def _compute_cat_mask_loss_and_metric(self, x, mask_pred, mask_recon):
        """
        x:         (B, num_cat)  long
        mask_pred: list[num_cat] of (B, card_j)
        """
        total_cat_loss = 0.0
        total_cat_count = 0

        for j in range(self.num_cat):
            idx = mask_recon[:, j]
            if idx.sum() == 0:
                continue

            target = x[idx, j].long()
            pred = mask_pred[j][idx]  # (N, card_j)

            loss_j = self.cls_loss_fn(pred, target)
            total_cat_loss += loss_j
            total_cat_count += idx.sum()

            # ---- update metrics accuracy ----
            self.cat_acc[j].update(pred, target)
            

        if total_cat_loss == 0:
            return torch.tensor(0.0, device=x.device)

        return total_cat_loss / total_cat_count
    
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

        mask_reconstruction = mask_special & ~mask  # (B, F)


        # --- Mask loss and metrics ---
        con_mask_loss = self._compute_con_mask_loss_and_metric(
            x=x[:, self.num_cat:], mask_pred=outputs["con_mask_pred"],
            mask_recon=mask_reconstruction[:, self.num_cat:],
            stage="train",
        )
        cat_mask_loss = self._compute_cat_mask_loss_and_metric(
            x=x[:, :self.num_cat],mask_pred=outputs["cat_mask_pred"],
            mask_recon=mask_reconstruction[:, :self.num_cat],
        )

        mask_loss = con_mask_loss + cat_mask_loss

        # --- Classification losses ---
        loss_order = self._compute_classification_loss_and_update_metric(
            logits=outputs["order_logits"], targets=y_order,metric=self.train_order_acc, )
        
        loss_family = self._compute_classification_loss_and_update_metric(
            logits=outputs["family_logits"], targets=y_family, metric=self.train_family_acc,)
        
        loss_genus = self._compute_classification_loss_and_update_metric(
            logits=outputs["genus_logits"],targets=y_genus, metric=self.train_genus_acc,)

        total_loss = loss_order + loss_family + loss_genus + mask_loss

        # --- Logging ---
        self.log_dict({
                "train/loss_total": total_loss,
                "train/loss_mask": mask_loss,
                "train/loss_order": loss_order,
                "train/loss_family": loss_family,
                "train/loss_genus": loss_genus, },
            on_step=False, on_epoch=True, prog_bar=False,logger=True,batch_size=x.size(0),)

        # Metrics: seulement epoch (plus propre, moins bruité)
        self.log_dict({
                "train/mask_mse": self.train_mask_mse,
                # "train/mask_r2": self.train_mask_r2,
                "train/acc_order": self.train_order_acc,
                "train/acc_family": self.train_family_acc,
                "train/acc_genus": self.train_genus_acc, },
            on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=x.size(0),)

        return total_loss

    def on_train_epoch_end(self):
        # R2 safe
        if len(self._train_reg_targets) == 0:
            r2 = torch.tensor(float("nan"), device=self.device)
        else:
            preds = torch.cat(self._train_reg_preds).flatten()
            targs = torch.cat(self._train_reg_targets).flatten()
            r2 = self._safe_r2(preds, targs)

        self.log("train/r2_reconstruction", r2, on_step=False, on_epoch=True, prog_bar=True)

        self._train_reg_preds.clear()
        self._train_reg_targets.clear()

    def validation_step(self, batch: Tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
        x, mask_special, mask, y_order, y_family, y_genus = batch
        outputs = self(x, mask=mask, mask_special=mask_special)

        mask_reconstruction = mask_special & ~mask  # (B, F)

        con_mask_loss = self._compute_con_mask_loss_and_metric(
            x=x[:, self.num_cat:], mask_pred=outputs["con_mask_pred"],
            mask_recon=mask_reconstruction[:, self.num_cat:],
            stage="val",
        )
        cat_mask_loss = self._compute_cat_mask_loss_and_metric(
            x=x[:, :self.num_cat],mask_pred=outputs["cat_mask_pred"],
            mask_recon=mask_reconstruction[:, :self.num_cat],
        )
        mask_loss = con_mask_loss + cat_mask_loss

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
                "val/acc_order": self.val_order_acc,
                "val/acc_family": self.val_family_acc,
                "val/acc_genus": self.val_genus_acc, },
            on_step=False,on_epoch=True,prog_bar=True,logger=True, sync_dist=True,batch_size=x.size(0),)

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
        # plateau = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7)

        return {
            "optimizer": optimizer,
            # "lr_scheduler": 
            #     {
            #         "scheduler": plateau,
            #         "monitor": "val/loss_total",  # obligatoire
            #         "interval": "epoch",
            #         "frequency": 1,
            #         "name": "plateau",
            #     },
        }

if __name__ == "__main__":

    trainer = L.Trainer(max_epochs=100, accelerator="gpu", devices=1)

    fields_lengths_tabular = [5]*2 + [4]+ [6]*2 + [1]*10
    tabular_module = TabularModule(field_lengths_tabular=fields_lengths_tabular)
    dummy_x = torch.concat([
        torch.randint(0,5,(100,2)),  # cat
        torch.randint(0,4,(100,1)),  # cat
        torch.randint(0,6,(100,2)),  # cat
        torch.randn(100,10)          # con
    ], dim=1).float()

    dummy_mask_special = torch.zeros((100,15)).bool()
    dummy_mask = torch.zeros((100,15)).bool()
    

    dummy_mask_special[0,0] = True
    dummy_mask_special[1,3] = True
    dummy_mask_special[2,12] = True
    dummy_mask_special[3,14] = True

    dummy_mask[0,0] = True
    dummy_mask[1,3] = True

    
 
    dummy_y_taxo_order = torch.randint(0,37,(100,))
    dummy_y_taxo_family = torch.randint(0,213,(100,))
    dummy_y_taxo_genus = torch.randint(0,1899,(100,))
    
    dummy_batch = (dummy_x, dummy_mask_special, dummy_mask, dummy_y_taxo_order, dummy_y_taxo_family, dummy_y_taxo_genus)
    dummy_dataset = torch.utils.data.TensorDataset(*dummy_batch)
    dummy_dataloader = torch.utils.data.DataLoader(dummy_dataset, batch_size=4) 
    trainer.fit(tabular_module, dummy_dataloader, dummy_dataloader)
