from typing import Tuple, List

from timm.layers.drop import DropPath
import torch
from torch import nn
import torchmetrics

from collections import OrderedDict


def build_token_attention_mask(missing_mask: torch.Tensor) -> torch.Tensor:
    """Construit le masque d'attention additif partagé par l'encodeur tabulaire
    ET la fusion multimodale (source unique, pour rester cohérent).

    missing_mask : (B, T) booléen, True = position manquante/invalide qu'on
                   interdit d'attendre en tant que clé.
    Retour       : (B, 1, T+1, T+1) additif (0 autorisé, -1e9 bloqué). Le token
                   CLS (préfixé) est toujours attendable et la diagonale est
                   conservée (chaque token peut s'attendre lui-même).
    """
    B, T = missing_mask.shape
    cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=missing_mask.device)
    m = torch.cat([cls_mask, missing_mask.bool()], dim=1)          # (B, T+1)
    m = m[:, None, :].repeat(1, T + 1, 1)                          # (B, T+1, T+1)
    eye = ~torch.eye(T + 1, dtype=torch.bool, device=missing_mask.device)
    m = m & eye[None, :, :]                                        # garde la diagonale
    return m[:, None, :, :].float() * (-1e9)                       # (B, 1, T+1, T+1)


class CLIPLoss(torch.nn.Module):
  """
  Loss function for multimodal contrastive learning based off of the CLIP paper.

  Embeddings are taken, L2 normalized and dot product between modalities is calculated to generate a cosine
  similarity between all combinations of subjects in a cross-modal fashion. Tempered by temperature.
  Loss is calculated attempting to match each subject's embeddings between the modalities i.e. the diagonal.
  """
  def __init__(self,
               temperature: float,
               lambda_0: float = 0.5) -> None:
    super(CLIPLoss, self).__init__()

    self.temperature = temperature
    self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    if lambda_0 > 1 or lambda_0 < 0:
      raise ValueError('lambda_0 must be a float between 0 and 1.')
    self.lambda_0 = lambda_0
    self.lambda_1 = 1-lambda_0

  def forward(self, out0: torch.Tensor, out1: torch.Tensor, indices: List[int] = None) -> Tuple:
    # normalize the embedding onto the unit hypersphere
    out0 = nn.functional.normalize(out0, dim=1)
    out1 = nn.functional.normalize(out1, dim=1)

    #logits = torch.matmul(out0, out1.T) * torch.exp(torch.tensor(self.temperature))
    logits = torch.matmul(out0, out1.T) / self.temperature
    labels = torch.arange(len(out0), device=out0.device)

    loss_0 = self.lambda_0 * self.cross_entropy(logits, labels)
    loss_1 = self.lambda_1 * self.cross_entropy(logits.T, labels)
    loss = loss_0 + loss_1

    return loss, logits, labels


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

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=.02)
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()

    def forward(self, x):
        return self.network(x)


class Mlp_tip(nn.Module):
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
        kv = self.kv_proj(k).reshape(B,N_k,2,self.num_heads,K//self.num_heads).permute(2, 0, 3, 1, 4)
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
        self.mlp = Mlp_tip(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, encoder_hidden_states=None, mask=None, visualize=False):
        if visualize==False:
            # self attention
            x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
            # cross attention
            if self.is_cross_attention:
                # assert encoder_hidden_states is not None
                x = x + self.drop_path(self.cross_attn(self.cross_norm(x), encoder_hidden_states))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x
        else:
            tmp, self_attn = self.attn(self.norm1(x), mask=mask, visualize=visualize)
            x = x+self.drop_path(tmp)
            if self.is_cross_attention:
                # assert encoder_hidden_states is not None
                tmp, cross_attn = self.cross_attn(self.cross_norm(x), encoder_hidden_states, visualize=visualize)
                x = x+self.drop_path(tmp)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x, {'self_attn':self_attn, 'cross_attn': cross_attn if self.is_cross_attention else None} # pyright: ignore[reportPossiblyUnboundVariable]


def load_state_dict_exclude(model, ckpt_path, exclude_keys=("target_heads.",)):
    print("Load from ", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["state_dict"]

    filtered = OrderedDict()
    dropped = []
    for k, v in state.items():
        if k.startswith(exclude_keys):
            dropped.append(k)
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if dropped:
        print(f"Dropped {len(dropped)} target-head keys")
    if missing:
        print("Missing keys:", missing)
    if unexpected:
        print("Unexpected keys:", unexpected)


class TargetHeadsMixin:
    """Adds target-agnostic classification heads to a LightningModule.

    Builds one head + one Accuracy metric per entry of ``target_info``
    (an OrderedDict ``{y_name: n_classes}``, typically ``datamodule.target_info``).
    If ``target_info`` is None/empty there are NO heads, so the same module does
    pure self-supervised (imputation / contrastive) training when the data has no
    ``y_`` columns -- mirroring the agnostic datasets.

    The host module must define ``self.cls_loss_fn`` (CrossEntropy with
    ``ignore_index=-1``). Optionally set ``self.target_weights`` ({name: float})
    before calling ``build_target_heads`` to up/down-weight a target (e.g.
    ``{"y_genus": 0.0}`` reproduces the old ``train_genus=False``). Head, metric
    and target-dict orderings all follow the ``y_`` column order.
    """

    def build_target_heads(self, input_dim, target_info, hidden_dims=()):
        self.target_info = OrderedDict(target_info or {})
        self.target_weights = getattr(self, "target_weights", {}) or {}
        self.target_heads = nn.ModuleDict({
            name: MLP(input_dim=input_dim, output_dim=n, hidden_dims=list(hidden_dims))
            for name, n in self.target_info.items()
        })

    def make_target_metrics(self):
        """Fresh per-stage metric set (call once per train / val)."""
        return nn.ModuleDict({
            name: torchmetrics.Accuracy(task="multiclass", num_classes=n, ignore_index=-1)
            for name, n in self.target_info.items()
        })

    def compute_target_logits(self, z_cls):
        """{name: (B, n_classes)} -- empty dict if no heads."""
        return {name: head(z_cls) for name, head in self.target_heads.items()}

    def target_loss(self, logits, targets, metrics, stage):
        """Sum CE over every target present in the batch (label -1 ignored; an
        all-missing target contributes 0). Returns (total, logs_losses, logs_metrics)."""
        total, logs_losses, logs_metrics = 0.0, {}, {}
        for name in self.target_heads:                    # stable model-head order
            if name not in targets:
                continue
            y, log = targets[name], logits[name]
            w = self.target_weights.get(name, 1.0)
            l = (self.cls_loss_fn(log, y) * w) if (y != -1).any() else log.new_zeros(())
            metrics[name].update(log, y)                  # Accuracy(ignore_index=-1)
            total = total + l
            logs_losses[f"{stage}/loss_{name}"] = l
            logs_metrics[f"{stage}/acc_{name}"] = metrics[name]
        return total, logs_losses, logs_metrics