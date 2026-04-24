import torch
import pandas as pd
import os
from tqdm.auto import tqdm
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image


TRANSFORM = Compose([
    Resize((256, 256)),
])


def load_tabular_data(data_frame_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(data_frame_path)
    train = data[data["split"] == "train"]
    val = data[data["split"] == "val"]
    return train, val


def parse_list(x) -> list[str]:
    if pd.isna(x):
        return []
    return x.split("@")


def load_features(data_frame: pd.DataFrame, n_features: int):
    """Return (features, mask, valid_mask) tensors from a dataframe."""
    raw = data_frame.iloc[:, :n_features].values
    features = torch.tensor(raw, dtype=torch.float32)
    mask = torch.isnan(features)
    valid_mask = ~mask
    return features, mask, valid_mask


def copy_paste_masks(features: torch.Tensor) -> torch.Tensor:
    """Unique missingness patterns for copy-paste augmentation."""
    return torch.unique(torch.isnan(features), dim=0)


def augment_mask(
    mask: torch.Tensor,
    valid_mask_row: torch.Tensor,
    cpm: torch.Tensor | None,
    cpm_aug: float,
    unif_aug_p: float = 0.0,
    unif_aug_ratio: float = 0.2,
) -> torch.Tensor:
    """Sample an augmented missingness mask.

    Returns mask_special = mask | mask_aug.
    """
    r = torch.rand(1).item()

    if cpm is not None and r < cpm_aug:
        mask_aug = cpm[torch.randint(0, cpm.size(0), (1,)).item()]

    elif r - cpm_aug < unif_aug_p:
        v_idx = valid_mask_row.nonzero(as_tuple=True)[0]
        n = max(1, round(v_idx.size(0) * unif_aug_ratio))
        chosen = v_idx[torch.randperm(v_idx.size(0))[:n]]
        mask_aug = torch.zeros_like(mask).scatter_(0, chosen, 1.0)

    else:
        mask_aug = torch.zeros_like(mask)

    return mask | mask_aug


def cache_images(
    data_frame: pd.DataFrame, dir_image_path: str, n_images: int | None = None
) -> torch.Tensor:
    """Load and cache all images into a (N, 3, 256, 256) tensor."""
    n = n_images if n_images is not None else len(data_frame)
    cached = torch.zeros(n, 3, 256, 256)

    print("Caching images into memory...")
    for idx in tqdm(range(len(data_frame))):
        img_name = data_frame.iloc[idx]["image_name"]
        ext = os.path.splitext(img_name)[1].lower()
        img_path = os.path.join(dir_image_path, img_name)

        if ext == ".pt":
            image = TRANSFORM(torch.load(img_path, weights_only=True))
        else:
            image = TRANSFORM(ToTensor()(Image.open(img_path).convert("RGB")))

        cached[idx] = image
    print("Caching completed.")
    return cached


def load_taxa(data_frame: pd.DataFrame, fill_genus: bool = False):
    """Return (order_idx, family_idx, genus_idx) as long tensors."""
    order_idx = torch.tensor(data_frame["order_idx"].values, dtype=torch.long)
    family_idx = torch.tensor(data_frame["family_idx"].values, dtype=torch.long)

    if fill_genus:
        df = data_frame.copy()
        df.loc[df["genus_idx"].isna(), "genus_idx"] = -1
        df["genus_idx"] = df["genus_idx"].astype(int)
        genus_idx = torch.tensor(df["genus_idx"].values, dtype=torch.long)
    else:
        genus_idx = torch.tensor(data_frame["genus_idx"].values, dtype=torch.long)

    return order_idx, family_idx, genus_idx
