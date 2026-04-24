import lightning as L
import torch
import pandas as pd
import os
import random
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image

from src.dataset.utils import (
    load_tabular_data,
    load_features,
    copy_paste_masks,
    augment_mask,
    cache_images,
    load_taxa,
    parse_list,
    TRANSFORM,
)


# ---------------------------------------------------------------------------
#  Helpers for multi-image datasets
# ---------------------------------------------------------------------------

def _build_image_index(data_frame):
    """Build a deduplicated image index from the 'img_files' column.

    Returns:
        unique_img_files: list of unique file paths
        dataset_img_idx: list[list[int]] – per-row indices into unique_img_files
    """
    path_to_id: dict[str, int] = {}
    unique_img_files: list[str] = []
    dataset_img_idx: list[list[int]] = []

    for s in data_frame["img_files"].tolist():
        list_img = parse_list(s)
        img_idx = []
        for p in list_img:
            if p not in path_to_id:
                path_to_id[p] = len(unique_img_files)
                unique_img_files.append(p)
            img_idx.append(path_to_id[p])
        dataset_img_idx.append(img_idx)

    return unique_img_files, dataset_img_idx


def _cache_images_by_paths(unique_img_files, dir_image_path):
    """Cache a list of unique image paths into a (N, 3, 256, 256) tensor."""
    cached = torch.zeros(len(unique_img_files), 3, 256, 256)
    print("Caching images into memory...")
    for idx, img_name in enumerate(tqdm(unique_img_files)):
        ext = os.path.splitext(img_name)[1].lower()
        img_path = os.path.join(dir_image_path, img_name)

        if ext == ".pt":
            image = TRANSFORM(torch.load(img_path, weights_only=True))
        else:
            image = TRANSFORM(ToTensor()(Image.open(img_path).convert("RGB")))

        cached[idx] = image
    print("Caching completed.")
    return cached


# ---------------------------------------------------------------------------
#  Multi-image datasets
# ---------------------------------------------------------------------------
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image

from src.dataset.utils import (
    load_tabular_data,
    load_features,
    copy_paste_masks,
    augment_mask,
    cache_images,
    load_taxa,
    parse_list,
    TRANSFORM,
)


# ---------------------------------------------------------------------------
#  Helpers for multi-image datasets
# ---------------------------------------------------------------------------

def _build_image_index(data_frame):
    """Build a deduplicated image index from the 'img_files' column.

    Returns:
        unique_img_files: list of unique file paths
        dataset_img_idx: list[list[int]] – per-row indices into unique_img_files
    """
    path_to_id: dict[str, int] = {}
    unique_img_files: list[str] = []
    dataset_img_idx: list[list[int]] = []

    for s in data_frame["img_files"].tolist():
        list_img = parse_list(s)
        img_idx = []
        for p in list_img:
            if p not in path_to_id:
                path_to_id[p] = len(unique_img_files)
                unique_img_files.append(p)
            img_idx.append(path_to_id[p])
        dataset_img_idx.append(img_idx)

    return unique_img_files, dataset_img_idx


def _cache_images_by_paths(unique_img_files, dir_image_path):
    """Cache a list of unique image paths into a (N, 3, 256, 256) tensor."""
    cached = torch.zeros(len(unique_img_files), 3, 256, 256)
    print("Caching images into memory...")
    for idx, img_name in enumerate(tqdm(unique_img_files)):
        ext = os.path.splitext(img_name)[1].lower()
        img_path = os.path.join(dir_image_path, img_name)

        if ext == ".pt":
            image = TRANSFORM(torch.load(img_path, weights_only=True))
        else:
            image = TRANSFORM(ToTensor()(Image.open(img_path).convert("RGB")))

        cached[idx] = image
    print("Caching completed.")
    return cached


# ---------------------------------------------------------------------------
#  Multi-image datasets
# ---------------------------------------------------------------------------

class MultiImage_Tabular_Dataset(Dataset):
    def __init__(
        self, data_frame, dir_image_path, n_features=46,
        aug=None, stage="train", cpm_aug: float = 1.0, seed=6,
    ):
        self.data_frame = data_frame
        self.features, self.mask, self.valid_mask = load_features(data_frame, n_features)

        self.cpm_aug = cpm_aug
        self.cpm = copy_paste_masks(self.features) if cpm_aug > 0.0 else None

        self.base_seed = seed

        unique_img_files, self.dataset_img_idx = _build_image_index(data_frame)
        self.cached_images = _cache_images_by_paths(unique_img_files, dir_image_path)

        self.aug = aug
        self.order_idx, self.family_idx, self.genus_idx = load_taxa(data_frame)

    def set_seed(self, seed: int):
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        feature = self.features[idx]
        mask = self.mask[idx]

        r = torch.rand(1).item()
        if self.cpm is not None and r < self.cpm_aug:
            mask_aug = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()]
            mask_special = mask | mask_aug
        else:
            mask_special = mask.clone()

        id_img = random.choice(self.dataset_img_idx[idx])
        image = self.cached_images[id_img].clone()
        if self.aug is not None:
            image = self.aug(image)

        return (
            image, feature, mask_special, mask,
            self.order_idx[idx], self.family_idx[idx], self.genus_idx[idx],
        )


class PredictMultiImage_Tabular_Dataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, n_features)

        unique_img_files, self.dataset_img_idx = _build_image_index(data_frame)
        self.cached_images = _cache_images_by_paths(unique_img_files, dir_image_path)
        self.aug = aug

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        id_img = random.choice(self.dataset_img_idx[idx])
        image = self.cached_images[id_img].clone()
        if self.aug is not None:
            image = self.aug(image)
        return image, self.features[idx], self.mask[idx]


# ---------------------------------------------------------------------------
#  Single-image + tabular datasets
# ---------------------------------------------------------------------------

class NoTaxa_ImageTabularDataset(Dataset):
    def __init__(
        self, data_frame, dir_image_path, n_features=46, aug=None, stage="train",
        unif_aug_p: float = 0.5, unif_aug_ratio: float = 0.2,
        cpm_aug: float = 0.5, seed=6,
    ):
        self.data_frame = data_frame
        self.features, self.mask, self.valid_mask = load_features(data_frame, n_features)

        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.cpm = copy_paste_masks(self.features) if cpm_aug > 0.0 else None

        self.cached_images = cache_images(data_frame, dir_image_path)
        self.aug = aug

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        feature = self.features[idx]
        mask = self.mask[idx]
        mask_special = augment_mask(
            mask, self.valid_mask[idx], self.cpm,
            self.cpm_aug, self.unif_aug_p, self.unif_aug_ratio,
        )

        image = self.cached_images[idx].clone()
        if self.aug is not None:
            image = self.aug(image)

        return image, feature, mask_special, mask


class WithTaxa_ImageTabularDataset(NoTaxa_ImageTabularDataset):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.order_idx, self.family_idx, self.genus_idx = load_taxa(self.data_frame)

    def __getitem__(self, idx: int):
        return (
            *super().__getitem__(idx),
            self.order_idx[idx],
            self.family_idx[idx],
            self.genus_idx[idx],
        )


class PredictImageTabularDataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, n_features)
        self.cached_images = cache_images(data_frame, dir_image_path)
        self.aug = aug

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        image = self.cached_images[idx].clone()
        if self.aug is not None:
            image = self.aug(image)
        return image, self.features[idx], self.mask[idx]


# ---------------------------------------------------------------------------
#  DataModule
# ---------------------------------------------------------------------------

class ImageTabularDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        batch_size: int = 32,
        num_workers: int = 8,
        cpm_aug: float = 0.5,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        aug_img_train=None,
        aug_img_val=None,
        n_features: int = 46,
        multi_img_per_line: bool = False,
        with_taxonomy: bool = True,
        with_trait: bool = None #TODO fix it on every class......
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.n_features = n_features
        self.multi_img_per_line = multi_img_per_line
        self.with_taxonomy = with_taxonomy

    def setup(self, stage: str | None = None):
        common = dict(dir_image_path=self.dir_image_path, n_features=self.n_features)

        if self.with_taxonomy:
            DatasetCls = MultiImage_Tabular_Dataset if self.multi_img_per_line else WithTaxa_ImageTabularDataset
            train_val_kw = dict(**common, cpm_aug=self.cpm_aug)
        else:
            DatasetCls = NoTaxa_ImageTabularDataset
            train_val_kw = dict(
                **common, cpm_aug=self.cpm_aug,
                unif_aug_p=self.unif_aug_p, unif_aug_ratio=self.unif_aug_ratio,
            )

        PredictCls = PredictMultiImage_Tabular_Dataset if self.multi_img_per_line else PredictImageTabularDataset

        if stage in ("fit", "validate"):
            if stage == "fit":
                df_train, df_val = load_tabular_data(self.data_frame_path)
                self.train_dataset = DatasetCls(
                    df_train, **train_val_kw, stage="train", aug=self.aug_img_train,
                )
            else:
                _, df_val = load_tabular_data(self.data_frame_path)
            self.val_dataset = DatasetCls(
                df_val, **train_val_kw, stage="val", aug=self.aug_img_val,
            )

        elif stage == "predict":
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictCls(df, **common, aug=self.aug_img_val)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers,
            persistent_workers=True, drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, persistent_workers=True,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, persistent_workers=True,
        )
