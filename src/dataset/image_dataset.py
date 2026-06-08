import lightning as L
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from src.dataset.utils import (
    load_tabular_data,
    load_features,
    cache_images,
    load_taxa,
)


class NoTaxa_ImageDataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features, stage, augment=None):
        self.data_frame = data_frame
        self.features, _, self.valid_mask = load_features(data_frame, n_features)
        self.cached_images = cache_images(data_frame, dir_image_path)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        return image, self.features[idx].clone(), self.valid_mask[idx].clone()


class WithTaxa_ImageDataset(NoTaxa_ImageDataset):
    def __init__(self, *args,**kwargs):
        super().__init__(*args,**kwargs)
        self.order_idx, self.family_idx, self.genus_idx = load_taxa(self.data_frame)

    def __getitem__(self, idx: int):
        return (
            *super().__getitem__(idx),
            self.order_idx[idx],
            self.family_idx[idx],
            self.genus_idx[idx],
        )


class PredictImageDataset(Dataset):
    """Prediction dataset for image-only mode (no augmentation by default)."""

    def __init__(self, data_frame, dir_image_path, n_features=46, augment=None):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, n_features)
        self.cached_images = cache_images(data_frame, dir_image_path)
        self.augment = augment

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        return image, self.features[idx], self.mask[idx]


class ImageDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        aug_img_train=None,
        aug_img_val=None,
        batch_size: int = 32,
        num_workers: int = 8,
        n_features: int = 30,
        with_taxonomy: bool = False,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_features = n_features
        self.with_taxonomy = with_taxonomy

    def setup(self, stage: str | None = None):
        DatasetCls = WithTaxa_ImageDataset if self.with_taxonomy else NoTaxa_ImageDataset
        common = dict(dir_image_path=self.dir_image_path, n_features=self.n_features)

        if stage == "fit":
            train_df, val_df = load_tabular_data(self.data_frame_path)
            self.train_dataset = DatasetCls(
                data_frame=train_df, **common, stage="train", augment=self.aug_img_train,
            )
            self.val_dataset = DatasetCls(
                data_frame=val_df, **common, stage="val", augment=self.aug_img_val,
            )

        elif stage == "validate":
            _, val_df = load_tabular_data(self.data_frame_path)
            self.val_dataset = DatasetCls(
                data_frame=val_df, **common, stage="val", augment=self.aug_img_val,
            )

        elif stage == "predict":
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictImageDataset(
                data_frame=df, **common, augment=self.aug_img_val,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers, persistent_workers=True,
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
