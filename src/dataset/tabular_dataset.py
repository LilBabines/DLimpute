import lightning as L
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from src.dataset.utils import (
    load_tabular_data,
    load_features,
    copy_paste_masks,
    augment_mask,
    load_taxa,
)


class NoTaxa_TabularDataset(Dataset):
    def __init__(
        self,
        data_frame,
        n_features=46,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        cpm_aug: float = 0.5,
    ):
        self.data_frame = data_frame
        self.features, self.mask, self.valid_mask = load_features(data_frame, n_features)

        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.cpm = copy_paste_masks(self.features) if cpm_aug > 0.0 else None

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        feature = self.features[idx]
        mask = self.mask[idx]
        mask_special = augment_mask(
            mask, self.valid_mask[idx], self.cpm,
            self.cpm_aug, self.unif_aug_p, self.unif_aug_ratio,
        )
        return feature, mask_special, mask


class WithTaxa_TabularDataset(NoTaxa_TabularDataset):
    def __init__(self, *args,**kwargs):
        super().__init__(*args,**kwargs)
        self.order_idx, self.family_idx, self.genus_idx = load_taxa(
            self.data_frame, fill_genus=True
        )

    def __getitem__(self, idx: int):
        return (
            *super().__getitem__(idx),
            self.order_idx[idx],
            self.family_idx[idx],
            self.genus_idx[idx],
        )


class PredictTabularDataset(Dataset):
    def __init__(self, data_frame, n_features=46):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, n_features)

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        return self.features[idx], self.mask[idx]


class Tabular_Datamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        batch_size: int = 32,
        num_workers: int = 4,
        cpm_aug: float = 0.0,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        n_features: int = 46,
        with_taxonomy: bool = False,
    ):
        super().__init__()

        self.data_frame_path = data_frame_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.n_features = n_features
        self.with_taxonomy = with_taxonomy

    def setup(self, stage: str | None = None):
        DatasetCls = WithTaxa_TabularDataset if self.with_taxonomy else NoTaxa_TabularDataset
        common = dict(
            n_features=self.n_features,
            cpm_aug=self.cpm_aug,
            unif_aug_p=self.unif_aug_p,
            unif_aug_ratio=self.unif_aug_ratio,
        )

        if stage == "fit":
            train_df, val_df = load_tabular_data(self.data_frame_path)
            self.train_dataset = DatasetCls(train_df, **common)
            self.val_dataset = DatasetCls(val_df, **common)

        elif stage == "validate":
            _, val_df = load_tabular_data(self.data_frame_path)
            self.val_dataset = DatasetCls(val_df, **common)

        elif stage == "predict":
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictTabularDataset(df, n_features=self.n_features)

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
