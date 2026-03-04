import lightning as L
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset


def load_tabular_data(data_frame_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:

    data = pd.read_csv(data_frame_path)

    train = data[data['split'] == 'train']
    val = data[data['split'] == 'val']

    return train, val, 




class NoTaxa_TabularDataset(Dataset):
    def __init__(self, data_frame, n_features=46,unif_aug_p:float =0.5, unif_aug_ratio:float=0.2, cpm_aug: float = 0.5):
        
        self.data_frame = data_frame
        self.data_frame
        features = data_frame.iloc[:, :n_features].values

        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask = torch.isnan(self.features)
        self.valid_mask = ~self.mask
        self.valid_mask_idx = self.valid_mask.nonzero()

        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio

        if self.cpm_aug > 0.0:
            self.cpm = self.copy_mask()

    def copy_mask(self):
        return torch.unique(torch.isnan(self.features), dim=0)

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR aug)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = self.mask[idx]

        random_aug = torch.rand(1).item()
        if random_aug < self.cpm_aug:
            # sample a "copy-paste" missingness pattern
            mask_aug = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()]

        elif random_aug - self.cpm_aug < self.unif_aug_p:
            v_idx = self.valid_mask[idx].nonzero(as_tuple=True)[0]
            n = max(1, round(v_idx.size(0) * self.unif_aug_ratio))
            chosen = v_idx[torch.randperm(v_idx.size(0))[:n]]
            mask_aug = torch.zeros_like(mask).scatter_(0, chosen, 1.0)

        else:
            # still want missing values to be represented by mask token
            mask_aug = torch.zeros_like(mask)

        mask_special = mask | mask_aug
        return  feature, mask_special, mask
    

class WithTaxa_TabularDataset(NoTaxa_TabularDataset):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        order_idx = self.data_frame["order_idx"].values
        family_idx = self.data_frame["family_idx"].values

        self.data_frame.loc[self.self.data_frame["genus_idx"].isna(), "genus_idx"] = -1
        self.data_frame["genus_idx"] = self.data_frame["genus_idx"].astype(int)

        genus_idx = self.data_frame["genus_idx"].values

        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)


    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (*super.__getitem__(), self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx])




class PredictTabularDataset(Dataset):
    def __init__(self, data_frame, n_features=46):

        self.data_frame = data_frame
        features = data_frame.iloc[:, :n_features].values
        
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask= torch.isnan(self.features)

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = self.mask[idx]

        return feature, mask


class Tabular_Datamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        batch_size: int = 32,
        num_workers: int = 4,
        cpm_aug: float = 0.0,
        n_features: int = 46,
        with_taxonomy = False,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.n_features = n_features
        self.with_taxonomy = with_taxonomy

    def setup(self, stage: str | None = None):

        
        DatasetCls = WithTaxa_TabularDataset if self.with_taxonomy else NoTaxa_TabularDataset

        if stage=='fit':
            train_df, val_df = load_tabular_data(self.data_frame_path)
            self.train_dataset = DatasetCls(train_df, cpm_aug=self.cpm_aug, n_features=self.n_features)
            self.val_dataset = DatasetCls(val_df, cpm_aug=self.cpm_aug, n_features=self.n_features)

        elif stage=='predict':
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictTabularDataset(df, n_features=self.n_features)

        elif stage=='validate':
            _, val_df = load_tabular_data(self.data_frame_path)
            # self.train_dataset = TabularDataset(train_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation, n_features=self.n_features)
            self.val_dataset = DatasetCls(val_df, cpm_aug=self.cpm_aug, n_features=self.n_features)


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )
    
    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )


