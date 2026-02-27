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

class TabularDataset(Dataset):
    def __init__(self, data_frame: pd.DataFrame, copy_past_mask_augmentation: float = 0.0, seed: int = 6, n_features: int = 46):
        super().__init__()
        
        self.data_frame = data_frame
        features = data_frame.iloc[:, :n_features].values

        self.features = torch.tensor(features, dtype=torch.float32)
        self.cpm_augment = copy_past_mask_augmentation

        if self.cpm_augment > 0.0:
            self.cpm = self.copy_mask()
        
        order_idx = data_frame["order_idx"].values
        family_idx = data_frame["family_idx"].values

        data_frame.loc[data_frame["genus_idx"].isna(), "genus_idx"] = -1
        data_frame["genus_idx"] = data_frame["genus_idx"].astype(int)

        genus_idx = data_frame["genus_idx"].values

        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)

        self.base_seed = seed

    def set_seed(self, seed: int):
        self.base_seed = seed


    def copy_mask(self):
        return torch.unique(torch.isnan(self.features), dim=0)
    

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            feature: (num_features,) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = torch.isnan(feature)

        # g = torch.Generator()
        # g.manual_seed(self.base_seed + idx)

        random_augment = torch.rand(1).item() #, generator=g
        if random_augment < self.cpm_augment:
            # sample a "copy-paste" missingness pattern
            mask_augment = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()]  #
            mask_special = mask | mask_augment
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing

    
        assert (mask_special | ~torch.isnan(feature)).all(), (
            "mask_special ne couvre pas tous les NaN de feature"
        )
        return feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]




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
        copy_past_mask_augmentation: float = 0.0,
        n_features: int = 46,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.copy_past_mask_augmentation = copy_past_mask_augmentation
        self.n_features = n_features

    def setup(self, stage: str | None = None):

        if stage=='fit':
            train_df, val_df = load_tabular_data(self.data_frame_path)
            self.train_dataset = TabularDataset(train_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation, n_features=self.n_features)
            self.val_dataset = TabularDataset(val_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation, n_features=self.n_features)

        elif stage=='predict':
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictTabularDataset(df, n_features=self.n_features)

        elif stage=='validate':
            _, val_df = load_tabular_data(self.data_frame_path)
            # self.train_dataset = TabularDataset(train_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation, n_features=self.n_features)
            self.val_dataset = TabularDataset(val_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation, n_features=self.n_features)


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
    

if __name__ == "__main__":

    csv_path = "datasets/dataset_traits_selected__3_zscore.csv"
    train ,val = load_tabular_data(csv_path)
    dataset_train = TabularDataset(train)

    idx = 0
    feature, mask_special, mask, order_idx, family_idx = dataset_train[idx]
    print("Feature shape:", feature.shape)
    print("Target shape:", order_idx.shape)

    unique_mask = dataset_train.copy_mask()
    mask = torch.isnan(dataset_train.features)

    print("Mask shape:", unique_mask.shape)

    print(torch.mean(mask.float(), dim=0))  # Proportion of NaNs per feature


    datamodule = Tabular_Datamodule(csv_file=csv_path, batch_size=16)
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    for batch_features, batch_mask_special, batch_mask, batch_targets in train_loader:
        print("Batch features shape:", batch_features.shape)
        print("Batch targets shape:", batch_targets.shape)
        break

