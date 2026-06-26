import lightning as L
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from src.dataset.utils import (
    TabularPreprocessor,
    load_tabular_data,
    load_features,
    load_targets,
    target_cardinalities,
    index_targets,
    copy_paste_masks,
    augment_mask,
)


class TabularDataset(Dataset):
    """Target-agnostic tabular dataset.

    Loads features through a (already fitted) TabularPreprocessor and, if the
    frame has any ``y_`` columns, exposes them as a {name: label} dict per item.
    No targets -> empty dict, so the same class works with or without labels.

    __getitem__ -> (feature, mask_special, mask, targets) where
        feature      : (H,) float  (cat codes then standardised cons)
        mask_special : (H,) bool   augmented missingness (cells to reconstruct)
        mask         : (H,) bool   true missingness
        targets      : {y_name: long}  (possibly empty)
    """

    def __init__(
        self,
        data_frame: pd.DataFrame,
        preprocessor: TabularPreprocessor,
        cpm_aug: float = 0.5,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
    ):
        self.data_frame = data_frame
        self.features, self.mask, self.valid_mask = load_features(data_frame, preprocessor)
        self.targets = load_targets(data_frame, preprocessor)

        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.cpm = copy_paste_masks(self.mask) if cpm_aug > 0.0 else None

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        mask = self.mask[idx]
        mask_special = augment_mask(
            mask, self.valid_mask[idx], self.cpm,
            self.cpm_aug, self.unif_aug_p, self.unif_aug_ratio,
        )
        return self.features[idx], mask_special, mask, index_targets(self.targets, idx)


class PredictTabularDataset(Dataset):
    def __init__(self, data_frame: pd.DataFrame, preprocessor: TabularPreprocessor):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, preprocessor)

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int):
        return self.features[idx], self.mask[idx]


class Tabular_Datamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        preprocessor_path: str = "preprocessor.pkl",
        batch_size: int = 32,
        num_workers: int = 4,
        cpm_aug: float = 0.0,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        categorical_cols=None,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.preprocessor_path = preprocessor_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.categorical_cols = categorical_cols

        # populated in setup(); the model reads these to build its heads/losses.
        self.preprocessor: TabularPreprocessor | None = None
        self.field_lengths_tabular: list[int] | None = None
        self.target_info = None  # OrderedDict {y_name: n_classes}

    # -- helpers ----------------------------------------------------------
    def _compute_target_info(self):
        self.target_info = self.preprocessor.target_info

    def setup_preprocessing(self):
        full_df = pd.read_csv(self.data_frame_path)
        train_df, val_df = load_tabular_data(self.data_frame_path)
        self._fit_preprocessor(train_df, full_df)
        return train_df, val_df
    
    def _fit_preprocessor(self, train_df, full_df):
        self.preprocessor = TabularPreprocessor(
            categorical_cols=self.categorical_cols
        ).fit(train_df)
        self.preprocessor.fit_targets(full_df)            # couverture complète des classes y_
        self.preprocessor.save(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    def _load_preprocessor(self):
        self.preprocessor = TabularPreprocessor.load(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    # -- setup ------------------------------------------------------------
    def setup(self, stage: str | None = None):
        common = dict(
            cpm_aug=self.cpm_aug,
            unif_aug_p=self.unif_aug_p,
            unif_aug_ratio=self.unif_aug_ratio,
        )

        if stage == "fit":
            full_df = pd.read_csv(self.data_frame_path)
            train_df, val_df = load_tabular_data(self.data_frame_path)
            self._fit_preprocessor(train_df, full_df)
            self.train_dataset = TabularDataset(train_df, self.preprocessor, **common)
            self.val_dataset = TabularDataset(val_df, self.preprocessor, **common)

        elif stage == "validate":
            self._load_preprocessor()
            _, val_df = load_tabular_data(self.data_frame_path)
            self.val_dataset = TabularDataset(val_df, self.preprocessor, **common)

        elif stage == "predict":
            self._load_preprocessor()
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictTabularDataset(df, self.preprocessor)

    # -- loaders ----------------------------------------------------------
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