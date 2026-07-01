import random

import lightning as L
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from src.dataset.utils import (
    TabularPreprocessor,
    load_tabular_data,
    load_features,
    load_targets,
    index_targets,
    build_image_index,
    cache_image_paths,
)


def _pick(idx_list, sampling: str) -> int:
    """Choisit un index d'image pour une ligne. ``sampling='random'`` (augmentation
    au train) ou ``'first'`` (déterministe, pour eval/predict)."""
    if len(idx_list) == 0:
        return -1
    if sampling == "first" or len(idx_list) == 1:
        return idx_list[0]
    return random.choice(idx_list)


class ImageDataset(Dataset):
    """Image-only dataset gérant UNE ou PLUSIEURS images par ligne (colonne
    ``img_files`` / ``image_name`` parsée sur ``@``), comme le dataset multimodal.
    Une image est échantillonnée par accès. Target-agnostic.

    __getitem__ -> (image, feature, valid_mask, targets)
    """

    def __init__(self, data_frame, preprocessor: TabularPreprocessor, dir_image_path,
                 augment=None, image_col: str | None = None, image_sampling: str = "random"):
        self.data_frame = data_frame
        self.features, _, self.valid_mask = load_features(data_frame, preprocessor)
        self.targets = load_targets(data_frame, preprocessor)

        unique_paths, self.per_row_idx, _ = build_image_index(data_frame, image_col)
        self.cached_images = cache_image_paths(unique_paths, dir_image_path)
        self.augment = augment
        self.image_sampling = image_sampling

    def __len__(self) -> int:
        return len(self.data_frame)

    def _get_image(self, idx: int):
        img_id = _pick(self.per_row_idx[idx], self.image_sampling)
        image = self.cached_images[img_id].clone()
        return self.augment(image) if self.augment is not None else image

    def __getitem__(self, idx: int):
        return self._get_image(idx), self.features[idx], self.valid_mask[idx], \
            index_targets(self.targets, idx)


class PredictImageDataset(Dataset):
    """Contrepartie de prédiction (sans targets). Même gestion 1..N images."""

    def __init__(self, data_frame, preprocessor: TabularPreprocessor, dir_image_path,
                 augment=None, image_col: str | None = None, image_sampling: str = "first"):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, preprocessor)

        unique_paths, self.per_row_idx, _ = build_image_index(data_frame, image_col)
        self.cached_images = cache_image_paths(unique_paths, dir_image_path)
        self.augment = augment
        self.image_sampling = image_sampling

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        img_id = _pick(self.per_row_idx[idx], self.image_sampling)
        image = self.cached_images[img_id].clone()
        if self.augment is not None:
            image = self.augment(image)
        return image, self.features[idx], self.mask[idx]


class ImageDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        preprocessor_path: str = "preprocessor.pkl",
        aug_img_train=None,
        aug_img_val=None,
        batch_size: int = 32,
        num_workers: int = 8,
        image_col: str | None = None,
        categorical_cols=None,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.preprocessor_path = preprocessor_path
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_col = image_col
        self.categorical_cols = categorical_cols

        self.preprocessor: TabularPreprocessor | None = None
        self.field_lengths_tabular: list[int] | None = None
        self.target_info = None  # OrderedDict {y_name: n_classes}

    def _compute_target_info(self):
        self.target_info = self.preprocessor.target_info

    def _fit_preprocessor(self, train_df, full_df):
        self.preprocessor = TabularPreprocessor(categorical_cols=self.categorical_cols).fit(train_df)
        self.preprocessor.fit_targets(full_df)
        self.preprocessor.save(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    def _load_preprocessor(self):
        self.preprocessor = TabularPreprocessor.load(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    def _keep_rows_with_image(self, df):
        """Retire les lignes sans image : le pré-entraînement image a besoin
        d'au moins une image par ligne (sinon un `.pt` arbitraire serait servi
        avec de vraies cibles)."""
        col = self.image_col or ("img_files" if "img_files" in df.columns else "image_name")
        keep = df[col].notna() & (df[col].astype(str).str.strip() != "")
        n_drop = int((~keep).sum())
        if n_drop:
            print(f"[ImageDatamodule] {n_drop} ligne(s) sans image retirée(s) ({col}).")
        return df[keep].reset_index(drop=True)

    def setup_preprocessing(self):
        full_df = pd.read_csv(self.data_frame_path)
        train_df, val_df = load_tabular_data(self.data_frame_path)
        self._fit_preprocessor(train_df, full_df)     # préprocesseur ajusté sur le train complet
        return train_df, val_df

    def setup(self, stage: str | None = None):
        common = dict(dir_image_path=self.dir_image_path, image_col=self.image_col)

        if stage == "fit":
            train_df, val_df = self.setup_preprocessing()
            train_df = self._keep_rows_with_image(train_df)
            val_df = self._keep_rows_with_image(val_df)
            self.train_dataset = ImageDataset(
                train_df, self.preprocessor, augment=self.aug_img_train, image_sampling="random", **common)
            self.val_dataset = ImageDataset(
                val_df, self.preprocessor, augment=self.aug_img_val, image_sampling="first", **common)

        elif stage == "validate":
            self._load_preprocessor()
            _, val_df = load_tabular_data(self.data_frame_path)
            val_df = self._keep_rows_with_image(val_df)
            self.val_dataset = ImageDataset(
                val_df, self.preprocessor, augment=self.aug_img_val, image_sampling="first", **common)

        elif stage == "predict":
            self._load_preprocessor()
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictImageDataset(
                df, self.preprocessor, augment=self.aug_img_val, image_sampling="first", **common)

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