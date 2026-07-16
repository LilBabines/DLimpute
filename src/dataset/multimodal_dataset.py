import random

import lightning as L
import numpy as np
import pandas as pd
import torch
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
    build_image_index,
    cache_image_paths,
)


def _pick(idx_list, sampling: str) -> int:
    """Choose one image index for a row. ``sampling='random'`` (train-time
    augmentation) or ``'first'`` (deterministic, for eval/predict)."""
    if len(idx_list) == 0:
        return -1
    if sampling == "first" or len(idx_list) == 1:
        return idx_list[0]
    return random.choice(idx_list)


class ImageTabularDataset(Dataset):
    """Image + tabular dataset handling ONE or MANY images per row.

    Images come from the auto-detected column (``img_files`` if present, else
    ``image_name``), parsed on ``@`` -- a single path is just a 1-element list,
    so single- and multi-image data use the exact same class. One image is
    sampled per access (random at train, deterministic at eval). Target-agnostic.

    __getitem__ -> (image, feature, mask_special, mask, targets)
    """

    def __init__(
        self, data_frame, preprocessor: TabularPreprocessor, dir_image_path,
        aug=None, cpm_aug: float = 0.5, unif_aug_p: float = 0.5, unif_aug_ratio: float = 0.2,
        image_col: str | None = None, image_sampling: str = "random",
    ):
        self.data_frame = data_frame
        self.features, self.mask, self.valid_mask = load_features(data_frame, preprocessor)
        self.targets = load_targets(data_frame, preprocessor)

        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.cpm = copy_paste_masks(self.mask) if cpm_aug > 0.0 else None

        unique_paths, self.per_row_idx, _ = build_image_index(data_frame, image_col)
        self.cached_images = cache_image_paths(unique_paths, dir_image_path)
        self.aug = aug
        self.image_sampling = image_sampling

    def __len__(self) -> int:
        return len(self.data_frame)

    def _get_image(self, idx: int):
        img_id = _pick(self.per_row_idx[idx], self.image_sampling)
        image = self.cached_images[img_id].clone()
        return self.aug(image) if self.aug is not None else image

    def __getitem__(self, idx: int):
        mask = self.mask[idx]
        mask_special = augment_mask(
            mask, self.valid_mask[idx], self.cpm,
            self.cpm_aug, self.unif_aug_p, self.unif_aug_ratio,
        )
        return self._get_image(idx), self.features[idx], mask_special, mask, \
            index_targets(self.targets, idx)


class PredictImageTabularDataset(Dataset):
    """Prediction counterpart (no targets).

    Unlike training (which samples ONE image per row), prediction **explodes**
    the rows: one dataset item per (row, image) pair -- same tabular features,
    one image each. ``aggregate_index[i]`` gives the original row position of
    item ``i`` so the per-image imputations can be re-unified afterwards
    (see ``_aggregate_over_images`` in predict_utils). This lets us run MC-dropout
    inference on EVERY image of a row and pool the results, instead of betting on
    a single random image.

    A row with no image still yields exactly one item (blank image) so every row
    stays represented and row alignment is preserved.

    __getitem__ -> (image, feature, mask)
    """

    def __init__(self, data_frame, preprocessor: TabularPreprocessor, dir_image_path,
                 aug=None, image_col: str | None = None, explode: bool = True):
        self.data_frame = data_frame
        # features / mask stay PER-ROW; items index into them via item_row
        self.features, self.mask, _ = load_features(data_frame, preprocessor)
        unique_paths, per_row_idx, _ = build_image_index(data_frame, image_col)
        self.cached_images = cache_image_paths(unique_paths, dir_image_path)
        self.aug = aug
        self.explode = explode

        item_row, item_img = [], []
        if explode:
            # one item per (row, image); rows without image -> one item, img -1
            for r, ids in enumerate(per_row_idx):
                if len(ids) == 0:
                    item_row.append(r); item_img.append(-1)
                else:
                    for g in ids:
                        item_row.append(r); item_img.append(g)
        else:
            # one item per ROW (first image); used by the conditional imputer
            for r, ids in enumerate(per_row_idx):
                item_row.append(r); item_img.append(ids[0] if len(ids) else -1)

        self.item_row = np.asarray(item_row, dtype=np.int64)
        self.item_img = np.asarray(item_img, dtype=np.int64)
        # aggregate_index is only meaningful (and read by the marginal imputer) when exploded
        self.aggregate_index = self.item_row if explode else None

        self._blank = torch.zeros_like(self.cached_images[0]) if len(self.cached_images) else None

    def __len__(self) -> int:
        return len(self.item_row)

    def _get_image(self, g: int):
        if g < 0:
            return self._blank.clone()
        image = self.cached_images[g].clone()
        return self.aug(image) if self.aug is not None else image

    def __getitem__(self, idx: int):
        r = int(self.item_row[idx])
        return self._get_image(int(self.item_img[idx])), self.features[r], self.mask[r]


class ImageTabularDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        preprocessor_path: str = "preprocessor.pkl",
        batch_size: int = 32,
        num_workers: int = 8,
        cpm_aug: float = 0.5,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        aug_img_train=None,
        aug_img_val=None,
        image_col: str | None = None,
        categorical_cols=None,
    ):
        super().__init__()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.preprocessor_path = preprocessor_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.image_col = image_col
        self.categorical_cols = categorical_cols

        self.preprocessor: TabularPreprocessor | None = None
        self.field_lengths_tabular: list[int] | None = None
        self.target_info = None  # OrderedDict {y_name: n_classes}

    def _compute_target_info(self):
        self.target_info = self.preprocessor.target_info

    
    def _fit_preprocessor(self, train_df, full_df):
        self.preprocessor = TabularPreprocessor(categorical_cols=self.categorical_cols).fit(train_df)
        self.preprocessor.fit_targets(full_df)            # couverture complète des classes y_
        self.preprocessor.save(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    def _load_preprocessor(self):
        self.preprocessor = TabularPreprocessor.load(self.preprocessor_path)
        self.field_lengths_tabular = self.preprocessor.field_lengths_tabular
        self.target_info = self.preprocessor.target_info

    def setup_preprocessing(self):
        full_df = pd.read_csv(self.data_frame_path)
        train_df, val_df = load_tabular_data(self.data_frame_path)
        self._fit_preprocessor(train_df, full_df)
        return train_df, val_df
        
    def setup(self, stage: str | None = None):
        common = dict(
            dir_image_path=self.dir_image_path, cpm_aug=self.cpm_aug,
            unif_aug_p=self.unif_aug_p, unif_aug_ratio=self.unif_aug_ratio,
            image_col=self.image_col,
        )

        if stage == "fit":
            train_df,val_df =self.setup_preprocessing()

            self.train_dataset = ImageTabularDataset(
                train_df, self.preprocessor, aug=self.aug_img_train, image_sampling="random", **common)
            self.val_dataset = ImageTabularDataset(
                val_df, self.preprocessor, aug=self.aug_img_val, image_sampling="first", **common)

        elif stage == "validate":
            self._load_preprocessor()
            _, val_df = load_tabular_data(self.data_frame_path)
            self.val_dataset = ImageTabularDataset(
                val_df, self.preprocessor, aug=self.aug_img_val, image_sampling="first", **common)

        elif stage == "predict":
            self._load_preprocessor()
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictImageTabularDataset(
                df, self.preprocessor, self.dir_image_path, aug=self.aug_img_val, image_col=self.image_col)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, persistent_workers=True, drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, persistent_workers=True,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, persistent_workers=True,
        )