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
    cache_images,
)


class ImageDataset(Dataset):
    """Image-only dataset (features used as side information / targets).
    Target-agnostic.

    __getitem__ -> (image, feature, valid_mask, targets)
    """

    def __init__(self, data_frame, preprocessor: TabularPreprocessor, dir_image_path, augment=None):
        self.data_frame = data_frame
        self.features, _, self.valid_mask = load_features(data_frame, preprocessor)
        self.targets = load_targets(data_frame, preprocessor)
        self.cached_images = cache_images(data_frame, dir_image_path)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        return image, self.features[idx], self.valid_mask[idx], index_targets(self.targets, idx)


class PredictImageDataset(Dataset):
    def __init__(self, data_frame, preprocessor: TabularPreprocessor, dir_image_path, augment=None):
        self.data_frame = data_frame
        self.features, self.mask, _ = load_features(data_frame, preprocessor)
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
        preprocessor_path: str = "preprocessor.pkl",
        aug_img_train=None,
        aug_img_val=None,
        batch_size: int = 32,
        num_workers: int = 8,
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


    def setup_preprocessing(self):
        full_df = pd.read_csv(self.data_frame_path)
        train_df, val_df = load_tabular_data(self.data_frame_path)
        self._fit_preprocessor(train_df, full_df)
        return train_df, val_df
    
    def setup(self, stage: str | None = None):
        common = dict(dir_image_path=self.dir_image_path)

        if stage == "fit":
            train_df,val_df =self.setup_preprocessing()
            self.train_dataset = ImageDataset(train_df, self.preprocessor, augment=self.aug_img_train, **common)
            self.val_dataset = ImageDataset(val_df, self.preprocessor, augment=self.aug_img_val, **common)

        elif stage == "validate":
            self._load_preprocessor()
            _, val_df = load_tabular_data(self.data_frame_path)
            self.val_dataset = ImageDataset(val_df, self.preprocessor, augment=self.aug_img_val, **common)

        elif stage == "predict":
            self._load_preprocessor()
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictImageDataset(df, self.preprocessor, augment=self.aug_img_val, **common)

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