import lightning as L
import torch
import pandas as pd
import os
from tqdm.auto import tqdm

X_columns = ["diet_troph","age_mat_min","length_mat_min","body_length_common","total_weight",
             "min_caudalpeduncle_width","max_fish_width","lower_jaw_length","mouth_width",
             "min_caudalpeduncle_depth","max_body_depth","head_depth","standard_length",
             "food_troph","growth_rate","rel_max_length","pectoral_fin_size","caudal_ped_ratio",
             "body_length_unspecified","pectoral_fin_vert_pos","length_weight_coef_a",
             "length_weight_coef_b","trophic","body_length_total_max","body_length_standard_max",
             "oral_gape_pos","vertical_eye_pos","rel_eye_size","head_body_ratio","body_elongation"]

excluded_columns = ['image_name','split','body_length','body_length_log10',]
Y_column = ['order_idx','family_idx','genus_idx'] 

def load_tabular_data(csv_file: str) -> tuple[pd.DataFrame, pd.DataFrame]:

    data = pd.read_csv(csv_file)

    train = data[data['split'] == 'train']
    val = data[data['split'] == 'val']

    return train, val

class ImageTabularDataset(torch.utils.data.Dataset):
    def __init__(self, data_frame_path, dir_image_path, augment=None, use_cache=True, stage='train', copy_past_mask_augmentation: float = 0.0):
        data_frame = pd.read_csv(data_frame_path)
    
        assert all(col in data_frame.columns for col in X_columns), "Some feature columns are missing in the DataFrame."
        assert len(excluded_columns + Y_column) + len(X_columns) == len(data_frame.columns), "DataFrame contains unexpected columns."

        self.data_frame = data_frame[data_frame['split'] == stage].reset_index(drop=True)
    

        features = self.data_frame[X_columns].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.cpm_augment = copy_past_mask_augmentation

        if self.cpm_augment > 0.0:
            self.cpm = self.copy_mask()
        
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)
        

        if use_cache:
            print("Caching images into memory...")
            if os.path.exists(os.path.join(dirname_image, f'cached_images_preprocess_fish_morph1_2_{stage}.pt')):
                self.cached_images = torch.load(os.path.join(dirname_image, f'cached_images_preprocess_fish_morph1_2_{stage}.pt'))
                print("Loaded cached images from disk.")
            else:
                self.cached_images = torch.zeros(len(self.metadata), 3, 224, 224)

                for idx in tqdm(range(len(self.metadata))):
                    img_name = self.metadata.iloc[idx]["image_name"].replace('.png', '.pt')
                    img_path = os.path.join(self.dir_image_path, img_name)
                    image = torch.load(img_path)
                    self.cached_images[idx, ...] = image
                print("Caching completed.")
                torch.save(self.cached_images, os.path.join(dirname_image, f'cached_images_preprocess_fish_morph1_2_{stage}.pt'))

        self.augment = augment

        # self.targets_lengthlog10 = data_frame["body_length_log10"].values
        order_idx = data_frame["order_idx"].values
        family_idx = data_frame["family_idx"].values
        genus_idx = data_frame["genus_idx"].values

        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)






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


        random_augment = torch.rand(1).item()
        if random_augment < self.cpm_augment:
            # sample a "copy-paste" missingness pattern
            mask_augment = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()]
            mask_special = mask | mask_augment
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing

        

        assert (mask_special | ~torch.isnan(feature)).all(), (
            "mask_special ne couvre pas tous les NaN de feature"
        )
        return feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]
        


class Tabular_Datamodule(L.LightningDataModule):
    def __init__(
        self,
        csv_file: str,
        batch_size: int = 32,
        num_workers: int = 4,
        copy_past_mask_augmentation: float = 0.0,
    ):
        super().__init__()
        self.csv_file = csv_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.copy_past_mask_augmentation = copy_past_mask_augmentation


    def setup(self, stage: str | None = None):
        train_df, val_df = load_tabular_data(self.csv_file)
        self.train_dataset = TabularDataset(train_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation)
        self.val_dataset = TabularDataset(val_df, copy_past_mask_augmentation=self.copy_past_mask_augmentation)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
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

