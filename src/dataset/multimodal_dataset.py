import lightning as L
import torch
import pandas as pd
import os
from tqdm.auto import tqdm
import ast
import random

def parse_list(x):
        
    if pd.isna(x):
        return []
    return x.split('@')
    
    

class MultiImage_Tabular_Dataset(torch.utils.data.Dataset):

    def __init__(self, data_frame_path, dir_image_path, n_features=46, augment=None, stage='train', copy_past_mask_augmentation: float = 1, seed = 6):

        data_frame = pd.read_csv(data_frame_path)

        if stage in ['train', 'val']:
            data_frame = data_frame[data_frame['split'] == stage].reset_index(drop=True)
    
        self.data_frame = data_frame
        
        features = self.data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.cpm_augment = copy_past_mask_augmentation

        if self.cpm_augment > 0.0:
            self.cpm = self.copy_mask()

        # self.mask_choose = torch.empty_like(self.features, dtype=torch.bool)
        # self.mask_nan = torch.empty_like(self.features, dtype=torch.bool)
        # self.features_save = torch.empty_like(self.features)
        
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)

        self.base_seed = seed

        path_to_id = {}
        unique_img_files = []
        self.dataset_img_idx = []
        for s in self.data_frame['img_files'].tolist() :
            list_img = parse_list(s)
            img_idx = []
            
            for p in list_img:
                if p not in path_to_id:
                    path_to_id[p]= len(unique_img_files)
                    unique_img_files.append(p)
                
                img_idx.append(path_to_id[p])
            self.dataset_img_idx.append(img_idx)
        
     

        # Cache images into memory
        print("Caching images into memory...")

        if os.path.exists(os.path.join(dirname_image, f'cached_multi_{stage}.pt')):
            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
        
        else : 
            self.cached_images = torch.zeros(len(unique_img_files), 3, 256, 256)
            for idx,f in enumerate(unique_img_files):
                img_path = os.path.join(self.dir_image_path, f.replace('.png', '.pt'))
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_{stage}.pt'))


        # # Cache images into memory
        # print("Caching images into memory...")
        # if os.path.exists(os.path.join(dirname_image, f'cached_multi_{stage}.pt')):

        #     self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
        #     print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))

        # else:
        #     self.cached_images = torch.zeros(len(self.data_frame), 3, 256, 256)

        #     for idx in tqdm(range(len(self.data_frame))):
        #         img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
        #         img_path = os.path.join(self.dir_image_path, img_name)
        #         image = torch.load(img_path)
        #         self.cached_images[idx, ...] = image
        #     print("Caching completed.")
        #     print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
        #     torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_{stage}.pt'))


        self.augment = augment

        # self.targets_lengthlog10 = data_frame["body_length_log10"].values
        order_idx = data_frame["order_idx"].values
        family_idx = data_frame["family_idx"].values
        genus_idx = data_frame["genus_idx"].values
        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)
    
    def set_seed(self, seed: int):
        self.base_seed = seed
        

    def copy_mask(self):
        return torch.unique(torch.isnan(self.features), dim=0)
    
    # def save_mask_choose(self, filepath: str):
    #     torch.save({"mask_special": self.mask_choose, "mask_nan": self.mask_nan, "features_save": self.features_save}, filepath)

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = torch.isnan(feature)


        # g = torch.Generator()
        # g.manual_seed(self.base_seed + idx)

        random_augment = torch.rand(1).item() # , generator=g
        if random_augment < self.cpm_augment:
            # sample a "copy-paste" missingness pattern
            mask_augment = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()] #, generator=g
            mask_special = mask | mask_augment
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing
       
        # self.mask_choose[idx] = mask_special
        # self.mask_nan[idx] = mask
        # self.featuresrandom_save[idx] = feature

        img_idx = self.dataset_img_idx[idx]
        
        id_img = random.choice(img_idx)
        
        image = self.cached_images[id_img].clone()
        image = self.augment(image)
    
        return  image, feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]
    

class ImageTabularDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, dir_image_path, n_features=46, augment=None, stage='train', copy_past_mask_augmentation: float = 1, seed = 6):

        data_frame = pd.read_csv(csv_file)

        if stage in ['train', 'val']:
            data_frame = data_frame[data_frame['split'] == stage].reset_index(drop=True)
    
        self.data_frame = data_frame
        
        features = self.data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.cpm_augment = copy_past_mask_augmentation

        if self.cpm_augment > 0.0:
            self.cpm = self.copy_mask()

        # self.mask_choose = torch.empty_like(self.features, dtype=torch.bool)
        # self.mask_nan = torch.empty_like(self.features, dtype=torch.bool)
        # self.features_save = torch.empty_like(self.features)
        
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)

        self.base_seed = seed

        # Cache images into memory
        print("Caching images into memory...")
        if os.path.exists(os.path.join(dirname_image, f'cached_multi_{stage}.pt')):

            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
        else:
            self.cached_images = torch.zeros(len(self.data_frame), 3, 256, 256)

            for idx in tqdm(range(len(self.data_frame))):
                img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
                img_path = os.path.join(self.dir_image_path, img_name)
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            print("Caching completed.")
            print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_{stage}.pt'))


        self.augment = augment

        # self.targets_lengthlog10 = data_frame["body_length_log10"].values
        order_idx = data_frame["order_idx"].values
        family_idx = data_frame["family_idx"].values
        genus_idx = data_frame["genus_idx"].values

        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)
    
    def set_seed(self, seed: int):
        self.base_seed = seed
        

    def copy_mask(self):
        return torch.unique(torch.isnan(self.features), dim=0)
    
    # def save_mask_choose(self, filepath: str):
    #     torch.save({"mask_special": self.mask_choose, "mask_nan": self.mask_nan, "features_save": self.features_save}, filepath)

    

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = torch.isnan(feature)


        # g = torch.Generator()
        # g.manual_seed(self.base_seed + idx)

        random_augment = torch.rand(1).item() # , generator=g
        if random_augment < self.cpm_augment:
            # sample a "copy-paste" missingness pattern
            mask_augment = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()] #, generator=g
            mask_special = mask | mask_augment
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing

        # self.mask_choose[idx] = mask_special
        # self.mask_nan[idx] = mask
        # self.features_save[idx] = feature

        # assert feature[mask_special & ~mask].isnan().any() == False, "mask_special should cover all true missing values."

        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)

        return  image, feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]



class ImageTabularDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        augment_train = None,
        augment_val = None,
        batch_size: int = 32,
        num_workers: int = 8,
        copy_past_mask_augmentation: float = 1,
        n_features: int = 46,
        multi_img_per_line = False
    ):
        super().__init__()
        # self.save_hyperparameters()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.augment_train = augment_train
        self.augment_val = augment_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.copy_past_mask_augmentation = copy_past_mask_augmentation
        self.n_features = n_features
        self.mumulti_img_per_line = multi_img_per_line

    def setup(self, stage: str | None = None):
        
        if self.mumulti_img_per_line:

            self.train_dataset = MultiImage_Tabular_Dataset(self.data_frame_path, self.dir_image_path, copy_past_mask_augmentation=self.copy_past_mask_augmentation, stage='train', augment=self.augment_train, n_features=self.n_features)
            self.val_dataset = MultiImage_Tabular_Dataset(self.data_frame_path, self.dir_image_path, copy_past_mask_augmentation=self.copy_past_mask_augmentation, stage='val', augment=self.augment_val, n_features=self.n_features)
        else : 
            self.train_dataset = ImageTabularDataset(self.data_frame_path, self.dir_image_path, copy_past_mask_augmentation=self.copy_past_mask_augmentation, stage='train', augment=self.augment_train, n_features=self.n_features)
            self.val_dataset = ImageTabularDataset(self.data_frame_path, self.dir_image_path, copy_past_mask_augmentation=self.copy_past_mask_augmentation, stage='val', augment=self.augment_val, n_features=self.n_features)
        
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True,
            drop_last=True,
           # pin_memory=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,   
        )
    
if __name__ == "__main__":

    csv_path = "datasets/dataset_multimodal_v1/dataset_traits_selected__3_zscore.csv"
    dir_image_path = "datasets/dataset_multimodal_v1/preprocess_fishmorph_1_2"

    datamodule = ImageTabularDatamodule(
        csv_file=csv_path,
        dir_image_path=dir_image_path,
        batch_size=16,
        copy_past_mask_augmentation=0.5,
    )

    datamodule.setup()



