import lightning as L
import torch
import pandas as pd
import os
from tqdm.auto import tqdm
import ast
import random
from torch.utils.data import DataLoader, Dataset
from src.dataset.tabular_dataset import load_tabular_data

def parse_list(x):
        
    if pd.isna(x):
        return []
    return x.split('@')
    

class MultiImage_Tabular_Dataset(Dataset):

    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None, stage='train', cpm_aug: float = 1, seed = 6):

        features = data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask = torch.isnan(self.features)
        self.cpm_aug = cpm_aug

        if self.cpm_aug > 0.0:
            self.cpm = self.copy_mask()
        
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
            # print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            # torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_{stage}.pt'))


        self.aug = aug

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
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR aug)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = self.mask[idx] 


        # g = torch.Generator()
        # g.manual_seed(self.base_seed + idx)

        random_aug = torch.rand(1).item() # , generator=g
        if random_aug < self.cpm_aug:
            # sample a "copy-paste" missingness pattern
            mask_aug = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()] #, generator=g
            mask_special = mask | mask_aug
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing
       
        # self.mask_choose[idx] = mask_special
        # self.mask_nan[idx] = mask
        # self.featuresrandom_save[idx] = feature

        img_idx = self.dataset_img_idx[idx]
        
        id_img = random.choice(img_idx)
        
        image = self.cached_images[id_img].clone()
        image = self.aug(image)
    
        return  image, feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]


class PredictMultiImage_Tabular_Dataset(Dataset):

    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None):

        self.data_frame = data_frame
        features = data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask= torch.isnan(self.features)

        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)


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

        if os.path.exists(os.path.join(dirname_image, f'cached_multi_pred.pt')):
            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_pred.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_pred.pt'))
        
        else : 
            self.cached_images = torch.zeros(len(unique_img_files), 3, 256, 256)
            for idx,f in enumerate(unique_img_files):
                img_path = os.path.join(self.dir_image_path, f.replace('.png', '.pt'))
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            # print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_pred.pt'))
            # torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_pred.pt'))

        self.aug = aug

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR aug)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = self.mask[idx]  

        img_idx = self.dataset_img_idx[idx]
        
        id_img = random.choice(img_idx)
        
        image = self.cached_images[id_img].clone()
        image = self.aug(image)
    
        return  image, feature,  mask
    

class ImageTabularDataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None, stage='train', cpm_aug: float = 1, seed = 6):

        features = data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask = torch.isnan(self.features)
        self.data_frame = data_frame

        self.cpm_aug = cpm_aug

        if self.cpm_aug > 0.0:
            self.cpm = self.copy_mask()

        
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)

        self.base_seed = seed

        # Cache images into memory
        print("Caching images into memory...")
        if os.path.exists(os.path.join(dirname_image, f'cached_multi_{stage}.pt')):

            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
        else:
            self.cached_images = torch.zeros(len(data_frame), 3, 256, 256)

            for idx in tqdm(range(len(data_frame))):
                img_name = data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
                img_path = os.path.join(self.dir_image_path, img_name)
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            print("Caching completed.")
            # print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_{stage}.pt'))
            # torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_{stage}.pt'))


        self.aug = aug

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
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR aug)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """
        feature = self.features[idx]  
        mask = self.mask[idx]


        # g = torch.Generator()
        # g.manual_seed(self.base_seed + idx)

        random_aug = torch.rand(1).item() # , generator=g
        if random_aug < self.cpm_aug:
            # sample a "copy-paste" missingness pattern
            mask_aug = self.cpm[torch.randint(0, self.cpm.size(0), (1,)).item()] #, generator=g
            mask_special = mask | mask_aug
        else:
            # still want missing values to be represented by mask token
            mask_special = mask.clone()                   # only true missing

        # self.mask_choose[idx] = mask_special
        # self.mask_nan[idx] = mask
        # self.features_save[idx] = feature

        # assert feature[mask_special & ~mask].isnan().any() == False, "mask_special should cover all true missing values."

        image = self.cached_images[idx].clone()
        if self.aug is not None:
            image = self.aug(image)

        return  image, feature, mask_special, mask, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]



class NoTaxa_ImageTabularDataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None, stage='train',unif_aug_p:float =0.5, unif_aug_ratio:float=0.2, cpm_aug: float = 0.5, seed = 6):
        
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

        self.dir_image_path = dir_image_path

        self.base_seed = seed
    
        self.cached_images = torch.zeros(len(data_frame), 3, 256, 256)

        for idx in tqdm(range(len(data_frame))):
            img_name = data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
            img_path = os.path.join(self.dir_image_path, img_name)
            image = torch.load(img_path)
            self.cached_images[idx, ...] = image
        print("Caching completed.")

        self.aug = aug

    def copy_mask(self):
        return torch.unique(torch.isnan(self.features), dim=0)

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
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
       
        image = self.cached_images[idx].clone()
        if self.aug is not None:
            image = self.aug(image)

        return  image, feature, mask_special, mask



class PredictImageTabularDataset(Dataset):
    def __init__(self, data_frame, dir_image_path, n_features=46, aug=None):

        self.data_frame = data_frame
        features = data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask= torch.isnan(self.features)
        
        
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)


        # Cache images into memory
        print("Caching images into memory...")
        if os.path.exists(os.path.join(dirname_image, f'cached_multi_pred.pt')):

            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_multi_pred.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_multi_pred.pt'))
        else:
            self.cached_images = torch.zeros(len(data_frame), 3, 256, 256)

            for idx in tqdm(range(len(self.data_frame))):
                img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
                img_path = os.path.join(self.dir_image_path, img_name)
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            print("Caching completed.")
            # print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_multi_pred.pt'))
            # torch.save(self.cached_images, os.path.join(dirname_image, f'cached_multi_pred.pt'))


        self.aug = aug

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            image: (3, H, W) float32
            tabular_feature: (num_features,) float32
            mask: (num_features,) bool           -> attention mask (true missing only)
            
        """
        feature = self.features[idx]  
        mask = self.mask[idx]

        image = self.cached_images[idx].clone()
        if self.aug is not None:
            image = self.aug(image)

        return  image, feature, mask



class ImageTabularDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        batch_size: int = 32,
        num_workers: int = 8,
        cpm_aug: float = 0.5,
        unif_aug_p: float = 0.5,
        unif_aug_ratio: float = 0.2,
        aug_img_train = None,
        aug_img_val = None,
        n_features: int = 46,
        multi_img_per_line = False,
        with_taxonomy = True
    ):
        super().__init__()
        # self.save_hyperparameters()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cpm_aug = cpm_aug
        self.unif_aug_p = unif_aug_p
        self.unif_aug_ratio = unif_aug_ratio
        self.n_features = n_features
        self.multi_img_per_line = multi_img_per_line
        self.with_taxonomy = with_taxonomy


    def setup(self, stage: str | None = None):
        common = dict(dir_image_path=self.dir_image_path, n_features=self.n_features)

        if self.with_taxonomy :

            DatasetCls = MultiImage_Tabular_Dataset if self.multi_img_per_line else ImageTabularDataset
            train_val_common = dict(**common, cpm_aug=self.cpm_aug,)
        
        else: 
            DatasetCls = NoTaxa_ImageTabularDataset
            train_val_common = dict(**common, cpm_aug=self.cpm_aug,unif_aug_p=self.unif_aug_p, unif_aug_ratio=self.unif_aug_ratio)
        
        PredictCls = PredictMultiImage_Tabular_Dataset if self.multi_img_per_line else PredictImageTabularDataset


        if stage in ("fit", "validate"):
            if stage == "fit":
                df_train, df_val = load_tabular_data(self.data_frame_path)
                self.train_dataset = DatasetCls(df_train, **train_val_common, stage="train", aug=self.aug_img_train)
            else:
                _, df_val = load_tabular_data(self.data_frame_path)
            self.val_dataset = DatasetCls(df_val, **train_val_common, stage="val", aug=self.aug_img_val)

        elif stage == "predict":
            df = pd.read_csv(self.data_frame_path)
            self.predict_dataset = PredictCls(df, **common, aug=self.aug_img_val)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True,
            drop_last=True,
           # pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,   
        )
    
    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,   
        )
    


