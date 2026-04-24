import lightning as L
import torch
import os
from tqdm.auto import tqdm
from src.dataset.tabular_dataset import load_tabular_data
from torchvision.transforms import Compose, Resize, ToTensor


class NoTaxa_ImageDataset(torch.utils.data.Dataset):
    def __init__(self, data_frame, dir_image_path, n_features, stage, augment=None):

        self.data_frame = data_frame
        features = self.data_frame.iloc[:, :n_features].values
        self.features = torch.tensor(features, dtype=torch.float32)
        self.valid_mask = ~torch.isnan(self.features)

        self.dir_image_path = dir_image_path

        # Cache images into memory
        print("Caching images into memory...")
        
        self.cached_images = torch.zeros(len(self.data_frame), 3, 256, 256)

        for idx in tqdm(range(len(self.data_frame))):
            img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
            img_path = os.path.join(self.dir_image_path, img_name)
            image = torch.load(img_path)
            self.cached_images[idx, ...] = image
        print("Caching completed.")

        self.augment = augment

    

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """

        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        
        return  image, self.features[idx].clone(), self.valid_mask[idx].clone()

class OnlyTaxa_ImageDataset(torch.utils.data.Dataset):

    def __init__(self, dataframe,dir_image_path, stage, augment=None):

        self.dir_image_path = dir_image_path

        self.data_frame = dataframe
        order_idx = self.data_frame["order_idx"].values
        family_idx = self.data_frame["family_idx"].values
        genus_idx = self.data_frame["genus_idx"].values


        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)

        # Cache images into memory
        print("Caching images into memory...")
        
        self.cached_images = torch.zeros(len(self.data_frame), 3, 256, 256)

        for idx in tqdm(range(len(self.data_frame))):
            img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
            img_path = os.path.join(self.dir_image_path, img_name)
            image = torch.load(img_path)
            self.cached_images[idx, ...] = image
        print("Caching completed.")

        self.augment = augment

    

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            tabular_feature: (num_features,) float32
            image: (3, H, W) float32
            mask_special: (num_features,) bool   -> for embedding replacement (missing OR augment)
            mask: (num_features,) bool           -> attention mask (true missing only)
            target_classification: (3,) long     -> order, family, genus
        """

        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        
        return  image, self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]

class WithTaxa_ImageDataset(NoTaxa_ImageDataset):
    def __init__(self, **kwargs):

        order_idx = self.data_frame["order_idx"].values
        family_idx = self.data_frame["family_idx"].values
        genus_idx = self.data_frame["genus_idx"].values


        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)
    

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        return  (*super().__getitem__(idx), self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx])
    

class ImageDatamodule(L.LightningDataModule):
    def __init__(
        self,
        data_frame_path: str,
        dir_image_path: str,
        aug_img_train = None,
        aug_img_val = None,
        batch_size: int = 32,
        num_workers: int = 8,
        n_features: int = 30,
        with_taxonomy=False,
        with_trait=False,
    ):
        super().__init__()
        # self.save_hyperparameters()
        self.data_frame_path = data_frame_path
        self.dir_image_path = dir_image_path
        self.aug_img_train = aug_img_train
        self.aug_img_val = aug_img_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_features = n_features
        self.with_taxonomy = with_taxonomy
        self.with_trait = with_trait

    def setup(self, stage: str | None = None):
        dataframe_train, dataframe_val = load_tabular_data(self.data_frame_path)
        
        if self.with_trait:

            DatasetCls = WithTaxa_ImageDataset if self.with_taxonomy else NoTaxa_ImageDataset

            self.train_dataset = DatasetCls(dataframe_train, self.dir_image_path, stage='train', augment=self.aug_img_train, n_features=self.n_features)
            self.val_dataset = DatasetCls(dataframe_val, self.dir_image_path, stage='val', augment=self.aug_img_val, n_features=self.n_features)

        else : 
             
            self.train_dataset = OnlyTaxa_ImageDataset(dataframe_train, self.dir_image_path, stage='train', augment=self.aug_img_train)
            self.val_dataset = OnlyTaxa_ImageDataset(dataframe_val, self.dir_image_path, stage='val', augment=self.aug_img_val)
        

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True,
            # drop_last=True,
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




def save_preprocess_image(img_dir_path, img_dir_out):
    augment = Compose([
        Resize((256, 256)),
        ToTensor(),
        # Normalize(mean=(0.485, 0.456, 0.406),
        #         std=(0.229, 0.224, 0.225)),mais bon j'ai li
    ])

    import PIL
    PIL.Image.MAX_IMAGE_PIXELS = None

    from tqdm.auto import tqdm
    
    os.makedirs(img_dir_out, exist_ok=True)

    for sub_folder in tqdm(os.listdir(img_dir_path)):
        os.makedirs(os.path.join(img_dir_out, sub_folder), exist_ok=True)
        image_names = os.listdir(os.path.join(img_dir_path,sub_folder))


        for img_name in tqdm(image_names):
            img_name_pt = img_name.replace('.png', '.pt')

            if not os.path.exists(os.path.join(img_dir_out, sub_folder,  img_name_pt)):
                    
                image = PIL.Image.open(os.path.join(img_dir_path, sub_folder, img_name)).convert("RGB")
                if augment is not None:
                    image = augment(image)

                

                torch.save(image, os.path.join(img_dir_out,sub_folder,  img_name_pt))

if __name__ == "__main__":
    
    img_dir_path = r"raw\phenofish_imports\larve\new_imports\images_png\Final image database - Renamed"
    img_dir_out = r"datasets\larve\img_pt\Final image database - Renamed"

    save_preprocess_image(img_dir_path, img_dir_out)