import os
import lightning as L
import torch
import pandas as pd
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm

class Classif_Reg_Dataset(torch.utils.data.Dataset):

    def __init__(self, labels_data, dir_image_path, augment=None, use_cache=True, stage='train'):
        
        self.metadata = pd.read_csv(labels_data)
        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(dir_image_path)
        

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

        self.order_labels = torch.Tensor(self.metadata["order_idx"].values).long()
        self.family_labels = torch.Tensor(self.metadata["family_idx"].values).long()
        self.genus_labels = torch.Tensor(self.metadata["genus_idx"].values).long()

        self.labels_regression = torch.Tensor(self.metadata["body_length_log10"].values)


    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        
        if hasattr(self, 'cached_images'):
            image = self.cached_images[idx]
        else:
            img_name = self.metadata.iloc[idx]["image_name"]
            img_path = os.path.join(self.dir_image_path, img_name)
            # image = torch.load(img_path)
            img = Image.open(img_path).convert("RGB")
            image = transforms.ToTensor()(img)

        if self.augment:
            image = self.augment(image)

        
        label_reg = self.labels_regression[idx]

        assert torch.isfinite(image).all(), f"Bad image at index {idx}"

        labels_cls = {
            "order": self.order_labels[idx],
            "family": self.family_labels[idx],
            "genus": self.genus_labels[idx],
        }

        return image, labels_cls, label_reg



class Basic_Datamodule(L.LightningDataModule):
    def __init__(self, train_csv, val_csv, dir_image_path, batch_size: int = 32, num_workers: int = 4, augment=None, use_cache=True):
        super().__init__()
        
        
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augment = augment
        self.use_cache = use_cache
        self.train_csv = train_csv
        self.val_csv = val_csv
        self.dir_image_path = dir_image_path

    def setup(self, stage=None):

        self.train_dataset = Classif_Reg_Dataset(
            labels_data=self.train_csv,
            dir_image_path=self.dir_image_path,
            augment=None,  #self.augment,
            use_cache=self.use_cache,
            stage='train'
        )

        self.val_dataset = Classif_Reg_Dataset(
            labels_data=self.val_csv,
            dir_image_path=self.dir_image_path,
            augment=  None, #self.augment,
            use_cache=self.use_cache,
            stage='val'
        )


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

    # test dataset
    dataset = Basic_Datamodule(
        train_csv="datasets/v0_fishmorph_1_2_bodylenght_things/train.csv",
        val_csv="datasets/v0_fishmorph_1_2_bodylenght_things/val.csv",
        dir_image_path="datasets/v0_fishmorph_1_2_bodylenght_things/preprocess_fishmorph_1_2",
        augment=None,
        use_cache=True
    )
    dataset.setup()
    train_loader = dataset.train_dataloader()
    for batch in train_loader:
        images, labels_cls, labels_reg = batch
        print(images.shape, labels_cls, labels_reg)
        break

