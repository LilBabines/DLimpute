import lightning as L
import torch
import pandas as pd
import ast
import os
from tqdm.auto import tqdm

from torchvision.transforms import Compose, Resize, ToTensor

X_columns = ["diet_troph","age_mat_min","length_mat_min","body_length_common","total_weight",
             "min_caudalpeduncle_width","max_fish_width","lower_jaw_length","mouth_width",
             "min_caudalpeduncle_depth","max_body_depth","head_depth","standard_length",
             "food_troph","growth_rate","rel_max_length","pectoral_fin_size","caudal_ped_ratio",
             "body_length_unspecified","pectoral_fin_vert_pos","length_weight_coef_a",
             "length_weight_coef_b","trophic","body_length_total_max","body_length_standard_max",
             "oral_gape_pos","vertical_eye_pos","rel_eye_size","head_body_ratio","body_elongation"]

excluded_columns = ['image_name','split','body_length','body_length_log10',]
Y_column = ['order_idx','family_idx','genus_idx'] 

class ImageTabularDataset(torch.utils.data.Dataset):
    def __init__(self, data_frame_path, dir_image_path, n_features, stage, augment=None, seed = 6):

        # data_frame = pd.read_csv(data_frame_path)

        # if stage in ['train', 'val']:
        #     self.data_frame = data_frame[data_frame['split'] == stage].reset_index(drop=True)
    
        
        # features = self.data_frame.iloc[:, :n_features].values
        # self.features = torch.tensor(features, dtype=torch.float32)

        # self.dir_image_path = dir_image_path
        # dirname_image = os.path.dirname(self.dir_image_path)
        # self.base_seed = seed

        # self.cached_images = torch.zeros_like(torch.empty(len(self.data_frame), 3, 256, 256))
        # print("Caching images into memory...")

        # if os.path.exists(os.path.join(dirname_image, f'cached_{stage}.pt')):
        # # if False:
        #     self.cached_images = torch.load(os.path.join(dirname_image, f'cached_{stage}.pt'))
        #     print("Loaded cached images from disk.")
        
        # else :


        #     for idx, row in tqdm(self.data_frame.iterrows(), total=len(self.data_frame)):
        #         img_path = row['PATH_FILE']
        #         img_name = img_path.replace('.png', '.pt')
        #         img_full_path = os.path.join(self.dir_image_path, img_name)
        #         image = torch.load(img_full_path)
        #         self.cached_images[idx] = image
                    
        #     print("Caching completed.")
        #     print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_{stage}.pt'))
        #     torch.save(self.cached_images, os.path.join(dirname_image, f'cached_{stage}.pt'))

        # self.augment = augment

        # # self.targets_lengthlog10 = data_frame["body_length_log10"].values
        # order_idx = data_frame["order_idx"].values
        # family_idx = data_frame["family_idx"].values
        # genus_idx = data_frame["genus_idx"].values

        # self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        # self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        # self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)

        data_frame = pd.read_csv(data_frame_path)
        data_frame = data_frame[data_frame['split'] == stage].reset_index(drop=True)
    

        self.data_frame = data_frame
        
        features = self.data_frame[X_columns].values
        self.features = torch.tensor(features, dtype=torch.float32)


        self.dir_image_path = dir_image_path
        dirname_image = os.path.dirname(self.dir_image_path)

        # Cache images into memory
        print("Caching images into memory...")
        if os.path.exists(os.path.join(dirname_image, f'cached_{stage}.pt')):

            self.cached_images = torch.load(os.path.join(dirname_image, f'cached_{stage}.pt'))
            print("Loaded cached images from disk at : ", os.path.join(dirname_image, f'cached_{stage}.pt'))
        else:
            self.cached_images = torch.zeros(len(self.data_frame), 3, 256, 256)

            for idx in tqdm(range(len(self.data_frame))):
                img_name = self.data_frame.iloc[idx]["image_name"].replace('.png', '.pt')
                img_path = os.path.join(self.dir_image_path, img_name)
                image = torch.load(img_path)
                self.cached_images[idx, ...] = image
            print("Caching completed.")
            print("save to disk cached images at : ", os.path.join(dirname_image, f'cached_{stage}.pt'))
            torch.save(self.cached_images, os.path.join(dirname_image, f'cached_{stage}.pt'))

        self.augment = augment

        # self.targets_lengthlog10 = data_frame["body_length_log10"].values
        order_idx = data_frame["order_idx"].values
        family_idx = data_frame["family_idx"].values
        genus_idx = data_frame["genus_idx"].values

        self.order_idx = torch.tensor(order_idx, dtype=torch.long)
        self.family_idx = torch.tensor(family_idx, dtype=torch.long)
        self.genus_idx = torch.tensor(genus_idx, dtype=torch.long)


    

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

        image = self.cached_images[idx].clone()
        if self.augment is not None:
            image = self.augment(image)
        
        return  image, self.features[idx].clone(), self.order_idx[idx],  self.family_idx[idx], self.genus_idx[idx]
        


class ImageTabularDatamodule(L.LightningDataModule):
    def __init__(
        self,
        csv_file: str,
        dir_image_path: str,
        augment_train = None,
        augment_val = None,
        batch_size: int = 32,
        num_workers: int = 8,
        n_features: int = 30,
    ):
        super().__init__()
        # self.save_hyperparameters()
        self.csv_file = csv_file
        self.dir_image_path = dir_image_path
        self.augment_train = augment_train
        self.augment_val = augment_val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_features = n_features

    def setup(self, stage: str | None = None):

        self.train_dataset = ImageTabularDataset(self.csv_file, self.dir_image_path, stage='train', augment=self.augment_train, n_features=self.n_features)
        self.val_dataset = ImageTabularDataset(self.csv_file, self.dir_image_path, stage='val', augment=self.augment_val, n_features=self.n_features)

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
        image_names = os.listdir(os.path.join(img_dir_path, sub_folder))


        for img_name in tqdm(image_names):
            img_name_pt = img_name.replace('.png', '.pt')

            if not os.path.exists(os.path.join(img_dir_out, sub_folder, img_name_pt)):
                    
                image = PIL.Image.open(os.path.join(img_dir_path, sub_folder, img_name)).convert("RGB")
                if augment is not None:
                    image = augment(image)

                

                torch.save(image, os.path.join(img_dir_out, sub_folder, img_name_pt))

if __name__ == "__main__":
    
    img_dir_path = "/home/auguste/Desktop/Phenofish/raw/eliot/image_png/images"
    img_dir_out = "/home/auguste/Desktop/Phenofish/datasets/eliot/image_resized_256"

    save_preprocess_image(img_dir_path, img_dir_out)