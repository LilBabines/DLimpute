from torchvision.transforms import (
    Compose, RandomVerticalFlip, RandomHorizontalFlip, RandomGrayscale,
    ColorJitter, RandomResizedCrop, Resize, Normalize
)
from hydra.utils import instantiate
from omegaconf import DictConfig
from src.dataset.multimodal_dataset import ImageTabularDatamodule
from src.dataset.tabular_dataset import Tabular_Datamodule
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger

from src.models.multimodal import MultimodalModule
from src.models.image_models import ImageModule 
from src.models.tabular_models import TabularModule
from src.models.utils import load_state_dict_exclude

from hydra.core.hydra_config import HydraConfig


def build_train_tf(cfg: DictConfig):
    return Compose([
        RandomResizedCrop(tuple(cfg.model.image.transforms.random_resized_crop.size),
                          scale=tuple(cfg.model.image.transforms.random_resized_crop.scale)),
        RandomVerticalFlip(p=cfg.model.image.transforms.random_vertical_flip),
        RandomHorizontalFlip(p=cfg.model.image.transforms.random_horizontal_flip),
        ColorJitter(**cfg.model.image.transforms.color_jitter),
        RandomGrayscale(p=cfg.model.image.transforms.random_grayscale),
        Normalize(mean=tuple(cfg.model.image.transforms.normalize.mean),
                  std=tuple(cfg.model.image.transforms.normalize.std)),
    ])

def build_val_tf(cfg: DictConfig):
    return Compose([
        Resize(tuple(cfg.model.image.transforms.resize.size)),
        Normalize(mean=tuple(cfg.model.image.transforms.normalize.mean),
                  std=tuple(cfg.model.image.transforms.normalize.std)),
    ])

def build_multi_datamodule(cfg: DictConfig):
    augment_train = build_train_tf(cfg)
    augment_val = build_val_tf(cfg)

    return ImageTabularDatamodule(
        augment_train=augment_train,
        augment_val=augment_val,
        copy_past_mask_augmentation=cfg.model.tabular.transforms.cpm_augmentation_proba,
        **cfg.data.dataset
    )

def build_image_datamodule(cfg: DictConfig):
    augment_train = build_train_tf(cfg)
    augment_val = build_val_tf(cfg)

    return ImageTabularDatamodule(
        augment_train=augment_train,
        augment_val=augment_val,
        copy_past_mask_augmentation=0,
        **cfg.data.dataset
    )

def build_tabular_datamodule(cfg: DictConfig):
    return Tabular_Datamodule(
        data_frame_path= cfg.data.dataset.data_frame_path,
        batch_size= cfg.data.dataset.batch_size,
        num_workers= cfg.data.dataset.num_workers,
        n_features= cfg.data.dataset.n_features,
        copy_past_mask_augmentation= cfg.model.tabular.transforms.cpm_augmentation_proba,
    )


def get_taxo_nclasses(cfg: DictConfig):
    return cfg.data.taxonomy.n_order, cfg.data.taxonomy.n_family,cfg.data.taxonomy.n_genus

def get_features_dims(cfg: DictConfig):
    cat_flt = list(cfg.data.taxonomy.field_lengths_tabular)
    flt = cat_flt + [1]*(cfg.data.dataset.n_features-len(cat_flt))
    return flt

def build_imagemodule(cfg: DictConfig):
    n_order, n_family, n_genus = get_taxo_nclasses(cfg)
    img_lit = ImageModule(
        field_lengths_tabular=get_features_dims(cfg),
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=cfg.data.taxonomy.train_genus,
        **cfg.model.image.hprams
    )
    if cfg.model.image.ckpt_path:

        load_state_dict_exclude(
            img_lit,
            ckpt_path=cfg.model.image.ckpt_path,
        )
    return img_lit

def build_tabularmodule(cfg: DictConfig):
    n_order, n_family, n_genus = get_taxo_nclasses(cfg)
    img_lit = TabularModule(
        field_lengths_tabular=get_features_dims(cfg),
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=cfg.data.taxonomy.train_genus,
        **cfg.model.tabular.hprams
    )
    if cfg.model.tabular.ckpt_path:
        load_state_dict_exclude(
            img_lit,
            ckpt_path=cfg.model.tabular.ckpt_path,
        )
    return img_lit

def build_multimodule(cfg: DictConfig):
    img_lit = build_imagemodule(cfg)
    tab_lit = build_tabularmodule(cfg)
    n_order, n_family, n_genus = get_taxo_nclasses(cfg)

    return MultimodalModule(
        img_lit=img_lit,
        tab_lit=tab_lit,
        field_lengths_tabular=get_features_dims(cfg),
        order_num_classes=n_order,
        family_num_classes=n_family,
        genus_num_classes=n_genus,
        train_genus=cfg.data.taxonomy.train_genus,
        **cfg.model.multimodal.hprams
    )

def build_callbacks(cfg: DictConfig):
    
    return [instantiate(cb_conf) for cb_conf in cfg.callbacks]

def build_trainer(cfg):

    training_name = HydraConfig.get().runtime.output_dir
    logger1 = TensorBoardLogger(training_name, **cfg.logger.tensorboard)
    logger2 = CSVLogger(training_name, **cfg.logger.csv)

    return Trainer(
        **cfg.trainer,
        logger=[logger1, logger2],
        callbacks=build_callbacks(cfg),
    )
    