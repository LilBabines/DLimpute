from torchvision.transforms import (
    Compose, RandomVerticalFlip, RandomHorizontalFlip, RandomGrayscale,
    ColorJitter, RandomResizedCrop, Resize, Normalize
)
from hydra.utils import instantiate
from omegaconf import DictConfig
from src.dataset.multimodal_dataset import ImageTabularDatamodule
from src.dataset.tabular_dataset import Tabular_Datamodule
from src.dataset.image_dataset import ImageDatamodule
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger

from src.models.multimodal import MultimodalModule
from src.models.image_models import ImageModule
from src.models.tabular_models import TabularModule
from src.models.utils import load_state_dict_exclude

from hydra.core.hydra_config import HydraConfig


# ---------------------------------------------------------------------------
#  Image transforms
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
#  DataModules
#  New args: preprocessor_path / categorical_cols / image_col.
#  Removed:  n_features / with_taxonomy / multi_img_per_line  (now agnostic /
#            auto-detected). field_lengths_tabular & target_info are produced by
#            the datamodule's preprocessor after setup("fit").
# ---------------------------------------------------------------------------
def build_multi_datamodule(cfg: DictConfig):
    print("=======================================")
    ds = cfg.data.dataset
    return ImageTabularDatamodule(
        data_frame_path=ds.data_frame_path,
        dir_image_path=ds.dir_image_path,
        preprocessor_path=ds.get("preprocessor_path", "preprocessor.pkl"),
        batch_size=ds.batch_size,
        num_workers=ds.num_workers,
        cpm_aug=ds.get("cpm_aug", 0.5),
        unif_aug_p=ds.get("unif_aug_p", 0.5),
        unif_aug_ratio=ds.get("unif_aug_ratio", 0.2),
        image_col=ds.get("image_col", None),
        categorical_cols=ds.get("categorical_cols", None),
        aug_img_train=build_train_tf(cfg),
        aug_img_val=build_val_tf(cfg),
    )


def build_image_datamodule(cfg: DictConfig):
    ds = cfg.data.dataset
    return ImageDatamodule(
        data_frame_path=ds.data_frame_path,
        dir_image_path=ds.dir_image_path,
        preprocessor_path=ds.get("preprocessor_path", "preprocessor.pkl"),
        batch_size=ds.batch_size,
        num_workers=ds.num_workers,
        categorical_cols=ds.get("categorical_cols", None),
        aug_img_train=build_train_tf(cfg),
        aug_img_val=build_val_tf(cfg),
    )


def build_tabular_datamodule(cfg: DictConfig):
    ds = cfg.data.dataset
    return Tabular_Datamodule(
        data_frame_path=ds.data_frame_path,
        preprocessor_path=ds.get("preprocessor_path", "preprocessor.pkl"),
        batch_size=ds.batch_size,
        num_workers=ds.num_workers,
        cpm_aug=ds.get("cpm_aug", 0.0),
        unif_aug_p=ds.get("unif_aug_p", 0.5),
        unif_aug_ratio=ds.get("unif_aug_ratio", 0.2),
        categorical_cols=ds.get("categorical_cols", None),
    )


# ---------------------------------------------------------------------------
#  Model wiring helpers
# ---------------------------------------------------------------------------
def ensure_datamodule_ready(dm):
    """field_lengths_tabular & target_info are only available after setup('fit').
    Build the model AFTER this. Idempotent."""
    if getattr(dm, "field_lengths_tabular", None) is None:
        dm.setup_preprocessing()
        dm.preprocessor.print_fit_summary()

    return dm


def resolve_target_info(cfg: DictConfig, dm):
    """target_info comes from the datamodule's preprocessor (the y_ columns).
    Set cfg.data.use_targets=False to force pure self-supervised (no heads)."""
    if not cfg.data.get("use_targets", True):
        return None
    return dm.target_info


def resolve_target_weights(cfg: DictConfig):
    """Optional per-target weights, e.g. cfg.data.target_weights = {y_genus: 0.0}
    reproduces the old train_genus=False."""
    tw = cfg.data.get("target_weights", None)
    return dict(tw) if tw is not None else {}


# ---------------------------------------------------------------------------
#  Models (all target-agnostic; pass the SET-UP datamodule)
# ---------------------------------------------------------------------------
def build_imagemodule(cfg: DictConfig, dm, exclude_keys = ("target_heads.",)):
    ensure_datamodule_ready(dm)
    img_lit = ImageModule(
        field_lengths_tabular=dm.field_lengths_tabular,
        target_info=resolve_target_info(cfg, dm),
        target_weights=resolve_target_weights(cfg),
        **cfg.model.image.hprams,
    )
    if cfg.model.image.ckpt_path:
        load_state_dict_exclude(img_lit, ckpt_path=cfg.model.image.ckpt_path,
                                exclude_keys=exclude_keys)
    return img_lit


def build_tabularmodule(cfg: DictConfig, dm, exclude_keys = ("target_heads.",)):
    ensure_datamodule_ready(dm)
    tab_lit = TabularModule(
        field_lengths_tabular=dm.field_lengths_tabular,
        target_info=resolve_target_info(cfg, dm),
        target_weights=resolve_target_weights(cfg),
        **cfg.model.tabular.hprams,
    )
    if cfg.model.tabular.ckpt_path:
        load_state_dict_exclude(tab_lit, ckpt_path=cfg.model.tabular.ckpt_path,
                                exclude_keys=exclude_keys)
    return tab_lit


def build_multimodule(cfg: DictConfig, dm):
    ensure_datamodule_ready(dm)
    img_lit = build_imagemodule(cfg, dm, exclude_keys = ("target_heads.","tabPredictorHead."))
    tab_lit = build_tabularmodule(cfg, dm, exclude_keys = ("target_heads.","tabPredictorHead."))

    multi_lit = MultimodalModule(
        img_lit=img_lit,
        tab_lit=tab_lit,
        field_lengths_tabular=dm.field_lengths_tabular,
        target_info=resolve_target_info(cfg, dm),
        target_weights=resolve_target_weights(cfg),
        **cfg.model.multimodal.hprams,
    )
    if cfg.model.multimodal.ckpt_path:
        load_state_dict_exclude(
            multi_lit, ckpt_path=cfg.model.multimodal.ckpt_path, exclude_keys=()
        )
    return multi_lit


# ---------------------------------------------------------------------------
#  Trainer / callbacks
# ---------------------------------------------------------------------------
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