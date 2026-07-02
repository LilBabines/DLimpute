# Phenofish — Multimodal Tabular Imputation

Deep-learning framework to impute missing **tabular** values, optionally using **images** via cross-attention.

| Modality | Learns |
| --- | --- |
| `tabular` | Tabular encoder (traits from other traits) |
| `image` | Image encoder (traits from the image) |
| `multimodal` | Cross-attention fusion of a **pretrained** image + tabular encoder |

> Preprocessing is automatic: a `TabularPreprocessor` (fit on the train split, saved for reuse) z-scores continuous columns, encodes categoricals, and derives every class count. **Feed raw values** — no manual z-scoring / encoding / declaring `field_lengths`.

---

## Installation

```bash
git clone https://github.com/LilBabines/Phenofish.git && cd Phenofish
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Data — one CSV, columns identified by name (order-free)

| Role | Rule |
| --- | --- |
| **Split** | column `split` = `train` / `val` (other/empty rows ignored). **Required.** |
| **Targets** | columns starting with `y_` (e.g. `y_order`, `y_family`, `y_genus`). Auto-encoded. |
| **Images** | `img_files` (several images separated by `@`) or `image_name`. Only for `image` / `multimodal`. |
| **Ignored** | `split`, `image_name`, `img_files`, any `meta_*` column. |
| **Features** | everything else: `string`/`bool` → categorical, numeric → continuous. |

Feed **raw** values (missing = empty cell). Integer-coded categoricals must be declared as categorical (`categorical_cols`), otherwise they look continuous. Images are resized to **256×256** and cached in RAM.

---

## Configuration — what to actually change

Base hyperparameters live in `config/model/{image,tabular,multimodal}.yaml` and `config/trainer.yaml`. For a new dataset, create `config/experiment/mydata.yaml` (`# @package _global_`) and set only what differs:

- `data.dataset.data_frame_path` — path to your CSV
- `data.dataset.dir_image_path` — image folder (image / multimodal)
- `data.dataset.batch_size`, `num_workers`
- `data.taxonomy.train_genus` — `false` to skip the genus target
- `model.<modality>.ckpt_path` — pretrained encoder checkpoints (**required for multimodal**)

Hyperparameters worth tuning (under `model.<modality>.hprams`):

- **multimodal**: `lr` (fusion, keep ≥ `1e-4`), `lr_backbone` (~`1e-5`), `modality_dropout` (~`0.3`), `lambda_clip`, `lambda_recon`, `lambda_classif`, `lambda_encoders`, `freeze_encoders`, `mask_fusion_attn`
- **image**: `lr`, `lr_backbone`, `backbone_name` (e.g. `vit_small_patch16_224`)
- **tabular**: `lr`, `n_transformer_blocks`, `embedding_dropout`

**Where to override:** any of these can be set (1) in the base config, (2) in the experiment file, or (3) on the command line — CLI wins:

```bash
python main.py modality=multimodal experiment=mydata \
    model.multimodal.hprams.lr=1e-4 model.multimodal.hprams.lambda_clip=0
```

Add `-m` for a sweep (comma lists or `range()`): `... -m model.multimodal.hprams.modality_dropout=0.2,0.3,0.5`.

---

## Train the three modalities (order matters)

The multimodal model loads pretrained encoders, so train them first.

```bash
python main.py modality=tabular    experiment=mydata     # -> runs/.../checkpoints/best.ckpt
python main.py modality=image      experiment=mydata     # -> runs/.../checkpoints/best.ckpt
# point model.tabular.ckpt_path / model.image.ckpt_path at the two best.ckpt, then:
python main.py modality=multimodal experiment=mydata
```

`main.py` trains, then imputes the dataset and writes the predictions (in original units/labels) to the run directory. For `multimodal` it writes one imputation per view: `predict_imputation_{multimodal,image,tabular}.csv` (+ `confidence_*`).

## Monitor training (TensorBoard)

```bash
tensorboard --logdir runs/
```

---

## Using it from Python (no Hydra)

Each datamodule fits + saves the preprocessor in `setup("fit")` and exposes `field_lengths_tabular` / `target_info`, the only things the models need.

```python
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from src.models.tabular_models import TabularModule
from src.models.image_models import ImageModule
from src.models.multimodal import MultimodalModule
from src.dataset.image_dataset import ImageDatamodule
from src.dataset.multimodal_dataset import ImageTabularDatamodule
from src.dataset.predict_utils import impute_dataframe

CSV, IMG = "datasets/mydata/train_val.csv", "datasets/mydata/images"
def trainer(ep):
    cb = ModelCheckpoint(monitor="val/r2_reconstruction", mode="max", filename="best")
    return L.Trainer(max_epochs=ep, accelerator="auto", devices="auto", callbacks=[cb])
```

```python
# Image only  (tabular is identical with its datamodule + TabularModule)
dm = ImageDatamodule(data_frame_path=CSV, dir_image_path=IMG,
                     preprocessor_path="prep.pkl", batch_size=128, num_workers=8)
dm.setup("fit")
img = ImageModule(field_lengths_tabular=dm.field_lengths_tabular, target_info=dm.target_info,
                  lr=1e-4, lr_backbone=1e-5, backbone_name="vit_small_patch16_224")
trainer(400).fit(img, datamodule=dm)
```

```python
# Multimodal (reuses the two pretrained encoders — same dataset => same layout)
dm = ImageTabularDatamodule(data_frame_path=CSV, dir_image_path=IMG,
                            preprocessor_path="prep.pkl", batch_size=128, num_workers=8)
dm.setup("fit")
tab = TabularModule.load_from_checkpoint("runs/tabular/checkpoints/best.ckpt")
img = ImageModule.load_from_checkpoint("runs/image/checkpoints/best.ckpt")
mm = MultimodalModule(img_lit=img, tab_lit=tab,
                      field_lengths_tabular=dm.field_lengths_tabular, target_info=dm.target_info,
                      lr=1e-4, lr_backbone=1e-5, modality_dropout=0.3, freeze_encoders=False)
tr = trainer(1000); tr.fit(mm, datamodule=dm)

dm.setup("predict")
result = impute_dataframe(dm, mm, tr, n_mc=50)   # dict {modality: df} for multimodal
result["multimodal"].to_csv("imputed.csv", index=False)
```

---

## Repository layout

```
main.py            # train + impute (Hydra entry point)
config/            # config.yaml, trainer.yaml, modality/, model/, experiment/
src/models/        # tabular / image / multimodal modules
src/dataset/       # datamodules, TabularPreprocessor, predict utilities
```