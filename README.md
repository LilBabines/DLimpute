# Multimodal Tabular Imputation

Training framework for deep learning models that leverage image data to improve tabular data imputation via cross-attention.

---

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

Training is handled by `train.py` using [Hydra](https://hydra.cc/) for configuration. You must always specify a **modality** and optionally an **experiment** override.

### Modalities

| Modality | Description |
|---|---|
| `image` | Train image encoder only |
| `tabular` | Train tabular encoder only |
| `multimodal` | Train full cross-attention model (image + tabular) |

### Commands

**Train tabular encoder:**
```bash
python train.py data=phenofish modality=tabular
```

**Train image encoder:**
```bash
python train.py data=phenofish modality=image
```

**Train multimodal model:**
```bash
python train.py data=phenofish modality=multimodal
```

**With a specific experiment config:**
```bash
python train.py data=phenofish modality=multimodal experiment=phenofish
```

**Override specific parameters at runtime:**
```bash
python train.py data=phenofish modality=multimodal experiment=phenofish model.multimodal.lr=1e-4 model.multimodal.freeze_encoders=True
```

---

## Configuration

Configs are organized under `conf/` and follow Hydra's config group structure:

```
conf/
├── main_config.yaml
├── modality/
│   ├── image.yaml
│   ├── tabular.yaml
│   └── multimodal.yaml
├── model/
│   ├── image.yaml
│   ├── tabular.yaml
│   └── multimodal.yaml
├── trainer.yaml
├── config.yaml
└── experiment/
    └── phenofish.yaml
```

Both `data` and `modality` are mandatory — Hydra will raise an error if either is not specified.

### Experiment overrides

Experiment configs (under `conf/experiment/`) are the recommended way to customize a run without modifying the base configs. They use `# @package _global_` and can override any parameter from any config group:

```yaml
# conf/experiment/phenofish.yaml
# @package _global_

data : 
  dataset:
    data_frame_path: datasets/phenofish/dataset_multimodal_v1/train_val_dataset_30_traits_zscore_preprocess.csv
    dir_image_path: datasets/phenofish/dataset_multimodal_v1/preprocess_fishmorph_1_2
    n_features: 30
    batch_size: 124
    num_workers: 8
    multi_img_per_line: False
    
  # data specific
  taxonomy:
    field_lengths_tabular: []  # 9 + 37 = 46
    n_order: 37
    n_family: 213
    n_genus: 1899
    train_genus: true
model:
  tabular:
    ckpt_path: runs/phenofish/tabular/best_try_1/checkpoints/best-epoch=971.ckpt
  image : 
    ckpt_path: runs/phenofish/image/best_try_1/checkpoints/best-epoch=00.ckpt
  multimodal: 
    lr: 0.0001
    weight_decay: 1.0e-05
    lambda_classif: 1
    lambda_recon: 3.0
    lambda_clip: 0.5
    lambda_encoders:  1
    freeze_encoders: False
```

This keeps base configs untouched and makes each experiment fully reproducible and self-contained.