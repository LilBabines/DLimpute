import os
import pickle
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import OrdinalEncoder
from torchvision.transforms import Compose, Resize, ToTensor
from tqdm.auto import tqdm


TRANSFORM = Compose([
    Resize((256, 256)),
])

# Columns that are never features nor prediction targets.
META_COLS = ("split", "image_name", "img_files")
META_PREFIX = "meta_"
# Prediction columns (taxonomy, etc.) are identified by this prefix.
TARGET_PREFIX = "y_"


def load_tabular_data(data_frame_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(data_frame_path)
    train = data[data["split"] == "train"]
    val = data[data["split"] == "val"]
    return train, val


def parse_list(x) -> list[str]:
    if pd.isna(x):
        return []
    return x.split("@")


# ---------------------------------------------------------------------------
#  Agnostic TabICL-style preprocessing
# ---------------------------------------------------------------------------
class TabularPreprocessor:
    """Detects categorical / continuous feature columns automatically and applies
    TabICL-style preprocessing, while keeping everything needed to invert it.

    Conventions (matching the rest of the framework):
      * Columns whose name starts with ``y_`` are PREDICTION TARGETS (taxonomy,
        ...), never features. Columns in ``META_COLS`` are ignored.
      * Among the remaining FEATURE columns, dtype object/category/bool/string
        => categorical; numeric => continuous (same rule as TabICL). Pass
        ``categorical_cols`` to override (useful for integer-coded categoricals).
      * Output features are ordered CATEGORICALS FIRST, then continuous, which is
        the layout expected by TabularTransformerEncoder / TabICLEncoder.
      * Missing values are NOT imputed: continuous missing stay ``NaN`` and
        categorical missing/unknown become ``-1`` so the model's ``valid_mask``
        mechanism (isfinite for cons, ``>= 0`` for cats) handles them.

    Preprocessing replicates TabICL:
      * categorical : sklearn ``OrdinalEncoder`` (unknown / missing -> -1).
      * continuous  : two-stage robust z-score with soft log-clipping of outliers
        (``OutlierRemover``) followed by standardisation (``CustomStandardScaler``).

    Fit on TRAIN only, then ``transform`` train / val / predict with the same
    statistics. The object is picklable (``save`` / ``load``) so the exact same
    transform can be reused at prediction time and inverted afterwards.
    """

    def __init__(self, categorical_cols=None, meta_cols=META_COLS,
                 outlier_threshold: float = 4.0, eps: float = 1e-6,
                 verbose: bool = True):
        self.categorical_cols = list(categorical_cols) if categorical_cols else None
        self.meta_cols = set(meta_cols) 
        self.outlier_threshold = outlier_threshold
        self.eps = eps
        self.verbose = verbose
        self.already_print=False
        self._fitted = False

    # -- column discovery -------------------------------------------------
    def _feature_columns(self, df: pd.DataFrame):
        return [c for c in df.columns
                if not c.startswith(TARGET_PREFIX) and not c.startswith(META_PREFIX) and c not in self.meta_cols]

    def _is_categorical(self, df: pd.DataFrame, col: str) -> bool:
        if self.categorical_cols is not None:
            return col in self.categorical_cols
        return df[col].dtype.kind in {"b", "O", "S", "U"} or \
            isinstance(df[col].dtype, pd.CategoricalDtype)

    # -- fit --------------------------------------------------------------
    def fit(self, df: pd.DataFrame):
        feats = self._feature_columns(df)
        self.cat_cols = [c for c in feats if self._is_categorical(df, c)]
        self.con_cols = [c for c in feats if c not in self.cat_cols]

        # output layout: categoricals first, then continuous
        self.feature_order = self.cat_cols + self.con_cols
        self.original_feature_order = feats
        self.target_cols = [c for c in df.columns if c.startswith(TARGET_PREFIX)]
        self.fit_targets(df)   # train fallback; call fit_targets(full_df) for full coverage

        # categorical encoder (unknown & missing -> -1)
        if self.cat_cols:
            self.cat_encoder = OrdinalEncoder(
                dtype=np.int64, handle_unknown="use_encoded_value",
                unknown_value=-1, encoded_missing_value=-1,
            ).fit(df[self.cat_cols].astype("object"))
        else:
            self.cat_encoder = None

        # continuous: two-stage robust statistics (NaN-aware), like OutlierRemover
        if self.con_cols:
            X = df[self.con_cols].to_numpy(dtype=np.float64)
            mean = np.nanmean(X, axis=0)
            std = np.maximum(np.nanstd(X, axis=0, ddof=1 if X.shape[0] > 1 else 0), self.eps)
            lo, hi = mean - self.outlier_threshold * std, mean + self.outlier_threshold * std
            Xc = X.copy()
            Xc[(X < lo) | (X > hi)] = np.nan                 # drop outliers
            mean = np.nanmean(Xc, axis=0)
            std = np.maximum(np.nanstd(Xc, axis=0, ddof=1 if Xc.shape[0] > 1 else 0), self.eps)
            self.clip_lower_ = mean - self.outlier_threshold * std
            self.clip_upper_ = mean + self.outlier_threshold * std
            # standardisation stats computed AFTER soft-clipping (NaN-aware)
            Xclip = self._softclip(X)
            self.con_mean_ = np.nanmean(Xclip, axis=0)
            self.con_scale_ = np.nanstd(Xclip, axis=0) + self.eps
        else:
            self.con_mean_ = self.con_scale_ = None

        # field_lengths_tabular: cardinality for cats (>1), 1 for cons.
        # sklearn appends a trailing NaN placeholder to categories_ when the
        # train split has missing values; it must NOT count toward cardinality
        # (missing is encoded as -1, never as a real class).
        self.field_lengths_tabular = (
            [self._n_real_categories(c)
             for c in (self.cat_encoder.categories_ if self.cat_encoder else [])]
            + [1] * len(self.con_cols)
        )
        self._fitted = True
        if self.verbose and not self.already_print:
            self._print_fit_summary()
            self.already_print=True
        return self

    def _print_fit_summary(self):
        """Affiche, après le fit, le nom / type / cardinalité de chaque colonne
        feature, puis chaque target avec son nombre de classes.

        Sert aussi d'outil de diagnostic : un target avec moins de 2 classes
        (souvent les niveaux profonds d'une taxonomie comme y_7 / y_8, presque
        toujours manquants) explique une loss qui reste plate a zero et des
        metriques a zero, car tous ses labels sont ignores (-1) ou il n'a qu'une
        seule classe possible."""
        # field_lengths_tabular suit feature_order (cats d'abord, puis cons)
        card = dict(zip(self.feature_order, self.field_lengths_tabular))
        names = list(self.feature_order) + list(self.target_cols)
        width = max([len(c) for c in names] + [4])

        line = "=" * (width + 34)
        print(line)
        print(f"TabularPreprocessor.fit() -> {len(self.feature_order)} features "
              f"({len(self.cat_cols)} cat / {len(self.con_cols)} con), "
              f"{len(self.target_cols)} targets")
        print(line)

        print("FEATURES  (card = nb de classes ; 1 = colonne continue)")
        for c in self.cat_cols:
            print(f"  {c:<{width}}  cat   card={card[c]}")
        # for c in self.con_cols:
        #     print(f"  {c:<{width}}  con   card={card[c]}")

        if self.target_cols:
            print("TARGETS  (n_classes)")
            for c in self.target_cols:
                n = self.target_info.get(c, 0)
                flag = "   <-- ATTENTION: < 2 classes, loss restera plate a 0" if n < 2 else ""
                print(f"  {c:<{width}}  n_classes={n}{flag}")
        print(line)

    @staticmethod
    def _n_real_categories(cats: np.ndarray) -> int:
        """Number of categories excluding sklearn's trailing NaN placeholder."""
        return int(sum(0 if (isinstance(c, float) and np.isnan(c)) else 1 for c in cats))

    def _softclip(self, X: np.ndarray) -> np.ndarray:
        X = np.maximum(-np.log1p(np.abs(X)) + self.clip_lower_, X)
        X = np.minimum(np.log1p(np.abs(X)) + self.clip_upper_, X)
        return X

    # -- transform --------------------------------------------------------
    def transform(self, df: pd.DataFrame):
        """Return (features, mask, valid_mask) tensors, categoricals first.

        features : float32 (N, H) -- cat int-codes (>=0, -1=missing) then
                   standardised continuous (NaN=missing).
        mask     : bool (N, H) True where the value is missing.
        """
        assert self._fitted, "Call fit() (on the train split) first."
        n = len(df)
        parts, masks = [], []

        if self.cat_cols:
            codes = self.cat_encoder.transform(df[self.cat_cols].astype("object"))
            parts.append(codes.astype(np.float32))
            masks.append(codes < 0)

        if self.con_cols:
            X = df[self.con_cols].to_numpy(dtype=np.float64)
            miss = ~np.isfinite(X)
            Xs = (self._softclip(X) - self.con_mean_) / self.con_scale_
            Xs = np.clip(Xs, -100.0, 100.0)
            Xs[miss] = np.nan
            parts.append(Xs.astype(np.float32))
            masks.append(miss)

        features = torch.from_numpy(np.concatenate(parts, axis=1)) if parts \
            else torch.zeros(n, 0)
        mask = torch.from_numpy(np.concatenate(masks, axis=1)) if masks \
            else torch.zeros(n, 0, dtype=torch.bool)
        return features, mask, ~mask

    def fit_transform(self, df: pd.DataFrame):
        return self.fit(df).transform(df)

    # -- inverse ----------------------------------------------------------
    def inverse_transform_features(self, features: torch.Tensor) -> pd.DataFrame:
        """Map a (N, H) feature tensor (model layout: cats first) back to a
        DataFrame in the ORIGINAL column order, with original scales / labels.
        Continuous: ``x = z * scale_ + mean_``. Categorical: code -> label
        (``-1`` -> NaN)."""
        x = features.detach().cpu().numpy()
        out = {}
 
        nc = len(self.cat_cols)
        if self.cat_cols:
            # non-finite predictions (NaN/inf) -> -1 (decoded as missing) so the
            # int cast never warns and never yields garbage indices
            cat_x = np.nan_to_num(x[:, :nc], nan=-1.0, posinf=-1.0, neginf=-1.0)
            codes = np.rint(cat_x).astype(np.int64)
            for j, col in enumerate(self.cat_cols):
                cats = self.cat_encoder.categories_[j]
                col_codes = codes[:, j]
                labels = np.full(col_codes.shape, np.nan, dtype=object)
                valid = (col_codes >= 0) & (col_codes < len(cats))
                labels[valid] = cats[col_codes[valid]]
                out[col] = labels
 
        if self.con_cols:
            z = x[:, nc:]
            xr = z * self.con_scale_ + self.con_mean_
            for j, col in enumerate(self.con_cols):
                out[col] = xr[:, j]
 
        return pd.DataFrame(out)[self.original_feature_order]
 
    def inverse_transform_imputation(self, features_filled: torch.Tensor) -> pd.DataFrame:
        """Alias for clarity: pass the feature tensor in which masked cells have
        been replaced by the model's predictions (cats = argmax class index,
        cons = predicted standardised value), get original-scale values back."""
        return self.inverse_transform_features(features_filled)


    # -- targets ----------------------------------------------------------
    def fit_targets(self, df: pd.DataFrame):
        """Fit label encoders for the ``y_`` columns. Numeric columns are treated
        as already-indexed (identity); non-numeric (string labels) get a sorted
        category->index map. Sets ``self.target_info`` ({name: n_classes}). Pass
        the FULL labelled frame (all splits) for complete class coverage."""
        self.target_cols = [c for c in df.columns if c.startswith(TARGET_PREFIX)]
        self.target_encoders = OrderedDict()
        self.target_info = OrderedDict()
        for col in self.target_cols:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                self.target_encoders[col] = None                       # already indices
                vals = s.dropna()
                self.target_info[col] = int(vals.astype(int).max()) + 1 if len(vals) else 0
            else:
                cats = sorted(map(str, pd.Series(s.dropna().unique()).tolist()))
                self.target_encoders[col] = {c: i for i, c in enumerate(cats)}
                self.target_info[col] = len(cats)
        return self

    def transform_targets(self, df: pd.DataFrame) -> "OrderedDict[str, torch.Tensor]":
        """{name -> long tensor} using the fitted encoders. Missing / unknown
        labels become -1 (ignored by CrossEntropy with ignore_index=-1)."""
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for col in self.target_cols:
            if col not in df.columns:
                continue
            s = df[col]
            enc = self.target_encoders.get(col)
            if enc is None:                                            # numeric indices
                codes = s.fillna(-1).astype(int).to_numpy()
            else:                                                      # string -> index
                codes = s.map(lambda v: enc.get(str(v), -1) if pd.notna(v) else -1).to_numpy()
            out[col] = torch.tensor(np.asarray(codes, dtype=np.int64), dtype=torch.long)
        return out

    def inverse_transform_targets(self, name: str, codes) -> np.ndarray:
        """Map predicted indices back to original labels (numeric targets stay
        integers; unknown index -> None)."""
        codes = np.asarray(codes).astype(int)
        enc = self.target_encoders.get(name)
        if enc is None:
            return codes
        inv = {i: c for c, i in enc.items()}
        return np.array([inv.get(int(c), None) for c in codes], dtype=object)

    # -- persistence ------------------------------------------------------
    @property
    def num_cat(self) -> int:
        return len(self.cat_cols)

    @property
    def num_con(self) -> int:
        return len(self.con_cols)

    @property
    def n_features(self) -> int:
        return len(self.feature_order)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "TabularPreprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
#  Loaders (thin wrappers around the preprocessor -- no duplicated logic)
# ---------------------------------------------------------------------------
def load_features(data_frame: pd.DataFrame, preprocessor: TabularPreprocessor):
    """Return (features, mask, valid_mask) using a FITTED preprocessor.

    The preprocessor must have been fit on the train split and shared to
    val/predict (the DataModule does this in setup())."""
    return preprocessor.transform(data_frame)


def load_targets(data_frame: pd.DataFrame, preprocessor: "TabularPreprocessor" = None,
                 fill_missing: bool = True) -> "OrderedDict[str, torch.Tensor]":
    """Return {y_column -> long tensor} for every prediction column (prefix
    ``y_``). Missing labels become -1 (ignored by CrossEntropy ignore_index=-1).

    Encoding behaviour ("preprocess targets if not already done"):
      * If ``preprocessor`` (with fitted target encoders) is given, it is used --
        string labels are mapped to indices consistently across train/val/predict
        and the mapping is invertible. THIS IS THE RECOMMENDED PATH.
      * Otherwise it falls back to standalone encoding: numeric columns are kept
        as indices; string columns are label-encoded on the fly with a warning,
        because per-call encoding is NOT guaranteed consistent across splits and
        cannot be inverted.
    """
    cols = [c for c in data_frame.columns if c.startswith(TARGET_PREFIX)]
    if preprocessor is not None and getattr(preprocessor, "target_encoders", None) is not None:
        return preprocessor.transform_targets(data_frame)

    targets: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for col in cols:
        s = data_frame[col]
        if pd.api.types.is_numeric_dtype(s):
            s = s.fillna(-1) if fill_missing else s
            codes = s.astype(int).to_numpy()
        else:
            import warnings
            warnings.warn(
                f"load_targets: target '{col}' holds string labels but no fitted "
                f"preprocessor was provided; encoding on the fly (NOT consistent "
                f"across splits, NOT invertible). Fit a TabularPreprocessor and "
                f"pass it instead.",
                stacklevel=2,
            )
            cats = sorted(map(str, pd.Series(s.dropna().unique()).tolist()))
            m = {c: i for i, c in enumerate(cats)}
            codes = s.map(lambda v: m.get(str(v), -1) if pd.notna(v) else -1).to_numpy()
        targets[col] = torch.tensor(np.asarray(codes, dtype=np.int64), dtype=torch.long)
    return targets


def target_cardinalities(data_frame: pd.DataFrame) -> "OrderedDict[str, int]":
    """Return {y_column -> n_classes}, computed over the given frame. Pass the
    FULL labelled set (all splits) so classes absent from a single split are
    still counted. Numeric targets -> max index + 1; string targets -> number of
    unique labels. With a fitted preprocessor, prefer ``preprocessor.target_info``
    (it matches the encoder exactly)."""
    cards: "OrderedDict[str, int]" = OrderedDict()
    for col in [c for c in data_frame.columns if c.startswith(TARGET_PREFIX)]:
        s = data_frame[col].dropna()
        if len(s) == 0:
            cards[col] = 0
        elif pd.api.types.is_numeric_dtype(s):
            cards[col] = int(s.astype(int).max()) + 1
        else:
            cards[col] = int(s.nunique())
    return cards


def index_targets(targets: "OrderedDict[str, torch.Tensor]", idx: int) -> dict:
    """Select row ``idx`` from a {name -> (N,) tensor} mapping. Returns {} if
    there are no targets (keeps datasets agnostic to their presence)."""
    return {name: t[idx] for name, t in targets.items()}


# ---------------------------------------------------------------------------
#  Mask augmentation (unchanged logic; now mask-based, not isnan-based)
# ---------------------------------------------------------------------------
def copy_paste_masks(mask: torch.Tensor) -> torch.Tensor:
    """Unique missingness patterns for copy-paste augmentation (from the mask)."""
    return torch.unique(mask.bool(), dim=0)


def augment_mask(
    mask: torch.Tensor,
    valid_mask_row: torch.Tensor,
    cpm: torch.Tensor | None,
    cpm_aug: float,
    unif_aug_p: float = 0.0,
    unif_aug_ratio: float = 0.2,
) -> torch.Tensor:
    """Sample an augmented missingness mask. Returns mask_special = mask | mask_aug."""
    r = torch.rand(1).item()

    if cpm is not None and r < cpm_aug:
        mask_aug = cpm[torch.randint(0, cpm.size(0), (1,)).item()]
    elif r - cpm_aug < unif_aug_p:
        v_idx = valid_mask_row.nonzero(as_tuple=True)[0]
        n = max(1, round(v_idx.size(0) * unif_aug_ratio))
        chosen = v_idx[torch.randperm(v_idx.size(0))[:n]]
        mask_aug = torch.zeros_like(mask).scatter_(0, chosen, 1.0)
    else:
        mask_aug = torch.zeros_like(mask)

    return mask | mask_aug.bool()


# ---------------------------------------------------------------------------
#  Image loading / caching (handles 1..N images per row, '@'-separated)
# ---------------------------------------------------------------------------
def _load_image(img_path: str) -> torch.Tensor:
    """Load a single image (``.pt`` tensor or any PIL-readable file) and apply
    the standard TRANSFORM. Shared by every image dataset (no duplicated I/O)."""
    ext = os.path.splitext(img_path)[1].lower()
    if ext == ".pt":
        return TRANSFORM(torch.load(img_path, weights_only=True))
    return TRANSFORM(ToTensor()(Image.open(img_path).convert("RGB")))


def build_image_index(data_frame: pd.DataFrame, image_col: str | None = None):
    """Build a de-duplicated image index supporting one OR many images per row.

    The image column is auto-detected (``img_files`` if present else
    ``image_name``) and parsed by splitting on ``@`` -- a single path simply
    yields a 1-element list, so single- and multi-image data share one path.

    Returns (unique_paths, per_row_idx, image_col) where per_row_idx[i] is the
    list of indices into unique_paths for row i."""
    if image_col is None:
        image_col = "img_files" if "img_files" in data_frame.columns else "image_name"

    path_to_id: dict[str, int] = {}
    unique_paths: list[str] = []
    per_row_idx: list[list[int]] = []
    for s in data_frame[image_col].tolist():
        ids = []
        for p in parse_list(str(s) if not pd.isna(s) else s):
            if p not in path_to_id:
                path_to_id[p] = len(unique_paths)
                unique_paths.append(p)
            ids.append(path_to_id[p])
        per_row_idx.append(ids)
    return unique_paths, per_row_idx, image_col


def cache_image_paths(unique_paths, dir_image_path: str) -> torch.Tensor:
    """Cache a list of unique image paths into a (N, 3, 256, 256) tensor."""
    cached = torch.zeros(len(unique_paths), 3, 256, 256)
    print("Caching images into memory...")
    for idx, img_name in enumerate(tqdm(unique_paths)):
        cached[idx] = _load_image(os.path.join(dir_image_path, img_name))
    print("Caching completed.")
    return cached


def cache_images(data_frame: pd.DataFrame, dir_image_path: str, n_images: int | None = None) -> torch.Tensor:
    """Cache one image per row (single-image convenience wrapper)."""
    n = n_images if n_images is not None else len(data_frame)
    cached = torch.zeros(n, 3, 256, 256)
    print("Caching images into memory...")
    for idx in tqdm(range(len(data_frame))):
        cached[idx] = _load_image(os.path.join(dir_image_path, data_frame.iloc[idx]["image_name"]))
    print("Caching completed.")
    return cached