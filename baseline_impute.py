#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baselines d'imputation classiques (scikit-learn + MissForest), pensées pour
être comparables aux modèles deep (tabular / image / multimodal).
 
Principe d'équité :
  - chaque baseline voit EXACTEMENT les mêmes cellules cachées que le deep :
    on part de `raw`, on met à NaN les cellules où `test_mask` est True,
    on impute, on ne réécrit QUE les cellules manquantes.
  - features purement TABULAIRES = numeric_cols + categorical_cols (les mêmes
    que le deep tabular), pas d'image -> comparaison honnête.
  - sortie en échelle / labels D'ORIGINE, au format `predict_imputation_{model}.csv`,
    directement lisible par compute_test_metrics.
 
Sortie : {out_root}/{method}/fold_{fold}/predict_imputation_{method}.csv
donc évaluable avec :
    imputed_template={
        "missforest": "{out_root}/missforest/fold_{fold}/predict_imputation_missforest.csv",
        "mice":       "{out_root}/mice/fold_{fold}/predict_imputation_mice.csv",
        "knn":        "{out_root}/knn/fold_{fold}/predict_imputation_knn.csv",
    }
"""
 
import os
import numpy as np
import pandas as pd
 
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
 
import hydra
from omegaconf import DictConfig

from src.dataset.utils import TabularPreprocessor
 
 
# --------------------------------------------------------------------------- #
#  MissForest (données mixtes : régression + classification, round-robin)
# --------------------------------------------------------------------------- #
class MissForest:
    """Imputation par forêts aléatoires (Stekhoven & Bühlmann, 2012).
 
    - colonnes numériques    -> RandomForestRegressor
    - colonnes catégorielles -> RandomForestClassifier (prédit un vrai label)
    On remplit d'abord grossièrement (médiane / mode), puis on ré-impute chaque
    colonne à tour de rôle en utilisant toutes les autres comme prédicteurs,
    jusqu'à ce que l'écart entre deux passes ré-augmente (critère du papier).
    Les cellules OBSERVÉES ne sont jamais modifiées (ancrages).
    """
 
    def __init__(self, numeric_cols, categorical_cols, max_iter=10,
                 n_estimators=100, random_state=0, n_jobs=-1, verbose=False):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.max_iter = max_iter
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
 
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True).copy()
        num = [c for c in self.numeric_cols if c in X.columns]
        cat = [c for c in self.categorical_cols if c in X.columns]
        cols = num + cat
        Xw = X[cols].copy()
 
        # masque des manquants FIXE pour toute la procédure
        miss = {c: Xw[c].isna().to_numpy() for c in cols}
 
        # catégories observées (le classifieur ne prédira que des labels vus)
        cat_codes = {}
        for c in cat:
            cats = pd.Index(Xw[c].dropna().unique())
            cat_codes[c] = {lab: i for i, lab in enumerate(cats)}
 
        # remplissage initial : médiane (num) / mode (cat)
        for c in num:
            med = np.nanmedian(Xw[c].to_numpy(dtype=float))
            Xw.loc[miss[c], c] = med
        for c in cat:
            obs_vals = Xw[c].dropna()
            fill = obs_vals.mode().iloc[0] if len(obs_vals) else np.nan
            Xw.loc[miss[c], c] = fill
 
        # matrice de prédicteurs (catégoriel -> codes entiers)
        def design(feat_cols):
            parts = []
            for c in feat_cols:
                if c in cat_codes:
                    parts.append(Xw[c].map(cat_codes[c]).to_numpy(dtype=float)[:, None])
                else:
                    parts.append(Xw[c].to_numpy(dtype=float)[:, None])
            return np.hstack(parts) if parts else np.empty((len(Xw), 0))
 
        def snapshot():
            n = (np.column_stack([Xw[c].to_numpy(dtype=float) for c in num])
                 if num else None)
            k = (np.column_stack([Xw[c].map(cat_codes[c]).to_numpy(dtype=float) for c in cat])
                 if cat else None)
            return n, k
 
        # ordre : missingness croissante ; on saute colonnes sans NaN ou tout-NaN
        order = sorted([c for c in cols if miss[c].any() and not miss[c].all()],
                       key=lambda c: miss[c].sum())
        n_cat_missing = max(sum(int(miss[c].sum()) for c in cat), 1)
 
        prev_num_diff = prev_cat_diff = np.inf
        for it in range(self.max_iter):
            Xw_prev = Xw.copy()
            n_old, k_old = snapshot()
 
            for c in order:
                obs, mis = ~miss[c], miss[c]
                if mis.sum() == 0:
                    continue
                feats = [f for f in cols if f != c]
                Xmat = design(feats)
                y = Xw[c].to_numpy()[obs]
 
                if c in cat_codes:
                    model = RandomForestClassifier(
                        n_estimators=self.n_estimators, random_state=self.random_state,
                        n_jobs=self.n_jobs)
                    model.fit(Xmat[obs], y)
                else:
                    model = RandomForestRegressor(
                        n_estimators=self.n_estimators, random_state=self.random_state,
                        n_jobs=self.n_jobs)
                    model.fit(Xmat[obs], y.astype(float))
                Xw.loc[mis, c] = model.predict(Xmat[mis])
 
            # écart entre passes (numérique : L2 relatif ; catégoriel : taux de changement)
            n_new, k_new = snapshot()
            num_diff = (np.nansum((n_new - n_old) ** 2) / (np.nansum(n_new ** 2) + 1e-12)
                        if num else 0.0)
            cat_diff = (np.sum(k_new != k_old) / n_cat_missing if cat else 0.0)
            if self.verbose:
                print(f"  [missforest] iter {it}: num_diff={num_diff:.4g} cat_diff={cat_diff:.4g}")
 
            stop_num = (num_diff >= prev_num_diff) if num else True
            stop_cat = (cat_diff >= prev_cat_diff) if cat else True
            if it > 0 and stop_num and stop_cat:
                Xw = Xw_prev  # la passe précédente était meilleure -> on la garde
                break
            prev_num_diff, prev_cat_diff = num_diff, cat_diff
 
        return Xw
 
 
# --------------------------------------------------------------------------- #
#  Baselines sklearn (numérique standardisé + catégoriel séparé)
# --------------------------------------------------------------------------- #
def _impute_numeric(df_obs, numeric, method, random_state, max_iter, n_neighbors):
    """Impute les colonnes numériques (standardisées) et renvoie une copie
    remplie uniquement aux positions manquantes, en échelle d'origine."""
    if not numeric:
        return df_obs
    X = df_obs[numeric].to_numpy(dtype=float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd  # standardisation nan-aware (les NaN restent NaN)
 
    if method == "mice":
        imp = IterativeImputer(estimator=BayesianRidge(), random_state=random_state,
                               max_iter=max_iter, sample_posterior=False)
    elif method == "knn":
        k = int(min(n_neighbors, max(1, Xs.shape[0] - 1)))
        imp = KNNImputer(n_neighbors=k, weights="distance")
    else:
        raise ValueError(f"méthode numérique inconnue : {method}")
 
    Xf = imp.fit_transform(Xs) * sd + mu
    out = df_obs.copy()
    for j, c in enumerate(numeric):
        na = df_obs[c].isna().to_numpy()
        vals = out[c].to_numpy(dtype=float).copy()
        vals[na] = Xf[na, j]
        out[c] = vals
    return out
 
 
def _impute_categorical_mode(df_obs, categorical):
    """Catégoriel -> valeur la plus fréquente (baseline honnête et robuste)."""
    if not categorical:
        return df_obs
    out = df_obs.copy()
    si = SimpleImputer(strategy="most_frequent")
    filled = si.fit_transform(out[categorical].astype(object))
    for j, c in enumerate(categorical):
        na = df_obs[c].isna().to_numpy()
        col = out[c].to_numpy(dtype=object).copy()
        col[na] = filled[na, j]
        out[c] = col
    return out
 
 
# --------------------------------------------------------------------------- #
#  Baseline naïve : imputation hiérarchique par taxonomie
# --------------------------------------------------------------------------- #
def _impute_taxonomic(df_obs, numeric, categorical, taxo_cols):
    """Pour chaque cellule manquante : moyenne (numérique) / mode (catégoriel)
    du groupe au rang taxonomique le plus FIN disponible, sinon on remonte,
    sinon valeur globale.
 
    taxo_cols : rangs ordonnés du plus fin au plus large, p.ex.
                ["y_genus", "y_family"] (le genre d'abord, la famille ensuite).
    Les agrégats sont calculés UNIQUEMENT sur les valeurs observées (les
    cellules de test sont déjà NaN dans df_obs) -> aucune fuite. Une clé de
    groupe NaN (rang inconnu) ou un groupe sans valeur observée fait
    automatiquement redescendre au rang suivant.
    """
    out = df_obs.copy()
    ranks = [r for r in taxo_cols if r in df_obs.columns]
    missing_ranks = [r for r in taxo_cols if r not in df_obs.columns]
    if missing_ranks:
        print(f"  [taxonomic] rangs absents ignorés : {missing_ranks}")
 
    # -- colonnes numériques : moyenne de groupe --
    for c in numeric:
        need = df_obs[c].isna().to_numpy().copy()
        if not need.any():
            continue
        vals = out[c].to_numpy(dtype=float).copy()
        for r in ranks:
            if not need.any():
                break
            gmean = df_obs.groupby(r)[c].transform("mean").to_numpy(dtype=float)
            take = need & np.isfinite(gmean)
            vals[take] = gmean[take]
            need &= ~take
        if need.any():  # dernier recours : moyenne globale observée
            g = np.nanmean(df_obs[c].to_numpy(dtype=float))
            vals[need] = g
        out[c] = vals
 
    # -- colonnes catégorielles : mode de groupe --
    def _mode(x):
        m = x.mode()
        return m.iloc[0] if not m.empty else np.nan
 
    for c in categorical:
        need = df_obs[c].isna().to_numpy().copy()
        if not need.any():
            continue
        col = out[c].to_numpy(dtype=object).copy()
        for r in ranks:
            if not need.any():
                break
            gmode = df_obs.groupby(r)[c].transform(_mode).to_numpy(dtype=object)
            valid = np.array([pd.notna(v) for v in gmode])
            take = need & valid
            col[take] = gmode[take]
            need &= ~take
        if need.any():  # dernier recours : mode global
            gm = df_obs[c].mode()
            col[need] = gm.iloc[0] if not gm.empty else np.nan
        out[c] = col
 
    return out
 
 
def impute_one(df_obs, numeric, categorical, method, *,
               random_state=0, max_iter=10, n_estimators=100,
               n_neighbors=10, taxo_cols=None, verbose=False):
    """Renvoie un DataFrame complet (mêmes colonnes que df_obs) imputé."""
    if method == "taxonomic":
        if not taxo_cols:
            raise ValueError(
                "la méthode 'taxonomic' requiert taxo_cols=[rang_fin, ..., rang_large], "
                "p.ex. ['y_genus', 'y_family']")
        return _impute_taxonomic(df_obs, numeric, categorical, list(taxo_cols))
 
    if method == "missforest":
        mf = MissForest(numeric, categorical, max_iter=max_iter,
                        n_estimators=n_estimators, random_state=random_state,
                        verbose=verbose)
        sub = mf.fit_transform(df_obs)
        out = df_obs.copy()
        for c in sub.columns:
            out[c] = sub[c].values
        return out
 
    if method in ("mice", "knn"):
        out = _impute_numeric(df_obs, numeric, method, random_state, max_iter, n_neighbors)
        out = _impute_categorical_mode(out, categorical)
        return out
 
    raise ValueError(f"méthode inconnue : {method} "
                     f"(attendu : taxonomic | missforest | mice | knn)")
 
 
# --------------------------------------------------------------------------- #
#  Boucle folds -> écriture au format attendu par compute_test_metrics
# --------------------------------------------------------------------------- #
def _resolve(template, fold):
    return template.format(fold=fold) if "{fold}" in str(template) else template
 
 
def run_baselines(raw_path, mask_template, numeric_cols, categorical_cols,
                  methods, n_folds, out_root, *,
                  random_state=0, max_iter=10, n_estimators=100,
                  n_neighbors=10, taxo_cols=None, verbose=True):
    numeric_cols = list(numeric_cols)
    categorical_cols = list(categorical_cols)
 
    for method in methods:
        for i in range(n_folds):
            raw = pd.read_csv(_resolve(raw_path, i))
            mask = pd.read_csv(_resolve(mask_template, i)).astype(bool)
 
            # observé = raw avec les cellules de test cachées (comme le deep)
            df_obs = raw.copy()
            for c in numeric_cols + categorical_cols:
                if c in mask.columns:
                    df_obs.loc[mask[c].to_numpy(), c] = np.nan
 
            imputed = impute_one(
                df_obs, numeric_cols, categorical_cols, method,
                random_state=random_state, max_iter=max_iter,
                n_estimators=n_estimators, n_neighbors=n_neighbors,
                taxo_cols=taxo_cols, verbose=verbose,
            )
 
            out_dir = os.path.join(out_root, method, f"fold_{i}")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"predict_imputation_{method}.csv")
            imputed.to_csv(out_path, index=False)
            if verbose:
                print("Wrote:", out_path)

# --------------------------------------------------------------------------- #
#  Entrée hydra (même esprit que main.py)
# --------------------------------------------------------------------------- #
@hydra.main(version_base="1.3", config_path="config", config_name="baseline")
def main(cfg: DictConfig):

    train = pd.read_csv(cfg.raw_path)
    # train = train[train["split"] == "train"]   # pour matcher EXACTEMENT le fit du deep

    pre = TabularPreprocessor(categorical_cols=None).fit(train)  # <-- même override que le deep !
    pre.print_fit_summary()

    numeric_cols     = list(pre.con_cols)
    categorical_cols = list(pre.cat_cols)

    run_baselines(
        raw_path=cfg.raw_path,
        mask_template=cfg.mask_template,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        methods=list(cfg.methods),
        n_folds=int(cfg.n_folds),
        out_root=cfg.out_root,
        random_state=int(cfg.get("random_state", 0)),
        max_iter=int(cfg.get("max_iter", 10)),
        n_estimators=int(cfg.get("n_estimators", 100)),
        n_neighbors=int(cfg.get("n_neighbors", 10)),
        verbose=bool(cfg.get("verbose", True)),
        taxo_cols=cfg.taxo_cols
    )


if __name__ == "__main__":
    main()
