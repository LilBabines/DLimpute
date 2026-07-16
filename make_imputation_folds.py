#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construction de folds de cross-validation pour l'imputation par deep learning.

Deux mécanismes orthogonaux :

============================================================================
1) MASQUE DE TEST  (cellules "enlevées" -> NaN, à ré-imputer)
============================================================================
Le mode de masquage est choisi par --mode. Trois scénarios :

  mode = "independent"   (masque par CASE, uniforme)
     - K-Fold (n_folds=20) INDÉPENDAMMENT sur chaque colonne, sur les cellules
       observées. ~5% des valeurs observées de CHAQUE colonne par fold.
     - Partition : chaque cellule observée testée EXACTEMENT une fois.
     - Aucune coordination entre colonnes.

  mode = "value_corr"    (groupes corrélés en VALEUR -> masque par LIGNE)
     - On regroupe les colonnes dont les VALEURS sont fortement associées.
     - Un groupe est masqué SUR LES MÊMES LIGNES : sur une ligne de test, TOUTES
       les colonnes du groupe passent à NaN ensemble.
     - But : EMPÊCHER la fuite. Si A~B et qu'on masque A mais pas B, le modèle
       recopie ~B -> imputation triviale. On enlève A et B ensemble.
     - "5% par fold au mieux" : la sélection de lignes est partagée par le
       groupe, donc chaque colonne fluctue autour de 5% (pas exact).
     - Colonnes non groupées -> masque par CASE (comme "independent").

  mode = "presence_corr"  (groupes corrélés en PRÉSENCE -> masque UN À LA FOIS)
     - On regroupe les colonnes dont la PRÉSENCE est corrélée (indicateurs
       notna), même si leurs VALEURS ne le sont pas. Ex : deux traits mesurés
       par le même protocole -> presque toujours observés ensemble ou absents
       ensemble (NaN structurel).
     - On teste l'imputation d'un trait EN GARDANT ses co-occurrents visibles :
       sur les lignes de co-occurrence (>=2 membres observés), on ne masque
       qu'UN SEUL membre du groupe à la fois. Le(s) partenaire(s) restent
       présents dans ce fold -> on teste "il manque, mais son compagnon habituel
       est là, sait-on le retrouver ?".
     - Contrainte garantie : dans un fold donné, aucune ligne n'a deux membres
       du groupe masqués simultanément.
     - Partition + couverture : chaque cellule observée testée exactement une
       fois, ~5% par fold et par colonne (au mieux, cf. contrainte).
     - Colonnes non groupées -> masque par CASE.

  mode = "taxonomic"      (masque par BLOC TAXONOMIQUE -> leave-family-out)
     - Le cas le plus dur. Colonnes INDÉPENDANTES (aucun regroupement de
       colonnes), mais l'unité de masquage est la FAMILLE (ou le niveau taxo
       choisi via --taxon-col : y_order / y_famille / y_genus).
     - Quand une famille est tirée pour un fold sur un trait donné, TOUTES les
       valeurs observées de ce trait pour cette famille passent à NaN ensemble.
     - But : le modèle ne peut PLUS recopier la valeur d'un spécimen
       con-familial (même famille, même trait observé). Il doit extrapoler
       depuis les AUTRES familles + la taxonomie + les autres traits. Teste la
       vraie généralisation taxonomique, sous présence corrélée ET présence
       dépendante de la famille.
     - Répartition des familles sur les 20 folds en équilibrant le NOMBRE DE
       CELLULES (pas de familles : elles sont de tailles très inégales), par
       heuristique LPT (plus grosse famille d'abord -> fold le moins chargé).
       "5% par fold au mieux" : une famille est atomique, donc si une famille
       pèse >5% des observations d'un trait, son fold dépasse mécaniquement 5%.
     - Partition : chaque (trait, famille) testé exactement une fois -> chaque
       cellule observée testée une fois. Spécimens sans étiquette de famille :
       répartis cellule par cellule (couverture complète garantie).

  mode = "all"            (COMBINÉ, "réaliste" : les 3 mécanismes par colonne)
     - CHAQUE colonne subit les trois structures à la fois :
         base TAXONOMIE : masquée par blocs de famille (leave-family-out) ;
         + VALEUR   : les colonnes corrélées en valeur sont retirées ENSEMBLE
                      sur les mêmes familles (même famille -> même fold) ;
         + PRÉSENCE : les colonnes corrélées en présence sont retirées dans des
                      FOLDS DIFFÉRENTS sur une famille donnée -> le compagnon
                      reste visible.
     - Conflit inévitable : une paire ne peut pas être à la fois "ensemble"
       (valeur) et "à l'écart" (présence). Priorité à la VALEUR (la fuite est
       le pire biais d'évaluation) ; le lien présence intra-groupe est ignoré.
     - Partition conservée : chaque cellule observée testée exactement une fois,
       ~5% par fold (au mieux : familles atomiques + contrainte de présence).
     - Groupes valeur : --corr-groups ou auto (--corr-threshold). Liens présence :
       auto (--presence-threshold). Base : --taxon-col (défaut y_famille, requis).
     - Trace écrite dans all_regime.csv : pour chaque colonne, son groupe de
       valeur (co-masquées) et ses partenaires de présence (mis à l'écart).

  Dans tous les cas un masque booléen (True = cellule cible) est sauvegardé
  pour l'évaluation (R2/accuracy sur les cellules de test).

============================================================================
2) SPLIT TRAIN/VAL  (par LIGNE)   -- INCHANGÉ, commun aux 3 modes
============================================================================
   - Lignes en n_folds blocs (5% chacun). val(fold i) = blocs tournants
     {i,...,i+n_val_blocks-1} mod n_folds. val_frac=0.15 -> 3 blocs -> 15%.
   - Recouvrement val : adjacents 66%, distance 2 -> 33%, >=3 -> 0%.

============================================================================
DÉFINITION DES GROUPES  (modes value_corr et presence_corr)
============================================================================
  - EXPLICITE (recommandé) : --corr-groups "A,B" "C,D,E"
  - AUTO : composantes connexes sur |association| >= seuil.
      value_corr    : seuil = --corr-threshold, association des VALEURS
                      (num x num : |corr| ; cat x cat : Cramér's V ;
                       num x cat : rapport de corrélation eta)
      presence_corr : seuil = --presence-threshold, |corr| des indicateurs
                      de présence (phi) — binaire notna vs notna.
  Les groupes retenus sont affichés et écrits dans correlated_groups.csv ;
  la matrice d'association est écrite dans association_matrix.csv.

Sortie (par fold i) : dataset_fold_i.csv (+ colonne split), test_mask_fold_i.csv,
folds_summary.csv, correlated_groups.csv, association_matrix.csv (si auto).
"""

import argparse
import os
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  Masque par CASE (colonnes indépendantes / non groupées)
# --------------------------------------------------------------------------- #
def build_test_assignment(df, cols, n_folds, rng):
    """col -> (positions_observees, fold_par_position). K-Fold par colonne."""
    assignment = {}
    for col in cols:
        obs_pos = np.flatnonzero(df[col].notna().to_numpy())
        rng.shuffle(obs_pos)
        groups = np.array_split(obs_pos, n_folds)
        flat_pos = np.concatenate(groups) if len(obs_pos) else obs_pos
        flat_fold = np.concatenate(
            [np.full(len(g), k, dtype=int) for k, g in enumerate(groups)]
        ) if len(obs_pos) else np.array([], dtype=int)
        assignment[col] = (flat_pos, flat_fold)
    return assignment


# --------------------------------------------------------------------------- #
#  value_corr : masque par LIGNE (groupe masqué ensemble)
# --------------------------------------------------------------------------- #
def build_group_row_test_assignment(df, group, n_folds, rng):
    """Partitionne les lignes ayant >=1 valeur observée dans `group` en n_folds
    paquets. fold_of_row[r] = fold de la ligne r (ou -1). Toutes les colonnes
    du groupe partagent EXACTEMENT la même sélection de lignes par fold."""
    n_rows = len(df)
    observed_any = df[list(group)].notna().any(axis=1).to_numpy()
    eligible = np.flatnonzero(observed_any)
    rng.shuffle(eligible)
    packs = np.array_split(eligible, n_folds)
    fold_of_row = np.full(n_rows, -1, dtype=int)
    for k, idx in enumerate(packs):
        fold_of_row[idx] = k
    return fold_of_row


# --------------------------------------------------------------------------- #
#  presence_corr : masque UN À LA FOIS (co-occurrents gardés visibles)
# --------------------------------------------------------------------------- #
def build_presence_group_assignment(df, group, n_folds, rng):
    """Attribue chaque cellule observée d'un membre du groupe à un fold, avec :
      - contrainte "un à la fois" : sur une ligne de co-occurrence (>=2 membres
        observés), deux membres ne peuvent PAS tomber dans le même fold
        -> quand on masque un trait, ses co-occurrents restent visibles ;
      - équilibrage ~5% par fold et par colonne (fold le moins chargé) ;
      - partition : chaque cellule observée -> exactement un fold.
    Renvoie un dict col -> (positions, folds), directement utilisable comme un
    masque par CASE dans la boucle des folds.
    """
    members = list(group)
    n_rows = len(df)
    obs = {c: df[c].notna().to_numpy() for c in members}
    count = {c: np.zeros(n_folds, dtype=int) for c in members}   # charge/fold
    assign = {c: [] for c in members}                            # (row, fold)

    rows = np.arange(n_rows)
    rng.shuffle(rows)
    for r in rows:
        present = [c for c in members if obs[c][r]]
        if not present:
            continue
        rng.shuffle(present)
        co_occ = len(present) >= 2          # au moins un partenaire présent
        used = set()
        for c in present:
            order = np.argsort(count[c], kind="stable")   # folds par charge
            chosen = None
            for f in order:
                if co_occ and int(f) in used:
                    continue                # garder les partenaires visibles
                chosen = int(f)
                break
            if chosen is None:              # improbable (n_folds >= taille grp)
                chosen = int(order[0])
            assign[c].append((r, chosen))
            count[c][chosen] += 1
            used.add(chosen)

    out = {}
    for c in members:
        if assign[c]:
            pos = np.fromiter((p for p, _ in assign[c]), dtype=int)
            fol = np.fromiter((f for _, f in assign[c]), dtype=int)
        else:
            pos = np.array([], dtype=int)
            fol = np.array([], dtype=int)
        out[c] = (pos, fol)
    return out


# --------------------------------------------------------------------------- #
#  taxonomic : masque par BLOC TAXONOMIQUE (leave-family-out par colonne)
# --------------------------------------------------------------------------- #
def build_taxon_assignment(df, col, taxon, n_folds, rng, col_name=""):
    """Attribue les cellules observées de `col` à des folds, PAR FAMILLE :
      - toutes les cellules observées d'une même famille (valeur de `taxon`)
        tombent dans le MÊME fold (bloc atomique) ;
      - familles réparties sur n_folds pour équilibrer le nombre de cellules
        (heuristique LPT : plus gros bloc d'abord -> fold le moins chargé) ;
      - spécimens sans étiquette de famille -> blocs unitaires (cellule/cellule).
    Renvoie (positions, folds), utilisable comme un masque par CASE.
    """
    obs_pos = np.flatnonzero(df[col].notna().to_numpy())
    if obs_pos.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    fam_obs = taxon.to_numpy()[obs_pos]
    tmp = pd.DataFrame({"pos": obs_pos, "fam": fam_obs})

    blocks = [g["pos"].to_numpy()
              for _, g in tmp.dropna(subset=["fam"]).groupby("fam", sort=False)]
    n_fam = len(blocks)
    orphans = tmp.loc[tmp["fam"].isna(), "pos"].to_numpy()
    blocks += [np.array([p]) for p in orphans]

    if n_fam < n_folds:
        print(f"[warn] colonne {col_name or col} : {n_fam} familles observées "
              f"< {n_folds} folds -> certains folds n'auront aucune cellule de "
              f"test pour cette colonne (limite intrinsèque du leave-family-out).")

    perm = rng.permutation(len(blocks))                 # tie-break reproductible
    sizes = np.array([blocks[i].size for i in perm])
    order = perm[np.argsort(-sizes, kind="stable")]     # LPT : gros blocs d'abord

    load = np.zeros(n_folds, dtype=int)
    pos_parts, fold_parts = [], []
    for bi in order:
        f = int(np.argmin(load))
        b = blocks[bi]
        pos_parts.append(b)
        fold_parts.append(np.full(b.size, f, dtype=int))
        load[f] += b.size

    return np.concatenate(pos_parts), np.concatenate(fold_parts)


# --------------------------------------------------------------------------- #
#  all : les 3 mécanismes sur CHAQUE colonne (base taxo + valeur + présence)
# --------------------------------------------------------------------------- #
def build_all_assignment(df, value_groups, presence_adj, taxon, n_folds, rng):
    """Attribue chaque cellule observée à un fold en respectant simultanément :
      - TAXONOMIE : unité = la famille (blocs atomiques, leave-family-out) ;
      - VALEUR    : les colonnes d'un même value_group partagent l'attribution
                    famille->fold -> retirées ENSEMBLE sur les mêmes familles ;
      - PRÉSENCE  : deux value_groups reliés en présence ne reçoivent PAS le
                    même fold pour une famille donnée -> quand l'un est masqué,
                    l'autre (mêmes spécimens) reste visible (au mieux).
    Équilibrage LPT par groupe (~5% de cellules/fold). Spécimens sans famille :
    répartis par groupe (co-masqués au sein du groupe). Renvoie col -> (pos, folds).
    """
    fam_arr = taxon.to_numpy()
    ng = len(value_groups)
    load = [np.zeros(n_folds, dtype=int) for _ in range(ng)]
    group_fam_fold = [dict() for _ in range(ng)]        # famille -> fold
    orphan_fold = {}                                    # (gi, pos) -> fold
    fam_used = {}                                        # famille -> {gi: fold}

    # poids par (groupe, famille) = nb de cellules observées du groupe
    group_fam_count, group_orphans = [], []
    for g in value_groups:
        fam_count, orph = {}, {}
        for col in g:
            obs_pos = np.flatnonzero(df[col].notna().to_numpy())
            for p, f in zip(obs_pos, fam_arr[obs_pos]):
                if pd.isna(f):
                    orph[int(p)] = orph.get(int(p), 0) + 1
                else:
                    fam_count[f] = fam_count.get(f, 0) + 1
        group_fam_count.append(fam_count)
        group_orphans.append(orph)

    for gi in rng.permutation(ng):
        items = list(group_fam_count[gi].items())
        perm = rng.permutation(len(items))              # tie-break reproductible
        items = [items[k] for k in perm]
        items.sort(key=lambda kv: -kv[1])               # LPT : grosses familles d'abord
        for f, w in items:
            forbidden = {fam_used[f][gj] for gj in presence_adj.get(gi, ())
                         if f in fam_used and gj in fam_used[f]}
            chosen = None
            for t in np.argsort(load[gi], kind="stable"):
                if int(t) not in forbidden:
                    chosen = int(t)
                    break
            if chosen is None:                          # aucune place libre : on cède
                chosen = int(np.argmin(load[gi]))
            group_fam_fold[gi][f] = chosen
            fam_used.setdefault(f, {})[gi] = chosen
            load[gi][chosen] += w
        for p, w in group_orphans[gi].items():          # spécimens sans famille
            t = int(np.argmin(load[gi]))
            orphan_fold[(gi, p)] = t
            load[gi][t] += w

    assign = {}
    for gi, g in enumerate(value_groups):
        ff = group_fam_fold[gi]
        for col in g:
            obs_pos = np.flatnonzero(df[col].notna().to_numpy())
            folds = np.array(
                [orphan_fold[(gi, int(p))] if pd.isna(f) else ff[f]
                 for p, f in zip(obs_pos, fam_arr[obs_pos])], dtype=int)
            assign[col] = (obs_pos, folds)
    return assign


# --------------------------------------------------------------------------- #
#  Mesures d'association (value_corr)
# --------------------------------------------------------------------------- #
def _cramers_v(x, y):
    tbl = pd.crosstab(x, y).to_numpy(dtype=float)
    n = tbl.sum()
    r, k = tbl.shape
    if n == 0 or min(r, k) < 2:
        return np.nan
    exp = tbl.sum(1, keepdims=True) @ tbl.sum(0, keepdims=True) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(np.where(exp > 0, (tbl - exp) ** 2 / exp, 0.0))
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else np.nan


def _correlation_ratio(categories, values):
    codes = pd.Categorical(categories).codes
    vals = np.asarray(values, dtype=float)
    grand = vals.mean()
    ss_total = float(((vals - grand) ** 2).sum())
    if ss_total == 0:
        return np.nan
    ss_between = sum(len(vals[codes == c]) * (vals[codes == c].mean() - grand) ** 2
                     for c in np.unique(codes))
    return float(np.sqrt(ss_between / ss_total))


def _pair_association(s_a, s_b, type_a, type_b, num_method):
    d = pd.concat([s_a, s_b], axis=1).dropna()
    if len(d) < 3:
        return np.nan
    x, y = d.iloc[:, 0], d.iloc[:, 1]
    if type_a == "num" and type_b == "num":
        return float(abs(x.corr(y, method=num_method)))
    if type_a == "cat" and type_b == "cat":
        return _cramers_v(x, y)
    if type_a == "num":
        return _correlation_ratio(categories=y, values=x)
    return _correlation_ratio(categories=x, values=y)


def resolve_types(df, cols, cat_cols, num_cols):
    cat, num, types = set(cat_cols or []), set(num_cols or []), {}
    for c in cols:
        if c in cat:
            types[c] = "cat"
        elif c in num:
            types[c] = "num"
        else:
            types[c] = "num" if pd.api.types.is_numeric_dtype(df[c]) else "cat"
    return types


# --------------------------------------------------------------------------- #
#  Détection / résolution des groupes (value ou presence)
# --------------------------------------------------------------------------- #
def find_groups(assoc_df, cols, threshold):
    """Composantes connexes sur |assoc| >= threshold (matrice déjà calculée)."""
    parent = {c: c for c in cols}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = assoc_df.iloc[i, j]
            if pd.notna(v) and v >= threshold:
                ra, rb = find(cols[i]), find(cols[j])
                if ra != rb:
                    parent[ra] = rb

    seen, groups, buckets = [], [], {}
    for c in cols:
        buckets.setdefault(find(c), []).append(c)
    for c in cols:
        r = find(c)
        if r not in seen:
            seen.append(r)
            groups.append(buckets[r])
    return groups


def value_association_matrix(df, cols, num_method, types):
    a = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            ci, cj = cols[i], cols[j]
            v = _pair_association(df[ci], df[cj], types[ci], types[cj], num_method)
            a.iloc[i, j] = a.iloc[j, i] = v
    return a


def presence_association_matrix(df, cols):
    """|corr| des indicateurs de présence (notna). Binaire -> phi."""
    pres = df[cols].notna().astype(float)
    a = pres.corr(method="pearson").abs()
    return a.reindex(index=cols, columns=cols)


def resolve_groups(df, cols, corr_groups, threshold, num_method, types, basis):
    """Renvoie (multi_groups, indep_cols, assoc_or_None)."""
    if corr_groups:
        multi, grouped = [], set()
        for g in corr_groups:
            members = [c.strip() for c in g.split(",") if c.strip()]
            unknown = [m for m in members if m not in cols]
            if unknown:
                raise ValueError(f"--corr-groups: colonnes absentes de --cols : {unknown}")
            if len(members) >= 2:
                multi.append(members)
                grouped.update(members)
        return multi, [c for c in cols if c not in grouped], None

    if basis == "presence":
        assoc = presence_association_matrix(df, cols)
    else:
        assoc = value_association_matrix(df, cols, num_method, types)
    groups = find_groups(assoc, cols, threshold)
    multi = [g for g in groups if len(g) >= 2]
    indep = [c for g in groups if len(g) == 1 for c in g]
    return multi, indep, assoc


# --------------------------------------------------------------------------- #
#  Split train/val par LIGNE (inchangé)
# --------------------------------------------------------------------------- #
def build_row_val_blocks(n_rows, n_folds, n_val_blocks, rng):
    order = np.arange(n_rows)
    rng.shuffle(order)
    blocks = np.array_split(order, n_folds)
    block_of_row = np.empty(n_rows, dtype=int)
    for b, idx in enumerate(blocks):
        block_of_row[idx] = b
    return block_of_row


# --------------------------------------------------------------------------- #
#  Construction des folds
# --------------------------------------------------------------------------- #
def make_folds(
    csv_path, cols_of_interest, output_dir,
    mode="value_corr", n_folds=20, val_frac=0.15, seed=42, save_mask=True,
    corr_groups=None, corr_threshold=0.8, presence_threshold=0.7,
    corr_method="pearson", cat_cols=None, num_cols=None, taxon_col="y_famille",
):
    if mode not in ("independent", "value_corr", "presence_corr", "taxonomic", "all"):
        raise ValueError(f"mode inconnu : {mode}")

    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv_path)
    n_rows = len(df)

    missing = [c for c in cols_of_interest if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes absentes du CSV : {missing}")
    cols = list(cols_of_interest)
    types = resolve_types(df, cols, cat_cols, num_cols)

    def _check_taxon():
        if taxon_col not in df.columns:
            raise ValueError(f"colonne taxonomique absente du CSV : {taxon_col}")
        if taxon_col in cols:
            raise ValueError(f"{taxon_col} ne peut pas être à la fois taxon et "
                             f"colonne d'intérêt")

    # --- structures d'attribution ---
    regime = {}                    # col -> (mode_masque, group_id)
    cell_assign = {}               # masque par CASE / contraint / taxonomique
    row_groups = []                # masque par LIGNE (value_corr)
    row_group_assign = []
    assoc_value = assoc_presence = None
    _all_trace = None

    def _set(cols_, label, gid):
        for c in cols_:
            regime[c] = (label, gid)

    def _add_value_groups(groups):
        for g in groups:
            gid = len(row_groups)
            row_groups.append(g)
            row_group_assign.append(build_group_row_test_assignment(df, g, n_folds, rng))
            _set(g, "ligne", gid)

    def _add_presence_groups(groups):
        for gi, g in enumerate(groups):
            cell_assign.update(build_presence_group_assignment(df, g, n_folds, rng))
            _set(g, "un_a_la_fois", gi)

    def _add_case(cols_):
        if cols_:
            cell_assign.update(build_test_assignment(df, cols_, n_folds, rng))
            _set(cols_, "case", -1)

    def _add_taxonomic(cols_):
        taxon = df[taxon_col]
        for c in cols_:
            cell_assign[c] = build_taxon_assignment(df, c, taxon, n_folds, rng, c)
        _set(cols_, f"taxo:{taxon_col}", -1)

    if mode == "independent":
        _add_case(cols)

    elif mode == "value_corr":
        groups, indep, assoc_value = resolve_groups(
            df, cols, corr_groups, corr_threshold, corr_method, types, "value")
        _add_value_groups(groups)
        _add_case(indep)

    elif mode == "presence_corr":
        groups, indep, assoc_presence = resolve_groups(
            df, cols, corr_groups, presence_threshold, corr_method, types, "presence")
        _add_presence_groups(groups)
        _add_case(indep)

    elif mode == "taxonomic":
        _check_taxon()
        _add_taxonomic(cols)

    else:  # mode == "all" : CHAQUE colonne subit les 3 mécanismes à la fois
        #   base : TAXONOMIQUE (chaque colonne masquée par blocs de famille)
        #   + VALEUR   : les colonnes corrélées en valeur sont retirées ENSEMBLE
        #                sur les mêmes familles (même famille -> même fold) ;
        #   + PRÉSENCE : les colonnes corrélées en présence sont retirées dans
        #                des FOLDS DIFFÉRENTS sur une famille donnée (le
        #                compagnon reste visible). Conflit valeur/présence sur
        #                une même paire -> priorité à la VALEUR.
        _check_taxon()
        value_multi, indep_value, assoc_value = resolve_groups(
            df, cols, corr_groups, corr_threshold, corr_method, types, "value")
        value_groups = value_multi + [[c] for c in indep_value]   # + singletons
        col2grp = {c: gi for gi, g in enumerate(value_groups) for c in g}

        assoc_presence = presence_association_matrix(df, cols)
        presence_adj = {}
        for ii in range(len(cols)):
            for jj in range(ii + 1, len(cols)):
                a, b = cols[ii], cols[jj]
                v = assoc_presence.loc[a, b]
                if pd.notna(v) and v >= presence_threshold and col2grp[a] != col2grp[b]:
                    presence_adj.setdefault(col2grp[a], set()).add(col2grp[b])
                    presence_adj.setdefault(col2grp[b], set()).add(col2grp[a])

        cell_assign = build_all_assignment(
            df, value_groups, presence_adj, df[taxon_col], n_folds, rng)
        for gi, g in enumerate(value_groups):
            _set(g, "all(taxo+valeur+presence)", gi)

        # trace lisible du "3 modes par colonne" (écrite dans all_regime.csv plus bas)
        vpart = {c: [x for x in value_groups[col2grp[c]] if x != c] for c in cols}
        ppart = {c: [cols[j] for j in range(len(cols))
                     if cols[j] != c and pd.notna(assoc_presence.loc[c, cols[j]])
                     and assoc_presence.loc[c, cols[j]] >= presence_threshold
                     and col2grp[cols[j]] != col2grp[c]] for c in cols}
        _all_trace = (vpart, ppart)

    # --- affichage des régimes ---
    print(f"[info] mode = {mode}")
    print("[info] types :", {c: types[c] for c in cols})
    buckets = {}
    for c in cols:
        buckets.setdefault(regime[c], []).append(c)
    print("[info] régime de masquage par colonne :")
    for (lbl, gid), cs in sorted(buckets.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        tag = lbl + (f"  [groupe {gid}]" if gid >= 0 else "")
        print(f"        {tag} : {cs}")

    # --- split train/val par ligne ---
    n_val_blocks = max(1, min(int(round(val_frac * n_folds)), n_folds - 1))
    print(f"[info] n_folds={n_folds}  val_frac={val_frac:.3f} -> "
          f"n_val_blocks={n_val_blocks} (val~{n_val_blocks / n_folds:.3f})")
    block_of_row = build_row_val_blocks(n_rows, n_folds, n_val_blocks, rng)

    os.makedirs(output_dir, exist_ok=True)
    col_pos = {c: df.columns.get_loc(c) for c in cols}
    obs_per_col = {c: int(df[c].notna().sum()) for c in cols}
    total_obs = sum(obs_per_col.values())
    n_cells_tot = n_rows * len(cols)
    summary = []

    for i in range(n_folds):
        fold_df = df.copy()
        mask = pd.DataFrame(False, index=df.index, columns=cols)

        # masque par CASE / contraint / taxonomique
        for col, (positions, folds) in cell_assign.items():
            sel = positions[folds == i]
            mask.iloc[sel, mask.columns.get_loc(col)] = True
            fold_df.iloc[sel, col_pos[col]] = np.nan

        # masque par LIGNE (groupes value_corr)
        for gi, group in enumerate(row_groups):
            sel_rows = np.flatnonzero(row_group_assign[gi] == i)
            for col in group:
                obs = df[col].notna().to_numpy()
                sel = sel_rows[obs[sel_rows]]
                mask.iloc[sel, mask.columns.get_loc(col)] = True
                fold_df.iloc[sel, col_pos[col]] = np.nan

        val_blocks = set((i + k) % n_folds for k in range(n_val_blocks))
        is_val = np.isin(block_of_row, list(val_blocks))
        fold_df["split"] = np.where(is_val, "val", "train")

        fold_df.to_csv(os.path.join(output_dir, f"dataset_fold_{i}.csv"), index=False)
        if save_mask:
            mask.to_csv(os.path.join(output_dir, f"test_mask_fold_{i}.csv"), index=False)

        n_test = int(mask.to_numpy().sum())
        n_nan_after = int(fold_df[cols].isna().to_numpy().sum())  # NaN origine + test
        summary.append({
            "fold": i,
            "n_test_cells": n_test,
            "pct_test_obs": round(100 * n_test / total_obs, 3) if total_obs else 0.0,
            "pct_nan_cols": round(100 * n_nan_after / n_cells_tot, 3) if n_cells_tot else 0.0,
            "n_val_rows": int(is_val.sum()),
            "n_train_rows": int((~is_val).sum()),
            "val_blocks": ",".join(map(str, sorted(val_blocks))),
            **{f"test[{c}]": int(mask[c].to_numpy().sum()) for c in cols},
        })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(output_dir, "folds_summary.csv"), index=False)

    grp_rows = [{"group_id": regime[c][1], "mode_masque": regime[c][0], "column": c}
                for c in cols]
    pd.DataFrame(grp_rows).to_csv(os.path.join(output_dir, "correlated_groups.csv"), index=False)
    if assoc_value is not None:
        assoc_value.to_csv(os.path.join(output_dir,
            "association_matrix_value.csv" if mode == "all" else "association_matrix.csv"))
    if assoc_presence is not None:
        assoc_presence.to_csv(os.path.join(output_dir,
            "association_matrix_presence.csv" if mode == "all" else "association_matrix.csv"))
    if mode == "all" and _all_trace is not None:
        vpart, ppart = _all_trace
        pd.DataFrame([{
            "column": c,
            "value_group": regime[c][1],
            "co_masque_valeur": ",".join(vpart[c]) or "-",
            "ecarte_presence": ",".join(ppart[c]) or "-",
            "base_taxo": taxon_col,
        } for c in cols]).to_csv(os.path.join(output_dir, "all_regime.csv"), index=False)

    # --- bilan des pourcentages (vérif du "au mieux") ---
    print(f"\n[bilan] % de cellules observées mises en TEST par fold "
          f"(cible ~{100 / n_folds:.1f}%) et % de NaN dans les colonnes d'intérêt :")
    print("  fold :", " ".join(f"{i:>5d}" for i in range(n_folds)))
    print("  test%:", " ".join(f"{r['pct_test_obs']:5.2f}" for r in summary))
    print("  nan% :", " ".join(f"{r['pct_nan_cols']:5.2f}" for r in summary))
    print(f"[bilan] test% par colonne sur les {n_folds} folds (min / moy / max) :")
    for c in cols:
        per = summary_df[f"test[{c}]"].to_numpy()
        tot = obs_per_col[c]
        pct = 100 * per / tot if tot else np.zeros_like(per, dtype=float)
        print(f"        {c}: obs={tot:5d}  {pct.min():5.2f} / {pct.mean():5.2f} / "
              f"{pct.max():5.2f}  %")

    print(f"[ok] {n_folds} folds écrits dans : {output_dir}")
    return summary_df



if __name__ == "__main__":

    csv = "raw/larve/full_with_images_species_level.csv"
    trait = pd.read_csv("raw/larve/full_with_images_species_level.csv")
    col = trait.columns[:22]


    make_folds(
        csv_path=csv, cols_of_interest=col, output_dir="datasets/larve/20_fold_presence", mode="presence_corr",
        n_folds=20, val_frac=0.15, seed=42, save_mask=True,
        corr_threshold=0.95,
        presence_threshold=0.8,
        # cat_cols=categorical_cols, num_cols=numerical_cols
    )