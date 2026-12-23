"""Label-free transfer to a new model: source settings and level-preserving rank transfer.

A rank feature replaces a feature, in source and target settings alike, by its within-setting mid-rank
(empirical distribution function) over that setting's responses, computed without labels. It is invariant
to any strictly increasing per-model transform of the raw feature (length budgets, tokenizers, entropy
levels), which a classifier fitted on other models cannot correct. Level-preserving rank transfer ranks the
token-probability features phi_P and keeps the query features phi_A both ranked and raw,
phi* = [R(phi_P); R(phi_A); phi_A], since the query features are measured on a scale shared across models
and their level carries the new model's accuracy.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from prefixq import config as C
from prefixq.benchmarks import DATASET_KEYS, HELDOUT_MODEL_KEYS, K, MATH_DATASETS, MIN_CLASS_COUNT, MODEL_KEYS, tag_of
from prefixq.features.setting import load_setting


def rank_norm(X):
    """Within-setting mid-rank of every column, scaled to (0, 1) (NaNs kept for imputation)."""
    X = np.asarray(X, float).copy()
    X[~np.isfinite(X)] = np.nan
    out = np.full_like(X, np.nan)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        if ok.sum() > 1:
            out[ok, j] = (rankdata(X[ok, j]) - 0.5) / ok.sum()
    return out


def level_preserving(X, n_token):
    """phi* of one setting: the first n_token columns (phi_P) ranked, the remaining columns ranked and raw."""
    X = np.asarray(X, float).copy()
    X[~np.isfinite(X)] = np.nan
    P, A = X[:, :n_token], X[:, n_token:]
    parts = [rank_norm(P)] if P.shape[1] else []
    if A.shape[1]:
        parts += [rank_norm(A), A]
    return np.hstack(parts)


def eligible(B):
    """At least MIN_CLASS_COUNT correct and incorrect responses."""
    y = B["y"]
    return min(y.sum(), (1 - y).sum()) >= MIN_CLASS_COUNT


def load_settings(models=None, needs=(), model_major=False):
    """Feature blocks of every eligible setting on the eight benchmarks, keyed by (dataset, model): the main
    matrix by default (K traces per question), or the given models (main models with K, others with one trace).
    Settings that lack any block in `needs` are skipped.

    The keys run over the datasets and, within each, over the models, or over the models first with
    `model_major`. This is the order in which source rows are stacked, and the inner folds of the stacked
    classifier (prefixq.classifier.stack_fit) depend on it."""
    models = models or MODEL_KEYS
    pairs = [(d, m) for m in models for d in DATASET_KEYS] if model_major else [(d, m) for d in DATASET_KEYS for m in models]
    cells = {}
    for d, m in pairs:
        tag = tag_of(d, m, K if m in MODEL_KEYS else 1)
        if (C.FEATURES / f"{tag}.npz").exists():
            B = load_setting(tag)
            if eligible(B) and all(b in B for b in needs):
                cells[(d, m)] = B
    return cells


SOURCE_POOLS = {
    "main": MODEL_KEYS,  # the four main models (all label-free results except the new-family models)
    "main+heldout": MODEL_KEYS + HELDOUT_MODEL_KEYS,  # also the three held-out models (new-family models)
}
MODEL_MAJOR_POOLS = {"main+heldout"}  # pools whose source settings are stacked model by model


def sources(cells, d, m, protocol):
    """Source settings for the target (d, m): no shared model and dataset (lomdo), additionally no
    shared task family (lomfo), no shared model (lomo), or no shared dataset (lodo)."""
    fam = lambda x: x in MATH_DATASETS
    keep = {
        "lomdo": lambda k: k[0] != d and k[1] != m,
        "lomfo": lambda k: k[1] != m and fam(k[0]) != fam(d),
        "lomo": lambda k: k[1] != m,
        "lodo": lambda k: k[0] != d,
    }[protocol]
    return [k for k in cells if keep(k)]
