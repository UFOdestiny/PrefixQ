"""Fit and score PrefixQ on the feature blocks of a setting (CPU).

  python -m prefixq.score --tag math500_qwen8b_k8                    in-domain, out of fold
  python -m prefixq.score --tag math500_qwen32b_k1 --label-free      label-free transfer to the setting
  python -m prefixq.score --tag math500_r1q7_k1 --label-free --sources main+heldout --exclude-models qwen8b,qwen32b

In-domain: the stacked classifier is trained and scored out of fold on the setting's own labels
(5 shuffled 5-fold partitions, scores averaged; prefixq.classifier.stacked_oof) for PrefixQ, PrefixQ-Lite,
and, when the setting has K > 1 traces per question, PrefixQ@8 (sample-consensus features as
meta-classifier inputs).

Label-free: the classifier is fitted on the labeled source settings that share neither the dataset nor the
model of the target (which may be a model or a task outside the matrix), with level-preserving rank transfer
within every setting (prefixq.transfer.level_preserving): token-probability features ranked, query features
ranked and raw. PrefixQ@8 adds the sample-consensus features to the query features (main-matrix sources,
targets with K > 1). The source pool is the main matrix (`--sources main`, default) or the main matrix and the
three held-out models (`--sources main+heldout`, the protocol of the new-family models), optionally without
some models (`--exclude-models`). The target's labels are used only to report AUROC.

Writes EXP_ROOT/prefixq_scores/{tag}.npz with the labels y and one score array per variant (in-domain
variants by name, label-free ones with the suffix " (label-free)"); variants already in the file are kept.
Run single-threaded (OMP_NUM_THREADS=1).
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from prefixq import config as C
from prefixq.benchmarks import MIN_CLASS_COUNT, parse_tag
from prefixq.classifier import SEEDS, stack_fit_predict, stacked_oof
from prefixq.features.setting import load_setting
from prefixq.metrics import aurc, risk_at_coverage
from prefixq.store import save_npz_atomic
from prefixq.transfer import MODEL_MAJOR_POOLS, SOURCE_POOLS, eligible, level_preserving, load_settings, sources
from prefixq.views import consensus_f, lite_f, prefixq_f, token_f

VARIANTS = {"PrefixQ": (prefixq_f, ()), "PrefixQ-Lite": (lite_f, ("ALTERNATIVE_END",))}
NEEDS = ("INTERMEDIATE_4", "TFT", "ALTERNATIVE")  # blocks of the intermediate-answer and alternative caches


def traces_per_question(tag):
    return int(tag.rsplit("_k", 1)[1])


def in_domain(tag, B, y, seeds=SEEDS):
    """{variant: out-of-fold scores} of one setting."""
    out = {}
    for name, (view, needs) in VARIANTS.items():
        if all(k in B for k in needs):
            X = view(B)
            out[name] = stacked_oof([(X, "lr"), (X, "gb")], None, y, seeds)
    if traces_per_question(tag) > 1:
        X = prefixq_f(B)
        out["PrefixQ@8"] = stacked_oof([(X, "lr"), (X, "gb")], consensus_f(B), y, seeds)
    return {k: v for k, v in out.items() if v is not None}


def label_free(tag, B, pool="main", exclude=()):
    """{variant (label-free): scores} of one setting, from the LOMDO source settings of a source pool with
    level-preserving rank transfer."""
    d, m = parse_tag(tag)
    models = [x for x in SOURCE_POOLS[pool] if x not in exclude]
    cells = load_settings(models, NEEDS if pool != "main" else (), model_major=pool in MODEL_MAJOR_POOLS)
    src = sources(cells, d, m, "lomdo")
    if not src:
        raise SystemExit(f"no source settings for {tag}: build the features of the source models first")
    n_token = token_f(B).shape[1]
    views = dict(VARIANTS)
    if traces_per_question(tag) > 1 and all("SC" in cells[s] and "SAMP" in cells[s] for s in src):
        views["PrefixQ@8"] = (lambda X: np.hstack([prefixq_f(X), consensus_f(X)]), ())
    ytr = np.concatenate([cells[s]["y"] for s in src]).astype(int)
    out = {}
    for name, (view, needs) in views.items():
        if all(k in B for k in needs) and all(k in cells[s] for s in src for k in needs):
            Xtr = np.vstack([level_preserving(view(cells[s]), n_token) for s in src])
            out[f"{name} (label-free)"] = stack_fit_predict(Xtr, ytr, level_preserving(view(B), n_token))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="cache tag of the setting, e.g. math500_qwen8b_k8")
    ap.add_argument("--label-free", action="store_true", help="transfer from the source settings instead")
    ap.add_argument("--sources", default="main", choices=list(SOURCE_POOLS), help="label-free: source pool")
    ap.add_argument("--exclude-models", default="", help="label-free: comma-separated source models to leave out")
    ap.add_argument("--quick", action="store_true", help="in-domain: one outer partition instead of five")
    args = ap.parse_args()
    B = load_setting(args.tag)
    missing = [k for k in NEEDS if k not in B]
    if missing:
        raise SystemExit(f"{args.tag}: missing blocks {missing}; run intermediate_answers and alternatives first")
    if not eligible(B):
        raise SystemExit(f"{args.tag}: fewer than {MIN_CLASS_COUNT} correct or incorrect responses, not scored")
    y = B["y"].astype(int)
    exclude = set(filter(None, args.exclude_models.split(",")))
    scores = (
        label_free(args.tag, B, args.sources, exclude)
        if args.label_free
        else in_domain(args.tag, B, y, SEEDS[:1] if args.quick else SEEDS)
    )
    path = C.PREFIXQ_SCORES / f"{args.tag}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    out.update({"y": y, **scores})
    save_npz_atomic(path, **out)
    for name, s in scores.items():
        auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
        print(f"[score] {args.tag} {name}: AUROC {auc:.3f}  AURC {aurc(s, y):.3f}  Risk@10% {risk_at_coverage(s, y, 0.1):.3f}")
    print(f"[score] saved -> {path}")


if __name__ == "__main__":
    main()
