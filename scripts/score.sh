#!/usr/bin/env bash
# Score the settings of the paper with PrefixQ (CPU), after the GPU stages and the feature build:
#   python -m prefixq.features.build
#   bash scripts/score.sh <stage> [parallel processes, default 4]
#
# Stages (each writes EXP_ROOT/prefixq_scores/{tag}.npz; logs: $EXP_ROOT/logs/score_<stage>_{tag}.log):
#   in_domain     main matrix, out of fold on each setting's own labels: PrefixQ, PrefixQ-Lite, PrefixQ@8
#   label_free    main matrix without target labels, from the other models on the other datasets
#   heldout       the three held-out models without their labels, sources: the main matrix
#   new_family    the four new-family models without their labels, sources: the main and held-out models
#                 (requires the label-free features of the held-out models: run the heldout matrix first)
#   unseen_tasks  HotpotQA, MuSiQue, and DROP on the main, held-out, and new-family models without their
#                 labels, sources: the main matrix on its eight benchmarks
# Settings without a feature file are skipped; settings with fewer than ten correct or incorrect
# responses are skipped by prefixq.score. scikit-learn runs single-threaded in every process.
set -eu
source "$(dirname "$0")/env.sh"
STAGE="${1:?usage: score.sh <in_domain|label_free|heldout|new_family|unseen_tasks> [parallel processes]}"
JOBS="${2:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# one line per setting: tag, then the arguments of prefixq.score
"$PY" - "$STAGE" <<'PY' > "$EXP_ROOT/logs/score_$STAGE.jobs"
import sys

from prefixq import config as C
from prefixq.benchmarks import (DATASET_KEYS, HELDOUT_MODEL_KEYS, MODEL_KEYS, NEW_FAMILY_EXCLUDED_SOURCES,
                                NEW_FAMILY_MODEL_KEYS, UNSEEN_TASK_KEYS, tag_of)

stage = sys.argv[1]
if stage == "in_domain":
    jobs = [(tag_of(d, m), "") for d in DATASET_KEYS for m in MODEL_KEYS]
elif stage == "label_free":
    jobs = [(tag_of(d, m), "--label-free") for d in DATASET_KEYS for m in MODEL_KEYS]
elif stage == "heldout":
    jobs = [(tag_of(d, m, 1), "--label-free") for m in HELDOUT_MODEL_KEYS for d in DATASET_KEYS]
elif stage == "new_family":
    jobs = []
    for m in NEW_FAMILY_MODEL_KEYS:
        excluded = ",".join(NEW_FAMILY_EXCLUDED_SOURCES.get(m, []))
        extra = f" --exclude-models {excluded}" if excluded else ""
        jobs += [(tag_of(d, m, 1), "--label-free --sources main+heldout" + extra) for d in DATASET_KEYS]
elif stage == "unseen_tasks":
    models = MODEL_KEYS + HELDOUT_MODEL_KEYS + NEW_FAMILY_MODEL_KEYS
    jobs = [(tag_of(d, m, 1), "--label-free") for d in UNSEEN_TASK_KEYS for m in models]
else:
    sys.exit(f"unknown stage {stage}: in_domain, label_free, heldout, new_family, or unseen_tasks")
for tag, args in jobs:
    if (C.FEATURES / f"{tag}.npz").exists():
        print(tag, args)
PY
echo "[score] $STAGE: $(wc -l < "$EXP_ROOT/logs/score_$STAGE.jobs") settings, $JOBS processes"
export PY STAGE
# shellcheck disable=SC2016
xargs -P "$JOBS" -L 1 bash -c 'tag="$0"; log="$EXP_ROOT/logs/score_${STAGE}_${tag}.log"
  if "$PY" -m prefixq.score --tag "$tag" "$@" > "$log" 2>&1; then grep -h "AUROC" "$log" | grep -v "Lite\|@8" || true
  else echo "[score] skipped or failed: $tag ($(tail -n 1 "$log"))"; fi' < "$EXP_ROOT/logs/score_$STAGE.jobs"
