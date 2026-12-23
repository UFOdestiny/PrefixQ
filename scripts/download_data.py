"""Download the benchmark files into DATASETS_ROOT (flat mirrors `org_name/`, as read by
prefixq.datasets). Requires `huggingface_hub`; GPQA is gated, so accept its terms on the Hub
and log in (`huggingface-cli login`) first.

  python scripts/download_data.py [--only gsm8k,math500,...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefixq.config import DATASETS_ROOT

# benchmark tags (prefixq.datasets) -> (Hub dataset repo, revision, files to fetch); the revisions pin the
# versions of the paper (MathArena/aime_2026 later corrected two problem statements)
SOURCES = {
    "gsm8k": [("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-*.parquet"])],
    "math500": [("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ["test.jsonl"])],
    "minerva": [("math-ai/minervamath", "ee46ddc498933b1977577953250ca5c66be64f96", ["test.jsonl"])],
    "olympiad": [("math-ai/olympiadbench", "4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84", ["test.parquet"])],
    "aime3": [
        ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103", ["test-*.parquet"]),
        ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", ["test.jsonl"]),
        ("MathArena/aime_2026", "d2de22f3c656b4f56cf8981212186377d1e23bc3", ["data/train-*.parquet"]),
    ],
    "gpqa_diamond": [("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6", ["gpqa_diamond.csv"])],
    "mmlupro": [("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", ["data/test-*.parquet"])],
    "triviaqa": [("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f", ["rc.nocontext/validation-*.parquet"])],
    # unseen task types
    "hotpotqa": [("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", ["distractor/validation-*.parquet"])],
    "musique": [("dgslibisey/MuSiQue", "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321", ["musique_ans_v1.0_dev.jsonl"])],
    "drop": [("ucinlp/drop", "95cda593fae71b60b5b19f82de3fcf3298c1239c", ["data/validation-*.parquet"])],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma list of benchmark tags (default: all)")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    tags = args.only.split(",") if args.only else list(SOURCES)
    for tag in tags:
        for repo, revision, patterns in SOURCES[tag]:
            dest = DATASETS_ROOT / repo.replace("/", "_", 1)
            print(f"[data] {tag}: {repo}@{revision[:8]} -> {dest}")
            snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=dest, allow_patterns=patterns)


if __name__ == "__main__":
    main()
