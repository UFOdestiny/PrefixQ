# PrefixQ: Reasoning Prefix Queries for Transferable Confidence Estimation without Target Labels

PrefixQ scores the correctness of a reasoning model's answer, including for a newly deployed model that has no
labeled responses. It queries the frozen model at cached prefixes of its completed reasoning trace, combines the
answers to these queries with token-probability features of the original generation in a stacked classifier, and
transfers the classifier from labeled source models to a new model with level-preserving rank transfer.

<p align="center"><img src="assets/framework.png" width="100%" alt="PrefixQ overview"></p>

## Method

PrefixQ has four modules (Section 3 of the paper):

- **Reasoning prefix querying** (query features φ_A). At checkpoints of the reasoning trace and at its end, the
  frozen model is asked for its **intermediate answer** (incorrect responses converge on their final answer *a*
  later), the **likelihood of *a*** is read by teacher forcing, and the model is asked for an **alternative
  answer** if *a* were wrong; the share and margin of *a* against these alternatives are lower when *a* is
  incorrect. Every query continues the cached trace and decodes at most 32 tokens, so the queries add 13% to
  generation time (median over models).
- **Token-probability feature extraction** (φ_P): position-bin means of token log-probabilities and entropies,
  global and answer-region statistics, and the output length, read from the original generation without
  extra decoding.
- **Level-preserving rank transfer**: to score a new model without its labels, the classifier is fitted on
  labeled responses of other models to other datasets, with φ* = [R(φ_P); R(φ_A); φ_A] in every setting:
  token-probability features are replaced by their within-setting mid-ranks, which removes model-specific
  scales, and query features enter both ranked and raw, since their level is shared across models and carries
  the new model's accuracy.
- **Stacked confidence estimation**: logistic regression and gradient-boosted trees on φ* (on φ = [φ_A; φ_P]
  when trained in-domain), combined by a logistic meta-classifier. The mean score over a batch of the new
  model's responses estimates its accuracy.

Variants: **PrefixQ-Lite** keeps a minimal set of queries (greedy intermediate answers at four checkpoints, the
likelihood of *a*, and the alternative at the end of the trace); **PrefixQ@8** adds the consensus of eight
sampled traces.

## Results

Macro AUROC without any label of the target model or dataset (Tables 1, 2, and 20 of the paper):

| Settings | PrefixQ | Token probs. + early-exit signals |
| --- | :---: | :---: |
| 8 benchmarks × 4 main models (30 settings) | **0.825** | 0.801 |
| Held-out model Qwen3-32B | **0.852** | 0.830 |
| Held-out model gpt-oss-120b | **0.835** | 0.831 |
| Held-out model Falcon3-7B-Instruct | **0.789** | 0.764 |
| New-family model R1-Distill-Qwen-7B | **0.815** | 0.789 |
| New-family model Granite-3.3-8B-Instruct | **0.781** | 0.750 |
| New-family model Phi-4-mini-reasoning | **0.833** | 0.823 |
| New-family model SmolLM3-3B | **0.832** | 0.813 |
| 3 unseen task types × all 11 models (33 settings) | **0.776** | 0.758 |

New-family models belong to families absent from all sources and are scored by the frozen method. On the main
settings, label-free PrefixQ also exceeds token probabilities with early-exit signals trained on the target's
labels (0.815).
Label-free PrefixQ@8 reaches 0.895 on the main settings, against 0.869 for self-consistency over eight samples.
Trained in-domain on the target's labels (out of fold), PrefixQ reaches 0.836 and PrefixQ@8 0.891.

## Contents

- `prefixq/pipeline/`: the GPU stages (vLLM) that generate the traces and run the prefix queries, and a
  resumable job queue over the evaluation matrices of the paper.
- `prefixq/features/`: the feature blocks of a setting (token probabilities, intermediate answers, answer
  likelihood, alternative answers, sample consensus).
- `prefixq/score.py`: in-domain scoring (out of fold) and label-free scoring with level-preserving rank transfer
  for PrefixQ, PrefixQ-Lite, and PrefixQ@8.
- `scripts/`: the benchmark download (pinned Hub revisions that reproduce the paper's question sets), the GPU
  queue launchers, and one scoring stage per experiment.

## Installation

Python 3.10 or newer:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

The GPU stages also need `torch>=2.9`, `transformers>=4.57`, and `vllm>=0.11` in a CUDA environment. The
feature and scoring stages run on CPU.

## Configuration

All paths come from `.env`. Copy the template and edit it; variables exported in the shell take precedence,
relative paths resolve against the repository root, and `PREFIXQ_ENV_FILE` selects another file.

```bash
cp .env.example .env
python -m prefixq.config        # print the resolved paths
```

| Variable | Default | Content |
| --- | --- | --- |
| `MODELS_ROOT` | `models` | One folder per model, named as in `prefixq/backbones.py` |
| `DATASETS_ROOT` | `data` | Benchmark mirrors written by `scripts/download_data.py` |
| `EXP_ROOT` | `outputs` | Generations, query caches, features, scores, and logs |
| `PYTHON` | `python` | Interpreter used by the Bash launchers |
| `HF_HOME` | unset | Hugging Face cache for the dataset download |
| `QUEUE_START_DELAY` | `30` | Seconds between queue workers starting on different GPUs |

## Data and models

| Role | Models (folder under `MODELS_ROOT`) | Traces per question |
| --- | --- | :---: |
| Main models (labeled sources and targets) | `Qwen3-8B` (thinking), `Llama-3.1-8B-Instruct`, `Ministral-8B-Instruct-2410`, `gpt-oss-20b` (medium effort) | 8 |
| Held-out models (targets) | `Qwen3-32B`, `gpt-oss-120b`, `Falcon3-7B-Instruct` | 1 |
| New-family models (targets; sources: main and held-out models) | `R1-Distill-Qwen-7B`, `granite-3.3-8b-instruct`, `Phi-4-mini-reasoning`, `SmolLM3-3B` (thinking) | 1 |

| Role | Benchmarks |
| --- | --- |
| Main benchmarks | GSM8K, MATH500, Minerva-Math, OlympiadBench (581 text-only questions), AIME 2024–2026, GPQA-Diamond, MMLU-Pro (1,000 questions), TriviaQA (982 questions) |
| Unseen task types | HotpotQA (bridge questions with 10 paragraphs), MuSiQue-Ans (20 paragraphs), DROP (numerical answers); 1,000 questions each |

Download the benchmarks from the Hugging Face Hub at the revisions used in the paper. GPQA is gated: accept its
terms on the Hub and run `huggingface-cli login` first.

```bash
python scripts/download_data.py                  # all benchmarks, or --only math500,gsm8k
```

## Running the pipeline

### One setting

A setting is one benchmark answered by one model; its cache tag is `{dataset}_{model}_k{K}`.

```bash
TAG=math500_qwen8b_k8
python -m prefixq.pipeline.generate --model qwen8b --dataset math500 --tag $TAG --k 8
for stage in endpoint intermediate_answers alternatives; do
  python -m prefixq.pipeline.$stage --gen-tag $TAG
done
python -m prefixq.features.build --tags $TAG
OMP_NUM_THREADS=1 python -m prefixq.score --tag $TAG                 # in-domain, out of fold
```

To score a new model without its labels, build the features of the main matrix first (next section), then
generate and query the new model once per question and pass `--label-free`:

```bash
TAG=math500_qwen32b_k1
python -m prefixq.pipeline.generate --model qwen32b --dataset math500 --tag $TAG --k 1
for stage in endpoint intermediate_answers alternatives; do
  python -m prefixq.pipeline.$stage --gen-tag $TAG
done
python -m prefixq.features.build --tags $TAG
OMP_NUM_THREADS=1 python -m prefixq.score --tag $TAG --label-free
```

The sources are the labeled settings that share neither the target's model nor its dataset; the target's
labels are read only to report AUROC. `--sources main+heldout` adds the held-out models to the source pool, and
`--exclude-models` leaves models out of it. A new model needs an entry in `prefixq/backbones.py` (chat format
and the marker that ends its reasoning). Every module prints its options with `--help`.

### All settings of the paper

The job queue builds the settings of each matrix from the registries in `prefixq/benchmarks.py`:

| Matrix | Settings |
| --- | --- |
| `main` | 8 benchmarks × 4 main models, 8 traces per question |
| `heldout` | 8 benchmarks × 3 held-out models, one trace per question |
| `new_family` | 8 benchmarks × 4 new-family models, one trace per question |
| `unseen_tasks` | 3 unseen task types × all 11 models, one trace per question |

Start one worker per GPU. Workers share the queue through lock directories under `EXP_ROOT/locks`, and every
stage skips outputs that already exist, so the queue can be restarted at any time:

```bash
bash scripts/run_queue.sh main,heldout,new_family,unseen_tasks 0,1,2,3
bash scripts/queue_status.sh                                  # progress and failed jobs
python -m prefixq.pipeline.queue main --list                  # the jobs and their state
bash scripts/run_stage.sh alternatives 0 math500_qwen8b_k8    # one stage outside the queue
```

Then build the features and run the scoring stages on CPU (one process per setting, scikit-learn
single-threaded; the second argument sets the number of parallel processes):

```bash
python -m prefixq.features.build
bash scripts/score.sh in_domain 4       # main matrix, trained on each setting's own labels (Table 3)
bash scripts/score.sh label_free 4      # main matrix without target labels (Table 1)
bash scripts/score.sh heldout 4         # held-out models (Table 2)
bash scripts/score.sh new_family 4      # new-family models, sources: main and held-out models (Table 2)
bash scripts/score.sh unseen_tasks 4    # unseen task types (Appendix G)
```

Each setting's scores are written to `EXP_ROOT/prefixq_scores/{tag}.npz`, with the labels `y` and one array per
variant:

| Key | Variant |
| --- | --- |
| `PrefixQ` | Prefix queries and token probabilities, trained in-domain out of fold (5 shuffled 5-fold partitions) |
| `PrefixQ-Lite` | Minimal queries: greedy intermediate answers at four checkpoints, likelihood of *a*, alternative at the end |
| `PrefixQ@8` | PrefixQ with the sample-consensus features of eight traces as meta-classifier inputs (main matrix) |
| `PrefixQ (label-free)` | PrefixQ fitted on the source settings with level-preserving rank transfer |
| `PrefixQ-Lite (label-free)` | PrefixQ-Lite, label-free |
| `PrefixQ@8 (label-free)` | PrefixQ with the sample-consensus features as further ranked and raw inputs, label-free (main matrix) |

Settings with fewer than ten correct or ten incorrect responses are not scored. The GPU stages of the paper ran
on NVIDIA H200 GPUs.

## Repository layout

```
prefixq/
  config.py        paths from .env
  benchmarks.py    benchmarks, models, and the matrices of the paper
  backbones.py     chat formats and reasoning markers of the models
  datasets.py      benchmark loaders
  prompts.py       generation prompts and the answer cue
  answers.py       answer extraction, equivalence, and verification
  pipeline/        GPU stages (vLLM): generate, endpoint, intermediate_answers, alternatives, and the job queue
  features/        feature blocks: token probabilities, intermediate answers, alternative answers, consensus
  views.py         feature sets of PrefixQ, PrefixQ-Lite, and PrefixQ@8
  classifier.py    stacked classifier and the out-of-fold protocol
  transfer.py      source settings and level-preserving rank transfer
  score.py         in-domain and label-free scoring
  metrics.py       AURC, risk at coverage, Brier score, and ECE
scripts/           dataset download, GPU queue launchers, and scoring stages
assets/            figures for this README
```

## License

Code: [MIT](LICENSE). Models and datasets keep their own licenses and access terms.
