"""PrefixQ: confidence estimation by querying reasoning prefixes, without target-model labels.

PrefixQ queries the same frozen model at cached prefixes of a completed reasoning trace:
which answer it would give now (intermediate answers), how likely its final answer a is (answer
likelihood), and which answer it would give if a were wrong (alternative answers). These query features,
with token-probability features of the original generation, feed a stacked logistic-regression and
gradient-boosting classifier. For a new model without labels, the classifier is fitted on other models'
labeled responses with level-preserving rank transfer: within every setting, token-probability features are
replaced by their ranks, and query features enter both ranked and raw.

Correctness labels come from deterministic answer checkers (math_verify, option letters, alias match).

  prefixq.config, prefixq.benchmarks, prefixq.backbones, prefixq.datasets, prefixq.prompts, prefixq.answers,
  prefixq.metrics, prefixq.store    shared building blocks
  prefixq.pipeline                 GPU stages: generation and the queries (vLLM) and the job queue
  prefixq.features                 CPU: feature blocks of a setting
  prefixq.views, prefixq.classifier, prefixq.transfer, prefixq.score
                                  feature views, the stacked classifier, rank features, and scoring
"""
