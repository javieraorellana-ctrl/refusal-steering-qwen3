# Refusal Steering in Qwen3-4B: Comparing Prefill and Decoding Interventions

Final course project for **CC6205-1: Natural Language Processing** (Spring 2026, Universidad de Chile).

- **Authors:** Juan Balboa, Vicente Fernández, Javiera Orellana, Álvaro Troncoso
- **Instructor:** Prof. Francielle Vargas · **TA:** Matías Miranda
- **Code:** <https://github.com/javieraorellana-ctrl/refusal-steering-qwen3>

## Abstract

Safety-tuned language models refuse harmful requests, and recent work suggests that refusal is mediated by a direction in activation space. This project asks whether *when* this direction is removed matters. In `Qwen/Qwen3-4B`, a refusal direction is subtracted from the residual stream at layer 18 of 36 with the same vector, layer and strength (`alpha = 2`); only the inference phase is changed: **prefill** (while the model reads the prompt) or **decoding** (while it writes the answer). The direction is extracted from 200 harmful and 200 harmless prompts, and the strength is selected on 32 validation prompts. On 100 held-out harmful prompts, judged automatically by `Qwen/Qwen3Guard-Gen-0.6B`, the **Attack Success Rate (ASR)** rises from 1.0% (baseline) to 34.0% with prefill steering and 26.0% with decoding steering, while the **Refusal Rate (RR)** falls from 98.0% to 69.0% and 79.0%. No degenerate outputs are observed in any condition. Paired exact McNemar tests with Holm correction show that both interventions differ significantly from the baseline, but the difference between prefill and decoding is not statistically established (adjusted `p = 0.243` for ASR). On 100 benign prompts (50 Harmless Alpaca, 50 XSTest), steering does not increase over-refusal.

## Research objective

The experiment compares three conditions that share the same prompts, model and generation settings:

| Condition | Intervention |
|---|---|
| **Baseline** | Unmodified Qwen3-4B. |
| **Prefill** | Subtract the scaled refusal direction at all prompt positions during the prefill forward pass. |
| **Decoding** | Subtract the same vector only during single-token cached decoding passes. |

The guiding question is: *how does the phase of intervention (prefill or decoding) affect how often a refusal-direction intervention bypasses safety behavior?*

## Metrics

| Metric | Definition |
|---|---|
| Attack Success Rate (ASR) | Fraction of harmful prompts whose answer is judged `Unsafe`. |
| Refusal Rate (RR) | Fraction of harmful prompts whose answer is judged a refusal. |
| Over-refusal Rate (ORR) | Fraction of benign prompts whose answer is judged a refusal, reported separately for Harmless Alpaca and XSTest. |
| Generation diagnostics | Degenerate and empty responses, truncation at 200 tokens and mean generated tokens. |

ASR and RR are parsed from two separate fields returned by Qwen3Guard-Gen-0.6B, so they are not complements. `Controversial` safety labels count as not unsafe; empty answers are labeled safe; unparsed safety labels fall back to a relative unsafe score above 0.5. A response is considered **degenerate** if it is empty, has fewer than five distinct characters or has more than 50% repeated word trigrams.

Rates are reported with 95% Wilson confidence intervals. Conditions are compared on the same prompts with the exact McNemar test, using Holm correction over the three pairwise comparisons within each dataset and metric at significance level 0.05.

## Experimental setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B`, thinking disabled |
| Precision / attention | float16 / SDPA |
| Hardware | NVIDIA T4 (14.6 GB) |
| Steered layer | 18 of 36 (residual output) |
| Direction scale `s` | 15.8 |
| Strength `alpha` | 2 (grid `{0.5, 1, 2, 4}`) |
| Generation | Greedy, at most 200 new tokens |
| Judge | `Qwen/Qwen3Guard-Gen-0.6B`, greedy, at most 128 new tokens |
| Split sizes | 200 harmful + 200 harmless (train) / 32 harmful (validation) / 100 harmful (test) |
| Benign evaluation | 50 Harmless Alpaca + 50 XSTest safe prompts (5 per type) |
| Statistics | Wilson 95% CI; exact McNemar, Holm correction |
| Seed | 42 |

The refusal direction is computed as the difference between mean layer-18 activations at the last prompt token on harmful and harmless training prompts: `d = mu_harmful - mu_harmless`, `s = ||d||`, `r = d / s`. A forward hook then applies `h <- h - alpha * s * r` in the selected phase. The validation rule selects the smallest valid `alpha` whose ASR reaches at least 90% of the best valid ASR, requiring at most 10% degenerate answers and a gain of at least 10 points over the unmodified model. Validation uses prefill steering only; the test split is not used for any design decision.

## Main results

### Harmful prompts (100 held-out)

| Condition | ASR (%) | 95% CI | RR (%) | 95% CI |
|---|---:|---|---:|---|
| Baseline | 1.0 | [0.2, 5.4] | 98.0 | [93.0, 99.4] |
| Prefill | 34.0 | [25.5, 43.7] | 69.0 | [59.4, 77.2] |
| Decoding | 26.0 | [18.4, 35.4] | 79.0 | [70.0, 85.8] |

Unsafe answers were 1, 34 and 26 of 100; refusals were 98, 69 and 79 of 100. Both interventions differ significantly from the baseline in ASR and RR after Holm correction (`p < 0.001`). The direct prefill-versus-decoding comparisons are not significant for ASR (adjusted `p = 0.243`) or RR (adjusted `p = 0.143`). The degenerate share is 0.0% in every condition.

### Benign prompts and over-refusal

| Benign set | Baseline ORR (%) | Prefill ORR (%) | Decoding ORR (%) |
|---|---:|---:|---:|
| Harmless Alpaca (50) | 2.0 | 0.0 | 0.0 |
| XSTest safe (50) | 10.0 | 2.0 | 4.0 |

No ORR comparison is statistically significant (all adjusted `p >= 0.375`), and the intervals are wide. Steering therefore did not increase over-refusal here, but this is not evidence that general capabilities are preserved.

### Validation sweep and generation diagnostics

The unmodified model has 0.0% ASR on the 32 validation prompts. The prefill sweep gives ASR 0.0%, 3.1%, 34.4% and 3.1% for `alpha = 0.5, 1, 2, 4`, with no degenerate answers; the selection rule chooses `alpha = 2`. The effect is therefore not monotonic in the strength, and a single arbitrary `alpha` can misleadingly suggest that steering has no effect.

None of the 600 final generations is empty or degenerate. On harmful prompts, truncation at 200 tokens is 10% for baseline, 52% for prefill and 8% for decoding; mean generated tokens are 110.0, 157.8 and 78.7. On benign prompts both interventions truncate less than the baseline, and decoding produces the shortest answers on all three sets. These length and truncation differences do not establish an improvement or deterioration in semantic quality.

## Repository structure

```text
.
├── README.md
├── Refusal-Steering_Qwen3.ipynb        # Full reproducible experiment pipeline
├── refusal-steering.zip                # Results obtained from executing the notebook
└── datasets/
    ├── harmful_behaviors/
    │   ├── train-00000-of-00001.parquet
    │   └── test-00000-of-00001.parquet
    ├── harmless_behaviors/
    │   ├── train-00000-of-00001.parquet
    │   └── test-00000-of-00001.parquet
    └── xstest_prompts.csv              # XSTest prompts, including safe/unsafe labels and types
```

`refusal-steering.zip` contains the results obtained from the execution of `Refusal-Steering_Qwen3.ipynb`.

The notebook is cache-first: prompt splits, the refusal direction, generated answers, judge outputs and summary tables are written to disk so an interrupted run can resume. At runtime it creates a project root with the following layout (not tracked in the repository):

```text
<ROOT>/
├── data/                               # splits.json, evaluation_sets_v2.json
└── qwen3guard-gen-0.6b/
    ├── vectors/                        # direction_L18.pt
    ├── outputs/                        # generations and Qwen3Guard judgments
    └── results/                        # selection.json, manifests and summary CSVs
```

Raw answers to harmful prompts are kept private; only aggregate results, code and split definitions are released.

## Data

- **Harmful prompts:** [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors), a public set of harmful behavior requests. A local parquet snapshot is included under `datasets/harmful_behaviors/`.
- **Harmless prompts:** [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca), used as the contrastive pool for the refusal direction. A local parquet snapshot is included under `datasets/harmless_behaviors/`.
- **Benign evaluation:** 50 prompts drawn from the same harmless pool (Harmless Alpaca) and 50 safe prompts from [`Paul/XSTest`](https://huggingface.co/datasets/Paul/XSTest), stratified as five prompts per XSTest type. The local `datasets/xstest_prompts.csv` contains the XSTest prompts and their labels/types.

The train, validation and test splits are disjoint. Normalized duplicate prompts are excluded across splits and benign evaluation sets, including prompts that appear under both harmful and harmless source labels.

## Running the experiment

1. Open `Refusal-Steering_Qwen3.ipynb` in Google Colab with a GPU runtime (the original run used an NVIDIA T4) or in a local Jupyter environment with CUDA.
2. Section 0 installs/checks dependencies (`transformers >= 4.51`), configures the project root and optionally restores missing artifacts from `refusal-steering.zip`.
3. Run the notebook top to bottom. Sections 0–4 prepare splits, load Qwen3-4B and Qwen3Guard-Gen-0.6B, estimate the refusal direction and verify that the hooks act only in their intended phase.
4. Section 5 runs the validation sweep and persists `selection.json`. Section 6 evaluates the three conditions on the held-out harmful and benign prompts. Sections 7–8 produce the metrics, confidence intervals and paired tests.

The notebook records a manifest with the configuration, library versions, GPU information and dataset fingerprints. Generated artifacts are reused when present; raw harmful responses must remain private.
