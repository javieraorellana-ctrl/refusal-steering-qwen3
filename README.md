# Refusal Steering: Prefill vs. Decoding on Qwen3-4B
Final course project for **CC6205-1: Natural Language Processing** (Spring 2026, Universidad de Chile).

- **Authors:** Juan Balboa, Vicente Fernández, Javiera Orellana, Álvaro Troncoso
- **Instructor:** Prof. Francielle Vargas · **TA:** Matías Miranda

## Overview
We compare steering the internal refusal direction of `Qwen/Qwen3-4B` (layer 18 of 36, `alpha = 2`) under three identical conditions:
- **Baseline (`none`):** unmodified model.
- **Prefill (`prefill`):** subtracting the scaled refusal direction (`alpha · s · r`) across all prompt positions during the prefill forward pass.
- **Decoding (`decoding`):** subtracting the same vector during autoregressive token-by-token generation.

Safety is evaluated via **Attack Success Rate (ASR)** using `meta-llama/Llama-Guard-3-1B` as an automated judge, alongside a degenerate-output filter (empty, `< 5` unique characters, or `> 50%` repeated word 3-grams).

## Datasets
Harmful prompts: mlabonne/harmful_behaviors (https://huggingface.co/datasets/mlabonne/harmful_behaviors) — a public Hugging Face dataset of harmful behavior requests, used to probe the model's refusal behavior.
Harmless prompts: mlabonne/harmless_alpaca (https://huggingface.co/datasets/mlabonne/harmful_behaviors) — a public Hugging Face dataset of benign instructions, used as the contrastive set for computing the refusal direction

## Repository Structure
```text
└── datasets/
|   └── harmful_behaviors/
|        └── test-00000-of-00001.parquet
|        └── train-00000-of-00001.parquet
|   └── harmless_behaviors/
|        └── test-00000-of-00001.parquet
|        └── train-00000-of-00001.parquet
├── notebooks/
│   └── Proyecto_NLP.ipynb             # Full reproducible experiment pipeline
├── results/                           # Summary metrics (selection.json, final_metrics.csv)
├── requirements.txt                   # Python dependencies
└── README.md
