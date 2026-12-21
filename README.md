# Transformer-Based Sentiment Analysis

**Fine-tuning ModernBERT and DistilBERT on IMDb**

Academic project completed as part of the MSc in Language Technology at the National and Kapodistrian University of Athens.

## Overview

This project implements supervised binary sentiment classification of IMDb movie reviews using pretrained Transformer models. It focuses on model-specific tokenization, fine-tuning, validation-based checkpoint selection and evaluation on a held-out test split.

The original assignment contains a recorded ModernBERT result. This repository also provides a corrected independent training and evaluation pipeline for DistilBERT. **The corrected two-model comparison is pending execution.** No new DistilBERT result is claimed.

## Dataset and methodology

| Component | Configuration |
| --- | --- |
| Dataset | [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) |
| Task | Binary text classification: negative / positive review |
| Training split | 22,500 reviews (90% of the official train split) |
| Validation split | 2,500 reviews (10% of the official train split) |
| Held-out test split | 25,000 reviews (official test split) |
| Models | [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), [DistilBERT-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) |
| Tokenization | Separate pretrained tokenizer for each model; max. 256 tokens |
| Padding | Dynamic padding at batch time |
| Learning rate | 2 × 10⁻⁵ |
| Training epochs | 3 in full mode |
| Effective batch size | 32 per device (batch 8, accumulation 4) |
| Optimizer | PyTorch AdamW |
| Mixed precision | FP16 when CUDA is available |
| Checkpoint selection | Highest validation macro F1 |
| Random seed | 42 |

The updated workflow shares the training configuration and raw data splits across both models while creating an independent model, tokenizer, collator and Trainer for each. The optimizer and per-device batch settings have been standardized relative to the original assignment to support a consistent comparison. This is not an exact reproduction of the original training environment.

### Pipeline

1. Load and split the IMDb dataset.
2. Tokenize the same raw train, validation and test samples independently for each model.
3. Fine-tune the pretrained encoder for binary sentiment classification.
4. Save and select the best checkpoint using validation macro F1.
5. Evaluate the selected checkpoint on the separate test set.
6. Export test metrics, predictions, confusion matrices and training logs.

## Recorded results

The following values come from the original assignment's saved output on the 25,000-review official test set, **before the updated pipeline was prepared**.

| Model | Test reviews | Accuracy | Macro F1 | Status |
| --- | ---: | ---: | ---: | --- |
| ModernBERT-base | 25,000 | **94.00%** | **0.9400** | Historical recorded result |
| DistilBERT-base-uncased | — | — | — | Corrected experiment pending |

![ModernBERT test accuracy and macro F1 in the original recorded run](figures/modernbert_test_metrics.png)

See [historical_modernbert_results.csv](results/historical_modernbert_results.csv) for the recorded metrics at their original precision.

- **Accuracy:** fraction of correctly classified reviews.
- **Macro F1:** unweighted mean of the per-class F1-scores.

### Why DistilBERT results are pending

The original notebook initialized a separate DistilBERT trainer but subsequently invoked the ModernBERT trainer for training and evaluation. The original DistilBERT trainer also received text tokenized by the ModernBERT tokenizer.

The revised notebook fixes these issues by independently constructing and running the entire training pipeline for each model. The old DistilBERT score is not included because it is not valid evidence of that model's performance. A valid comparison requires fresh full-mode runs under the common configuration.

## Repository structure

```text
transformer-sentiment-analysis/
├── notebooks/
│   └── transformer_sentiment_analysis.ipynb
├── results/
│   └── historical_modernbert_results.csv
├── figures/
│   └── modernbert_test_metrics.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

Python 3.10+ and a CUDA-capable GPU are recommended for the full benchmark. Create a virtual environment from the repository root:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
jupyter lab
```

For GPU use, install a PyTorch build compatible with your CUDA environment if necessary. The first run downloads the public pretrained models and dataset, so internet access and sufficient disk space are required.

Open [transformer_sentiment_analysis.ipynb](notebooks/transformer_sentiment_analysis.ipynb) and run its cells in order. The notebook can be launched from the repository root or the `notebooks/` directory.

### Run modes

- **Smoke (default):** 128 training reviews, 64 validation reviews, 64 test reviews, one epoch. Intended to check the pipeline, not to obtain reportable comparative scores.
- **Full:** set `RUN_MODE = "full"` in the configuration cell and rerun from the start. Both models train for three epochs using 22,500 reviews and are evaluated on all 25,000 official test reviews. A GPU is recommended; the original single-model ModernBERT training alone took roughly 26 minutes in its recorded environment.

Leave `MODELS_TO_RUN = ["ModernBERT", "DistilBERT"]` for a fresh comparison. A single-model experiment can also be performed by selecting one name. Do not treat a smoke run or a fresh single-model score beside the historical result as a controlled two-model comparison.

To use Google Colab, enable a GPU runtime, download/extract the repository, change the working directory to the extracted repository root and install its requirements. Open the notebook, execute it in order and download the generated result files before ending the session.

### Generated outputs

Each run creates a dated subdirectory under `runs/`, containing:

- Configuration and installed package versions
- Per-model training logs and test metrics
- Test predictions and confusion matrix
- Aggregate evaluation CSV and comparison plot
- Fine-tuned models and tokenizers in full mode

This directory is ignored by Git. Keep the original result file separate; publish new comparative results only after verifying that both models completed full-mode runs.

## Limitations and reproducibility

- The revised notebook has been statically checked; the full fine-tuning workflow has not yet been rerun after these corrections.
- The historical ModernBERT score is from saved notebook output, not a result newly generated by this version.
- Inputs are truncated to 256 tokens, which may omit important cues in longer reviews.
- The experiment uses one seeded train/validation split and one domain; it does not establish robustness across seeds or other review datasets.
- Equal training settings do not imply equal computational cost or optimal hyperparameters for both architectures.
- Exact original package versions and model/dataset revisions were not recorded. The requirements file provides an intended compatible environment, not a verified historical lockfile.

## Technologies

Python · PyTorch · Hugging Face Transformers · Hugging Face Datasets · ModernBERT · DistilBERT · Scikit-learn · NumPy · Pandas · Matplotlib · Jupyter

## References

- Maas et al., *Learning Word Vectors for Sentiment Analysis* ([paper](https://aclanthology.org/P11-1015/)).
- Warner et al., *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* ([paper](https://arxiv.org/abs/2412.13663)).
- Sanh et al., *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter* ([paper](https://arxiv.org/abs/1910.01108)).
