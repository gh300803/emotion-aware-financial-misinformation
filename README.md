# Emotion-Aware Financial Misinformation Detection

This repository contains the implementation and experimental analysis for an MSc Artificial Intelligence dissertation investigating whether explicit emotion representations can improve transformer-based financial misinformation detection.

The project compares a text-only RoBERTa baseline with an emotion-aware RoBERTa model that incorporates a 28-dimensional emotion probability vector extracted using a pretrained GoEmotions model. Experiments are conducted on the FIN-FACT and RFCBench datasets.

## Project Structure

```text
emotion-aware-financial-misinformation/
├── data/
│   ├── raw/
│   │   ├── FIN-FACT/
│   │   └── rfcbench/
│   └── processed/
│       ├── FIN-FACT/
│       └── RFCBench/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 01_rfcbench_dataset_exploration.ipynb
│   ├── 02_rfcbench_preprocessing_and_splitting.ipynb
│   ├── 02_pipeline_testing.ipynb
│   ├── 03_rfcbench_pipeline_testing.ipynb
│   ├── 03_results_and_analysis.ipynb
│   ├── 04_rfcbench_results_and_analysis.ipynb
│   ├── 04_emotion_distribution_analysis.ipynb
│   ├── 05_rfcbench_emotion_distribution_analysis.ipynb
│   ├── 06_error_analysis.ipynb
│   └── outputs/
├── src/
│   ├── datasets/
│   ├── emotion/
│   ├── evaluation/
│   ├── models/
│   └── training/
├── .gitignore
├── README.md
└── requirements.txt
```

## Method Overview

Two classification approaches are evaluated:

1. **Text-only baseline** — financial text is tokenised and classified using a pretrained `FacebookAI/roberta-base` sequence-classification model.

2. **Emotion-aware model** — the contextual text representation produced by RoBERTa is concatenated with a 28-dimensional emotion probability vector before classification. Emotion probabilities are extracted using `SamLowe/roberta-base-go_emotions`.

The models are evaluated independently on FIN-FACT and RFCBench.

FIN-FACT is treated as a three-class classification task, while RFCBench is treated as a binary classification task. For RFCBench, article-family grouped splitting is used to prevent related original and perturbed examples from appearing across different dataset partitions.

## Notebooks

The notebooks document the experimental workflow from dataset exploration through final analysis.

- `01_dataset_exploration.ipynb` — exploratory analysis of FIN-FACT.
- `01_rfcbench_dataset_exploration.ipynb` — exploratory analysis of RFCBench.
- `02_rfcbench_preprocessing_and_splitting.ipynb` — RFCBench preprocessing and article-grouped dataset splitting.
- `02_pipeline_testing.ipynb` — FIN-FACT baseline and emotion-aware experimental pipeline.
- `03_rfcbench_pipeline_testing.ipynb` — RFCBench baseline and emotion-aware experimental pipeline.
- `03_results_and_analysis.ipynb` — FIN-FACT final results and model comparison.
- `04_rfcbench_results_and_analysis.ipynb` — RFCBench final results and model comparison.
- `04_emotion_distribution_analysis.ipynb` — analysis of emotion distributions across FIN-FACT classes.
- `05_rfcbench_emotion_distribution_analysis.ipynb` — paired emotion analysis across RFCBench article families and perturbation types.
- `06_error_analysis.ipynb` — qualitative comparison of baseline and emotion-aware model errors using the final saved checkpoints.

## Source Code

Reusable implementation components are located in `src/`:

- `src/datasets/` — dataset loading, preprocessing, splitting and tokenised dataset classes.
- `src/emotion/` — extraction of GoEmotions probability vectors.
- `src/models/` — text-only and emotion-aware RoBERTa classifiers.
- `src/training/` — shared model training and evaluation utilities.
- `src/evaluation/` — classification metric computation.

## Installation

Python dependencies are listed in `requirements.txt`.

A virtual environment can be created and the dependencies installed with:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

### FIN-FACT

FIN-FACT is used for three-class financial claim classification. The project uses stratified train, validation and test partitions.

### RFCBench

RFCBench contains original financial articles together with misinformation perturbations. The dataset is processed using article-family grouping so that related examples remain within the same train, validation or test partition.

The RFCBench source data and derived processed splits are not distributed in this repository. They must be obtained separately in accordance with the dataset's access and redistribution conditions.

## Pretrained Models

The implementation uses the following pretrained Hugging Face models:

- `FacebookAI/roberta-base` — text encoder and text-only classification baseline.
- `SamLowe/roberta-base-go_emotions` — extraction of 28-dimensional emotion probability representations.

Model weights are downloaded automatically by the Hugging Face Transformers library when required.

## Generated Outputs

Experimental outputs are stored under `notebooks/outputs/`.

Large generated artifacts, including trained model checkpoints, learning-rate-search checkpoints and precomputed emotion features, are excluded from version control. Smaller result and analysis files may be retained to document the reported experiments.

## Evaluation

Performance is evaluated using:

- Accuracy
- Macro-F1
- Weighted F1
- Per-class precision, recall and F1

Experiments are repeated across multiple random seeds, with aggregate results reported as mean and standard deviation.

The emotion-distribution analyses additionally use statistical testing and effect-size analysis to examine whether emotion representations differ systematically between classes or paired RFCBench examples.

## Reproducibility

The notebooks preserve the experimental workflow and the `src/` package contains the reusable implementation components.

Random seeds, dataset splitting procedures, model configuration, training settings and evaluation procedures are documented in the notebooks and accompanying dissertation.