# Assignment 2 — Airline sentiment analysis with emojis

Implementation of Khan, Majumdar and Mondal's 2025 paper, **Sentiment analysis of emoji fused reviews using machine learning and Bert**.

Open **[Assignment_2_Solution.ipynb](Assignment_2_Solution.ipynb)** first. It contains the explanation, executed code, results, figures, MLflow inspection, and comparison with the paper. The code is split into small helper files so the notebook is easier to follow.

## Completed experiments

- 24 main traditional ML runs: 3 emoji variants × 2 feature types × 4 classifiers.
- 2 extra balancing experiments using logistic regression and TF-IDF.
- 3 actual BERT-base runs on the full cleaned dataset, **one epoch each**.
- MLflow parameters, metrics, evaluation artifacts and trained models logged locally.
- A traditional model selected by validation macro F1 and registered with the alias `champion`.
- Exported predictions, metrics, reports and one real MLflow screenshot.

The validation-selected traditional model is **LR + TF-IDF + variant III**: **79.76% test accuracy**, **0.7455 macro F1**. BERT test accuracies are **84.11% (I), 83.14% (II), and 81.12% (III)**. The traditional and BERT models use different test splits, following the paper's two protocols.

**Reproduction limits:** The attached paper does not supply the complete EMOJIXT dictionary. An open sentiment-word approximation is used instead. BERT uses balanced sampling for variants II/III, and the recorded CPU runs use **1 epoch rather than the paper's 10**. The full ten-epoch path is implemented and can be run with the command below. The notebook explicitly discusses these differences; it does not claim to reproduce 92% accuracy.

## Files

| File | Purpose |
|---|---|
| `Assignment_2_Solution.ipynb` | Main assignment, with saved outputs and discussion |
| `sentiment.py` | Cleaning, emoji dictionaries, splits and metrics |
| `train_ml.py` | Traditional models, SMOTE, MLflow logging and registry selection |
| `train_bert.py` | BERT-base fine-tuning, validation and checkpoint logging |
| `predict.py` | Test a new sentence using the selected traditional model |
| `results/` | Measured scores, reports, predictions, split IDs and MLflow exports |
| `screenshots/mlflow_experiments.png` | The single screenshot for the assignment |
| `VIVA_GUIDE.md` | Short explanations and questions for lab preparation |
| `Sentiment analysis of emoji fused.pdf` | Supplied research paper, unmodified |
| `Assignment_2.pdf` | Supplied assignment instructions |

The environment, cache, fitted model binaries and local MLflow database are excluded from Git. They remain in the working folder on this computer. The repository contains the code and exported results; run training to recreate the local tracking database and registry elsewhere. The notebook's saved outputs can be read without installing anything.

## Set up

Use Python 3.12. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python scripts/setup_resources.py
python -m ipykernel install --prefix .venv --name paii --display-name 'Python (PAI assignment)'
```

If Ubuntu reports that `ensurepip` is unavailable, install the matching `python3-venv` package before creating the environment. The `.venv` in the original working folder is already prepared.

`data/Tweets.csv` is included. Its origin and checksum are documented in `data/README.md` and `results/data_audit.json`. The first BERT run downloads the original checkpoint if it is not cached; it requires an internet connection. No Kaggle API key is needed for the included CSV.

## Run the experiments

```bash
# All traditional models plus the two balancing checks
PYTHONHASHSEED=42 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python train_ml.py

# Recreate the recorded full-dataset CPU BERT experiments
PYTHONHASHSEED=42 python train_bert.py --variants I II III --epochs 1 --threads 8

# Longer BERT experiment using the paper's epoch count
PYTHONHASHSEED=42 python train_bert.py --variants I II III --epochs 10 --threads 8
```

BERT uses a working GPU automatically if available. The ten-epoch command is a separate, longer experiment; the one-epoch results in this submission are not presented as ten-epoch results. Different hardware or numeric precision can also change the measured scores.

To export the tracking summary, rebuild the notebook's observations from current results, and execute it:

```bash
python scripts/finalize_results.py
python scripts/build_notebook.py
python scripts/execute_notebook.py
python scripts/verify_submission.py
```

`RUN_ML` and `RUN_BERT` are false by default inside the notebook, so reviewing it reads completed experiments rather than retraining. If training results are replaced, rebuild the notebook to refresh its written observations.

## Open MLflow

Run this from the project root, using the same environment:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Open **http://127.0.0.1:5000** and select **Airline Emoji Sentiment**. The database is SQLite; artifacts are in the local `mlruns/` folder. Under Models, inspect **AirlineSentimentBestML** and its `champion` alias. A small BERT smoke test is labelled separately and excluded from the comparison.

The screenshot is an actual browser capture of this interface. `scripts/capture_mlflow.py` can recreate it on this Linux machine with Google Chrome installed.

## Try a prediction

After running traditional training, or in the prepared working folder:

```bash
python predict.py 'The staff were helpful and the flight was great :)'
python predict.py 'My flight was cancelled and nobody helped me :('
```

## Submission

Submit this repository link and `screenshots/mlflow_experiments.png` on MS Teams. Read the notebook and `VIVA_GUIDE.md` before the lab. No Teams submission is performed by these scripts.

## Sources

- Paper: https://doi.org/10.1038/s41598-025-92286-0
- Original dataset: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- CSV mirror: https://github.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/blob/master/Tweets.csv
- BERT checkpoint: https://huggingface.co/google-bert/bert-base-uncased
- MLflow: https://mlflow.org/docs/latest/
- SMOTE: https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html

The supplied paper is shared unmodified with attribution to Amit Khan, Dipankar Majumdar and Bikromadittya Mondal, under its stated [CC BY-NC-ND 4.0 licence](https://creativecommons.org/licenses/by-nc-nd/4.0/).
