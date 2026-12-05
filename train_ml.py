"""Run the paper's 3 variants x 2 feature types x 4 traditional classifiers."""
import os
os.environ.setdefault("NLTK_DATA", str(__import__("pathlib").Path(__file__).resolve().parent / "data/nltk_data"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/paii-matplotlib")
os.environ.setdefault("PYTHONHASHSEED", "42")
import argparse
import json
import time
from collections import Counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from sentiment import (ROOT, SEED, LABELS, MeanWord2Vec, PAPER_ACCURACY,
                       clean_text, configure_mlflow, load_data, make_splits, scores)


def make_pipeline(feature, model, balanced):
    steps = [("features", TfidfVectorizer(max_features=15000, ngram_range=(1, 2),
                                         min_df=2, sublinear_tf=True))] if feature == "TFIDF" else [("features", MeanWord2Vec())]
    if balanced:
        steps.append(("balance", SMOTE(random_state=SEED, k_neighbors=5)))
    # Word2Vec has signed coordinates, whereas MultinomialNB needs nonnegative input.
    if feature == "Word2Vec" and model == "MNB":
        steps.append(("nonnegative", MinMaxScaler(clip=True)))
    models = {
        "SVM": LinearSVC(C=1.0, random_state=SEED, max_iter=5000),
        "LR": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=4),
        "MNB": MultinomialNB(alpha=1.0),
    }
    steps.append(("classifier", models[model]))
    return Pipeline(steps)


def run_experiments(extra_ablation=True):
    configure_mlflow()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    df, audit = load_data()
    train, test = make_splits(df)
    fit, validation = train_test_split(train, test_size=.2, random_state=SEED,
                                       stratify=train.airline_sentiment)
    assert not set(train.text) & set(test.text)
    assert not set(fit.text) & set(validation.text)
    split_ids = {"train": train.tweet_id.tolist(), "validation_within_train": validation.tweet_id.tolist(),
                 "test": test.tweet_id.tolist()}
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2))
    (output / "ml_split_ids.json").write_text(json.dumps(split_ids, indent=2))
    print("Dataset:", audit, flush=True)
    processed = {variant: df.text.map(lambda x: clean_text(x, variant)) for variant in ("I", "II", "III")}
    settings = [(v, f, m, v != "I", False) for v in ("I", "II", "III")
                for f in ("TFIDF", "Word2Vec") for m in ("SVM", "LR", "RF", "MNB")]
    # Isolate balancing from emoji handling: I+SMOTE and III without SMOTE.
    if extra_ablation:
        settings += [(v, "TFIDF", "LR", b, True) for v, b in (("I", True), ("III", False))]
    rows = []
    for variant, feature, model, balanced, ablation in settings:
        name = f"{model}_{feature}_Variant_{variant}" + (f"_ablation_SMOTE_{balanced}" if ablation else "")
        print(f"Training {name}", flush=True)
        texts = processed[variant]
        pipeline = make_pipeline(feature, model, balanced)
        started = time.perf_counter()
        with mlflow.start_run(run_name=name) as run:
            params = {"variant": variant, "feature": feature, "classifier": model,
                      "balanced": balanced, "seed": SEED, "ablation": ablation,
                      "train_rows": len(train), "test_rows": len(test),
                      "selection": "macro F1 on held-out 20% of training partition",
                      "emoji_dictionary": {"I": "removed", "II": "emoji package names + fixed emoticons",
                                           "III": "open sentiment approximation; not EMOJIXT"}[variant],
                      "source_sha256": audit["source_sha256"]}
            for key, value in pipeline.get_params().items():
                if "__" in key and isinstance(value, (str, bool, int, float, tuple)):
                    params[key] = str(value)
            mlflow.log_params(params)
            mlflow.set_tags({"family": "traditional ML", "evaluation": "untouched natural class distribution",
                             "paper_doi": "10.1038/s41598-025-92286-0"})
            # Validation is used for choosing a model. Test results never choose it.
            pipeline.fit(texts.loc[fit.index].tolist(), fit.airline_sentiment)
            val_pred = pipeline.predict(texts.loc[validation.index].tolist())
            val_f1 = f1_score(validation.airline_sentiment, val_pred, average="macro")
            pipeline.fit(texts.loc[train.index].tolist(), train.airline_sentiment)
            pred = pipeline.predict(texts.loc[test.index].tolist())
            metrics, report = scores(test.airline_sentiment, pred)
            metrics["validation_f1_macro"] = val_f1
            metrics["training_seconds"] = time.perf_counter() - started
            emoji_mask = test.has_emoji.to_numpy()
            metrics["emoji_test_rows"] = int(emoji_mask.sum())
            if emoji_mask.any():
                metrics["emoji_subset_accuracy"] = float(np.mean(pred[emoji_mask] == test.airline_sentiment.to_numpy()[emoji_mask]))
            metrics["no_emoji_subset_accuracy"] = float(np.mean(pred[~emoji_mask] == test.airline_sentiment.to_numpy()[~emoji_mask]))
            mlflow.log_metrics(metrics)
            run_output = output / name
            run_output.mkdir(exist_ok=True)
            (run_output / "classification_report.json").write_text(json.dumps(report, indent=2))
            pd.DataFrame({"tweet_id": test.tweet_id, "true": test.airline_sentiment,
                          "predicted": pred, "has_emoji": test.has_emoji}).to_csv(run_output / "predictions.csv", index=False)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(test.airline_sentiment, pred, labels=LABELS, ax=ax, colorbar=False)
            ax.set_title(name.replace("_", " "), fontsize=9)
            fig.tight_layout()
            fig.savefig(run_output / "confusion_matrix.png", dpi=140)
            plt.close(fig)
            mlflow.log_artifacts(str(run_output), artifact_path="evaluation")
            mlflow.log_dict(audit, "data_audit.json")
            mlflow.log_artifact(str(output / "ml_split_ids.json"))
            example = np.asarray(texts.loc[train.index].head(3).tolist(), dtype=str)
            signature = mlflow.models.infer_signature(example, pipeline.predict(example))
            info = mlflow.sklearn.log_model(pipeline, name="model", input_example=example, signature=signature,
                                           code_paths=[str(ROOT / "sentiment.py")],
                                           pip_requirements=["scikit-learn==1.7.2", "imbalanced-learn==0.14.0", "gensim==4.4.0",
                                                             "nltk==3.9.2", "emoji==2.16.0", "numpy==2.3.5", "pandas==2.3.3"])
            row = {"run_id": run.info.run_id, "name": name, "variant": variant, "feature": feature,
                   "model": model, "balanced": balanced, "ablation": ablation, "model_uri": info.model_uri,
                   **metrics, "paper_accuracy": PAPER_ACCURACY[model][variant] if not ablation else np.nan}
            row["accuracy_gap_pp"] = 100 * (row["accuracy"] - row["paper_accuracy"])
            rows.append(row)
            pd.DataFrame(rows).to_csv(output / "ml_results.csv", index=False)
            print(f"  accuracy={metrics['accuracy']:.4f}, macro F1={metrics['f1_macro']:.4f}, val F1={val_f1:.4f}", flush=True)
    results = pd.DataFrame(rows)
    candidates = results.loc[~results.ablation]
    best = candidates.sort_values(["validation_f1_macro", "name"], ascending=[False, True]).iloc[0]
    registered = mlflow.register_model(best.model_uri, "AirlineSentimentBestML")
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("AirlineSentimentBestML", "champion", registered.version)
    client.set_model_version_tag("AirlineSentimentBestML", registered.version, "selected_by", "validation_macro_f1")
    summary = {"run_id": best.run_id, "name": best["name"], "variant": best.variant,
               "model_uri": best.model_uri, "registry_name": "AirlineSentimentBestML", "version": registered.version,
               "validation_f1_macro": float(best.validation_f1_macro), "test_accuracy": float(best.accuracy),
               "test_f1_macro": float(best.f1_macro), "model_input": "preprocessed text; use sentiment.clean_text first"}
    (output / "best_model.json").write_text(json.dumps(summary, indent=2))
    # Portable fitted model for local evaluation; MLflow keeps every trained pipeline.
    fitted = mlflow.sklearn.load_model(best.model_uri)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(fitted, ROOT / "models/best_ml.joblib", compress=3)
    print("Selected by validation:", summary, flush=True)
    return results


if __name__ == "__main__":
    run_experiments()
