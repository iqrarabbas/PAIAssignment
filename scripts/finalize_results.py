"""Export run information and prepare the selected model for typed MLflow inference."""
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/paii-matplotlib")
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sentiment import ROOT, configure_mlflow, load_data

configure_mlflow()
results = pd.read_csv(ROOT / "results/ml_results.csv")
df, audit = load_data()
flags = df.set_index("tweet_id").has_emoji
(ROOT / "results/data_audit.json").write_text(json.dumps(audit, indent=2))
# Recheck subset annotations independently of training or model selection.
for index, row in results.iterrows():
    predictions_path = ROOT / "results" / row["name"] / "predictions.csv"
    predictions = pd.read_csv(predictions_path, dtype={"tweet_id": str})
    predictions["has_emoji"] = predictions.tweet_id.map(flags)
    predictions.to_csv(predictions_path, index=False)
    mask = predictions.has_emoji.to_numpy()
    correct = (predictions.true == predictions.predicted).to_numpy()
    updated = {"emoji_test_rows": int(mask.sum()),
               "emoji_subset_accuracy": float(correct[mask].mean()),
               "no_emoji_subset_accuracy": float(correct[~mask].mean())}
    for key, value in updated.items():
        results.loc[index, key] = value
    with mlflow.start_run(run_id=row.run_id):
        mlflow.log_metrics(updated)
        mlflow.log_dict(audit, "data_audit.json")
        mlflow.log_artifact(str(predictions_path), artifact_path="evaluation")
results.to_csv(ROOT / "results/ml_results.csv", index=False)
best_path = ROOT / "results/best_model.json"
best = json.loads(best_path.read_text())

# The initial run used list input examples, which MLflow coerced to DataFrames.
# Explicit tensor signatures preserve one-dimensional string arrays for inference.
signature = mlflow.models.infer_signature(np.array(["good flight", "bad service"]), np.array(["positive", "negative"]))
for row in results.itertuples():
    mlflow.models.set_signature(row.model_uri, signature)

if not best.get("typed_inference_verified"):
    model = mlflow.sklearn.load_model(best["model_uri"])
    example = np.array(["good flight", "bad service", "flight time"])
    with mlflow.start_run(run_id=best["run_id"]):
        info = mlflow.sklearn.log_model(model, name="deployable_model", signature=signature,
                 input_example=example, code_paths=[str(ROOT / "sentiment.py")],
                 pip_requirements=["scikit-learn==1.7.2", "imbalanced-learn==0.14.0", "gensim==4.4.0",
                                   "nltk==3.9.2", "emoji==2.16.0", "numpy==2.3.5", "pandas==2.3.3"])
    version = mlflow.register_model(info.model_uri, "AirlineSentimentBestML")
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("AirlineSentimentBestML", "champion", version.version)
    client.set_model_version_tag("AirlineSentimentBestML", version.version, "selected_by", "validation_macro_f1")
    best.update(model_uri=info.model_uri, version=version.version, typed_inference_verified=True)
    best_path.write_text(json.dumps(best, indent=2))

bert_rows = []
for variant in ["I", "II", "III"]:
    directory = ROOT / "results" / f"BERT_Variant_{variant}"
    summary = json.loads((directory / "summary.json").read_text())
    bert_rows.append(summary)
    history = pd.read_csv(directory / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history.epoch, history[f"train_{metric}"], "o-", label="train")
        ax.plot(history.epoch, history[f"validation_{metric}"], "s-", label="validation")
        ax.set(title=f"BERT {variant}: {metric}", xlabel="Epoch")
        ax.set_xticks(history.epoch)
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "learning_curves.png", dpi=150)
    plt.close(fig)
    with mlflow.start_run(run_id=summary["run_id"]):
        mlflow.log_artifact(str(directory / "learning_curves.png"), artifact_path="evaluation")
pd.DataFrame(bert_rows).to_csv(ROOT / "results/bert_results.csv", index=False)

experiment = mlflow.get_experiment_by_name("Airline Emoji Sentiment")
runs = mlflow.search_runs([experiment.experiment_id])
# Export only parameters, metrics, and descriptive tags, without machine paths.
columns = [c for c in runs.columns if c in ["run_id", "status", "start_time", "end_time"]
           or c.startswith(("metrics.", "params.")) or c in ["tags.mlflow.runName", "tags.family", "tags.status_note"]]
runs[columns].to_csv(ROOT / "results/mlflow_runs_export.csv", index=False)
(ROOT / "results/model_registry_export.json").write_text(json.dumps(best, indent=2))
print("Exported", len(results), "traditional runs and", len(bert_rows), "full-dataset BERT runs")
