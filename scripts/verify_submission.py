"""Check saved scores against predictions and test the registered model round trip."""
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NLTK_DATA", str(Path(__file__).resolve().parents[1] / "data/nltk_data"))
import json
import joblib
import nbformat
import numpy as np
import pandas as pd
from sentiment import ROOT, LABELS, clean_text, configure_mlflow, has_emoji, load_data, make_splits, scores

df, audit = load_data()
train, test = make_splits(df)
assert not set(train.text) & set(test.text)
assert clean_text("I don't like this 😡", "III").find("not") >= 0
assert "😡" not in clean_text("bad 😡", "I")
assert "angri" in clean_text("😡", "III")
assert not has_emoji("See https://example.com")
assert has_emoji("Good flight :)")
results = pd.read_csv(ROOT / "results/ml_results.csv")
assert len(results.loc[~results.ablation]) == 24
assert len(results.loc[results.ablation]) == 2
for row in results.itertuples():
    pred = pd.read_csv(ROOT / "results" / row.name / "predictions.csv", dtype={"tweet_id": str})
    assert set(pred.tweet_id) == set(test.tweet_id)
    assert len(pred) == len(test)
    measured, _ = scores(pred.true, pred.predicted)
    for key, value in measured.items():
        assert abs(value - getattr(row, key)) < 1e-10, (row.name, key)

for variant in ["I", "II", "III"]:
    directory = ROOT / "results" / f"BERT_Variant_{variant}"
    info = json.loads((directory / "summary.json").read_text())
    pred = pd.read_csv(directory / "predictions.csv", dtype={"tweet_id": str})
    _, _, bert_test = make_splits(df, bert=True)
    assert not info["smoke_test"]
    assert set(pred.tweet_id) == set(bert_test.tweet_id)
    measured, _ = scores(pred.true, pred.predicted)
    for key, value in measured.items():
        assert abs(info[key] - value) < 1e-10, (variant, key)

mlflow = configure_mlflow()
best = json.loads((ROOT / "results/best_model.json").read_text())
selected = results.loc[~results.ablation].sort_values(["validation_f1_macro", "name"], ascending=[False, True]).iloc[0]
assert selected.run_id == best["run_id"]
client = mlflow.MlflowClient()
champion = client.get_model_version_by_alias("AirlineSentimentBestML", "champion")
assert champion.run_id == best["run_id"]
local_model = joblib.load(ROOT / "models/best_ml.joblib")
registered = mlflow.pyfunc.load_model("models:/AirlineSentimentBestML@champion")
batch = np.array([clean_text(t, best["variant"]) for t in test.text])
expected = pd.read_csv(ROOT / "results" / best["name"] / "predictions.csv").predicted.to_numpy()
assert np.array_equal(local_model.predict(batch), expected)
assert np.array_equal(registered.predict(batch), expected)
notebook_path = ROOT / "Assignment_2_Solution.ipynb"
if notebook_path.exists():
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code_cells), "Notebook has unexecuted code"
    assert not any(o.output_type == "error" for c in code_cells for o in c.outputs)
assert (ROOT / "screenshots/mlflow_experiments.png").stat().st_size > 10000
print(f"PASS: {len(results)} ML runs and 3 BERT runs match saved predictions.")
print("PASS: no duplicate-text split overlap; champion chosen using validation only.")
print("PASS: local and MLflow-registered models reproduce all selected-model test predictions.")
if notebook_path.exists():
    print("PASS: notebook is valid, fully executed, and has no error outputs.")
