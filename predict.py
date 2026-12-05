"""Predict sentiment using the fitted traditional model selected on validation data."""
import os
from pathlib import Path
os.environ.setdefault("NLTK_DATA", str(Path(__file__).resolve().parent / "data/nltk_data"))
import argparse
import json
import joblib
from sentiment import ROOT, clean_text

parser = argparse.ArgumentParser()
parser.add_argument("text", help="Tweet to classify; quote the whole sentence")
args = parser.parse_args()
metadata = json.loads((ROOT / "results/best_model.json").read_text())
model = joblib.load(ROOT / "models/best_ml.joblib")
text = clean_text(args.text, metadata["variant"])
print(model.predict([text])[0])
