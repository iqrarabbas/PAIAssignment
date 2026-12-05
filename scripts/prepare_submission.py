"""Copy reviewable assignment files into a separate Git checkout, without caches."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("destination", type=Path)
args = parser.parse_args()
destination = args.destination.resolve()
if not (destination / ".git").exists():
    raise SystemExit("Destination must be a Git checkout.")
files = [".gitignore", ".gitattributes", "README.md", "VIVA_GUIDE.md", "requirements.txt", "requirements.lock.txt",
         "Assignment_2_Solution.ipynb", "Assignment_2.pdf", "Sentiment analysis of emoji fused.pdf",
         "sentiment.py", "train_ml.py", "train_bert.py", "predict.py", "data/Tweets.csv", "data/README.md"]
for folder in ["scripts", "results", "screenshots"]:
    for path in (ROOT / folder).rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and "BERT_Variant_III_smoke" not in path.parts:
            files.append(str(path.relative_to(ROOT)))
for name in files:
    target = destination / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / name, target)
print(f"Copied {len(files)} files to {destination}")
