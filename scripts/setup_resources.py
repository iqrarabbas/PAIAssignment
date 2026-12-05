"""Download NLTK resources into this project, never the user's home directory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nltk
from sentiment import ROOT

for name in ("stopwords", "wordnet", "omw-1.4"):
    if not nltk.download(name, download_dir=str(ROOT / "data/nltk_data"), quiet=False):
        raise RuntimeError(f"Could not download NLTK resource: {name}")
