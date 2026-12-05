"""Small, readable helpers shared by the notebook and experiment scripts."""
from pathlib import Path
from collections import Counter
import hashlib
import html
import json
import re

import emoji
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
LABELS = ["negative", "neutral", "positive"]
SEED = 42

# This is an openly inspectable approximation, NOT the authors' EMOJIXT dictionary.
# Fixed before training; neither labels nor evaluation results determine the words.
SENTIMENT_WORDS = {
    **dict.fromkeys(list("😀😃😄😁😆😊☺🙂😍🥰😘😗😙😚😻❤♥💙💚💛💜💕💖💗💓💞💘💝👍👌👏🙌🎉🎊💯✅✔😎😇🤗🙏✌🎈🌟⭐✨"), "happy good love"),
    **dict.fromkeys(list("😂🤣😹"), "laugh funny"),
    **dict.fromkeys(list("😞😔😟🙁☹😢😭😿💔😥😓😪"), "sad disappointed"),
    **dict.fromkeys(list("😡😠🤬😤👎💢"), "angry bad"),
    **dict.fromkeys(list("😒😑🙄😕😣😖😫😩😬😐"), "annoyed disappointed"),
    **dict.fromkeys(list("😨😰😱😧😦"), "afraid worried"),
    **dict.fromkeys(list("😷🤒🤕🤢🤮"), "sick bad"),
    **dict.fromkeys(list("😴💤"), "tired sleepy"),
    "😳": "surprised", "😲": "surprised", "😮": "surprised", "😯": "surprised",
    "😉": "wink", "😜": "playful", "😝": "playful", "😛": "playful",
    "✈": "airplane", "🛫": "departure", "🛬": "arrival", "⏰": "time",
    "⌛": "waiting", "⏳": "waiting", "☕": "coffee", "🍷": "wine",
    "☀": "sun", "☁": "cloud", "❄": "snow", "☔": "rain", "💺": "seat",
    "💩": "bad terrible", "🔥": "fire", "🚫": "not allowed", "❌": "bad failure",
}
EMOTICONS = {
    ":-)": ("smiling face", "happy good"), ":)": ("smiling face", "happy good"),
    ":-D": ("grinning face", "happy good"), ":D": ("grinning face", "happy good"),
    ";-)": ("winking face", "wink"), ";)": ("winking face", "wink"),
    ":-(": ("frowning face", "sad disappointed"), ":(": ("frowning face", "sad disappointed"),
    ":'(": ("crying face", "sad disappointed"), ":/": ("confused face", "disappointed"),
    ":-P": ("face with tongue", "playful"), ":P": ("face with tongue", "playful"),
    "<3": ("red heart", "love"), "</3": ("broken heart", "sad disappointed"),
    "=)": ("smiling face", "happy good"), "=(": ("frowning face", "sad disappointed"),
}
EMOTICON_RE = re.compile("|".join(re.escape(x) for x in sorted(EMOTICONS, key=len, reverse=True)), re.I)
EMOTICON_LOOKUP = {k.lower(): v for k, v in EMOTICONS.items()}


def handle_emoji(text, variant):
    """I removes symbols, II uses standard names, III uses fixed sentiment words."""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)

    def emoticon_replacement(match):
        if variant == "I":
            return " "
        names = EMOTICON_LOOKUP[match.group().lower()]
        return " " + names[0 if variant == "II" else 1] + " "

    text = EMOTICON_RE.sub(emoticon_replacement, text)
    if variant == "I":
        return emoji.replace_emoji(text, replace=" ")

    def unicode_replacement(symbol, _):
        key = symbol.replace("\ufe0f", "").replace("\ufe0e", "")
        # Unknown/custom combined emojis fall back to their descriptive name.
        name = emoji.demojize(symbol, language="en").strip(":").replace("_", " ")
        return " " + (SENTIMENT_WORDS.get(key, name) if variant == "III" else name) + " "

    return emoji.replace_emoji(text, replace=unicode_replacement)


def clean_text(text, variant="I", for_bert=False):
    if variant not in ("I", "II", "III"):
        raise ValueError("variant must be I, II, or III")
    text = handle_emoji(text, variant).lower()
    # Preserve negation before punctuation removal (don't -> do not).
    text = re.sub(r"n['’]t\b", " not", text)
    words = re.findall(r"[a-z]+", text)
    if for_bert:
        # WordPiece works best with natural words; no stemming for BERT.
        return " ".join(words)
    stops = set(stopwords.words("english")) - {"no", "not", "nor", "never"}
    lemma, stemmer = WordNetLemmatizer(), PorterStemmer()
    return " ".join(stemmer.stem(lemma.lemmatize(w)) for w in words if w not in stops)


def has_emoji(text):
    text = html.unescape(text)
    # The characters :/ in http:// are part of a URL, not an emoticon.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return bool(emoji.emoji_list(text) or EMOTICON_RE.search(text))


def load_data():
    path = ROOT / "data/Tweets.csv"
    raw = pd.read_csv(path, dtype={"tweet_id": str})
    assert len(raw) == 14640, f"Unexpected source dataset size: {len(raw)}"
    df = raw[["tweet_id", "text", "airline_sentiment"]].dropna().copy()
    conflicts = df.groupby("text").airline_sentiment.nunique()
    conflicting_texts = set(conflicts[conflicts > 1].index)
    df = df.loc[~df.text.isin(conflicting_texts)].drop_duplicates("text").reset_index(drop=True)
    assert set(df.airline_sentiment) == set(LABELS)
    df["has_emoji"] = df.text.map(has_emoji)
    audit = {
        "source_rows": len(raw), "used_rows": len(df),
        "removed_rows": len(raw) - len(df), "conflicting_texts": len(conflicting_texts),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "class_counts": df.airline_sentiment.value_counts().to_dict(),
        "emoji_rows": int(df.has_emoji.sum()),
    }
    return df, audit


def make_splits(df, bert=False):
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.airline_sentiment)
    if bert:
        validation, test = train_test_split(test, test_size=0.5, random_state=SEED, stratify=test.airline_sentiment)
        return train, validation, test
    return train, test


def scores(y_true, y_pred):
    result = {"accuracy": accuracy_score(y_true, y_pred)}
    for average in ("macro", "weighted"):
        result[f"precision_{average}"] = precision_score(y_true, y_pred, average=average, zero_division=0)
        result[f"recall_{average}"] = recall_score(y_true, y_pred, average=average, zero_division=0)
        result[f"f1_{average}"] = f1_score(y_true, y_pred, average=average, zero_division=0)
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    for label in LABELS:
        for metric in ("precision", "recall", "f1-score"):
            result[f"{label}_{metric.replace('-', '_')}"] = report[label][metric]
    return result, report


def configure_mlflow(experiment="Airline Emoji Sentiment"):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(experiment)
    return mlflow


class MeanWord2Vec:
    """Fit embeddings only on training tweets, then average each tweet's vectors."""
    def __init__(self, vector_size=300, seed=SEED):
        self.vector_size, self.seed = vector_size, seed

    def get_params(self, deep=True):
        return {"vector_size": self.vector_size, "seed": self.seed}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, texts, y=None):
        from gensim.models import Word2Vec
        self.model_ = Word2Vec([s.split() for s in texts], vector_size=self.vector_size,
                              window=5, min_count=2, workers=1, seed=self.seed, epochs=20)
        return self

    def transform(self, texts):
        rows = []
        for text in texts:
            vectors = [self.model_.wv[w] for w in text.split() if w in self.model_.wv]
            rows.append(np.mean(vectors, axis=0) if vectors else np.zeros(self.vector_size))
        return np.asarray(rows, dtype=np.float32)

    def fit_transform(self, texts, y=None):
        return self.fit(texts, y).transform(texts)


# Table 2 is used consistently; its MNB II/III values differ from the paper's prose.
PAPER_ACCURACY = {
    "SVM": {"I": .72, "II": .74, "III": .74},
    "LR": {"I": .73, "II": .75, "III": .75},
    "RF": {"I": .73, "II": .85, "III": .85},
    "MNB": {"I": .67, "II": .81, "III": .80},
    "BERT": {"I": .85, "II": .91, "III": .92},
}
