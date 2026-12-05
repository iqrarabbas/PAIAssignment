"""Build the readable assignment notebook with observations from measured results."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nbformat as nbf
import pandas as pd
from sentiment import ROOT

cells = []
def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Assignment 2: Sentiment analysis of emoji fused reviews

**Course:** MAI608/AIC530 — Advanced Programming for Artificial Intelligence<br>
**Paper:** Amit Khan, Dipankar Majumdar and Bikromadittya Mondal (2025), *Sentiment analysis of emoji fused reviews using machine learning and Bert*. Scientific Reports, 15, 7538.<br>
**Paper link:** https://doi.org/10.1038/s41598-025-92286-0

The aim is to classify airline tweets as **negative, neutral or positive**. I compare three ways of handling emojis, record the experiments in MLflow, and compare the measured results with the paper. The explanations below describe what the code actually does.
""")
md("""
## 1. What is being compared?

| Variant | How emojis and emoticons are handled | Traditional ML balancing |
|---|---|---|
| I | Remove them | None |
| II | Replace them with descriptive names, such as “smiling face” | SMOTE on training features |
| III | Replace known symbols with sentiment words, such as “happy good” | SMOTE on training features |

The traditional classifiers are SVM, logistic regression (LR), random forest (RF), and multinomial Naive Bayes (MNB). Each is tested with **TF-IDF** and **300-dimensional Word2Vec**, giving 24 main runs. Two extra LR runs help separate the effect of balancing from the effect of emojis.

There are some necessary differences from the paper:

- The authors' full 250-emoji **EMOJIXT** dictionary is not supplied in the attached paper. Variant III therefore uses a small, fixed, inspectable sentiment dictionary in `sentiment.py`. It is an approximation, not a copy of EMOJIXT. Unknown emojis fall back to standard descriptive names.
- Variant II uses the Python `emoji` package and a fixed emoticon mapping instead of the exact dictionary cited by the paper.
- Exact duplicate texts are removed, and texts with conflicting labels are excluded before splitting. Evaluation tweets keep their natural class distribution.
- SMOTE is applied only after numeric feature extraction, and only to training data. It is not applied to text or token IDs.
- BERT uses natural words without stemming or stopword removal, and uses balanced training sampling for variants II/III. The paper does not explain a valid SMOTE procedure for its BERT token inputs.
- The recorded BERT experiments use **one epoch on the full available data** because this machine has no working GPU. The script defaults to the paper's ten epochs for a longer rerun. These results are a limited reproduction, not a claim to reproduce its 92% score.

The paper does not give the classical models' full hyperparameters, random seed, or a separate result table for each feature type. Those implementation choices are recorded here rather than assumed to match exactly.
""")
md("""
## 2. Setup

Open this notebook from the project folder using the environment described in `README.md`. Downloads and model training are separate commands so opening the notebook does not unexpectedly start a long job. The saved outputs come from actual completed experiments.
""")
code("""
from pathlib import Path
import os
import json

ROOT = Path.cwd()
assert (ROOT / "sentiment.py").exists(), "Open the notebook from the project folder."
os.environ["NLTK_DATA"] = str(ROOT / "data/nltk_data")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/paii-matplotlib")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
from sentiment import (LABELS, SEED, clean_text, handle_emoji, load_data,
                       make_splits, configure_mlflow, scores, SENTIMENT_WORDS)

pd.set_option("display.max_columns", 12)
pd.set_option("display.max_rows", 40)
print("Random seed:", SEED)
""")
md("""
## 3. Check the dataset before training

The source is the **Twitter US Airline Sentiment** dataset. It has 14,640 tweets. Only `text` is used as an input feature; the label is `airline_sentiment`. Columns such as sentiment confidence and negative reason contain annotation information and are not model inputs.

The checksum below identifies the exact downloaded CSV. Removing repeated texts prevents identical tweets from being present in both training and testing. The paper mentions both 14,640 and 14,460 reviews; this implementation checks the actual source file rather than relying on that inconsistent count.
""")
code("""
df, audit = load_data()
display(pd.Series(audit, name="Data audit"))
display(df[["text", "airline_sentiment"]].head(3))

counts = df.airline_sentiment.value_counts().reindex(LABELS)
fig, ax = plt.subplots(figsize=(6, 3))
counts.plot.bar(ax=ax, color=["#c75b57", "#8997aa", "#459b85"], rot=0)
ax.set(title="Class distribution after duplicate checks", ylabel="Tweets", xlabel="Sentiment")
plt.tight_layout()
plt.show()
print(f"Majority-class baseline accuracy: {counts.max() / counts.sum():.2%}")
""")
md("""
Most tweets are negative. Accuracy alone can therefore hide weak performance on neutral and positive tweets. I report **macro precision, macro recall and macro F1**, which give equal importance to each class. Weighted metrics and class-specific scores are also saved. Weighted recall equals accuracy for this single-label task.

An emoji-containing tweet is counted using the installed `emoji` package plus the stated ASCII emoticon patterns. The count can differ from the paper's 794 because the detection rules and library coverage differ. Some patterns are ambiguous; the count is an audit of these rules, not an assertion that they detect emotion perfectly.
""")
md("""
## 4. Preprocess the tweets

URLs and mentions are removed first. Emojis and emoticons are then removed or translated **before punctuation removal**. Text is lowercased, digits and punctuation are removed, and the traditional ML branch uses NLTK stopwords, WordNet lemmatization and Porter stemming. Negation words such as “not” are retained because they can change the sentiment.

For example, “not happy” should keep its negative meaning. Removing emojis too early would also lose the difference between a smiling and a crying face.
""")
code("""
example = "@airline I don't like this delay 😡 :( but the staff were kind ❤️ https://example.com"
examples = []
for variant in ["I", "II", "III"]:
    examples.append({"variant": variant,
                     "after emoji handling": handle_emoji(example, variant),
                     "ML input": clean_text(example, variant),
                     "BERT input": clean_text(example, variant, for_bert=True)})
display(pd.DataFrame(examples))
print("Fixed sentiment dictionary entries:", len(SENTIMENT_WORDS))
""")
md("""
## 5. Split the data fairly

The traditional models use the paper's **80:20 train/test split**. A stratified validation split is taken from the training portion to choose the model by macro F1. Each candidate is then refitted on the full 80% training partition before its test prediction is recorded. The test set is never used to choose the champion.

BERT uses **80:10:10 train/validation/test**, matching the paper. The validation set chooses the best epoch if more than one epoch is run. These are different test protocols, so I compare each family with its corresponding paper results and avoid treating the two families as a paired test comparison.
""")
code("""
ml_train, ml_test = make_splits(df)
bert_train, bert_validation, bert_test = make_splits(df, bert=True)
assert not set(ml_train.text) & set(ml_test.text)
assert not set(bert_train.text) & set(bert_validation.text)
assert not set(bert_train.text) & set(bert_test.text)
assert not set(bert_validation.text) & set(bert_test.text)
display(pd.DataFrame({
    "protocol": ["Traditional ML", "BERT"],
    "training tweets": [len(ml_train), len(bert_train)],
    "validation tweets": ["20% taken from training for selection", len(bert_validation)],
    "test tweets": [len(ml_test), len(bert_test)]
}))
""")
md("""
## 6. Train the traditional models and log experiments

**TF-IDF** represents a tweet using weighted word and two-word frequencies. Its vocabulary is learned from training tweets only. **Word2Vec** learns 300-dimensional word vectors from training tweets only; the vectors of the words in each tweet are averaged.

The pipeline is: **features → optional SMOTE → classifier**. Keeping these steps together prevents training-only transformations from being fitted on evaluation data. The SVM implementation uses a linear kernel (`LinearSVC`). RF uses 150 trees, LR uses `C=1`, and MNB uses `alpha=1`. Full parameters are logged in MLflow.

Word2Vec coordinates can be negative. For the MNB–Word2Vec experiment only, a training-fitted min-max transformation with clipping makes them nonnegative. This is a practical approximation because MNB is naturally suited to count-like inputs. It is not needed for TF-IDF.

The implementation is in `train_ml.py`; its main pipeline construction is shown below. Set `RUN_ML = True` only when a fresh training run is wanted.
""")
code("""
from train_ml import make_pipeline, run_experiments

display(make_pipeline(feature="TFIDF", model="LR", balanced=True))
RUN_ML = False
if RUN_ML:
    run_experiments()

results = pd.read_csv(ROOT / "results/ml_results.csv")
main = results.loc[~results.ablation].copy()
assert len(main) == 24
display(main[["model", "feature", "variant", "balanced", "accuracy",
              "precision_macro", "recall_macro", "f1_macro", "validation_f1_macro"]].round(4))
""")
md("""
## 7. Understand the metrics

For each class, **precision** asks how often predictions of that class are correct, and **recall** asks how many actual tweets of that class were found. **F1** balances precision and recall. **Accuracy** is the fraction of all correct predictions.

Each run saves a classification report, confusion matrix, test predictions, model, parameters and metrics in MLflow. The following plot compares the three emoji treatments without hiding the feature type.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for feature, ax in zip(["TFIDF", "Word2Vec"], axes):
    table = main[main.feature == feature].pivot(index="model", columns="variant", values="f1_macro")
    table = table.reindex(columns=["I", "II", "III"])
    table.plot.bar(ax=ax, rot=0)
    ax.set(title=f"{feature}: test macro F1", xlabel="Classifier", ylabel="Macro F1", ylim=(0, 1))
    ax.legend(title="Variant")
plt.tight_layout()
plt.show()
""")
md("""
## 8. Select and register a model

The best traditional configuration is chosen using **validation macro F1**, not test accuracy. It is registered as `AirlineSentimentBestML` with the alias `champion`. The registry choice is limited to the traditional ML family because BERT uses a different test protocol.
""")
code("""
best = json.loads((ROOT / "results/best_model.json").read_text())
display(pd.Series(best, name="Registered model"))
best_row = main.loc[main.run_id == best["run_id"]].iloc[0]
report = json.loads((ROOT / "results" / best["name"] / "classification_report.json").read_text())
display(pd.DataFrame(report).T.round(4))
display(Image(filename=str(ROOT / "results" / best["name"] / "confusion_matrix.png")))
""")
md("""
## 9. Inspect errors

A confusion matrix shows which classes are mixed up. A few incorrect predictions help explain what a single accuracy number cannot show. Short messages, sarcasm and mixed feelings can be difficult to classify.
""")
code("""
predictions = pd.read_csv(ROOT / "results" / best["name"] / "predictions.csv", dtype={"tweet_id": str})
errors = predictions.loc[predictions.true != predictions.predicted]
error_examples = errors.merge(df[["tweet_id", "text"]], on="tweet_id")
display(error_examples[["text", "true", "predicted"]].head(6))
""")
md("""
## 10. Separate balancing from emoji handling

The paper changes balancing and emoji handling together between variants I and II. A difference between those variants cannot be attributed to emojis alone. To check this, I also run LR with TF-IDF for **variant I with SMOTE**, and **variant III without SMOTE**. With the main runs, these form a small two-by-two comparison.

The emoji subset results are descriptive only. That subset is relatively small, and its class mix differs from the remaining tweets. This is not a statistical significance test.
""")
code("""
ablation = results[(results.model == "LR") & (results.feature == "TFIDF") & results.variant.isin(["I", "III"])]
display(ablation[["variant", "balanced", "accuracy", "f1_macro", "validation_f1_macro"]].round(4))
display(main[["model", "feature", "variant", "emoji_test_rows",
              "emoji_subset_accuracy", "no_emoji_subset_accuracy"]].round(4))
""")
md("""
## 11. BERT-base implementation

BERT learns word meaning from the surrounding words. Here the pretrained `google-bert/bert-base-uncased` model is given a three-class classification head and **all its parameters are fine-tuned**. It is not replaced by a smaller model.

| Setting | Paper | Recorded CPU experiments |
|---|---|---|
| Maximum input length | 80 | 80 |
| Batch size | 16 | 16 |
| Learning rate | 0.00003 | 0.00003 |
| Optimizer | Adam | Adam |
| Epochs | 10 | 1 |
| Data split | 80:10:10 | 80:10:10 after duplicate checks |

For variants II/III, sampling gives each class equal expected probability during training; each epoch still contains the original training sample count. Validation and testing use every held-out example exactly once. This avoids attempting SMOTE on discrete token IDs. CPU bfloat16 autocasting accelerates the calculation while the model parameters remain float32.

`train_bert.py` contains the tokenization, batch loop, loss calculation, backpropagation, validation, checkpoint selection and final evaluation. It logs epoch history, metrics and complete trained checkpoints to MLflow. Its default is ten epochs. The earlier 64-tweet smoke test only checks that training works and is excluded from all comparisons below.
""")
code("""
from train_bert import run_variant

# The default below reproduces the paper's requested epoch count.
# It is intentionally disabled when reviewing the saved results.
RUN_BERT = False
if RUN_BERT:
    for variant in ["I", "II", "III"]:
        run_variant(variant, epochs=10)

bert_rows = []
for variant in ["I", "II", "III"]:
    path = ROOT / "results" / f"BERT_Variant_{variant}" / "summary.json"
    if path.exists():
        summary = json.loads(path.read_text())
        assert not summary["smoke_test"]
        bert_rows.append(summary)
bert = pd.DataFrame(bert_rows)
if not bert.empty:
    display(bert[["variant", "epochs_completed", "train_rows", "test_rows", "accuracy",
                  "precision_macro", "recall_macro", "f1_macro", "paper_accuracy", "accuracy_gap_pp"]].round(4))
else:
    display(Markdown("No full-dataset BERT run has finished. No BERT score is claimed."))
""")
code("""
for variant in ["I", "II", "III"]:
    path = ROOT / "results" / f"BERT_Variant_{variant}" / "learning_curves.png"
    if path.exists():
        display(Markdown(f"**BERT, variant {variant}:** One epoch gives a single point, so it cannot show a convergence trend."))
        display(Image(filename=str(path)))
""")
md("""
## 12. Compare the measured results with the paper

The reference values below are transcribed from **Table 2, page 10** of the supplied paper. Positive gaps mean this run's accuracy is higher; negative gaps mean lower. A gap is measured in **percentage points**, not relative percent.

Table 2 does not separate TF-IDF and Word2Vec, so the same reported classifier/variant value is shown against both feature types. This is a reference comparison, not an exact experiment match. The prose reverses the MNB accuracies for variants II and III; I consistently use Table 2 (81% and 80%). Some of the paper's class-specific metrics also do not agree exactly with the stated precision/recall formula. They are preserved as printed rather than silently corrected.
""")
code("""
paper = pd.read_csv(ROOT / "results/paper_table2.csv")
comparison = main[["model", "feature", "variant", "accuracy", "f1_macro", "paper_accuracy", "accuracy_gap_pp"]].copy()
display(comparison.round(4))

if not bert.empty:
    display(bert[["variant", "epochs_completed", "accuracy", "paper_accuracy", "accuracy_gap_pp"]].round(4))

# Show all three classes for the validation-selected traditional configuration.
reference = paper[(paper.model == best_row.model) & (paper.variant == best_row.variant)].iloc[0]
per_class = []
for label in LABELS:
    per_class.append({"class": label,
        "our precision": best_row[f"{label}_precision"], "paper precision": reference[f"{label}_precision"],
        "our recall": best_row[f"{label}_recall"], "paper recall": reference[f"{label}_recall"],
        "our F1": best_row[f"{label}_f1_score"], "paper F1": reference[f"{label}_f1_score"]})
display(pd.DataFrame(per_class).round(4))
""")

if (ROOT / "results/best_model.json").exists():
    best = json.loads((ROOT / "results/best_model.json").read_text())
    results = pd.read_csv(ROOT / "results/ml_results.csv")
    selected = results[results.run_id == best["run_id"]].iloc[0]
    md(f"""
### Observations from the completed runs

The validation-selected traditional configuration is **{best['name'].replace('_', ' ')}**. Its test accuracy is **{selected.accuracy:.2%}**, and its macro F1 is **{selected.f1_macro:.4f}**. The corresponding accuracy printed in the paper is **{selected.paper_accuracy:.0%}**, giving a difference of **{selected.accuracy_gap_pp:+.2f} percentage points**. This choice is based on validation macro F1; a different row may have a higher test accuracy.

The three class scores are not equal. That is why I use macro F1 alongside accuracy instead of relying only on the majority negative class. The plots and error examples show where performance is weaker.

I do not assume that replacing emojis always improves the model. The actual differences vary by feature type and classifier, and the balancing-only runs help check how much of a change comes from SMOTE. An emoji can also have several meanings, so a fixed replacement may sometimes lose useful context.

The gap from the paper can have several causes: the unavailable EMOJIXT dictionary, different dictionary coverage, deduplication, unspecified classical hyperparameters and random seeds, and different balancing choices for BERT. The BERT runs also have only one training epoch instead of ten. These factors prevent an exact reproduction claim. A higher or lower score by itself does not establish which one caused the difference.
""")

md("""
## 13. Inspect MLflow

Start the MLflow server using the command in `README.md`. The screenshot in `screenshots/mlflow_experiments.png` is captured from the actual local interface. The SQLite database and fitted model files are kept locally; running the training scripts recreates them on another computer. The repository includes the exported metrics, predictions and reports so the saved results can be checked without retraining.
""")
code("""
mlflow = configure_mlflow()
experiment = mlflow.get_experiment_by_name("Airline Emoji Sentiment")
runs = mlflow.search_runs([experiment.experiment_id])
display(runs[["tags.mlflow.runName", "status", "params.classifier"]].head(35))
client = mlflow.MlflowClient()
champion = client.get_model_version_by_alias("AirlineSentimentBestML", "champion")
print("Registry:", champion.name, "| version:", champion.version, "| run:", champion.run_id)
""")
md("""
## 14. Conclusion

This implementation compares emoji removal, descriptive replacement and sentiment replacement across the paper's traditional classifiers and BERT-base. MLflow records the settings, measured scores and trained models, and a validation-selected traditional model is registered for later use.

The results should be read as a transparent reproduction with stated differences. A stronger follow-up would obtain the authors' exact dictionary and code, train BERT for all ten epochs on a GPU, and repeat the experiment over several random seeds. That would make the comparison more reliable than a single split.

### References

1. Khan, A., Majumdar, D. & Mondal, B. (2025). *Sentiment analysis of emoji fused reviews using machine learning and Bert*. https://doi.org/10.1038/s41598-025-92286-0
2. CrowdFlower. *Twitter US Airline Sentiment*. https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
3. MLflow tracking and model registry documentation. https://mlflow.org/docs/latest/ml/tracking/ and https://mlflow.org/docs/latest/ml/model-registry/
4. BERT-base checkpoint. https://huggingface.co/google-bert/bert-base-uncased
5. SMOTE implementation. https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {"display_name": "Python (PAI assignment)", "language": "python", "name": "paii"}
nb.metadata.language_info = {"name": "python", "version": "3.12"}
nbf.write(nb, ROOT / "Assignment_2_Solution.ipynb")
print("Created Assignment_2_Solution.ipynb")
