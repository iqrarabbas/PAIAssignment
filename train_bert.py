"""Fine-tune actual BERT-base; default settings follow the paper's hyperparameters.

SMOTE cannot interpolate integer token IDs. For variants II/III, class-balanced
sampling is used instead. This deliberate difference is recorded in every run.
"""
import os
from pathlib import Path
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".cache/huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/paii-matplotlib")
import argparse
from contextlib import nullcontext
import copy
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import BertForSequenceClassification, BertTokenizerFast
from sentiment import ROOT, SEED, LABELS, PAPER_ACCURACY, clean_text, configure_mlflow, load_data, make_splits, scores


class TweetDataset(Dataset):
    def __init__(self, frame, tokenizer, variant):
        texts = [clean_text(t, variant, for_bert=True) for t in frame.text]
        self.encoded = tokenizer(texts, truncation=True, padding="max_length", max_length=80, return_tensors="pt")
        self.labels = torch.tensor([LABELS.index(s) for s in frame.airline_sentiment], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{k: v[index] for k, v in self.encoded.items()}, "labels": self.labels[index]}


def run_variant(variant, epochs=10, limit=None, threads=8, batch_size=16):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    configure_mlflow()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # CPU bfloat16 uses the machine's accelerated kernels; parameters stay float32.
    amp = lambda: torch.autocast(device_type="cpu", dtype=torch.bfloat16) if device.type == "cpu" else nullcontext()
    df, audit = load_data()
    train, validation, test = make_splits(df, bert=True)
    if limit:
        def subset(frame, size):
            if len(frame) <= size:
                return frame
            from sklearn.model_selection import train_test_split
            sample, _ = train_test_split(frame, train_size=size, random_state=SEED, stratify=frame.airline_sentiment)
            return sample
        train, validation, test = subset(train, limit), subset(validation, max(30, limit // 8)), subset(test, max(30, limit // 8))
    checkpoint = ROOT / ".cache/bert-base-uncased"
    source = str(checkpoint) if (checkpoint / "model.safetensors").exists() else "google-bert/bert-base-uncased"
    tokenizer = BertTokenizerFast.from_pretrained(source)
    model = BertForSequenceClassification.from_pretrained(source, num_labels=3,
              id2label=dict(enumerate(LABELS)), label2id={s: i for i, s in enumerate(LABELS)})
    model.to(device)
    training_data = TweetDataset(train, tokenizer, variant)
    validation_data = TweetDataset(validation, tokenizer, variant)
    test_data = TweetDataset(test, tokenizer, variant)
    generator = torch.Generator().manual_seed(SEED)
    sampler = None
    if variant != "I":
        counts = torch.bincount(training_data.labels)
        weights = (1.0 / counts.float())[training_data.labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(training_data), replacement=True, generator=generator)
    train_loader = DataLoader(training_data, batch_size=batch_size, sampler=sampler,
                              shuffle=sampler is None, generator=generator)
    val_loader = DataLoader(validation_data, batch_size=batch_size)
    test_loader = DataLoader(test_data, batch_size=batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)

    def evaluate(loader):
        model.eval()
        all_true, all_pred, loss_sum, count = [], [], 0., 0
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with amp():
                    output = model(**batch)
                predicted = output.logits.argmax(dim=1)
                labels = batch["labels"]
                all_true.extend(labels.cpu().tolist())
                all_pred.extend(predicted.cpu().tolist())
                loss_sum += output.loss.item() * len(labels)
                count += len(labels)
        truth = [LABELS[i] for i in all_true]
        predictions = [LABELS[i] for i in all_pred]
        metrics, report = scores(truth, predictions)
        metrics["loss"] = loss_sum / count
        return metrics, report, predictions

    smoke = bool(limit)
    name = f"BERT_Variant_{variant}" + ("_smoke" if smoke else "")
    directory = ROOT / "results" / name
    directory.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"variant": variant, "classifier": "BERT", "checkpoint": "google-bert/bert-base-uncased",
              "epochs_requested": epochs, "batch_size": batch_size, "max_length": 80, "learning_rate": 3e-5,
              "optimizer": "Adam", "seed": SEED, "train_rows": len(train), "validation_rows": len(validation),
              "test_rows": len(test), "smoke_test": smoke, "device": str(device),
              "balance_method": "none" if variant == "I" else "class-balanced weighted sampling",
              "cpu_autocast": "bfloat16" if device.type == "cpu" else "disabled",
              "custom_dictionary": "open approximation, not EMOJIXT" if variant == "III" else "not used",
              "source_sha256": audit["source_sha256"]})
        mlflow.set_tags({"family": "BERT", "status_note": "smoke test, not paper reproduction" if smoke else "full dataset",
                         "paper_doi": "10.1038/s41598-025-92286-0"})
        mlflow.log_dict({"train": train.tweet_id.tolist(), "validation": validation.tweet_id.tolist(),
                         "test": test.tweet_id.tolist()}, "split_ids.json")
        history, best_f1, best_state = [], -1., None
        started = time.perf_counter()
        for epoch in range(epochs):
            model.train()
            total_loss, total_correct, total_seen = 0., 0, 0
            for step, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with amp():
                    output = model(**batch)
                output.loss.backward()
                optimizer.step()
                size = len(batch["labels"])
                total_loss += output.loss.item() * size
                total_correct += int((output.logits.argmax(1) == batch["labels"]).sum())
                total_seen += size
                if step % 100 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"{name} epoch {epoch+1}/{epochs}, step {step}/{len(train_loader)}, elapsed={elapsed:.0f}s", flush=True)
            val_metrics, _, _ = evaluate(val_loader)
            entry = {"epoch": epoch + 1, "train_loss": total_loss / total_seen,
                     "train_accuracy": total_correct / total_seen,
                     "validation_loss": val_metrics["loss"], "validation_accuracy": val_metrics["accuracy"],
                     "validation_f1_macro": val_metrics["f1_macro"]}
            history.append(entry)
            mlflow.log_metrics({k: v for k, v in entry.items() if k != "epoch"}, step=epoch+1)
            pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
            print(entry, flush=True)
            if val_metrics["f1_macro"] > best_f1:
                best_f1 = val_metrics["f1_macro"]
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        metrics, report, predictions = evaluate(test_loader)
        metrics["training_seconds"] = time.perf_counter() - started
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_params({"best_epoch": best_epoch, "epochs_completed": epochs})
        model_dir = ROOT / "models" / name
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        # Log the complete HF checkpoint as model artifacts, without pickle.
        mlflow.log_artifacts(str(model_dir), artifact_path="trained_model")
        (directory / "classification_report.json").write_text(json.dumps(report, indent=2))
        pd.DataFrame({"tweet_id": test.tweet_id, "true": test.airline_sentiment,
                      "predicted": predictions}).to_csv(directory / "predictions.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        hist = pd.DataFrame(history)
        axes[0].plot(hist.epoch, hist.train_accuracy, label="train")
        axes[0].plot(hist.epoch, hist.validation_accuracy, label="validation")
        axes[0].set_title("Accuracy")
        axes[1].plot(hist.epoch, hist.train_loss, label="train")
        axes[1].plot(hist.epoch, hist.validation_loss, label="validation")
        axes[1].set_title("Loss")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "learning_curves.png", dpi=150)
        plt.close(fig)
        summary = {"run_id": run.info.run_id, "variant": variant, "smoke_test": smoke,
                   "epochs_completed": epochs, "best_epoch": best_epoch, "train_rows": len(train),
                   "validation_rows": len(validation), "test_rows": len(test),
                   **metrics, "paper_accuracy": PAPER_ACCURACY["BERT"][variant],
                   "accuracy_gap_pp": 100 * (metrics["accuracy"] - PAPER_ACCURACY["BERT"][variant])}
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
        mlflow.log_artifacts(str(directory), artifact_path="evaluation")
        print(json.dumps(summary, indent=2), flush=True)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=["I", "II", "III"], default=["I", "II", "III"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Small stratified smoke test; never counted as full results")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or (args.limit is not None and args.limit < 30):
        parser.error("epochs must be positive and limit must be at least 30")
    for variant in args.variants:
        run_variant(variant, args.epochs, args.limit, args.threads)
