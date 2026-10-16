#!/usr/bin/env python3
"""Fine-tune XLM-RoBERTa as the supervised baseline, and score it like the rest.

One shared encoder with eight heads — Tactic, Role, Target, Vulnerability and
the four Feature dimensions — each a multi-label problem over the taxonomy paths
that section's annotators actually used. Sections an annotator left empty are
negatives, so every head sees every row.

Decision thresholds are tuned per head on the dev split using the paper's own
path metric, then the test predictions are written in the same JSON shape the
LLM runs produce and scored by the same evaluate.py. No parallel evaluation
path: whatever advantage or disadvantage the metric carries applies equally.

    python3 Analysis/supervised/train.py --labels per-annotator --seed 1
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (AutoConfig, AutoModel, AutoTokenizer, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Analysis"))
from rescore import load_scorer, SECTIONS  # noqa: E402

DATA = HERE / "data"
FEATURE_DIMS = ["Number", "Human vs bot", "Identity", "Type of activism"]
TREE_SECTIONS = ["Tactic", "Role", "Target", "Vulnerability"]
HEADS = TREE_SECTIONS + FEATURE_DIMS


class MultiHeadClassifier(nn.Module):
    """Shared encoder, one linear head per taxonomy section or Feature dimension."""

    def __init__(self, model_name, head_sizes, dropout=0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.head_sizes = head_sizes
        hidden = self.config.hidden_size
        self.heads = nn.ModuleDict({h: nn.Linear(hidden, n) for h, n in head_sizes.items()})
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(out.last_hidden_state[:, 0])  # <s> token
        logits = torch.cat([self.heads[h](pooled) for h in self.head_sizes], dim=-1)
        loss = self.loss_fn(logits, labels.float()) if labels is not None else None
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}


class RowDataset(Dataset):
    def __init__(self, rows, tokenizer, label_index, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_index = label_index
        self.width = sum(len(v) for v in label_index.values())
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        enc = self.tokenizer(row["text"], truncation=True, max_length=self.max_length,
                             padding="max_length", return_tensors="pt")
        target = torch.zeros(self.width)
        offset = 0
        for head in HEADS:
            index = self.label_index[head]
            for path in row["labels"].get(head, []):
                key = tuple(path)
                if key in index:
                    target[offset + index[key]] = 1.0
            offset += len(index)
        return {"input_ids": enc["input_ids"][0],
                "attention_mask": enc["attention_mask"][0],
                "labels": target}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def head_slices(label_space):
    """Where each head's classes live inside the concatenated logit vector."""
    slices, offset = {}, 0
    for head in HEADS:
        n = len(label_space[head])
        slices[head] = slice(offset, offset + n)
        offset += n
    return slices


def predict_logits(trainer, dataset):
    return trainer.predict(dataset).predictions


def paths_from_probs(probs, label_space, slices, thresholds):
    """Turn one row of probabilities into the taxonomy dict the scorer reads."""
    chosen = {}
    for head in HEADS:
        head_probs = probs[slices[head]]
        classes = label_space[head]
        picked = [classes[i] for i, p in enumerate(head_probs) if p >= thresholds[head]]
        if not picked and head in FEATURE_DIMS:
            # Every dimension is mandatory for the LLM agents too: fall back to
            # the single most likely class rather than leaving the dimension out.
            picked = [classes[int(np.argmax(head_probs))]]
        chosen[head] = picked

    taxonomy = {s: [p for p in chosen[s]] for s in TREE_SECTIONS}
    feature = []
    for dim in FEATURE_DIMS:                      # canonical order, concatenated
        for path in chosen[dim][:1]:
            feature.extend(path)
    taxonomy["Feature"] = [feature] if feature else []
    for s in TREE_SECTIONS:
        taxonomy[s] = [sum(taxonomy[s], [])] if taxonomy[s] else []
    return taxonomy


def write_predictions(messages, probs, label_space, slices, thresholds, path):
    out = []
    for message, row in zip(messages, probs):
        out.append({"channel": message.get("channel"), "id": message["id"],
                    "message": message["message"],
                    "taxonomy": paths_from_probs(row, label_space, slices, thresholds)})
    pathlib.Path(path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return path


def score(scorer, predictions_path, ground_truth):
    return scorer.evaluate_file(str(predictions_path), ground_truth)["summary"]


def tune_thresholds(scorer, messages, probs, label_space, slices, workdir):
    """Pick each head's threshold by the paper's own metric, greedily, on dev."""
    thresholds = {h: 0.5 for h in HEADS}
    grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    tmp = workdir / "_dev_pred.json"

    for head in HEADS:
        target = "Feature" if head in FEATURE_DIMS else head
        best, best_value = thresholds[head], -1.0
        for t in grid:
            thresholds[head] = t
            write_predictions(messages, probs, label_space, slices, thresholds, tmp)
            value = score(scorer, tmp, messages)["section_means"].get(target) or 0.0
            if value > best_value:
                best, best_value = t, value
        thresholds[head] = best
        print(f"  {head:<18} threshold {best:.2f}  ({target} = {best_value:.4f})")
    return thresholds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", choices=["per-annotator", "majority"], default="per-annotator")
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only this many training rows (smoke tests)")
    args = parser.parse_args()

    set_seed(args.seed)
    workdir = pathlib.Path(args.out or HERE / "runs" / f"{args.labels}_seed{args.seed}")
    workdir.mkdir(parents=True, exist_ok=True)

    label_space = json.loads((DATA / "label_space.json").read_text("utf-8"))
    label_index = {h: {tuple(p): i for i, p in enumerate(label_space[h])} for h in HEADS}
    slices = head_slices(label_space)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_rows = read_jsonl(DATA / f"train_{args.labels}.jsonl")
    dev_rows = read_jsonl(DATA / f"dev_{args.labels}.jsonl")
    if args.limit:
        train_rows, dev_rows = train_rows[:args.limit], dev_rows[:args.limit // 4]
    train_ds = RowDataset(train_rows, tokenizer, label_index, args.max_length)
    dev_ds = RowDataset(dev_rows, tokenizer, label_index, args.max_length)

    model = MultiHeadClassifier(args.model, {h: len(label_space[h]) for h in HEADS})

    training_args = TrainingArguments(
        output_dir=str(workdir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        weight_decay=0.01,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        logging_steps=100,
        seed=args.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()

    scorer = load_scorer()
    dev_messages = json.loads((DATA / "dev_messages.json").read_text("utf-8"))
    test_messages = json.loads((ROOT / "test_dataset.json").read_text("utf-8"))

    print("\nTuning thresholds on dev with the paper's metric:")
    dev_ds_msgs = RowDataset([{"text": m["message"], "labels": {}} for m in dev_messages],
                             tokenizer, label_index, args.max_length)
    dev_probs = 1 / (1 + np.exp(-predict_logits(trainer, dev_ds_msgs)))
    thresholds = tune_thresholds(scorer, dev_messages, dev_probs, label_space, slices, workdir)

    test_ds = RowDataset([{"text": m["message"], "labels": {}} for m in test_messages],
                         tokenizer, label_index, args.max_length)
    test_probs = 1 / (1 + np.exp(-predict_logits(trainer, test_ds)))
    predictions = workdir / "predictions_test.json"
    write_predictions(test_messages, test_probs, label_space, slices, thresholds, predictions)
    # Keep the raw probabilities so thresholds can be revisited without re-running
    # inference; only the decision rule changes, never the model.
    np.save(workdir / "probs_test.npy", test_probs)
    np.save(workdir / "probs_dev.npy", dev_probs)

    summary = score(scorer, predictions, test_messages)
    (workdir / "summary.json").write_text(json.dumps(
        {"args": vars(args), "thresholds": thresholds, "test": summary},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nTEST  overall {summary['overall_score']:.4f}")
    for section in SECTIONS:
        print(f"  {section:<15} {summary['section_means'][section]:.4f}")
    print(f"\nsaved to {workdir}")


if __name__ == "__main__":
    main()
