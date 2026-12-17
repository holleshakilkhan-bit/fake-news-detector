"""
Fake News Detector — BERT fine-tuning script
=============================================
Fine-tunes a pre-trained BERT model (bert-base-uncased by default) for
binary fake/real news classification using Hugging Face Transformers.

This script does NOT ship with a trained model and makes no accuracy
claims. You must download a dataset yourself (see README.md), train,
and evaluate on a held-out test set before trusting any prediction.

Expected CSV format (train and test files):
    text,label
    "Some news article text...",0
    "Another article text...",1
    where label 0 = FAKE, 1 = REAL  (keep this mapping consistent!)

Usage:
    pip install -r requirements.txt
    python train_bert.py --train data/train.csv --test data/test.csv
    python train_bert.py --train data/train.csv --test data/test.csv \
        --model bert-base-uncased --epochs 3 --output-dir ./bert-fake-news

After training, predict with:
    python train_bert.py --predict "Paste a headline here" \
        --output-dir ./bert-fake-news
"""

import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune BERT for fake news detection")
    p.add_argument("--train", help="Path to training CSV with columns: text,label")
    p.add_argument("--test", help="Path to test CSV with columns: text,label")
    p.add_argument("--model", default="bert-base-uncased",
                   help="Pre-trained model name (default: bert-base-uncased). "
                        "For Bangla text try: csebuetnlp/banglabert")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=256,
                   help="Max token length; BERT supports up to 512")
    p.add_argument("--output-dir", default="./bert-fake-news")
    p.add_argument("--predict", help="Run prediction on this text instead of training")
    return p.parse_args()


def load_csv(path):
    import pandas as pd
    if not os.path.exists(path):
        sys.exit(f"ERROR: file not found: {path}\nSee README.md for dataset download links.")
    df = pd.read_csv(path)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: {path} is missing columns {missing}. Expected: text,label")
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    bad = set(df["label"].unique()) - {0, 1}
    if bad:
        sys.exit(f"ERROR: labels must be 0 (FAKE) or 1 (REAL), found: {bad}")
    return df


def train(args):
    import numpy as np
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              Trainer, TrainingArguments)

    train_df = load_csv(args.train)
    test_df = load_csv(args.test) if args.test else None
    print(f"Train rows: {len(train_df)} | label counts: {train_df['label'].value_counts().to_dict()}")
    if test_df is not None:
        print(f"Test rows:  {len(test_df)} | label counts: {test_df['label'].value_counts().to_dict()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True,
                         max_length=args.max_len, padding="max_length")

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tokenize, batched=True)
    test_ds = None
    if test_df is not None:
        test_ds = Dataset.from_pandas(test_df[["text", "label"]]).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2,
        id2label={0: "FAKE", 1: "REAL"}, label2id={"FAKE": 0, "REAL": 1},
    )

    def compute_metrics(eval_pred):
        from sklearn.metrics import accuracy_score, classification_report
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        print(classification_report(labels, preds, target_names=["FAKE", "REAL"]))
        return {"accuracy": accuracy_score(labels, preds)}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch" if test_ds is not None else "no",
        save_strategy="epoch",
        load_best_model_at_end=test_ds is not None,
        logging_steps=50,
        report_to=[],  # no external tracking
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics if test_ds is not None else None,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nSaved fine-tuned model to {args.output_dir}")
    if test_ds is not None:
        print("Final test metrics:", trainer.evaluate())


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not os.path.isdir(args.output_dir):
        sys.exit(f"ERROR: no trained model at {args.output_dir}. Train first (see README.md).")
    tokenizer = AutoTokenizer.from_pretrained(args.output_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.output_dir)
    model.eval()

    inputs = tokenizer(args.predict, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0]
    labels = ["FAKE", "REAL"]
    for label, prob in zip(labels, probs.tolist()):
        print(f"{label}: {prob:.2%}")
    print("\nNote: this is a model prediction, not proof. Always verify with trusted sources.")


if __name__ == "__main__":
    args = parse_args()
    if args.predict:
        predict(args)
    elif args.train:
        train(args)
    else:
        sys.exit("Nothing to do. Use --train data/train.csv or --predict \"text\". See README.md.")
