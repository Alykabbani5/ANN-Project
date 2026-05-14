import re
import uuid
import threading
import time
from collections import Counter
from typing import Dict, Any, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import PlainTextResponse
from history_manager import load_history, add_experiment, create_report

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from transformers import AutoTokenizer, AutoModelForSequenceClassification

import json
from pathlib import Path

HISTORY_FILE = Path("history.json")

app = FastAPI(title="ANN Arabic Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: Dict[str, Dict[str, Any]] = {}


class TrainRequest(BaseModel):
    model_name: str = "ann"
    samples_per_class: int = 200
    epochs: int = 2
    batch_size: int = 16
    bert_max_length: int = 512
    device_choice: str = "auto"


def clean_arabic(text):
    text = re.sub(r"[إأآا]", "ا", str(text))
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "ء", text)
    text = re.sub(r"ئ", "ء", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[ًٌٍَُِّْ]", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def select_device(device_choice):
    if device_choice == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if device_choice == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_balanced_sanad(samples_per_class):
    dataset = load_dataset("arbml/SANAD", split="train")
    text_column = "Article"
    label_column = "label"
    label_names = dataset.features[label_column].names
    num_classes = len(label_names)

    selected_texts, selected_labels = [], []

    for label_id in range(num_classes):
        count = 0
        for row in dataset:
            if row[label_column] == label_id:
                selected_texts.append(clean_arabic(row[text_column]))
                selected_labels.append(row[label_column])
                count += 1
            if count >= samples_per_class:
                break

    return selected_texts, selected_labels, label_names


def safe_report(y_true, y_pred, label_names):
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        target_names=label_names,
        zero_division=0
    )


class TfidfDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features.toarray(), dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


class ANNClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def encode_text(self, text):
        ids = [self.vocab.get(w, self.vocab["<UNK>"]) for w in text.split()]
        ids = ids[:self.max_len] + [self.vocab["<PAD>"]] * max(0, self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.encode_text(self.texts[index]), torch.tensor(self.labels[index], dtype=torch.long)


def build_vocab(texts, max_vocab_size=10000):
    counts = Counter()
    for text in texts:
        counts.update(text.split())

    vocab = {"<PAD>": 0, "<UNK>": 1}

    for word, _ in counts.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)

    return vocab


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.35)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(combined))


class BertDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        enc = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long)
        }


def run_tfidf(texts, labels, label_names):
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)

    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "precision": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "report": safe_report(y_test, preds, label_names),
        "test_samples": len(y_test),
    }


def run_ann(texts, labels, label_names, epochs, batch_size, device):
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    train_loader = DataLoader(TfidfDataset(X_train_vec, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TfidfDataset(X_test_vec, y_test), batch_size=batch_size)

    model = ANNClassifier(X_train_vec.shape[1], len(label_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    losses = []

    for _ in range(epochs):
        model.train()
        total_loss = 0

        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)

            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        losses.append(round(total_loss / len(train_loader), 4))

    preds, true = [], []

    model.eval()

    with torch.no_grad():
        for features, targets in test_loader:
            outputs = model(features.to(device))
            preds.extend(torch.argmax(outputs, dim=1).cpu().tolist())
            true.extend(targets.tolist())

    return {
        "accuracy": round(float(accuracy_score(true, preds)), 4),
        "macro_f1": round(float(f1_score(true, preds, average="macro")), 4),
        "precision": round(float(precision_score(true, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(true, preds, average="macro", zero_division=0)), 4),
        "report": safe_report(true, preds, label_names),
        "losses": losses,
        "test_samples": len(true),
    }


def run_lstm(texts, labels, label_names, epochs, batch_size, device):
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    vocab = build_vocab(X_train)

    train_loader = DataLoader(TextDataset(X_train, y_train, vocab), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TextDataset(X_test, y_test, vocab), batch_size=batch_size)

    model = LSTMClassifier(len(vocab), 128, 128, len(label_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    losses = []

    for _ in range(epochs):
        model.train()
        total_loss = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        losses.append(round(total_loss / len(train_loader), 4))

    preds, true = [], []

    model.eval()

    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs.to(device))
            preds.extend(torch.argmax(outputs, dim=1).cpu().tolist())
            true.extend(targets.tolist())

    return {
        "accuracy": round(float(accuracy_score(true, preds)), 4),
        "macro_f1": round(float(f1_score(true, preds, average="macro")), 4),
        "precision": round(float(precision_score(true, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(true, preds, average="macro", zero_division=0)), 4),
        "report": safe_report(true, preds, label_names),
        "losses": losses,
        "test_samples": len(true),
    }


def run_bert(texts, labels, label_names, epochs, device, max_length):
    model_name = "NAMAA-Space/AraModernBert-Base-V1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_names)
    ).to(device)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_loader = DataLoader(BertDataset(X_train, y_train, tokenizer, max_length), batch_size=1, shuffle=True)
    test_loader = DataLoader(BertDataset(X_test, y_test, tokenizer, max_length), batch_size=1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    losses = []

    for _ in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device)
            )

            outputs.loss.backward()
            optimizer.step()

            total_loss += outputs.loss.item()

        losses.append(round(total_loss / len(train_loader), 4))

    preds, true = [], []

    model.eval()

    with torch.no_grad():
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device)
            )

            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().tolist())
            true.extend(batch["labels"].tolist())

    return {
        "accuracy": round(float(accuracy_score(true, preds)), 4),
        "macro_f1": round(float(f1_score(true, preds, average="macro")), 4),
        "precision": round(float(precision_score(true, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(true, preds, average="macro", zero_division=0)), 4),
        "report": safe_report(true, preds, label_names),
        "losses": losses,
        "test_samples": len(true),
    }


def train_job(job_id: str, req: TrainRequest):
    start_time = time.time()

    try:
        jobs[job_id]["status"] = "loading_dataset"

        device = select_device(req.device_choice)

        texts, labels, label_names = load_balanced_sanad(req.samples_per_class)

        jobs[job_id]["status"] = "training"
        jobs[job_id]["device"] = str(device)
        jobs[job_id]["device_choice"] = req.device_choice
        jobs[job_id]["total_samples"] = len(texts)
        jobs[job_id]["class_distribution"] = dict(Counter(labels))

        if req.model_name == "tfidf":
            result = run_tfidf(texts, labels, label_names)
        elif req.model_name == "ann":
            result = run_ann(texts, labels, label_names, req.epochs, req.batch_size, device)
        elif req.model_name == "lstm":
            result = run_lstm(texts, labels, label_names, req.epochs, req.batch_size, device)
        elif req.model_name == "aramodernbert":
            result = run_bert(texts, labels, label_names, req.epochs, device, req.bert_max_length)
        else:
            raise ValueError("Unknown model_name")

        end_time = time.time()
        training_time = round(end_time - start_time, 2)

        result["model_name"] = req.model_name
        result["label_names"] = label_names
        result["samples_per_class"] = req.samples_per_class
        result["total_samples"] = len(texts)
        result["epochs"] = req.epochs
        result["batch_size"] = req.batch_size
        result["device"] = str(device)
        result["device_choice"] = req.device_choice
        result["training_time"] = f"{training_time} seconds"

        experiment = {
            "model": req.model_name,
            "samples_per_class": req.samples_per_class,
            "total_samples": len(texts),
            "accuracy": round(result["accuracy"] * 100, 2),
            "macro_f1": round(result["macro_f1"] * 100, 2),
            "precision": round(result["precision"] * 100, 2),
            "recall": round(result["recall"] * 100, 2),
            "training_time": f"{training_time} seconds",
            "device": str(device),
            "device_choice": req.device_choice,
            "epochs": req.epochs,
            "batch_size": req.batch_size,
            "test_samples": result.get("test_samples", 0)
        }

        saved_experiment = add_experiment(experiment)

        result["saved_experiment"] = saved_experiment

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = result

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)


@app.get("/")
def root():
    return {"message": "ANN Arabic Classification API is running"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    }


@app.get("/api/history")
def get_history():
    return load_history()


@app.get("/api/export", response_class=PlainTextResponse)
def export_report():
    return create_report()


@app.post("/api/train")
def train(req: TrainRequest):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued"}

    thread = threading.Thread(target=train_job, args=(job_id, req), daemon=True)
    thread.start()

    return {"job_id": job_id, "message": "Training started"}


@app.get("/api/status/{job_id}")
def status(job_id: str):
    return jobs.get(job_id, {"status": "not_found"})