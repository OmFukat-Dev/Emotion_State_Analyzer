import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .inference import EMOTION_CLASSES
from .utils import clean_text

TEXT_MODEL_DIR = os.path.join("data", "text_model_transformer")

LABEL_TO_ID = {emotion: idx for idx, emotion in enumerate(EMOTION_CLASSES)}
ID_TO_LABEL = {idx: emotion for emotion, idx in LABEL_TO_ID.items()}


def _find_csv(split: str):
    candidates = [
        os.path.join("data", "MELD.Raw", f"{split}_sent_emo.csv"),
        os.path.join("data", "raw", f"{split}_sent_emo.csv"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _normalize_text(text: str) -> str:
    return clean_text(str(text))


def _load_split_dataframe(split: str) -> pd.DataFrame:
    path = _find_csv(split)
    if path is None:
        return pd.DataFrame(columns=["text", "emotion"])
    df = pd.read_csv(path, usecols=["Utterance", "Emotion"])
    df = df.dropna(subset=["Utterance", "Emotion"]).copy()
    df["text"] = df["Utterance"].astype(str).map(_normalize_text)
    df["emotion"] = df["Emotion"].astype(str).str.lower()
    df = df[df["emotion"].isin(EMOTION_CLASSES)]
    df = df[df["text"].str.len() > 0]
    return df[["text", "emotion"]]


def _ensure_transformer_deps():
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
    except Exception as exc:
        raise ImportError(
            "Transformer text model dependencies are missing. "
            "Install torch + transformers."
        ) from exc


def load_transformer_text_classifier(
    model_dir: str = TEXT_MODEL_DIR,
    max_length: int = 128,
) -> Dict:
    _ensure_transformer_deps()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Transformer text model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return {
        "type": "transformer",
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
        "max_length": max_length,
        "classes": EMOTION_CLASSES,
    }


def build_text_classifier(max_rows: int = 20000) -> Dict:
    dataframes = []
    for split in ("train", "dev"):
        split_df = _load_split_dataframe(split)
        if not split_df.empty:
            dataframes.append(split_df)
    if not dataframes:
        raise FileNotFoundError("No MELD CSV files found for text classifier.")

    df = pd.concat(dataframes, ignore_index=True)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)

    texts = df["text"]
    labels = df["emotion"]
    if len(texts) == 0:
        raise ValueError("No trainable text samples found after preprocessing.")

    classifier = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    analyzer="word",
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "logreg",
                LogisticRegression(
                    max_iter=400,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    classifier.fit(texts, labels)

    return {
        "type": "tfidf",
        "pipeline": classifier,
        "classes": EMOTION_CLASSES,
    }


class _TextEmotionDataset:
    def __init__(self, texts, labels, tokenizer, max_length: int):
        self.texts = list(texts)
        self.labels = [LABEL_TO_ID[label] for label in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        import torch

        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _evaluate_transformer(model, loader, device) -> Tuple[float, float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            total_loss += float(loss.item())
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
    avg_loss = total_loss / max(1, len(loader))
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def train_transformer_text_classifier(
    output_dir: str = TEXT_MODEL_DIR,
    pretrained_model_name: str = "distilbert-base-uncased",
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    max_train_rows: int = None,
):
    _ensure_transformer_deps()
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers import get_linear_schedule_with_warmup

    train_df = _load_split_dataframe("train")
    dev_df = _load_split_dataframe("dev")
    if train_df.empty or dev_df.empty:
        raise ValueError("Train/dev MELD data is missing for transformer training.")

    if max_train_rows is not None and len(train_df) > max_train_rows:
        train_df = train_df.sample(max_train_rows, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_model_name,
        num_labels=len(EMOTION_CLASSES),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_dataset = _TextEmotionDataset(
        train_df["text"].tolist(),
        train_df["emotion"].tolist(),
        tokenizer,
        max_length=max_length,
    )
    dev_dataset = _TextEmotionDataset(
        dev_df["text"].tolist(),
        dev_df["emotion"].tolist(),
        tokenizer,
        max_length=max_length,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = max(1, num_epochs * len(train_loader))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_dev_loss = float("inf")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Training transformer text classifier on {device}...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(1, len(train_loader))
        dev_loss, dev_acc = _evaluate_transformer(model, dev_loader, device)
        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f} | dev_acc={dev_acc:.4f}"
        )

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"Saved improved transformer text model to {output_dir}")

    return output_dir


def predict_text_probabilities(model: Dict, text: str) -> np.ndarray:
    cleaned = _normalize_text(text)
    if not cleaned:
        probs = np.full(len(EMOTION_CLASSES), 1.0 / len(EMOTION_CLASSES), dtype=np.float32)
        probs[EMOTION_CLASSES.index("neutral")] += 0.2
        probs /= probs.sum()
        return probs

    if model is None:
        return np.full(len(EMOTION_CLASSES), 1.0 / len(EMOTION_CLASSES), dtype=np.float32)

    model_type = model.get("type", "tfidf")

    if model_type == "transformer":
        import torch

        tokenizer = model["tokenizer"]
        classifier = model["model"]
        device = model["device"]
        max_length = model["max_length"]

        encoded = tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = classifier(**encoded).logits.squeeze(0)
            probs = torch.softmax(logits, dim=0).cpu().numpy().astype(np.float32)
        if probs.shape[0] == len(EMOTION_CLASSES):
            return probs
        # Defensive fallback in case a mismatched checkpoint is loaded.
        uniform = np.full(len(EMOTION_CLASSES), 1.0 / len(EMOTION_CLASSES), dtype=np.float32)
        return uniform

    pipeline = model["pipeline"]
    predicted = pipeline.predict_proba([cleaned])[0]
    seen_classes = list(pipeline.classes_)

    probs = np.zeros(len(EMOTION_CLASSES), dtype=np.float32)
    for i, emotion in enumerate(EMOTION_CLASSES):
        if emotion in seen_classes:
            probs[i] = float(predicted[seen_classes.index(emotion)])

    total = float(probs.sum())
    if total <= 1e-8:
        probs[:] = 1.0 / len(EMOTION_CLASSES)
    else:
        probs /= total
    return probs
