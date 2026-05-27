#!/usr/bin/env python3
"""
Fine-tuning de BERT para NER usando a base HAREM
e avaliação final na base de validação do usuário.

Formato esperado dos arquivos JSONL:
{
  "id": "...",
  "text": "...",
  "tokens": [...],
  "ner_tags": [...]
}
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from seqeval.metrics import (
    accuracy_score,
    classification_report as seqeval_classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

# HAREM já convertido para JSONL no mesmo formato do seu dataset
HAREM_TRAIN_FILE = "harem/train.jsonl"
HAREM_VALID_FILE = "harem/validation.jsonl"

# sua base de validação
MY_VALIDATION_FILE = "modelo/dataset/validation.jsonl"

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
OUTPUT_DIR = "modelo/bert/outputs/bert_harem_finetuned"

MAX_LENGTH = 256
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
EPOCHS = 5
SEED = 123

USE_CUDA = torch.cuda.is_available()
FP16 = USE_CUDA

CANONICAL_ENTITIES = ["PESSOA", "LOCAL"]

ENTITY_ALIASES = {
    "PESSOA": {"PESSOA", "PERSON", "PER"},
    "LOCAL": {"LOCAL", "LOC", "LOCATION", "LUGAR"},
}


# ==========================================================
# LEITURA
# ==========================================================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Arquivo vazio: {path}")
    return rows


# ==========================================================
# NORMALIZAÇÃO DE LABELS
# ==========================================================
def normalize_entity_name(name: str) -> Optional[str]:
    if not name:
        return None

    name = str(name).strip().upper()

    for canonical, aliases in ENTITY_ALIASES.items():
        if name == canonical or name in aliases:
            return canonical

    return None


def canonicalize_iob_label(label: str) -> str:
    """
    Mantém apenas:
    - O
    - B-PESSOA / I-PESSOA
    - B-LOCAL / I-LOCAL

    Tudo que não for PESSOA/LOCAL vira O.
    """
    if not label:
        return "O"

    label = str(label).strip().upper()

    if label == "O":
        return "O"

    prefix = "B"
    raw = label

    if label.startswith("B-"):
        prefix = "B"
        raw = label[2:]
    elif label.startswith("I-"):
        prefix = "I"
        raw = label[2:]
    elif label.startswith("S-"):
        prefix = "B"
        raw = label[2:]
    elif label.startswith("E-"):
        prefix = "I"
        raw = label[2:]

    entity = normalize_entity_name(raw)
    if entity is None:
        return "O"

    return f"{prefix}-{entity}"


def normalize_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []

    for row in rows:
        new_row = dict(row)
        new_row["ner_tags"] = [canonicalize_iob_label(tag) for tag in row["ner_tags"]]
        normalized.append(new_row)

    return normalized


# ==========================================================
# LABELS
# ==========================================================
def infer_labels(*datasets_rows: List[Dict[str, Any]]) -> List[str]:
    labels = {"O"}

    for rows in datasets_rows:
        for row in rows:
            labels.update(row["ner_tags"])

    def sort_key(label: str):
        if label == "O":
            return (0, label)
        prefix, entity = label.split("-", 1)
        return (1 if prefix == "B" else 2, entity)

    return sorted(labels, key=sort_key)


# ==========================================================
# DATASET
# ==========================================================
def build_dataset_dict(
    harem_train_rows: List[Dict[str, Any]],
    harem_valid_rows: List[Dict[str, Any]],
    my_valid_rows: List[Dict[str, Any]],
) -> DatasetDict:
    return DatasetDict(
        {
            "train": Dataset.from_list(harem_train_rows),
            "validation_harem": Dataset.from_list(harem_valid_rows),
            "validation_my": Dataset.from_list(my_valid_rows),
        }
    )


# ==========================================================
# MÉTRICAS
# ==========================================================
def compute_detailed_metrics(
    true_labels: List[List[str]],
    true_predictions: List[List[str]],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], str]:
    overall_metrics = {
        "precision": float(precision_score(true_labels, true_predictions)),
        "recall": float(recall_score(true_labels, true_predictions)),
        "f1": float(f1_score(true_labels, true_predictions)),
        "accuracy": float(accuracy_score(true_labels, true_predictions)),
    }

    report_dict = seqeval_classification_report(
        true_labels,
        true_predictions,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for entity in CANONICAL_ENTITIES:
        entity_report = report_dict.get(entity, {})
        per_class_metrics[entity] = {
            "precision": float(entity_report.get("precision", 0.0)),
            "recall": float(entity_report.get("recall", 0.0)),
            "f1": float(entity_report.get("f1-score", 0.0)),
            "support": float(entity_report.get("support", 0.0)),
        }

    report_text = seqeval_classification_report(
        true_labels,
        true_predictions,
        digits=4,
        zero_division=0,
    )

    return overall_metrics, per_class_metrics, report_text


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def print_pretty_metrics(title: str, metrics: Dict[str, float]) -> None:
    print()
    print("=" * 50)
    print(f"{title:^50}")
    print("=" * 50)
    for key in ["loss", "precision", "recall", "f1", "accuracy"]:
        if key in metrics:
            print(f"{key.capitalize():<12}: {format_metric(metrics[key])}")
    print("=" * 50)


def print_pretty_per_class_metrics(title: str, per_class_metrics: Dict[str, Dict[str, float]]) -> None:
    print()
    print("=" * 72)
    print(f"{title:^72}")
    print("=" * 72)
    print(f"{'Classe':<20} {'Precision':>12} {'Recall':>12} {'F1-score':>12} {'Support':>12}")
    print("-" * 72)

    for entity_name, metrics in per_class_metrics.items():
        print(
            f"{entity_name:<20} "
            f"{format_metric(metrics['precision']):>12} "
            f"{format_metric(metrics['recall']):>12} "
            f"{format_metric(metrics['f1']):>12} "
            f"{int(metrics['support']):>12}"
        )

    print("=" * 72)


def extract_main_metrics(metrics: Dict[str, Any], prefix: str) -> Dict[str, float]:
    return {
        "loss": float(metrics.get(f"{prefix}_loss", 0.0)),
        "precision": float(metrics.get(f"{prefix}_precision", 0.0)),
        "recall": float(metrics.get(f"{prefix}_recall", 0.0)),
        "f1": float(metrics.get(f"{prefix}_f1", 0.0)),
        "accuracy": float(metrics.get(f"{prefix}_accuracy", 0.0)),
    }


def extract_per_class_metrics(
    metrics: Dict[str, Any],
    prefix: str,
) -> Dict[str, Dict[str, float]]:
    per_class = {}

    for entity in CANONICAL_ENTITIES:
        per_class[entity] = {
            "precision": float(metrics.get(f"{prefix}_{entity}_precision", 0.0)),
            "recall": float(metrics.get(f"{prefix}_{entity}_recall", 0.0)),
            "f1": float(metrics.get(f"{prefix}_{entity}_f1", 0.0)),
            "support": float(metrics.get(f"{prefix}_{entity}_support", 0.0)),
        }

    return per_class


# ==========================================================
# COMPATIBILIDADE COM VERSÕES
# ==========================================================
def build_training_arguments(**kwargs) -> TrainingArguments:
    signature = inspect.signature(TrainingArguments.__init__)
    valid_params = set(signature.parameters.keys())

    converted = dict(kwargs)

    if "evaluation_strategy" in valid_params and "eval_strategy" in converted:
        converted["evaluation_strategy"] = converted.pop("eval_strategy")

    filtered = {k: v for k, v in converted.items() if k in valid_params}
    return TrainingArguments(**filtered)


def build_trainer(**kwargs) -> Trainer:
    signature = inspect.signature(Trainer.__init__)
    valid_params = set(signature.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid_params}
    return Trainer(**filtered)


# ==========================================================
# TOKENIZAÇÃO
# ==========================================================
def make_tokenize_and_align_labels_fn(tokenizer, label2id):
    def tokenize_and_align_labels(examples: Dict[str, Any]) -> Dict[str, Any]:
        tokenized = tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=MAX_LENGTH,
        )

        aligned_labels = []
        for batch_idx, word_labels in enumerate(examples["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=batch_idx)
            previous_word_idx = None
            label_ids = []

            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label2id[word_labels[word_idx]])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx

            aligned_labels.append(label_ids)

        tokenized["labels"] = aligned_labels
        return tokenized

    return tokenize_and_align_labels


# ==========================================================
# PREDIÇÃO / RELATÓRIO
# ==========================================================
def predict_and_build_reports(
    trainer: Trainer,
    dataset_split,
    id2label: Dict[int, str],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], str]:
    predictions_output = trainer.predict(dataset_split)
    predictions = np.argmax(predictions_output.predictions, axis=2)

    y_true = []
    y_pred = []

    for pred_seq, label_seq in zip(predictions, predictions_output.label_ids):
        seq_true = []
        seq_pred = []

        for pred_id, label_id in zip(pred_seq, label_seq):
            if label_id == -100:
                continue

            seq_true.append(id2label[int(label_id)])
            seq_pred.append(id2label[int(pred_id)])

        y_true.append(seq_true)
        y_pred.append(seq_pred)

    overall_metrics, per_class_metrics, report_text = compute_detailed_metrics(y_true, y_pred)
    return overall_metrics, per_class_metrics, report_text


# ==========================================================
# MAIN
# ==========================================================
def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    harem_train_rows = normalize_rows(load_jsonl(HAREM_TRAIN_FILE))
    harem_valid_rows = normalize_rows(load_jsonl(HAREM_VALID_FILE))
    my_valid_rows = normalize_rows(load_jsonl(MY_VALIDATION_FILE))

    labels = infer_labels(harem_train_rows, harem_valid_rows, my_valid_rows)
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}

    dataset = build_dataset_dict(
        harem_train_rows=harem_train_rows,
        harem_valid_rows=harem_valid_rows,
        my_valid_rows=my_valid_rows,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    tokenize_and_align_labels = make_tokenize_and_align_labels_fn(tokenizer, label2id)

    tokenized_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizando",
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def compute_metrics(eval_prediction):
        predictions, labels_batch = eval_prediction
        predictions = np.argmax(predictions, axis=2)

        true_predictions = []
        true_labels = []

        for prediction, labels_seq in zip(predictions, labels_batch):
            current_preds = []
            current_labels = []

            for pred_id, label_id in zip(prediction, labels_seq):
                if label_id == -100:
                    continue

                current_preds.append(id2label[int(pred_id)])
                current_labels.append(id2label[int(label_id)])

            true_predictions.append(current_preds)
            true_labels.append(current_labels)

        overall_metrics, per_class_metrics, _ = compute_detailed_metrics(true_labels, true_predictions)

        result = {
            "precision": overall_metrics["precision"],
            "recall": overall_metrics["recall"],
            "f1": overall_metrics["f1"],
            "accuracy": overall_metrics["accuracy"],
        }

        for entity_name, metrics in per_class_metrics.items():
            result[f"{entity_name}_precision"] = metrics["precision"]
            result[f"{entity_name}_recall"] = metrics["recall"]
            result[f"{entity_name}_f1"] = metrics["f1"]
            result[f"{entity_name}_support"] = metrics["support"]

        return result

    training_args = build_training_arguments(
        output_dir=str(output_dir),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="no",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        seed=SEED,
        fp16=FP16,
        use_cpu=not USE_CUDA,
        disable_tqdm=False,
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_dataset["train"],
        "eval_dataset": tokenized_dataset["validation_harem"],
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }

    trainer = build_trainer(**trainer_kwargs)

    print()
    print("[INFO] Iniciando fine-tuning com a base HAREM...")
    trainer.train()

    harem_validation_metrics_raw = trainer.evaluate(
        tokenized_dataset["validation_harem"],
        metric_key_prefix="harem_validation",
    )
    my_validation_metrics_raw = trainer.evaluate(
        tokenized_dataset["validation_my"],
        metric_key_prefix="my_validation",
    )

    harem_validation_metrics = extract_main_metrics(harem_validation_metrics_raw, "harem_validation")
    my_validation_metrics = extract_main_metrics(my_validation_metrics_raw, "my_validation")

    harem_validation_per_class = extract_per_class_metrics(
        harem_validation_metrics_raw,
        "harem_validation",
    )
    my_validation_per_class = extract_per_class_metrics(
        my_validation_metrics_raw,
        "my_validation",
    )

    harem_overall_from_predict, harem_per_class_from_predict, harem_report_text = predict_and_build_reports(
        trainer,
        tokenized_dataset["validation_harem"],
        id2label,
    )
    my_overall_from_predict, my_per_class_from_predict, my_report_text = predict_and_build_reports(
        trainer,
        tokenized_dataset["validation_my"],
        id2label,
    )

    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": labels,
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "harem_validation": {
                    "overall": harem_validation_metrics,
                    "per_class": harem_validation_per_class,
                    "overall_from_predict": harem_overall_from_predict,
                    "per_class_from_predict": harem_per_class_from_predict,
                },
                "my_validation": {
                    "overall": my_validation_metrics,
                    "per_class": my_validation_per_class,
                    "overall_from_predict": my_overall_from_predict,
                    "per_class_from_predict": my_per_class_from_predict,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "classification_report_harem_validation.txt", "w", encoding="utf-8") as f:
        f.write(harem_report_text)

    with open(output_dir / "classification_report_my_validation.txt", "w", encoding="utf-8") as f:
        f.write(my_report_text)

    print()
    print("Fine-tuning concluído com sucesso.")
    print_pretty_metrics("MÉTRICAS GERAIS - VALIDAÇÃO HAREM", harem_validation_metrics)
    print_pretty_per_class_metrics("MÉTRICAS POR CLASSE - VALIDAÇÃO HAREM", harem_validation_per_class)

    print_pretty_metrics("MÉTRICAS GERAIS - SUA VALIDAÇÃO", my_validation_metrics)
    print_pretty_per_class_metrics("MÉTRICAS POR CLASSE - SUA VALIDAÇÃO", my_validation_per_class)

    print()
    print(f"Modelo salvo em: {best_model_dir}")
    print(f"Métricas salvas em: {output_dir / 'metrics.json'}")
    print(f"Relatório HAREM salvo em: {output_dir / 'classification_report_harem_validation.txt'}")
    print(f"Relatório da sua validação salvo em: {output_dir / 'classification_report_my_validation.txt'}")


if __name__ == "__main__":
    main()