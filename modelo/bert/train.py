#!/usr/bin/env python3
"""
Treina um modelo NER com BERT/Transformers a partir de arquivos JSONL no formato:
{
  "id": "...",
  "text": "...",
  "tokens": [...],
  "ner_tags": [...]
}
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as set_datasets_verbosity_error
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
from transformers.utils.logging import set_verbosity_error as set_transformers_verbosity_error

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ==========================================
# CONFIGURAÇÕES
# ==========================================

TRAIN_FILE = "modelo/dataset/train.jsonl"
VALIDATION_FILE = "modelo/dataset/validation.jsonl"
TEST_FILE = "modelo/dataset/test.jsonl"

OUTPUT_DIR = "modelo/bert/outputs/ner_bert_V3"
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

MAX_LENGTH = 256
LEARNING_RATE = 8.8e-5
WEIGHT_DECAY = 0.01

TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16

EPOCHS = 100
SEED = 42
FP16 = True

# ==========================================
# SILENCIAR LOGS
# ==========================================

set_transformers_verbosity_error()
set_datasets_verbosity_error()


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


def infer_entity_types(labels: List[str]) -> List[str]:
    entity_types = set()
    for label in labels:
        if label == "O":
            continue
        _, entity = label.split("-", 1)
        entity_types.add(entity)
    return sorted(entity_types)


def build_dataset(train_rows, validation_rows, test_rows) -> DatasetDict:
    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(validation_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def print_pretty_metrics(title: str, metrics: Dict[str, float]) -> None:
    print()
    print("=" * 44)
    print(f"{title:^44}")
    print("=" * 44)
    print(f"{'Loss':<12}: {format_metric(metrics['loss'])}")
    print(f"{'Precision':<12}: {format_metric(metrics['precision'])}")
    print(f"{'Recall':<12}: {format_metric(metrics['recall'])}")
    print(f"{'F1-score':<12}: {format_metric(metrics['f1'])}")
    print(f"{'Accuracy':<12}: {format_metric(metrics['accuracy'])}")
    print("=" * 44)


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


def compute_detailed_metrics(
    true_labels: List[List[str]],
    true_predictions: List[List[str]],
    entity_types: List[str],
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
    for entity in entity_types:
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
    entity_types: List[str],
) -> Dict[str, Dict[str, float]]:
    per_class = {}

    for entity in entity_types:
        per_class[entity] = {
            "precision": float(metrics.get(f"{prefix}_{entity}_precision", 0.0)),
            "recall": float(metrics.get(f"{prefix}_{entity}_recall", 0.0)),
            "f1": float(metrics.get(f"{prefix}_{entity}_f1", 0.0)),
            "support": float(metrics.get(f"{prefix}_{entity}_support", 0.0)),
        }

    return per_class


def predict_and_build_reports(
    trainer: Trainer,
    dataset_split,
    id2label: Dict[int, str],
    entity_types: List[str],
):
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

    overall_metrics, per_class_metrics, report_text = compute_detailed_metrics(
        y_true,
        y_pred,
        entity_types,
    )

    return overall_metrics, per_class_metrics, report_text


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA não está disponível. Verifique se o PyTorch com suporte a GPU está instalado corretamente."
        )

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(TRAIN_FILE)
    validation_rows = load_jsonl(VALIDATION_FILE)
    test_rows = load_jsonl(TEST_FILE)

    labels = infer_labels(train_rows, validation_rows, test_rows)
    entity_types = infer_entity_types(labels)

    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}

    dataset = build_dataset(train_rows, validation_rows, test_rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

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

        overall_metrics, per_class_metrics, _ = compute_detailed_metrics(
            true_labels,
            true_predictions,
            entity_types,
        )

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

    training_args = TrainingArguments(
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
        use_cpu=False,
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    validation_metrics_raw = trainer.evaluate(
        tokenized_dataset["validation"],
        metric_key_prefix="validation"
    )
    test_metrics_raw = trainer.evaluate(
        tokenized_dataset["test"],
        metric_key_prefix="test"
    )

    validation_metrics = extract_main_metrics(validation_metrics_raw, "validation")
    test_metrics = extract_main_metrics(test_metrics_raw, "test")

    validation_per_class_metrics = extract_per_class_metrics(
        validation_metrics_raw,
        "validation",
        entity_types,
    )
    test_per_class_metrics = extract_per_class_metrics(
        test_metrics_raw,
        "test",
        entity_types,
    )

    validation_overall_from_predict, validation_per_class_from_predict, validation_report_text = predict_and_build_reports(
        trainer,
        tokenized_dataset["validation"],
        id2label,
        entity_types,
    )
    test_overall_from_predict, test_per_class_from_predict, test_report_text = predict_and_build_reports(
        trainer,
        tokenized_dataset["test"],
        id2label,
        entity_types,
    )

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": labels,
                "entity_types": entity_types,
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
                "validation": {
                    "overall": validation_metrics,
                    "per_class": validation_per_class_metrics,
                    "overall_from_predict": validation_overall_from_predict,
                    "per_class_from_predict": validation_per_class_from_predict,
                },
                "test": {
                    "overall": test_metrics,
                    "per_class": test_per_class_metrics,
                    "overall_from_predict": test_overall_from_predict,
                    "per_class_from_predict": test_per_class_from_predict,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "classification_report_validation.txt", "w", encoding="utf-8") as f:
        f.write(validation_report_text)

    with open(output_dir / "classification_report_test.txt", "w", encoding="utf-8") as f:
        f.write(test_report_text)

    print()
    print("Treinamento concluído com sucesso.")
    print_pretty_metrics("MÉTRICAS GERAIS DE VALIDAÇÃO", validation_metrics)
    print_pretty_per_class_metrics("MÉTRICAS DE VALIDAÇÃO POR CLASSE", validation_per_class_metrics)

    print_pretty_metrics("MÉTRICAS GERAIS DE TESTE", test_metrics)
    print_pretty_per_class_metrics("MÉTRICAS DE TESTE POR CLASSE", test_per_class_metrics)

    print()
    print(f"Modelo salvo em: {output_dir / 'best_model'}")
    print(f"Métricas salvas em: {output_dir / 'metrics.json'}")
    print(f"Relatório de validação salvo em: {output_dir / 'classification_report_validation.txt'}")
    print(f"Relatório de teste salvo em: {output_dir / 'classification_report_test.txt'}")


if __name__ == "__main__":
    main()