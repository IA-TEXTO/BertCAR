#!/usr/bin/env python3
"""
Treinamento incremental para NER com BERT/Transformers,
seguindo o pipeline do script original o mais fielmente possível.

Formato esperado dos arquivos JSONL:
{
  "id": "...",
  "text": "...",
  "tokens": [...],
  "ner_tags": [...]
}

Objetivo:
- usar a melhor configuração fixa já encontrada
- rodar 8 stages incrementais
- stage 1: até atingir 1000 ocorrências de cada entidade
- stage 2: até atingir 2000 ocorrências de cada entidade
- ...
- stage 7: até atingir 7000 ocorrências de cada entidade
- stage 8: usar 100% do treino
- validar sempre na mesma base fixa
- salvar CSV com percentual do treino e métricas
- salvar apenas o melhor modelo ao final do experimento
"""

from __future__ import annotations

import os

# ==========================================================
# CONFIGURAÇÃO DE AMBIENTE
# IMPORTANTE: definir antes de importar torch/transformers
# ==========================================================

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import csv
import gc
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import random
import torch
from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as set_datasets_verbosity_error
from seqeval.metrics import (
    classification_report,
    accuracy_score,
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


# ==========================================
# CONFIGURAÇÕES FIXAS
# ==========================================

TRAIN_FILE = "modelo/dataset/train.jsonl"
VALIDATION_FILE = "modelo/dataset/validation.jsonl"
TEST_FILE = "modelo/dataset/test.jsonl"

OUTPUT_DIR = "modelo/bert/pipeline_teste_dataset/ner_bert_incremental_following_original_pipeline_Harem"
MODEL_NAME = "liaad/NER_harem_bert-large-portuguese-cased"

MAX_LENGTH = 256
FP16 = True


# ==========================================
# CONFIGURAÇÃO FIXA ESCOLHIDA
# ==========================================

SEEDS = [42]

LEARNING_RATE = 8.8e-05
WEIGHT_DECAY = 0.01
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
NUM_EPOCHS = 100
WARMUP_RATIO = 0.15

# As 7 primeiras execuções tentam atingir N ocorrências B-ENTIDADE de cada entidade.
# A última usa 100% da base.
STAGE_TARGETS_PER_ENTITY = [1000, 2000, 3000, 4000, 5000, 6000, 7000, None]


# ==========================================
# SILENCIAR LOGS
# ==========================================

set_transformers_verbosity_error()
set_datasets_verbosity_error()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def infer_entity_names(*datasets_rows: List[Dict[str, Any]]) -> List[str]:
    entities = set()

    for rows in datasets_rows:
        for row in rows:
            for tag in row["ner_tags"]:
                if tag == "O":
                    continue

                if "-" not in tag:
                    continue

                _, entity = tag.split("-", 1)
                entities.add(entity)

    return sorted(entities)


def build_dataset(train_rows, validation_rows, test_rows) -> DatasetDict:
    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(validation_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def extract_main_metrics(metrics: Dict[str, Any], prefix: str) -> Dict[str, float]:
    return {
        "loss": float(metrics.get(f"{prefix}_loss", 0.0)),
        "precision": float(metrics.get(f"{prefix}_precision", 0.0)),
        "recall": float(metrics.get(f"{prefix}_recall", 0.0)),
        "f1": float(metrics.get(f"{prefix}_f1", 0.0)),
        "accuracy": float(metrics.get(f"{prefix}_accuracy", 0.0)),
    }


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def print_pretty_metrics(title: str, metrics: Dict[str, float]) -> None:
    print()
    print("=" * 70)
    print(f"{title:^70}")
    print("=" * 70)
    print(f"{'Loss':<12}: {format_metric(metrics['loss'])}")
    print(f"{'Precision':<12}: {format_metric(metrics['precision'])}")
    print(f"{'Recall':<12}: {format_metric(metrics['recall'])}")
    print(f"{'F1-score':<12}: {format_metric(metrics['f1'])}")
    print(f"{'Accuracy':<12}: {format_metric(metrics['accuracy'])}")
    print("=" * 70)


def get_entity_metrics_from_sequences(
    true_labels: List[List[str]],
    true_predictions: List[List[str]],
) -> Dict[str, Dict[str, float]]:
    report = classification_report(
        true_labels,
        true_predictions,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    entity_metrics = {}
    ignored_keys = {"micro avg", "macro avg", "weighted avg"}

    for key, value in report.items():
        if key in ignored_keys:
            continue

        if not isinstance(value, dict):
            continue

        entity_metrics[key] = {
            "precision": float(value.get("precision", 0.0)),
            "recall": float(value.get("recall", 0.0)),
            "f1": float(value.get("f1-score", 0.0)),
            "support": int(value.get("support", 0)),
        }

    return entity_metrics


def flatten_entity_metrics_for_trainer(
    entity_metrics: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    flat = {}

    for entity_name, metrics in entity_metrics.items():
        safe_name = entity_name.replace(" ", "_")

        flat[f"entity_{safe_name}_precision"] = float(metrics["precision"])
        flat[f"entity_{safe_name}_recall"] = float(metrics["recall"])
        flat[f"entity_{safe_name}_f1"] = float(metrics["f1"])
        flat[f"entity_{safe_name}_support"] = float(metrics["support"])

    return flat


def print_entity_metrics(title: str, entity_metrics: Dict[str, Dict[str, float]]) -> None:
    print()
    print("=" * 90)
    print(f"{title:^90}")
    print("=" * 90)

    if not entity_metrics:
        print("Nenhuma entidade encontrada no relatório.")
        print("=" * 90)
        return

    for entity_name, metrics in sorted(entity_metrics.items()):
        print(f"Entidade : {entity_name}")
        print(f"  Precision : {format_metric(metrics['precision'])}")
        print(f"  Recall    : {format_metric(metrics['recall'])}")
        print(f"  F1-score  : {format_metric(metrics['f1'])}")
        print(f"  Support   : {metrics['support']}")
        print("-" * 90)

    print("=" * 90)


def build_compute_metrics(id2label: Dict[int, str]):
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

        overall_metrics = {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
            "accuracy": accuracy_score(true_labels, true_predictions),
        }

        entity_metrics = get_entity_metrics_from_sequences(true_labels, true_predictions)
        flat_entity_metrics = flatten_entity_metrics_for_trainer(entity_metrics)

        return {
            **overall_metrics,
            **flat_entity_metrics,
        }

    return compute_metrics


def prepare_tokenized_dataset(dataset, tokenizer, label2id):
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

    return dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizando",
    )


def get_device_config() -> Tuple[bool, bool, str]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA não está disponível. Verifique se o PyTorch com suporte a GPU está instalado corretamente."
        )

    device_name = torch.cuda.get_device_name(0)
    fp16 = FP16
    use_cpu = False

    print()
    print("=" * 80)
    print("DISPOSITIVO DE TREINO")
    print("=" * 80)
    print(f"CUDA disponível : {torch.cuda.is_available()}")
    print(f"GPU visível     : {device_name}")
    print("Device atual    : cuda:0")
    print(f"FP16            : {fp16}")
    print("=" * 80)

    return fp16, use_cpu, device_name


def safe_rmtree(path: Path) -> None:
    if path.exists() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def save_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def cleanup_memory(*objects) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_true_and_pred_sequences(predictions_output, id2label: Dict[int, str]):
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

    return y_true, y_pred


def evaluate_model_on_validation_and_test(
    trainer: Trainer,
    tokenized_dataset,
    id2label: Dict[int, str],
    output_dir: Path,
) -> Dict[str, Any]:
    validation_metrics_raw = trainer.evaluate(
        tokenized_dataset["validation"],
        metric_key_prefix="validation",
    )

    test_metrics_raw = trainer.evaluate(
        tokenized_dataset["test"],
        metric_key_prefix="test",
    )

    validation_metrics = extract_main_metrics(validation_metrics_raw, "validation")
    test_metrics = extract_main_metrics(test_metrics_raw, "test")

    validation_predictions_output = trainer.predict(tokenized_dataset["validation"])
    test_predictions_output = trainer.predict(tokenized_dataset["test"])

    y_true_val, y_pred_val = build_true_and_pred_sequences(
        validation_predictions_output,
        id2label,
    )

    y_true_test, y_pred_test = build_true_and_pred_sequences(
        test_predictions_output,
        id2label,
    )

    validation_entity_metrics = get_entity_metrics_from_sequences(y_true_val, y_pred_val)
    test_entity_metrics = get_entity_metrics_from_sequences(y_true_test, y_pred_test)

    validation_report_text = classification_report(
        y_true_val,
        y_pred_val,
        digits=4,
        zero_division=0,
    )

    test_report_text = classification_report(
        y_true_test,
        y_pred_test,
        digits=4,
        zero_division=0,
    )

    save_json(
        output_dir / "metrics_validation_test.json",
        {
            "validation": {
                "overall": validation_metrics,
                "per_entity": validation_entity_metrics,
            },
            "test": {
                "overall": test_metrics,
                "per_entity": test_entity_metrics,
            },
        },
    )

    with open(output_dir / "classification_report_validation.txt", "w", encoding="utf-8") as f:
        f.write(validation_report_text)

    with open(output_dir / "classification_report_test.txt", "w", encoding="utf-8") as f:
        f.write(test_report_text)

    return {
        "validation": {
            "overall": validation_metrics,
            "per_entity": validation_entity_metrics,
            "classification_report": validation_report_text,
        },
        "test": {
            "overall": test_metrics,
            "per_entity": test_entity_metrics,
            "classification_report": test_report_text,
        },
    }


def count_entity_starts_in_row(row: Dict[str, Any], entity_names: List[str]) -> Dict[str, int]:
    counts = {entity: 0 for entity in entity_names}

    for tag in row["ner_tags"]:
        if tag.startswith("B-"):
            entity = tag.split("-", 1)[1]

            if entity in counts:
                counts[entity] += 1

    return counts


def aggregate_entity_counts(rows: List[Dict[str, Any]], entity_names: List[str]) -> Dict[str, int]:
    total = {entity: 0 for entity in entity_names}

    for row in rows:
        row_counts = count_entity_starts_in_row(row, entity_names)

        for entity in entity_names:
            total[entity] += row_counts[entity]

    return total


def build_incremental_stages(
    train_rows: List[Dict[str, Any]],
    entity_names: List[str],
    stage_targets_per_entity: List[int | None],
) -> List[Dict[str, Any]]:
    """
    Monta stages cumulativos SEM embaralhar a base.

    A seleção é feita por prefixo do train.jsonl original.
    """
    full_counts = aggregate_entity_counts(train_rows, entity_names)
    total_docs = len(train_rows)

    stages = []
    current_prefix_len = 0
    current_counts = {entity: 0 for entity in entity_names}

    for stage_index, target in enumerate(stage_targets_per_entity, start=1):
        if target is None:
            selected_rows = train_rows[:]
            selected_counts = dict(full_counts)
            effective_targets = dict(full_counts)
            stage_name = "100_percent"
        else:
            effective_targets = {
                entity: min(target, full_counts[entity])
                for entity in entity_names
            }

            while current_prefix_len < total_docs:
                done = all(
                    current_counts[entity] >= effective_targets[entity]
                    for entity in entity_names
                )

                if done:
                    break

                row = train_rows[current_prefix_len]
                row_counts = count_entity_starts_in_row(row, entity_names)

                for entity in entity_names:
                    current_counts[entity] += row_counts[entity]

                current_prefix_len += 1

            selected_rows = train_rows[:current_prefix_len]
            selected_counts = dict(current_counts)
            stage_name = f"{target}_por_entidade"

        doc_percent = (
            len(selected_rows) / total_docs * 100.0
            if total_docs > 0
            else 0.0
        )

        entity_percent = {}

        for entity in entity_names:
            total_entity = full_counts[entity]
            entity_percent[entity] = (
                0.0
                if total_entity == 0
                else selected_counts[entity] / total_entity * 100.0
            )

        stages.append(
            {
                "stage_index": stage_index,
                "stage_name": stage_name,
                "target_per_entity": target,
                "effective_targets": effective_targets,
                "train_rows": selected_rows,
                "train_docs_used": len(selected_rows),
                "train_docs_total": total_docs,
                "train_docs_percent": doc_percent,
                "subset_entity_counts": selected_counts,
                "full_train_entity_counts": dict(full_counts),
                "entity_percents": entity_percent,
            }
        )

    return stages


def write_incremental_csv(
    csv_path: Path,
    results: List[Dict[str, Any]],
    entity_names: List[str],
) -> None:
    fieldnames = [
        "stage_index",
        "stage_name",
        "target_per_entity",
        "seed",
        "learning_rate",
        "weight_decay",
        "train_batch_size",
        "eval_batch_size",
        "epochs",
        "warmup_ratio",
        "train_docs_used",
        "train_docs_total",
        "train_docs_percent",
        "validation_loss",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "validation_accuracy",
    ]

    for entity in entity_names:
        safe_entity = entity.replace(" ", "_")

        fieldnames.extend(
            [
                f"target_{safe_entity}",
                f"train_count_{safe_entity}",
                f"train_total_{safe_entity}",
                f"train_percent_{safe_entity}",
                f"validation_precision_{safe_entity}",
                f"validation_recall_{safe_entity}",
                f"validation_f1_{safe_entity}",
                f"validation_support_{safe_entity}",
            ]
        )

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            row = {
                "stage_index": item["stage_index"],
                "stage_name": item["stage_name"],
                "target_per_entity": (
                    item["target_per_entity"]
                    if item["target_per_entity"] is not None
                    else "100%"
                ),
                "seed": item["seed"],
                "learning_rate": item["learning_rate"],
                "weight_decay": item["weight_decay"],
                "train_batch_size": item["train_batch_size"],
                "eval_batch_size": item["eval_batch_size"],
                "epochs": item["epochs"],
                "warmup_ratio": item["warmup_ratio"],
                "train_docs_used": item["train_docs_used"],
                "train_docs_total": item["train_docs_total"],
                "train_docs_percent": item["train_docs_percent"],
                "validation_loss": item["validation"]["loss"],
                "validation_precision": item["validation"]["precision"],
                "validation_recall": item["validation"]["recall"],
                "validation_f1": item["validation"]["f1"],
                "validation_accuracy": item["validation"]["accuracy"],
            }

            for entity in entity_names:
                safe_entity = entity.replace(" ", "_")

                em = item["validation_per_entity"].get(
                    entity,
                    {
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "support": 0,
                    },
                )

                row[f"target_{safe_entity}"] = item["effective_targets"].get(entity, 0)
                row[f"train_count_{safe_entity}"] = item["subset_entity_counts"].get(entity, 0)
                row[f"train_total_{safe_entity}"] = item["full_train_entity_counts"].get(entity, 0)
                row[f"train_percent_{safe_entity}"] = item["entity_percents"].get(entity, 0.0)

                row[f"validation_precision_{safe_entity}"] = em["precision"]
                row[f"validation_recall_{safe_entity}"] = em["recall"]
                row[f"validation_f1_{safe_entity}"] = em["f1"]
                row[f"validation_support_{safe_entity}"] = em["support"]

            writer.writerow(row)


def main() -> None:
    fp16, use_cpu, device_name = get_device_config()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    stages_dir = output_dir / "stages"
    temp_runs_dir = output_dir / "_temp_runs"
    best_stage_dir = output_dir / "best_stage_model"
    best_stage_eval_dir = output_dir / "best_stage_eval"
    final_best_training_dir = output_dir / "_final_best_training"

    safe_rmtree(stages_dir)
    safe_rmtree(temp_runs_dir)
    safe_rmtree(best_stage_eval_dir)
    safe_rmtree(best_stage_dir)
    safe_rmtree(final_best_training_dir)

    stages_dir.mkdir(parents=True, exist_ok=True)
    temp_runs_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(TRAIN_FILE)
    validation_rows = load_jsonl(VALIDATION_FILE)
    test_rows = load_jsonl(TEST_FILE)

    labels = infer_labels(train_rows, validation_rows, test_rows)
    entity_names = infer_entity_names(train_rows, validation_rows, test_rows)

    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    compute_metrics = build_compute_metrics(id2label)

    stages = build_incremental_stages(
        train_rows=train_rows,
        entity_names=entity_names,
        stage_targets_per_entity=STAGE_TARGETS_PER_ENTITY,
    )

    print()
    print("=" * 100)
    print("TREINAMENTO INCREMENTAL SEGUINDO O PIPELINE ORIGINAL")
    print("=" * 100)
    print(f"Seed fixa                    : {SEEDS}")
    print(f"Learning rate                : {LEARNING_RATE}")
    print(f"Weight decay                 : {WEIGHT_DECAY}")
    print(f"Train batch size             : {TRAIN_BATCH_SIZE}")
    print(f"Eval batch size              : {EVAL_BATCH_SIZE}")
    print(f"Epochs                       : {NUM_EPOCHS}")
    print(f"Warmup ratio                 : {WARMUP_RATIO}")
    print(f"Total de stages              : {len(stages)}")
    print(f"Total docs treino            : {len(train_rows)}")
    print(f"Total docs validação         : {len(validation_rows)}")
    print(f"Total docs teste             : {len(test_rows)}")
    print(f"Entidades                    : {entity_names}")
    print("=" * 100)

    stage_results: List[Dict[str, Any]] = []
    best_stage_result = None

    # ==========================================================
    # 1) TREINA TODOS OS STAGES APENAS PARA AVALIAR
    # O MODELO DEFINITIVO NÃO É SALVO AQUI
    # ==========================================================

    for stage_info in stages:
        stage_index = stage_info["stage_index"]
        stage_name = stage_info["stage_name"]

        print()
        print("#" * 110)
        print(f"[STAGE {stage_index}/{len(stages)}] {stage_name}")
        print("#" * 110)
        print(f"Docs de treino usados : {stage_info['train_docs_used']} / {stage_info['train_docs_total']}")
        print(f"Percentual do treino  : {stage_info['train_docs_percent']:.2f}%")

        for entity in entity_names:
            print(
                f"  {entity:<20} "
                f"target={stage_info['effective_targets'][entity]:<6} "
                f"usado={stage_info['subset_entity_counts'][entity]:<6} "
                f"({stage_info['entity_percents'][entity]:.2f}%)"
            )

        dataset = build_dataset(
            stage_info["train_rows"],
            validation_rows,
            test_rows,
        )

        tokenized_dataset = prepare_tokenized_dataset(dataset, tokenizer, label2id)

        for seed in SEEDS:
            set_all_seeds(seed)

            run_name = f"stage_{stage_index:02d}_seed_{seed}"
            run_dir = temp_runs_dir / run_name

            safe_rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)

            model = AutoModelForTokenClassification.from_pretrained(
                MODEL_NAME,
                num_labels=len(labels),
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )

            training_args = TrainingArguments(
                output_dir=str(run_dir),
                learning_rate=LEARNING_RATE,
                per_device_train_batch_size=TRAIN_BATCH_SIZE,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
                num_train_epochs=NUM_EPOCHS,
                weight_decay=WEIGHT_DECAY,
                warmup_ratio=WARMUP_RATIO,
                eval_strategy="epoch",
                save_strategy="epoch",
                logging_strategy="epoch",
                logging_dir=str(run_dir / "logs"),
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                report_to="none",
                seed=seed,
                data_seed=seed,
                fp16=fp16,
                use_cpu=use_cpu,
                dataloader_pin_memory=True,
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
                metric_key_prefix="validation",
            )

            validation_metrics = extract_main_metrics(
                validation_metrics_raw,
                "validation",
            )

            validation_predictions_output = trainer.predict(tokenized_dataset["validation"])

            y_true_val, y_pred_val = build_true_and_pred_sequences(
                validation_predictions_output,
                id2label,
            )

            validation_entity_metrics = get_entity_metrics_from_sequences(
                y_true_val,
                y_pred_val,
            )

            stage_result = {
                "stage_index": stage_index,
                "stage_name": stage_name,
                "target_per_entity": stage_info["target_per_entity"],
                "effective_targets": stage_info["effective_targets"],
                "seed": seed,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "train_batch_size": TRAIN_BATCH_SIZE,
                "eval_batch_size": EVAL_BATCH_SIZE,
                "epochs": NUM_EPOCHS,
                "warmup_ratio": WARMUP_RATIO,
                "train_docs_used": stage_info["train_docs_used"],
                "train_docs_total": stage_info["train_docs_total"],
                "train_docs_percent": stage_info["train_docs_percent"],
                "subset_entity_counts": stage_info["subset_entity_counts"],
                "full_train_entity_counts": stage_info["full_train_entity_counts"],
                "entity_percents": stage_info["entity_percents"],
                "validation": validation_metrics,
                "validation_per_entity": validation_entity_metrics,
                "best_checkpoint_path_inside_run": trainer.state.best_model_checkpoint,
            }

            stage_results.append(stage_result)

            stage_output_dir = stages_dir / f"stage_{stage_index:02d}"
            stage_output_dir.mkdir(parents=True, exist_ok=True)

            save_json(stage_output_dir / f"result_seed_{seed}.json", stage_result)

            print_pretty_metrics(
                f"VALIDAÇÃO - STAGE {stage_index}",
                validation_metrics,
            )

            print_entity_metrics(
                f"VALIDAÇÃO POR ENTIDADE - STAGE {stage_index}",
                validation_entity_metrics,
            )

            if best_stage_result is None or validation_metrics["f1"] > best_stage_result["validation"]["f1"]:
                best_stage_result = deepcopy(stage_result)

                print()
                print("=" * 90)
                print("NOVO MELHOR STAGE ENCONTRADO")
                print("=" * 90)
                print(f"Stage              : {best_stage_result['stage_index']} - {best_stage_result['stage_name']}")
                print(f"Seed               : {best_stage_result['seed']}")
                print(f"Validation F1      : {best_stage_result['validation']['f1']:.4f}")
                print("Modelo ainda NÃO foi salvo. Ele será treinado e salvo apenas no final.")
                print("=" * 90)

            cleanup_memory(validation_predictions_output, trainer, model)

            # Apaga o checkpoint temporário desse stage.
            safe_rmtree(run_dir)

        cleanup_memory(tokenized_dataset, dataset)

    safe_rmtree(temp_runs_dir)

    write_incremental_csv(
        output_dir / "incremental_results.csv",
        stage_results,
        entity_names,
    )

    save_json(output_dir / "incremental_results.json", stage_results)
    save_json(output_dir / "best_stage_result.json", best_stage_result)

    if best_stage_result is None:
        raise RuntimeError(
            "Nenhum resultado de stage foi gerado. Verifique os dados de treino e validação."
        )

    # ==========================================================
    # 2) TREINA UMA ÚNICA VEZ O MELHOR STAGE
    # E SALVA APENAS O MODELO FINAL
    # ==========================================================

    print()
    print("=" * 110)
    print("TREINANDO O MELHOR STAGE UMA ÚNICA VEZ PARA SALVAR O MODELO FINAL")
    print("=" * 110)
    print(f"Melhor stage escolhido : {best_stage_result['stage_index']} - {best_stage_result['stage_name']}")
    print(f"Melhor seed escolhida  : {best_stage_result['seed']}")
    print(f"Validation F1 obtido   : {best_stage_result['validation']['f1']:.4f}")
    print("=" * 110)

    best_stage_seed = best_stage_result["seed"]
    best_stage_idx = best_stage_result["stage_index"]

    best_stage_train_rows = stages[best_stage_idx - 1]["train_rows"]

    best_stage_dataset = build_dataset(
        best_stage_train_rows,
        validation_rows,
        test_rows,
    )

    best_stage_tokenized_dataset = prepare_tokenized_dataset(
        best_stage_dataset,
        tokenizer,
        label2id,
    )

    set_all_seeds(best_stage_seed)

    final_best_model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    final_best_training_args = TrainingArguments(
        output_dir=str(final_best_training_dir),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        logging_dir=str(final_best_training_dir / "logs"),
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        seed=best_stage_seed,
        data_seed=best_stage_seed,
        fp16=fp16,
        use_cpu=use_cpu,
        dataloader_pin_memory=True,
        disable_tqdm=False,
    )

    final_best_trainer = Trainer(
        model=final_best_model,
        args=final_best_training_args,
        train_dataset=best_stage_tokenized_dataset["train"],
        eval_dataset=best_stage_tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    final_best_trainer.train()

    safe_rmtree(best_stage_dir)
    best_stage_dir.mkdir(parents=True, exist_ok=True)

    final_best_trainer.save_model(str(best_stage_dir))
    tokenizer.save_pretrained(str(best_stage_dir))

    # Apaga checkpoints temporários usados apenas para carregar o melhor epoch.
    safe_rmtree(final_best_training_dir)

    cleanup_memory(final_best_trainer, final_best_model)

    # ==========================================================
    # 3) AVALIA O MODELO FINAL SALVO EM VALIDATION + TEST
    # ==========================================================

    best_model_loaded = AutoModelForTokenClassification.from_pretrained(str(best_stage_dir))

    best_eval_args = TrainingArguments(
        output_dir=str(best_stage_eval_dir),
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        report_to="none",
        fp16=fp16,
        use_cpu=use_cpu,
        dataloader_pin_memory=True,
        disable_tqdm=False,
    )

    best_eval_trainer = Trainer(
        model=best_model_loaded,
        args=best_eval_args,
        eval_dataset=best_stage_tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    final_results = evaluate_model_on_validation_and_test(
        trainer=best_eval_trainer,
        tokenized_dataset=best_stage_tokenized_dataset,
        id2label=id2label,
        output_dir=output_dir,
    )

    save_json(
        output_dir / "experiment_summary.json",
        {
            "gpu_usada": device_name,
            "seeds_testadas": SEEDS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "warmup_ratio": WARMUP_RATIO,
            "labels": labels,
            "entity_names": entity_names,
            "best_stage_result": best_stage_result,
            "final_results": final_results,
        },
    )

    cleanup_memory(
        best_eval_trainer,
        best_model_loaded,
        best_stage_tokenized_dataset,
        best_stage_dataset,
    )

    print()
    print("=" * 110)
    print("TREINAMENTO INCREMENTAL CONCLUÍDO COM SUCESSO")
    print("=" * 110)
    print(f"GPU usada                       : {device_name}")
    print(f"Melhor stage                    : {best_stage_result['stage_index']} - {best_stage_result['stage_name']}")
    print(f"Melhor seed                     : {best_stage_result['seed']}")
    print(f"Melhor validation_f1            : {best_stage_result['validation']['f1']:.4f}")
    print(f"Modelo do melhor stage salvo em : {best_stage_dir}")
    print(f"CSV incremental salvo em        : {output_dir / 'incremental_results.csv'}")
    print(f"JSON incremental salvo em       : {output_dir / 'incremental_results.json'}")
    print(f"Resumo salvo em                 : {output_dir / 'experiment_summary.json'}")
    print(f"Métricas validation/test salvas : {output_dir / 'metrics_validation_test.json'}")


if __name__ == "__main__":
    main()