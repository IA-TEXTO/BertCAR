#!/usr/bin/env python3
"""
Grid search manual para NER com BERT/Transformers com múltiplas seeds.

Formato esperado dos arquivos JSONL:
{
  "id": "...",
  "text": "...",
  "tokens": [...],
  "ner_tags": [...]
}

Recursos:
- usa GPU obrigatoriamente
- testa múltiplas seeds por configuração
- gera CSV detalhado por execução
- gera CSV resumo por configuração
- escolhe a melhor configuração pela média do validation_f1
- salva apenas o melhor modelo final e o melhor checkpoint
- força carregamento sem safetensors para evitar erro 504 do Hub
- mostra métricas gerais e métricas separadas por tipo de entidade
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
import itertools
import json
import random
import shutil
from copy import deepcopy
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as set_datasets_verbosity_error
from seqeval.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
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

OUTPUT_DIR = "modelo/bert/outputs/ner_bert_grid_search_multi_seed_V11"
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

MAX_LENGTH = 256
FP16 = True

# ==========================================
# SEEDS
# ==========================================

SEEDS = [42, 123]

# ==========================================
# GRADE DE HIPERPARÂMETROS
# ==========================================

LEARNING_RATES = [8.8e-05,]
WEIGHT_DECAYS = [0.01]
TRAIN_BATCH_SIZES = [64]
EVAL_BATCH_SIZE = 64
EPOCHS_LIST = [300]
WARMUP_RATIOS = [0.15]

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
    print("=" * 60)
    print(f"{title:^60}")
    print("=" * 60)
    print(f"{'Loss':<12}: {format_metric(metrics['loss'])}")
    print(f"{'Precision':<12}: {format_metric(metrics['precision'])}")
    print(f"{'Recall':<12}: {format_metric(metrics['recall'])}")
    print(f"{'F1-score':<12}: {format_metric(metrics['f1'])}")
    print(f"{'Accuracy':<12}: {format_metric(metrics['accuracy'])}")
    print("=" * 60)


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
    print("=" * 80)
    print(f"{title:^80}")
    print("=" * 80)

    if not entity_metrics:
        print("Nenhuma entidade encontrada no relatório.")
        print("=" * 80)
        return

    for entity_name, metrics in sorted(entity_metrics.items()):
        print(f"Entidade : {entity_name}")
        print(f"  Precision : {format_metric(metrics['precision'])}")
        print(f"  Recall    : {format_metric(metrics['recall'])}")
        print(f"  F1-score  : {format_metric(metrics['f1'])}")
        print(f"  Support   : {metrics['support']}")
        print("-" * 80)

    print("=" * 80)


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


def safe_copytree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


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


def build_config_name(
    learning_rate: float,
    weight_decay: float,
    train_batch_size: int,
    epochs: int,
    warmup_ratio: float,
) -> str:
    return (
        f"lr_{learning_rate}"
        f"_wd_{weight_decay}"
        f"_bs_{train_batch_size}"
        f"_ep_{epochs}"
        f"_wr_{warmup_ratio}"
    )


def summarize_config_runs(config_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    f1_values = [r["validation"]["f1"] for r in config_runs]
    precision_values = [r["validation"]["precision"] for r in config_runs]
    recall_values = [r["validation"]["recall"] for r in config_runs]
    loss_values = [r["validation"]["loss"] for r in config_runs]
    accuracy_values = [r["validation"]["accuracy"] for r in config_runs]

    best_run = max(config_runs, key=lambda x: x["validation"]["f1"])

    def std_or_zero(values: List[float]) -> float:
        return float(pstdev(values)) if len(values) > 1 else 0.0

    first = config_runs[0]

    return {
        "config_name": first["config_name"],
        "learning_rate": first["learning_rate"],
        "weight_decay": first["weight_decay"],
        "train_batch_size": first["train_batch_size"],
        "eval_batch_size": first["eval_batch_size"],
        "epochs": first["epochs"],
        "warmup_ratio": first["warmup_ratio"],
        "num_seeds": len(config_runs),
        "seeds": [r["seed"] for r in config_runs],
        "validation": {
            "loss_mean": float(mean(loss_values)),
            "loss_std": std_or_zero(loss_values),
            "precision_mean": float(mean(precision_values)),
            "precision_std": std_or_zero(precision_values),
            "recall_mean": float(mean(recall_values)),
            "recall_std": std_or_zero(recall_values),
            "f1_mean": float(mean(f1_values)),
            "f1_std": std_or_zero(f1_values),
            "f1_min": float(min(f1_values)),
            "f1_max": float(max(f1_values)),
            "accuracy_mean": float(mean(accuracy_values)),
            "accuracy_std": std_or_zero(accuracy_values),
        },
        "best_individual_run": {
            "run_name": best_run["run_name"],
            "seed": best_run["seed"],
            "validation": best_run["validation"],
            "validation_per_entity": best_run.get("validation_per_entity", {}),
        },
    }


def write_all_runs_csv(csv_path: Path, all_runs: List[Dict[str, Any]]) -> None:
    ordered = sorted(all_runs, key=lambda x: x["validation"]["f1"], reverse=True)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "run_name",
                "config_name",
                "seed",
                "learning_rate",
                "weight_decay",
                "train_batch_size",
                "eval_batch_size",
                "epochs",
                "warmup_ratio",
                "validation_loss",
                "validation_precision",
                "validation_recall",
                "validation_f1",
                "validation_accuracy",
            ]
        )

        for rank, run in enumerate(ordered, start=1):
            v = run["validation"]
            writer.writerow(
                [
                    rank,
                    run["run_name"],
                    run["config_name"],
                    run["seed"],
                    run["learning_rate"],
                    run["weight_decay"],
                    run["train_batch_size"],
                    run["eval_batch_size"],
                    run["epochs"],
                    run["warmup_ratio"],
                    v["loss"],
                    v["precision"],
                    v["recall"],
                    v["f1"],
                    v["accuracy"],
                ]
            )


def write_config_summary_csv(csv_path: Path, summaries: List[Dict[str, Any]]) -> None:
    ordered = sorted(summaries, key=lambda x: x["validation"]["f1_mean"], reverse=True)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "config_name",
                "learning_rate",
                "weight_decay",
                "train_batch_size",
                "eval_batch_size",
                "epochs",
                "warmup_ratio",
                "num_seeds",
                "validation_loss_mean",
                "validation_loss_std",
                "validation_precision_mean",
                "validation_precision_std",
                "validation_recall_mean",
                "validation_recall_std",
                "validation_f1_mean",
                "validation_f1_std",
                "validation_f1_min",
                "validation_f1_max",
                "validation_accuracy_mean",
                "validation_accuracy_std",
                "best_seed",
                "best_individual_validation_f1",
            ]
        )

        for rank, item in enumerate(ordered, start=1):
            v = item["validation"]
            best_run = item["best_individual_run"]
            writer.writerow(
                [
                    rank,
                    item["config_name"],
                    item["learning_rate"],
                    item["weight_decay"],
                    item["train_batch_size"],
                    item["eval_batch_size"],
                    item["epochs"],
                    item["warmup_ratio"],
                    item["num_seeds"],
                    v["loss_mean"],
                    v["loss_std"],
                    v["precision_mean"],
                    v["precision_std"],
                    v["recall_mean"],
                    v["recall_std"],
                    v["f1_mean"],
                    v["f1_std"],
                    v["f1_min"],
                    v["f1_max"],
                    v["accuracy_mean"],
                    v["accuracy_std"],
                    best_run["seed"],
                    best_run["validation"]["f1"],
                ]
            )


def write_best_config_csv(csv_path: Path, best_config_summary: Dict[str, Any]) -> None:
    v = best_config_summary["validation"]
    best_run = best_config_summary["best_individual_run"]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "config_name",
                "learning_rate",
                "weight_decay",
                "train_batch_size",
                "eval_batch_size",
                "epochs",
                "warmup_ratio",
                "num_seeds",
                "validation_loss_mean",
                "validation_loss_std",
                "validation_precision_mean",
                "validation_precision_std",
                "validation_recall_mean",
                "validation_recall_std",
                "validation_f1_mean",
                "validation_f1_std",
                "validation_f1_min",
                "validation_f1_max",
                "validation_accuracy_mean",
                "validation_accuracy_std",
                "best_seed",
                "best_individual_validation_f1",
            ]
        )
        writer.writerow(
            [
                best_config_summary["config_name"],
                best_config_summary["learning_rate"],
                best_config_summary["weight_decay"],
                best_config_summary["train_batch_size"],
                best_config_summary["eval_batch_size"],
                best_config_summary["epochs"],
                best_config_summary["warmup_ratio"],
                best_config_summary["num_seeds"],
                v["loss_mean"],
                v["loss_std"],
                v["precision_mean"],
                v["precision_std"],
                v["recall_mean"],
                v["recall_std"],
                v["f1_mean"],
                v["f1_std"],
                v["f1_min"],
                v["f1_max"],
                v["accuracy_mean"],
                v["accuracy_std"],
                best_run["seed"],
                best_run["validation"]["f1"],
            ]
        )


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


def evaluate_best_model_on_test(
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

    y_true_val, y_pred_val = build_true_and_pred_sequences(validation_predictions_output, id2label)
    y_true_test, y_pred_test = build_true_and_pred_sequences(test_predictions_output, id2label)

    validation_entity_metrics = get_entity_metrics_from_sequences(y_true_val, y_pred_val)
    test_entity_metrics = get_entity_metrics_from_sequences(y_true_test, y_pred_test)

    validation_report_text = classification_report(y_true_val, y_pred_val, digits=4, zero_division=0)
    test_report_text = classification_report(y_true_test, y_pred_test, digits=4, zero_division=0)

    save_json(
        output_dir / "metrics_best_model.json",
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

    print_pretty_metrics("MÉTRICAS GERAIS DE VALIDAÇÃO - MELHOR MODELO FINAL", validation_metrics)
    print_entity_metrics("MÉTRICAS POR ENTIDADE - VALIDAÇÃO", validation_entity_metrics)

    print_pretty_metrics("MÉTRICAS GERAIS DE TESTE - MELHOR MODELO FINAL", test_metrics)
    print_entity_metrics("MÉTRICAS POR ENTIDADE - TESTE", test_entity_metrics)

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


def main() -> None:
    fp16, use_cpu, device_name = get_device_config()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_model_dir = output_dir / "best_model"
    best_checkpoint_dir = output_dir / "best_checkpoint"
    temp_runs_dir = output_dir / "_temp_runs"
    best_model_eval_dir = output_dir / "best_model_eval"

    safe_rmtree(temp_runs_dir)
    safe_rmtree(best_model_eval_dir)
    temp_runs_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(TRAIN_FILE)
    validation_rows = load_jsonl(VALIDATION_FILE)
    test_rows = load_jsonl(TEST_FILE)

    labels = infer_labels(train_rows, validation_rows, test_rows)
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}

    dataset = build_dataset(train_rows, validation_rows, test_rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenized_dataset = prepare_tokenized_dataset(dataset, tokenizer, label2id)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    compute_metrics = build_compute_metrics(id2label)

    grid = list(
        itertools.product(
            LEARNING_RATES,
            WEIGHT_DECAYS,
            TRAIN_BATCH_SIZES,
            EPOCHS_LIST,
            WARMUP_RATIOS,
        )
    )

    total_configs = len(grid)
    total_runs = total_configs * len(SEEDS)

    print()
    print(f"Total de configurações: {total_configs}")
    print(f"Seeds por configuração: {len(SEEDS)}")
    print(f"Total de execuções: {total_runs}")
    print(f"Treinando em GPU: {device_name}")

    all_runs: List[Dict[str, Any]] = []
    config_summaries: List[Dict[str, Any]] = []

    best_config_summary = None
    best_config_mean_f1 = -1.0
    best_global_run = None

    global_run_counter = 0

    for config_idx, (learning_rate, weight_decay, train_batch_size, epochs, warmup_ratio) in enumerate(
        grid, start=1
    ):
        config_name = build_config_name(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            train_batch_size=train_batch_size,
            epochs=epochs,
            warmup_ratio=warmup_ratio,
        )

        print()
        print("#" * 100)
        print(f"[CONFIG {config_idx}/{total_configs}] {config_name}")
        print("#" * 100)

        config_runs: List[Dict[str, Any]] = []

        for seed_idx, seed in enumerate(SEEDS, start=1):
            global_run_counter += 1
            run_name = f"config_{config_idx:03d}_seed_{seed}"

            run_dir = temp_runs_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            print()
            print("-" * 100)
            print(
                f"[RUN {global_run_counter}/{total_runs}] "
                f"Config {config_idx}/{total_configs} | Seed {seed_idx}/{len(SEEDS)} | seed={seed}"
            )
            print("-" * 100)

            set_all_seeds(seed)

            model = AutoModelForTokenClassification.from_pretrained(
                MODEL_NAME,
                num_labels=len(labels),
                id2label=id2label,
                label2id=label2id,
                use_safetensors=False,
            )

            training_args = TrainingArguments(
                output_dir=str(run_dir),
                learning_rate=learning_rate,
                per_device_train_batch_size=train_batch_size,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
                num_train_epochs=epochs,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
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
            validation_metrics = extract_main_metrics(validation_metrics_raw, "validation")

            validation_predictions_output = trainer.predict(tokenized_dataset["validation"])
            y_true_val, y_pred_val = build_true_and_pred_sequences(validation_predictions_output, id2label)
            validation_entity_metrics = get_entity_metrics_from_sequences(y_true_val, y_pred_val)

            best_checkpoint_path = trainer.state.best_model_checkpoint
            best_checkpoint_path = Path(best_checkpoint_path) if best_checkpoint_path else None

            run_result = {
                "run_name": run_name,
                "config_name": config_name,
                "seed": seed,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "train_batch_size": train_batch_size,
                "eval_batch_size": EVAL_BATCH_SIZE,
                "epochs": epochs,
                "warmup_ratio": warmup_ratio,
                "validation": validation_metrics,
                "validation_per_entity": validation_entity_metrics,
                "best_checkpoint_path_inside_run": str(best_checkpoint_path) if best_checkpoint_path else None,
            }

            config_runs.append(run_result)
            all_runs.append(run_result)

            print_pretty_metrics(f"VALIDAÇÃO - {run_name}", validation_metrics)
            print_entity_metrics(f"VALIDAÇÃO POR ENTIDADE - {run_name}", validation_entity_metrics)

            if best_global_run is None or validation_metrics["f1"] > best_global_run["validation"]["f1"]:
                best_global_run = deepcopy(run_result)

            cleanup_memory(trainer, model)
            safe_rmtree(run_dir)

        config_summary = summarize_config_runs(config_runs)
        config_summaries.append(config_summary)

        print()
        print("=" * 100)
        print(f"RESUMO DA CONFIGURAÇÃO: {config_name}")
        print("=" * 100)
        print(f"Seeds testadas         : {config_summary['num_seeds']}")
        print(f"Validation F1 médio    : {config_summary['validation']['f1_mean']:.4f}")
        print(f"Validation F1 std      : {config_summary['validation']['f1_std']:.4f}")
        print(f"Validation F1 mínimo   : {config_summary['validation']['f1_min']:.4f}")
        print(f"Validation F1 máximo   : {config_summary['validation']['f1_max']:.4f}")
        print(f"Melhor seed individual : {config_summary['best_individual_run']['seed']}")
        print(f"Melhor F1 individual   : {config_summary['best_individual_run']['validation']['f1']:.4f}")
        print("=" * 100)

        if config_summary["validation"]["f1_mean"] > best_config_mean_f1:
            best_config_mean_f1 = config_summary["validation"]["f1_mean"]
            best_config_summary = deepcopy(config_summary)

            best_seed = best_config_summary["best_individual_run"]["seed"]

            print()
            print(f"Nova melhor configuração pela média do F1: {config_name}")
            print(f"Média validation_f1: {best_config_mean_f1:.4f}")
            print(f"Melhor seed dentro dessa configuração: {best_seed}")

            best_run_save_dir = temp_runs_dir / "best_run_to_save"
            safe_rmtree(best_run_save_dir)
            best_run_save_dir.mkdir(parents=True, exist_ok=True)

            set_all_seeds(best_seed)

            best_model = AutoModelForTokenClassification.from_pretrained(
                MODEL_NAME,
                num_labels=len(labels),
                id2label=id2label,
                label2id=label2id,
                use_safetensors=False,
            )

            best_training_args_save = TrainingArguments(
                output_dir=str(best_run_save_dir),
                learning_rate=best_config_summary["learning_rate"],
                per_device_train_batch_size=best_config_summary["train_batch_size"],
                per_device_eval_batch_size=best_config_summary["eval_batch_size"],
                num_train_epochs=best_config_summary["epochs"],
                weight_decay=best_config_summary["weight_decay"],
                warmup_ratio=best_config_summary["warmup_ratio"],
                eval_strategy="epoch",
                save_strategy="epoch",
                logging_strategy="epoch",
                logging_dir=str(best_run_save_dir / "logs"),
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                report_to="none",
                seed=best_seed,
                data_seed=best_seed,
                fp16=fp16,
                use_cpu=use_cpu,
                dataloader_pin_memory=True,
                disable_tqdm=False,
            )

            best_trainer_save = Trainer(
                model=best_model,
                args=best_training_args_save,
                train_dataset=tokenized_dataset["train"],
                eval_dataset=tokenized_dataset["validation"],
                processing_class=tokenizer,
                data_collator=data_collator,
                compute_metrics=compute_metrics,
            )

            best_trainer_save.train()

            safe_rmtree(best_model_dir)
            best_trainer_save.save_model(str(best_model_dir))
            tokenizer.save_pretrained(str(best_model_dir))

            safe_rmtree(best_checkpoint_dir)
            best_checkpoint_path = best_trainer_save.state.best_model_checkpoint
            if best_checkpoint_path is not None and Path(best_checkpoint_path).exists():
                safe_copytree(Path(best_checkpoint_path), best_checkpoint_dir)

            save_json(output_dir / "best_config_summary.json", best_config_summary)

            cleanup_memory(best_trainer_save, best_model)
            safe_rmtree(best_run_save_dir)

    safe_rmtree(temp_runs_dir)

    if best_config_summary is None:
        raise RuntimeError("Nenhuma configuração foi executada com sucesso.")

    ordered_runs = sorted(all_runs, key=lambda x: x["validation"]["f1"], reverse=True)
    ordered_summaries = sorted(config_summaries, key=lambda x: x["validation"]["f1_mean"], reverse=True)

    save_json(output_dir / "all_runs_results.json", ordered_runs)
    save_json(output_dir / "config_summary_results.json", ordered_summaries)

    write_all_runs_csv(output_dir / "all_runs_results.csv", ordered_runs)
    write_config_summary_csv(output_dir / "config_summary_results.csv", ordered_summaries)
    write_best_config_csv(output_dir / "best_result.csv", best_config_summary)

    best_model_loaded = AutoModelForTokenClassification.from_pretrained(str(best_model_dir))

    best_training_args_eval = TrainingArguments(
        output_dir=str(best_model_eval_dir),
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        report_to="none",
        fp16=fp16,
        use_cpu=use_cpu,
        dataloader_pin_memory=True,
        disable_tqdm=False,
    )

    best_trainer_eval = Trainer(
        model=best_model_loaded,
        args=best_training_args_eval,
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    final_results = evaluate_best_model_on_test(
        trainer=best_trainer_eval,
        tokenized_dataset=tokenized_dataset,
        id2label=id2label,
        output_dir=output_dir,
    )

    save_json(
        output_dir / "labels.json",
        {
            "labels": labels,
            "label2id": label2id,
            "id2label": {str(k): v for k, v in id2label.items()},
        },
    )

    save_json(
        output_dir / "best_summary.json",
        {
            "selection_criterion": "Maior média de validation_f1 entre as seeds",
            "gpu_usada": device_name,
            "seeds_testadas": SEEDS,
            "best_config_summary": best_config_summary,
            "best_global_individual_run": best_global_run,
            "final_results": final_results,
        },
    )

    print()
    print("=" * 100)
    print("GRID SEARCH MULTI-SEED CONCLUÍDO COM SUCESSO")
    print("=" * 100)
    print("Critério de escolha             : maior média de validation_f1")
    print(f"GPU usada                       : {device_name}")
    print(f"Melhor configuração             : {best_config_summary['config_name']}")
    print(f"Melhor média validation_f1      : {best_config_summary['validation']['f1_mean']:.4f}")
    print(f"Desvio padrão do validation_f1  : {best_config_summary['validation']['f1_std']:.4f}")
    print(f"Melhor seed dessa configuração  : {best_config_summary['best_individual_run']['seed']}")
    print(
        f"Melhor F1 individual nessa conf.: "
        f"{best_config_summary['best_individual_run']['validation']['f1']:.4f}"
    )
    print(f"Melhor modelo salvo em          : {best_model_dir}")
    print(f"Melhor checkpoint salvo em      : {best_checkpoint_dir}")
    print(f"CSV execuções salvo em          : {output_dir / 'all_runs_results.csv'}")
    print(f"CSV resumo salvo em             : {output_dir / 'config_summary_results.csv'}")
    print(f"CSV melhor configuração salvo em: {output_dir / 'best_result.csv'}")
    print(f"Métricas finais salvas em       : {output_dir / 'metrics_best_model.json'}")
    print(f"Relatório validação salvo em    : {output_dir / 'classification_report_validation.txt'}")
    print(f"Relatório teste salvo em        : {output_dir / 'classification_report_test.txt'}")


if __name__ == "__main__":
    main()