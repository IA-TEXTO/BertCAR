#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Avalia dois modelos NER apenas na base de validação,
usando a mesma lógica de avaliação pós-treinamento:
- tokenização com is_split_into_words=True
- alinhamento de labels no primeiro subtoken
- seqeval para métricas gerais e por classe

Sem chunking, sem janelas, sem spans por caractere, sem pós-processamentos extras.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from datasets import Dataset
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

MY_MODEL_PATH = "modelo/bert/outputs/ner_bert_grid_search_multi_seed_V10_best_model/best_model"
BASELINE_MODEL_NAME = "marquesafonso/bertimbau-large-ner-selective"

VALIDATION_FILE = "modelo/dataset/validation.jsonl"

OUTPUT_DIR = "modelo/bert/comparacao_validacao_sem_preprocessamento"

MAX_LENGTH = 256
EVAL_BATCH_SIZE = 16
SEED = 123

DEVICE_AVAILABLE = torch.cuda.is_available()
FP16 = DEVICE_AVAILABLE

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
    Converte qualquer label em uma label canônica:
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


def normalize_gold_tags(tags: List[str]) -> List[str]:
    return [canonicalize_iob_label(tag) for tag in tags]


# ==========================================================
# DATASET
# ==========================================================
def build_validation_dataset(rows: List[Dict[str, Any]]) -> Dataset:
    return Dataset.from_list(rows)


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
    print("=" * 44)
    print(f"{title:^44}")
    print("=" * 44)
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


# ==========================================================
# HELPERS DE PREDIÇÃO
# ==========================================================
def extract_logits_array(raw_predictions: Any) -> np.ndarray:
    """
    Garante que predictions_output.predictions vire um ndarray 3D:
    [batch, seq_len, num_labels]
    """
    if isinstance(raw_predictions, np.ndarray):
        if raw_predictions.ndim != 3:
            raise ValueError(
                f"Predictions veio como ndarray, mas com ndim={raw_predictions.ndim}. "
                f"Shape: {raw_predictions.shape}"
            )
        return raw_predictions

    if isinstance(raw_predictions, (tuple, list)):
        for item in raw_predictions:
            if isinstance(item, np.ndarray) and item.ndim == 3:
                return item

        shapes = []
        for item in raw_predictions:
            if isinstance(item, np.ndarray):
                shapes.append(tuple(item.shape))
            else:
                shapes.append(type(item).__name__)
        raise ValueError(
            "Não foi possível encontrar logits 3D em predictions_output.predictions. "
            f"Conteúdo encontrado: {shapes}"
        )

    raise ValueError(
        f"Tipo inesperado para predictions_output.predictions: {type(raw_predictions)}"
    )


# ==========================================================
# AVALIAÇÃO ESTILO PÓS-TREINAMENTO
# ==========================================================
def evaluate_model_on_validation(
    model_name_or_path: str,
    validation_rows: List[Dict[str, Any]],
    display_name: str,
    output_dir: Path,
) -> Dict[str, Any]:
    print(f"\n[INFO] Avaliando: {display_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)

    validation_rows_normalized = []
    for row in validation_rows:
        new_row = dict(row)
        new_row["ner_tags"] = normalize_gold_tags(row["ner_tags"])
        validation_rows_normalized.append(new_row)

    # labels do gold para reconstruir y_true a partir de label_ids
    gold_labels = sorted({tag for row in validation_rows_normalized for tag in row["ner_tags"]})
    gold_label2id = {label: i for i, label in enumerate(gold_labels)}
    gold_id2label = {i: label for label, i in gold_label2id.items()}

    dataset = build_validation_dataset(validation_rows_normalized)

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
                    label_ids.append(gold_label2id[word_labels[word_idx]])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx

            aligned_labels.append(label_ids)

        tokenized["labels"] = aligned_labels
        return tokenized

    tokenized_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizando {display_name}",
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=str(output_dir / f"tmp_{display_name.lower()}"),
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        report_to="none",
        seed=SEED,
        fp16=FP16,
        do_train=False,
        do_eval=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        data_collator=data_collator,
    )

    predictions_output = trainer.predict(tokenized_dataset)
    logits = extract_logits_array(predictions_output.predictions)
    pred_ids = np.argmax(logits, axis=2)

    model_id2label = model.config.id2label
    if isinstance(model_id2label, dict):
        model_id2label = {int(k): v for k, v in model_id2label.items()}

    y_true = []
    y_pred = []

    for pred_seq, label_seq in zip(pred_ids, predictions_output.label_ids):
        seq_true = []
        seq_pred = []

        for pred_id, label_id in zip(pred_seq, label_seq):
            if label_id == -100:
                continue

            gold_label = gold_id2label[int(label_id)]
            pred_label_raw = model_id2label[int(pred_id)]

            seq_true.append(canonicalize_iob_label(gold_label))
            seq_pred.append(canonicalize_iob_label(pred_label_raw))

        y_true.append(seq_true)
        y_pred.append(seq_pred)

    overall_metrics, per_class_metrics, report_text = compute_detailed_metrics(y_true, y_pred)

    result = {
        "model": display_name,
        "overall": overall_metrics,
        "per_class": per_class_metrics,
        "classification_report": report_text,
        "n_examples": len(validation_rows),
    }

    return result


# ==========================================================
# RELATÓRIO
# ==========================================================
def save_results(
    my_result: Dict[str, Any],
    baseline_result: Dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics_validation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "my_model": my_result,
                "baseline_model": baseline_result,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "classification_report_my_model_validation.txt", "w", encoding="utf-8") as f:
        f.write(my_result["classification_report"])

    with open(output_dir / "classification_report_baseline_validation.txt", "w", encoding="utf-8") as f:
        f.write(baseline_result["classification_report"])

    lines = []
    lines.append("# Comparação de Modelos NER na Base de Validação")
    lines.append("")
    lines.append(f"**Total de exemplos:** {my_result['n_examples']}")
    lines.append("")
    lines.append("## Métricas gerais")
    lines.append("")
    lines.append("| Modelo | Precision | Recall | F1 | Accuracy |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| {my_result['model']} | "
        f"{my_result['overall']['precision']:.4f} | "
        f"{my_result['overall']['recall']:.4f} | "
        f"{my_result['overall']['f1']:.4f} | "
        f"{my_result['overall']['accuracy']:.4f} |"
    )
    lines.append(
        f"| {baseline_result['model']} | "
        f"{baseline_result['overall']['precision']:.4f} | "
        f"{baseline_result['overall']['recall']:.4f} | "
        f"{baseline_result['overall']['f1']:.4f} | "
        f"{baseline_result['overall']['accuracy']:.4f} |"
    )
    lines.append("")

    for model_result in [my_result, baseline_result]:
        lines.append(f"## Métricas por classe - {model_result['model']}")
        lines.append("")
        lines.append("| Classe | Precision | Recall | F1 | Support |")
        lines.append("|---|---:|---:|---:|---:|")
        for entity in CANONICAL_ENTITIES:
            m = model_result["per_class"][entity]
            lines.append(
                f"| {entity} | "
                f"{m['precision']:.4f} | "
                f"{m['recall']:.4f} | "
                f"{m['f1']:.4f} | "
                f"{int(m['support'])} |"
            )
        lines.append("")

    winner = (
        my_result["model"]
        if my_result["overall"]["f1"] > baseline_result["overall"]["f1"]
        else baseline_result["model"]
        if baseline_result["overall"]["f1"] > my_result["overall"]["f1"]
        else "EMPATE"
    )

    lines.append("## Conclusão")
    lines.append("")
    lines.append(f"- Modelo vencedor no F1 da validação: **{winner}**")
    lines.append(
        f"- Diferença de F1: **{my_result['overall']['f1'] - baseline_result['overall']['f1']:+.4f}**"
    )
    lines.append("")

    with open(output_dir / "relatorio_validacao.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ==========================================================
# MAIN
# ==========================================================
def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_rows = load_jsonl(VALIDATION_FILE)

    my_result = evaluate_model_on_validation(
        model_name_or_path=MY_MODEL_PATH,
        validation_rows=validation_rows,
        display_name="MEU_MODELO_FINE_TUNED",
        output_dir=output_dir,
    )

    baseline_result = evaluate_model_on_validation(
        model_name_or_path=BASELINE_MODEL_NAME,
        validation_rows=validation_rows,
        display_name="BERTIMBAU_NER_BASELINE",
        output_dir=output_dir,
    )

    print()
    print("AVALIAÇÃO CONCLUÍDA.")
    print_pretty_metrics("MÉTRICAS GERAIS - MEU MODELO", my_result["overall"])
    print_pretty_per_class_metrics("MÉTRICAS POR CLASSE - MEU MODELO", my_result["per_class"])

    print_pretty_metrics("MÉTRICAS GERAIS - BASELINE", baseline_result["overall"])
    print_pretty_per_class_metrics("MÉTRICAS POR CLASSE - BASELINE", baseline_result["per_class"])

    save_results(my_result, baseline_result, output_dir)

    print()
    print(f"Resultados salvos em: {output_dir}")
    print(f"Métricas JSON: {output_dir / 'metrics_validation.json'}")
    print(f"Relatório MD:  {output_dir / 'relatorio_validacao.md'}")


if __name__ == "__main__":
    main()