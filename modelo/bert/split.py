#!/usr/bin/env python3
"""
Converte um export JSON do Label Studio em arquivos JSONL separados para treino,
validação e teste de um modelo NER com BERT/Transformers.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sklearn.model_selection import GroupShuffleSplit, train_test_split

# ==========================================
# CONFIGURAÇÕES
# ==========================================

INPUT_FILE = "modelo/dataset/dataset.json"
OUTPUT_DIR = "modelo/dataset/"

TRAIN_SIZE = 0.80
VALIDATION_SIZE = 0.10
TEST_SIZE = 0.10

SEED = 42

GROUP_KEY = "auto"
OVERLAP_POLICY = "keep_first"

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def load_label_studio_export(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "tasks" in data and isinstance(data["tasks"], list):
            return data["tasks"]
        raise ValueError("JSON de entrada não é uma lista de tasks nem contém a chave 'tasks'.")

    if not isinstance(data, list):
        raise ValueError("Formato inválido: esperado lista de tasks do Label Studio.")

    return data


def choose_annotation(task: Dict[str, Any]) -> Dict[str, Any] | None:
    annotations = task.get("annotations", []) or []
    annotations = [ann for ann in annotations if ann.get("result")]
    if not annotations:
        return None

    ground_truth = [ann for ann in annotations if ann.get("ground_truth") is True]
    if ground_truth:
        return ground_truth[-1]

    try:
        annotations = sorted(annotations, key=lambda x: x.get("created_at") or "")
        return annotations[-1]
    except Exception:
        return annotations[-1]


def extract_text(task: Dict[str, Any]) -> str:
    data = task.get("data", {}) or {}
    text = data.get("text") or task.get("text") or ""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Task {task.get('id')} sem data.text válido.")
    return text


def detect_group(task: Dict[str, Any], group_key: str) -> str:
    data = task.get("data", {}) or {}
    meta = task.get("meta", {}) or {}

    candidates = []
    if group_key != "auto":
        candidates.append(group_key)
    else:
        candidates.extend(
            [
                "source",
                "document_id",
                "arquivo",
                "file",
                "filename",
                "document",
            ]
        )

    for key in candidates:
        if key in data and data[key] not in (None, ""):
            return str(data[key])
        if key in meta and meta[key] not in (None, ""):
            return str(meta[key])

    return f"task_{task.get('id', 'sem_id')}"


def tokenize_with_spans(text: str) -> List[Dict[str, Any]]:
    tokens = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(
            {
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
            }
        )
    return tokens


def extract_spans(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    annotation = choose_annotation(task)
    if annotation is None:
        return []

    spans: List[Dict[str, Any]] = []
    for result in annotation.get("result", []):
        if result.get("type") != "labels":
            continue

        value = result.get("value", {}) or {}
        start = value.get("start")
        end = value.get("end")
        labels = value.get("labels") or []
        text = value.get("text", "")

        if start is None or end is None or not labels:
            continue

        label = str(labels[0]).strip()
        if not label:
            continue

        spans.append(
            {
                "start": int(start),
                "end": int(end),
                "label": label,
                "text": text,
            }
        )

    spans.sort(key=lambda x: (x["start"], x["end"]))
    return spans


def remove_overlaps(spans: List[Dict[str, Any]], policy: str) -> Tuple[List[Dict[str, Any]], int]:
    if not spans:
        return spans, 0

    clean = [spans[0]]
    dropped = 0

    for span in spans[1:]:
        prev = clean[-1]
        overlap = span["start"] < prev["end"]
        if not overlap:
            clean.append(span)
            continue

        if policy == "error":
            raise ValueError(
                f"Spans sobrepostos detectados: {prev} e {span}. "
                "BIO padrão não representa spans sobrepostos."
            )

        dropped += 1
        continue

    return clean, dropped


def assign_bio_labels(tokens: List[Dict[str, Any]], spans: List[Dict[str, Any]]) -> List[str]:
    tags = ["O"] * len(tokens)

    for span in spans:
        covered = []
        for idx, token in enumerate(tokens):
            intersects = not (token["end"] <= span["start"] or token["start"] >= span["end"])
            if intersects:
                covered.append(idx)

        if not covered:
            continue

        first = covered[0]
        tags[first] = f"B-{span['label']}"
        for idx in covered[1:]:
            tags[idx] = f"I-{span['label']}"

    return tags


def build_example(task: Dict[str, Any], group_key: str, overlap_policy: str) -> Tuple[Dict[str, Any], int]:
    text = extract_text(task)
    tokens = tokenize_with_spans(text)
    spans = extract_spans(task)
    spans, dropped = remove_overlaps(spans, overlap_policy)
    ner_tags = assign_bio_labels(tokens, spans)

    data = task.get("data", {}) or {}

    example = {
        "id": str(task.get("id", "")),
        "group": detect_group(task, group_key),
        "source": data.get("source"),
        "page": data.get("page"),
        "text": text,
        "tokens": [t["text"] for t in tokens],
        "ner_tags": ner_tags,
    }
    return example, dropped


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_examples(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    token_count = 0
    entity_counter: Counter[str] = Counter()

    for row in rows:
        token_count += len(row["tokens"])
        for tag in row["ner_tags"]:
            if tag.startswith("B-"):
                entity_counter[tag[2:]] += 1

    return {
        "examples": len(rows),
        "tokens": token_count,
        "entities_by_type": dict(entity_counter),
    }


def split_examples(
    examples: List[Dict[str, Any]],
    train_size: float,
    validation_size: float,
    test_size: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    total = train_size + validation_size + test_size
    if abs(total - 1.0) > 1e-8:
        raise ValueError("TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE deve somar 1.0.")

    if len(examples) < 3:
        raise ValueError("É preciso ter ao menos 3 exemplos para gerar treino, validação e teste.")

    groups = [ex["group"] for ex in examples]
    unique_groups = sorted(set(groups))

    split_meta: Dict[str, Any] = {
        "grouped_split": False,
        "fallback_reason": None,
        "unique_groups": len(unique_groups),
    }

    idx_all = list(range(len(examples)))

    if len(unique_groups) >= 3:
        split_meta["grouped_split"] = True

        temp_size = validation_size + test_size
        gss_1 = GroupShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
        train_idx, temp_idx = next(gss_1.split(idx_all, groups=groups))

        temp_examples = [examples[i] for i in temp_idx]
        temp_groups = [groups[i] for i in temp_idx]

        if len(set(temp_groups)) >= 2 and len(temp_examples) >= 2:
            test_ratio_within_temp = test_size / temp_size
            gss_2 = GroupShuffleSplit(n_splits=1, test_size=test_ratio_within_temp, random_state=seed)
            temp_local_idx = list(range(len(temp_examples)))
            val_local_idx, test_local_idx = next(gss_2.split(temp_local_idx, groups=temp_groups))

            train_rows = [examples[i] for i in train_idx]
            validation_rows = [temp_examples[i] for i in val_local_idx]
            test_rows = [temp_examples[i] for i in test_local_idx]
            return train_rows, validation_rows, test_rows, split_meta

        split_meta["fallback_reason"] = (
            "Não foi possível fazer a segunda separação por grupo; fallback para split simples."
        )

    temp_size = validation_size + test_size
    train_rows, temp_rows = train_test_split(
        examples,
        train_size=train_size,
        random_state=seed,
        shuffle=True,
    )

    test_ratio_within_temp = test_size / temp_size
    validation_rows, test_rows = train_test_split(
        temp_rows,
        test_size=test_ratio_within_temp,
        random_state=seed,
        shuffle=True,
    )
    return train_rows, validation_rows, test_rows, split_meta


def print_split_summary(title: str, rows: List[Dict[str, Any]]) -> None:
    summary = summarize_examples(rows)

    print()
    print("=" * 50)
    print(f"{title:^50}")
    print("=" * 50)
    print(f"Tasks/Exemplos : {summary['examples']}")
    print(f"Tokens         : {summary['tokens']}")

    entities = summary["entities_by_type"]
    if entities:
        print("Entidades      :")
        for label, count in sorted(entities.items()):
            print(f"  - {label}: {count}")
    else:
        print("Entidades      : nenhuma")
    print("=" * 50)


def main() -> None:
    input_path = Path(INPUT_FILE)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_label_studio_export(input_path)

    examples = []
    total_dropped_overlaps = 0
    skipped = 0
    errors = []

    for task in tasks:
        try:
            example, dropped = build_example(task, GROUP_KEY, OVERLAP_POLICY)
            examples.append(example)
            total_dropped_overlaps += dropped
        except Exception as exc:
            skipped += 1
            errors.append(
                {
                    "task_id": task.get("id"),
                    "error": str(exc),
                }
            )

    if not examples:
        raise RuntimeError("Nenhum exemplo válido foi gerado.")

    train_rows, validation_rows, test_rows, split_meta = split_examples(
        examples=examples,
        train_size=TRAIN_SIZE,
        validation_size=VALIDATION_SIZE,
        test_size=TEST_SIZE,
        seed=SEED,
    )

    label_set = {"O"}
    for row in examples:
        label_set.update(row["ner_tags"])

    def label_sort_key(label: str) -> Tuple[int, str]:
        if label == "O":
            return (0, label)
        prefix, entity = label.split("-", 1)
        prefix_rank = 1 if prefix == "B" else 2
        return (prefix_rank, entity)

    labels = sorted(label_set, key=label_sort_key)

    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "validation.jsonl", validation_rows)
    write_jsonl(output_dir / "test.jsonl", test_rows)

    with (output_dir / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": labels,
                "label2id": {label: i for i, label in enumerate(labels)},
                "id2label": {i: label for i, label in enumerate(labels)},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    global_summary = summarize_examples(examples)
    train_summary = summarize_examples(train_rows)
    validation_summary = summarize_examples(validation_rows)
    test_summary = summarize_examples(test_rows)

    split_report = {
        "input_file": str(input_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "seed": SEED,
        "split": {
            "train_size": TRAIN_SIZE,
            "validation_size": VALIDATION_SIZE,
            "test_size": TEST_SIZE,
        },
        "global_summary": global_summary,
        "train_summary": train_summary,
        "validation_summary": validation_summary,
        "test_summary": test_summary,
        "processing": {
            "tasks_total": len(tasks),
            "examples_generated": len(examples),
            "tasks_skipped": skipped,
            "overlapping_spans_dropped": total_dropped_overlaps,
        },
        "split_meta": split_meta,
        "errors": errors[:100],
    }

    with (output_dir / "split_report.json").open("w", encoding="utf-8") as f:
        json.dump(split_report, f, ensure_ascii=False, indent=2)

    print("\nArquivos gerados com sucesso:")
    print(f"- {output_dir / 'train.jsonl'}")
    print(f"- {output_dir / 'validation.jsonl'}")
    print(f"- {output_dir / 'test.jsonl'}")
    print(f"- {output_dir / 'labels.json'}")
    print(f"- {output_dir / 'split_report.json'}")

    print()
    print("RESUMO GERAL")
    print(f"Tasks totais lidas      : {len(tasks)}")
    print(f"Exemplos válidos        : {len(examples)}")
    print(f"Tasks ignoradas         : {skipped}")
    print(f"Spans sobrepostos dropados: {total_dropped_overlaps}")
    print(f"Split por grupo         : {split_meta['grouped_split']}")
    print(f"Grupos únicos           : {split_meta['unique_groups']}")
    if split_meta["fallback_reason"]:
        print(f"Fallback                : {split_meta['fallback_reason']}")

    print_split_summary("TREINO", train_rows)
    print_split_summary("VALIDAÇÃO", validation_rows)
    print_split_summary("TESTE", test_rows)


if __name__ == "__main__":
    main()