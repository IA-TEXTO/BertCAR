#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Avalia um modelo NER BERT/Transformers nas bases de validation e test,
comparando apenas a entidade PESSOA e listando:

- falsos positivos
- falsos negativos
- verdadeiros positivos

Saídas:
- resumo JSON
- resumo CSV
- falsos_positivos CSV/JSON
- falsos_negativos CSV/JSON
- verdadeiros_positivos CSV/JSON
- CSVs consolidados apenas com a palavra:
    - falsos_positivos_palavras.csv
    - falsos_negativos_palavras.csv

Formato esperado dos arquivos JSONL:
{
  "id": "...",
  "text": "...",
  "tokens": [...],
  "ner_tags": [...]
}
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from transformers import pipeline

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================

MODEL_DIR = "modelo/bert/outputs/ner_bert_grid_search_multi_seed_V5_Best_Model/best_model"

VALIDATION_FILE = "modelo/dataset/validation.jsonl"
TEST_FILE = "modelo/dataset/test.jsonl"

OUTPUT_DIR = "modelo/bert/avaliacao_fp_fn_pessoa"

ENTITY_LABEL = "PESSOA"

# -1 = CPU | 0 = GPU 0
DEVICE = -1

# chunking
MAX_INPUT_CHARS = 300000
CHUNK_SIZE_CHARS = 500
CHUNK_OVERLAP_CHARS = 50
MAX_CHUNKS = 10000

# visualização e logs
PRINT_SAMPLE_ERRORS = 20
PRINT_PROGRESS_EVERY = 25

# se True, exige match exato de spans
# se False, considera TP quando houver sobreposição entre span gold e span predito
USE_EXACT_SPAN_MATCH = True


# ==========================================================
# ESTRUTURAS
# ==========================================================

@dataclass
class SpanRecord:
    split: str
    sample_id: str
    text: str
    start: int
    end: int
    entity_text: str
    label: str
    matched_with: str = ""
    matched_start: int | None = None
    matched_end: int | None = None
    context: str = ""


# ==========================================================
# UTILITÁRIOS GERAIS
# ==========================================================

def to_python_types(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_python_types(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_python_types(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in {"-", "'", "’"}


def expand_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    text_len = len(text)

    while start > 0 and is_word_char(text[start - 1]):
        start -= 1

    while end < text_len and is_word_char(text[end]):
        end += 1

    return start, end


def split_text_into_chunks(text: str, chunk_size: int, overlap: int):
    if chunk_size <= overlap:
        raise ValueError("CHUNK_SIZE_CHARS deve ser maior que CHUNK_OVERLAP_CHARS.")

    chunks = []
    text_len = len(text)
    start = 0

    while start < text_len:
        original_start = start

        while (
            start > 0
            and start < text_len
            and is_word_char(text[start - 1])
            and is_word_char(text[start])
        ):
            start -= 1

        end = min(start + chunk_size, text_len)

        while (
            end < text_len
            and end > 0
            and is_word_char(text[end - 1])
            and is_word_char(text[end])
        ):
            end += 1

        chunk_text = text[start:end]

        if chunk_text.strip():
            chunks.append((start, end, chunk_text))

        if end >= text_len:
            break

        start = max(end - overlap, original_start + 1)

    return chunks


def deduplicate_entities(entities):
    seen = set()
    deduped = []

    for ent in entities:
        key = (
            ent.get("start"),
            ent.get("end"),
            ent.get("entity_group"),
            ent.get("word"),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(ent)

    deduped.sort(key=lambda x: (x.get("start", 0), x.get("end", 0)))
    return deduped


def merge_adjacent_entities(entities, text: str):
    if not entities:
        return []

    entities = sorted(entities, key=lambda x: (x.get("start", 0), x.get("end", 0)))
    merged = [dict(entities[0])]

    for ent in entities[1:]:
        prev = merged[-1]

        prev_start = prev.get("start")
        prev_end = prev.get("end")
        curr_start = ent.get("start")
        curr_end = ent.get("end")

        if prev_start is None or prev_end is None or curr_start is None or curr_end is None:
            merged.append(dict(ent))
            continue

        same_label = prev.get("entity_group") == ent.get("entity_group")
        gap_text = text[prev_end:curr_start]

        if same_label and gap_text.strip() == "":
            prev["end"] = curr_end
            prev["word"] = text[prev["start"]:prev["end"]]

            prev_score = float(prev.get("score", 0.0))
            curr_score = float(ent.get("score", 0.0))
            prev["score"] = max(prev_score, curr_score)
        else:
            merged.append(dict(ent))

    return merged


def normalize_entities(entities, text: str):
    normalized = []

    for ent in entities:
        start = ent.get("start")
        end = ent.get("end")

        if start is None or end is None:
            continue

        start, end = expand_to_word_boundaries(text, int(start), int(end))
        word = text[start:end]

        if not word.strip():
            continue

        ent = dict(ent)
        ent["start"] = start
        ent["end"] = end
        ent["word"] = word
        normalized.append(ent)

    return normalized


def normalize_space(s: str) -> str:
    return " ".join(s.split())


def get_context(text: str, start: int, end: int, radius: int = 60) -> str:
    a = max(0, start - radius)
    b = min(len(text), end + radius)
    snippet = text[a:b].replace("\n", " ")
    return normalize_space(snippet)


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


# ==========================================================
# LEITURA DOS DADOS
# ==========================================================

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Erro ao ler JSONL em {path}, linha {line_num}: {e}") from e
    return rows


# ==========================================================
# ALINHAMENTO TOKENS -> TEXTO
# ==========================================================

def try_match_token(text: str, token: str, cursor: int) -> tuple[int, int] | None:
    if token == "":
        return None

    pos = text.find(token, cursor)
    if pos != -1:
        return pos, pos + len(token)

    i = cursor
    while i < len(text) and text[i].isspace():
        i += 1
    if text.startswith(token, i):
        return i, i + len(token)

    return None


def align_tokens_to_text(text: str, tokens: list[str]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    cursor = 0

    for idx, token in enumerate(tokens):
        match = try_match_token(text, token, cursor)

        if match is None:
            found = False
            max_lookahead = min(len(text), cursor + 200)
            for probe in range(cursor, max_lookahead + 1):
                match = try_match_token(text, token, probe)
                if match is not None:
                    found = True
                    break

            if not found:
                trecho = text[max(0, cursor - 40): min(len(text), cursor + 120)]
                raise ValueError(
                    f"Não foi possível alinhar o token de índice {idx}: {repr(token)}\n"
                    f"Cursor atual: {cursor}\n"
                    f"Trecho próximo: {repr(trecho)}"
                )

        start, end = match
        offsets.append((start, end))
        cursor = end

    return offsets


def extract_gold_person_spans(
    text: str,
    tokens: list[str],
    ner_tags: list[str],
    target_label: str = "PESSOA",
) -> list[dict[str, Any]]:
    if len(tokens) != len(ner_tags):
        raise ValueError(
            f"Quantidade de tokens ({len(tokens)}) diferente da quantidade de tags ({len(ner_tags)})."
        )

    offsets = align_tokens_to_text(text, tokens)
    spans = []
    current_start = None
    current_end = None

    def flush_current():
        nonlocal current_start, current_end
        if current_start is not None and current_end is not None:
            spans.append(
                {
                    "start": current_start,
                    "end": current_end,
                    "label": target_label,
                    "word": text[current_start:current_end],
                }
            )
        current_start = None
        current_end = None

    for i, tag in enumerate(ner_tags):
        token_start, token_end = offsets[i]

        if tag == f"B-{target_label}":
            flush_current()
            current_start = token_start
            current_end = token_end

        elif tag == f"I-{target_label}":
            if current_start is None:
                current_start = token_start
                current_end = token_end
            else:
                current_end = token_end

        else:
            flush_current()

    flush_current()

    normalized = []
    for sp in spans:
        s, e = expand_to_word_boundaries(text, int(sp["start"]), int(sp["end"]))
        word = text[s:e]
        if word.strip():
            normalized.append(
                {
                    "start": s,
                    "end": e,
                    "label": target_label,
                    "word": word,
                }
            )

    seen = set()
    dedup = []
    for sp in normalized:
        key = (sp["start"], sp["end"], sp["label"], sp["word"])
        if key not in seen:
            seen.add(key)
            dedup.append(sp)

    dedup.sort(key=lambda x: (x["start"], x["end"]))
    return dedup


# ==========================================================
# INFERÊNCIA
# ==========================================================

def build_ner_pipeline():
    return pipeline(
        "token-classification",
        model=MODEL_DIR,
        tokenizer=MODEL_DIR,
        aggregation_strategy="simple",
        device=DEVICE,
    )


def predict_person_spans(ner, text: str, target_label: str = "PESSOA") -> list[dict[str, Any]]:
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]

    chunks = split_text_into_chunks(
        text=text,
        chunk_size=CHUNK_SIZE_CHARS,
        overlap=CHUNK_OVERLAP_CHARS,
    )

    if len(chunks) > MAX_CHUNKS:
        chunks = chunks[:MAX_CHUNKS]

    all_results = []

    for chunk_start, _, chunk_text in chunks:
        chunk_results = ner(chunk_text)
        chunk_results = to_python_types(chunk_results)

        for ent in chunk_results:
            if ent.get("start") is not None:
                ent["start"] += chunk_start
            if ent.get("end") is not None:
                ent["end"] += chunk_start

        all_results.extend(chunk_results)

    all_results = normalize_entities(all_results, text)
    all_results = merge_adjacent_entities(all_results, text)
    all_results = deduplicate_entities(all_results)

    filtered = []
    for ent in all_results:
        label = ent.get("entity_group")
        if label == target_label:
            filtered.append(
                {
                    "start": int(ent["start"]),
                    "end": int(ent["end"]),
                    "label": target_label,
                    "word": ent["word"],
                    "score": float(ent.get("score", 0.0)),
                }
            )

    return filtered


# ==========================================================
# COMPARAÇÃO GOLD X PRED
# ==========================================================

def compare_spans(
    split_name: str,
    sample_id: str,
    text: str,
    gold_spans: list[dict[str, Any]],
    pred_spans: list[dict[str, Any]],
    exact_match: bool = True,
) -> tuple[list[SpanRecord], list[SpanRecord], list[SpanRecord]]:
    matched_gold = set()
    matched_pred = set()

    tp_records: list[SpanRecord] = []
    fp_records: list[SpanRecord] = []
    fn_records: list[SpanRecord] = []

    for p_idx, pred in enumerate(pred_spans):
        pred_s, pred_e = pred["start"], pred["end"]
        pred_w = pred["word"]

        found_match = None

        for g_idx, gold in enumerate(gold_spans):
            if g_idx in matched_gold:
                continue

            gold_s, gold_e = gold["start"], gold["end"]

            is_match = (
                (pred_s == gold_s and pred_e == gold_e)
                if exact_match
                else spans_overlap(pred_s, pred_e, gold_s, gold_e)
            )

            if is_match:
                found_match = (g_idx, gold)
                break

        if found_match is not None:
            g_idx, gold = found_match
            matched_gold.add(g_idx)
            matched_pred.add(p_idx)

            tp_records.append(
                SpanRecord(
                    split=split_name,
                    sample_id=str(sample_id),
                    text=text,
                    start=pred_s,
                    end=pred_e,
                    entity_text=pred_w,
                    label=ENTITY_LABEL,
                    matched_with=gold["word"],
                    matched_start=gold["start"],
                    matched_end=gold["end"],
                    context=get_context(text, pred_s, pred_e),
                )
            )

    for p_idx, pred in enumerate(pred_spans):
        if p_idx in matched_pred:
            continue

        fp_records.append(
            SpanRecord(
                split=split_name,
                sample_id=str(sample_id),
                text=text,
                start=pred["start"],
                end=pred["end"],
                entity_text=pred["word"],
                label=ENTITY_LABEL,
                context=get_context(text, pred["start"], pred["end"]),
            )
        )

    for g_idx, gold in enumerate(gold_spans):
        if g_idx in matched_gold:
            continue

        fn_records.append(
            SpanRecord(
                split=split_name,
                sample_id=str(sample_id),
                text=text,
                start=gold["start"],
                end=gold["end"],
                entity_text=gold["word"],
                label=ENTITY_LABEL,
                context=get_context(text, gold["start"], gold["end"]),
            )
        )

    return tp_records, fp_records, fn_records


# ==========================================================
# SALVAMENTO
# ==========================================================

def write_json(path: str | Path, data: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(rows)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "split",
                    "sample_id",
                    "start",
                    "end",
                    "entity_text",
                    "label",
                    "matched_with",
                    "matched_start",
                    "matched_end",
                    "context",
                ]
            )
        return

    fieldnames = list(rows[0].keys())

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_word_only_csv(path: str | Path, rows: Iterable[dict[str, Any]]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(rows)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["palavra"])
        for row in rows:
            palavra = str(row.get("entity_text", "")).strip()
            if palavra:
                writer.writerow([palavra])


# ==========================================================
# AVALIAÇÃO POR SPLIT
# ==========================================================

def evaluate_split(
    ner,
    split_name: str,
    input_path: str | Path,
) -> dict[str, Any]:
    dataset = load_jsonl(input_path)

    tp_all: list[SpanRecord] = []
    fp_all: list[SpanRecord] = []
    fn_all: list[SpanRecord] = []

    total_gold = 0
    total_pred = 0

    print(f"\n{'=' * 100}")
    print(f"AVALIANDO SPLIT: {split_name} -> {input_path}")
    print(f"Total de amostras: {len(dataset)}")
    print(f"{'=' * 100}\n")

    for idx, row in enumerate(dataset, start=1):
        sample_id = str(row.get("id", idx))
        text = row.get("text", "")
        tokens = row.get("tokens", [])
        ner_tags = row.get("ner_tags", [])

        if not isinstance(text, str):
            raise ValueError(f"Amostra {sample_id}: campo 'text' inválido.")
        if not isinstance(tokens, list):
            raise ValueError(f"Amostra {sample_id}: campo 'tokens' inválido.")
        if not isinstance(ner_tags, list):
            raise ValueError(f"Amostra {sample_id}: campo 'ner_tags' inválido.")

        gold_spans = extract_gold_person_spans(
            text=text,
            tokens=tokens,
            ner_tags=ner_tags,
            target_label=ENTITY_LABEL,
        )

        pred_spans = predict_person_spans(
            ner=ner,
            text=text,
            target_label=ENTITY_LABEL,
        )

        total_gold += len(gold_spans)
        total_pred += len(pred_spans)

        tp, fp, fn = compare_spans(
            split_name=split_name,
            sample_id=sample_id,
            text=text,
            gold_spans=gold_spans,
            pred_spans=pred_spans,
            exact_match=USE_EXACT_SPAN_MATCH,
        )

        tp_all.extend(tp)
        fp_all.extend(fp)
        fn_all.extend(fn)

        if idx % PRINT_PROGRESS_EVERY == 0 or idx == len(dataset):
            print(
                f"[{split_name}] {idx}/{len(dataset)} "
                f"| gold={total_gold} pred={total_pred} "
                f"| tp={len(tp_all)} fp={len(fp_all)} fn={len(fn_all)}"
            )

    tp_count = len(tp_all)
    fp_count = len(fp_all)
    fn_count = len(fn_all)

    precision = safe_div(tp_count, tp_count + fp_count)
    recall = safe_div(tp_count, tp_count + fn_count)
    f1 = safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

    summary = {
        "split": split_name,
        "input_file": str(input_path),
        "entity": ENTITY_LABEL,
        "match_mode": "exact_span" if USE_EXACT_SPAN_MATCH else "overlap",
        "samples": len(dataset),
        "gold_entities": total_gold,
        "pred_entities": total_pred,
        "true_positives": tp_count,
        "false_positives": fp_count,
        "false_negatives": fn_count,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }

    split_dir = Path(OUTPUT_DIR) / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    tp_rows = [asdict(x) for x in tp_all]
    fp_rows = [asdict(x) for x in fp_all]
    fn_rows = [asdict(x) for x in fn_all]

    write_json(split_dir / "summary.json", summary)
    write_json(split_dir / "true_positives.json", tp_rows)
    write_json(split_dir / "false_positives.json", fp_rows)
    write_json(split_dir / "false_negatives.json", fn_rows)

    write_csv(split_dir / "true_positives.csv", tp_rows)
    write_csv(split_dir / "false_positives.csv", fp_rows)
    write_csv(split_dir / "false_negatives.csv", fn_rows)

    write_word_only_csv(split_dir / "false_positives_palavras.csv", fp_rows)
    write_word_only_csv(split_dir / "false_negatives_palavras.csv", fn_rows)

    return {
        "summary": summary,
        "tp": tp_rows,
        "fp": fp_rows,
        "fn": fn_rows,
    }


# ==========================================================
# MAIN
# ==========================================================

def print_error_preview(name: str, rows: list[dict[str, Any]], limit: int = 20):
    print(f"\n{name}:")
    if not rows:
        print("Nenhum.")
        return

    for i, row in enumerate(rows[:limit], start=1):
        print(
            f"{i:>3}. "
            f"id={row['sample_id']} | "
            f"{row['start']}:{row['end']} | "
            f"{row['entity_text']!r} | "
            f"contexto={row['context']!r}"
        )

    if len(rows) > limit:
        print(f"... e mais {len(rows) - limit} registros.")


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print("Carregando pipeline do modelo...")
    ner = build_ner_pipeline()
    print("Modelo carregado com sucesso.\n")

    validation_result = evaluate_split(
        ner=ner,
        split_name="validation",
        input_path=VALIDATION_FILE,
    )

    test_result = evaluate_split(
        ner=ner,
        split_name="test",
        input_path=TEST_FILE,
    )

    final_summary = {
        "model_dir": MODEL_DIR,
        "entity": ENTITY_LABEL,
        "device": DEVICE,
        "match_mode": "exact_span" if USE_EXACT_SPAN_MATCH else "overlap",
        "validation": validation_result["summary"],
        "test": test_result["summary"],
    }

    write_json(Path(OUTPUT_DIR) / "summary_all.json", final_summary)

    summary_rows = [
        validation_result["summary"],
        test_result["summary"],
    ]
    write_csv(Path(OUTPUT_DIR) / "summary_all.csv", summary_rows)

    # consolidados finais apenas com a palavra
    fp_words_all = validation_result["fp"] + test_result["fp"]
    fn_words_all = validation_result["fn"] + test_result["fn"]

    write_word_only_csv(Path(OUTPUT_DIR) / "falsos_positivos_palavras.csv", fp_words_all)
    write_word_only_csv(Path(OUTPUT_DIR) / "falsos_negativos_palavras.csv", fn_words_all)

    print("\n" + "=" * 100)
    print("RESUMO FINAL")
    print("=" * 100)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))

    print("\n" + "=" * 100)
    print("AMOSTRA DE FALSOS POSITIVOS - VALIDATION")
    print("=" * 100)
    print_error_preview("FP validation", validation_result["fp"], PRINT_SAMPLE_ERRORS)

    print("\n" + "=" * 100)
    print("AMOSTRA DE FALSOS NEGATIVOS - VALIDATION")
    print("=" * 100)
    print_error_preview("FN validation", validation_result["fn"], PRINT_SAMPLE_ERRORS)

    print("\n" + "=" * 100)
    print("AMOSTRA DE FALSOS POSITIVOS - TEST")
    print("=" * 100)
    print_error_preview("FP test", test_result["fp"], PRINT_SAMPLE_ERRORS)

    print("\n" + "=" * 100)
    print("AMOSTRA DE FALSOS NEGATIVOS - TEST")
    print("=" * 100)
    print_error_preview("FN test", test_result["fn"], PRINT_SAMPLE_ERRORS)

    print(f"\nArquivos salvos em: {OUTPUT_DIR}")
    print(f"- {OUTPUT_DIR}/falsos_positivos_palavras.csv")
    print(f"- {OUTPUT_DIR}/falsos_negativos_palavras.csv")


if __name__ == "__main__":
    main()