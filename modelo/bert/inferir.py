#!/usr/bin/env python3
"""
Executa inferência NER usando um modelo treinado com BERT/Transformers.

Melhorias desta versão:
- usa constantes no topo do arquivo
- quebra textos longos em chunks
- não corta chunks no meio de palavras
- não usa strip no chunk, preservando offsets corretos
- reconstrói o texto final da entidade com base no texto original
- expande os limites da entidade para pegar a palavra inteira
- junta entidades adjacentes quebradas
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from transformers import pipeline

# ==========================================
# CONFIGURAÇÕES
# ==========================================

MODEL_DIR = "modelo/bert/outputs/ner_bert_grid_search_multi_seed_V5_Best_Model/best_model"

TEXT = None
INPUT_FILE = "exemplo.txt"

OUTPUT_FILE = "modelo/bert/predicao/predicoes.json"

MAX_INPUT_CHARS = 15000
CHUNK_SIZE_CHARS = 500
CHUNK_OVERLAP_CHARS = 50
MAX_CHUNKS = 100

PRINT_FULL_JSON = False
PREVIEW_ENTITIES = 30
SAVE_FULL_TEXT = False

# -1 = CPU | 0 = GPU 0
DEVICE = -1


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

        # Se começar no meio de uma palavra, volta até o começo dela
        while start > 0 and start < text_len and is_word_char(text[start - 1]) and is_word_char(text[start]):
            start -= 1

        end = min(start + chunk_size, text_len)

        # Se terminar no meio de uma palavra, avança até o fim dela
        while end < text_len and end > 0 and is_word_char(text[end - 1]) and is_word_char(text[end]):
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

        # junta se forem do mesmo tipo e entre elas houver só espaço ou nada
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


def print_preview(entities, limit=30):
    print("\nEntidades encontradas:")
    if not entities:
        print("Nenhuma entidade encontrada.")
        return

    for i, ent in enumerate(entities[:limit], start=1):
        print(
            f"{i:>3}. "
            f"{ent.get('word', '').strip()} | "
            f"{ent.get('entity_group', '')} | "
            f"score={float(ent.get('score', 0.0)):.4f} | "
            f"{ent.get('start', '?')}:{ent.get('end', '?')}"
        )

    if len(entities) > limit:
        print(f"... e mais {len(entities) - limit} entidades.")


def main():
    if not TEXT and not INPUT_FILE:
        raise ValueError("Defina TEXT ou INPUT_FILE nas configurações.")

    if INPUT_FILE:
        text = Path(INPUT_FILE).read_text(encoding="utf-8")
    else:
        text = TEXT

    if len(text) > MAX_INPUT_CHARS:
        print(
            f"Texto muito grande ({len(text)} caracteres). "
            f"Cortando para os primeiros {MAX_INPUT_CHARS} caracteres."
        )
        text = text[:MAX_INPUT_CHARS]

    ner = pipeline(
        "token-classification",
        model=MODEL_DIR,
        tokenizer=MODEL_DIR,
        aggregation_strategy="simple",
        device=DEVICE,
    )

    chunks = split_text_into_chunks(
        text=text,
        chunk_size=CHUNK_SIZE_CHARS,
        overlap=CHUNK_OVERLAP_CHARS,
    )

    if len(chunks) > MAX_CHUNKS:
        print(
            f"Muitos chunks ({len(chunks)}). "
            f"Processando apenas os primeiros {MAX_CHUNKS}."
        )
        chunks = chunks[:MAX_CHUNKS]

    all_results = []

    for idx, (chunk_start, chunk_end, chunk_text) in enumerate(chunks, start=1):
        print(f"Processando chunk {idx}/{len(chunks)}...")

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

    output = {
        "entities": all_results,
        "chunks_processed": len(chunks),
        "text_preview": text[:1000],
    }

    if SAVE_FULL_TEXT:
        output["text"] = text

    output_json = json.dumps(output, ensure_ascii=False, indent=2)

    if PRINT_FULL_JSON:
        print(output_json)
    else:
        print_preview(all_results, PREVIEW_ENTITIES)

    if OUTPUT_FILE:
        output_path = Path(OUTPUT_FILE)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_json, encoding="utf-8")
        print(f"\nPredições salvas em: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()