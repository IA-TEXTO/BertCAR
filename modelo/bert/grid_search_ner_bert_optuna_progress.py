#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import optuna
import torch
from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as set_datasets_verbosity_error
from seqeval.metrics import classification_report
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from transformers.utils.logging import set_verbosity_error as set_transformers_verbosity_error

# ==========================================================
# AMBIENTE
# ==========================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ==========================================================
# CONFIGURAÇÕES FIXAS
# ==========================================================

TRAIN_FILE = "modelo/dataset/train.jsonl"
VALIDATION_FILE = "modelo/dataset/validation.jsonl"
TEST_FILE = "modelo/dataset/test.jsonl"

OUTPUT_DIR = "modelo/bert/outputs/ner_bert_optuna_sem_checkpoints"
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

MAX_LENGTH = 256
SEED = 123
FP16 = True
EVAL_BATCH_SIZE = 8
DATALOADER_NUM_WORKERS = 4
N_TRIALS = 30
LOGGING_STEPS = 10

# espaço de busca
MIN_LR = 8.5e-5
MAX_LR = 9.7e-5
MIN_WD = 0.1e-5
MAX_WD = 0.01
MIN_EPOCHS = 85
MAX_EPOCHS = 95

# early stopping do treino final
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_THRESHOLD = 0.0005

# variáveis globais preenchidas no main
LABELS: List[str] = []
LABEL2ID: Dict[str, int] = {}
ID2LABEL: Dict[int, str] = {}
CURRENT_TRIAL_NUMBER: int | None = None
TOTAL_TRIALS: int = N_TRIALS

set_transformers_verbosity_error()
set_datasets_verbosity_error()


class ProgressPrinterCallback(TrainerCallback):
    def __init__(self, label: str):
        self.label = label
        self.start_time = None

    def _trial_prefix(self) -> str:
        if CURRENT_TRIAL_NUMBER is None:
            return f"[{self.label}]"
        return f"[{self.label}] [trial {CURRENT_TRIAL_NUMBER + 1}/{TOTAL_TRIALS}]"

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        print("\n" + "#" * 90)
        print(f"{self._trial_prefix()} treino iniciado")
        print(f"epochs planejadas: {args.num_train_epochs}")
        print(f"batch de treino por device: {args.per_device_train_batch_size}")
        print(f"gradient_accumulation_steps: {args.gradient_accumulation_steps}")
        print(f"learning_rate: {args.learning_rate}")
        print(f"weight_decay: {args.weight_decay}")
        print(f"warmup_ratio: {args.warmup_ratio}")
        print("#" * 90)

    def on_epoch_begin(self, args, state, control, **kwargs):
        total_epochs = int(round(args.num_train_epochs)) if args.num_train_epochs else 0
        current_epoch = int(state.epoch) + 1 if state.epoch is not None else 1
        print(f"{self._trial_prefix()} época {current_epoch}/{total_epochs} iniciada")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        parts = [f"passo={state.global_step}"]
        if state.epoch is not None:
            parts.append(f"epoca={state.epoch:.2f}")
        for key in ("loss", "grad_norm", "learning_rate"):
            if key in logs:
                value = logs[key]
                if isinstance(value, float):
                    parts.append(f"{key}={value:.6f}")
                else:
                    parts.append(f"{key}={value}")
        print(f"{self._trial_prefix()} " + " | ".join(parts))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        parts = []
        for key in ("eval_loss", "eval_precision", "eval_recall", "eval_f1", "eval_accuracy"):
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.6f}")
        print(f"{self._trial_prefix()} avaliação -> " + " | ".join(parts))

    def on_train_end(self, args, state, control, **kwargs):
        elapsed = 0.0 if self.start_time is None else time.time() - self.start_time
        print(f"{self._trial_prefix()} treino encerrado em {elapsed:.1f}s")


class TrialTrackingTrainer(Trainer):
    def _report_to_hp_search(self, trial, step, metrics):
        global CURRENT_TRIAL_NUMBER
        if trial is not None and hasattr(trial, "number"):
            CURRENT_TRIAL_NUMBER = trial.number
        return super()._report_to_hp_search(trial, step, metrics)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def print_gpu_info() -> None:
    print("\n" + "=" * 80)
    print("DIAGNÓSTICO DE GPU")
    print("=" * 80)
    print("CUDA disponível:", torch.cuda.is_available())
    print("Quantidade de GPUs visíveis:", torch.cuda.device_count())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível.")

    torch.cuda.set_device(0)
    print("GPU atual:", torch.cuda.current_device())
    print("Nome da GPU:", torch.cuda.get_device_name(0))
    print("=" * 80)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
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

        try:
            import evaluate
            seqeval_metric = evaluate.load("seqeval")
            metrics = seqeval_metric.compute(
                predictions=true_predictions,
                references=true_labels,
            )
            return {
                "precision": metrics.get("overall_precision", 0.0),
                "recall": metrics.get("overall_recall", 0.0),
                "f1": metrics.get("overall_f1", 0.0),
                "accuracy": metrics.get("overall_accuracy", 0.0),
            }
        except Exception:
            from seqeval.metrics import accuracy_score, f1_score, precision_score, recall_score
            return {
                "precision": precision_score(true_labels, true_predictions),
                "recall": recall_score(true_labels, true_predictions),
                "f1": f1_score(true_labels, true_predictions),
                "accuracy": accuracy_score(true_labels, true_predictions),
            }

    return compute_metrics


def extract_main_metrics(metrics: Dict[str, Any], prefix: str) -> Dict[str, float]:
    return {
        "loss": float(metrics.get(f"{prefix}_loss", 0.0)),
        "precision": float(metrics.get(f"{prefix}_precision", 0.0)),
        "recall": float(metrics.get(f"{prefix}_recall", 0.0)),
        "f1": float(metrics.get(f"{prefix}_f1", 0.0)),
        "accuracy": float(metrics.get(f"{prefix}_accuracy", 0.0)),
    }


def print_pretty_metrics(title: str, metrics: Dict[str, float]) -> None:
    print()
    print("=" * 44)
    print(f"{title:^44}")
    print("=" * 44)
    print(f"{'Loss':<12}: {metrics['loss']:.4f}")
    print(f"{'Precision':<12}: {metrics['precision']:.4f}")
    print(f"{'Recall':<12}: {metrics['recall']:.4f}")
    print(f"{'F1-score':<12}: {metrics['f1']:.4f}")
    print(f"{'Accuracy':<12}: {metrics['accuracy']:.4f}")
    print("=" * 44)


def hp_space(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", MIN_LR, MAX_LR, log=True),
        "weight_decay": trial.suggest_float("weight_decay", MIN_WD, MAX_WD, log=True),
        "num_train_epochs": trial.suggest_int("num_train_epochs", MIN_EPOCHS, MAX_EPOCHS),
        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size", [4, 8]
        ),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.05),
        "gradient_accumulation_steps": trial.suggest_categorical(
            "gradient_accumulation_steps", [1, 2]
        ),  
    }


def compute_objective(metrics: Dict[str, float]) -> float:
    return metrics["eval_f1"]


def make_model():
    return AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


def evaluate_best_model_on_test(
    trainer: Trainer,
    tokenized_dataset,
    id2label: Dict[int, str],
    output_dir: Path,
) -> None:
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

    predictions_output = trainer.predict(tokenized_dataset["test"])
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

    report_text = classification_report(y_true, y_pred, digits=4)

    with open(output_dir / "metrics_best_model.json", "w", encoding="utf-8") as f:
        json.dump(
            {"validation": validation_metrics, "test": test_metrics},
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "classification_report_test.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print_pretty_metrics("MÉTRICAS DE VALIDAÇÃO", validation_metrics)
    print_pretty_metrics("MÉTRICAS DE TESTE", test_metrics)


def main() -> None:
    global LABELS, LABEL2ID, ID2LABEL, TOTAL_TRIALS, CURRENT_TRIAL_NUMBER

    set_seed(SEED)
    print_gpu_info()

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(TRAIN_FILE)
    validation_rows = load_jsonl(VALIDATION_FILE)
    test_rows = load_jsonl(TEST_FILE)

    LABELS = infer_labels(train_rows, validation_rows, test_rows)
    LABEL2ID = {label: i for i, label in enumerate(LABELS)}
    ID2LABEL = {i: label for i, label in enumerate(LABELS)}

    dataset = build_dataset(train_rows, validation_rows, test_rows)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenized_dataset = prepare_tokenized_dataset(dataset, tokenizer, LABEL2ID)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    compute_metrics = build_compute_metrics(ID2LABEL)

    print("\n" + "=" * 80)
    print("BUSCA DE HIPERPARÂMETROS")
    print("=" * 80)
    print(f"trials planejados: {N_TRIALS}")
    print(f"learning_rate: {MIN_LR} até {MAX_LR}")
    print(f"weight_decay: {MIN_WD} até {MAX_WD}")
    print(f"epochs: {MIN_EPOCHS} até {MAX_EPOCHS}")
    print("batch_size: [4, 8]")
    print("warmup_ratio: 0.0 até 0.05")
    print("gradient_accumulation_steps: [1, 2]")
    print("checkpoints dos trials: desativados")
    print("=" * 80)

    # ------------------------------------------------------
    # BUSCA: sem salvar checkpoints dos trials
    # ------------------------------------------------------
    base_args = TrainingArguments(
        output_dir=str(output_dir / "study_runs"),
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        report_to="none",
        seed=SEED,
        fp16=FP16,
        use_cpu=False,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=True,
        remove_unused_columns=True,
        disable_tqdm=False,
    )

    trainer = TrialTrackingTrainer(
        model_init=make_model,
        args=base_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        optimizers=(None, None),
        callbacks=[ProgressPrinterCallback(label="BUSCA")],
    )

    def custom_create_optimizer_and_scheduler(num_training_steps: int):
        trainer.optimizer = torch.optim.AdamW(
            trainer.model.parameters(),
            lr=trainer.args.learning_rate,
            weight_decay=trainer.args.weight_decay,
        )
        trainer.lr_scheduler = trainer.create_scheduler(
            num_training_steps=num_training_steps,
            optimizer=trainer.optimizer,
        )

    trainer.create_optimizer_and_scheduler = custom_create_optimizer_and_scheduler

    study_name = "ner_bert_search"
    storage_path = output_dir / "optuna_study.db"
    TOTAL_TRIALS = N_TRIALS

    best_run = trainer.hyperparameter_search(
        direction="maximize",
        backend="optuna",
        hp_space=hp_space,
        compute_objective=compute_objective,
        n_trials=N_TRIALS,
        study_name=study_name,
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=4,
            n_warmup_steps=0,
            interval_steps=1,
        ),
    )

    best_params = best_run.hyperparameters
    print("\nMelhor trial encontrado:")
    print(best_run)

    with open(output_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, ensure_ascii=False, indent=2)

    study = optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{storage_path}",
    )

    trials_summary = []
    for t in study.trials:
        trials_summary.append(
            {
                "number": t.number,
                "state": str(t.state),
                "value": t.value,
                "params": t.params,
            }
        )

    with open(output_dir / "optuna_trials.json", "w", encoding="utf-8") as f:
        json.dump(trials_summary, f, ensure_ascii=False, indent=2)

    clear_memory()
    CURRENT_TRIAL_NUMBER = None

    # ------------------------------------------------------
    # TREINO FINAL: salvar só o necessário
    # ------------------------------------------------------
    final_train_dir = output_dir / "_final_training_tmp"
    final_model_dir = output_dir / "best_model"

    if final_train_dir.exists():
        shutil.rmtree(final_train_dir, ignore_errors=True)

    final_args = TrainingArguments(
        output_dir=str(final_train_dir),
        learning_rate=best_params["learning_rate"],
        weight_decay=best_params["weight_decay"],
        num_train_epochs=best_params["num_train_epochs"],
        per_device_train_batch_size=best_params["per_device_train_batch_size"],
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=best_params["gradient_accumulation_steps"],
        warmup_ratio=best_params["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        report_to="none",
        seed=SEED,
        fp16=FP16,
        use_cpu=False,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=True,
        remove_unused_columns=True,
        disable_tqdm=False,
    )

    final_model = make_model()

    final_trainer = TrialTrackingTrainer(
        model=final_model,
        args=final_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            ProgressPrinterCallback(label="MODELO FINAL"),
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            ),
        ],
    )

    def final_create_optimizer_and_scheduler(num_training_steps: int):
        final_trainer.optimizer = torch.optim.AdamW(
            final_trainer.model.parameters(),
            lr=final_trainer.args.learning_rate,
            weight_decay=final_trainer.args.weight_decay,
        )
        final_trainer.lr_scheduler = final_trainer.create_scheduler(
            num_training_steps=num_training_steps,
            optimizer=final_trainer.optimizer,
        )

    final_trainer.create_optimizer_and_scheduler = final_create_optimizer_and_scheduler

    final_trainer.train()

    # garante pasta limpa para exportar só o modelo final
    if final_model_dir.exists():
        shutil.rmtree(final_model_dir, ignore_errors=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    # com load_best_model_at_end=True, o melhor checkpoint já está carregado aqui
    final_trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    evaluate_best_model_on_test(
        trainer=final_trainer,
        tokenized_dataset=tokenized_dataset,
        id2label=ID2LABEL,
        output_dir=output_dir,
    )

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": LABELS,
                "label2id": LABEL2ID,
                "id2label": {str(k): v for k, v in ID2LABEL.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # remove checkpoints temporários para não encher o disco
    if final_train_dir.exists():
        shutil.rmtree(final_train_dir, ignore_errors=True)

    print("\nBusca concluída.")
    print("Nenhum checkpoint dos trials foi salvo.")
    print("No treino final, apenas o melhor modelo foi mantido.")
    print(f"Modelo final salvo em: {final_model_dir}")
    print(f"Melhores hiperparâmetros salvos em: {output_dir / 'best_hyperparameters.json'}")
    print(f"Resumo dos trials salvo em: {output_dir / 'optuna_trials.json'}")


if __name__ == "__main__":
    main()