import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = LAB_DIR / "data"
RESULTS_DIR = LAB_DIR / "results"
DEFAULT_BASE_MODEL_DIR = LAB_DIR / "deberta-v3"
DEFAULT_FINETUNED_DIR = LAB_DIR / "deberta-v3-finetuned"

METHOD_ID = "m4_deberta_v3_small"
METHOD_NAME = "M4_DeBERTa_v3_Small"
MODEL_NAME = "microsoft/deberta-v3-small"
DEFAULT_LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]


def load_label_maps(data_dir: Path) -> tuple[dict[str, int], dict[int, str], list[str]]:
    """Load coarse_label mapping from data/metadata.json."""
    meta_path = data_dir / "metadata.json"
    labels = DEFAULT_LABELS
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "label_maps" in meta and "coarse_label" in meta["label_maps"]:
            labels = list(meta["label_maps"]["coarse_label"])
        elif "label2id" in meta:
            label2id = {k: int(v) for k, v in meta["label2id"].items()}
            id2label = {v: k for k, v in label2id.items()}
            ordered = [id2label[i] for i in sorted(id2label.keys())]
            return label2id, id2label, ordered

    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}
    return label2id, id2label, labels


def build_hf_dataset(df: pd.DataFrame, label2id: dict[str, int]) -> Dataset:
    """Convert a TREC-6 DataFrame into a Hugging Face Dataset with integer labels."""
    data = {
        "text": df["text"].astype(str).tolist(),
        "label": [label2id[str(lbl)] for lbl in df["coarse_label"]],
    }
    return Dataset.from_dict(data)


def tokenize_dataset(ds: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
    )


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def save_train_info(output_dir: Path, info: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_train_info(model_dir: Path) -> dict:
    info_path = model_dir / "train_info.json"
    if info_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))
    return {}


def print_evaluation_report(
    y_true_id: list[int],
    y_pred_id: list[int],
    labels: list[str],
    meta: dict,
) -> None:
    label_ids = list(range(len(labels)))
    cm = confusion_matrix(y_true_id, y_pred_id, labels=label_ids)

    print(
        f"\n[{METHOD_ID}] Acc={meta['accuracy']:.4f} | Macro-F1={meta['macro_f1']:.4f} | "
        f"Train={meta['train_time_s']:.2f}s | "
        f"Inference={meta['inference_total_s']:.3f}s "
        f"({meta['inference_latency_ms_per_sample']:.3f} ms/sample)"
    )
    print("\nClassification Report:")
    print(
        classification_report(
            y_true_id,
            y_pred_id,
            labels=label_ids,
            target_names=labels,
            digits=4,
            zero_division=0,
        )
    )
    print("Confusion Matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df.to_string())


def run_finetune(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    label2id, id2label, ordered_labels = load_label_maps(args.data_dir)

    train_df = pd.read_parquet(args.data_dir / "train.parquet").reset_index(drop=True)
    val_df = pd.read_parquet(args.data_dir / "validation.parquet").reset_index(drop=True)

    model_source = str(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=len(ordered_labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = tokenize_dataset(build_hf_dataset(train_df, label2id), tokenizer, args.max_length)
    val_ds = tokenize_dataset(build_hf_dataset(val_df, label2id), tokenizer, args.max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_cuda = torch.cuda.is_available() and not args.cpu
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_ratio,
        logging_strategy="steps",
        logging_steps=25,
        disable_tqdm=False,
        seed=args.seed,
        fp16=use_fp16,
        bf16=use_bf16,
        use_cpu=args.cpu,
        report_to="none",
        save_total_limit=1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    t_start = time.perf_counter()
    trainer.train()
    train_time_s = time.perf_counter() - t_start

    val_metrics = trainer.evaluate(val_ds)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    train_info = {
        "base_model": MODEL_NAME,
        "model_path": str(args.model_path),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_length": args.max_length,
        "seed": args.seed,
        "train_time_s": round(train_time_s, 4),
        "val_accuracy": round(float(val_metrics.get("eval_accuracy", 0.0)), 6),
        "val_macro_f1": round(float(val_metrics.get("eval_macro_f1", 0.0)), 6),
    }
    save_train_info(args.output_dir, train_info)

    print(
        f"[{METHOD_ID}:finetune] Done in {train_time_s:.2f}s | "
        f"Val Acc={train_info['val_accuracy']:.4f} | Val Macro-F1={train_info['val_macro_f1']:.4f}"
    )
    print(f"  -> Saved fine-tuned model to {args.output_dir}")


@torch.inference_mode()
def run_inference(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_path).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    label2id, id2label, ordered_labels = load_label_maps(args.data_dir)
    test_df = pd.read_parquet(args.data_dir / "test.parquet").reset_index(drop=True)

    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["coarse_label"].astype(str).tolist()
    y_true_id = [label2id[lbl] for lbl in y_true]

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    # Warm-up pass omitted from timed inference if only small batch, or run directly:
    all_probs: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf_start = time.perf_counter()

    total_batches = (len(texts) + args.eval_batch_size - 1) // args.eval_batch_size
    for batch_idx, start in enumerate(range(0, len(texts), args.eval_batch_size), start=1):
        batch_texts = texts[start : start + args.eval_batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        print(f"  [inference] batch {batch_idx}/{total_batches} ({min(start + args.eval_batch_size, len(texts))}/{len(texts)} samples)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_total_s = time.perf_counter() - t_inf_start

    probs_matrix = np.vstack(all_probs)
    y_pred_ids = np.argmax(probs_matrix, axis=-1).tolist()

    rows: list[dict] = []
    for idx, (text, true_id, true_lbl, pred_id, prob_row) in enumerate(
        zip(texts, y_true_id, y_true, y_pred_ids, probs_matrix)
    ):
        pred_lbl = id2label[int(pred_id)]
        row = {
            "sample_id": idx,
            "text": text,
            "y_true_id": true_id,
            "y_true": true_lbl,
            "y_pred_id": int(pred_id),
            "y_pred": pred_lbl,
            "is_correct": true_id == int(pred_id),
        }
        for cls_idx, lbl in enumerate(ordered_labels):
            row[f"prob_{lbl}"] = round(float(prob_row[cls_idx]), 6)
        rows.append(row)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    pred_filename = f"{METHOD_ID}_predictions.csv"
    meta_filename = f"{METHOD_ID}_meta.json"

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(args.results_dir / pred_filename, index=False)

    n_test = len(test_df)
    accuracy = float(accuracy_score(y_true_id, y_pred_ids))
    macro_f1 = float(f1_score(y_true_id, y_pred_ids, average="macro", zero_division=0))
    latency_ms = (inference_total_s / max(n_test, 1)) * 1000.0

    train_info = load_train_info(model_dir)
    meta = {
        "method": METHOD_NAME,
        "model": MODEL_NAME,
        "n_train": int(train_info.get("n_train", 0)),
        "n_val": int(train_info.get("n_val", 0)),
        "n_test": n_test,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "train_time_s": round(float(train_info.get("train_time_s", 0.0)), 4),
        "inference_total_s": round(inference_total_s, 4),
        "inference_latency_ms_per_sample": round(latency_ms, 4),
        "labels": ordered_labels,
        "predictions_file": pred_filename,
    }
    (args.results_dir / meta_filename).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print_evaluation_report(y_true_id, y_pred_ids, ordered_labels, meta)
    print(f"\n  -> {args.results_dir / pred_filename}")
    print(f"  -> {args.results_dir / meta_filename}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Method 4A: Fine-tune and evaluate microsoft/deberta-v3-small on TREC-6."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Mode 1: finetune
    ft = subparsers.add_parser("finetune", help="Fine-tune DeBERTa-v3-small on TREC-6.")
    ft.add_argument("--model-path", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    ft.add_argument("--output-dir", type=Path, default=DEFAULT_FINETUNED_DIR)
    ft.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ft.add_argument("--epochs", type=int, default=4)
    ft.add_argument("--batch-size", type=int, default=16)
    ft.add_argument("--eval-batch-size", type=int, default=32)
    ft.add_argument("--lr", type=float, default=2e-5)
    ft.add_argument("--weight-decay", type=float, default=0.01)
    ft.add_argument("--warmup-ratio", type=float, default=0.1)
    ft.add_argument("--max-length", type=int, default=128)
    ft.add_argument("--seed", type=int, default=42)
    ft.add_argument("--cpu", action="store_true", help="Force CPU execution.")

    # Mode 2: inference
    inf = subparsers.add_parser("inference", help="Run test-set inference and save results.")
    inf.add_argument("--model-path", type=Path, default=DEFAULT_FINETUNED_DIR)
    inf.add_argument("--data-dir", type=Path, default=DATA_DIR)
    inf.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    inf.add_argument("--eval-batch-size", type=int, default=32)
    inf.add_argument("--max-length", type=int, default=128)
    inf.add_argument("--cpu", action="store_true", help="Force CPU execution.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "finetune":
        run_finetune(args)
    elif args.mode == "inference":
        run_inference(args)


if __name__ == "__main__":
    main()