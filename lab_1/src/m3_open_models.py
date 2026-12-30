import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = LAB_DIR / "data"
RESULTS_DIR = LAB_DIR / "results"
DEFAULT_MODEL_DIR = LAB_DIR / "gliclass-v3"

METHOD_ID = "m3_gliclass_zeroshot"
LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]


def load_label_maps(data_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    """Load label2id / id2label from data/metadata.json if present."""
    meta_path = data_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "label2id" in meta:
            label2id = {k: int(v) for k, v in meta["label2id"].items()}
            id2label = {v: k for k, v in label2id.items()}
            return label2id, id2label
    label2id = {lbl: idx for idx, lbl in enumerate(LABELS)}
    id2label = {idx: lbl for idx, lbl in enumerate(LABELS)}
    return label2id, id2label


def build_label_descriptions(df: pd.DataFrame, labels: list[str]) -> tuple[dict[str, str], list[str]]:
    """Map semantic descriptions -> canonical coarse label codes."""
    if "coarse_description" in df.columns and "coarse_label" in df.columns:
        pairs = df[["coarse_label", "coarse_description"]].drop_duplicates()
        desc_map = {str(r["coarse_label"]): str(r["coarse_description"]).strip() for _, r in pairs.iterrows()}
    else:
        desc_map = {lbl: lbl for lbl in labels}

    desc_to_label: dict[str, str] = {}
    candidate_descs: list[str] = []
    for lbl in labels:
        desc = desc_map.get(lbl, lbl) or lbl
        desc_to_label[desc] = lbl
        candidate_descs.append(desc)
    return desc_to_label, candidate_descs


def load_pipeline(model_path: str, device: str) -> ZeroShotClassificationPipeline:
    model = GLiClassModel.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
    return ZeroShotClassificationPipeline(
        model,
        tokenizer,
        classification_type="single-label",
        device=device,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method 3A: GLiClass-V3 zero-shot on TREC-6.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="Path to local GLiClass-V3 checkpoint directory.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_DIR / "test.parquet",
        help="Path to test.parquet.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--raw-labels",
        action="store_true",
        help="Use raw label codes instead of human-readable descriptions.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Local GLiClass-V3 model not found at: {model_path}")

    df = pd.read_parquet(args.data_path).reset_index(drop=True)
    label2id, id2label = load_label_maps(args.data_path.parent)
    ordered_labels = [id2label[i] for i in sorted(id2label.keys())]

    texts = df["text"].astype(str).tolist()
    y_true = df["coarse_label"].astype(str).tolist()
    y_true_id = [label2id[lbl] for lbl in y_true]

    if args.raw_labels:
        candidate_labels = ordered_labels
        desc_to_label = {lbl: lbl for lbl in ordered_labels}
    else:
        desc_to_label, candidate_labels = build_label_descriptions(df, ordered_labels)

    t_setup_start = time.perf_counter()
    pipeline = load_pipeline(str(model_path), device=args.device)
    train_time_s = time.perf_counter() - t_setup_start

    t_inf_start = time.perf_counter()
    raw_results = pipeline(
        texts,
        candidate_labels,
        batch_size=args.batch_size,
        threshold=0.0,
    )
    inference_total_s = time.perf_counter() - t_inf_start

    rows: list[dict] = []
    y_pred_ids: list[int] = []

    for idx, (text, true_id, true_lbl, preds) in enumerate(zip(texts, y_true_id, y_true, raw_results)):
        scores_by_label = {lbl: 0.0 for lbl in ordered_labels}
        for item in preds:
            canonical = desc_to_label.get(item["label"])
            if canonical in scores_by_label:
                scores_by_label[canonical] = float(item["score"])

        if preds:
            best_lbl = max(scores_by_label, key=lambda lbl: scores_by_label[lbl])
            pred_lbl = best_lbl
            pred_id = label2id[best_lbl]
        else:
            pred_lbl = "INVALID"
            pred_id = -1

        y_pred_ids.append(pred_id)

        row = {
            "sample_id": idx,
            "text": text,
            "y_true_id": true_id,
            "y_true": true_lbl,
            "y_pred_id": pred_id,
            "y_pred": pred_lbl,
            "is_correct": true_id == pred_id,
        }
        for lbl in ordered_labels:
            row[f"score_{lbl}"] = round(scores_by_label[lbl], 6)
        rows.append(row)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    pred_filename = f"{METHOD_ID}_predictions.csv"
    meta_filename = f"{METHOD_ID}_meta.json"

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(args.results_dir / pred_filename, index=False)

    n_test = len(df)
    accuracy = float(accuracy_score(y_true_id, y_pred_ids))
    macro_f1 = float(f1_score(y_true_id, y_pred_ids, average="macro", zero_division=0))
    latency_ms = (inference_total_s / max(n_test, 1)) * 1000.0

    meta = {
        "method": "M3_GLiClass_ZeroShot",
        "model": "knowledgator/gliclass-modern-base-v3.0",
        "n_train": 0,
        "n_val": 0,
        "n_test": n_test,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "train_time_s": round(train_time_s, 3),
        "inference_total_s": round(inference_total_s, 3),
        "inference_latency_ms_per_sample": round(latency_ms, 3),
        "labels": ordered_labels,
        "predictions_file": pred_filename,
    }
    (args.results_dir / meta_filename).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[{METHOD_ID}] Acc={meta['accuracy']:.4f} | Macro-F1={meta['macro_f1']:.4f} | "
        f"Setup={meta['train_time_s']:.2f}s | Latency={meta['inference_latency_ms_per_sample']:.2f} ms/sample"
    )
    print(f"  -> {args.results_dir / pred_filename}")
    print(f"  -> {args.results_dir / meta_filename}")


if __name__ == "__main__":
    main()