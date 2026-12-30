"""
Method 1: Traditional Machine Learning Baseline (TREC-6).

Reads cached TREC-6 splits and label mapping from `data/`, trains a
scikit-learn Pipeline (word + character n-gram TF-IDF FeatureUnion + LinearSVC),
and exports fine-grained test predictions and timing metadata to `results/`
for downstream consumption by `src/evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# Repository paths relative to this script (lab_1/src/m1_traditional_ml.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

TEXT_CANDIDATES = ("text", "sentence", "question")
LABEL_CANDIDATES = ("coarse_label", "label", "label_id")


def load_label_mapping(data_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    """Load label mapping from `metadata.json` (fallback to `label2id.json`)."""
    metadata_path = data_dir / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file_obj:
            meta = json.load(file_obj)
        coarse_labels: list[str] = meta["label_maps"]["coarse_label"]
        label2id = {str(label): idx for idx, label in enumerate(coarse_labels)}
    else:
        mapping_path = data_dir / "label2id.json"
        if not mapping_path.exists():
            raise FileNotFoundError(
                f"Expected {metadata_path} or {mapping_path} in {data_dir}."
            )
        with mapping_path.open("r", encoding="utf-8") as file_obj:
            raw_map: dict[str, int] = json.load(file_obj)
        label2id = {str(k): int(v) for k, v in raw_map.items()}

    id2label = {v: k for k, v in label2id.items()}
    return label2id, id2label


def _read_split_file(split_path: Path) -> pd.DataFrame:
    """Read a single tabular split file based on its suffix."""
    suffix = split_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(split_path)
    if suffix == ".csv":
        return pd.read_csv(split_path)
    if suffix == ".jsonl":
        return pd.read_json(split_path, lines=True)
    if suffix == ".json":
        return pd.read_json(split_path)
    raise ValueError(f"Unsupported split file format: {split_path}")


def _extract_columns(
    df: pd.DataFrame,
    label2id: dict[str, int],
) -> tuple[list[str], list[int]]:
    """Identify text and label columns and encode string labels via `label2id`."""
    text_col = next((c for c in TEXT_CANDIDATES if c in df.columns), None)
    label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)

    if text_col is None or label_col is None:
        raise KeyError(
            f"Could not find text/label columns in {list(df.columns)}. "
            f"Expected text in {TEXT_CANDIDATES} and label in {LABEL_CANDIDATES}."
        )

    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col]

    if pd.api.types.is_integer_dtype(raw_labels):
        labels = raw_labels.astype(int).tolist()
    else:
        labels = [label2id[str(lbl)] for lbl in raw_labels]

    return texts, labels


def load_trec6_split(
    data_dir: Path,
    split_name: str,
    label2id: dict[str, int],
) -> tuple[list[str], list[int]]:
    """Load a cached TREC-6 split (`train`, `validation`/`val`, or `test`)."""
    aliases = (
        ("validation", "val") if split_name == "validation" else (split_name,)
    )
    extensions = (".parquet", ".csv", ".jsonl", ".json")

    for alias in aliases:
        for ext in extensions:
            candidate = data_dir / f"{alias}{ext}"
            if candidate.exists():
                split_df = _read_split_file(candidate)
                return _extract_columns(split_df, label2id)

    raise FileNotFoundError(
        f"No cached file found for split '{split_name}' in {data_dir}. "
        f"Checked aliases {aliases} with extensions {extensions}."
    )


def create_traditional_ml_baseline(
    preprocessing: bool = False,
    calibrate: bool = False,
    cv: int = 5,
) -> Pipeline:
    """Build the Method 1 TF-IDF (Word + Char) + LinearSVC pipeline."""
    base_classifier = LinearSVC(
        C=1.0,
        class_weight="balanced",
        dual="auto",
        max_iter=5000,
        random_state=42,
    )

    classifier = (
        CalibratedClassifierCV(base_classifier, method="sigmoid", cv=cv)
        if calibrate
        else base_classifier
    )

    feature_union = FeatureUnion([
        (
            "word_ngrams",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        (
            "char_ngrams",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=50000,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
    ])

    steps: list[tuple[str, object]] = [("feature_extraction", feature_union)]
    if preprocessing:
        steps.append(("scaler", StandardScaler(with_mean=False)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def build_predictions_df(
    x_test: list[str],
    y_test: list[int],
    y_pred: np.ndarray,
    scores: np.ndarray,
    id2label: dict[int, str],
    score_prefix: str,
) -> pd.DataFrame:
    """Construct a fine-grained per-sample predictions DataFrame."""
    pred_df = pd.DataFrame({
        "sample_id": np.arange(len(x_test)),
        "text": x_test,
        "y_true_id": y_test,
        "y_true": [id2label[int(idx)] for idx in y_test],
        "y_pred_id": y_pred.astype(int),
        "y_pred": [id2label[int(idx)] for idx in y_pred],
        "is_correct": np.asarray(y_test) == y_pred,
    })

    num_classes = len(id2label)
    if scores.ndim == 2 and scores.shape[1] == num_classes:
        for class_id in range(num_classes):
            class_name = id2label[class_id]
            pred_df[f"{score_prefix}_{class_name}"] = scores[:, class_id]
    elif scores.ndim == 1:
        pred_df[f"{score_prefix}_binary"] = scores

    return pred_df


def run_baseline(
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    preprocessing: bool = False,
    calibrate: bool = False,
    cv: int = 5,
    use_val_for_training: bool = False,
) -> tuple[Pipeline, dict[str, object]]:
    """Train Method 1 on TREC-6 and export fine-grained results for evaluation."""
    results_dir.mkdir(parents=True, exist_ok=True)
    label2id, id2label = load_label_mapping(data_dir)

    x_train, y_train = load_trec6_split(data_dir, "train", label2id)
    x_val, y_val = load_trec6_split(data_dir, "validation", label2id)
    x_test, y_test = load_trec6_split(data_dir, "test", label2id)

    if use_val_for_training:
        x_fit = x_train + x_val
        y_fit = y_train + y_val
    else:
        x_fit = x_train
        y_fit = y_train

    model_pipeline = create_traditional_ml_baseline(
        preprocessing=preprocessing,
        calibrate=calibrate,
        cv=cv,
    )

    # 1. Measure training / setup time
    t_train_start = time.perf_counter()
    model_pipeline.fit(x_fit, y_fit)
    train_time_s = time.perf_counter() - t_train_start

    # 2. Measure inference latency on the held-out test split
    t_inf_start = time.perf_counter()
    y_pred = model_pipeline.predict(x_test)
    inference_total_s = time.perf_counter() - t_inf_start
    inference_latency_ms = (inference_total_s / len(x_test)) * 1000.0

    # Collect per-class probabilities (if calibrated) or SVM decision margins
    if calibrate:
        scores = model_pipeline.predict_proba(x_test)
        score_prefix = "prob"
    else:
        scores = model_pipeline.decision_function(x_test)
        score_prefix = "score"

    # 3. Compute metrics
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    # 4. Save fine-grained predictions CSV
    predictions_df = build_predictions_df(
        x_test=x_test,
        y_test=y_test,
        y_pred=y_pred,
        scores=scores,
        id2label=id2label,
        score_prefix=score_prefix,
    )
    preds_path = results_dir / "m1_traditional_ml_predictions.csv"
    predictions_df.to_csv(preds_path, index=False)

    # 5. Save run metadata JSON
    label_ids = sorted(id2label)
    target_names = [id2label[i] for i in label_ids]
    metadata: dict[str, object] = {
        "method": "M1_Traditional_ML_Baseline",
        "model": (
            "TfidfFeatureUnion + CalibratedLinearSVC"
            if calibrate
            else "TfidfFeatureUnion + LinearSVC"
        ),
        "preprocessing": preprocessing,
        "calibrated": calibrate,
        "cv_folds": cv if calibrate else None,
        "used_val_for_training": use_val_for_training,
        "n_train": len(x_fit),
        "n_val": len(x_val),
        "n_test": len(x_test),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "train_time_s": round(train_time_s, 4),
        "inference_total_s": round(inference_total_s, 4),
        "inference_latency_ms_per_sample": round(inference_latency_ms, 4),
        "labels": target_names,
        "predictions_file": preds_path.name,
    }
    meta_path = results_dir / "m1_traditional_ml_meta.json"
    with meta_path.open("w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, indent=2)

    # 6. Print evaluation summary
    print(
        f"[M1] model={metadata['model']} | n_test={len(x_test)} | "
        f"acc={accuracy:.4f} | macro_f1={macro_f1:.4f} | "
        f"train={train_time_s:.4f}s | latency={inference_latency_ms:.4f} ms/sample"
    )
    print(
        classification_report(
            y_test,
            y_pred,
            labels=label_ids,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )
    print(f"[M1] Saved predictions -> {preds_path}")
    print(f"[M1] Saved metadata    -> {meta_path}")
    return model_pipeline, metadata


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Method 1 (TF-IDF + LinearSVC) on TREC-6."
    )
    ap.add_argument(
        "--preprocessing",
        action="store_true",
        help="Add StandardScaler(with_mean=False) before the classifier.",
    )
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="Wrap LinearSVC with CalibratedClassifierCV to output probabilities.",
    )
    ap.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of CV folds when --calibrate is enabled.",
    )
    ap.add_argument(
        "--use-val-for-training",
        action="store_true",
        help="Fit on train + validation splits instead of train only.",
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline(
        preprocessing=args.preprocessing,
        calibrate=args.calibrate,
        cv=args.cv,
        use_val_for_training=args.use_val_for_training,
    )