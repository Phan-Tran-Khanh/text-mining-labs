"""
Unified Evaluation & Synthesis Script for TREC-6 (lab_1/src/evaluate.py).

Auto-discovers all standardized `<method_id>_meta.json` and
`<method_id>_predictions.csv` artifacts in `lab_1/results/`, verifies schema
integrity, computes comparative metrics, statistical significance (McNemar),
top confusion pairs, and universally hard samples, and exports:
  - benchmark_summary.csv
  - per_class_f1.csv
  - confusion_matrices.png
  - metrics_comparison.png
  - evaluation_synthesis.json  (structured for LLM report synthesis)
  - evaluation_synthesis.md    (compact Markdown digest for LLM prompts)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]

EXPECTED_METHOD_ORDER = [
    "m1_traditional_ml",
    "m2_local_llm_api",
    "m3_gliclass_zeroshot",
    "m3_setfit_fewshot",
    "m4_deberta_v3_small",
    "m4_qwen25_05b_lora",
]

REQUIRED_PRED_COLS = {
    "sample_id",
    "text",
    "y_true_id",
    "y_true",
    "y_pred_id",
    "y_pred",
    "is_correct",
}


def discover_methods(results_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find all (<method_id>, meta_path, preds_path) pairs in results_dir."""
    found: dict[str, tuple[Path, Path]] = {}
    for meta_path in sorted(results_dir.glob("*_meta.json")):
        method_id = meta_path.name.removesuffix("_meta.json")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Skipping unreadable metadata {meta_path.name}: {exc}")
            continue

        preds_name = meta.get("predictions_file", f"{method_id}_predictions.csv")
        preds_path = results_dir / preds_name
        if not preds_path.exists():
            print(f"[WARN] Missing predictions file for {method_id}: {preds_path}")
            continue
        found[method_id] = (meta_path, preds_path)

    # Sort by canonical order first, then alphabetically for any extra runs
    ordered_ids = [m for m in EXPECTED_METHOD_ORDER if m in found]
    extra_ids = sorted(m for m in found if m not in EXPECTED_METHOD_ORDER)
    return [(m, found[m][0], found[m][1]) for m in ordered_ids + extra_ids]


def mcnemar_exact_or_chi2(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """Compute McNemar's test (with continuity correction) between two boolean arrays."""
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b_only_a_correct": b, "c_only_b_correct": c, "chi2": 0.0, "p_value": 1.0, "significant_0_05": False}

    chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) > 0 else 0.0
    # Survival function for chi-square with df=1 equals erfc(sqrt(x/2))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b_only_a_correct": b,
        "c_only_b_correct": c,
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_val), 6),
        "significant_0_05": bool(p_val < 0.05),
    }


def extract_top_confusions(
    df: pd.DataFrame, top_k: int = 5
) -> list[dict[str, Any]]:
    """Return the most frequent (y_true -> y_pred) error pairs."""
    errors = df[df["y_true"] != df["y_pred"]]
    counts = Counter(zip(errors["y_true"].astype(str), errors["y_pred"].astype(str)))
    return [
        {"true": t, "pred": p, "count": int(c)}
        for (t, p), c in counts.most_common(top_k)
    ]


def plot_confusion_matrices(
    method_data: dict[str, dict[str, Any]],
    labels: list[str],
    output_path: Path,
) -> None:
    """Save side-by-side confusion matrices grid."""
    n = len(method_data)
    if n == 0:
        return
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), squeeze=False)

    label_ids = list(range(len(labels)))
    for idx, (method_id, info) in enumerate(method_data.items()):
        ax = axes[idx // cols][idx % cols]
        df = info["df"]
        cm = confusion_matrix(
            df["y_true_id"].astype(int),
            df["y_pred_id"].astype(int),
            labels=label_ids,
        )
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        m = info["summary"]
        ax.set_title(
            f"{method_id}\nAcc={m['accuracy']:.3f} | Macro-F1={m['macro_f1']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    # Hide unused subplots
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save 2-panel comparison: (1) Accuracy vs Macro-F1, (2) Accuracy vs Latency."""
    if summary_df.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Grouped bar chart (Accuracy & Macro-F1)
    x = np.arange(len(summary_df))
    w = 0.36
    ax1.bar(x - w / 2, summary_df["accuracy"], width=w, label="Accuracy", color="#2b5c8f")
    ax1.bar(x + w / 2, summary_df["macro_f1"], width=w, label="Macro-F1", color="#4e9a6f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(summary_df["method_id"], rotation=25, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Classification Performance (TREC-6 Test)")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Accuracy vs Log Latency scatter
    lat = summary_df["inference_latency_ms_per_sample"].clip(lower=1e-3)
    ax2.scatter(lat, summary_df["accuracy"], s=110, color="#c0504d", zorder=3)
    ax2.set_xscale("log")
    for _, row in summary_df.iterrows():
        ax2.annotate(
            row["method_id"],
            (max(row["inference_latency_ms_per_sample"], 1e-3), row["accuracy"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax2.set_xlabel("Inference Latency (ms/sample, log scale)")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy vs. Latency Trade-off")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def load_optional_context(project_root: Path) -> dict[str, Any]:
    """Load optional dataset and training provenance files if present."""
    context: dict[str, Any] = {}

    data_meta = project_root / "data" / "metadata.json"
    if data_meta.exists():
        try:
            context["dataset_metadata"] = json.loads(data_meta.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not read {data_meta}: {exc}")

    deberta_train_info = project_root / "deberta-v3-finetuned" / "train_info.json"
    if deberta_train_info.exists():
        try:
            context["m4_deberta_train_info"] = json.loads(
                deberta_train_info.read_text(encoding="utf-8")
            )
        except Exception as exc:
            print(f"[WARN] Could not read {deberta_train_info}: {exc}")

    return context

def build_markdown_digest(synthesis: dict[str, Any]) -> str:
    """Render a compact, LLM-friendly Markdown synthesis document."""
    lines: list[str] = [
        "# TREC-6 Evaluation Synthesis",
        "",
        f"- **Methods evaluated:** {synthesis['num_methods']}",
        f"- **Test samples:** {synthesis['n_test']}",
        f"- **Best Accuracy:** `{synthesis['highlights']['best_accuracy']['method_id']}` ({synthesis['highlights']['best_accuracy']['value']:.4f})",
        f"- **Best Macro-F1:** `{synthesis['highlights']['best_macro_f1']['method_id']}` ({synthesis['highlights']['best_macro_f1']['value']:.4f})",
        f"- **Fastest Inference:** `{synthesis['highlights']['fastest_inference']['method_id']}` ({synthesis['highlights']['fastest_inference']['ms_per_sample']:.3f} ms/sample)",
        "",
        "## 1. Consolidated Benchmark Table",
        "",
        "| Method ID | Model | Accuracy | Macro-F1 | Weighted-F1 | Setup/Train (s) | Latency (ms/sample) | Invalid |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in synthesis["benchmark_table"]:
        lines.append(
            f"| `{r['method_id']}` | `{r['model']}` | {r['accuracy']:.4f} | "
            f"{r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['train_time_s']:.2f} | "
            f"{r['inference_latency_ms_per_sample']:.3f} | {r['invalid_count']} |"
        )

    lines.extend([
        "",
        "## 2. Per-Class F1 Comparison",
        "",
        "| Class | " + " | ".join(f"`{m}`" for m in synthesis["method_order"]) + " | Best |",
        "| :--- | " + " | ".join("---:" for _ in synthesis["method_order"]) + " | :--- |",
    ])
    for lbl, row in synthesis["per_class_f1"].items():
        vals = " | ".join(f"{row['scores'][m]:.4f}" for m in synthesis["method_order"])
        lines.append(f"| **{lbl}** | {vals} | `{row['best_method']}` |")

    lines.extend(["", "## 3. Top Cross-Class Confusions per Method", ""])
    for m_id, confs in synthesis["top_confusions"].items():
        if not confs:
            lines.append(f"- **`{m_id}`**: No errors.")
        else:
            joined = ", ".join(f"{c['true']}→{c['pred']} ({c['count']})" for c in confs)
            lines.append(f"- **`{m_id}`**: {joined}")

    if synthesis["pairwise_mcnemar"]:
        lines.extend([
            "",
            "## 4. Pairwise Significance (McNemar Test, alpha=0.05)",
            "",
            "| Method A | Method B | A only correct | B only correct | p-value | Significant |",
            "| :--- | :--- | ---: | ---: | ---: | :---: |",
        ])
        for p in synthesis["pairwise_mcnemar"]:
            sig = "Yes" if p["significant_0_05"] else "No"
            lines.append(
                f"| `{p['method_a']}` | `{p['method_b']}` | "
                f"{p['b_only_a_correct']} | {p['c_only_b_correct']} | "
                f"{p['p_value']:.5f} | {sig} |"
            )

    if synthesis["universally_missed_samples"]:
        lines.extend([
            "",
            f"## 5. Hardest Samples (Missed by All {synthesis['num_methods']} Methods, showing up to 15)",
            "",
            "| Sample ID | True | Predictions | Question |",
            "| ---: | :--- | :--- | :--- |",
        ])
        for s in synthesis["universally_missed_samples"][:15]:
            preds = ", ".join(f"{k}:{v}" for k, v in s["predictions"].items())
            text = s["text"].replace("|", "\\|")
            lines.append(f"| {s['sample_id']} | `{s['y_true']}` | {preds} | {text} |")

    return "\n".join(lines) + "\n"


def evaluate_all(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    discovered = discover_methods(results_dir)
    if not discovered:
        raise FileNotFoundError(
            f"No `<method_id>_meta.json` + predictions CSV pairs found in {results_dir}"
        )

    labels = list(DEFAULT_LABELS)
    method_data: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    per_class_f1_records: dict[str, dict[str, float]] = {}

    for method_id, meta_path, preds_path in discovered:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        df = pd.read_csv(preds_path)

        missing_cols = REQUIRED_PRED_COLS - set(df.columns)
        if missing_cols:
            print(f"[WARN] Skipping {method_id}: missing columns {sorted(missing_cols)}")
            continue

        if "labels" in meta and isinstance(meta["labels"], list) and meta["labels"]:
            labels = meta["labels"]

        df = df.sort_values("sample_id").reset_index(drop=True)
        y_true_id = df["y_true_id"].astype(int).to_numpy()
        y_pred_id = df["y_pred_id"].astype(int).to_numpy()
        label_ids = list(range(len(labels)))

        acc = float(accuracy_score(y_true_id, y_pred_id))
        macro_f1 = float(f1_score(y_true_id, y_pred_id, labels=label_ids, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true_id, y_pred_id, labels=label_ids, average="weighted", zero_division=0))
        invalid_count = int((y_pred_id == -1).sum())

        _, _, f1_per_cls, support = precision_recall_fscore_support(
            y_true_id, y_pred_id, labels=label_ids, zero_division=0
        )
        per_class_f1_records[method_id] = {
            lbl: round(float(f1_per_cls[i]), 4) for i, lbl in enumerate(labels)
        }

        summary = {
            "method_id": method_id,
            "method": meta.get("method", method_id),
            "model": meta.get("model", "unknown"),
            "n_train": int(meta.get("n_train", 0)),
            "n_val": int(meta.get("n_val", 0)),
            "n_test": int(len(df)),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "train_time_s": round(float(meta.get("train_time_s", 0.0)), 4),
            "inference_total_s": round(float(meta.get("inference_total_s", 0.0)), 4),
            "inference_latency_ms_per_sample": round(
                float(meta.get("inference_latency_ms_per_sample", 0.0)), 4
            ),
            "throughput_samples_per_s": round(
                len(df) / max(float(meta.get("inference_total_s", 0.0)), 1e-9), 2
            ),
            "invalid_count": invalid_count,
            "parse_failures": int(meta.get("parse_failures", invalid_count)),
        }
        summary_rows.append(summary)
        method_data[method_id] = {
            "meta": meta,
            "df": df,
            "summary": summary,
            "support": {labels[i]: int(support[i]) for i in range(len(labels))},
        }

    if not summary_rows:
        raise RuntimeError("No valid method outputs passed schema validation.")

    # 1. Save benchmark_summary.csv
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = results_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # 2. Save per_class_f1.csv
    per_class_df = pd.DataFrame(per_class_f1_records)
    per_class_df.index.name = "class"
    per_class_csv_path = results_dir / "per_class_f1.csv"
    per_class_df.to_csv(per_class_csv_path)

    # 3. Generate plots
    cm_path = results_dir / "confusion_matrices.png"
    plot_confusion_matrices(method_data, labels, cm_path)

    comp_path = results_dir / "metrics_comparison.png"
    plot_metrics_comparison(summary_df, comp_path)

    # 4. Pairwise McNemar significance tests
    method_ids = list(method_data.keys())
    pairwise_mcnemar: list[dict[str, Any]] = []
    for m_a, m_b in combinations(method_ids, 2):
        df_a = method_data[m_a]["df"]
        df_b = method_data[m_b]["df"]
        if len(df_a) == len(df_b) and (df_a["sample_id"].values == df_b["sample_id"].values).all():
            res = mcnemar_exact_or_chi2(
                df_a["is_correct"].astype(bool).to_numpy(),
                df_b["is_correct"].astype(bool).to_numpy(),
            )
            pairwise_mcnemar.append({"method_a": m_a, "method_b": m_b, **res})

    # 5. Top confusions per method
    top_confusions = {
        m_id: extract_top_confusions(info["df"], top_k=5)
        for m_id, info in method_data.items()
    }

    # 6. Universally missed hard examples (when all methods share the same test split)
    universally_missed: list[dict[str, Any]] = []
    first_df = method_data[method_ids[0]]["df"]
    aligned = all(
        len(method_data[m]["df"]) == len(first_df)
        and (method_data[m]["df"]["sample_id"].values == first_df["sample_id"].values).all()
        for m in method_ids
    )
    if aligned:
        all_wrong = np.ones(len(first_df), dtype=bool)
        for m in method_ids:
            all_wrong &= ~method_data[m]["df"]["is_correct"].astype(bool).to_numpy()
        for idx in np.where(all_wrong)[0]:
            universally_missed.append({
                "sample_id": int(first_df.iloc[idx]["sample_id"]),
                "y_true": str(first_df.iloc[idx]["y_true"]),
                "text": str(first_df.iloc[idx]["text"]),
                "predictions": {
                    m: str(method_data[m]["df"].iloc[idx]["y_pred"]) for m in method_ids
                },
            })

    # 7. Per-class winners
    per_class_summary: dict[str, Any] = {}
    for lbl in labels:
        scores = {m: per_class_f1_records[m][lbl] for m in method_ids}
        best_m = max(scores, key=lambda k: scores[k])
        per_class_summary[lbl] = {"scores": scores, "best_method": best_m, "best_f1": scores[best_m]}

    best_acc_row = summary_df.loc[summary_df["accuracy"].idxmax()]
    best_f1_row = summary_df.loc[summary_df["macro_f1"].idxmax()]
    fastest_row = summary_df.loc[summary_df["inference_latency_ms_per_sample"].idxmin()]

    synthesis: dict[str, Any] = {
        "num_methods": len(method_ids),
        "method_order": method_ids,
        "labels": labels,
        "n_test": int(len(first_df)),
        "highlights": {
            "best_accuracy": {
                "method_id": str(best_acc_row["method_id"]),
                "value": float(best_acc_row["accuracy"]),
            },
            "best_macro_f1": {
                "method_id": str(best_f1_row["method_id"]),
                "value": float(best_f1_row["macro_f1"]),
            },
            "fastest_inference": {
                "method_id": str(fastest_row["method_id"]),
                "ms_per_sample": float(fastest_row["inference_latency_ms_per_sample"]),
            },
        },
        "benchmark_table": summary_rows,
        "per_class_f1": per_class_summary,
        "top_confusions": top_confusions,
        "pairwise_mcnemar": pairwise_mcnemar,
        "universally_missed_count": len(universally_missed),
        "universally_missed_samples": universally_missed[:30],
        "context": load_optional_context(PROJECT_ROOT)
    }

    synth_json_path = results_dir / "evaluation_synthesis.json"
    synth_json_path.write_text(json.dumps(synthesis, indent=2), encoding="utf-8")

    synth_md_path = results_dir / "evaluation_synthesis.md"
    synth_md_path.write_text(build_markdown_digest(synthesis), encoding="utf-8")

    print(f"[EVAL] Evaluated {len(method_ids)} method(s): {', '.join(method_ids)}")
    print(f"  -> {summary_csv_path}")
    print(f"  -> {per_class_csv_path}")
    print(f"  -> {cm_path}")
    print(f"  -> {comp_path}")
    print(f"  -> {synth_json_path}")
    print(f"  -> {synth_md_path}")
    return synthesis


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified TREC-6 evaluation and synthesis.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_all(results_dir=args.results_dir)