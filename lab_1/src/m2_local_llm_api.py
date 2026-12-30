"""
Method 2: Self-Hosted Local LLM API (OpenAI-Compatible Server) for TREC-6.

Reads the cached TREC-6 test split and label map from `data/`, queries an
OpenAI-compatible endpoint (e.g., Ollama /v1, vLLM, LM Studio, llama.cpp)
with structured output (Pydantic), and exports standardized predictions CSV
and metadata JSON to `results/` for downstream consumption by `src/evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

# Repository paths relative to this script (lab_1/src/m2_local_llm_api.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

LABELS = ("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM")
LABEL_DESC = {
    "ABBR": "abbreviation or expression abbreviated",
    "DESC": "description, definition, manner, or reason",
    "ENTY": "entity (animal, body, color, event, food, product, etc.)",
    "HUM": "human being (individual, group, title, or description)",
    "LOC": "location (city, country, mountain, state, or other)",
    "NUM": "numeric value (count, date, distance, money, speed, etc.)",
}

SYSTEM_PROMPT = (
    "You are a precise TREC-6 question classifier. "
    "Classify each question into exactly one coarse label:\n"
    + "\n".join(f"- {k}: {v}" for k, v in LABEL_DESC.items())
    + "\nRespond with only the predicted label."
)


class TrecClassification(BaseModel):
    label: Literal["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]


def load_label_mapping(data_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    """Load label mapping from `metadata.json` (fallback to `label2id.json`)."""
    meta_path = data_dir / "metadata.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        coarse_labels: list[str] = meta["label_maps"]["coarse_label"]
        label2id = {label: idx for idx, label in enumerate(coarse_labels)}
    else:
        mapping_path = data_dir / "label2id.json"
        if not mapping_path.exists():
            raise FileNotFoundError(
                f"Neither {meta_path} nor {mapping_path} was found."
            )
        with mapping_path.open("r", encoding="utf-8") as f:
            raw_map: dict[str, int] = json.load(f)
        label2id = {str(k): int(v) for k, v in raw_map.items()}

    id2label = {v: k for k, v in label2id.items()}
    return label2id, id2label


def load_test_split(
    data_dir: Path,
    label2id: dict[str, int],
) -> tuple[list[str], list[int]]:
    """Load cached TREC-6 test split from `test.parquet`."""
    test_path = data_dir / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Expected test split at {test_path}.")

    df = pd.read_parquet(test_path)
    texts = df["text"].astype(str).tolist()
    raw_labels = df["coarse_label"]

    if pd.api.types.is_integer_dtype(raw_labels):
        y_true = raw_labels.astype(int).tolist()
    else:
        y_true = [label2id[str(lbl)] for lbl in raw_labels]

    return texts, y_true


def extract_label_fallback(raw_text: str) -> tuple[str | None, bool]:
    """Extract a valid TREC-6 label from free-form text if structured parsing fails."""
    upper = raw_text.upper().strip()
    if upper in LABELS:
        return upper, False
    match = re.search(r"\b(ABBR|DESC|ENTY|HUM|LOC|NUM)\b", upper)
    if match:
        return match.group(1), False
    return None, True


def predict_single(
    client: OpenAI,
    model: str,
    text: str,
    use_structured_output: bool = True,
) -> tuple[str, str, bool, int, int, float]:
    """
    Call the OpenAI-compatible server for a single question.

    Returns:
        (pred_label, raw_output, parse_failed, prompt_tokens, completion_tokens, latency_ms)
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {text}"},
    ]

    t0 = time.perf_counter()
    prompt_tokens = 0
    completion_tokens = 0
    raw_output = ""
    pred_label: str | None = None
    parse_failed = False

    if use_structured_output:
        try:
            response = client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=TrecClassification,
                temperature=0.0,
            )
            if response.usage:
                prompt_tokens = response.usage.prompt_tokens or 0
                completion_tokens = response.usage.completion_tokens or 0
            parsed = response.choices[0].message.parsed
            raw_output = response.choices[0].message.content or ""
            if parsed is not None:
                pred_label = parsed.label
            else:
                pred_label, parse_failed = extract_label_fallback(raw_output)
        except Exception:
            # Fallback to standard chat completion for servers without beta parse support
            use_structured_output = False

    if not use_structured_output:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=16,
        )
        if response.usage:
            prompt_tokens = response.usage.prompt_tokens or 0
            completion_tokens = response.usage.completion_tokens or 0
        raw_output = (response.choices[0].message.content or "").strip()
        pred_label, parse_failed = extract_label_fallback(raw_output)

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Assign an explicit invalid marker if unparseable so accuracy penalizes failures honestly
    if pred_label is None:
        pred_label = "INVALID"
        parse_failed = True

    return pred_label, raw_output, parse_failed, prompt_tokens, completion_tokens, latency_ms


def run_m2_local_llm_api(
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
    model: str = "qwen2.5:1.5b",
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    limit: int | None = None,
    use_structured_output: bool = True,
    checkpoint_every: int = 25,
    verbose: bool = True,
) -> dict[str, object]:
    """Run Method 2 predictions on TREC-6 test split and save standardized outputs."""
    results_dir.mkdir(parents=True, exist_ok=True)
    preds_path = results_dir / "m2_local_llm_api_predictions.csv"
    meta_path = results_dir / "m2_local_llm_api_meta.json"

    label2id, id2label = load_label_mapping(data_dir)
    x_test, y_test = load_test_split(data_dir, label2id)

    if limit is not None:
        x_test = x_test[:limit]
        y_test = y_test[:limit]

    total = len(x_test)

    # 1. Measure setup / client initialization + warm-up ping
    if verbose:
        print(f"[M2] Warming up {model} at {base_url}...", flush=True)
    t_setup_start = time.perf_counter()
    client = OpenAI(base_url=base_url, api_key=api_key)
    # Warm-up call so first-token model load time is counted in setup, not inference latency
    predict_single(client, model, "What is the capital of France?", use_structured_output)
    train_time_s = time.perf_counter() - t_setup_start
    if verbose:
        print(f"[M2] Warm-up complete in {train_time_s:.2f}s. Starting inference on {total} samples...\n", flush=True)

    # 2. Run inference across the test split
    records: list[dict[str, object]] = []
    y_pred_ids: list[int] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    parse_failures = 0
    correct_count = 0

    t_inf_start = time.perf_counter()
    for idx, (text, true_id) in enumerate(zip(x_test, y_test)):
        pred_label, raw_out, failed, p_tok, c_tok, lat_ms = predict_single(
            client=client,
            model=model,
            text=text,
            use_structured_output=use_structured_output,
        )
        pred_id = label2id.get(pred_label, -1)
        is_correct = true_id == pred_id
        true_label = id2label[true_id]

        y_pred_ids.append(pred_id)
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok
        if failed:
            parse_failures += 1
        if is_correct:
            correct_count += 1

        records.append({
            "sample_id": idx,
            "text": text,
            "y_true_id": true_id,
            "y_true": true_label,
            "y_pred_id": pred_id,
            "y_pred": pred_label,
            "is_correct": is_correct,
            "raw_output": raw_out,
            "parse_failed": failed,
            "latency_ms": round(lat_ms, 4),
        })

        done = idx + 1
        if verbose:
            running_acc = correct_count / done
            status = "OK" if is_correct else ("FAIL" if failed else "ERR")
            short_text = text[:55].replace("\n", " ")
            print(
                f"[{done:>3}/{total}] {status:<4} | "
                f"true={true_label:<4} pred={pred_label:<7} | "
                f"acc={running_acc:.3f} | "
                f"fails={parse_failures:<2} | "
                f"{lat_ms:>6.1f}ms | {short_text}",
                flush=True,
            )

        if checkpoint_every > 0 and (done % checkpoint_every == 0 or done == total):
            pd.DataFrame(records).to_csv(preds_path, index=False)

    inference_total_s = time.perf_counter() - t_inf_start
    inference_latency_ms = (inference_total_s / max(total, 1)) * 1000.0

    # 3. Compute metrics (explicitly pass labels so INVALID predictions don't inflate macro-F1)
    y_true_arr = np.asarray(y_test, dtype=int)
    y_pred_arr = np.asarray(y_pred_ids, dtype=int)
    label_ids = sorted(id2label.keys())

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=label_ids, average="macro", zero_division=0)
    )

    # 4. Save final fine-grained predictions CSV
    predictions_df = pd.DataFrame(records)
    predictions_df.to_csv(preds_path, index=False)

    # 5. Save run metadata JSON
    metadata: dict[str, object] = {
        "method": "M2_Local_LLM_API",
        "model": model,
        "base_url": base_url,
        "structured_output": use_structured_output,
        "temperature": 0.0,
        "n_train": 0,
        "n_val": 0,
        "n_test": total,
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "train_time_s": round(train_time_s, 4),
        "inference_total_s": round(inference_total_s, 4),
        "inference_latency_ms_per_sample": round(inference_latency_ms, 4),
        "parse_failures": parse_failures,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "labels": [id2label[i] for i in label_ids],
        "predictions_file": preds_path.name,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"\n[M2] model={model} | n={total} | "
        f"acc={accuracy:.4f} | macro_f1={macro_f1:.4f} | "
        f"setup={train_time_s:.2f}s | latency={inference_latency_ms:.2f} ms/sample | "
        f"parse_failures={parse_failures}",
        flush=True,
    )
    print(f"[M2] Saved predictions -> {preds_path}", flush=True)
    print(f"[M2] Saved metadata    -> {meta_path}", flush=True)
    return metadata


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Method 2 (Local LLM API) on TREC-6.")
    ap.add_argument("--base-url", type=str, default="http://localhost:11434/v1")
    ap.add_argument("--api-key", type=str, default="ollama")
    ap.add_argument("--model", type=str, default="qwen2.5:1.5b")
    ap.add_argument("--limit", type=int, default=None, help="Limit test samples for smoke tests")
    ap.add_argument("--no-structured", action="store_true", help="Disable Pydantic structured output")
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Flush intermediate predictions CSV every N samples (0 to disable).",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress per-sample live progress output.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_m2_local_llm_api(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        limit=args.limit,
        use_structured_output=not args.no_structured,
        checkpoint_every=args.checkpoint_every,
        verbose=not args.quiet,
    )