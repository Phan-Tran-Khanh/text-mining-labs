### 1. Dataset & Unified Evaluation Necessities

* **Dataset:** **TREC-6** (`coarse_label` split: 4,907 train / 545 validation / 500 test samples across 6 classes).
* *Official Material:* [Hugging Face `lukasgarbas/trec` Dataset](https://huggingface.co/datasets/lukasgarbas/trec)
* Record four standardized metrics per method: **Accuracy**, **Macro-F1**, **Training/Setup Time (s)**, and **Inference Latency (ms/sample)**, alongside a **Confusion Matrix** to analyze cross-class errors (such as `DESC` vs. `ENTY`).

* **Core Environment Packages (`requirements.txt`):**
```text
datasets scikit-learn pandas numpy matplotlib seaborn
ollama pydantic
gliclass setfit sentence-transformers
transformers accelerate peft trl torch
```

---

### 2. Finalized 4-Method Stack & Official Materials

#### Method 1: Traditional Machine Learning Baseline

* **Architecture:** `scikit-learn` `Pipeline` combining `FeatureUnion` of word n-grams (`ngram_range=(1, 2)`) and character n-grams (`analyzer="char_wb"`, `ngram_range=(3, 5)`) via `TfidfVectorizer`, followed by `LinearSVC` (with `CalibratedClassifierCV` if probability calibration is needed).
* **Official Materials:** [Classification of text documents using sparse features](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html)

#### Method 2: Self-Hosted Local LLM / Decision Model API

* **Architecture:** Self-hosted **Ollama** server exposing a local REST endpoint (`http://localhost:11434`) running **`qwen2.5:1.5b`** (~1.1 GB) or **`qwen2.5:3b`** (~1.9 GB), constrained via **Pydantic Structured Outputs** (`Literal["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"]`) at `temperature=0`.
* **Official Materials:**
    * [Ollama Structured Outputs Official Documentation](https://docs.ollama.com/capabilities/structured-outputs)
    * [Pydantic AI / Ollama Integration Docs](https://pydantic.dev/docs/ai/models/ollama/)

#### Method 3: Open Pretrained Models (Zero-Shot & Few-Shot)

* **Architecture A (Zero-Shot):** **`knowledgator/gliclass-modern-base-v3.0`** (0.2B parameters), a single-pass generalist sequence classifier that avoids slow NLI pair-wise cross-encoding.
* **Architecture B (Few-Shot, 16 samples/class):** **SetFit** fine-tuning **`BAAI/bge-small-en-v1.5`** via contrastive sentence pairs plus a logistic classification head—requiring zero prompt templates.
* **Official Materials:**
    * [GLiClass-V3 Official Model Collection](https://huggingface.co/collections/knowledgator/gliclass-v3)
    * [Hugging Face SetFit Official Documentation](https://huggingface.co/docs/setfit/index)

#### Method 4: Fine-Tuned BERT Encoder vs. Causal SLM

* **Architecture A (BERT-Family Encoder):** **`microsoft/deberta-v3-small`** (44M backbone parameters) trained via Hugging Face `AutoModelForSequenceClassification` and `Trainer`. Avoids `flash-attn` compilation issues on Windows/older GPUs while delivering ~95–96% accuracy.
* **Architecture B (Fine-Tuned SLM Decoder):** **`Qwen/Qwen2.5-0.5B-Instruct`** (0.49B parameters) fine-tuned with **LoRA** (`peft` `LoraConfig` + `trl` `SFTTrainer` with `assistant_only_loss=True`) in standard `fp16`/`bf16`.
* **Official Materials:**
    * [Microsoft `deberta-v3-small` Model Card](https://huggingface.co/microsoft/deberta-v3-small)
    * [Qwen `Qwen2.5-0.5B-Instruct` Model Card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
    * [Hugging Face TRL `SFTTrainer` Official Documentation](https://huggingface.co/docs/trl/sft_trainer)

---

### 3. Project Repository Structure & Deliverable Checklist

Organize the submission repository cleanly so the source code, notebooks, and final report map directly to the assignment deliverables:

```text
lab_1/
├── data/                       # Cached TREC-6 splits & label mapping (label2id.json)
├── src/
│   ├── evaluate.py             # Shared metrics (Accuracy, Macro-F1, Latency, Confusion Matrix, etc)
│   ├── m1_traditional_ml.py    # TF-IDF (Word + Char) + LinearSVC pipeline
│   ├── m2_local_llm_api.py     # Ollama client with Pydantic Literal schema
│   ├── m3_open_models.py       # GLiClass-V3 zero-shot & SetFit 16-shot runners
│   └── m4_bert_vs_slm.py       # DeBERTa-v3-small & Qwen2.5-0.5B LoRA training scripts
├── notebooks/
│   ├── 01_eda_and_ml.ipynb     # Data exploration + Method 1
│   ├── 02_local_llm_open.ipynb # Method 2 (Ollama API) + Method 3 (GLiClass & SetFit)
│   └── 03_bert_slm_colab.ipynb # Method 4 (GPU fine-tuning & comparison plots)
├── results/
│   ├── benchmark_summary.csv   # Consolidated comparison table across all methods
│   ├── confusion_matrices.png  # Side-by-side error analysis visual
│   └── ...                     # etc.
├── requirements.txt
└── REPORT.md                   # Report and final analysis of 4 methods
```

### 4. Standardized Output Contract (`results/`)

To guarantee fair, reproducible comparison in `src/evaluate.py`, every method script must write two artifacts into `lab_1/results/` using the naming pattern `<method_id>_predictions.csv` and `<method_id>_meta.json`:

* **Standard `<method_id>` prefixes:**
  * `m1_traditional_ml`
  * `m2_local_llm_api`
  * `m3_gliclass_zeroshot`
  * `m4_deberta_v3_small`

#### A. Per-Sample Predictions (`<method_id>_predictions.csv`)

Required columns (1 row per `test.parquet` sample, `500` rows in original order):

| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `int` | 0-based index matching `data/test.parquet` |
| `text` | `str` | Original question text |
| `y_true_id` | `int` | Ground-truth integer label ID (`0..5` per `data/metadata.json`) |
| `y_true` | `str` | Ground-truth coarse label (`ABBR`, `DESC`, `ENTY`, `HUM`, `LOC`, `NUM`) |
| `y_pred_id` | `int` | Predicted integer label ID (`-1` if invalid/unparseable) |
| `y_pred` | `str` | Predicted coarse label (`INVALID` if unparseable) |
| `is_correct` | `bool` | `y_true_id == y_pred_id` |

Optional method-specific diagnostic columns (recommended for deeper error analysis):
* **M1 / M3 / M4:** `prob_<LABEL>` or `score_<LABEL>` for each of the 6 classes (enables calibration, ROC/PR curves, and confidence-based error analysis).
* **M2 (LLM API):** `raw_output` (`str`), `parse_failed` (`bool`), `latency_ms` (`float`).

#### B. Run Metadata (`<method_id>_meta.json`)

Required keys:

```json
{
  "method": "M2_Local_LLM_API",
  "model": "qwen2.5:1.5b",
  "n_train": 0,
  "n_val": 0,
  "n_test": 500,
  "accuracy": 0.0,
  "macro_f1": 0.0,
  "train_time_s": 0.0,
  "inference_total_s": 0.0,
  "inference_latency_ms_per_sample": 0.0,
  "labels": ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"],
  "predictions_file": "m2_local_llm_api_predictions.csv"
}
```

### Running Scripts

```sh
python lab_1/src/m1_traditional_ml.py
python lab_1/src/m2_local_llm_api.py --base-url https://vllm.leminhhoang.id.vn/v1 --api-key \[REDACTED\] --model qwen3.5-4b
python lab_1/src/m3_open_models.py --device cpu --batch-size 8
python lab_1/src/m4_bert.py finetune --cpu --batch-size 32 --epochs 2 # Skip if running lab_1\notebooks\m4_bert.ipynb on Colab
python lab_1/src/m4_bert.py inference --cpu
python lab_1/src/evaluation.py
```