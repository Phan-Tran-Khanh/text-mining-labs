# TREC-6 Evaluation Synthesis

- **Methods evaluated:** 4
- **Test samples:** 500
- **Best Accuracy:** `m1_traditional_ml` (0.8980)
- **Best Macro-F1:** `m1_traditional_ml` (0.8930)
- **Fastest Inference:** `m1_traditional_ml` (0.074 ms/sample)

## 1. Consolidated Benchmark Table

| Method ID | Model | Accuracy | Macro-F1 | Weighted-F1 | Setup/Train (s) | Latency (ms/sample) | Invalid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1_traditional_ml` | `TfidfFeatureUnion + LinearSVC` | 0.8980 | 0.8930 | 0.8970 | 0.95 | 0.074 | 0 |
| `m2_local_llm_api` | `qwen3.5-4b` | 0.7860 | 0.8774 | 0.8465 | 7.40 | 12576.190 | 78 |
| `m3_gliclass_zeroshot` | `knowledgator/gliclass-modern-base-v3.0` | 0.4040 | 0.3506 | 0.4214 | 1.62 | 163.718 | 0 |
| `m4_deberta_v3_small` | `microsoft/deberta-v3-small` | 0.8380 | 0.7015 | 0.8312 | 5684.55 | 326.094 | 0 |

## 2. Per-Class F1 Comparison

| Class | `m1_traditional_ml` | `m2_local_llm_api` | `m3_gliclass_zeroshot` | `m4_deberta_v3_small` | Best |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **ABBR** | 0.8889 | 1.0000 | 0.1119 | 0.0000 | `m2_local_llm_api` |
| **DESC** | 0.9273 | 0.7712 | 0.6018 | 0.9103 | `m1_traditional_ml` |
| **ENTY** | 0.7978 | 0.6707 | 0.2074 | 0.7658 | `m1_traditional_ml` |
| **HUM** | 0.9242 | 0.9365 | 0.1720 | 0.8939 | `m2_local_llm_api` |
| **LOC** | 0.8795 | 0.9128 | 0.5702 | 0.7917 | `m2_local_llm_api` |
| **NUM** | 0.9401 | 0.9735 | 0.4405 | 0.8473 | `m2_local_llm_api` |

## 3. Top Cross-Class Confusions per Method

- **`m1_traditional_ml`**: ENTY→LOC (9), ENTY→DESC (9), ENTY→HUM (5), NUM→DESC (5), LOC→ENTY (4)
- **`m2_local_llm_api`**: DESC→INVALID (40), ENTY→INVALID (29), LOC→INVALID (7), HUM→ENTY (6), DESC→ENTY (6)
- **`m3_gliclass_zeroshot`**: ENTY→ABBR (44), NUM→LOC (33), DESC→ABBR (28), HUM→LOC (27), NUM→ABBR (26)
- **`m4_deberta_v3_small`**: NUM→ENTY (17), LOC→ENTY (16), ABBR→DESC (7), NUM→HUM (6), DESC→ENTY (5)

## 4. Pairwise Significance (McNemar Test, alpha=0.05)

| Method A | Method B | A only correct | B only correct | p-value | Significant |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `m1_traditional_ml` | `m2_local_llm_api` | 97 | 41 | 0.00000 | Yes |
| `m1_traditional_ml` | `m3_gliclass_zeroshot` | 264 | 17 | 0.00000 | Yes |
| `m1_traditional_ml` | `m4_deberta_v3_small` | 56 | 26 | 0.00136 | Yes |
| `m2_local_llm_api` | `m3_gliclass_zeroshot` | 227 | 36 | 0.00000 | Yes |
| `m2_local_llm_api` | `m4_deberta_v3_small` | 62 | 88 | 0.04123 | Yes |
| `m3_gliclass_zeroshot` | `m4_deberta_v3_small` | 36 | 253 | 0.00000 | Yes |

## 5. Hardest Samples (Missed by All 4 Methods, showing up to 15)

| Sample ID | True | Predictions | Question |
| ---: | :--- | :--- | :--- |
| 6 | `HUM` | m1_traditional_ml:ENTY, m2_local_llm_api:ENTY, m3_gliclass_zeroshot:LOC, m4_deberta_v3_small:ENTY | George Bush purchased a small interest in which baseball team ? |
| 99 | `ENTY` | m1_traditional_ml:HUM, m2_local_llm_api:NUM, m3_gliclass_zeroshot:ABBR, m4_deberta_v3_small:DESC | What is the longest major league baseball-winning streak ? |
| 190 | `ENTY` | m1_traditional_ml:DESC, m2_local_llm_api:NUM, m3_gliclass_zeroshot:ABBR, m4_deberta_v3_small:DESC | What is the sales tax in Minnesota ? |
| 373 | `DESC` | m1_traditional_ml:ENTY, m2_local_llm_api:INVALID, m3_gliclass_zeroshot:ENTY, m4_deberta_v3_small:ENTY | What is mad cow disease ? |
| 421 | `LOC` | m1_traditional_ml:DESC, m2_local_llm_api:INVALID, m3_gliclass_zeroshot:ENTY, m4_deberta_v3_small:ENTY | What are Canada 's two territories ? |
| 460 | `HUM` | m1_traditional_ml:ENTY, m2_local_llm_api:ENTY, m3_gliclass_zeroshot:ENTY, m4_deberta_v3_small:ENTY | What did Jesse Jackson organize ? |
