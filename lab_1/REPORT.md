# Báo cáo Thực nghiệm: So sánh Bốn Phương pháp Phân loại Câu hỏi trên Tập dữ liệu TREC-6

* **Trường đại học:** Trường Đại học Khoa học Tự nhiên
* **Học phần:** Khai thác ngữ liệu văn bản nâng cao - HP4-K35
* **Họ và tên:** Phan Trần Khanh
* **Mã số học viên:** 25C12003

## 1. Mục tiêu và Phạm vi Thực hiện

Báo cáo mô tả quy trình triển khai và kết quả so sánh định lượng của bốn phương pháp phân loại văn bản trên tác vụ phân loại câu hỏi TREC-6. Toàn bộ mã nguồn xuất kết quả theo một output contract duy nhất trong thư mục `lab_1/results/`, bao gồm tệp `<method_id>_predictions.csv` và `<method_id>_meta.json`. Bốn chỉ số đánh giá chuẩn hóa gồm Accuracy, Macro-F1, thời gian huấn luyện hoặc thiết lập (`train_time_s`), và độ trễ suy luận (`inference_latency_ms_per_sample`). Quá trình phân tích lỗi chéo sử dụng Confusion Matrix, kiểm định McNemar ở mức $\alpha = 0.05$, và danh sách các mẫu bị cả bốn mô hình dự đoán sai.

## 2. Tập dữ liệu TREC-6

Thực nghiệm sử dụng phiên bản Parquet của tập dữ liệu TREC (`lukasgarbas/trec`) với 6 lớp nhãn thô (`coarse_label`): `ABBR`, `DESC`, `ENTY`, `HUM`, `LOC`, và `NUM`. Dữ liệu gốc được phân chia thành 4,907 mẫu huấn luyện (`train.parquet`), 545 mẫu kiểm định (`validation.parquet`), và 500 mẫu kiểm thử (`test.parquet`). Mỗi bản ghi chứa năm trường gồm `text`, `coarse_label`, `coarse_description`, `fine_label`, và `fine_description`. Bốn phương pháp được đánh giá trên cùng 500 mẫu kiểm thử theo đúng thứ tự `sample_id` từ 0 đến 499.

## 3. Các Phương pháp Đã Triển khai

### 3.1. Method 1: Traditional Machine Learning Baseline (`m1_traditional_ml`)

Mô hình sử dụng `FeatureUnion` kết hợp đặc trưng `TfidfVectorizer` của word n-grams (`ngram_range=(1, 2)`) và character n-grams (`analyzer="char_wb"`, `ngram_range=(3, 5)`), đi kèm bộ phân loại tuyến tính `LinearSVC`. Quá trình huấn luyện chạy trực tiếp trên 4,907 mẫu train với `preprocessing=false` và `calibrated=false`. Thời gian huấn luyện đạt 0.9503 giây và mô hình không sử dụng tập validation để tối ưu tham số.

### 3.2. Method 2: Self-Hosted Local LLM API (`m2_local_llm_api`)

Hệ thống gọi endpoint tương thích OpenAI tại `https://vllm.leminhhoang.id.vn/v1` sử dụng mô hình `qwen3.5-4b` ở chế độ zero-shot với `temperature=0.0`. Đầu ra bị ràng buộc bởi Pydantic Structured Outputs theo tập nhãn `Literal["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]`. Các phản hồi lỗi cú pháp bị gán nhãn `INVALID` (`y_pred_id = -1`) và ghi nhận tổng cộng 78 trường hợp `parse_failures`. Toàn bộ 500 mẫu kiểm thử tiêu tốn 74,619 prompt tokens (trung bình 149.2 tokens/mẫu) và 664,039 completion tokens (trung bình 1,328.1 tokens/mẫu).

### 3.3. Method 3: Open Pretrained Zero-Shot Model (`m3_gliclass_zeroshot`)

Mô hình `knowledgator/gliclass-modern-base-v3.0` thực hiện phân loại đơn lượt (single-pass) ở chế độ zero-shot qua `ZeroShotClassificationPipeline` với `classification_type="single-label"`. Các mô tả ngữ nghĩa từ trường `coarse_description` được truyền trực tiếp làm danh sách nhãn ứng viên. Thời gian thiết lập mô hình ghi nhận 1.625 giây và quá trình suy luận hoàn tất trên CPU trong 81.859 giây.

### 3.4. Method 4: Fine-Tuned BERT Encoder (`m4_deberta_v3_small`)

Mô hình `microsoft/deberta-v3-small` được tinh chỉnh qua Hugging Face `Trainer` và lớp `AutoModelForSequenceClassification` trên 4,907 mẫu train, đồng thời kiểm định trên 545 mẫu validation. Cấu hình huấn luyện thực tế ghi nhận trong `evaluation_synthesis.json` gồm `epochs=100`, `batch_size=16`, `lr=2e-05`, `max_length=128`, và `seed=42`. Quá trình huấn luyện sử dụng đường dẫn cục bộ `/content/deberta-v3`, kéo dài 5,684.5509 giây và đạt `val_accuracy=0.790826`, `val_macro_f1=0.713864`.

## 4. Kết quả So sánh Tổng hợp

Bảng dưới đây tổng hợp hiệu năng và chi phí tính toán của bốn phương pháp trên 500 mẫu kiểm thử từ tệp `benchmark_summary.csv` và `evaluation_synthesis.json`.

| Method ID | Model | Accuracy | Macro-F1 | Weighted-F1 | Setup/Train (s) | Inference Total (s) | Latency (ms/sample) | Throughput (samples/s) | Invalid / Parse Failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1_traditional_ml` | `TfidfFeatureUnion + LinearSVC` | **0.8980** | **0.8930** | **0.8970** | **0.9503** | **0.0369** | **0.0738** | **13,550.14** | 0 |
| `m2_local_llm_api` | `qwen3.5-4b` | 0.7860 | 0.8774 | 0.8465 | 7.4043 | 6,288.0948 | 12,576.1897 | 0.08 | 78 |
| `m3_gliclass_zeroshot` | `knowledgator/gliclass-modern-base-v3.0` | 0.4040 | 0.3506 | 0.4214 | 1.6250 | 81.8590 | 163.7180 | 6.11 | 0 |
| `m4_deberta_v3_small` | `microsoft/deberta-v3-small` | 0.8380 | 0.7015 | 0.8312 | 5,684.5509 | 163.0470 | 326.0940 | 3.07 | 0 |

`m1_traditional_ml` dẫn đầu ở Accuracy (0.8980), Macro-F1 (0.8930), Weighted-F1 (0.8970), và tốc độ suy luận (0.0738 ms/sample). `m1_traditional_ml` đạt Accuracy cao hơn `m4_deberta_v3_small` +0.0600 (Macro-F1 +0.1915), cao hơn `m2_local_llm_api` +0.1120 (Macro-F1 +0.0156), và cao hơn `m3_gliclass_zeroshot` +0.4940 (Macro-F1 +0.5424).

![So sánh Accuracy, Macro-F1 và Độ trễ](results/metrics_comparison.png)

### 4.1. Điểm F1 theo Từng Lớp (Per-Class F1)

Bảng dưới đây ghi nhận điểm F1 của từng phương pháp trên sáu lớp nhãn thô từ tệp `per_class_f1.csv`.

| Class | `m1_traditional_ml` | `m2_local_llm_api` | `m3_gliclass_zeroshot` | `m4_deberta_v3_small` | Best Method |
| --- | ---: | ---: | ---: | ---: | --- |
| **ABBR** | 0.8889 | **1.0000** | 0.1119 | 0.0000 | `m2_local_llm_api` |
| **DESC** | **0.9273** | 0.7712 | 0.6018 | 0.9103 | `m1_traditional_ml` |
| **ENTY** | **0.7978** | 0.6707 | 0.2074 | 0.7658 | `m1_traditional_ml` |
| **HUM** | 0.9242 | **0.9365** | 0.1720 | 0.8939 | `m2_local_llm_api` |
| **LOC** | 0.8795 | **0.9128** | 0.5702 | 0.7917 | `m2_local_llm_api` |
| **NUM** | 0.9401 | **0.9735** | 0.4405 | 0.8473 | `m2_local_llm_api` |

`m2_local_llm_api` đạt điểm F1 cao nhất trên 4/6 lớp gồm `ABBR` (1.0000), `HUM` (0.9365), `LOC` (0.9128), và `NUM` (0.9735). `m1_traditional_ml` dẫn đầu trên hai lớp còn lại là `DESC` (0.9273) và `ENTY` (0.7978). `m4_deberta_v3_small` đạt điểm F1 từ 0.7658 đến 0.9103 trên 5 lớp nhưng đạt 0.0000 ở lớp `ABBR`. `m3_gliclass_zeroshot` đạt điểm F1 thấp trên toàn bộ 6 lớp, dao động từ 0.1119 (`ABBR`) đến 0.6018 (`DESC`).

![Ma trận nhầm lẫn của bốn phương pháp](results/confusion_matrices.png)

## 5. Phân tích Chuyên sâu và Đánh giá Lỗi

### 5.1. Đánh đổi giữa Độ chính xác và Chi phí Tính toán

Về độ trễ suy luận, `m1_traditional_ml` (0.0738 ms/sample) nhanh hơn `m3_gliclass_zeroshot` 2,218 lần, nhanh hơn `m4_deberta_v3_small` 4,419 lần, và nhanh hơn `m2_local_llm_api` 170,409 lần. Về thời gian huấn luyện/thiết lập, `m4_deberta_v3_small` (5,684.5509 giây) tốn gấp 5,982 lần so với `m1_traditional_ml` (0.9503 giây) nhưng cho Accuracy thấp hơn 6.0%. `m2_local_llm_api` duy trì năng lực phân loại tốt nhất ở 4/6 lớp nhưng tiêu tốn 6,288.0948 giây suy luận và phát sinh 15.6% (78/500) mẫu lỗi phân tích cú pháp.

### 5.2. Phân tích Ma trận Nhầm lẫn (Top Cross-Class Confusions)

* **`m1_traditional_ml`:** Lỗi tập trung chủ yếu ở lớp `ENTY` với `ENTY→LOC` (9), `ENTY→DESC` (9), và `ENTY→HUM` (5). Các cặp nhầm lẫn còn lại gồm `NUM→DESC` (5) và `LOC→ENTY` (4).
* **`m2_local_llm_api`:** Sai số chiếm tỷ trọng lớn nhất đến từ lỗi định dạng đầu ra gồm `DESC→INVALID` (40), `ENTY→INVALID` (29), và `LOC→INVALID` (7). Lỗi phân loại ngữ nghĩa thực tế chỉ ghi nhận `HUM→ENTY` (6) và `DESC→ENTY` (6). Quá trình suy luận sinh trung bình 1,328.1 completion tokens/mẫu, giải thích trực tiếp độ trễ 12,576.1897 ms/sample.
* **`m3_gliclass_zeroshot`:** Mô hình thiên lệch mạnh về nhãn `ABBR` và `LOC` trong chế độ zero-shot. Các cặp nhầm lẫn lớn nhất gồm `ENTY→ABBR` (44), `NUM→LOC` (33), `DESC→ABBR` (28), `HUM→LOC` (27), và `NUM→ABBR` (26).
* **`m4_deberta_v3_small`:** Mô hình không dự đoán đúng mẫu nào của lớp `ABBR` (`ABBR→DESC`: 7, F1 lớp `ABBR` = 0.0000). Các cặp nhầm lẫn lớn nhất trên tập kiểm thử gồm `NUM→ENTY` (17), `LOC→ENTY` (16), `ABBR→DESC` (7), `NUM→HUM` (6), và `DESC→ENTY` (5). Cấu hình `epochs=100` và `lr=2e-05` tốn 5,684.5509 giây huấn luyện nhưng chỉ hội tụ ở `val_accuracy=0.790826` và `val_macro_f1=0.713864`.

### 5.3. Kiểm định Ý nghĩa Thống kê (Pairwise McNemar Test, $\alpha = 0.05$)

Bảng dưới đây ghi nhận kết quả kiểm định McNemar theo từng cặp phương pháp từ tệp `evaluation_synthesis.json`.

| Method A | Method B | A Only Correct | B Only Correct | $\chi^2$ | p-value | Significant |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `m1_traditional_ml` | `m2_local_llm_api` | 97 | 41 | 21.9203 | 0.000003 | Yes |
| `m1_traditional_ml` | `m3_gliclass_zeroshot` | 264 | 17 | 215.3594 | 0.000000 | Yes |
| `m1_traditional_ml` | `m4_deberta_v3_small` | 56 | 26 | 10.2561 | 0.001362 | Yes |
| `m2_local_llm_api` | `m3_gliclass_zeroshot` | 227 | 36 | 137.2624 | 0.000000 | Yes |
| `m2_local_llm_api` | `m4_deberta_v3_small` | 62 | 88 | 4.1667 | 0.041227 | Yes |
| `m3_gliclass_zeroshot` | `m4_deberta_v3_small` | 36 | 253 | 161.4394 | 0.000000 | Yes |

Tất cả sáu cặp so sánh đều có khác biệt có ý nghĩa thống kê ở mức $\alpha = 0.05$. Thứ tự ưu thế tuyệt đối về số mẫu dự đoán đúng là `m1_traditional_ml` > `m4_deberta_v3_small` > `m2_local_llm_api` > `m3_gliclass_zeroshot`.

### 5.4. Các Mẫu Khó Toàn cục (Universally Missed Samples)

Tập kiểm thử ghi nhận 6 mẫu bị cả bốn phương pháp dự đoán sai.

| Sample ID | True | M1 | M2 | M3 | M4 | Question |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | `HUM` | `ENTY` | `ENTY` | `LOC` | `ENTY` | George Bush purchased a small interest in which baseball team ? |
| 99 | `ENTY` | `HUM` | `NUM` | `ABBR` | `DESC` | What is the longest major league baseball-winning streak ? |
| 190 | `ENTY` | `DESC` | `NUM` | `ABBR` | `DESC` | What is the sales tax in Minnesota ? |
| 373 | `DESC` | `ENTY` | `INVALID` | `ENTY` | `ENTY` | What is mad cow disease ? |
| 421 | `LOC` | `DESC` | `INVALID` | `ENTY` | `ENTY` | What are Canada 's two territories ? |
| 460 | `HUM` | `ENTY` | `ENTY` | `ENTY` | `ENTY` | What did Jesse Jackson organize ? |

Sáu mẫu lỗi đồng loạt đều liên quan đến sự nhập nhằng ngữ nghĩa giữa `HUM`, `ENTY`, `LOC`, `DESC`, và `NUM`.

## 6. Kết luận

Trên tập dữ liệu TREC-6, `TfidfFeatureUnion + LinearSVC` (`m1_traditional_ml`) đạt hiệu năng cao nhất với Accuracy 0.8980, Macro-F1 0.8930, Weighted-F1 0.8970, và tốc độ suy luận 0.0738 ms/sample. `microsoft/deberta-v3-small` (`m4_deberta_v3_small`) xếp thứ hai về Accuracy (0.8380) nhưng tốn 5,684.5509 giây huấn luyện và đạt F1 bằng 0.0000 ở lớp `ABBR`. `qwen3.5-4b` (`m2_local_llm_api`) dẫn đầu điểm F1 trên 4/6 lớp (`ABBR`, `HUM`, `LOC`, `NUM`) nhưng tụt hạng ở Accuracy (0.7860) do 78 lỗi phân tích định dạng đầu ra (`INVALID`) và tiêu tốn 6,288.0948 giây suy luận. `knowledgator/gliclass-modern-base-v3.0` (`m3_gliclass_zeroshot`) ở chế độ zero-shot đạt kết quả thấp nhất với Accuracy 0.4040 và Macro-F1 0.3506. Kiểm định McNemar xác nhận toàn bộ sáu cặp phương pháp đều có sự khác biệt có ý nghĩa thống kê ở mức $\alpha = 0.05$.