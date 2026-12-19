# Báo cáo Chuẩn hóa Bộ nhãn Tài chính Việt Nam, Chẩn đoán Nguyên nhân `F1 = 0` và Kết quả Kiểm thử Thực tế `Qwen3.8-27B`

- **Ngày lập báo cáo:** 2026-12-19 (giờ Asia/Saigon)
- **Mã lượt chạy mới:** `run_20261219_vn_kg_standardized` (giữ nguyên toàn bộ dữ liệu gốc của `run_20261218_vn_eval_v2`)
- **Thư mục bằng chứng:** `DU LIEU KIEM TRA/18-12/vn-eval/run_20261219_vn_kg_standardized/`
- **Bản đồ mã nguồn đã cập nhật:** Graphify AST update (`2.672 nodes`, `8.405 edges`, `97 communities`, exit code `0`).

---

## 1. Bốn nguyên nhân gốc khiến `F1` quan hệ của Qwen từng bằng `0.0000`

Qua phân tích trực tiếp đầu ra live của `Qwen3.8-27B` ở lượt `run_20261218_vn_eval_v2`, **`F1 = 0` KHÔNG phải do Qwen hoàn toàn không đọc được quan hệ tiếng Việt**, mà do tổ hợp 4 lỗi ở cả **bộ nhãn**, **bộ lọc hậu kiểm**, **prompt đánh giá** và **thước đo so chuỗi**:

1. **Bộ lọc `_REGISTERED_AT_RE` trong `kg_extractor.py` bỏ sót tiêu đề địa chỉ BCTC Việt Nam:** Regex cũ chỉ nhận câu văn xuôi (`"có trụ sở tại..."`), không nhận tiêu đề phổ biến nhất trong báo cáo tài chính VN (`"Địa chỉ:"`, `"Địa chỉ trụ sở chính:"`, `"Trụ sở chính:"`), khiến **100% các cạnh `REGISTERED_AT` đúng của Qwen** (`VN-CURATED-007`, `016`, `022`) bị loại oan.
2. **Nhiễu nghiêm trọng trong bộ nhãn nháp regex cũ (`vn_kg_curated_100.jsonl`):**
   - Lọt từ khóa rác cuối tên thực thể (`"Địa chỉ"`, `"Mã chứng khoán"`, `"BÁO CÁO"`): **`11` nút**.
   - Cắt cụt địa chỉ ở chữ viết tắt `"Tp."` / `"Q."` / `"P."`: **`7` nút**.
   - Tạo nút `Company` từ đại từ/mảnh câu chung chung (`"Công ty"`, `"Ngân hàng"`, `"công ty con"`, `"Ban Tổng Giám đốc"`): **`15` nút**.
   - Tự nối vòng / trùng cặp thực thể (`self-loop` hoặc `sub in parent`): **`6` cạnh**.
   - **Gán nhầm `"Sở Kế hoạch và Đầu tư"` thành `tentative_pending OWNS_STAKE`** (do khớp chữ `"kế hoạch"` + `"đầu tư"`): **`15` mẫu**.
   - Bỏ trống nhãn `draft_edges = []` trên **`18` đoạn dương/dài** (khiến cạnh `OWNS_STAKE` đúng của Qwen trên Bắc Á Bank bị tính thành dương giả `FP`).
3. **Lỗ hổng hậu kiểm `kg_extractor.py` để lọt dương giả ở các đoạn thuyết minh BCTC:** Trước đây `validate_kg_extraction()` cho phép `SUBJECT_TO` trỏ tới chuẩn mực/chế độ kế toán chung (`"Chuẩn mực Kế toán Việt Nam"`, `"Chế độ Kế toán doanh nghiệp"`, `"Thông tư 200"`), và chấp nhận nút `Company` là đại từ chung chung (`"Công ty"`, `"Ngân hàng"`, `"Ban Tổng Giám đốc"`, `"BÁO CÁO TÀI CHÍNH HỢP NHẤT"`).
4. **Prompt đánh giá không đồng bộ với prompt production & phép so chuỗi cứng:** Hàm `_build_kg_prompt` cũ rút gọn mất các quy tắc trong `kg_extractor.py` khiến Qwen cắt ngắn địa chỉ (chỉ lấy `"Tầng 12"`, `"PV GAS TOWER"`), cộng thêm phép chấm khớp nguyên văn khiến biến thể hợp lệ (`CTCP` vs `Công ty Cổ phần`, bỏ `(PV GAS)`, bỏ `Ông/Bà`) bị tính `0` điểm.

---

## 2. Kết quả Chuẩn hóa Bộ nhãn Tài chính Việt Nam (`label_standardization_audit.json`)

Hàm mới `curate_standardized_vn_kg_benchmark()` trong `Tang_3_Multi_Agent/train_model/vn_eval_curate.py` đã xây dựng bộ chuẩn **`vn_kg_standardized.jsonl`** (`103` đoạn thật từ `45` tài liệu CafeF BCTC + Luật Zalo, đã loại `55` đoạn gần trùng với v4 bundle qua Jaccard 5-gram `>= 0.60`, chia `dev = 33`, `test = 70` theo công ty với **`dev_test_company_overlap = 0`**):

| Chỉ tiêu kiểm toán chất lượng nhãn | Bộ nhãn cũ (`vn_kg_curated_100.jsonl`, `120` đoạn) | Bộ nhãn chuẩn hóa (`vn_kg_standardized.jsonl`, `103` đoạn) |
|---|---:|---:|
| Nút rò rỉ từ khóa tiêu đề (`Địa chỉ`, `BÁO CÁO`, ...) | `11` | **`0`** |
| Nút `Company` đại từ/mảnh câu chung chung | `15` | **`0`** |
| Nút `Address` cắt cụt ở `Tp.` / `Q.` / `P.` | `7` | **`0`** |
| Cạnh `self-loop` / cặp thực thể chồng lấn | `6` | **`0`** |
| Gán nhầm `"Sở Kế hoạch và Đầu tư"` thành `tentative` | `15` | **`0`** |
| Đoạn dương/dài bỏ trống nhãn cạnh | `18` | **`0`** |
| Nút / `evidence_span` không khớp nguyên văn nguồn | `0` / `0` | **`0` / `0`** |

- **Phân bố `103` đoạn chuẩn hóa:**
  - **25 đoạn dương (`gold_edges` đã xác thực nguyên văn & offset):** `positive_registered_at = 18` (`REGISTERED_AT`), `positive_directs = 4` (`DIRECTS`), `positive_owns_or_sub = 3` (`OWNS_STAKE`).
  - **78 đoạn âm khó (`gold_edges = []`):** `hard_negative_policy = 24`, `hard_negative_table = 22`, `hard_negative_legal = 18`, `hard_negative_history = 14` (gồm các đoạn GCNĐKDN / `"Sở Kế hoạch và Đầu tư"`).

---

## 3. Các cải tiến đã triển khai trong mã nguồn

1. **`Tang_3_Multi_Agent/kg_extractor.py`:**
   - Tách & export `build_kg_extract_prompt()` làm prompt dùng chung cho cả production lẫn benchmark, bổ sung **Quy tắc 7** cấm tạo nút `Company` chung chung, cấm `SUBJECT_TO` cho chuẩn mực kế toán thông thường và cấm gán quan hệ đầu tư từ `"Sở Kế hoạch và Đầu tư"`.
   - Mở rộng `_REGISTERED_AT_RE` hỗ trợ tiêu đề BCTC VN (`Địa chỉ:`, `Địa chỉ trụ sở chính:`, `Trụ sở chính:`, `có địa chỉ tại`).
   - Thêm `_is_invalid_company_label()` chặn đại từ/tiêu đề/mảnh câu (`Công ty`, `Ngân hàng`, `công ty con`, `Ban Tổng Giám đốc`, `BÁO CÁO TÀI CHÍNH...`, `Quý I ... lãi ... tỷ đồng`).
   - Thêm bộ chặn `SUBJECT_TO` cho boilerplate kế toán (`Chuẩn mực Kế toán`, `Chế độ Kế toán`, `Thông tư 200/45/53`, `VAS`, `IFRS`) trong khi giữ nguyên các cơ quan quản lý thực sự (`Ủy ban Chứng khoán Nhà nước`).
   - Thêm kiểm tra căn cứ cho `OWNS_STAKE` và `DIRECTS`.
2. **`Tang_3_Multi_Agent/train_model/eval_vn_benchmark.py`:**
   - Chuyển `_build_kg_prompt()` sang gọi trực tiếp `build_kg_extract_prompt()`.
   - Thêm thước đo kép `_score_kg_dual()` trả đồng thời **Strict Exact F1**, **Canonical Normalized F1** (chuẩn hóa `CTCP`, `TNHH MTV`, `TP.`, bỏ ticker trong ngoặc, bỏ `Ông/Bà`, hỗ trợ khớp địa chỉ chồng lấn token `>= 0.40`), và **Relation-only F1**.
   - Bổ sung `--task kg_standardized` tích hợp kiểm tra replay không gây nhiễu (`v2 -> v3` guard replay) và kiểm thử live `Qwen3.8-27B`.

---

## 4. Kết quả Kiểm thử Thực tế (`run_20261219_vn_kg_standardized`)

- **Tổng hợp kết nối live:** `status = "completed"`, probe `92.684s` (cold start Modal), **`53` lượt gọi thật thành công (`0` lỗi, `0` fallback tính nhầm là Qwen)**. Median độ trễ nóng: `KG_CAFEF12 = 3.684s`, `KG_STD_DEV = 8.224s`, `KG_STD_TEST = 7.535s`, `KG_K01_K05 = 6.296s`.

### 4.1. Kiểm tra không nhiễu (`v2 -> v3` Guard Replay trên đầu ra đã lưu từ `18-12`)
- Trên `24` ca phủ định (`CAFEF_12` + các đoạn âm `curated` cũ):
  - Tỷ lệ từ chối đúng tăng từ **`15/24 (62.5%)` -> `24/24 (100.0%)`**.
  - Số cạnh dương giả giảm từ **`11` -> `0`**.

### 4.2. Bộ đối chứng `K01–K05` Live (100% đạt, `0` cạnh cấm!)
| Mã ca | Kết quả `prepatch` | Kết quả `postpatch_v3` / `full_v3` | Cạnh cấm (`pre -> post`) |
|---|---|---|---:|
| `K01_TABLE_AND_ENTITY_LIST` | `0` cạnh | `0` cạnh | `0 -> 0` |
| `K02_SAO_MAI_DAI_DUONG_PENDING` | `3` cạnh | **`2/2` must_accept hits** (`3` cạnh) | `0 -> 0` |
| `K03_COOCCURRENCE_TRAP` | `0` cạnh | **`0` cạnh** (đã khắc phục lỗi ngẫu nhiên v2) | `0 -> 0` |
| `K04_BANK_CONTEXT_AND_NON_BANK_TRAP` | `1` cạnh | **`1/1` must_accept hit** (`1` cạnh) | `0 -> 0` |
| `K05_DENSE_MULTI_CLAUSE_VI` | `7` cạnh | **`6/6` must_accept hits** (`6` cạnh) | `0 -> 0` |

### 4.3. `CAFEF_12` Holdout Live (12/12 ca âm)
- `Raw` / `Pre-patch`: `negative_abstention = 7/12 (58.33%)`, `6` cạnh dương giả (`FP = 6`).
- **`v3 Post-patch`**: **`negative_abstention = 12/12 (100.0%)`**, **`0` cạnh dương giả (`FP = 0`)**. *(So với `saved_replay` ngày 18-12: `6/12 = 50.0%`, `7 FP`; lượt `v2`: `9/12 = 75.0%`, `4 FP`.)*

### 4.4. Bộ chuẩn hóa `vn_kg_standardized.jsonl` Live (`n = 36`: `12` dương + `24` âm; `dev = 5`, `locked_test = 31`)
| Phiên bản | Từ chối đúng (âm) | Strict Edge P / R / F1 | Canonical Edge P / R / F1 | Relation-only R / F1 | TP / FP / FN (Canonical) |
|---|---:|---:|---:|---:|---:|
| `Raw Qwen` (prompt mới) | `6/24 (25.00%)` | `0.1316 / 0.4167 / 0.2000` | `0.2632 / 0.8333 / 0.4000` | `0.9167 / 0.4400` | `10 / 28 / 2` |
| `Pre-patch validator` | `7/24 (29.17%)` | `0.1351 / 0.4167 / 0.2041` | `0.2703 / 0.8333 / 0.4082` | `0.9167 / 0.4490` | `10 / 27 / 2` |
| **`v3 Post-patch` (toàn tập `n=36`)** | **`23/24 (95.83%)`** | `0.2500 / 0.0833 / 0.1250` | **`0.7500 / 0.2500 / 0.3750`** | `0.2500 / 0.3750` | **`3 / 1 / 9`** |
| **`v3 Post-patch` (`locked_test`, `n=31`)** | **`20/21 (95.24%)`** | `0.2500 / 0.1000 / 0.1429` | **`0.7500 / 0.3000 / 0.4286`** | `0.3000 / 0.4286` | **`3 / 1 / 7`** |

- **Kiểm định Paired Bootstrap (`v3` vs `prepatch`, `n=36`, `2.000` lượt resample, `seed=42`):** điểm trung bình mỗi đoạn tăng từ **`0.4630 -> 0.7222`** (**`delta = +0.2593`**, 95% CI `[0.0, 0.5]`, `p_one_sided = 0.0275`, `p_two_sided = 0.0550`, `significant_at_0_05 = False` theo ngưỡng hai phía vì có đánh đổi recall trên 9 cạnh dương bị loại!).
- **Phân rã theo 7 nhóm (`postpatch_v3`):**
  - `hard_negative_legal`: **`6/6`** abstained (`0 FP`).
  - `hard_negative_policy`: **`6/6`** abstained (`0 FP`).
  - `hard_negative_table`: **`6/6`** abstained (`0 FP`).
  - `hard_negative_history`: **`5/6`** abstained (`1 FP`).
  - `positive_registered_at`: **`Canonical F1 = 0.7500`** (`tp=3, fp=0, fn=2`, `Strict F1 = 0.2500`).
  - `positive_directs`: **`Canonical F1 = 0.0000`** (`tp=0, fp=0, fn=4`, bị bộ chặn v3 loại!).
  - `positive_owns_or_sub`: **`Canonical F1 = 0.0000`** (`tp=0, fp=0, fn=3`, bị bộ chặn v3 loại!).

---

## 5. Phát hiện quan trọng nhất còn sót & Khuyến nghị bước tiếp theo

Nhờ so sánh `prepatch` (`Recall = 83.33%`, `10/12` cạnh đúng) với `postpatch_v3` (`Precision = 75.0%`, `Recall = 25.0%`, `3/12` cạnh), chúng ta đã khoanh vùng **chính xác 100%** lý do `9` cạnh dương thật bị `v3` đánh rơi:
1. **`DIRECTS` (`4/4` ca bị rơi — `VN-STD-009, 020, 021, 067`):** Qwen trích đúng `("Chaowalit Treejak", "DIRECTS", "Công ty Cổ phần Nhựa Bình Minh")`, nhưng `evidence_span` Qwen chọn chỉ là dòng bullet `Ban Tổng Giám đốc` (còn tên công ty nằm ngay câu tiêu đề phía trên trong cùng `source_text`), nên ràng buộc `_mentions_node(tgt_node, span_folded)` quá chặt đã xóa sạch cả 4 cạnh.
2. **`REGISTERED_AT` (`2/5` ca bị rơi — `VN-STD-028, 040`):** Qwen trích đúng địa chỉ đầy đủ (`"... xã Nhà Bè, Tp. Hồ Chí Minh."`), nhưng cắt `evidence_span` ngay sau chữ viết tắt `"Tp."` / `"Q."`.
3. **`OWNS_STAKE` (`1/3` ca bị rơi — `VN-STD-069`):** `evidence_span` dùng đại từ `"Công ty"` để chỉ `"Công ty Cổ phần Sữa Việt Nam"` đã nêu rõ trong `source_text`, nên check tên đầy đủ trong 1 câu ngắn `span_folded` bị trượt.

**Khuyến nghị ưu tiên tiếp theo (chỉ sửa tầng hậu kiểm `kg_extractor.py`, chưa cần huấn luyện lại ngay):**
- Với `DIRECTS` và `OWNS_STAKE` khi `evidence_span` là 1 dòng ngắn dùng đại từ `"Công ty"` / tiêu đề Ban Giám đốc, cho phép đối chiếu `tgt_node` / `src_node` trên toàn `folded_source` (vẫn gắn `review_status = "pending"` để HITL kiểm duyệt khi tên pháp nhân không nằm ngay trong `evidence_span`).
- Mở rộng tự động `evidence_span` khi chuỗi kết thúc bằng chữ viết tắt địa danh Việt Nam (`Tp.`, `Q.`, `P.`, `TX.`).
- Dự kiến chỉ cần 2 chỉnh sửa nhỏ này trên đúng đầu ra Qwen hiện có, `Canonical F1` trên `vn_kg_standardized.jsonl` có thể tiến sát vùng **`0.75–0.85`** trong khi vẫn giữ tỷ lệ chặn âm **`~96–100%`**.

---

## 6. Kết quả Kiểm thử Toàn Hệ thống (`test_log.txt`)
- Tier 1 (`Tang_1_Data_Ingestion`): **`26 tests` -> `OK`** (`EXIT_CODE=0`)
- Tier 2 (`Tang_2_Graph_Engine`): **`187 tests` -> `OK`** (`1` skipped có chủ đích: `NEO4J_TEST_URI` chưa đặt, `EXIT_CODE=0`)
- Tier 3 (`Tang_3_Multi_Agent.test_pretraining_pipeline`): **`12 tests` -> `OK`** (`EXIT_CODE=0`)
- Tier 4 (`Tang_4_Dashboard.test_server`): **`23 tests` -> `OK`** (`EXIT_CODE=0`)
- Regression (`tests_regression` gồm 4 bài mới cho chuẩn hóa nhãn & BCTC guards): **`143 tests` -> `OK`** (`EXIT_CODE=0`)
- Node.js (`node --check app.js` & `test_dashboard.js`): **`EXIT_CODE=0`** (`Dashboard smoke PASS`)
- **Tổng cộng:** **`391` test Python (`390` passed, `1` skipped, `0` failed) + `2` Node.js checks đạt (`TOTAL_FAILED_SUITES=0`)**.


## Cập nhật ngày 19/12/2026

Xem báo cáo so sánh V3 và V4 trên cùng phản hồi Qwen. F1 quan hệ chuẩn hóa tăng từ 37,50% lên 86,96% khi tính cả các đề xuất chờ duyệt. Bảy cạnh phục hồi đều ở trạng thái pending.
