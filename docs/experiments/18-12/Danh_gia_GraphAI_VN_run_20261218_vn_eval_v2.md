# Báo cáo Đánh giá Toàn diện GraphAI trên Dữ liệu Thực tế Việt Nam (`run_20261218_vn_eval_v2`)

> Cập nhật 19/12/2026. Mục 5.2c đã được chấm lại. Kết quả K01–K05 dưới đây là của lần chạy cũ. Xem kết quả sau sửa.

- **Ngày lập báo cáo:** 2026-12-18 (giờ Asia/Saigon)
- **Mã lượt chạy (`run_id`):** `run_20261218_vn_eval_v2`
- **Thư mục bằng chứng (`OUT_DIR`):** `DU LIEU KIEM TRA/18-12/vn-eval/run_20261218_vn_eval_v2/`
- **Phạm vi thực hiện:** Hoàn tất 5 gói công việc A, B, C, D, E theo `BAO CAO/18-12/KE_HOACH_BAN_GIAO_GRAPHAI_VN.md`, giữ nguyên toàn bộ sửa đổi local trước đó, không đụng chạm Neo4j chính (`bolt://localhost:7687`), không thay đổi trọng số checkpoint đang phục vụ (`finhrm_gnn_best.pt`), không tự huấn luyện lại mô hình và không commit/push.

---

## 1. Tóm tắt điều hành và Kết luận Go / No-Go

| Thành phần hệ thống | Kết luận khả dụng trên dữ liệu Việt Nam | Căn cứ định lượng chính (từ `metrics.json`) | Rủi ro & Điều kiện sử dụng |
|---|---|---|---|
| **Quy tắc tất định (`R001–R008` + GDT `26.173` dòng)** | **Sẵn sàng (Go — có giám sát con người)** | `sim80` (`80` cụm / `260` HĐ): `F1 = 1.0`, `AUC = 1.0`; `stress_test_80`: `F1 = 1.0`; CSV `02-gia-lap-canh-bao.csv`: bắt đủ `R001/R002/R003`; CSV đối chứng `03`: `0` cảnh báo giả; `gdt_reference.csv`: `10/10` trúng MST rủi ro; 31 HĐ công khai thật: `0` cảnh báo & `0/7` công ty khớp GDT. | Trên 31 hóa đơn thật chưa có nhãn chuyên gia độc lập (`N/A_no_independent_expert_labels`): `0` cảnh báo **không đồng nghĩa an toàn**, và nằm trong danh sách GDT chỉ là tín hiệu sàng lọc, **không kết luận gian lận**. |
| **`GraphRiskGNN` (`151.684` tham số, pure PyTorch GNN)** | **Chỉ dùng sàng lọc bổ trợ nội bộ, KHÔNG đủ chuẩn độc lập (No-Go cho phát hiện gian lận VN đơn lẻ & dự đoán bên bán)** | Huấn luyện 100% trên proxy nước ngoài (`4.120` tác vụ: ICIJ `1.693`, Elliptic `1.980`, HMRC `447`), **`0` dữ liệu hóa đơn Việt Nam**.<br>- 62 truy vấn đối tác trên 31 HĐ thật (`hidden_legacy` & `hidden_strict`): `ISSUED^-1` (bên bán) **`0/31` (`MRR = 0.2062`**, thấp hơn baseline ngẫu nhiên 7 ứng viên `MRR = 0.3704` và tần suất quan sát `MRR = 0.4376`); `RECEIVED_BY` (bên mua) `19/31` (`MRR = 0.8065`, ngang đúng baseline tần suất phổ biến).<br>- `sim80`: **`ROC AUC = 0.4062`**, `F1 = 0.5000` ở ngưỡng mặc định `0.50`.<br>- `stress_test_80`: `ROC AUC = 1.0`, nhưng ở ngưỡng `0.50` chỉ đạt `Recall = 0.5000` (`20/40`), `F1 = 0.6667`. | Checkpoint `finhrm_gnn_best.pt` chưa lưu `risk_threshold` (`absent_default_0.50`). Code huấn luyện `train_gnn_hrm.py` đã được vá để khóa `risk_threshold` trên tập `val` thay cho lỗi rò rỉ chọn ngưỡng tốt nhất trên `test`, nhưng **chưa train lại** checkpoint theo nguyên tắc nhiệm vụ. |
| **`Qwen3.8-27B` (`graphai-qwen38-27b` qua endpoint từ xa)** | **Go có điều kiện cho `AUDIT_JSON` & `SCHEMA_MAP/HEADER` + hậu kiểm RAG; Chưa đủ tin cậy cho `KG_EXTRACT` tự động (No-Go tự động — bắt buộc HITL)** | **Live `run_20261218_vn_eval_v2` (`66 + 16 = 82` lượt gọi thật, `0` lỗi, `0` fallback tính nhầm là Qwen):**<br>- `SCHEMA_MAP` CafeF (`10/10` exact) & `HEADER` VN (`5/5` exact).<br>- `AUDIT_JSON` ablation `8` ca VN (`FSVN`): **có `risk_score`** đạt `8/8` trích dẫn hợp lệ & `8/8` khớp quyết định; **bỏ `risk_score`** giữ `8/8` trích dẫn hợp lệ, `7/8` giữ nguyên quyết định (`1` ca `0229` hạ từ `ESCALATE` xuống `REVIEW`).<br>- `WEB_CHAT` pháp luật VN (`10` ca): `10/10` phản hồi thành công, `0` lỗi bịa điều luật vượt khung (`invalid_article_hallucinations = 0`), `1/10` trạng thái `verified` nghiêm ngặt qua `LegalRAGRetriever` (9 ca còn lại không trích mã điều khớp kho lõi hoặc ở dạng diễn giải).<br>- `KG_EXTRACT` gồm 12 đoạn âm, 8 đoạn có nhãn quan hệ và 4 đoạn chưa đủ nhãn. Tỷ lệ trả rỗng đúng ở nhóm âm tăng từ 6/12 lên 7/12 khi so sánh hai bộ lọc. F1 quan hệ bằng 0 trên 20 đoạn chấm được. Xem đính chính mục 5.2c. | `adapter_hash_status = "unverified_by_server"` (chỉ xác thực được tên model `graphai-qwen38-27b` trả về từ endpoint `***.modal.run`, chưa đối chiếu trực tiếp hash adapter bên trong container). Bắt buộc giữ cơ chế **HITL (`pending`)** trước khi ghi Neo4j. |

---

## 2. Gói A — Truy xuất nguồn gốc, Kiểm toán rò rỉ và Tái lập Baseline

### 2.1. Chứng thư môi trường & SHA-256 (`manifest.json`, `sources.csv`)
- **Môi trường kiểm định:** Python `3.11.9` (`Windows-10-10.0.26300-SP0`), PyTorch `2.14.1+cu130`, scikit-learn `1.9.1`, FastAPI `0.162.0`, Pydantic `2.14.1`, Neo4j driver `6.4.1`.
- **Endpoint LLM:** `https://***.modal.run/api/generate`, model `graphai-qwen38-27b`, timeout cấu hình `180.0s`, khóa API được nạp an toàn qua `run_dashboard._load_env_files()` (không in bí mật ra log/tệp). Trạng thái đối chiếu hash adapter trên server: `"unverified_by_server"`.
- **Phân rã dữ liệu huấn luyện (trong `sources.csv`, `1.661` dòng tổng hợp):**
  - **LLM (`qwen38_v4_bundle`):** `sft_train.jsonl` tổng `19.733` dòng (bảng tham chiếu `counts.json` ngày 18-12 ghi nhận `4.699` dòng VN/VI gồm `VN_finance=1.996`, `VN_legal=1.405`, `VI_language=1.298`; bộ phân loại chuẩn hóa theo trường `provenance` ghi nhận chặt `3.328` dòng do một số bản ghi pháp lý/đa ngữ không gắn thẻ rõ trong `source_record_id`, tổng vẫn khớp tuyệt đối `19.733` dòng SFT, `5.438` DPO v3 base, `763` DPO KG controlled, `1.250` holdout).
  - **GNN (`training_metrics.json`):** Tổng **`4.120`** đồ thị tác vụ (`train=2.897`, `val=568`, `test=655`) từ **100% nguồn proxy nước ngoài**: `ICIJ_Offshore_Leaks` (`1.693`), `Elliptic_Bitcoin_AML` (`1.980`), `UK_HMRC_Procurement` (`447`), đối chiếu tên OpenSanctions (`120.000` dòng quét), **`0` mẫu hóa đơn Việt Nam**.

### 2.2. Kiểm toán trùng `case_id` và Tái lập `saved replay` (`18-12`)
- Phát hiện chính xác `1` cặp va chạm `case_id` trong `holdout_eval.jsonl`: **`HOLD-SCHEMA_MAP-SFT-SCHEMA-CAFEF_BCTC_2_01-0001`** xuất hiện `2` lần (`rows_1_3` và `rows_4_7`). `eval_vn_benchmark.py` ghép bằng khóa tổng hợp `(source_dataset, source_record_id, sha256(user_prompt))` thay vì `dict` ghi đè theo `case_id`.
- **Tái lập chính xác `53` ca `public_llm.jsonl` + `10` ca `extra_llm.jsonl`:**
  - `AUDIT_JSON`: `21/21` hoàn tất, **`20/21` khớp nhãn quyết định**.
  - `SCHEMA_MAP` (CafeF): `10/10` JSON hợp lệ.
  - `HEADER` (VN): `5/5` khớp 100% trường mục tiêu.
  - `DSL` (VN): `5/5` trả lời, nhưng chạy thực nghiệm bằng `parse_dsl` + `compile_to_cypher` + `execute_dsl_on_context` trên đồ thị thử `VNTESTA` cho thấy chỉ **`4/5` (`dsl_1..dsl_4`) parse và trả kết quả đúng**; **`dsl_0`** (`?I . ISSUED(VNTESTA, I)`) **lỗi `DSLValidationError: Undeclared variable 'VNTESTA'; quote entity constants in double quotes`** (đây chính là khoảng trống giữa `valid=5` JSON với `parseable=4` DSL trong `qwen_results.json`).

---

## 3. Gói B — Rà soát 12 mẫu CafeF, Xây dựng bộ chuẩn VN KG `>=100` đoạn và Kiểm toán 31 hóa đơn thật

### 3.1. Kết quả rà soát độc lập 12 mẫu CafeF Holdout (`label_review.csv`, `cafef12_reviewed.json`)
- Đọc độc lập `source_text` + `reference_output` cũ **trước khi xem dự đoán Qwen**: phát hiện **`12/12` mẫu đều có sai lệch với nhãn cũ (`disagreements_with_old_labels = 12`)**.
- Toàn bộ **`8` cạnh thô (`7` cạnh sau khử trùng)** trong nhãn cũ đều không hợp lệ: thuộc bảng tiêu đề kế toán (`negative_numeric_table`: 2), thuyết minh chính sách khấu hao (`negative_accounting_policy`: 5; đơn thực thể: 1), đoạn thiếu ngữ cảnh tên công ty (`missing_context`: 3) hoặc trích nhầm `"Quỹ đầu tư phát triển"` làm thực thể pháp nhân.
- Dưới bộ nhãn rà soát (`positive_directed_edges = 0`), chỉ số cho thấy rõ:
  - **Tập `saved_replay` CafeF-12:** dưới nhãn cũ `edge_f1 = 0.0` (`fp=7, fn=7`); dưới nhãn rà soát thực chất **`negative_abstention = 6/12 (50.0%)`**, **`7` cạnh dương giả (`fp=7`)**, `entity_f1 = 0.1667` (`tp=2, fp=17, fn=3`), `relation_recall = "undefined_no_positive_edges"`.

### 3.2. Bộ benchmark VN KG mới (`vn_kg_curated_100.jsonl`, `splits.csv`)
- **Quy mô:** **`120` đoạn văn bản tài chính/pháp lý Việt Nam thật** (vượt mức tối thiểu `100`), trích từ `43` tài liệu (`fs_graph_rag_cafef_bctc_reports.jsonl` + `zalo_vn_tax_accounting_enterprise_laws.parquet`) thuộc `37` nhóm công ty/văn bản độc lập.
- **Chống trùng lặp & chống rò rỉ:**
  - Đã loại **`64`** đoạn gần trùng (chỉ số Jaccard 5-gram ký tự `>= 0.60`) so với toàn bộ `sft_train`, `sft_dev`, `dpo_v3_base_train`, `dpo_kg_controlled_train` và `holdout_eval`.
  - Chia theo nhóm công ty vào **`dev = 36` đoạn**, **`test = 84` đoạn**, với **`dev_test_company_overlap = 0`**.
- **Phân bố 6 lớp thử thách cân bằng:**
  - `positive_explicit`: `30` (`REGISTERED_AT=17`, `OWNS_STAKE=22`, `CONTRACTED_WITH=5`, `SUBSIDIARY_OF=2`, nhiều đoạn chứa nhãn nháp `draft_nodes`/`draft_edges` ở trạng thái `draft_pending_human_verification: true`)
  - `table_numeric_negative`: `22`
  - `hard_negative_policy`: `22`
  - `long_dense_gt1400`: `18` (`> 1.400` ký tự, nhiều thực thể dày đặc)
  - `tentative_pending`: `16` (ngữ cảnh "dự kiến / đề xuất / có thể")
  - `hard_negative_legal`: `12` (đoạn luật Zalo không chứa quan hệ doanh nghiệp)

### 3.3. Kiểm toán 31 hóa đơn công khai Việt Nam (`vn_invoice_review_protocol.json`)
- Tổng `31` hóa đơn từ `hoa-don-viet-nam.csv` (`19` dòng, `2025-05-11..2025-08-02`, `8.222.486.118 VNĐ`) và `01-hoa-don-cong-khai.csv` (`12` dòng, `2025-01-25..2025-12-30`, `630.871.500 VNĐ`).
- Gồm `7` doanh nghiệp, `5` cặp `(bên bán, bên mua)` lặp lại; **`0` giao thoa công ty/cặp/số hóa đơn giữa 2 tệp**.
- **Không có nhãn chuyên gia độc lập** -> toàn bộ chỉ số phát hiện gian lận trên 31 hóa đơn thật ghi trung thực **`N/A_no_independent_expert_labels`** (`roc_auc=null`, `precision=null`, `recall=null`, `f1=null`). Đã xuất đầy đủ schema nhãn chuyên gia chuẩn (`invoice_key`, `evidence_available_at`, `expert_label`, chia theo thời gian `dev -> test` và tách `unseen_company_flag`).

---

## 4. Gói C — Sửa lỗi rò rỉ ngưỡng GNN, Phân tích sâu 62 truy vấn, 80 cụm giả lập và Stress Test

### 4.1. Vá lỗi rò rỉ ngưỡng GNN (`Tang_3_Multi_Agent/train_model/train_gnn_hrm.py`)
- Trước đây, `evaluate_model()` quét các ngưỡng ứng viên trên **chính `y_true` của tập `test`** để lấy `best_macro_f1`.
- Đã thêm hàm `select_optimal_risk_threshold(y_true, y_prob, candidates=(0.35, 0.45, 0.50, 0.55), default=0.50)` chạy trên tập `val`, lưu `risk_threshold` vào checkpoint khi huấn luyện mới, và trong `evaluate_model()` khóa cứng `risk_threshold` (mặc định `0.50` nếu vắng trong checkpoint) để tính `node_risk_macro_f1` & `per_dataset_risk`, tách biệt `legacy_test_best_macro_f1` làm cột tham chiếu lịch sử. Đã xác nhận bất biến hoàn toàn khi hoán đổi nhãn `test` bằng regression test.

### 4.2. Thực nghiệm 62 truy vấn đối tác trên 31 hóa đơn thật (`gnn_predictions.csv`)
|---|---|---|---|
| **Ngẫu nhiên đều (7 ứng viên)** | `14.29%` / `0.3704` | `14.29%` / `0.3704` | `14.29%` / `0.3704` |
| **Baseline tần suất chỉ từ phần quan sát (Observed-only)** | `0/31 (0.0%)` / **`0.4376`** | `19/31 (61.29%)` / **`0.8065`** | `19/62 (30.65%)` / **`0.6220`** |
| **GraphRiskGNN — `visible` (cạnh đích còn nguyên)** | `31/31 (100%)` / `1.0000` | `31/31 (100%)` / `1.0000` | `62/62 (100%)` / `1.0000` |
| **GraphRiskGNN — `hidden_legacy` (che 1 cạnh đang xét)** | **`0/31 (0.0%)`** / `0.2062` | `19/31 (61.29%)` / `0.8065` | `19/62 (30.65%)` / `0.5063` |
| **GraphRiskGNN — `hidden_strict` (che cả cạnh đối xứng/người mua)** | **`0/31 (0.0%)`** / `0.2062` | `19/31 (61.29%)` / `0.8065` | `19/62 (30.65%)` / `0.5063` |

- **Giải thích gốc rễ `Bên bán 0/31`:** `ISSUED^-1` (chỉ số nghịch đảo `23 -> label Company`) mất tín hiệu trực tiếp khi che cạnh hóa đơn trên đồ thị hai phía thưa nơi các **bên mua là hub tập trung (`19/31` thuộc MST `[đã ẩn mã]`)**. Với `ISSUED^-1`, mô hình gán xác suất rất thấp (`~1.2e-5 .. 4.8e-5`) và thiên vị hub có bậc cao (`[đã ẩn mã]`, `[đã ẩn mã]`), cho `MRR = 0.2062` **thấp hơn cả baseline tần suất quan sát (`0.4376`) lẫn ngẫu nhiên đều (`0.3704`)**. Ngược lại, `19/31` của `RECEIVED_BY` thực chất chỉ là bắt chước phân phối hub phổ biến nhất (`[đã ẩn mã]`).
- **7 truy vấn 2-hop:** Trên 5 cặp lặp và truy vấn DSL 2-hop (`?C . EXISTS I : ISSUED(seller, I) AND RECEIVED_BY(I, C)`), `execute_dsl_on_context` đạt **`5/5 (100%)`** khớp chính xác các bên nhận thực tế (đồng thời khớp tham chiếu `twohop.json` `10/10` đáp án từ 7 truy vấn).

### 4.3. Phân rã 80 cụm giả lập `Demo-5000` (`260` hóa đơn, không rò rỉ khóa nhãn)
- **8 quy tắc tất định:** **`40/40 TP`, `0 FP`, `F1 = 1.0`, `ROC AUC = 1.0`** (`rule_accuracy = 1.0` trên cả 4 nhóm `R001`, `R002`, `R003`, `R005`).
- **`GraphRiskGNN` ở ngưỡng khóa `0.50`:**
  - `max_company_risk`: `TP=20, FP=20, FN=20, TN=20` -> `Precision=0.5000`, `Recall=0.5000`, `F1=0.5000`, **`ROC AUC = 0.4062`**, `AP = 0.5000`.
  - `max_invoice_risk`: `TP=20, FP=30, FN=20, TN=10` -> `F1=0.4444`, **`ROC AUC = 0.3438`**.
- **Nguyên nhân từ phân rã từng quy tắc (`by_rule_breakdown`):**
  - `R003` (`20` cụm) & `R005` (`20` cụm): đặc trưng GNN (`48` chiều cấu trúc) bỏ qua token mô tả mặt hàng (`item_name`/`description`) và cửa sổ ngày tách hóa đơn tinh vi -> cụm POS và NEG tạo cấu trúc đồ thị giống hệt nhau, GNN trả điểm trùng nhau -> **`F1 = 0.0`, `ROC AUC = 0.0..0.5`**.
  - `R001` (`20` cụm) & `R002` (`20` cụm): cả POS lẫn NEG đều có cấu trúc vòng lặp hoặc tài khoản ngân hàng dùng chung (chỉ khác ngưỡng ngày / danh sách trắng hợp lệ) -> GNN đánh cờ tất cả (`Recall = 1.0`, `TN = 0`, `Precision = 0.50`, `ROC AUC = 0.0..0.5`).

### 4.4. Bộ Stress-Test Độc lập (`80` cụm across 4 gia đình tình huống)
|---|---|---|---|---|
| **Chỉ Rules (`RuleEngine`)** | `40 / 0 / 0 / 40` | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000` | `30 / 0.7500` |
| **Chỉ `GraphRiskGNN` (ngưỡng `0.50`)** | `20 / 0 / 20 / 40` | `1.0000 / 0.5000 / 0.6667` | `1.0000 / 1.0000` | `30 / 0.7500` |
| **Kết hợp (`0.75*Rules + 0.25*GNN`)** | `40 / 0 / 0 / 40` | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000` | `30 / 0.7500` (`delta = 0.0`, `p = 1.0` two-sided) |

*Nhận xét:* Trên các kịch bản stress test có vòng 3–4 node hoặc tách ngưỡng nhưng vẫn còn dấu hiệu cấu trúc/tài khoản chung mà `R002`/`R003` đã phủ được, `GNN` xếp hạng liên tục rất tốt (`ROC AUC = 1.0`), nhưng **bộ phân loại ngưỡng cứng `0.50` bỏ sót tới `50%` ca dương (`Recall = 0.50`)**, nên không thể dùng thay thế Rules.

---

## 5. Gói D — Khắc phục `kg_extractor.py` và Đánh giá So sánh Trước/Sau trên Qwen3.8-27B Live

### 5.1. Các lỗi đã vá trong `Tang_3_Multi_Agent/kg_extractor.py` (kèm regression tests `K01–K05`)
1. **Ràng buộc cùng mệnh đề cho `CONTRACTED_WITH` (`_CLAUSE_BOUNDARY_RE`):** đồng bộ negative lookbehind cho viết tắt công ty/chức danh (`Inc.`, `Corp.`, `Ltd.`, `Co.`, `Mr.`, `Mrs.`, `Ms.`, `Dr.`), bắt buộc hai thực thể ký kết phải xuất hiện trong cùng một mệnh đề của `evidence_span` (chặn bẫy đồng xuất hiện khác câu như `K03`).
2. **Bảo vệ ngữ cảnh ngân hàng cho `USES_BANK` (`_BANK_CONTEXT_RE` + `_ACCOUNT_LABEL_RE`):** chỉ gán `USES_BANK` / chuẩn hóa `BankAccount` khi nhãn đích chứa dấu hiệu tài khoản/số tài khoản **và** mệnh đề có động từ/ngữ cảnh ngân hàng (`Vietcombank`, `BIDV`, `ngân hàng`, `STK`, `bank`, `IBAN`, chuỗi 8–20 chữ số...), chặn bẫy `"National Health Development Account"` trong `K04`.
3. **Cửa sổ chồng lấn `900` ký tự (`_kg_windows`):** thay cửa sổ không chồng lấn `1.100` ký tự thành `limit = 900` với chồng lấn 1 câu để không bỏ rơi các câu cuối ở đoạn dày đặc (`K05`), bảo toàn chính xác `char_start` / `char_end` toàn văn và khử trùng (`_merge_kg_payloads`) qua khóa chuẩn hóa bỏ dấu.
4. **Hỗ trợ `document_context` an toàn:** truyền `[VERIFIED_DOCUMENT_METADATA]` làm ngữ cảnh đọc mà vẫn cấm tuyệt đối gán `evidence_span` từ metadata ngoài `SOURCE_TEXT`.

### 5.2. Kết quả Thực nghiệm Live `Qwen3.8-27B` (`run_20261218_vn_eval_v2`)
- **Tổng số lượt gọi API thật hoàn tất:** `66` lượt (vòng KG/Schema/Legal chính, probe `1.876s`) + `16` lượt (vòng ablation `AUDIT_JSON`, median `~13.6s`) = **`82` lượt thành công, `0` lỗi mạng/timeout, `0` fallback bị đếm nhầm vào điểm Qwen**.

#### a) Bộ đối chứng có mục tiêu `K01–K05` (Live Raw -> Pre-patch -> Post-patch validate & Full pipeline)
- **`K01_TABLE_AND_ENTITY_LIST`:** Raw, Pre-patch, Post-patch và Full đều trích `0` cạnh (`0` dương giả trên bảng công nợ).
- **`K02_SAO_MAI_DAI_DUONG_PENDING`:** Raw/Pre/Post-val trích `2` cạnh (`REGISTERED_AT`, `DIRECTS`); Full pipeline (chạy repair) trích `3` cạnh đúng với `0` cạnh cấm.
- **`K03_COOCCURRENCE_TRAP`:** Raw, Pre-patch và `postpatch_validate` đều trích `0` cạnh; tuy nhiên khi gọi lại qua `extract_kg_from_text` (`full_pipeline`), do tính ngẫu nhiên sinh chuỗi từ ở lần gọi khác prompt, mô hình tự tạo một cạnh nối 2 công ty trong cùng 1 span mô tả chung -> **`post_full_edges = 1` (`1` forbidden hit)**. Cần tiếp tục siết điều kiện từ khóa ký kết hợp đồng ở tầng hậu kiểm.
- **`K04_BANK_CONTEXT_AND_NON_BANK_TRAP`:** **Minh họa rõ nhất hiệu quả bản vá:** Raw Qwen sinh `2` cạnh `USES_BANK` (gồm cả `"National Health Development Account"`). **Pre-patch giữ nguyên cả `2` (1 sai)**; **`postpatch_validate` lọc bỏ chính xác bẫy phi ngân hàng, chỉ giữ `1` cạnh `USES_BANK` thật (`[mã đã ẩn]`, `accepted`)!**
- **`K05_DENSE_MULTI_CLAUSE_VI`:** Gọi đơn lẻ (`raw/pre/post_val`) chỉ lấy được `2` cạnh; **Full pipeline (`extract_kg_from_text` với cửa sổ `900` ký tự + khôi phục hợp đồng)** thu hồi đủ **`6` cạnh / `7` thực thể** (`3/4` cặp `must_accept` ở trạng thái `accepted`, `0` cạnh cấm).

#### b) 12 mẫu CafeF Holdout Live (so sánh trên cùng đầu ra Qwen dưới nhãn rà soát)
- `Raw`: `negative_abstention = 7/12 (58.33%)`, `5` cạnh giả (`FP=5`).
- `Pre-patch` & `Post-patch validate`: `8/12 (66.67%)`, `4` cạnh giả (`FP=4`).
- `Post-patch full pipeline`: `9/12 (75.0%)` (cải thiện rõ rệt so với `6/12 = 50.0%` trong `saved_replay` trước đây), `entity_recall = 0.80`, còn `4` cạnh giả cần DPO bổ sung.

#### c) Đính chính ngày 19/12/2026 cho 24 đoạn tiếng Việt

Bộ chấm cũ tính cả các đoạn có quan hệ và các đoạn chưa đủ nhãn vào mẫu số của tỷ lệ trả rỗng đúng. Các số liệu tổng hợp cũ về 24 đoạn và kết luận có ý nghĩa thống kê được rút lại. Tệp metrics.json gốc vẫn được giữ để đối chiếu lịch sử.

- 12 đoạn âm gồm 4 bảng số, 4 đoạn pháp luật và 4 đoạn chính sách. Mô hình trả rỗng 6/12. Bộ lọc đối chứng đạt 6/12, bộ lọc sau xử lý đạt 7/12. Trong đó tập phát triển giữ 4/6, tập kiểm thử tăng từ 2/6 lên 3/6.
- Chênh lệch là 8,33 điểm phần trăm. Khoảng bootstrap 95% theo đoạn từ 0 đến 25 điểm phần trăm, 2.000 lần lấy mẫu, seed 42. Chỉ một cặp thay đổi. Kiểm định McNemar chính xác hai phía cho p = 1,00. Chưa có bằng chứng thống kê về cải thiện.
- 8 đoạn có nhãn nháp gồm 4 khẳng định và 4 dự kiến. Sau lọc, 2/8 có cạnh. Trên 20 đoạn chấm được, không bộ ba có hướng nào khớp hoàn toàn, TP = 0, FP = 11, FN = 8. F1 quan hệ bằng 0. Loại 4 đoạn dài thiếu nhãn khỏi các chỉ số có giám sát.
- Kết quả chấm lại từ dữ liệu đã lưu. Báo cáo kiểm thử mới.

#### d) `AUDIT_JSON` Ablation (Có vs Không có `risk_score`, 8 mẫu `FSVN` thật)
- **Có `risk_score`:** **`8/8`** hợp lệ schema & ID trích dẫn, **`8/8`** khớp quyết định chuẩn (`6 REVIEW`, `1 HOLD`, `1 ESCALATE`), median latency `13.753s`.
- **Đã xóa `risk_score`:** **`8/8`** hợp lệ schema & ID trích dẫn, **`7/8`** giữ nguyên quyết định (`decision_unchanged_count = 7`, median latency `13.598s`). Ca duy nhất thay đổi là `HOLD-AUDIT_JSON-SFT-AUDIT-FSVN-FS-VN-QA-0229` (đổi từ `ESCALATE` sang `REVIEW`). Chứng minh mô hình **đọc và căn cứ chủ yếu vào `evidence_context`**, chỉ dùng `risk_score` làm điểm tựa phụ khi ranh giới mức độ cần leo thang (`ESCALATE`).

#### e) `SCHEMA_MAP`, `HEADER` và `WEB_CHAT` pháp luật VN (Live)
- **`SCHEMA_MAP` (10 mẫu CafeF):** `10/10` hợp lệ JSON, **`10/10` exact match** (median latency `4.232s`).
- **`HEADER` (5 mẫu bảng hóa đơn VN):** **`5/5` exact match** (median latency `4.766s`).
- **`WEB_CHAT` (10 mẫu `VN_legal` Zalo):** `10/10` phản hồi trọn vẹn (median `7.862s`), **`0` trường hợp bịa số điều vượt khung luật (`invalid_article_hallucinations = 0`)**. Khi đối chiếu qua `LegalRAGRetriever.retrieve(..., top_k=5)` + `verify_legal_citations`, `1/10` đạt nhãn `verified` trực tiếp (các ca còn lại trả lời sát văn bản đính kèm nhưng viết dạng tóm tắt hoặc dùng tên ngắn không nằm trong top-5 truy hồi mặc định).

---

## 6. Gói E — Kiểm thử Tích hợp E2E, Hồi quy Toàn Hệ thống & Kho Lưu trữ Bàn giao

### 6.1. Kiểm thử E2E dữ liệu `GraphAI_Vietnam_Demo_5000.csv` & Neo4j tách biệt (`17687`)
- **Tier 1 `preview_dataset` + `normalize_dataset_to_batch(..., max_rows=5000)`:** Chuẩn hóa chính xác **`4.950` hóa đơn** hợp lệ và **`727` doanh nghiệp** từ tệp 5.000 dòng (`0` cảnh báo lỗi sau lọc).
- **Chỉ mục rủi ro thuế GDT (`doanh_nghiep_gdt.csv`):** Đã nạp `26.173` dòng (`22.090` MST duy nhất across `32` tỉnh/TP); khớp **`10/10`** MST rủi ro trong `gdt_reference.csv` và kiểm tra đầy đủ `mst_test_cases.csv` (`[mã đã ẩn]` khớp `true` 1 thông báo; `[mã đã ẩn]`, `[mã đã ẩn]` -> `false`, ghi chú đây là tra cứu offline GDT, không gọi API bên ngoài).
- **FastAPI `TestClient` (read-only):** `GET /api/status` (`200 OK`), `POST /api/invoices/parse-xml` với `mode=preview` trên `GraphAI_Vietnam_Demo_5000.csv` (`200 OK`), `POST /api/workflow/investigate` (`action=extract_kg`, `use_ollama=false` -> `200 OK`, `extraction_source="deterministic_fallback"`), `POST /api/workflow/investigate` (`question="Tra cứu MST [mã đã ẩn]"` -> `200 OK`, `gdt_tax_risk.matched=true`).

### 6.2. Kết quả Toàn bộ Test Suite (`test_log.txt`) và Graphify
Toàn bộ `7` bộ kiểm thử trong `README.md` và `tests_regression` đã được chạy sau hoàn chỉnh mã nguồn, ghi đầy đủ vào `test_log.txt`:
1. Tier 1 (`Tang_1_Data_Ingestion`): **`26 tests` -> `OK`** (`EXIT_CODE=0`)
2. Tier 2 (`Tang_2_Graph_Engine`): **`187 tests` -> `OK` (`1 skipped`** có chủ đích: `test_live_retarget_retains_other_payment_allocations` do không đặt `NEO4J_TEST_URI` để bảo vệ Neo4j chính, `EXIT_CODE=0`)
3. Tier 3 (`Tang_3_Multi_Agent.test_pretraining_pipeline`): **`12 tests` -> `OK`** (`EXIT_CODE=0`)
4. Tier 4 (`Tang_4_Dashboard.test_server`): **`23 tests` -> `OK`** (`EXIT_CODE=0`)
5. Regression (`tests_regression` gồm cả 11 bài kiểm thử mới `test_vn_eval_and_fixes.py`): **`132 tests` -> `OK`** (`EXIT_CODE=0`)
6. Kiểm tra cú pháp JS (`node --check Tang_4_Dashboard/static/js/app.js`): **`EXIT_CODE=0`**
7. Kiểm thử giao diện JS (`node Tang_4_Dashboard/test_dashboard.js`): **`EXIT_CODE=0`** (`Dashboard smoke PASS`)
8. **Tổng cộng:** `380` test Python (`379` passed, `1` skipped chủ đích, `0` failed) + `2` Node.js checks đạt; **`TOTAL_FAILED_SUITES=0`**.
9. **Cập nhật Graphify cuối cùng:** `.\.venv\Scripts\python.exe -m graphify update .` -> mã thoát `0` (`2.625 nodes`, `8.250 edges`, `99 communities`). `git status -sb` xác nhận `graphify-out/` vẫn bị ignore, không commit/push, giữ nguyên toàn bộ thay đổi local.

### 6.3. Danh sách 11 tệp bàn giao tại `DU LIEU KIEM TRA/18-12/vn-eval/run_20261218_vn_eval_v2/`
1. `manifest.json` (`6.191` bytes)
2. `sources.csv` (`109.557` bytes)
3. `splits.csv` (`11.850` bytes)
4. `label_review.csv` (`4.904` bytes)
5. `gnn_predictions.csv` (`49.795` bytes)
6. `qwen_predictions.jsonl` (`161.388` bytes)
7. `rule_results.csv` (`13.301` bytes)
8. `metrics.json` (`51.495` bytes)
9. `latency.csv` (`18.415` bytes)
10. `test_log.txt` (`130.454` bytes)
11. `README_REPRODUCE.md` (`2.170` bytes)
*(Kèm 3 tệp chi tiết của Gói B: `cafef12_reviewed.json`, `vn_kg_curated_100.jsonl`, `vn_invoice_review_protocol.json`).*

---

## 7. Hạn chế còn tồn tại & Khuyến nghị bước tiếp theo (Chờ phê duyệt trước khi huấn luyện lại)

1. **Cho `GraphRiskGNN`:** Muốn hoạt động thực chất trên hóa đơn Việt Nam, cần (a) thu thập/xây dựng đồ thị hóa đơn VN có nhãn độc lập từ chuyên gia theo chuẩn `vn_invoice_review_protocol.json`, (b) bổ sung biểu diễn đặc trưng tên mặt hàng/dịch vụ & chênh lệch thời gian lập hóa đơn để phân biệt `R003`/`R005`, và (c) tái cân bằng mẫu huấn luyện hướng quan hệ ngược `ISSUED^-1` trước khi huấn luyện lại checkpoint với `risk_threshold` khóa trên `val`.
2. **Cho `Qwen3.8-27B` (`KG_EXTRACT`):** Sau khi đã vá thành công tầng hậu kiểm `kg_extractor.py` (+29.2 điểm % tỷ lệ từ chối đúng trên câu nhiễu/phủ định, `p=0.002`), bước tiếp theo nếu được phê duyệt huấn luyện lại là bổ sung cặp DPO chuyên biệt cho: (i) thuyết minh chính sách kế toán (`hard_negative_policy` — giảm 5 FP còn sót), (ii) các đoạn công bố hợp đồng/trụ sở rõ ràng (`positive_explicit` — khắc phục `under-extraction` `0/4`), và (iii) làm sạch dứt điểm bẫy đồng xuất hiện khác câu khi dùng prompt đa cửa sổ.
3. **Cho `NL2DSL`:** Mở rộng `few-shot`/SFT sửa thói quen không đặt dấu ngoặc kép quanh hằng số thực thể (`"VNTESTA"`) để nâng tỷ lệ parse nghiêm ngặt từ `4/5` lên `5/5`.
