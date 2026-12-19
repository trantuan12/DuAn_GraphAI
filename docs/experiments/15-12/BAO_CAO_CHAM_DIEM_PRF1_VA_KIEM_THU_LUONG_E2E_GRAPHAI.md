# Báo cáo Chấm điểm `Precision / Recall / F1` & Kiểm thử Luồng Chạy End-to-End GraphAI (`15/12/2026`)

**Ngày thực thi & lập báo cáo:** `15/12/2026` (Asia/Saigon)
**Trạng thái mã nguồn được đo:** Nguyên trạng mã nguồn sau bản nâng cấp ngày `14/12/2026` (`kg_extractor.py`, `local_reasoner.py`, `nl2dsl.py`, `query_dsl.py`, `server.py`, `app.js`, và các bài test hồi quy mới).
**Mô hình LLM chính:** `graphai-qwen38-27b` ([Tuantuan12/graphai-qwen38-27b-v4](https://huggingface.co/Tuantuan12/graphai-qwen38-27b-v4) — `Qwen/Qwen3.8-27B` SFT BF16 + Grounded DPO v4, `Q5_K_M`, `19.6 GB`, `num_ctx=8192`) chạy trên **Modal `L40S 48GB`**. Ollama cục bộ trên máy trạm giữ trống hoàn toàn (`ollama list` = `0` mô hình, không sử dụng fallback `3B`/`4B`).
**Hạ tầng trực tuyến khi đo:** Docker `graphai-neo4j` (`29.675` nút, `65.216` cạnh, `3.311` hóa đơn giám sát, `57` cảnh báo từ `8` quy tắc, tổng giá trị hóa đơn cảnh báo **`452.506.490.292 VNĐ`**, `0` ticket rác).
**Ghi chú vận hành quan trọng:** Trong quá trình kiểm tra luồng, phát hiện tiến trình Dashboard cũ trên cổng `8080` (`PID 30424/13040`) khởi chạy từ `14/12 12:53 AM` (trước mốc sửa `01:22–01:40 AM`), nên đã khởi động lại sạch tiến trình `run_dashboard.py 8080` để đảm bảo toàn bộ phép đo HTTP E2E phản ánh chính xác mã nguồn `14/12`.

---

## 1. Bảng Điểm Tổng hợp `Precision / Recall / F1` Toàn Hệ thống (`15/12/2026`)

| Thành phần / Mô hình | Tập dữ liệu kiểm định | `Precision` | `Recall` | `F1-Score` | Chỉ số bổ trợ & Độ tin cậy | Độ trễ |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **`Qwen3.8-27B` — `AUDIT_JSON`** | `20` mẫu holdout ẩn (`HOLD:7/REVIEW:7/ESCALATE:6`) + `7` ca live | **`1.0000`** *(Macro 3 lớp)* / **`0.9619`** *(Ref-Cite)* | **`1.0000`** *(Macro 3 lớp)* / **`0.9439`** *(Ref-Cite)* | **`1.0000`** *(Macro/Weighted)* / **`0.9528`** *(Ref-Cite)* | Decision Acc = **`100%`** (`20/20`), Node/Edge Ptr = **`1.0000`**, Brier = **`0.0237`**, `decompose_errors` = **`20/20 correct`**, `7/7` live PASS, `0` CJK | `P50 = 8.43s` *(holdout)*; `P50 = 18.68s` *(E2E)* |
| **`Qwen3.8-27B` — `NL2DSL`** | `20` mẫu holdout (`10` Logical + `8` Cypher + `2` Repair) + `10` ca live | **`1.0000`** *(Holdout & Live)* | **`1.0000`** *(Holdout & Live)* | **`1.0000`** *(Holdout & Live)* | Syntax / Ontology / Read-Only = **`100%`**, Holdout Exact = **`95%`** (`19/20`), Cypher Label F1 = **`1.0000`**, **`10/10` Neo4j `HTTP 200`** | `P50 = 2.28s` *(holdout)*; `P50 = 2.16s` *(live)* |
| **`Qwen3.8-27B` — `SCHEMA_MAP`** | `20` mẫu holdout (`12` POS + `8` NEG) + `3` ca live | **`0.9710`** *(Field Micro)* | **`0.9710`** *(Field Micro)* | **`0.9710`** *(Field Micro)* | `TP=67, FP=2, FN=2, TN=249`, Exact Schema = **`90%`**, Neg-Abstention **Spec = `100%`** (`FPR=0%`), `0` cột bịa, `0` `seller==buyer`, `3/3` live PASS | `P50 = 4.25s` *(holdout)*; `P50 = 4.70s` *(live)* |
| **`Qwen3.8-27B` — `WEB_CHAT` & DPO** | `20` mẫu holdout + `16` ca `eval_legal_rag_dpo.py` + `8` ca live | **Refusal = `1.0000`**, **Legal = `1.0000`**, **Token = `0.8396`** | **Refusal = `1.0000`**, **Legal = `1.0000`**, **Token = `0.8959`** | **Refusal = `1.0000`**, **Legal = `1.0000`**, **Token = `0.8596`** | Answerable **Spec = `100%`**, **`16/16` (`100%`)** `eval_legal_rag_dpo.py`, `8/8` live PASS, Guardrail 0-token chặn `W07`/`W08` trong **`58–72ms`** | `P50 = 3.87s` *(holdout)*; `P50 = 5.94s` *(live)* |
| **`Qwen3.8-27B` — `KG_EXTRACT` *(Thô)* ** | `20` mẫu holdout thô (`CafeF`, `FinRED`, `FinReflectKG`, `CUAD`, `Kleister`) | Entity **`0.6000`** / Triple **`0.2188`** | Entity **`0.6250`** / Triple **`0.2800`** | Entity **`0.6122`** / Triple **`0.2456`** | `JSON Valid = 90%` (`18/20`), Span Exact = **`100%`** (`32/32`), `review_status` Agree = **`100%`**, Empty-Edge **Spec = `100%`** (`FPR=0%`) | `P50 = 9.41s` |
| **`kg_extractor.py` *(Pipeline `14/12`)* ** | Cùng `20` mẫu holdout qua `extract_kg_from_text()` bản `14/12` | Entity **`0.5660`** / **Triple `0.7500`** (`↑3.43×`) | Entity **`0.6250`** / Triple **`0.2400`** | Entity **`0.5941`** / **Triple `0.3636`** (`↑48.0%`) | **`JSON Valid = 100%`** (`20/20`), **lọc sạch `38` cạnh thiếu căn cứ** (`FP` giảm `25 → 2`), Span Exact = **`100%`** (`8/8`), `Empty-Edge FPR = 0%` | `P50 = 10.47s` |
| **Rule Engine (Tầng 2B Tất định)** | Neo4j live `--evaluate` (`50` ca) + Adversarial/Benign Noise (`60` ca) | **`1.0000`** *(Baseline & Combined)* | **`1.0000`** *(Baseline & Combined)* | **`1.0000`** *(Baseline & Combined)* | `TP=50, FP=0, FN=0` (Neo4j live); Benign Noise **`0` FP** (`FPR=0%`); Adversarial **`10/10`** | `3.35s` toàn Neo4j |
| **`FinHRM-GNN v2` (Đồ thị Nơ-ron)** | `4.120` tác vụ đồ thị thực (ICIJ, HMRC, Elliptic, OpenSanctions) | *Node ROC-AUC = `0.8716`* | *Node PR-AUC = `0.8293`* | **Node Macro-F1 = `0.7782`** *(NoRule: `0.7796`)* | Filtered MRR = **`0.9976`**, OOD 4-hop MRR = **`0.9959`**, Rule Violation = **`0.85%`**, Trace Faithfulness = **`0.8144`** | `60.9–84.3ms` ấm *(Neo4j live)* |
| **`Hybrid Risk Ensemble` (LGB+XGB+GNN)** | Company (`n=1.486`, `614` `+`) & Invoice (`n=674`, `177` `+`) | *Company AUC = `0.8810`* / *Inv AUC = `0.8371`* | *Company PR-AUC = `0.8493`* / *Inv PR-AUC = `0.6326`* | **Company `0.7892`** / **Invoice `0.7237`** | Company Brier = **`0.1400`**, Invoice Brier = **`0.1554`**; nạp & chấm thực tế `5/5` cụm finding | `47.6–71.1ms` ấm *(Neo4j live)* |
| **Bộ kiểm thử Kỹ thuật (`14/12`)** | Toàn bộ 5 phân hệ Python + Frontend JS | — | — | **`354/354` Python PASS + `2/2` JS PASS** | Tăng thêm `3` test mới so với mốc `13/12` (`351 → 354`), `0` fail/skip | `~186s` tổng |

---

## 2. Kiểm tra Luồng Chạy Dự án Từ Đầu Đến Cuối (`Tầng 1 → Tầng 4`: `17/17 PASS`)


| Tầng | Chặng kiểm tra | HTTP Status | Độ trễ | Xác minh thực tế & Dữ liệu kiểm chứng | Trạng thái |
| :---: | --- | :---: | :---: | --- | :---: |
| **Tầng 1** | `POST /api/invoices/parse-xml` (XML hợp lệ) | `200` | `21.7ms` | Bóc tách đúng Bên bán/Bên mua, `2` dòng hàng, tổng tiền `30.000`, `source_format="XML"`. | **PASS** |
| **Tầng 1** | `POST /api/invoices/parse-xml` (Bẫy XXE/DOCTYPE) | `400` | `6.1ms` | Chặn cứng payload `<!DOCTYPE foo [<!ENTITY xxe ...>]>` với lỗi bảo mật. | **PASS** |
| **Tầng 2** | `GET /api/status` (Live KPI & Neo4j) | `200` | `66.2ms` | `connected=true`, `nodes=29.675`, `edges=65.216`, `monitored_invoices=3.311`, `detected_findings=57`, `tax_risk_vnd=452.506.490.292`, `tickets=0`. | **PASS** |
| **Tầng 2** | `GET /api/rules/findings` | `200` | `25.8ms` | Trả đủ `57` findings (`SHELL_COMPANY:23656c4f0a18e5b4c7c3` ở đầu danh sách). | **PASS** |
| **Tầng 2** | `GET /api/graph/subgraph?mode=overview&limit=20` | `200` | `417.4ms` | Trả về `20` nút và `60` cạnh tổng quan trực tiếp từ Neo4j. | **PASS** |
| **Tầng 2** | `GET /api/graph/subgraph?finding_id=...` | `200` | `247.2ms` | Trả về cụm bằng chứng `65` nút, `80` cạnh cho cảnh báo `R004`. | **PASS** |
| **Tầng 2** | `GET /api/graph/subgraph?mode=expand&hop_limit=1` | `200` | `81.4ms` | Mở rộng `16` nút và `1` cạnh từ hạt giống đồ thị. | **PASS** |
| **Tầng 2** | `POST /api/graph/cypher` (Read Preset) | `200` | `68.2ms` | Truy vấn chỉ đọc nằm trong `READ_QUERIES` trả về `10` bản ghi `Seller/Buyer/Amount`. | **PASS** |
| **Tầng 2** | `POST /api/graph/cypher` (Chặn lệnh phá hủy) | `403` | `3.9ms` | Chặn cứng `MATCH (n) DETACH DELETE n` ngay ở lớp whitelist preset. | **PASS** |
| **Tầng 3** | `POST /api/graph/dsl` (Direct DSL -> Neo4j) | `200` | `84.6ms` | `?C . EXISTS B : USES_BANK(C, B)` biên dịch và chạy Neo4j (`5` dòng `Company`). | **PASS** |
| **Tầng 3** | `POST /api/workflow/investigate` (`extract_kg`) | `200` | `5.263,4ms` | Chuỗi có **khoảng trắng đầu** (`"  Công ty CP Sao Mai..."`): trích `2` nút, `1` cạnh, **`offset_aligned = true`** (xác minh fix `14/12` ở `server.py` + `kg_extractor.py`). | **PASS** |
| **Tầng 4** | `GET /`, `/static/js/app.js`, `/static/css/app.css` | `200` | `7.6–109.9ms` | Phục vụ đầy đủ HTML (`81.1 KB`), JS (`226.3 KB`), CSS (`111.2 KB`). | **PASS** |
| **Tầng 4** | `GET /api/tickets` (Kho thực tế sạch) | `200` | `6.4ms` | Xác nhận `0` ticket rác trong hệ thống trước/sau khi chạy thử. | **PASS** |
| **Tầng 4** | Vòng đời Governance Ticket (Kho cô lập `TestClient`) | `200` | `158.9ms` | Thực thi đủ `create -> INVESTIGATING -> APPROVED` trên kho tạm cô lập. | **PASS** |

---

## 3. Phân tích Chuyên sâu `Precision / Recall / F1` của Mô hình `graphai-qwen38-27b`

### 3.1. Bộ Holdout Ẩn `100` mẫu (`5` chế độ × `20` mẫu — Dữ liệu: holdout_100_metrics_2026_12_15.json)

Toàn bộ `100/100` lượt gọi trên Modal `L40S` hoàn tất trong `654.7s` (`0` lỗi HTTP/timeout, `0/100` rò rỉ CJK, `0/100` rò rỉ `<think>`):
- **`AUDIT_JSON` (`n=20`, cân bằng `7 REVIEW / 7 HOLD / 6 ESCALATE`):**
  - Ma trận nhầm lẫn 3 lớp đạt đường chéo tuyệt đối (`7-7-6`, `0` ca lệch lớp, `0` JSON lỗi) -> **Accuracy = `1.0000`, Macro-F1 = `1.0000`, Weighted-F1 = `1.0000`**.
  - Con trỏ trích dẫn vào `evidence_context` đạt **Node Precision = `1.0000`, Edge Precision = `1.0000`**. So với tập ID tham chiếu của gold label (`TP=101, FP=4, FN=6`) đạt **`Precision = 0.9619, Recall = 0.9439, F1 = 0.9528`**.
  - Phân rã lỗi `decompose_errors()`: `correct = 20/20 (100%)`, `schema_error = 0`, `citation_error = 0`, `reasoning_decision_error = 0`; `Brier Score = 0.0237`.
- **`NL2DSL` (`n=20`: `10` Logical + `8` Cypher + `2` Repair):**
  - **Relation Micro-P/R/F1 = `1.0000 / 1.0000 / 1.0000`** (`TP=23, FP=0, FN=0`), tách biệt: Logical (`18/18`), Cypher Relation (`5/5`), Cypher Node Label (`5/5`), Syntax/Ontology/Read-Only = **`100%`**, Exact Match = **`95%` (`19/20`)**.
- **`SCHEMA_MAP` (`n=20`: `12` POS + `8` NEG):**
  - Field Micro (`TP=67, FP=2, FN=2, TN=249`): **`Precision = 0.9710, Recall = 0.9710, F1 = 0.9710`**, Exact Schema = **`90%`** (`18/20`), Negative Abstention **Specificity = `100%`** (`FPR = 0.0000`), `0` cột bịa, `0` lỗi `seller == buyer`.
- **`WEB_CHAT` (`n=20`: `6` Unanswerable Refusal + `14` Answerable):**
  - **Refusal Confusion Matrix:** `TP=6, FP=0, FN=0, TN=14` -> **`Precision = 1.0000, Recall = 1.0000, F1 = 1.0000, Specificity = 1.0000`**.
  - **Legal Citation:** `TP=8, FP=0, FN=0` -> **`P/R/F1 = 1.0000`**.
  - **Token Overlap (so với đáp án chuẩn):** `Precision = 0.8396, Recall = 0.8959, F1 = 0.8596`.
  - *(Lưu ý minh bạch)* Pooled `numeric_grounding_recall = 0.4091` bị kéo xuống bởi duy nhất `1` ngoại lệ `HOLD-WEB_CHAT-SFT-WEB-FSVN-0110` (mô hình tóm tắt ngắn gọn thay vì chép đủ `30` con số chi tiết ở BCTC Traphaco 2024); các ca còn lại giữ recall con số cao (`75.0%` trên `9` ca còn lại, `100%` ở câu hỏi pháp lý).

### 3.2. Tác động Thực tế của Nâng cấp `kg_extractor.py` (`14/12`) trên `20` mẫu `KG_EXTRACT` Ẩn

Đối chiếu song song trên cùng `20` mẫu `KG_EXTRACT` (Raw `27B` trong `holdout_100_metrics_2026_12_15.json` vs Pipeline `14/12` trong kg_pipeline_20_metrics_2026_12_15.json):

| Chỉ số (`n=20` mẫu `KG_EXTRACT` ẩn) | Gọi thô `27B` (Prompt trực tiếp) | Qua Pipeline `kg_extractor.py` (`14/12`) | Mức thay đổi & Ý nghĩa kỹ thuật |
| --- | :---: | :---: | --- |
| **`JSON Valid Rate`** | `0.9000` (`18/20`) | **`1.0000` (`20/20`)** | **`+10.0%`**: Chia cửa sổ `_kg_windows` xử lý trọn vẹn `20/20` mẫu (`19` LLM + `1` fallback do `done_reason=length`). |
| **`Relation Triple Precision`** | `0.2188` (`TP=7, FP=25`) | **`0.7500` (`TP=6, FP=2`)** | **`+0.5312` (`↑3.43×`)**: Bộ lọc `_mentions_node()` + hậu kiểm ngữ nghĩa loại sạch **`38` cạnh thiếu căn cứ**. |
| **`Relation Triple Recall`** | **`0.2800`** | `0.2400` | `-0.0400` (giảm `1` TP), đánh đổi hợp lý để chặn cạnh giả vào đồ thị Neo4j. |
| **`Relation Triple Micro-F1`** | `0.2456` | **`0.3636`** | **`+0.1180` (`+48.0%`)** tổng hiệu năng trích xuất quan hệ có độ tin cậy. |
| **`Entity Micro-P / R / F1`** | `0.6000 / 0.6250 / 0.6122` | `0.5660 / 0.6250 / 0.5941` | Giữ nguyên Entity Recall `62.5%`. |
| **`Verbatim Span Grounding`** | `1.0000` (`32/32`) | **`1.0000` (`8/8`)** | Bảo toàn `100%` `evidence_span` nguyên văn từ văn bản gốc. |
| **`Empty-Edge Specificity / FPR`** | `1.0000 / 0.0000` | **`1.0000 / 0.0000`** | Không phát sinh cạnh giả trên văn bản chỉ liệt kê bảng/số liệu. |

---

## 4. So sánh Diễn tiến `33` Kịch bản Live E2E (Trước vá → `13/12` → Bản `14/12`) & `eval_legal_rag_dpo.py`

1. **`eval_legal_rag_dpo.py` (Live Modal `L40S`, `15/12` — eval_legal_rag_dpo_live_2026_12_15.json):**
   - Đạt **`16/16 PASS (100.0%)`** trong `89.13s` (`14/14` câu `ollama_live`, trung bình `6.31s`/ca), **Refusal `TP=4, FP=0, FN=0, TN=10` (`Precision = 1.0000, Recall = 1.0000, F1 = 1.0000, Specificity = 1.0000`)**, **Legal Citation Valid = `8/8 (100%)`**.
2. **Tiến hóa `33` ca Live E2E (`Dashboard + Neo4j` — live_e2e_33_2026_12_15.json):**

| Nhóm kiểm định | Trước vá (`27/33`) | Bản vá `13/12` (`31/33`) | Bản `14/12` (`15/12` đo thực tế) | Ghi nhận thay đổi ở bản `14/12` |
| --- | :---: | :---: | :---: | --- |
| **Track 1 — `AUDIT_JSON` Neo4j (`7` ca)** | `6/7` (`85.7%`) | **`7/7` (`100%`)** | **`7/7` (`100%`)** | Giải trình cô đọng hơn (`85–420` ký tự, trọn câu, không cắt cụt), `0` CJK, `100%` con trỏ nút/cạnh. |
| **Track 2 — `WEB_CHAT` + Guardrails (`8` ca)** | `7/8` (`87.5%`) | **`8/8` (`100%`)** | **`8/8` (`100%`)** | `W07` (`58ms`), `W08` (`72ms`) chặn 0-token; `W01–W06` grounded & verified `100%`. |
| **Track 3 — `NL2DSL -> Neo4j 200` (`10` ca)** | `8/10` (`F1=0.8889`) | **`10/10` (`F1=1.0000`)** | **`10/10` (`F1=1.0000`)** | `TP=20, FP=0, FN=0`, `P50 = 2.16s`, `10/10` chạy Neo4j `HTTP 200`. |
| **Track 4A — `KG_EXTRACT` (`5` ca)** | `3/5` (`60.0%`) | `3/5` (`60.0%`) | `3/5` *(chặt)* / **`4/5` *(theo thiết kế `14/12`)*** | **`K03_cooccurrence_trap` ĐÃ PASS (`e=0`, `rej=2`)** nhờ bộ lọc `_REGISTERED_AT_RE`; `K01` dừng trích `0` nút/cạnh đúng thiết kế bảng không tên công ty; **`K04`** bị lọc `1` cạnh `USES_BANK` do `27B` gắn nhầm `Health Services Union` vào `BankAccount` thay vì `Ms Jackson`. |
| **Track 4B — `SCHEMA_MAP` (`3` ca)** | **`3/3` (`100%`)** | **`3/3` (`100%`)** | **`3/3` (`100%`)** | `0` cột bịa, `0` `seller==buyer`, `S03` bảng thời tiết trả `0` cột. |
| **TỔNG CỘNG (`33` kịch bản)** | **`27/33` (`81.82%`)** | **`31/33` (`93.94%`)** | **`31/33` *(chặt)* / `32/33` (`96.97%` *theo thiết kế `14/12`*)** | `P50 = 4.88s`, `Mean = 9.76s`, `P95 = 32.05s`. |

---

## 5. Mô hình Chấm điểm Bổ trợ (Tầng 2 & Tầng 3 — Xác minh `15/12`)

- **Tier 2B Rule Engine (suite_and_det_metrics_2026_12_15.json & evaluation_report.json):**
  - Chạy `--evaluate` trực tiếp trên Neo4j trong `3.35s` đạt **`TP=50, FP=0, FN=0 -> Precision=1.0000, Recall=1.0000, F1=1.0000`** trên cả 7 quy tắc `R001–R007` (`19 CRITICAL, 31 HIGH`).
  - Bộ đối kháng & nhiễu (`test_adversarial_metrics.py`): Synthetic Baseline `50/50 (F1=1.0)`, Adversarial Evasion `10/10 (F1=1.0)`, Benign Noise `0 FP (FPR=0%)`, Combined `60/60 (F1=1.0)`.
- **`FinHRM-GNN v2` & `Hybrid Risk Ensemble`:**
  - Checkpoint training_metrics.json (`4.120` tác vụ đồ thị thực): `FinHRM_GNN_Full` đạt `Filtered MRR = 0.9976`, `OOD 4-hop MRR = 0.9959`, `Rule Violation = 0.85%`, `Node Risk ROC-AUC = 0.8716 / PR-AUC = 0.8293 / Macro-F1 = 0.7782`. Chấm live trên `5` finding Neo4j (`R001, R003, R004, R006, R007`) đều `model_status="loaded"`, `60.9–84.3ms` ấm (`R003 = 97.27/100`).
  - `Hybrid Risk Ensemble` (ensemble_meta.json): **Company `ROC-AUC = 0.8810, PR-AUC = 0.8493, Macro-F1 = 0.7892, Brier = 0.1400`**; **Invoice `ROC-AUC = 0.8371, PR-AUC = 0.6326, Macro-F1 = 0.7237, Brier = 0.1554`**; chấm live trên Neo4j đạt `47.6–71.1ms` ấm (`R006 = 98.41/100`).

---

## 6. Kết luận Thẳng thắn & Khuyến nghị Tiếp theo

1. **Tính nhất quán dữ liệu & sàng lọc:** Toàn bộ luồng từ **Tầng 1 → Tầng 4** vận hành đồng bộ, bảo mật (chặn XXE & `DETACH DELETE`), chỉ số `Precision / Recall / F1` ở `AUDIT_JSON`, `NL2DSL`, `SCHEMA_MAP`, `WEB_CHAT` và `Rule Engine` đều đạt **`0.86–1.00`**, và các kết quả vẫn được tách bạch thành **tín hiệu sàng lọc (`screening signals`)** phục vụ kiểm tra chứng từ gốc.
2. **Ba điểm hở còn lại cần lưu ý từ đợt kiểm định `15/12` (khớp với kết quả soát code trước đó):**
   - Trong `kg_extractor.py`, câu `finreflectkg` dài (`#15/20`) vượt trần `num_predict=1024` ở mức đoạn `1.400` ký tự bị rơi về `deterministic_fallback` (`n=0, e=0`), cho thấy nên bổ sung cơ chế tự tách nhỏ câu khi `done_reason == "length"`.
   - Khi văn bản tiếng Anh/Việt có nhiều thực thể cạnh nhau (`K04` — `Ms Jackson` vs `Health Services Union`), mô hình đôi khi gán nhầm chủ thể của tài khoản ngân hàng khiến bộ lọc `_ACCOUNT_ACTION_RE` loại bỏ cạnh để giữ Precision cao (`0.7500`), làm Recall còn ở mức `0.2400`.
   - Các lỗi tinh vi đã soát ở lượt trước (trùng tên biến `NOT EXISTS` trong `query_dsl.py`, `_mentions_node` với `BankAccount`/`Invoice`, guardrail không dấu trong `server.py`) hiện chưa được kích hoạt trong đợt chạy này vì bạn chọn **phương án A (đo nguyên trạng)**; có thể vá bổ sung bất cứ lúc nào nếu muốn nâng độ an toàn biên lên tối đa.

### Tệp Bằng chứng Thô (`DU LIEU KIEM TRA/15-12/results/`)
- e2e_flow_audit_2026_12_15.json (`17/17` chặng luồng 4 tầng)
- holdout_100_metrics_2026_12_15.json (`100` mẫu Holdout ẩn 5 chế độ)
- kg_pipeline_20_metrics_2026_12_15.json (`20` mẫu `KG_EXTRACT` qua pipeline `kg_extractor.py 14/12`)
- eval_legal_rag_dpo_live_2026_12_15.json (`16/16` Legal RAG + DPO live)
- live_e2e_33_2026_12_15.json (`33` kịch bản Live E2E bản `14/12`)
- suite_and_det_metrics_2026_12_15.json & evaluation_report.json
