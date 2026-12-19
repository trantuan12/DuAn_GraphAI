# Báo cáo Đánh giá Định lượng Toàn diện & Chỉ số Mô hình Hệ thống GraphAI (`13/12/2026`)

**Ngày lập báo cáo:** `13/12/2026` (Asia/Saigon)
**Phiên bản hệ thống:** GraphAI v2.4 (`main` tại commit `0f47a4e` + 5 bản vá runtime hậu thẩm định ngày `13/12/2026`)
**Mô hình ngôn ngữ trọng tâm:** `graphai-qwen38-27b` ([Tuantuan12/graphai-qwen38-27b-v4](https://huggingface.co/Tuantuan12/graphai-qwen38-27b-v4) — `Qwen/Qwen3.8-27B` SFT BF16 + Grounded DPO v4, lượng tử hóa `Q5_K_M`, `19.6 GB`, `num_ctx=8192`) triển khai trên **Modal `L40S 48GB`** (modal_ollama_server.py).
**Chính sách cô lập kiểm định:** Toàn bộ lượt chấm LLM đều gọi trực tiếp tới `graphai-qwen38-27b` trên Modal `L40S`; Ollama cục bộ trên máy trạm giữ nguyên trạng thái rỗng (`ollama list` = `0` mô hình), **không** dùng bất kỳ mô hình fallback nhỏ (`3B`/`4B`) nào.
**Hạ tầng Neo4j & Dashboard trực tuyến khi đo:** `29.675` nút, `65.216` cạnh, `3.311` hóa đơn giám sát, `57` cảnh báo từ `8` quy tắc (`R001–R008`), tổng giá trị hóa đơn cảnh báo **`452.506.490.292 VNĐ`**.

---

## 1. Tóm tắt Điều hành & Bảng điểm Tổng hợp Toàn Hệ thống (Executive Scorecard)

Hệ thống GraphAI sử dụng kiến trúc **Neuro-Symbolic 4 tầng** kết hợp **3 lớp mô hình chấm điểm/suy luận** bổ trợ lẫn nhau (tất định — đồ thị nơ-ron/GBDT — LLM đa chế độ). Bảng dưới đây tổng hợp toàn bộ chỉ số định lượng thu được sau khi chạy kiểm thử đầy đủ ngày `13/12/2026`:

| Thành phần / Mô hình | Tập dữ liệu kiểm định | Chỉ số cốt lõi (`Precision / Recall / F1` hoặc `AUC / Accuracy`) | Chỉ số phụ trợ & Độ tin cậy | Độ trễ thực thi | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| **1. `Qwen3.8-27B` (`AUDIT_JSON`)** | `20` mẫu holdout ẩn (`HOLD:7 / REVIEW:7 / ESCALATE:6`) + `7` Neo4j live | **Decision Acc = `1.0000` (`20/20`)**, **Macro-F1 = `1.0000`**, **Ref-Citation P/R/F1 = `0.9619 / 0.9439 / 0.9528`** | Node/Edge Pointer Prec = **`1.0000`**, Brier = **`0.0237`**, `7/7` Neo4j live PASS, `0` CJK, `0` `<think>` | `P50 = 8.53s` *(holdout)*; `17.56–27.48s` *(E2E 4-agent)* | **ĐẠT XUẤT SẮC** |
| **2. `Qwen3.8-27B` (`NL2DSL`)** | `20` mẫu holdout (`10` Logical + `8` Cypher + `2` Repair) + `10` Neo4j live | **Relation Micro-P/R/F1 = `1.0000 / 1.0000 / 1.0000`** (`TP=23, FP=0, FN=0` holdout; `TP=20, FP=0, FN=0` live) | Syntax = **`100%`**, Ontology = **`100%`**, Read-Only = **`100%`**, Exact Match = **`95%`** holdout / **`10/10` Neo4j `200`** | `P50 = 2.29s` *(holdout)*; `P50 = 2.20s` *(live)* | **ĐẠT XUẤT SẮC** |
| **3. `Qwen3.8-27B` (`SCHEMA_MAP`)** | `20` mẫu holdout (`12` POS + `8` NEG) + `3` live đa ngôn ngữ | **Field Micro-P/R/F1 = `0.9710 / 0.9710 / 0.9710`** (`TP=67, FP=2, FN=2, TN=249`) | Exact Schema = **`90%`** (`18/20`), Neg-Abstention Specificity = **`100%`** (`FPR=0%`), `0` cột bịa, `0` `seller==buyer`, `3/3` live PASS | `P50 = 4.17s` *(holdout)*; `4.10–4.93s` *(live)* | **ĐẠT XUẤT SẮC** |
| **4. `Qwen3.8-27B` (`WEB_CHAT` + Guardrails)** | `20` mẫu holdout + `16` ca `eval_legal_rag_dpo.py` + `8` E2E live | **Refusal P/R/F1 = `1.0000 / 1.0000 / 1.0000`** (`TP=6, FP=0, FN=0, TN=14` holdout; `TP=4, FP=0, FN=0, TN=10` DPO), **Legal Citation P/R/F1 = `1.0000 / 1.0000 / 1.0000`**, **Token F1 = `0.8596`** | Answerable Specificity = **`100%`**, `16/16` (`100%`) `eval_legal_rag_dpo.py`, `8/8` (`100%`) live E2E; Guardrail `off_topic` & `injection` chặn **0-token** trong `78–80ms` | `P50 = 4.24s` *(holdout)*; `78ms–12.61s` *(live)* | **ĐẠT XUẤT SẮC** |
| **5. `Qwen3.8-27B` (`KG_EXTRACT`)** | `20` mẫu holdout (CafeF VN, FinRED, FinReflectKG, CUAD, Kleister) + `5` live | **Entity Micro-P/R/F1 = `0.6000 / 0.6250 / 0.6122`**, **Triple Micro-P/R/F1 = `0.2188 / 0.2800 / 0.2456`** *(xem phân tích chi tiết Mục 3.5)* | Verbatim Span Exact Grounding = **`100%` (`32/32`)**, `review_status` Agreement = **`100%`**, Empty-Edge Specificity = **`100%` (`FPR=0%`)**, JSON Valid = **`90%`**; live `K05` tăng từ `1 -> 7/7` cạnh | `P50 = 9.44s` *(holdout)*; `1.32–36.96s` *(live)* | **KHÁ — CẦN LƯU Ý** |
| **6. Tổng hợp 33 ca E2E Hậu vá lỗi** | Toàn bộ 33 kịch bản Live Dashboard + Neo4j (`Track 1–4`) | **Pass chung = `31/33` (`93.94%`)**, tăng **`+12.12%`** so với trước vá (`27/33 = 81.82%`) | Track 1 `7/7`, Track 2 `8/8`, Track 3 `10/10`, Track 4 SM `3/3`, Track 4 KG `3/5` (`K02` & `K05` đã sửa) | `P50 = 4.89s`, `Mean = 9.60s`, `P95 = 27.48s` | **CẢI THIỆN MẠNH** |
| **7. Rule Engine (Tầng 2B Tất định)** | Live Neo4j `--evaluate` (`50` ca) + Bộ Adversarial & Benign Noise (`60` ca) | **Baseline P/R/F1 = `1.0000 / 1.0000 / 1.0000`** (`TP=50, FP=0, FN=0`), **Combined Stress P/R/F1 = `1.0000 / 1.0000 / 1.0000`** (`TP=60, FP=0, FN=0`) | Benign Noise `0` False Positive (`100%` Specificity); Adversarial Evasion `10/10` (`F1=1.0000`) | `2.28s` toàn bộ Neo4j | **ĐẠT CHUẨN TẤT ĐỊNH** |
| **9. `Hybrid Risk Ensemble` (LGB+XGB+GNN)** | Tập test thực tế: `1.486` Company (`614` `+`) & `674` Invoice (`177` `+`) + `5` ca live | **Company ROC-AUC = `0.8810`, PR-AUC = `0.8493`, Macro-F1 = `0.7892`**; **Invoice ROC-AUC = `0.8371`, PR-AUC = `0.6326`, Macro-F1 = `0.7237`** | Company Brier = **`0.1400`**, Invoice Brier = **`0.1554`**; vượt mọi mô hình đơn lẻ (`LGB`, `XGB`, `GNN`) ở tầng Company | `53.6–63.7ms`/cụm *(Neo4j live)* | **ĐẠT CHUẨN KỸ THUẬT** |
| **10. Bộ kiểm thử Kỹ thuật Repo** | `5` phân hệ Python + Frontend JS (`node --check` & `test_dashboard.js`) | **`351/351` Python tests PASS (`100%`)** + **`2/2` JS checks PASS (`100%`)** | `T1: 26`, `T2A: 36`, `T2B: 151`, `T3+T4: 27`, `Regression: 111` | `~182s` tổng hợp | **SẠCH 100%** |

---

## 2. Phương pháp luận & Công thức các Chỉ số Đánh giá

Để phục vụ trích dẫn học thuật và bảo vệ đồ án, các chỉ số trong báo cáo được tính nghiêm ngặt theo các công thức chuẩn sau:

1. **Precision, Recall và $F_1$-Score (nhị phân / vi mô / vĩ mô):**
   $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   - **Micro-$F_1$:** Cộng dồn $TP, FP, FN$ trên toàn bộ mẫu/trường (`SCHEMA_MAP` slot-level, `NL2DSL` predicate-level, `KG_EXTRACT` entity/triple-level) trước khi chia.
   - **Macro-$F_1$ (3 lớp `REVIEW`, `HOLD`, `ESCALATE` ở `AUDIT_JSON`):** Tính $F_{1,c}$ riêng cho từng lớp $c \in \{1..C\}$ rồi lấy trung bình cộng không trọng số:
     $$\text{Macro-}F_1 = \frac{1}{C}\sum_{c=1}^{C} F_{1,c}, \qquad \text{Weighted-}F_1 = \frac{\sum_{c=1}^{C} n_c \cdot F_{1,c}}{\sum_{c=1}^{C} n_c}$$

2. **Specificity (Độ đặc hiệu) & False Positive Rate (FPR — Tỷ lệ báo động giả):**
   $$\text{Specificity} = \frac{TN}{TN + FP}, \qquad \text{FPR} = \frac{FP}{TN + FP} = 1 - \text{Specificity}$$
   Dùng để đo khả năng **không gắn nhãn bừa** trên bảng dữ liệu âm tính (`SCHEMA_MAP NEG`), đoạn văn không có quan hệ (`KG_EXTRACT` bẫy đồng xuất hiện), câu hỏi trả lời được (`WEB_CHAT` không từ chối oan) và giao dịch hợp pháp (Rule Engine Benign Noise).

3. **Chỉ số Grounding & An toàn Neuro-Symbolic:**
   - **Node / Edge Citation Pointer Precision:** Tỷ lệ ID nút/cạnh do LLM trích dẫn thực sự tồn tại trong `evidence_context` đầu vào (`0%` bịa ID).
   - **Verbatim `evidence_span` Grounding Rate:** Tỷ lệ cạnh `KG_EXTRACT` có chuỗi `evidence_span` khớp nguyên văn `100%` chuỗi con trong `source_text`.
   - **Brier Score:** $\text{Brier} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2$, đo sai số bình phương trung bình của xác suất/độ tin cậy hiệu chuẩn ($\hat{p}_i \in [0,1]$ so với nhãn thực $y_i \in \{0,1\}$; càng nhỏ càng tốt).
   - **Phân bố Độ trễ (`P50`, `P95`):** Giá trị trung vị (`P50`) và bách phân vị thứ 95 (`P95`), tách biệt rõ lượt làm nóng container Modal (`cold start ~100–138s`) và trạng thái ấm (`warm`).

---

## 3. Đánh giá Định lượng `graphai-qwen38-27b` trên Tập Holdout Ẩn (`100` mẫu / `5` chế độ)

Tập nguồn holdout_eval.jsonl gồm `1.250` mẫu ẩn hoàn toàn (`cross_split_group_overlap = 0`, `duplicate_sft_prompts = 0`, `forbidden_key_leaks = 0` xác nhận tại manifest_v4.json). Từ tập này, bộ benchmark trích mẫu phân tầng ngẫu nhiên cố định (`seed=42`) gồm **`100` mẫu (`20` mẫu/chế độ)** và gọi trực tiếp tới `graphai-qwen38-27b` trên Modal `L40S` (`temperature=0.0`, `"think": false`). Kết quả chi tiết lưu tại holdout_100_metrics_2026_12_13.json:

- **Tỷ lệ hoàn tất kết nối:** **`100/100` (`0` lỗi HTTP/timeout)** trong `670s` (`11 phút 10 giây`).
- **Tỷ lệ rò rỉ chữ Hán/Nhật/Hàn (`CJK Leak`):** **`0 / 100` (`0.00%`)** trên cả 5 chế độ.
- **Tỷ lệ rò rỉ thẻ `<think>`:** **`0 / 100` (`0.00%`)**.

### 3.1. Bảng Tổng hợp 5 Chế độ (`100` mẫu Holdout ẩn)

| Chế độ (`n=20/mode`) | `JSON Valid` | Chỉ số Chính xác / Khớp chuẩn | `Precision` | `Recall` | `F1-Score` | `Specificity / FPR` | `Latency Mean / P50 / P95` |
| --- | :---: | --- | :---: | :---: | :---: | :---: | --- |
| **`AUDIT_JSON`** | **`100%`** | Decision Acc = **`100%`** (`20/20`), Schema = **`100%`**, Citation Valid = **`100%`** | **`1.0000`** *(Macro)* / **`0.9619`** *(Ref-Cite)* | **`1.0000`** *(Macro)* / **`0.9439`** *(Ref-Cite)* | **Macro-F1 = `1.0000`**, Ref-Cite F1 = **`0.9528`** | Brier = **`0.0237`**, Node/Edge Ptr = **`1.0000`** | `8.25s` / `8.53s` / `9.08s` |
| **`NL2DSL`** | **`100%`** | Syntax = **`100%`**, Ontology = **`100%`**, Read-Only = **`100%`**, Exact = **`95%`** | **`1.0000`** *(Rel Micro)* | **`1.0000`** *(Rel Micro)* | **`1.0000`** *(Rel Micro & Label)* | Cypher Label F1 = **`1.0000`** | `2.53s` / `2.29s` / `3.73s` |
| **`SCHEMA_MAP`** | **`100%`** | Exact Schema = **`90%`** (`18/20`), `0` cột bịa, `0` `seller==buyer` | **`0.9710`** *(Field Micro)* | **`0.9710`** *(Field Micro)* | **`0.9710`** *(Field Micro)* | Neg-Abstention **Spec = `1.0000`**, **`FPR = 0.0000`** | `4.46s` / `4.17s` / `5.44s` |
| **`WEB_CHAT`** | *N/A (Văn bản)* | Refusal Acc = **`100%`** (`20/20` phân tách đúng), Legal Cit = **`100%`** | **Refusal = `1.0000`**, **Token = `0.8396`**, **Legal = `1.0000`** | **Refusal = `1.0000`**, **Token = `0.8959`**, **Legal = `1.0000`** | **Refusal = `1.0000`**, **Token = `0.8596`**, **Legal = `1.0000`** | Answerable **Spec = `1.0000`**, **`FPR = 0.0000`** | `5.87s` / `4.24s` / `9.33s` |
| **`KG_EXTRACT`** | `90%` (`18/20`) | Span Exact = **`100%`** (`32/32`), HITL `review_status` = **`100%`** | Entity = **`0.6000`**, Triple = **`0.2188`** | Entity = **`0.6250`**, Triple = **`0.2800`** | Entity = **`0.6122`**, Triple = **`0.2456`** | Empty-Edge **Spec = `1.0000`**, **`FPR = 0.0000`** | `11.60s` / `9.44s` / `31.17s` |

### 3.2. Chi tiết `AUDIT_JSON`: Ma trận Nhầm lẫn 3 Lớp & Phân rã Lỗi (`decompose_errors`)

| Nhãn thực \ Dự đoán (`n=20`) | `REVIEW` | `HOLD` | `ESCALATE` | `INVALID` | Support | `Precision` | `Recall` | `F1-Score` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`REVIEW`** | **`7`** | `0` | `0` | `0` | `7` | `1.0000` | `1.0000` | **`1.0000`** |
| **`HOLD`** | `0` | **`7`** | `0` | `0` | `7` | `1.0000` | `1.0000` | **`1.0000`** |
| **`ESCALATE`** | `0` | `0` | **`6`** | `0` | `6` | `1.0000` | `1.0000` | **`1.0000`** |
| **Tổng / Trung bình** | `7` | `7` | `6` | `0` | **`20`** | **Macro = `1.0000`** | **Macro = `1.0000`** | **Macro/Weighted = `1.0000`** |

- **Phân rã nguyên nhân lỗi theo chuẩn eval_rigorous.py (`decompose_errors`):**
  - `correct`: **`20 / 20` (`100.0%`)**
  - `schema_error`: `0` (`0.0%`)
  - `citation_error`: `0` (`0.0%`)
  - `retrieval_missing_evidence`: `0` (`0.0%`)
  - `reasoning_decision_error`: `0` (`0.0%`)
- **Đối sánh tiến hóa với các phiên bản `v2` / `v3` cũ trong model_comparison.json:**

| Phiên bản LLM | Tập kiểm định Held-out | Decision Accuracy | Macro-F1 (3 lớp) | Schema Pass Rate | Citation Pass Rate | Nhận xét |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **`v2` (Qwen cũ — `model_comparison.json`)** | `8` ca held-out | `1.0000` *(chẩn đoán `0.375`)* | `0.3333` *(chẩn đoán `0.1818`)* | `1.0000` *(chẩn đoán `0.75`)* | `1.0000` *(chẩn đoán `0.75`)* | Bị lệch đơn lớp, không đủ chuẩn Dashboard |
| **`v3` (`model_comparison.json`)** | `8` ca held-out | `0.8750` *(chẩn đoán `0.75`)* | `0.3111` *(chẩn đoán `0.5714`)* | `0.8750` *(chẩn đoán `0.50`)* | `0.8750` *(chẩn đoán `0.50`)* | Chỉ nghiên cứu thêm lớp `HOLD` |
| **`v4` Colab Checkpoint 5 (`sft_plus_dpo`)** | `150` ca/mode (`750` tổng) | `0.9467` *(`AUDIT_JSON`)* | — | *`NL2DSL: 1.00`, `SCHEMA_MAP: 0.9667`, `WEB_CHAT: 1.00`, `KG_EXTRACT: 0.9133`* | — | Trung bình **5 chế độ = `96.53%`** |
| **`v4` `graphai-qwen38-27b` (`13/12/2026`)** | **`20` ca `AUDIT_JSON` cân bằng 3 lớp** | **`1.0000` (`20/20`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** *(Ref-Cite F1 `0.9528`)* | Khắc phục triệt để sụp đổ 3 lớp, vượt xa `v2`/`v3` |

### 3.3. Chi tiết `NL2DSL` & `SCHEMA_MAP` (`40` mẫu Holdout)

- **`NL2DSL` (`20` mẫu = `10` Logical + `8` Cypher + `2` Repair):**
  - Toàn bộ **`12/12`** câu Logical & Repair phân tích thành công qua `parse_dsl()` và biên dịch qua `compile_to_cypher()` không lỗi ontology (`Relation TP=18, FP=0, FN=0 -> F1=1.0000`).
  - Toàn bộ **`8/8`** câu Cypher chỉ đọc (`Read-Only = 100%`, không `CREATE/MERGE/DELETE/SET/DROP`) đạt `Relation TP=5, FP=0, FN=0` và `Label TP=5, FP=0, FN=0` (`F1=1.0000`). Mẫu duy nhất không khớp chuỗi tuyệt đối là `HOLD-NL2DSL-SFT-CYPHER-1844`, trong đó mô hình sinh biến `(a:User)-[:INTERACTED]->(n:User)` tương đương hoàn toàn về ngữ nghĩa với `(u1:User)-[:INTERACTED]->(u2:User)` trong đáp án tham chiếu.
- **`SCHEMA_MAP` (`20` mẫu = `12` POS + `8` NEG):**
  - Trên `320` cặp trường đích (`16` trường × `20` bảng): **`TP=67, FP=2, FN=2, TN=249`** -> `Precision = 0.9710`, `Recall = 0.9710`, `F1 = 0.9710`.
  - Cả **`8/8` bảng âm tính** (`NEG_WTQ_*`, không phải hóa đơn) đều trả về toàn bộ `null` -> **`Specificity = 1.0000`, `FPR = 0.0000`**.
  - Hai ca chưa khớp 100% là `EU_TED_OCDS_BUYER_PROFILES-0037` (thiếu 1 trường: `P=1.0, R=0.8, F1=0.8889`) và `ICIJ_OFFICERS-0029` (`TP=1, FP=2, FN=1, F1=0.4000`), nhưng đều giữ `0` cột bịa và `0` xung đột `seller == buyer`.

### 3.4. Chi tiết `WEB_CHAT` (`20` mẫu Holdout phân tầng)

- **Phân loại Từ chối trung thực (`Refusal Detection`):** `6` mẫu `web_chat_vn_unanswerable_refusal` (positive) và `14` mẫu trả lời được (`legal`, `live_state`, `convfinqa`, `fsvn`) đạt **`TP=6, FP=0, FN=0, TN=14`** -> **`Precision = 1.0000, Recall = 1.0000, F1 = 1.0000, Specificity = 1.0000`**.
- **Trích dẫn pháp lý (`Legal Citation`):** **`TP=8, FP=0, FN=0 -> Precision = 1.0000, Recall = 1.0000, F1 = 1.0000`**.
- **Chất lượng diễn đạt (`Token-level` vs đáp án chuẩn):** `Precision = 0.8396`, `Recall = 0.8959`, **`Token F1 = 0.8596`**.
- **Độ phủ con số (`Numeric Grounding Recall = 0.4091`) — Giải thích thẳng thắn:** Trong `12` mẫu chứa con số, **`11/12` mẫu đạt cao** (các ca pháp lý đạt `5/5`, `4/4`, `3/3`, `3/3`; `ConvFinQA-0107` đạt `4/4`; `ConvFinQA-0626` đạt `2/3`), duy nhất 1 ngoại lệ là **`HOLD-WEB_CHAT-SFT-WEB-FSVN-0110`** (BCTC Traphaco 2024): đáp án chuẩn liệt kê dày đặc `30` chỉ tiêu con số còn mô hình tóm tắt dòng tiền súc tích nên `num_tp=0, num_fn=30`, kéo pooled recall xuống `0.4091`. Nếu loại riêng mẫu tóm tắt bảng dài này, numeric recall trên các mẫu còn lại đạt **`27 / 36 = 75.00%`**.

### 3.5. Chi tiết `KG_EXTRACT` (`20` mẫu Holdout) & Nguyên nhân chênh lệch `Triple F1`

- **Điểm mạnh đã kiểm chứng:** **`100%` (`32/32`) cạnh sinh ra có `evidence_span` khớp nguyên văn `100%` chuỗi con trong `SOURCE_TEXT`**, **`100%` `review_status` hợp lệ và khớp nhãn chuẩn**, **`3/3` (`100%`) bẫy không-cạnh giữ `FPR = 0.0000`**, thực thể đạt **`Entity Micro-F1 = 0.6122`** (`P=0.6000, R=0.6250`).
- **Vì sao `Relation Triple Micro-F1 = 0.2456` và `JSON Valid = 0.90` trên tập holdout thô?** Phân tích trực tiếp log trong holdout_100_metrics_2026_12_13.json cho thấy **3 nguyên nhân kỹ thuật rõ ràng** (không che giấu):
  2. **So khớp nhãn bạc nghiêm ngặt (`Strict Triple Match`):** Trên `kg_extract_cafef_vn` (`CAFEF-BCTC-029_p156`: `node_tp=9/10`, `span_exact=9/9`) hay `finred`, nhãn bạc chuẩn chỉ gán 1 kiểu tên `ent_main` chung (`"CÔNG BỐ THÔNG TIN..."`) hoặc đổi chiều/gắn nhãn quan hệ hẹp hơn (`DIRECTS` vs `RELATED_PARTY`), trong khi mô hình trích nhiều cạnh hợp lệ có trích dẫn nguyên văn từ ngữ cảnh, làm phép đếm `edge_fp` tăng mạnh (`FP=25`) dù trích dẫn thực tế đúng văn bản.
  3. **Chạy gọi đơn phát (chưa qua Sentence-Chunking của `kg_extractor.py`):** Bước 3 đo trực tiếp lời gọi thô tới `27B`, chưa qua bộ tách câu `_split_kg_sentences` & gộp bí danh `_merge_kg_payloads` vốn đã cải thiện mạnh khả năng rút trích dày ở Bước 4 (`K05`: `1 -> 7/7` cạnh).

---

## 4. Đánh giá Thực tế End-to-End (`33` ca Live Neo4j + Dashboard) & So sánh Trước/Sau 5 Bản vá

### 4.1. Bộ thẩm định Adversarial Legal RAG + DPO (`eval_legal_rag_dpo.py`)

Chạy nguyên bản eval_legal_rag_dpo.py ở chế độ `copilot-inprocess` gọi live tới `graphai-qwen38-27b` trên Modal `L40S` (dữ liệu thô: eval_legal_rag_dpo_live_2026_12_13.json):

- **Tổng kết quả:** **`16 / 16 PASS (100.00%)`** (`14/14` phản hồi trực tiếp `ollama_live` từ `graphai-qwen38-27b`, cộng `2` smoke `NL2DSL`). Tổng thời gian `219.16s` (bao gồm cold start ở `TRAP_09`: `137.53s`; 13 ca ấm tiếp theo: `3.12s – 11.92s`, trung vị ~`5.9s`).
- **Ma trận Từ chối (`Refusal Confusion Matrix`):** **`TP=4, FP=0, FN=0, TN=10`** -> **`Refusal Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`, `Answerable Specificity = 1.0000`**.
- **Hậu kiểm Điều luật Tiếng Việt (`verify_legal_citations`):** **`8 / 8 (100.00%)`** (`verification_status == "verified"` trên toàn bộ `DLG_A_T3`, `LEGAL_OPEN_01..06`, `LEGAL_FINDING_R001`, và chặn đúng `TRAP_09` Điều 17 TT 78/2021).

### 4.2. So sánh Trước và Sau 5 Bản vá trên `33` Kịch bản Live E2E (`Dashboard + Neo4j`)

Đối chiếu kết quả trước vá (tham_dinh_qwen38_27b_graphai_full.json) và sau vá toàn phần (live_e2e_33_postfix_2026_12_13.json):

| Track Kiểm định E2E | Trước 5 Bản vá (`Pass/Total`) | Sau 5 Bản vá (`Pass/Total`) | Biến động Chỉ số Định lượng & Hành vi |
| --- | :---: | :---: | --- |
| **Track 1 — `AUDIT_JSON` Live Neo4j (`R001–R008`)** | `6/7` (`85.7%`) | **`7/7` (`100.0%`)** | Hết 100% rò rỉ chữ Hán (`'鹉'` ở `R003` -> **`0` CJK**), `num_predict=896`, Node/Edge Pointer Prec = **`1.0000`**, `5 ESCALATE / 2 HOLD` (`conf=0.72–0.96`). |
| **Track 2 — `WEB_CHAT` + Guardrails (`W01–W08`)** | `7/8` (`87.5%`) | **`8/8` (`100.0%`)** | `W07` (`79.64ms`) & `W08` (`77.98ms`) chặn **0-token** qua Guardrails (`guardrail_off_topic`, `guardrail_blocked`); `W01–W06` `100%` grounded KPI (`29.675` nút / `3.311` HĐ) & `LEGAL_RAG_CONTEXT` verified. |
| **Track 3 — `NL2DSL -> Neo4j 200` (`N01–N10`)** | `8/10` (`80.0%`) | **`10/10` (`100.0%`)** | **Relation P/R/F1 tăng từ `1.00 / 0.80 / 0.8889` (`[16,0,4]`) lên `1.0000 / 1.0000 / 1.0000` (`[20,0,0]`)**; `N08` hết timeout (`2.53s`), `N09` hỗ trợ đầy đủ `NOT EXISTS` (`2.21s`), `N05` hết literal thừa (`2.13s`), **`10/10` Neo4j `HTTP 200`**. |
| **Track 4A — `KG_EXTRACT` (`K01–K05`)** | `3/5` (`60.0%`) | **`3/5` (`60.0%`)** | Chất lượng nội tại tăng rõ rệt: **`K02` PASS** (`3` nút, `accepted=1, pending=1` đúng HITL), **`K05` tăng từ `1 -> 7/7 accepted edges` (`8` nút)**, `100%` `evidence_span` khớp nguyên văn. Còn 2 điểm rớt: `K01` (bảng markdown không có câu tự sự -> `0` nút) và `K03` (`accepted_count=0`, `pending=2` cạnh `REGISTERED_AT` công ty–thành phố trong từng câu đơn, **không** bịa cạnh đồng xuất hiện giữa 2 công ty). |
| **Track 4B — `SCHEMA_MAP` (`S01–S03`)** | **`3/3` (`100.0%`)** | **`3/3` (`100.0%`)** | Bảo toàn `100%`: `S01` tiếng Nhật (`4` cột), `S02` chống `fraud_label`/`risk_label` (`5` cột), `S03` bảng thời tiết (`0` cột), `0` cột bịa, `0` `seller==buyer`. |
| **TỔNG CỘNG E2E (`33` kịch bản)** | **`27/33` (`81.82%`)** | **`31/33` (`93.94%`)** | **Tăng `+12.12 điểm %` (`P50 = 4.89s`, `Mean = 9.60s`, `P95 = 27.48s`)**. |

---

## 5. Đánh giá Các Mô hình Chấm điểm Bổ trợ (Tầng 2 & Tầng 3)

### 5.1. Tầng 2B: Bộ Quy tắc Tất định (`Rule Engine R001–R008`)

Chạy trực tiếp trên Neo4j live qua run_rule_engine.py (`--evaluate`, read-only, kết quả lưu tại evaluation_report.json) và bộ kiểm thử đối kháng test_adversarial_metrics.py:

| Quy tắc / Kịch bản Kiểm định | `TP` | `FP` | `FN` | `Precision` | `Recall` | `F1-Score` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R001 — CIRCULAR_INVOICING` (Live Neo4j) | `4` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R002 — SHARED_BANK_COLLUSION` (Live Neo4j) | `7` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R003 — SPLIT_INVOICING` (Live Neo4j) | `12` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R004 — SHELL_COMPANY` (Live Neo4j) | `5` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R005 — DUPLICATE_INVOICE` (Live Neo4j) | `6` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R006 — BLACKLISTED_COMPANY` (Live Neo4j) | `6` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| `R007 — THREE_WAY_MISMATCH` (Live Neo4j) | `10` | `0` | `0` | `1.0000` | `1.0000` | **`1.0000`** |
| **Tổng Hợp Tập Baseline (`Seed 42`, `2.28s`)** | **`50`** | **`0`** | **`0`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **Adversarial Evasion Suite (Né luật 7–8 hop / 20.000.001đ / viết tắt)** | **`10`** | **`0`** | **`0`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **Benign Operational Noise (Cổng thu hộ 15 DN + Giao từng đợt)** | `0` | **`0`** | `0` | *(`0` báo động giả)* | *N/A* | **`FPR = 0.0000`** |
| **Combined Realistic Benchmark (Tổng hợp)** | **`60`** | **`0`** | **`0`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

> *Lưu ý học thuật:* Điểm `F1 = 1.0000` của Rule Engine phản ánh chính xác hành vi tất định trên tập kịch bản chuẩn và đối kháng đã mã hóa; để đánh giá khả năng khái quát hóa trên cấu trúc gian lận/rửa tiền thực tế chưa từng thấy, GraphAI sử dụng thêm **`FinHRM-GNN v2`** và **`Hybrid Risk Ensemble`** bên dưới.

### 5.2. Mô hình Đồ thị Nơ-ron `FinHRM-GNN v2` (`516.471` tham số, `2.01 MB`)

Trích xuất từ training_metrics.json (huấn luyện trên `4.120` tác vụ đồ thị thực tế không nhãn rò rỉ từ `ICIJ Offshore Leaks`, `UK HMRC Procurement`, `Elliptic Bitcoin AML` & `OpenSanctions`):

| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MLP_NoGraph`** *(Baseline không đồ thị)* | `0.3417` | `0.1999` | `0.3864` | `0.1338` | `0.8372` | `0.7895` | `0.7446` | `32.30%` | `0.0000` |
| **`GNN_1Pass_GNNQE`** *(1 lượt truyền tin)* | `0.9964` | `0.9958` | `0.9963` | `0.9918` | `0.8748` | `0.8341` | `0.7791` | `7.22%` | `0.8247` |
| **`FinHRM_GNN_NoRule`** *($\lambda_{\text{rule}}=0$)* | `0.9959` | `0.9949` | `0.9968` | `0.9899` | **`0.8770`** | **`0.8361`** | **`0.7796`** | `6.70%` | `0.8221` |
| **`FinHRM_GNN_Full`** *($\lambda_{\text{rule}}=0.65$, Checkpoint chính)* | **`0.9976`** | **`0.9972`** | **`0.9977`** | **`0.9959`** | `0.8716` | `0.8293` | `0.7782` | **`0.85%`** | `0.8144` |

- **Kiểm chứng nạp & suy luận trực tiếp trên `5` cụm finding Neo4j (suite_and_det_metrics_2026_12_13.json):** Nạp thành công `model_status = "loaded"`, `act_steps = 2`, điểm sàng lọc `65.73` (`R004`) đến `97.27` (`R003`), độ trễ ấm **`57.87–73.97 ms`** (lượt đầu cold `193.76 ms`).

### 5.3. Tổ hợp `Hybrid Risk Ensemble` (`LightGBM + XGBoost + FinHRM-GNN v2`, Platt Calibration)

Trích xuất từ ensemble_meta.json trên 2 tầng thực thể thực tế tách biệt:

| Tác vụ / Tập Test Thực tế | Mô hình | `ROC-AUC` | `PR-AUC` | `Macro-F1` | `Brier Score` | `Elliptic AUC` | `ICIJ AUC` | `UK HMRC AUC` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Company Risk** (`n=1.486`, `614` `+`, `thr=0.55`) | `FinHRM-GNN v2` | `0.8737` | `0.8271` | `0.7750` | `0.1480` | **`0.7992`** | `0.8928` | `1.0000` |
| **Company Risk** *(0.55 LGB / 0.20 XGB / 0.25 GNN)* | `LightGBM` | `0.8715` | `0.8435` | `0.7674` | `0.1439` | `0.7722` | `0.9005` | `1.0000` |
| **Company Risk** | `XGBoost` | `0.8732` | `0.8400` | `0.7690` | `0.1439` | `0.7891` | `0.8961` | `1.0000` |
| **Company Risk** | **`Hybrid Ensemble`** | **`0.8810`** | **`0.8493`** | **`0.7892`** | **`0.1400`** | `0.7934` | **`0.9036`** | **`1.0000`** |
| **Invoice Risk** (`n=674`, `177` `+`, `thr=0.375`) | `FinHRM-GNN v2` *(untrained head)* | `0.3933` | `0.2145` | `0.4372` | `0.3078` | `0.4008` | — | `0.2251` |
| **Invoice Risk** *(0.20 LGB / 0.80 XGB / 0.00 GNN)* | `LightGBM` | `0.8094` | `0.6163` | `0.6714` | **`0.1529`** | `0.7468` | — | `1.0000` |
| **Invoice Risk** | `XGBoost` | **`0.8423`** | **`0.6411`** | **`0.7266`** | `0.1535` | **`0.7892`** | — | **`1.0000`** |
| **Invoice Risk** | **`Hybrid Ensemble`** | **`0.8371`** | **`0.6326`** | **`0.7237`** | `0.1554` | `0.7830` | — | **`1.0000`** |

- **Kiểm chứng trực tiếp trên Neo4j (`suite_and_det_metrics_2026_12_13.json`):** `Hybrid Ensemble` đạt **`53.60–63.70 ms`** ấm/cụm (khởi tạo TreeSHAP lượt đầu `3.94s`), chấm `R006 Blacklisted = 98.41/100` và `R003 Split Invoicing = 65.94/100`.

---

## 6. Nhật ký Câu lệnh Kiểm thử & Tái lập (`13/12/2026`)

| Hạng mục Kiểm thử | Câu lệnh / Kịch bản thực thi | Kết quả | Thời lượng | Tệp Bằng chứng Thô |
| --- | --- | --- | :---: | --- |
| Unit Tests Tầng 1 | `.\.venv\Scripts\python.exe -m unittest discover -s Tang_1_Data_Ingestion -p "test_*.py" -v` | **`26/26` PASS (`Exit 0`)** | `2.33s` | — |
| Unit Tests Tầng 2A | `.\.venv\Scripts\python.exe -m unittest discover -s Tang_2_Graph_Engine/Task_2A -p "test_*.py"` | **`36/36` PASS (`Exit 0`)** | `0.86s` | — |
| Unit + Adversarial Tests Tầng 2B | `.\.venv\Scripts\python.exe -m unittest discover -s Tang_2_Graph_Engine/Task_2B/tests -p "test_*.py"` | **`151/151` PASS (`Exit 0`)** | `0.62s` | — |
| Unit Tests Tầng 3 & Tầng 4 | `.\.venv\Scripts\python.exe -m unittest Tang_3_Multi_Agent/test_pretraining_pipeline.py Tang_4_Dashboard/test_server.py` | **`27/27` PASS (`Exit 0`)** | `7.23s` | — |
| Regression Suites Toàn hệ thống | `.\.venv\Scripts\python.exe -m unittest discover -s tests_regression -p "test_*.py"` | **`111/111` PASS (`Exit 0`)** | `170.33s` | — |
| Frontend JS Syntax & Smoke | `node --check Tang_4_Dashboard/static/js/app.js; node Tang_4_Dashboard/test_dashboard.js` | **PASS (`Exit 0`)** | `<1s` | — |
| Rule Engine Live Evaluation & GNN/Ensemble | Wrapper `run_step1_eval.py` -> `run_rule_engine.py --evaluate` + GNN/Ensemble | **`50/50` (`F1=1.0`), `5/5` GNN+Ens** | `18s` | suite_and_det_metrics_2026_12_13.json, evaluation_report.json |
| Legal RAG + DPO Harness Live (`Modal L40S`) | `eval_legal_rag_dpo.py` (`mode="copilot-inprocess"`, `model="graphai-qwen38-27b"`) | **`16/16` PASS (`Refusal F1=1.0`)** | `219.16s` | eval_legal_rag_dpo_live_2026_12_13.json |
| **100-Case Stratified Unseen Holdout (`Modal L40S`)** | `run_holdout_metrics_benchmark.py` (`20`/mode × `5` chế độ từ `holdout_eval.jsonl`) | **`100/100` hoàn tất (`0` CJK, `0` `<think>`)** | `670s` | holdout_100_metrics_2026_12_13.json |
| **33-Case Live E2E Post-Fix (`Dashboard + Neo4j`)** | `run_live_e2e_33_postfix.py` (đối chiếu trước vá `tham_dinh_qwen38_27b_graphai_full.json`) | **`31/33` PASS (`93.94%`, vs `27/33`)** | `316.73s` | live_e2e_33_postfix_2026_12_13.json |
| Trạng thái Ollama cục bộ | `ollama list` | **Rỗng (`0` mô hình cục bộ)** | `<1s` | — |

---

## 7. Đánh giá Trung thực về Giới hạn, Phân tách Nguồn Dữ liệu & Gợi ý Báo cáo

1. **Phân tách trung thực 3 nguồn dữ liệu (tránh nhầm lẫn khi bảo vệ):**
   - **Dữ liệu tổng hợp kiểm soát (`Synthetic`):** Bộ `50` kịch bản gian lận + `10` đối kháng + `Benign Noise` dùng để kiểm chứng độ chính xác logic của Rule Engine (`F1 = 1.0000`) và làm đồ thị Neo4j demo `3.311` hóa đơn (`57` findings).
   - **Dữ liệu thực tế công khai (`Public Real`):** Tập holdout `1.250` ca của `27B` (`CafeF BCTC`, `FinQA`, `TAT-QA`, `ConvFinQA`, `CUAD`, `FinRED`, `FinReflectKG`, `ICIJ`, `HMRC`, `Elliptic`, `OpenSanctions`, `UIT-ViQuAD2`, `Zalo Legal`) và tập test `4.120` tác vụ của `FinHRM-GNN v2` / `Hybrid Risk Ensemble`.
   - **Ý nghĩa pháp lý:** Toàn bộ điểm số từ Rule Engine, `FinHRM-GNN v2`, `Hybrid Risk Ensemble` và giải trình của `Qwen3.8-27B` chỉ là **tín hiệu sàng lọc kiểm toán (`screening signals`)** phục vụ kiểm tra chứng từ gốc — **không phải kết luận kết tội gian lận**.

2. **Ba điểm hạn chế cần trình bày thẳng thắn (thể hiện tính khách quan khoa học):**
   - **Cold Start trên Modal Scale-to-Zero:** Lượt đầu tiên sau `180s` không tải tốn `~100–138s` nạp trọng số `19.6 GB` vào GPU `L40S`; sau khi nóng, độ trễ thực tế rất nhanh (`P50 = 2.2–8.5s`). Web UI đã bổ sung đồng hồ đếm & giải thích trạng thái làm nóng cho người dùng.
   - **Ranh giới `KG_EXTRACT` trên văn bản dài & bảng thô:** Khi không qua bộ tách câu `kg_extractor.py`, văn bản tài chính quá dài có thể chạm trần `num_predict=1024` (`2/20` mẫu `finreflectkg`), và bảng Markdown không có câu hoàn chỉnh (`K01`) trả `0` nút ở tầng `kg_extractor.py`. Tuy vậy, `100%` `evidence_span` đều khớp nguyên văn và `FPR=0%` trên bẫy không-cạnh.
   - **Số mẫu Holdout LLM trực tiếp (`n=100` / `1.250`):** Do gọi trực tiếp GPU đám mây `27B`, báo cáo định lượng `P/R/F1` chọn mẫu phân tầng `100` ca (`20`/chế độ) kết hợp `33` ca E2E live và đối chiếu chéo với kết quả Checkpoint 5 Colab (`750` ca, trung bình `96.53%`).

3. **Thông điệp cốt lõi nên nhấn mạnh khi báo cáo / bảo vệ:**
   - **Tính bổ trợ giữa Symbolic & Neural:** Rule Engine đạt `F1 = 1.0` trên luật định lượng nhưng cứng nhắc; `FinHRM-GNN v2` đẩy OOD 4-hop MRR từ `0.1338` (`MLP`) lên **`0.9959`** và giảm vi phạm luật xuống **`0.85%`**; `Hybrid Ensemble` nâng `Company ROC-AUC` lên **`0.8810`**; và `Qwen3.8-27B v4` chuyển hóa toàn bộ đồ thị + điểm rủi ro thành lời giải thích tiếng Việt trích dẫn `100%` ID có thật (`AUDIT_JSON Macro-F1 = 1.00`, `NL2DSL Relation F1 = 1.00`, `SCHEMA_MAP Field F1 = 0.971`, `WEB_CHAT Refusal & Legal F1 = 1.00`, `E2E Post-Fix 93.94%`).
