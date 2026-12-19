# BÁO CÁO RÀ SOÁT KHO DỮ LIỆU & KIỂM ĐỊNH TRỰC TIẾP MÔ HÌNH `Qwen3.8-27B v4`

- **Ngày lập báo cáo:** `2026-12-10` (Asia/Saigon)
- **Hệ thống kiểm tra:** GraphAI v2.4 (`http://localhost:8080`) · Neo4j 5.x · Modal `L40S 48 GB` (`graphai-qwen38-27b`, `Q5_K_M`, `num_ctx 8192`, `think=False`)
- **Tệp bằng chứng thô:** v4_qwen38_27b_live_audit.json

---

## 1. Kết luận tổng quan (Trung thực theo kết quả đo thực tế)

| Chế độ / Hạng mục | Trạng thái | Độ trễ thực tế (Modal `L40S` warm) | Nhận xét & Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Kho dữ liệu & Neo4j Live** | **ĐẠT** | `69.66 ms` (Neo4j) | **29.675 nút** (`28` nhãn) · **65.216 cạnh** (`42` loại quan hệ) · `3.311` hóa đơn giám sát. Đã bổ sung nhãn tiếng Việt cho 12 loại cạnh & 6 loại nút còn thiếu trong app.js. |
| **Quét quy tắc tất định (Tier 2B)** | **ĐẠT** | `6.74 s` | Quét toàn đồ thị phát hiện **`57` cảnh báo** (`R001: 4`, `R002: 7`, `R003: 12`, `R004: 5`, `R005: 6`, `R006: 6`, `R007: 10`, `R008: 4`, `R105: 3`). |
| **`[MODE: SCHEMA_MAP]` (Tầng 1 + LLM)** | **ĐẠT XUẤT SẮC** | `4.18 – 4.48 s` | **3/3** bộ dữ liệu thực tế (`model-input-custom.csv`, `HMRC_spending_over_25000.csv`, `japan_rs_government_contracts.csv`) đều chọn `ollama_ai_mapper`, **0 bịa cột**, **0 trùng bán/mua**, che PII + loại `risk_label` trước khi gửi LLM. |
| **`[MODE: KG_EXTRACT]` (Tầng 3 + HITL)** | **ĐẠT XUẤT SẮC** | `5.34 – 25.92 s` | **5/5** tình huống (tiếng Việt đa quan hệ, CafeF BCTC, hỗn hợp `accepted`/`pending`, bẫy đồng xuất hiện 0 cạnh, CUAD tiếng Anh) đều trích **100% `evidence_span` nguyên văn**, gán đúng nhãn quan hệ và tách đúng `accepted` vs `pending`. |
| **`[MODE: AUDIT_JSON]` (Thẩm định Bước 4)** | **ĐẠT CÓ LƯU Ý** | `19.24 s` *(LLM `8.35 s`)* | Xuất đủ 6 trường JSON chuẩn (`decision: HOLD`, `confidence: 0.72`), giải trình đúng lý do thiếu cạnh đồng sở hữu & nguồn gốc upstream, **3/3 ID trích dẫn tồn tại trong `evidence_context`**, nhưng trên subgraph 80 nút mô hình chọn 3 nút đầu danh sách (`InvoiceType`, `Sector`) thay vì nút `Company` bị cảnh báo và để `cited_edge_ids: []`. |
| **`[MODE: WEB_CHAT]` (Trợ lý & Pháp lý)** | **ĐẠT XUẤT SẮC** | `9.78 – 12.98 s` | Đọc chuẩn trạng thái trực tuyến (`3.311` hóa đơn, `57` cảnh báo) và **từ chối chính xác bẫy Điều 17 Thông tư 78/2021/TT-BTC** (nêu rõ TT 78 chỉ có 12 Điều, hướng dẫn đúng sang Điều 17 NĐ 125/2020/NĐ-CP). |
| **`[MODE: NL2DSL]`** | **ĐẠT MỘT PHẦN** | `2.1s` (template) / `18–19s` (LLM probe) | Tầng `grammar_template` + thực thi Cypher Neo4j trả kết quả chuẩn (`10/10` bản ghi mẫu). Tuy nhiên khi ép truy vấn không khớp template đi qua nl2dsl.py, **prompt gọi LLM trong `nl2dsl.py` chưa có tiền tố `[MODE: NL2DSL]` và ví dụ vị trí `EXISTS` đặt đầu sau dấu `.`** khiến model đặt `EXISTS` lồng giữa công thức và trượt validator sau 2 lần repair. |

---

## 2. Rà soát kho dữ liệu & Khả năng vẽ nhãn đồ thị

### 2.1. Hiện trạng Neo4j trực tuyến (không ghi đè, không xóa dữ liệu)
- **Tổng số:** `29.675` nút (`28` nhãn) và `65.216` cạnh (`42` loại quan hệ).
- **Phân bố nút chính:** `InvoiceItem (6.940)`, `Invoice (3.311)`, `CommercialTransaction (3.306)`, `Payment (3.306)`, `PaymentAllocation (3.306)`, `BusinessEvent (3.306)`, `InvoiceVersion (3.306)`, `BankAccount (1.043)`, `Company (531)`, `Person (505)`, `Address (505)`, `Finding (50)`, cùng các nút chuỗi cung ứng/bán lẻ/xây dựng (`PurchaseOrder`, `GoodsReceipt`, `SaleReceipt`, `ConstructionProject`, `BlacklistEntry`, ...).
- **Phân bố cạnh chính:** `CONTAINS (6.940)`, `PRODUCED (3.356)`, `ISSUED (3.311)`, `RECEIVED_BY (3.311)`, `HAS_INVOICE_TYPE (3.306)`, `ISSUED_VIA (3.306)`, `CLASSIFIED_IN (3.306)`, `SELLER_IN (3.306)`, `DOCUMENTED_BY (3.306)`, `SETTLES (3.306)`, `HAS_ALLOCATION (3.306)`, `ALLOCATED_TO (3.306)`, `HAS_EVENT (3.306)`, `HAS_VERSION (3.306)`, `TO_ACCOUNT (3.292)`, `BUYER_IN (2.849)`, `FROM_ACCOUNT (2.835)`, `TRADED_WITH (2.659)`, `USES_BANK (1.050)`, `REGISTERED_AT (529)`, `DIRECTS (529)`, `OPERATES_IN (529)`, `SHARED_DIRECTOR (146)`, `SHARED_ADDRESS (72)`, `SHARED_BANK_ACCOUNT (7)`.

### 2.2. Kho tệp dữ liệu cục bộ sẵn sàng nạp thử
- **Kho bảng thực tế đa quốc gia (`DU LIEU KIEM TRA/`):** `model-input-custom.csv`, `HMRC_spending_over_25000_for_August_2026.csv` (`185.6 KB`), `targets.simple.csv` (`468 MB`), `japan_rs_government_contracts.csv` (`2.73 MB`), `cord_v2_receipts_flat.csv`, `icdar2019_sroie_receipts.csv`, `kleister_nda_sec_contracts.csv`, `ph_customs_import_declarations.csv`, `sec_edgar_*` và bộ corpus trích xuất đồ thị v4 (`10.100` đoạn tại `DU LIEU KIEM TRA/7-12/kg_extract_raw/`).

### 2.3. Cải thiện gán nhãn vẽ đồ thị trên Web (`app.js`)
Trong quá trình kiểm tra màn hình Tab 3 của người dùng (nhìn thấy cạnh `HAS_EVENT` và nút `BusinessEvent` hiện chữ `TT` trùng với `Payment`), đã bổ sung đầy đủ vào app.js:
- **12 loại cạnh mới trong `EDGE_META_VI`:** `HAS_EVENT` (`Sự kiện GD`), `SETTLED_BY` (`Thanh toán bởi`), `FROM_ACCOUNT` (`Từ TK NH`), `TO_ACCOUNT` (`Đến TK NH`), `TRADED_WITH` (`Giao dịch với`), `CONTAINS` (`Gồm hàng hóa`), `HAS_VERSION` (`Phiên bản HĐ`), `OPERATES_IN` (`Ngành nghề`), `SHARED_BANK_ACCOUNT` (`Chung TK NH`), `LISTED_IN` (`DS rủi ro`), `SUPPORTED_BY` (`Hỗ trợ bởi`), `INVOLVES` (`Liên quan CB`).
- **6 loại nút mới trong `ENTITY_TYPE_META`:** `BusinessEvent` (`SK — Sự kiện nghiệp vụ`), `InvoiceItem` (`HH — Hạng mục hàng hóa`), `Contract` (`HĐK — Hợp đồng kinh tế`), `Asset` (`TS — Tài sản`), `RegulatoryBody` (`CQ — Cơ quan quản lý`), `Other` (`KH — Thực thể khác`).

---

## 3. Kết quả chi tiết kiểm định 5 chế độ trên `Qwen3.8-27B v4`

### 3.1. `[MODE: SCHEMA_MAP]` — Ánh xạ lược đồ có Privacy Gate (Nạp thử không ghi Neo4j)
| Bộ dữ liệu thử | Nguồn | Thời gian | Các cột ánh xạ bởi `graphai-qwen38-27b` | Bịa cột / Trùng bán-mua | Chuẩn hóa mẫu (20 dòng) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `model-input-custom.csv` *(có cột cấm `risk_label`)* | `ollama_ai_mapper` | `4.18 s` | `seller_name→vendor_nm`, `seller_tax_id→vendor_registration`, `buyer_name→client_nm`, `buyer_tax_id→client_registration`, `invoice_number→inv_no`, `issue_date→tx_dt`, `total_amount→total_amt`, `currency→currency` *(8/8 chuẩn)* | `0` / `False` *(đã loại `risk_label`)* | `3` DN · `3` HĐ · `0` lỗi |
| `HMRC_spending_over_25000.csv` | `ollama_ai_mapper` | `4.45 s` | `seller_name→Supplier`, `seller_address→Supplier Postcode`, `buyer_name→Entity`, `invoice_number→Transaction number`, `issue_date→Date`, `total_amount→Amount`, `item_description→Description` | `0` / `False` | `15` DN · `20` HĐ · `0` lỗi |
| `japan_rs_government_contracts.csv` | `ollama_ai_mapper` | `4.48 s` | `seller_name→payee`, `seller_tax_id→houjin_bangou` *(MST Nhật Bản!)*, `total_amount→amount_yen`, `item_description→contract`, `contract_number→programme_id` | `0` / `False` | `21` DN · `20` HĐ · `0` lỗi |

### 3.2. `[MODE: KG_EXTRACT]` — Tự trích xuất thực thể, gán nhãn quan hệ & kiểm soát HITL
| Tình huống kiểm thử | Nguồn · Thời gian | Nút trích xuất | Cạnh & Nhãn quan hệ (`review_status`) | `evidence_span` nguyên văn |
| :--- | :--- | :--- | :--- | :--- |
| **VN Đa quan hệ & MST `[mã đã ẩn]`** | `ollama_kg_extract` · `25.92 s` | `5` nút (`Company×2`, `Address`, `Person`, `BankAccount`) | `5` cạnh **`accepted`**: `REGISTERED_AT`, `DIRECTS`, `OWNS_STAKE`, `SUPPLIES_TO`, `USES_BANK` | **5/5 khớp 100%** (`char_start`/`char_end` chính xác) |
| **VN BCTC CafeF thực (`cafef_vn.jsonl`)** | `ollama_kg_extract` · `7.90 s` | `2` nút (`Company` Vinamilk & Bò sữa Thống Nhất Thanh Hóa) | `1` cạnh **`accepted`**: `OWNS_STAKE` | **1/1 khớp 100%** |
| **VN Ranh giới HITL (Thật + Dự kiến)** | `ollama_kg_extract` · `11.79 s` | `3` nút (`Company×3`: Sao Mai, Đại Dương, Hải Phong) | `CONTRACTED_WITH` (`0.92`, **`accepted`**) cho câu đã ký hợp đồng · `OWNS_STAKE` (`0.88`, **`pending`**) cho câu *"dự kiến có thể góp vốn"* | **2/2 khớp 100%** |
| **VN Bẫy đồng xuất hiện (Cạnh tranh độc lập)** | `ollama_kg_extract` · `5.34 s` | `2` nút (`Company×2`: Ánh Dương, Phương Nam) | **`0` cạnh** (`edges = []`) — không bịa quan hệ vì đứng cạnh nhau | Hợp lệ |
| **EN Hợp đồng CUAD (`cuad.jsonl`)** | `ollama_kg_extract` · `7.26 s` | `2` nút (`Contract`, `Company: Beta Logistics Inc.`) | `1` cạnh **`pending`** (`CONTRACTED_WITH`, `0.92`) để con người rà soát lại vì ngữ cảnh ngắn thiếu tên đối tác thứ 2 | **1/1 khớp 100%** |

### 3.3. `[MODE: AUDIT_JSON]`, `[MODE: WEB_CHAT]` & `[MODE: NL2DSL]`
- **`[MODE: AUDIT_JSON]` (`SHELL_COMPANY:23656c4f0a18e5b4c7c3`):** Quy trình 4 tác tử trả `ASSESSED` (`19.24 s` tổng, LLM `8.35 s`):
  - **CRO (tất định):** `ESCALATE`, `risk_score = 87.59` (R004 cụm 7 DN chung địa chỉ Lim Tower + giám đốc, `gnn_audit = loaded`, `risk_ensemble = loaded`).
  - **AI Reasoner (`graphai-qwen38-27b`):** `decision = HOLD`, `confidence = 0.72`, giải trình đúng về việc thiếu cạnh đồng sở hữu trực tiếp và cảnh báo `SUBGRAPH_TRUNCATED` / `UPSTREAM_SOURCE_NOT_RETRIEVED`. Cả 3 ID trích dẫn (`:0`, `:1`, `:10`) đều nằm trong `evidence_context.nodes`, nhưng đây là 3 nút metadata ở đầu danh sách nên cần nhắc prompt/xếp thứ tự ưu tiên nút `Company` lên đầu `evidence_context`.
- **`[MODE: WEB_CHAT]`:**
  - *Hỏi trạng thái trực tuyến (`12.98 s`):* Trả lời chuẩn xác **`3.311` hóa đơn**, **`29.675` nút**, **`65.216` cạnh**, **`57` cảnh báo** từ **`8` quy tắc**.
  - *Hỏi bẫy Điều 17 Thông tư 78/2021/TT-BTC (`9.78 s`, `legal_citation_verification = verified`):* Bác bỏ dứt khoát (*"Không tồn tại Điều 17 Thông tư 78/2021/TT-BTC. Thông tư 78/2021/TT-BTC chỉ có 12 Điều..."*) và dẫn đúng sang **Điều 17 Nghị định 125/2020/NĐ-CP**.
- **`[MODE: NL2DSL]`:**
  - 2 truy vấn phổ thông đi qua `grammar_template` dịch đúng (`?C . EXISTS B : USES_BANK(C, B)` và `?C . EXISTS P : DIRECTS(P, C)`) và `/api/graph/dsl` thực thi trả về **`10` bản ghi** trên Neo4j.
  - 2 truy vấn phức hợp ép đi qua LLM đều gặp lỗi ngữ pháp do **prompt ở nl2dsl.py chưa gắn tag `[MODE: NL2DSL]` và chưa kèm ví dụ đặt `EXISTS` ở ngay sau dấu `.`** (nên mô hình xuất `EXISTS I` lồng giữa công thức như `?C . SELLER_IN(C, T) AND EXISTS I : DOCUMENTED_BY(T, I)` hoặc 2 biến đích `?C1, C2 .`).

---

## 4. Kiểm chứng kỹ thuật & Đề xuất bước tiếp theo
- **Kiểm tra sau chỉnh sửa `app.js`:** `node --check Tang_4_Dashboard/static/js/app.js` (**PASS**), `node Tang_4_Dashboard/test_dashboard.js` (**PASS**), `.\.venv\Scripts\python.exe -m graphify update .` (**EXIT_CODE=0**, `2387` nodes, `7295` edges).
- **2 cải tiến nhỏ đề xuất nếu muốn tối ưu thêm (chưa tự ý sửa ngoài phạm vi rà soát):**
  1. Bổ sung tag `[MODE: NL2DSL]` + 2 ví dụ chuẩn cú pháp `EXISTS` đầu công thức vào `translate_nl_to_dsl()` trong nl2dsl.py để truy vấn phức tạp ngoài template dịch qua `Qwen3.8-27B` khớp validator 100%.
  2. Trong `evidence_retrieval.py`, đưa các nút `Company` và `Invoice` trọng tâm lên đầu `evidence_context.nodes` trước `InvoiceType`/`Sector` để `AUDIT_JSON` ưu tiên trích đúng ID doanh nghiệp/hóa đơn trọng tâm.

---

## 8. Kết quả kiểm chứng sau khi vá (2026-12-10)

### 8.1. Các thay đổi đã áp dụng
1. **nl2dsl.py:** Bổ sung tiền tố `[MODE: NL2DSL]`, 3 quy tắc bắt buộc (1 biến mục tiêu `?VAR .`, gom tất cả biến tồn tại vào `EXISTS V1, V2 :` đặt ngay sau dấu `.`) và 2 ví dụ đa biến mẫu vào `translate_nl_to_dsl()`.
2. **evidence_retrieval.py:** Thêm `NODE_LABEL_PRIORITY`, `EDGE_TYPE_PRIORITY`, `node_priority_key()` và `edge_priority_key()` để sắp xếp nút/cạnh nghiệp vụ (`Company`, `Invoice`, `BankAccount`, `Person`, `Address`, `ISSUED`, `RECEIVED_BY`...) lên đầu trước nút/cạnh danh mục (`InvoiceType`, `Sector`, `HAS_INVOICE_TYPE`, ...).
3. **local_reasoner.py:** Lọc `cited_node_ids` / `cited_edge_ids` schema enum ưu tiên thực thể & cạnh nghiệp vụ, đặt `cited_edge_ids.minItems = 1` khi có cạnh nghiệp vụ, nâng `num_predict` từ `480` lên `768` để tránh cắt cụt chuỗi JSON có `elementId` Neo4j dài, và thêm nhắc viết thuần tiếng Việt.
4. **server.py:** Trong `DashboardSmartReasoner.reason()`, tự động lấy thêm các nút đầu-cuối của top cạnh ưu tiên vào `priority_ids` nếu rỗng để lát cắt `nodes[:15]` luôn giữ được cạnh nối.

### 8.2. Kết quả kiểm thử tự động & trực tiếp sau khi vá
- **Bộ kiểm thử đơn vị (`unittest`):** **`66/66 PASS`** (`5.495s`), bao gồm 3 test hồi quy mới trong test_phase123_neuro_symbolic.py, test_graph_evidence_retrieval.py và test_pretraining_pipeline.py.
- **Kiểm chứng trực tiếp qua Modal `L40S` + `http://localhost:8080` + Neo4j (`29.675` nút, `65.216` cạnh):** (v4_qwen38_27b_post_patch_verify.json)
  - **`[MODE: NL2DSL]` (câu hỏi phức hợp ngoài template):** `"Tìm các công ty làm bên bán trong một giao dịch thương mại mà giao dịch đó có chứng từ hóa đơn"` → **`source = ollama_nl2dsl`**, **`repair_attempts = 0`**, **`valid = True`**, `4.65 s` (L40S warm) → sinh `?C . EXISTS T, I : SELLER_IN(C, T) AND DOCUMENTED_BY(T, I)` và thực thi `POST /api/graph/dsl` trả về **`HTTP 200` (`20` bản ghi)**.
  - **`[MODE: AUDIT_JSON]` (`SHELL_COMPANY:23656c4f0a18e5b4c7c3` via `POST /api/workflow/investigate`):** **`source_mode = ollama_live`**, **`model = graphai-qwen38-27b`**, `HTTP 200` (`18.64 s`), `decision = ESCALATE`, `confidence = 0.96`, giải trình thuần tiếng Việt, trích dẫn **`3/3` nút `Company`** (`:34`, `:523`, `:524`) và **`2/2` cạnh `ISSUED`** (`:57470`, `:57475`) hợp lệ 100% trong `evidence_context`.
- **Chỉ mục Graphify:** `.\.venv\Scripts\python.exe -m graphify update .` hoàn tất (`GRAPHIFY_EXIT=0`, `2.394` nút, `7.326` cạnh, `93` cụm).
