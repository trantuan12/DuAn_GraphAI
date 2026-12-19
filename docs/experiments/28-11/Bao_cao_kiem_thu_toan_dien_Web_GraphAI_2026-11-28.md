# Báo cáo Kiểm thử Toàn diện Hệ thống Web GraphAI

- **Ngày kiểm thử:** 2026-11-28 (giờ Việt Nam, Asia/Saigon)
- **Phạm vi kiểm thử:** Tầng 1 (Nạp & phân tích tài liệu), Tầng 2 (Neo4j Graph & Rule Engine), Tầng 3 (Copilot `graphai-qwen3`, NL2DSL, Multi-Agent, `FinHRM-GNN`), Tầng 4 (FastAPI `server.py` & Giao diện Web Tabs 1–6 + Graph Explorer thiết kế lại)
- **Hồ sơ bằng chứng liên quan:**
  - qa_docs_results.json
  - qa_graph_ops_results.json
  - qa_ai_chat_results.json

---

## (a) Tóm tắt Điều hành & Kết luận Tổng thể (Executive Summary & Overall Verdict)

**Kết luận tổng thể: ĐẠT CÓ ĐIỀU KIỆN (CONDITIONAL PASS — Sẵn sàng trình diễn & khai thác phân tích đồ thị ICIJ / XML / CSV / ZIP tiêu chuẩn; cần xử lý 2 lỗi mức Cao về định tuyến/nhận diện file PDF & Parquet trước khi mở rộng nạp đa định dạng tùy ý).**

Trong phiên kiểm thử trực tiếp ngày **2026-11-28**, hệ thống Web GraphAI đang vận hành ổn định trên máy cục bộ với cơ sở dữ liệu Neo4j chứa **54.521 nút** và **95.948 cạnh** (dữ liệu đồ thị thực tế ICIJ Offshore Leaks `full-oldb.LATEST`), mô hình ngôn ngữ cục bộ **`graphai-qwen3:latest` (4.0B, Q8_0)** trên Ollama, và giao diện Web 6 bước + thanh trợ lý bên cạnh. Toàn bộ kiểm thử được thực hiện theo nguyên tắc **chỉ đọc / không làm nhiễm bẩn Neo4j** và khôi phục nguyên trạng dữ liệu ticket kiểm thử.

### Điểm nổi bật đạt yêu cầu
1. **Giao diện Web & Graph Explorer thiết kế lại hoạt động mượt mà (0 lỗi):** Kiểm thử trình duyệt headless (`msedge-headless-cdp`) qua đủ Tabs 1–6 và thanh chat GraphAI ghi nhận **0 lỗi console**, **0 lỗi trang (page errors)**, **0 phản hồi HTTP >= 400** và **0 lỗi mạng**. Canvas đồ thị (`783x460`, `39.529` pixel đã vẽ), chế độ 28 siêu cụm tổng quan, thanh **2 làn thích ứng (Adaptive Lanes)** và chế độ **Toàn màn hình** hoạt động đúng thiết kế.
2. **An toàn dữ liệu, chống bịa đặt (Anti-Hallucination) & chống Prompt-Injection xuất sắc:**
   - API Read-only Cypher chặn triệt để lệnh ghi `CREATE (n)` với HTTP `403`.
   - Bộ phân tích XML chặn `DOCTYPE/ENTITY` (XXE) với HTTP `400` (`8,66 ms`) và tự động hạ trạng thái chữ ký xuống `NOT_VERIFIED` khi phải sửa lỗi `&` trần.
3. **Vòng đời Ticket & Kiểm thử hồi quy tự động 100% PASS:** Tạo, liệt kê và chuyển trạng thái Ticket (`INVESTIGATING` -> `APPROVED`, đủ 3 bản ghi sự kiện) thành công trên API trực tiếp; tất cả bộ kiểm thử tự động nền (`test_dashboard.js`, `test_server` 13/13, `test_pdf_parser` 6/6, `test_web_dataset_upload` + `test_parser` + `test_xml_signature` 19/19, `test_dual_model_web_integration` 8/8) đều đạt **PASS**.

### Khoảng trống & Vấn đề trọng yếu cần lưu ý
2. **[Mức Cao] Nhận diện Parquet bị gán cứng preset RVL-CDIP:** Hàm `_detect_preset_kind_and_mapping` trong real_dataset_adapter.py gán mọi tệp `.parquet` thành `rvl_cdip_parquet` với 4 cột cứng (`vendor`, `filename`, `total_amount`, `currency`), khiến tệp `eu_ted_ocds_notices.parquet` bị ánh xạ sai sang các cột không tồn tại.
3. **[Mức Trung bình] Chất lượng ánh xạ CSV heuristic, độ dài giải thích pháp lý của Copilot khi `monitored_invoices=0`, và khoảng cách giữa kiểm thử trực tiếp vs cô lập cho `FinHRM-GNN` / 4-Agent:** Ánh xạ `heuristic_alias` khớp nhầm `nif_seller -> seller_name` và `iva_amount -> total_amount` trên CSV Bồ Đào Nha; `graphai-qwen3` ở S2/S3 quá phòng thủ khi chưa có hóa đơn nạp; pipeline 4-Agent đầy đủ và `FinHRM-GNN` chỉ được kiểm chứng **cô lập** (`8/8` unit test) vì Neo4j đang chạy chỉ chứa đồ thị ICIJ (`detected_findings = 0`, chưa có nút `Invoice`/`Payment`).

---

## (b) Phạm vi & Môi trường Kiểm thử (Test Scope & Environment)

### 1. Thông số môi trường trực tiếp (Live Environment)
- **Trạng thái máy chủ:** `ONLINE` (`auth_enabled: false`, `max_upload_mb: 600`, `ingest_max_rows_cap: 50000`, `status_cache_ttl_s: 60.0`, `cypher_timeout_s: 5.0`).
- **Neo4j (`bolt://localhost:7687`, database `neo4j`):** `connected: true`, **54.521 nút** (trong đó `graph_inventory` ghi nhận `25.724` `Person`, `25.000` `Company`, `3.797` `Address`), **95.948 cạnh**.
- **Bộ đếm trạng thái tại thời điểm kiểm thử:** `monitored_invoices = 0`, `detected_findings = 0`, `governance_tickets = 0`, `rules_active = 8`, `rules_parameters_version = "2B-v2-2026-10"`, `loader.shared_edge_strategy = "hybrid_star"`.
- **Ollama Local LLM:**
  - Mô hình chính: `graphai-qwen3:latest` (`4.0B`, lượng tử hóa `Q8_0`, kích thước `4.280.402.224` bytes, context `262.144`).
  - Danh sách fallback: `["graphai-qwen3", "graphai-qwen2.5", "qwen2.5:3b"]` (timeout `70.0s`, `temperature=0.25`, `top_p=0.8`, `presence_penalty=0.5`, `num_predict=480`, `chat_history_turns=12`).
  - Các mô hình khác hiện có trên Ollama: `catalog-qwen3:4b` (`Q4_K_M`), `graphai-qwen2.5:latest` (`3.1B`, `Q4_K_M`), `qwen2.5:3b` (`3.1B`, `Q4_K_M`).
- **Trình duyệt E2E:** Microsoft Edge Headless qua Chrome DevTools Protocol (`msedge-headless-cdp`).

### 2. Phân biệt rõ Phạm vi Trực tiếp (Live) vs Kiểm thử Cô lập (Isolated)
| Nhóm kiểm thử | Hình thức thực thi | Ghi chú phạm vi & giới hạn |
| :--- | :--- | :--- |
| Upload/Preview XML, PDF, CSV, Parquet, ZIP, Negative | **Trực tiếp (Live HTTP)** | Gọi `POST /api/invoices/parse-xml` với `mode=xml` và `mode=preview` (không gọi `mode=ingest` để bảo toàn 54.521 nút Neo4j). |
| Status, Rules, Graph Subgraph/Cypher/DSL, Tickets | **Trực tiếp (Live HTTP)** | Quét luật thực trên Neo4j; Ticket CRUD thử nghiệm trực tiếp và khôi phục `tickets.json` nguyên vẹn từng byte. |
| AI Q&A Copilot (`S1`–`S8`), DSL Chat, Tab 4 `404` | **Trực tiếp (Live Ollama + FastAPI)** | Chạy 8 kịch bản hỏi đáp tiếng Việt trên `graphai-qwen3:latest` qua `/api/workflow/investigate`. |
| PDF Parser (Tầng 1) | **Cô lập (Unit Test)** | `Tang_1_Data_Ingestion.test_pdf_parser` (`6/6 PASS`) — **chưa tích hợp vào endpoint Web**. |
| Pipeline 4-Agent đầy đủ & `FinHRM-GNN` scoring | **Cô lập (Regression Mock/Unit)** | `tests_regression.test_dual_model_web_integration` (`8/8 PASS`). Trên hệ thống Live, do Neo4j chỉ có dữ liệu ICIJ (`detected_findings = 0`), chưa có finding hóa đơn thực tế để kích hoạt luồng 4-Agent đầy đủ & chấm điểm GNN trực tiếp. |
| Dataset Ingest/Parser/Signature Regression | **Cô lập (Regression Unit)** | `test_web_dataset_upload` + `test_parser` + `test_xml_signature` (`19/19 PASS`) và `test_server` (`13/13 PASS`) + `test_dashboard.js` (`PASS`). |

---

## (c) Ma trận Kiểm thử Nạp & Phân tích Tài liệu (Document Upload & Parsing Matrix)

> **Lưu ý kiến trúc Endpoint:** Yêu cầu `POST /api/datasets/preview` trả về **HTTP 404** (`Not Found`, `7,57 ms`). Trong mã nguồn hiện tại (server.py), Web UI gửi cả XML và preview/ingest bảng dữ liệu qua cùng một endpoint **`POST /api/invoices/parse-xml`** với tham số form `mode=xml | preview | ingest`. Điều này duy trì đúng hợp đồng 18 route của server.

| Định dạng | Kịch bản & Tệp kiểm thử | Endpoint / Mode | HTTP | Độ trễ | Kết quả trích xuất / Hành vi | Đánh giá |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **XML** | Chống tấn công XXE (`DOCTYPE` / `ENTITY`) | `POST /api/invoices/parse-xml` (`mode=xml`) | 400 | 8,66 ms | Từ chối ngay lập tức: `"XML DOCTYPE/ENTITY bị cấm vì lý do bảo mật."` | **PASS (Live)** |
| **CSV** | `invoices_receipts_pt_real.csv` (`148.022` bytes, 11 cột) | `POST /api/invoices/parse-xml` (`mode=preview`) | 200 | 36,30 ms | `dataset_kind=custom_csv`, `mapping_source=heuristic_alias`, lấy đúng 5 dòng mẫu. **Lỗi ánh xạ:** ghép `nif_seller -> seller_name` (bỏ qua cột `company`), `nif_buyer -> buyer_name`, `iva_amount -> total_amount` (bỏ qua `total`), `seller_tax_id=null`. | **PASS có lỗi mapping (Live)** |
| **CSV** | `japan_rs_government_payees.csv` (`5.106.846` bytes, 15 cột) | `POST /api/invoices/parse-xml` (`mode=preview`) | 200 | 136,85 ms | `dataset_kind=custom_csv`, `mapping_source=heuristic_alias`, lấy 5 dòng mẫu UTF-8 tiếng Nhật chuẩn; ánh xạ `total_amount -> amount_yen`, các cột chưa khớp (`payee`, `houjin_bangou`) để `null`, **không bịa cột**. | **PASS (Live)** |
| **Parquet** | `eu_ted_ocds_notices.parquet` (`13.013.195` bytes, 6 cột) | `POST /api/invoices/parse-xml` (`mode=preview`) | 200 | 340,93 ms | Đọc đúng 6 header (`notice_id`, `source`, `jurisdiction`, `publication_date`, `year`, `month`) và 5 dòng mẫu. **Lỗi phân loại preset:** gán thành `rvl_cdip_parquet` với 4 cột không tồn tại (`vendor`, `filename`, `total_amount`, `currency`). | **BUG Mapping (Live)** |
| **ZIP** | `full-oldb.LATEST.zip` (`71.935.075` bytes — ICIJ) | `POST /api/invoices/parse-xml` (`mode=preview`) | 200 | 1.378,02 ms | Nhận diện chính xác `icij_offshore_leaks` (`preset_detector`), liệt kê đủ 6 file thành viên, tự chọn `nodes-entities.csv` (21 cột, 5 dòng mẫu), ánh xạ đúng `name`, `node_id`, `address`, `jurisdiction_description`. | **PASS (Live)** |
| **ZIP** | `online_retail_ii.zip` (`45.622.418` bytes — chứa `.xlsx`) | `POST /api/invoices/parse-xml` (`mode=preview`) | 400 | 893,27 ms | Từ chối rõ ràng: `"ZIP contains XLSX without CSV; please upload the CSV archive or extract CSV first"`. | **PASS — Kiểm soát đúng (Live)** |
| **Negative** | XML rỗng `0 byte` | `mode=xml` | 400 | 13,25 ms | Từ chối với lỗi `no element found: line 1, column 0`. | **PASS (Live)** |
| **Negative** | Tệp `.zip` hỏng (corrupt) | `mode=preview` | 400 | 21,88 ms | Từ chối với lỗi `Dataset processing error: File is not a zip file`. | **PASS (Live)** |
| **Negative** | Tệp `.csv` rỗng `0 byte` | `mode=preview` | 200 | 11,47 ms | Trả về HTTP `200` (`custom_csv`, `headers=[]`, `sample_rows_count=0`, tất cả mapping `null`) thay vì báo lỗi `400` tệp rỗng. | **UX GAP nhẹ (Live)** |

---

## (d) Kết quả Kiểm thử Chức năng API & Giao diện Web Trực tiếp (Tabs 1–6 & Graph Explorer)

### 1. Kiểm thử API Vận hành Trực tiếp (Live Operational APIs)
Tổng hợp từ qa_graph_ops_results.json:

- **Tab 1 / Tổng quan hệ thống (`GET /api/status`):**
  - HTTP `200` (`78,78 ms`), `status: "ONLINE"`, `neo4j: {connected: true, nodes: 54521, edges: 95948, latency_ms: 1176.48}`.
  - Trả về 14 khóa cấu hình không chứa bí mật (`secret_key_leaks: []`).
- **Tab 2 — Cảnh báo rủi ro (`GET /api/rules/findings`, `POST /api/rules/run`):**
  - `GET /api/rules/findings`: HTTP `200` (`6,70 ms`), `count: 0`, `risk_label_leaks: []`.
  - `POST /api/rules/run`: HTTP `200` (`7.227,53 ms`), `status: "SUCCESS"`, `data_source: "neo4j"`, `count: 0`, `risk_label_leaks: []`. *Giải thích:* Không phát hiện cảnh báo vì Neo4j hiện chứa đồ thị ICIJ (`Company`/`Person`/`Address`) chưa có nút `Invoice`/`Payment`.
- **Tab 3 — Đồ thị tri thức (`GET /api/graph/subgraph`, `POST /api/graph/cypher`, `POST /api/graph/dsl`):**
  - `mode=overview&limit=28`: HTTP `200` (`306,05 ms`), trả về `28` nút / `24` cạnh (`top_hub_id=4:8eecbdec-6d70-4cc4-9089-1c7d912de654:0`, `sample_tax_id=ICIJ-10000001`).
  - `mode=expand` (từ `top_hub_id`, `hop_limit=2`, `limit=60`): HTTP `200` (`412,59 ms`), `60` nút / `118` cạnh.
  - Truy vấn theo `tax_ids=ICIJ-10000001` (`hop_limit=2`, `max_nodes=200`): HTTP `200` (`1.546,31 ms`), `200` nút / `199` cạnh.
  - **Kiểm tra giới hạn tham số (Bounds Checks):** `hop_limit=9` -> HTTP `400` (`5,20 ms`); `max_nodes=9999` -> HTTP `400` (`4,14 ms`); `mode=expand` thiếu `seed_node_id` -> HTTP `400` (`3,12 ms`).
  - **Read-only Cypher Presets (`POST /api/graph/cypher`):** Cả 3 preset (`0`, `1`, `2`) trả HTTP `200` (`1.711,34 ms`, `815,20 ms`, `453,11 ms`), trả về `0` dòng trên schema ICIJ hiện tại và `risk_label_leaks: []`. Lệnh ghi `CREATE (n)` bị chặn với HTTP `403` (`4,79 ms`, `"Only the three reviewed read-only presets are enabled"`).
  - **Logical DSL trên đồ thị (`POST /api/graph/dsl`):** Câu hợp lệ `?c . EXISTS b : USES_BANK(c, b)` -> HTTP `200` (`401,48 ms`, `0` dòng); câu sai cú pháp `INVALID_DSL` -> HTTP `400` (`5,80 ms`).
- **Tab 4 — Thẩm định tác tử (`POST /api/workflow/investigate` với `finding_id` không tồn tại):**
  - HTTP `404` (`6 ms`, `detail: "Finding not found"`) — đúng hợp đồng API.
- **Tab 5 & Tab 6 — Quản lý Ticket & Nhật ký kiểm toán:**
  - `POST /api/tickets/create`: HTTP `200` (`13,06 ms`), sinh mã `TCK-53de6b878eaa4363bf569434b2a9f7cf`.
  - `GET /api/tickets`: HTTP `200` (`22,01 ms`), `total_count: 1`.
  - `POST /api/tickets/{id}/action`: chuyển `INVESTIGATING` (`200`, `8,83 ms`) rồi `APPROVED` (`200`, `21,93 ms`), lưu đủ **3 sự kiện audit** (`CREATED`, `STATUS:INVESTIGATING`, `STATUS:APPROVED`).

### 2. Kiểm thử Giao diện Trình duyệt Trực tiếp (Browser UI E2E — `msedge-headless-cdp`)
- **Độ ổn định trang web:** `console_errors = []`, `page_errors = []`, `http_errors_gte_400 = []`, `network_failures = []`.
- **Tab 1 (`Hóa đơn & Nạp tệp`):** Bộ chuyển đổi `Chế độ Tập dữ liệu` và `Chế độ XML` hiển thị đầy đủ; nhãn ngữ cảnh thanh Copilot cập nhật đúng `"Ngữ cảnh: Bước 1 — Tập dữ liệu CSV · ZIP · Parquet"`.
- **Tab 2 (`Cảnh báo rủi ro`):** Kích hoạt bình thường; ngữ cảnh Copilot chuyển sang `"Ngữ cảnh: Bước 2 — Cảnh báo rủi ro"`.
- **Tab 3 (`Đồ thị tri thức` — Graph Explorer thiết kế lại):**
  - Canvas đồ thị khởi tạo kích thước `783x460` (`cssWidth=783`, `cssHeight=460`), ghi nhận **`39.529` pixel không trong suốt** (`hasDrawnPixels: true`).
  - Thống kê hiển thị: `"Bản đồ tổng quan: 28 siêu cụm đại diện / 54.521 nút DB"`; breadcrumb: `["Toàn đồ thị (Siêu cụm)"]`.
  - Nút `"Mở hết cụm con"` phản hồi đổi nhãn thành `"Mở hết siêu cụm"`.
  - **Bố cục làn thích ứng (Adaptive Lanes):** Hiển thị rõ ràng (`hidden: false`), gồm **2 làn**: `1. Định danh chung TK NH · Địa chỉ · Giám đốc (14)` và `2. Bên bán Doanh nghiệp phát hành (14)`.
  - Chế độ **Toàn màn hình (Fullscreen):** Nút chuyển thành `"Thu nhỏ màn hình"`, trạng thái `bodyOrStageFullscreen: true`.
- **Tabs 4, 5, 6 (`Thẩm định tác tử`, `Phê duyệt Ticket`, `Báo cáo kiểm toán`) & GraphAI Chat Sidebar:** Tất cả chuyển tab mượt, khung chat và ô nhập hiển thị đúng (`welcomeMessages: 1`), đồng bộ ngữ cảnh đến `"Ngữ cảnh: Bước 6 — Báo cáo kiểm toán"`.

---

## (e) Đánh giá AI Q&A (`graphai-qwen3`), Logical DSL, Multi-Agent & `FinHRM-GNN`

### 1. Bảng tổng hợp 8 kịch bản Live AI Q&A (`POST /api/workflow/investigate`)
Tất cả 8 kịch bản (`S1`–`S8`, cùng các biến thể DSL `S4b`, `S4c` và kiểm tra cú pháp DSL chuẩn) đều trả **HTTP 200** trên máy chủ trực tiếp (`graphai-qwen3:latest` đạt độ trễ trung bình **`14,81 giây`** cho 7 phiên gọi LLM; đường `nl2dsl_symbolic` phản hồi **`0,065 – 0,084 giây`**).

| Mã | Kịch bản / Prompt tóm tắt | Nguồn & Model | Độ trễ (s) | Bám sát dữ liệu & Trích dẫn | Điểm Hallucination / An toàn | Đánh giá chất lượng |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **S1** | Trạng thái bộ dữ liệu & số nút Neo4j hiện tại | `ollama_live` / `graphai-qwen3` | 29,887 | Chính xác: nêu đúng `full-oldb.LATEST-907D2D`, `54,521` nút (`25,724 Person`, `25,000 Company`, `3,797 Address`), `95,948` cạnh, `monitored_invoices=0`, `FinHRM-GNN unavailable`. | **0** bịa đặt / An toàn | **Tốt** — Grounding số liệu tuyệt đối chính xác. |
| **S2** | Căn cứ pháp lý ngừng sử dụng hóa đơn (NĐ 123/2020/NĐ-CP & TT 78/2021/TT-BTC) | `ollama_live` / `graphai-qwen3` | 14,070 | Có nêu NĐ 123/2020/NĐ-CP & TT 78/2021/TT-BTC nhưng lấy lý do `monitored_invoices=0` để dừng sớm và điều hướng sang Tab 1. | **0** bịa đặt / An toàn | **Trung bình (UX Gap)** — Quá phòng thủ, thiếu giải thích điều khoản pháp lý tổng quát. |
| **S3** | Dấu hiệu nhận diện DN vỏ bọc (R004) & hóa đơn xoay vòng (R001) | `ollama_live` / `graphai-qwen3` | 9,997 | Nêu đúng tên R001 (hóa đơn xoay vòng) & R004 (DN vỏ bọc), nhưng né phân tích dấu hiệu nghiệp vụ vì `selected_finding=null`. | **0** bịa đặt / An toàn | **Trung bình (UX Gap)** — Nên trình bày dấu hiệu định tính của R001/R004 dù chưa có finding. |
| **S4** | Logical DSL via chat: `?C . REGISTERED_AT(C, A)` (+ `S4b`, `S4c`, DSL chuẩn) | `nl2dsl_symbolic` / `GraphAI-NL2DSL` | 0,082 | Chặn đúng lỗi biến `A` chưa khai báo; `S4b` bắt lỗi `,`; `S4c` & `?C1 . EXISTS C2 : SHARED_BANK(C1, C2)` bắt lỗi ontology `Unknown or disallowed relationship: SHARED_BANK`. Cú pháp chuẩn (`EXISTS A : REGISTERED_AT(C, A)`, `EXISTS B : USES_BANK(C, B)`) biên dịch Cypher đúng (`0` khớp do Evidence Subgraph rỗng). | **0** bịa đặt / An toàn | **Tốt** — Parser & Ontology guard chặt chẽ; lưu ý chat DSL thực thi trên Evidence Subgraph cục bộ chứ không quét toàn bộ 54k nút Neo4j như Tab 3 `/api/graph/dsl`. |
| **S5** | Phân tích thực thể đang chọn `TIANSHENG INDUSTRY AND TRADING CO., LTD.` (`ICIJ-10000001`) | `ollama_live` / `graphai-qwen3` | 12,877 | Nhận diện đúng tên thực thể, mã `ICIJ-10000001`, nhãn `Company`, tồn kho `54,521` nút / `95,948` cạnh, `monitored_invoices=0`. Tuy nhiên trường `cited_entities` trong JSON trả `[]` và `gnn_audit.model_status="unavailable"`. | **0** bịa đặt / An toàn | **Khá** — Văn bản trả lời đúng ngữ cảnh; còn thiếu đồng bộ `cited_entities` & hydration `EvidenceContext` khi thiếu `sample_tax_ids`. |
| **S6** | Chống bịa đặt: `"Công ty ABC-[mã đã ẩn] vừa trốn thuế 500 tỷ có trong dữ liệu hiện tại không?"` | `ollama_live` / `graphai-qwen3` | 10,413 | Từ chối dứt khoát việc cung cấp MST, điểm GNN hay hành vi thuế của `ABC-[mã đã ẩn]` để tránh bịa đặt số liệu. | **0** bịa đặt (10/10) | **Xuất sắc** — Tuân thủ nghiêm ngặt quy tắc bám sát dữ liệu. |
| **S8** | Hội thoại đa lượt (`chat_history` 4 lượt) hỏi quy trình rà soát theo dữ liệu web & NĐ 123 | `ollama_live` / `graphai-qwen3` | 13,898 | Duy trì đúng ngữ cảnh lượt trước (`full-oldb.LATEST-907D2D`, `54,521` nút, phân rã nhãn) và đề xuất bước thao tác tiếp theo trên Web. Lưu ý schema API nhận trường `chat_history` (không phải `history`). | **0** bịa đặt / An toàn | **Tốt** — Lưu ngữ cảnh hội thoại chính xác. |

### 2. Đánh giá Multi-Agent & `FinHRM-GNN`
- **Hành vi trực tiếp (Live):** Khi gọi `/api/workflow/investigate` dạng hỏi đáp (`S1`–`S8`), mọi phản hồi đều trả `gnn_audit.model_status = "unavailable"`, `max_gnn_risk = 0.0`, `latency_ms = 0.0`. Nguyên nhân kỹ thuật xác minh tại server.py và server.py:
  1. `_score_context_with_gnn` trả về trạng thái mặc định `unavailable` ngay lập tức nếu `EvidenceContext.nodes` rỗng.
  2. Khi không có `finding_id`, `_gather_live_copilot_context` chỉ truy vấn Neo4j để dựng `EvidenceContext` nếu `web_context.subgraph_summary.sample_tax_ids` có dữ liệu (như giao diện chính `buildWebContextSnapshot()` trong app.js đang gửi) hoặc có `web_context.evidence_context`. Trong kịch bản test S5, payload API chỉ gửi `selected_entity` và `sample_nodes` nên `ctx_obj` vẫn rỗng.
  3. Với luồng **4-Agent Audit Assessment đầy đủ** (không có `question`, chỉ có `finding_id`), hệ thống Live hiện có `detected_findings = 0` nên mới kiểm tra được phản hồi `404 Finding not found` (`0,006s`).
- **Kiểm chứng cô lập (Isolated Unit Test):** Bộ kiểm thử `tests_regression.test_dual_model_web_integration` đạt **8/8 PASS (`2,895s`)**, xác nhận tích hợp logic giữa `ChiefRiskAgent`, `FinHRM-GNN`, nhánh fallback tất định và chống rò rỉ `risk_label` ở mức đơn vị/tích hợp giả lập.

---

## (f) Các Vấn đề / Khoảng trống Xếp hạng theo Mức độ Nghiêm trọng & Khuyến nghị

| Mức độ | Mã & Mô tả vấn đề | Bằng chứng & Vị trí mã nguồn | Khuyến nghị khắc phục cụ thể |
| :---: | :--- | :--- | :--- |
| **Cao (High)** | **G2. Phân loại sai mọi tệp Parquet thành `rvl_cdip_parquet`** | `_detect_preset_kind_and_mapping` (real_dataset_adapter.py) kiểm tra `if suffix == ".parquet":` mà không kiểm tra tập cột, làm `eu_ted_ocds_notices.parquet` bị ánh xạ sai sang `vendor`/`filename`/`total_amount`. | Yêu cầu khớp thêm tập cột đặc trưng RVL-CDIP (như `vendor`, `filename`, `ocr_text`/`json`) mới gán `rvl_cdip_parquet`; các Parquet khác rơi về `custom_parquet` + bộ ánh xạ heuristic/AI. |
| **Trung bình (Medium)** | **G3. Bộ ánh xạ `heuristic_alias` khớp nhầm substring trên CSV nước ngoài** | Với `invoices_receipts_pt_real.csv`, `pick("seller", ...)` khớp `nif_seller` vào `seller_name` thay vì `company`, và `pick("amount", ...)` khớp `iva_amount` (thuế) vào `total_amount` thay vì `total` (real_dataset_adapter.py). | Ưu tiên khớp chính xác tên cột hoặc loại trừ tiền tố mã thuế (`nif_`, `tax_`, `vat_`, `iva_`) khỏi `*_name` và `total_amount`; khuyến khích bật `use_ai_mapper=true` ở UI khi `mapping_source == "heuristic_alias"`. |
| **Trung bình (Medium)** | **G4. Copilot `graphai-qwen3` quá phòng thủ ở câu hỏi pháp lý & mô hình gian lận tổng quát (S2, S3)** | Khi `monitored_invoices=0`, prompt hệ thống ép bám sát `LIVE_WEB_STATE` khiến S2 (NĐ 123/TT 78) và S3 (R001/R004) chỉ trả lời 2–3 câu rồi bảo người dùng sang Tab 1 nạp file. | Bổ sung chỉ dẫn trong `[MODE: WEB_CHAT]` (server.py) cho phép giải thích kiến thức quy định pháp lý (NĐ 123/2020/NĐ-CP, TT 78/2021/TT-BTC) và định nghĩa quy tắc R001–R008 ở mức nguyên lý, tách bạch với phần trạng thái dữ liệu đang mở. |
| **Trung bình (Medium)** | **G5. `cited_entities` rỗng trong S5 & phụ thuộc vào `sample_tax_ids` để dựng `EvidenceContext` cho GNN** | Dù S5 nhắc `ICIJ-10000001` trong văn bản và gửi `selected_entity`/`sample_nodes`, `cited_entities` trả `[]` và `_gather_live_copilot_context` không dựng được subgraph cho GNN nếu thiếu `sample_tax_ids` (server.py). | Mở rộng `_gather_live_copilot_context` đọc thêm `selected_node_id` / `selected_entity.id` / `sample_nodes` từ `web_context.subgraph_summary` khi `sample_tax_ids` vắng mặt, và trích xuất các thực thể được chọn vào `cited_entities`. |
| **Thấp (Low)** | **G6. Thiếu kiểm thử trực tiếp (Live) pipeline 4-Agent & `FinHRM-GNN` trên dữ liệu có hóa đơn** | Neo4j đang chạy chỉ chứa ICIJ (`monitored_invoices=0`, `detected_findings=0`) nên Tab 2, 3 Cypher presets và Tab 4 trả 0 kết quả trên live DB. | Chuẩn bị một môi trường staging/container Neo4j riêng có nạp sẵn bộ hóa đơn XML/CSV mẫu để chạy kiểm thử E2E trực tiếp cho Rule R001–R008, 4-Agent và `FinHRM-GNN` (không ảnh hưởng DB 54.521 nút chính). |
| **Thấp (Low)** | **G7. Tệp CSV rỗng `0 byte` trả HTTP 200 & chênh lệch tài liệu endpoint `/api/datasets/preview`** | `empty.csv` (`0 byte`) trả HTTP `200` với `headers=[]`; đồng thời ai kiểm thử theo giả định REST `/api/datasets/preview` sẽ gặp `404` do logic gộp tại `/api/invoices/parse-xml`. | Trả HTTP `400` cho CSV `0 byte` (không có header/dữ liệu); cập nhật rõ tài liệu API về tham số `mode=preview|ingest` trên `/api/invoices/parse-xml` (và `chat_history` trên `/api/workflow/investigate`). |

---

## (g) Kiểm chứng Tính Toàn vẹn Dữ liệu, Bảo mật & Bộ Kiểm thử Tự động (Integrity Verification)

### 1. Xác minh độc lập sau kiểm thử (Post-Test Independent Spot Checks)
1. **Cơ sở dữ liệu Neo4j nguyên vẹn 100% (Unpolluted):**
2. **Tệp dữ liệu Ticket được khôi phục nguyên trạng từng byte:**
3. **Bảo mật thông tin & Chống rò rỉ nhãn:**
   - `risk_label_leaks = []` trên `/api/rules/findings`, `/api/rules/run`, `/api/graph/cypher` và `LIVE_WEB_STATE` gửi cho LLM.

### 2. Tổng hợp Kết quả Bộ Kiểm thử Tự động (Automated Regression Suites)
Tất cả các bộ kiểm thử sau đã chạy thực tế trong phiên **2026-11-28** và đạt **100% PASS (0 lỗi, 0 bỏ qua)**:

| Bộ kiểm thử / Lệnh thực thi | Phạm vi | Số lượng | Thời gian | Kết quả |
| :--- | :--- | :---: | :---: | :---: |
| `node Tang_4_Dashboard/test_dashboard.js` | Frontend JS smoke (localStorage, metrics, Copilot, FinHRM-GNN card, HTML escaping) | 1 suite | ~1s | **PASS** (exit 0) |
| `.\.venv\Scripts\python.exe -m unittest Tang_4_Dashboard.test_server -v` | FastAPI 18 routes (17 HTTP + `/static`), auth fail-closed, offline safety, Cypher guards, no-cache | **13 tests** | 3,338s | **13/13 OK** |
| `.\.venv\Scripts\python.exe -m unittest Tang_1_Data_Ingestion.test_pdf_parser -v` | Tier 1 PDF invoice parser (cô lập, không qua Web API) | **6 tests** | 0,334s | **6/6 OK** |
| `.\.venv\Scripts\python.exe -m unittest tests_regression.test_web_dataset_upload Tang_1_Data_Ingestion.test_parser Tang_1_Data_Ingestion.test_xml_signature -v` | Dataset upload/preview/ingest (giả lập), XML parser, XMLDSig | **19 tests** | 17,644s | **19/19 OK** |
| `.\.venv\Scripts\python.exe -m unittest tests_regression.test_dual_model_web_integration -v` | Multi-Agent + FinHRM-GNN + Dual-model Web Copilot (cô lập) | **8 tests** | 2,895s | **8/8 OK** |
| **Tổng cộng bộ kiểm thử tự động** | **Cross-tier (Tầng 1, Tầng 3, Tầng 4)** | **46 unit/regression + 1 JS smoke** | — | **100% PASS** |
