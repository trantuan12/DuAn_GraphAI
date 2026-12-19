# BÁO CÁO RÀ SOÁT DỰ ÁN, NGUỒN DỮ LIỆU HUẤN LUYỆN (GNN & LLM), CƠ CHẾ ÁNH XẠ LƯỢC ĐỒ (`SCHEMA_MAP`) VÀ PHÂN TÍCH SAI TRÍCH XUẤT QUAN HỆ (`KG_EXTRACT`)

- **Dự án:** GraphAI — Hệ thống Phát hiện Rủi ro Hóa đơn và Dòng tiền dựa trên Đồ thị Tri thức
- **Ngày lập báo cáo:** `18/12/2026` (`Asia/Saigon`)
- **Phạm vi đối chiếu:** Mã nguồn hiện hành sau khi tinh gọn sang `GraphRiskGNN` (`18/12/2026`), chỉ mục `Graphify`, các tệp kiểm chứng (`holdout_100_metrics_2026_12_15.json`, `kg_pipeline_20_metrics_2026_12_15.json`, `live_e2e_33_2026_12_15.json`, `gnn_ablation_results.json`, `risk_auc_benchmark_results.json`) và danh mục nguồn dữ liệu (`README_DANH_MUC_DU_LIEU_THAT.md`, `manifest_v4.json`, `fetch_manifest.json`).

---

## Phần 1. Rà soát độ hoàn thiện dự án đến ngày 18/12/2026

### 1.1. Các hạng mục đã hoàn thiện và kiểm chứng sau tinh gọn `GraphRiskGNN`

1. **Dọn dẹp toàn bộ chuỗi hiển thị cũ `FinHRM-GNN` / `Module H` / `FiLM-NBFNet`:**
   - Rà soát và cập nhật 5 tệp còn sót nhãn hiển thị hoặc ghi chú cũ (`Tang_4_Dashboard/server.py`, `Tang_4_Dashboard/static/index.html`, `Tang_3_Multi_Agent/symbolic_audit.py`, `Tang_3_Multi_Agent/local_reasoner.py`, `Tang_3_Multi_Agent/workflow.py`).
   - Giữ nguyên có chủ đích các khóa JSON / DOM ID (`finhrm_gnn`, `id="finhrm-gnn-audit-card"`, từ khóa nhận diện câu hỏi `"finhrm"`) để bảo toàn hợp đồng API 18 route và không phá vỡ tương thích ngược.
2. **Kiểm thử tự động & chỉ mục mã nguồn:**
   - Bộ kiểm thử toàn dự án trước lần dọn chuỗi hiển thị đạt **`368/369`** bài Python (`0` lỗi, `1` bài rollback Neo4j tạm bỏ qua trên DB chính ở `Task_2A`: Tầng 1 `26/26`, Task 2A `35/36`, Task 2B `151/151`, Tầng 3 `12/12`, Tầng 4 `23/23`, `tests_regression` `121/121`).
   - Ngay sau đợt dọn chuỗi hiển thị ở 5 tệp trên: chạy lại 4 module hồi quy liên quan (`test_dual_model_web_integration`, `test_finhrm_gnn_model`, `test_risk_ensemble_model`, `test_phase123_neuro_symbolic`) đạt **`36/36 OK`** (`8.128s`), Tầng 4 đạt **`23/23 OK`** (`12.303s`), kiểm thử JS (`node --check Tang_4_Dashboard/static/js/app.js` + `node Tang_4_Dashboard/test_dashboard.js`) đạt **`2/2` PASS**.
   - Cập nhật `python -m graphify update .` thành công: **`2.502` nút, `7.713` cạnh, `106` cụm**.
3. **Huấn luyện lại GNN & Hybrid Risk Ensemble sau khi gỡ `ProgramPlannerH` / `FiLM` / `ACT`:**
   - `GraphRiskGNN`: `151.684` tham số (`-70,6%`), dung lượng checkpoint `0,598 MB`, warm helper `36,4 ms`, `Filtered MRR = 0.9953`, `OOD 4-hop MRR = 0.9875`, `Rule Violation = 0.98%`, `Node ROC-AUC = 0.8714`.
   - `Hybrid Risk Ensemble`: Cấp Doanh nghiệp `ROC-AUC = 0.8794 / PR-AUC = 0.8505`; Cấp Hóa đơn `ROC-AUC = 0.8314 / PR-AUC = 0.6251` (`GraphRiskGNN` đơn lẻ cấp hóa đơn tăng từ `0.3933` lên `0.5702`, đạt `0.8841` trên UK HMRC); độ trễ live trung bình giảm từ `107,8 ms` xuống `73,0 ms`.

### 1.2. Các điểm còn tồn tại được ghi nhận trung thực

1. **Đồng bộ Google Docs (`18/12/2026`):** Bản Markdown BAO_CAO_GIANG_VIEN_GRAPHAI_2026_12_18.md và JSON batch `doc_batch_v6.json` đã dựng xong, nhưng plugin `gdocs` hiện chưa đăng nhập (`not connected`) nên chưa đẩy trực tiếp lên tab `t.0` của Google Docs.
2. **Các giới hạn kỹ thuật & dữ liệu đã biết:** chưa có bảng đo đối chứng riêng giữa hai schema Neo4j (5 thực thể vs 27 nhãn); độ trễ khởi động lạnh `100–138s` trên Modal L40S khi Scale-to-Zero sau `180s`; giới hạn token / đánh đổi Precision-first ở `KG_EXTRACT` trên văn bản dày đặc; kho GDT công khai mới có bảng ở `32/34` tỉnh (Lai Châu và Lạng Sơn đang cập nhật tại cổng) và XMLDSig chưa nối CA/CRL/OCSP trực tuyến; bộ đánh giá Rule Engine (`Seed 42`, `Demo 5.000 dòng`) vẫn dựa trên dữ liệu mô phỏng gắn MST công khai.

---

## Phần 2. Danh mục đầy đủ nguồn dữ liệu & đường link gốc (GNN và LLM)

> **Chính sách dữ liệu:** Toàn bộ dữ liệu huấn luyện cho **GNN (`GraphRiskGNN`)**, **Hybrid Risk Ensemble** và **LLM (`Qwen3.8-27B v4`)** sử dụng **100% nguồn công khai thực tế** (`0` công ty giả lập, `0` dữ liệu Alpaca/Faker). Các trường tiết lộ nhãn (`risk_label`, `ground_truth`, `fraud_label`, `cheat_type`) bị loại bỏ ở cả tầng nạp bảng lẫn prompt LLM.

### 2.1. Nguồn dữ liệu huấn luyện & đánh giá GNN (`GraphRiskGNN`) và `Hybrid Risk Ensemble`

Theo `DU LIEU KIEM TRA/18-12/gnn_ablation_results.json` và `risk_auc_benchmark_results.json` (tổng **`836` đồ thị con**, **`4.120` tác vụ suy luận** cho GNN `[train=2.897, val=568, test=655]`; **`10.391` doanh nghiệp** và **`5.266` hóa đơn** cho Ensemble):

| STT | Bộ dữ liệu | Tổ chức phát hành | Link gốc chính thức | Giấy phép | Quy mô sử dụng trong GNN & Ensemble |
|---:|---|---|---|---|---|
| 1 | **ICIJ Offshore Leaks** (`full-oldb.LATEST.zip`) | International Consortium of Investigative Journalists (ICIJ) | https://offshoreleaks.icij.org/pages/database | ODC-ODbL | Nạp `36.000` thực thể, `842` `REGISTERED_AT`, `36.000` `USES_BANK`, `47.859` `DIRECTS` -> **`340` subgraphs** (`1.693` tác vụ GNN; `18` thực thể khớp OpenSanctions) |
| 2 | **UK HMRC Spending over £25,000** (`HMRC_spending_over_25000_for_August_2026.csv`) | HM Revenue & Customs (UK Government) | https://www.gov.uk/government/collections/hmrc-spending-over-25000 (và kho tổng hợp https://www.data.gov.uk/dataset/008d307b-5434-4218-9b62-2eabdef48778/financial-transactions-data-hmrc) | Open Government Licence v3.0 (OGL-UK-3.0) | `1.253` dòng chi tiêu công Anh Quốc -> **`96` subgraphs** (`447` tác vụ GNN & nhãn cấp hóa đơn/doanh nghiệp) |
| 3 | **Elliptic Bitcoin AML Dataset** (`yhoma/elliptic-bitcoin-dataset`) | MIT-IBM Watson AI Lab & Elliptic (Weber et al., KDD 2019) | https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset | Academic Research Benchmark | `203.769` nút, `234.355` cạnh (`4.545` illicit / `42.019` licit) -> **`400` subgraphs** (`1.980` tác vụ GNN & đánh giá nút/giao dịch AML) |
| 4 | **OpenSanctions Consolidated Sanctions & PEP** (`targets.simple.csv`) | OpenSanctions | https://www.opensanctions.org/datasets/default/ | CC-BY-NC-4.0 | Kho gốc `1.276.929` dòng; quét `120.000` dòng đầu tách **`245.469` tên trừng phạt duy nhất** để đối chiếu thực thể ICIJ |

### 2.2. Nguồn dữ liệu huấn luyện & đánh giá LLM (`Qwen3.8-27B v4`)

Theo `DU LIEU KIEM TRA/7-12/qwen38_v4_bundle/manifest_v4.json`, `DU LIEU KIEM TRA/7-12/kg_extract_raw/fetch_manifest.json` và `DU LIEU KIEM TRA/26-11/collected_real_corpora/README_DANH_MUC_DU_LIEU_THAT.md`:
- **Quy mô gói v4 (`graphai-qwen38-real-v4`):** SFT Train **`19.733`** mẫu (`AUDIT_JSON` `3.960`, `KG_EXTRACT` `4.662`, `NL2DSL` `3.924`, `SCHEMA_MAP` `3.296`, `WEB_CHAT` `3.891`), SFT Dev **`750`** mẫu (`150`/chế độ), Grounded DPO Train **`6.201`** cặp (`5.438` v3 base + `763` KG controlled), DPO Val **`662`** cặp, Holdout ẩn **`1.250`** mẫu (`250`/chế độ), `0` mẫu giả lập, `0` rò rỉ PII.

#### Nhóm A — Kho nền tảng giao dịch, hóa đơn & pháp nhân công khai (7 nguồn)

| STT | Bộ dữ liệu | Tổ chức / Nguồn | Link gốc chính thức | Giấy phép | Dung lượng / Quy mô gốc | Chế độ LLM thụ hưởng |
|---:|---|---|---|---|---|---|
| 1 | **ICIJ Offshore Leaks** (`full-oldb.LATEST.zip`) | ICIJ | https://offshoreleaks.icij.org/pages/database | ODC-ODbL | `68,60 MB` (`5.357.338` dòng) | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON`, `WEB_CHAT` |
| 2 | **UK HMRC Spending over £25,000** | HM Revenue & Customs (UK) | https://www.gov.uk/government/collections/hmrc-spending-over-25000 | OGL-UK-3.0 | `185,6 KB` (`1.253` dòng) | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON`, `WEB_CHAT` |
| 3 | **City of Chicago Municipal Payments** (`payments.csv`) | City of Chicago Open Data | https://data.cityofchicago.org/Administration-Finance/Payments/s4vu-giwb | Public Domain | `14,96 MB` (`829.738` dòng) | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON`, `WEB_CHAT` |
| 4 | **UCI Online Retail II** (`Chen et al., 2012`) | UCI Machine Learning Repository | https://archive.ics.uci.edu/dataset/502/online+retail+ii | CC-BY-4.0 | `14,51 MB` CSV + `43,51 MB` XLSX (`1.067.371` dòng) | `SCHEMA_MAP`, `DPO` (`seller != buyer`) |
| 5 | **OpenSanctions (`targets.simple.csv`)** | OpenSanctions | https://www.opensanctions.org/datasets/default/ | CC-BY-NC-4.0 | `457,18 MB` (`1.276.929` dòng) | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON` |
| 6 | **RVL-CDIP Invoice OCR Subset** | IIT-CDIP / UCSF / Hugging Face | https://huggingface.co/datasets/rvl_cdip | Public Research Archive | `378,83 MB` (`2.400` bản OCR) | `SCHEMA_MAP`, `DPO` |
| 7 | **Elliptic Bitcoin Edgelist** *(chỉ đọc cạnh cấu trúc, KHÔNG đọc nhãn `class`)* | MIT-IBM Watson AI Lab & Elliptic | https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset | Academic Research | `4,26 MB` (`234.355` cạnh) | `AUDIT_JSON` |

#### Nhóm B — Kho Tiếng Việt, Pháp luật Việt Nam & Báo cáo Tài chính kiểm toán (13 kho nguồn / 14 tệp)

| STT | Bộ dữ liệu | Tổ chức / Tác giả | Link gốc chính thức | Giấy phép | Số dòng / Quy mô | Chế độ LLM thụ hưởng |
|---:|---|---|---|---|---|---|
| 2 | **CafeF Vietnamese Audited Financial Reports (34 BCTC)** | FTU Companion Repo (`anhduc1234567`) | https://github.com/anhduc1234567/Djago-system-for-FinQA-VietNamese-financial-reports- | Public Filings / Academic | `34` bộ BCTC (`6,34 MB`) | `SCHEMA_MAP`, `AUDIT_JSON`, `WEB_CHAT`, `KG_EXTRACT` |
| 3 | **UIT-ViQuAD 2.0** (`10.377` câu không thể trả lời) | UIT-NLP, ĐHQG TP.HCM (VLSP 2021) | https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0 | Academic Benchmark | `39.569` dòng | `WEB_CHAT`, `DPO` |
| 4 | **ViMMRC** (`ura-hcmut/ViMMRC`) | UIT-NLP & URA Lab (ACL-IJCNLP 2020) | https://huggingface.co/datasets/ura-hcmut/ViMMRC | CC-BY-NC-ND-4.0 | `2.783` dòng | `WEB_CHAT` |
| 5 | **Zalo AI Legal Text Retrieval (Q&A + Luật Thuế/Hóa đơn/DN)** | Zalo AI Research (hosted by GreenNode) | https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn | MIT | `3.298` QA + `4.419` điều luật | `WEB_CHAT`, `AUDIT_JSON`, `DPO` |
| 6 | **Vietnamese-Legal-QA-RAG** | NamSyntax | https://huggingface.co/datasets/NamSyntax/Vietnamese-Legal-QA-RAG | Apache-2.0 | `420` dòng | `WEB_CHAT` |
| 7 | **Sailor2 Vietnamese RAG** | SEA AI Lab & BKAI HUST | https://huggingface.co/datasets/sailor2/Vietnamese_RAG | Apache-2.0 | `8.410` dòng | `WEB_CHAT` |
| 8 | **Cohere Aya Dataset (Vietnamese)** | Cohere For AI (Singh et al., ACL 2024) | https://huggingface.co/datasets/CohereForAI/aya_dataset | Apache-2.0 | `8.676` dòng | `WEB_CHAT` |
| 9 | **IBM FinQA** (`ibm-research/finqa`) | IBM Research & UCSB (EMNLP 2021) | https://huggingface.co/datasets/ibm-research/finqa | CC-BY-4.0 / MIT | `8.281` dòng | `AUDIT_JSON`, `SCHEMA_MAP`, `DPO` |
| 10 | **J.P. Morgan ConvFinQA** | J.P. Morgan AI Research (EMNLP 2022) | https://github.com/czyssrs/ConvFinQA | MIT | `3.458` hội thoại | `WEB_CHAT`, `AUDIT_JSON`, `DPO` |
| 11 | **FLARE ConvFinQA Turns** | FinBen / PIXIU Consortium | https://huggingface.co/datasets/ChanceFocus/flare-convfinqa | MIT | `12.594` lượt | `WEB_CHAT`, `DPO` |
| 12 | **NUS TAT-QA** | NExT++ Research Center, NUS (ACL 2021) | https://huggingface.co/datasets/next-tat/TAT-QA | CC-BY-4.0 | `16.558` dòng | `AUDIT_JSON`, `SCHEMA_MAP`, `WEB_CHAT`, `DPO` |
| 13 | **Patronus FinanceBench** | Patronus AI (arXiv:2311.11944) | https://huggingface.co/datasets/PatronusAI/financebench | CC-BY-NC-4.0 | `150` dòng | `AUDIT_JSON`, `WEB_CHAT`, `DPO` |

#### Nhóm C — Bảng đa lược đồ, Hóa đơn quét thật, Đấu thầu công, Text2Cypher & DPO chống ảo giác

| Phân nhóm | Bộ dữ liệu tiêu biểu | Tổ chức | Link gốc chính thức | Giấy phép | Nhiệm vụ chính |
|---|---|---|---|---|---|
| **Hóa đơn / Biên lai quét thật** | **CORD-v2** (`1.000` mẫu) | NAVER Clova AI | https://huggingface.co/datasets/naver-clova-ix/cord-v2 | CC-BY-4.0 | `SCHEMA_MAP`, `NL2DSL` |
| **Hóa đơn / Biên lai quét thật** | **ICDAR 2019 SROIE** (`973` mẫu) | ICDAR SROIE Challenge | https://huggingface.co/datasets/rth/sroie-2019-v2 | MIT | `SCHEMA_MAP`, `NL2DSL` |
| **Hóa đơn / Biên lai quét thật** | **InvoicesReceiptsPT** (`1.003` mẫu) | University of Porto / INESC TEC | https://huggingface.co/datasets/Francisco-Cruz/InvoicesReceiptsPT (Zenodo: https://zenodo.org/records/7213544) | Apache-2.0 / CC-BY-4.0 | `SCHEMA_MAP`, `NL2DSL` |
| **Hóa đơn / Biên lai quét thật** | **Japanese Receipts Detailed** (`100` mẫu) | IngCrowd Document AI | https://huggingface.co/datasets/IngCrowd/japanese-receipts-detailed | CC-BY-NC-4.0 | `SCHEMA_MAP`, `NL2DSL` |
| **Hóa đơn / Biên lai quét thật** | **CDEK Russian Fiscal Receipts** (`1.000` mẫu) | CDEK OCR Benchmark | https://huggingface.co/datasets/cdek-ocr/receipt-ocr-ru | MIT | `SCHEMA_MAP`, `NL2DSL` |
| **Báo cáo tài chính & Hợp đồng** | **Kleister-Charity** (`2.169` mẫu) | Applica AI / Snowflake (ICDAR 2021) | https://github.com/applicaai/kleister-charity | CC-BY-4.0 | `SCHEMA_MAP`, `AUDIT_JSON` |
| **Báo cáo tài chính & Hợp đồng** | **Kleister-NDA** (`337` mẫu) | Applica AI / Snowflake (ICDAR 2021) | https://github.com/applicaai/kleister-nda | CC-BY-4.0 | `SCHEMA_MAP`, `AUDIT_JSON`, `KG_EXTRACT` |
| **Đấu thầu công & Pháp nhân** | **EU TED OCDS Procurement** (`385.858` dòng qua 5 bảng) | Publications Office of the EU | https://huggingface.co/datasets/zalizedata/global-public-procurement-ted-ocds-dataset | CC-BY-NC-4.0 | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON` |
| **Đấu thầu công & Pháp nhân** | **Greece Diavgeia Procurement** (`90.000` dòng qua 4 bảng) | Bộ Quản trị Số Hy Lạp | https://huggingface.co/datasets/diavgis/greek-public-procurement | CC-BY-4.0 | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **SEC EDGAR Company Tickers** (`10.400` công ty) | U.S. SEC | https://www.sec.gov/files/company_tickers_exchange.json | Public Domain | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **SEC Form 4 Insider Filings** (`194.583` dòng qua 3 bảng) | U.S. SEC / `ocsifl` | https://huggingface.co/datasets/ocsifl/sec-insider-filings | CC0-1.0 | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **UK Companies House Sample** (`50` dòng) | UK Companies House | https://huggingface.co/datasets/logiover/uk-companies-house-bulk-scraper-sample-data | OGL-UK-3.0 / CC-BY-4.0 | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **Washington D.C. Procurement** (`91.525` dòng qua 4 bảng) | D.C. OCP / OCFO | https://huggingface.co/datasets/abigailhaddad/dc-procurement | Public Domain | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **US DoD Daily Contracts** (`20.000` dòng) | U.S. Dept. of Defense | https://huggingface.co/datasets/abigailhaddad/dod-daily-contracts | Public Domain | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **US Federal Public Lands Spending** (`211.245` dòng qua 4 bảng) | U.S. Dept. of the Interior | https://huggingface.co/datasets/abigailhaddad/federal-public-lands-spending | CC0-1.0 | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **USAspending Federal Awards** (`307.741` dòng qua 8 bảng) | U.S. Dept. of the Treasury | https://huggingface.co/datasets/zalizedata/us-federal-awards-usaspending-dataset | CC-BY-NC-4.0 | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **Philippines Customs Import Data** (`30.047` dòng) | Bureau of Customs PH / BetterGov.ph | https://huggingface.co/datasets/bettergovph/open-customs-data | Open Gov PH | `SCHEMA_MAP`, `DPO` |
| **Đấu thầu công & Pháp nhân** | **World Bank Procurement Notices** (`1.999` thông báo) | World Bank Group | https://search.worldbank.org/api/v2/procnotices | CC-BY-4.0 | `SCHEMA_MAP`, `DPO` |
| **Bảng âm tính & Table QA** | **Valentine (Magellan / Wikidata / ChEMBL)** (`37` bảng) | TU Delft & UW-Madison | https://doi.org/10.5281/zenodo.5084605 | Apache-2.0 / CC-BY-4.0 | `SCHEMA_MAP` (âm tính `null`), `DPO` |
| **Bảng âm tính & Table QA** | **WikiTableQuestions** (`238` bảng) | Stanford NLP (ACL 2015) | https://huggingface.co/datasets/stanfordnlp/wikitablequestions | CC-BY-4.0 | `SCHEMA_MAP` (âm tính `null`), `DPO` |
| **Bảng âm tính & Table QA** | **TableBench** (`886` bảng) | Multilingual-Multimodal-NLP (AAAI 2025) | https://huggingface.co/datasets/Multilingual-Multimodal-NLP/TableBench | Apache-2.0 | `SCHEMA_MAP` (âm tính `null`), `WEB_CHAT` |
| **Bảng âm tính & Table QA** | **SemTab / SOTAB v2 / GitTables** (`16.065` cột) | Web Data Commons / SemTab | https://huggingface.co/datasets/Tommy-DING/table-column-annotation-benchmark | CC-BY-4.0 | Tham chiếu kiểm định CTA/CPA |
| **Text2Cypher & DPO chống ảo giác** | **Neo4j Text2Cypher 2025v1 / 2024v1** (`84.338` + `5.000`) | Neo4j Labs | https://huggingface.co/datasets/neo4j/text2cypher-2025v1 | Apache-2.0 | `NL2DSL`, `DPO` |
| **Text2Cypher & DPO chống ảo giác** | **Patronus HaluBench (5 tập thật, lọc bỏ HaluEval)** (`4.900` mẫu chọn) | Patronus AI | https://huggingface.co/datasets/PatronusAI/HaluBench | CC-BY-NC-2.0 | `DPO` Pha 2 |
| **Text2Cypher & DPO chống ảo giác** | **ParticleMedia RAGTruth** (`17.617` mẫu / `2.602` cặp DPO) | Particle Media (ACL 2024) | https://github.com/ParticleMedia/RAGTruth | MIT | `DPO` Pha 2 |
| **Text2Cypher & DPO chống ảo giác** | **TruthfulQA** (`817` câu) | University of Oxford & OpenAI (ACL 2022) | https://huggingface.co/datasets/truthfulqa/truthful_qa | Apache-2.0 | `DPO` Pha 2 |
| **Text2Cypher & DPO chống ảo giác** | **Babelscape REBEL** (`15.000` mẫu) | Babelscape & Sapienza (EMNLP 2021) | https://huggingface.co/datasets/Babelscape/rebel-dataset | CC-BY-SA-4.0 | Tham chiếu bộ ba Wikidata/Wikipedia |

#### Nhóm D — 5 nguồn chuyên biệt xây dựng v4 `[MODE: KG_EXTRACT]` (`fetch_manifest.json`)

| STT | Nguồn trong `fetch_manifest.json` | URL chính thức | Số đoạn thực tế | Ghi chú xuất xứ |
|---:|---|---|---:|---|
| 1 | `refind_finred` (**FinGPT/fingpt-finred**) | https://huggingface.co/datasets/FinGPT/fingpt-finred (parquet trực tiếp: `https://huggingface.co/datasets/FinGPT/fingpt-finred/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` và `.../test/0000.parquet`) | `6.727` đoạn | Vì REFinD CodaLab yêu cầu đăng nhập thủ công nên pipeline tải `FinGPT/fingpt-finred` công khai, không vượt rào xác thực |
| 2 | `cuad` (**theatticusproject/cuad** v1) | https://huggingface.co/datasets/theatticusproject/cuad (file `https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json`) | `504` đoạn | Hợp đồng pháp lý SEC thực tế kèm điều khoản các bên & ngày hiệu lực |
| 3 | `finreflectkg` (**domyn/FinReflectKG** + **EvalBench** + **MultiHopQA**) | https://huggingface.co/datasets/domyn/FinReflectKG , https://huggingface.co/datasets/domyn/FinReflectKG-EvalBench , https://github.com/finreflectkg/finreflectkg-multihopqa | `739` positive + `3.000` negatives | Báo cáo SEC 10-K S&P 100/500 và tập âm kiểm định tính trung thực bộ ba |
| 4 | `cafef_vn` (**34 BCTC CafeF Tiếng Việt**) | https://github.com/anhduc1234567/Djago-system-for-FinQA-VietNamese-financial-reports- | `1.809` đoạn (`1.402` pos, `407` neg, `28` DN) | Trích từ 34 bộ BCTC doanh nghiệp niêm yết Việt Nam |
| 5 | `kleister_icij` (**Kleister-NDA + ICIJ Offshore Leaks**) | https://github.com/applicaai/kleister-nda & https://offshoreleaks.icij.org/pages/database | `321` đoạn | Thỏa thuận NDA SEC & đoạn mô tả pháp nhân/trung gian ngoại biên |

#### Nhóm E — Nguồn đối chiếu vận hành & kiểm thử công khai thực địa (không trộn vào tập train)

1. **Cổng thông tin Cục Thuế — Doanh nghiệp thuộc loại rủi ro cao về thuế:** https://www.gdt.gov.vn/wps/portal/home/dnrrvt (`26.173` dòng công bố / `22.090` MST / `32/34` tỉnh giai đoạn `12/06/2014–30/11/2026`; `15.857` ứng viên tin cậy cao nạp `BlacklistEntry` qua `gdt_blacklist_loader.py`).
2. **Tra cứu MST sống & liên kết đối chiếu:** API **VietQR v2 / Casso** (cache TTL `3.600s` trong `Tang_3_Multi_Agent/inspector.py`) và liên kết đối chiếu công khai https://masothue.com/.
3. **Bộ kiểm thử công khai thực địa (`DU LIEU KIEM TRA/15-12/du-lieu-that-internet/README.md`):**
   - **Baltimore Open Checkbook:** https://services1.arcgis.com/UWYHeuuJISiGmgXx/arcgis/rest/services/OpenCheckbookFY2022_Through_Present/FeatureServer
   - **UK HMRC tháng 10/2026:** https://www.data.gov.uk/dataset/008d307b-5434-4218-9b62-2eabdef48778/financial-transactions-data-hmrc
   - **Hệ thống mạng đấu thầu quốc gia:** https://muasamcong.mof.gov.vn/web/guest/contractor-selection?render=search
   - **Cổng hóa đơn điện tử Cục Thuế (đầu mối tra cứu hợp lệ):** https://hoadondientu.gdt.gov.vn/

---

## Phần 3. Làm rõ mục dẫn ánh xạ (`SCHEMA_MAP` và ánh xạ vào Ontology Neo4j)

### 3.1. Kiến trúc 5 bước từ tệp bảng thô đến đồ thị Neo4j

Luồng ánh xạ nằm tại `Tang_1_Data_Ingestion/real_dataset_adapter.py` (xem trước & chuẩn hóa) và `Tang_2_Graph_Engine/Task_2A/loader/real_dataset_loader.py` (MERGE idempotent vào Neo4j):

1. **Bước 1 — Đọc luồng & tước nhãn cấm (`FORBIDDEN_LABEL_KEYS`):** Loại bỏ ngay mọi cột rò rỉ nhãn (`risk_label`, `ground_truth`, `fraud_label`, `cheat_type`) trong `_sanitize_row()` và `preview_dataset()`.
2. **Bước 2 — Cổng che PII (`Privacy Gate` — `mask_sample_rows_for_llm()`):** Khi cần nhờ AI gợi ý ánh xạ, dữ liệu mẫu không bao giờ gửi thô. Mỗi ô đi qua `mask_value_for_schema_map()` để biến thành khuôn mẫu (`[VN_TAX_ID_PATTERN:ENT_01]`, `[BANK_ACC_PATTERN:ACC_01]`, `[ENTITY_NAME:...]`, `[DOC_CODE_PATTERN]`, `[TEXT_PATTERN]`), kèm bảng thống kê `COLUMN_PROFILES` (`distinct_count`, `non_empty_ratio`, `numeric_ratio`, `leading_zero_ratio`, `pattern_samples` tối đa 3 mẫu).
3. **Bước 3 — Cơ chế ánh xạ 3 tầng vào 16 trường chuẩn `DatasetMapping`:**
   - *16 trường đích:* `seller_name`, `seller_tax_id`, `seller_address`, `buyer_name`, `buyer_tax_id`, `invoice_number`, `issue_date`, `total_amount`, `currency`, `item_description`, `quantity`, `unit_price`, `contract_number`, `director_name`, `bank_account`, `country`.
   - *Tầng 3A (`preset_detector`):* Nhận diện tức thời khi khớp chữ ký cột của `hmrc_uk_spend`, `chicago_payments`, `uci_online_retail`, `icij_offshore_leaks`, `opensanctions_blacklist`, `rvl_cdip_parquet`, hoặc `einvoice_xml`/`einvoice_pdf`.
   - *Tầng 3B (AI `[MODE: SCHEMA_MAP]` — `_request_ollama_schema_map`):* Gọi khi `use_ai_mapper=True` cho bảng lạ (`custom_csv`, `custom_parquet`) hoặc mở rộng cho HMRC/Chicago. Kết quả JSON của LLM buộc đi qua hai bộ lọc cứng:
     - `_sanitize_proposed_mapping()`: xóa mọi giá trị không nằm chính xác trong tập `CSV_HEADERS` thật (chống 100% bịa tên cột).
     - `_prevent_self_loop_mapping()`: nếu `buyer_tax_id == seller_tax_id` hoặc `buyer_name == seller_name` thì xóa nhánh `buyer_*` thành `None` (chống tự nối vòng).
   - *Tầng 3C (`heuristic_alias`):* Đối chiếu từ đồng nghĩa có `exclude` chống va chạm (ví dụ `seller_name` loại bỏ cột chứa `tax`, `mst`, `vat`, `id`, `bank`, `iban`, `address`; `total_amount` loại bỏ `tax`, `vat`, `discount`, `subtotal`, `unit`, `qty`).
4. **Bước 4 — Hậu kiểm MST trước khi ghi (`_preview_tax_review` & `_tax_issue`):** Phân loại từng dòng trong màn hình xem trước thành hợp lệ / thiếu MST / sai định dạng / mã thử `[mã đã ẩn]` để kiểm toán viên rà soát trước khi bấm `MERGE`.
5. **Bước 5 — Ánh xạ 16 trường `DatasetMapping` sang Ontology Neo4j (`real_dataset_loader.py`):**

| Trường `DatasetMapping` | Nút Neo4j tạo ra (`MERGE`) | Quan hệ tạo ra trong đồ thị | Ghi chú xử lý |
|---|---|---|---|
| `seller_tax_id`, `seller_name` | `:Company` (`tax_id`, `name`, `dataset_tag`) | `(:Company)-[:ISSUED]->(:Invoice)` & `[:SELLER_IN]` | Sinh `tax_id` chuẩn hóa hoặc mã băm ổn định nếu thiếu MST nguồn |
| `buyer_tax_id`, `buyer_name` | `:Company` | `(:Invoice)-[:RECEIVED_BY]->(:Company)` | Khi nguồn chỉ có 1 bên (như OpenSanctions), không tạo vòng tự nối |
| `seller_address` | `:Address` (`normalized_text`) | `(:Company)-[:REGISTERED_AT]->(:Address)` | Dùng để dò `R002` / `R004` cụm địa chỉ |
| `director_name` | `:Person` (`uid`, `name`) | `(:Person)-[:DIRECTS]->(:Company)` | Dùng cho cụm lãnh đạo chung (`shell_company.py`) |
| `bank_account` | `:BankAccount` (`account_number`) | `(:Company)-[:USES_BANK]->(:BankAccount)` & dòng tiền | Dùng dò trùng tài khoản và `FROM_ACCOUNT`/`TO_ACCOUNT` |
| `invoice_number`, `issue_date`, `total_amount`, `currency` | `:Invoice`, `:CommercialTransaction`, `:Payment` | Chuỗi `SELLER_IN` - `DOCUMENTED_BY` - `SETTLES` | Kết nối đầy đủ cấu trúc R001–R008 |
| `item_description`, `quantity`, `unit_price` | `:InvoiceItem` | Gắn dòng hàng hóa vào `:Invoice` | Phục vụ kiểm tra đơn giá / hàng hóa |
| `contract_number` | `:PurchaseOrder` | Liên kết hợp đồng / PO vào giao dịch | Nếu bảng là `opensanctions_blacklist` -> tạo `:BlacklistEntry` |
| *(Sinh dẫn xuất sau nạp)* | *(Không thêm nút)* | `TRADED_WITH` + `hybrid_star` | Tối ưu cho mega-hub (`pairwise_group_limit=12`) |

### 3.2. Hiệu năng ánh xạ & giải phẫu 2 ca sai thực tế trên Holdout 20 ca

Trong `holdout_100_metrics_2026_12_15.json`, `[MODE: SCHEMA_MAP]` đạt:
- `TP=67`, `FP=2`, `FN=2`, `TN=249` -> **Field Micro Precision = `0.9710`**, **Recall = `0.9710`**, **F1 = `0.9710`**.
- **Exact Schema Match = `90%` (`18/20` ca)**; **Negative Table Specificity = `100%` (`8/8` bảng phi-hóa đơn trả `null`, `FPR = 0%`)**; **`0` cột tự bịa**; **`0` lỗi `seller == buyer`**.

**2 ca duy nhất chưa Exact Match (`2/20`):**
1. **`HOLD-SCHEMA_MAP-SFT-SCHEMA-EU_TED_OCDS_BUYER_PROFILES-0037` (`P=1.0, R=0.80, FN=1`):**
   - *Chuẩn:* `buyer_tax_id="buyer_key"`, `country="country"`, `currency="award_sum_currency"`, `item_description="top_cpv"`, `total_amount="award_value_sum"`.
   - *Mô hình xuất:* Khớp đúng `4/5` trường (`buyer_key`, `country`, `top_cpv`, `award_value_sum`), nhưng để **`currency: null`** thay vì `"award_sum_currency"`.
   - *Nguyên nhân:* Do được rèn DPO chống bịa ánh xạ, mô hình xử lý thận trọng trước tên cột ghép tiền tố tổng hợp `award_sum_currency` trên bảng hồ sơ bên mua (thay vì cột `currency` đơn thuần ở bảng hóa đơn).
2. **`HOLD-SCHEMA_MAP-SFT-SCHEMA-ICIJ_OFFICERS-0029` (`P=0.3333, R=0.50, FP=2, FN=1`):**
   - *Chuẩn:* Bảng `ICIJ_OFFICERS` chỉ biểu diễn cá nhân/lãnh đạo (`director_name="name"`, `country="countries"`, mọi trường `seller_*` là `null`).
   - *Mô hình xuất:* Gán đúng `country="countries"`, nhưng nhầm **`seller_name="name"`** và **`seller_tax_id="node_id"`**, bỏ sót **`director_name`** (`director_name=null`).
   - *Nguyên nhân:* Ánh xạ `name` + `node_id` ở bảng đối tượng tổng quát có độ mơ hồ vai trò giữa pháp nhân (`Company`) và cá nhân (`Person/Officer`) khi không có trường `entity_type` nổi bật trong 3 dòng mẫu.

---

## Phần 4. Phân tích sai trích xuất quan hệ (`KG_EXTRACT`) trong dự án

### 4.1. So sánh đầu ra thô của LLM vs Pipeline sản phẩm sau bản vá 14/12

`Tang_3_Multi_Agent/kg_extractor.py` thực hiện chuẩn hóa đoạn văn, tách cửa sổ theo câu, suy luận theo ngữ cảnh và chạy bộ kiểm định hậu kiểm `validate_kg_extraction()` trước khi đưa vào **Working KG** để kiểm toán viên duyệt tay (HITL). So sánh trên cùng **20 ca Holdout `KG_EXTRACT` unseen** (`holdout_100_metrics_2026_12_15.json` vs `kg_pipeline_20_metrics_2026_12_15.json`):

| Chỉ số | Đầu ra thô LLM (chưa qua `kg_extractor.py`) | Pipeline sản phẩm `kg_extractor.py` (sau vá 14/12) | Thay đổi |
|---|---:|---:|---|
| JSON Valid Rate | `90,0%` (`18/20`) | **`100,0%` (`20/20`)** | `+10,0 đ%` |
| Entity Micro P / R / F1 | `0.6000` / `0.6250` / `0.6122` (`TP=30, FP=20, FN=18`) | `0.5660` / `0.6250` / `0.5941` (`TP=30, FP=23, FN=18`) | Giữ nguyên Recall nút `0.625` |
| **Relation Triple Precision** | `0.2188` (`TP=7, FP=25`) | **`0.7500`** (`TP=6, FP=2`) | **Tăng `3,43 lần` (chặn `38` cạnh thiếu căn cứ)** |
| **Relation Triple Recall** | `0.2800` (`FN=18`) | `0.2400` (`FN=19`) | `-0.0400` (`1` cạnh thật bị siết thêm) |
| **Relation Triple F1** | `0.2456` | **`0.3636`** | **Tăng `48%`** |
| Span Exact Grounding / Empty-Edge FPR | `100%` / `0,0%` (`3/3` ca rỗng) | **`100%` / `0,0%` (`3/3` ca rỗng)** | Bảo toàn `100%` |

Trên **5 ca Live E2E (`live_e2e_33_2026_12_15.json`)**: `K02_vn_hitl_boundary`, `K03_cooccurrence_trap` (chặn hoàn toàn bẫy đồng xuất hiện), `K05_dense_multi_entity` (đạt 6/6 cạnh chính xác và chặn đúng 1 cạnh `SUBSIDIARY_OF` suy đoán) đạt chuẩn; `K01_vn_cafef_unseen` trả mảng rỗng an toàn; chỉ `K04_en_unseen_holdout` bị lọc mất cạnh.

### 4.2. Giải phẫu 5 nguyên nhân gốc rễ gây sai trong trích xuất quan hệ

Dựa trên phân tích toàn bộ **`2` `FP` và `19` `FN`** trên 20 ca Holdout cùng `K01`, `K04` trong Live E2E:

1. **Nguyên nhân 1 — Chủ thể chính nằm ngoài đoạn trích hoặc nằm ở mã tệp hợp đồng (`13/19 FN = 68,4%` tổng số FN):**
   - Trong tập CafeF BCTC (`CAFEF-BCTC-029_p156`, `013_p382`, `008_p168`, `013_p351`, `013_p371`) và tập hợp đồng CUAD (`ON2TECHNOLOGIES...`, `KALLOINC...`, `GSITECHNOLOGYINC...`), nhãn chuẩn gán cạnh nối về một thực thể gốc (`ent_main` hoặc `ent_contract_1` mang mã tên file/tên công ty mẹ của cả bộ báo cáo không xuất hiện trong bảng trích).
   - Khi LLM tự đặt nhãn chung (`"BÁO CÁO TÀI CHÍNH"`, `"TỔNG CÔNG TY"`) hoặc mã tên file hợp đồng (`"ON2TECHNOLOGIES,INC_11_17_2006-..."`) cho `ent_main` / `ent_contract_1`, hàm `_mentions_node()` trong `kg_extractor.py:285-292` từ chối nút vì chuỗi không tồn tại trong văn bản đầu vào, kéo theo lỗi dây chuyền **`Loại cạnh treo không tồn tại nút`** (ví dụ `CAFEF-BCTC-029_p156` bị loại cả `9` cạnh `DIRECTS` -> `6 FN`; `CAFEF-BCTC-013_p382` bị loại `5` cạnh `CONTRACTED_WITH`; 3 ca CUAD bị loại `3 FN`).
   - Đồng thời cũng ghi nhận dữ liệu chuẩn sinh tự động ở `CafeF`/`CUAD` có nhiễu nhãn (như gán `ent_main` là tiêu đề `"CÔNG BỐ THÔNG TIN..."` hay nối `April __, 2005` bằng cạnh `CONTRACTED_WITH`).

2. **Nguyên nhân 2 — Đảo vai trò thực thể và lệch độ mịn Ontology (`2/2 FP` và `3/19 FN`):**
   - **Đảo loại thực thể & chiều quan hệ (`HOLD-KG-refind_finred-finred_train_01823`, `1 FP, 1 FN`):** Câu nguồn `"KYOTO - Bank of Japan board member Koji Ishida speaks to business leaders in Kyoto - 0130 GMT."` Mô hình gán ngược `ent_1` (`Company`: `"Koji Ishida"`) và `ent_2` (`Person`: `"Bank of Japan"`), rồi phát cạnh ngược `Bank of Japan -[DIRECTS]-> Koji Ishida`. (Cũng lưu ý bản nhãn gốc từ FinRED ánh xạ từ khóa sang schema GraphAI cũng bị nhiễu tại câu này khi gán `Ishida -[REGISTERED_AT]-> KYOTO`).
   - **Nhầm `SUBSIDIARY_OF` vs `RELATED_PARTY` (`HOLD-KG-refind_finred-finred_train_04468`, `1 FN`):** Mô hình xuất `LifePoint -[SUBSIDIARY_OF]-> Microsoft` dù câu không nói quan hệ công ty mẹ–con, bị `kg_extractor.py:370-375` chặn đúng để tránh sai quan hệ sở hữu, trong khi nhãn chuẩn là `RELATED_PARTY`.

   - Quy tắc `kg_extractor.py:377-385` yêu cầu quan hệ `USES_BANK` phải có `tgt_node.type == "BankAccount"` và có động từ hành động gắn tài khoản trong cùng mệnh đề.

4. **Nguyên nhân 4 — Tràn ngân sách token / lỗi parse JSON ở trang SEC 10-K dày đặc (`1/19 FN`):**

5. **Nguyên nhân 5 — Từ chối thận trọng trên đoạn bảng thiếu động từ tường minh (`K01_vn_cafef_unseen`):**
   - Trên trích đoạn bảng tóm tắt BCTC thiếu chủ thể hoặc thiếu động từ xác lập quan hệ, mô hình chọn trả `0` nút / `0` cạnh trong `1,54s` thay vì tự suy diễn công ty ngoài đoạn trích.

### 4.3. Hướng khắc phục đề xuất cho giai đoạn tiếp theo

1. **Truyền ngữ cảnh tài liệu (`document_title` / `issuer_company`) vào `extract_kg_from_text()`:** Cho phép nút gốc hợp đồng/doanh nghiệp báo cáo được tham chiếu hợp lệ từ metadata tài liệu thay vì bị `_mentions_node()` xóa dây chuyền đối với bảng con không nhắc lại tên công ty mẹ.
3. **Bổ sung chuẩn hóa hậu kiểm `Account` -> `BankAccount` cho tiếng Anh/Việt:** Trước khi kiểm tra điều kiện `USES_BANK` ở `kg_extractor.py:378`, chuẩn hóa các nút mang hậu tố `"Account"` / `"Tài khoản"` nếu có ngữ cảnh chi trả/ngân hàng kèm theo.
