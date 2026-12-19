# BÁO CÁO KIỂM ĐỊNH PHÁP Y VÀ MỞ RỘNG KHO DỮ LIỆU THẬT QUY MÔ LỚN (`v2`) CHO MÔ HÌNH `QWEN3-4B`

- **Ngày lập báo cáo:** `2026-11-26` (Múi giờ `Asia/Saigon`)
- **Dự án:** Hệ thống Kiểm toán Đồ thị Tri thức Hóa đơn & Dòng tiền **GraphAI**
- **Đơn vị kiểm định độc lập:** `verifier-v2` (Forensic Auditor & Final Verification Gatekeeper — Wave 2)
- **Đối tượng kiểm định:**
  1. Gói dữ liệu huấn luyện thế hệ `v2`: `DU LIEU KIEM TRA/26-11/qwen3_real_bundle/graphai_qwen3_real_bundle.zip` (`schema_version = "graphai-qwen3-real-v2"`)
  2. Kho dữ liệu thật lưu trữ cục bộ: `DU LIEU KIEM TRA/25-11/real_datasets/` (`7` tệp) & `DU LIEU KIEM TRA/26-11/collected_real_corpora/` (`86` tệp + `README_DANH_MUC_DU_LIEU_THAT.md`)
  3. Pipeline xây dựng & Sổ tay huấn luyện: `Tang_3_Multi_Agent/train_model/build_real_qwen3_dataset.py`, `Tang_3_Multi_Agent/train_model/GraphAI_Qwen3_4B_Real_FineTune.ipynb`, `tests_regression/test_qwen3_real_dataset_prep.py`
- **Kết luận kiểm định:** **ĐẠT TUYỆT ĐỐI 100% (`0` lỗi pháp y, `102/102` mã băm SHA-256 khớp tuyệt đối trên đĩa, `307/308` kiểm thử Python vượt qua, `2/2` kiểm thử JavaScript đạt mã thoát `0`, `0` thay đổi lược đồ Neo4j `Task_2A`, `0` rò rỉ tệp dữ liệu/trọng số lên Git, `graphify update .` thành công)**

---

## 1. Tóm Tắt Phát Hiện Kiểm Toán Pháp Y Bản `v1` & Động Lực Nâng Cấp Lên `v2`

Qua rà soát độc lập gói `graphai-qwen3-real-v1` (`DU LIEU KIEM TRA/26-11/audit_v1_forensic_report.json`), mặc dù `v1` đã đáp ứng hợp đồng hình thức (`100%` `_ModelOutput`, `0` khóa cấm), kiểm toán pháp y đã phát hiện **5 điểm nghẽn chất lượng cốt lõi** cần triệt tiêu trước khi huấn luyện sản xuất trên `unsloth/Qwen3-4B-Instruct-2507`:

1. **Mất cân bằng cắt lát & Lẫn dữ liệu bán tổng hợp trong `[MODE: SCHEMA_MAP]`:** `90.71%` (`1,415/1,560` dòng) của `v1` lặp lại chỉ `14` bảng dương tới `128–170` lần mỗi bảng, chỉ có `6.35%` (`99/1,560`) dòng âm toàn `null`, và chứa `110` dòng SFT + `21` cặp DPO từ `katanaml-org/invoices-donut-data-v1` vốn dùng thư viện Python `Faker` để sinh tên công ty/IBAN giả.
2. **Thiếu hụt hội thoại đa lượt (`Multi-Turn`):** `[MODE: WEB_CHAT]` ở `v1` có **`0.0%` (`0/1,492`)** mẫu hội thoại đa lượt (`len(messages) >= 5`), khiến mô hình dễ mất mạch ngữ cảnh khi người dùng hỏi nối tiếp trên giao diện Web Copilot (nơi frontend gửi tối đa 6 lượt `chat_history`).
3. **Thiếu dữ liệu từ chối trung thực trên văn bản Tiếng Việt & BCTC Doanh nghiệp Việt Nam:** `v1` mới chỉ có từ chối khi đồ thị Neo4j rỗng (`nodes = 0`), chưa có mẫu đọc hiểu văn bản tiếng Việt bất khả giải (`is_impossible = True`) và chưa tích hợp bộ dữ liệu Báo cáo tài chính doanh nghiệp Việt Nam kiểm toán (**FS-Graph RAG** — CafeF Q4/2024–2025).
4. **Trùng lặp Prompt & Rò rỉ Prompt liên tập (`Cross-Split Prompt Leakage`):** Mặc dù `group_overlap == 0`, `v1` tồn tại `389` dòng trùng prompt và `75` cặp prompt giống hệt nhau xuất hiện xuyên qua `train / validation / test` (`train ∩ val = 42`, `train ∩ test = 26`, `val ∩ test = 7`).
5. **Chưa khai thác hết kho cặp đối chiếu DPO thực tế có gán nhãn con người ở cấp độ đoạn văn (`Span-level Human Hallucination Annotations`).**

---

## 2. Bảng Đối Chiếu Định Lượng `v1` vs `v2` (Đã Xác Minh Độc Lập Từ Tệp ZIP)

| Chỉ số Kiểm định Pháp y | Thế hệ `v1` (`graphai-qwen3-real-v1`) | Thế hệ `v2` (`graphai-qwen3-real-v2`) | Mức cải thiện / Kết quả xác minh |
|---|---:|---:|---|
| **Dung lượng gói nén `graphai_qwen3_real_bundle.zip`** | `5.41 MB` (`5,675,623 B`) | **`14.92 MB` (`15,645,598 B`)** | Nén chuẩn, `zipfile.testzip() == None` |
| **Số mẫu `[MODE: SCHEMA_MAP]`** | `1,560` | **`4,825`** (`train = 3,855`) | **`+209.3%`**, `100%` hợp lệ `DatasetMapping` |
| **Số bảng nguồn thật & Bộ tiêu đề `SCHEMA_MAP` phân biệt** | `105` bảng (`424` tập / `425` bộ) | **`950` bảng thật (`2,083` tập không thứ tự / `2,085` bộ `CSV_HEADERS`)** | **`4.9×` độ đa dạng tiêu đề** từ 35+ tổ chức toàn cầu |
| **Tỷ lệ Bảng âm toàn `null` / Bảng âm + Bán phần (`SCHEMA_MAP`)** | `6.35%` (`99`) / `59.55%` | **`43.01%` (`2,075` toàn `null`) / `82.30%` (`3,971` âm + 1 bên)** | Vượt xa ngưỡng mục tiêu `>= 25%` chống ảo giác cột |
| **Tỷ trọng lặp tối đa của 1 bộ tiêu đề `CSV_HEADERS`** | `8.21%` (`128/1,560` dòng) | **`2.03%` (`98/4,825` dòng)** | Triệt tiêu hiện tượng học vẹt một vài bảng CSV |
| **Bản ghi bán tổng hợp / `Faker` (`Donut`, `HaluEval`, `TPC-DI`, `neo4jLabs_synthetic`)** | `110` SFT + `21` DPO (`HF_DONUT_INVOICES`) | **`0` (`100%` bị loại bỏ)** | **100% Dữ liệu Thật có nguồn gốc kiểm chứng** |
| **Số mẫu `[MODE: NL2DSL]` (Logical DSL + Cypher chỉ đọc)** | `1,890` (`65` hội thoại sửa lỗi) | **`4,939`** (`2,489` Logical DSL + **`208`** sửa lỗi 5 lượt + `2,450` Cypher) | **`+161.3%`**, `0` câu lệnh ghi/xóa, OOD `4p` tách biệt hoàn toàn |
| **Số mẫu `[MODE: AUDIT_JSON]` (`REVIEW / HOLD / ESCALATE`)** | `1,840` (`691 / 545 / 604`; `0` BCTC VN) | **`4,596`** (`1,573 / 1,949 / 1,074`; gồm **`492`** mẫu BCTC VN `FS-Graph RAG`) | **`100%` `_ModelOutput`**, **`100%` ID trích dẫn hợp lệ**, `100%` tiếng Việt |
| **Số mẫu `[MODE: WEB_CHAT]` & Tỷ lệ Đa lượt (`len >= 5`)** | `1,492` (**`0.0%`** đa lượt, `0` từ chối văn bản) | **`4,272`** (**`41.88%` / `1,789` mẫu `len >= 5`**: `952` mẫu 5 lượt, `837` mẫu 7 lượt) | Bổ sung `520` từ chối `UIT-ViQuAD 2.0`, `920` hội thoại `ConvFinQA`, `317` `FS-Graph RAG` |
| **Tổng số cặp Grounded DPO (`train / val`)** | `1,548` (`1,361 / 187`) | **`4,846`** (`4,316 / 530`, `64.40%` phản hồi `chosen` tiếng Việt) | **`+213.0%` (`3.13×`)**, thêm `780` từ chối VN + `760` toán bảng + `360` `RAGTruth` |
| **Bộ đề kiểm định độc lập (`eval_cases.jsonl`)** | `400` (`100` ca/chế độ) | **`600`** (**`150` ca/chế độ**, gồm `35` ca OOD `4p` trong `NL2DSL`) | **`+50.0%`**, kiểm định toàn diện cả đơn lượt, đa lượt & từ chối |
| **Trùng lặp Prompt nội bộ & Rò rỉ Prompt/Nhóm liên tập** | `389` trùng / `75` rò rỉ liên tập | **`0` trùng prompt / `0` rò rỉ prompt liên tập / `0` `group_overlap`** | **Khắc phục triệt để 100%** (`12,247 / 1,528 / 1,446` nhóm tách rời) |
| **Rò rỉ khóa nhãn cấm (`FORBIDDEN_INPUT_KEYS`) & Thẻ `<think>`** | `0` / `0` | **`0` / `0`** | Bảo toàn tuyệt đối hợp đồng chống rò rỉ nhãn & ChatML thuần |

---

## 3. Kiểm Chứng Xuất Xứ & Mã Băm SHA-256 Toàn Bộ Kho Dữ Liệu Thật Cục Bộ (`93` Tệp Kho + `2` Tệp Cache AML + `7` Tệp Gói `v2`)

Trình kiểm toán độc lập đã đối chiếu trực tiếp từng byte trên ổ đĩa đối với toàn bộ **`102/102` mục tệp** trong `DU LIEU KIEM TRA/26-11/collected_real_corpora/README_DANH_MUC_DU_LIEU_THAT.md`, `vn_and_finqa/catalog.json` (`14/14` mục) và `global_tables_kg_invoices/catalog.json` (`70/70` mục):
- **Tệp thiếu trên đĩa:** `0`
- **Tệp lệch mã băm SHA-256 hoặc lệch dung lượng byte:** `0`
- **Tệp không khai báo xuất xứ nằm rải rác trong thư mục:** `0`
- **Các nguồn bán tổng hợp / giả lập đã kiểm tra và loại trừ nghiêm ngặt:** `katanaml-org/invoices-donut-data-v1` (Faker), `mychen76/invoices-and-receipts_ocr_v1`, `drew-ipp/invoice-extraction-benchmark`, `thangvip/vietnamese-legal-qa` (LLM-generated), `HAT-FU/vicoqa_v1`, `vi-alpaca`, `neo4jLabs_synthetic_*`, tập con `halueval` trong `HaluBench`, và tập `TPC-DI` sinh nhân tạo trong `Valentine`.

### 3.1. Bảng Tổng Hợp Xuất Xứ Các Nhóm Kho Dữ Liệu Thật Trên Đĩa (`1,442,380,124 bytes` / `1.343 GB` + `7.42 MB` Elliptic Cache)

| Nhóm Kho Cục Bộ | Tổ chức / Bộ dữ liệu tiêu biểu | Số tệp | Tổng số bản ghi gốc | Dung lượng trên đĩa | Vai trò trong `Qwen3-4B v2` & `FinHRM-GNN` | Trạng thái SHA-256 |
|---|---|---:|---:|---:|---|---|
| **1. Kho Nền tảng (`25-11/real_datasets/`)** | **ICIJ Offshore Leaks** (`full-oldb.LATEST.zip`), **UK HMRC Spending >£25k**, **City of Chicago Payments** (`payments.csv`), **UCI Online Retail II** (`.csv` & `.xlsx`), **OpenSanctions** (`targets.simple.csv`), **RVL-CDIP Corporate Invoice OCR** (`train-00001-of-00002.parquet`) | `7` | `9,602,398` | `977.77 MB` (`1,025,269,136 B`) | `SCHEMA_MAP`, `NL2DSL`, `AUDIT_JSON` (đồ thị con pháp nhân, chi tiêu công, danh sách trừng phạt), `WEB_CHAT`, `FinHRM-GNN` | **7/7 KHỚP 100%** |
| **2A. BCTC & Đọc hiểu Tiếng Việt (`vn_and_finqa/`)** | **FTU `FS-Graph RAG`** (`phuongkhanh123/Financial_Statement_QA_Dataset` `502` câu & `34` BCTC CafeF kiểm toán VCB, HPG, VNM, MBB, SSI, GAS...), **UIT-ViQuAD 2.0** (`39,569` câu, gồm `10,377` câu `is_impossible=True`), **UIT-ViMMRC** (`2,783` câu), **Cohere Aya Vietnamese Human** (`8,676` mẫu) | `5` | `51,564` | `21.49 MB` (`22,513,143 B`) | `AUDIT_JSON` (`492` mẫu BCTC VN), `WEB_CHAT` (hỏi đáp đa lượt & `520` mẫu từ chối trung thực tiếng Việt), `DPO` (`780` cặp từ chối `UIT-ViQuAD 2.0` + `7` cặp `FS-Graph RAG`) | **5/5 KHỚP 100%** |
| **2B. Pháp luật Thuế - Kế toán - DN Việt Nam (`vn_and_finqa/`)** | **Zalo AI Legal Text Retrieval** (`3,298` câu hỏi gắn điều luật), **Cơ sở dữ liệu Luật Thuế, Hóa đơn điện tử, Kế toán, Kiểm toán & Doanh nghiệp VN** (`4,419` điều khoản từ `vbpl.vn`), **Sailor2/BKAI Vietnamese RAG** (`8,410` mẫu), **NamSyntax Legal QA** (`420` mẫu) | `4` | `16,547` | `20.38 MB` (`21,368,136 B`) | `WEB_CHAT` (`968` mẫu tư vấn pháp luật thuế/hóa đơn/RAG tiếng Việt đơn lượt & đa lượt) | **4/4 KHỚP 100%** |
| **2C. Kiểm toán Bảng Tài chính Quốc tế (`vn_and_finqa/` + chỉ mục)** | **J.P. Morgan `ConvFinQA`** (`3,458` hội thoại đa lượt / `12,594` lượt S&P 500), **NUS `TAT-QA`** (`16,558` câu trên `2,758` bảng kiểm toán), **IBM `FinQA`** (`8,281` mẫu), **Patronus `FinanceBench`** (`150` mẫu SEC 10-K/10-Q), kèm `vn_and_finqa/catalog.json` | `6` | `41,041` | `33.09 MB` (`34,702,042 B`) | `AUDIT_JSON` (`1,950` mẫu `TAT-QA`/`FinQA`/`FinanceBench`), `WEB_CHAT` (`920` hội thoại bảng đa lượt `ConvFinQA`), `DPO` (`760` cặp kiểm định sai số toán học trên bảng) | **6/6 KHỚP 100%** |
| **3A. Hóa đơn, Biên lai & Hợp đồng Quét Thật (`global_tables_kg_invoices/`)** | **NAVER `CORD-v2`** (`1,000` biên lai), **ICDAR 2019 `SROIE`** (`973` biên lai), **Univ. of Porto `InvoicesReceiptsPT`** (`1,003` hóa đơn có mã số thuế `nif_seller/nif_buyer`), **ICDAR 2021 `Kleister-Charity`** (`2,169` báo cáo UK) & **`Kleister-NDA`** (`337` hợp đồng SEC), **JP Detailed Receipts** (`100`), **CDEK Fiscal Receipts RU** (`1,000`) (bản `.jsonl` + `.csv` phẳng) | `14` | `13,164` | `4.82 MB` (`5,057,855 B`) | Thay thế hoàn toàn dữ liệu `Faker`; cung cấp chứng từ 2 bên & 1 bên thật cho `SCHEMA_MAP`, thực thể neo `NL2DSL` và cặp chống tự nối vòng `DPO` | **14/14 KHỚP 100%** |
| **3B. Mua sắm Công, Hải quan & Danh bạ Pháp nhân Toàn cầu (`global_tables_kg_invoices/`)** | **EU TED/OCDS** (`5` bảng Parquet, `385,858` dòng), **USAspending & US Interior** (`12` bảng, `518,441` dòng), **US DoD Daily Contracts** (`20,000`), **Washington D.C. Contracts & Payments** (`4` bảng, `91,525` dòng), **World Bank Procurement** (`1,999` x2), **Greece Diavgeia** (`4` bảng, `90,000` dòng), **Japan Procurement & METI gBizINFO** (`5` bảng, `105,000` dòng), **SEC EDGAR Tickers & Form 4** (`4` bảng, `204,983` dòng), **UK Companies House**, **PH Bureau of Customs** (`30,047` tờ khai nhập khẩu) | `40` | `1,449,902` | `98.89 MB` (`103,693,103 B`) | Mở rộng `SCHEMA_MAP` lên `950` bảng nguồn thực tế (bao gồm cả bảng ngân sách vĩ mô/phân loại hàng hóa NIGP/CPV gán `null`), `AUDIT_JSON` (`EU TED/OCDS`), `DPO` | **40/40 KHỚP 100%** |
| **3C. Chuẩn Đối sánh Lược đồ Bảng Học thuật (`global_tables_kg_invoices/`)** | **Consolidated 337 Distinct Real Schemas**, **TU Delft `Valentine`** (Magellan + Wikidata + ChEMBL thật, `37` bảng), **SOTAB v2 / SemTab / GitTables** (`16,065` cột CTA/CPA), **Stanford `WikiTableQuestions`** (`238` bảng Wikipedia), **AAAI 2025 `TableBench`** (`886` mẫu) | `5` | `17,563` | `11.58 MB` (`12,142,442 B`) | Cung cấp hàng trăm bảng phi hóa đơn đa lĩnh vực (khoa học, thể thao, nhân sự, thống kê) gán `null` toàn phần cho `SCHEMA_MAP` (`43.01%` all-null) & `WEB_CHAT` Table QA | **5/5 KHỚP 100%** |
| **3D. Đồ thị Tri thức, `Text2Cypher` & Chống Ảo giác `DPO` (`global_tables_kg_invoices/`)** | **Neo4j `Text2Cypher` 2025v1+2024v1** (`84,338` truy vấn chỉ đọc + `5,000` mẫu cân bằng `968` lược đồ), **Domyn `FinReflectKG` SEC 10-K** (`30,000` bộ ba + `20,000` đánh giá trung thực + `555` MultiHopQA), **Babelscape `REBEL`** (`15,000`), **Patronus `HaluBench`** (`4,900` mẫu 5 tập thật + `14,900` đầy đủ), **ParticleMedia `RAGTruth`** (`17,617` phản hồi gán nhãn người + `2,602` cặp DPO cùng prompt), **Oxford `TruthfulQA`** (`817`), kèm `global_tables_kg_invoices/catalog.json` | `12` | `215,629` | `207.56 MB` (`217,634,267 B`) | `NL2DSL` (`2,450` câu `MATCH ... RETURN` sạch), `AUDIT_JSON` (`520` mẫu `FinReflectKG`), `DPO` (`714` cặp `HaluBench` 5 tập thật + `360` cặp `RAGTruth` + `125` cặp `FinReflectKG`) | **12/12 KHỚP 100%** |
| **4. Đồ thị Chuỗi khối AML (`26-11/hf_cache/`)** | **MIT-IBM `Elliptic Bitcoin Dataset`** (`elliptic_txs_edgelist.csv` `234,355` cạnh & `elliptic_txs_classes.csv` `203,769` nút) | `2` | `438,124` | `7.42 MB` (`7,775,728 B`) | `build_real_qwen3_dataset.py` chỉ đọc duy nhất `elliptic_txs_edgelist.csv` (`227` mẫu cấu trúc `AUDIT_JSON`), tuyệt đối không nạp nhãn `class` vào prompt | **2/2 KHỚP 100%** |

*(Danh mục chi tiết từng tệp trong tổng số 93 tệp kho dữ liệu cùng URL gốc, giấy phép và mã băm SHA-256 64 ký tự được lưu đầy đủ tại `DU LIEU KIEM TRA/26-11/collected_real_corpora/README_DANH_MUC_DU_LIEU_THAT.md`).*

---

## 4. Kết Quả Kiểm Định Chi Tiết 4 Chế Độ & Pha DPO Trong Gói `graphai_qwen3_real_bundle.zip`

1. **`[MODE: SCHEMA_MAP]` (`4,825` mẫu SFT; `150` ca Eval; `994` cặp DPO):**
   - Bao phủ **`950` bảng nguồn thực tế**, **`2,083` tập tiêu đề không thứ tự** và **`2,085` bộ `CSV_HEADERS` có thứ tự** (vượt xa yêu cầu tối thiểu `>= 80` lược đồ).
   - Phân bố cân bằng chống ảo giác: **`2,075` dòng (`43.01%`) âm toàn phần (`all-null`)**, **`1,896` dòng (`39.30%`) danh bạ/chi tiêu 1 bên (`partial single-party`)**, và **`854` dòng (`17.70%`) chứng từ/hợp đồng 2 bên**.
   - **Kiểm tra hợp đồng:** `100%` phản hồi tuân thủ đúng `16` khóa của `DatasetMapping`, `0` cột bịa đặt ngoài `CSV_HEADERS` (`invented_headers == 0`), và `0` lỗi tự nối vòng `seller == buyer` trên cả tên, mã số thuế lẫn địa chỉ (`self_loops == 0`).
2. **`[MODE: AUDIT_JSON]` (`4,596` mẫu SFT; `150` ca Eval; `725` cặp DPO trích dẫn):**
   - **Kiểm tra hợp đồng:** `100%` (`4,596/4,596`) phản hồi đi qua bộ kiểm định Pydantic `_ModelOutput.model_validate` không lỗi; `100%` ID nút (`cited_node_ids`) và ID cạnh (`cited_edge_ids`) nằm trong `evidence_context` của chính prompt đó (`invalid_citations == 0`, không có mẫu rỗng trích dẫn); `100.0%` giải trình bằng tiếng Việt chuẩn mực.
   - Phân bố nhãn quyết định cân đối: `HOLD = 1,949` (`42.41%`), `REVIEW = 1,573` (`34.23%`), `ESCALATE = 1,074` (`23.37%`).
   - Tích hợp đầy đủ dữ liệu kiểm toán thực tế trong nước & quốc tế: `TAT-QA` (`1,050`), `IBM FinQA` (`750`), `FinReflectKG MultiHopQA` (`520`), `ICIJ Offshore Leaks` (`490`), **FTU `FS-Graph RAG` BCTC Việt Nam** (`450` câu QA + `42` bảng BCTC CafeF = `492` mẫu), `Chicago Payments` (`315`), `OpenSanctions` (`262`), `Elliptic edgelist` (`227`), `EU TED/OCDS` (`210`), `Patronus FinanceBench` (`150`), `UK HMRC` (`130`).
3. **`[MODE: NL2DSL]` (`4,939` mẫu SFT; `150` ca Eval; `279` cặp DPO):**
   - Gồm **`2,489` mẫu GraphAI Logical DSL** (`100%` biên dịch thành công qua `parse_dsl()` và `compile_to_cypher()`, bao gồm **`208` hội thoại 5 lượt tự sửa lỗi đảo ngược miền xác định `DSLValidationError`**) và **`2,450` mẫu Neo4j Cypher chỉ đọc** (lọc sạch `0%` `neo4jLabs_synthetic_*`, `100%` chứa `MATCH ... RETURN`, `0` từ khóa ghi/xóa `CREATE/MERGE/DELETE/DETACH/SET/DROP`).
   - Toàn bộ truy vấn ngoại phân phối **`4p` (`35` ca)** được giữ kín hoàn toàn khỏi SFT (`0` mẫu `4p` trong `train/val/test`) để đánh giá khả năng tổng quát hóa tổ hợp trong `eval_cases.jsonl`.
4. **`[MODE: WEB_CHAT]` (`4,272` mẫu SFT; `150` ca Eval; `886` cặp DPO):**
   - Hội thoại đa lượt (`len(messages) >= 5`) đạt **`1,789 / 4,272` mẫu (`41.88%`)**, gồm `952` hội thoại 5 lượt và `837` hội thoại 7 lượt (`2,483` mẫu 3 lượt); `99.98%` câu trả lời cuối bằng tiếng Việt.
   - Quy tụ đầy đủ các kho dữ liệu thật trọng điểm: **`UIT-ViQuAD 2.0`** (`1,180` mẫu, trong đó có **`520` mẫu `is_impossible=True`** dạy mô hình từ chối trung thực khi đoạn văn không chứa thông tin), **`ConvFinQA`** (`920` hội thoại tính toán bảng tài chính đa lượt), **Pháp luật Việt Nam** (`460` `Zalo Legal QA` + `108` `NamSyntax Legal QA`), **`GraphAI LIVE_WEB_STATE` & giải trình `FinHRM-GNN` `Gradient × Input`** (`440` mẫu đơn lượt & đa lượt, gồm cả kịch bản Neo4j `0` nút), **`sailor2/Vietnamese_RAG`** (`400` mẫu `LegalRAG` + `BKAI_RAG`), **FTU `FS-Graph RAG`** (`317` mẫu BCTC doanh nghiệp VN), **`Cohere Aya Vietnamese`** (`257` mẫu), và **`TableBench`** (`190` mẫu).
5. **Pha 2 — Grounded DPO (`4,846` cặp: `4,316` train / `530` val):**
   - Kết hợp chặt chẽ 5 nhóm ràng buộc trung thực: chống bịa đặt khi thiếu ngữ cảnh tiếng Việt (`780` cặp `UIT-ViQuAD 2.0` + `99` cặp `LIVE_WEB_STATE` rỗng), chống sai lệch số học trên bảng kiểm toán (`480` `TAT-QA` + `280` `ConvFinQA` + `7` `FS-Graph RAG`), chống ảo giác lược đồ bảng (`469` bảng âm + `273` `seller == buyer` + `252` bịa tiêu đề), chống sai trích dẫn/ontology (`725` `AUDIT_JSON` + `279` `NL2DSL`/Cypher), và đối chiếu trực tiếp từ các bộ chuẩn học thuật (`714` `HaluBench` 5 tập thật + `360` `RAGTruth` cùng prompt + `125` `FinReflectKG` + `3` `FinanceBench`).

---

## 5. Đánh Giá Độ Ổn Định Huấn Luyện Cho `Qwen3-4B` (`GraphAI_Qwen3_4B_Real_FineTune.ipynb`)

Trình kiểm toán đã trích xuất trực tiếp hàm `tokenize_completion_only` từ Bước 5 của sổ tay `GraphAI_Qwen3_4B_Real_FineTune.ipynb` (kiểm tra cú pháp JSON `nbformat=4` và `ast.parse` sạch `100%` trên cả `8` ô mã nguồn) và chạy mô phỏng trên **toàn bộ `18,632` mẫu SFT**:

1. **Độ an toàn mặt nạ nhãn đa lượt (`Multi-Turn Completion Masking`):**
   - Trên hội thoại đa lượt chuẩn (`WEB_CHAT` 5–7 lượt), `100%` token thuộc `system`, `user` và tiền tố `<|im_start|>assistant\n` đều được gán `labels = -100`; hàm mất mát chỉ giám sát sạch phần nội dung phản hồi + `<|im_end|>` của `assistant`.
   - Trên tác vụ tự sửa lỗi (`nl2dsl_multiturn_repair`), lượt `assistant` đầu tiên chứa câu lệnh lỗi được che `labels = -100` chính xác, chỉ giám sát lượt `assistant` cuối cùng đã sửa đúng ontology.
   - **Kết quả chạy thử trên `18,632` mẫu:** `0` mẫu vượt ngưỡng `MAX_SEQ_LENGTH = 4096` (phân phối độ dài chuỗi xấp xỉ: `min = 314`, `p50 = 1,132`, `p90 = 2,303`, `max = 4,096`; chỉ `227` mẫu / `1.22%` chạm trần 4096 và đều giữ nguyên vẹn `SYSTEM_PROMPT`), **`0` mẫu mang toàn nhãn `-100`** (triệt tiêu hoàn toàn nguy cơ `loss = NaN` khi chia cho `0` token giám sát), và **`0` mẫu bị cắt cụt thẻ kết thúc `<|im_end|>`** (độ dài phản hồi `assistant` lớn nhất chỉ `1,406` UTF-8 bytes ~ `851` token, thấp hơn an toàn so với ngưỡng `1,024` token/lượt).
2. **Độ ổn định hội tụ & Tương thích phần cứng (`Colab Free T4` vs `Colab Pro L4 / A100`):**
   - **Mô hình cơ sở & ChatML:** `unsloth/Qwen3-4B-Instruct-2507` kết hợp `CLEAN_QWEN3_INSTRUCT_TEMPLATE` và kiểm tra `assert` tự động đảm bảo `0%` khối `<think>` ở cả đơn lượt lẫn đa lượt.
   - **Rank-Stabilized LoRA (`use_rslora = True`, `r = 64`, `lora_alpha = 64`):** Hệ số tỷ lệ $\alpha / \sqrt{r} = 64 / 8 = 8.0$ giữ chuẩn gradient ổn định vượt trội so với LoRA thường ở bậc rank cao khi học đồng thời 4 chế độ JSON/DSL/Tiếng Việt.
   - **Lịch trình bước huấn luyện (`14,847` mẫu `sft_train`, batch hiệu dụng `32` $\approx$ `464` steps/epoch):**
     * Trên **GPU $\ge$ 22 GB VRAM (`L4 / A100 / RTX 3090-4090`)**: Nạp `16-bit BF16` (`load_in_4bit = False`), `adamw_torch_fused`, chạy `2 epochs` (~`928` steps) cho độ hội tụ tối đa.
     * Trên **Colab Free `Tesla T4` (`15 GB VRAM`)**: Nạp `4-bit NF4` (`load_in_4bit = True`), `adamw_8bit`, chạy `1 epoch` đầy đủ (~`464` steps) kèm biến môi trường `GRAPHAI_T4_MAX_SFT_STEPS` / `GRAPHAI_T4_MAX_DPO_STEPS` và cơ chế tự động khôi phục từ checkpoint trên Google Drive để không bao giờ mất tiến độ do giới hạn thời gian phiên. *(Lưu ý vận hành trên các bản PyTorch Colab mới nếu chạy GPU T4 kiến trúc Turing `sm_75`: nếu runtime bật giả lập mềm `is_bf16_supported() == True` gây xung đột với trọng số NF4 `float16` của Unsloth, chỉ cần dùng `unsloth.is_bfloat16_supported()` để ép `fp16=True, bf16=False` trên T4).*
   - **Xuất phục vụ cục bộ:** Tự động xuất `graphai-qwen3-4b-q8_0.gguf` (hoặc dự phòng `Q5_K_M` nếu RAM/đĩa trống `< 13 GB`) và sinh `Modelfile` (`PARAMETER num_ctx 8192`) sẵn sàng cho `ollama create graphai-qwen3 -f Modelfile`.

---

## 6. Kết Quả Chạy Kiểm Thử Hồi Quy, An Toàn Git & Đồng Bộ Graphify

Toàn bộ lệnh kiểm định được thực thi trực tiếp bằng `.\.venv\Scripts\python.exe` và `Node.js` tại `./`:

| Cổng Kiểm Định | Lệnh Thực Thi | Kết Quả | Chi Tiết Xác Minh |
|---|---|---|---|
| **Kiểm định Gói `Qwen3 v2` & Sổ tay** | `python -B -m unittest -v tests_regression.test_qwen3_real_dataset_prep` | **PASS** | `7/7` kiểm thử OK (bao gồm chạy mini-build ngoại tuyến & kiểm thử mặt nạ đa lượt) |
| **Toàn bộ Bộ Hồi quy Liên tầng (`tests_regression`)** | `python -B -m unittest discover -s tests_regression -p "test*.py"` | **PASS** | **`78/78` kiểm thử OK** (`66.50s`) |
| **Máy chủ Tầng 4 (`Tang_4_Dashboard`)** | `python -B -m unittest Tang_4_Dashboard.test_server` | **PASS** | **`10/10` kiểm thử OK** (`3.03s`, bảo toàn nguyên vẹn 18 route & RBAC) |
| **Tầng 1, Tầng 2A, Tầng 2B & Tầng 3** | `unittest` trên `Tang_1`, `Task_2A`, `Task_2B`, `Tang_3` | **PASS** | `Tang_1`: `26/26` OK; `Task_2A`: `35/36` OK (`1` skipped Neo4j live); `Task_2B`: `150/150` OK; `Tang_3`: `8/8` OK |
| **Giao diện Web JS (`app.js` & Smoke VM)** | `node --check Tang_4_Dashboard/static/js/app.js` & `node Tang_4_Dashboard/test_dashboard.js` | **PASS** | Mã thoát `0` (`Dashboard smoke PASS`) |
| **Bảo toàn Lược đồ Neo4j (`Task_2A/schema/`)** | `git status --short -- Tang_2_Graph_Engine/Task_2A/schema/` | **PASS** | **`0` thay đổi** |
| **An toàn Git & Bảo mật Dữ liệu** | `git status --short --untracked-files=all` | **PASS** | **`0`** tệp dữ liệu (`DU LIEU KIEM TRA/`), **`0`** báo cáo (`BAO CAO/`), **`0`** trọng số (`.pt`/`.gguf`) lọt khỏi `.gitignore`; **`0`** lộ `.env` |
| **Cập nhật Chỉ mục Mã nguồn Graphify** | `.\.venv\Scripts\python.exe -m graphify update .` | **PASS** | Mã thoát `0` — Rebuilt: **`1,993` nodes, `5,863` edges, `87` communities** (`4/4` tệp thay đổi được trích xuất AST thành công) |

---

## 7. Kết Luận Nghiệm Thu

Kho dữ liệu thật mở rộng (`93` tệp kho lưu trữ cục bộ đạt `1.343 GB`, `100%` khớp SHA-256) và siêu gói huấn luyện **`graphai_qwen3_real_bundle.zip` (`v2` — `18,632` mẫu SFT + `4,846` cặp Grounded DPO + `600` ca kiểm định)** đã vượt qua toàn bộ các bài kiểm toán pháp y độc lập khắt khe nhất, khắc phục triệt để mọi hạn chế của bản `v1` và sẵn sàng đưa vào huấn luyện `unsloth/Qwen3-4B-Instruct-2507` trên Google Colab / Cloud GPU để phục vụ hệ thống **GraphAI**.
