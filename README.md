# GraphAI

GraphAI hỗ trợ kiểm tra hóa đơn và dòng tiền. Hệ thống liên kết hóa đơn, doanh nghiệp, tài khoản và thanh toán trong Neo4j để phát hiện giao dịch bất thường. Người thẩm định có thể mở từng cảnh báo trên Dashboard, kiểm tra quan hệ trên đồ thị và đối chiếu chứng cứ trước khi phê duyệt hồ sơ.

**Phạm vi phát hành.** Bạn có thể cài đặt ứng dụng, chạy bộ luật và tự huấn luyện bằng mã trong kho. Bản Qwen3.8-27B v4 của tác giả chạy trên hạ tầng riêng. [Liên hệ tác giả](https://github.com/trantuan12) nếu cần mô hình. Dự án không cung cấp API công cộng cho bản này.

## Kiến trúc

```text
XML/PDF + CSV/ZIP/Parquet thực tế + Văn bản tự do ([MODE: KG_EXTRACT])
   |
   v
Tầng 1: Parse XMLDSig + Streaming Dataset Adapter ([MODE: SCHEMA_MAP] chống ảo giác cột)
   |
   v
Tầng 2A: Neo4j Knowledge Graph (28 nhãn nút · 42 loại quan hệ)
   |
   +--> Tầng 2B: Rule Engine tất định (R001–R008, R105) --> Finding/Evidence
                                                   |
                                                   v
Tầng 3: Inspector + Graph Audit (GraphRiskGNN & Ensemble) + ChiefRiskAgent (+ Qwen3.8-27B v4)
                                                   |
                                                   v
Tầng 4: FastAPI + Đồ thị 5 tầng + Working KG HITL + Grounded Web Copilot + Ticket/RBAC
```

| Tầng | Chức năng chính | Thư mục |
|---|---|---|
| 1 | Đọc XML/PDF, kiểm tra chữ ký XMLDSig, chuẩn hóa CSV/ZIP/Parquet thực tế & gợi ý ánh xạ cột chống ảo giác | `Tang_1_Data_Ingestion/` |
| 2A | Schema Neo4j, dữ liệu synthetic, streaming batch loader cho dữ liệu thực tế | `Tang_2_Graph_Engine/Task_2A/` |
| 2B | Các quy tắc phát hiện rủi ro `R001–R008` & `R105`, đánh giá Precision/Recall/F1 | `Tang_2_Graph_Engine/Task_2B/` |
| 3 | Thu thập bằng chứng, điều tra 4 tác tử, `GraphRiskGNN` (< 250K tham số), `Hybrid Risk Ensemble`, `Legal RAG`, `NL2DSL`, `KG Extractor` & `Qwen3.8-27B v4` | `Tang_3_Multi_Agent/` |
| 4 | FastAPI, giao diện Web đồ thị 5 tầng, duyệt Working KG HITL, Grounded Web Copilot, quản trị Ticket & RBAC | `Tang_4_Dashboard/` |

## Yêu cầu

- Windows 10/11, PowerShell.
- Python 3.11.
- Docker Desktop đang chạy.
- Tối thiểu khoảng 4 GB RAM trống cho Neo4j.
- Ollama: tùy chọn, chỉ cần khi thử AI local.
- GPU NVIDIA/CUDA: tùy chọn, cần cho train QLoRA thực tế.

## Cài đặt một lần

Chạy tại thư mục gốc dự án:

```powershell
cd D:\DuAn\GraphAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

Tạo cấu hình Neo4j local:

```powershell
Copy-Item Tang_2_Graph_Engine\Task_2A\.env.example Tang_2_Graph_Engine\Task_2A\.env
```

Mở `Tang_2_Graph_Engine/Task_2A/.env`, đặt:

```dotenv
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=123456
NEO4J_DATABASE=neo4j
```

`123456` chỉ dùng cho demo local. Không commit `.env` hoặc dùng mật khẩu này khi triển khai thật.

## Chạy toàn bộ dự án

### 1. Khởi động Neo4j

```powershell
docker compose -p tang_2_graph_engine `
  --env-file Tang_2_Graph_Engine/Task_2A/.env `
  -f Tang_2_Graph_Engine/Task_2A/docker-compose.yml up -d

docker compose -p tang_2_graph_engine `
  --env-file Tang_2_Graph_Engine/Task_2A/.env `
  -f Tang_2_Graph_Engine/Task_2A/docker-compose.yml ps
```

Chờ container `graphai-neo4j` hiện `healthy`.

- Neo4j Browser: <http://localhost:7474>
- Bolt cho Python: `bolt://localhost:7687`
- Đăng nhập demo: `neo4j` / `123456`

### 2. Kết nối Python với Neo4j

File `.env` được Docker Compose đọc, nhưng Python không tự nạp file này. Đặt biến môi trường trong terminal đang dùng:

```powershell
$env:NEO4J_URI="bolt://localhost:7687"
$env:NEO4J_USERNAME="neo4j"
$env:NEO4J_PASSWORD="123456"
$env:NEO4J_DATABASE="neo4j"
```

Các lệnh Python tiếp theo phải chạy trong terminal này. Terminal mới cần đặt lại biến.

### 3. Sinh và nạp dữ liệu đồ thị

Sinh lại dữ liệu synthetic cố định bằng seed `42`:

```powershell
python Tang_2_Graph_Engine/Task_2A/synthetic/graph_data_generator.py --seed 42
```

Nạp dữ liệu vào Neo4j:

```powershell
python Tang_2_Graph_Engine/Task_2A/loader/graph_loader.py
python Tang_2_Graph_Engine/Task_2A/verify_neo4j.py
```

Loader dùng `MERGE`, có thể chạy lại mà không nhân đôi dữ liệu.

> Cảnh báo: `graph_loader.py --clear` xóa toàn bộ graph trước khi nạp. Chỉ dùng khi thật sự muốn tạo lại cơ sở dữ liệu.

Kiểm tra trực tiếp trong Neo4j Browser:

```cypher
MATCH (n)
RETURN n
LIMIT 200;
```

```cypher
MATCH p=()-[r]->()
RETURN p
LIMIT 200;
```

### 4. Chạy Rule Engine

Chạy luật và so sánh với ground truth synthetic:

```powershell
python Tang_2_Graph_Engine/Task_2B/run_rule_engine.py --evaluate --min-f1 0.95
```

Ghi `DetectionRun`, `Finding` và `Evidence` trở lại Neo4j để dashboard sử dụng:

```powershell
python Tang_2_Graph_Engine/Task_2B/run_rule_engine.py --persist-findings
```

### 5. Chạy dashboard FastAPI (hoặc `run_local.bat`)

Có thể khởi chạy nhanh trên Windows (`run_local.bat` tự kiểm tra container `graphai-neo4j`, nạp `.env` và mở cổng `8080`, giữ nguyên `GRAPHAI_OLLAMA_MODEL` cấu hình trong `.env` nếu đã đặt):

```powershell
.\run_local.bat
```

Hoặc chạy trực tiếp từ terminal hiện tại (mặc định cổng `8000`):

```powershell
.\.venv\Scripts\python.exe run_dashboard.py
```

Mở:

- Dashboard: <http://127.0.0.1:8000> (hoặc <http://127.0.0.1:8080> khi chạy `run_local.bat`)
- Swagger API: <http://127.0.0.1:8000/docs>
- Kiểm tra trạng thái: <http://127.0.0.1:8000/api/status>

Đổi cổng nếu `8000` đang bận:

```powershell
.\.venv\Scripts\python.exe run_dashboard.py 8001
```

Kiểm tra kết nối bằng PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/status
```

Luồng kết nối đúng:

```text
Trình duyệt :8000/:8080 -> FastAPI -> Neo4j Bolt :7687
Neo4j Browser :7474 -> Neo4j container
FastAPI -> Rule Engine / GraphRiskGNN & Ensemble / Ollama cục bộ (tùy chọn)
```

### 6. Nạp bộ dữ liệu thực tế trực tiếp trên Web UI

Tại **Bước 1 — Hóa đơn & Nạp tệp**, chuyển sang chế độ **Tập dữ liệu CSV · ZIP · Parquet**:
- Hỗ trợ tải tệp `.csv`, `.zip`, `.parquet`, `.xml` dạng luồng an toàn tới `600 MB` (nhận diện sẵn UK HMRC Spending, Chicago Payments, UCI Online Retail II, ICIJ Offshore Leaks, OpenSanctions, RVL-CDIP Parquet, e-Invoice XML hoặc CSV tùy chỉnh).
- Khi bật gợi ý ánh xạ cột AI (`[MODE: SCHEMA_MAP]`), `real_dataset_adapter.py` tính thống kê từng cột (`distinct_count`, `non_empty_ratio`, `numeric_ratio`, `sample_values`), chỉ chấp nhận tên cột có thật trong `CSV_HEADERS`, loại bỏ tự động các cặp gán trùng `seller == buyer` (chống ảo giác cạnh tự nối) và loại bỏ hoàn toàn nhãn rò rỉ (`risk_label`, `ground_truth`, `fraud_label`, `cheat_type`).

## API chính

| Method | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/api/status` | Trạng thái backend, bộ đếm Neo4j, cấu hình runtime không chứa bí mật và `tax_risk_vnd` trực tiếp từ hóa đơn trong cảnh báo |
| `GET` | `/api/invoices/sample` | Lấy hóa đơn XML mẫu kiểm thử |
| `POST` | `/api/invoices/parse-xml` | Phân tích XML lẻ (`mode=xml`), xem trước lược đồ (`mode=preview`) hoặc nạp lô dữ liệu thực tế vào Neo4j (`mode=ingest`) |
| `GET` | `/api/rules/findings` | Danh sách cảnh báo rủi ro |
| `POST` | `/api/rules/run` | Quét lại các quy tắc rủi ro trên Neo4j (`R001–R008`, `R105`) |
| `GET` | `/api/graph/subgraph` | Lấy đồ thị con kèm liên kết suy diễn (`derived=True`) và ma trận cầu nối |
| `POST` | `/api/graph/cypher` | Chạy 3 truy vấn Cypher chỉ đọc đã phê duyệt |
| `POST` | `/api/graph/dsl` | Biên dịch và thực thi truy vấn GraphAI Logical DSL / NL2DSL kiểu-an toàn |
| `POST` | `/api/workflow/investigate` | Thẩm định 4 tác tử + `GraphRiskGNN` (`ASSESSED`), hỏi đáp `WEB_CHAT` (`COPILOT_ANSWERED`), trích xuất KG (`extract_kg`) và ghi đồ thị qua cổng HITL (`commit_working_kg`) |
| `GET` | `/api/tickets` | Danh sách ticket phê duyệt |
| `POST` | `/api/tickets/create` | Tạo ticket mới |
| `POST` | `/api/tickets/{ticket_id}/action` | Cập nhật trạng thái phê duyệt ticket |

## Auth/RBAC tùy chọn

Mặc định auth tắt để chạy local toàn quyền. Muốn bật kiểm soát phân quyền RBAC trên toàn bộ API, tạo token đủ dài (32–512 ký tự ASCII) rồi bật auth:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"

$env:GRAPHAI_AUTH_ENABLED="true"
$env:GRAPHAI_AUTH_TOKENS='{"YOUR_TOKEN":{"role":"admin","actor":"local-admin"}}'
.\.venv\Scripts\python.exe run_dashboard.py
```

Gọi API có Bearer token:

```powershell
$headers = @{ Authorization = "Bearer YOUR_TOKEN" }
Invoke-RestMethod http://127.0.0.1:8000/api/status -Headers $headers
```

Vai trò RBAC được kiểm chứng chặt ở tầng middleware:

- `viewer`: chỉ đọc dữ liệu (`status`, `findings`, `subgraph`, `tickets`, `preview`).
- `analyst`: xem dữ liệu, nạp tập dữ liệu vào đồ thị (`ingest`), chạy luật, Cypher/DSL và điều tra AI / Web Copilot.

Trong Web Copilot, nhập `Tra cứu MST 0101248141` để xem tên đăng ký, địa chỉ và trạng thái do [VietQR (Casso)](https://www.vietqr.io/tra-cuu-mst) cung cấp. Copilot chấp nhận mã số thuế doanh nghiệp 10 chữ số và định dạng chi nhánh 10-3. Kết quả phụ thuộc vào dữ liệu nguồn có cho từng mã. Copilot cũng hiển thị liên kết mở kết quả trên MaSoThue.

Lệnh Copilot mặc định dùng API VietQR v2 công khai, có giới hạn lượt gọi. Casso đã giới thiệu Open Platform làm phiên bản kế tiếp. Để dùng một API khác, đặt `GRAPHAI_REGISTRY_API_URL` trong môi trường Dashboard thành URL HTTPS chứa `{tax_id}`. Đặt thêm `GRAPHAI_REGISTRY_API_TOKEN` nếu API yêu cầu Bearer token, rồi khởi động lại Dashboard. API thay thế trả JSON với `status` và các trường tùy chọn `legal_name`, `registered_address`, `source`, `reference`. GraphAI chỉ gửi mã số thuế cho lượt tra cứu này. Đồng thời hệ thống hỗ trợ đối chiếu cục bộ tập công bố rủi ro về thuế của Cục Thuế qua biến `GRAPHAI_GDT_RISK_CSV` (mặc định đọc `DU LIEU KIEM TRA/15-12/gdt-rui-ro-thue/doanh_nghiep_gdt.csv` nếu tồn tại trên đĩa) và bật/tắt tra cứu VietQR có cache ở Bước 1 Tab 4 qua `GRAPHAI_WORKFLOW_VIETQR_ENABLED` (`true`/`false`), cũng như đồng bộ thủ công vào Neo4j qua `python -m Tang_2_Graph_Engine.Task_2A.loader.gdt_blacklist_loader`.
- `reviewer`: xem dữ liệu, tạo và phê duyệt/từ chối ticket (tự động gắn `actor` xác thực vào nhật ký Audit Trail).
- `admin`: toàn quyền.

Client JS (`authFetch` trong `app.js`) hỗ trợ đính kèm header `Authorization: Bearer` khi cấu hình token; ngoài ra có thể kiểm thử trực tiếp qua Swagger `/docs` hoặc PowerShell.

## Tầng 3: Kiến trúc AI đa mô hình (`GraphRiskGNN` + `Hybrid Risk Ensemble` + `Qwen3.8-27B v4`)

GraphAI kết hợp ba lớp mô hình bên cạnh quyết định tất định chính thức của `ChiefRiskAgent`:

1. **`GraphRiskGNN` (`Tang_3_Multi_Agent/gnn_hrm.py`, ~151K tham số) & `Hybrid Risk Ensemble` (`risk_scorer.py`)**:
   - Mạng đồ thị nơ-ron đa quan hệ (`RelationalNBFNet` + `RelationalRiskEncoder`) kết hợp ràng buộc Reichenbach và trích xuất đường dẫn giải trình **`Gradient × Input`** (đã loại bỏ `Module H` / `FiLM` / `ACT`).
   - Tự động nạp trọng số `Tang_3_Multi_Agent/train_model/result/finhrm_gnn/finhrm_gnn_best.pt` và bộ trọng số `LightGBM + XGBoost` tại `Tang_3_Multi_Agent/train_model/result/risk_ensemble/`; nếu chưa có checkpoint, hệ thống trả `model_status="unavailable"` trung thực mà không giả lập điểm số.

### Qwen3.8-27B v4 trong GraphAI

Tác giả tinh chỉnh và vận hành bản `graphai-qwen38-27b` trên hạ tầng riêng. **Để đề nghị nhận bản mô hình đã tinh chỉnh, hãy liên hệ [Trần Anh Tuấn (@trantuan12)](https://github.com/trantuan12)** và nêu mục đích sử dụng, phần cứng dự kiến cùng định dạng cần dùng. Tác giả không cung cấp đường dẫn API, khóa truy cập hay dịch vụ suy luận công cộng. Kho mã nguồn không bao gồm trọng số, adapter hoặc bộ dữ liệu huấn luyện hoàn chỉnh.

GraphAI dùng một mô hình ngôn ngữ cho năm tác vụ. Mỗi yêu cầu mang nhãn chế độ để mô hình trả kết quả đúng cấu trúc mà ứng dụng cần.

| Chế độ | Đầu vào và kết quả | Kiểm soát trong ứng dụng |
|---|---|---|
| `SCHEMA_MAP` | Từ tên cột và mẫu dữ liệu, đề xuất ánh xạ sang trường hóa đơn. | Đối chiếu với cột thực và cho người dùng xem trước khi nhập. |
| `NL2DSL` | Chuyển câu hỏi tiếng Việt thành lệnh truy vấn đồ thị. | Kiểm tra cú pháp và kiểu dữ liệu trước khi chạy truy vấn đọc. |
| `AUDIT_JSON` | Từ cảnh báo và chứng cứ, soạn giải trình có cấu trúc, kèm ID tham chiếu. | Kiểm tra ID với tập chứng cứ của hồ sơ. Người thẩm định quyết định cách xử lý. |
| `WEB_CHAT` | Trả lời câu hỏi về dữ liệu đang mở và căn cứ tra cứu trong Copilot. | Phân biệt dữ liệu hệ thống, nội dung mô hình và câu trả lời dự phòng. |
| `KG_EXTRACT` | Trích thực thể, quan hệ và đoạn văn làm bằng chứng. | Hậu kiểm hai đầu mút và chứng cứ. Quan hệ `pending` cần được duyệt trước khi ghi vào Neo4j. |

Ví dụ, khi một hóa đơn nằm trong chu trình giao dịch, Rule Engine cung cấp đường đi và mã cảnh báo. GNN có thể thay đổi thứ tự ưu tiên điều tra. Qwen dùng chứng cứ đã thu thập để diễn giải vì sao hồ sơ cần kiểm tra và chỉ ra thông tin còn thiếu. Một câu trả lời của Copilot không đủ để kết luận gian lận.

### Chạy mô hình trên máy của bạn

Bạn có thể chạy Dashboard và quét bằng luật khi chưa có Qwen. Nếu đã có tệp GGUF cùng `Modelfile` tương ứng, cài [Ollama](https://ollama.com/download), mở PowerShell tại thư mục chứa hai tệp và chạy các lệnh sau.

```powershell
ollama create graphai-qwen38-27b -f Modelfile
ollama list
ollama run graphai-qwen38-27b "Hãy trả lời ngắn gọn bằng tiếng Việt."
```

Quay lại thư mục gốc GraphAI, cấu hình Neo4j như ở bước 2 và chạy trong cùng phiên PowerShell.

```powershell
$env:GRAPHAI_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
$env:GRAPHAI_OLLAMA_MODEL = "graphai-qwen38-27b"
.\.venv\Scripts\python.exe run_dashboard.py
```

Địa chỉ trên trỏ về máy của bạn. Lệnh `ollama create` đăng ký tệp đã có trên máy. Để xác nhận đúng phiên bản, hãy kiểm tra nguồn tệp GGUF và thông tin lần xuất mô hình.

## Huấn luyện `GraphRiskGNN`, `Risk Ensemble` và `Qwen3.8-27B v4`

Mã nguồn huấn luyện và đánh giá đặt tại `Tang_3_Multi_Agent/train_model/`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r Tang_3_Multi_Agent/train_model/requirements.txt

# 1. Huấn luyện & chạy thực nghiệm 3 biến thể ablation cho GraphRiskGNN (GNN đa quan hệ + Reichenbach)
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent/train_model/train_gnn_hrm.py

# 2. Huấn luyện tổ hợp LightGBM + XGBoost + GraphRiskGNN
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent/train_model/train_risk_ensemble.py
```

### Tự tinh chỉnh Qwen3.8-27B v4

Quy trình gồm chuẩn bị dữ liệu, tinh chỉnh có giám sát (SFT), thu thập lỗi của chính mô hình, tối ưu theo cặp câu trả lời (DPO), đánh giá trên tập giữ riêng và xuất GGUF. Bạn cần tự chuẩn bị mô hình nền, dữ liệu có quyền sử dụng và GPU phù hợp.

Xem [hướng dẫn cài đặt và huấn luyện](Tang_3_Multi_Agent/train_model/README.md) và [notebook Qwen3.8-27B v4](Tang_3_Multi_Agent/train_model/GraphAI_Qwen3_8_27B_ColabPro_A100_FineTune.ipynb).

## Kiểm thử

Chạy toàn bộ các bộ kiểm thử chính từ thư mục gốc bằng `.venv`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s Tang_1_Data_Ingestion -p "test_*.py" -v
.\.venv\Scripts\python.exe -B -m unittest discover -s Tang_2_Graph_Engine -p "test_*.py" -v
.\.venv\Scripts\python.exe -B -m unittest Tang_3_Multi_Agent.test_pretraining_pipeline -v
.\.venv\Scripts\python.exe -B -m unittest Tang_4_Dashboard.test_server -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests_regression -p "test_*.py" -v
node --check Tang_4_Dashboard/static/js/app.js
node Tang_4_Dashboard/test_dashboard.js
```

Các test Neo4j live cần container đang `healthy` và biến `NEO4J_*` (hoặc file `.env`) đã được cấu hình.

## Dừng hệ thống

```powershell
docker compose -p tang_2_graph_engine `
  --env-file Tang_2_Graph_Engine/Task_2A/.env `
  -f Tang_2_Graph_Engine/Task_2A/docker-compose.yml down
```

Lệnh này giữ volume dữ liệu. Không thêm `-v` nếu không muốn xóa database Neo4j.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| Neo4j `unhealthy` | Mở Docker Desktop, kiểm tra cổng `7474/7687`, xem log bằng `docker logs graphai-neo4j`. |
| `AuthenticationRateLimit` hoặc sai mật khẩu | Đảm bảo `.env`, biến `$env:NEO4J_PASSWORD` và mật khẩu volume hiện tại khớp nhau. |
| Dashboard báo Neo4j disconnected | Đặt lại bốn biến `NEO4J_*` trong `.env` / terminal rồi khởi động lại `run_dashboard.py`. |
| Copilot không dùng bản v4 | Chạy `ollama list`, đối chiếu tên mô hình với `GRAPHAI_OLLAMA_MODEL` và khởi động lại Dashboard từ cùng cửa sổ PowerShell. Kiểm tra nguồn trả lời để nhận biết khi hệ thống dùng phương án dự phòng. |
| Cổng `8000` / `8080` bận | Chạy `.\.venv\Scripts\python.exe run_dashboard.py 8001`. |
| `ModuleNotFoundError` | Chạy từ `D:\DuAn\GraphAI`, dùng `.\.venv\Scripts\python.exe`, cài lại `requirements.txt`. |
| CUDA out of memory khi QLoRA | Giảm sequence length/batch, dùng smoke train `--max-steps` hoặc chạy Colab A100 notebook v4. |

## Giới hạn hiện tại

- Chỉ số đánh giá Rule Engine (`F1`) đo trên dữ liệu synthetic + ma trận đối kháng và một phần tập dữ liệu công khai; cần tiếp tục đối chiếu trên dữ liệu kiểm toán thuế doanh nghiệp thực tế để hiệu chỉnh tỷ lệ báo động giả ngoài thực địa.
- Bộ parser PDF tập trung vào hóa đơn điện tử xuất văn bản phổ biến (EVN, INET, M-Invoice), chưa tích hợp OCR cho hóa đơn PDF dạng ảnh scan.
- Mặc định `GRAPHAI_AUTH_ENABLED=false` cho demo cục bộ; khi triển khai thực tế cần bật RBAC Bearer token theo hướng dẫn ở trên.
- Dung lượng tệp GGUF chỉ phản ánh dung lượng lưu trữ. Khi suy luận, cần thêm bộ nhớ cho ngữ cảnh và các phép tính. Hãy kiểm tra bộ nhớ khả dụng trước khi nạp mô hình 27B.

## Báo cáo và dữ liệu local

Báo cáo chữ `.md` được giữ riêng trên máy trong `BAO CAO/<ngày>-<tháng>/`, theo ngày tạo ban đầu. File hỗ trợ JSON, TXT, log, ảnh/video nằm riêng trong `DU LIEU KIEM TRA/<ngày>-<tháng>/<công dụng>/`. Cả hai thư mục không đưa lên GitHub. Quy tắc quản lý báo cáo và kiểm tra bản push nằm trong `AGENTS.md`.

Repository chỉ bàn giao source, test và cấu hình cần thiết. Hóa đơn riêng tư, kết quả parse, dữ liệu sinh, findings/tickets, model và cache không được chia sẻ. Sau khi clone, sinh dữ liệu synthetic theo bước 3 trước khi chạy các test dùng dataset; tự cung cấp bộ XML/PDF có quyền sử dụng trong `Tang_1_Data_Ingestion/HoaDonThue/` nếu cần chạy test tài liệu mẫu. Không có sẵn dữ liệu thật hoặc kết quả model chỉ vì đã clone repository.

## Báo cáo và đóng góp

- [Báo cáo học phần bản in](docs/GraphAI_ban_in.pdf)
- [Báo cáo kiểm thử và thực nghiệm theo ngày](docs/experiments/)

Các báo cáo phản ánh từng lần chạy. Bản công bố đã lược bỏ một số chi tiết riêng tư và đường dẫn nội bộ. Tệp kết quả, ảnh và dữ liệu gốc được lưu riêng. Kết quả trên dữ liệu mô phỏng chỉ dùng để kiểm tra kịch bản.

Nút tải XML mẫu sử dụng dữ liệu giả lập và chữ ký thử nghiệm. Không dùng mẫu này làm chứng từ. Khi đóng góp, hãy tạo pull request để @trantuan12 xem xét. Không gửi hóa đơn thật, khóa truy cập, dữ liệu cá nhân hoặc bản thảo chưa công bố.

Các bài kiểm thử cần checkpoint FinHRM, mô hình Risk Ensemble, kết quả benchmark hoặc kho CafeF sẽ báo skip nếu thiếu gói tương ứng. Khi có dữ liệu cục bộ, chạy lại cùng lệnh kiểm thử để kiểm chứng các kết quả này.
