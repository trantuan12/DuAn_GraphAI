# Tinh chỉnh mô hình ngôn ngữ cho GraphAI

## Bản Qwen3.8-27B v4

Tác giả tinh chỉnh và chạy bản `graphai-qwen38-27b` trên hạ tầng riêng. Nếu muốn nhận mô hình đã tinh chỉnh, hãy [liên hệ Trần Anh Tuấn](https://github.com/trantuan12). Tác giả không cung cấp đường dẫn API hay khóa gọi mô hình. Khi liên hệ, chỉ cần nêu mục đích sử dụng và cấu hình máy. Không gửi hóa đơn, thông tin khách hàng hay khóa truy cập.

Hướng dẫn này dành cho người muốn tạo bản mô hình riêng. Nếu bạn đã có GGUF và `Modelfile`, xem [cách chạy cục bộ](../../README.md#chạy-mô-hình-trên-máy-của-bạn).

### 1. Cài môi trường chuẩn bị dữ liệu

Từ thư mục gốc của kho, dùng Python 3.11 và PowerShell. Bỏ qua lệnh tạo môi trường nếu đã có `.venv`. Tệp phụ thuộc dưới đây dành cho môi trường Windows có NVIDIA CUDA 13.0. Notebook huấn luyện cài các thư viện GPU riêng ở bước 2.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Tang_3_Multi_Agent/train_model/requirements.txt
```

### 2. Chuẩn bị dữ liệu cho năm tác vụ

Kho không kèm dữ liệu gốc, tập huấn luyện đã đóng gói hoặc trọng số nền. Chuẩn bị các bộ dữ liệu có quyền sử dụng theo cấu trúc mà `build_real_qwen3_dataset.py` đọc. Đường dẫn mặc định cho kho dữ liệu thô là `DU LIEU KIEM TRA/25-11/real_datasets` và cho ngữ liệu đã thu thập là `DU LIEU KIEM TRA/26-11/collected_real_corpora`. Có thể thay đổi bằng `--local-data-dir` và `--collected-corpora-dir` theo từng lệnh. Chỉ tải dữ liệu đã được phép lên môi trường huấn luyện.

Tạo gói v3 làm đầu vào cho v4, thu thập thêm các nguồn trích xuất đồ thị rồi đóng gói v4. Các bước thu thập có thể truy cập Internet. Nếu đã có gói v4 hợp lệ, chuyển sang bước 3.

```powershell
$py = ".\.venv\Scripts\python.exe"
$train = "Tang_3_Multi_Agent/train_model"
& $py "$train/build_real_qwen3_dataset.py" --output-dir "DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3"
& $py "$train/fetch_v4_kg_extract_sources.py" --output-dir "DU LIEU KIEM TRA/7-12/kg_extract_raw"
& $py "$train/build_v4_qwen38_dataset.py" --seed 42 --output-dir "DU LIEU KIEM TRA/7-12/qwen38_v4_bundle"
```

Kiểm tra `manifest_v4.json` và `graphai_qwen38_v4_bundle.zip` trong thư mục đầu ra. Đối chiếu số mẫu theo từng chế độ. Kiểm tra dữ liệu cá nhân, trường làm lộ nhãn và nhóm dữ liệu trùng giữa các tập. Khi đổi nguồn, dùng thư mục đầu ra mới để tránh dùng lại kết quả trung gian của lần trước.

### 3. Chạy notebook trên GPU của bạn

Mở [notebook huấn luyện v4](GraphAI_Qwen3_8_27B_ColabPro_A100_FineTune.ipynb). Notebook được viết cho Colab và sử dụng Drive để lưu tiến độ. Chọn phiên GPU phù hợp, kiểm tra quyền sử dụng mô hình nền và cấu hình `GRAPHAI_BASE_MODEL` nếu cần chỉ định đường dẫn hoặc mã mô hình tương thích. Chạy hai ô đầu để nhận diện GPU và cài thư viện, sau đó chọn gói v4 ở ô nạp dữ liệu.

| GPU theo cấu hình notebook | Cách nạp mô hình nền | Hạng rsLoRA mặc định |
|---|---|---:|
| A100 80 GB | BF16 | 32 |
| A100 40 GB | 4 bit | 32 |
| L4 24 GB | 4 bit, cấu hình dự phòng | 16 |

Đây là cấu hình khởi điểm. Chạy thử để đo bộ nhớ thực tế trước khi huấn luyện dài. Độ dài chuỗi mặc định là 4.096 token, có thể điều chỉnh bằng `GRAPHAI_MAX_SEQ_LENGTH`.

| Mốc | Công việc | Kết quả cần kiểm tra |
|---|---|---|
| 0 | Nạp dữ liệu và kiểm tra manifest. | Đúng gói v4, có đủ các tập SFT, DPO, tập sinh phản hồi và tập đánh giá. |
| 1 | Chạy thử trên một phần dữ liệu. | Bộ nhớ GPU tối đa và số token mỗi giây. |
| 2 | Tinh chỉnh có giám sát với rsLoRA, tốc độ học `5e-5`. | Adapter SFT học cách trả lời theo năm chế độ của GraphAI. |
| 3 | Dùng bản SFT sinh phản hồi trên `on_policy_pool.jsonl`. | Các lỗi thực tế của bản vừa huấn luyện để tạo cặp phản hồi. |
| 4 | Tối ưu ưu tiên trực tiếp (DPO), tốc độ học `5e-6`. | Học ưu tiên câu trả lời đúng chứng cứ so với câu trả lời bị loại. |
| 5 | So sánh SFT và DPO trên cùng `holdout_eval.jsonl`. | Kết quả riêng từng tác vụ. Giữ tập này ngoài quá trình huấn luyện. |
| 6 | Xuất GGUF, mặc định `Q5_K_M`, cùng `Modelfile`. | Kiểm tra tên tệp trong dòng `FROM` và thử tải bằng Ollama cục bộ. |

### 4. Đánh giá trước khi tích hợp

Đối với `KG_EXTRACT`, so khớp loại quan hệ, hai đầu mút và bằng chứng. Kiểm tra riêng các cạnh đang chờ duyệt. Với `SCHEMA_MAP` và `NL2DSL`, xác minh cột có thật và lệnh truy vấn hợp lệ. Với `AUDIT_JSON` và `WEB_CHAT`, kiểm tra từng trích dẫn và cách mô hình trả lời khi thiếu dữ liệu. Ghi riêng kết quả của mô hình và phản hồi dự phòng của ứng dụng.

Giữ riêng checkpoint, trọng số và dữ liệu huấn luyện. Nếu chỉ xuất tệp cục bộ, bỏ cấu hình tải bản xuất lên kho mô hình bên ngoài trong ô cuối.

## Các thử nghiệm trước v4

Các lệnh QLoRA và Qwen3-4B bên dưới phục vụ những cấu hình cũ. Chúng không thay thế các bước SFT và DPO của notebook 27B.

Prepare the dataset:

```powershell
.\.venv\Scripts\python.exe -m Tang_3_Multi_Agent.train_model.prepare_dataset `
  Tang_3_Multi_Agent/train_model/data/adjudicated_cases.jsonl `
  Tang_3_Multi_Agent/train_model/data/qlora_ready
```

Balance existing decision classes without inventing new labels:

```powershell
.\.venv\Scripts\python.exe -m Tang_3_Multi_Agent.train_model.balance_dataset `
  Tang_3_Multi_Agent/train_model/data/qlora_ready `
  Tang_3_Multi_Agent/train_model/data/qlora_balanced
```

Train:

```powershell
.\.venv\Scripts\python.exe -B Tang_3_Multi_Agent\train_model\train_qlora.py `
  --data-dir Tang_3_Multi_Agent/train_model/data/qlora_ready `
  --config Tang_3_Multi_Agent/train_model/qlora_config.bootstrap.json `
  --output-dir Tang_3_Multi_Agent/train_model/result/qwen2.5-1.5b-graphai-bootstrap-v2
```

## Qwen3-4B v3 (Legal RAG + Multi-Turn DPO Refusal + Missing-State Guard)

1. Build the v3 dataset bundle locally (git-ignored under `DU LIEU KIEM TRA/`):

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/build_real_qwen3_dataset.py `
  --output-dir "DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3"
```

2. Validate DPO v3 data (dry-run) or launch DPO training (requires `trl` + CUDA GPU; on Colab/Kaggle use `GraphAI_Qwen3_4B_Real_FineTune.ipynb` with `GRAPHAI_RUN_MODE=DPO_ONLY_FROM_ADAPTER` and optional `GRAPHAI_GGUF_QUANT=q5_k_m` for 6 GB local GPUs):

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/train_dpo.py `
  --bundle-dir "DU LIEU KIEM TRA/6-12/qwen3_real_bundle_v3" `
  --output-dir "DU LIEU KIEM TRA/6-12/dpo_dry_run" `
  --dry-run
```

3. Run the Legal RAG & DPO regression evaluation harness:

```powershell
.\.venv\Scripts\python.exe Tang_3_Multi_Agent/train_model/eval_legal_rag_dpo.py `
  --mode copilot-inprocess `
  --output-json "DU LIEU KIEM TRA/6-12/eval_legal_rag_live.json"
```
