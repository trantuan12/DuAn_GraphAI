# Checklist trước khi push GraphAI

## 1. Kiểm tra tự động

```powershell
python -m pip install -r requirements.txt
python -m compileall -q Tang_1_Data_Ingestion Tang_2_Graph_Engine
python -m unittest discover -s Tang_1_Data_Ingestion -p "test*.py" -v
python -m unittest discover -s Tang_2_Graph_Engine/Task_2A/tests -p "test*.py" -v
python -m unittest discover -s Tang_2_Graph_Engine/Task_2B/tests -p "test*.py" -v
```

Nếu muốn xác nhận cả Neo4j local:

```powershell
docker compose -f Tang_2_Graph_Engine/Task_2A/docker-compose.yml up -d --wait
python Tang_2_Graph_Engine/Task_2A/loader/graph_loader.py
python Tang_2_Graph_Engine/Task_2A/verify_neo4j.py
```

## 2. Kiểm tra trước khi commit

```powershell
git status --short
git diff --check
git diff --stat
git diff --cached --stat
```

Không stage các file sau nếu chúng xuất hiện:

- `.env` hoặc file chứa mật khẩu thật/API key.
- `__pycache__/`, log, coverage output.
- Dữ liệu hóa đơn thật chưa được phép chia sẻ.

## 3. Dữ liệu nhạy cảm

Repo hiện có hóa đơn XML/PDF và JSON parsed từ dữ liệu thật. Trước khi đặt repository ở chế độ public, cần được phép chia sẻ hoặc ẩn danh các tên, địa chỉ, email, số điện thoại và tài khoản ngân hàng. Nếu chưa xác nhận, hãy giữ repository private hoặc loại các file đó khỏi commit mới.

## 4. Commit theo branch

```powershell
git switch -c feature/milestone-2a
git add .
git status --short
git diff --cached --check
git commit -m "feat: complete milestone 2A graph engine foundation"
git push -u origin feature/milestone-2a
```

Sau đó mở Pull Request vào `main`. Không dùng `git add -f` cho `.env` hoặc dữ liệu bị loại bởi policy.
