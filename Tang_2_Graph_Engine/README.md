# Tầng 2 — Graph Engine

- `Task_2A`: Neo4j, ontology Knowledge Graph v3, synthetic data, loader và migration.
- `Task_2B`: rule engine, 7 luật lõi, 11 luật theo lĩnh vực, evaluator và evidence.
- `requirements.txt`: phụ thuộc dùng chung cho cả hai task.

Knowledge Graph v3 là phần cải tiến trực tiếp của 2A và 2B, không tạo Task 2C. Task 2B chỉ đọc hợp đồng dữ liệu do Task 2A cung cấp; `fraud_ground_truth.json` chỉ được evaluator đọc và không phải đầu vào của detector.

Các báo cáo bàn giao được giữ local trong `BAO CAO/<ngày>-<tháng>/`, không đưa lên GitHub.

Thiết lập `NEO4J_URI`, `NEO4J_USERNAME` (hoặc `NEO4J_USER`), `NEO4J_PASSWORD`, `NEO4J_DATABASE` trong môi trường tiến trình Python. Mật khẩu không có giá trị mặc định trong mã nguồn. File `Task_2A/.env.example` chỉ là mẫu; Python không tự đọc `.env`. Docker Compose có thể đọc file này qua `--env-file` sau khi thay mật khẩu.

Các đường dẫn cũ `config/neo4j_config.py` và `synthetic/graph_data_generator.py` chuyển tiếp sang Task 2A để giữ import cũ hoạt động. Mọi thay đổi triển khai nằm trong `Task_2A`.

R008 trả về chu trình hóa đơn có bản ghi thanh toán liên kết trên từng chặng. `payment_records_complete` xác nhận đủ bản ghi, `payment_flow_confirmed=false`, `audit_status=REQUIRES_REVIEW`: chưa xác minh quyền sở hữu tài khoản, đối soát ngân hàng hoặc cùng khoản tiền quay vòng. `EvidencePath` ghi đúng các cạnh đã đọc; `FROM_ACCOUNT` đi ngược chiều trong đường đi. Chạy riêng bằng `python -m Tang_2_Graph_Engine.Task_2B.run_rule_engine --rule R008`. Benchmark 7 luật lõi giữ nguyên cấu hình mặc định.

Hợp đồng Payment: mỗi row cập nhật một `allocation_id` ổn định và đúng một đích `transaction_key`. Cùng `payment_id` có thể có nhiều allocation khác nhau. Sửa đích của một allocation chỉ xóa cạnh `SETTLES` cũ khi không còn allocation nào của Payment hỗ trợ đích đó; các allocation khác được giữ nguyên. Muốn sửa allocation hiện có phải giữ `allocation_id`; ID mới biểu diễn một allocation bổ sung. R008 tìm một cặp hóa đơn/thanh toán có ngày trên mỗi chặng trong cùng cửa sổ; hóa đơn không được chọn làm witness không làm giãn cửa sổ hoặc tổng giá trị hóa đơn của finding.

Kiểm thử offline:

```powershell
python -m unittest discover -s Tang_2_Graph_Engine/Task_2A/tests -q
python -m unittest discover -s Tang_2_Graph_Engine/Task_2B/tests -q
python -m unittest tests_spec_diagnostic.test_idea_spec_tier2b_fraud_rules -q
```

Kiểm thử offline chưa xác nhận cú pháp Cypher trên server, trạng thái index, số lượng graph sau khi nạp lại, thời gian truy vấn hoặc đối soát thanh toán. Các phần này cần Neo4j thật. Subquery `CALL (row)` yêu cầu Neo4j 5.23 trở lên.

Kiểm tra live 25/10/2026 trên Neo4j 5.26.31: nạp lại riêng 3.306 Payment synthetic hai lần, không clear DB; FROM_ACCOUNT=2.835, TO_ACCOUNT=3.292, số node/cạnh ổn định giữa hai lần nạp, không có liên kết tài khoản trùng hoặc SETTLES thiếu allocation hỗ trợ. R008 tạo 4 findings cần rà soát. Evaluator 7 luật lõi trên 50 kịch bản synthetic cho TP=50, FP=0, FN=0, F1=1.0; không có ground truth R008 hoặc dataset thật có nhãn trong workspace để tính F1 thực tế. Task 2A đạt 36/36, gồm regression Neo4j rollback; Task 2B đạt 150/150. Chi tiết: `Task_2B/rule_results/live_validation_2026-10-25.json` và `live_core_evaluation_2026-10-25.json`. Phạm vi này chưa xác nhận mọi migration, toàn bộ Cypher/schema hoặc hiệu năng production.
