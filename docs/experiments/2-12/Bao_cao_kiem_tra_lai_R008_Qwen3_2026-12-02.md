# Kiểm tra lại R008 và Qwen3 trên Neo4j staging

Ngày 02/12/2026, múi giờ Việt Nam.

Chạy FastAPI qua HTTP loopback, Neo4j staging và Ollama local với model graphai-qwen3. GraphLoader nạp lại bộ dữ liệu tổng hợp seed 42 và giữ đúng 643 hóa đơn, 643 khoản thanh toán, 643 bản ghi phân bổ. API quét luật tìm 53 cảnh báo, gồm 2 cảnh báo R008.

| Hạng mục | Ca 3 chặng | Ca 6 chặng |
|---|---:|---:|
| Khoản thanh toán truy xuất đủ tài khoản gửi, tài khoản nhận và hóa đơn trên API đồ thị | 3/3 | 6/6 |
| Khoản thanh toán có đủ liên kết trong ngữ cảnh điều tra | 3/3 | 6/6 |
| Điểm ChiefRiskAgent và quyết định | 92,96/100, ESCALATE | 86,07/100, ESCALATE |
| Điểm tối đa FinHRM-GNN | 96,95/100 | 70,30/100 |
| Điểm tối đa Risk Ensemble cho doanh nghiệp và hóa đơn | 68,73 và 99,72/100 | 12,79 và 29,13/100 |
| Nguồn giải trình | graphai-qwen3 qua Ollama | graphai-qwen3 qua Ollama |
| Trích dẫn hợp lệ | 3 nút, 3 cạnh | 3 nút, 3 cạnh |
| Thời gian điều tra qua HTTP | 44,98 giây | 45,00 giây |

Cả hai bản nháp qua kiểm tra schema và có 0 ID trích dẫn ngoài ngữ cảnh. Cả hai ca đạt khi chạy lại truy xuất với giới hạn 200 và 1.000 nút. Bộ kiểm thử liên quan trên mã cuối đạt 42/42. Hai hồi quy mới đã thất bại trước khi áp dụng bản sửa.

Bộ truy xuất ưu tiên các khoản thanh toán mà R008 dẫn chiếu, lấy cả cạnh tài khoản và đường thanh toán đến hóa đơn. Đồ thị lân cận vẫn có cờ SUBGRAPH_TRUNCATED và UPSTREAM_SOURCE_NOT_RETRIEVED trong hai ca. Các cờ này áp dụng cho phạm vi ngữ cảnh xung quanh và nguồn chứng từ gốc. Cả 9 đường thanh toán làm bằng chứng đều đã được đối chiếu.

Bản nháp kiểm toán dùng prompt rút gọn, chế độ AUDIT_JSON, JSON Schema ở Ollama và kiểm tra lại các ID trích dẫn. Lượt trung gian đã ghi nhận prompt bị Ollama cắt và bản nháp chạm giới hạn token. Lượt đạt dùng prompt rút gọn cùng schema có giới hạn độ dài và số trích dẫn.

- Kết quả E2E cuối
- Đối chiếu theo giới hạn số nút
- Log bộ kiểm thử liên quan
