# Kiểm thử đầu cuối GraphAI trên Neo4j staging

Ngày kiểm thử 02/12/2026, múi giờ Việt Nam.

Chạy bản local hiện tại với Neo4j Community 5.26.34, container và volume staging riêng, FastAPI qua HTTP loopback và Ollama local. Dữ liệu tổng hợp dùng seed 42. Bộ nạp GraphLoader đọc tệp JSON tổng hợp có manifest. Kết quả không bao gồm kiểm thử nhập XML/PDF qua trình duyệt hoặc đánh giá trên dữ liệu thật.

| Bước | Kết quả | Bằng chứng |
|---|---|---|
| Khởi tạo Neo4j | Đạt | Tạo 31 constraint và 15 index, 0 lỗi. API trạng thái xác nhận Neo4j kết nối, với 6.084 nút và 13.090 cạnh. |
| Nạp hóa đơn và thanh toán | Đạt theo dữ liệu nguồn | 643 hóa đơn, 643 khoản thanh toán và 643 bản ghi phân bổ. Đủ 643 chuỗi thanh toán → giao dịch → hóa đơn có phân bổ. Đối chiếu cạnh tài khoản của từng khoản với input cho kết quả 0 sai khác. Nguồn thiếu 66 tài khoản gửi và 17 tài khoản nhận, trong đó 17 khoản thiếu cả hai. |
| Sinh cảnh báo | Đạt | API quét luật trả HTTP 200 từ Neo4j sau 2,89 giây, sinh 53 cảnh báo gồm 2 R008. Ca được điều tra có điểm luật 99/100 và 3 đường bằng chứng. |
| Truy xuất bằng chứng | Lỗi | API đồ thị trả HTTP 200 và 61 nút, 80 cạnh, nhưng thiếu cả 3 khoản thanh toán của ca và một số nút liên quan. Truy vấn trực tiếp Neo4j tìm đủ cả 3 đường thanh toán. Cả hai cảnh báo R008 vẫn thiếu toàn bộ khoản thanh toán làm bằng chứng khi thử tăng giới hạn truy xuất. |
| Chạy workflow và chấm điểm | Đạt về thực thi, thiếu bằng chứng | API trả HTTP 200, trạng thái ASSESSED, 4 tác tử báo hoàn tất sau 64,42 giây. ChiefRiskAgent trả 93/100 (ESCALATE). FinHRM-GNN trả điểm tối đa 96,91/100, Risk Ensemble trả tối đa 66,68/100 cho doanh nghiệp và 99,59/100 cho hóa đơn. Ngữ cảnh điều tra chỉ chứa 2/3 khoản thanh toán của ca và có cờ SUBGRAPH_TRUNCATED. |
| Giải trình bằng Qwen3 | Lỗi, đã dùng phương án dự phòng | API dùng giải trình tất định. Lượt phát lại với cùng cảnh báo và ngữ cảnh giới hạn xác nhận Ollama có model, nhưng bản nháp không qua kiểm tra Pydantic (ValidationError). Các trích dẫn của bản dự phòng đều nằm trong ngữ cảnh được trả về. |

Ca điều tra có mã `PAYMENT_SUPPORTED_CYCLE:e2a1e35baaf5f87fe4c5`. Luồng đạt tới bước chấm điểm. Điều kiện nghiệm thu về truy xuất đủ bằng chứng R008 và giải trình bằng mô hình chưa đạt. Điểm là tín hiệu sàng lọc trên dữ liệu tổng hợp.

Trong mã hiện tại, bộ truy xuất lấy doanh nghiệp và hóa đơn làm nút bắt đầu, chưa ưu tiên các tham chiếu bằng chứng của cảnh báo. Truy vấn cũng chưa có hai cạnh FROM_ACCOUNT và TO_ACCOUNT. Tăng giới hạn số đường chưa khôi phục đủ bằng chứng trong hai ca R008 đã thử.

Container staging đã dừng sau kiểm tra. Volume staging và kết quả được giữ để đối chiếu. Container Neo4j chính và mã nguồn không bị thay đổi.

- Đối chiếu khoản thanh toán
- Tổng hợp các bước API
- Chẩn đoán truy xuất bằng chứng
- Chẩn đoán Qwen3
