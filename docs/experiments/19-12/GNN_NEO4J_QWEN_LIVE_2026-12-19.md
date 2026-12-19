# GraphAI | Nghiệm thu phương án B với Neo4j và Qwen live

Ngày 19/12/2026 · Phiên kiểm thử riêng trên máy phát triển · Dữ liệu mô phỏng Việt Nam

## 1. Kết luận

GNN đã thay đổi danh sách ưu tiên trên Dashboard và tạo thêm 9 hồ sơ cần xác minh. Với hai hồ sơ được thẩm định cả khi bật và tắt GNN, quyết định CRO và khuyến nghị của Qwen đều giữ nguyên theo từng hồ sơ. Thứ tự điều tra có tác dụng thực tế nhưng không tự động thay đổi phán quyết nghiệp vụ.

## 2. Phương pháp kiểm tra

- Khởi tạo Neo4j 5 Community trong container graphai-b-1912-isolated, chỉ mở Bolt trên 127.0.0.1:19687. Tách JSON cảnh báo và Ticket khỏi phiên chính. Giữ nguyên máy chủ 8080 và hai cơ sở dữ liệu có sẵn.
- Dùng lại bộ sinh thay đổi định danh từ thử nghiệm trước, seed 74. CSV gồm 430 hóa đơn VND, 408 doanh nghiệp, 120 nhóm độc lập gồm 60 dương và 60 âm. Không đưa nhãn vào CSV. Không dùng hóa đơn riêng tư hay gửi hồ sơ thật lên Qwen. Tắt tra cứu đăng ký trực tuyến cho mã giả lập, vì vậy màn hình đăng ký trả UNAVAILABLE.
- Gọi API xem trước rồi nạp CSV qua Dashboard với clear_existing=false. Đã nạp 430 hóa đơn, bỏ qua 0 dòng, có 189 tài khoản ngân hàng. Dashboard hiển thị 2.695 nút. Các bản ghi thanh toán do bộ nhập suy ra từ hóa đơn không chứng minh đã chuyển tiền.
- Phiên 18911 tắt dịch vụ xếp hạng và bộ chấm GNN trong harness, vẫn chạy RuleEngine thật trên cùng Neo4j. Phiên 18910 bật GNN trước sửa giao diện. Phiên 18912 bật GNN sau sửa. Kiểm tra toàn bộ 50 mã cảnh báo quy tắc và điểm gốc trùng nhau. Kiểm tra lại thứ tự sau khi quét lần hai và sau khi đọc dữ liệu lưu. Phiên đối chứng không huấn luyện lại hoặc tháo đặc trưng từ các mô hình khác.
- Xác nhận endpoint Modal có graphai-qwen38-27b:latest trong /api/tags. Kiểm tra nguồn ollama_live và mô hình trong phản hồi, không xác nhận hash adapter trên máy chủ. Các phiên thử dùng thời hạn 180 giây mỗi lượt gọi. Không đổi cấu hình triển khai Modal.

## 3. Phát hiện và xếp hạng

| Chỉ số | Tắt GNN | Bật GNN |
|---|---:|---:|
| Cảnh báo R002 và R003 | 28 + 22 | 28 + 22 |
| Ứng viên độc lập | 0 | 9 |
| Tổng số thẻ Dashboard | 50 | 59 |
| Nhóm dương phát hiện / 60 | 48 | 57 |
| Nhóm âm bị gắn cờ / 60 | 0 | 0 |
| Nhóm dương bỏ sót | 12 | 3 |
| Precision | 100% | 100% |
| Recall | 80% | 95% |
| F1 | 0,8889 | 0,9744 |
| Nhóm đúng trong 23 suất | 23 | 23 |

Một nhóm có thể có nhiều thẻ. Mỗi nhóm chỉ được tính một lần. Nhánh độc lập thu hồi 9/12 ca bỏ sót, đều là chu trình mô phỏng. Ba nhóm còn sót là G74020, G74050, G74110, cùng họ nhiều nhà cung cấp chung bên mua. Không có báo động nhầm trên lô này chưa bảo đảm kết quả tương tự trên dữ liệu thực địa.

Với 23 suất, so với thứ tự Rule Engine, 11 nhóm vào và 11 nhóm ra. Để tách tác dụng của GNN khỏi việc chuyển sang công thức CRO, đối chiếu thêm với thứ tự chỉ dùng priority_base trên cùng đồ thị. Khi trộn 70% điểm cơ sở và 30% GNN, 10 nhóm vào và 10 nhóm ra so với đối chứng này. Cả ba cách đều đạt 23/23. Độ chính xác xếp hạng không tăng trên lô live. Điểm cơ sở phục vụ xếp hàng khác điểm CRO sau khi truy vấn đồ thị mở rộng.

| Nhóm | Hạng quy tắc | Hạng chỉ điểm cơ sở | Hạng kết hợp | Ưu tiên | CRO tắt → bật | Qwen tắt → bật |
|---|---:|---:|---:|---|---|---|
| G74042 | 26 | 6 | 1 | ESCALATE | HOLD → HOLD | HOLD → HOLD |
| G74116 | 9 | 39 | 24 | HOLD | HOLD → HOLD | ESCALATE → ESCALATE |
| G74090 | — | — | — | REVIEW | — → REVIEW | — → REVIEW |

G74042 có điểm xếp hàng 87,86 và GNN 88,83. CRO thẩm định đạt 81,28, dưới ngưỡng chuyển cấp 85. G74116 cho thấy Qwen có thể khuyến nghị chuyển cấp trong khi CRO giữ hồ sơ. Mọi trường hợp đều cần người duyệt. G74090 chưa có hồ sơ khi tắt GNN nên không gán phán quyết giả cho nhánh đó.

## 4. Bằng chứng live và độ trễ

Tám lượt thẩm định bằng API trên ba hồ sơ có phản hồi Qwen live, 0 fallback, các ID nút và cạnh được trích đều có trong đồ thị của đúng hồ sơ. Hai lượt thao tác trực tiếp trên Edge với G74090 cũng hiển thị Ollama từ xa và REVIEW. Không tính các lượt lặp là các mẫu đánh giá độc lập. ID tồn tại không bảo đảm mọi nhận định bằng lời đều đúng.

- Thời gian API quét quy tắc 0,77 giây, quét có GNN 7,66 giây lần đầu và 4,48 giây lần sau. Chỉ có vài phép đo, không suy ra p95.
- Lượt thẩm định đầu mất 133,62 giây. Hai lượt khác mất 105,09 và 129,71 giây. Các lượt sau mất 15,76–18,56 giây. Chưa có log vòng đời GPU để xác nhận riêng thời gian khởi động nguội.
- G74090 có điểm GNN trên hóa đơn 88,97 và điểm GNN khi mở rộng đồ thị 58,16. Ensemble có điểm doanh nghiệp 5,44 và điểm hóa đơn 65,02. Qwen diễn đạt gộp “GraphRiskGNN/Ensemble” cho số 5,4, cần đọc số liệu có nhãn trong JSON để xác định đúng nguồn. Không dùng điểm này làm xác suất vi phạm.

## 5. Lỗi phát hiện và sửa

| Hiện tượng | Thay đổi và kiểm chứng |
|---|---|
| Đầu ra có thể nhầm quan hệ hóa đơn với thanh toán thực | Với ứng viên GNN, giới hạn ngữ cảnh cho Qwen ở công ty, hóa đơn, ISSUED và RECEIVED_BY, thêm PAYMENT_NOT_VERIFIED. Sau sửa, G74090 yêu cầu đối chiếu do thiếu xác nhận thanh toán. |
| Màn hình hiện 408 tín hiệu gồm cả công ty khác | Lấy graph_signals từ đánh giá của hồ sơ. Edge và API xác nhận còn 4 doanh nghiệp của G74090. |
| Nhãn nghiêm trọng ở 80 trong khi CRO chuyển cấp ở 85 | Bảng so sánh đọc trực tiếp quyết định của CRO. Hiển thị mức ưu tiên riêng. |
| Gọi endpoint từ xa nhưng ghi cục bộ, cắt lời giải thích ở 220 và 240 ký tự | Hiển thị nguồn thực tế, giữ nguyên giải trình, tăng thời gian chờ trình duyệt cho hai lượt sinh. |
| JSON xuất điểm GNN vào deterministic_risk_score | Đặt trường này bằng null cho ứng viên GNN. Ghi riêng priority_gnn, priority_rank, priority_score, assessment_decision và ai_source. |

Đã tạo một Ticket thử nghiệm từ Edge cho GNN:7fc9258ad1b212e689dd. Tệp xuất cuối gồm 59 thẻ, 1 Ticket NEW và 0 phê duyệt. Không thực hiện phê duyệt thay người dùng. Tệp dossier.json đầu tiên giữ làm đối chứng lỗi. Bản bàn giao là dossier-final.json.

## 6. Kiểm thử kỹ thuật

- Theo README, tầng 1 đạt 26/26, tầng 2 đạt 186/187 với 1 skip khi chưa đặt biến kiểm thử, tầng 3 đạt 12/12, tầng 4 đạt 23/23, hồi quy đạt 170/170. Tổng 417 đạt, 0 lỗi, 1 skip. Chạy lại riêng toàn bộ 10 ca payment graph với Neo4j thử nghiệm đạt 10/10, trong đó có ca rollback đã skip. Tính theo ca duy nhất, cả 418 ca đã có lượt đạt.
- Sau sửa cuối, chạy lại 94 ca liên quan đạt 94/94 và hai kiểm tra JavaScript đạt. Không cộng các lượt lặp vào tổng. Đã tái hiện lỗi trước khi sửa bằng Python và JavaScript. Graphify cập nhật thành công, 2.739 nút, 8.652 cạnh, 102 cộng đồng. Không commit hay push.
- Mã ứng dụng thay đổi tại Tang_3_Multi_Agent/local_reasoner.py, Tang_4_Dashboard/server.py, static/index.html, static/js/app.js. Kiểm thử bổ sung trong tests_regression/test_gnn_priority.py, test_dual_model_web_integration.py và Tang_4_Dashboard/test_dashboard.js.

## 7. Tệp đối chiếu

Thư mục live-b gồm VN_live_sim.csv, labels-18910.json, preview-18910.json, ingest-18910.json, scan-18911.json, scan-18912.json, comparison.csv, verification.json, checked-18912.json, dossier-final.json và log. Tệp verify.py kiểm tra lại kết quả đã lưu, không cần kết nối mô hình.

Không gộp số liệu này với 360 nhóm ngoại tuyến. Seed 74 đã được dùng trước đó, nên phép đo live là kiểm chứng tích hợp. CSV nạp qua Dashboard không có đủ bộ chứng từ PO/GRN như bộ nhớ mô phỏng và sử dụng tập detector sản xuất, dẫn tới đường cơ sở khác. Để đánh giá khả năng triển khai cần có thêm nhãn chuyên gia, các ca âm khó và nhiều lô chưa dùng để chọn ngưỡng.
