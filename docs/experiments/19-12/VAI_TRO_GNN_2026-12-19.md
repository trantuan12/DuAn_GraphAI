# GraphAI | GNN có thay đổi quyết định thẩm định không?

Ngày 19/12/2026 · Thử nghiệm ngoại tuyến · Dữ liệu Việt Nam mô phỏng

## Kết luận

Trên 120 nhóm kiểm thử, điểm GNN giúp chọn hồ sơ ưu tiên tốt hơn khi số nhóm cần chuyển cấp được giữ cố định. Áp ngưỡng của bản chính trực tiếp lên điểm kết hợp lại khiến toàn bộ nhóm mất mức ESCALATE. Kiến nghị tiếp tục chạy song song để kiểm chứng khả năng xếp ưu tiên. Chưa cấp quyền tự động hạ mức hồ sơ thật.

## Hai luồng trong ứng dụng

1. RuleEngine tạo cảnh báo. GraphAuditAgent tính tín hiệu cấu trúc và lan truyền rủi ro. ChiefRiskAgent dùng 72% điểm quy tắc và tối đa 28 điểm củng cố từ đồ thị và đăng ký trong cấu hình Dashboard. Hàm assess đặt REVIEW dưới 65, HOLD từ 65 đến dưới 85 và ESCALATE từ 85. GNN không trực tiếp tham gia công thức này. Dashboard còn có nhãn hiển thị nghiêm trọng từ 80, cần phân biệt với quyết định ESCALATE.
2. FinHRM-GNN chấm các nút, chọn điểm doanh nghiệp cao nhất và đường dẫn giải thích. Hệ thống dùng chúng cho điểm tham khảo, chọn bằng chứng gửi Qwen và kiểm tra bất đồng. Khi đủ mô hình, điểm tham khảo gồm 55% điểm chính, 25% ensemble và 20% GNN. Khi chỉ có GNN bên cạnh điểm chính, tỷ lệ là 70/30. Qwen đưa ra khuyến nghị. Cơ chế duyệt hồ sơ vẫn do người dùng kiểm soát.

Mã liên quan gồm Tang_3_Multi_Agent/chief_risk.py, graph_audit.py, gnn_hrm.py, workflow.py và Tang_4_Dashboard/server.py. Thử nghiệm mở rộng truy vấn đã được gỡ khỏi luồng chính. Các tệp before.json và after.json là hai ca thăm dò khác nhau, không dùng để tính kết quả dưới đây.

## Thiết kế đối chứng

Dùng hai phần test của vn_sim_360.jsonl trong run_20261219_nghiem_thu_v1, gồm 60 nhóm test_seen và 60 nhóm test_unseen_companies. Có 60 nhóm dương và 60 nhóm âm. Nhãn nhị phân mô tả kịch bản mô phỏng, không quy định mức xử lý chuẩn cho từng hồ sơ.

Chạy R001–R005 và R007 trên kho dữ liệu trong bộ nhớ. Chỉ R003 và R007 sinh cảnh báo. Chạy GraphAuditAgent với checkpoint cục bộ trên đồ thị từng nhóm, không tra cứu đăng ký, không gọi Qwen, không ghi Neo4j. So sánh hai lần gọi ChiefRiskAgent trên cùng tín hiệu và xác nhận quyết định chính giữ nguyên cả 66 lần khi truyền thêm kết quả GNN. Bỏ ensemble để cô lập đóng góp trực tiếp của GNN. Mỗi nhóm lấy mức cao nhất trong các cảnh báo của mình. Không huấn luyện lại.

### A. Giữ ngưỡng 65 và 85

Điểm mô phỏng bằng 0,70 × điểm chính + 0,30 × điểm GNN. Điểm GNN trên 66 cảnh báo trải từ 0,04 đến 21,54, trung bình 2,52. Chưa có cơ sở coi hai thang điểm có ý nghĩa tương đương.

| Chuyển mức | Số cảnh báo | Số nhóm |
|---|---:|---:|
| HOLD → REVIEW | 36 | 25 |
| ESCALATE → REVIEW | 29 | 23 |
| HOLD → HOLD | 1 | 1 |
| Không có cảnh báo | — | 71 |

Nếu lấy HOLD trở lên làm tiêu chí chọn nhóm dương, recall giảm từ 27/60 xuống 1/60 và F1 giảm từ 0,4954 xuống 0,0328. Tất cả 49 nhóm có cảnh báo vẫn được giữ ở mức REVIEW trở lên. Không nên áp dụng công thức này với ngưỡng hiện tại.

### B. Giữ cùng số nhóm ưu tiên

Thử nghiệm thăm dò sau khi xem kết quả A. Giữ 23 suất ESCALATE bằng số nhóm bản chính chuyển cấp, xếp 49 nhóm theo điểm giảm dần. Các nhóm còn lại có cảnh báo giữ HOLD như mức thấp nhất của bản chính trên mẫu này. Không có đồng điểm tại ranh giới chọn. Đây là so sánh theo lô, chưa dùng cho từng hồ sơ đến riêng lẻ.

|---|---:|---:|---:|---:|
| Điểm chính | 16 | 69,57% | 26,67% | 0,3855 |
| GNN riêng | 22 | 95,65% | 36,67% | 0,5301 |
| Kết hợp 70/30 | 23 | 100% | 38,33% | 0,5542 |

Kết hợp đưa 7 nhóm dương từ HOLD lên ESCALATE và chuyển 7 nhóm âm theo chiều ngược lại. G0263 có điểm chính 78,81 và GNN 21,53, đứng trên G0248 với điểm chính 85,24 và GNN 0,06. Điểm kết hợp lần lượt là 61,62 và 59,68. Trong 23 nhóm ưu tiên có 16 nhóm split_unbacked và 7 nhóm shell_shared_hub.

## Giới hạn và bước kiểm chứng tiếp

33 nhóm dương chưa có cảnh báo nên GNN ở sau RuleEngine không thể đưa chúng vào hàng đợi. Còn 4 nhóm dương ở HOLD. Tỷ lệ 23/23 chỉ mô tả độ chính xác trong hàng đợi ưu tiên của mẫu này. Cần chốt trước ngân sách, kiểm tra trên lô khác có nhãn độc lập, bổ sung đối chứng R003 âm và đánh giá theo từng quy tắc. Tách riêng thử nghiệm tìm ứng viên ngoài tập cảnh báo nếu muốn cải thiện độ bao phủ. Không suy ra hiệu quả trên doanh nghiệp thực từ các nhãn mô phỏng.

## Tái lập

Từ thư mục gốc GraphAI, chạy lệnh sau trong PowerShell với bộ dữ liệu và mã đánh giá cục bộ đã có.

```powershell
.\.venv\Scripts\python.exe -B "DU LIEU KIEM TRA/19-12/gnn-impact/simulate.py"
```

Trong cùng thư mục với simulate.py, shadow_findings.csv chứa từng cảnh báo và mã băm checkpoint. shadow_groups.csv chứa từng nhóm với main là bản chính, shadow là A, quota là B. shadow_results.json chứa thống kê. Kiểm tra độc lập đọc lại CSV xác nhận công thức, số nhóm và chiều chuyển mức. Sau khi gỡ thử nghiệm truy vấn, 66 kiểm thử Python liên quan đạt, 0 lỗi, 0 bỏ qua. Kiểm tra cú pháp app.js và smoke test Dashboard đều đạt. Chưa kiểm thử trực tiếp trên Neo4j hay Qwen trong phép so sánh này.
