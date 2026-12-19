# GraphAI | Đánh giá nâng cấp GraphRiskGNN theo phương án B

Ngày 19/12/2026 · Thử nghiệm cục bộ · Đơn vị chấm là nhóm giao dịch

**Cập nhật ngày 19/12/2026.** Báo cáo nghiệm thu Neo4j và Qwen live ghi nhận 48 → 57 nhóm dương trên 60, F1 0,8889 → 0,9744. Danh sách ưu tiên thay 11 trong 23 nhóm và cả hai phương án đều chọn đúng 23/23. Hai hồ sơ thẩm định đối chứng giữ nguyên quyết định CRO và khuyến nghị Qwen. Phần dưới trình bày thí nghiệm ngoại tuyến trước đó.

## 1. Kết quả chính

Với 360 nhóm mô phỏng theo kịch bản Việt Nam, trong đó có 180 nhóm dương, GNN giúp tìm lại 29 trong 38 nhóm bị quy tắc bỏ sót. Khi giữ ngân sách điều tra 23 nhóm mỗi lô, số nhóm ưu tiên đúng tăng từ 54 lên 68 trên 69 suất. Đây là kết quả thử nghiệm trên các mẫu hình do chương trình sinh ra. 31 hóa đơn công khai thiếu nhãn chuyên gia nên chỉ dùng kiểm tra luồng.

| Phạm vi | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Sáu quy tắc trước nâng cấp | 142 | 56 | 38 | 71,72% | 78,89% | 0,7513 |
| Quy tắc và điều kiện cấu trúc, bỏ chấm GNN | 180 | 116 | 0 | 60,81% | 100% | 0,7563 |
| Quy tắc và ứng viên GNN sau nâng cấp | 171 | 56 | 9 | 75,33% | 95,00% | 0,8403 |

Điều kiện cấu trúc một mình đưa thêm 60 nhóm âm vào danh sách. Bước chấm GNN loại được 60 nhóm đó nhưng bỏ qua 9 nhóm dương thuộc họ shell_shared_hub. Trong 29 nhóm tìm lại, 27 là chu trình và 2 là cụm có chung bên mua. Có 56 nhóm âm do quy tắc gắn cờ từ trước vẫn cần kiểm tra. Mức tăng F1 tuyệt đối là 0,0890.

### Chọn nhóm điều tra với cùng nguồn lực

| Cách sắp xếp | Đúng trên 69 | Precision trong hàng ưu tiên | Recall trên 180 nhóm dương | F1 |
|---|---:|---:|---:|---:|
| Thứ tự Rule Engine cũ | 54 | 78,26% | 30,00% | 0,4337 |
| Chỉ điểm ChiefRiskAgent trên cùng đồ thị hóa đơn | 56 | 81,16% | 31,11% | 0,4498 |
| 70% điểm ChiefRiskAgent và 30% GNN | 68 | 98,55% | 37,78% | 0,5462 |

Ưu tiên 23 nhóm mỗi lô. Khi nhiều cảnh báo cùng nhóm, dùng thứ hạng tốt nhất và tính một suất. Đối chứng thứ nhất tái lập sắp xếp theo mức nghiêm trọng, điểm, mã luật và mã cảnh báo của RuleEngine rồi lấy các nhóm khác nhau. Đối chứng thứ hai tách tác động của điểm GNN trên cùng đầu vào. So với thứ tự cũ, 36 nhóm được đưa vào và 36 nhóm nhường chỗ. Các ứng viên độc lập nằm ở REVIEW, không chiếm 23 suất. Precision trong hàng ưu tiên và độ chính xác trên toàn bộ số nhóm là hai đại lượng khác nhau.

| Lô | TP trước → sau | FP trước → sau | Ưu tiên đúng trước → sau | Nhóm dương còn sót |
|---|---:|---:|---:|---:|
| Seed 72 | 45 → 58 | 22 → 22 | 18 → 22 | 2 |
| Seed 73 | 49 → 56 | 17 → 17 | 17 → 23 | 4 |
| Seed 74 | 48 → 57 | 17 → 17 | 19 → 23 | 3 |

Seed 74 được tạo sau khi chốt kiểm tra cấu trúc. Hai seed đầu đã được xem trong quá trình phát triển. Cả ba đều dùng chung một bộ sinh nên chưa chứng minh khả năng tổng quát sang dữ liệu thực địa. Chỉ số gộp tính từ tổng TP, FP, FN. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN).

## 2. Thay đổi trong ứng dụng

1. API POST /api/rules/run chạy bộ quy tắc sản xuất như trước, sau đó lấy giao dịch từ repository chỉ đọc. Dịch vụ tầng 3 quét cả khi không có cảnh báo nào.
2. Duyệt các thành phần liên thông của đồ thị bên bán, hóa đơn và bên mua. Chia tối đa 24 hóa đơn mỗi lượt để giới hạn tài nguyên. Chấm checkpoint FinHRM-GNN cục bộ một lần mỗi lô được xét. Đường dẫn GNN phải có các cạnh nối đúng các nút và điểm cao nhất phải thuộc một doanh nghiệp trong lô.
3. Với cảnh báo quy tắc, tính điểm ChiefRiskAgent trên đồ thị hóa đơn, có tín hiệu cấu trúc và fuzzy, chưa gọi đăng ký doanh nghiệp. Dùng điểm kết hợp xếp nhóm. Tối đa 23 nhóm đầu mang ưu tiên ESCALATE, các nhóm đã xếp còn lại HOLD. Nếu chỉ có 23 nhóm hoặc ít hơn, tất cả nhóm được xếp đều vào hàng ưu tiên. Các cảnh báo chưa ghép được giữ nguyên. Điểm quy tắc gốc được bảo toàn.
4. Với lô chưa khớp cảnh báo, GNN được phép đề xuất REVIEW khi điểm đạt 87,5/100, có đường dẫn hợp lệ và có vòng giao dịch có hướng hoặc ít nhất ba nhà cung cấp khác nhau chung bên mua. Đây là ngưỡng thử nghiệm chọn trên 120 nhóm hiệu chỉnh seed 71. Điểm GNN chưa được hiệu chuẩn thành xác suất. Nhánh này độc lập với kết quả phát hiện dương của Rule Engine và có điều kiện kiểm chứng cấu trúc.
5. Ứng viên GNN có mã riêng, không cộng vào tổng tiền được quy tắc gắn cờ, không nhân đôi điểm GNN trong thẩm định. Khi lỗi mô hình, giữ cảnh báo quy tắc, trả trạng thái một phần hoặc không khả dụng. Hệ thống không tự tạo, duyệt Ticket hay kết luận gian lận. Thứ tự điều tra tách biệt với khuyến nghị Qwen và quyết định của người duyệt.

Các cụm lớn có thể bị cắt ngang tại ranh giới lô. Một cảnh báo khớp nhiều lô được xếp một lần ở lô hợp lệ đầu tiên. Một lô đã khớp quy tắc không đồng thời tạo ứng viên độc lập. Đường dẫn giải thích phản ánh các cạnh giao dịch trong lô, có thể chỉ thể hiện một đoạn của vòng. Lần quét chưa bao gồm toàn bộ quan hệ ngân hàng, địa chỉ hay thanh toán trong bước GNN. Cần tiếp tục kiểm chứng theo quy mô, ngân sách thực tế và dữ liệu có nhãn chuyên gia.

## 3. Dữ liệu và đối chứng

- Bản gốc vn_sim_360.jsonl có 40/120 nhóm kiểm thử chứa giao dịch tự mua bán. Bộ sinh cũ dùng ký tự đầu và độ dài nhãn doanh nghiệp, làm trùng C0, C1 và các tên tương tự. Giữ nguyên nguồn và sửa ánh xạ riêng trong fixed.py. Ba lô mới có 0 nhóm tự mua bán, mỗi lô 60 nhóm dương, 60 nhóm âm. Không truyền nhãn hoặc tên họ kịch bản cho mô hình.
- Chạy lại 120 nhóm cũ cho kết quả 27 TP, 22 FP, 33 FN cả trước và sau, F1 0,4954. Số nhóm đúng trong 23 suất tăng 8 → 15. Không tái hiện con số 23/23 của phép thử trước vì phép thử trước dùng đồ thị giàu thuộc tính theo từng hồ sơ và đối chứng khác. Không gộp lô lỗi vào 360 nhóm chính.
- Demo 5.000 dùng 4.950 dòng đầu, tách 50 ca kiểm tra MST cuối. Sáu quy tắc sinh 40 cảnh báo, gồm 10 mỗi loại R001, R002, R003 và R005. Trước khi thêm điều kiện cấu trúc, 21 ứng viên GNN bao phủ 81 hóa đơn, có 80 hóa đơn đối chứng âm cho quy tắc tương ứng. Sau kiểm tra cấu trúc còn 0 ứng viên mới và giữ đủ 40 cảnh báo, 285 lô, 0 lỗi, khoảng 10,85 giây cho bước API với kết quả quy tắc đã tính sẵn. Không coi nhãn âm của một quy tắc là xác nhận doanh nghiệp hoàn toàn an toàn.
- Kiểm tra riêng 31 hóa đơn công khai nằm trong bộ demo, 2 lô, 0 ứng viên mới, 0 lỗi. Không suy ra precision hoặc recall từ mẫu này.
- TestClient chạy API quét và đọc lại bộ lọc GNN với kho trong bộ nhớ, tệp tạm và kết quả Rule Engine đã tính trước. Chưa chạy Neo4j thật, gọi Qwen hay khởi động lại máy chủ. Không có ghi dữ liệu nghiệp vụ.

## 4. Kiểm thử và tái lập

Theo README, tầng 1 đạt 26/26, tầng 2 đạt 186/187 và bỏ qua 1 kiểm thử rollback vì chưa có NEO4J_TEST_URI, tầng 3 đạt 12/12, tầng 4 đạt 23/23, hồi quy đạt 168/168 ở lần chạy toàn bộ. Tổng 415 đạt, 0 lỗi, 1 bỏ qua. Sau khi bổ sung hồi quy chuỗi mở, chạy lại 73 ca liên quan gồm 7 ca ưu tiên, tất cả đạt. Hai kiểm tra JavaScript đạt. Các ca chạy lại có trùng lặp, không cộng vào tổng trên.

Từ thư mục gốc dự án, sử dụng các lệnh sau với tài liệu và mã thí nghiệm có sẵn trong thư mục cục bộ.

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests_regression.test_gnn_priority -v
.\.venv\Scripts\python.exe -B "DU LIEU KIEM TRA/19-12/gnn-priority/benchmark.py"
.\.venv\Scripts\python.exe -B "DU LIEU KIEM TRA/19-12/gnn-priority/demo.py"
```

Trong DU LIEU KIEM TRA/19-12/gnn-priority, summary.json lưu thống kê, fixed.csv, repeat.csv và fresh.csv lần lượt là ba seed thử nghiệm. original23 là thứ tự cũ, top_before là đối chứng chỉ dùng điểm chính và top_after là phương án B. Lọc priority bằng REVIEW để xem ứng viên mới. Lọc label bằng 1 và priority rỗng để xem nhóm bị bỏ sót. demo_before_guard.json và demo.json lưu kết quả trước và sau khi kiểm tra cấu trúc.

## 5. Thao tác trên Dashboard

Sau khi chạy phiên bản mới, chọn Quét rủi ro, mở Cảnh báo rủi ro, đặt điểm tối thiểu về 0 để xem đầy đủ. Đọc số thứ tự ưu tiên, điểm kết hợp và điểm GNN trên thẻ. Mở Đường dẫn GNN để đối chiếu cạnh. Chọn GNN · Cần xác minh để xem nhóm độc lập. Bộ demo 4.950 dòng không có ứng viên độc lập sau hậu kiểm. Dùng fresh.csv để xem các ca mô phỏng phát hiện thêm. Việc mở thẩm định và duyệt Ticket vẫn thực hiện theo quy trình hiện có.

Mã thay đổi tập trung tại Tang_3_Multi_Agent/gnn_priority.py, chief_risk.py, Tang_4_Dashboard/server.py, static/index.html và static/js/app.js. Hồi quy nằm ở tests_regression/test_gnn_priority.py và Tang_4_Dashboard/test_dashboard.js.
