# GraphAI • So sánh hậu kiểm KG_EXTRACT V3 và V4 trên văn bản Việt Nam

Ngày 19/12/2026 · Qwen3.8-27B · Đánh giá trích xuất quan hệ phục vụ thẩm định

## 1. Kết luận

Trên 36 đoạn tiếng Việt, V4 giữ lại 10 trong 12 quan hệ tham chiếu, tăng 7 quan hệ so với V3. Số cạnh sai giữ ở mức 1. Theo cách đối sánh tên chuẩn hóa, Recall tăng từ 25,00% lên 83,33% và F1 tăng từ 37,50% lên 86,96%. Cả 7 cạnh được phục hồi đều chờ người duyệt. Lợi ích đo được là cung cấp thêm gợi ý có căn cứ cho người thẩm định.

**Giới hạn sử dụng.** Điểm 86,96% tính cả đề xuất đang chờ duyệt. Khi chỉ tính cạnh mang trạng thái accepted, V4 có 2 cạnh đúng, 1 sai và bỏ sót 10 cạnh. Chưa đủ cơ sở cho phép tự động ghi các quan hệ vào Neo4j. Các mẫu lỗi từng được khảo sát để thiết kế V4, nên cần thêm một tập độc lập trước khi suy rộng kết quả.

## 2. Cách tổ chức phép thử

- Giữ nguyên mô hình graphai-qwen38-27b, văn bản, nhãn và tiêu chí so khớp của bộ chuẩn hóa V3. Không huấn luyện lại. Máy chủ không cung cấp bằng chứng độc lập về mã băm adapter.
- Gọi Qwen trực tuyến thành công 53/53 yêu cầu trực tiếp, gồm đúng 36 đoạn đã chọn từ 103 đoạn chuẩn hóa, 12 đoạn CafeF đối chứng và 5 ca K01–K05. Chỉ gửi văn bản công khai hoặc tình huống kiểm thử. Tham số sinh gồm temperature 0, seed 42, tối đa 1.024 token, JSON, tắt chế độ suy nghĩ.
- Với mỗi đoạn chuẩn hóa và CafeF, xử lý cùng phản hồi thô bằng hai phiên bản hậu kiểm. V3 được lưu trước khi sửa, có kiểm tra mã băm. Bộ chấm dùng cùng nhãn nguồn, chiều cạnh và loại quan hệ. Kiểm tra các vị trí ký tự bằng cách cắt lại từ văn bản gốc. Chấm lại riêng phản hồi lịch sử cho kết quả TP/FP/FN chuẩn hóa trùng với lần chạy mới. Hai lượt dùng cùng mã ca nên không cộng số mẫu.
- Đo riêng quy trình qua API Dashboard bằng FastAPI TestClient có gọi Qwen thật trên 5 ca nghiệp vụ và 3 đoạn tài chính. Không gọi thao tác xác nhận ghi đồ thị. Tách kết quả này khỏi phép đo hậu kiểm một lượt.
- Yêu cầu trực tiếp đầu tiên mất 93,36 giây. Trung vị 52 yêu cầu tiếp theo là 7,72 giây. Có chạy đồng thời, thời gian gồm mạng và chờ xử lý. Chưa xác minh được trạng thái khởi động nguội từ máy chủ.

## 3. Kết quả trên 36 đoạn chuẩn hóa

Có 12 đoạn dương, mỗi đoạn có một quan hệ tham chiếu, và 24 đoạn âm. Các chỉ số tổng hợp theo tổng số cạnh trên toàn bộ mẫu. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). TP là cạnh khớp, FP là cạnh dự đoán không khớp và FN là cạnh tham chiếu bị bỏ sót.

| Đối sánh tên chuẩn hóa | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Phản hồi Qwen thô | 10 | 26 | 2 | 27,78% | 83,33% | 41,67% |
| V3 gồm cả pending | 3 | 1 | 9 | 75,00% | 25,00% | 37,50% |
| **V4 gồm cả pending** | **10** | **1** | **2** | **90,91%** | **83,33%** | **86,96%** |
| V4 chỉ accepted | 2 | 1 | 10 | 66,67% | 16,67% | 26,67% |

V4 có 11 cạnh dự đoán gồm 3 accepted và 8 pending. Trong số này, 7 cạnh mới được phục hồi và một cạnh đã ở pending từ trước. Tỷ lệ trả rỗng đúng giữ nguyên 23/24 (95,83%). Ba nhóm bảng số, chính sách và pháp luật đều đạt 6/6. Nhóm lịch sử doanh nghiệp đạt 5/6.

| So sánh bổ sung | V3 | V4 |
|---|---:|---:|
| F1 quan hệ theo tên khớp chặt | 12,50% | 52,17% |
| F1 quan hệ chuẩn hóa trên phần test, 31 đoạn | 42,86% | 84,21% |
| Quan hệ đúng trên phần test | 3/10 | 8/10 |
| Quan hệ đúng trên phần phát triển, 5 đoạn | 0/2 | 2/2 |
| CafeF đối chứng trả rỗng đúng | 12/12 | 12/12 |

Đối sánh chặt chuẩn hóa dấu, hoa thường và khoảng trắng. Đối sánh chuẩn hóa còn cho phép biến thể tên, viết tắt và khớp một phần địa chỉ. Vì vậy, người duyệt cần đối chiếu tên pháp nhân, chi nhánh và địa chỉ cụ thể. Không diễn giải điểm chuẩn hóa thành tỷ lệ đúng tuyệt đối từng ký tự. Bộ nhãn được xây dựng tự động, chưa được chuyên gia thẩm định độc lập. Kết quả đo trích xuất quan hệ, không đo phát hiện gian lận.

## 4. Thay đổi nghiệp vụ

| Quan hệ | V3 đúng | V4 đúng | Cách phục hồi |
|---|---:|---:|---|
| DIRECTS | 0/4 | 4/4 | Giữ tiêu đề doanh nghiệp cùng danh sách lãnh đạo, kiểm tra chức danh ngay sau tên người, loại phần chức danh bị dính vào tên. |
| REGISTERED_AT | 3/5 | 5/5 | Giữ địa chỉ có viết tắt Q., P., TX., TP. Chỉ nối phần bị cắt khi tên địa chỉ xuất hiện liền mạch và chồng lên điểm cắt. |
| OWNS_STAKE | 0/3 | 1/3 | Kiểm tra chủ thể ở tiêu đề, câu sở hữu liền kề, tỷ lệ dương và đối tác cụ thể. Loại trường hợp phủ định hoặc có nhiều đối tác dễ nhầm. |

Cạnh cần mở rộng chứng cứ được gắn pending và ghi lý do trong validation_notes. Giới hạn trích đoạn là 1.000 ký tự. V4 không tự tạo quan hệ từ tiêu đề và hai thực thể cùng xuất hiện. Bộ đánh giá chuẩn hóa cũng đã dùng chung hàm check_kg_case để kiểm tra cạnh thừa, trạng thái pending, đầu mút, loại và vị trí bằng chứng.

## 5. Kiểm chứng qua Dashboard

| Ca | Kết quả | Giây |
|---|---|---:|
| K01 | Bảng số trả 0 nút và 0 cạnh | 2,20 |
| K02 | Đúng 2 cạnh xác nhận và 1 hợp đồng dự kiến chờ duyệt | 17,62 |
| K03 | Đồng xuất hiện trả 0 cạnh, kể cả pending | 17,91 |
| K04 | Đúng một liên kết tài khoản ngân hàng | 17,25 |
| K05 | Đúng cả sáu quan hệ bắt buộc | 38,27 |

Cả 5 ca đạt, không sử dụng fallback. Ba đoạn bổ sung VN-STD-009, 028 và 069 đều trả đúng một quan hệ theo đối sánh chuẩn hóa với trích đoạn nguyên văn. Quan hệ điều hành và sở hữu ở pending. Địa chỉ trong ca 028 ở accepted vì khi chia cửa sổ, mô hình đã trả đủ chứng cứ trực tiếp. Với phản hồi một lượt bị cắt địa chỉ, cùng ca này được V4 phục hồi ở pending.

## 6. Các lỗi còn lại

- VN-STD-077 có chủ thể, đối tác và tỷ lệ ở nhiều câu. Qwen trả quan hệ công ty con với đầu mút sai. Hậu kiểm không tự đổi loại quan hệ.
- VN-STD-081 có chủ thể chung “Công ty”, tiêu đề lẫn thông tin ký và câu nêu chưa góp vốn. Chưa đủ căn cứ để tự gắn pháp nhân vào giao dịch.
- VN-STD-050 còn một cạnh SUBJECT_TO ở accepted. Mô hình gán tên luật thành cơ quan quản lý trong đoạn lịch sử thành lập. Đây là cạnh không khớp nhãn duy nhất. Cần kiểm tra kiểu đích và phân biệt văn bản quy phạm với tổ chức ban hành.

Nên giữ phê duyệt thủ công, bổ sung nhãn độc lập về sở hữu nhiều câu và kiểm thử riêng trên tài liệu chưa dùng để phân tích lỗi.

## 7. Kiểm thử và tái lập

- Theo README, 395 bài Python gồm 394 đạt, 0 lỗi và 1 bỏ qua do thiếu NEO4J_TEST_URI cho kiểm thử rollback. Cả hai kiểm tra JavaScript đạt. Lần chạy tập trung cuối gồm 34 bài đều đạt, có giao với bộ đầy đủ và bao gồm bài bổ sung kiểm tra offset qua cửa sổ.
- Graphify cập nhật một lần, mã thoát 0, 2.683 nút và 8.437 cạnh. Cảnh báo tệp khởi tạo kiểm thử rỗng không có ký hiệu. Không đưa chỉ mục vào Git.
- Mã thay đổi tại Tang_3_Multi_Agent/kg_extractor.py, Tang_3_Multi_Agent/train_model/eval_vn_benchmark.py và tests_regression/test_kg_v4_context.py.
- Chỉ số chi tiết · Phản hồi Qwen · Kết quả từng đoạn · Dashboard · Ba đoạn bổ sung · Nhật ký kiểm thử.

Chạy lại phép chấm ngoại tuyến từ thư mục gốc với bản mã hiện tại. Lệnh đọc phản hồi đã lưu và tạo lại bảng điểm trong thư mục kg-v4.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B "DU LIEU KIEM TRA/19-12/kg-v4/compare_v4.py"
```
