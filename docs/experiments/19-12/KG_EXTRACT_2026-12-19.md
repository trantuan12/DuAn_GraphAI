# GraphAI • Kiểm thử lại KG_EXTRACT trên dữ liệu Việt Nam

Ngày 19/12/2026 · Bản hiệu chỉnh kết quả ngày 18/12/2026

## Kết luận

GraphAI xử lý đúng các quan hệ bắt buộc trong 5 tình huống K01–K05 qua API Dashboard. Kết quả này cho thấy các lỗi cụ thể đã được khắc phục trong bộ kiểm thử có kiểm soát. Khả năng trích xuất trên văn bản tài chính tự nhiên vẫn hạn chế. Với 20 đoạn có thể chấm, không có bộ ba nào khớp đầy đủ nhãn dự thảo. Tiếp tục yêu cầu người thẩm định kiểm tra bằng chứng, đặc biệt với giao dịch dự kiến.

## 1. Đính chính kết quả cũ

Đối chiếu 24 mã ca trong nhật ký trước với tệp nhãn. Chỉ 12 đoạn mang nhãn NONE được dùng để tính tỷ lệ trả rỗng đúng. Tám đoạn có nhãn quan hệ được tính vào phép đo trích xuất. Bốn đoạn MULTI_OR_CONTEXT không có bộ ba tham chiếu nên được loại khỏi phép đo có giám sát. Nhãn tự động chưa được chuyên gia xác nhận. Việc thiếu một quan hệ trong nhãn có thể làm hạ điểm mô hình.

| Nhóm âm | Đối chứng | Sau lọc |
|---|---:|---:|
| Phát triển | 4/6 | 4/6 |
| Kiểm thử | 2/6 | 3/6 |
| Tổng | 6/12 (50,00%) | 7/12 (58,33%) |

Mức tăng 8,33 điểm phần trăm đến từ duy nhất một đoạn, VN-CURATED-012-CAFEF-BCTC-004. Khoảng bootstrap 95% cho chênh lệch theo cặp từ 0 đến 25 điểm phần trăm, lấy mẫu lại theo đoạn 2.000 lần với seed 42. Kiểm định McNemar chính xác hai phía cho p = 1,00. Các đoạn có thể cùng tài liệu nên khoảng này chỉ mang tính mô tả. Rút lại kết luận cũ về ý nghĩa thống kê. Tệp kết quả ngày 18/12 được giữ nguyên để truy vết.

## 2. Lần chạy thực tế ngày 19/12/2026

Đã gửi 29 yêu cầu trực tiếp thành công tới mô hình graphai-qwen38-27b, gồm 5 ca kiểm soát và 24 đoạn theo đúng mã ca đã lưu. Độ trễ lần đầu 94,26 giây, trung vị 28 lần tiếp theo 7,71 giây. Đây là thời gian đo từ máy khách. Chưa xác minh được trạng thái khởi động nguội hoặc mã băm adapter từ phía máy chủ. Các lượt gọi có thể chồng chéo với phép đo Dashboard.

Bảng dưới đây so sánh các bước trên cùng 24 phản hồi, trong đó 20 đoạn có nhãn dùng được. Bộ lọc đối chứng là hàm tái dựng trong mã đánh giá. Bộ lọc hiện tại chạy trên phản hồi trực tiếp, tách riêng khỏi quy trình chia câu, gọi lại và bổ sung bằng quy tắc của Dashboard.

| Phương pháp | Đoạn âm trả rỗng đúng | Đoạn dương có cạnh | TP / FP / FN quan hệ | F1 quan hệ | F1 thực thể |
|---|---:|---:|---:|---:|---:|
| Qwen trực tiếp | 6/12 | 8/8 | 0 / 22 / 8 | 0 | 0,1154 |
| Bộ lọc đối chứng tái dựng | 6/12 | 7/8 | 0 / 21 / 8 | 0 | 0,1176 |
| Bộ lọc hiện tại | 7/12 | 2/8 | 0 / 11 / 8 | 0 | 0,1250 |

Chấm thực thể theo loại và nhãn chuẩn hóa. Chấm quan hệ theo nhãn nguồn, loại cạnh và nhãn đích đúng chiều sau loại trùng. F1 = 2TP / (2TP + FP + FN). Bộ lọc loại bớt cạnh không khớp nhưng chưa tăng số cạnh khớp. Tỷ lệ trả rỗng đúng và F1 quan hệ của lần mới bằng kết quả đã hiệu chỉnh của lần cũ. Không có bằng chứng bản vá cải thiện F1 trên 24 đoạn này. Cần rà soát nhãn có lẫn tiêu đề, cụm “Địa chỉ” và tên tổ chức bị cắt trước khi dùng làm chuẩn độc lập.

## 3. Kiểm tra quy trình Dashboard

Dùng FastAPI TestClient gọi POST /api/workflow/investigate với action extract_kg và use_ollama=true. Máy chủ mô hình thực hiện suy luận trực tuyến. Mỗi yêu cầu Dashboard có thể gọi mô hình nhiều lần. Không ghi Neo4j. Bộ chấm kiểm tra loại và nhãn hai đầu mút, hướng, trạng thái duyệt, trích đoạn chứa hai tên và vị trí ký tự so với văn bản gốc. Cạnh thừa hoặc thiếu đều làm ca thất bại. Trạng thái accepted là trạng thái đề xuất trong bản nháp, chưa ghi vào cơ sở dữ liệu.

| Ca | Kết quả kiểm tra quan hệ | Thời gian lần cuối |
|---|---|---:|
| K01 | Bảng số liệu trả 0 nút, 0 cạnh | 1,94 s |
| K02 | Địa chỉ đầy đủ và chức vụ được xác nhận. Hợp đồng Sao Mai → Đại Dương dự kiến đàm phán ở trạng thái pending | 18,27 s |
| K03 | Hai công ty xuất hiện trong cùng đoạn, không có cạnh kể cả pending | 22,25 s |
| K04 | Minh Tâm sử dụng tài khoản [mã đã ẩn], không nối với quỹ trong câu khác | 11,81 s |
| K05 | Đủ 6 cạnh REGISTERED_AT, DIRECTS, USES_BANK, CONTRACTED_WITH, SUBSIDIARY_OF, OWNS_STAKE | 39,77 s |

Cả hai lần chạy K01–K05 đều đạt 5/5, không dùng fallback. K05 có sáu phát biểu độc lập. Bộ chấm cũ kiểm bốn cặp và khai báo tối thiểu năm cạnh. Lần này kiểm cả quan hệ An Phát là công ty con của Đông Á và Đông Á sở hữu cổ phần Phương Đông. Hai lượt chạy có thời gian khác nhau. Lượt đầu K02 mất 108,74 giây và K05 mất 126,67 giây. Đã đặt timeout 220 giây cho tiến trình kiểm thử, không đổi cấu hình dịch vụ. Không dùng kết quả này để cam kết độ trễ khi triển khai.

Bộ cũ ngày 13/12 được chạy lại riêng. K01 không có cạnh. K02 ghi nhận hợp đồng đã ký Sao Mai → Đại Dương và giữ khoản góp vốn dự kiến Sao Mai → Hải Phong ở pending. K03 không tạo quan hệ đăng ký từ địa điểm kinh doanh. K04 không gán tài khoản cho công đoàn. K05 Thiên Long có sáu cạnh xác nhận gồm cả bên phát hành và bên nhận hóa đơn. Tất cả cạnh trong bộ cũ có trích đoạn khớp vị trí nguồn.

**Giới hạn**. Điểm đạt K01–K05 phản ánh yêu cầu về cạnh và bằng chứng. Danh sách nút độc lập vẫn có lỗi. Ví dụ ở K03 cũ, Hà Nội được gắn loại Company. Ở K03 mới có các cụm mô tả doanh thu và cuộc họp bị giữ lại. Các nút này không tạo cạnh. Trong K02 cũ, quy tắc khôi phục hợp đồng từ câu đã ký. Vì vậy cần phân biệt kết quả hệ thống và năng lực riêng của Qwen.

## 4. Mã nguồn và kiểm thử

- `Tang_3_Multi_Agent/kg_extractor.py` giữ địa chỉ có chữ viết tắt TP., yêu cầu chứng cứ hợp đồng, bổ sung các câu tiếng Việt có cấu trúc rõ ràng, ghi chú cạnh được phục hồi, giữ trạng thái chờ duyệt và ID tài liệu do ứng dụng cấp.
- `Tang_3_Multi_Agent/train_model/eval_vn_benchmark.py` phân loại theo nhãn, chấm đầy đủ K02 và K05, kiểm tra cả cạnh thừa, loại phản hồi fallback khỏi kết quả đạt và cho phép chấm lại ngoại tuyến bằng rescore_saved_kg.
- `tests_regression/test_kg_vn_scoring.py` bổ sung bảy kiểm thử về mẫu số, thống kê theo cặp, trạng thái duyệt, địa chỉ, quan hệ thiếu, phủ định và đồng xuất hiện.

Bộ lệnh README đã chạy 384 test Python, 383 đạt, 0 lỗi, 1 bỏ qua do thiếu NEO4J_TEST_URI cho bài kiểm tra rollback. Hai kiểm tra Node.js đều đạt. Sau khi bổ sung các kiểm tra cuối về bộ chấm, chạy lại 25 test liên quan, tất cả đạt. Các lượt kiểm tra có giao nhau nên không cộng dồn.

## 5. Tệp đối chiếu

Thư mục kg-v3 gồm kết quả chấm lại ngày 18/12, chỉ số ngày 19/12, raw.jsonl, dashboard.jsonl, dashboard_final.jsonl, archive.jsonl, qwen_predictions.jsonl, nhãn và nhật ký kiểm thử. Trong qwen_predictions.jsonl, trường eval_run_tag là khóa tương thích với trình đọc cũ. Phân biệt lần chạy theo thư mục và tên tệp.

Để đối chiếu ngoại tuyến, chạy từ thư mục gốc bằng Python trong .venv và gọi hàm rescore_saved_kg với đường dẫn pathlib.Path tới thư mục kg-v3 hoặc thư mục run_20261218_vn_eval_v2. Không cần khóa dịch vụ để chấm lại dữ liệu đã lưu.
