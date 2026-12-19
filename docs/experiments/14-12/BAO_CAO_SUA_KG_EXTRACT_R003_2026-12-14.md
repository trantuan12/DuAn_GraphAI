# Kết quả sửa KG_EXTRACT và giải trình R003

Ngày 14/12/2026 · Asia/Saigon

## Thay đổi

- KG_EXTRACT kiểm tra tên thực thể trong nguồn và kiểm tra vai trò hai đầu mút của quan hệ hợp đồng, trụ sở, sử dụng tài khoản, công ty mẹ–con và bên liên quan. Trường hợp mô hình bỏ sót bên ký được thử lại một lần. Quan hệ ký kết có thể được khôi phục từ cấu trúc câu tiếng Việt hoặc tiếng Anh nêu đích danh hai bên. Cạnh khôi phục có ghi chú kiểm chứng trong kết quả.
- Toàn bộ văn bản trong giới hạn API 20.000 ký tự được chia thành các cửa sổ có giới hạn. Đoạn lỗi được ghi vào `warnings` và hiển thị trên Dashboard. Các đoạn thành công vẫn được trả về cùng bằng chứng và offset trong văn bản gốc. Khi mọi đoạn đều lỗi, kết quả mang nguồn `deterministic_fallback`.
- R003 yêu cầu giải trình viết trọn câu. Lượt trả lời chạm giới hạn sinh hoặc kết thúc giữa câu kích hoạt retry. Khi hết retry, luồng giải trình dùng bản tổng hợp dự phòng hiện có. Kiểm tra CJK và ID bằng chứng tiếp tục được áp dụng.

## Kết quả qua Dashboard và Modal

| Ca | Kiểm tra theo nội dung | Thời gian |
| --- | --- | ---: |
| K01 | Bảng CafeF chỉ có tiêu đề và số liệu. Kết quả đúng theo nguồn là 0 thực thể và 0 quan hệ. Fixture có tên tổ chức riêng được kiểm tra bằng test hồi quy. | 1,86 s |
| K02 | Sao Mai → Đại Dương là `CONTRACTED_WITH` được chấp nhận. Sao Mai → Hải Phong là `OWNS_STAKE` chờ duyệt. Ba công ty xuất hiện đúng một lần. | 19,73 s |
| K03 | Hai công ty xuất hiện cùng văn bản, 0 quan hệ. Ca đối chứng trụ sở thật có test hồi quy. | 11,10 s |
| K04 | 0 quan hệ từ đầu mút sai. Nhãn lưu trữ gán `REGISTERED_AT` từ công đoàn tới Melbourne. Trong nguồn, Melbourne bổ nghĩa cho bệnh viện và không phải trụ sở công đoàn. Giữ nhãn gốc khi tính điểm holdout. | 6,74 s |
| K05 | Giữ đủ 5 quan hệ yêu cầu và thêm một cạnh nhận hóa đơn có căn cứ. Bằng chứng của cả 6 cạnh khớp nguyên văn. | 36,19 s |
| R003 | Fixture tổng hợp qua API Dashboard trả HTTP 200, nguồn `ollama_live`, giải trình 287 ký tự kết thúc trọn câu, 0 ký tự CJK và trích đúng 3 nút cùng 2 cạnh của fixture. | 14,77 s |

Lượt K01 đầu phiên đo mất 111,06 s, phù hợp với dấu hiệu cold start. Lượt K01 khi mô hình đã nóng mất 1,86 s. Phép đo ghi thời gian đầu cuối qua Dashboard. Trạng thái container Modal chưa được đo riêng.

## 20 mẫu KG_EXTRACT đã lưu

Giữ nguyên ID mẫu và quan hệ tham chiếu. Ghép tập bộ ba theo loại quan hệ và tên thực thể hai đầu mút đã chuẩn hóa. Các lỗi phân tích JSON của lượt gọi trực tiếp được tính là thiếu toàn bộ quan hệ tham chiếu của mẫu đó.

| Phép đo | TP / FP / FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Gọi thẳng mô hình | 7 / 25 / 18 | 0,2188 | 0,28 | 0,2456 |
| Dashboard trước vá | 4 / 74 / 21 | 0,0513 | 0,16 | 0,0777 |
| Dashboard sau vá | 6 / 4 / 19 | 0,6000 | 0,24 | 0,3429 |

Gọi thẳng tái lập F1 lịch sử và gặp 2 phản hồi JSON không hợp lệ. Bản trước qua Dashboard dùng fallback ở 1/20 mẫu. Bản sau có 20/20 phản hồi từ mô hình. Bộ mẫu được dùng để chẩn đoán và đo trước/sau trong cùng đợt sửa, do đó cần một tập riêng để ước lượng khả năng tổng quát hóa độc lập.

## Kiểm thử repo

- Tầng 1 đạt 26, Tầng 2 đạt 186 và skip 1, Tầng 3 và Dashboard đạt 28, regression đạt 113. Tổng cộng 353 test Python đạt, 1 skip do thiếu `NEO4J_TEST_URI` cho test rollback.
- Cả hai kiểm tra JavaScript đạt. `git diff --check` thành công.
- Graphify update thoát mã 0. Chỉ mục local sau cập nhật có 2.419 nút, 7.413 cạnh và 93 cụm.

## Dữ liệu đối chiếu

- Phép đo trực tiếp và Dashboard trước vá
- Phép đo Dashboard sau vá và 5 fixture
- R003 qua Dashboard với fixture tổng hợp
- Script kiểm chứng
