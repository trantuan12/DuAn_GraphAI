# Kiểm thử GraphAI Việt Nam 5.000 · 16/12/2026

Đã kiểm tra trên Dashboard cổng 18089 với Neo4j 5 thử nghiệm tại cổng 17687, kho kết quả và Ticket riêng. Hướng dẫn và bộ dữ liệu

## Kết quả

Chrome xem trước tệp 5.000 dòng, lọc được 30 dòng cần tra cứu và nhận NOT_FOUND. Sau nạp, kiểm tra trực tiếp MST hai bên, số và giá trị của đủ 4.950 hóa đơn. 50 dòng được giữ lại gồm 10 thiếu mã, 10 sai định dạng và 30 mã thử toàn số 0. Số nút hóa đơn, thanh toán, doanh nghiệp, dòng hàng, công bố và đơn hàng ổn định khi nạp lại.

| Quy tắc | Nhóm đúng | Dương tính giả | Bỏ sót | Precision / recall / F1 |
|---|---:|---:|---:|---|
| R001 | 10 | 0 | 0 | 1 / 1 / 1 |
| R002 | 10 | 0 | 0 | 1 / 1 / 1 |
| R003 | 10 | 0 | 0 | 1 / 1 / 1 |
| R005 | 10 | 0 | 0 | 1 / 1 / 1 |
| R006 | 10 | 0 | 0 | 1 / 1 / 1 |

Đối chiếu theo mã luật, tập hóa đơn và doanh nghiệp. R002 đối chiếu các chủ tài khoản cùng số tài khoản. Có 40 nhóm đối chứng âm. Các điểm số này chỉ áp dụng trên năm luật có đáp án trong bộ demo thiết kế sẵn. Ngoài 50 cảnh báo đó, phát sinh 40 R007 khớp 40 PO thiếu phiếu nhận hàng. Tổng cộng 90 cảnh báo. Mẫu Seed42 được chạy bổ sung trong bộ nhớ cho R004 (5), R007 (40), R008 (4) và R105 (3). Đây là số phát hiện trên các quan hệ đã trích, chưa chấm độ chính xác cho bốn luật bổ sung.

Ca R006 của [mã đã ẩn] có đồ thị 26 nút và 35 cạnh. Trạng thái ASSESSED, giải trình fallback. Ticket thử nghiệm chuyển từ NEW qua INVESTIGATING đến APPROVED. Dashboard xuất JSON đủ 90 cảnh báo. Bản in PDF qua Chrome có 4 trang. Báo cáo hiển thị 1/90 cảnh báo đã duyệt. Các tệp xuất chỉ dùng nội bộ vì gắn MST thật với chứng từ mô phỏng.

## Kiểm thử mã

Bộ README chạy 369 ca, lần đầu 368 đạt và 1 skip. Ca rollback thanh toán chạy lại trên Neo4j riêng đã đạt. Hai kiểm tra JavaScript đạt. Graphify cập nhật thành công. Phần chỉnh sửa gồm kiểm tra MST trước chuẩn hóa, lọc và tra cứu theo yêu cầu, xử lý lệnh MST lỗi, xuất đủ danh sách và phản ánh đúng trạng thái duyệt Ticket.

Chi tiết kiểm tra · Thư mục kết quả nội bộ
