# Báo cáo GraphAI — Thu thập công bố rủi ro về thuế và tra cứu mã số thuế trong Copilot

**Ngày lập báo cáo** 16/12/2026, giờ Việt Nam
**Dự án** GraphAI tại `./`
**Phạm vi** Dữ liệu công khai của Cục Thuế được thu thập ngày 15/12/2026 và chức năng tra cứu MST được tích hợp, kiểm thử ngày 16/12/2026.

## 1. Kết quả bàn giao

| Hạng mục | Kết quả |
| --- | --- |
| CSV doanh nghiệp từ công bố rủi ro về thuế | **26.173 dòng doanh nghiệp–công bố**, **22.090 MST duy nhất**, có dữ liệu ở **32 địa phương** |
| Độ phủ chỉ mục của Cục Thuế | 34 mục địa phương, 32 mục có bảng, 2 mục đang cập nhật. Đã ghi nhận 278 trang, 2.605 dòng và 2.601 mục công bố duy nhất |
| Tệp công bố | **2.529/2.592 URL được chọn đã tải** (97,57%), tương ứng **2.499 tệp có nội dung khác nhau**. Còn **63 URL lỗi** |
| Tra cứu trong GraphAI | Copilot gọi trực tiếp **VietQR v2 của Casso** và trả tên đăng ký, địa chỉ, trạng thái khi nguồn có dữ liệu. Đã xác minh bằng API thật qua backend Dashboard đang chạy |
| Nhập dữ liệu vào Neo4j | CSV được lưu local để kiểm tra và sử dụng về sau. Chưa ghi bộ CSV này vào Neo4j |

## 2. Bộ dữ liệu công bố của Cục Thuế

### 2.1. Nguồn và phạm vi

Nguồn gốc là chuyên mục công bố doanh nghiệp có rủi ro về thuế, gồm trang danh sách theo địa phương, quyết định và phụ lục do cơ quan thuế đăng. Khoảng ngày quyết định đọc được là **12/06/2014–30/11/2026**. Cột địa phương phản ánh mục trên cổng tại thời điểm thu thập, còn cơ quan ban hành giữ theo văn bản gốc. [Chuyên mục của Cục Thuế](https://www.gdt.gov.vn/wps/portal/home/dnrrvt)

Cụm “32 tỉnh thành” trong yêu cầu tương ứng với 32 mục có bảng công bố khi thu thập. **Lai Châu và Lạng Sơn** hiển thị “Nội dung đang được cập nhật”. Trạng thái `complete` trong bảng độ phủ nói về việc đọc chỉ mục địa phương. Vẫn có tệp đính kèm lỗi ở một số địa phương mang trạng thái này. Bảng độ phủ

### 2.2. Các bước xử lý

1. Đọc danh sách phân trang và ghi lại ngày, số quyết định, cơ quan, tiêu đề và URL từ cổng. Chỉ mục giữ bốn dòng lặp để có thể đối chiếu trang nguồn.
2. Chọn các URL tài liệu từ chỉ mục, tải theo đợt, ghi trạng thái và dấu kiểm SHA-256. Những URL còn lỗi được giữ trong danh sách riêng cùng mã công bố và thông báo lỗi. Tệp gốc còn trên đĩa.
3. Giải nén tài liệu trong ZIP/RAR khi đọc được. Đọc bảng tính và tài liệu Word, tách chữ có sẵn trong PDF, dùng OCR tiếng Việt khi cần. Ghép tên và MST theo bảng hoặc vị trí trong văn bản. Giữ tham chiếu đến tệp, thành viên nén và trang hoặc dòng nguồn.
4. Gom kết quả vào một CSV. Giữ một MST ở nhiều dòng khi nó xuất hiện trong nhiều công bố. Những trường hợp đọc bằng OCR hoặc ghép cột cần đối chiếu được gắn cờ. Có 12 dòng từ Gia Lai, Tuyên Quang và Điện Biên đã đối chiếu trực tiếp bằng mắt.

Các tệp xử lý được lưu tại crawl_gdt.py, unpack_public_lists.py, ocr-pdfs.sh, extract_enterprises.py và finalize.py.

### 2.3. Thư mục và tệp bàn giao

Bộ CSV chính nằm trong `./DU LIEU KIEM TRA/15-12/gdt-rui-ro-thue/`.

| Tệp | Nội dung |
| --- | --- |
| doanh_nghiep_gdt.csv | CSV doanh nghiệp đã gộp, có MST, tên, địa phương, thông tin công bố, nguồn và cờ rà soát |
| van_ban_gdt.csv | Chỉ mục dòng công bố lấy từ cổng, dùng để truy về quyết định và phụ lục |
| tep_nguon.csv | URL, trạng thái tải, định dạng, SHA-256 và đường dẫn local của tệp |
| tep_con_thieu.csv | Danh sách đầy đủ 63 URL còn lỗi, kèm tên tệp, địa phương, quyết định, URL và lỗi cụ thể |
| tong_hop_theo_dia_phuong.csv | Số công bố, lượt ghi nhận doanh nghiệp, MST duy nhất và tình trạng tải cho từng địa phương |
| van_ban_can_ra_soat.csv | 1.251 mục chưa ghép tự động được tên doanh nghiệp và MST theo tiêu chí hiện tại |
| summary.json, ket_qua_tai.json | Thống kê trích xuất và trạng thái tải cuối |
| archive_report.json, visual_verification.json | Kết quả thử giải nén và danh sách dòng xác minh bằng mắt |

Bản gốc tải về nằm trong `documents/`, nội dung trích từ tệp nén và dữ liệu trung gian nằm trong `embedded/` và `text/` dưới cùng thư mục. Thư mục `gdt_dnrrvt/` bên cạnh là lần chạy đầu với chỉ mục và cách chọn URL khác. Lần đó ghi nhận 54 PDF scan, 3.337 phản hồi bị từ chối và CSV doanh nghiệp chỉ có tiêu đề cột. Số liệu của lần chạy đầu được lưu riêng. Tổng kết lần chạy đầu

### 2.4. Tệp còn thiếu và chất lượng dữ liệu

| Địa phương | URL còn lỗi |
| --- | ---: |
| Đồng Tháp | 41 |
| Hồ Chí Minh | 9 |
| Vĩnh Long | 7 |
| Bắc Ninh | 4 |
| Cần Thơ | 2 |
| **Tổng** | **63** |

Các con số **882 chưa tải và 70 lỗi** trong yêu cầu trước là mốc theo dõi giữa chừng. Chỉ mục cuối của các URL được chọn ghi 2.529 `downloaded` và 63 `failed`, không còn dòng `not_attempted`. Thống kê trên mô tả tập URL được chọn trong lần thu thập. Nhật ký tải cuối

Đọc lại CSV bằng trình phân tích CSV xác nhận 26.173 dòng, 22.090 MST duy nhất, 32 địa phương và mọi MST đúng mẫu 10 chữ số hoặc 10-3. Kiểm tra này xác nhận cấu trúc, còn việc ghép đúng tên với MST cần đối chiếu nguồn. Có **7.648 dòng** mang cờ `review_against_original`, **11 tệp RAR** cần xem thủ công và **57 phụ lục giao dịch** được bỏ qua ở bước trích doanh nghiệp. Khi mở Excel, nhập `tax_id` dưới dạng văn bản để giữ số 0 đầu. Hướng dẫn bộ dữ liệu

Mỗi dòng là một lần doanh nghiệp được ghi nhận trong công bố lịch sử. Bộ dữ liệu có cả thông báo điều chỉnh hoặc đưa ra khỏi danh sách. Cần đọc quyết định gốc và diễn biến sau đó trước khi kết luận về rủi ro hiện tại.

SHA-256 của CSV doanh nghiệp tại thời điểm lập báo cáo:

## 3. Tra cứu mã số thuế trực tiếp trong Copilot

### 3.1. Chọn nguồn tra cứu

MaSoThue trả **HTTP 403** khi máy chạy GraphAI gọi trực tiếp trang tra cứu. Dashboard giữ liên kết MaSoThue để người dùng có thể mở trong trình duyệt. GraphAI dùng API công khai **VietQR v2 của Casso** cho lượt tra cứu trực tiếp, tại `GET https://api.vietqr.io/v2/business/{taxCode}`. Endpoint đã thử hoạt động với dữ liệu thật và không yêu cầu API key. API có giới hạn lượt gọi và Casso đã giới thiệu Open Platform làm phiên bản kế tiếp. [MaSoThue](https://masothue.com/) · [Tài liệu VietQR](https://www.vietqr.io/tra-cuu-mst)

### 3.2. Luồng thực thi

1. Tại [Dashboard GraphAI](http://localhost:8080), mở Copilot và nhập `Tra cứu MST [mã đã ẩn]` hoặc `Tra cứu mã số thuế [mã đã ẩn]`. Lệnh tiếp nhận dạng doanh nghiệp 10 chữ số và chi nhánh 10-3. Mã sai định dạng trả hướng dẫn nhập.
2. Dashboard nhận lệnh qua `POST /api/workflow/investigate`. Nhánh tra cứu chạy trước bước thu thập ngữ cảnh đồ thị và gọi mô hình. Yêu cầu gửi ra nguồn tra cứu chỉ chứa MST.
3. Bộ kết nối VietQR đọc mã phản hồi và kiểm tra MST trả về khớp MST được hỏi. Khi có dữ liệu, Copilot hiển thị tên đăng ký, địa chỉ, trạng thái có thể xác định và nguồn. Trường hợp không tìm thấy, trạng thái chưa xác định và lỗi truy cập được thông báo riêng.
4. Nếu triển khai đã cấu hình `GRAPHAI_REGISTRY_API_URL`, Copilot dùng API HTTPS đã cấu hình. Thiết lập token tùy chọn bằng `GRAPHAI_REGISTRY_API_TOKEN`. API mặc định chỉ áp dụng cho lệnh tra cứu tường minh trong Copilot.

Luồng tra cứu dùng để xem thông tin đăng ký doanh nghiệp. CSV công bố thuế dùng để tìm và truy vết công bố lịch sử. Trạng thái “Đang hoạt động” từ VietQR không xác nhận doanh nghiệp đã được đưa ra khỏi một danh sách rủi ro.

### 3.3. Các tệp GraphAI đã chỉnh cho chức năng này

| Tệp | Thay đổi |
| --- | --- |
| Tang_3_Multi_Agent/inspector.py | Thêm bộ kết nối VietQR, ánh xạ phản hồi về dạng dữ liệu tra cứu của GraphAI và xử lý phản hồi thiếu hoặc sai định dạng |
| Tang_4_Dashboard/server.py | Thêm nhánh nhận lệnh MST trong endpoint điều tra hiện có, chọn nguồn tra cứu và định dạng kết quả |
| Tang_4_Dashboard/static/js/app.js | Hiển thị kết quả tra cứu với nội dung đã escape và liên kết phụ tới MaSoThue |
| Tang_4_Dashboard/test_server.py | Thêm ca cho API cấu hình riêng, ánh xạ VietQR, MST sai định dạng, không tìm thấy, phản hồi lệch MST và timeout |
| README.md | Hướng dẫn lệnh tra cứu, nguồn mặc định và biến môi trường cho API thay thế |

### 3.4. Kiểm thử ngày 16/12/2026

| MST | Kết quả từ API thật qua luồng Copilot |
| --- | --- |
| `[mã đã ẩn]` | **Công ty Cổ phần FPT**. Địa chỉ số 10 phố Phạm Văn Bạch, phường Cầu Giấy, TP Hà Nội. Trạng thái **Đang hoạt động**. Đã kiểm tra lại qua Dashboard chạy tại cổng 8080 |
| `[đã ẩn mã]` | **Công ty TNHH Casso**. Nguồn trả địa chỉ đăng ký và trạng thái **Đang hoạt động** |
| `[mã đã ẩn]` | Trả thông báo **không tìm thấy mã số thuế** |

Bộ Python Dashboard có **20 đạt, 0 lỗi, 0 skip**. Cả kiểm tra cú pháp JavaScript và smoke test giao diện đều đạt. Graphify đã cập nhật thành công sau khi chỉnh mã và chạy kiểm thử. Kết quả dữ liệu thật được kiểm tra qua endpoint Copilot. Mã chi nhánh được kiểm tra đường đi của định dạng bằng phản hồi giả lập, chưa có ca VietQR thật cho mã chi nhánh trong đợt này.

## 4. Trạng thái bàn giao

Báo cáo lấy số liệu từ hiện vật trên đĩa và kế thừa kết quả kiểm thử chức năng đã chạy. Lượt lập báo cáo không tải lại tệp công bố, không sửa CSV và không cập nhật mã ứng dụng. Hai mục địa phương đang cập nhật, 63 URL tải lỗi và các mục cần rà soát vẫn được lưu để có thể tiếp tục đối chiếu sau này.
