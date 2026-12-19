# GraphAI trên dữ liệu Việt Nam

## 1. Mô hình đã học từ đâu?
GraphRiskGNN được huấn luyện bằng các nguồn quốc tế. Qwen3.8-27B v4 có dữ liệu tài chính và pháp luật Việt Nam trong gói tinh chỉnh. Hai mô hình chưa có phép đo độc lập về khả năng phát hiện vi phạm trên hóa đơn Việt Nam đã được chuyên gia xác nhận.
### GraphRiskGNN  |  4.120 tác vụ từ 836 đồ thị con
|Nguồn|Tác vụ|Vai trò trong dự án|
|---|---|---|
|ICIJ Offshore Leaks|1.693|Liên kết pháp nhân, địa chỉ và trung gian|
|HMRC, Anh, tháng 8/2026|447|Chi tiêu công trên 25.000 bảng Anh|
|Elliptic Bitcoin|1.980|Đồ thị giao dịch có nhãn hợp lệ và bất hợp pháp|
|OpenSanctions|Bổ trợ|Đối chiếu tên để tạo tín hiệu cho nhãn|
Trong 4.120 tác vụ, 2.897 dùng để học, 568 để xác thực và 655 để kiểm thử. Chưa thấy tập hóa đơn Việt Nam riêng trong nhật ký huấn luyện. ICIJ có phạm vi quốc tế. Quan hệ trung gian được ánh xạ sang USES_BANK cho mô hình, chưa xác nhận có chung tài khoản thật.
### Qwen  |  Phân loại theo trường nguồn của từng mẫu SFT
|Nhóm nhận diện được|Số mẫu|Căn cứ phân loại|
|---|---|---|
|Tài chính Việt Nam|1.996|Báo cáo CafeF và bộ hỏi đáp báo cáo tài chính|
|Pháp luật, nghiệp vụ Việt Nam|1.405|Zalo Legal, kho pháp luật và dữ liệu nội bộ|
|Tiếng Việt khác|1.298|UIT-ViQuAD, Aya tiếng Việt và BKAI RAG|
|Nguồn khác hoặc chưa phân loại|15.034|Gồm FinRED, Text2Cypher, TAT-QA, CUAD…|
Có 4.699/19.733 mẫu (23,81%) gắn với Việt Nam hoặc tiếng Việt, trong đó 1.996 mẫu (10,12%) thuộc tài chính Việt Nam. Đây là thống kê gói SFT của dự án. Ngôn ngữ câu hỏi không xác định quốc gia của giao dịch. Chưa có căn cứ phân loại toàn bộ dữ liệu tiền huấn luyện mô hình gốc.
Gói DPO có 1.562/5.438 cặp nền và 123/763 cặp kiểm soát trích xuất thuộc nhóm Việt Nam hoặc tiếng Việt. Quy trình còn chọn và bổ sung cặp sau SFT nên chưa xác định được tỷ lệ thực dùng sau ghép.
---
# Hóa đơn và truy vấn đồ thị
## 2. Kiểm tra trên chứng từ công khai
Bộ nhập CSV chuẩn hóa thành công 19 hóa đơn điện, nước và 12 hóa đơn dịch vụ từ hai hồ sơ công khai tại Ninh Bình. Tổng cộng 31 hóa đơn, 8.853.357.618 đồng, 7 doanh nghiệp và 5 cặp bên bán – bên mua. Dữ liệu thử đã trích sẵn từ PDF. Phép thử không đánh giá OCR.
### Truy xuất bằng GraphRiskGNN  |  151.684 tham số
|Bài toán|Đứng đầu|MRR|
|---|---|---|
|Từ hóa đơn tìm bên bán, giữ cạnh|31/31|1,0000|
|Từ hóa đơn tìm bên mua, giữ cạnh|31/31|1,0000|
|Từ hóa đơn tìm bên bán, che cạnh|0/31|0,2062|
|Từ hóa đơn tìm bên mua, che cạnh|19/31|0,8065|
|Hai bước qua hóa đơn, giữ cạnh|10/10|1,0000|
Mỗi lượt che đúng một cạnh trước khi tạo đặc trưng, giữ nguyên các nút. MRR là trung bình nghịch đảo thứ hạng, lấy hạng trung bình khi hòa. Với 7 truy vấn hai bước, chấm 10 đáp án sau khi lọc các đáp án đúng khác. Kết quả khi giữ cạnh chỉ cho thấy khả năng truy xuất thông tin đã có.
Khi che cạnh, mô hình đứng đầu 19/62 lượt (30,65%), MRR chung 0,5063. Chọn cố định doanh nghiệp xuất hiện nhiều nhất theo từng vai trò trên chính tập này cho 28/62. Đây là mốc mô tả mức tập trung dữ liệu, có sử dụng đáp án toàn tập. Chưa nên tự động điền đối tác thiếu bằng dự đoán GNN.
### Kiểm tra chức năng của ứng dụng
Bộ quy tắc chạy trên từng nguồn CSV không phát sinh cảnh báo R001, R002 hay R003. Chỉ mục thuế tìm lại 22.090/22.090 MST phân biệt trong 26.173 dòng cục bộ, khớp 10/10 MST tham chiếu và không khớp 7 MST của bộ hóa đơn. Đây là kiểm tra tính nhất quán nội bộ, không xác nhận tình trạng thuế hiện tại.
### Giới hạn của dữ liệu thật
Hai nguồn có số đối tác nhỏ và giao dịch lặp lại. Không có nhãn vi phạm độc lập cho 31 hóa đơn. Vì vậy không tính ROC-AUC, Precision hay Recall phát hiện gian lận trên các chứng từ này. Không có cảnh báo chưa đủ để kết luận giao dịch an toàn.
---
# Thử nghiệm phân biệt bất thường
## 3. Tách riêng dữ liệu mô phỏng tại Việt Nam
Dùng 260 hóa đơn mô phỏng trích từ bộ GraphAI Vietnam Demo 5000. Mỗi quy tắc có 10 nhóm dương và 10 nhóm đối chứng. 80 nhóm được chạy tách biệt trong bộ nhớ, không ghi Neo4j. Không dùng mã tình huống hoặc đáp án làm thuộc tính đầu vào GNN.
### So sánh trên cùng nhóm kiểm thử
|Tình huống|Luật đúng|GNN bắt đúng|GNN báo nhầm|
|---|---|---|---|
|R001 · Chu trình hóa đơn|20/20|10/10|10/10|
|R002 · Dùng chung tài khoản|20/20|10/10|10/10|
|R003 · Chia nhỏ hóa đơn|20/20|0/10|0/10|
|R005 · Trùng nội dung|20/20|0/10|0/10|
|Tổng cộng|80/80|20/40|20/40|
Cột “Luật đúng” tính cả hai lớp. Hai cột GNN lần lượt đếm số nhóm dương được gắn cờ và số nhóm âm bị gắn cờ. GNN và quy tắc được chấm riêng, không cộng tín hiệu hai nhánh thành kết quả chung.
### Bộ quy tắc
Bốn bộ dò của dự án phát hiện 40 nhóm đúng loại, không báo nhầm trong 40 nhóm đối chứng. Precision, Recall và F1 đều đạt 1,00 trên các tình huống cài sẵn. Kết quả này xác nhận logic của bộ dò trên các mẫu đã thiết kế theo luật.
### Thử dùng điểm GNN để sàng lọc nhóm
Đồ thị gồm doanh nghiệp, hóa đơn, tài khoản và các quan hệ phát hành, nhận hóa đơn, dùng tài khoản. Điểm nhóm bằng điểm rủi ro doanh nghiệp cao nhất. Ngưỡng thử cố định 0,50. Đây là phép thử bổ sung của báo cáo, không phải bộ chấm tích hợp trên Dashboard.
Trong 80 nhóm có 20 dương đúng, 20 dương sai, 20 âm đúng và 20 trường hợp bỏ sót. ROC-AUC đạt 0,4063, Average Precision đạt 0,5000. Precision, Recall và F1 đều bằng 0,50. Mô hình gắn cờ cả hai lớp ở R001 và R002, bỏ qua cả hai lớp ở R003 và R005.
Kết quả gợi ý điểm lớn nhất của nút chưa thích hợp để thay thế luật cấp nhóm. Nhãn thiết kế cho luật, cấu trúc lặp và việc thiếu chi tiết mặt hàng trong đồ thị GNN đều hạn chế khả năng so sánh. Không đối chiếu trực tiếp AUC này với AUC cấp nút trên dữ liệu quốc tế.
---
# Qwen3.8-27B trên ngữ liệu Việt Nam
## 4. Kết quả 63 lượt gọi trực tiếp
Máy chủ Modal trả về tên graphai-qwen38-27b cho cả 63 lượt. Gọi một lần mỗi mẫu, nhiệt độ 0, ngữ cảnh 8.192 token, giới hạn sinh 1.200 token. Không dùng bước sửa JSON, thử lại hay giải trình dự phòng của Dashboard. Không gửi dữ liệu hóa đơn riêng tư.
### Các tác vụ và kết quả quan sát
|Nhiệm vụ|Kết quả|Đơn vị và điều kiện chấm|
|---|---|---|
|Thẩm định tài chính|20/21 · 95,24%|Đúng lớp, tính JSON sai là trượt|
|Ánh xạ bảng CafeF|10/10|Tất cả là bảng cần để trống trường|
|Ánh xạ tiêu đề bổ sung|5/5|41/41 trường đúng, không có dòng dữ liệu|
|Truy vấn tiếng Việt|4/5|Đúng cấu trúc DSL sau chuẩn hóa tên biến|
|Hỏi đáp pháp luật|10/10 khớp mã|F1 từ trung bình 0,7741|
|Trích xuất quan hệ|F1 = 0,0000|12 đoạn CafeF, nhãn cần thẩm định lại|
### Thẩm định và truy vấn
Đúng 11/12 REVIEW, 4/4 HOLD và 5/5 ESCALATE. Một phản hồi không đọc được theo JSON. Trích dẫn có 90 mã đúng, 0 thừa và 5 thiếu, F1 đạt 0,9730. Hồ sơ đầu vào đã có điểm rủi ro. Tác vụ đánh giá khả năng chọn phương án theo ngữ cảnh, không đo phát hiện gian lận từ chứng từ thô.
Bài thử bổ sung dùng 2 bộ tiêu đề thật, 3 biến thể tiếng Việt và 5 câu hỏi tự soạn. Một truy vấn thiếu dấu ngoặc kép quanh mã giả VNTESTA. Với hỏi đáp, chỉ kiểm tra sự xuất hiện của mã văn bản kèm điều và độ trùng từ với đáp án. Chưa kiểm chứng độc lập nội dung pháp lý.
### Vì sao chưa thể dùng F1 trích xuất làm kết luận cuối?
Chấm thực thể theo loại và tên sau chuẩn hóa chữ hoa, khoảng trắng. Chấm quan hệ theo hai đầu mút có hướng và loại cạnh. Tám cạnh tham chiếu còn bảy bộ ba sau loại trùng. Cả 7 cạnh dự đoán có trích đoạn nguyên văn nhưng không cạnh nào khớp hoàn toàn 7 bộ ba chuẩn phân biệt. F1 thực thể là 0,2632. Mô hình trả rỗng đúng 5/6 đoạn âm. Một đoạn về chuẩn mực kế toán lại sinh quan hệ hợp đồng. Ở chiều ngược lại, đáp án cũng gán tiêu đề báo cáo thành tên công ty và gán quan hệ sở hữu cho một quỹ kế toán. Cần gán nhãn lại trước khi suy rộng kết quả.
---
# Phương pháp và nguồn đối chiếu
## 5. Cách chọn mẫu và giới hạn
Từ 1.250 mẫu giữ lại, nhận diện 294 mẫu có nguồn Việt Nam hoặc tiếng Việt. Chọn toàn bộ 21 hồ sơ tài chính và 10 bảng CafeF, lấy thêm 6 đoạn có cạnh và 6 đoạn không cạnh theo nhãn, 10 câu Zalo Legal sau khi xáo trộn với seed 42. Mười phép thử tiêu đề và DSL được bổ sung riêng.
Không phát hiện trùng nguyên văn lời nhắc của 53 mẫu với tập SFT, hoặc trùng cặp nguồn và mã bản ghi với SFT và hai tệp DPO kiểm tra được. Hai bảng có chung mã ca nhưng khác lời nhắc và cùng đáp án. Kết quả không loại trừ trùng ngữ nghĩa hoặc việc đã sử dụng lại tập giữ lại trong các đợt trước.
Độ trễ đầu hai đợt gọi là 96,31 và 98,98 giây, có thời gian nạp mô hình. Trung vị 9 yêu cầu ánh xạ CafeF kế tiếp là 4,52 giây. Trung vị thẩm định 12,03 giây, trích xuất 5,45 giây, hỏi đáp 8,23 giây. Đây là thời gian phía máy khách, có thể bao gồm chờ máy chủ và mạng.
### Nguồn đã kiểm tra ngày 18/12/2026
Các liên kết dưới đây mở nguồn công khai. Thống kê số mẫu lấy từ tệp dự án đã lưu. Hai hồ sơ Ninh Bình được kiểm tra truy cập, chưa kiểm toán lại từng dòng CSV với ảnh gốc.
[1. ICIJ • Offshore Leaks Database](https://offshoreleaks.icij.org/pages/database)

[2. GOV.UK • HMRC Spending over £25,000, August 2026](https://www.gov.uk/government/publications/hmrc-spending-over-25000-august-2026)

[3. Hugging Face • yhoma / Elliptic Bitcoin Dataset](https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset)

[4. OpenSanctions • Default dataset](https://www.opensanctions.org/datasets/default/)

[5. GitHub • Kho báo cáo tài chính Việt Nam, nguồn trung gian của các mẫu CafeF](https://github.com/anhduc1234567/Djago-system-for-FinQA-VietNamese-financial-reports-)

[6. Hugging Face • Financial Statement QA Dataset](https://huggingface.co/datasets/phuongkhanh123/Financial_Statement_QA_Dataset)

[7. Hugging Face • GreenNode / Zalo AI Legal Text Retrieval VN](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn)

[8. Hugging Face • UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0)

[9. Hugging Face • FinGPT / FinRED](https://huggingface.co/datasets/FinGPT/fingpt-finred)

[10. Hugging Face • Neo4j / Text2Cypher 2025v1](https://huggingface.co/datasets/neo4j/text2cypher-2025v1)


### Kết luận
Ưu tiên dùng quy tắc để sàng lọc các mẫu đã định nghĩa, GNN hỗ trợ truy vấn khi có đủ liên kết, Qwen hỗ trợ giải trình có người duyệt. Để đo hiệu quả thực tế cần tập hóa đơn Việt Nam được gán nhãn độc lập, tách doanh nghiệp theo thời gian và khóa ngưỡng trước khi chấm.
