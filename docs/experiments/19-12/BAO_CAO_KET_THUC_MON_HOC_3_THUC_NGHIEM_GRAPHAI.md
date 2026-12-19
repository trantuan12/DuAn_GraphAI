# Đánh giá thực nghiệm hệ thống GraphAI trên dữ liệu hóa đơn Việt Nam

**Ngày thực hiện 19/12/2026**
**Phạm vi** — Đánh giá mô hình và hệ thống hiện có. Không huấn luyện lại, thay đổi ngưỡng hay sửa chức năng ứng dụng.

## Tóm tắt kết quả

Nghiên cứu đánh giá ba câu hỏi. GraphRiskGNN dự đoán đối tác trên hóa đơn công khai Việt Nam tốt đến đâu? Giai đoạn DPO có làm tăng tỷ lệ vượt kiểm tra so với SFT? Khi giữ cố định dữ liệu, việc kết hợp các thành phần có cải thiện khả năng sàng lọc rủi ro?


## 1. Khả năng dự đoán quan hệ của GraphRiskGNN trên hóa đơn công khai

### 1.1. Dữ liệu và phương pháp

Thực nghiệm chạy lại trên hai tệp công khai đã thu thập, gồm 19 và 12 hóa đơn. Đối chiếu mã bên bán, mã bên mua, ngày, số hóa đơn và tổng tiền cho 31 tổ hợp khác nhau. Tập này chỉ có 7 doanh nghiệp và 5 cặp đối tác. Mỗi hóa đơn tạo hai truy vấn, một truy vấn tìm bên bán và một truy vấn tìm bên mua. Đáp án lấy từ thông tin đối tác ghi trên hóa đơn. Không có nhãn chuyên gia về gian lận.


|---|---:|---:|---:|---:|
| GNN, còn cạnh mục tiêu | 62 | 100,00% | 100,00% | 1,0000 |
| Xếp ngẫu nhiên, kỳ vọng lý thuyết | 62 | 14,29% | 42,86% | 0,3704 |
| Tần suất theo vai trò, bỏ quan sát đích | 62 | 30,65% | 77,42% | 0,6220 |
| GNN, ẩn bên bán | 31 | 0,00% | 9,68% | 0,2062 |
| GNN, ẩn bên mua | 31 | 61,29% | 100,00% | 0,8065 |
| **GNN, ẩn quan hệ, gộp hai chiều** | **62** | **30,65%** | **54,84%** | **0,5063** |

### 1.2. Nhận xét

Khi mất cạnh mục tiêu, kết quả chênh lệch lớn theo chiều quan hệ. Mô hình tìm đúng bên mua ở hạng đầu 19/31 lần và bên bán 0/31 lần. MRR gộp thấp hơn đối chứng tần suất 0,1157. Kết quả truy xuất 62/62 khi còn cạnh chỉ xác nhận khả năng đọc quan hệ đã biết. Dữ liệu hiện tại chưa chứng minh GNN vượt phương pháp đơn giản khi dự đoán đối tác chưa biết, cũng chưa cho phép tính F1 phát hiện gian lận thực địa.

## 2. Đánh giá các giai đoạn tinh chỉnh Qwen3.8-27B

### 2.1. Đối chứng đã xác minh


Notebook giới hạn 150 ca đầu mỗi tác vụ. Áp dụng quy tắc này lên bản holdout cục bộ cho 750 mã ca khác nhau. Riêng KG_EXTRACT gồm 100 đoạn tiếng Việt và 50 đoạn tiếng Anh. Không có dự đoán gốc từng ca để kiểm tra sự trùng khớp tuyệt đối giữa bản holdout cục bộ và phiên Colab.

| Tác vụ | Base | SFT | SFT+DPO | Chênh lệch DPO so với SFT |
|---|---:|---:|---:|---:|
| AUDIT_JSON | — | 94,67% | 94,67% | 0,00 điểm % |
| KG_EXTRACT | — | 92,00% | 91,33% | −0,67 điểm % |
| NL2DSL | — | 100,00% | 100,00% | 0,00 điểm % |
| SCHEMA_MAP | — | 96,67% | 96,67% | 0,00 điểm % |
| WEB_CHAT | — | 100,00% | 100,00% | 0,00 điểm % |
| **Trung bình 5 tác vụ** | **—** | **96,67%** | **96,53%** | **−0,13 điểm %** |

Chênh lệch được tính trước khi làm tròn các trung bình. Dấu gạch biểu thị chưa có số liệu. Điểm trung bình là trung bình cộng năm tỷ lệ trong manifest. Sai khác ở KG_EXTRACT tương đương khoảng 1 ca trên 150. Chưa có cơ sở kết luận tác động có ý nghĩa thống kê.

### 2.2. Ý nghĩa và giới hạn

Bộ chấm AUDIT_JSON kiểm tra sự có mặt của các trường bắt buộc. KG_EXTRACT kiểm tra cấu trúc cạnh và trích đoạn, có thể cho qua tập cạnh rỗng. NL2DSL kiểm tra nội dung và một số lệnh bị cấm. SCHEMA_MAP kiểm tra giá trị ánh xạ theo tiêu đề cột. WEB_CHAT kiểm tra độ dài tối thiểu. Các tỷ lệ này đo mức vượt kiểm tra tự động, không thể thay thế độ chính xác nghiệp vụ hoặc F1 trích xuất quan hệ.

Notebook giữ ứng viên SFT+DPO nếu WEB_CHAT và AUDIT_JSON không suy giảm quá 2 điểm phần trăm so với SFT. Vì vậy việc SFT+DPO được chọn phát hành phù hợp với tiêu chí trên dù điểm trung bình giảm nhẹ. Chưa thể định lượng mức cải thiện từ Base lên SFT hoặc từ Base lên bản cuối. Endpoint hiện có chỉ liệt kê graphai-qwen38-27b:latest. Không suy diễn mức tăng từ chênh lệch giữa hai mô hình khác cỡ.

## 3. Đóng góp từng thành phần trong sàng lọc rủi ro

### 3.1. Thiết kế thí nghiệm

Tạo lô mới với seed 75, gồm 431 hóa đơn mô phỏng Việt Nam, 120 nhóm, 60 dương và 60 âm. Mỗi họ có 20 nhóm. Ba họ dương là giao dịch vòng, nhiều công ty chung bên mua có dấu hiệu bất thường, chia nhỏ giao dịch thiếu chứng từ. Ba họ âm là giao dịch định kỳ, nhà phân phối hợp lệ và nhóm công ty cùng hệ thống. Ánh xạ mã doanh nghiệp riêng biệt theo từng nhóm, không có hóa đơn tự mua bán.

Chạy sáu quy tắc R001–R005 và R007 với kho trong bộ nhớ. Chấm GraphRiskGNN bằng checkpoint hiện hành. Sử dụng ngưỡng 87,5 đã cố định trước đợt đo, không điều chỉnh theo seed 75. Đối chứng GNN riêng dùng điểm doanh nghiệp cao nhất và ngưỡng này, vốn được chọn cho nhánh phát hiện bổ sung. Nhánh ứng dụng giữ toàn bộ cảnh báo quy tắc và chỉ bổ sung ứng viên GNN có cấu trúc hợp lệ cùng đường dẫn bằng chứng.

Để đối chứng Qwen, xáo trộn thứ tự nhóm với seed 190012. Chạy 12 lô, mỗi lô 10 nhóm, hai điều kiện trên cùng thứ tự. Yêu cầu mô hình trả 1 nếu cần điều tra, 0 nếu chưa đủ dấu hiệu. Cả hai điều kiện cùng nhận bên bán, bên mua, ngày, số tiền, mã tài khoản trong nhóm và chỉ báo đơn hàng, phiếu nhận. Điều kiện có hỗ trợ nhận thêm mã quy tắc và điểm GNN. Không gửi nhãn, tên họ kịch bản hay định danh gốc. Nhiệt độ 0 và seed suy luận 42. Tổng cộng 24 yêu cầu live, 240 kết quả nhị phân hợp lệ, không cần thử lại. Yêu cầu đầu mất 89,21 giây, trung vị 23 yêu cầu tiếp theo 3,99 giây mỗi lô.

Đây là phép so sánh ở cấp tác vụ. Các nhánh sử dụng biểu diễn dữ liệu theo thiết kế của chúng. Qwen được thấy chỉ báo chứng từ, trong khi GNN dùng đồ thị bên bán, hóa đơn và bên mua. Không quy toàn bộ chênh lệch cho kiến trúc mô hình.

### 3.2. Kết quả trên cùng 120 nhóm

| Cấu hình | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chỉ quy tắc | 49 | 22 | 11 | 38 | 69,01% | 81,67% | 0,7481 |
| Chỉ GNN, ngưỡng 87,5 | 28 | 0 | 32 | 60 | 100,00% | 46,67% | 0,6364 |
| Qwen đọc hóa đơn trực tiếp | 50 | 0 | 10 | 60 | 100,00% | 83,33% | **0,9091** |
| Quy tắc + GNN theo luồng sàng lọc | 58 | 22 | 2 | 38 | 72,50% | **96,67%** | 0,8286 |
| Qwen đọc hóa đơn kèm mã quy tắc và điểm GNN | 38 | 14 | 22 | 46 | 73,08% | 63,33% | 0,6786 |
| Mô phỏng chỉ giữ cảnh báo được Qwen có hỗ trợ đồng ý | 38 | 12 | 22 | 48 | 76,00% | 63,33% | 0,6909 |

TP là số nhóm dương phát hiện đúng, FP là nhóm âm bị gắn cờ, FN là nhóm dương bị bỏ sót và TN là nhóm âm được loại đúng. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Mỗi nhóm chỉ được tính một lần. Hai dòng cuối là thí nghiệm đối chứng. Ứng dụng đang dùng Qwen để giải trình và khuyến nghị, không tự động loại hồ sơ khi Qwen bất đồng.

### 3.3. Phân tích đóng góp

**GNN giúp giảm bỏ sót.** Khi thêm GNN vào quy tắc, hệ thống thu hồi 9/11 nhóm bị bỏ sót, không tăng FP trên lô này. Recall tăng 15 điểm phần trăm và F1 tăng khoảng 0,0805 theo số đếm chưa làm tròn. Hai nhóm còn sót thuộc họ nhiều công ty chung bên mua.

**Qwen có F1 cao nhất khi đọc trực tiếp hóa đơn.** Mô hình bỏ sót 10/20 nhóm dương có nhiều công ty chung bên mua, nhưng nhận đủ 20/20 chu trình và 20/20 nhóm chia nhỏ. Kết quả này chỉ áp dụng cho bộ sinh và mẫu nhắc đã dùng.

**Đưa thêm tín hiệu mô hình vào lời nhắc không bảo đảm cải thiện.** So với Qwen đọc trực tiếp, Qwen có hỗ trợ sửa đúng 8 nhóm nhưng chuyển 34 nhóm đang đúng thành sai. Khả năng phát hiện chia nhỏ giảm từ 20/20 xuống 6/20. Nếu dùng Qwen có hỗ trợ để phủ quyết cảnh báo, hệ thống bỏ được 10 cảnh báo nhầm nhưng mất thêm 20 nhóm dương. Không có cơ sở kết luận phối hợp cả ba thành phần luôn vượt từng thành phần riêng lẻ.

## 4. Đối chiếu với vận hành Dashboard đã kiểm thử

Ở phép đo live trước đó trên seed 74, Neo4j nhận 430 hóa đơn và Dashboard phát hiện 48/60 nhóm dương khi tắt GNN, 57/60 khi bật GNN. Có 11 thay đổi trong 23 suất ưu tiên, trong khi hai bên đều chọn đúng 23/23. Hai hồ sơ được đối chiếu có cùng quyết định CRO trước và sau khi bật GNN. Kết quả này minh họa sự khác biệt giữa phát hiện, xếp ưu tiên và thẩm định. Không gộp chỉ số seed 74 với seed 75 vì cách nạp dữ liệu và bộ quy tắc khác nhau.

## 5. Kết luận có thể sử dụng trong báo cáo môn học

Trong phạm vi thử nghiệm, đóng góp rõ nhất của GraphRiskGNN là nâng độ bao phủ của bộ sàng lọc quy tắc. Trên 120 nhóm mô phỏng mới, hệ thống phát hiện thêm 9 nhóm có rủi ro, tăng Recall từ 81,67% lên 96,67% với cùng số cảnh báo nhầm. Qwen đạt F1 cao nhất khi đọc trực tiếp hóa đơn, nhưng giảm hiệu quả trong cấu hình nhận thêm tín hiệu định lượng. Vì vậy, bằng chứng hiện có ủng hộ cách phân vai giữa sàng lọc, giải trình và phê duyệt có giám sát. Dữ liệu công khai còn nhỏ và thiếu nhãn gian lận độc lập. Kết quả hiện chưa đủ để khẳng định hiệu quả trên quần thể doanh nghiệp Việt Nam hoặc mức đóng góp của toàn bộ quá trình tinh chỉnh so với Qwen Base.

## Phụ lục nguồn và tái lập

- Dữ liệu đối tác công khai lấy từ DU LIEU KIEM TRA/16-12/viet-nam/hoa-don-viet-nam.csv và DU LIEU KIEM TRA/16-12/test-phat-hien-vn/01-hoa-don-cong-khai.csv. Bộ chấm là hàm run_g04_g06_partner_audit trong run_m1_gnn.py và vn_eval_gnn_rules.py.
- Đối chiếu Checkpoint 5 trong Tang_3_Multi_Agent/train_model/GraphAI_Qwen3_8_27B_ColabPro_A100_FineTune.ipynb với bản phát hành Hugging Face. Những điểm SFT/DPO là số liệu lưu trữ. Không có điểm Base cùng điều kiện.
- Thư mục DU LIEU KIEM TRA/19-12/final-eval chứa metrics.csv, predictions.csv, families.csv, partner_baselines.csv, qwen_stages.csv và verification.json. Tệp score.py tính lại chỉ số từ dự đoán đã lưu mà không gọi mạng.
- Báo cáo đối chiếu live là GNN_NEO4J_QWEN_LIVE_2026-12-19.md.
