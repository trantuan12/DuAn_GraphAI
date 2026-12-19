# Báo Cáo Nâng Cấp Mạnh AUC-ROC Phát Hiện Doanh Nghiệp & Hóa Đơn Rủi Ro (Graph-Tabular GBDT Ensemble + FinHRM-GNN v2)

- **Ngày lập báo cáo:** `2026-11-28` (`28/11/2026`, múi giờ `Asia/Saigon`)
- **Dự án:** Hệ thống Kiểm toán Đồ thị Tri thức Hóa đơn & Dòng tiền **GraphAI**
- **Phạm vi nâng cấp:** Tầng 3 (risk_features.py, gnn_hrm.py, risk_scorer.py, train_gnn_hrm.py, train_risk_ensemble.py), Tầng 4 (server.py, index.html, app.js), Bộ kiểm thử hồi quy (test_risk_ensemble_model.py) và Chỉ mục `graphify-out/`
- **Nguồn số liệu thực nghiệm:** risk_auc_benchmark_results.json, finhrm_gnn_v2_ablation_results.json, finhrm_gnn_ablation_results.json
- **Nguyên tắc kiểm định & an toàn:** `0%` dữ liệu giả lập (`synthetic_records = 0`), `0%` rò rỉ nhãn (`FORBIDDEN_FEATURE_KEYS`), trọng số lưu thuần bản địa không dùng `pickle`, mọi điểm AI/ML chỉ là chỉ báo sàng lọc hỗ trợ kiểm toán viên (không phải kết luận pháp lý).

---

## 1. Chẩn Đoán Nguyên Nhân Gốc Rễ Khiến `FinHRM-GNN v1` Đạt `AUC-ROC = 0.7569`

Trước khi nâng cấp, đo kiểm định trực tiếp theo từng tập dữ liệu thật trên bản trọng số sao lưu `finhrm_gnn_best.v1_backup.pt` (`1,823,819 bytes`, `447,799` tham số) cho thấy:
- **Tổng thể Held-Out Test (`v1`):** `Node Risk AUC-ROC = 0.7569`, `Macro-F1 = 0.6753`.
- **Chi tiết từng nguồn thật:** `ICIJ Offshore Leaks` (`n=791`, `52.5%` dương) = `0.7411` | `UK HMRC` (`n=61`, `8.2%` dương) = `0.5679` | `Elliptic Bitcoin AML` (`n=634`, `30.6%` dương) = `0.7085`.

Bốn nguyên nhân kỹ thuật trực tiếp đã được xác định trong mã nguồn v1:
1. **Lỗi giảm trừ nhầm (`False Escrow Discount`) trong `gnn_hrm.py`:** `global_po_discount = 0.20` tự động giảm rủi ro cho *tất cả* nút trong cụm mỗi khi có ít nhất 1 hóa đơn gắn PO+GRN (làm sót các nhà cung cấp không có PO trong cùng cụm HMRC), và nhánh `len(comps) >= 5` vô tình giảm điểm cho các đầu mối trung gian vỏ bọc ngoài khơi ICIJ chưa xác minh tên cổng thanh toán/kho bạc.
2. **Thiếu hụt nghiêm trọng đặc trưng đồ thị & kế toán (`NODE_FEAT_DIM = 24`):** Phiên bản cũ gộp chung mọi quan hệ vào `in_deg`/`out_deg`, chỉ đếm `po_cov_edges` ở 1-hop quanh `Invoice` (khiến mọi nút `Company` trong HMRC có `po_cov = 0`), hoàn toàn thiếu độ phủ `PO/GRN/Settle` 2-hop, `has_address`, độ chụm chia sẻ theo từng loại hub (`BankAccount`, `Address`, `Person`, `Sector`), tỷ lệ chuyển tiền tiếp `pass_through_ratio`, HHI tập trung đối tác, chu kỳ thương mại 2–4 bước, `PageRank`/`HITS` và thống kê lân cận 1-hop/2-hop.
3. **Nhiễu neo truy vấn trong `node_risk_head` & thiếu tối ưu cặp AUC:** `z_l` xuất phát từ NBFNet bị điều kiện hóa bởi neo truy vấn ngẫu nhiên, còn hàm mất mát chỉ dùng BCE đơn lẻ.
4. **Chưa có mô hình GBDT chuyên biệt và chưa chấm rủi ro cấp `Invoice`:** `Invoice` không được giám sát trong GNN (`AUC = 0.3933` khi đo lại trên hóa đơn).

---

## 2. Kiến Trúc Giải Pháp Đã Triển Khai

1. **Bộ trích xuất `106` đặc trưng Đồ thị – Tài chính phổ quát sạch nhãn (risk_features.py):**
   - Gỡ bỏ hoàn toàn các khóa cấm (`risk_label`, `ground_truth`, `fraud_label`, `cheat_type`, `status`, `struck_off_date`, `inactivation_date`, `dorm_date`, `sanctioned`) trước khi đọc bất kỳ thuộc tính nút/cạnh nào.
   - Gồm 7 nhóm đặc trưng chuẩn: nhãn thực thể (13), bậc có hướng theo từng quan hệ `ISSUED`/`RECEIVED_BY`/`USES_BANK`/`REGISTERED_AT`/`DIRECTS`/`SETTLES`/`REFERENCES_PO`/`FULFILLS`/`OPERATES_IN`/`OTHER_REL` + tổng hợp (24), fanout đầu mối dùng chung theo từng loại & liên kết 2-hop (10), đối chiếu 3 bên `PO/GRN/Settle` 2-hop & nhận diện cổng thanh toán xác thực theo danh mục từ khóa (9), dòng tiền & phân bố giá trị hóa đơn + HHI đối tác (11), `PageRank`/`HITS`/hệ số phân cụm/chu kỳ thương mại 2–4 bước/Z-score cụm (15), và tổng hợp lân cận 1-hop/thượng nguồn/hạ nguồn/đồng cấp 2-hop (24).
2. **Nâng cấp `FinHRM-GNN v2` (gnn_hrm.py, train_gnn_hrm.py):**
   - Bổ sung `RelationalRiskEncoder` (2 tầng truyền thông điệp đa quan hệ độc lập với neo truy vấn), nâng đầu vào từ `24` lên **`48` chiều** (`extract_gnn_compat_features`), sửa lỗi `escrow_discounts` nhưng giữ nguyên điều kiện xác thực cổng thanh toán/kho bạc (`>= 0.40`).
   - Kết hợp `0.70 * loss_risk + 0.60 * Pairwise ROC-AUC Surrogate Loss` trong huấn luyện 16 epoch trên RTX 4050 GPU (`516,471` tham số, `2,105,323 bytes` / `~2.01 MB`, nằm gọn dưới ngưỡng `5M`).
3. **Tổ hợp `Hybrid Risk Ensemble` (`LightGBM 4.7.0` + `XGBoost 3.2.0` + `FinHRM-GNN v2`, risk_scorer.py, train_risk_ensemble.py):**
   - Huấn luyện hai đầu chuyên biệt tách bạch cho **Doanh nghiệp (`Company`)** và **Hóa đơn (`Invoice`)** trên cùng phân chia `train / val / test` tách biệt hoàn toàn theo cụm đồ thị con (`seed=42`, `836` đồ thị con: `train 7,453` DN / `3,826` HĐ; `val 1,452` DN / `766` HĐ; `test 1,486` DN / `674` HĐ).
   - Chọn siêu tham số, trọng số hòa trộn logit `(w_lgb, w_xgb, w_gnn)`, hiệu chuẩn xác suất **Platt Calibration** và ngưỡng Macro-F1 **100% trên tập Validation** (không chạm tập Test cho tới lượt chấm cuối cùng).
   - Xuất mô hình hoàn toàn bằng định dạng chuẩn bản địa không `pickle`: `lgbm_company.txt` (`954,778 B`), `xgb_company.json` (`734,469 B`), `lgbm_invoice.txt` (`124,667 B`), `xgb_invoice.json` (`169,528 B`), `ensemble_meta.json` (`15,937 B`), kèm giải trình **TreeSHAP tiếng Việt** (`pred_contrib=True`).

---

## 3. Kết Quả Benchmark Trên Tập Held-Out Test (100% Dữ Liệu Thật)

### 3.1. Phân loại Rủi ro Doanh nghiệp (`Company`, Held-Out Test `n = 1,486`, Dương = `614`)

| Mô hình / Phiên bản | Overall AUC-ROC | PR-AUC | Macro-F1 | Brier Score | ICIJ AUC (`n=791`) | HMRC AUC (`n=61`) | Elliptic AUC (`n=634`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FinHRM-GNN v1` (Mốc cũ `26-11`)** | `0.7569` | — | `0.6753` | — | `0.7411` | `0.5679` | `0.7085` |
| **`FinHRM-GNN v2` (`516,471` params)** | `0.8737` | `0.8271` | `0.7750` | `0.1480` | `0.8928` | `1.0000` | **`0.7992`** |
| **`LightGBM_GraphTabular`** | `0.8715` | `0.8435` | `0.7674` | `0.1439` | `0.9005` | `1.0000` | `0.7722` |
| **`XGBoost_GraphTabular`** | `0.8732` | `0.8400` | `0.7690` | `0.1439` | `0.8961` | `1.0000` | `0.7891` |
| **`Hybrid Ensemble (0.55 LGB + 0.20 XGB + 0.25 GNN v2)`** | **`0.8810`** | **`0.8493`** | **`0.7892`** | **`0.1400`** | **`0.9036`** | **`1.0000`** | `0.7934` |
| **Chênh lệch Hybrid vs `FinHRM-GNN v1`** | **`+12.41 pp`** | — | **`+11.39 pp`** | — | **`+16.25 pp`** | **`+43.21 pp`** | **`+8.49 pp`** |

*Ghi chú ablation `FinHRM-GNN v2` (finhrm_gnn_v2_ablation_results.json):* `MLP_NoGraph` (`AUC 0.8372`, `MRR 0.3417`) $\rightarrow$ `GNN_1Pass_GNNQE` (`AUC 0.8748`, `MRR 0.9964`) $\rightarrow$ `FinHRM_GNN_NoRule` (`AUC 0.8770`, `MRR 0.9959`) $\rightarrow$ `FinHRM_GNN_Full v2` (`AUC 0.8716`, `Filtered MRR 0.9976`, `OOD 4p MRR 0.9959`, `RuleViol = 0.85%`, `TraceDrop = 0.8145 vs RandDrop = 0.0001`). Toàn bộ biến thể GNN đều vượt rõ rệt `MLP_NoGraph` từ `+3.44` đến `+3.98` điểm phần trăm AUC-ROC.

### 3.2. Phân loại Rủi ro Hóa đơn (`Invoice`, Held-Out Test `n = 674`, Dương = `177`)

| Mô hình / Phiên bản | Overall AUC-ROC | PR-AUC | Macro-F1 | Brier Score | Elliptic Invoice AUC (`n=561`) | HMRC Invoice AUC (`n=113`) |
|---|---:|---:|---:|---:|---:|---:|
| **`FinHRM-GNN v2`** *(không giám sát hóa đơn)* | `0.3933` | `0.2145` | `0.4372` | `0.3078` | `0.4008` | `0.2251` |
| **`LightGBM_Invoice`** | `0.8094` | `0.6163` | `0.6714` | **`0.1529`** | `0.7468` | `1.0000` |
| **`XGBoost_Invoice`** | **`0.8423`** | **`0.6411`** | **`0.7266`** | `0.1535` | **`0.7892`** | `1.0000` |
| **`Hybrid Invoice Ensemble (0.20 LGB + 0.80 XGB + 0.00 GNN)`** | `0.8371` | `0.6326` | `0.7237` | `0.1554` | `0.7830` | `1.0000` |

Quá trình tối ưu tự động trên tập Validation đã đặt `w_gnn = 0.00` cho nhánh Hóa đơn (tránh nhiễu từ đầu GNN chưa học nhãn hóa đơn), nâng AUC-ROC hóa đơn từ `0.3933` lên **`0.8371`** (`Hybrid`) / **`0.8423`** (`XGBoost`).

---

## 4. Tích Hợp Giao Diện & Kết Quả Kiểm Định Toàn Hệ Thống

1. **Dashboard FastAPI & Web UI:**
   - server.py: Giữ nguyên hợp đồng 18 route; bổ sung `_score_context_with_risk_ensemble` gắn `risk_ensemble` vào cả `/api/workflow/investigate` (chế độ `ASSESSED` và `COPILOT_ANSWERED`), tách bạch `decision_comparison["risk_ensemble"]` khỏi `deterministic_rule` (`ChiefRiskAgent`), `local_ai_reasoner` và `finhrm_gnn`.
   - index.html & app.js: Bổ sung vùng `#risk-ensemble-score-val`, `#risk-ensemble-breakdown-val` (`LGB · XGB · GNN`) và `#risk-ensemble-factors-list` (Top yếu tố TreeSHAP tiếng Việt) trong `#finhrm-gnn-audit-card`, bảo toàn toàn bộ DOM ID cũ.
2. **Kết quả kiểm thử thực tế sau chỉnh sửa cuối:**
   - Bộ mục tiêu tích hợp & đơn vị (`tests_regression.test_finhrm_gnn_model`, `test_risk_ensemble_model`, `test_dual_model_web_integration`, `Tang_4_Dashboard.test_server`): **`35/35` PASS (`10.695s`)**.
   - Toàn bộ bộ hồi quy liên tầng (`unittest discover -s tests_regression -p "test*.py"`): **`86/86` PASS (`136.462s`, 0 lỗi, 0 bỏ qua)**.
   - Kiểm tra JavaScript (`node --check Tang_4_Dashboard/static/js/app.js` & `node Tang_4_Dashboard/test_dashboard.js`): **PASS** (exit `0`).
   - Đồng bộ đồ thị mã nguồn `.\.venv\Scripts\python.exe -m graphify update .`: **PASS** (exit `0`, `2160 nodes, 6472 edges, 94 communities`).
   - Kiểm tra `git status --short --untracked-files=all`: `0` tệp trọng số (`.pt`, `.txt`, `.json`), `0` dữ liệu riêng tư hay `.env` bị theo dõi.
