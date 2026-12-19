# Báo cáo Nghiệm thu Tổng thể Hệ thống GraphAI

- **Mã lần chạy (`run_id`):** `run_20261219_nghiem_thu_v1`
- **Ngày báo cáo (Asia/Saigon):** **19/12/2026**
- **Bản mã (Git HEAD):** `0f47a4e16b` (kèm các thay đổi local được bảo toàn nguyên vẹn; **không commit / không push**)
- **Thư mục bằng chứng:** `DU LIEU KIEM TRA/19-12/run_20261219_nghiem_thu_v1/`
- **Trạng thái kế hoạch tổng thể:** **`Hoàn thành một phần`** — **`48/50 PASS`**, **`2/50 BLOCKED`** (`G08`, `Q07`), **`0 FAIL`**, **`0 SKIP`**, **`0 NOT_RUN`**.
- **Lưu ý trung thực:** Không tuyên bố hoàn thành 100% vì `G08` (thiếu 200 hồ sơ thực tế Việt Nam có 2 chuyên gia gán nhãn độc lập) và `Q07` (thiếu 3 checkpoint cục bộ tách biệt Base/SFT/DPO của `Qwen3.8-27B`) đang ở trạng thái **`BLOCKED`**. Mọi cảnh báo là **tín hiệu sàng lọc**, không phải kết luận gian lận pháp lý.

---

## 1. Ba quyết định Đóng / Mở (Go / No-Go) tách biệt

| Quyết định | Kết luận | Căn cứ chính | Điều kiện còn lại / Lưu ý |
|---|---|---|---|
| **1. Demo có giám sát** | **ĐẠT CÓ ĐIỀU KIỆN (`GO` — phạm vi đã kiểm chứng)** | Không còn lỗi `S0`/`S1` chưa xử lý; đủ `9/9` luật tất định (`R001–R008`, `R105`); **2 lượt E2E độc lập (`E01` & `E09`)** khớp tuyệt đối (`26.126` nút, `50.103` cạnh, `90` cảnh báo cùng tập `finding_id`, duyệt kép `409`); **7/7 lệnh README** đạt `EXIT=0` (`410/410` pass, `0` fail, `0` skip); kiểm thử rollback Neo4j chạy thật `10/10 OK`. | Ghi nhận 1 lỗi UX nhẹ `E01-001 (S3)`: 2 thẻ KPI đầu trang (`Chu kỳ xoay vòng`, `Doanh nghiệp vỏ bọc`) chưa tự cập nhật ngay sau bấm *Quét rủi ro* trước khi reload. Khi demo AI cần nêu rõ dữ liệu mô phỏng, vai trò *shadow* của GNN và `cold start` ~90–115 s của Modal Qwen. |
| **2. `GraphRiskGNN` Việt Nam đủ căn cứ tích hợp phục vụ** | **CHƯA ĐẠT (`NO-GO` — `SHADOW / EXPERIMENTAL ONLY`)** | `G04`/`G06`: `GraphRiskGNN` zero-shot dự đoán bên bán chỉ đạt `0/31` (`MRR=0.2062` < ngẫu nhiên `0.3704`), thua xa `past_only_partner_history` (`0.6713` bán / `1.0` mua). `G11`/`G13`: tinh chỉnh trên tập mô phỏng `vn_sim_360` kéo `ROC-AUC` từ `0.1828` lên `1.0000` (`p95 ≈ 49.6 ms`), nhưng `B1_LightGBM`, `B1_XGBoost` và `H1_Rules_Trees` cũng đạt `1.0000` (`p95 ≈ 0.5–1.1 ms`) và `H2` cứu thêm **`0` ca** tại `k=60` (`p=1.0`). | Giữ **9 quy tắc tất định** làm lớp sàng lọc chính; giữ `GraphRiskGNN` và 6 checkpoint ứng viên (`candidates/`) ở chế độ chạy song song tham khảo (*shadow*); **không tự điền đối tác** từ dự đoán GNN. Cần hoàn tất **`G08`** (200 hồ sơ thật có 2 chuyên gia gán nhãn) trước khi xem xét thay thế `finhrm_gnn_best.pt`. |
| **3. Triển khai thực tế (Production)** | **CHƯA ĐẠT (`NO-GO`)** | Thiếu tập kiểm định thực địa `G08`, thiếu đo lường tách biệt Base/SFT/DPO (`Q07`), chưa hỗ trợ OCR cho PDF scan (`D07`), chưa có hạ tầng production hoàn chỉnh (SSO/TLS nội bộ, giám sát tập trung, runbook sự cố, người chịu trách nhiệm và phê duyệt chủ dự án). | Chỉ vận hành trong phạm vi demo/nghiên cứu có giám sát người duyệt (`HITL`). |

---

## 2. An toàn hệ thống, Cách ly & Xác nhận bảo toàn

- **Môi trường staging cô lập:** Container tạm `graphai-staging-a` (`127.0.0.1:17688`, giới hạn `--memory=1g`) + kho JSON riêng `staging_a/` (`:8090`) và `staging_b/` (`:8091`) nhờ bản vá `A02-001`. Đã chạy xong kiểm thử và **xóa sạch `graphai-staging-a`** (`docker rm -f` `EXIT=0`).

---

## 3. Tổng hợp Ma trận 50 ca kiểm thử

| Nhóm | Tổng số ca | `PASS` | `BLOCKED` | `FAIL` | `SKIP` | `NOT_RUN` | Ghi chú chính |
|---|---|---|---|---|---|---|---|
| Khóa phiên bản & Cách ly (`A01–A03`) | 3 | 3 | 0 | 0 | 0 | 0 | `HEAD=0f47a4e16b`, staging cô lập, baseline 7/7 lệnh `EXIT=0`. |
| `GraphRiskGNN` & Đánh giá VN (`G01–G14`) | 14 | 13 | **1** (`G08`) | 0 | 0 | 0 | 6 checkpoint ứng viên tách biệt; quyết định `SHADOW ONLY`. |
| Dữ liệu, Đối soát, MST, GDT, OCR (`D01–D07`) | 7 | 7 | 0 | 0 | 0 | 0 | `5.000 = 4.950 + 30 + 10 + 10`; `D07` từ chối sạch PDF scan (giới hạn chưa có OCR). |
| 9 Quy tắc tất định (`R01–R09`) | 9 | 9 | 0 | 0 | 0 | 0 | `R001–R008` và `R105` đạt `all_passed=True`. |
| `Qwen3.8-27B`, `KG_EXTRACT V4`, Copilot (`Q01–Q07`) | 7 | 6 | **1** (`Q07`) | 0 | 0 | 0 | `Q01` `5/5 LIVE`; `Q04` `5/5` đoạn mới LIVE; `Q03` chặn ghi `pending`. |
| E2E, RBAC, Xuất, Chịu lỗi, Riêng tư, Hiệu năng, Rollback, Hồi quy (`E01–E10`) | 10 | 10 | 0 | 0 | 0 | 0 | 2 lượt E2E khớp tuyệt đối; 7/7 lệnh README `EXIT=0` (`0 skipped`). |
| **Tổng cộng** | **50** | **48** | **2** | **0** | **0** | **0** | Chi tiết từng dòng tại `MA_TRAN_50_CA.csv`. |

---

## 4. Tổng hợp Sổ theo dõi lỗi (`SO_THEO_DOI_LOI.csv`)

- **10 lỗi đã tái hiện, viết test hồi quy, sửa gốc và kiểm chứng (`CLOSED_VERIFIED`):**
  1. **`E03-001` (`S0`):** Duyệt kép Ticket đồng thời (`['OK','OK']`) và đảo trạng thái cuối → vá `Tang_4_Dashboard/tickets.py`, `server.py` (`ValueError → HTTP 409`); kiểm chứng `[200, 409]` và `409` khi duyệt lại.
  2. **`A02-001` (`S1`):** Đường dẫn findings/tickets cố định → thêm đọc biến môi trường `_resolve_storage_paths()` trong `server.py`.
  4. **`G10-001` (`S1`):** Quan hệ trung gian ICIJ mặc định gộp vào `USES_BANK` → mặc định `include_icij_intermediary_as_bank=False` trong `train_gnn_hrm.py`.
  5. **`G12-001` (`S1`):** Thiếu siêu dữ liệu ngưỡng và SHA checkpoint → trả `risk_threshold`, `risk_threshold_source`, `checkpoint_sha256` trong `gnn_hrm.py` (cập nhật key-set test trong `test_finhrm_gnn_model.py`).
  6. **`G14-001` (`S1`):** Crash `RuntimeError` khi checkpoint thiếu/hỏng/sai phiên bản → thêm `CheckpointLoadError` và `load_cached_finhrm_gnn_checked` trả `status=unavailable` trung thực.
  7. **`D02-001` (`S1`):** Gán ngày giả `2026-01-01`, lật dấu số tiền âm và bỏ trùng âm thầm → vá `real_dataset_adapter.py` (gồm `import math`, `bad_loaded=0/4`, `dup_loaded=1/1`, Demo-5000 vẫn `4.950/50`).
  8. **`D06-001` (`S1`):** Thiếu lọc công bố tương lai và có ngày giả `2026-12-15` → vá `gdt_risk_index.py`, `blacklist.py` và bổ sung `RuleConfig.blacklist_as_of_date` (`from_env()` mặc định `date.today()`, còn `RuleConfig()` giữ tương thích các test fixture `BASE_DATE=2037-05-17` phát hiện ở `E10`).
  9. **`Q02-001` (`S1`):** Timeout 1 chunk làm crash toàn bộ `extract_kg_from_text` → bắt ngoại lệ từng chunk, giữ kết quả phần thành công và gắn nhãn fallback/cảnh báo.
  10. **`Q04-001` (`S1`):** Gán tên luật/nghị định là tổ chức (`VN-STD-050`), làm rơi sở hữu nhiều câu (`VN-STD-077`), tự chấp nhận vốn chưa góp (`VN-STD-081`) → vá `kg_extractor.py`, giữ `pending` bắt buộc qua cổng HITL.
- **1 lỗi nhẹ đang mở (`OPEN`, `S3`):**
  - **`E01-001` (`S3`):** Hàm `reRunDetectors()` tại `Tang_4_Dashboard/static/js/app.js:1618-1625` không gọi cập nhật `kpi-cycles-val`, `kpi-shells-val` và `fetchSystemStatus()` ngay sau `POST /api/rules/run` nên hai thẻ KPI giữ `0` trước khi tải lại trang. Khi reload (đã xác nhận ở `E09` trên `:8091`), `fetchFindings()` (`app.js:1507-1508`) hiển thị chính xác `10` / `10` / `18.8 Tỷ`. Giữ đóng băng mã ở M5 để bảo toàn tương đương `E01`/`E09`.

---

## 5. Kết quả AI: `GraphRiskGNN`, Đối chứng không GNN & Thực nghiệm Việt Nam

### 5.1. Chẩn đoán dự đoán bên bán `0/31` (`G02–G06`, 31 hóa đơn công khai thật)
- **Kiểm tra kỹ thuật:** `G01` xác định (`max_repeat_abs_diff=0.0`), `G02` đúng hướng (`ISSUED_INV` → `0.999988`, `RECEIVED_BY` → `0.999954`), `G03` không lộ nhãn (`node_feats_max_abs_diff=0.0`, `leaked_keys=[]`).
- **Giữ cạnh:** `1-hop` `62/62`, `2-hop` `10/10`.
- **Che nghiêm ngặt (`hidden_strict`):** `ISSUED_INV` (bên bán) **`0/31`**, `MRR=0.2062` (kém cả ngẫu nhiên `0.3704`); `RECEIVED_BY` (bên mua) `19/31`, `MRR=0.8065`.

### 5.2. So sánh 9 mô hình × 3 seed (`42, 43, 44`) trên `vn_sim_360` (`G11`, **dữ liệu MÔ PHỎNG**)

|---|---|---|---|---|
| `B0_Rules` | `0.5111 ± 0.0000` | `0.4954 ± 0.0000` | `0.20 ms` | Luật cơ sở |
| `G0_Frozen_050` | `0.1828 ± 0.0000` | `0.6517 ± 0.0000` | `4.00 ms` | Checkpoint phục vụ cũ (`default_0.50`) |
| `G1_Frozen_ValTh` | `0.1828 ± 0.0000` | `0.6667 ± 0.0000` | `4.00 ms` | Checkpoint phục vụ cũ (ngưỡng val `0.05`) |
| `B1_LightGBM` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.50 ms` | Mô hình cây |
| `B1_XGBoost` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.50 ms` | Mô hình cây |
| `H1_Rules_Trees` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.10 ms` | Tổ hợp Luật + Cây |
| `G2_FrozenEnc_Head` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `48.38 ms` | Ứng viên (đóng băng encoder) |
| `G3_FineTune_VN` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `49.57 ms` | Ứng viên fine-tune tách biệt (`candidates/`) |
| `H2_Rules_Trees_GNN` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `50.57 ms` | Tổ hợp Luật + Cây + GNN (`+0` ca cứu vs `H1`, `p=1.0`) |

- **Khóa ngưỡng (`G12`) & Hoàn tác (`G14`):** Ứng viên lưu và nạp lại đúng `0.05` (`checkpoint_validation`), bất biến khi đổi nhãn test; thử lỗi thiếu/hỏng/sai chiều đều trả `unavailable`, khôi phục đúng SHA `57e16496...`.

---

## 6. Đối soát dữ liệu, 9 Quy tắc & `Qwen3.8-27B` / `KG_EXTRACT V4`

- **Đối soát `5.000` và `4.950` (`D03`):** Chính xác **`5.000 = 4.950 INGESTED + 30 HELD_ALL_ZERO_MST_VERIFY + 10 REJECTED_INVALID_MST_FORMAT + 10 HELD_MISSING_MST`**. Neo4j staging sau nạp: **`26.126` nút, `50.103` cạnh** (`Company=727, Invoice=4.950, InvoiceItem=4.919, Payment=4.950, PaymentAllocation=4.950, CommercialTransaction=4.950, Person=200, BankAccount=230, Address=200, PurchaseOrder=40, BlacklistEntry=10`).
- **Định dạng, MST, GDT, OCR (`D01`, `D04–D07`):** `D01` `4/4 PASS` (XML, PDF text, CSV BOM, ZIP); `D04` idempotency/resume `True`; `D05` `18/18`; `D06` `10/10` (`0` cạnh `LISTED_IN` trùng); `D07` `3/3` PDF ảnh bị từ chối sạch, `fabricated_data=False`.
- **9 Quy tắc tất định (`R01–R09`):** `R001` (`5/5`), `R002` (`5/5`), `R003` (`5/5`), `R004` (`4/4`), `R005` (`4/4`), `R006` (`2/2`, live Demo-5000 = 10 nhóm GDT), `R007` (`4/4`), `R008` (`5/5`), `R105` (`2/2`).
- **`Qwen3.8-27B` & `KG_EXTRACT V4` (`Q01–Q06`):**
  - **`Q01` (`K01–K05` qua staging `:8090`):** **`5/5 PASS`, `5/5 LIVE` (`ollama_kg_extract`, `0` fallback)** — `K01` `0/0` (`93.61 s` lạnh), `K02` `2/1` (`18.07 s`), `K03` `0/0` (`18.57 s`), `K04` `1/0` (`17.33 s`), `K05` `6/0` (`40.44 s`), offset khớp từng ký tự.
  - **`Q02` (văn bản dài):** `after_6000` (`char_start=7381`), `near_20k` (`char_start=19271`), timeout một phần giữ `1` cạnh + `1` cảnh báo, fallback toàn phần gắn nhãn `deterministic_fallback`.
  - **`Q03` (replay V4 `n=36`, CafeF `n=12`):** **Tách rõ `accepted` và `pending`:** `v4_plus` (`accepted`+`pending`) canonical `TP=10, FP=1, FN=2 (P=0.9091, R=0.8333, F1=0.8696)`; `accepted_only` `TP=2, FP=1, FN=10 (F1=0.2667)`; neg abstention `23/24` (std) & `12/12` (CafeF); `7` cạnh suy ngữ cảnh giữ `pending`; `commit_working_kg` chặn ghi (`edges_merged=0, skipped_unapproved=1, neo4j_delta=0`).
  - **`Q04`:** Sửa xong `VN-STD-050/077/081` + **`5/5` đoạn mới chưa thấy chạy `LIVE Qwen`** đạt (`3.3–10.4 s`).
  - **`Q05` / `Q06`:** Retry giới hạn `2` lần + chặn cụt/CJK/JSON hỏng/trích dẫn lạ; Copilot `4/4 PASS` (chặn Cypher ghi, khớp `26.126` nút live, LegalRAG NĐ 123/2020 trung thực).

---

## 7. Hai lượt E2E sạch (`E01` vs `E09`), Phi chức năng & Hồi quy cuối (`E10`)

- **Đối chiếu `E01` (`:8090`, trình duyệt thật) vs `E09` (`:8091`, môi trường sạch thứ 2 + xác minh trình duyệt):**
  - DB đầu `0/0` → Preview `4.950/10/10/30` (không ghi) → Ingest `26.126` nút / `50.103` cạnh → Quét rủi ro `90` cảnh báo (`R001:10, R002:10, R003:10, R005:10, R006:10, R007:40`, **khớp 100% tập `(finding_id, rule_id, risk_score)`**) → Đồ thị con `MST [mã đã ẩn]` `26/35` → Thẩm định `BLACKLISTED_COMPANY:254c2a74965acc1503aa` khớp tuyệt đối (**`CRO 83.0` (`82.97`), `NS 77.1`, `GNN 32.4` (`29.1–35.2 ms`), `Ensemble 99.9` (`DN 18.3 / HĐ 99.9`), `Qwen live ESCALATE 96%` (`16.3 s` ấm / `115.5 s` lạnh)**) → Ticket `NEW → APPROVED`, duyệt lần 2 `HTTP 409`.
  - Xác minh sau bản vá `E10` trên `:17688`: **`POST_FIX_COUNT=90, MATCH_RUN1=True, MATCH_RUN2=True`**.
- **Bảo mật, Xuất, Chịu lỗi, Hiệu năng, Rollback (`E02–E08`):**
  - `E02`: `overview=40, expand=16, hop1=11, hop2=26`, gắn cờ `derived` và `cached_findings`.
  - `E03`: `401` thiếu token, `403` sai vai trò, duyệt kép `[200, 409]`, đảo trạng thái cuối `409`.
  - `E04`: Xuất JSON trước/sau duyệt khớp `NEW`/`APPROVED`, đủ dấu tiếng Việt, không kết luận gian lận.
  - `E05`/`E06`: `503` khi Neo4j ngừng, `0` mẫu bí mật rò rỉ.
  - `E07` (`4.950` HĐ, warm `p50/p95`): `status` `25.4/39.2 ms`, `findings` `25.9/40.1 ms`, `hop1` `22.2/44.9 ms`, `hop2` `35.1/54.8 ms`, `overview` `41.8/45.3 ms`; `normalize_csv` `46.4 ms` (`100`) / `374.4 ms` (`1.000`) / `2.790 ms` (`4.950`).
  - `E08`: **Live Neo4j rollback** `test_payment_graph_upgrade` đạt **`10/10 OK` (`0 skipped`)**.
- **Hồi quy cuối `E10` (`release_log.txt` — sau 2 bản vá nhỏ, tất cả `EXIT=0`, `0` skipped):**
  - `Tang_1_Data_Ingestion`: `26 tests | OK` (`3.97 s`)
  - `Tang_3_Multi_Agent.test_pretraining_pipeline`: `12 tests | OK` (`14.47 s`)
  - `Tang_4_Dashboard.test_server`: `23 tests | OK` (`21.29 s`)
  - `tests_regression` (gồm 14 test mới trong `test_acceptance_p0_fixes.py`): `162 tests | OK` (`203.92 s`)
  - `node --check Tang_4_Dashboard/static/js/app.js`: `EXIT=0` (`0.17 s`)
  - `node Tang_4_Dashboard/test_dashboard.js`: `EXIT=0` (`0.29 s`)
  - **Tổng không trùng lặp:** **`410 passed, 0 failed, 0 errors, 0 skipped`** + `2/2` kiểm tra Node.
  - **`git diff --check`:** `EXIT=0`; `git diff --cached --stat`: rỗng.
  - **`graphify update .`:** **`EXIT=0`** — dựng lại `2.715` nút, `8.553` cạnh, `108` cụm trong `graphify-out/`.

---

## 8. Danh mục 12 sản phẩm bàn giao

1. **Mã nguồn đã hoàn thiện:** `real_dataset_adapter.py`, `Task_2B/rules/{config.py, detectors/blacklist.py}`, `gnn_hrm.py`, `train_gnn_hrm.py`, `vn_eval_gnn_rules.py`, `gdt_risk_index.py`, `kg_extractor.py`, `tickets.py`, `server.py` (không chạm `static/js/app.js` để giữ nguyên bản E01/E09).
2. **Bộ regression test mới:** `tests_regression/test_acceptance_p0_fixes.py` (14/14 `OK`) + cập nhật key-set trong `tests_regression/test_finhrm_gnn_model.py`.
3. **Ma trận 50 ca đã điền:** `DU LIEU KIEM TRA/19-12/run_20261219_nghiem_thu_v1/MA_TRAN_50_CA.csv`.
4. **Sổ theo dõi lỗi:** `DU LIEU KIEM TRA/19-12/run_20261219_nghiem_thu_v1/SO_THEO_DOI_LOI.csv`.
5. **Bộ dữ liệu đánh giá có nguồn gốc:** `labels.csv`, `splits.json`, `datasets/vn_sim_360.jsonl`.
6. **Checkpoint ứng viên tách biệt:** `candidates/g2_frozen_head_seed{42,43,44}.pt`, `candidates/g3_finetune_seed{42,43,44}.pt`.
7. **So sánh mô hình trước/sau:** `experiments.csv`, `decision_gnn.md`, `feature_checks.csv`, `threshold.json`, `partner_baselines.csv`, `groups_summary.json`.
8. **Báo cáo E2E (Run 1 & Run 2):** `journey.md`, `e09_run2_comparison.json`, `screenshots/` (gồm `e01_final_step_59_audit_report.png`, `e09_run2_audit_report.png`).
9. **Báo cáo hiệu năng & bảo mật:** `latency.csv`, `privacy.md`, `ticket_rbac.json`, `export_check.csv`, `failure_modes.json`, `restore.json`.
10. **Hướng dẫn cài đặt & tái lập:** `reproduce.md`, `release_log.txt`, `baseline.log`.
11. **Hướng dẫn demo giảng viên (10–12 phút):** `HUONG_DAN_DEMO_GIANG_VIEN.md`.
12. **Báo cáo nghiệm thu tổng thể:** tệp hiện tại (`BAO CAO/19-12/NGHIEM_THU_GRAPHAI_run_20261219_nghiem_thu_v1.md`).

---

## 9. Điều kiện cụ thể để mở chặn 2 hạng mục còn lại

1. **`G08` (tập chuyên gia Việt Nam):** Thu thập tối thiểu **200 hồ sơ thực tế Việt Nam** (ẩn danh/được phép sử dụng cục bộ), có **2 chuyên gia kế toán/thuế rà soát độc lập** và cơ chế phân xử bất đồng. Khi có tập này, chạy lại đúng pipeline `G09–G13` đã kiểm chứng để ra quyết định cuối cùng về tích hợp `GraphRiskGNN`.
2. **`Q07` (ablation Base / SFT / DPO của `Qwen3.8-27B`):** Cung cấp 3 checkpoint tách biệt Base, SFT-only và SFT+DPO trên cùng phần cứng/tham số để đo riêng lợi ích của SFT và DPO trên tập held-out chưa dùng (không tự tải >50 GB hoặc sửa Modal khi chưa được phép).
3. **Cải tiến tùy chọn sau bàn giao:** Vá `E01-001 (S3)` trong `app.js:1618-1625` để đồng bộ KPI ngay sau *Quét rủi ro* và bổ sung pipeline OCR/Vision nếu cần xử lý PDF scan (`D07`).
