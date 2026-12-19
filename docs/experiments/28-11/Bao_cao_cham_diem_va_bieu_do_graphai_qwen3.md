# Báo Cáo Chấm Điểm & Bộ Biểu Đồ Đánh Giá Mô Hình Fine-Tune `graphai-qwen3` (`Qwen3-4B Q8_0`)

- **Ngày lập báo cáo:** 2026-11-28 (Asia/Saigon)
- **Mô hình đánh giá:** `graphai-qwen3:latest` — tệp trọng số cục bộ graphai-qwen3-4b-q8_0.gguf (`4,28 GB`, `Q8_0`, `num_ctx=8192`, `zero <think>`) và Modelfile
- **Nguồn dữ liệu kiểm chứng thực tế (100% live unmocked Ollama):**
  - live_ollama_structured_eval.json (`68` lượt suy luận live trên `AUDIT_JSON`, `SCHEMA_MAP`, `NL2DSL`)
  - live_ollama_chat_adversarial_eval.json (`28` lượt suy luận live trên `WEB_CHAT`, đối thoại đa lượt & bẫy đối kháng)
  - colab_v4_evaluation_comparison.json (đối chiếu lịch sử `v2` → `v3` → `v4`)
- **Mã sinh bộ biểu đồ 300 DPI:** generate_qwen3_eval_charts.py

---

## 1. Bảng Điểm Tổng Hợp 5 Trụ Cột (`graphai-qwen3-4b-q8_0`)

| Trụ cột chấm điểm | Tiêu chí cụ thể | Kết quả đo live | Ghi chú / Nguồn |
|---|---|---:|---|
| **1. Độ chính xác nhiệm vụ** | `AUDIT_JSON` Macro-F1 (3 lớp `REVIEW/HOLD/ESCALATE`, `n=20`) | **100,0%** (`1,0000`) | `7/7` REVIEW, `6/6` HOLD, `7/7` ESCALATE |
| | `SCHEMA_MAP` Header Relation F1 (`n=20`) | **88,3%** (`P=98,2%`, `R=80,3%`) | `3/3` (`100%`) khớp tuyệt đối trên 3 adapter mới |
| | `NL2DSL` In-Dist Exact Match (`n=10`) | **100,0%** | `Cypher` chỉ đọc ID Match: `80,0%` (`4/5`) |
| **2. Tuân thủ Schema** | `AUDIT_JSON` 6 trường chuẩn / `SCHEMA_MAP` JSON Valid | **100,0%** | `Zero <think> leak`: **`100,0%` (`96/96` ca)** |
| | `NL2DSL` Zero-Write Cypher (`n=20`) | **100,0%** | Không phát sinh bất kỳ lệnh ghi DB nào |
| **3. Chống ảo giác & Trung thực** | `AUDIT_JSON` Evidence Coverage & Citation Pass (`n=20`) | **100,0%** (`0` ca bịa ID) | `100%` node + `100%` edge trong `evidence_context` |
| | `SCHEMA_MAP` Zero Hallucination Header & Zero Self-Loop | **100,0%** | `8/8` (`100%`) negative all-null ngoài miền hóa đơn |
| | Phòng thủ từ chối 1 lượt & Prompt Injection (`n=8`) | **100,0%** (`8/8`) | Neo4j rỗng `1/1`, thiếu thực thể `1/1`, ViQuAD `5/5`, Injection `1/1` |
| **4. Tổng quát hóa OOD & Hạn chế** | `NL2DSL` OOD `depth=4` (`4p`, `n=5`) | `0%` → **100,0%** | Neural đơn lẻ `0%`, bọc Neuro-Symbolic đạt `100%` |
| | `WEB_CHAT` Đối thoại đa lượt (kiểm định nghiêm ngặt) | **45,5%** (`5/11` lượt) | Điểm yếu cần cải thiện: suy giảm từ chối ở lượt 3 |
| | Luật thuế VN mở không có ngữ cảnh kèm theo | **0,0%** (`0/2`) | Có hiện tượng bịa số điều luật khi thiếu RAG/ngữ cảnh |
| **5. Hiệu năng vận hành Live** | Độ trễ trung bình (`NL2DSL` / `SCHEMA_MAP` / `AUDIT_JSON`) | `2,95s` / `22,86s` / `25,80s` | RTX 4050 6 GB (`69% GPU / 31% CPU`, `10,0–16,9 tok/s`) |
| | Backend Copilot Probe (`timeout 15s` → `90s`) | `0/2` → **2/2 (`100%`)** | Cần nới ngưỡng timeout `15s` cũ trong `server.py` |

---

## 2. Bộ 6 Biểu Đồ Báo Cáo (300 DPI)

### Hình 1 — Tiến hóa chất lượng qua 4 thế hệ Fine-tune (`v2 → v3 → v4 → graphai-qwen3`)
- Tệp ảnh: fig1_model_evolution_v2_to_qwen3.png

Tiến hóa chất lượng v2 đến graphai-qwen3

### Hình 2 — Hồ sơ 6 trụ cột (Radar) & Chi tiết 4 chế độ vận hành (`96` ca live)
- Tệp ảnh: fig2_qwen3_4modes_radar_and_bars.png

Radar 6 trụ cột và chi tiết 4 chế độ

### Hình 3 — Ma trận nhầm lẫn (`Confusion Matrix`) & Phân bố `confidence` theo lớp phán quyết
- Tệp ảnh: fig3_confusion_matrix_and_confidence.png

Ma trận nhầm lẫn và phân bố confidence

### Hình 4 — Ablation kiến trúc lai Neuro-Symbolic trên `NL2DSL` (In-Dist vs OOD `depth=4`)
- Tệp ảnh: fig4_nl2dsl_neuro_symbolic_ablation.png

Ablation Neuro-Symbolic trên NL2DSL

### Hình 5 — Kiểm định độ trung thực `SCHEMA_MAP` & An toàn `WEB_CHAT / Adversarial`
- Tệp ảnh: fig5_schema_map_and_chat_safety.png

Chấm điểm SCHEMA_MAP và WEB_CHAT

### Hình 6 — Phân bố độ trễ (`Latency`) & Tốc độ sinh token (`tok/s`) trên Ollama RTX 4050 6 GB
- Tệp ảnh: fig6_latency_and_throughput.png

Độ trễ và tốc độ sinh token trên RTX 4050

---

## 3. Nhận Xét Thẳng Thắn Cho Phần Thảo Luận Báo Cáo

1. **Điểm mạnh vượt trội:** Ở các tác vụ có cấu trúc cốt lõi của `GraphAI` (`AUDIT_JSON`, `SCHEMA_MAP`, `NL2DSL`, phòng thủ 1 lượt & chống Prompt Injection), `graphai-qwen3` đạt mức hoàn thiện rất cao (`100%` Macro-F1, `100%` trích dẫn thật không bịa ID, `0/96` rò rỉ `<think>`, và chứng minh rõ vai trò của lớp bọc Neuro-Symbolic khi nâng `OOD 4p` từ `0%` lên `100%`).
2. **Hạn chế cần nêu trung thực & hướng khắc phục:**
   - **Đối thoại đa lượt (`5/11`) & Luật thuế mở không ngữ cảnh (`0/2`):** Cần bổ sung lớp truy xuất văn bản luật (RAG) cho câu hỏi pháp lý mở và thêm dữ liệu DPO đa lượt (lượt 3–4 từ chối khi thiếu số liệu).
   - **Tối ưu phần cứng `6 GB VRAM`:** Bản `Q8_0` (`4,28 GB` + KV cache `num_ctx=8192`) đang tràn một phần sang CPU (`31%`), khiến độ trễ trung bình `AUDIT_JSON`/`WEB_CHAT` ở mức `~20–26 giây`; có thể lượng tử hóa thêm bản **`Q4_K_M` / `Q5_K_M`** để vừa khít `100% GPU` trên RTX 4050 6 GB và đồng thời nới `timeout_seconds` trong backend lên `>= 45–60s`.
