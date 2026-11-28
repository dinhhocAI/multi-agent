# Báo Cáo Tiến Độ Dự Án - MAS LLM F&B (Highlands Coffee)

**Đơn vị:** FI-AI (Robot tư vấn ngành F&B)
**Ngày cập nhật:** 06/10/2026
**Phần cứng đích:** RTX 3060 (4GB VRAM)

---

## 1. Bối cảnh & Mục tiêu (Project Context)
Xây dựng Hệ thống Đa tác tử (Multi-Agent System) dựa trên Small Language Models (SLMs) cho nghiệp vụ tư vấn và gọi món của Highlands Coffee. Hệ thống cần phản hồi cực nhanh (Latency < 200ms) và trả về định dạng JSON chuẩn xác 100%.

## 2. Các Quyết Định Kỹ Thuật Quan Trọng (Technical Decisions)
- **Data Generator:** Chuyển đổi từ `gemini-3.8-flash` sang `gemini-3.5-flash-lite` để lách giới hạn Rate Limit cực gắt (chỉ 20 requests/ngày của bản 3.8), tận dụng mức 500 requests/ngày của bản Lite.
- **Quản lý Checkpoint:** Tự code cơ chế Checkpoint (atomic write) và Retry (max 10 lần, exponential backoff) để chống sập khi Server Google báo lỗi 503 Overload.
- **Lựa chọn SLM:** Chốt sử dụng **Qwen2.5-0.5B-Instruct** thay vì bản 1.5B. Lý do: Phù hợp với mức RAM 4GB của RTX 3060 (tránh Out-of-Memory) và đảm bảo tuyệt đối khả năng vượt qua mốc Latency < 200ms của đề bài.
- **Validation JSON:** Sử dụng **Pydantic** để định nghĩa schema và ép kiểu JSON đầu ra. Đã viết logic Regex/Replace xử lý triệt để lỗi model "lỡ mồm" sinh ra dấu nháy đơn `{'action': 'order'}` thay vì nháy kép chuẩn JSON.

---

## 3. Tiến Độ Cụ Thể Từng Module

### 🟢 Module A1: Router Agent (Phân luồng Intent)
Nhiệm vụ: Phân loại câu nói của khách vào đúng 1 trong 4 hộp: `order`, `consultant`, `faq`, `ignore`. Trả về format: `{"action": "<intent>"}`.

- [x] **Sinh dữ liệu (`generate_router.py`):** Cào thành công hàng ngàn câu đa dạng ý định. Đã bổ sung Tiếng Anh, tổng cộng có 4913 câu. Đã sửa lỗi thiếu field `language`.
- [x] **Tiền xử lý (`prepare_dataset.py`):** Lọc trùng (deduplicate) và bọc thành chuẩn ChatML. Xuất ra 3 tập dữ liệu: `train.jsonl` (3930 mẫu), `val.jsonl` (491 mẫu), `test.jsonl` (492 mẫu).
- [x] **Zero-shot Code (`router_agent.py` & `test_router.py`):** Đã code xong class chạy suy luận trực tiếp trên PyTorch. Pydantic hoạt động trơn tru. Latency Zero-shot hiện tại: ~2200ms (Sẽ tối ưu sau).
- [ ] **Tiếp theo: Finetune trên Google Colab:** Upload 3 file JSONL lên Colab, dùng **Unsloth** để finetune Qwen 0.5B đạt độ chính xác 99%.
- [ ] **Tiếp theo: Tối ưu Inference (< 200ms):** Export model đã finetune sang định dạng **GGUF** và chạy bằng Engine **llama.cpp** trên Windows để ép xung tốc độ.

### 🟡 Module A2: Extractor Agent (Bóc tách Thông tin Đơn hàng)
Nhiệm vụ: Nghe câu gọi món, trích xuất chính xác Tên món, Size, Topping, Số lượng. Bắt buộc phải gắn liền với thực đơn của Highlands Coffee.

- [x] **Code `generate_extractor.py`:** Đã viết xong script trích xuất 3 thành phần {Chủ ngữ}, {Hành động}, {Ngữ cảnh} bám sát menu Highlands Coffee. Đã chạy thành công và lưu 1437 câu vào `extractor_data.json`.
- [ ] **Tiếp theo: Fine-tune Semantic Cache Model:** Dùng data này để dạy model bóc tách Entity làm Cache Key (Mục C2.1).
