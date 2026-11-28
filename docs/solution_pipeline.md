# Solution Pipeline — Trợ lý ảo Đa tác tử cho Hộ kinh doanh Cà phê

> File sơ đồ chỉnh sửa & xuất ảnh PNG/SVG cho Word/PowerPoint: [`docs/solution_pipeline.drawio`](./solution_pipeline.drawio)

```mermaid
flowchart TD
    U["1. Khách hàng\n(Chatbot song ngữ Việt - Anh)"] --> C{"2. Semantic Cache\n(Kiểm tra câu hỏi lặp)"}
    C -->|"Trùng nghĩa"| FAST["Trả lời tức thì\n(Không gọi LLM)"]
    C -->|"Câu mới"| RT["3. Local Router (Qwen2.5-1.5B Fine-tuned)\nPhân loại & tách câu đa ý định\n(Kèm Bộ nhớ hội thoại & Giỏ hàng phiên)"]

    RT -->|"order"| A1["Order Agent\nĐặt món, tính tiền xác định,\ngợi ý Combo & tạo mã VietQR"]
    RT -->|"consultant"| A2["Consultant Agent\nTư vấn thực đơn\nđa ràng buộc"]
    RT -->|"faq"| A3["FAQ Agent\nGiải đáp tiện ích\n& chính sách quán"]
    RT -->|"ignore"| A4["Chitchat Agent\nGiao tiếp tự nhiên"]

    A1 --> POS["Vận hành Cửa hàng (POS)\nVietQR (SePay) ⇄ Quầy KDS\n→ Báo cáo Doanh thu theo ngày"]
    A2 --> RAG["Tầng Tri thức (Graph RAG)\nThực đơn + Đồ thị tri thức\n+ Embedding Cache cục bộ"]
    A3 --> RAG

    POS --> OUT["4. Hợp nhất phản hồi thời gian thực (SSE Stream) & Đồng bộ trạng thái 2 chiều về Khách hàng"]
    RAG --> OUT
    A4 --> OUT
```

## Tóm tắt 4 điểm nhấn kiến trúc
1. **Tối ưu tốc độ & chi phí:** `Semantic Cache` trả lời tức thì câu hỏi lặp; `Local Router Qwen2.5-1.5B` chạy cục bộ miễn phí API; `Embedding Cache` lưu trên SQLite (`diskcache`).
2. **Xử lý đa ý định song song:** Một câu hỏi gộp nhiều nhu cầu được tách nhánh và xử lý đồng thời trên 4 Agent chuyên biệt, kèm cơ chế bảo toàn chuỗi bị rơi và chuyển tiếp khi cần.
3. **Chống ảo giác (Zero Hallucination):** Toàn bộ giá món và Combo tính bằng logic xác định ngoài LLM; tri thức thực đơn và quy định cửa hàng được truy xuất từ Graph RAG.
4. **Khép kín vận hành POS:** Kết nối trực tiếp thanh toán VietQR tự động (SePay), màn hình quầy thu ngân/pha chế (KDS) đồng bộ 2 chiều và báo cáo doanh thu theo ngày.
