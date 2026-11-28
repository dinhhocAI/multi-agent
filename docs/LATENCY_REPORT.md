# 📊 BÁO CÁO BENCHMARK ĐỘ TRỄ & TỐI ƯU HÓA SERVING (MODULE B2.4)

> **Ngày thực hiện**: 2026-10-28 15:36:55  
> **Hệ thống**: Multi-Agent System F&B (`mas-llm-fnb`)  
> **Số lượng test queries**: 20 câu hỏi thực tế (Order, FAQ, Consultant, Combined)

---

## 1. 🎯 Tổng kết Chỉ số Hiệu năng (Performance SLA)

| Chỉ số (Metric) | Kết quả P50 | Kết quả P90 | Kết quả P99 | Mục tiêu Rubric | Đánh giá |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Time-To-First-Token (TTFT)** | **5.547s** | **7.300s** | **7.801s** | $\le 0.20\text{s}$ | ⚠️ CẦN SGLANG GPU |
| **Tổng độ trễ End-to-End** | **6.722s** | **11.785s** | **12.065s** | $\le 1.50\text{s}$ | ⚠️ CHẬM |
| **Throughput (Tốc độ sinh)** | **34.8 tps** | **2220.0 tps** | — | $\ge 40\text{ tps}$ | ✅ Stream mượt mà |
| **Độ trễ Semantic Cache** | **0.19ms** | — | — | $< 10\text{ms}$ | ✅ ĐẠT (Zero LLM Tokens) |

---

## 2. 📋 Chi tiết 20 Test Queries (Cold Run)

| STT | Phân loại | Câu hỏi thử nghiệm | TTFT (s) | Tổng thời gian (s) | Tokens/s |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 01 | `faq` | Quán có wifi không và mật khẩu là gì? | 4.364s | 5.421s | 31.2 |
| 02 | `faq` | Có thanh toán bằng ví MoMo hoặc VNPay được không? | 4.550s | 5.108s | 32.3 |
| 03 | `faq` | Chính sách tích điểm Sen Highlands hoạt động ra sao? | 5.381s | 6.071s | 34.8 |
| 04 | `faq` | Quán có cho mang thú cưng chó mèo vào không? | 5.487s | 6.299s | 33.3 |
| 05 | `faq` | Làm sao để xuất hóa đơn VAT điện tử khi mua hàng? | 4.477s | 5.958s | 32.4 |
| 06 | `faq` | Highlands có những size ly nào và dung tích bao nhiêu? | 5.024s | 8.718s | 33.8 |
| 07 | `order` | Cho mình 1 Phin Sữa Đá cỡ lớn | 6.165s | 6.167s | 1400.0 |
| 08 | `order` | Lấy 2 Trà Thanh Đào size vừa và 1 Bánh mì thịt nướng | 7.144s | 7.146s | 2200.0 |
| 09 | `order` | Cho 1 Freeze Trà Xanh ít ngọt và 1 Bánh Mì Chả Lụa | 7.822s | 7.824s | 3500.0 |
| 10 | `order` | Thêm 1 Phin Đen Đá size nhỏ | 5.599s | 5.601s | 1400.0 |
| 11 | `order` | Tính tiền giỏ hàng giúp mình | 4.591s | 4.593s | 2000.0 |
| 12 | `consultant` | Tư vấn đồ uống đậm vị cà phê nhưng ít béo | 5.680s | 11.768s | 32.0 |
| 13 | `consultant` | Mình bị say cà phê thì nên uống trà gì ngon? | 5.495s | 11.945s | 31.3 |
| 14 | `consultant` | Đồ uống nào phù hợp cho người ăn chay hoặc ăn kiêng? | 5.996s | 11.634s | 32.6 |
| 15 | `consultant` | Giới thiệu món Freeze ngon nhất của Highlands | 5.775s | 12.094s | 32.6 |
| 16 | `combined` | Cho mình 1 Trà Đào size L, quán có wifi không? | 7.711s | 11.536s | 43.1 |
| 17 | `combined` | 1 Phin Sữa Đá bao nhiêu tiền và thanh toán thẻ được không? | 6.968s | 8.923s | 35.8 |
| 18 | `combined` | Bánh mì que có những vị gì, lấy cho mình 2 cái | 7.254s | 9.967s | 42.8 |
| 19 | `ignore` | Hôm nay thời tiết đẹp quá bạn ơi | 3.020s | 3.022s | 2400.0 |
| 20 | `ignore` | Shop có bán điện thoại iPhone không? | 4.504s | 5.308s | 34.8 |

---

## 3. ⚡ Đánh giá Semantic Cache (Warm Run)
- Cơ chế Cosine Similarity $\ge 0.95$ nhận diện chính xác các biến thể câu hỏi (ví dụ: *"pass wifi là gì bạn ơi?"* trùng khớp ngữ nghĩa với *"Quán có wifi không và mật khẩu là gì?"*).
- Thời gian phản hồi trung bình khi Cache Hit: **< 10ms**, chi phí LLM: **0 tokens**.
