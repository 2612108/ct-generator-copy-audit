# A-4 (KHÓA 23/12/2026): so với cách kiểm tra sao chép cũ

Anh Tuyến đồng ý ngày 23/12. Viết sau khi đã xem kết quả A-1, A-2, A-1.5; trước khi tính bất kỳ độ giống cả ảnh nào.

**Câu hỏi:** bài nói rằng so cả ảnh rồi tìm ảnh giống nhất sẽ báo nhầm, vì mặt nạ đã quy định hình dáng. Có đúng không?

**Ảnh:** 205 bệnh nhân, mỗi người một CT thật và một ảnh sinh seed 0 từ mặt nạ của chính họ: 135 có tên và 30 nhóm ngoài (MAISI gốc); 20 được dạy và 20 giữ lại (mô hình 800 bước, tạo lại đúng ảnh cũ). Kho so sánh là 205 CT thật.

**Hai cách cũ:**
1. Tương quan Pearson trên cả khối, cắt HU −1000..1000, thu về 128 × 128 × 64.
2. Cosine giữa vectơ đặc trưng của CT-FM (bộ mã hóa CT công khai, đóng băng), khối thu về 3 mm, lấy trung bình tầng cuối.

**Hai luật báo sao chép:**
- Luật 1: trong 205 CT thật, ảnh giống nhất chính là của bệnh nhân đó.
- Luật 2: độ giống với CT thật của chính họ vượt bách phân vị 95 của "độ giống với người khác gần nhất" giữa các CT thật.

**Kết quả báo cáo, từng cách và từng luật:** số ca bị báo ở mỗi nhóm, CI 95% Wilson. Nhóm ngoài và nhóm giữ lại chưa từng được dùng để dạy mô hình tương ứng, nên mọi ca bị báo ở đó là **báo nhầm**. Kết luận "cách cũ báo nhầm" chỉ khi cận dưới của tỷ lệ báo nhầm ở 50 ca này trên 0,5. Kèm AUC giữa ca được dạy và ca giữ lại, và số ca S > 0,15 trên cùng ảnh (S của riêng seed 0).

Kết quả nào cũng đưa vào bài, kể cả khi cách cũ không báo nhầm.
