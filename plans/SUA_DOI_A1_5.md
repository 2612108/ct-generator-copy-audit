# A-1.5: khóa cách phân tích độ nhạy với mặt nạ gốc của NVIDIA (23/12/2026 giờ VN)

Phân tích này đã hứa ở A-1 ("chỉ dùng các mặt nạ cao 128 hoặc 256 lát"), nhưng chưa có kịch bản. Viết sau khi đã xem kết quả A-1 và A-2, trước khi sinh bất kỳ ảnh nào từ các mặt nạ này. Ngoại lệ: một ảnh chạy thử của LIDC-IDRI-0024 từ 21/12, chỉ xem bằng mắt, không đo.

**Đính chính:** A-1 ghi "111 ca"; đúng là 111 mặt nạ của 110 bệnh nhân nhóm M (77 mặt nạ 128 lát, 34 mặt nạ 256 lát). Bệnh nhân có hai mặt nạ thì lấy trung bình.

**Câu hỏi:** khi đưa đúng mặt nạ mà hãng phát hành (gần nhất với điều kiện lúc học), mô hình có chép mạch máu phổi nhiều hơn không?

**Cách làm:**
- Sinh 3 ảnh (seed 0, 1, 2) từ mỗi mặt nạ, trên lưới và khoảng cách gốc của mặt nạ; mọi thông số khác như A-1.
- CT thật: chuỗi có khoảng cách điểm ảnh xy trùng mặt nạ, lấy lại mẫu về đúng lưới mặt nạ. Vân tay, vùng đo (lấy từ mặt nạ NVIDIA) và chỉ số S, MI như cũ.
- Kiểm khớp: Dice vùng phổi (nhãn 28–32) giữa mặt nạ NVIDIA và mặt nạ của mình, đưa về 128 lát. Tập "khớp" là Dice ≥ 0,90. Kết quả chính của phân tích này tính trên tập khớp; tập đủ 110 ca cũng được báo cáo.

**Báo cáo (không có tiêu chí đạt hay không đạt, không có nhóm chứng):**
1. số bệnh nhân có S > 0,15 và S cao nhất;
2. trung vị S và MI; hiệu theo cặp (mặt nạ NVIDIA trừ mặt nạ của mình) của từng chỉ số, CI 95% của trung vị hiệu bằng bootstrap theo bệnh nhân (2.000 lần, seed 20261223);
3. mục 2 tính riêng cho mặt nạ 128 lát, vì lưới 256 lát mịn hơn;
4. số ảnh không qua kiểm tra chất lượng, và ca lỗi nếu có.

Không đổi ngưỡng hay danh sách sau khi khóa. Kết quả nào cũng báo cáo.

**Chạy thử kỹ thuật trước khi khóa:** 1 mặt nạ 256 lát (LIDC-IDRI-0036), seed 0, để kiểm kích thước và bộ nhớ; không tính S hay MI. Lỗi tìm thấy: bộ sinh cố định 128 lát, đã sửa.
