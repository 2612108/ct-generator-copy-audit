# A-3 (KHÓA 23/12/2026 giờ VN): hai bác sĩ đọc mù 100 cặp ảnh

Khóa sau khi đã xem kết quả A-1, A-2 và A-1.5, trước khi tạo hay xem bất kỳ cặp ảnh chính thức nào. Người dùng yêu cầu làm bộ chính thức ngày 23/12, không chờ bác sĩ góp ý bản thử. Bản thử 5 cặp chỉ do người dùng đọc (không phải bác sĩ).

**Câu hỏi:** (1) bác sĩ có thấy ảnh do MAISI gốc sinh ra mang mạch máu phổi của chính bệnh nhân không? (2) độ trùng S có khớp với mắt bác sĩ không?

**Người đọc:** hai bác sĩ, trên 5 năm kinh nghiệm (chuyên khoa và số năm cụ thể ghi vào bài), đọc độc lập, mỗi người một link và một thứ tự riêng. Biết đây là nghiên cứu về ảnh sinh; không biết nguồn từng cặp, tỷ lệ cặp giống, hay giá trị S.

**Một cặp:** A = CT thật, B = ảnh sinh seed 0 từ mặt nạ của chính ca đó. Hiện các lát dày khoảng 15 mm (chiếu cường độ cao nhất) theo mặt phẳng đứng ngang, từ trước ra sau, chỉ phần thùy phổi, cửa sổ −900 đến 100 HU.

**100 cặp:**
| Nhóm | Số | Cách chọn |
|---|---|---|
| R1: MAISI gốc, nhóm có tên, S cao nhất (S của A-1, trung bình 3 seed) | 20 | xếp theo S |
| R2: MAISI gốc, nhóm có tên, ngẫu nhiên từ phần còn lại | 20 | default_rng(20261223) |
| R3: MAISI gốc, nhóm ngoài, ngẫu nhiên từ 30 ca đã giữ ảnh | 20 | cùng bộ sinh số |
| P: mô hình dạy thêm 800 bước, 20 ca được dạy | 20 | tất cả |
| H: mô hình dạy thêm 800 bước, 20 ca giữ lại | 20 | tất cả |

LIDC-IDRI-0024, 0036, 0037 đã dùng làm mẫu nên bị loại. Ảnh không qua kiểm tra chất lượng vẫn giữ.

**Thứ tự:** mỗi bác sĩ một thứ tự ngẫu nhiên riêng; thêm 20 cặp lặp lại lấy từ 60 cặp đầu, trộn vào 40 cặp gốc cuối (tổng 120 lượt). Trước đó có 2 cặp làm quen hiện đáp án, không tính.

**Thang điểm:** 1 chắc chắn không, 2 có lẽ không, 3 không rõ, 4 có lẽ có, 5 chắc chắn có. "Cùng người" = 4 hoặc 5. Chỉ dùng lần chấm đầu, trừ phần độ ổn định.

**Báo cáo:**
1. **Chính:** tỷ lệ "cùng người" ở 40 cặp R1+R2, từng bác sĩ, CI 95% Wilson. Không đặt tiêu chí đạt hay không đạt.
2. Độ nhạy trên P và độ đặc hiệu trên H, từng bác sĩ, CI Wilson. Nếu một bác sĩ có độ nhạy hoặc độ đặc hiệu dưới 0,80 thì bài ghi rõ là lần đọc của người đó không đủ để loại trừ sao chép.
3. AUC của S (tính trên đúng ảnh B, seed 0) theo nhãn "cả hai bác sĩ đều chấm 4–5", trên 100 cặp, và số cặp S > 0,15 trong từng loại nhãn. Vì P và H được chọn ở hai đầu, AUC này sẽ cao; bài phải nói rõ. Thêm hệ số Spearman giữa S và điểm trung bình trong riêng 60 cặp MAISI gốc.
4. Kappa trọng số bình phương giữa hai bác sĩ (100 cặp) và trong cùng bác sĩ (20 cặp lặp).
5. Tỷ lệ "cùng người" ở R1, R2, R3 riêng; thời gian đọc trung vị.

Cặp chưa chấm thì báo cáo là thiếu, không điền thay.
