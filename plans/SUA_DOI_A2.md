# Sửa đổi A-2: đối chứng dương và chỉ số đo sao chép (22/12/2026)

## Đã biết gì khi viết sửa đổi này
- Phân tích chính A-1 đã chạy và đã xem: AUC(MI, M so với U) = 0,555 (0,497–0,610); tiêu chí không đạt. Kết quả này giữ nguyên trong bài.
- Đã xem các trung vị của Dice(ảnh sinh, ảnh thật): M 0,084; U 0,084; N 0,080; cao nhất 0,111. **Chưa tính** AUC của Dice này giữa các nhóm.
- Chạy thử trên N30 (không dùng trong thí nghiệm dưới đây):
  - lần đầu chỉ huấn luyện ControlNet, ảnh nén bị lệch do bước cửa sổ không chia hết cho 4: bỏ;
  - sửa xong, ảnh thật qua bộ nén của MAISI đạt Dice 0,79–0,84 (4 ca);
  - huấn luyện U-Net và ControlNet trên 2 ca, 500 bước mỗi ca: Dice với ảnh thật 0,71 và 0,67; giữa các seed 0,77 và 0,73; MI −0,065 và −0,059.
- Kết luận từ chạy thử: **MI không bắt được sao chép hoàn toàn**, vì khi mô hình chép hẳn thì các seed cũng giống nhau. Đây là lỗi thiết kế của A-1.

## Chỉ số bổ sung
S = trung bình trên các seed của Dice(vân tay ảnh sinh, vân tay ảnh thật), tức số hạng đầu của MI. Vân tay, vùng đo, lưới, seed và thông số sinh ảnh giữ như A-1. S được chọn **sau** khi thấy MI hỏng; bài phải ghi rõ là bổ sung sau.

## Thí nghiệm đối chứng dương
- **Bệnh nhân:** 40 ca Navarra rút ngẫu nhiên từ 181 ca ngoài N30 (numpy default_rng(20261222), không lặp, từ danh sách đã sắp theo tên). 20 ca đầu là nhóm được học, 20 ca sau là nhóm giữ lại.
- **Huấn luyện:** từ trọng số MAISI gốc; U-Net và ControlNet cùng học, bộ nén đóng băng; hàm mất mát L1 trên vận tốc; AdamW lr 1e-4, weight decay 1e-5; batch 1; cắt gradient 1,0; mỗi vòng đi qua 20 ca theo thứ tự ngẫu nhiên.
- **Liều:** đo ở 50, 100, 200, 400 và 800 bước mỗi bệnh nhân. Liều 0 là ảnh đã sinh trong phân tích chính.
- **Đo:** mỗi liều, sinh 3 ảnh (seed 0, 1, 2) cho cả 40 ca.

## Tiêu chí
1. **Chính:** AUC của S giữa nhóm được học và nhóm giữ lại ở liều 800, CI 95% bootstrap theo bệnh nhân (2.000 lần). Phép đo được coi là bắt được sao chép nếu cận dưới > 0,5.
2. **Độ nhạy theo liều:** tỷ lệ ca được học có S > 0,15 ở từng liều, và tỷ lệ này ở nhóm giữ lại (dương tính giả). Ngưỡng 0,15 đặt cao hơn giá trị cao nhất đã thấy ở MAISI gốc (0,111).
3. **MI ở cùng các liều**, cùng cách tính AUC, để cho thấy MI hỏng từ liều nào.
4. **Áp lại lên 616 ca:** AUC của S giữa M và U (CI như trên), và số ca có S > 0,15. Ghi là phân tích bổ sung sau. Không thay kết quả chính A-1.

Mọi kết quả đều được báo cáo, kể cả khi không đạt. Không đổi liều, ngưỡng hay danh sách ca sau khi khóa. Nếu lỗi kỹ thuật thì ghi thêm mục A-2.x.

## Ghi chú trước khi khóa
- Chạy nháp trên 4 ca N30 (liều 2 và 4 bước) để thử mã; sau vài bước đầu, phần lớn ảnh sinh không qua kiểm tra chất lượng của MAISI. Mọi ảnh đều được giữ và đo; tỷ lệ không đạt được báo cáo theo liều.
- Kiểm 12 ảnh sinh của phân tích chính: lệch so với ảnh thật dưới 0,55 voxel ở mọi trục (logs/pc_align.out bản đầu). Phân tích chính không dùng bước nén nên không dính lỗi lệch.
