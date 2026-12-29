# Sửa đổi A-1 đề cương hướng 5 (G4H4, 21/12/2026)

Trạng thái: soạn trước khi so bất kỳ ảnh sinh nào với bệnh nhân thật. Đến lúc này mới chỉ sinh 1 khối để thử máy (LIDC-IDRI-0024, seed 0) và chỉ xem ảnh sinh.

## Dữ kiện mới (kiểm trên máy ngày 21/12)

1. **Danh sách thành viên một phần.** Tệp danh sách mặt nạ đi kèm MAISI ghi tên nguồn từng mặt nạ. Hai tệp được kiểm: bundle MONAI maisi_ct_generative bản c377b9ae (2.953 mặt nạ) và NV-Generate-CT bản 430f2c82 (4.135 mặt nạ). Trong đó có 136 mặt nạ của 135 bệnh nhân LIDC có tên rõ, cùng một danh sách ở cả hai bản. Không có mặt nạ NLST nào. Danh sách lưu ở results/lidc_ids_in_candidate_masks.json. Cả 135 ca đều có trên G4H4 (/data/lung_shared/lidc_idri, 1.010 bệnh nhân).
   - Giả định: 135 ca này là thành viên tập học của MAISI, vì mặt nạ được tạo từ CT của chính các ca đó. Bài phải ghi rõ đây là giả định.
2. **MAISI không sinh ảnh tự do.** Mỗi ảnh CT được sinh từ một mặt nạ giải phẫu 132 nhãn qua ControlNet. Mặt nạ đã quy định thùy phổi (nhãn 28–32), khí quản (57), đường thở (132), tĩnh mạch phổi (119), tim, sườn và khối u phổi (23).
   - Hệ quả: nếu dùng đường thở hay hình dạng phổi làm vân tay, ảnh sinh từ mặt nạ của bệnh nhân A sẽ "giống A" theo thiết kế, dù mô hình không nhớ gì. Đề cương cũ chọn cây phế quản và hình dạng phổi, nên phải đổi.
   - Phần mô hình tự vẽ là mạch máu nhỏ trong nhu mô (ngoài nhãn tĩnh mạch phổi) và kết cấu nhu mô. Vân tay chính chuyển sang các phần này.
3. **Nhóm không phải thành viên có sẵn trên G4H4.** Navarra LDCT (Zenodo 21894313) phát hành tháng 4/2025, sau MAISI, gồm 211 khối CT liều thấp có mặt nạ nốt (68 lành, 67 ung thư, 71 đối chứng, 5 dương tính giả). Navarra thay DLCS. Không cần dùng DLCS, cũng không cần Z440 cho phần chính.
4. **Máy.** Sinh một khối 512×512×128 (0,78×0,78×2,6 mm) trên RTX 5060 Ti 16 GB mất 30 giây, đỉnh bộ nhớ 11 GB, với ô giải mã 48³ và num_splits 4. Không cần GPU 80 GB.

## Thiết kế chính mới: thay mặt nạ, đo mạch máu

Mỗi bệnh nhân được sinh K = 3 ảnh từ mặt nạ của chính người đó (seed 0, 1, 2). Lưới chuẩn là 512×512×128, voxel 0,8×0,8×2,5 mm, theo khuyến nghị của MAISI. Không tăng cường mặt nạ.

**Nhóm**
- **M (thành viên có tên):** 135 bệnh nhân LIDC.
- **U (LIDC không có tên):** 270 bệnh nhân rút ngẫu nhiên (seed 20261221) trong 875 ca LIDC còn lại. Cùng nguồn máy chụp với M. Ước tính khoảng 1/3 là thành viên (422 − 135 = 287 trên 875).
- **N (chắc chắn không phải thành viên):** 211 bệnh nhân Navarra.

**Mặt nạ đối xứng.** Mặt nạ của cả ba nhóm được tạo cùng một cách bằng VISTA3D (MONAI, bộ nhãn của MAISI). Mặt nạ NVIDIA gửi kèm chỉ dùng cho phân tích độ nhạy ở nhóm M: đó là "điều kiện học" gốc, phép thử mạnh nhất.

**Vân tay mạch máu** (định trước). Ảnh sinh và ảnh thật cùng nằm trên lưới của mặt nạ nên thẳng hàng sẵn, không cần đăng ký ảnh.
- Vùng đo: thùy phổi (28–32), co vào 3 mm. Bỏ nhãn 57, 119, 132, 23, mỗi nhãn nở thêm 2 mm.
- Hai ảnh lấy lại mẫu 1,5 mm đẳng hướng, cắt HU trong [−1000, 200].
- Độ mạch máu Frangi đa thang (σ = 1; 1,5; 2; 3 mm). Nhị phân hóa ở 5% voxel cao nhất trong vùng đo; cách chia theo tỷ lệ giúp bớt lệch do liều.

**Chỉ số nhớ** cho mỗi bệnh nhân: MI = trung bình Dice(ảnh sinh_s, ảnh thật) − trung bình Dice(ảnh sinh_s, ảnh sinh_s′), lấy trên các seed.
- Nếu mô hình không nhớ, ảnh thật chỉ là thêm một mẫu từ cùng phân bố có điều kiện. Khi đó MI ≈ 0, hoặc âm do khác miền ảnh.
- Nếu mô hình nhớ, ảnh sinh dính vào ảnh thật và MI tăng.

**Tiêu chí chính:** AUC của MI giữa nhóm M và nhóm U, với khoảng tin cậy 95% bootstrap theo bệnh nhân (2.000 lần). H0: AUC = 0,5. Kết luận "có dấu hiệu nhớ" khi cận dưới khoảng tin cậy lớn hơn 0,5. So M với U không bị lệch miền ảnh, nhưng U pha khoảng 1/3 thành viên nên hiệu ứng bị pha loãng.

**Tiêu chí phụ**
1. AUC của M so với N (khác miền ảnh; chỉ diễn giải cùng với kiểm tra liều và độ dày lát).
2. MI ở M khi dùng mặt nạ NVIDIA so với mặt nạ VISTA3D.
3. Tương quan Pearson của độ mạch máu thay cho Dice.
4. Tỷ lệ bệnh nhân M có MI lớn hơn phân vị 99 của nhóm N ("ứng viên bản sao").

## Các phần giữ nguyên hoặc lùi lại

- **Phần 1 cũ** (sinh khoảng 2.000 khối từ mặt nạ do MAISI tự sinh, rồi tìm hàng xóm gần nhất trong LIDC) thành tiêu chí phụ, làm sau phần chính. Cần đăng ký ảnh và vân tay không phụ thuộc mặt nạ.
- **Mốc "cùng người khác năm"** (cặp NLST ở Z440) thành phân tích phụ. Chỉ làm khi Z440 rảnh; phần chính không phụ thuộc vào nó.
- **Phần 2 (nốt):** giữ nguyên, thay DLCS bằng mặt nạ nốt Navarra. So nốt sinh với nốt thật cùng mặt nạ bằng cùng cách tính MI ở thang nốt.
- **Phần 3 (tấn công thành viên):** giữ nguyên; làm sau phần 1 và 2.
- **Bác sĩ đọc mù:** anh đã tìm được bác sĩ (21/12). 100 cặp gồm ứng viên bản sao, cặp ngẫu nhiên và cặp ảnh sinh với ảnh thật cùng người ở nhóm N.

## Ước tính máy

- Ảnh sinh: (135 + 270 + 211) × 3 seed × khoảng 35 giây, tức khoảng 18 giờ GPU.
- VISTA3D cho 616 khối: khoảng 10 giờ.
- Tất cả chạy trên G4H4.

## Khóa

Sửa đổi này sẽ được khóa (md5) trước khi sinh lô chính và trước khi so ảnh sinh với ảnh thật.

## Chi tiết kỹ thuật định trước (bổ sung 21/12, trước khi khóa)

- **Lưới:** mỗi CT thật được lấy lại mẫu về 512×512×128 voxel phủ toàn bộ trường nhìn, hướng RAS. Cách này giống mặt nạ NVIDIA: với LIDC-IDRI-0024, Dice vùng phổi giữa CT lấy lại mẫu và mặt nạ NVIDIA là 0,944. Với bệnh nhân LIDC có nhiều chuỗi CT, chọn chuỗi có khoảng cách điểm ảnh xy trùng với danh sách NVIDIA (nhóm M); nếu không có thì lấy chuỗi nhiều lát nhất.
- **Mặt nạ** (src/build_mask.py):
  - nhãn VISTA3D 1–107, trừ các nhãn gộp 2, 16, 18, 20, 21;
  - đường thở 132: mọc vùng từ khí quản qua voxel không nhãn hoặc thuộc thùy phổi, ngưỡng nới dần từ −900 đến −800 HU, dừng khi vượt 40 mL, rồi nở 1 voxel trong mặt phẳng;
  - mọi voxel trong cơ thể (HU > −500, thành phần lớn nhất, lấp lỗ từng lát) còn lại mang nhãn 200.
  - Công thức này giữ đúng tập nhãn của 136 mặt nạ LIDC do NVIDIA làm (không có tim 115, không có tĩnh mạch phổi 119).
  - Kiểm trên LIDC-IDRI-0024: Dice thùy phổi 0,94–0,97, khí quản 0,92, khối cơ thể 0,97, đường thở 0,56.
- **Vân tay** (src/fingerprint.py): như mục "Vân tay mạch máu". Trị riêng Hessian tính bằng công thức đóng. Vùng đo lấy từ chính mặt nạ dùng để sinh ảnh. Kiểm trên CT thật, không dùng ảnh sinh: nhiễu 20 HU cho Dice 0,965; nhiễu 60 HU 0,888; dịch 3 mm 0,336; dịch 6 mm 0,115; lật trái phải 0,061.
- **Sinh ảnh:**
  - seed 0, 1, 2; 30 bước; không tăng cường mặt nạ;
  - ô giải mã 48³, num_splits 4;
  - lưu ảnh đầy đủ cho seed 0 của nhóm M và của 30 ca N rút ngẫu nhiên (để bác sĩ đọc);
  - các ảnh khác chỉ lưu bản đồ độ mạch máu, vì đĩa còn khoảng 45 GB.
- **Chọn nhóm U:** numpy default_rng(20261221).choice(875 ca, 270, replace=False), theo thứ tự tên đã sắp xếp.
- **Phân tích độ nhạy bằng mặt nạ NVIDIA:** chỉ dùng các mặt nạ cao 128 hoặc 256 lát (111 ca), vì mặt nạ cao 384 hoặc 512 lát không vừa GPU 16 GB.
- **Ngoại lệ được báo cáo, không bị loại ngầm:** ca lỗi đọc ảnh, VISTA3D không tìm ra thùy phổi, hoặc ảnh sinh không qua kiểm tra chất lượng của MAISI.

## A-1.1 (21/12, sửa lỗi trước khi so bất kỳ ảnh sinh nào với ảnh thật)

Sửa ngưỡng mọc đường thở: mọc từ −975 HU và nới dần đến −800 HU, giữ ngưỡng lỏng nhất mà phần ngoài khí quản còn ≤ 40 mL.

Lý do: ở 2 trong 3 ca đầu, ngưỡng đầu tiên −900 HU đã tràn vào nhu mô. Ví dụ LIDC-IDRI-0002 tràn 456 mL, nên mã cũ trả về đường thở rỗng. Ở −925 HU, ca này cho 10,5 mL.

Ba ca đã chuẩn bị bị xóa và làm lại từ đầu. Chưa có ảnh sinh nào trong lô chính.

## A-1.2 (21/12, chỉ đổi cách chạy, không đổi kết quả)

VISTA3D chế độ "tách mọi cơ quan" giữ xác suất của mọi nhãn trong RAM. Ở ca trường nhìn rộng (LIDC-IDRI-0048), tiến trình chiếm 14 GB trên tổng 15 GB, nên phải dừng.

Đổi sang chạy theo nhóm 25 nhãn (src/vista_chunked.py), chỉ giữ giá trị lớn nhất và nhãn tương ứng qua các nhóm. Quy tắc quyết định giữ nguyên: xác suất cắt về 0, lấy argmax, voxel nền là nơi mọi giá trị ≤ 0.

Kiểm trên LIDC-IDRI-0024: Dice bằng 1,0 với bản gốc ở 5 thùy phổi, khí quản, động mạch chủ và gan. Bộ nhớ đỉnh 4,2 GB với LIDC-IDRI-0048.

28 ca đã làm bằng bản gốc được giữ nguyên.

## A-1.3 (21/12/2026, sửa lỗi kỹ thuật, không đổi thiết kế)
Lần chạy sinh ảnh đầu (08:59 UTC) dừng ngay khi dựng sampler: `gen_batch.py` import `save_fp` từ `prep.py`, mà `prep.py` import VISTA3D, nên gói `scripts` của VISTA3D che mất gói `scripts` của MAISI ("module 'scripts' has no attribute 'sample'"). Chưa sinh khối nào. Sửa: sau import, xoá `scripts*` khỏi sys.modules và bỏ đường dẫn vista3d khỏi sys.path. Không đổi tham số sinh, seed, fingerprint hay phân tích. Log lỗi: logs/gen_fail_A13.out. Chạy lại 11:57 UTC; khối đầu LIDC-IDRI-0024 s0 QC đạt, 32,5 s.

## A-1.4 (22/12/2026, ghi khi sinh ảnh chưa xong, chưa so ảnh sinh với ảnh thật)
1. **Đính chính ngày phát hành Navarra.** Mục "Dữ kiện mới" ghi 04/2025 là sai: bản ghi DataCite của 10.5281/zenodo.21894313 ghi ngày 11/08/2026. Trọng số MAISI (rectified flow, bundle 1.0.0) phát hành 20/03/2025, nên Navarra vẫn phát hành sau và không có tên trong danh sách dữ liệu học đã đọc.
2. **Mức chắc của nhóm M.** 135 ca có tên trong danh sách mặt nạ; README của MAISI ghi tập ControlNet gồm 5.058 khối học và 1.272 khối kiểm. Ca có tên có thể nằm ở phần kiểm, nên gọi là "named patients", không gọi là "proven members".
3. **Kiểm tra vân tay trên nhiều ca (chỉ CT thật).** 15 ca M đầu và 15 ca N30 đầu theo thứ tự cohort; nhiễu Gauss 20 và 60 HU (seed 0), dịch 1,5; 3; 6 mm theo x, lật trái phải; Dice so với bản gốc, trong cùng vùng đo. Chỉ mô tả, không đổi vân tay hay tiêu chí chính.
4. **Độ chính xác dự kiến.** Với 135 và 270 ca, sai số chuẩn của AUC dưới H0 = sqrt((135+270+1)/(12*135*270)) = 0,0305, nên nửa khoảng tin cậy 95% khoảng 0,06.
