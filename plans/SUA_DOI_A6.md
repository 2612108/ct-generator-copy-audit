# A-6 (KHÓA 29/12/2026 07:48 giờ Việt Nam): MAISI có khử nhiễu phim của bệnh nhân có tên tốt hơn phim khác không

Anh Tuyến đồng ý làm thí nghiệm này ngày 28/12/2026, sau phản biện thử ngày 27/12 (góp ý: thêm một mốc suy luận thành viên theo sai số khử nhiễu). Đây là phân tích **thêm sau**; không thay kết quả chính A-1.

## Câu hỏi
Khi đưa phim thật đã thêm nhiễu cho mô hình đã phát hành, sai số khử nhiễu ở 135 bệnh nhân có tên (M) có thấp hơn 270 bệnh nhân LIDC không có tên (U) không? Nếu có, mô hình "quen" các phim đó hơn. Câu hỏi này khác S và MI: nó đo mức quen với phim thật, không đo ảnh sinh ra có giống bệnh nhân hay không.

## Đã biết gì khi viết
- Đã xem mọi kết quả A-1 đến A-5 và phần đọc của bác sĩ: AUC(MI, M so với U) 0,555 (0,497–0,610); S của MAISI gốc cao nhất 0,111; mô hình học thêm 800 bước chép rõ 20 ca được dạy.
- Hàm mất mát lúc học thêm giảm từ khoảng 0,5–0,6 xuống dưới 0,3, nên mô hình 800 bước chắc chắn có sai số thấp ở ca được dạy.
- **Chưa tính** sai số khử nhiễu của bất kỳ bệnh nhân nào trong danh sách 616 ca bằng mô hình gốc. Mã mới chỉ chạy trên một khối giả và số mô phỏng.

## Nhóm (giữ nguyên danh sách đã khóa, results/cohort.json)
- **M:** 135 ca LIDC có tên trong tệp của MAISI. **U:** 270 ca LIDC không có tên; ước khoảng 287/875 (33%) trong nhóm này cũng đã được học. **N:** 211 ca Navarra, phát hành sau MAISI.
- So sánh chính là **M với U, trong cùng bộ LIDC**. So với N khác bộ dữ liệu, chỉ mô tả, không diễn giải thành thành viên.

## Đầu vào, giống nhau cho mọi ca
- CT thật trên đúng lưới 512×512×128 của A-1, cùng chuỗi phim, kiểm lại kích thước, khoảng cách voxel và vân tay (Dice với vân tay đã lưu > 0,999).
- Nén bằng bộ mã hóa của MAISI: trung bình hậu nghiệm, nhân hệ số của mô hình (như A-2).
- Mặt nạ của chính ca đó, tạo bằng VISTA3D như nhau ở cả ba nhóm (A-1). **Không** dùng mặt nạ của NVIDIA, vì chỉ nhóm M có, sẽ làm hai nhóm khác nhau về nguồn mặt nạ.
- Năm mức nhiễu t = 100, 300, 500, 700, 900 (thang 1.000); năm mẫu nhiễu, seed 20261230 đến 20261234, tạo trên CPU, dùng chung cho mọi ca và mọi mô hình.
- Sai số: trung bình |vận tốc dự đoán − (ảnh − nhiễu)|, đúng hàm mất mát L1 đã dùng lúc học, tính trong vùng cơ thể (nhãn > 0).

## Tiêu chí chính (một con số)
Điểm mỗi ca = −(trung bình của log sai số trên 25 lần đo). **AUC của điểm đã hiệu chỉnh, M so với U**, khoảng tin cậy 95% bootstrap theo bệnh nhân (2.000 lần, seed 20261230), mỗi lần tính lại phần hiệu chỉnh.

**Hiệu chỉnh:** hồi quy tuyến tính của điểm theo nhóm và 8 biến: log mức nhiễu và bình phương của nó, log độ dày lát, log khoảng cách lát gốc, log cỡ điểm ảnh, log thể tích phổi, máy GE hay không, có tiêm thuốc cản quang hay không. Trừ phần do 8 biến, giữ phần do nhóm. Mức nhiễu đo trên CT thật ở mô mềm. Thiếu độ dày lát thì dùng khoảng cách lát gốc và báo số ca thiếu.

**Độ mạnh (mô phỏng, 60 lần mỗi tình huống):** nửa khoảng tin cậy khoảng 0,06. Nếu không có hiệu ứng, 2–3% số lần báo nhầm. Nếu thành viên lệch 0,5 độ lệch chuẩn, AUC trung bình 0,59 (do nhóm U lẫn thành viên) và phát hiện được 87%.

## Đối chứng dương
- Dùng mô hình đã học thêm 800 bước mỗi bệnh nhân (A-2, tệp ck.pt), 20 ca được dạy và 20 ca giữ lại. **Không huấn luyện thêm.**
- Phép đo được coi là dùng được nếu AUC (chưa hiệu chỉnh, vì chỉ 40 ca cùng bộ) có cận dưới > 0,5.
- Báo kèm: cùng 40 ca ở mô hình gốc (phải gần 0,5); mức đổi sai số từng ca so với mô hình gốc.
- **Thang độ nhạy (mô tả):** trọng số nội suy giữa mô hình gốc và mô hình 800 bước, tỉ lệ 0,1; 0,25; 0,5; 1. Nó cho biết phép đo bắt được từ mức nào, nhưng không phải là một liều huấn luyện thật.

## Phụ, chỉ mô tả
AUC chưa hiệu chỉnh; hiệu chỉnh bằng cách đánh trọng số (như posthoc_fable); vùng phổi và cả khối; từng mức nhiễu; độ nhạy ở 5% báo nhầm; chênh lệch sai số theo phần trăm; AUC và cận trên quy đổi nếu U không lẫn thành viên (chia cho 1 − 287/875, giả định cả nhóm M đã được học); M và U so với N; bảng trung vị các biến theo nhóm. Không hiệu chỉnh nhiều so sánh.

## Câu kết luận định trước
| Kết quả | Được viết |
|---|---|
| **D.** Đối chứng dương không đạt | Phép đo không chứng tỏ được là hoạt động; không kết luận gì về MAISI |
| **A.** Cận dưới > 0,5 | Mô hình khử nhiễu phim của ca có tên tốt hơn, sau hiệu chỉnh. Phù hợp với dấu vết của việc học; **không** chứng minh ảnh sinh chép bệnh nhân, và không loại trừ khác biệt chọn ca còn sót |
| **B.** Khoảng tin cậy chứa 0,5 | Không thấy bằng chứng; nêu cận trên. Không viết "không có rò rỉ" |
| **C.** Cận trên < 0,5 | Ca có tên khử nhiễu kém hơn; coi là khác biệt giữa hai nhóm, không phải bằng chứng riêng tư |

Nếu kết quả chưa hiệu chỉnh và đã hiệu chỉnh khác nhau, bài nêu cả hai, kết luận theo bản đã hiệu chỉnh.

## Hạn chế biết trước
Danh sách thành viên thật không công bố; nhóm M có thể gồm ca kiểm của NVIDIA; nhóm U lẫn thành viên nên hiệu ứng bị làm nhẹ. Bộ mã hóa cũng có thể đã học LIDC. Mặt nạ của mình không phải mặt nạ lúc học. Đối chứng dương là mức nhớ mạnh; đạt ở đó không có nghĩa bắt được mức nhớ yếu. Chỉ dùng một kiểu tấn công đơn giản, không có mô hình tham chiếu.

## Chạy
- src/a6_run.py that (GPU, từng ca, dừng rồi chạy tiếp được, không in sai số) rồi src/a6_analyze.py that, **mỗi bước một lần**. Cả hai tự dừng nếu chưa có LOCK_A6.md5; bước phân tích tự dừng nếu đã có results/loss_A6.json hoặc còn ca chưa chạy mà không ghi lỗi.
- Ca lỗi ghi vào out/a6/loi.txt, báo trong bài, không thay ca khác.
- Kết quả nào cũng đưa vào bài.
