# Day 23 · State Estimation & Object Tracking · AV

- Họ tên: Tạ Công Bình
- MSSV: 2A202603628
- Nhánh chính: AV
- Dùng AI: hỗ trợ triển khai TODO và ORU, giải thích thuật toán, kiểm thử và tổng hợp báo cáo từ kết quả chạy.

Bài sử dụng mô phỏng LiDAR 10 Hz, trạng thái mỗi xe là `[px, py, vx, vy]`. Số liệu lấy từ `src/av/results.json` và các CSV trong `src/av/results/`. Các bảng metric là **trung bình 4 seed** của split và mật độ được ghi trong bảng; bảng diagnose ghi từng seed và tổng. Chênh lệch metric là phép trừ trực tiếp trên thang 0–1, không phải phần trăm tăng tương đối.

Seed tuning: `817500, 425901, 307246, 472790`. Seed eval: `47547, 757617, 541339, 476062`. Môi trường chạy: Python 3.12.9, NumPy 2.0.2, Windows AMD64. A–C đều chạy một lần và chọn theo HOTA trên tuning. D có một lượt tuning nhãn `oru` và một lượt `--final`.

## 1. Hoàn thiện tracker

Đã hoàn thiện 7 TODO và bonus ORU. Kết quả kiểm thử: **24 passed**.

| Hàm | Phần thực hiện |
|---|---|
| `kf_predict` | Mô hình vận tốc không đổi, `P' = FPFᵀ + Q`, hỗ trợ nhiễu gia tốc riêng từng trục |
| `kf_update` | Kalman gain, covariance dạng Joseph và NIS; dùng `solve` thay vì nghịch đảo trực tiếp |
| `mahalanobis_cost` | Cost bình phương theo covariance của track và R riêng từng detection, kèm gate |
| `associate` | Hungarian và greedy, trả cả chỉ số chưa ghép |
| `lifecycle_step` | Xác nhận hoặc xoá track theo `hits`, `n_init` và `max_age` |
| `two_stage_associate` | Ghép điểm cao trước, dùng điểm thấp cho các track còn lại |
| `nis_check` | NIS trung bình, tỉ lệ trong khoảng χ² 95% và kết luận độ nhất quán |
| `oru_reupdate` | Nội suy quan sát ảo và chạy lại bộ lọc sau quãng mất phép đo |

Phần cần chú ý nhất là TODO 4: gate phải được áp dụng trước khi gọi Hungarian. Ví dụ `[[0.49, 0.51], [0, 0.49]]` với ngưỡng `0.5`: nếu giải trước rồi lọc, nghiệm chéo sẽ mất một cặp; gate trước giữ được hai cặp trên đường chéo. Đây là tình huống được test kiểm tra, không phải lỗi được ghi nhận trong lịch sử làm bài. Các sửa đổi mã chỉ nằm trong khối TODO/BONUS, giữ nguyên chữ ký hàm và các tệp given.

## 2. Bộ lọc · Thí nghiệm A

**Dự đoán ban đầu:**

> Tôi dự đoán tăng r_scale so với mặc định sẽ tăng HOTA trên normal và đưa NIS gần 2 hơn vì nhiễu đo thực tế lớn hơn giả định; tăng quá cao có thể làm mất khả năng phân biệt xe gần nhau.

A thử 12 cấu hình trên normal. Nhiễu gia tốc là `Q = G diag(sigma_a²) Gᵀ`; nhiễu đo là `R = (r_scale × sigma_nominal(range))² I`. Vì vậy `r_scale=3` làm phương sai đo tăng 9 lần so với cùng khoảng cách ở mặc định.

| Cấu hình | sigma_a | r_scale | HOTA tuning normal | HOTA eval normal | NIS_mean eval normal |
|---|---:|---:|---:|---:|---:|
| Mặc định | 1 | 1 | 0.4115 | 0.3907 | 2.7190 |
| Chọn theo tuning | 8 | 3 | 0.5886 | 0.5996 | 0.5338 |

Cấu hình chọn tăng HOTA eval normal thêm **0.2089**. IDF1 tăng từ 0.4204 lên 0.7130, IDSW giảm từ 64.75 xuống 10.00. Đổi lại, RMSE vị trí tăng từ 0.2412 m lên 0.2795 m. Trong bài này, giữ đúng danh tính qua nhiều khung mang lại lợi ích lớn hơn việc giảm riêng sai số vị trí của các cặp đã ghép.

NIS của cấu hình chọn thấp hơn 2 một lượng **1.4662**, thuộc nhóm `underconfident` theo ngưỡng TODO 7. Tỉ lệ trong khoảng χ² 95% là 0.8702. Không thể nói bộ lọc đã được hiệu chỉnh thống kê tốt chỉ vì HOTA cao. Cấu hình có NIS tuning gần 2 nhất trên lưới là `(8, 1)`, NIS 2.3695 nhưng HOTA chỉ 0.5180, thấp hơn 0.5886 của cấu hình được chọn.

So hai ô có cùng tỉ lệ `sigma_a/r_scale = 1` (tại cùng khoảng cách, tỉ lệ độ lệch chuẩn quá trình/đo cũng không đổi):

| Cấu hình | Split, mật độ | HOTA | NIS_mean |
|---|---|---:|---:|
| sigma_a=1, r_scale=1 | tuning, normal | 0.4115 | 2.6998 |
| sigma_a=2, r_scale=2 | tuning, normal | 0.5504 | 1.1998 |

HOTA tăng 0.1389 và NIS giảm 1.5000 dù tỉ lệ không đổi. Giữ tỉ lệ Q/R không làm toàn bộ tracker bất biến: covariance khởi tạo vận tốc vẫn cố định, độ lớn S và gate thay đổi, từ đó thay đổi các cặp được ghép. NIS cũng chỉ tính trên các cặp qua gate và đã ghép; gate cắt bớt sai lệch lớn còn ghép nhầm có thể làm NIS tăng.

Dự đoán đúng ở hướng tăng HOTA khi tăng mức nhiễu khai báo. Phần “đưa NIS gần 2 hơn” chỉ đúng một phần: NIS đi từ quá cao xuống quá thấp. Hiệu quả của R phải xét cùng Q; chẳng hạn ở `sigma_a=8`, tăng `r_scale` từ 2 lên 3 tăng HOTA tuning từ 0.5842 lên 0.5886, còn ở `sigma_a=2` chỉ tăng từ 0.5504 lên 0.5508. Kết quả chưa chứng minh tăng R quá cao luôn làm HOTA giảm như lo ngại ban đầu.

## 3. Liên kết · Thí nghiệm B

**Dự đoán ban đầu:**

> Tôi dự đoán ByteTrack tăng HOTA và IDF1 trên normal nhờ giữ xe có detection điểm thấp khi bị che; Hungarian có thể chỉ hơn greedy ít khi gate đã loại phần lớn ứng viên, còn dense dễ ghép nhầm hơn.

B giữ `sigma_a=8, r_scale=3` từ A. Mỗi ô dưới đây là trung bình 4 seed **eval**.

| Bậc | HOTA normal | IDF1 normal | IDSW normal | HOTA dense | IDF1 dense | IDSW dense |
|---|---:|---:|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5422 | 0.6194 | 11.75 | 0.5093 | 0.6062 | 16.75 |
| Mahalanobis · greedy · 1 tầng | 0.5438 | 0.6175 | 20.75 | 0.5097 | 0.6154 | 29.75 |
| Mahalanobis · Hungarian · 1 tầng | 0.5501 | 0.6292 | 21.75 | 0.5040 | 0.5968 | 26.25 |
| Mahalanobis · Hungarian · ByteTrack | 0.5996 | 0.7130 | 10.00 | 0.5520 | 0.6687 | 18.50 |
| Euclid 2 m · Hungarian · ByteTrack | 0.5829 | 0.6774 | 8.00 | 0.5414 | 0.6376 | 14.75 |

Trong các cặp chỉ khác một thành phần, **thêm ByteTrack vào Mahalanobis + Hungarian** tăng HOTA nhiều nhất: **0.0495 ở normal** và **0.0480 ở dense**. Ở normal, FN giảm từ 1296.00 xuống 1148.00, IDSW từ 21.75 xuống 10.00, còn FP tăng từ 1.50 lên 3.25. Detection yếu giúp giữ track khi phép đo tốt bị gián đoạn, nhưng vẫn có rủi ro nhận nhầm. Không cho detection điểm thấp mở track mới giúp hạn chế rủi ro đó.

Đổi greedy sang Hungarian với cùng Mahalanobis một tầng tăng HOTA normal **0.0063** và IDF1 **0.0117**, nhưng IDSW tăng 1.00. Hungarian tối ưu tổng cost trong khung hiện tại, không tối ưu trực tiếp danh tính của cả chuỗi. Chênh lệch nhỏ phù hợp với khả năng nhiều track sau gate chỉ còn ít ứng viên; bài chưa đo số ứng viên từng hàng nên đây là giải thích cơ chế, không phải thống kê đã kiểm chứng.

Ở dense, Hungarian một tầng giảm HOTA **0.0057** so với greedy. Vì thế dự đoán về lợi ích của Hungarian chỉ đúng trên normal. Kết luận ByteTrack có ích vẫn giữ nguyên ở cả hai mật độ. Khi đã dùng Hungarian + ByteTrack, đổi Euclid sang Mahalanobis tăng HOTA 0.0167 ở normal và 0.0106 ở dense, nhưng IDSW cũng cao hơn. Mahalanobis có lợi theo HOTA trong điều kiện này, không thắng mọi metric.

Runner chọn Mahalanobis + Hungarian + ByteTrack nhờ HOTA **tuning normal 0.5886**, cao nhất trong các bậc B trên mật độ dùng để chọn.

## 4. Vòng đời · Thí nghiệm C

**Dự đoán ban đầu:**

> Tôi dự đoán max_age dài hơn giảm IDSW trên normal vì track sống qua quãng bị che; n_init nhỏ giúp xác nhận xe sớm nhưng có thể tăng FP do xác nhận cả detection giả.

C thử 9 tổ hợp. Cấu hình chọn là `n_init=1, max_age=10`, HOTA tuning normal **0.6089**, so với 0.5886 của mặc định C.

| Cấu hình | Split, mật độ | HOTA | MOTA | IDF1 | FP | FN | IDSW |
|---|---|---:|---:|---:|---:|---:|---:|
| n_init=3, max_age=10 | eval, normal | 0.5996 | 0.6051 | 0.7130 | 3.25 | 1148.00 | 10.00 |
| n_init=1, max_age=10 | eval, normal | 0.6139 | 0.6281 | 0.7130 | 47.25 | 1034.00 | 14.25 |

Xác nhận ngay làm giảm FN 114.00 và tăng HOTA 0.0143, nhưng FP tăng 44.00, IDSW tăng 4.25. Dự đoán về đánh đổi của `n_init` nhỏ đúng: bắt được xe sớm hơn nhưng cũng xác nhận cả các phép đo giả hoặc chưa ổn định.

Ảnh hưởng của `max_age`, giữ `n_init=1`, trên **tuning normal**:

| max_age | HOTA | FP | FN | IDSW |
|---:|---:|---:|---:|---:|
| 3 | 0.5431 | 25.50 | 1107.00 | 19.50 |
| 10 | 0.6089 | 33.50 | 1019.00 | 11.75 |
| 40 | 0.5829 | 74.75 | 951.00 | 28.00 |

Tăng từ 3 lên 10 bước giúp giữ ID, nhưng tăng tiếp lên 40 lại làm IDSW và FP tăng. Track cũ sống lâu có thể nhận nhầm phép đo của xe khác. Dự đoán “max_age dài hơn giảm IDSW” vì vậy không đúng cho mọi mức. Xe buýt dừng 7 giây cũng không có nghĩa mỗi xe phía sau bị mất phép đo liên tục đúng 7 giây. Tham số được chọn là 10 bước, khoảng 1 giây, và `output_coast=0` nên giữ track trong bộ nhớ không đồng nghĩa luôn xuất vị trí dự đoán lúc mất đo.

## 5. Lỗi còn lại · Diagnose và dữ liệu trình xem

Diagnose được chạy sau D-final, với cấu hình **ORU**, trên **tuning normal**. Đây là số đếm sự kiện, không phải trung bình metric.

| Seed | Đổi ID | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 817500 | 6 | 1 | 3 | 2 | 5 | 1 | 0 | 1 |
| 425901 | 18 | 4 | 10 | 4 | 17 | 1 | 7 | 2 |
| 307246 | 16 | 3 | 8 | 5 | 12 | 4 | 1 | 3 |
| 472790 | 13 | 7 | 6 | 0 | 11 | 2 | 2 | 0 |
| **Tổng** | **53** | **15** | **27** | **11** | **45** | **8** | **10** | **6** |

Nhóm nhiều nhất là `gap_2_10`: **27/53 sự kiện**, khoảng 50.9%, tương ứng khoảng cách giữa hai lần ghép từ 0.2 đến 1.0 giây. Xe máy chiếm **45/53**, khoảng 84.9%. Hai cờ ngữ cảnh có 10 sự kiện cặp xe máy và 6 sự kiện sau che khuất; một sự kiện mang cả hai cờ nên không cộng chúng như hai nhóm độc lập. Phần lớn sự kiện không thuộc hai cờ này. Diagnose dùng phép ghép đơn giản hơn CLEAR-MOT nên số đổi ID có thể khác cột `IDSW` của metric.

Ví dụ trong `diagnose_tuning_events.csv`: **seed 817500, t=3.1 s, actor 10 (bike), ID 8 → 12, gap_steps=29, after_occlusion=True**. Khoảng cách từ lần ghép trước là 2.9 giây; đó không phải khẳng định xe bị che hoàn toàn suốt 2.9 giây.

![Actor 10 đổi từ track 8 sang 12; ba khung trích từ dữ liệu trình xem](img/817500_actor10_oru.png)

Hình trên dựng lại vị trí từ dữ liệu nhúng trong `view_tuning0_normal.html`, không phải ảnh chụp giao diện 3D. Vòng xanh là actor 10, dấu đỏ là track 8, dấu tím là track 12. Tại 0.2 s, track 8 gần actor 10; tới 1.6 s nó nằm sát actor 4. Tại 3.1 s, actor 10 ở khoảng `(59.515, 1.814)`, track 12 ở `(59.487, 2.421)`, trong khi track 8 vẫn nằm gần actor 4 tại `(62.346, 3.709)`. ID cũ đã bám sang vật khác, thay vì chỉ biến mất rồi được khôi phục.

Có thể mở lại bằng `python run_lab.py view --mssv 2A202603628 --index 0`, rồi xem quanh 0.2, 1.6 và 3.1 giây. Tracker hiện chỉ dùng vị trí, vận tốc và covariance, chưa có đặc trưng nhận dạng hay phân lớp trong cost. Muốn giảm kiểu nhầm này cần thêm thông tin như kích thước, loại phương tiện, đặc trưng hình dạng LiDAR hoặc lịch sử liên kết dài hơn. ORU không tự tìm lại danh tính nếu bước ghép đã chọn sai đối tượng.

## 6. Thí nghiệm D · Bật ORU

**Giả thuyết ban đầu:**

> Tôi dự đoán bật ORU trên cấu hình C sẽ tăng HOTA và IDF1 sau quãng mất dấu nhờ sửa lại vận tốc từ quan sát mới; hiệu quả có thể giảm khi xe máy đổi hướng trong lúc bị che.

Chỉ có một lượt tuning, nhãn `oru`, dùng `configs/D-oru.json`:

```json
{
  "oru": true
}
```

Thay đổi duy nhất so với C là bật ORU. Cấu hình nền giữ `sigma_a=8`, `r_scale=3`, Mahalanobis, Hungarian, ByteTrack, `n_init=1`, `max_age=10`, `output_coast=0`.

| Cấu hình | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense |
|---|---:|---:|---:|---:|
| C-chosen | 0.6089 | 0.5842 | 0.6139 | 0.5855 |
| oru | 0.6064 | 0.5836 | 0.6148 | 0.5885 |

Trên tuning, ORU giảm HOTA **0.0025 ở normal** và **0.0006 ở dense**. Vì vậy đây không phải cấu hình cải thiện HOTA tuning. Nhãn đã chốt là `oru`, giữ phép thử ORU làm cấu hình D và phần bonus dù mức HOTA tuning thấp hơn nền; không có nhãn tuning khác và không chọn lại sau khi xem eval.

| Split | Mật độ | Cấu hình | IDF1 | IDSW |
|---|---|---|---:|---:|
| tuning | normal | C-chosen | 0.7137 | 11.75 |
| tuning | normal | oru | 0.7114 | 13.75 |
| tuning | dense | C-chosen | 0.6931 | 25.00 |
| tuning | dense | oru | 0.6987 | 25.75 |
| eval | normal | C-chosen | 0.7130 | 14.25 |
| eval | normal | oru | 0.7216 | 13.50 |
| eval | dense | C-chosen | 0.7104 | 25.75 |
| eval | dense | oru | 0.7121 | 21.75 |

Eval thuận lợi hơn: HOTA tăng 0.0009 ở normal và 0.0030 ở dense; IDF1 tăng 0.0086 và 0.0017. Tuy nhiên mức tăng nhỏ và không cùng chiều với HOTA tuning. Giả thuyết chỉ được ủng hộ một phần trên bộ seed này, chưa đủ để kết luận ORU luôn tốt hơn.

ORU nội suy đường thẳng giữa hai quan sát thật. Khi xe di chuyển đều, quan sát ảo có thể sửa lại vận tốc sau mất đo; khi xe lượn hoặc đổi làn, đường thẳng có thể không mô tả đúng chuyển động. Ví dụ ở mục 5 cho thấy giới hạn khác: sửa trạng thái không giải quyết được mọi lỗi ghép danh tính.

## 7. Khi các metric kể hai câu chuyện khác nhau

Ví dụ rõ nhất là D trên **eval dense**:

| Metric | C-chosen | oru | Chênh lệch oru − C |
|---|---:|---:|---:|
| MOTA | 0.6252 | 0.6186 | -0.0066 |
| IDF1 | 0.7104 | 0.7121 | +0.0017 |
| HOTA | 0.5855 | 0.5885 | +0.0030 |
| FN | 1336.75 | 1368.25 | +31.50 |
| FP | 44.25 | 43.50 | -0.75 |
| IDSW | 25.75 | 21.75 | -4.00 |
| DetA | 0.5944 | 0.5856 | -0.0088 |
| AssA | 0.5783 | 0.5937 | +0.0154 |

MOTA tính cả FN, FP và IDSW; FN tăng nhiều hơn phần giảm lỗi FP và IDSW nên MOTA giảm. AssA và IDF1 tăng cho thấy chất lượng liên kết danh tính tốt hơn theo các thước đo này, dù vẫn bỏ sót nhiều hơn. HOTA cân bằng phát hiện với liên kết nên tăng nhẹ. Chỉ nhìn MOTA sẽ bỏ qua phần cải thiện về danh tính, còn chỉ nhìn IDF1/HOTA sẽ bỏ qua phần mất recall.

## 8. Bonus ORU và khả năng tái lập

ORU đã qua hai test bonus, được thử trên tuning trước lần D-final duy nhất và được đo ở cả normal/dense như mục 6. Hàm khôi phục snapshot sau lần update thật cuối cùng, rồi thực hiện `gap` bước predict/update với `z_i = z_last + (z_new - z_last) × i/gap`.

ORU chỉ được gọi khi một track có sẵn được ghép lại sau gián đoạn (`gap >= 2`). Với `max_age=10`, nếu không được ghép lại thì track bị xoá khi số bước mất đo vượt 10; ORU không xử lý tuỳ ý các quãng che dài. Trong 53 sự kiện đổi ID của diagnose, 27 sự kiện có gap 2–10 bước, 15 sự kiện có gap 1 và 11 sự kiện có gap trên 10. Đây là phân bố khoảng cách giữa các lần ghép theo ground truth, không phải số lần ORU được gọi hay độ dài che khuất liên tục. Không thể lấy nó làm số đếm trực tiếp hiệu quả ORU.

Các kết quả giữ nguyên từ chương trình. `runs.csv` giữ cả lượt `check` lỗi bảng mã ban đầu; lỗi in tiếng Việt được xử lý bằng UTF-8. Không sửa runner, test, mô phỏng, metric hoặc verifier. Lệnh kiểm tra tái lập trước khi nộp, chạy trong `src/av/`:

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
python verify.py --mssv 2A202603628 --rerun
```

Kết quả kiểm cuối: **0 FAIL · 0 WARN · 18 OK**. Verifier xác nhận 24 test qua, tệp given khớp bản gốc, đúng thứ tự dự đoán và đủ tệp nộp. A (12 cấu hình), B (10 cấu hình), C (9 cấu hình) cùng một lượt D tuning và eval cấu hình chốt ở normal/dense đều tái lập khớp. Đầu ra đầy đủ lưu tại [2A202603628_verify.txt](2A202603628_verify.txt).
