# Báo cáo Lab Day 21: Cảm biến, hệ toạ độ và thời gian

Log mô phỏng MSHV **202603762**, sinh bằng `python run.py gen-data --mshv 202603762`. MSHV lấy từ tên kho dự án vì `MSHV.txt` ban đầu trống. Các bảng bên dưới dùng log cá nhân đã kiểm tra mã băm. P1 và P2 phục vụ bộ kiểm thử công khai.

## 1. Dự đoán

| # | Câu hỏi | Dự đoán và lý do |
|---|---|---|
| 1 | Vì sao robot đứng yên mà điểm LiDAR vẫn lệch? | Sai góc lắp hoặc vị trí lắp khiến cùng một điểm có toạ độ camera khác khi đổi hệ từ LiDAR. |
| 2 | Vì sao khi chạy thì lệch thêm? | Timestamp LiDAR lệch làm odometry cung cấp pose ở thời điểm khác lúc đo. |
| 3 | Loại lệch nào đổi theo khoảng cách? | Dịch ngang tạo lệch pixel xấp xỉ tỉ lệ với nghịch đảo độ sâu. Xoay nhỏ tạo thành phần gần như hằng. |
| 4 | Loại lệch nào đổi theo vận tốc? | Sai timestamp tạo độ dời cọc trong hệ thế giới xấp xỉ v·Δt khi chạy thẳng đều. |
| 5 | Đo τ rõ nhất ở đoạn nào? | S3, vì quay 90°/s làm hướng nhìn thay đổi nhiều theo sai lệch thời gian. |
| 6 | Khi mất GNSS 30 s, tin nguồn nào nhất? | Encoder, vì robot đi thẳng và sai số tích phân IMU có thể tăng theo bình phương thời gian. |

## Cấu trúc log và pipeline

| Tệp của log cá nhân | Nội dung |
|---|---|
| `meta.json`, `calib.json` | MSHV, seed, các đoạn S0–S3, vị trí cọc và mã băm tệp. Calib chứa kích thước ảnh, nội và ngoại tham số. |
| `camera.csv`, `camera_frames.csv` | 2.637 phát hiện cọc và 626 khung ảnh. Dữ liệu phát hiện có `pole_id`, `(u, v)` ở độ cao 0,9 m, `v_foot` ở chân cọc và hai timestamp `t_meas`, `t_recv`. Tệp khung ảnh gồm cả khung không thấy cọc. |
| `lidar.npz` | 338.278 điểm trong 209 vòng quét. Mỗi điểm có `(x, y, z, t_rel)`, nhãn tường/cọc và chỉ số vòng quét. `scan_stamp` ghi mốc của từng vòng quét. |
| `odom.csv`, `imu.csv`, `gnss.csv` | Pose `(x, y, yaw)` của robot, tốc độ góc và gia tốc thân xe, vị trí GNSS. |
| `outage.npz` | Thí nghiệm phụ 30 s mất GNSS, có IMU, encoder, mẫu GNSS cuối, điều kiện đầu và mốc vị trí để tính sai số. |

Hệ đế `{B}` và LiDAR `{L}` quy ước x ra trước, y sang trái, z lên. Camera `{C}` theo hệ optical với x sang phải, y xuống, z ra trước. Đổi trục camera sang body dùng `(x_B, y_B, z_B) = (z_C, −x_C, −y_C)`. `T_A_B` đưa điểm từ `{B}` sang `{A}`. Camera dùng ảnh 1280 × 720, `fx = fy = 800 px`, `(cx, cy) = (640, 360) px` và năm hệ số méo bằng 0. Calib ban đầu có `T_B_L = [I, (0, 0, 0.9)]` và `T_B_C = [R_B_from_C, (0.3, 0, 0.6)]`, độ dịch tính bằng mét. Bán kính cọc là 0,10 m. [Quy ước hệ trục](../docs/FRAMES.md) · [Đặc tả log](../docs/CONTRACTS.md).

| Bước | Hàm hoàn thiện | Phép tính |
|---|---|---|
| CP1 | `stream_stats`, `sample_age`, `integrate_gyro`, `dead_reckon` | Trung vị chu kỳ, truy mẫu gần nhất trong quá khứ và tích phân hình thang. |
| CP2 | `project`, `backproject`, `ray`, `depth_from_ground`, `reprojection_rmse` | Chiếu pinhole bằng `u = fx·X/Z + cx`, `v = fy·Y/Z + cy` cho `Z > 0`. Dùng tia chuẩn hoá và `Z = fy·h/(v − cy)` cho điểm trên mặt đất dưới chân trời. |
| CP3 | `make_T`, `rot_z`, `inv_T`, `lidar_to_camera_T` | Dựng ma trận cứng, nghịch đảo bằng `[Rᵀ, −Rᵀt]`, rồi tính `T_C_L = inv_T(T_B_C) @ T_B_L`. |
| CP4 | `pole_residuals`, `classify_offset`, `refine_extrinsics` | Ghép tâm theo cọc ở S0, khớp `Δu = a + b/Z` và quét lưới hai bước để tối thiểu RMS pixel. |
| CP5 | `interp_pose`, `project_center_at_camera_time`, `estimate_tau`, `world_shift`, `deskew_scan` | Nội suy pose sau khi tháo bước nhảy góc, đổi `{L} → {B} → {W} → {B} → {C}` tại đúng mốc đo, quét τ và bù chuyển động trong vòng quét. |

## 2. Cảm biến (CP1)

| Luồng | Tần số đo (Hz) | Mất mẫu (mốc đầu, độ dài) | Độ cũ p95 tại mốc ảnh (ms) |
|---|---:|---|---:|
| Camera | 30,011 | (6,407001 s, 66,766 ms) và (14,306996 s, 66,634 ms) | — |
| LiDAR | 9,999 | 0 khoảng | 79,662 |
| Odom | 100,000 | 0 khoảng | 9,822 |
| IMU | 200,000 | 0 khoảng | — |
| GNSS | 10,000 | (11,950 s, 3,100 s) | 2.018,538 |

Sau 30 s mất GNSS, sai số vị trí là **24,712 m** với IMU, **0,228 m** với encoder và **45,000 m** khi giữ mẫu GNSS cuối. Bias gia tốc gần hằng `b` tích phân thành sai số vận tốc `b·t` và sai số vị trí `½·b·t²`. Trong S0, yaw tích phân trôi −0,03144 rad trong khoảng 4,595 s. [Số đo CP1](../results/cp1_sensors.json) · [Hình trôi IMU](../results/fig_cp1_drift.png).

## 3. Bảng chẩn đoán (CP4, CP5)

| Thông số hiệu chỉnh | Ước lượng | Cách kiểm chứng | Nơi áp dụng |
|---|---:|---|---|
| Yaw LiDAR quanh +z của `{B}` | **−1,0462°** | Ở S0, thành phần hằng của `Δu` là −14,638 px. Dấu âm tương ứng quay thuận chiều kim đồng hồ khi nhìn từ trên. | Cập nhật `R_B_L` trong calib. |
| Dịch ngang LiDAR theo +y của `{B}` | **−2,4351 cm** | Hệ số theo `1/Z` là −25,881 px·m. Cọc ở 5,715 m lệch −19,190 px, cọc ở 29,747 m lệch −15,491 px. Dấu âm tương ứng dịch sang phải robot. | Cập nhật `t_B_L` trong calib. |
| Độ trễ dấu thời gian LiDAR `Δt = τ` | **+81,50 ms** | Cực tiểu tổng bình phương residual pixel của S1–S3. Kiểm tra độc lập theo `Δx/v` cho **81,34 ms** ở S1 và **80,90 ms** ở S2. | Sửa mốc đầu vòng quét ở driver hoặc pipeline. Nội suy pose tại `scan_stamp − 0,08150 s + t_rel` và `t_meas`. |

RMS tái chiếu của **5 tâm cọc trung bình** khi đứng yên giảm từ **16,7816 px xuống 0,0705 px** sau khi hiệu chỉnh yaw và dịch ngang. Lưới tìm kiếm dùng phép chiếu pinhole đầy đủ, có tính đến khoảng cách 0,30 m giữa camera và LiDAR theo x. Quy trình giữ `T_B_C` theo quy ước lab và ghi `T_B_L` đã sửa. [Số đo S0](../results/cp4_extrinsics.json) · [Đồ thị Δu theo 1/Z](../results/fig_cp4_du_vs_Z.png) · [Calib đã sửa](../results/calib_corrected.json).

| Đoạn | Vận tốc theo odom (m/s) | Dịch dọc x trong `{W}` nếu τ = 0 (cm) | Dịch dọc x sau bù τ (cm) |
|---|---:|---:|---:|
| S1 | 1,49990 | +12,200 | −0,156 |
| S2 | 0,75013 | +6,069 | −0,145 |

Vận tốc tăng **1,9995 lần** từ S2 sang S1 và độ dời cọc trước bù tăng **2,0104 lần**, theo `Δx ≈ v·Δt`. Đây là quan hệ theo mét trong hệ thế giới. Sai số pixel còn phụ thuộc độ sâu và vị trí cọc trong ảnh. [Số đo CP5](../results/cp5_time.json).

| Đoạn | Số cặp | RMS với calib ban đầu, τ = 0 (px) | RMS sau sửa calib, τ = 0 (px) | RMS sau sửa calib và bù 81,50 ms (px) |
|---|---:|---:|---:|---:|
| S0, đứng yên | 690 | 16,771 | 0,858 | 0,913 |
| S1, 1,50 m/s | 824 | 20,162 | 8,183 | 0,955 |
| S2, 0,75 m/s | 511 | 16,838 | 1,108 | 0,945 |
| S3, quay 90°/s | 73 | 157,148 | 133,678 | 1,265 |

Bảng dùng từng cặp LiDAR–camera, nên RMS S0 ở đây khác RMS trên 5 tâm cọc đã lấy trung bình. Cột calib ban đầu được tính thêm bằng `tau_cost(log, log.calib, 0.0, segment)`. Hai cột sau lấy từ `rms_px_by_segment_tau0` và `rms_px_by_segment_tau_est`. [Số đo CP5](../results/cp5_time.json) · [Đồ thị quét τ](../results/fig_cp5_cost.png).

## 4. Khả năng xác định tham số

1. Với robot đứng yên, phép chiếu chỉ quan sát tích `inv_T(T_B_C) @ T_B_L`. Cùng nhân hai ngoại tham số ở bên trái với một phép đổi hệ cứng sẽ triệt tiêu phép đổi ấy trong tích. Lab cố định `T_B_C` để quy phần hiệu chỉnh về `T_B_L`.
2. Đường S0 dùng cố định 675 cặp hợp lệ trên toàn dải thô. RMS chỉ dao động 0,815–0,923 px do nhiễu đo và nhiễu pose khi robot đứng yên. Quanh đáy lưới thô của từng đoạn, thử τ lệch ±20 ms làm S2 tăng từ 0,933 px lên 0,953–0,963 px, S1 từ 0,946 px lên 2,299–2,327 px và S3 từ 1,531 px lên 31,511–34,257 px. S3 nhạy nhất vì lệch 20 ms đổi hướng nhìn khoảng 1,8° ở 90°/s. [Đường chi phí S0–S3](../results/cp5_time.json) · [Hình quét τ](../results/fig_cp5_cost.png).
3. Log đứng yên với cọc ở nhiều độ sâu đủ để ước lượng yaw và dịch ngang tương đối theo mô hình lab. Độ trễ chỉ quan sát được khi pose thay đổi. Một lượt hậu kiểm sau va chạm có thể dùng S0 với cọc gần và xa, hai mức vận tốc khi chạy thẳng để đối chiếu `Δx/v`, và một đoạn quay có đủ cọc chung để khớp τ.
4. Với calib ban đầu, thuật toán cho τ = **94,00 ms**, cao hơn **12,50 ms** so với khi dùng calib đã sửa. Trong lúc chuyển động, thay đổi τ có thể bù một phần góc lệch hoặc độ dịch trong sai số pixel. Ước lượng extrinsics ở S0 trước giúp giảm sự lẫn lộn này. [Số đo CP5](../results/cp5_time.json).

## 5. Bốn lỗi cài sẵn

| Lỗi | Kết quả test trước khi sửa | Nguyên nhân và cách sửa |
|---|---|---|
| B1 `camera.normalize` | Pixel `(720, 400)` cho `(0.45, −0.30)`. Giá trị dự kiến là `(0.10, 0.05)`. | Đảo `cx` và `cy`. Lấy `cx` từ `K[0,2]`, `cy` từ `K[1,2]`. Bài thử với tâm ảnh có `cx = cy` sẽ che lỗi này. |
| B2 `frames.chain` | Cột dịch của `chain(A, B)` là `(1, 2, 0)`. Giá trị dự kiến xấp xỉ `(−1, 0, 0)`. | Tích bị đảo thứ tự. Cập nhật `out = out @ T` để biểu diễn `A @ B`. |
| B3 `frames.R_B_from_C` | `(1, 0.5, 10)` đổi thành `(10, +1, −0.5)`. Giá trị dự kiến là `(10, −1, −0.5)`. | Trục y của body cùng dấu x của camera trong mã cũ. Áp `y_B = −x_C`. |
| B4 `timing.camera_time` | Trả `[1.03, 2.03] s`. Giá trị dự kiến là `[1.00, 2.00] s`. | Dùng thời điểm nhận ảnh `t_recv`. Chọn `t_meas` ở giữa phơi sáng. |

## 6. Đối chiếu dự đoán

1. S0 giảm từ 16,7816 xuống 0,0705 px khi chỉnh ngoại tham số trên các tâm cọc trung bình.
2. Sau khi cố định ngoại tham số, riêng bù thời gian giảm RMS S1 từ 8,183 xuống 0,955 px.
3. Mô hình `Δu = a + b/Z` cho cả hai thành phần. Số hạng hằng là −14,638 px và phần theo độ sâu chênh xấp xỉ 3,66 px giữa cọc gần nhất và xa nhất trong tập ghép.
4. Tỉ số độ dời dọc x là 2,0104 khi tỉ số vận tốc là 1,9995.
5. S3 có đáy chi phí rõ nhất. Thử lệch ±20 ms so với đáy lưới thô đưa RMS lên trên 31 px.
6. Encoder có sai số 0,228 m, thấp nhất trong ba nguồn sau 30 s mất GNSS.

## 7. Deskew

Trong 32 vòng quét S3, trung vị RMS khoảng cách điểm tường đến đường thẳng giảm từ **0,13992 m xuống 0,01683 m**. Deskew dùng `t_rel` để đưa từng điểm về hệ `{B}` tại đầu vòng quét thật. Sai lệch giữa đồng hồ cảm biến và sai số lắp đặt cần hiệu chỉnh qua τ và calib trước khi áp dụng deskew. [Số đo deskew](../results/cp5_deskew.json) · [Hình tường trước và sau bù](../results/fig_cp5_deskew.png).

## 8. Giới hạn

Log mô phỏng dùng cọc cố định với nhãn điểm LiDAR có sẵn, camera pinhole lý tưởng và odometry gần chuẩn. Trên robot thật, ghép nhầm đối tượng, méo ống kính và sai số pose đều có thể gây residual pixel giống sai hiệu chuẩn. Mô hình lab khớp hai bậc tự do ngoại tham số và một độ trễ hằng. Các số đo áp dụng cho log này trong mô hình đó.
