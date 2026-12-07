# Tự đánh giá (Reflection)

## Dùng AI

| Công cụ | Dùng cho việc gì | Chỗ AI gợi ý sai và cách bạn phát hiện |
|---|---|---|
| ChatGPT (Codex) | Đọc tài liệu và định dạng log, triển khai CP1–CP5, chạy các test B1–B4, sinh log cá nhân và đối chiếu số đo để soạn báo cáo. | Chưa phát hiện công thức sai sau khi chạy bộ kiểm thử công khai và kiểm tra chéo trên log cá nhân. |

Kiểm tra chéo trên log cá nhân bằng hai phép đo. Cực tiểu tổng bình phương sai số pixel S1–S3 ở 81,50 ms. Chia độ dời dọc x của cọc trong hệ thế giới cho tốc độ odom ở S1 và S2 cho 81,34 ms và 80,90 ms. Hai phép đo dùng các đại lượng khác nhau và chênh nhau dưới 1 ms. [Kết quả CP5](../results/cp5_time.json).

## Việc tốn nhiều thời gian nhất

Phần đồng bộ thời gian cần nhiều bước nhất: phân biệt mốc phơi sáng với mốc nhận ảnh, tính thời điểm đo từng điểm LiDAR, rồi dùng hai pose để đưa điểm về mốc ảnh. Bảng RMS theo từng đoạn kiểm tra hiệu quả của phép bù trong cả chạy thẳng và quay.

## Một điều bạn sẽ kiểm tra ngay khi làm với robot thật

Kiểm tra timestamp của camera và LiDAR được gắn tại khâu nào và có chung đồng hồ với odometry hay không. Dùng một đoạn đứng yên và một đoạn quay để kiểm tra riêng ảnh hưởng của ngoại tham số và độ trễ.
