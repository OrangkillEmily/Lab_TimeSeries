# Tóm tắt mô hình Lab 03 (lần chạy unittest_fast_run)

Mô hình được chọn theo RMSE xác thực thấp nhất: **Hồi quy tuyến tính**

| Mô hình                         | Được chọn   |   RMSE CV trung bình |   RMSE xác thực |   RMSE kiểm tra |   Thời gian khớp (giây) |   Số dòng huấn luyện |
|:--------------------------------|:------------|---------------------:|----------------:|----------------:|------------------------:|---------------------:|
| Giá trị gần nhất                | Không       |              523.966 |         695.753 |         628.491 |                   0     |                 2831 |
| Hồi quy tuyến tính              | Có          |              248.766 |         200.159 |         180.194 |                   0.003 |                 2831 |
| Cây hồi quy CART                | Không       |              625.94  |         705.981 |         562.358 |                   0.221 |                 1500 |
| Rừng ngẫu nhiên                 | Không       |             1073.7   |        1082.44  |        1008.83  |                   0.048 |                 1500 |
| Mô hình tăng cường kiểu XGBoost | Không       |             1941.01  |        2961.25  |        2341.74  |                   0.018 |                 1500 |
