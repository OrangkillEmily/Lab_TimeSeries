# Báo cáo dự báo chuỗi thời gian — Lab 03

**Mã lần chạy:** `unittest_fast_run`  
**Bộ dữ liệu:** `AEP_hourly.csv` (**dữ liệu thật**)  
**Mô hình được chọn:** **Hồi quy tuyến tính** (theo RMSE trên tập xác thực)  
**Trạng thái lần chạy:** **Hoàn tất**

> **Lưu ý:** Chỉ tính chỉ số trên tập kiểm tra sau khi đã chọn mô hình. Đặc trưng ở tập kiểm tra dùng giao thức dự báo cuốn chiếu trước một bước; giá trị thực tế ở các thời điểm kiểm tra trước đó có thể được dùng để tạo độ trễ cho thời điểm tiếp theo. Giao thức này khác với dự báo 24 giờ từ một mốc cố định.

## 1. Tóm tắt kết quả

Lab 03 huấn luyện 5 mô hình tự cài đặt trên dữ liệu AEP_hourly thật. Mô hình được chọn theo RMSE xác thực thấp nhất là **Hồi quy tuyến tính** (RMSE xác thực=200.16, RMSE kiểm tra=180.19).

## 2. Dữ liệu và chất lượng dữ liệu

- Đường dẫn nguồn: `C:\Users\Bin\Documents\Lab_TimeSeries\data\raw\AEP_hourly.csv`
- Loại dữ liệu: **dữ liệu thật**
- Số quan sát sau làm sạch: **3,500**
- Khoảng thời gian: **2018-03-10 05:00:00** đến **2018-08-03 00:00:00**
- Tần suất: **h**
- Số mốc thời gian trùng đã loại: **4**
- Số khoảng thời gian thiếu đã bổ sung: **27**
- Số giá trị thiếu còn lại sau làm sạch: **0**

## 3. Tiền xử lý và chia dữ liệu theo thời gian

Các dòng đặc trưng được sắp theo mốc thời gian. Tập huấn luyện, tập xác thực và tập kiểm tra là các đoạn thời gian liên tiếp, không xáo trộn.
| Tập dữ liệu | Số dòng | Bắt đầu | Kết thúc | Tỷ lệ mục tiêu |
|---|---|---|---|---|
| Huấn luyện | 2,332 | 2018-03-17 05:00:00 | 2018-06-22 08:00:00 | 70% |
| Xác thực | 499 | 2018-06-22 09:00:00 | 2018-07-13 03:00:00 | 15% |
| Kiểm tra | 501 | 2018-07-13 04:00:00 | 2018-08-03 00:00:00 | 15% |

### Tạo đặc trưng

- Đặc trưng độ trễ: `[1, 2, 3, 6, 12, 24, 48, 168]`
- Cửa sổ trượt: `[6, 12, 24, 168]`; phép tính được dịch một mốc thời gian trước khi tổng hợp.
- Đặc trưng lịch: Có
- Tổng số đặc trưng: **22**

## 4. Kiểm định chéo cuốn chiếu theo thời gian

Kiểm định chéo cửa sổ mở rộng sử dụng **5 lượt chia** chỉ trong tập huấn luyện. Mỗi lượt huấn luyện trên đoạn trước và xác thực trên đoạn kế tiếp. Tập xác thực và tập kiểm tra bên ngoài không tham gia kiểm định chéo.

| Mô hình | RMSE trung bình | Độ lệch chuẩn RMSE | MAE trung bình | R² trung bình |
|---|---|---|---|---|
| Cây hồi quy CART | 625.940 | 164.138 | 480.595 | 0.895 |
| Hồi quy tuyến tính | 248.766 | 33.739 | 185.805 | 0.978 |
| Giá trị gần nhất | 523.966 | 91.764 | 416.358 | 0.924 |
| Rừng ngẫu nhiên | 1,073.701 | 229.897 | 826.095 | 0.688 |
| Mô hình tăng cường kiểu XGBoost | 1,941.013 | 576.444 | 1,565.563 | 0.011 |

## 5. So sánh mô hình

| Mô hình | RMSE CV trung bình | RMSE xác thực | MAE kiểm tra | RMSE kiểm tra | MAPE kiểm tra (%) | R² kiểm tra | Thời gian khớp (giây) |
|---|---|---|---|---|---|---|---|
| Giá trị gần nhất | 523.966 | 695.753 | 536.459 | 628.491 | 3.524 | 0.940 | 0.00 |
| Hồi quy tuyến tính | 248.766 | 200.159 | 139.715 | 180.194 | 0.910 | 0.995 | 0.00 |
| Cây hồi quy CART | 625.940 | 705.981 | 458.445 | 562.358 | 2.981 | 0.952 | 0.22 |
| Rừng ngẫu nhiên | 1,073.701 | 1,082.436 | 820.168 | 1,008.825 | 5.505 | 0.845 | 0.05 |
| Mô hình tăng cường kiểu XGBoost | 1,941.013 | 2,961.252 | 1,951.964 | 2,341.738 | 12.132 | 0.163 | 0.02 |

### Quy trình chọn mô hình

1. Các thuật toán ứng viên được huấn luyện trên tập huấn luyện và so sánh trên tập xác thực.
2. Mô hình tốt nhất được chọn theo RMSE xác thực thấp nhất; không dùng tập kiểm tra để chọn mô hình.
3. Mỗi ứng viên được khớp lại trên tập huấn luyện + tập xác thực, sau đó đánh giá một lần trên tập kiểm tra được giữ riêng.
4. Để giảm thời gian chạy, mô hình dạng cây có thể giới hạn số dòng huấn luyện bằng cách chọn đều các dòng theo thời gian. Số dòng thực tế được ghi trong `model_summary.csv`.

## 6. Giai đoạn suy luận

Sau khi đánh giá tập kiểm tra, mô hình tốt nhất theo tập xác thực được khớp lại trên 3,332 quan sát có nhãn đến 2018-08-03 00:00:00, rồi dùng để **dự báo đệ quy 24 giờ**. Mỗi giá trị dự báo được nối vào lịch sử để tạo độ trễ/cửa sổ trượt cho bước tiếp theo. Không sử dụng giá trị thực tương lai. Đây là mô hình riêng với mô hình khớp trên tập huấn luyện + tập xác thực để chấm điểm tập kiểm tra.

## 7. Kết quả thí nghiệm notebook lưu trữ (thí nghiệm riêng)

Notebook lưu trữ có một thí nghiệm trước đây dùng các thư viện scikit-learn và XGBoost. Các giá trị được giữ lại để truy xuất nguồn gốc; đây không phải kết quả hiện tại từ mô hình NumPy tự cài đặt và không nên xem là phép so sánh đối chứng tương đương.

Kết quả lưu trữ được ghi riêng tại `reports/lab03/legacy/`.

## 8. Biểu đồ

### Chuỗi tải điện theo giờ

![Chuỗi tải điện theo giờ](figures/unittest_fast_run/01_hourly_series.png)

### Chia dữ liệu theo thời gian

![Chia dữ liệu theo thời gian](figures/unittest_fast_run/02_temporal_split.png)

### Dự báo cuốn chiếu trên tập kiểm tra

![Dự báo cuốn chiếu trên tập kiểm tra](figures/unittest_fast_run/03_test_forecast.png)

### Chẩn đoán phần dư

![Chẩn đoán phần dư](figures/unittest_fast_run/04_residual_diagnostics.png)

### So sánh mô hình

![So sánh mô hình](figures/unittest_fast_run/05_test_model_comparison.png)

### Kiểm định chéo cuốn chiếu

![Kiểm định chéo cuốn chiếu](figures/unittest_fast_run/06_walk_forward_cv.png)

### Mức quan trọng của đặc trưng

![Mức quan trọng của đặc trưng](figures/unittest_fast_run/07_feature_importance.png)

### Dự báo tương lai đệ quy

![Dự báo tương lai đệ quy](figures/unittest_fast_run/08_recursive_future_forecast.png)

### Giá trị thực tế và dự báo

![Giá trị thực tế và dự báo](figures/unittest_fast_run/09_actual_vs_prediction_residuals.png)

### MAE theo thứ trong tuần và giờ

![MAE theo thứ trong tuần và giờ](figures/unittest_fast_run/10_test_mae_weekday_hour.png)

## 9. Các chỉ số đánh giá

- **MAE:** sai số tuyệt đối trung bình theo đơn vị của biến mục tiêu; càng thấp càng tốt.
- **MSE:** sai số bình phương trung bình; phạt sai số lớn mạnh hơn.
- **RMSE:** căn bậc hai của MSE, cùng đơn vị với biến mục tiêu; càng thấp càng tốt.
- **MAPE:** sai số phần trăm tuyệt đối trung bình trên các giá trị thực khác 0; không phù hợp khi giá trị thực bằng hoặc gần 0.
- **sMAPE:** sai số phần trăm đối xứng, dùng |giá trị thực| + |giá trị dự báo| làm mẫu số.
- **R²:** tỷ lệ biến thiên của biến mục tiêu được giải thích so với mốc dự báo trung bình; có thể âm trên dữ liệu ngoài mẫu.

## 10. Khả năng tái lập và giới hạn

- Để chạy lại, mở `notebooks/lab03/Lab03_Visual_Exploration.ipynb` từ thư mục gốc của kho mã và chạy lần lượt tất cả ô lệnh.
- Đặt tệp gốc `AEP_hourly.csv` trong `data/raw/`, gồm các cột `Datetime` và `AEP_MW`, để chạy thí nghiệm trên dữ liệu thật.
- Nếu thiếu tệp AEP, chỉ chạy kiểm tra nhanh với dữ liệu tổng hợp khi được ghi nhãn rõ ràng; điểm số đó không phải kết quả trên AEP.
- Linear Regression, CART, Random Forest và bộ tăng cường kiểu XGBoost được cài đặt bằng NumPy; pipeline mới không gọi estimator/chỉ số của scikit-learn hoặc XGBoost.
- Bộ tăng cường là bản cài đặt phục vụ học tập của cây tăng cường gradient bậc hai với các ngưỡng chia dạng histogram, không phải thư viện XGBoost chính thức.
- CART độc lập dùng xấp xỉ ngưỡng ứng viên theo phân vị để giới hạn thời gian; không tìm kiếm toàn bộ ngưỡng có thể.
- Đánh giá trên tập kiểm tra là dự báo cuốn chiếu trước một bước. Dự báo tự hồi quy nhiều bước được trình bày riêng trong kết quả suy luận tương lai.
