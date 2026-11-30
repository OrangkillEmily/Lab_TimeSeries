# Báo cáo kỹ thuật Lab 03 — Dự báo phụ tải điện

**Run ID:** `report_fix_20261127`  
**Champion:** **Linear Regression**  
**Validation RMSE:** 246.14 MW  
**Test RMSE:** 228.49 MW
- Tệp dữ liệu nguồn: `data/raw/AEP_hourly.csv`

## 1. Sơ đồ kiến trúc
Nạp dữ liệu → Làm sạch → EDA → Feature Engineering → Train/Validation/Test → 5-Fold CV → Huấn luyện → Chọn Champion → Test → Dự báo 24 giờ.

## 2. Đặc trưng và chia dữ liệu
- Tổng quan sát sau làm sạch: 121,296
- Đặc trưng: 22
- Lag: 1, 2, 3, 6, 12, 24, 48, 168
- Rolling: mean/std cửa sổ 6, 12, 24, 168
- Chia: Train 70% / Validation 15% / Test 15%, không shuffle

## 3. Cross-validation và kết quả

| Mô hình | CV RMSE | Validation RMSE | Test MAE | Test RMSE | Test MAPE (%) | Test R² | Fit (s) |
|---|---|---|---|---|---|---|---|
| Naive Last-Value | 575.93 | 534.45 | 417.33 | 534.75 | 2.85 | 0.9537 | 0.00 |
| Linear Regression | 277.59 | 246.14 | 171.91 | 228.49 | 1.17 | 0.9915 | 0.09 |
| CART | 337.36 | 322.51 | 244.09 | 316.21 | 1.66 | 0.9838 | 5.57 |
| Random Forest | 498.42 | 493.90 | 365.59 | 460.14 | 2.53 | 0.9657 | 10.19 |
| XGBoost-style | 775.68 | 777.45 | 576.03 | 726.13 | 4.15 | 0.9147 | 0.94 |

## 4. 19 hình từ Notebook

### Toàn cảnh chuỗi tải điện AEP
![Toàn cảnh chuỗi tải điện AEP](figures/notebook_visual_exploration/01_hourly_series_overview.png)

### Phân phối giá trị tải điện
![Phân phối giá trị tải điện](figures/notebook_visual_exploration/02_distribution_histogram.png)

### Tải trung bình theo giờ trong ngày
![Tải trung bình theo giờ trong ngày](figures/notebook_visual_exploration/03_avg_load_by_hour.png)

### Tải trung bình theo thứ trong tuần
![Tải trung bình theo thứ trong tuần](figures/notebook_visual_exploration/04_avg_load_by_weekday.png)

### Bản đồ nhiệt Thứ × Giờ
![Bản đồ nhiệt Thứ × Giờ](figures/notebook_visual_exploration/05_heatmap_weekday_hour.png)

### Tính mùa vụ theo tháng
![Tính mùa vụ theo tháng](figures/notebook_visual_exploration/06_monthly_seasonality_boxplot.png)

### Hàm tự tương quan ACF
![Hàm tự tương quan ACF](figures/notebook_visual_exploration/07_acf_plot.png)

### Hàm tự tương quan riêng PACF
![Hàm tự tương quan riêng PACF](figures/notebook_visual_exploration/08_pacf_plot.png)

### Sơ đồ chia Train / Validation / Test
![Sơ đồ chia Train / Validation / Test](figures/notebook_visual_exploration/09_train_val_test_split.png)

### Tương quan các đặc trưng lag
![Tương quan các đặc trưng lag](figures/notebook_visual_exploration/10_lag_correlation.png)

### RMSE qua từng fold CV
![RMSE qua từng fold CV](figures/notebook_visual_exploration/11_cv_rmse_by_fold.png)

### Phân phối RMSE qua các fold
![Phân phối RMSE qua các fold](figures/notebook_visual_exploration/12_cv_rmse_boxplot.png)

### So sánh RMSE Validation
![So sánh RMSE Validation](figures/notebook_visual_exploration/13_validation_rmse_comparison.png)

### So sánh chỉ số trên Test
![So sánh chỉ số trên Test](figures/notebook_visual_exploration/14_test_metric_comparison.png)

### Dự báo overlay trên Test
![Dự báo overlay trên Test](figures/notebook_visual_exploration/15_test_forecast_overlay.png)

### Phần dư theo thời gian
![Phần dư theo thời gian](figures/notebook_visual_exploration/16_residual_over_time.png)

### Phân phối phần dư
![Phân phối phần dư](figures/notebook_visual_exploration/17_residual_distribution.png)

### Đặc trưng quan trọng
![Đặc trưng quan trọng](figures/notebook_visual_exploration/18_feature_importance.png)

### Dự báo đệ quy 24 giờ
![Dự báo đệ quy 24 giờ](figures/notebook_visual_exploration/19_future_24h_forecast.png)

## 5. 10 hình từ Pipeline

### Chuỗi tải điện theo giờ
![Chuỗi tải điện theo giờ](figures/report_fix_20261127/01_hourly_series.png)

### Chia dữ liệu theo thời gian
![Chia dữ liệu theo thời gian](figures/report_fix_20261127/02_temporal_split.png)

### Dự báo cuốn chiếu trên Test
![Dự báo cuốn chiếu trên Test](figures/report_fix_20261127/03_test_forecast.png)

### Chẩn đoán phần dư
![Chẩn đoán phần dư](figures/report_fix_20261127/04_residual_diagnostics.png)

### So sánh mô hình trên Test
![So sánh mô hình trên Test](figures/report_fix_20261127/05_test_model_comparison.png)

### Walk-forward Cross-Validation
![Walk-forward Cross-Validation](figures/report_fix_20261127/06_walk_forward_cv.png)

### Mức quan trọng đặc trưng
![Mức quan trọng đặc trưng](figures/report_fix_20261127/07_feature_importance.png)

### Dự báo tương lai đệ quy
![Dự báo tương lai đệ quy](figures/report_fix_20261127/08_recursive_future_forecast.png)

### Thực tế, dự báo và phần dư
![Thực tế, dự báo và phần dư](figures/report_fix_20261127/09_actual_vs_prediction_residuals.png)

### MAE theo thứ trong tuần và giờ
![MAE theo thứ trong tuần và giờ](figures/report_fix_20261127/10_test_mae_weekday_hour.png)

## 6. Thảo luận
- Linear Regression đạt Test RMSE 228.49 MW.
- XGBoost-style đạt Test RMSE 726.13 MW.
- Tăng lag hỗ trợ chu kỳ ngày/tuần nhưng có thể tăng đa cộng tuyến.
- XGBoost có lợi khi có quan hệ phi tuyến và đặc trưng ngoại sinh; ARIMA/SARIMA phù hợp chuỗi ngắn có xu hướng rõ.