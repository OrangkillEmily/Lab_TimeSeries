# BÁO CÁO TỔNG HỢP MÔ HÌNH (MODEL SUMMARY) — UNIVARIATE AEP ELECTRIC LOAD FORECASTING

## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)
- **Run ID**: `report_fix_20261127`
- **Thời điểm xuất báo cáo**: `2026-11-30 08:59:32`
- **Dataset Key**: `lab03`
- **Tên bộ dữ liệu**: PJM AEP Hourly Load
- **Tệp dữ liệu**: `data/raw/AEP_hourly.csv`
- **Tổng số quan sát sau làm sạch**: 121,296 giờ
- **Khoảng thời gian**: `2004-10-01 01:00:00 to 2018-08-03 00:00:00`
- **Tần suất**: `1h` (Hourly)
- **Tập Huấn luyện (Train - 70%)**: 84,789 quan sát
- **Tập Xác thực (Validation - 15%)**: 18,169 quan sát
- **Tập Kiểm thử độc lập (Hold-out Test - 15%)**: 18,170 quan sát
- **Tổng số mô hình ứng viên**: 5 (Thành công: 5, Thất bại: 0)
- **Champion**: **Hồi quy tuyến tính**

## 2. Bảng So sánh Tổng hợp các Mô hình Ứng viên (Model Comparison Table)

> **Nguyên tắc đối chiếu**: Tất cả chỉ số ngoài mẫu MSE, RMSE, MAE, MAPE và R² được tính trên tập Hold-out Test cùng thang đo gốc MW. Mô hình champion được chọn bởi RMSE Validation thấp nhất trước khi chạm Test.

|#|Model|Family|Status|Features|CV RMSE Mean ± Std|Validation RMSE|Test MAE|Test RMSE|Test MAPE (%)|Test R²|Train/Train+Val Rows|Fit Time (s)|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive Last-Value | Baseline | SUCCESS | 22 | 575.926 ± 33.729 | 534.446 | 417.325 | 534.753 | 2.853 | 0.9537 | 102958 | 0.0000 |
| 2 | Linear Regression | Linear | SUCCESS | 22 | 277.589 ± 29.939 | 246.137 | 171.907 | 228.494 | 1.170 | 0.9915 | 102958 | 0.0426 |
| 3 | CART | Decision Tree | SUCCESS | 22 | 337.364 ± 19.742 | 322.511 | 244.089 | 316.215 | 1.656 | 0.9838 | 15000 | 3.2762 |
| 4 | Random Forest | Ensemble | SUCCESS | 22 | 498.419 ± 36.476 | 493.904 | 365.590 | 460.137 | 2.532 | 0.9657 | 15000 | 7.3041 |
| 5 | XGBoost-style | Gradient Boosting | SUCCESS | 22 | 775.685 ± 66.806 | 777.448 | 576.028 | 726.126 | 4.152 | 0.9147 | 18000 | 0.6128 |

### Diễn giải Đa Tiêu chí Tự động

#### A. Mô hình Tốt nhất theo Từng Tiêu chí Độc lập
- **Tiêu chí 1 — RMSE CV trung bình thấp nhất**: **Hồi quy tuyến tính** (`RMSE CV = 277.589 MW`).
- **Tiêu chí 2 — Champion theo RMSE Validation thấp nhất**: **Hồi quy tuyến tính** (`Validation RMSE = 246.137 MW`).
- **Tiêu chí 3 — RMSE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test RMSE = 228.494 MW`).
- **Tiêu chí 4 — MAE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test MAE = 171.907 MW`).
- **Tiêu chí 5 — MAPE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test MAPE = 1.170%`).
- **Tiêu chí 6 — R² Hold-out Test cao nhất**: **Hồi quy tuyến tính** (`Test R² = 0.9915`).

#### B. Lưu ý Phương pháp luận
1. Không dùng Test để chọn mô hình hoặc tinh chỉnh siêu tham số.
2. Validation RMSE là tiêu chí duy nhất để chọn champion.
3. Sau khi chọn champion, tất cả mô hình được refit trên Train+Validation rồi đánh giá một lần trên Hold-out Test.
4. Bản XGBoost-style là cây tăng cường cài bằng NumPy, không phải thư viện XGBoost chính thức.

## 3. Hồ sơ Thống kê Chi tiết Từng Mô hình (Individual Model Cards)

### 3.1. Giá trị gần nhất
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: report_fix_20261127 | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2004-10-01 01:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 121,296 (Train: 84,789, Validation: 18,169, Test: 18,170)
Model Family: Baseline
Feature Count: 22
Selected Champion: False
Model Parameters: {"strategy": "last_observation"}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 575.926 | CV RMSE Std: 33.729
Validation MAE: 413.886
Validation MSE: 285,633.039
Validation RMSE: 534.446
Validation MAPE: 2.850%
Validation R²: 0.9542
Test MAE: 417.325
Test MSE: 285,960.246
Test RMSE: 534.753
Test MAPE: 2.853%
Test R²: 0.9537
Fit Time: 0.0000s
Training Rows Used: 102958
Model File: models\lab03\naive_last_value.pkl
==============================================================================
```

### 3.2. Hồi quy tuyến tính
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: report_fix_20261127 | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2004-10-01 01:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 121,296 (Train: 84,789, Validation: 18,169, Test: 18,170)
Model Family: Linear
Feature Count: 22
Selected Champion: True
Model Parameters: {"ridge": 1e-08}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 277.589 | CV RMSE Std: 29.939
Validation MAE: 181.675
Validation MSE: 60,583.418
Validation RMSE: 246.137
Validation MAPE: 1.237%
Validation R²: 0.9903
Test MAE: 171.907
Test MSE: 52,209.585
Test RMSE: 228.494
Test MAPE: 1.170%
Test R²: 0.9915
Fit Time: 0.0426s
Training Rows Used: 102958
Model File: models\lab03\linear_regression.pkl
==============================================================================
```

### 3.3. Cây hồi quy CART
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: report_fix_20261127 | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2004-10-01 01:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 121,296 (Train: 84,789, Validation: 18,169, Test: 18,170)
Model Family: Decision Tree
Feature Count: 22
Selected Champion: False
Model Parameters: {"max_depth": 8, "max_features": null, "max_thresholds": 12, "max_train_rows": 15000, "min_samples_leaf": 10, "min_samples_split": 20, "random_state": 42}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 337.364 | CV RMSE Std: 19.742
Validation MAE: 249.875
Validation MSE: 104,013.553
Validation RMSE: 322.511
Validation MAPE: 1.705%
Validation R²: 0.9833
Test MAE: 244.089
Test MSE: 99,991.713
Test RMSE: 316.215
Test MAPE: 1.656%
Test R²: 0.9838
Fit Time: 3.2762s
Training Rows Used: 15000
Model File: models\lab03\cart.pkl
==============================================================================
```

### 3.4. Rừng ngẫu nhiên
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: report_fix_20261127 | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2004-10-01 01:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 121,296 (Train: 84,789, Validation: 18,169, Test: 18,170)
Model Family: Ensemble
Feature Count: 22
Selected Champion: False
Model Parameters: {"max_depth": 7, "max_features": "sqrt", "max_samples": 0.75, "max_thresholds": 10, "max_train_rows": 15000, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 24, "random_state": 42}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 498.419 | CV RMSE Std: 36.476
Validation MAE: 389.640
Validation MSE: 243,941.040
Validation RMSE: 493.904
Validation MAPE: 2.737%
Validation R²: 0.9609
Test MAE: 365.590
Test MSE: 211,725.846
Test RMSE: 460.137
Test MAPE: 2.532%
Test R²: 0.9657
Fit Time: 7.3041s
Training Rows Used: 15000
Model File: models\lab03\random_forest.pkl
==============================================================================
```

### 3.5. Mô hình tăng cường kiểu XGBoost
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: report_fix_20261127 | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2004-10-01 01:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 121,296 (Train: 84,789, Validation: 18,169, Test: 18,170)
Model Family: Gradient Boosting
Feature Count: 22
Selected Champion: False
Model Parameters: {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.06, "max_bins": 16, "max_depth": 3, "max_train_rows": 18000, "min_child_weight": 5.0, "n_estimators": 28, "random_state": 42, "reg_alpha": 0.0, "reg_lambda": 1.0, "subsample": 0.8}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 775.685 | CV RMSE Std: 66.806
Validation MAE: 610.810
Validation MSE: 604,425.631
Validation RMSE: 777.448
Validation MAPE: 4.482%
Validation R²: 0.9031
Test MAE: 576.028
Test MSE: 527,259.511
Test RMSE: 726.126
Test MAPE: 4.152%
Test R²: 0.9147
Fit Time: 0.6128s
Training Rows Used: 18000
Model File: models\lab03\xgboost_style.pkl
==============================================================================
```

