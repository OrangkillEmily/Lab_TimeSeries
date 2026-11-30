# BÁO CÁO TỔNG HỢP MÔ HÌNH (MODEL SUMMARY) — UNIVARIATE AEP ELECTRIC LOAD FORECASTING

## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)
- **Run ID**: `unittest_fast_run`
- **Thời điểm xuất báo cáo**: `2026-11-30 08:57:21`
- **Dataset Key**: `lab03`
- **Tên bộ dữ liệu**: PJM AEP Hourly Load
- **Tệp dữ liệu**: `data/raw/AEP_hourly.csv`
- **Tổng số quan sát sau làm sạch**: 3,500 giờ
- **Khoảng thời gian**: `2018-03-10 05:00:00 to 2018-08-03 00:00:00`
- **Tần suất**: `1h` (Hourly)
- **Tập Huấn luyện (Train - 70%)**: 2,332 quan sát
- **Tập Xác thực (Validation - 15%)**: 499 quan sát
- **Tập Kiểm thử độc lập (Hold-out Test - 15%)**: 501 quan sát
- **Tổng số mô hình ứng viên**: 5 (Thành công: 5, Thất bại: 0)
- **Champion**: **Hồi quy tuyến tính**

## 2. Bảng So sánh Tổng hợp các Mô hình Ứng viên (Model Comparison Table)

> **Nguyên tắc đối chiếu**: Tất cả chỉ số ngoài mẫu MSE, RMSE, MAE, MAPE và R² được tính trên tập Hold-out Test cùng thang đo gốc MW. Mô hình champion được chọn bởi RMSE Validation thấp nhất trước khi chạm Test.

|#|Model|Family|Status|Features|CV RMSE Mean ± Std|Validation RMSE|Test MAE|Test RMSE|Test MAPE (%)|Test R²|Train/Train+Val Rows|Fit Time (s)|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive Last-Value | Baseline | SUCCESS | 22 | 523.966 ± 91.764 | 695.753 | 536.459 | 628.491 | 3.524 | 0.9397 | 2831 | 0.0000 |
| 2 | Linear Regression | Linear | SUCCESS | 22 | 248.766 ± 33.739 | 200.159 | 139.715 | 180.194 | 0.910 | 0.9950 | 2831 | 0.0015 |
| 3 | CART | Decision Tree | SUCCESS | 22 | 625.940 ± 164.138 | 705.981 | 458.445 | 562.358 | 2.981 | 0.9517 | 1500 | 0.1899 |
| 4 | Random Forest | Ensemble | SUCCESS | 22 | 1,073.701 ± 229.897 | 1,082.436 | 820.168 | 1,008.825 | 5.505 | 0.8446 | 1500 | 0.0682 |
| 5 | XGBoost-style | Gradient Boosting | SUCCESS | 22 | 1,941.013 ± 576.444 | 2,961.252 | 1,951.964 | 2,341.738 | 12.132 | 0.1629 | 1500 | 0.0368 |

### Diễn giải Đa Tiêu chí Tự động

#### A. Mô hình Tốt nhất theo Từng Tiêu chí Độc lập
- **Tiêu chí 1 — RMSE CV trung bình thấp nhất**: **Hồi quy tuyến tính** (`RMSE CV = 248.766 MW`).
- **Tiêu chí 2 — Champion theo RMSE Validation thấp nhất**: **Hồi quy tuyến tính** (`Validation RMSE = 200.159 MW`).
- **Tiêu chí 3 — RMSE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test RMSE = 180.194 MW`).
- **Tiêu chí 4 — MAE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test MAE = 139.715 MW`).
- **Tiêu chí 5 — MAPE Hold-out Test thấp nhất**: **Hồi quy tuyến tính** (`Test MAPE = 0.910%`).
- **Tiêu chí 6 — R² Hold-out Test cao nhất**: **Hồi quy tuyến tính** (`Test R² = 0.9950`).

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
Run ID: unittest_fast_run | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2018-03-10 05:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 3,500 (Train: 2,332, Validation: 499, Test: 501)
Model Family: Baseline
Feature Count: 22
Selected Champion: False
Model Parameters: {"strategy": "last_observation"}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 523.966 | CV RMSE Std: 91.764
Validation MAE: 593.760
Validation MSE: 484,071.816
Validation RMSE: 695.753
Validation MAPE: 3.800%
Validation R²: 0.9410
Test MAE: 536.459
Test MSE: 395,001.565
Test RMSE: 628.491
Test MAPE: 3.524%
Test R²: 0.9397
Fit Time: 0.0000s
Training Rows Used: 2831
Model File: models\lab03\naive_last_value.pkl
==============================================================================
```

### 3.2. Hồi quy tuyến tính
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: unittest_fast_run | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2018-03-10 05:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 3,500 (Train: 2,332, Validation: 499, Test: 501)
Model Family: Linear
Feature Count: 22
Selected Champion: True
Model Parameters: {"ridge": 1e-08}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 248.766 | CV RMSE Std: 33.739
Validation MAE: 156.536
Validation MSE: 40,063.541
Validation RMSE: 200.159
Validation MAPE: 1.001%
Validation R²: 0.9951
Test MAE: 139.715
Test MSE: 32,469.721
Test RMSE: 180.194
Test MAPE: 0.910%
Test R²: 0.9950
Fit Time: 0.0015s
Training Rows Used: 2831
Model File: models\lab03\linear_regression.pkl
==============================================================================
```

### 3.3. Cây hồi quy CART
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: unittest_fast_run | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2018-03-10 05:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 3,500 (Train: 2,332, Validation: 499, Test: 501)
Model Family: Decision Tree
Feature Count: 22
Selected Champion: False
Model Parameters: {"max_depth": 4, "max_features": null, "max_thresholds": 5, "max_train_rows": 1500, "min_samples_leaf": 4, "min_samples_split": 10, "random_state": 42}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 625.940 | CV RMSE Std: 164.138
Validation MAE: 580.119
Validation MSE: 498,409.175
Validation RMSE: 705.981
Validation MAPE: 3.619%
Validation R²: 0.9393
Test MAE: 458.445
Test MSE: 316,246.444
Test RMSE: 562.358
Test MAPE: 2.981%
Test R²: 0.9517
Fit Time: 0.1899s
Training Rows Used: 1500
Model File: models\lab03\cart.pkl
==============================================================================
```

### 3.4. Rừng ngẫu nhiên
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: unittest_fast_run | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2018-03-10 05:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 3,500 (Train: 2,332, Validation: 499, Test: 501)
Model Family: Ensemble
Feature Count: 22
Selected Champion: False
Model Parameters: {"max_depth": 3, "max_features": "sqrt", "max_samples": 0.75, "max_thresholds": 5, "max_train_rows": 1500, "min_samples_leaf": 4, "min_samples_split": 10, "n_estimators": 3, "random_state": 42}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 1,073.701 | CV RMSE Std: 229.897
Validation MAE: 873.883
Validation MSE: 1,171,666.871
Validation RMSE: 1,082.436
Validation MAPE: 5.405%
Validation R²: 0.8572
Test MAE: 820.168
Test MSE: 1,017,728.376
Test RMSE: 1,008.825
Test MAPE: 5.505%
Test R²: 0.8446
Fit Time: 0.0682s
Training Rows Used: 1500
Model File: models\lab03\random_forest.pkl
==============================================================================
```

### 3.5. Mô hình tăng cường kiểu XGBoost
```text
Model Summary — Lab 03 Univariate Time Series Forecasting
==============================================================================
Run ID: unittest_fast_run | Status: SUCCESS | Regime: Hold-out Split (70/15/15)
Data: AEP_hourly.csv (PJM AEP Electric Load)
Date range: 2018-03-10 05:00:00 to 2018-08-03 00:00:00 (Freq: hourly)
Observations: 3,500 (Train: 2,332, Validation: 499, Test: 501)
Model Family: Gradient Boosting
Feature Count: 22
Selected Champion: False
Model Parameters: {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.06, "max_bins": 8, "max_depth": 2, "max_train_rows": 1500, "min_child_weight": 2.0, "n_estimators": 3, "random_state": 42, "reg_alpha": 0.0, "reg_lambda": 1.0, "subsample": 0.8}
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 1,941.013 | CV RMSE Std: 576.444
Validation MAE: 2,380.781
Validation MSE: 8,769,015.791
Validation RMSE: 2,961.252
Validation MAPE: 13.909%
Validation R²: -0.0685
Test MAE: 1,951.964
Test MSE: 5,483,736.918
Test RMSE: 2,341.738
Test MAPE: 12.132%
Test R²: 0.1629
Fit Time: 0.0368s
Training Rows Used: 1500
Model File: models\lab03\xgboost_style.pkl
==============================================================================
```

