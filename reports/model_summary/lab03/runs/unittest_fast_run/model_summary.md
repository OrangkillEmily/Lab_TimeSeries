# BÁO CÁO TỔNG HỢP MÔ HÌNH (MODEL SUMMARY) — UNIVARIATE AEP ELECTRIC LOAD FORECASTING

## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)
- **Run ID**: `unittest_fast_run`
- **Thời điểm xuất báo cáo**: `2026-11-30 09:37:03`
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

|#|Model|Family|Status|Features|CV RMSE Mean ± Std|Validation RMSE|Test MAE|Test RMSE|Test MAPE (%)|Test R²|DW|Ljung-Box p|Jarque-Bera p|Breusch-Pagan p|Train/Train+Val Rows|Fit Time (s)|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive Last-Value | Baseline | SUCCESS | 22 | 523.966 ± 91.764 | 695.753 | 536.459 | 628.491 | 3.524 | 0.9397 | 0.1734 | 0.0000 | 0.0000 | 0.9979 | 2831 | 0.0000 |
| 2 | Linear Regression | Linear | SUCCESS | 22 | 248.766 ± 33.739 | 200.159 | 139.715 | 180.194 | 0.910 | 0.9950 | 2.1331 | 0.0000 | 0.0005 | 0.6220 | 2831 | 0.0017 |
| 3 | CART | Decision Tree | SUCCESS | 22 | 625.940 ± 164.138 | 705.981 | 458.445 | 562.358 | 2.981 | 0.9517 | 1.1986 | 0.0000 | 0.1390 | 0.8063 | 1500 | 0.1940 |
| 4 | Random Forest | Ensemble | SUCCESS | 22 | 1,073.701 ± 229.897 | 1,082.436 | 820.168 | 1,008.825 | 5.505 | 0.8446 | 0.3206 | 0.0000 | 0.0228 | 0.1252 | 1500 | 0.0520 |
| 5 | XGBoost-style | Gradient Boosting | SUCCESS | 22 | 1,941.013 ± 576.444 | 2,961.252 | 1,951.964 | 2,341.738 | 12.132 | 0.1629 | 0.0569 | 0.0000 | 0.0000 | 0.0000 | 1500 | 0.0287 |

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

## 2.1. Kiểm kê Đặc trưng Theo Nhóm (Feature Schema)
- **Autoregressive Lag Features (8):** `lag_1, lag_2, lag_3, lag_6, lag_12, lag_24, lag_48, lag_168`
- **Lag values:** `1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h`
- **Rolling Features (8):** `roll_mean_6, roll_std_6, roll_mean_12, roll_std_12, roll_mean_24, roll_std_24, roll_mean_168, roll_std_168`
- **Rolling windows:** `6h, 12h, 24h, 168h`; mean và standard deviation được tính sau `shift(1)`.
- **Calendar Features (6):** `hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos`
- **Anti-leakage:** mọi rolling statistic chỉ dùng dữ liệu quá khứ trước timestamp mục tiêu.

## 2.2. Chỉ số 5-Fold Walk-Forward Chi tiết

|Fold|Model|Train Rows|Validation Rows|MAE|MSE|RMSE|MAPE (%)|sMAPE (%)|R²|
|---|---|---|---|---|---|---|---|---|---|
| 1 | Cây hồi quy CART | 392 | 388 | 384.480 | 247,466.879 | 497.460 | 2.763 | 2.753 | 0.8868 |
| 1 | Hồi quy tuyến tính | 392 | 388 | 199.211 | 70,428.989 | 265.385 | 1.397 | 1.398 | 0.9678 |
| 1 | Giá trị gần nhất | 392 | 388 | 333.173 | 194,580.034 | 441.112 | 2.348 | 2.355 | 0.9110 |
| 1 | Rừng ngẫu nhiên | 392 | 388 | 658.780 | 733,300.681 | 856.330 | 4.764 | 4.714 | 0.6645 |
| 1 | Mô hình tăng cường kiểu XGBoost | 392 | 388 | 1,031.798 | 1,751,974.374 | 1,323.622 | 7.620 | 7.351 | 0.1984 |
| 2 | Cây hồi quy CART | 780 | 388 | 381.938 | 244,717.057 | 494.689 | 2.962 | 2.951 | 0.8651 |
| 2 | Hồi quy tuyến tính | 780 | 388 | 197.000 | 80,878.594 | 284.392 | 1.516 | 1.510 | 0.9554 |
| 2 | Giá trị gần nhất | 780 | 388 | 310.948 | 193,802.340 | 440.230 | 2.395 | 2.396 | 0.8932 |
| 2 | Rừng ngẫu nhiên | 780 | 388 | 650.238 | 677,550.096 | 823.134 | 5.191 | 5.052 | 0.6266 |
| 2 | Mô hình tăng cường kiểu XGBoost | 780 | 388 | 1,272.027 | 2,442,753.988 | 1,562.931 | 10.398 | 9.644 | -0.3462 |
| 3 | Cây hồi quy CART | 1168 | 388 | 417.398 | 280,965.540 | 530.062 | 3.172 | 3.155 | 0.9225 |
| 3 | Hồi quy tuyến tính | 1168 | 388 | 208.993 | 72,008.866 | 268.345 | 1.581 | 1.572 | 0.9801 |
| 3 | Giá trị gần nhất | 1168 | 388 | 388.902 | 246,091.773 | 496.076 | 2.984 | 2.973 | 0.9321 |
| 3 | Rừng ngẫu nhiên | 1168 | 388 | 880.136 | 1,206,296.892 | 1,098.315 | 7.052 | 6.781 | 0.6673 |
| 3 | Mô hình tăng cường kiểu XGBoost | 1168 | 388 | 1,419.246 | 3,007,552.705 | 1,734.230 | 11.310 | 10.691 | 0.1704 |
| 4 | Cây hồi quy CART | 1556 | 388 | 625.717 | 692,427.050 | 832.122 | 4.057 | 4.107 | 0.8855 |
| 4 | Hồi quy tuyến tính | 1556 | 388 | 162.133 | 47,353.404 | 217.608 | 1.101 | 1.099 | 0.9922 |
| 4 | Giá trị gần nhất | 1556 | 388 | 519.018 | 376,449.291 | 613.555 | 3.596 | 3.587 | 0.9378 |
| 4 | Rừng ngẫu nhiên | 1556 | 388 | 1,013.037 | 1,770,842.756 | 1,330.730 | 6.477 | 6.651 | 0.7073 |
| 4 | Mô hình tăng cường kiểu XGBoost | 1556 | 388 | 1,979.542 | 5,767,198.781 | 2,401.499 | 12.807 | 13.333 | 0.0467 |
| 5 | Cây hồi quy CART | 1944 | 388 | 593.440 | 601,193.037 | 775.366 | 3.737 | 3.753 | 0.9155 |
| 5 | Hồi quy tuyến tính | 1944 | 388 | 161.688 | 43,305.322 | 208.099 | 1.049 | 1.051 | 0.9939 |
| 5 | Giá trị gần nhất | 1944 | 388 | 529.747 | 395,461.479 | 628.857 | 3.520 | 3.516 | 0.9444 |
| 5 | Rừng ngẫu nhiên | 1944 | 388 | 928.285 | 1,587,592.995 | 1,259.997 | 5.662 | 5.808 | 0.7768 |
| 5 | Mô hình tăng cường kiểu XGBoost | 1944 | 388 | 2,125.200 | 7,197,329.632 | 2,682.784 | 12.935 | 13.703 | -0.0120 |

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
Estimator Count: 0
Tree Count: 0
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
No intrinsic coefficient/importance ranking is available.
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 523.966 | CV RMSE Std: 91.764
CV MAE Mean: 416.358 | CV MAE Std: 102.690
CV MSE Mean: 281,276.984 | CV MSE Std: 98,109.684
CV MAPE Mean: 2.969% | CV sMAPE Mean: 2.965%
CV R² Mean: 0.9237 | CV R² Std: 0.0212
Validation MAE: 593.760
Validation MSE: 484,071.816
Validation RMSE: 695.753
Validation MAPE: 3.800%
Validation sMAPE: 3.796%
Validation R²: 0.9410
Test MAE: 536.459
Test MSE: 395,001.565
Test RMSE: 628.491
Test MAPE: 3.524%
Test sMAPE: 3.516%
Test R²: 0.9397
Residual Mean: 4.136
Residual Std: 629.106
Residual Skew: -0.2583
Residual Excess Kurtosis: -0.8596
Median Absolute Error: 507.000
Max Absolute Error: 1,554.000
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 4,539.629
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.1734
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 21.081
Jarque-Bera p-value: 0.000026
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 0.004
Breusch-Pagan LM p-value: 0.997910
Breusch-Pagan p>=0.05: PASS
Fit Time: 0.0000s
Test Prediction Time: 0.0000s
Training Rows Used: 2831
Model File: models\lab03\naive_last_value.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=392, Val=388, MAE=333.173, MSE=194,580.034, RMSE=441.112, MAPE=2.348%, sMAPE=2.355%, R2=0.9110
Fold 2: Train=780, Val=388, MAE=310.948, MSE=193,802.340, RMSE=440.230, MAPE=2.395%, sMAPE=2.396%, R2=0.8932
Fold 3: Train=1168, Val=388, MAE=388.902, MSE=246,091.773, RMSE=496.076, MAPE=2.984%, sMAPE=2.973%, R2=0.9321
Fold 4: Train=1556, Val=388, MAE=519.018, MSE=376,449.291, RMSE=613.555, MAPE=3.596%, sMAPE=3.587%, R2=0.9378
Fold 5: Train=1944, Val=388, MAE=529.747, MSE=395,461.479, RMSE=628.857, MAPE=3.520%, sMAPE=3.516%, R2=0.9444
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
Estimator Count: 0
Tree Count: 0
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Absolute Coefficient
Rank Feature                         Value
------------------------------------------------------------------------------
   1 dow_cos                           37.36819958
   2 hour_cos                          26.58423405
   3 dow_sin                           12.72522421
   4 hour_sin                           7.60869316
   5 month_sin                          5.98823017
   6 month_cos                          4.02186339
   7 lag_1                              1.73925134
   8 lag_2                              0.95454146
   9 roll_mean_6                        0.30409542
  10 lag_3                              0.28794759
  11 roll_mean_24                       0.27775731
  12 roll_mean_12                       0.17877431
  13 lag_12                             0.13173085
  14 roll_std_6                         0.07190250
  15 lag_6                              0.05690118
  16 roll_std_12                        0.05662660
  17 lag_24                             0.05282088
  18 roll_mean_168                      0.03317229
  19 lag_168                            0.02125568
  20 lag_48                             0.01832112
  21 roll_std_24                        0.01310527
  22 roll_std_168                       0.00952134
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 248.766 | CV RMSE Std: 33.739
CV MAE Mean: 185.805 | CV MAE Std: 22.275
CV MSE Mean: 62,795.035 | CV MSE Std: 16,496.060
CV MAPE Mean: 1.329% | CV sMAPE Mean: 1.326%
CV R² Mean: 0.9779 | CV R² Std: 0.0164
Validation MAE: 156.536
Validation MSE: 40,063.541
Validation RMSE: 200.159
Validation MAPE: 1.001%
Validation sMAPE: 1.000%
Validation R²: 0.9951
Test MAE: 139.715
Test MSE: 32,469.721
Test RMSE: 180.194
Test MAPE: 0.910%
Test sMAPE: 0.910%
Test R²: 0.9950
Residual Mean: 3.232
Residual Std: 180.345
Residual Skew: -0.3316
Residual Excess Kurtosis: 0.5649
Median Absolute Error: 108.127
Max Absolute Error: 561.600
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 177.323
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 2.1331
Durbin-Watson 1.5<=DW<=2.5: PASS
Jarque-Bera Statistic: 15.381
Jarque-Bera p-value: 0.000457
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 0.950
Breusch-Pagan LM p-value: 0.622038
Breusch-Pagan p>=0.05: PASS
Fit Time: 0.0017s
Test Prediction Time: 0.0002s
Training Rows Used: 2831
Model File: models\lab03\linear_regression.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=392, Val=388, MAE=199.211, MSE=70,428.989, RMSE=265.385, MAPE=1.397%, sMAPE=1.398%, R2=0.9678
Fold 2: Train=780, Val=388, MAE=197.000, MSE=80,878.594, RMSE=284.392, MAPE=1.516%, sMAPE=1.510%, R2=0.9554
Fold 3: Train=1168, Val=388, MAE=208.993, MSE=72,008.866, RMSE=268.345, MAPE=1.581%, sMAPE=1.572%, R2=0.9801
Fold 4: Train=1556, Val=388, MAE=162.133, MSE=47,353.404, RMSE=217.608, MAPE=1.101%, sMAPE=1.099%, R2=0.9922
Fold 5: Train=1944, Val=388, MAE=161.688, MSE=43,305.322, RMSE=208.099, MAPE=1.049%, sMAPE=1.051%, R2=0.9939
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
Estimator Count: 0
Tree Count: 0
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              0.97693929
   2 hour_cos                           0.02306071
   3 roll_std_6                         0.00000000
   4 lag_2                              0.00000000
   5 lag_3                              0.00000000
   6 lag_6                              0.00000000
   7 lag_12                             0.00000000
   8 lag_24                             0.00000000
   9 lag_48                             0.00000000
  10 lag_168                            0.00000000
  11 roll_mean_6                        0.00000000
  12 month_cos                          0.00000000
  13 month_sin                          0.00000000
  14 roll_std_12                        0.00000000
  15 roll_mean_24                       0.00000000
  16 roll_std_24                        0.00000000
  17 roll_mean_168                      0.00000000
  18 roll_std_168                       0.00000000
  19 hour_sin                           0.00000000
  20 dow_sin                            0.00000000
  21 dow_cos                            0.00000000
  22 roll_mean_12                       0.00000000
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 625.940 | CV RMSE Std: 164.138
CV MAE Mean: 480.595 | CV MAE Std: 119.121
CV MSE Mean: 413,353.913 | CV MSE Std: 216,014.427
CV MAPE Mean: 3.338% | CV sMAPE Mean: 3.344%
CV R² Mean: 0.8951 | CV R² Std: 0.0236
Validation MAE: 580.119
Validation MSE: 498,409.175
Validation RMSE: 705.981
Validation MAPE: 3.619%
Validation sMAPE: 3.627%
Validation R²: 0.9393
Test MAE: 458.445
Test MSE: 316,246.444
Test RMSE: 562.358
Test MAPE: 2.981%
Test sMAPE: 2.990%
Test R²: 0.9517
Residual Mean: 71.247
Residual Std: 558.384
Residual Skew: 0.0250
Residual Excess Kurtosis: -0.4242
Median Absolute Error: 399.769
Max Absolute Error: 1,627.185
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 636.015
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 1.1986
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 3.946
Jarque-Bera p-value: 0.139048
Normal Residual (JB p>=0.05): PASS
Breusch-Pagan LM: 0.431
Breusch-Pagan LM p-value: 0.806318
Breusch-Pagan p>=0.05: PASS
Fit Time: 0.1940s
Test Prediction Time: 0.0002s
Training Rows Used: 1500
Model File: models\lab03\cart.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=392, Val=388, MAE=384.480, MSE=247,466.879, RMSE=497.460, MAPE=2.763%, sMAPE=2.753%, R2=0.8868
Fold 2: Train=780, Val=388, MAE=381.938, MSE=244,717.057, RMSE=494.689, MAPE=2.962%, sMAPE=2.951%, R2=0.8651
Fold 3: Train=1168, Val=388, MAE=417.398, MSE=280,965.540, RMSE=530.062, MAPE=3.172%, sMAPE=3.155%, R2=0.9225
Fold 4: Train=1556, Val=388, MAE=625.717, MSE=692,427.050, RMSE=832.122, MAPE=4.057%, sMAPE=4.107%, R2=0.8855
Fold 5: Train=1944, Val=388, MAE=593.440, MSE=601,193.037, RMSE=775.366, MAPE=3.737%, sMAPE=3.753%, R2=0.9155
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
Estimator Count: 3
Tree Count: 3
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              0.38977571
   2 lag_24                             0.32628505
   3 roll_std_168                       0.07941479
   4 hour_sin                           0.04681238
   5 lag_3                              0.04188056
   6 lag_168                            0.03425143
   7 roll_mean_12                       0.03408296
   8 lag_2                              0.01643841
   9 month_cos                          0.00843261
  10 dow_sin                            0.00811385
  11 roll_mean_24                       0.00606566
  12 roll_std_12                        0.00592849
  13 roll_std_24                        0.00251810
  14 roll_mean_168                      0.00000000
  15 month_sin                          0.00000000
  16 roll_std_6                         0.00000000
  17 roll_mean_6                        0.00000000
  18 hour_cos                           0.00000000
  19 lag_48                             0.00000000
  20 lag_12                             0.00000000
  21 lag_6                              0.00000000
  22 dow_cos                            0.00000000
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 1,073.701 | CV RMSE Std: 229.897
CV MAE Mean: 826.095 | CV MAE Std: 163.730
CV MSE Mean: 1,195,116.684 | CV MSE Std: 491,622.913
CV MAPE Mean: 5.829% | CV sMAPE Mean: 5.801%
CV R² Mean: 0.6885 | CV R² Std: 0.0570
Validation MAE: 873.883
Validation MSE: 1,171,666.871
Validation RMSE: 1,082.436
Validation MAPE: 5.405%
Validation sMAPE: 5.444%
Validation R²: 0.8572
Test MAE: 820.168
Test MSE: 1,017,728.376
Test RMSE: 1,008.825
Test MAPE: 5.505%
Test sMAPE: 5.394%
Test R²: 0.8446
Residual Mean: -226.746
Residual Std: 983.996
Residual Skew: 0.2568
Residual Excess Kurtosis: -0.3075
Median Absolute Error: 704.117
Max Absolute Error: 2,565.065
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 1,789.489
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.3206
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 7.565
Jarque-Bera p-value: 0.022763
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 4.155
Breusch-Pagan LM p-value: 0.125223
Breusch-Pagan p>=0.05: PASS
Fit Time: 0.0520s
Test Prediction Time: 0.0011s
Training Rows Used: 1500
Model File: models\lab03\random_forest.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=392, Val=388, MAE=658.780, MSE=733,300.681, RMSE=856.330, MAPE=4.764%, sMAPE=4.714%, R2=0.6645
Fold 2: Train=780, Val=388, MAE=650.238, MSE=677,550.096, RMSE=823.134, MAPE=5.191%, sMAPE=5.052%, R2=0.6266
Fold 3: Train=1168, Val=388, MAE=880.136, MSE=1,206,296.892, RMSE=1,098.315, MAPE=7.052%, sMAPE=6.781%, R2=0.6673
Fold 4: Train=1556, Val=388, MAE=1,013.037, MSE=1,770,842.756, RMSE=1,330.730, MAPE=6.477%, sMAPE=6.651%, R2=0.7073
Fold 5: Train=1944, Val=388, MAE=928.285, MSE=1,587,592.995, RMSE=1,259.997, MAPE=5.662%, sMAPE=5.808%, R2=0.7768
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
Estimator Count: 3
Tree Count: 3
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              1.00000000
   2 month_sin                          0.00000000
   3 lag_2                              0.00000000
   4 lag_3                              0.00000000
   5 lag_6                              0.00000000
   6 lag_12                             0.00000000
   7 lag_24                             0.00000000
   8 lag_48                             0.00000000
   9 lag_168                            0.00000000
  10 roll_mean_6                        0.00000000
  11 roll_std_6                         0.00000000
  12 month_cos                          0.00000000
  13 roll_std_12                        0.00000000
  14 roll_mean_24                       0.00000000
  15 roll_std_24                        0.00000000
  16 roll_mean_168                      0.00000000
  17 roll_std_168                       0.00000000
  18 hour_sin                           0.00000000
  19 hour_cos                           0.00000000
  20 dow_sin                            0.00000000
  21 dow_cos                            0.00000000
  22 roll_mean_12                       0.00000000
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 1,941.013 | CV RMSE Std: 576.444
CV MAE Mean: 1,565.563 | CV MAE Std: 468.254
CV MSE Mean: 4,033,361.896 | CV MSE Std: 2,334,733.883
CV MAPE Mean: 11.014% | CV sMAPE Mean: 10.944%
CV R² Mean: 0.0115 | CV R² Std: 0.2179
Validation MAE: 2,380.781
Validation MSE: 8,769,015.791
Validation RMSE: 2,961.252
Validation MAPE: 13.909%
Validation sMAPE: 14.863%
Validation R²: -0.0685
Test MAE: 1,951.964
Test MSE: 5,483,736.918
Test RMSE: 2,341.738
Test MAPE: 12.132%
Test sMAPE: 12.512%
Test R²: 0.1629
Residual Mean: 878.624
Residual Std: 2,172.828
Residual Skew: 0.1250
Residual Excess Kurtosis: -0.9407
Median Absolute Error: 1,761.864
Max Absolute Error: 5,684.448
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 3,785.701
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.0569
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 19.871
Jarque-Bera p-value: 0.000048
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 167.922
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 0.0287s
Test Prediction Time: 0.0007s
Training Rows Used: 1500
Model File: models\lab03\xgboost_style.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=392, Val=388, MAE=1,031.798, MSE=1,751,974.374, RMSE=1,323.622, MAPE=7.620%, sMAPE=7.351%, R2=0.1984
Fold 2: Train=780, Val=388, MAE=1,272.027, MSE=2,442,753.988, RMSE=1,562.931, MAPE=10.398%, sMAPE=9.644%, R2=-0.3462
Fold 3: Train=1168, Val=388, MAE=1,419.246, MSE=3,007,552.705, RMSE=1,734.230, MAPE=11.310%, sMAPE=10.691%, R2=0.1704
Fold 4: Train=1556, Val=388, MAE=1,979.542, MSE=5,767,198.781, RMSE=2,401.499, MAPE=12.807%, sMAPE=13.333%, R2=0.0467
Fold 5: Train=1944, Val=388, MAE=2,125.200, MSE=7,197,329.632, RMSE=2,682.784, MAPE=12.935%, sMAPE=13.703%, R2=-0.0120
==============================================================================
```

