# BÁO CÁO TỔNG HỢP MÔ HÌNH (MODEL SUMMARY) — UNIVARIATE AEP ELECTRIC LOAD FORECASTING

## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)
- **Run ID**: `report_fix_20261127`
- **Thời điểm xuất báo cáo**: `2026-11-30 09:41:15`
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

|#|Model|Family|Status|Features|CV RMSE Mean ± Std|Validation RMSE|Test MAE|Test RMSE|Test MAPE (%)|Test R²|DW|Ljung-Box p|Jarque-Bera p|Breusch-Pagan p|Train/Train+Val Rows|Fit Time (s)|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive Last-Value | Baseline | SUCCESS | 22 | 575.926 ± 33.729 | 534.446 | 417.325 | 534.753 | 2.853 | 0.9537 | 0.3391 | 0.0000 | 0.0000 | 0.0000 | 102958 | 0.0000 |
| 2 | Linear Regression | Linear | SUCCESS | 22 | 277.589 ± 29.939 | 246.137 | 171.907 | 228.494 | 1.170 | 0.9915 | 1.9235 | 0.0000 | 0.0000 | 0.0000 | 102958 | 0.0869 |
| 3 | CART | Decision Tree | SUCCESS | 22 | 337.364 ± 19.742 | 322.511 | 244.089 | 316.215 | 1.656 | 0.9838 | 1.4112 | 0.0000 | 0.0000 | 0.0000 | 15000 | 5.5665 |
| 4 | Random Forest | Ensemble | SUCCESS | 22 | 498.419 ± 36.476 | 493.904 | 365.590 | 460.137 | 2.532 | 0.9657 | 0.3069 | 0.0000 | 0.0000 | 0.0000 | 15000 | 10.1908 |
| 5 | XGBoost-style | Gradient Boosting | SUCCESS | 22 | 775.685 ± 66.806 | 777.448 | 576.028 | 726.126 | 4.152 | 0.9147 | 0.1975 | 0.0000 | 0.0000 | 0.0000 | 18000 | 0.9397 |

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
| 1 | Cây hồi quy CART | 14134 | 14131 | 268.877 | 127,348.320 | 356.859 | 1.637 | 1.640 | 0.9820 |
| 1 | Hồi quy tuyến tính | 14134 | 14131 | 209.375 | 77,912.983 | 279.129 | 1.288 | 1.288 | 0.9890 |
| 1 | Giá trị gần nhất | 14134 | 14131 | 479.761 | 386,287.986 | 621.521 | 2.994 | 2.995 | 0.9455 |
| 1 | Rừng ngẫu nhiên | 14134 | 14131 | 403.238 | 299,686.282 | 547.436 | 2.442 | 2.447 | 0.9577 |
| 1 | Mô hình tăng cường kiểu XGBoost | 14134 | 14131 | 625.812 | 791,448.474 | 889.634 | 3.745 | 3.774 | 0.8883 |
| 2 | Cây hồi quy CART | 28265 | 14131 | 259.503 | 127,767.583 | 357.446 | 1.617 | 1.618 | 0.9819 |
| 2 | Hồi quy tuyến tính | 28265 | 14131 | 203.039 | 108,181.010 | 328.909 | 1.266 | 1.266 | 0.9846 |
| 2 | Giá trị gần nhất | 28265 | 14131 | 439.869 | 340,137.453 | 583.213 | 2.790 | 2.792 | 0.9517 |
| 2 | Rừng ngẫu nhiên | 28265 | 14131 | 375.825 | 248,847.019 | 498.846 | 2.374 | 2.368 | 0.9647 |
| 2 | Mô hình tăng cường kiểu XGBoost | 28265 | 14131 | 586.413 | 608,912.982 | 780.329 | 3.785 | 3.743 | 0.9135 |
| 3 | Cây hồi quy CART | 42396 | 14131 | 249.918 | 106,649.014 | 326.572 | 1.578 | 1.577 | 0.9846 |
| 3 | Hồi quy tuyến tính | 42396 | 14131 | 197.093 | 69,204.333 | 263.067 | 1.248 | 1.249 | 0.9900 |
| 3 | Giá trị gần nhất | 42396 | 14131 | 436.952 | 323,703.029 | 568.949 | 2.794 | 2.798 | 0.9533 |
| 3 | Rừng ngẫu nhiên | 42396 | 14131 | 368.679 | 222,082.486 | 471.256 | 2.365 | 2.358 | 0.9680 |
| 3 | Mô hình tăng cường kiểu XGBoost | 42396 | 14131 | 573.876 | 536,329.298 | 732.345 | 3.761 | 3.716 | 0.9226 |
| 4 | Cây hồi quy CART | 56527 | 14131 | 239.902 | 97,284.876 | 311.905 | 1.564 | 1.563 | 0.9844 |
| 4 | Hồi quy tuyến tính | 56527 | 14131 | 194.651 | 67,458.260 | 259.727 | 1.278 | 1.278 | 0.9892 |
| 4 | Giá trị gần nhất | 56527 | 14131 | 445.660 | 334,811.793 | 578.629 | 2.936 | 2.936 | 0.9464 |
| 4 | Rừng ngẫu nhiên | 56527 | 14131 | 348.453 | 208,109.577 | 456.190 | 2.306 | 2.296 | 0.9667 |
| 4 | Mô hình tăng cường kiểu XGBoost | 56527 | 14131 | 568.608 | 532,604.031 | 729.797 | 3.864 | 3.803 | 0.9148 |
| 5 | Cây hồi quy CART | 70658 | 14131 | 255.732 | 111,581.073 | 334.038 | 1.669 | 1.668 | 0.9815 |
| 5 | Hồi quy tuyến tính | 70658 | 14131 | 192.406 | 66,107.119 | 257.113 | 1.259 | 1.259 | 0.9890 |
| 5 | Giá trị gần nhất | 70658 | 14131 | 405.829 | 278,064.391 | 527.318 | 2.689 | 2.692 | 0.9539 |
| 5 | Rừng ngẫu nhiên | 70658 | 14131 | 400.602 | 268,704.189 | 518.367 | 2.659 | 2.647 | 0.9555 |
| 5 | Mô hình tăng cường kiểu XGBoost | 70658 | 14131 | 573.945 | 556,992.561 | 746.319 | 3.981 | 3.903 | 0.9077 |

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
CV RMSE Mean: 575.926 | CV RMSE Std: 33.729
CV MAE Mean: 441.614 | CV MAE Std: 26.348
CV MSE Mean: 332,600.931 | CV MSE Std: 38,721.421
CV MAPE Mean: 2.841% | CV sMAPE Mean: 2.843%
CV R² Mean: 0.9502 | CV R² Std: 0.0039
Validation MAE: 413.886
Validation MSE: 285,633.039
Validation RMSE: 534.446
Validation MAPE: 2.850%
Validation sMAPE: 2.852%
Validation R²: 0.9542
Test MAE: 417.325
Test MSE: 285,960.246
Test RMSE: 534.753
Test MAPE: 2.853%
Test sMAPE: 2.854%
Test R²: 0.9537
Residual Mean: -0.181
Residual Std: 534.767
Residual Skew: 0.0772
Residual Excess Kurtosis: 0.0732
Median Absolute Error: 339.000
Max Absolute Error: 2,222.000
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 85,769.827
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.3391
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 22.050
Jarque-Bera p-value: 0.000016
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 72.514
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 0.0000s
Test Prediction Time: 0.0002s
Training Rows Used: 102958
Model File: models\lab03\naive_last_value.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=14134, Val=14131, MAE=479.761, MSE=386,287.986, RMSE=621.521, MAPE=2.994%, sMAPE=2.995%, R2=0.9455
Fold 2: Train=28265, Val=14131, MAE=439.869, MSE=340,137.453, RMSE=583.213, MAPE=2.790%, sMAPE=2.792%, R2=0.9517
Fold 3: Train=42396, Val=14131, MAE=436.952, MSE=323,703.029, RMSE=568.949, MAPE=2.794%, sMAPE=2.798%, R2=0.9533
Fold 4: Train=56527, Val=14131, MAE=445.660, MSE=334,811.793, RMSE=578.629, MAPE=2.936%, sMAPE=2.936%, R2=0.9464
Fold 5: Train=70658, Val=14131, MAE=405.829, MSE=278,064.391, RMSE=527.318, MAPE=2.689%, sMAPE=2.692%, R2=0.9539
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
Estimator Count: 0
Tree Count: 0
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Absolute Coefficient
Rank Feature                         Value
------------------------------------------------------------------------------
   1 dow_cos                           52.41234002
   2 hour_cos                          40.61082961
   3 dow_sin                           20.07534014
   4 hour_sin                          13.76477924
   5 month_cos                          6.58142041
   6 lag_1                              1.76701204
   7 lag_2                              0.96985760
   8 month_sin                          0.83580861
   9 roll_mean_6                        0.53463853
  10 lag_3                              0.39287853
  11 roll_mean_12                       0.28612654
  12 roll_mean_24                       0.26381429
  13 lag_12                             0.15358121
  14 roll_std_6                         0.10028768
  15 roll_std_12                        0.07242805
  16 lag_24                             0.04178381
  17 roll_mean_168                      0.03676133
  18 lag_168                            0.02504426
  19 roll_std_24                        0.02042489
  20 lag_6                              0.01901957
  21 lag_48                             0.01781672
  22 roll_std_168                       0.00592071
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 277.589 | CV RMSE Std: 29.939
CV MAE Mean: 199.313 | CV MAE Std: 6.883
CV MSE Mean: 77,772.741 | CV MSE Std: 17,610.901
CV MAPE Mean: 1.268% | CV sMAPE Mean: 1.268%
CV R² Mean: 0.9884 | CV R² Std: 0.0021
Validation MAE: 181.675
Validation MSE: 60,583.418
Validation RMSE: 246.137
Validation MAPE: 1.237%
Validation sMAPE: 1.237%
Validation R²: 0.9903
Test MAE: 171.907
Test MSE: 52,209.585
Test RMSE: 228.494
Test MAPE: 1.170%
Test sMAPE: 1.169%
Test R²: 0.9915
Residual Mean: -3.686
Residual Std: 228.471
Residual Skew: 0.2009
Residual Excess Kurtosis: 1.6691
Median Absolute Error: 133.617
Max Absolute Error: 1,762.261
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 7,455.795
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 1.9235
Durbin-Watson 1.5<=DW<=2.5: PASS
Jarque-Bera Statistic: 2,229.357
Jarque-Bera p-value: 0.000000
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 101.184
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 0.0869s
Test Prediction Time: 0.0006s
Training Rows Used: 102958
Model File: models\lab03\linear_regression.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=14134, Val=14131, MAE=209.375, MSE=77,912.983, RMSE=279.129, MAPE=1.288%, sMAPE=1.288%, R2=0.9890
Fold 2: Train=28265, Val=14131, MAE=203.039, MSE=108,181.010, RMSE=328.909, MAPE=1.266%, sMAPE=1.266%, R2=0.9846
Fold 3: Train=42396, Val=14131, MAE=197.093, MSE=69,204.333, RMSE=263.067, MAPE=1.248%, sMAPE=1.249%, R2=0.9900
Fold 4: Train=56527, Val=14131, MAE=194.651, MSE=67,458.260, RMSE=259.727, MAPE=1.278%, sMAPE=1.278%, R2=0.9892
Fold 5: Train=70658, Val=14131, MAE=192.406, MSE=66,107.119, RMSE=257.113, MAPE=1.259%, sMAPE=1.259%, R2=0.9890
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
Estimator Count: 0
Tree Count: 0
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              0.96522948
   2 hour_cos                           0.02083844
   3 lag_2                              0.00459973
   4 lag_3                              0.00255201
   5 hour_sin                           0.00246276
   6 roll_mean_24                       0.00118253
   7 dow_sin                            0.00069158
   8 roll_std_6                         0.00062283
   9 month_cos                          0.00058719
  10 roll_std_24                        0.00031123
  11 lag_6                              0.00027189
  12 roll_std_168                       0.00018811
  13 lag_12                             0.00013961
  14 roll_std_12                        0.00008811
  15 roll_mean_6                        0.00007857
  16 lag_48                             0.00004862
  17 roll_mean_12                       0.00004669
  18 lag_24                             0.00003298
  19 dow_cos                            0.00002763
  20 month_sin                          0.00000000
  21 roll_mean_168                      0.00000000
  22 lag_168                            0.00000000
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 337.364 | CV RMSE Std: 19.742
CV MAE Mean: 254.786 | CV MAE Std: 10.804
CV MSE Mean: 114,126.173 | CV MSE Std: 13,294.059
CV MAPE Mean: 1.613% | CV sMAPE Mean: 1.613%
CV R² Mean: 0.9829 | CV R² Std: 0.0015
Validation MAE: 249.875
Validation MSE: 104,013.553
Validation RMSE: 322.511
Validation MAPE: 1.705%
Validation sMAPE: 1.701%
Validation R²: 0.9833
Test MAE: 244.089
Test MSE: 99,991.713
Test RMSE: 316.215
Test MAPE: 1.656%
Test sMAPE: 1.653%
Test R²: 0.9838
Residual Mean: -24.460
Residual Std: 315.276
Residual Skew: 0.1991
Residual Excess Kurtosis: 0.8084
Median Absolute Error: 196.672
Max Absolute Error: 1,613.220
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 6,817.620
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 1.4112
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 614.127
Jarque-Bera p-value: 0.000000
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 363.605
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 5.5665s
Test Prediction Time: 0.0076s
Training Rows Used: 15000
Model File: models\lab03\cart.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=14134, Val=14131, MAE=268.877, MSE=127,348.320, RMSE=356.859, MAPE=1.637%, sMAPE=1.640%, R2=0.9820
Fold 2: Train=28265, Val=14131, MAE=259.503, MSE=127,767.583, RMSE=357.446, MAPE=1.617%, sMAPE=1.618%, R2=0.9819
Fold 3: Train=42396, Val=14131, MAE=249.918, MSE=106,649.014, RMSE=326.572, MAPE=1.578%, sMAPE=1.577%, R2=0.9846
Fold 4: Train=56527, Val=14131, MAE=239.902, MSE=97,284.876, RMSE=311.905, MAPE=1.564%, sMAPE=1.563%, R2=0.9844
Fold 5: Train=70658, Val=14131, MAE=255.732, MSE=111,581.073, RMSE=334.038, MAPE=1.669%, sMAPE=1.668%, R2=0.9815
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
Estimator Count: 24
Tree Count: 24
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              0.31336594
   2 lag_24                             0.17283887
   3 lag_2                              0.13741045
   4 roll_mean_6                        0.08582858
   5 lag_3                              0.05412331
   6 lag_168                            0.04527111
   7 lag_48                             0.04235275
   8 roll_mean_168                      0.02471258
   9 hour_cos                           0.02349950
  10 roll_mean_12                       0.02196809
  11 roll_mean_24                       0.01900634
  12 hour_sin                           0.01542084
  13 month_cos                          0.00798779
  14 roll_std_6                         0.00663853
  15 lag_6                              0.00653237
  16 roll_std_12                        0.00646774
  17 month_sin                          0.00414523
  18 dow_sin                            0.00350372
  19 lag_12                             0.00295952
  20 roll_std_24                        0.00282522
  21 dow_cos                            0.00171479
  22 roll_std_168                       0.00142674
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 498.419 | CV RMSE Std: 36.476
CV MAE Mean: 379.359 | CV MAE Std: 22.930
CV MSE Mean: 249,485.910 | CV MSE Std: 36,581.335
CV MAPE Mean: 2.429% | CV sMAPE Mean: 2.423%
CV R² Mean: 0.9625 | CV R² Std: 0.0056
Validation MAE: 389.640
Validation MSE: 243,941.040
Validation RMSE: 493.904
Validation MAPE: 2.737%
Validation sMAPE: 2.715%
Validation R²: 0.9609
Test MAE: 365.590
Test MSE: 211,725.846
Test RMSE: 460.137
Test MAPE: 2.532%
Test sMAPE: 2.518%
Test R²: 0.9657
Residual Mean: -50.217
Residual Std: 457.401
Residual Skew: 0.3610
Residual Excess Kurtosis: 0.4853
Median Absolute Error: 312.307
Max Absolute Error: 2,338.767
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 46,668.466
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.3069
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 572.540
Jarque-Bera p-value: 0.000000
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 64.955
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 10.1908s
Test Prediction Time: 0.1134s
Training Rows Used: 15000
Model File: models\lab03\random_forest.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=14134, Val=14131, MAE=403.238, MSE=299,686.282, RMSE=547.436, MAPE=2.442%, sMAPE=2.447%, R2=0.9577
Fold 2: Train=28265, Val=14131, MAE=375.825, MSE=248,847.019, RMSE=498.846, MAPE=2.374%, sMAPE=2.368%, R2=0.9647
Fold 3: Train=42396, Val=14131, MAE=368.679, MSE=222,082.486, RMSE=471.256, MAPE=2.365%, sMAPE=2.358%, R2=0.9680
Fold 4: Train=56527, Val=14131, MAE=348.453, MSE=208,109.577, RMSE=456.190, MAPE=2.306%, sMAPE=2.296%, R2=0.9667
Fold 5: Train=70658, Val=14131, MAE=400.602, MSE=268,704.189, RMSE=518.367, MAPE=2.659%, sMAPE=2.647%, R2=0.9555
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
Estimator Count: 28
Tree Count: 28
==============================================================================
MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING
------------------------------------------------------------------------------
Ranking Type: Feature Importance
Rank Feature                         Value
------------------------------------------------------------------------------
   1 lag_1                              0.80229366
   2 lag_2                              0.08995938
   3 lag_24                             0.07831458
   4 hour_cos                           0.01415046
   5 lag_168                            0.01105429
   6 roll_std_12                        0.00139565
   7 dow_cos                            0.00119716
   8 roll_mean_6                        0.00071396
   9 hour_sin                           0.00064213
  10 dow_sin                            0.00017295
  11 roll_std_6                         0.00010578
  12 lag_48                             0.00000000
  13 lag_3                              0.00000000
  14 lag_6                              0.00000000
  15 lag_12                             0.00000000
  16 month_cos                          0.00000000
  17 month_sin                          0.00000000
  18 roll_mean_24                       0.00000000
  19 roll_std_24                        0.00000000
  20 roll_mean_168                      0.00000000
  21 roll_std_168                       0.00000000
  22 roll_mean_12                       0.00000000
==============================================================================
CROSS-VALIDATION & HOLD-OUT TEST METRICS
------------------------------------------------------------------------------
CV RMSE Mean: 775.685 | CV RMSE Std: 66.806
CV MAE Mean: 585.731 | CV MAE Std: 23.343
CV MSE Mean: 605,257.469 | CV MSE Std: 108,443.037
CV MAPE Mean: 3.827% | CV sMAPE Mean: 3.788%
CV R² Mean: 0.9094 | CV R² Std: 0.0129
Validation MAE: 610.810
Validation MSE: 604,425.631
Validation RMSE: 777.448
Validation MAPE: 4.482%
Validation sMAPE: 4.356%
Validation R²: 0.9031
Test MAE: 576.028
Test MSE: 527,259.511
Test RMSE: 726.126
Test MAPE: 4.152%
Test sMAPE: 4.059%
Test R²: 0.9147
Residual Mean: -188.193
Residual Std: 701.335
Residual Skew: 0.2544
Residual Excess Kurtosis: 0.5063
Median Absolute Error: 487.813
Max Absolute Error: 2,869.449
==============================================================================
RESIDUAL STATISTICAL DIAGNOSTICS
------------------------------------------------------------------------------
Ljung-Box (L=24) Q: 88,056.750
Ljung-Box p-value: 0.000000
Ljung-Box p>=0.05: FAIL
Durbin-Watson: 0.1975
Durbin-Watson 1.5<=DW<=2.5: FAIL
Jarque-Bera Statistic: 389.575
Jarque-Bera p-value: 0.000000
Normal Residual (JB p>=0.05): FAIL
Breusch-Pagan LM: 277.108
Breusch-Pagan LM p-value: 0.000000
Breusch-Pagan p>=0.05: FAIL
Fit Time: 0.9397s
Test Prediction Time: 0.0389s
Training Rows Used: 18000
Model File: models\lab03\xgboost_style.pkl
==============================================================================
5-FOLD CV DETAIL
------------------------------------------------------------------------------
Fold 1: Train=14134, Val=14131, MAE=625.812, MSE=791,448.474, RMSE=889.634, MAPE=3.745%, sMAPE=3.774%, R2=0.8883
Fold 2: Train=28265, Val=14131, MAE=586.413, MSE=608,912.982, RMSE=780.329, MAPE=3.785%, sMAPE=3.743%, R2=0.9135
Fold 3: Train=42396, Val=14131, MAE=573.876, MSE=536,329.298, RMSE=732.345, MAPE=3.761%, sMAPE=3.716%, R2=0.9226
Fold 4: Train=56527, Val=14131, MAE=568.608, MSE=532,604.031, RMSE=729.797, MAPE=3.864%, sMAPE=3.803%, R2=0.9148
Fold 5: Train=70658, Val=14131, MAE=573.945, MSE=556,992.561, RMSE=746.319, MAPE=3.981%, sMAPE=3.903%, R2=0.9077
==============================================================================
```

