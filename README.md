# Phân tích Chuỗi thời gian (Time Series Analysis) — Lab 01 → Lab 04

Repository chứa mã nguồn, dữ liệu, notebook, báo cáo và tài liệu hướng dẫn cho bốn bài thực hành môn **Time Series Analysis (Phân tích Chuỗi Thời gian)** — University of Transport in Ho Chi Minh City (UTH).

README này mô tả **trạng thái hiện tại của repository** (`main`), bao gồm: từng lab làm việc gì, chạy bằng lệnh nào, và **file/thư mục nào trong project đang giữ nhiệm vụ gì**. Các file trong `agents/` và một phần `docs/` vẫn giữ tên/path của bản đầu; khi cần đối chiếu, ưu tiên `config.yaml`, `src/` và `script/`.

## 1. Tổng quan các lab

| Lab | Chủ đề | Dữ liệu | Phương pháp chính | Entry point | Kết quả tiêu biểu |
| --- | --- | --- | --- | --- | --- |
| **Lab 01** | EDA, White Noise, Decomposition, chất lượng dữ liệu | `AirPassengers.csv` (144 tháng, 1949–1960, chu kỳ 12) | ACF/PACF 40 lags, 1000 điểm nhiễu trắng, Classical + STL decomposition, ffill/interpolation, Z-score/IQR | `python script/lab01/run_lab01.py` | ACF(1) = 0.948; multiplicative thắng additive; dữ liệu "rất phù hợp" cho SARIMA |
| **Lab 02** | Tính dừng, ADF, ARIMA/SARIMA | `Monthly Retail Sales.csv` (204 tháng) + `AirPassengers.csv` (144 tháng) | ADF, sai phân `d=1`, `D=1, s=12`, AR/MA/ARIMA/SARIMA/Log-SARIMA, residual diagnostics | `python script/lab02/run_lab02.py` | Dataset 1: SARIMA(0,1,1)(0,1,1)₁₂ RMSE 1.84; Dataset 2: Log-SARIMA(1,1,0)(0,1,1)₁₂ RMSE 15.12 |
| **Lab 03** | Dự báo điện năng đơn biến, mô hình tự cài bằng NumPy | `AEP_hourly.csv` (121.273 dòng thô → 121.296 giờ sạch) | Lag/rolling/calendar, split 70/15/15, 5-fold walk-forward CV, 5 estimator tự cài | `python script/lab03/run_lab03.py` hoặc `python script/run_lab.py --lab 03` | Champion Linear Regression; Test RMSE 228,49 MW, R² 0.9915 |
| **Lab 04** | Dự báo đa biến (điện + thời tiết) và giao thông PEMS-BAY | `electricity_load.csv`, `pems-bay.h5`, `adj_mx_bay.pkl` | VAR, XGBoost, Residual LSTM, DCRNN (+ TCN/LSTM baseline), 5-fold CV, walk-forward 168h, auto-GPU | `python script/lab04/run_lab04.py` | XGBoost hold-out RMSE 6.320,97 kW; VAR ổn định nhất CV; DCRNN thắng mọi horizon PEMS-BAY |

**Nguyên tắc chung:** dữ liệu gốc chỉ đọc; dữ liệu sinh ra ghi vào `data/processed/labXX/`; chia tập theo thời gian (`shuffle: false`); seed `42`; tham số tập trung trong `config.yaml`; báo cáo render từ artifact thật (`Zero Hardcoding`).

## 2. Cài đặt và lệnh chạy

### 2.1. Cài đặt

```powershell
python -m pip install -r requirements.txt
```

Thư viện khai báo trong `requirements.txt`: `numpy`, `pandas`, `matplotlib`, `statsmodels`, `scipy`, `jupyter`, `tabulate`, `scikit-learn`, `seaborn`, `xgboost`, `torch`, `pyyaml`, `joblib`, `h5py`, `pillow`, `ipykernel`, `nbformat`, `pytest`. Lab 04 có thể cài thêm PyTorch CUDA riêng (`torch/torchvision/torchaudio` từ index cu121) xem `docs/lab04/EXECUTION_GUIDE.md`.

### 2.2. Chạy từng lab (từ thư mục gốc)

```powershell
# Lab 01 — pipeline 6 giai đoạn
python script/lab01/run_lab01.py
python script/lab01/run_lab01.py --bundle-docs        # copy 15 PNG sang docs/lab01/images/
python script/lab01/render_report.py                  # render lại báo cáo từ latest_run.json

# Lab 02 — cả 2 dataset, chế độ full
python script/lab02/run_lab02.py
python script/lab02/run_lab02.py --dataset dataset1 --mode standard --bundle-docs
python script/lab02/run_lab02.py --dataset all --mode auto
python script/lab02/run_lab02_experiments.py --dataset all --mode full
python script/lab02/render_report.py --dataset all

# Lab 03 — pipeline 11 phase (CLI được hỗ trợ)
python script/lab03/run_lab03.py
python script/lab03/run_lab03.py --fast                # cắt rows + giảm tham số cây (vẫn 5 fold)
python script/lab03/run_lab03.py --no-cv
python script/lab03/run_lab03.py --run-id ten_run_cua_ban
python script/run_lab.py --lab 03                     # dispatcher dùng chung

# Lab 04 — pipeline 7 giai đoạn
python script/lab04/run_lab04.py
python script/lab04/run_lab04.py --bundle-docs
python script/lab04/render_report.py
```

**Bảng cờ CLI thực tế**

| Script | Cờ / mặc định |
| --- | --- |
| `script/run_lab.py` | `--lab` **bắt buộc** (`01`/`02`/`03`/`04`); `--fast`, `--no-cv`, `--run-id` (chỉ tác dụng với `03`); `--dataset` (`dataset1`/`dataset2`/`all`, mặc định `all`) và `--mode` (`full`/`standard`/`quick`, mặc định `full`, chỉ tác dụng với `02`); `--bundle-docs` (01/02/04) |
| `script/lab01/run_lab01.py` | Không argparse; chỉ nhận diện `--bundle-docs` |
| `script/lab01/render_report.py` | Không cờ; `main(run_id=None)` |
| `script/lab02/run_lab02.py` | `--dataset {dataset1,dataset2,all}` = `all`; `--mode {standard,full,auto}` = `full`; `--no-figures`; `--verbose`; `--bundle-docs` |
| `script/lab02/run_lab02_experiments.py` | `--dataset`, `--mode`, `--no-figures`, `--verbose` (không có `--bundle-docs`) |
| `script/lab02/render_report.py` | `--dataset {dataset1,dataset2,all}` = `all` |
| `script/lab03/run_lab03.py` | `--fast`, `--no-cv`, `--run-id` (mặc định timestamp `YYYYMMDD_HHMMSS`) |
| `script/lab03/render_report.py` | **Không phải CLI** — module renderer được `src/lab03/lab03_utils/report.py` nạp qua importlib |
| `script/lab04/run_lab04.py` | Không argparse; chỉ nhận diện `--bundle-docs`. Các cờ `--skip-eda/--skip-kfold/--skip-pems/--skip-train` trong docs cũ **không tồn tại trong code** |
| `script/lab04/render_report.py` | Không cờ; `main(run_id=None)` |

Notebook: `notebooks/lab01/Lab01_TimeSeries.ipynb`, `notebooks/lab02/Lab02_TimeSeries_Dataset{1,2}.ipynb` là tài liệu phân tích/đối chiếu; `notebooks/lab03/Lab03_Visual_Exploration.ipynb` là **visualization-only** (19 ảnh, không ghi log/progress); `notebooks/lab04/lab04.ipynb` là walkthrough từng bước. Pipeline chính vẫn chạy qua script.

### 2.3. Kiểm thử

```powershell
python tests/lab01/run_all_tests.py
python tests/lab02/run_all_tests.py
python tests/lab03/run_all_tests.py        # hoặc: python -m unittest tests.lab03.test_lab03
python tests/lab04/run_all_tests.py        # hoặc: pytest tests/lab04 -v
```

Test pipeline Lab 01/Lab 02 chạy lại toàn trình và kiểm tra file PDF, cần Edge/Chrome (Lab 01 có fallback ReportLab). Với Lab 03, chạy qua runner/unittest/pytest để load đủ 15 test; chạy trực tiếp file test có thể bỏ sót 5 test pipeline (xem mục 3.8).

## 3. Cấu trúc repository — file nào làm việc gì

### 3.1. Sơ đồ thư mục

```text
├── .gitignore / .gitattributes   # Luật ignore dữ liệu thô & artifact LaTeX; *.pkl đánh dấu binary
├── config.yaml                   # Cấu hình dùng chung: top-level = Lab 04; lab01/lab02/lab03 = từng lab
├── requirements.txt              # 18 dependency
├── README.md                     # File này
├── texput.log                    # Log compile pdflatex bị lỗi (artifact cũ, không phải trạng thái main.pdf)
├── .vscode/launch.json           # Debug Chrome localhost:8080 (không liên quan pipeline Python)
├── agents/                       # Đề bài gốc, luật, step-by-step (có lab01, lab02, lab04; KHÔNG có lab03)
├── data/
│   ├── raw/                      # Dữ liệu gốc: AirPassengers.csv, Monthly Retail Sales.csv, AEP_hourly.csv
│   ├── processed/                # Dữ liệu sinh ra theo run (hiện chỉ có .gitkeep)
│   └── sensor_graph/             # adj_mx_bay.pkl — ma trận kề PEMS-BAY cho DCRNN
├── docs/
│   ├── lab01/ … lab04/           # EXECUTION_GUIDE, FILE_GUIDE, phase docs, model docs, báo cáo đồng bộ
├── latex_report/                 # main.tex + 4 chapters/*.tex + main.pdf (tổng hợp 4 lab)
├── logs/labXX/                   # pipeline_<run_id>.log, *_structured.jsonl, log thực nghiệm
├── models/labXX/                 # best_model.pkl, champion.pkl, *.pt, scaler
├── notebooks/labXX/              # Notebook tương tác/trực quan hóa
├── progress_results/labXX/       # latest_run.json + run_summary_<run_id>.json (nguồn render báo cáo)
├── reports/
│   ├── lab01/ … lab04/           # figures/, metrics/, báo cáo HTML/MD/PDF theo run
│   ├── model_summary/labXX/      # Bảng so sánh mô hình csv/json/md
├── script/
│   ├── run_lab.py                # Dispatcher chung --lab 01|02|03|04
│   └── labXX/run_labXX.py, render_report.py, run_lab02_experiments.py
├── src/
│   ├── common/                   # data_loader dùng chung Lab 01/02
│   └── lab01/ … lab04/           # Pipeline, xử lý, mô hình, tracking, report của từng lab
└── tests/labXX/                  # run_all_tests.py + test_*.py
```

### 3.2. File ở thư mục gốc

| File | Nhiệm vụ |
| --- | --- |
| `config.yaml` | 322 dòng; phần **top-level** cấu hình Lab 04 (`project`, `paths`, `hardware`, `data`, `preprocessing`, `models`, `evaluation`), các nhánh `lab01:`, `lab02:`, `lab03:` cấu hình riêng. Mọi đường dẫn/tỷ lệ/seed/tham số mô hình đọc từ đây. |
| `requirements.txt` | Khai báo 18 thư viện (xem mục 2.1). |
| `.gitignore` | Bỏ qua nội dung `data/raw/`, `data/processed/`, `data/sensor_graph/`, `*.h5`, cache Python, artifact build LaTeX; vẫn giữ `.gitkeep` và một số file dữ liệu đã force-add. |
| `.gitattributes` | Một dòng `*.pkl binary` — đánh dấu pickle (ma trận DCRNN) là nhị phân. |
| `texput.log` | Log lần chạy `pdflatex main.tex` bị `Emergency stop` tại thư mục gốc; artifact lỗi, **không phản ánh** nội dung `latex_report/main.pdf` hiện tại. |
| `.vscode/launch.json` | Cấu hình debug Chrome `http://localhost:8080`; không ảnh hưởng pipeline. |

### 3.3. `agents/` — đề bài và quy tắc gốc

| File | Nhiệm vụ |
| --- | --- |
| `agents/lab01/LAB01.md` | Đề bài chương 2: 6 bài tập (ACF/PACF 40 lags, white noise 1000 điểm, decomposition, chất lượng dữ liệu, trực quan hóa, báo cáo). |
| `agents/lab01/RULE.md` | 7 quy tắc: AI hỗ trợ, con người chốt kết luận; cấm over-engineer; cố định 40 lags / 1000 điểm / period 12; giới hạn thư viện; raw read-only. |
| `agents/lab01/StepbyStep.md` | Timeline 5 giai đoạn, ánh xạ bài tập → notebook → module, yêu cầu ghi dữ liệu sạch ra `data/processed/`. |
| `agents/lab02/LAB02.md` | Đề bài ADF & ARIMA/SARIMA cho 2 dataset, 6 mục tiêu học tập. |
| `agents/lab02/RULE.md` | Quy tắc: con người chốt `(p,d,q)/(P,D,Q,s)`, `shuffle=False`, chống leakage, chạy cả ARIMA lẫn SARIMA `s=12`, residual diagnostics, MAE/RMSE/MAPE. |
| `agents/lab02/StepbyStep_Dataset01.md` | Quy trình riêng cho Monthly Retail Sales: EDA → ADF → sai phân → ACF/PACF → ARIMA → đánh giá. |
| `agents/lab02/StepbyStep_Dataset02.md` | Quy trình riêng cho AirPassengers: bắt buộc ARIMA + SARIMA `s=12`, kèm Bài nâng cao log-transform. |
| `agents/lab04/LAB04.md` | Đề bài đầy đủ: yêu cầu 1–11 (điện + thời tiết) và yêu cầu 12 (PEMS-BAY/DCRNN 15/30/60 phút). |
| `agents/lab04/RULE.md` | Chống rò rỉ 70/15/15 + in-fold scaler, 3 tầng kiểm định, auto-GPU/AMP, 5 chỉ số, docstring 5W1H, AC01–AC15. |
| `agents/lab04/StepbyStep.md` | Sơ đồ 7 giai đoạn và tiêu chí bàn giao; một số path/lệnh ở đây đã lỗi thời (xem mục 6). |

> `agents/lab03/` **không còn tồn tại**: 3 file "copy" của Lab 03 đã bị xóa trong lần cập nhật `main` gần nhất. Nội dung tương đương nằm ở `docs/lab03/` và code `src/lab03/`.

### 3.4. `docs/` — hướng dẫn, tài liệu kỹ thuật, báo cáo đồng bộ

| Nhóm | File | Nhiệm vụ |
| --- | --- | --- |
| **Lab 01** | `01_EDA_Phase.md` … `05_Reporting_Phase.md` | Mô tả 5 phase: nạp/EDA/ACF-Ljung-Box, decomposition, chất lượng dữ liệu, trực quan hóa, render báo cáo. |
| | `EXECUTION_GUIDE.md` / `FILE_GUIDE.md` | Lệnh chạy pipeline và bản đồ module. Guide còn trỏ notebook tới `script/lab01/…` (thực tế ở `notebooks/lab01/`). |
| | `LAB_01_REPORT.{md,html,pdf}` | Bộ báo cáo kết quả run `20261123_154119_4f8c41`; bản HTML nhúng 15 ảnh Base64. |
| | `CÂU HỎI ÔN TẬP CUỐI CHƯƠNG 2.docx` | Tài liệu câu hỏi ôn tập kèm theo đề. |
| **Lab 02** | `01_EDA_and_Split_Phase.md` … `04_Modeling_and_Evaluation_Phase.md` | 4 phase: EDA + split 80/20, ADF, ACF/PACF 36 lags, huấn luyện/đánh giá 5 họ mô hình. |
| | `AR.md`, `MA.md`, `ARIMA.md`, `SARIMA.md` | Giải thích từng họ mô hình kèm input/output và metric. |
| | `MODEL_GUIDE.md` | Cẩm nang 13 khái niệm (ADF, ACF/PACF, AIC/BIC, MAE/RMSE/MAPE/R², residual diagnostics…). |
| | `LAB02_ARCHITECTURE.md` | Kiến trúc v2.0.0: `config.yaml → src/common → src/lab02 → script → reports`, nguyên tắc Zero Hardcoding. |
| | `EXECUTION_GUIDE.md` / `FILE_GUIDE.md` | Lệnh chạy và bản đồ module; cờ CLI ở đây khớp với code. |
| | `LAB_02_DATASET{1,2}_REPORT.{md,html,pdf}` | Bộ báo cáo riêng cho từng dataset. |
| | `LAB02_REPORT.md` | Báo cáo tổng hợp (run ID cũ hơn so với artifact hiện tại — xem mục 6). |
| | `experiment_logs.csv` | Nhật ký 81 dòng: Run_ID, model, order, AIC/BIC, MAE/RMSE/MAPE/R², Ljung-Box, thời gian chạy. |
| **Lab 03** | `README.md` | Chỉ mục tài liệu bằng tiếng Việt: bắt đầu từ notebook visual, guide, file guide, architecture, methodology, 5 model docs, 11 phase docs. |
| | `EXECUTION_GUIDE.md` / `FILE_GUIDE.md` | Hướng dẫn `script/run_lab.py --lab 03`, `script/lab03/run_lab03.py`, notebook; bản đồ 24 đường dẫn. |
| | `ARCHITECTURE.md` / `methodology.md` / `MODEL_SUMMARY_SPEC.md` | Luồng dữ liệu & chống leakage; định nghĩa metric; đặc tả `model_summary.*`, `cv_fold_metrics.csv`. |
| | `DELIVERABLE_CHECKLIST.md` | Checklist bàn giao đã hoàn tất, kèm 4 lệnh xác minh. |
| | `models/*.md` (5 file) | Tài liệu Naive, Linear Regression, CART, Random Forest, XGBoost-style (5 mục: Purpose/Input-Output/How to do/Metrics/Used data). |
| | `phases/*.md` (11 file) | Tài liệu 11 phase: Ingestion → Cleaning → Features → Splitting → CV → Training → Selection → Inference → Evaluation → Reporting → Tracking. |
| | `Lab03_Report.html` / `.pdf` | HTML là stub lưu trữ (tự khẳng định không phải kết quả AEP thật, link tới report chính); PDF là bản đồng bộ. |
| **Lab 04** | `LAB_04_DESCRIPTION.md` | Tổng quan đề bài, kiến trúc, tiêu chí nghiệm thu. |
| | `EXECUTION_GUIDE.md` / `FILE_GUIDE.md` | Cài đặt CUDA, chạy pipeline/render; guide có vài lệnh/path lỗi thời (xem mục 6). |
| | `Eda_Phase.md`, `Preprocessing_Phase.md`, `Feature_Engineering_Phase.md`, `Training_Phase.md`, `Inference_Phase.md`, `Evaluation_Phase.md`, `Tests_Phase.md` | 7 tài liệu phase theo chuẩn 5 mục. |
| | `VAR_Baseline.md`, `Multivariate_XGBoost.md`, `LSTM_Architecture.md`, `DCRNN.md`, `Model_Comparison.md` | Tài liệu 4 kiến trúc + bảng đối chiếu. |
| | `LAB_04_REPORT.{md,html,pdf}` | Báo cáo run `20261126_212116_d28130` (HTML ~13,5 MB nhúng ảnh). |
| | `figures/*.png` (24 file) | Bản đồng bộ các biểu đồ Lab 04 (EDA, residual, ablation, PEMS-BAY, training curves…). |

### 3.5. `src/` — mã nguồn (file nào làm việc gì)

**Dùng chung**

| File | Nhiệm vụ |
| --- | --- |
| `src/__init__.py`, `src/common/__init__.py` | Đánh dấu gói; re-export tiện ích đọc dữ liệu. |
| `src/common/data_loader.py` | `load_time_series_csv()` → `DatetimeIndex` sort + metadata kiểm toán; `split_chronological()` chia train/test theo thời gian. Dùng cho Lab 01/02. |

**Lab 01** (`src/lab01/`)

| File | Nhiệm vụ |
| --- | --- |
| `__init__.py`, `utils.py` | Khai báo gói; load nhánh `lab01` của config, seed, `generate_run_id`, JSON I/O, tạo thư mục. |
| `data_loader.py` | Nạp `AirPassengers.csv` (144 tháng), audit schema, ghi `airpassengers_clean.csv` + `data_inspection_summary.json`. |
| `eda.py` | `build_eda_profile`, `analyze_acf_pacf(nlags=40)`, `analyze_white_noise(n=1000)`; xuất ảnh `01_`–`04_` và metrics JSON. |
| `decomposition.py` | Classical additive/multiplicative + STL `period=12`, đo trend/seasonal strength; ảnh `05_`–`07_`. |
| `quality.py` | Giả lập 11 NaN + 3 outlier, so sánh ffill/interpolation và 4 cách phát hiện outlier; ảnh `08_`–`12_`. |
| `visualize.py` | Kho vẽ 15 biểu đồ (rolling stats, seasonal index, heatmap…); ảnh `13_`–`15_`. |
| `tracking.py` | Ghi `logs/lab01/*.log`, `pipeline_structured.jsonl`, `progress_results/lab01/*.json`. |
| `report.py` | Nạp động `script/lab01/render_report.py`, đánh dấu run `COMPLETED`, trả 3 path báo cáo. |
| `pipeline.py` | `run_full_pipeline()` điều phối 6 giai đoạn. |

**Lab 02** (`src/lab02/`, namespace package — không có `__init__.py`)

| File | Nhiệm vụ |
| --- | --- |
| `utils.py`, `tracking.py`, `logging_config.py` | Config nhánh `lab02`, run ID, log pipeline, log thực nghiệm theo nhãn stage. |
| `data_loader.py` | `load_dataset`/`split_dataset`: đọc 2 dataset theo config, chia 80/20 `shuffle=False`. |
| `stats.py` | ADF (`autolag="AIC"`, ngưỡng `p<0.05`), `significant_lags`, `plot_acf_pacf`. |
| `acf_pacf_analysis.py` | Dựng bảng 36 lags, vạch ngưỡng 95%, giải cấu trúc cut-off/tail-off. |
| `modeling.py` | `fit_arima`, `fit_sarima`, residual diagnostics, forecast Test, metric MAE/RMSE/MAPE/R², các hàm vẽ đối chứng. |
| `model_summary.py` | `ModelSummaryRegistry`: đăng ký experiment/failure, xuất `.csv/.json/.md`, interpretation tự động theo `Scale_Group`. |
| `visualize.py` | Giữ nét vẽ gốc của 2 notebook: original series, split, differencing, battle plot, log diagnostics. |
| `scipy_tsa_compat.py` | Engine dự phòng pure NumPy/SciPy khi thiếu statsmodels/sklearn (ACF/PACF/ADF/Ljung-Box/ARIMA/SARIMAX…). |
| `pipeline.py`, `report.py` | Điều phối pipeline; nạp động renderer để xuất 6 file báo cáo. |
| `lab02_models/ar_model.py` | `fit_ar_model`, `run_ar_experiment` — AR(p) = ARIMA(p,d,0). |
| `lab02_models/ma_model.py` | `fit_ma_model`, `run_ma_experiment` — MA(q) = ARIMA(0,d,q). |
| `lab02_models/arima_model.py` | `fit_arima_model`, `run_arima_experiment` — ARIMA(p,d,q) không mùa vụ. |
| `lab02_models/sarima_model.py` | `fit_sarima_model`, `run_sarima_experiment` — SARIMA/Log-SARIMA, đảo log về thang gốc. |
| `lab02_models/candidate_registry.py` | Registry ứng viên `standard`/`full`, auto-identify `d/D` trên cả không gian gốc và log. |
| `lab02_models/__init__.py` | Re-export 4 cặp fit/experiment + registry. |

**Lab 03** (`src/lab03/`)

| File | Nhiệm vụ |
| --- | --- |
| `utils.py` | `load_config(config_path, fast)` đọc riêng nhánh `lab03`, deep-merge `fast_overrides` khi `--fast`; seed/đường dẫn. |
| `pipeline.py` | Orchestrator 11 phase: ingest → clean → features → split → CV → train → selection → evaluation → inference → figures → summary → report/tracking; `build_model_factories()`. |
| `logging_utils.py` | `RunLogger` (log + JSONL có timestamp) và `ProgressTracker` (latest_run.json + run_summary). |
| `data.py` | `make_synthetic_hourly_series` (chỉ smoke test), `load_hourly_series` (sort/dedupe/nội suy ≤3h), `chronological_split` 70/15/15. |
| `features.py` | Lag `[1,2,3,6,12,24,48,168]`, rolling mean/std `shift(1)`, calendar sin/cos, `recursive_forecast`. |
| `cv.py` | `expanding_window_splits`, `evaluate_walk_forward` 5 fold, trả mean/std các metric. |
| `metrics.py` | `regression_metrics` (MAE/MSE/RMSE/MAPE/sMAPE/R²) + `residual_diagnostics`. |
| `plotting.py` | `save_all_figures` — 10 PNG pipeline tại `reports/lab03/figures/<run_id>/`. |
| `lab03_models/naive_baseline.py` | `NaiveLastValue` — baseline dùng `lag_1`. |
| `lab03_models/linear_regression.py` | `LinearRegressionScratch(ridge=1e-8)` — OLS/ridge thuần NumPy. |
| `lab03_models/decision_tree.py` | `DecisionTreeRegressorScratch` — CART variance reduction, quantile thresholds, feature importance. |
| `lab03_models/random_forest.py` | `RandomForestRegressorScratch` — bootstrap CART + random feature subset. |
| `lab03_models/xgboost_scratch.py` | `XGBoostScratch` — boosting Taylor bậc 2 + histogram; **không phải** thư viện XGBoost. |
| `lab03_utils/report.py` | `write_report_bundle()` — nạp renderer, sinh `Lab03_Report.{md,html,pdf}` đồng bộ. |

**Lab 04** (`src/lab04/`, namespace package — không có `__init__.py`)

| File | Nhiệm vụ |
| --- | --- |
| `utils.py` | Đọc toàn bộ config, seed, path, `get_compute_device()` (CUDA/MPS/CPU, AMP FP16, cudnn benchmark), pickle/JSON I/O. |
| `data_loader.py` | Nạp `electricity_load.csv` (hoặc synthesize thời tiết nếu thiếu cột rõ), `pems-bay.h5` (h5py), `adj_mx_bay.pkl`; `FEATURE_DESCRIPTIONS`. |
| `eda.py` | 13 stats mô tả, Pearson/Spearman, 7–8 figure EDA, cross-correlation lag 0..24. |
| `preprocess.py` | ADF + sai phân cho VAR, split 70/15/15, 106 features tabular, sequence `(N,24,4)`, 5-fold TimeSeriesSplit, tensor PEMS-BAY. |
| `model.py` | `VARForecaster`, `XGBoostForecaster`, `StackedLSTMNet`/`LSTMForecaster`, `DCRNNNet`, `MultiHorizonTCNNet`, `MultiHorizonPemsLSTMNet`, `SpatioTemporalTrainer`. |
| `train.py` | 5-fold CV, weather ablation, huấn luyện hold-out + bộ 3 mô hình PEMS-BAY; EarlyStopping, lưu weights. |
| `evaluate.py` | 5 chỉ số sau inverse-transform, walk-forward 168h, benchmark PEMS-BAY, trả lời 6 câu hỏi Mục 11. |
| `visualize.py` | 16 figure bổ sung (tổng 23), dpi 220, đồng bộ `reports/lab04/figures` + `docs/lab04/figures`. |
| `model_summary.py` | 36 model cards (24 dataset1 + 12 dataset2), residual diagnostics, trích trọng số/tham số thật. |
| `tracking.py`, `report.py` | Log/progress Lab 04; nạp `script/lab04/render_report.py`. |
| `pipeline.py` | `run_full_pipeline()` điều phối 7 giai đoạn theo thứ tự loader → eda → preprocess → train → evaluate → visualize → report. |

### 3.6. `script/` — điểm chạy và renderer

| File | Nhiệm vụ |
| --- | --- |
| `script/run_lab.py` | Dispatcher chung: đọc `--lab`, gọi subprocess tới `script/labXX/run_lab*.py` và chuyển cờ tương ứng. |
| `script/lab01/run_lab01.py` | Gọi `src.lab01.pipeline.main()`; `--bundle-docs` copy 15 PNG sang `docs/lab01/images/`. |
| `script/lab01/render_report.py` | Renderer Lab 01: thu facts từ `latest_run.json`, nhúng Base64, xuất HTML/PDF/MD + bản `report_<run_id>.*`. |
| `script/lab02/run_lab02.py` | CLI `--dataset/--mode/--no-figures/--verbose/--bundle-docs`; gọi pipeline Lab 02. |
| `script/lab02/run_lab02_experiments.py` | Chạy riêng lưới thực nghiệm AR/MA/ARIMA/SARIMA/Log-SARIMA, ghi model summary + progress + ảnh. |
| `script/lab02/render_report.py` | Render 6 file báo cáo; đọc `progress_results/lab02/<dataset>/latest_run.json`. |
| `script/lab03/run_lab03.py` | Wrapper CLI gọi `src.lab03.pipeline.run_pipeline(run_id, fast, run_cv)`; in summary, exit 0/1. |
| `script/lab03/render_report.py` | Module renderer (không có CLI): gộp 19 ảnh notebook + 10 ảnh pipeline, xuất MD/HTML/PDF. |
| `script/lab04/run_lab04.py` | Gọi `src.lab04.pipeline.main()`; `--bundle-docs` copy PNG sang `docs/lab04/images/`. |
| `script/lab04/render_report.py` | Renderer Lab 04: `collect_report_facts`, HTML/PDF/MD, copy sang `docs/lab04` và bản `<run_id>`. |

### 3.7. `notebooks/`

| File | Nhiệm vụ |
| --- | --- |
| `notebooks/lab01/Lab01_TimeSeries.ipynb` | 44 cells: 7 mục báo cáo (EDA, ACF/PACF, white noise, decomposition, data quality, visualization, kết luận). |
| `notebooks/lab02/Lab02_TimeSeries_Dataset1.ipynb` | 39 cells: Bài 1–6 cho Monthly Retail Sales, chọn `SARIMA(0,1,1)(0,1,1)₁₂`. |
| `notebooks/lab02/Lab02_TimeSeries_Dataset2.ipynb` | 51 cells: Bài 1–6 + Bài 7 log-transform cho AirPassengers, chọn `Log-SARIMA(1,1,0)(0,1,1)₁₂`. |
| `notebooks/lab03/Lab03_Visual_Exploration.ipynb` | 33 cells, **visualization-only**: 19 ảnh EDA/CV/forecast/dự báo 24h ở `reports/lab03/figures/notebook_visual_exploration/`. (Tên cũ `Lab03_TimeSeries.ipynb` đã bị thay trong lần pull.) |
| `notebooks/lab04/lab04.ipynb` | 38 cells: walkthrough 19 mục từ GPU/config → EDA → preprocess → train → evaluate → report → model summary. |

### 3.8. `tests/`

| File | Nhiệm vụ |
| --- | --- |
| `tests/lab01/run_all_tests.py` | Discover `test_*.py`; các file test Lab 01 không có `__main__` nên dùng runner này. |
| `tests/lab01/test_01_data_and_acf.py` | 144 quan sát, 0 missing, ACF/PACF đúng 40 lags, peak mùa vụ 12. |
| `tests/lab01/test_02_white_noise_and_decomposition.py` | 1000 điểm seed 42, Ljung-Box, 5 dòng so sánh; STL `F_T>0.9`, `F_S>0.8`. |
| `tests/lab01/test_03_quality_and_imputation.py` | 11 NaN giả lập, sạch sau interpolation, `STL_Log_Robust_MAD` tp=3. |
| `tests/lab01/test_04_pipeline_and_report.py` | End-to-end: 15 ảnh, `latest_run.json`, đủ 3 file báo cáo. |
| `tests/lab02/run_all_tests.py` | Discover/test runner Lab 02. |
| `tests/lab02/test_lab02_architecture.py` | 7 test: logger, split, ADF/ACF-PACF, wrapper model, registry, runner, auto-identify dual-space. |
| `tests/lab02/test_lab02_pipeline_and_reports.py` | 2 test: load 204/144 obs; pipeline `standard` → 6 file báo cáo. |
| `tests/lab03/run_all_tests.py` | Runner discover `tests/lab03` (tạo trong lần pull gần nhất). |
| `tests/lab03/test_lab03.py` | 10 test thuần (features causal, split, CV, metrics, 5 model, config, docs) + 5 test pipeline chạy `run_pipeline(fast=True)` trên dữ liệu AEP thật. Dùng runner/unittest/pytest để load đủ 15 test. |
| `tests/lab04/run_all_tests.py` | Runner có bảng tổng kết PASS/FAIL/ERROR. |
| `tests/lab04/test_01_data_and_eda.py` … `test_05_model_summary.py` | 24 test: config/hardware/EDA; leakage & scaler/106 features/5-fold; architecture VAR/XGB/LSTM/DCRNN; 5 chỉ số & walk-forward; 36 model cards & CSV/JSON. |

### 3.9. `data/`

| File / thư mục | Nhiệm vụ |
| --- | --- |
| `data/raw/AirPassengers.csv` | 144 tháng `Month,Passengers` (MS, 1949–1960); dùng cho Lab 01 và Lab 02 dataset2. |
| `data/raw/Monthly Retail Sales.csv` | 204 tháng `date,value` (MS, 1991–2008); dùng cho Lab 02 dataset1. |
| `data/raw/AEP_hourly.csv` | 121.273 dòng `Datetime,AEP_MW` (giờ, 2004–2018); sau sort/bỏ 4 trùng/bù 27 giờ → 121.296; dùng cho Lab 03. |
| `data/sensor_graph/adj_mx_bay.pkl` | Ma trận kề PEMS-BAY gốc 325 cảm biến (2.694 cạnh); config cắt còn 207 cho DCRNN. Đã force-add dù nằm trong vùng ignore. |
| `data/processed/lab01…lab04/` | Thư mục output dữ liệu đã xử lý/theo run; hiện chỉ có `.gitkeep` (artifact sinh ra không commit). |
| `data/raw/electricity_load.csv`, `data/raw/pems-bay.h5` | **Cần cho Lab 04 nhưng hiện thiếu** (bị `.gitignore` chặn). Pipeline Lab 04 không chạy lại được nếu không bổ sung; báo cáo hiện là artifact có sẵn. |

### 3.10. `reports/`

| Đường dẫn | Nhiệm vụ |
| --- | --- |
| `reports/lab01/figures/` | 15 PNG `01_`…`15_` (overview, ACF/PACF, white noise, decomposition, quality, rolling, heatmap). |
| `reports/lab01/metrics/` | 4 JSON: `eda_acf_whitenoise_summary`, `decomposition_summary`, `data_quality_summary`, `visualization_summary`. |
| `reports/lab01/LAB_01_REPORT.{md,html,pdf}` | Báo cáo chính + bản `report_<run_id>.*`; đồng bộ với `docs/lab01/`. |
| `reports/lab02/figures/dataset{1,2}/report/` | 12 PNG (dataset1) và 15 PNG (dataset2: thêm log-transform/battle/diagnostics). |
| `reports/lab02/metrics/` | 4 JSON metrics/pipeline summary cho 2 dataset. |
| `reports/lab02/LAB_02_DATASET{1,2}_REPORT.{md,html,pdf}` | 6 file báo cáo, render từ `progress_results/lab02/<ds>/latest_run.json`. |
| `reports/lab03/Lab03_Report.{md,html,pdf}` | Báo cáo chính run `report_fix_20261127`; bản run nằm ở `reports/lab03/runs/report_fix_20261127/`. |
| `reports/lab03/figures/` | 10 PNG pipeline ở root + bản theo run; 19 PNG notebook ở `figures/notebook_visual_exploration/`. |
| `reports/lab03/metrics/` | CSV/JSON theo run: cleaned series, CV fold, walk-forward, validation/test metrics, predictions, forecast 24h. |
| `reports/lab03/legacy/Legacy_Experiment_Results.md` | Kết quả notebook cũ (80/20, thư viện ngoài); **không so sánh trực tiếp** với pipeline NumPy hiện tại. |
| `reports/lab04/LAB_04_REPORT.{md,html,pdf}` | Báo cáo run mới `20261126_212116_d28130` (+ bản cũ `20261124_193611_5cd58d`). |
| `reports/lab04/figures/` | 24 PNG gốc + 2 bản theo run; đồng bộ `docs/lab04/figures/`. |
| `reports/lab04/metrics/` | 20 file: `holdout_test_metrics.csv`, `cv_5fold_{summary,detailed}.csv`, `walk_forward_*`, `weather_ablation_metrics.csv`, `pems_bay_*`, `evaluation_summary.json`, `training_summary.json`, discussion JSON… |
| `reports/model_summary/lab02/dataset{1,2}/` | Bảng 27 và 54 mô hình (csv/json/md) + bản theo run. |
| `reports/model_summary/lab03/` | 5 mô hình, champion Linear Regression + CV/validation/test metrics. |
| `reports/model_summary/lab04/` | Master 36 model cards = 24 dataset1 + 12 dataset2, kèm `runs/` theo run ID. |

### 3.11. `models/`, `logs/`, `progress_results/`

| Thư mục | Nhiệm vụ |
| --- | --- |
| `models/lab02/dataset{1,2}/` | `best_model.pkl` + `best_model_metadata.json` (chứa run ID,.order, AIC, RMSE, R²). |
| `models/lab03/` | 7 file `.pkl`: champion, champion_future_forecast, naive, linear_regression, cart, random_forest, xgboost_style. |
| `models/lab04/` | `var_model.pkl`, `xgboost_model.pkl`, `standard_scaler.pkl`, `lstm_model.pt`, `dcrnn_pems_bay.pt`, `lstm_pems_bay.pt`, `tcn_pems_bay.pt`. |
| `logs/lab01|02|03|04/` | `pipeline_<run_id>.log` + `*_structured.jsonl`; Lab 02 có thêm log thực nghiệm theo dataset; Lab 04 có `training_structured.jsonl`. |
| `progress_results/labXX/` | `latest_run.json` + `run_summary_<run_id>.json`; Lab 02 tách theo `dataset1/`, `dataset2/`. Đây là nguồn dữ liệu để renderer tạo báo cáo. |

**Quy ước `run_id`:** Lab 01/02/04 = `YYYYMMDD_HHMMSS_<6hex>` (Lab 02 experiment thêm prefix `dataset1_`/`dataset2_`); Lab 03 = timestamp `YYYYMMDD_HHMMSS` hoặc tên tùy ý qua `--run-id` (vd `report_fix_20261127`). Cùng một run ID dùng cho log, progress, figures, reports.

### 3.12. `latex_report/`

| File | Nhiệm vụ |
| --- | --- |
| `main.tex` | Document master; `\input` 4 chapter, `\graphicspath` trỏ tới `reports/`, phần tóm tắt có bảng số liệu cả 4 lab. |
| `chapters/lab01.tex` … `lab04.tex` | 4 chương LaTeX, nhúng ảnh từ `reports/lab01/figures/`, `reports/lab02/figures/`, `reports/lab03/figures/notebook_visual_exploration/`, `reports/lab04/figures/`. |
| `main.pdf` | PDF tổng hợp (~13,8 MB), bản compile thành công mới nhất. |
| `texput.log` (root) | Log compile thất bại cũ; không phản ánh `main.pdf` hiện tại. |

## 4. Luồng xử lý và kết quả từng lab

### Lab 01 — EDA, nhiễu trắng, phân rã, chất lượng dữ liệu

6 giai đoạn: `data_loading → eda (ACF/PACF 40 lags + 1000 white noise) → decomposition (classical + STL, period 12) → data_quality (11 NaN, 3 outlier, ffill/interpolation, Z-score/IQR/STL) → visualization (rolling window 12, seasonal, heatmap) → reporting`.

Kết quả run `20261123_154119_4f8c41`: ACF(1)=**0.948**, 40/40 lag vượt ngưỡng ±0.1633; white noise 97,5% lag nằm trong dải 95% (LB p=0.1443) trong khi chuỗi thật p≈5.3e-292; multiplicative thắng additive (residual var 0.001106 vs 371.2225), `F_T=0.9957`, `F_S=0.972`; interpolation tốt hơn ffill (MAE 19.41 so với 38.09); CAGR 12,79%/năm. Kết luận: dùng log + SARIMA/Holt-Winters multiplicative ở Lab 02.

### Lab 02 — ADF, ACF/PACF, ARIMA/SARIMA

7 bước: `EDA & split → ADF gốc → sai phân & ADF lại → ACF/PACF → ARIMA & 9 câu hỏi → SARIMA & đối chứng → Log-SARIMA & 3 thế hệ (chỉ dataset2)`. ADF/ACF-PACF/log chỉ ước lượng trên Train; AIC/BIC so sánh cùng `Scale_Group`; residual diagnostics bắt buộc.

- Dataset 1 (163/41 tháng): `SARIMA(0,1,1)(0,1,1)₁₂` — RMSE **1.84**, MAE 1.45, MAPE 8.21%, R² **0.8012**, LB p=0.1053 (ARIMA(1,1,1) RMSE 4.62, R² âm).
- Dataset 2 (115/29 tháng): `Log-SARIMA(1,1,0)(0,1,1)₁₂` — RMSE **15.12**, MAPE 2.81%, R² **0.9626**, LB p=0.997; SARIMA thường 24.85, ARIMA(2,1,1) 82.62.
- 27/54 mô hình chạy thành công; docs còn nhấn mạnh "bẫy AIC": mô hình AIC thấp nhất có thể R² kém và phần dư không phải white noise.

### Lab 03 — dự báo điện năng với mô hình tự cài

Pipeline 11 phase, đọc `config.yaml → lab03` (có `features`, `forecast`, `models`, `fast_overrides` mới). Chống leakage: lag quá khứ, rolling `shift(1)`, 5-fold walk-forward chỉ trong Train, champion chọn bằng Validation RMSE rồi refit Train+Validation, Test chỉ đánh giá cuối. 5 estimator: Naive, Linear Regression, CART, Random Forest, XGBoost-style.

Run `report_fix_20261127`: 121.296 giờ sạch, 22 features, split 70/15/15; champion **Linear Regression** — CV RMSE 277,59 MW, Validation 246,14, **Test RMSE 228,49**, MAE 171,91, MAPE 1,17%, R² 0,9915. Đối chứng Test: Naive 534,75; CART 316,21; RF 460,14; XGBoost-style 726,13 MW. Có thêm dự báo đệ quy fixed-origin 24h (khác với rolling one-step trên Test).

### Lab 04 — đa biến + đồ thị giao thông

7 giai đoạn: `data_loading → eda → preprocessing → training → evaluate → visualize → reporting` (kèm hardware/run-init và model summary). Auto-GPU CUDA/AMP FP16. Kiểm định 3 tầng: hold-out 70/15/15, 5-fold TimeSeriesSplit (scaler riêng mỗi fold), walk-forward 168h; 5 chỉ số tính sau inverse-transform.

Run `20261126_212116_d28130`: hold-out **XGBoost RMSE 6.320,97 kW**, MAE 4.273,05, MAPE 1,87%, R² 0,9948; VAR 7.122,36 (R² 0,9935), LSTM 7.261,76. 5-fold CV: VAR ổn định nhất **7.004,77 ± 1.204,93**. Ablation thời tiết: LSTM cải thiện 12,23% RMSE, VAR/XGB hầu như không đổi. PEMS-BAY (8.640 bước × 207 cảm biến): DCRNN thắng mọi horizon, tại t+60 phút RMSE 5,317 mph / MAE 2,3391 (TCN 6,1119 / 2,6389; LSTM 5,3677 / 2,6231).

## 5. `config.yaml` — ý nghĩa các nhánh

| Nhánh | Nội dung chính |
| --- | --- |
| **Top-level** (Lab 04) | `project` (seed 42); `paths` (3 input data + thư mục output); `hardware` (`auto_gpu`, `prefer_device: cuda`, AMP FP16); `data.electricity` (`load` + 3 biến thời tiết, 1H); `data.pems_bay` (5 phút, 207 sensor, horizon 3/6/12); `preprocessing` (split 0.70/0.15/0.15, 5-fold, StandardScaler train-only, ADF 0.05); `models` (VAR maxlags 24; XGBoost 450 cây; LSTM `[64,32]`; DCRNN hidden 32 + baseline TCN/LSTM); `evaluation` (5 metric, walk-forward 168h, ablation thời tiết). |
| `lab01:` | `paths.data_raw: data/raw/AirPassengers.csv`; `data` (`Month`/`Passengers`, `MS`, period 12); `analysis` (`acf_pacf_nlags: 40`, `white_noise_n: 1000`, `decomposition_period/rolling_window: 12`, `missing_simulation_count: 8`, `zscore_threshold: 3.0`, `iqr_multiplier: 1.5`). |
| `lab02:` | `split.test_ratio: 0.20`, `shuffle: false`; `datasets.dataset1` (`Monthly Retail Sales.csv`, `date/value`, prefix `LAB_02_DATASET1_REPORT`); `datasets.dataset2` (`AirPassengers.csv`, `Month/Passengers`, prefix `LAB_02_DATASET2_REPORT`); cả hai `MS`, `s=12`. |
| `lab03:` | `data` (`Datetime`/`AEP_MW`, `freq: h`, `fallback_synthetic: false`); `preprocessing.split 0.70/0.15/0.15`, `cross_validation n_splits: 5`; `features` (lag/rolling/calendar); `forecast.horizon_hours: 24`; `models` (tham số 4 estimator); `fast_overrides` (`fast_max_rows: 3500` + tham số cây giảm khi `--fast`, vẫn giữ 5 fold). |

## 6. Quy ước và lưu ý khi đọc docs/artifact

- **Dữ liệu:** raw là read-only; chỉ ghi output vào `data/processed/`, `reports/`, `models/`, `logs/`. Chia tập luôn `shuffle: false`; scaler/transform fit trên Train hoặc từng fold; không đưa Test vào validation/early stopping.
- **Docs lỗi thời:** `docs/lab04/EXECUTION_GUIDE.md` còn ghi `python run_lab04.py`, `python -m src.data_loader` và 4 cờ `--skip-*`; đường dẫn đúng là `python script/lab04/run_lab04.py` / `src.lab04.data_loader`, và chỉ có `--bundle-docs`. `docs/lab01/EXECUTION_GUIDE.md` trỏ notebook tới `script/lab01/…` (thực tế `notebooks/lab01/`). `agents/lab04/*` ghi `data/raw/sensor_graph/adj_mx_bay.pkl` (thực tế `data/sensor_graph/`). `agents/lab01/*` dùng `airline-passengers.csv` (thực tế `AirPassengers.csv`).
- **Dispatcher:** `script/run_lab.py --mode` có giá trị `quick` nhưng `script/lab02/run_lab02.py` chỉ nhận `standard/full/auto` → không truyền `quick` cho Lab 02; ngược lại `auto` không truyền qua dispatcher được.
- **`--fast` Lab 03:** chỉ cắt số dòng và giảm tham số cây (3500 rows), **không** giảm số fold (vẫn 5).
- **Lab 04 không tái lập ngay:** thiếu `electricity_load.csv` và `pems-bay.h5`; các báo cáo/model summary hiện có là artifact lịch sử. `adj_mx_bay.pkl` gốc 325×325 nhưng config cắt 207; file pickle có lỗi CRLF khi load bằng Python 3 (`src/lab04/utils.py` chưa xử lý).
- **Artifact trùng/cũ:** Lab 03 có bản `figures/`, `metrics/` ở root trùng hash với bản theo run; `runs/unittest_fast_run/` tạo bằng dữ liệu tổng hợp → số liệu khác; `reports/lab03/legacy/` là notebook cũ, không so sánh trực tiếp. Lab 04 có 2 run (`20261124_193611_5cd58d` cũ và `20261126_212116_d28130` mới) + 1 run dở `20261126_211310_ed9993` (`IN_PROGRESS`). `docs/lab02/LAB02_REPORT.md` vẫn nhắc run ID cũ hơn. `src/lab04/model_summary.py` có vài số DCRNN hard-code không khớp report mới.
- **Cấu trúc package:** `src/lab02/` và `src/lab04/` chạy được nhờ namespace package (không có `__init__.py`), khác `src/lab01/`, `src/lab03/`, `src/common/`.

## 7. Tài liệu tham khảo

| Lab | Bắt đầu từ | Hướng dẫn chạy | Bản đồ file | Kiến trúc / kết quả |
| --- | --- | --- | --- | --- |
| Lab 01 | `notebooks/lab01/Lab01_TimeSeries.ipynb` | [EXECUTION_GUIDE](docs/lab01/EXECUTION_GUIDE.md) | [FILE_GUIDE](docs/lab01/FILE_GUIDE.md) | [LAB_01_REPORT](docs/lab01/LAB_01_REPORT.md) |
| Lab 02 | `notebooks/lab02/Lab02_TimeSeries_Dataset{1,2}.ipynb` | [EXECUTION_GUIDE](docs/lab02/EXECUTION_GUIDE.md) | [FILE_GUIDE](docs/lab02/FILE_GUIDE.md) | [LAB02_ARCHITECTURE](docs/lab02/LAB02_ARCHITECTURE.md), [MODEL_GUIDE](docs/lab02/MODEL_GUIDE.md) |
| Lab 03 | [Documentation Index](docs/lab03/README.md), `notebooks/lab03/Lab03_Visual_Exploration.ipynb` | [EXECUTION_GUIDE](docs/lab03/EXECUTION_GUIDE.md) | [FILE_GUIDE](docs/lab03/FILE_GUIDE.md) | [ARCHITECTURE](docs/lab03/ARCHITECTURE.md), [Lab03_Report](reports/lab03/Lab03_Report.md) |
| Lab 04 | [LAB_04_DESCRIPTION](docs/lab04/LAB_04_DESCRIPTION.md), `notebooks/lab04/lab04.ipynb` | [EXECUTION_GUIDE](docs/lab04/EXECUTION_GUIDE.md) | [FILE_GUIDE](docs/lab04/FILE_GUIDE.md) | [LAB_04_REPORT](docs/lab04/LAB_04_REPORT.md), [DCRNN](docs/lab04/DCRNN.md) |
| Tổng hợp | `latex_report/main.tex` | — | `latex_report/chapters/` | `latex_report/main.pdf` |
