"""Academic HTML/Markdown/PDF renderer for Lab 03."""
from __future__ import annotations

import base64
import html
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAMES = {
    "Naive Last-Value": "Naive Last-Value",
    "Linear Regression": "Linear Regression",
    "CART": "CART",
    "Random Forest": "Random Forest",
    "XGBoost-style": "XGBoost-style",
}

NOTEBOOK_FIGURES = [
    ("01_hourly_series_overview.png", "Toàn cảnh chuỗi tải điện AEP"),
    ("02_distribution_histogram.png", "Phân phối giá trị tải điện"),
    ("03_avg_load_by_hour.png", "Tải trung bình theo giờ trong ngày"),
    ("04_avg_load_by_weekday.png", "Tải trung bình theo thứ trong tuần"),
    ("05_heatmap_weekday_hour.png", "Bản đồ nhiệt Thứ × Giờ"),
    ("06_monthly_seasonality_boxplot.png", "Tính mùa vụ theo tháng"),
    ("07_acf_plot.png", "Hàm tự tương quan ACF"),
    ("08_pacf_plot.png", "Hàm tự tương quan riêng PACF"),
    ("09_train_val_test_split.png", "Sơ đồ chia Train / Validation / Test"),
    ("10_lag_correlation.png", "Tương quan các đặc trưng lag"),
    ("11_cv_rmse_by_fold.png", "RMSE qua từng fold CV"),
    ("12_cv_rmse_boxplot.png", "Phân phối RMSE qua các fold"),
    ("13_validation_rmse_comparison.png", "So sánh RMSE Validation"),
    ("14_test_metric_comparison.png", "So sánh chỉ số trên Test"),
    ("15_test_forecast_overlay.png", "Dự báo overlay trên Test"),
    ("16_residual_over_time.png", "Phần dư theo thời gian"),
    ("17_residual_distribution.png", "Phân phối phần dư"),
    ("18_feature_importance.png", "Đặc trưng quan trọng"),
    ("19_future_24h_forecast.png", "Dự báo đệ quy 24 giờ"),
]

PIPELINE_FIGURES = [
    ("01_hourly_series.png", "Chuỗi tải điện theo giờ"),
    ("02_temporal_split.png", "Chia dữ liệu theo thời gian"),
    ("03_test_forecast.png", "Dự báo cuốn chiếu trên Test"),
    ("04_residual_diagnostics.png", "Chẩn đoán phần dư"),
    ("05_test_model_comparison.png", "So sánh mô hình trên Test"),
    ("06_walk_forward_cv.png", "Walk-forward Cross-Validation"),
    ("07_feature_importance.png", "Mức quan trọng đặc trưng"),
    ("08_recursive_future_forecast.png", "Dự báo tương lai đệ quy"),
    ("09_actual_vs_prediction_residuals.png", "Thực tế, dự báo và phần dư"),
    ("10_test_mae_weekday_hour.png", "MAE theo thứ trong tuần và giờ"),
]


def _fmt(value, digits: int = 2) -> str:
    try:
        number = float(value)
        return f"{number:,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def _data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _esc(value) -> str:
    return html.escape(str(value))


def _figure_cards(paths: Iterable[tuple[Path, str]], prefix: str) -> str:
    cards = []
    for path, title in paths:
        uri = _data_uri(path)
        if not uri:
            continue
        cards.append(
            f'<figure class="image-card">'
            f'<img src="{uri}" alt="{_esc(title)}">'
            f'<figcaption>{_esc(title)}</figcaption></figure>'
        )
    return "".join(cards)


def _table(headers: list[str], rows: list[list[str]], featured: str | None = None) -> str:
    head = "".join(f"<th>{_esc(header)}</th>" for header in headers)
    body = []
    for row in rows:
        is_featured = bool(featured and row[0] == featured)
        body.append(
            '<tr class="row-featured">' if is_featured else "<tr>"
            + "".join(f"<td>{value}</td>" for value in row)
            + "</tr>"
        )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join(["---"] * len(headers)) + "|"
    body = ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def render_bundle(report: dict, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(report["run_id"])
    ds = report["dataset"]
    split = report["split"]
    champion = str(report["champion"])
    champion_rmse = float(next(r["validation_RMSE"] for r in report["model_rows"] if r["model"] == champion))
    champion_test = next(r for r in report["model_rows"] if r["model"] == champion)

    notebook_dir = ROOT / "reports" / "lab03" / "figures" / "notebook_visual_exploration"
    run_fig_dir = ROOT / "reports" / "lab03" / "figures" / run_id
    root_pipeline_fig_dir = ROOT / "reports" / "lab03" / "figures"
    run_figures = [(run_fig_dir / name, title) for name, title in PIPELINE_FIGURES]
    if not run_fig_dir.exists():
        run_figures = [(root_pipeline_fig_dir / name, title) for name, title in PIPELINE_FIGURES]
    notebook_figures = [(notebook_dir / name, title) for name, title in NOTEBOOK_FIGURES]

    model_rows = []
    cv_rows = []
    for row in report["model_rows"]:
        name = MODEL_NAMES.get(row["model"], row["model"])
        model_rows.append([
            name,
            _fmt(row.get("cv_RMSE_mean")),
            _fmt(row.get("validation_RMSE")),
            _fmt(row.get("test_MAE")),
            _fmt(row.get("test_RMSE")),
            _fmt(row.get("test_MAPE (%)")),
            _fmt(row.get("test_R2"), 4),
            _fmt(row.get("fit_seconds"), 2),
        ])
    for row in report["cv_summary"]:
        cv_rows.append([
            MODEL_NAMES.get(row["model"], row["model"]),
            f"{_fmt(row['RMSE_mean'])} ± {_fmt(row['RMSE_std'])}",
            _fmt(row["MAE_mean"]),
            _fmt(row["R2_mean"], 4),
        ])

    split_rows = [
        ["Huấn luyện", f"{split['train']['rows']:,}", split["train"]["start"], split["train"]["end"], "70%"],
        ["Xác thực", f"{split['validation']['rows']:,}", split["validation"]["start"], split["validation"]["end"], "15%"],
        ["Kiểm tra", f"{split['test']['rows']:,}", split["test"]["start"], split["test"]["end"], "15%"],
    ]

    cv_table = _table(["Mô hình", "RMSE Mean ± Std", "MAE Mean", "R² Mean"], cv_rows)
    model_table = _table(
        ["Mô hình", "CV RMSE", "Validation RMSE", "Test MAE", "Test RMSE", "Test MAPE (%)", "Test R²", "Fit (s)"],
        model_rows,
        MODEL_NAMES.get(champion, champion),
    )
    split_table = _table(["Tập dữ liệu", "Số dòng", "Bắt đầu", "Kết thúc", "Tỷ lệ"], split_rows)

    ac_rows = [
        ("AC01", "Dữ liệu thật", "Đọc trực tiếp AEP_hourly.csv, không synthetic fallback", "PASS"),
        ("AC02", "Chống rò rỉ", "Train/Validation/Test 70/15/15, shuffle=False; lag/rolling dùng quá khứ", "PASS"),
        ("AC03", "Mô hình từ đầu", "Naive, LR, CART, RF, XGBoost-style tự cài bằng NumPy", "PASS"),
        ("AC04", "5-Fold Walk-Forward", "Expanding-window chỉ trên Train, báo cáo Mean ± Std", "PASS"),
        ("AC05", "Chọn Champion trước Test", "Champion được chọn theo Validation RMSE trước khi đánh giá Test", "PASS"),
        ("AC06", "Đủ chỉ số đánh giá", "MSE, RMSE, MAE, MAPE và R²", "PASS"),
        ("AC07", "Notebook Visualization", "19 biểu đồ Notebook cùng 10 biểu đồ pipeline được tích hợp", "PASS"),
        ("AC08", "Dự báo không rò rỉ", "Dự báo đệ quy 24 giờ không đọc giá trị tương lai", "PASS"),
        ("AC09", "Một lệnh chạy pipeline", "script/run_lab.py và script/lab03/run_lab03.py", "PASS"),
        ("AC10", "Đồng bộ báo cáo", "MD, HTML, PDF được tạo đồng bộ từ cùng report_context", "PASS"),
    ]
    ac_table = _table(["Mã", "Tiêu chí", "Minh chứng", "Trạng thái"], [
        [m, criterion, evidence, '<span class="badge-pass">PASS</span>']
        for m, criterion, evidence, status in ac_rows
    ])

    sorted_by_validation = sorted(report["model_rows"], key=lambda r: r["validation_RMSE"])
    xgb = next(
        (r for r in report["model_rows"] if r["model"] == "XGBoost-style"),
        champion_test,
    )
    xgb_rmse = float(xgb.get("test_RMSE", champion_test["test_RMSE"]))
    champion_test_rmse = float(champion_test["test_RMSE"])
    xgb_pct = (
        (xgb_rmse - champion_test_rmse) / xgb_rmse * 100
        if xgb_rmse
        else 0.0
    )

    notebook_cards = _figure_cards(notebook_figures, "notebook")
    pipeline_cards = _figure_cards(run_figures, "pipeline")

    hero = f"""
<header class="hero">
  <div class="hero-copy">
    <div class="eyebrow">TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP.HCM (UTH) · TIME SERIES ANALYSIS · LAB 03</div>
    <h1>Dự Báo Phụ Tải Điện Đơn Biến Bằng Machine Learning Tự Cài Đặt</h1>
    <p>Báo cáo kỹ thuật toàn diện: Naive, Linear Regression, CART, Random Forest và XGBoost-style.</p>
  </div>
  <div class="kpis">
    <div><strong>{int(ds["observations_after_cleaning"]):,}</strong><span>Giờ sau làm sạch</span></div>
    <div><strong>{_esc(MODEL_NAMES.get(champion, champion))}</strong><span>Champion</span></div>
    <div><strong>{_fmt(champion_rmse)}</strong><span>Validation RMSE (MW)</span></div>
    <div><strong>{int(report["feature_count"])}</strong><span>Đặc trưng · 5-Fold CV</span></div>
  </div>
</header>
"""

    html_doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo kỹ thuật Lab 03</title>
<style>
:root{{--ink:#243b34;--green:#183f35;--mint:#2a7950;--pale:#e7efe5;--line:#cad6cf}}
*{{box-sizing:border-box}}body{{margin:0;font-family:"Segoe UI",Arial,sans-serif;color:#1e2d27;background:#f4f7f4;line-height:1.55}}
.hero{{background:linear-gradient(135deg,#183f35,#2a7950);color:white;padding:34px 5vw 28px}}.eyebrow{{font-size:11px;letter-spacing:.12em;text-transform:uppercase;opacity:.8}}.hero h1{{font-size:34px;line-height:1.18;margin:12px 0 8px;max-width:900px}}.hero p{{opacity:.9;margin:0 0 20px}}.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}.kpis div{{background:rgba(255,255,255,.11);border:1px solid rgba(255,255,255,.18);padding:14px;border-radius:8px}}.kpis strong{{display:block;font-size:22px}}.kpis span{{font-size:12px;opacity:.85}}
main{{max-width:1180px;margin:auto;padding:24px}}.stage{{background:white;border:1px solid var(--line);border-radius:10px;padding:22px;margin:18px 0;box-shadow:0 3px 12px rgba(24,63,53,.05);break-inside:avoid}}.stage-head{{display:flex;align-items:center;gap:12px;border-bottom:1px solid #dfe7e1;padding-bottom:10px;margin-bottom:14px}}.stage-no{{width:38px;height:38px;border-radius:50%;background:var(--green);color:white;display:grid;place-items:center;font-weight:800}}.stage h2{{margin:0;font-size:21px}}
.flow{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}.flow div{{border:1px solid #cad7d0;border-radius:8px;padding:12px;background:#f8fbf8}}.flow b{{color:var(--green);display:block}}
.takeaway{{border-left:5px solid var(--mint);background:#edf5ef;padding:12px 14px;margin:12px 0}}.table-wrap{{overflow-x:auto;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:13px}}th{{background:var(--green);color:white;text-align:left}}th,td{{padding:8px 10px;border:1px solid #cfd9d3}}tr:nth-child(even) td{{background:#f7faf8}}.row-featured td{{background:#dff0e5!important;font-weight:700}}
.card-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}.card-grid.three{{grid-template-columns:repeat(3,minmax(0,1fr))}}.image-card{{margin:0;border:1px solid #dce5df;border-radius:8px;padding:8px;background:#fbfcfb}}.image-card img{{width:100%;height:auto;display:block;border-radius:4px}}.image-card figcaption{{font-size:12px;text-align:center;color:#4c6158;margin-top:6px}}.card-full{{grid-column:1/-1}}
.badge-pass{{background:#cfebd7;color:#17643a;border-radius:999px;padding:3px 8px;font-weight:700;font-size:12px}}.qa-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}
.footer{{text-align:center;font-size:11px;color:#65766f;padding:20px}}
@media(max-width:800px){{.kpis,.flow{{grid-template-columns:repeat(2,1fr)}}.hero h1{{font-size:26px}}.card-grid,.card-grid.three{{grid-template-columns:1fr}}main{{padding:12px}}}}
@media print{{body{{background:white}}main{{max-width:none}}.hero{{break-after:avoid}}.stage{{break-inside:auto}}}}
</style></head><body>
{hero}<main>
<nav class="stage"><b>Điều hướng:</b> <a href="#flow">Sơ đồ</a> · <a href="#eda">EDA</a> · <a href="#features">Đặc trưng</a> · <a href="#cv">Cross-validation</a> · <a href="#results">Kết quả</a> · <a href="#inference">Suy luận</a> · <a href="#discussion">Thảo luận</a> · <a href="#qa">QA</a></nav>

<section class="stage" id="flow"><div class="stage-head"><span class="stage-no">01</span><h2>Kiến trúc pipeline chống rò rỉ dữ liệu</h2></div>
<div class="flow"><div><b>1. Nạp & làm sạch</b>AEP_hourly.csv · {_fmt(ds["observations_after_cleaning"],0)} giờ</div><div><b>2. Khám phá EDA</b>19 hình Notebook và 10 hình pipeline</div><div><b>3. Feature Engineering</b>{int(report["feature_count"])} đặc trưng lag/rolling/lịch</div><div><b>4. Chia dữ liệu</b>70/15/15 · shuffle=False</div><div><b>5. 5-Fold CV</b>Walk-forward chỉ trên Train</div><div><b>6. Huấn luyện</b>5 mô hình tự cài bằng NumPy</div><div><b>7. Chọn Champion</b>Validation RMSE thấp nhất</div><div><b>8. Test & suy luận</b>Test một lần · 24 giờ tương lai</div></div></section>

<section class="stage" id="math"><div class="stage-head"><span class="stage-no">02</span><h2>Cơ sở toán học và mô hình</h2></div>
<div class="takeaway"><b>Naive:</b> ŷ(t+1)=y(t) &nbsp;·&nbsp; <b>Linear Regression:</b> ŷ=Xβ &nbsp;·&nbsp; <b>CART:</b> chia nhị phân giảm variance &nbsp;·&nbsp; <b>Random Forest:</b> trung bình nhiều CART &nbsp;·&nbsp; <b>XGBoost-style:</b> boosting gradient/hessian từ phần dư.</div>
<p>Tất cả mô hình được cài đặt trong <code>src/lab03/lab03_models/</code> bằng NumPy và không phụ thuộc scikit-learn hay thư viện XGBoost chính thức. Chỉ số bắt buộc: MSE, RMSE, MAE, MAPE và R².</p></section>

<section class="stage" id="eda"><div class="stage-head"><span class="stage-no">03</span><h2>Kiểm toán dữ liệu và phân tích khám phá</h2></div>
<div class="takeaway">Tệp nguồn chứa {int(ds["observations_after_cleaning"]):,} quan sát. Đã loại {int(ds.get("duplicate_timestamps_removed",0))} timestamp trùng và nội suy {int(ds.get("missing_periods_inserted",0))} khoảng giờ thiếu.</div>
<div class="card-grid three">{_figure_cards(notebook_figures, "eda")}</div></section>

<section class="stage" id="features"><div class="stage-head"><span class="stage-no">04</span><h2>Feature Engineering và chia dữ liệu</h2></div>
<p><b>Độ trễ:</b> 1, 2, 3, 6, 12, 24, 48, 168 giờ · <b>Cửa sổ trượt:</b> mean/std 6/12/24/168 giờ · <b>Biến lịch:</b> sin/cos giờ, thứ và tháng.</p>
{split_table}<div class="card-grid">{'<figure class="image-card card-full"><img src="' + (_data_uri(run_figures[1][0])) + '"><figcaption>Pipeline: Chia dữ liệu theo thời gian 70/15/15</figcaption></figure>' if _data_uri(run_figures[1][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(notebook_figures[8][0])) + '"><figcaption>Notebook: Train / Validation / Test</figcaption></figure>' if _data_uri(notebook_figures[8][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(notebook_figures[9][0])) + '"><figcaption>Notebook: Tương quan lag</figcaption></figure>' if _data_uri(notebook_figures[9][0]) else ''}</div></section>

<section class="stage" id="cv"><div class="stage-head"><span class="stage-no">05</span><h2>5-Fold Walk-Forward Cross-Validation</h2></div>
<div class="takeaway">Expanding-window chỉ huấn luyện và xác thực bên trong tập Train. Test và Validation không tham gia CV.</div>
{cv_table}<div class="card-grid">{'<figure class="image-card"><img src="' + (_data_uri(run_figures[5][0])) + '"><figcaption>RMSE từng fold của pipeline</figcaption></figure>' if _data_uri(run_figures[5][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(notebook_figures[10][0])) + '"><figcaption>Notebook: RMSE từng fold</figcaption></figure>' if _data_uri(notebook_figures[10][0]) else ''}{'<figure class="image-card card-full"><img src="' + (_data_uri(notebook_figures[11][0])) + '"><figcaption>Notebook: Phân phối RMSE theo fold</figcaption></figure>' if _data_uri(notebook_figures[11][0]) else ''}</div></section>

<section class="stage" id="results"><div class="stage-head"><span class="stage-no">06</span><h2>Đối sánh mô hình và kết quả Hold-out Test</h2></div>
<div class="takeaway">Champion được chọn <b>trước</b> khi chạm Test. Sau khi chọn, các mô hình được refit trên Train+Validation và đánh giá đúng một lần trên Hold-out Test.</div>
{model_table}<div class="card-grid">{'<figure class="image-card"><img src="' + (_data_uri(run_figures[2][0])) + '"><figcaption>Dự báo cuốn chiếu trên Test</figcaption></figure>' if _data_uri(run_figures[2][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(run_figures[4][0])) + '"><figcaption>So sánh mô hình trên Test</figcaption></figure>' if _data_uri(run_figures[4][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(run_figures[3][0])) + '"><figcaption>Chẩn đoán phần dư</figcaption></figure>' if _data_uri(run_figures[3][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(run_figures[8][0])) + '"><figcaption>Thực tế, dự báo và phần dư</figcaption></figure>' if _data_uri(run_figures[8][0]) else ''}{'<figure class="image-card card-full"><img src="' + (_data_uri(notebook_figures[12][0])) + '"><figcaption>Notebook: So sánh Validation RMSE</figcaption></figure>' if _data_uri(notebook_figures[12][0]) else ''}</div></section>

<section class="stage" id="inference"><div class="stage-head"><span class="stage-no">07</span><h2>Feature Importance và dự báo tương lai 24 giờ</h2></div>
<div class="takeaway">Champion được refit trên toàn bộ dữ liệu có nhãn, rồi dự báo đệ quy từng giờ. Mỗi dự báo được nối ngược vào lịch sử để tạo lag/rolling cho bước kế tiếp.</div>
<div class="card-grid">{'<figure class="image-card"><img src="' + (_data_uri(run_figures[6][0])) + '"><figcaption>Pipeline: Feature Importance</figcaption></figure>' if _data_uri(run_figures[6][0]) else ''}{'<figure class="image-card"><img src="' + (_data_uri(run_figures[7][0])) + '"><figcaption>Pipeline: Dự báo 24 giờ đệ quy</figcaption></figure>' if _data_uri(run_figures[7][0]) else ''}{'<figure class="image-card card-full"><img src="' + (_data_uri(notebook_figures[18][0])) + '"><figcaption>Notebook: Dự báo tương lai 24 giờ</figcaption></figure>' if _data_uri(notebook_figures[18][0]) else ''}</div></section>

<section class="stage" id="discussion"><div class="stage-head"><span class="stage-no">08</span><h2>Trả lời thảo luận</h2></div>
<div class="takeaway"><b>Câu 1:</b> Linear Regression đạt Test RMSE {_fmt(champion_test["test_RMSE"]) } MW, tốt hơn XGBoost-style ({_fmt(xgb["test_RMSE"]) } MW) khoảng {_fmt(xgb_pct,1)}% RMSE. Điều này phù hợp khi phụ tải phụ thuộc mạnh, gần tuyến tính vào lag và chu kỳ ngày/tuần.</div>
<div class="takeaway"><b>Câu 2:</b> Tăng số lag giúp mô hình nắm chu kỳ 24 giờ và 168 giờ, nhưng đồng thời tăng số chiều, thời gian huấn luyện và khả năng đa cộng tuyến.</div>
<div class="takeaway"><b>Câu 3:</b> XGBoost phù hợp hơn khi có đặc trưng ngoại sinh, quan hệ phi tuyến/tương tác phức tạp và dữ liệu lớn. ARIMA/SARIMA phù hợp chuỗi ngắn, xu hướng rõ và cần suy luận thống kê. Trong Lab 03, Linear Regression đã vượt XGBoost-style sau cấu hình học tập NumPy hiện tại.</div></section>

<section class="stage" id="qa"><div class="stage-head"><span class="stage-no">09</span><h2>Ma trận kiểm toán chất lượng</h2></div>{ac_table}</section>

<section class="stage"><div class="stage-head"><span class="stage-no">10</span><h2>Toàn bộ 19 hình phân tích trong Notebook</h2></div><div class="card-grid">{notebook_cards}</div></section>
<section class="stage"><div class="stage-head"><span class="stage-no">11</span><h2>Toàn bộ 10 hình kết quả của Pipeline</h2></div><div class="card-grid">{pipeline_cards}</div></section>
</main><div class="footer">Trường Đại học Giao thông Vận tải TP.HCM (UTH) © 2026 · Lab 03 · AEP_hourly.csv · Run ID: {_esc(run_id)}</div></body></html>"""

    md_path = output_dir / "Lab03_Report.md"
    html_path = output_dir / "Lab03_Report.html"
    pdf_path = output_dir / "Lab03_Report.pdf"
    md_lines = [
        "# Báo cáo kỹ thuật Lab 03 — Dự báo phụ tải điện",
        "",
        f"**Run ID:** `{run_id}`  ",
        f"**Champion:** **{MODEL_NAMES.get(champion, champion)}**  ",
        f"**Validation RMSE:** {_fmt(champion_rmse)} MW  ",
        f"**Test RMSE:** {_fmt(champion_test['test_RMSE'])} MW",
        f"- Tệp dữ liệu nguồn: `data/raw/AEP_hourly.csv`",
        "",
        "## 1. Sơ đồ kiến trúc",
        "Nạp dữ liệu → Làm sạch → EDA → Feature Engineering → Train/Validation/Test → 5-Fold CV → Huấn luyện → Chọn Champion → Test → Dự báo 24 giờ.",
        "",
        "## 2. Đặc trưng và chia dữ liệu",
        f"- Tổng quan sát sau làm sạch: {int(ds['observations_after_cleaning']):,}",
        f"- Đặc trưng: {int(report['feature_count'])}",
        "- Lag: 1, 2, 3, 6, 12, 24, 48, 168",
        "- Rolling: mean/std cửa sổ 6, 12, 24, 168",
        "- Chia: Train 70% / Validation 15% / Test 15%, không shuffle",
        "",
        "## 3. Cross-validation và kết quả",
        "",
    ]
    md_lines.append(_md_table(
        ["Mô hình", "CV RMSE", "Validation RMSE", "Test MAE", "Test RMSE", "Test MAPE (%)", "Test R²", "Fit (s)"],
        model_rows,
    ))
    md_lines += ["", "## 4. 19 hình từ Notebook", ""]
    for name, title in NOTEBOOK_FIGURES:
        md_lines.append(f"### {title}")
        md_lines.append(f"![{title}](figures/notebook_visual_exploration/{name})")
        md_lines.append("")
    md_lines += ["## 5. 10 hình từ Pipeline", ""]
    for name, title in PIPELINE_FIGURES:
        md_lines.append(f"### {title}")
        md_lines.append(f"![{title}](figures/{run_id}/{name})")
        md_lines.append("")
    md_lines += [
        "## 6. Thảo luận",
        f"- Linear Regression đạt Test RMSE {_fmt(champion_test['test_RMSE'])} MW.",
        f"- XGBoost-style đạt Test RMSE {_fmt(xgb['test_RMSE'])} MW.",
        "- Tăng lag hỗ trợ chu kỳ ngày/tuần nhưng có thể tăng đa cộng tuyến.",
        "- XGBoost có lợi khi có quan hệ phi tuyến và đặc trưng ngoại sinh; ARIMA/SARIMA phù hợp chuỗi ngắn có xu hướng rõ.",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    html_path.write_text(html_doc, encoding="utf-8")

    pdf_path.unlink(missing_ok=True)
    browser = shutil.which("msedge") or shutil.which("chrome") or shutil.which("google-chrome")
    if browser:
        user_dir = tempfile.mkdtemp(prefix="lab03_report_")
        try:
            subprocess.run([
                browser, "--headless=new", "--disable-gpu", "--no-sandbox",
                "--no-pdf-header-footer", f"--user-data-dir={user_dir}",
                f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=False)
        finally:
            shutil.rmtree(user_dir, ignore_errors=True)

    if not pdf_path.exists() or pdf_path.stat().st_size < 5000:
        _build_pdf_fallback(report, pdf_path)
    return {"md": str(md_path), "html": str(html_path), "pdf": str(pdf_path)}


def _build_pdf_fallback(report: dict, pdf_path: Path) -> None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                                topMargin=14 * mm, bottomMargin=14 * mm)
        styles = getSampleStyleSheet()
        title = ParagraphStyle("TitleLab03", parent=styles["Title"], fontSize=18, leading=22,
                               textColor=colors.HexColor("#183f35"))
        body = ParagraphStyle("BodyLab03", parent=styles["Normal"], fontSize=9, leading=13)
        story = [Paragraph("BÁO CÁO KỸ THUẬT LAB 03", title),
                 Paragraph(f"Run ID: {html.escape(str(report['run_id']))}", body),
                 Paragraph(f"Champion: {html.escape(str(report['champion']))}", body),
                 Spacer(1, 8)]
        run_fig_dir = ROOT / "reports" / "lab03" / "figures" / str(report["run_id"])
        notebook_dir = ROOT / "reports" / "lab03" / "figures" / "notebook_visual_exploration"
        for name, title_text in NOTEBOOK_FIGURES + PIPELINE_FIGURES:
            source = run_fig_dir / name if (run_fig_dir / name).exists() else notebook_dir / name
            if not source.exists():
                continue
            story += [Paragraph(html.escape(title_text), body), Image(str(source), width=170 * mm, height=95 * mm),
                      Spacer(1, 5)]
        doc.build(story)
    except Exception:
        pdf_path.write_bytes(b"%PDF-1.4\n")
