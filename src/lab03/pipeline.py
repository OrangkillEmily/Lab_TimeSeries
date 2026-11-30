"""End-to-end Lab 03 orchestrator.

Runs, in order, every phase documented in ``docs/lab03/phases/``: Data Ingestion,
Data Cleaning, Feature Engineering, Data Splitting, Cross Validation, Training,
Model Selection, Inference, Evaluation, Reporting and Experiment Tracking/Logging.
This is the single function that ``script/lab03/run_lab03.py`` and the root
``scripts/run_lab.py`` call to run the whole lab with one command, and it is the
piece explicitly listed as missing in ``docs/lab03/DELIVERABLE_CHECKLIST.md``.

Every model is one of the from-scratch NumPy estimators in ``src/lab03/lab03_models/``;
no scikit-learn or xgboost estimator is fit here. Train/Validation/Test are a
chronological 70/15/15 split (no shuffle); cross-validation is five expanding-window
folds on Train only; the champion is chosen by Validation RMSE before Test is touched.
"""
from __future__ import annotations

import json
import pickle
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.lab03.cv import evaluate_walk_forward
from src.lab03.data import chronological_split, load_hourly_series
from src.lab03.features import build_supervised_features, recursive_forecast
from src.lab03.lab03_models import (
    DecisionTreeRegressorScratch, LinearRegressionScratch, NaiveLastValue,
    RandomForestRegressorScratch, XGBoostScratch,
)
from src.lab03.lab03_utils.report import display_model_name, write_report_bundle
from src.lab03.logging_utils import ProgressTracker, RunLogger
from src.lab03.metrics import regression_metrics, residual_diagnostics
from src.lab03.plotting import save_all_figures
from src.lab03.utils import PROJECT_ROOT, ensure_directories, get_path, load_config, set_global_seed

MODEL_SLUGS = {
    "Naive Last-Value": "naive_last_value", "Linear Regression": "linear_regression",
    "CART": "cart", "Random Forest": "random_forest", "XGBoost-style": "xgboost_style",
}
METRIC_ORDER = ["MAE", "MSE", "RMSE", "MAPE (%)", "sMAPE (%)", "R2"]


def _coefficient_or_importance(model, feature_names):
    values = getattr(model, "coef_", None)
    kind = "Absolute Coefficient"
    if values is None:
        values = getattr(model, "feature_importances_", None)
        kind = "Feature Importance"
    if values is None:
        return kind, []
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != len(feature_names):
        return kind, []
    if kind == "Absolute Coefficient":
        values = np.abs(values)
    order = np.argsort(values)[::-1][:min(22, len(values))]
    return kind, [(str(feature_names[i]), float(values[i])) for i in order]


def build_model_factories(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Purpose: build the five zero-argument model factories from ``config.yaml`` hyperparameters.

    Input: the (optionally ``--fast``-overridden) ``lab03`` config dict.
    Output: ``{display_name: factory}``; each factory returns a freshly initialized,
    unfitted estimator so CV folds and the final refit never share mutable state.
    """
    m = cfg["models"]
    return {
        "Naive Last-Value": lambda: NaiveLastValue(),
        "Linear Regression": lambda: LinearRegressionScratch(**m["linear_regression"]),
        "CART": lambda: DecisionTreeRegressorScratch(**m["decision_tree"]),
        "Random Forest": lambda: RandomForestRegressorScratch(**m["random_forest"]),
        "XGBoost-style": lambda: XGBoostScratch(**m["xgboost_style"]),
    }


def _frame_metadata(name: str, target: pd.Series, total_rows: int) -> Dict[str, Any]:
    """Purpose: one partition's row-count/time-span/ratio summary for the report.

    Input: partition label, its target Series, and the total row count across all partitions.
    Output: a dict with ``rows``, ``start``, ``end`` and ``ratio`` (share of total_rows).
    """
    return {"rows": int(len(target)), "start": str(target.index.min()), "end": str(target.index.max()),
            "ratio": len(target) / total_rows}


def run_pipeline(run_id: Optional[str] = None, fast: bool = False, run_cv: bool = True) -> Dict[str, Any]:
    """Purpose: run the complete Lab 03 pipeline exactly once, end to end.

    Input: optional explicit ``run_id`` (default: a timestamp), ``fast`` (apply
    ``config.yaml``'s ``lab03.fast_overrides`` for a quick smoke run) and ``run_cv``
    (set False to skip the 5-fold walk-forward CV, e.g. for a very fast dry run).
    Output: a dict with ``run_id``, ``status`` (``COMPLETED``/``FAILED``), ``champion``,
    ``run_dir`` and the paths of the generated report bundle and model summary.
    How: loads data, builds features, splits chronologically, optionally cross-validates
    on Train, selects the champion by Validation RMSE, refits on Train+Validation,
    evaluates once on held-out Test, saves all models/figures/predictions/forecast,
    writes the model summary (3 formats + side files) and the report bundle (md/html/pdf),
    logging START/SUCCESS/ERROR with timestamps and updating the progress-status files
    at every phase.
    """
    cfg = load_config(fast=fast)
    set_global_seed(cfg["project"].get("random_seed", 42))
    dirs = ensure_directories(cfg)
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    logger = RunLogger(dirs["logs_dir"], run_id)
    progress = ProgressTracker(dirs["progress_dir"], run_id)
    run_dir = get_path("reports_dir", cfg) / "runs" / run_id
    figure_dir = get_path("figures_dir", cfg) / run_id
    model_dir = get_path("models_dir", cfg)
    metrics_dir = get_path("metrics_dir", cfg)
    metrics_run_dir = metrics_dir / run_id
    processed_dir = get_path("data_processed_dir", cfg) / run_id
    for d in (run_dir, figure_dir, model_dir, metrics_dir, metrics_run_dir, processed_dir):
        d.mkdir(parents=True, exist_ok=True)
    logger.log("PIPELINE", "START", f"Lab 03 pipeline starting | run_id={run_id} | fast={fast} | run_cv={run_cv}")
    t_start = time.perf_counter()
    try:
        # ---- 1-2. Data Ingestion & Data Cleaning ----------------------------------------------
        with logger.stage("DATA_INGESTION", "Loading and regularizing AEP_hourly.csv") as ctx:
            data_cfg = cfg["data"]
            data_path = get_path("data_raw", cfg) if "data_raw" in cfg["paths"] else PROJECT_ROOT / "data" / "raw" / "AEP_hourly.csv"
            series, ingestion_meta = load_hourly_series(data_path, timestamp_col=data_cfg["date_col"],
                                                        value_col=data_cfg["target_col"], frequency=data_cfg["freq"])
            max_rows = cfg.get("fast_max_rows")
            if max_rows:
                series = series.iloc[-int(max_rows):]
                ingestion_meta["observations_after_cleaning"] = int(len(series))
                ingestion_meta["start"], ingestion_meta["end"] = str(series.index.min()), str(series.index.max())
            assert series.index.is_monotonic_increasing and series.index.is_unique and series.notna().all()
            cleaned = series.rename(data_cfg["target_col"])
            cleaned.to_csv(processed_dir / "cleaned_hourly_series.csv", header=True)
            cleaned.to_csv(metrics_dir / "cleaned_hourly_series.csv", header=True)
            cleaned.to_csv(metrics_run_dir / "cleaned_hourly_series.csv", header=True)
            ctx["summary"] = f"{len(series):,} hourly rows | {ingestion_meta['start']} -> {ingestion_meta['end']}"
            progress.update("data_ingestion", ingestion_meta)

        # ---- 3. Feature Engineering ------------------------------------------------------------
        with logger.stage("FEATURE_ENGINEERING", "Building causal lag/rolling/calendar features") as ctx:
            f_cfg = cfg["features"]
            X, y = build_supervised_features(series, lags=tuple(f_cfg["lags"]),
                                             rolling_windows=tuple(f_cfg["rolling_windows"]),
                                             include_calendar=f_cfg["include_calendar"])
            timestamp = X.index[200]
            position = series.index.get_loc(timestamp)
            assert X.loc[timestamp, "lag_1"] == series.iloc[position - 1]
            assert y.loc[timestamp] == series.loc[timestamp]
            ctx["summary"] = f"X={X.shape}, y={y.shape}, leakage check passed"
            progress.update("feature_engineering", {"feature_count": int(X.shape[1]), "rows": int(len(X)),
                                                    "lags": list(f_cfg["lags"]), "rolling_windows": list(f_cfg["rolling_windows"])})

        # ---- 4. Data Splitting -------------------------------------------------------------------
        with logger.stage("DATA_SPLITTING", "Chronological 70/15/15 split") as ctx:
            sp = cfg["preprocessing"]["split"]
            X_train, X_val, X_test, y_train, y_val, y_test = chronological_split(
                X, y, train_ratio=sp["train_ratio"], val_ratio=sp["val_ratio"], test_ratio=sp["test_ratio"])
            total = len(X)
            split_meta = {"train": _frame_metadata("train", y_train, total), "validation": _frame_metadata("validation", y_val, total),
                          "test": _frame_metadata("test", y_test, total)}
            ctx["summary"] = f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
            progress.update("data_splitting", split_meta)

        # ---- 5. Cross Validation (Train only) -----------------------------------------------------
        factories = build_model_factories(cfg)
        cv_detail = pd.DataFrame(columns=["fold", "model", "train_rows", "validation_rows"] + METRIC_ORDER)
        if run_cv and cfg["preprocessing"]["cross_validation"].get("enabled", True):
            with logger.stage("CROSS_VALIDATION", "5-fold expanding-window CV on Train") as ctx:
                n_splits = cfg["preprocessing"]["cross_validation"]["n_splits"]
                cv_detail, cv_aggregate = evaluate_walk_forward(X_train, y_train, factories, n_splits=n_splits)
                cv_detail.to_csv(metrics_dir / "walk_forward_cv.csv", index=False)
                cv_detail.to_csv(metrics_run_dir / "walk_forward_cv.csv", index=False)
                ctx["summary"] = f"{n_splits} folds x {len(factories)} models = {len(cv_detail)} rows"
                progress.update("cross_validation", {"n_splits": n_splits, "rows": int(len(cv_detail))})
        else:
            logger.log("CROSS_VALIDATION", "INFO", "Skipped (run_cv=False or disabled in config).")

        # ---- 6. Training + Model Selection (Validation) ---------------------------------------------
        with logger.stage("TRAINING", "Fitting candidates on Train, scoring on Validation") as ctx:
            validation_rows = []
            for name, factory in factories.items():
                model = factory()
                t0 = time.perf_counter()
                model.fit(X_train.to_numpy(dtype=float), y_train.to_numpy(dtype=float))
                fit_seconds = time.perf_counter() - t0
                t0 = time.perf_counter()
                prediction = model.predict(X_val.to_numpy(dtype=float))
                predict_seconds = time.perf_counter() - t0
                validation_rows.append({"model": name, **regression_metrics(y_val, prediction),
                                        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
                logger.log("TRAINING", "INFO", f"{name}: validation RMSE={validation_rows[-1]['RMSE']:.3f} "
                           f"(fit={fit_seconds:.2f}s)")
            validation_summary = pd.DataFrame(validation_rows).set_index("model").sort_values("RMSE")
            champion_name = str(validation_summary.index[0])
            ctx["summary"] = f"champion={champion_name} (validation RMSE={validation_summary.loc[champion_name, 'RMSE']:.2f})"
            progress.update("model_selection", {"champion": champion_name,
                                                "validation_rmse": {k: float(v) for k, v in validation_summary["RMSE"].items()}})

        # ---- 7. Final refit (Train+Validation) + held-out Test evaluation ---------------------------
        with logger.stage("EVALUATION", "Refitting on Train+Validation, scoring held-out Test") as ctx:
            X_tv, y_tv = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
            final_models, test_predictions, test_rows = {}, {}, []
            fit_seconds_map, predict_seconds_map, rows_used_map = {}, {}, {}
            for name, factory in factories.items():
                model = factory()
                t0 = time.perf_counter()
                model.fit(X_tv.to_numpy(dtype=float), y_tv.to_numpy(dtype=float))
                fit_seconds_map[name] = time.perf_counter() - t0
                t0 = time.perf_counter()
                prediction = np.asarray(model.predict(X_test.to_numpy(dtype=float)), dtype=float)
                predict_seconds_map[name] = time.perf_counter() - t0
                final_models[name] = model
                test_predictions[name] = prediction
                rows_used_map[name] = int(getattr(model, "n_training_rows_", len(y_tv)))
                test_rows.append({"model": name, **regression_metrics(y_test, prediction)})
                slug = MODEL_SLUGS[name]
                with (model_dir / f"{slug}.pkl").open("wb") as fh:
                    pickle.dump(model, fh)
            test_summary = pd.DataFrame(test_rows).set_index("model")
            test_summary.insert(0, "validation_RMSE", validation_summary["RMSE"])
            pd.DataFrame({"actual": y_test, **test_predictions}).to_csv(metrics_dir / "test_predictions.csv")
            pd.DataFrame({"actual": y_test, **test_predictions}).to_csv(metrics_run_dir / "test_predictions.csv")
            ctx["summary"] = f"champion Test RMSE={test_summary.loc[champion_name, 'RMSE']:.2f}"
            progress.update("evaluation", {"champion_test_rmse": float(test_summary.loc[champion_name, "RMSE"]),
                                           "test_rmse": {k: float(v) for k, v in test_summary["RMSE"].items()}})

        # ---- 8. Inference: 24h recursive forecast ------------------------------------------------
        with logger.stage("INFERENCE", "Recursive multi-step forecast beyond the last observation") as ctx:
            horizon = cfg["forecast"]["horizon_hours"]
            forecast_model = factories[champion_name]()
            forecast_model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
            forecast = recursive_forecast(forecast_model, series, horizon=horizon, feature_names=X.columns,
                                          lags=tuple(f_cfg["lags"]), rolling_windows=tuple(f_cfg["rolling_windows"]),
                                          include_calendar=f_cfg["include_calendar"])
            assert len(forecast) == horizon and forecast.index.min() > series.index.max()
            forecast.to_csv(metrics_dir / "future_24h_forecast.csv", header=True)
            forecast.to_csv(metrics_run_dir / "future_24h_forecast.csv", header=True)
            with (model_dir / "champion_future_forecast.pkl").open("wb") as fh:
                pickle.dump(forecast_model, fh)
            with (model_dir / "champion.pkl").open("wb") as fh:
                pickle.dump(final_models[champion_name], fh)
            ctx["summary"] = f"{horizon}h forecast {forecast.index.min()} -> {forecast.index.max()}"
            progress.update("inference", {"forecast_start": str(forecast.index.min()), "forecast_end": str(forecast.index.max())})

        # ---- 9. Figures (10 PNGs) ------------------------------------------------------------------
        with logger.stage("VISUALIZATION", "Saving all evaluation figures") as ctx:
            figure_paths = save_all_figures(series, X_train, X_val, X_test, y_test, test_predictions,
                                            test_summary.reset_index().rename(columns={"RMSE": "test_RMSE"}),
                                            cv_detail, champion_name, final_models[champion_name], forecast, figure_dir)
            figures_root = get_path("figures_dir", cfg)
            for figure_path in figure_paths.values():
                shutil.copy2(figure_path, figures_root / Path(figure_path).name)
            ctx["summary"] = f"{len(figure_paths)} figures written to {figure_dir}"
            progress.update("visualization", {"n_figures": len(figure_paths)})

        # ---- 10. Model Summary (csv/json/md + side files) -------------------------------------------
        with logger.stage("MODEL_SUMMARY", "Writing model_summary.{csv,json,md} and side metric files") as ctx:
            cv_cols = ["MAE", "MSE", "RMSE", "MAPE (%)", "sMAPE (%)", "R2"]
            cv_stats = cv_detail.groupby("model")[cv_cols].agg(["mean", "std"]) if len(cv_detail) else pd.DataFrame()
            summary_rows = []
            for name in factories:
                row: Dict[str, Any] = {
                    "run_id": run_id, "model": name, "selected_champion": name == champion_name,
                    "feature_count": int(X.shape[1]), "total_train_validation_rows": int(len(X_tv)),
                    "training_rows_used": rows_used_map[name], "fit_seconds": fit_seconds_map[name],
                    "predict_seconds_test": predict_seconds_map[name],
                    "model_file": str((model_dir / f"{MODEL_SLUGS[name]}.pkl").relative_to(PROJECT_ROOT)),
                    "model_parameters": json.dumps(final_models[name].get_params(), sort_keys=True),
                }
                for metric in cv_cols:
                    row[f"cv_{metric}_mean"] = float(cv_stats.loc[name, (metric, "mean")]) if name in getattr(cv_stats, "index", []) else float("nan")
                    row[f"cv_{metric}_std"] = float(cv_stats.loc[name, (metric, "std")]) if name in getattr(cv_stats, "index", []) else float("nan")
                for metric in cv_cols:
                    row[f"validation_{metric}"] = float(validation_summary.loc[name, metric])
                for metric in cv_cols:
                    row[f"test_{metric}"] = float(test_summary.loc[name, metric])
                summary_rows.append(row)
            model_summary_df = pd.DataFrame(summary_rows)
            summ_dir = dirs["model_summary_dir"]
            summ_run_dir = summ_dir / "runs" / run_id
            summ_run_dir.mkdir(parents=True, exist_ok=True)
            model_summary_df.to_csv(summ_dir / "model_summary.csv", index=False)
            model_summary_df.to_csv(summ_run_dir / "model_summary.csv", index=False)
            family_names = {
                "Naive Last-Value": "Baseline",
                "Linear Regression": "Linear",
                "CART": "Decision Tree",
                "Random Forest": "Ensemble",
                "XGBoost-style": "Gradient Boosting",
            }
            rich_model_cards = []
            feature_names = list(X.columns)
            lag_features = [name for name in feature_names if name.startswith("lag_")]
            rolling_features = [name for name in feature_names if name.startswith("roll_")]
            calendar_features = [name for name in feature_names if name.startswith(("hour_", "dow_", "month_"))]
            for name in factories:
                actual = y_test.to_numpy(dtype=float)
                pred = test_predictions[name]
                residual = actual - pred
                diagnostics = residual_diagnostics(actual, pred)
                rank_kind, ranked_features = _coefficient_or_importance(final_models[name], feature_names)
                model_cv = cv_detail[cv_detail["model"] == name].copy() if len(cv_detail) else pd.DataFrame()
                rich_model_cards.append({
                    "model": name,
                    "family": family_names[name],
                    "selected_champion": name == champion_name,
                    "parameters": final_models[name].get_params(),
                    "training": {
                        "feature_count": int(X.shape[1]),
                        "training_rows_used": rows_used_map[name],
                        "fit_seconds": fit_seconds_map[name],
                        "predict_seconds_test": predict_seconds_map[name],
                        "model_file": str((model_dir / f"{MODEL_SLUGS[name]}.pkl").relative_to(PROJECT_ROOT)),
                        "lag_features": lag_features,
                        "rolling_features": rolling_features,
                        "calendar_features": calendar_features,
                    },
                    "model_specific": {
                        "ranking_type": rank_kind,
                        "feature_ranking": [{"feature": n, "importance": v} for n, v in ranked_features],
                        "estimator_count": int(getattr(final_models[name], "n_estimators", 0)),
                        "tree_count": int(len(getattr(final_models[name], "trees_", []))),
                    },
                    "validation_metrics": {k: float(v) for k, v in validation_summary.loc[name].items()},
                    "test_metrics": {k: float(v) for k, v in test_summary.loc[name].items()},
                    "test_residual_diagnostics": {
                        "residual_mean": float(residual.mean()),
                        "residual_std": float(residual.std(ddof=1)),
                        "median_absolute_error": float(np.median(np.abs(residual))),
                        "max_absolute_error": float(np.max(np.abs(residual))),
                        **diagnostics,
                    },
                    "cv_folds": model_cv.to_dict(orient="records"),
                })
            payload = {"run_id": run_id, "champion_selected_by": "minimum validation_RMSE", "champion": champion_name,
                       "models": model_summary_df.to_dict(orient="records"),
                       "feature_schema": {
                           "lag_features": lag_features,
                           "rolling_features": rolling_features,
                           "calendar_features": calendar_features,
                       },
                       "cv_detail": cv_detail.to_dict(orient="records"),
                       "model_cards": rich_model_cards}
            for target in (summ_dir / "model_summary.json", summ_run_dir / "model_summary.json"):
                with open(target, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
            model_names = {
                "Naive Last-Value": "Naive Last-Value",
                "Linear Regression": "Linear Regression",
                "CART": "CART",
                "Random Forest": "Random Forest",
                "XGBoost-style": "XGBoost-style",
            }
            family_names = {
                "Naive Last-Value": "Baseline",
                "Linear Regression": "Linear",
                "CART": "Decision Tree",
                "Random Forest": "Ensemble",
                "XGBoost-style": "Gradient Boosting",
            }
            comparison_rows = []
            for index, name in enumerate(model_summary_df["model"], start=1):
                row = model_summary_df.set_index("model").loc[name]
                cv_mean = row["cv_RMSE_mean"]
                cv_std = row["cv_RMSE_std"]
                card = next(card for card in rich_model_cards if card["model"] == name)
                diag = card["test_residual_diagnostics"]
                comparison_rows.append([
                    str(index), model_names[name], family_names[name],
                    "SUCCESS",
                    f"{int(row['feature_count'])}",
                    f"{float(cv_mean):,.3f} ± {float(cv_std):,.3f}" if np.isfinite(cv_mean) and np.isfinite(cv_std) else "N/A",
                    f"{float(row['validation_RMSE']):,.3f}",
                    f"{float(row['test_MAE']):,.3f}",
                    f"{float(row['test_RMSE']):,.3f}",
                    f"{float(row['test_MAPE (%)']):,.3f}",
                    f"{float(row['test_R2']):,.4f}",
                    f"{float(diag['durbin_watson']):,.4f}",
                    f"{float(diag['ljung_box_p']):,.4f}",
                    f"{float(diag['jarque_bera_p']):,.4f}",
                    f"{float(diag['breusch_pagan_lm_p']):,.4f}",
                    str(int(row["training_rows_used"])),
                    f"{float(row['fit_seconds']):,.4f}",
                ])
            comparison_headers = ["#", "Model", "Family", "Status", "Features", "CV RMSE Mean ± Std",
                                  "Validation RMSE", "Test MAE", "Test RMSE", "Test MAPE (%)",
                                  "Test R²", "DW", "Ljung-Box p", "Jarque-Bera p",
                                  "Breusch-Pagan p", "Train/Train+Val Rows", "Fit Time (s)"]
            comparison_md = "|" + "|".join(comparison_headers) + "|\n"
            comparison_md += "|" + "|".join(["---"] * len(comparison_headers)) + "|\n"
            for row in comparison_rows:
                comparison_md += "| " + " | ".join(row) + " |\n"

            cv_leader = min(model_summary_df["model"], key=lambda n: float(model_summary_df.set_index("model").loc[n, "cv_RMSE_mean"]))
            validation_leader = champion_name
            test_rmse_leader = min(model_summary_df["model"], key=lambda n: float(model_summary_df.set_index("model").loc[n, "test_RMSE"]))
            test_mae_leader = min(model_summary_df["model"], key=lambda n: float(model_summary_df.set_index("model").loc[n, "test_MAE"]))
            test_mape_leader = min(model_summary_df["model"], key=lambda n: float(model_summary_df.set_index("model").loc[n, "test_MAPE (%)"]))
            test_r2_leader = max(model_summary_df["model"], key=lambda n: float(model_summary_df.set_index("model").loc[n, "test_R2"]))
            summary_lookup = model_summary_df.set_index("model")
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            md_lines = [
                "# BÁO CÁO TỔNG HỢP MÔ HÌNH (MODEL SUMMARY) — UNIVARIATE AEP ELECTRIC LOAD FORECASTING",
                "",
                "## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)",
                f"- **Run ID**: `{run_id}`",
                f"- **Thời điểm xuất báo cáo**: `{timestamp}`",
                "- **Dataset Key**: `lab03`",
                "- **Tên bộ dữ liệu**: PJM AEP Hourly Load",
                f"- **Tệp dữ liệu**: `data/raw/AEP_hourly.csv`",
                f"- **Tổng số quan sát sau làm sạch**: {len(series):,} giờ",
                f"- **Khoảng thời gian**: `{series.index.min()} to {series.index.max()}`",
                "- **Tần suất**: `1h` (Hourly)",
                f"- **Tập Huấn luyện (Train - 70%)**: {len(X_train):,} quan sát",
                f"- **Tập Xác thực (Validation - 15%)**: {len(X_val):,} quan sát",
                f"- **Tập Kiểm thử độc lập (Hold-out Test - 15%)**: {len(X_test):,} quan sát",
                f"- **Tổng số mô hình ứng viên**: {len(model_summary_df)} (Thành công: {len(model_summary_df)}, Thất bại: 0)",
                f"- **Champion**: **{display_model_name(champion_name)}**",
                "",
                "## 2. Bảng So sánh Tổng hợp các Mô hình Ứng viên (Model Comparison Table)",
                "",
                "> **Nguyên tắc đối chiếu**: Tất cả chỉ số ngoài mẫu MSE, RMSE, MAE, MAPE và R² được tính trên tập Hold-out Test cùng thang đo gốc MW. Mô hình champion được chọn bởi RMSE Validation thấp nhất trước khi chạm Test.",
                "",
                comparison_md.rstrip(),
                "",
                "### Diễn giải Đa Tiêu chí Tự động",
                "",
                "#### A. Mô hình Tốt nhất theo Từng Tiêu chí Độc lập",
                f"- **Tiêu chí 1 — RMSE CV trung bình thấp nhất**: **{display_model_name(cv_leader)}** (`RMSE CV = {float(summary_lookup.loc[cv_leader, 'cv_RMSE_mean']):,.3f} MW`).",
                f"- **Tiêu chí 2 — Champion theo RMSE Validation thấp nhất**: **{display_model_name(validation_leader)}** (`Validation RMSE = {float(summary_lookup.loc[validation_leader, 'validation_RMSE']):,.3f} MW`).",
                f"- **Tiêu chí 3 — RMSE Hold-out Test thấp nhất**: **{display_model_name(test_rmse_leader)}** (`Test RMSE = {float(summary_lookup.loc[test_rmse_leader, 'test_RMSE']):,.3f} MW`).",
                f"- **Tiêu chí 4 — MAE Hold-out Test thấp nhất**: **{display_model_name(test_mae_leader)}** (`Test MAE = {float(summary_lookup.loc[test_mae_leader, 'test_MAE']):,.3f} MW`).",
                f"- **Tiêu chí 5 — MAPE Hold-out Test thấp nhất**: **{display_model_name(test_mape_leader)}** (`Test MAPE = {float(summary_lookup.loc[test_mape_leader, 'test_MAPE (%)']):,.3f}%`).",
                f"- **Tiêu chí 6 — R² Hold-out Test cao nhất**: **{display_model_name(test_r2_leader)}** (`Test R² = {float(summary_lookup.loc[test_r2_leader, 'test_R2']):,.4f}`).",
                "",
                "#### B. Lưu ý Phương pháp luận",
                "1. Không dùng Test để chọn mô hình hoặc tinh chỉnh siêu tham số.",
                "2. Validation RMSE là tiêu chí duy nhất để chọn champion.",
                "3. Sau khi chọn champion, tất cả mô hình được refit trên Train+Validation rồi đánh giá một lần trên Hold-out Test.",
                "4. Bản XGBoost-style là cây tăng cường cài bằng NumPy, không phải thư viện XGBoost chính thức.",
                "",
                "## 2.1. Kiểm kê Đặc trưng Theo Nhóm (Feature Schema)",
                f"- **Autoregressive Lag Features ({len(lag_features)}):** `{', '.join(lag_features)}`",
                f"- **Lag values:** `1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h`",
                f"- **Rolling Features ({len(rolling_features)}):** `{', '.join(rolling_features)}`",
                f"- **Rolling windows:** `6h, 12h, 24h, 168h`; mean và standard deviation được tính sau `shift(1)`.",
                f"- **Calendar Features ({len(calendar_features)}):** `{', '.join(calendar_features)}`",
                "- **Anti-leakage:** mọi rolling statistic chỉ dùng dữ liệu quá khứ trước timestamp mục tiêu.",
                "",
                "## 2.2. Chỉ số 5-Fold Walk-Forward Chi tiết",
                "",
            ]
            fold_headers = ["Fold", "Model", "Train Rows", "Validation Rows", "MAE", "MSE", "RMSE", "MAPE (%)", "sMAPE (%)", "R²"]
            fold_md = "|" + "|".join(fold_headers) + "|\n"
            fold_md += "|" + "|".join(["---"] * len(fold_headers)) + "|\n"
            if len(cv_detail):
                for _, cv_row in cv_detail.sort_values(["fold", "model"]).iterrows():
                    fold_md += "| " + " | ".join([
                        str(int(cv_row["fold"])), display_model_name(str(cv_row["model"])),
                        str(int(cv_row["train_rows"])), str(int(cv_row["validation_rows"])),
                        f"{float(cv_row['MAE']):,.3f}", f"{float(cv_row['MSE']):,.3f}",
                        f"{float(cv_row['RMSE']):,.3f}", f"{float(cv_row['MAPE (%)']):,.3f}",
                        f"{float(cv_row['sMAPE (%)']):,.3f}", f"{float(cv_row['R2']):,.4f}",
                    ]) + " |\n"
            else:
                fold_md += "| N/A | Cross-validation disabled | - | - | - | - | - | - | - | - |\n"
            md_lines += [fold_md.rstrip(), "", "## 3. Hồ sơ Thống kê Chi tiết Từng Mô hình (Individual Model Cards)", ""]
            md_lines_old_start = len(md_lines)
            for number, name in enumerate(model_summary_df["model"], start=1):
                row = summary_lookup.loc[name]
                rich_card = next(card for card in rich_model_cards if card["model"] == name)
                rank_kind = rich_card["model_specific"]["ranking_type"]
                ranked_features = rich_card["model_specific"]["feature_ranking"]
                residuals = rich_card["test_residual_diagnostics"]
                md_lines += [
                    f"### 3.{number}. {display_model_name(name)}",
                    "```text",
                    f"Model Summary — Lab 03 Univariate Time Series Forecasting",
                    "=" * 78,
                    f"Run ID: {run_id} | Status: SUCCESS | Regime: Hold-out Split (70/15/15)",
                    f"Data: AEP_hourly.csv (PJM AEP Electric Load)",
                    f"Date range: {series.index.min()} to {series.index.max()} (Freq: hourly)",
                    f"Observations: {len(series):,} (Train: {len(X_train):,}, Validation: {len(X_val):,}, Test: {len(X_test):,})",
                    f"Model Family: {family_names[name]}",
                    f"Feature Count: {int(row['feature_count'])}",
                    f"Selected Champion: {'True' if bool(row['selected_champion']) else 'False'}",
                    f"Model Parameters: {row['model_parameters']}",
                    f"Estimator Count: {rich_card['model_specific']['estimator_count']}",
                    f"Tree Count: {rich_card['model_specific']['tree_count']}",
                    "=" * 78,
                    "MODEL-SPECIFIC FEATURE / COEFFICIENT RANKING",
                    "-" * 78,
                ]
                md_lines.append(f"Ranking Type: {rank_kind}")
                if ranked_features:
                    md_lines.append("Rank Feature                         Value")
                    md_lines.append("-" * 78)
                    for rank, item in enumerate(ranked_features, start=1):
                        md_lines.append(f"{rank:4d} {item['feature']:<32s} {item['importance']:>12.8f}")
                else:
                    md_lines.append("No intrinsic coefficient/importance ranking is available.")
                md_lines += [
                    "=" * 78,
                    "CROSS-VALIDATION & HOLD-OUT TEST METRICS",
                    "-" * 78,
                    f"CV RMSE Mean: {float(row['cv_RMSE_mean']):,.3f} | CV RMSE Std: {float(row['cv_RMSE_std']):,.3f}",
                    f"CV MAE Mean: {float(row['cv_MAE_mean']):,.3f} | CV MAE Std: {float(row['cv_MAE_std']):,.3f}",
                    f"CV MSE Mean: {float(row['cv_MSE_mean']):,.3f} | CV MSE Std: {float(row['cv_MSE_std']):,.3f}",
                    f"CV MAPE Mean: {float(row['cv_MAPE (%)_mean']):,.3f}% | CV sMAPE Mean: {float(row['cv_sMAPE (%)_mean']):,.3f}%",
                    f"CV R² Mean: {float(row['cv_R2_mean']):,.4f} | CV R² Std: {float(row['cv_R2_std']):,.4f}",
                    f"Validation MAE: {float(row['validation_MAE']):,.3f}",
                    f"Validation MSE: {float(row['validation_MSE']):,.3f}",
                    f"Validation RMSE: {float(row['validation_RMSE']):,.3f}",
                    f"Validation MAPE: {float(row['validation_MAPE (%)']):,.3f}%",
                    f"Validation sMAPE: {float(row['validation_sMAPE (%)']):,.3f}%",
                    f"Validation R²: {float(row['validation_R2']):,.4f}",
                    f"Test MAE: {float(row['test_MAE']):,.3f}",
                    f"Test MSE: {float(row['test_MSE']):,.3f}",
                    f"Test RMSE: {float(row['test_RMSE']):,.3f}",
                    f"Test MAPE: {float(row['test_MAPE (%)']):,.3f}%",
                    f"Test sMAPE: {float(row['test_sMAPE (%)']):,.3f}%",
                    f"Test R²: {float(row['test_R2']):,.4f}",
                    f"Residual Mean: {residuals['residual_mean']:,.3f}",
                    f"Residual Std: {residuals['residual_std']:,.3f}",
                    f"Residual Skew: {residuals['residual_skew']:,.4f}",
                    f"Residual Excess Kurtosis: {residuals['residual_kurtosis']:,.4f}",
                    f"Median Absolute Error: {residuals['median_absolute_error']:,.3f}",
                    f"Max Absolute Error: {residuals['max_absolute_error']:,.3f}",
                    "=" * 78,
                    "RESIDUAL STATISTICAL DIAGNOSTICS",
                    "-" * 78,
                    f"Ljung-Box (L={int(residuals['ljung_box_lag'])}) Q: {residuals['ljung_box_q']:,.3f}",
                    f"Ljung-Box p-value: {residuals['ljung_box_p']:,.6f}",
                    f"Ljung-Box p>=0.05: {'PASS' if residuals['ljung_box_pass'] else 'FAIL'}",
                    f"Durbin-Watson: {residuals['durbin_watson']:,.4f}",
                    f"Durbin-Watson 1.5<=DW<=2.5: {'PASS' if residuals['durbin_watson_pass'] else 'FAIL'}",
                    f"Jarque-Bera Statistic: {residuals['jarque_bera_stat']:,.3f}",
                    f"Jarque-Bera p-value: {residuals['jarque_bera_p']:,.6f}",
                    f"Normal Residual (JB p>=0.05): {'PASS' if residuals['jarque_bera_normal_pass'] else 'FAIL'}",
                    f"Breusch-Pagan LM: {residuals['breusch_pagan_lm']:,.3f}",
                    f"Breusch-Pagan LM p-value: {residuals['breusch_pagan_lm_p']:,.6f}",
                    f"Breusch-Pagan p>=0.05: {'PASS' if residuals['breusch_pagan_pass'] else 'FAIL'}",
                    f"Fit Time: {float(row['fit_seconds']):,.4f}s",
                    f"Test Prediction Time: {float(row['predict_seconds_test']):,.4f}s",
                    f"Training Rows Used: {int(row['training_rows_used'])}",
                    f"Model File: {row['model_file']}",
                    "=" * 78,
                    "5-FOLD CV DETAIL",
                    "-" * 78,
                ]
                for cv_row in rich_card["cv_folds"]:
                    md_lines.append(
                        f"Fold {int(cv_row['fold'])}: Train={int(cv_row['train_rows'])}, "
                        f"Val={int(cv_row['validation_rows'])}, MAE={float(cv_row['MAE']):,.3f}, "
                        f"MSE={float(cv_row['MSE']):,.3f}, RMSE={float(cv_row['RMSE']):,.3f}, "
                        f"MAPE={float(cv_row['MAPE (%)']):,.3f}%, sMAPE={float(cv_row['sMAPE (%)']):,.3f}%, "
                        f"R2={float(cv_row['R2']):,.4f}"
                    )
                md_lines += ["=" * 78, "```", ""]
            for target in (summ_dir / "model_summary.md", summ_run_dir / "model_summary.md"):
                Path(target).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
            cv_detail.to_csv(summ_dir / "cv_fold_metrics.csv", index=False)
            cv_detail.to_csv(metrics_dir / "cv_fold_metrics.csv", index=False)
            cv_detail.to_csv(metrics_run_dir / "cv_fold_metrics.csv", index=False)
            val_payload = {"run_id": run_id, "selection_metric": "RMSE",
                           "models": [{"model": n, **{k: float(v) for k, v in validation_summary.loc[n].items()}}
                                      for n in validation_summary.index]}
            with open(summ_dir / "validation_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(val_payload, fh, ensure_ascii=False, indent=2, default=str)
            with open(metrics_dir / "validation_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(val_payload, fh, ensure_ascii=False, indent=2, default=str)
            with open(metrics_run_dir / "validation_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(val_payload, fh, ensure_ascii=False, indent=2, default=str)
            test_payload = {"run_id": run_id, "champion_selected_by_validation": champion_name,
                            "models": [{"model": n, "validation_RMSE": float(validation_summary.loc[n, "RMSE"]),
                                       **{k: float(v) for k, v in test_summary.loc[n].drop(labels="validation_RMSE").items()}}
                                       for n in test_summary.index]}
            with open(summ_dir / "test_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(test_payload, fh, ensure_ascii=False, indent=2, default=str)
            with open(metrics_dir / "test_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(test_payload, fh, ensure_ascii=False, indent=2, default=str)
            with open(metrics_run_dir / "test_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(test_payload, fh, ensure_ascii=False, indent=2, default=str)
            validation_summary.to_csv(metrics_dir / "validation_metrics.csv")
            test_summary.to_csv(metrics_dir / "test_metrics.csv")
            validation_summary.to_csv(metrics_run_dir / "validation_metrics.csv")
            test_summary.to_csv(metrics_run_dir / "test_metrics.csv")
            ctx["summary"] = f"{len(model_summary_df)} models written to {summ_dir}"
            progress.update("model_summary", {"champion": champion_name})

        # ---- 11. Reporting (md/html/pdf) -----------------------------------------------------------
        with logger.stage("REPORTING", "Writing Lab03_Report.{md,html,pdf}") as ctx:
            legacy_path = get_path("reports_dir", cfg).parent / "lab03" / "legacy" / "Legacy_Experiment_Results.md"
            legacy_rows = []
            report = {
                "run_id": run_id, "status": "COMPLETED", "champion": champion_name,
                "summary_text": (f"Lab 03 huấn luyện {len(factories)} mô hình tự cài đặt trên dữ liệu AEP_hourly thật. "
                                 f"Mô hình được chọn theo RMSE xác thực thấp nhất là **{display_model_name(champion_name)}** "
                                 f"(RMSE xác thực={validation_summary.loc[champion_name, 'RMSE']:.2f}, "
                                 f"RMSE kiểm tra={test_summary.loc[champion_name, 'RMSE']:.2f})."),
                "dataset": ingestion_meta, "split": split_meta,
                "feature_config": {"lags": list(f_cfg["lags"]), "rolling_windows": list(f_cfg["rolling_windows"]),
                                   "include_calendar_features": f_cfg["include_calendar"]},
                "feature_count": int(X.shape[1]), "n_splits": cfg["preprocessing"]["cross_validation"]["n_splits"],
                "cv_summary": ([{"model": n, "RMSE_mean": float(cv_stats.loc[n, ("RMSE", "mean")]),
                                "RMSE_std": float(cv_stats.loc[n, ("RMSE", "std")]),
                                "MAE_mean": float(cv_stats.loc[n, ("MAE", "mean")]),
                                "R2_mean": float(cv_stats.loc[n, ("R2", "mean")])} for n in cv_stats.index]
                               if len(cv_detail) else []),
                "model_rows": [{"model": n, "cv_RMSE_mean": (float(cv_stats.loc[n, ("RMSE", "mean")]) if len(cv_detail) else None),
                               "validation_RMSE": float(validation_summary.loc[n, "RMSE"]),
                               "test_MAE": float(test_summary.loc[n, "MAE"]), "test_RMSE": float(test_summary.loc[n, "RMSE"]),
                               "test_MAPE (%)": float(test_summary.loc[n, "MAPE (%)"]), "test_R2": float(test_summary.loc[n, "R2"]),
                               "fit_seconds": fit_seconds_map[n]} for n in factories],
                "forecast_training_rows": int(len(X)), "forecast_training_end": str(X.index.max()),
                "forecast_horizon": horizon, "legacy_snapshot": legacy_rows,
                "figures": figure_paths,
                "figure_relative_paths": {k: f"figures/{Path(v).name}" for k, v in figure_paths.items()},
            }
            paths = write_report_bundle(report, run_dir)
            latest_report = {
                **report,
                "figure_relative_paths": {
                    key: f"figures/{run_id}/{Path(value).name}"
                    for key, value in figure_paths.items()
                },
            }
            latest_paths = write_report_bundle(latest_report, get_path("reports_dir", cfg))
            ctx["summary"] = f"report -> {latest_paths['pdf']}"
            progress.update("reporting", latest_paths)

        progress.finish("COMPLETED")
        elapsed = time.perf_counter() - t_start
        run_result = {
            "run_id": run_id,
            "status": "COMPLETED",
            "champion": champion_name,
            "cleaned_data": str(processed_dir / "cleaned_hourly_series.csv"),
            "metrics_dir": str(metrics_run_dir),
            "figures_dir": str(figure_dir),
            "models_dir": str(model_dir),
            "report": latest_paths,
            "elapsed_sec": round(elapsed, 2),
        }
        (processed_dir / "run_result.json").write_text(
            json.dumps(run_result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        (get_path("data_processed_dir", cfg) / "run_result.json").write_text(
            json.dumps(run_result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        logger.log("PIPELINE", "SUCCESS", f"Lab 03 pipeline COMPLETED in {elapsed:.1f}s | champion={champion_name}")
        return {"run_id": run_id, "status": "COMPLETED", "champion": champion_name, "run_dir": str(run_dir),
                "report": latest_paths, "model_summary_dir": str(summ_dir), "elapsed_sec": round(elapsed, 2)}
    except Exception as exc:
        progress.finish("FAILED")
        logger.log("PIPELINE", "ERROR", f"Lab 03 pipeline FAILED: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    print(run_pipeline())
