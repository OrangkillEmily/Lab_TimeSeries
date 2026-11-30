"""Regression metrics implemented with NumPy (no sklearn metrics)."""
import numpy as np


def regression_metrics(y_true, y_pred):
    """Purpose: calculate error and goodness-of-fit metrics.

    Input: actual and predicted 1-D arrays with equal non-zero length.
    Output: dict containing MAE, MSE, RMSE, MAPE (%), sMAPE (%) and R2.
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("y_true/y_pred phải cùng độ dài và không rỗng.")
    error = p - y
    abs_error = np.abs(error)
    mse = float(np.mean(error ** 2))
    denom = np.abs(y)
    nz = denom > 1e-12
    mape = float(np.mean(abs_error[nz] / denom[nz]) * 100) if np.any(nz) else float("nan")
    smape_denom = np.abs(y) + np.abs(p)
    snz = smape_denom > 1e-12
    smape = float(np.mean(2 * abs_error[snz] / smape_denom[snz]) * 100) if np.any(snz) else float("nan")
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"MAE": float(np.mean(abs_error)), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAPE (%)": mape, "sMAPE (%)": smape, "R2": r2}


def residual_diagnostics(y_true, y_pred):
    """Purpose: calculate residual statistical diagnostics for a fitted model.

    Input: actual and predicted one-dimensional arrays.
    Output: Ljung-Box, Durbin-Watson, Jarque-Bera, Breusch-Pagan and descriptive residual statistics.
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("y_true/y_pred phải cùng độ dài và không rỗng.")
    residual = y - p
    n = residual.size

    try:
        from scipy.stats import skew, kurtosis
        residual_skew = float(skew(residual, bias=False))
        residual_kurtosis = float(kurtosis(residual, fisher=True, bias=False))
    except Exception:
        residual_skew = residual_kurtosis = float("nan")

    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
        from statsmodels.stats.stattools import jarque_bera, durbin_watson
        import statsmodels.api as sm

        ljung_lag = min(24, max(1, n - 2))
        ljung = acorr_ljungbox(residual, lags=[ljung_lag], return_df=True)
        ljung_box_lag = int(ljung_lag)
        ljung_box_q = float(ljung.iloc[-1]["lb_stat"])
        ljung_box_p = float(ljung.iloc[-1]["lb_pvalue"])

        jb_stat, jb_p, _, _ = jarque_bera(residual)
        dw_stat = float(durbin_watson(residual))

        exog = sm.add_constant(p.reshape(-1, 1), has_constant="add")
        bp_test = het_breuschpagan(residual, exog)
        bp_lm = float(bp_test[0])
        bp_lm_p = float(bp_test[1])
        bp_f = float(bp_test[2])
        bp_f_p = float(bp_test[3])
    except Exception:
        ljung_box_lag = min(24, max(1, n - 2))
        ljung_box_q = ljung_box_p = float("nan")
        jb_stat = jb_p = dw_stat = float("nan")
        bp_lm = bp_lm_p = bp_f = bp_f_p = float("nan")

    residual_mean = float(residual.mean())
    residual_std = float(residual.std(ddof=1)) if n > 1 else 0.0
    median_abs_error = float(np.median(np.abs(residual)))
    max_abs_error = float(np.max(np.abs(residual)))

    return {
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "residual_skew": residual_skew,
        "residual_kurtosis": residual_kurtosis,
        "ljung_box_lag": ljung_box_lag,
        "ljung_box_q": ljung_box_q,
        "ljung_box_p": ljung_box_p,
        "ljung_box_pass": bool(np.isfinite(ljung_box_p) and ljung_box_p >= 0.05),
        "durbin_watson": dw_stat,
        "durbin_watson_pass": bool(np.isfinite(dw_stat) and 1.5 <= dw_stat <= 2.5),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
        "jarque_bera_normal_pass": bool(np.isfinite(jb_p) and jb_p >= 0.05),
        "breusch_pagan_lm": bp_lm,
        "breusch_pagan_lm_p": bp_lm_p,
        "breusch_pagan_f": bp_f,
        "breusch_pagan_f_p": bp_f_p,
        "breusch_pagan_pass": bool(np.isfinite(bp_lm_p) and bp_lm_p >= 0.05),
        "median_absolute_error": median_abs_error,
        "max_absolute_error": max_abs_error,
    }
