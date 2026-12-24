#!/usr/bin/env python3
"""Auxiliary benchmarks for the Smart Grid Big Data Spark v4 pipeline.

Supports:
  1. Diebold-Mariano (DM) significance tests with Newey-West / HAC variance
     (lag = h - 1) and Harvey-Leybourne-Newbold (HLN) small-sample correction.
  2. Synthetic fault-injection anomaly benchmark (positive spikes, zero
     dropouts, meter-freeze flatlines) comparing Global IQR, Per-Household
     Train IQR, and Causal Rolling MAD + Flatline Run detector.
  3. Single-machine pandas + scikit-learn baseline comparison (Ridge & RF)
     measuring ETL/train/total wall-clock seconds, throughput, peak RSS memory,
     and accuracy on 1 block and 3 blocks.
  4. MongoDB indexed vs unindexed query latency benchmark on
     smart_grid.predictions (Q1-Q4), keeping compound indexes in place.

Usage examples:
  python run_aux_benchmarks.py --dry-run
  python run_aux_benchmarks.py --only dm,mongo
  python run_aux_benchmarks.py --results-dir smart-grid-spark/results
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import threading
import time
import tracemalloc
from datetime import timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats

    HAS_SCIPY = True
except ImportError:
    scipy_stats = None
    HAS_SCIPY = False

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    psutil = None
    HAS_PSUTIL = False

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from pymongo import ASCENDING, MongoClient

    HAS_PYMONGO = True
except ImportError:
    ASCENDING = 1
    MongoClient = None
    HAS_PYMONGO = False


# Corrected UK (England & Wales) bank holiday dates (2011-2014).
# Matches DataLoader.CanonicalUkBankHolidays; uk_bank_holidays.csv swaps DD/MM
# on several 2012/2013 rows (e.g., 2012-07-05 for Early May = 2012-05-07,
# 2012-09-04 for Easter Monday = 2012-04-09).
UK_BANK_HOLIDAYS = frozenset(
    {
        "2011-01-03",
        "2011-04-22",
        "2011-04-25",
        "2011-04-29",
        "2011-05-02",
        "2011-05-30",
        "2011-08-29",
        "2011-12-26",
        "2011-12-27",
        "2012-01-02",
        "2012-04-06",
        "2012-04-09",
        "2012-05-07",
        "2012-06-04",
        "2012-06-05",
        "2012-08-27",
        "2012-12-25",
        "2012-12-26",
        "2013-01-01",
        "2013-03-29",
        "2013-04-01",
        "2013-05-06",
        "2013-05-27",
        "2013-08-26",
        "2013-12-25",
        "2013-12-26",
        "2014-01-01",
        "2014-04-18",
        "2014-04-21",
        "2014-05-05",
        "2014-05-26",
        "2014-08-25",
        "2014-12-25",
        "2014-12-26",
    }
)

ACORN_MAP = {
    "Affluent": 0.0,
    "Comfortable": 1.0,
    "Adversity": 2.0,
}

# Raw DarkSky CSV -> canonical v4.1 Spark column names
WEATHER_RAW_MAP = {
    "temperature": "temperature",
    "humidity": "humidity",
    "windSpeed": "wind_speed",
    "apparentTemperature": "apparent_temperature",
}
WEATHER_COLS = list(WEATHER_RAW_MAP.values())
WEATHER_FALLBACK_MEANS = {
    "temperature": 10.0,
    "humidity": 0.8,
    "wind_speed": 4.0,
    "apparent_temperature": 10.0,
}
SEED = 42


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def resolve_block_path(data_dir: Path, block_name: str) -> Path:
    """Resolve block CSV under either nested or flat halfhourly_dataset dir."""
    fname = block_name if block_name.endswith(".csv") else f"{block_name}.csv"
    candidates = [
        data_dir / "halfhourly_dataset" / "halfhourly_dataset" / fname,
        data_dir / "halfhourly_dataset" / fname,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {fname} under {data_dir}/halfhourly_dataset (checked nested & flat dirs)."
    )


def load_block_csv(path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load one LCL block CSV cleanly with UTC timestamps and numeric kWh."""
    df = pd.read_csv(
        path,
        usecols=["LCLid", "tstp", "energy(kWh/hh)"],
        nrows=max_rows,
        low_memory=False,
    )
    df = df.rename(
        columns={
            "LCLid": "household_id",
            "tstp": "timestamp",
            "energy(kWh/hh)": "energy_kwh",
        }
    )
    df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["household_id", "timestamp", "energy_kwh"])
    # Match DataLoader.scala readEnergyCsvs filter: 0.0 <= energy_kwh < 5.0
    df = df[np.isfinite(df["energy_kwh"]) & (df["energy_kwh"] >= 0.0) & (df["energy_kwh"] < 5.0)]
    df["household_id"] = df["household_id"].astype("category")
    df["energy_kwh"] = df["energy_kwh"].astype(np.float64)
    return df


def split_chronological(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Strict 70 / 10 / 20 chronological split based on UTC timestamp quantiles."""
    ts_ns = df["timestamp"].astype("int64")
    q70 = pd.Timestamp(int(np.quantile(ts_ns, 0.70)), unit="ns", tz="UTC")
    q80 = pd.Timestamp(int(np.quantile(ts_ns, 0.80)), unit="ns", tz="UTC")
    train = df[df["timestamp"] < q70]
    val = df[(df["timestamp"] >= q70) & (df["timestamp"] < q80)]
    test = df[df["timestamp"] >= q80]
    return train, val, test, q70, q80


class PeakMemoryTracker:
    """Tracks peak process RSS memory (MB) via psutil sampler, or tracemalloc fallback."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_mb: float = float("nan")
        self.source: str = "unavailable"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc = psutil.Process(os.getpid()) if HAS_PSUTIL else None

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss / (1024.0 * 1024.0)
                if rss > self.peak_mb:
                    self.peak_mb = rss
            except Exception:
                break
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakMemoryTracker":
        if self._proc is not None:
            self.source = "psutil_rss"
            self.peak_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
            self._stop.clear()
            self._thread = threading.Thread(target=self._sample_loop, daemon=True)
            self._thread.start()
        else:
            self.source = "tracemalloc"
            tracemalloc.start()
            self.peak_mb = 0.0
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            rss = self._proc.memory_info().rss / (1024.0 * 1024.0)
            if rss > self.peak_mb:
                self.peak_mb = rss
        else:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.peak_mb = peak_bytes / (1024.0 * 1024.0)


# =============================================================================
# 1. Diebold-Mariano Significance Tests
# =============================================================================


def _two_sided_p(stat: float, df: int) -> Tuple[float, str]:
    """Two-sided p-value from Student's t(df), falling back to standard normal."""
    abs_s = abs(stat)
    if HAS_SCIPY and df > 0:
        return float(2.0 * scipy_stats.t.sf(abs_s, df=df)), "student_t"
    return float(math.erfc(abs_s / math.sqrt(2.0))), "normal_fallback"


def _autocov_hac(
    d: np.ndarray,
    lag: int,
    group_ids: Optional[np.ndarray] = None,
) -> float:
    """Newey-West / HAC long-run variance with Bartlett kernel (lag = h - 1).

    When group_ids (e.g. household_id) are provided and sorted, autocovariances
    at lag k >= 1 exclude pairs that cross a group boundary.
    """
    n = len(d)
    u = d - float(np.mean(d))
    gamma_0 = float(np.dot(u, u) / n)
    if lag <= 0:
        return max(0.0, gamma_0)

    lrv = gamma_0
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - (k / (lag + 1.0))
        if group_ids is not None:
            same = group_ids[k:] == group_ids[:-k]
            if np.any(same):
                gamma_k = float(np.dot(u[k:][same], u[:-k][same]) / n)
            else:
                gamma_k = 0.0
        else:
            gamma_k = float(np.dot(u[k:], u[:-k]) / n)
        lrv += 2.0 * weight * gamma_k
    return max(0.0, lrv)


def compute_dm_test(
    actual: np.ndarray,
    pred_proposed: np.ndarray,
    pred_baseline: np.ndarray,
    horizon: int,
    loss_type: str,
    group_ids: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute DM + HLN statistic comparing baseline loss minus proposed loss.

    Positive dm_stat / hln_stat means proposed has LOWER loss than baseline.
    """
    e_base = actual - pred_baseline
    e_prop = actual - pred_proposed
    if loss_type == "SE":
        l_base = e_base * e_base
        l_prop = e_prop * e_prop
    elif loss_type == "AE":
        l_base = np.abs(e_base)
        l_prop = np.abs(e_prop)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    d = l_base - l_prop
    n = len(d)
    lag = max(0, int(horizon) - 1)
    d_mean = float(np.mean(d))
    base_mean = float(np.mean(l_base))
    prop_mean = float(np.mean(l_prop))
    pct_red = (base_mean - prop_mean) / base_mean * 100.0 if base_mean > 0 else 0.0

    if n < 2:
        return {
            "n_obs": n,
            "hac_lag": lag,
            "baseline_mean_loss": base_mean,
            "proposed_mean_loss": prop_mean,
            "loss_diff_mean": d_mean,
            "pct_reduction": pct_red,
            "hac_variance": float("nan"),
            "dm_stat": float("nan"),
            "hln_stat": float("nan"),
            "p_value": float("nan"),
            "dist_used": "none",
            "significant_05": False,
            "significant_01": False,
            "proposed_better": bool(d_mean > 0),
            "note": "insufficient_obs",
        }

    lrv = _autocov_hac(d, lag=lag, group_ids=group_ids)
    if lrv <= 1e-18:
        note = "identical_loss" if abs(d_mean) <= 1e-15 else "degenerate_variance"
        return {
            "n_obs": n,
            "hac_lag": lag,
            "baseline_mean_loss": base_mean,
            "proposed_mean_loss": prop_mean,
            "loss_diff_mean": d_mean,
            "pct_reduction": pct_red,
            "hac_variance": lrv,
            "dm_stat": 0.0,
            "hln_stat": 0.0,
            "p_value": 1.0,
            "dist_used": "degenerate",
            "significant_05": False,
            "significant_01": False,
            "proposed_better": bool(d_mean > 0),
            "note": note,
        }

    dm_stat = d_mean / math.sqrt(lrv / n)
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    h_eff = max(1, int(horizon))
    hln_factor = (n + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / n) / n
    if hln_factor > 0.0:
        hln_stat = math.sqrt(hln_factor) * dm_stat
        note = ""
    else:
        hln_stat = dm_stat
        note = "hln_factor_nonpositive"

    p_val, dist_used = _two_sided_p(hln_stat, df=n - 1)
    return {
        "n_obs": n,
        "hac_lag": lag,
        "baseline_mean_loss": base_mean,
        "proposed_mean_loss": prop_mean,
        "loss_diff_mean": d_mean,
        "pct_reduction": pct_red,
        "hac_variance": lrv,
        "dm_stat": dm_stat,
        "hln_stat": hln_stat,
        "p_value": p_val,
        "dist_used": dist_used,
        "significant_05": bool(p_val < 0.05),
        "significant_01": bool(p_val < 0.01),
        "proposed_better": bool(d_mean > 0),
        "note": note,
    }


def _detect_persist_col(columns: Iterable[str]) -> Optional[str]:
    cols = set(columns)
    for c in ("pred_persist_t", "pred_persist"):
        if c in cols:
            return c
    return None


def _autocov_hac_grid(d_series: np.ndarray, lag: int) -> float:
    """Newey-West / HAC Bartlett variance on a uniformly spaced grid with optional NaNs.

    Uses divisor n_valid (number of non-NaN timestamps) for consistent scaling.
    """
    valid = np.isfinite(d_series)
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return 0.0
    mean_d = float(np.nanmean(d_series))
    u = np.where(valid, d_series - mean_d, 0.0)
    gamma_0 = float(np.dot(u, u) / n_valid)
    if lag <= 0:
        return max(0.0, gamma_0)
    lrv = gamma_0
    n_grid = len(d_series)
    for k in range(1, min(lag, n_grid - 1) + 1):
        weight = 1.0 - (k / (lag + 1.0))
        gamma_k = float(np.dot(u[k:], u[:-k]) / n_valid)
        lrv += 2.0 * weight * gamma_k
    return max(0.0, lrv)


def compute_panel_dm_test(
    df: pd.DataFrame,
    proposed_col: str,
    base_col: str,
    horizon: int,
    loss_type: str,
    lag: int,
    lag_spec: str,
) -> Dict[str, object]:
    """Valid cross-sectional panel DM+HLN test over timestamp-averaged loss diffs.

    d_bar_t = (1 / N_t) * sum_i [L(y_{i,t} - yhat_base_{i,t}) - L(y_{i,t} - yhat_prop_{i,t})]
    Aligned onto a uniform 30-min UTC grid so HAC lag k is strictly k * 30 min.
    """
    e_base = df["actual_kwh"].to_numpy(dtype=np.float64) - df[base_col].to_numpy(dtype=np.float64)
    e_prop = df["actual_kwh"].to_numpy(dtype=np.float64) - df[proposed_col].to_numpy(dtype=np.float64)
    if loss_type == "SE":
        l_base = e_base * e_base
        l_prop = e_prop * e_prop
    elif loss_type == "AE":
        l_base = np.abs(e_base)
        l_prop = np.abs(e_prop)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    tmp = pd.DataFrame(
        {
            "timestamp": df["timestamp"].to_numpy(),
            "l_base": l_base,
            "l_prop": l_prop,
            "d": l_base - l_prop,
        }
    )
    grouped = tmp.groupby("timestamp", sort=True).agg(
        d_bar=("d", "mean"),
        l_base_bar=("l_base", "mean"),
        l_prop_bar=("l_prop", "mean"),
        n_hh=("d", "size"),
    )
    n_ts = len(grouped)
    n_obs = len(tmp)
    mean_hh = float(grouped["n_hh"].mean()) if n_ts > 0 else 0.0
    base_mean = float(np.mean(l_base))
    prop_mean = float(np.mean(l_prop))
    pct_red = (base_mean - prop_mean) / base_mean * 100.0 if base_mean > 0 else 0.0

    if n_ts < 2:
        return {
            "horizon": horizon,
            "proposed": proposed_col,
            "baseline": base_col,
            "loss_type": loss_type,
            "lag_spec": lag_spec,
            "hac_lag": lag,
            "n_timestamps": n_ts,
            "n_grid_slots": n_ts,
            "pct_gap_timestamps": 0.0,
            "n_total_obs": n_obs,
            "mean_n_hh_per_ts": mean_hh,
            "baseline_mean_loss": base_mean,
            "proposed_mean_loss": prop_mean,
            "loss_diff_mean": float(grouped["d_bar"].mean()) if n_ts > 0 else 0.0,
            "pct_reduction": pct_red,
            "hac_variance": float("nan"),
            "dm_stat": float("nan"),
            "hln_stat": float("nan"),
            "p_value": float("nan"),
            "p_value_dm": float("nan"),
            "dist_used": "none",
            "significant_05": False,
            "significant_01": False,
            "proposed_better": False,
            "note": "insufficient_timestamps",
        }

    t_min = grouped.index.min()
    t_max = grouped.index.max()
    full_grid = pd.date_range(t_min, t_max, freq="30min", tz="UTC")
    aligned = grouped["d_bar"].reindex(full_grid).to_numpy(dtype=np.float64)
    n_grid = len(full_grid)
    pct_gap = (1.0 - n_ts / n_grid) * 100.0 if n_grid > 0 else 0.0

    d_mean = float(np.nanmean(aligned))
    lrv = _autocov_hac_grid(aligned, lag=lag)
    if lrv <= 1e-18:
        note = "identical_loss" if abs(d_mean) <= 1e-15 else "degenerate_variance"
        return {
            "horizon": horizon,
            "proposed": proposed_col,
            "baseline": base_col,
            "loss_type": loss_type,
            "lag_spec": lag_spec,
            "hac_lag": lag,
            "n_timestamps": n_ts,
            "n_grid_slots": n_grid,
            "pct_gap_timestamps": pct_gap,
            "n_total_obs": n_obs,
            "mean_n_hh_per_ts": mean_hh,
            "baseline_mean_loss": base_mean,
            "proposed_mean_loss": prop_mean,
            "loss_diff_mean": d_mean,
            "pct_reduction": pct_red,
            "hac_variance": lrv,
            "dm_stat": 0.0,
            "hln_stat": 0.0,
            "p_value": 1.0,
            "p_value_dm": 1.0,
            "dist_used": "degenerate",
            "significant_05": False,
            "significant_01": False,
            "proposed_better": bool(d_mean > 0),
            "note": note,
        }

    dm_stat = d_mean / math.sqrt(lrv / n_ts)
    h_eff = max(1, int(horizon))
    hln_factor = (n_ts + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / n_ts) / n_ts
    if hln_factor > 0.0:
        hln_stat = math.sqrt(hln_factor) * dm_stat
        note = ""
    else:
        hln_stat = dm_stat
        note = "hln_factor_nonpositive"

    p_hln, dist_used = _two_sided_p(hln_stat, df=n_ts - 1)
    p_dm, _ = _two_sided_p(dm_stat, df=n_ts - 1)
    return {
        "horizon": horizon,
        "proposed": proposed_col,
        "baseline": base_col,
        "loss_type": loss_type,
        "lag_spec": lag_spec,
        "hac_lag": lag,
        "n_timestamps": n_ts,
        "n_grid_slots": n_grid,
        "pct_gap_timestamps": pct_gap,
        "n_total_obs": n_obs,
        "mean_n_hh_per_ts": mean_hh,
        "baseline_mean_loss": base_mean,
        "proposed_mean_loss": prop_mean,
        "loss_diff_mean": d_mean,
        "pct_reduction": pct_red,
        "hac_variance": lrv,
        "dm_stat": dm_stat,
        "hln_stat": hln_stat,
        "p_value": p_hln,
        "p_value_dm": p_dm,
        "dist_used": dist_used,
        "significant_05": bool(p_hln < 0.05),
        "significant_01": bool(p_hln < 0.01),
        "proposed_better": bool(d_mean > 0),
        "note": note,
    }


def _compute_hh_wilcoxon_for_horizon(
    horizon: int,
    input_dir: Path,
    res_df: Optional[pd.DataFrame],
) -> List[Dict[str, object]]:
    """Compute per-household win rate and two-sided Wilcoxon signed-rank test."""
    hh_path = input_dir / f"household_rmse_h{horizon}.csv"
    if hh_path.is_file():
        hdf = pd.read_csv(hh_path, low_memory=False)
        source = "household_rmse_csv"
    elif res_df is not None and "household_id" in res_df.columns:
        source = "residuals_csv"
        persist_col = _detect_persist_col(res_df.columns)
        model_map = {}
        if persist_col:
            model_map[persist_col] = "rmse_persist_t" if persist_col == "pred_persist_t" else "rmse_persist"
        for src_col, dst_col in [
            ("pred_lr", "rmse_lr"),
            ("pred_rf", "rmse_rf"),
            ("pred_gbt", "rmse_gbt"),
            ("pred_equal", "rmse_equal"),
            ("pred_global_nnls", "rmse_global_nnls"),
            ("pred_regime_nnls", "rmse_regime_nnls"),
        ]:
            if src_col in res_df.columns:
                model_map[src_col] = dst_col
        if "pred_regime_nnls" not in model_map:
            return []
        agg_parts = []
        actual = pd.to_numeric(res_df["actual_kwh"], errors="coerce")
        for src_col, dst_col in model_map.items():
            pred = pd.to_numeric(res_df[src_col], errors="coerce")
            se = (actual - pred) ** 2
            agg_parts.append(se.rename(dst_col))
        tmp = pd.concat([res_df["household_id"], *agg_parts], axis=1)
        hdf = tmp.groupby("household_id", observed=True).mean().apply(np.sqrt).reset_index()
    else:
        return []

    prop_col = "rmse_regime_nnls"
    if prop_col not in hdf.columns:
        return []

    base_candidates = [
        "rmse_persist_t",
        "rmse_persist",
        "rmse_lr",
        "rmse_rf",
        "rmse_gbt",
        "rmse_equal",
        "rmse_global_nnls",
    ]
    out_rows: List[Dict[str, object]] = []
    for base_col in base_candidates:
        if base_col not in hdf.columns:
            continue
        sub = hdf[[base_col, prop_col]].copy()
        sub[base_col] = pd.to_numeric(sub[base_col], errors="coerce")
        sub[prop_col] = pd.to_numeric(sub[prop_col], errors="coerce")
        sub = sub.dropna()
        if len(sub) == 0:
            continue
        base_vals = sub[base_col].to_numpy(dtype=np.float64)
        prop_vals = sub[prop_col].to_numpy(dtype=np.float64)
        diff = base_vals - prop_vals  # positive => proposed has LOWER RMSE
        n_hh = len(diff)
        n_wins = int(np.sum(diff > 0.0))
        n_ties = int(np.sum(diff == 0.0))
        n_losses = int(np.sum(diff < 0.0))
        win_rate_pct = 100.0 * n_wins / n_hh

        if HAS_SCIPY and np.any(diff != 0.0):
            try:
                stat, p_val = scipy_stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                w_stat, w_p = float(stat), float(p_val)
            except Exception:
                w_stat, w_p = float("nan"), float("nan")
        else:
            w_stat, w_p = 0.0, 1.0

        out_rows.append(
            {
                "horizon": horizon,
                "source": source,
                "proposed": prop_col,
                "baseline": base_col,
                "n_households": n_hh,
                "n_wins": n_wins,
                "n_ties": n_ties,
                "n_losses": n_losses,
                "win_rate_pct": win_rate_pct,
                "mean_base_rmse": float(np.mean(base_vals)),
                "mean_prop_rmse": float(np.mean(prop_vals)),
                "mean_rmse_diff": float(np.mean(diff)),
                "median_rmse_diff": float(np.median(diff)),
                "wilcoxon_stat": w_stat,
                "p_value": w_p,
                "significant_05": bool(np.isfinite(w_p) and w_p < 0.05),
                "significant_01": bool(np.isfinite(w_p) and w_p < 0.01),
            }
        )
    return out_rows


def _find_residual_files(input_dir: Path) -> List[Tuple[int, Path]]:
    pattern = re.compile(r"^residuals_h(\d+)\.csv$")
    matched: List[Tuple[int, Path]] = []
    for p in input_dir.glob("residuals_h*.csv"):
        m = pattern.match(p.name)
        if m:
            matched.append((int(m.group(1)), p))
    matched.sort(key=lambda x: x[0])
    return matched


def run_diebold_mariano(input_dir: Path, results_dir: Path) -> List[Path]:
    """Run pooled DM, cross-sectional panel DM (lag h-1 & max(h-1,48)), and household Wilcoxon."""
    log("=== Benchmark 1: Diebold-Mariano (Pooled + Panel HAC) & Household Wilcoxon ===")
    matched = _find_residual_files(input_dir)
    if not matched:
        log(f"Skipping DM tests: no residuals_h*.csv files found in {input_dir}.")
        return []

    proposed_col = "pred_regime_nnls"
    pooled_rows: List[Dict[str, object]] = []
    panel_rows: List[Dict[str, object]] = []
    wilcoxon_rows: List[Dict[str, object]] = []

    for h, path in matched:
        df = pd.read_csv(path, low_memory=False)
        if "actual_kwh" not in df.columns or proposed_col not in df.columns:
            log(f"  Skipping {path.name}: missing actual_kwh or {proposed_col}.")
            continue

        has_panel = "household_id" in df.columns and "timestamp" in df.columns
        if has_panel:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            df = df.dropna(subset=["timestamp"])
            df = df.sort_values(["household_id", "timestamp"], kind="mergesort")

        persist_col = _detect_persist_col(df.columns)
        baselines = ([persist_col] if persist_col else []) + [
            "pred_lr",
            "pred_rf",
            "pred_gbt",
            "pred_equal",
            "pred_global_nnls",
        ]
        available_bases = [c for c in baselines if c in df.columns]

        for base_col in available_bases:
            cols = ["actual_kwh", proposed_col, base_col] + (["household_id", "timestamp"] if has_panel else [])
            sub = df[cols].copy()
            sub["actual_kwh"] = pd.to_numeric(sub["actual_kwh"], errors="coerce")
            sub[proposed_col] = pd.to_numeric(sub[proposed_col], errors="coerce")
            sub[base_col] = pd.to_numeric(sub[base_col], errors="coerce")
            sub = sub.dropna(subset=["actual_kwh", proposed_col, base_col])
            finite_mask = (
                np.isfinite(sub["actual_kwh"].to_numpy())
                & np.isfinite(sub[proposed_col].to_numpy())
                & np.isfinite(sub[base_col].to_numpy())
            )
            sub = sub[finite_mask]

            actual = sub["actual_kwh"].to_numpy(dtype=np.float64)
            prop = sub[proposed_col].to_numpy(dtype=np.float64)
            base = sub[base_col].to_numpy(dtype=np.float64)
            gids = sub["household_id"].to_numpy() if has_panel else None

            for loss_type in ("SE", "AE"):
                res = compute_dm_test(
                    actual=actual,
                    pred_proposed=prop,
                    pred_baseline=base,
                    horizon=h,
                    loss_type=loss_type,
                    group_ids=gids,
                )
                pooled_rows.append(
                    {
                        "horizon": h,
                        "proposed": proposed_col,
                        "baseline": base_col,
                        "loss_type": loss_type,
                        **res,
                    }
                )
                if has_panel:
                    lag_specs = [("h_minus_1", max(0, h - 1))]
                    robust_lag = max(h - 1, 48)
                    if robust_lag != max(0, h - 1):
                        lag_specs.append(("max_h_minus_1_48", robust_lag))
                    else:
                        lag_specs.append(("max_h_minus_1_48", robust_lag))
                    for spec_name, lag_val in lag_specs:
                        panel_rows.append(
                            compute_panel_dm_test(
                                df=sub,
                                proposed_col=proposed_col,
                                base_col=base_col,
                                horizon=h,
                                loss_type=loss_type,
                                lag=lag_val,
                                lag_spec=spec_name,
                            )
                        )

        wilcoxon_rows.extend(_compute_hh_wilcoxon_for_horizon(horizon=h, input_dir=input_dir, res_df=df))
        log(f"  Processed {path.name} ({len(df):,} rows, {len(available_bases)} baselines).")

    # Also check any standalone household_rmse_h*.csv not matched via residuals
    matched_hs = {h for h, _ in matched}
    for hp in sorted(input_dir.glob("household_rmse_h*.csv")):
        m = re.match(r"^household_rmse_h(\d+)\.csv$", hp.name)
        if m and int(m.group(1)) not in matched_hs:
            wilcoxon_rows.extend(_compute_hh_wilcoxon_for_horizon(int(m.group(1)), input_dir=input_dir, res_df=None))

    written: List[Path] = []
    if pooled_rows:
        out_p = results_dir / "diebold_mariano.csv"
        pd.DataFrame(pooled_rows).to_csv(out_p, index=False)
        log(f"Saved {len(pooled_rows)} pooled DM rows -> {out_p}")
        written.append(out_p)
    if panel_rows:
        out_panel = results_dir / "diebold_mariano_panel.csv"
        pd.DataFrame(panel_rows).to_csv(out_panel, index=False)
        log(f"Saved {len(panel_rows)} panel DM rows -> {out_panel}")
        written.append(out_panel)
    if wilcoxon_rows:
        out_w = results_dir / "household_wilcoxon.csv"
        pd.DataFrame(wilcoxon_rows).to_csv(out_w, index=False)
        log(f"Saved {len(wilcoxon_rows)} household Wilcoxon rows -> {out_w}")
        written.append(out_w)
    return written


# =============================================================================
# 1b. Adaptive Conformal Inference (ACI) & Rolling 14-day Conformal
# =============================================================================


def _interval_metrics(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float,
    y_range: float,
) -> Dict[str, float]:
    width = hi - lo
    covered = (y >= lo) & (y <= hi)
    below = y < lo
    above = y > hi
    winkler = width + (2.0 / alpha) * np.where(below, lo - y, 0.0) + (2.0 / alpha) * np.where(above, y - hi, 0.0)
    avg_w = float(np.mean(width))
    return {
        "picp": float(np.mean(covered) * 100.0),
        "avg_width": avg_w,
        "pinaw": float(avg_w / y_range * 100.0) if y_range > 0 else float("nan"),
        "winkler": float(np.mean(winkler)),
    }


def _conformal_quantile_from_sorted(sorted_arr: np.ndarray, alpha_t: float) -> float:
    n = len(sorted_arr)
    if n == 0:
        return 0.0
    if alpha_t <= 0.0:
        return float(sorted_arr[-1] * 1.5)
    if alpha_t >= 1.0:
        return 0.0
    q_level = ((n + 1.0) * (1.0 - alpha_t)) / n
    if q_level >= 1.0:
        return float(sorted_arr[-1] * 1.5)
    idx = int(math.ceil(q_level * n)) - 1
    idx = max(0, min(n - 1, idx))
    return float(sorted_arr[idx])


def _run_online_conformal_for_alpha(
    ts_groups: List[Tuple[pd.Timestamp, np.ndarray, np.ndarray]],
    alpha: float,
    gamma: Optional[float],
    horizon: int,
    rolling_slots: int = 672,
    warmup_slots: int = 336,
    resort_every: int = 12,
    y_range: float = 1.0,
) -> Dict[str, object]:
    """Run strictly causal trailing 14d rolling conformal (gamma=None) or Gibbs & Candès ACI.

    Feedback delay = horizon slots (outcome of forecast issued at t' is only observed at t' + h).
    """
    from collections import deque

    n_ts = len(ts_groups)
    warmup = min(warmup_slots, max(24, n_ts // 5))
    delay = max(1, horizon)

    buf: deque = deque(maxlen=rolling_slots)
    alpha_t = alpha
    sorted_cache: Optional[np.ndarray] = None
    last_sort_t = -999999

    eval_ys: List[np.ndarray] = []
    eval_los: List[np.ndarray] = []
    eval_his: List[np.ndarray] = []
    alpha_hist: List[float] = []

    # Queue of issued predictions awaiting realized feedback after `delay` slots
    pending: deque = deque()  # entries: (release_t, y_arr, yhat_arr, lo_arr, hi_arr)

    for t in range(n_ts):
        # Release any matured outcomes whose target timestamp <= current issue time
        buf_changed = False
        while pending and pending[0][0] <= t:
            _, py, pyhat, plo, phi = pending.popleft()
            buf.append(np.abs(py - pyhat))
            buf_changed = True
            if gamma is not None:
                err_t = float(np.mean((py < plo) | (py > phi)))
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.0, 1.0))

        _, y_cur, yhat_cur = ts_groups[t]
        if buf_changed and (sorted_cache is None or (t - last_sort_t) >= resort_every):
            sorted_cache = np.sort(np.concatenate(list(buf)))
            last_sort_t = t

        if sorted_cache is not None and len(sorted_cache) > 0:
            q_t = _conformal_quantile_from_sorted(sorted_cache, alpha_t if gamma is not None else alpha)
        else:
            q_t = 0.0

        lo_cur = np.maximum(0.0, yhat_cur - q_t)
        hi_cur = yhat_cur + q_t
        pending.append((t + delay, y_cur, yhat_cur, lo_cur, hi_cur))

        if t >= warmup:
            eval_ys.append(y_cur)
            eval_los.append(lo_cur)
            eval_his.append(hi_cur)
            alpha_hist.append(alpha_t if gamma is not None else alpha)

    if not eval_ys:
        return {
            "n_obs": 0,
            "n_eval_timestamps": 0,
            "picp": float("nan"),
            "avg_width": float("nan"),
            "pinaw": float("nan"),
            "winkler": float("nan"),
            "mean_alpha_t": float("nan"),
            "warmup_slots": warmup,
            "feedback_delay_slots": delay,
        }

    all_y = np.concatenate(eval_ys)
    all_lo = np.concatenate(eval_los)
    all_hi = np.concatenate(eval_his)
    metrics = _interval_metrics(all_y, all_lo, all_hi, alpha=alpha, y_range=y_range)
    return {
        "n_obs": int(len(all_y)),
        "n_eval_timestamps": int(len(eval_ys)),
        **metrics,
        "mean_alpha_t": float(np.mean(alpha_hist)),
        "warmup_slots": warmup,
        "feedback_delay_slots": delay,
    }


def run_conformal_aci(input_dir: Path, results_dir: Path) -> Optional[Path]:
    """Compare Static Split Conformal vs Rolling 14d vs Gibbs & Candès ACI (90% & 95%)."""
    log("=== Benchmark 1b: Adaptive Conformal Inference (ACI) & Rolling 14d ===")
    matched = _find_residual_files(input_dir)
    if not matched:
        log(f"Skipping ACI benchmark: no residuals_h*.csv files found in {input_dir}.")
        return None

    rows: List[Dict[str, object]] = []
    for h, path in matched:
        df = pd.read_csv(path, low_memory=False)
        req = {"timestamp", "actual_kwh", "pred_regime_nnls"}
        if not req.issubset(df.columns):
            log(f"  Skipping {path.name}: missing {req - set(df.columns)}.")
            continue

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["actual_kwh"] = pd.to_numeric(df["actual_kwh"], errors="coerce")
        df["pred_regime_nnls"] = pd.to_numeric(df["pred_regime_nnls"], errors="coerce")
        df = df.dropna(subset=["timestamp", "actual_kwh", "pred_regime_nnls"])
        df = df.sort_values(["timestamp"] + (["household_id"] if "household_id" in df.columns else []), kind="mergesort")

        y_all = df["actual_kwh"].to_numpy(dtype=np.float64)
        y_range = float(np.max(y_all) - np.min(y_all)) if len(y_all) > 1 else 1.0

        ts_groups: List[Tuple[pd.Timestamp, np.ndarray, np.ndarray]] = []
        for ts, grp in df.groupby("timestamp", sort=True):
            ts_groups.append(
                (
                    ts,
                    grp["actual_kwh"].to_numpy(dtype=np.float64),
                    grp["pred_regime_nnls"].to_numpy(dtype=np.float64),
                )
            )
        n_ts = len(ts_groups)
        warmup = min(336, max(24, n_ts // 5))
        eval_ts_set = {ts for ts, _, _ in ts_groups[warmup:]}
        df_eval = df[df["timestamp"].isin(eval_ts_set)]

        for alpha in (0.10, 0.05):
            pct_label = int(round((1.0 - alpha) * 100))
            lo_col = f"lower_{pct_label}"
            hi_col = f"upper_{pct_label}"
            glo_col = f"g_lower_{pct_label}"
            ghi_col = f"g_upper_{pct_label}"

            if lo_col in df_eval.columns and hi_col in df_eval.columns and len(df_eval) > 0:
                sub = df_eval[["actual_kwh", lo_col, hi_col]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sub) > 0:
                    m = _interval_metrics(
                        sub["actual_kwh"].to_numpy(dtype=np.float64),
                        sub[lo_col].to_numpy(dtype=np.float64),
                        sub[hi_col].to_numpy(dtype=np.float64),
                        alpha=alpha,
                        y_range=y_range,
                    )
                    rows.append(
                        {
                            "horizon": h,
                            "method": "Static_Regime_Split_Conformal",
                            "nominal_coverage": 1.0 - alpha,
                            "alpha": alpha,
                            "gamma": 0.0,
                            "n_timestamps_total": n_ts,
                            "n_eval_timestamps": len(eval_ts_set),
                            "warmup_slots": warmup,
                            "feedback_delay_slots": 0,
                            "n_obs": len(sub),
                            **m,
                            "mean_alpha_t": alpha,
                            "y_range": y_range,
                        }
                    )
            if glo_col in df_eval.columns and ghi_col in df_eval.columns and len(df_eval) > 0:
                sub = df_eval[["actual_kwh", glo_col, ghi_col]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sub) > 0:
                    m = _interval_metrics(
                        sub["actual_kwh"].to_numpy(dtype=np.float64),
                        sub[glo_col].to_numpy(dtype=np.float64),
                        sub[ghi_col].to_numpy(dtype=np.float64),
                        alpha=alpha,
                        y_range=y_range,
                    )
                    rows.append(
                        {
                            "horizon": h,
                            "method": "Static_Global_Split_Conformal",
                            "nominal_coverage": 1.0 - alpha,
                            "alpha": alpha,
                            "gamma": 0.0,
                            "n_timestamps_total": n_ts,
                            "n_eval_timestamps": len(eval_ts_set),
                            "warmup_slots": warmup,
                            "feedback_delay_slots": 0,
                            "n_obs": len(sub),
                            **m,
                            "mean_alpha_t": alpha,
                            "y_range": y_range,
                        }
                    )

            # Rolling 14-day (672-slot) trailing split conformal
            roll_res = _run_online_conformal_for_alpha(
                ts_groups=ts_groups, alpha=alpha, gamma=None, horizon=h, y_range=y_range
            )
            rows.append(
                {
                    "horizon": h,
                    "method": "Rolling_14d_Conformal",
                    "nominal_coverage": 1.0 - alpha,
                    "alpha": alpha,
                    "gamma": 0.0,
                    "n_timestamps_total": n_ts,
                    **roll_res,
                    "y_range": y_range,
                }
            )

            # Gibbs & Candès (NeurIPS 2021) ACI for gamma in {0.005, 0.01, 0.02}
            for gamma in (0.005, 0.01, 0.02):
                aci_res = _run_online_conformal_for_alpha(
                    ts_groups=ts_groups, alpha=alpha, gamma=gamma, horizon=h, y_range=y_range
                )
                rows.append(
                    {
                        "horizon": h,
                        "method": f"ACI_gamma_{gamma:g}",
                        "nominal_coverage": 1.0 - alpha,
                        "alpha": alpha,
                        "gamma": gamma,
                        "n_timestamps_total": n_ts,
                        **aci_res,
                        "y_range": y_range,
                    }
                )
        log(f"  ACI h={h}: processed {n_ts:,} timestamps (eval={len(eval_ts_set):,}).")

    if not rows:
        log("Skipping ACI CSV output: no rows generated.")
        return None
    out_path = results_dir / "conformal_aci.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    log(f"Saved {len(rows)} ACI/rolling conformal rows -> {out_path}")
    return out_path


# =============================================================================
# 1c. WAPE, sMAPE, and Forecast Skill Score Summary
# =============================================================================


def run_wape_skill_summary(input_dir: Path, results_dir: Path) -> Optional[Path]:
    """Compute WAPE, sMAPE, RMSE, MAE, R2, and Forecast Skill Score vs persistence."""
    log("=== Benchmark 1c: WAPE / sMAPE / Forecast Skill Score ===")
    matched = _find_residual_files(input_dir)
    if not matched:
        log(f"Skipping WAPE/skill summary: no residuals_h*.csv files found in {input_dir}.")
        return None

    rows: List[Dict[str, object]] = []
    for h, path in matched:
        df = pd.read_csv(path, low_memory=False)
        persist_col = _detect_persist_col(df.columns)
        if "actual_kwh" not in df.columns or persist_col is None:
            log(f"  Skipping {path.name}: missing actual_kwh or persistence column.")
            continue

        model_cols = [persist_col] + [
            c
            for c in ("pred_lr", "pred_rf", "pred_gbt", "pred_equal", "pred_global_nnls", "pred_regime_nnls")
            if c in df.columns
        ]
        y = pd.to_numeric(df["actual_kwh"], errors="coerce").to_numpy(dtype=np.float64)
        p_arr = pd.to_numeric(df[persist_col], errors="coerce").to_numpy(dtype=np.float64)
        p_mask = np.isfinite(y) & np.isfinite(p_arr)
        rmse_persist = float(np.sqrt(np.mean((y[p_mask] - p_arr[p_mask]) ** 2))) if np.any(p_mask) else float("nan")

        for mcol in model_cols:
            yhat = pd.to_numeric(df[mcol], errors="coerce").to_numpy(dtype=np.float64)
            mask = np.isfinite(y) & np.isfinite(yhat)
            ym, pm = y[mask], yhat[mask]
            err = ym - pm
            abs_err = np.abs(err)
            rmse = float(np.sqrt(np.mean(err * err)))
            mae = float(np.mean(abs_err))
            ss_tot = float(np.sum((ym - np.mean(ym)) ** 2))
            r2 = float(1.0 - np.sum(err * err) / ss_tot) if ss_tot > 0 else float("nan")
            sum_abs_y = float(np.sum(np.abs(ym)))
            wape = float(np.sum(abs_err) / sum_abs_y * 100.0) if sum_abs_y > 0 else float("nan")
            denom = np.abs(ym) + np.abs(pm)
            smape_mask = denom > 1e-6
            smape = float(np.mean(2.0 * abs_err[smape_mask] / denom[smape_mask]) * 100.0) if np.any(smape_mask) else float("nan")
            skill = float(1.0 - rmse / rmse_persist) if (np.isfinite(rmse_persist) and rmse_persist > 0) else float("nan")
            rows.append(
                {
                    "horizon": h,
                    "model": mcol,
                    "persist_baseline": persist_col,
                    "n_obs": int(len(ym)),
                    "rmse": rmse,
                    "mae": mae,
                    "r2": r2,
                    "wape": wape,
                    "smape": smape,
                    "skill_vs_persist": skill,
                }
            )
        log(f"  WAPE/Skill h={h}: {len(model_cols)} models evaluated (persist={persist_col}, RMSE={rmse_persist:.4f}).")

    if not rows:
        return None
    out_path = results_dir / "wape_skill_summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    log(f"Saved {len(rows)} WAPE/skill rows -> {out_path}")
    return out_path


# =============================================================================
# 2. Synthetic Fault-Injection Anomaly Benchmark
# =============================================================================


def _causal_rolling_mad_and_score(
    full_values: np.ndarray,
    test_start_idx: int,
    window: int = 336,
    min_periods: int = 48,
    mad_floor: float = 1e-3,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling modified z-score over past `window` slots.

    Computes median and MAD strictly on full_values[max(0, t-window) : t]
    for every index t in [test_start_idx, len(full_values)).
    Returns (abs_z, flags_mad) aligned to test_start_idx..end.
    """
    n_total = len(full_values)
    n_test = n_total - test_start_idx
    abs_z = np.zeros(n_test, dtype=np.float64)

    # First handle positions where t < window (warm-up prefix with >= min_periods)
    pos = test_start_idx
    while pos < n_total and pos < window:
        if pos >= min_periods:
            past = full_values[:pos]
            med = float(np.median(past))
            mad = float(np.median(np.abs(past - med)))
            denom = max(mad, mad_floor)
            abs_z[pos - test_start_idx] = 0.6745 * abs(full_values[pos] - med) / denom
        pos += 1

    # Vectorized chunked sliding window for all positions with full `window` history
    if pos < n_total:
        # Build view over [pos - window : n_total - 1] so row i is window ending at (pos - 1 + i)
        win_src = full_values[pos - window : n_total - 1]
        if len(win_src) >= window:
            windows = np.lib.stride_tricks.sliding_window_view(win_src, window)
            targets = full_values[pos:n_total]
            n_full = len(targets)
            for start in range(0, n_full, chunk_size):
                end = min(start + chunk_size, n_full)
                w_chunk = windows[start:end]
                med = np.median(w_chunk, axis=1)
                mad = np.median(np.abs(w_chunk - med[:, None]), axis=1)
                denom = np.maximum(mad, mad_floor)
                z_chunk = 0.6745 * np.abs(targets[start:end] - med) / denom
                abs_z[pos - test_start_idx + start : pos - test_start_idx + end] = z_chunk

    return abs_z, (abs_z > 3.5)


def _causal_flatline_run_length(full_values: np.ndarray, test_start_idx: int, tol: float = 1e-9) -> np.ndarray:
    """Strictly causal consecutive equal-value run length ending at each test slot."""
    n_total = len(full_values)
    n_test = n_total - test_start_idx
    if n_test <= 0:
        return np.zeros(0, dtype=np.int32)

    # Walk backward at most up to start of full_values so runs crossing train/val->test count accurately
    run = 1
    if test_start_idx > 0:
        ref = full_values[test_start_idx - 1]
        j = test_start_idx - 2
        while j >= 0 and abs(full_values[j] - ref) <= tol:
            run += 1
            j -= 1
    out = np.empty(n_test, dtype=np.int32)
    prev = full_values[test_start_idx - 1] if test_start_idx > 0 else np.nan
    for i in range(n_test):
        val = full_values[test_start_idx + i]
        if i == 0 and test_start_idx == 0:
            run = 1
        elif abs(val - prev) <= tol:
            run += 1
        else:
            run = 1
        out[i] = run
        prev = val
    return out


def _inject_faults_for_household(
    test_vals: np.ndarray,
    fault_type: str,
    rate: float,
    hh_iqr: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject synthetic ground-truth faults on a household's test array.

    Returns (faulted_values, is_fault_bool_mask).
    """
    y = test_vals.copy()
    n = len(y)
    mask = np.zeros(n, dtype=bool)
    target_count = int(round(n * rate))
    if n < 24 or target_count <= 0:
        return y, mask

    def inject_spikes(budget: int) -> None:
        if budget <= 0:
            return
        candidates = np.where((~mask) & (y < 4.5))[0]
        if len(candidates) == 0:
            return
        k = min(budget, len(candidates))
        chosen = rng.choice(candidates, size=k, replace=False)
        delta_iqr = 3.0 * max(hh_iqr, 0.1)
        delta_rand = rng.uniform(1.5, 3.5, size=k)
        delta = np.maximum(delta_iqr, delta_rand)
        y[chosen] = np.minimum(4.95, y[chosen] + delta)
        mask[chosen] = True

    def inject_dropouts(budget: int) -> None:
        injected = 0
        attempts = 0
        max_attempts = max(200, budget * 10)
        while injected < budget and attempts < max_attempts:
            attempts += 1
            dur = int(rng.integers(1, 4))  # 1 to 3 consecutive slots
            if injected + dur > budget:
                dur = budget - injected
            start = int(rng.integers(0, n - dur + 1))
            sl = slice(start, start + dur)
            if np.any(mask[sl]):
                continue
            if float(np.min(y[sl])) <= 0.02:
                continue
            y[sl] = 0.0
            mask[sl] = True
            injected += dur

    def inject_flatlines(budget: int) -> None:
        injected = 0
        attempts = 0
        max_attempts = max(200, budget * 6)
        while injected < budget and attempts < max_attempts:
            attempts += 1
            dur = int(rng.integers(12, 25))  # 12 to 24 consecutive slots
            if dur > n:
                break
            start = int(rng.integers(0, n - dur + 1))
            sl = slice(start, start + dur)
            if np.any(mask[sl]):
                continue
            # Ensure original segment wasn't already constant
            if float(np.ptp(y[sl])) < 1e-4:
                continue
            y[sl] = y[start]
            mask[sl] = True
            injected += dur

    if fault_type == "spike":
        inject_spikes(target_count)
    elif fault_type == "zero_dropout":
        inject_dropouts(target_count)
    elif fault_type == "flatline":
        inject_flatlines(target_count)
    elif fault_type == "combined":
        b1 = target_count // 3
        b2 = target_count // 3
        b3 = target_count - b1 - b2
        inject_spikes(b1)
        inject_dropouts(b2)
        inject_flatlines(b3)
    else:
        raise ValueError(f"Unknown fault_type: {fault_type}")

    return y, mask


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, object]:
    yt = y_true.astype(bool)
    yp = y_pred.astype(bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    if HAS_SKLEARN and np.any(yt) and np.any(~yt):
        clean_scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
        auc = float(roc_auc_score(yt.astype(int), clean_scores))
    else:
        auc = float("nan")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "flag_rate": float(np.mean(yp)) if len(yp) > 0 else 0.0,
    }


def run_fault_injection(data_dir: Path, results_dir: Path, dry_run: bool) -> Path:
    """Synthetic fault-injection anomaly detection benchmark on block_2.csv."""
    log("=== Benchmark 2: Synthetic Fault-Injection Anomaly Benchmark ===")
    t0 = time.perf_counter()
    block_path = resolve_block_path(data_dir, "block_2")
    df = load_block_csv(block_path)
    df = df.sort_values(["household_id", "timestamp"], kind="mergesort")

    if dry_run:
        keep_hhs = sorted(df["household_id"].astype(str).unique())[:8]
        df = df[df["household_id"].astype(str).isin(keep_hhs)].copy()
        log(f"  [dry-run] Subsampled to {len(keep_hhs)} households ({len(df):,} rows).")
    else:
        log(f"  Loaded block_2.csv ({len(df):,} rows, {df['household_id'].nunique()} households).")

    train_df, _, test_df, q70, q80 = split_chronological(df)
    log(f"  Chronological split: train={len(train_df):,} (<{q70.date()}), test={len(test_df):,} (>={q80.date()}).")

    # Global IQR strictly on train
    tr_vals = train_df["energy_kwh"].to_numpy(dtype=np.float64)
    g_q1, g_q3 = np.quantile(tr_vals, [0.25, 0.75])
    g_iqr = max(float(g_q3 - g_q1), 1e-6)
    g_lo = g_q1 - 1.5 * g_iqr
    g_hi = g_q3 + 1.5 * g_iqr
    g_med = float(np.median(tr_vals))
    g_mad = float(np.median(np.abs(tr_vals - g_med)))
    mad_floor = max(g_mad * 0.1, 1e-3)

    # Per-household IQR strictly on train
    hh_stats: Dict[str, Tuple[float, float, float]] = {}
    for hh, grp in train_df.groupby("household_id", observed=True):
        vals = grp["energy_kwh"].to_numpy(dtype=np.float64)
        if len(vals) >= 10:
            q1, q3 = np.quantile(vals, [0.25, 0.75])
            iqr = max(float(q3 - q1), 1e-6)
            hh_stats[str(hh)] = (float(q1), float(q3), iqr)
        else:
            hh_stats[str(hh)] = (float(g_q1), float(g_q3), g_iqr)

    # Pre-split contiguous arrays per household (history = train+val, target = test)
    hh_series: List[Tuple[str, np.ndarray, int, float, float, float]] = []
    for hh, grp in df.groupby("household_id", observed=True):
        vals = grp["energy_kwh"].to_numpy(dtype=np.float64)
        test_mask = (grp["timestamp"] >= q80).to_numpy()
        test_indices = np.where(test_mask)[0]
        if len(test_indices) < 24:
            continue
        test_start = int(test_indices[0])
        # Ensure test slice is strictly contiguous after sorting
        q1_h, q3_h, iqr_h = hh_stats.get(str(hh), (float(g_q1), float(g_q3), g_iqr))
        hh_series.append((str(hh), vals, test_start, q1_h, q3_h, iqr_h))

    fault_types = ["spike", "zero_dropout", "flatline", "combined"]
    rates = [0.01, 0.03, 0.05]
    results: List[Dict[str, object]] = []

    for ft_idx, fault_type in enumerate(fault_types):
        for rt_idx, rate in enumerate(rates):
            rng = np.random.default_rng(SEED + ft_idx * 100 + rt_idx)

            all_y_true = []
            all_g_pred, all_g_score = [], []
            all_h_pred, all_h_score = [], []
            all_m_pred, all_m_score = [], []

            for hh, vals, test_start, q1_h, q3_h, iqr_h in hh_series:
                test_orig = vals[test_start:]
                test_faulty, fault_mask = _inject_faults_for_household(
                    test_orig, fault_type=fault_type, rate=rate, hh_iqr=iqr_h, rng=rng
                )

                # Detector 1: Global IQR (train)
                g_flag = (test_faulty < g_lo) | (test_faulty > g_hi)
                g_score = np.maximum((test_faulty - g_q3) / g_iqr, (g_q1 - test_faulty) / g_iqr)

                # Detector 2: Per-household IQR (train)
                h_lo = q1_h - 1.5 * iqr_h
                h_hi = q3_h + 1.5 * iqr_h
                h_flag = (test_faulty < h_lo) | (test_faulty > h_hi)
                h_score = np.maximum((test_faulty - q3_h) / iqr_h, (q1_h - test_faulty) / iqr_h)

                # Detector 3: Causal Rolling MAD (past 336) + Causal Flatline Run (>= 12)
                combined_vals = np.concatenate([vals[:test_start], test_faulty])
                abs_z, mad_flag = _causal_rolling_mad_and_score(
                    combined_vals, test_start_idx=test_start, window=336, min_periods=48, mad_floor=mad_floor
                )
                run_len = _causal_flatline_run_length(combined_vals, test_start_idx=test_start)
                flat_flag = run_len >= 12
                m_flag = mad_flag | flat_flag
                flat_score = np.where(flat_flag, 3.5 + (run_len - 11.0), (run_len / 12.0) * 3.5)
                m_score = np.maximum(abs_z, flat_score)

                all_y_true.append(fault_mask)
                all_g_pred.append(g_flag)
                all_g_score.append(g_score)
                all_h_pred.append(h_flag)
                all_h_score.append(h_score)
                all_m_pred.append(m_flag)
                all_m_score.append(m_score)

            y_true = np.concatenate(all_y_true)
            n_test = len(y_true)
            n_faults = int(np.sum(y_true))
            actual_rate = n_faults / n_test if n_test > 0 else 0.0

            detector_outputs = [
                ("Global_IQR", np.concatenate(all_g_pred), np.concatenate(all_g_score)),
                ("PerHH_Train_IQR", np.concatenate(all_h_pred), np.concatenate(all_h_score)),
                ("Causal_Rolling_MAD_Flatline", np.concatenate(all_m_pred), np.concatenate(all_m_score)),
            ]
            for det_name, det_pred, det_score in detector_outputs:
                m = _binary_metrics(y_true, det_pred, det_score)
                results.append(
                    {
                        "fault_type": fault_type,
                        "target_rate": rate,
                        "actual_rate": actual_rate,
                        "n_test": n_test,
                        "n_faults": n_faults,
                        "detector": det_name,
                        **m,
                    }
                )
            log(
                f"  fault={fault_type:<12s} rate={rate:.2f} actual={actual_rate:.4f} "
                f"F1[G={results[-3]['f1']:.3f}, H={results[-2]['f1']:.3f}, MAD+F={results[-1]['f1']:.3f}] "
                f"AUC[MAD+F={results[-1]['roc_auc']:.3f}]"
            )

    out_path = results_dir / "anomaly_fault_injection.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    log(f"Saved {len(results)} anomaly benchmark rows -> {out_path} ({time.perf_counter() - t0:.1f}s)")
    return out_path


# =============================================================================
# 3. Single-Machine pandas / scikit-learn Baseline Comparison
# =============================================================================


def _load_metadata(data_dir: Path) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    info_path = data_dir / "informations_households.csv"
    weather_path = data_dir / "weather_hourly_darksky.csv"

    info_df = None
    if info_path.is_file():
        info_df = pd.read_csv(info_path, usecols=["LCLid", "stdorToU", "Acorn_grouped"])
        info_df = info_df.rename(columns={"LCLid": "household_id"})
        info_df["household_id"] = info_df["household_id"].astype(str).str.strip()
        info_df["is_tou"] = (info_df["stdorToU"].astype(str).str.strip().str.lower() == "tou").astype(np.float32)
        norm_acorn = info_df["Acorn_grouped"].astype(str).str.strip()
        info_df["acorn_group"] = norm_acorn.where(norm_acorn.isin(ACORN_MAP.keys()), "Other")
        info_df["acorn_idx"] = norm_acorn.map(ACORN_MAP).fillna(3.0).astype(np.float32)
        info_df = info_df[["household_id", "is_tou", "acorn_group", "acorn_idx"]].drop_duplicates("household_id")

    weather_df = None
    if weather_path.is_file():
        raw_weather_cols = list(WEATHER_RAW_MAP.keys())
        weather_df = pd.read_csv(weather_path, usecols=["time"] + raw_weather_cols)
        weather_df = weather_df.rename(columns=WEATHER_RAW_MAP)
        weather_df["hour_ts"] = pd.to_datetime(weather_df["time"], utc=True, errors="coerce").dt.floor("h")
        for c in WEATHER_COLS:
            weather_df[c] = pd.to_numeric(weather_df[c], errors="coerce")
        weather_df = weather_df.dropna(subset=["hour_ts"]).drop_duplicates("hour_ts")[["hour_ts"] + WEATHER_COLS]

    return info_df, weather_df


def _stratified_sample(
    df: pd.DataFrame,
    target_rows: int,
    seed: int,
    strata_cols: Sequence[str] = ("acorn_group", "is_tou"),
) -> pd.DataFrame:
    """Stratified subsample by acorn_group x is_tou matching Spark's stratifiedSubsample."""
    if target_rows <= 0 or len(df) <= target_rows:
        return df

    avail = [c for c in strata_cols if c in df.columns]
    if not avail:
        return df.sample(n=target_rows, random_state=seed)

    keys = df[avail[0]].fillna("UNK").astype(str)
    for c in avail[1:]:
        keys = keys + "|" + df[c].fillna("UNK").astype(str)

    counts = keys.value_counts(sort=True)
    total = int(counts.sum())

    # Hamilton / largest-remainder proportional allocation capped by stratum count
    exact_arr = counts.to_numpy(dtype=np.float64) * (float(target_rows) / float(total))
    counts_arr = counts.to_numpy(dtype=np.int64)
    alloc = np.minimum(np.floor(exact_arr).astype(np.int64), counts_arr)
    rem = int(target_rows - int(alloc.sum()))
    if rem > 0:
        frac = exact_arr - np.floor(exact_arr)
        cap_room = counts_arr - alloc
        order = np.argsort(-frac, kind="mergesort")
        for idx in order:
            if rem <= 0:
                break
            if cap_room[idx] > 0:
                alloc[idx] += 1
                rem -= 1

    alloc_map = dict(zip(counts.index.tolist(), alloc.tolist()))
    rng = np.random.default_rng(seed)
    parts: List[pd.DataFrame] = []
    for key, k_take in alloc_map.items():
        if k_take <= 0:
            continue
        grp = df[keys == key]
        if k_take >= len(grp):
            parts.append(grp)
        else:
            pos = rng.choice(len(grp), size=k_take, replace=False)
            parts.append(grp.iloc[pos])
    return pd.concat(parts, ignore_index=True)


def _build_pandas_features(
    df: pd.DataFrame,
    info_df: Optional[pd.DataFrame],
    weather_df: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly causal v4.1 features (h=1) matching FeatureEngineering.scala.

    - lag_0 = energy_kwh(t), plus lag_1, lag_2, lag_48, lag_336 (lag_288 computed
      solely for exact Spark null-filter parity prior to splitting).
    - Causal 24h rolling window rowsBetween(-47, 0) ending at issue time t.
    - Deterministic target-time calendar covariates t_*_h1 at timestamp + 1800s (UTC).
    - Issue-time weather covariates (temperature, humidity, wind_speed, apparent_temperature).
    - Household demographics (is_tou, acorn_idx; plus acorn_group kept for stratification).
    - Direct target target_h1 = shift(-1); null target_h1 rows are dropped post-split
      per split to match Spark's filterHorizonTarget.
    """
    df = df.sort_values(["household_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    g = df.groupby("household_id", observed=True)["energy_kwh"]
    df["lag_0"] = df["energy_kwh"]
    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_48"] = g.shift(48)
    df["lag_288"] = g.shift(288)
    df["lag_336"] = g.shift(336)
    # Direct h=1 forecast target matching Spark's lead(energy_kwh, 1)
    df["target_h1"] = g.shift(-1)

    # Strictly causal 24h rolling window ending at issue time t: rowsBetween(-47, 0)
    roll48 = g.rolling(48, min_periods=48)
    df["rolling_avg_48"] = roll48.mean().reset_index(level=0, drop=True)
    df["rolling_std_48"] = (
        roll48.std(ddof=1).reset_index(level=0, drop=True).fillna(0.0)
    )

    # Deterministic target-time calendar covariates at t + 1800s (UTC)
    t_ts = df["timestamp"] + pd.Timedelta(seconds=1800)
    t_hour = t_ts.dt.hour.astype(np.float32)
    t_minute = t_ts.dt.minute.astype(np.float32)
    # Match Spark dayofweek(): 1=Sunday, 2=Monday, ..., 7=Saturday (pandas: 0=Monday..6=Sunday)
    t_dow = ((t_ts.dt.dayofweek + 1) % 7 + 1).astype(np.float32)
    df["t_hour_sin_h1"] = np.sin(t_hour * (2.0 * np.pi / 24.0)).astype(np.float32)
    df["t_hour_cos_h1"] = np.cos(t_hour * (2.0 * np.pi / 24.0)).astype(np.float32)
    df["t_dow_sin_h1"] = np.sin(t_dow * (2.0 * np.pi / 7.0)).astype(np.float32)
    df["t_dow_cos_h1"] = np.cos(t_dow * (2.0 * np.pi / 7.0)).astype(np.float32)
    df["t_is_peak_h1"] = ((t_hour >= 17) & (t_hour <= 21)).astype(np.float32)
    df["t_is_weekend_h1"] = t_dow.isin([1.0, 7.0]).astype(np.float32)
    df["t_half_hour_h1"] = ((t_hour * 60.0 + t_minute) // 30.0).astype(np.float32)
    df["t_is_holiday_h1"] = t_ts.dt.strftime("%Y-%m-%d").isin(UK_BANK_HOLIDAYS).astype(np.float32)

    feature_cols = [
        "lag_0",
        "lag_1",
        "lag_2",
        "lag_48",
        "lag_336",
        "rolling_avg_48",
        "rolling_std_48",
        "t_hour_sin_h1",
        "t_hour_cos_h1",
        "t_dow_sin_h1",
        "t_dow_cos_h1",
        "t_is_peak_h1",
        "t_is_weekend_h1",
        "t_half_hour_h1",
        "t_is_holiday_h1",
    ]

    if weather_df is not None:
        df["hour_ts"] = df["timestamp"].dt.floor("h")
        df = df.merge(weather_df, on="hour_ts", how="left")
        df = df.drop(columns=["hour_ts"])
        feature_cols.extend(WEATHER_COLS)

    if info_df is not None:
        df["hh_str"] = df["household_id"].astype(str)
        df = df.merge(info_df, left_on="hh_str", right_on="household_id", how="left", suffixes=("", "_info"))
        df = df.drop(columns=["hh_str", "household_id_info"], errors="ignore")
        df["is_tou"] = df["is_tou"].fillna(0.0).astype(np.float32)
        df["acorn_group"] = df["acorn_group"].fillna("Other")
        df["acorn_idx"] = df["acorn_idx"].fillna(3.0).astype(np.float32)
        feature_cols.extend(["is_tou", "acorn_idx"])
    else:
        df["is_tou"] = np.float32(0.0)
        df["acorn_group"] = "Other"
        df["acorn_idx"] = np.float32(3.0)

    # Match Spark FeatureEngineering.engineer explicit non-null filter (incl. lag_288)
    # prior to chronological split; target_h1 is filtered post-split in filterHorizonTarget.
    df = df.dropna(
        subset=["lag_0", "lag_1", "lag_2", "lag_48", "lag_288", "lag_336", "rolling_avg_48", "rolling_std_48"]
    ).drop(columns=["lag_288"])
    return df, feature_cols


def run_sklearn_baseline(data_dir: Path, results_dir: Path, dry_run: bool) -> Optional[Path]:
    """Single-machine pandas + scikit-learn baseline on 1 block and 3 blocks (v4.1 parity)."""
    log("=== Benchmark 3: Single-Machine pandas/scikit-learn Baseline (v4.1 parity) ===")
    if not HAS_SKLEARN:
        log("Skipping sklearn baseline: scikit-learn is not installed.")
        return None

    info_df, weather_df = _load_metadata(data_dir)
    if dry_run:
        configs = [("1_block_dryrun", ["block_2"], 200_000, 50_000)]
    else:
        configs = [
            ("1_block", ["block_2"], None, 400_000),
            ("3_blocks", ["block_2", "block_62", "block_78"], None, 400_000),
        ]

    rows: List[Dict[str, object]] = []
    for label, blocks, max_rows_per_block, max_train_rows in configs:
        log(f"  Running config={label} blocks={blocks} ...")
        with PeakMemoryTracker() as mem:
            t_etl0 = time.perf_counter()
            dfs = []
            for b in blocks:
                bp = resolve_block_path(data_dir, b)
                dfs.append(load_block_csv(bp, max_rows=max_rows_per_block))
            raw_df = pd.concat(dfs, ignore_index=True)
            raw_rows = len(raw_df)

            feat_df, feat_cols = _build_pandas_features(raw_df, info_df=info_df, weather_df=weather_df)
            del raw_df, dfs
            feature_rows = len(feat_df)

            # Match Spark chronologicalSplit: epoch-second quantiles q70/q80
            epoch_s = ((feat_df["timestamp"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)
            q70_epoch = int(np.quantile(epoch_s, 0.70))
            q80_epoch = int(np.quantile(epoch_s, 0.80))
            q70 = pd.Timestamp(q70_epoch, unit="s", tz="UTC")
            q80 = pd.Timestamp(q80_epoch, unit="s", tz="UTC")
            guard_s = 1800  # h=1 target boundary guard (1 slot)

            # Fit weather imputation means strictly on full Spark train split (ts <= q70)
            train_all_mask = epoch_s <= q70_epoch
            test_mask = epoch_s > q80_epoch
            present_weather = [c for c in WEATHER_COLS if c in feat_cols]
            train_weather_means: Dict[str, float] = {}
            if present_weather:
                for c in present_weather:
                    m = feat_df.loc[train_all_mask, c].mean()
                    train_weather_means[c] = float(m) if pd.notna(m) else WEATHER_FALLBACK_MEANS[c]

            # Match Spark filterHorizonTarget:
            # - train: ts <= q70 - 1800s and target_h1 not null
            # - test:  ts > q80 and target_h1 not null
            target_valid = feat_df["target_h1"].notna().to_numpy()
            train_df = feat_df.loc[(epoch_s <= (q70_epoch - guard_s)) & target_valid].copy()
            test_df = feat_df.loc[test_mask & target_valid].copy()
            del feat_df

            if present_weather:
                for c in present_weather:
                    fill_v = train_weather_means[c]
                    train_df[c] = train_df[c].fillna(fill_v).astype(np.float32)
                    test_df[c] = test_df[c].fillna(fill_v).astype(np.float32)

            train_pool_rows = len(train_df)
            # Stratified acorn_group x is_tou subsample to exact max_train_rows (400,000)
            train_fit = _stratified_sample(
                train_df,
                target_rows=max_train_rows,
                seed=SEED,
                strata_cols=("acorn_group", "is_tou"),
            )

            X_train = train_fit[feat_cols].to_numpy(dtype=np.float32)
            y_train = train_fit["target_h1"].to_numpy(dtype=np.float64)
            X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
            y_test = test_df["target_h1"].to_numpy(dtype=np.float64)
            train_rows = len(X_train)
            test_rows = len(X_test)
            etl_s = time.perf_counter() - t_etl0

            log(
                f"    [{label}] raw_rows={raw_rows:,} feature_rows={feature_rows:,} "
                f"q70={q70.isoformat()} q80={q80.isoformat()} "
                f"train_pool={train_pool_rows:,} train_rows={train_rows:,} test_rows={test_rows:,} "
                f"n_features={len(feat_cols)}"
            )

            model_defs = [
                ("Ridge(alpha=0.01)", make_pipeline(StandardScaler(), Ridge(alpha=0.01))),
                (
                    "RandomForestRegressor",
                    RandomForestRegressor(
                        n_estimators=20,
                        max_depth=8,
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]

            for model_name, model in model_defs:
                # Use float64 for Ridge to avoid float32 normal-equation ill-conditioning
                # (LinAlgWarning: rcond~4e-9 on 1_block) and match Spark Double precision.
                use_f64 = model_name.startswith("Ridge")
                X_tr_m = X_train.astype(np.float64) if use_f64 else X_train
                X_te_m = X_test.astype(np.float64) if use_f64 else X_test
                t_tr0 = time.perf_counter()
                model.fit(X_tr_m, y_train)
                preds = model.predict(X_te_m)
                train_s = time.perf_counter() - t_tr0
                if use_f64:
                    del X_tr_m, X_te_m
                total_s = etl_s + train_s
                err = y_test - preds
                rmse = float(np.sqrt(np.mean(err * err)))
                mae = float(np.mean(np.abs(err)))
                r2 = float(r2_score(y_test, preds))
                denom_y = float(np.sum(np.abs(y_test)))
                wape = float(np.sum(np.abs(err)) / denom_y * 100.0) if denom_y > 0 else float("nan")
                rows_per_sec = raw_rows / total_s if total_s > 0 else float("nan")
                rows.append(
                    {
                        "config": label,
                        "blocks": ";".join(blocks),
                        "n_blocks": len(blocks),
                        "model": model_name,
                        "rows": raw_rows,
                        "feature_rows": feature_rows,
                        "train_rows": train_rows,
                        "test_rows": test_rows,
                        "n_features": len(feat_cols),
                        "etl_s": etl_s,
                        "train_s": train_s,
                        "total_s": total_s,
                        "rows_per_sec": rows_per_sec,
                        "peak_mb": float("nan"),  # filled after tracker exits
                        "peak_mem_source": mem.source,
                        "rmse": rmse,
                        "mae": mae,
                        "r2": r2,
                        "wape": wape,
                    }
                )
                log(
                    f"    {model_name:<22s} raw={raw_rows:,} feat={feature_rows:,} train={train_rows:,} "
                    f"test={test_rows:,} etl={etl_s:.2f}s fit+pred={train_s:.2f}s "
                    f"RMSE={rmse:.6f} MAE={mae:.6f} R2={r2:.6f} WAPE={wape:.2f}%"
                )

            del X_train, y_train, X_test, y_test, train_df, test_df, train_fit

        # Backfill true peak memory measured across the config
        for r in rows:
            if r["config"] == label:
                r["peak_mb"] = mem.peak_mb
        log(f"    peak_mb={mem.peak_mb:.1f} MB ({mem.source})")

    out_path = results_dir / "sklearn_vs_spark.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    log(f"Saved {len(rows)} sklearn baseline rows -> {out_path}")
    return out_path


# =============================================================================
# 4. MongoDB Indexed vs Unindexed Query Latency Benchmark
# =============================================================================


def _extract_plan_stage(explain_doc: Dict[str, object]) -> str:
    """Recursively summarize winning MongoDB query plan stage (IXSCAN / COLLSCAN / etc.)."""
    qp = explain_doc.get("queryPlanner", {})
    if isinstance(qp, dict) and "winningPlan" in qp:
        node = qp["winningPlan"]
    else:
        stages = explain_doc.get("stages", [])
        if stages and isinstance(stages, list) and isinstance(stages[0], dict):
            cursor_stage = stages[0].get("$cursor", {})
            return _extract_plan_stage(cursor_stage)
        return "UNKNOWN"

    found: List[str] = []

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            st = obj.get("stage")
            if isinstance(st, str) and st in ("IXSCAN", "COLLSCAN", "COUNT_SCAN", "PROJECTION_COVERED"):
                if st not in found:
                    found.append(st)
            for k in ("inputStage", "inputStages", "queryPlan"):
                if k in obj:
                    v = obj[k]
                    if isinstance(v, list):
                        for item in v:
                            walk(item)
                    else:
                        walk(v)

    walk(node)
    return "+".join(found) if found else str(node.get("stage", "UNKNOWN")) if isinstance(node, dict) else "UNKNOWN"


def _time_query(fn, n_runs: int) -> Tuple[float, float, float, float, int]:
    """Run 1 warmup + n_runs timed executions, returning (avg_ms, p95_ms, min_ms, max_ms, n_docs)."""
    _ = fn()  # warmup
    latencies: List[float] = []
    n_docs = 0
    for _ in range(n_runs):
        t0 = time.perf_counter()
        n_docs = int(fn())
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.percentile(arr, 95)),
        float(np.min(arr)),
        float(np.max(arr)),
        n_docs,
    )


def run_mongo_bench(mongo_uri: str, results_dir: Path, dry_run: bool) -> Optional[Path]:
    """Compare unindexed vs compound-indexed latencies for Q1-Q4 in MongoDB."""
    log("=== Benchmark 4: MongoDB Indexed vs Unindexed Query Latency ===")
    if not HAS_PYMONGO:
        log("Skipping MongoDB benchmark: pymongo is not installed.")
        return None

    client = None
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
    except Exception as exc:
        log(f"Skipping MongoDB benchmark: cannot connect to {mongo_uri} ({exc}).")
        if client is not None:
            client.close()
        return None

    try:
        db = client["smart_grid"]
        col = db["predictions"]
        total_docs = col.estimated_document_count()
        if total_docs == 0:
            log("Skipping MongoDB benchmark: smart_grid.predictions is empty.")
            return None

        sample = col.find_one({"horizon": 1}) or col.find_one()
        if not sample:
            log("Skipping MongoDB benchmark: could not fetch sample document.")
            return None
        if "horizon" not in sample or "upper_95" not in sample:
            log("Skipping MongoDB benchmark: smart_grid.predictions lacks v4 schema (horizon/upper_95).")
            return None

        sample_hh = sample.get("household_id")
        ts_doc = col.find_one(
            {"household_id": sample_hh, "timestamp": {"$exists": True}},
            {"timestamp": 1},
            sort=[("timestamp", ASCENDING)],
        )
        t_start = ts_doc["timestamp"] if ts_doc else sample.get("timestamp")
        t_end = t_start + timedelta(days=7) if t_start is not None else None
        has_hour_field = "hour" in sample
        has_breach_95 = "is_breach_95" in sample
        has_sq_error = "sq_error" in sample
        schema_mode = "v4.1" if (has_breach_95 and has_sq_error) else "v4.0"

        # Define the 4 smart-grid queries
        q1_filter = {"household_id": sample_hh}
        if t_start is not None and t_end is not None:
            q1_filter["timestamp"] = {"$gte": t_start, "$lt": t_end}

        if has_hour_field:
            q2_filter = {"horizon": 1, "is_anomaly": 1, "hour": {"$gte": 17, "$lte": 21}}
        else:
            q2_filter = {
                "horizon": 1,
                "is_anomaly": 1,
                "$expr": {"$in": [{"$hour": "$timestamp"}, [17, 18, 19, 20, 21]]},
            }

        if has_breach_95:
            q3_filter = {"horizon": 1, "is_breach_95": True}
            q3_proj = {"_id": 0, "horizon": 1, "household_id": 1, "timestamp": 1, "actual_kwh": 1, "upper_95": 1}
        else:
            q3_filter = {"horizon": 1, "$expr": {"$gt": ["$actual_kwh", "$upper_95"]}}
            q3_proj = {"_id": 0, "horizon": 1, "actual_kwh": 1, "upper_95": 1}

        if has_sq_error:
            q4_pipeline = [
                {"$match": {"horizon": 1}},
                {
                    "$group": {
                        "_id": {
                            "acorn_group": "$acorn_group",
                            "is_tou": "$is_tou",
                            "regime_id": "$regime_id",
                        },
                        "n": {"$sum": 1},
                        "mse": {"$avg": "$sq_error"},
                    }
                },
                {"$project": {"n": 1, "rmse": {"$sqrt": "$mse"}}},
                {"$sort": {"rmse": 1}},
            ]
        else:
            q4_pipeline = [
                {"$match": {"horizon": 1}},
                {
                    "$group": {
                        "_id": {
                            "acorn_group": "$acorn_group",
                            "is_tou": "$is_tou",
                            "regime_id": "$regime_id",
                        },
                        "n": {"$sum": 1},
                        "mse": {"$avg": {"$pow": [{"$subtract": ["$actual_kwh", "$predicted_kwh"]}, 2]}},
                    }
                },
                {"$project": {"n": 1, "rmse": {"$sqrt": "$mse"}}},
                {"$sort": {"rmse": 1}},
            ]

        queries = [
            (
                "Q1_hh_7day_range",
                lambda: len(list(col.find(q1_filter, {"_id": 0, "timestamp": 1, "actual_kwh": 1, "predicted_kwh": 1}))),
                lambda: _extract_plan_stage(col.find(q1_filter).explain()),
            ),
            (
                "Q2_peak_anomaly_scan",
                lambda: len(list(col.find(q2_filter, {"_id": 0, "household_id": 1, "timestamp": 1, "actual_kwh": 1}))),
                lambda: _extract_plan_stage(col.find(q2_filter).explain()),
            ),
            (
                "Q3_conformal_breach_alert",
                lambda: len(list(col.find(q3_filter, q3_proj))),
                lambda: _extract_plan_stage(col.find(q3_filter, q3_proj).explain()),
            ),
            (
                "Q4_acorn_tou_regime_rmse",
                lambda: len(list(col.aggregate(q4_pipeline))),
                lambda: _extract_plan_stage(db.command("explain", {"aggregate": "predictions", "pipeline": q4_pipeline, "cursor": {}})),
            ),
        ]

        n_runs = 3 if dry_run else 10
        log(
            f"  Collection has {total_docs:,} docs (schema={schema_mode}, has_hour={has_hour_field}, "
            f"has_breach_95={has_breach_95}, has_sq_error={has_sq_error}, n_runs={n_runs}, warmup=1)."
        )

        # Phase A: UNINDEXED (drop non-_id indexes)
        col.drop_indexes()
        log("  Running UNINDEXED pass...")
        unidx_results: Dict[str, Tuple[float, float, float, float, int, str]] = {}
        for qname, qfn, explain_fn in queries:
            avg_ms, p95_ms, min_ms, max_ms, n_docs = _time_query(qfn, n_runs=n_runs)
            try:
                stage = explain_fn()
            except Exception:
                stage = "UNKNOWN"
            unidx_results[qname] = (avg_ms, p95_ms, min_ms, max_ms, n_docs, stage)
            log(f"    UNINDEXED {qname:<26s} avg={avg_ms:7.2f}ms p95={p95_ms:7.2f}ms docs={n_docs:,} plan={stage}")

        # Phase B: INDEXED (compound indexes kept in place at the end)
        log("  Creating compound indexes...")
        col.create_index([("household_id", ASCENDING), ("timestamp", ASCENDING)], name="idx_hh_ts")
        col.create_index([("horizon", ASCENDING), ("is_anomaly", ASCENDING), ("hour", ASCENDING)], name="idx_h_anom_hour")
        if has_breach_95:
            col.create_index([("horizon", ASCENDING), ("is_breach_95", ASCENDING)], name="idx_h_breach95")
        else:
            col.create_index([("horizon", ASCENDING), ("actual_kwh", ASCENDING), ("upper_95", ASCENDING)], name="idx_h_act_u95")
        if has_sq_error:
            col.create_index(
                [
                    ("horizon", ASCENDING),
                    ("acorn_group", ASCENDING),
                    ("is_tou", ASCENDING),
                    ("regime_id", ASCENDING),
                    ("sq_error", ASCENDING),
                ],
                name="idx_h_regime_sqerr",
            )

        log("  Running INDEXED pass...")
        rows: List[Dict[str, object]] = []
        for qname, qfn, explain_fn in queries:
            avg_i, p95_i, min_i, max_i, n_docs_i = _time_query(qfn, n_runs=n_runs)
            try:
                stage_i = explain_fn()
            except Exception:
                stage_i = "UNKNOWN"
            avg_u, p95_u, min_u, max_u, n_docs_u, stage_u = unidx_results[qname]
            speedup = avg_u / avg_i if avg_i > 0 else float("nan")
            rows.append(
                {
                    "query": qname,
                    "schema_mode": schema_mode,
                    "total_docs": total_docs,
                    "n_runs": n_runs,
                    "n_docs_returned": n_docs_i,
                    "unindexed_avg_ms": avg_u,
                    "unindexed_p95_ms": p95_u,
                    "unindexed_min_ms": min_u,
                    "unindexed_max_ms": max_u,
                    "unindexed_plan": stage_u,
                    "indexed_avg_ms": avg_i,
                    "indexed_p95_ms": p95_i,
                    "indexed_min_ms": min_i,
                    "indexed_max_ms": max_i,
                    "indexed_plan": stage_i,
                    "speedup_avg": speedup,
                }
            )
            log(
                f"    INDEXED   {qname:<26s} avg={avg_i:7.2f}ms p95={p95_i:7.2f}ms "
                f"speedup={speedup:5.2f}x plan={stage_i}"
            )

        out_path = results_dir / "mongo_query_bench.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        log(f"Saved {len(rows)} MongoDB benchmark rows (indexes kept in place) -> {out_path}")
        return out_path
    finally:
        client.close()


# =============================================================================
# CLI Entry Point
# =============================================================================


def parse_only(spec: Optional[str]) -> List[str]:
    valid = ["dm", "aci", "wape", "anomaly", "sklearn", "mongo"]
    if not spec:
        return valid
    aliases = {
        "dm": "dm",
        "diebold_mariano": "dm",
        "diebold-mariano": "dm",
        "panel_dm": "dm",
        "wilcoxon": "dm",
        "aci": "aci",
        "conformal": "aci",
        "conformal_aci": "aci",
        "wape": "wape",
        "skill": "wape",
        "smape": "wape",
        "wape_skill": "wape",
        "anomaly": "anomaly",
        "fault": "anomaly",
        "fault_injection": "anomaly",
        "fault-injection": "anomaly",
        "sklearn": "sklearn",
        "baseline": "sklearn",
        "sklearn_vs_spark": "sklearn",
        "mongo": "mongo",
        "mongodb": "mongo",
        "mongo_query_bench": "mongo",
    }
    selected: List[str] = []
    for tok in spec.split(","):
        key = tok.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unknown benchmark '{tok}'. Valid options: {valid}")
        canon = aliases[key]
        if canon not in selected:
            selected.append(canon)
    return selected


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    default_results = script_dir / "results"
    default_data = script_dir.parent / "smart_grid_data"

    parser = argparse.ArgumentParser(description="Run Smart Grid v4.1 auxiliary Python benchmarks.")
    parser.add_argument("--dry-run", action="store_true", help="Run fast dry-run subsets.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated list of benchmarks to run: dm,aci,wape,anomaly,sklearn,mongo.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results,
        help=f"Output directory for generated CSVs (default: {default_results}).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional input directory for residuals_h*.csv / household_rmse_h*.csv (defaults to --results-dir).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data,
        help=f"Dataset root directory (default: {default_data}).",
    )
    parser.add_argument(
        "--mongo-uri",
        type=str,
        default="mongodb://localhost:27017",
        help="MongoDB connection URI (default: mongodb://localhost:27017).",
    )
    args = parser.parse_args(argv)

    selected = parse_only(args.only)
    results_dir = args.results_dir.resolve()
    input_dir = args.input_dir.resolve() if args.input_dir is not None else results_dir
    data_dir = args.data_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    log(
        f"Starting auxiliary benchmarks (v4.1): selected={selected} dry_run={args.dry_run} "
        f"scipy={HAS_SCIPY} sklearn={HAS_SKLEARN} pymongo={HAS_PYMONGO} psutil={HAS_PSUTIL}"
    )
    log(f"input_dir={input_dir} results_dir={results_dir} data_dir={data_dir}")

    t_all = time.perf_counter()
    outputs: List[Path] = []

    if "dm" in selected:
        outputs.extend(run_diebold_mariano(input_dir=input_dir, results_dir=results_dir))

    if "aci" in selected:
        out = run_conformal_aci(input_dir=input_dir, results_dir=results_dir)
        if out is not None:
            outputs.append(out)

    if "wape" in selected:
        out = run_wape_skill_summary(input_dir=input_dir, results_dir=results_dir)
        if out is not None:
            outputs.append(out)

    if "anomaly" in selected:
        out = run_fault_injection(data_dir=data_dir, results_dir=results_dir, dry_run=args.dry_run)
        outputs.append(out)

    if "sklearn" in selected:
        out = run_sklearn_baseline(data_dir=data_dir, results_dir=results_dir, dry_run=args.dry_run)
        if out is not None:
            outputs.append(out)

    if "mongo" in selected:
        out = run_mongo_bench(mongo_uri=args.mongo_uri, results_dir=results_dir, dry_run=args.dry_run)
        if out is not None:
            outputs.append(out)

    elapsed = time.perf_counter() - t_all
    log(f"Finished in {elapsed:.1f}s. Generated {len(outputs)} file(s): {[p.name for p in outputs]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
