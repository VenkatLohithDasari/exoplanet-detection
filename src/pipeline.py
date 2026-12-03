"""Signal processing pipeline: cleaning, Savitzky-Golay flattening, BLS, and phase-folding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from scipy.stats import binned_statistic


GLOBAL_BINS = 201
LOCAL_BINS = 61


@dataclass
class PipelineResult:
    """Complete output of the light-curve processing and BLS stage."""

    raw_time: np.ndarray
    raw_flux: np.ndarray
    clean_time: np.ndarray
    clean_flux: np.ndarray
    trend_flux: np.ndarray
    flat_flux: np.ndarray
    bls_periods: np.ndarray
    bls_power: np.ndarray
    best_period: float
    best_t0: float
    best_duration: float
    best_depth: float
    bls_snr: float
    phase: np.ndarray
    phase_flux: np.ndarray
    global_phase: np.ndarray
    global_flux_binned: np.ndarray
    local_phase: np.ndarray
    local_flux_binned: np.ndarray
    global_view: np.ndarray
    local_view: np.ndarray
    local_half_width: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "n_raw": int(len(self.raw_time)),
            "n_clean": int(len(self.clean_time)),
            "best_period": float(self.best_period),
            "best_t0": float(self.best_t0),
            "best_duration": float(self.best_duration),
            "best_depth": float(self.best_depth),
            "bls_snr": float(self.bls_snr),
        }


def clean_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    sigma_upper: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove NaNs/Infs, sort by time, normalize to median, and strip >5-sigma upward spikes."""
    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)

    valid = np.isfinite(t) & np.isfinite(f)
    t = t[valid]
    f = f[valid]

    if len(t) == 0:
        raise ValueError("Light curve contains no valid finite data points.")

    order = np.argsort(t)
    t = t[order]
    f = f[order]

    # Deduplicate identical timestamps if any
    unique_mask = np.concatenate(([True], np.diff(t) > 0))
    t = t[unique_mask]
    f = f[unique_mask]

    med = float(np.median(f))
    if med != 0.0:
        f = f / med

    if len(f) >= 15:
        local_med = median_filter(f, size=min(25, len(f) if len(f) % 2 == 1 else len(f) - 1), mode="nearest")
        resid = f - local_med
        mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        sigma = max(mad, 1e-6)
        keep = resid <= (sigma_upper * sigma)
        if np.sum(keep) >= 10:
            t = t[keep]
            f = f[keep]

    return t, f


def _flatten_segment(
    flux_seg: np.ndarray,
    window_length: int = 101,
    polyorder: int = 2,
    n_iter: int = 3,
) -> np.ndarray:
    """Iteratively fit a Savitzky-Golay continuum while masking transit-like downward dips."""
    n = len(flux_seg)
    if n <= polyorder + 4:
        return np.full(n, float(np.median(flux_seg)), dtype=np.float64)

    win = min(window_length, n)
    if win % 2 == 0:
        win -= 1
    if win <= polyorder:
        win = polyorder + 1 if (polyorder + 1) % 2 == 1 else polyorder + 2
    if win > n:
        return np.full(n, float(np.median(flux_seg)), dtype=np.float64)

    idx = np.arange(n)
    mask = np.ones(n, dtype=bool)
    trend = np.full(n, float(np.median(flux_seg)), dtype=np.float64)

    for _ in range(n_iter):
        if np.sum(mask) <= polyorder + 2:
            break
        interpolated = np.interp(idx, idx[mask], flux_seg[mask])
        trend = savgol_filter(interpolated, window_length=win, polyorder=polyorder, mode="interp")
        resid = flux_seg - trend
        mad = 1.4826 * float(np.median(np.abs(resid[mask] - np.median(resid[mask]))))
        sigma = max(mad, 1e-6)
        # Mask downward transits and residual upward outliers from continuum fit
        new_mask = (resid > -2.5 * sigma) & (resid < 3.5 * sigma)
        if np.sum(new_mask) <= max(win, polyorder + 4):
            break
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    # Guard against near-zero or negative continuum values
    med_seg = float(np.median(flux_seg))
    trend = np.where(trend <= 0.1 * abs(med_seg), med_seg, trend)
    return trend


def flatten_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    window_length: int = 101,
    polyorder: int = 2,
    gap_threshold_days: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten stellar variability with gap-aware Savitzky-Golay filtering.

    Returns (flat_flux, trend_flux) where flat_flux is normalized around 1.0.
    """
    n = len(time)
    if n == 0:
        raise ValueError("Cannot flatten empty light curve.")

    gaps = np.where(np.diff(time) > gap_threshold_days)[0] + 1
    splits = np.concatenate(([0], gaps, [n]))

    trend = np.empty(n, dtype=np.float64)
    for start, end in zip(splits[:-1], splits[1:]):
        trend[start:end] = _flatten_segment(
            flux[start:end],
            window_length=window_length,
            polyorder=polyorder,
        )

    flat = flux / trend
    med_flat = float(np.median(flat))
    if med_flat != 0.0 and np.isfinite(med_flat):
        flat = flat / med_flat
        trend = trend * med_flat
    return flat, trend


def run_bls(
    time: np.ndarray,
    flat_flux: np.ndarray,
    min_period: float = 0.5,
    max_period: float = 25.0,
    n_durations: int = 8,
    frequency_factor: float = 12.0,
) -> dict[str, Any]:
    """Run Box Least Squares (BLS) periodogram with coarse scan + local peak refinement."""
    span = float(time[-1] - time[0])
    if span <= 0.5:
        raise ValueError(f"Time baseline ({span:.3f} d) is too short for BLS period search.")

    eff_max = min(max_period, 0.75 * span)
    eff_min = min(min_period, 0.25 * eff_max)
    eff_min = max(eff_min, 0.2)
    if eff_min >= eff_max:
        eff_min = max(0.1, 0.1 * span)
        eff_max = max(eff_min * 2.0, 0.8 * span)

    max_dur = min(0.28, 0.45 * eff_min)
    min_dur = min(0.035, 0.25 * max_dur)
    durations = np.linspace(min_dur, max_dur, n_durations)

    med_flux = float(np.median(flat_flux))
    mad_sigma = 1.4826 * float(np.median(np.abs(flat_flux - med_flux)))
    sigma_est = max(mad_sigma, 1e-5)
    dy = np.full_like(flat_flux, sigma_est, dtype=np.float64)

    bls = BoxLeastSquares(time, flat_flux, dy=dy)
    coarse = bls.autopower(
        durations,
        minimum_period=eff_min,
        maximum_period=eff_max,
        frequency_factor=frequency_factor,
        objective="snr",
    )

    coarse_power = np.nan_to_num(np.asarray(coarse.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    coarse_periods = np.asarray(coarse.period, dtype=np.float64)

    # Refine locally around the peak coarse period for exact t0, duration, and period
    coarse_idx = int(np.argmax(coarse_power))
    p_guess = float(coarse_periods[coarse_idx])
    fine_min = max(eff_min, p_guess * 0.97)
    fine_max = min(eff_max, p_guess * 1.03)
    fine = bls.autopower(
        np.linspace(min_dur, max_dur, 12),
        minimum_period=fine_min,
        maximum_period=fine_max,
        frequency_factor=1.0,
        objective="snr",
    )

    fine_power = np.nan_to_num(np.asarray(fine.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fine_periods = np.asarray(fine.period, dtype=np.float64)
    best_idx = int(np.argmax(fine_power))

    best_period = float(fine_periods[best_idx])
    best_t0 = float(fine.transit_time[best_idx])
    best_duration = float(fine.duration[best_idx])
    best_snr = float(fine_power[best_idx])

    stats = bls.compute_stats(best_period, best_duration, best_t0)
    raw_depth = stats.get("depth", [fine.depth[best_idx]])
    best_depth = float(raw_depth[0] if np.ndim(raw_depth) > 0 else raw_depth)
    if not np.isfinite(best_depth) or best_depth < 0.0:
        best_depth = max(float(fine.depth[best_idx]), 0.0)

    # Downsample coarse periodogram to <= 6,000 points while keeping the exact peak
    if len(coarse_periods) > 6000:
        step = max(len(coarse_periods) // 6000, 1)
        idx_keep = np.arange(0, len(coarse_periods), step)
        if coarse_idx not in idx_keep:
            idx_keep = np.sort(np.append(idx_keep, coarse_idx))
        plot_periods = coarse_periods[idx_keep]
        plot_power = coarse_power[idx_keep]
    else:
        plot_periods = coarse_periods
        plot_power = coarse_power

    return {
        "periods": plot_periods,
        "power": plot_power,
        "best_period": best_period,
        "best_t0": best_t0,
        "best_duration": best_duration,
        "best_depth": best_depth,
        "bls_snr": best_snr,
    }


def phase_fold(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold light curve on (period, t0) with transit centered at phase 0.0 in [-0.5, 0.5)."""
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    order = np.argsort(phase)
    return phase[order], flux[order]


def _bin_view(
    phase: np.ndarray,
    flux: np.ndarray,
    phase_min: float,
    phase_max: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binned median flux across [phase_min, phase_max] with linear gap interpolation."""
    edges = np.linspace(phase_min, phase_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    in_range = (phase >= phase_min) & (phase <= phase_max)
    if np.sum(in_range) == 0:
        return centers, np.ones(n_bins, dtype=np.float64)

    binned, _, _ = binned_statistic(
        phase[in_range],
        flux[in_range],
        statistic="median",
        bins=edges,
    )

    valid = np.isfinite(binned)
    if not np.any(valid):
        return centers, np.ones(n_bins, dtype=np.float64)
    if not np.all(valid):
        binned = np.interp(centers, centers[valid], binned[valid])

    return centers, binned


def generate_views(
    phase: np.ndarray,
    flat_flux: np.ndarray,
    period: float,
    duration: float,
    global_bins: int = GLOBAL_BINS,
    local_bins: int = LOCAL_BINS,
) -> dict[str, Any]:
    """Generate 201-bin Global View and 61-bin Local View for the Dual-View 1D CNN."""
    global_phase, global_raw = _bin_view(phase, flat_flux, -0.5, 0.5, global_bins)

    half_width = float(np.clip(2.5 * (duration / max(period, 1e-6)), 0.03, 0.20))
    local_phase, local_raw = _bin_view(phase, flat_flux, -half_width, half_width, local_bins)

    oot_mask = np.abs(global_phase) > max(half_width, 0.15)
    oot_vals = global_raw[oot_mask] if np.any(oot_mask) else global_raw
    baseline = float(np.median(oot_vals))
    oot_mad = 1.4826 * float(np.median(np.abs(oot_vals - baseline)))

    dip_depth = max(baseline - float(np.min(local_raw)), 0.0)
    scale = max(dip_depth, 4.0 * oot_mad, 1e-5)

    global_view = np.clip((global_raw - baseline) / scale, -2.0, 2.0).astype(np.float32)
    local_view = np.clip((local_raw - baseline) / scale, -2.0, 2.0).astype(np.float32)

    return {
        "global_phase": global_phase,
        "global_flux_binned": global_raw,
        "local_phase": local_phase,
        "local_flux_binned": local_raw,
        "global_view": global_view,
        "local_view": local_view,
        "local_half_width": half_width,
    }


def process_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    window_length: int = 101,
    min_period: float = 0.5,
    max_period: float = 35.0,
) -> PipelineResult:
    """Run all Stage-2 steps: clean, Savitzky-Golay flatten, BLS, phase-fold, and bin views."""
    raw_t = np.asarray(time, dtype=np.float64)
    raw_f = np.asarray(flux, dtype=np.float64)
    finite_raw = np.isfinite(raw_t) & np.isfinite(raw_f)
    raw_t = raw_t[finite_raw]
    raw_f = raw_f[finite_raw]
    order = np.argsort(raw_t)
    raw_t = raw_t[order]
    raw_f = raw_f[order]

    clean_t, clean_f = clean_light_curve(raw_t, raw_f)
    flat_f, trend_f = flatten_light_curve(clean_t, clean_f, window_length=window_length)
    bls_res = run_bls(clean_t, flat_f, min_period=min_period, max_period=max_period)
    phase, phase_flux = phase_fold(
        clean_t,
        flat_f,
        bls_res["best_period"],
        bls_res["best_t0"],
    )
    views = generate_views(
        phase,
        phase_flux,
        bls_res["best_period"],
        bls_res["best_duration"],
    )

    return PipelineResult(
        raw_time=raw_t,
        raw_flux=raw_f,
        clean_time=clean_t,
        clean_flux=clean_f,
        trend_flux=trend_f,
        flat_flux=flat_f,
        bls_periods=bls_res["periods"],
        bls_power=bls_res["power"],
        best_period=bls_res["best_period"],
        best_t0=bls_res["best_t0"],
        best_duration=bls_res["best_duration"],
        best_depth=bls_res["best_depth"],
        bls_snr=bls_res["bls_snr"],
        phase=phase,
        phase_flux=phase_flux,
        global_phase=views["global_phase"],
        global_flux_binned=views["global_flux_binned"],
        local_phase=views["local_phase"],
        local_flux_binned=views["local_flux_binned"],
        global_view=views["global_view"],
        local_view=views["local_view"],
        local_half_width=views["local_half_width"],
    )


def load_light_curve_csv(csv_path_or_buffer: Any) -> tuple[np.ndarray, np.ndarray]:
    """Load a light curve CSV containing 'time' and 'flux' columns (case-insensitive)."""
    df = pd.read_csv(csv_path_or_buffer)
    col_map = {c.strip().lower(): c for c in df.columns}
    if "time" not in col_map or "flux" not in col_map:
        raise ValueError(
            f"CSV must contain 'time' and 'flux' columns. Found: {list(df.columns)}"
        )
    time = pd.to_numeric(df[col_map["time"]], errors="coerce").to_numpy(dtype=np.float64)
    flux = pd.to_numeric(df[col_map["flux"]], errors="coerce").to_numpy(dtype=np.float64)
    return time, flux
