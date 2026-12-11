"""Cuts through Z(t, λ): kinetics at a wavelength window, spectra at a delay window, and normalization.

Kinetics are read on the measured delays, with the time axis moved by the window's t0(λ) (no resampling), so
they can be fitted directly. Spectra and integrals need every column at the same physical time and are taken
from the aligned (resampled) view.
"""
from __future__ import annotations

import numpy as np

from .model import Dataset, _quiet, nearest


def _window_cols(ds: Dataset, center: float, half_width: float) -> np.ndarray:
    cols = np.abs(ds.wl - center) <= half_width
    if not cols.any():
        cols = np.zeros(len(ds.wl), bool); cols[nearest(ds.wl, center)] = True
    return cols


def kinetics(ds: Dataset, center: float, half_width: float = 2.0) -> dict:
    """Mean over the columns within center ± half_width (at least the nearest column). Returns t (physical time:
    the measured delays minus the window's mean t0(λ)), y (mean of the rounds in use), sigma (between-round
    standard error, or None) and per-round traces. The chirp spread inside the window is reported, not resampled."""
    cols = _window_cols(ds, center, half_width)
    shift = ds.t_shift[cols]
    with _quiet():
        per_round = np.nanmean(ds.data[:, :, cols], axis=2)          # (nr, nt)
        used = per_round[ds.round_used]
        y = np.nanmean(used, axis=0)
        sigma = None
        if len(used) >= 2:
            n = np.sum(np.isfinite(used), axis=0)
            sigma = np.where(n >= 2, np.nanstd(used, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)), np.nan)
    return dict(t=ds.t - float(shift.mean()), y=y, sigma=sigma, rounds=per_round, round_used=ds.round_used,
                center=float(ds.wl[cols].mean()), columns=int(cols.sum()), t0_spread=float(np.ptp(shift)),
                label=f'{center:g} {ds.wl_unit}')


def spectrum(ds: Dataset, delay: float, rel_width: float = 0.05, min_half_width: float = 0.0) -> dict:
    """Mean over delays within delay ± max(rel_width·|delay|, min_half_width) (at least the nearest delay)."""
    ds = ds.aligned()
    half = max(abs(delay) * rel_width, min_half_width)
    rows = np.abs(ds.t - delay) <= half
    if not rows.any():
        rows = np.zeros(len(ds.t), bool); rows[nearest(ds.t, delay)] = True
    z = ds.z
    with _quiet():
        y = np.nanmean(z[rows], axis=0)
    sig = ds.sigma
    s = None
    if sig is not None:
        with _quiet():
            s = np.sqrt(np.nanmean(sig[rows] ** 2, axis=0) / rows.sum())
    return dict(wl=ds.wl, y=y, sigma=s, delay=float(ds.t[rows].mean()), rows=int(rows.sum()),
                label=f'{delay:g} {ds.t_unit}')


def integrate(ds: Dataset, wl_min: float, wl_max: float) -> dict:
    """Spectrally integrated signal vs delay (trapezoid over the finite columns of the window)."""
    ds = ds.aligned()
    cols = (ds.wl >= wl_min) & (ds.wl <= wl_max)
    z = ds.z[:, cols]; w = ds.wl[cols]
    y = np.array([np.trapezoid(row[np.isfinite(row)], w[np.isfinite(row)]) if np.isfinite(row).sum() > 1 else np.nan
                  for row in z])
    return dict(t=ds.t, y=y, label=f'∫ {wl_min:g}–{wl_max:g} {ds.wl_unit}')


NORMALIZE = ('none', 'peak', 'point', 'area')


def normalize(x, y, mode='none', at=None):
    """Scale a curve for comparison. TA curves are bipolar, so every mode uses magnitudes and keeps the sign:
      peak   divide by max |y|                 (the largest excursion becomes ±1)
      point  divide by |y| at x = at            (nearest point; a value near 0 is refused)
      area   divide by ∫ |y| dx                 (never by ∫ y, which cancels for GSB + ESA)
    Returns (scaled y, factor)."""
    y = np.asarray(y, float); x = np.asarray(x, float)
    ok = np.isfinite(y)
    if mode == 'none' or not ok.any():
        return y, 1.0
    if mode == 'peak':
        f = float(np.nanmax(np.abs(y)))
    elif mode == 'point':
        if at is None:
            raise ValueError('Normalization at a point needs its position')
        f = float(abs(y[nearest(x, at)]))
        if not f > 1e-6 * float(np.nanmax(np.abs(y))):
            raise ValueError('The curve is ~0 at that point; pick another')
    elif mode == 'area':
        f = float(np.trapezoid(np.abs(y[ok]), x[ok]))
    else:
        raise ValueError(f'mode must be one of {NORMALIZE}')
    if not f > 0:
        raise ValueError('Nothing to normalize by (all zero)')
    return y / f, f
