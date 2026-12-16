"""Cuts through Z(t, λ): kinetics at a wavelength window, spectra at a delay window, and normalization.

Kinetics are read on the measured delays, with the time axis moved by the window's t0(λ) (no resampling), so
they can be fitted directly. Spectra and integrals need every column at the same physical time and are taken
from the aligned (resampled) view.
"""
from __future__ import annotations

import numpy as np

from .model import Dataset, _quiet, nearest, mean_rounds, se_rounds


def window_mask(ds: Dataset, center: float, half_width: float) -> np.ndarray:
    """Columns inside the closed interval, without the nearest-channel fallback."""
    # Midpoint ± radius reconstructed from reciprocal coordinates can miss an endpoint by a few ulps.
    tol = 8 * np.finfo(float).eps * max(abs(center), abs(half_width), 1.)
    return np.abs(ds.wl - center) <= half_width + tol


def _window_cols(ds: Dataset, center: float, half_width: float) -> np.ndarray:
    cols = window_mask(ds, center, half_width)
    if not cols.any():
        cols = np.zeros(len(ds.wl), bool); cols[nearest(ds.wl, center)] = True
    return cols


def kinetics(ds: Dataset, center: float, half_width: float = 2.0) -> dict:
    """Mean over the columns within center ± half_width (at least the nearest column). Returns t (physical time:
    the measured delays minus the window's mean t0(λ)), y (rounds pooled as ds.round_weights says), sigma
    (between-round standard error, or None) and per-round traces. The chirp spread inside the window is reported
    (t0_spread), not resampled. With meta['saturation'] = 'window', a round's point is dropped when any pixel in
    the window was saturated there (Kerr Studio's rule)."""
    cols = _window_cols(ds, center, half_width)
    shift = ds.t_shift[cols]
    with _quiet():
        per_round = np.nanmean(ds.data[:, :, cols], axis=2)          # (nr, nt)
    dropped = 0
    sat = ds.aux.get('saturated')
    if ds.meta.get('saturation') == 'window' and sat is not None and np.shape(sat) == ds.data.shape:
        hit = np.asarray(sat)[:, :, cols].any(axis=2)
        dropped = int((hit & np.isfinite(per_round))[ds.round_used].sum())
        per_round = np.where(hit, np.nan, per_round)
    w = ds.round_weights
    y = mean_rounds(per_round[ds.round_used], None if w is None else w[ds.round_used])
    sigma = se_rounds(per_round[ds.round_used])
    return dict(t=ds.t - float(shift.mean()), y=y, sigma=sigma, rounds=per_round, round_used=ds.round_used,
                center=float(ds.wl[cols].mean()), columns=int(cols.sum()), t0_spread=float(np.ptp(shift)),
                saturated_dropped=dropped, weighting='frames' if w is not None else 'rounds',
                label=f'{center:g} {ds.wl_unit}')


def spectrum(ds: Dataset, delay: float, rel_width: float = 0.05, min_half_width: float = 0.0, *,
             with_sigma: bool = True) -> dict:
    """Mean over delays within delay ± max(rel_width·|delay|, min_half_width) (at least the nearest delay).
    sigma: each round's spectrum is averaged over the window first, then the between-round standard error is
    taken, so an offset shared by a round's delays is not treated as independent noise."""
    ds = ds.aligned()
    y, rows = mean_spectrum(ds.t, ds.z, delay, rel_width, min_half_width)
    with _quiet():
        sigma = None
        if with_sigma:
            per_round = np.nanmean(ds.data[:, rows], axis=1)
            sigma = se_rounds(per_round[ds.round_used])
    return dict(wl=ds.wl, y=y, sigma=sigma, delay=float(ds.t[rows].mean()),
                rows=int(rows.sum()), label=f'{delay:g} {ds.t_unit}')


def mean_spectrum(t, z, delay, rel_width=0.05, min_half_width=0.0):
    """Slice an already aligned round mean. Return the signal and the selected delay mask."""
    half = max(abs(delay) * rel_width, min_half_width)
    rows = np.abs(t - delay) <= half
    if not rows.any():
        rows = np.zeros(len(t), bool); rows[nearest(t, delay)] = True
    with _quiet():
        return np.nanmean(z[rows], axis=0), rows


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
