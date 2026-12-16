"""The one data model: a time-resolved spectrum Z(t, λ), kept per round.

TA and Kerr-gated TRPL differ only in their signal (ΔA in mOD vs counts per second) and in the extra curves
they carry (background, intensity response, IRF). Every importer produces a Dataset, every processing step takes
a Dataset and returns a new one, and every view, fit and export reads a Dataset.

data[r, i, j] is round r at delay t[i] and wavelength wl[j]. NaN marks a point that is missing or excluded
(saturated, masked, outside a chirp-shifted grid). A round that is switched off stays in `data` with
round_used[r] False, so switching it back on needs no re-import.

Per-round bookkeeping that steps carry along with the data (in aux, cut and reordered with it):
  frame_counts[r, i]   frames averaged into round r at delay i (Kerr files); with meta['round_weighting'] =
                       'frames' the rounds are pooled by frame (Kerr Studio's rule) instead of weighted equally
  frame_baseline[r, i] each point's mean frame baseline (raw counts)
  saturated[r, i, j]   a frame of that point had pixel j at full scale; with meta['saturation'] = 'window' a
                       kinetics window drops the whole point of that round when any of its pixels is saturated
"""
from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass, field, replace
import numpy as np

KINDS = ('TA', 'TRPL')
AUX_ROUND_T = ('frame_baseline', 'frame_counts')     # (nr, nt)
AUX_ROUND_T_WL = ('saturated',)                        # (nr, nt, nw)


@dataclass(frozen=True)
class Signal:
    name: str           # 'ΔA', 'PL intensity'
    unit: str           # 'mOD', 'counts s⁻¹'

    @property
    def label(self) -> str:
        return f'{self.name} ({self.unit})' if self.unit else self.name


TA_SIGNAL = Signal('ΔA', 'mOD')
TRPL_SIGNAL = Signal('PL intensity', 'counts s⁻¹')


@dataclass(frozen=True)
class Dataset:
    t: np.ndarray                    # (nt,) delay; unit in t_unit
    wl: np.ndarray                   # (nw,) spectral axis; unit in wl_unit
    data: np.ndarray                 # (nr, nt, nw)
    kind: str = 'TA'
    signal: Signal = TA_SIGNAL
    t_unit: str = 'ps'
    wl_unit: str = 'nm'
    round_used: np.ndarray | None = None      # (nr,) bool
    name: str = ''
    meta: dict = field(default_factory=dict)  # sample, excitation_nm, fluence, temperature_K, polarization, source, …
    aux: dict = field(default_factory=dict)   # 'background', 'response', 'irf': 1-D arrays on wl (or t for irf)
    log: tuple = ()                           # one line per step: what it did and what it found

    def __post_init__(self):
        t = np.asarray(self.t, dtype=float); wl = np.asarray(self.wl, dtype=float)
        data = np.asarray(self.data, dtype=float)
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or data.shape[1:] != (len(t), len(wl)):
            raise ValueError(f'data shape {data.shape} does not match t ({len(t)}) × wl ({len(wl)})')
        if self.kind not in KINDS:
            raise ValueError(f'kind must be one of {KINDS}')
        used = np.ones(len(data), bool) if self.round_used is None else np.asarray(self.round_used, bool)
        if used.shape != (len(data),):
            raise ValueError('round_used must have one entry per round')
        object.__setattr__(self, 't', t)
        object.__setattr__(self, 'wl', wl)
        object.__setattr__(self, 'data', data)
        object.__setattr__(self, 'round_used', used)

    # ---- derived views ---------------------------------------------------------------------------------
    @property
    def n_rounds(self) -> int:
        return len(self.data)

    @property
    def rounds_in_use(self) -> list[int]:
        return [int(r) for r in np.flatnonzero(self.round_used)]

    @property
    def round_weights(self) -> np.ndarray | None:
        """(nr, nt) weights for pooling rounds: the frame counts when meta['round_weighting'] is 'frames'
        (Kerr Studio's rule: every kept frame counts once), else None (rounds weighted equally)."""
        if self.meta.get('round_weighting') != 'frames' or 'frame_counts' not in self.aux:
            return None
        w = np.asarray(self.aux['frame_counts'], float)
        return w if w.shape == self.data.shape[:2] else None

    @cached_property
    def round_correlations(self):
        from .steps import _correlations
        result = _correlations(self.data)
        result.setflags(write=False)
        return result

    @cached_property
    def z(self) -> np.ndarray:
        """Mean over the rounds in use, ignoring NaN (frame-weighted when round_weights is set); NaN where no
        round has a value."""
        w = self.round_weights
        # A frozen dataset is replaced on every processing change. Its map,
        # spectra and cursor all share the same mean until then.
        values = self.data if self.round_used.all() else self.data[self.round_used]
        z = mean_rounds(values, None if w is None else w[self.round_used])
        z.setflags(write=False)
        return z

    @property
    def sigma(self) -> np.ndarray | None:
        """Standard error of the mean between rounds (rounds weighted equally); None with fewer than two rounds."""
        return se_rounds(self.data[self.round_used])

    @property
    def t_shift(self) -> np.ndarray:
        """Chirp: per column, the measured delay at which physical time zero occurs. Column j's physical time is
        t − t_shift[j]. Steps never resample for it; fits use it analytically, views and exports call aligned()."""
        s = self.aux.get('t_shift')
        return np.zeros(len(self.wl)) if s is None else np.asarray(s, float)

    @property
    def has_shift(self) -> bool:
        return bool(np.any(self.t_shift != 0))

    def aligned(self) -> 'Dataset':
        """Resampled onto the common delay axis so every column shares physical time (linear interpolation
        between neighbouring measured points). A resampled point is NaN unless both measured points around it are
        finite, so a missing, masked or saturated point is never bridged. For maps, spectra and exports only:
        fits read the measured grid."""
        if not self.has_shift:
            return self
        shift = self.t_shift
        data = np.full_like(self.data, np.nan)
        sat = self.aux.get('saturated')
        new_sat = None if sat is None else np.zeros(np.shape(sat), bool)
        for j in range(len(self.wl)):
            x = self.t + shift[j]
            inside = (x >= self.t[0]) & (x <= self.t[-1])
            for r in range(self.n_rounds):
                col = self.data[r, :, j]; ok = np.isfinite(col)
                if ok.sum() < 2:
                    continue
                valid = np.interp(x, self.t, ok.astype(float)) > 1 - 1e-9
                values = np.interp(x, self.t[ok], col[ok])
                data[r, :, j] = np.where(valid & inside, values, np.nan)
                if new_sat is not None:
                    new_sat[r, :, j] = np.interp(x, self.t, np.asarray(sat[r, :, j], float)) > 0
        aux = {k: v for k, v in self.aux.items() if k != 't_shift'}
        if new_sat is not None:
            aux['saturated'] = new_sat
        return self.with_('Resampled onto the chirp-corrected delay axis (for display/export)', data=data, aux=aux)

    def with_(self, note: str | None = None, **changes) -> 'Dataset':
        """A copy with some fields replaced and, if given, one more log line."""
        if note:
            changes['log'] = self.log + (note,)
        return replace(self, **changes)

    def summary(self) -> str:
        rounds = f'{self.n_rounds} round' + ('s' if self.n_rounds != 1 else '')
        if self.n_rounds != len(self.rounds_in_use):
            rounds += f' ({len(self.rounds_in_use)} used)'
        return (f'{self.kind} · {len(self.t)} delays × {len(self.wl)} {self.wl_unit} · {rounds} · '
                f'{self.t.min():g}…{self.t.max():g} {self.t_unit} · {self.wl.min():.1f}…{self.wl.max():.1f} {self.wl_unit}')


class _quiet:
    """Silence numpy's 'mean of empty slice' warnings for all-NaN columns."""
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings(); self._w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


def mean_rounds(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Mean over axis 0 (rounds), ignoring NaN. weights (nr, nt) pool the rounds by them (e.g. frame counts)."""
    values = np.asarray(values, float)
    if not len(values):
        return np.full(values.shape[1:], np.nan)
    if weights is None:
        with np.errstate(invalid='ignore'), _quiet():
            return np.nanmean(values, axis=0)
    w = np.asarray(weights, float).reshape(weights.shape + (1,) * (values.ndim - 2))
    ok = np.isfinite(values)
    w = np.where(ok, np.broadcast_to(w, values.shape), 0.0)
    total = w.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(total > 0, (np.where(ok, values, 0.0) * w).sum(axis=0) / np.where(total > 0, total, 1), np.nan)


def se_rounds(values: np.ndarray) -> np.ndarray | None:
    """Between-round standard error of the mean over axis 0; None with fewer than two rounds."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return None
    n = np.sum(np.isfinite(values), axis=0)
    with np.errstate(invalid='ignore', divide='ignore'), _quiet():
        sd = np.nanstd(values, axis=0, ddof=1)
        return np.where(n >= 2, sd / np.sqrt(np.maximum(n, 1)), np.nan)


def nearest(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(np.asarray(axis) - value)))
