"""The one data model: a time-resolved spectrum Z(t, λ), kept per round.

TA and Kerr-gated TRPL differ only in their signal (ΔA in mOD vs counts per second) and in the extra curves
they carry (background, intensity response, IRF). Every importer produces a Dataset, every processing step takes
a Dataset and returns a new one, and every view, fit and export reads a Dataset.

data[r, i, j] is round r at delay t[i] and wavelength wl[j]. NaN marks a point that is missing or excluded
(saturated, masked, outside a chirp-shifted grid). A round that is switched off stays in `data` with
round_used[r] False, so switching it back on needs no re-import.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np

KINDS = ('TA', 'TRPL')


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
    def z(self) -> np.ndarray:
        """Mean over the rounds in use, ignoring NaN; NaN where no round has a value."""
        chosen = self.data[self.round_used]
        if not len(chosen):
            return np.full(self.data.shape[1:], np.nan)
        with np.errstate(invalid='ignore'), _quiet():
            return np.nanmean(chosen, axis=0)

    @property
    def sigma(self) -> np.ndarray | None:
        """Standard error of the mean between rounds; None with fewer than two rounds in use."""
        chosen = self.data[self.round_used]
        if len(chosen) < 2:
            return None
        n = np.sum(np.isfinite(chosen), axis=0)
        with np.errstate(invalid='ignore', divide='ignore'), _quiet():
            sd = np.nanstd(chosen, axis=0, ddof=1)
            return np.where(n >= 2, sd / np.sqrt(np.maximum(n, 1)), np.nan)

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
        """Resampled onto the common delay axis so every column shares physical time (linear interpolation;
        NaN where a column was not measured). For maps, spectra and exports only: fits read the measured grid."""
        if not self.has_shift:
            return self
        shift = self.t_shift
        data = np.full_like(self.data, np.nan)
        for r in range(self.n_rounds):
            for j in range(len(self.wl)):
                col = self.data[r, :, j]; ok = np.isfinite(col)
                if ok.sum() >= 2:
                    data[r, :, j] = np.interp(self.t + shift[j], self.t[ok], col[ok], left=np.nan, right=np.nan)
        aux = {k: v for k, v in self.aux.items() if k != 't_shift'}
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


def nearest(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(np.asarray(axis) - value)))
