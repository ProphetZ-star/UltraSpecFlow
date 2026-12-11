"""Generic matrix text files (CSV / TXT / DAT) → Dataset.

Layout: the first row holds the axis values of the columns, the first column the axis values of the rows; the
top-left cell is a label (e.g. 'Delay (ps)') or empty. Separators: comma, semicolon, tab or spaces. Header
cells may carry units ('640 nm', '1.1 ps'). Lines starting with # ; % are comments.

Orientation 'auto' decides which axis is time:
  - a top-left label naming time/delay means rows are delays; one naming wavelength/energy means columns are;
  - otherwise header cells with a time unit (ps, fs, ns) mean columns are delays;
  - otherwise rows are delays (the usual TA export, and the NatureStyle / SimData ta format).
Times are converted to ps from fs / ns / µs when the unit is written in the label or header.
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np

from ..model import Dataset, TA_SIGNAL, TRPL_SIGNAL, Signal
from .kerr_h5 import sha256

NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
TIME_UNITS = {'fs': 1e-3, 'ps': 1.0, 'ns': 1e3, 'us': 1e6, 'µs': 1e6, 'μs': 1e6}


def _split(line: str) -> list[str]:
    for sep in (',', ';', '\t'):
        if sep in line:
            return [c.strip() for c in line.split(sep)]
    return line.split()


def _number(cell: str) -> float | None:
    m = NUMBER.search(cell.replace('−', '-'))
    return float(m.group()) if m else None


def _time_scale(text: str) -> float | None:
    m = re.search(r'\b(fs|ps|ns|us|µs|μs)\b', text)
    return TIME_UNITS[m.group(1)] if m else None


def read_columns(path, x_col: int = 0, y_col: int = 1):
    """Two numeric columns from a delimited text file (header lines and non-numeric rows are skipped): an
    intensity response (wavelength, R) or a measured IRF (time, counts). Returns (x, y) sorted by x."""
    xs, ys = [], []
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        cells = _split(line.strip())
        if len(cells) <= max(x_col, y_col):
            continue
        try:
            x = float(cells[x_col].replace('−', '-')); y = float(cells[y_col].replace('−', '-'))
        except ValueError:
            continue
        xs.append(x); ys.append(y)
    if len(xs) < 2:
        raise ValueError(f'{Path(path).name}: fewer than two numeric rows')
    x = np.asarray(xs); y = np.asarray(ys); order = np.argsort(x)
    return x[order], y[order]


def read_matrix(path, kind: str = 'TA', orientation: str = 'auto', signal: Signal | None = None,
                name: str | None = None) -> Dataset:
    path = Path(path)
    lines = [ln.strip() for ln in path.read_text(encoding='utf-8-sig', errors='replace').splitlines()]
    lines = [ln for ln in lines if ln and ln[0] not in '#;%']
    if len(lines) < 3:
        raise ValueError(f'{path.name}: needs a header row and at least two data rows')
    header = _split(lines[0])
    label, cells = header[0], header[1:]
    col_axis = [_number(c) for c in cells]
    rows = []
    for ln in lines[1:]:
        parts = _split(ln)
        try:
            values = [float(p.replace('−', '-')) if p not in ('', 'nan', 'NaN') else np.nan for p in parts]
        except ValueError:
            continue
        if len(values) >= 2:
            rows.append(values)
    width = len(cells) + 1
    rows = [r[:width] + [np.nan] * (width - len(r)) for r in rows]
    body = np.asarray(rows, float)
    keep_cols = [i for i, v in enumerate(col_axis) if v is not None]
    if len(keep_cols) < 1 or len(body) < 2:
        raise ValueError(f'{path.name}: could not read a numeric matrix')
    col_axis = np.asarray([col_axis[i] for i in keep_cols], float)
    row_axis = body[:, 0]
    z = body[:, [i + 1 for i in keep_cols]]

    low = label.lower()
    if orientation == 'auto':
        if any(w in low for w in ('delay', 'time')):
            orientation = 'rows_are_delays'
        elif any(w in low for w in ('wavelength', 'energy', 'wavenumber', 'nm', 'ev')):
            orientation = 'columns_are_delays'
        elif any(_time_scale(c) for c in cells):
            orientation = 'columns_are_delays'
        else:
            orientation = 'rows_are_delays'
    if orientation == 'columns_are_delays':
        t, wl, z = col_axis, row_axis, z.T
        scale = next((s for s in (_time_scale(c) for c in cells) if s), None) or 1.0
    elif orientation == 'rows_are_delays':
        t, wl = row_axis, col_axis
        scale = _time_scale(label) or 1.0
    else:
        raise ValueError("orientation must be 'auto', 'rows_are_delays' or 'columns_are_delays'")
    t = t * scale
    ot, ow = np.argsort(t), np.argsort(wl)
    t, wl, z = t[ot], wl[ow], z[np.ix_(ot, ow)]
    if np.any(np.diff(t) == 0):
        raise ValueError(f'{path.name}: repeated delay values')
    if isinstance(signal, dict):            # project files store the signal as JSON
        signal = Signal(**signal)
    elif isinstance(signal, (list, tuple)):
        signal = Signal(*signal)
    sig = signal or (TA_SIGNAL if kind == 'TA' else TRPL_SIGNAL)
    note = (f'Imported matrix {path.name}: {len(t)} delays × {len(wl)} columns '
            f'({orientation.replace("_", " ")}; time scale ×{scale:g} to ps)')
    return Dataset(t=t, wl=wl, data=z[None], kind=kind, signal=sig, t_unit='ps', wl_unit='nm', name=name or path.stem,
                   meta=dict(source=str(path), source_sha256=sha256(path), importer='matrix', orientation=orientation),
                   log=(note,))
