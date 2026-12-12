"""Generic matrix text files (CSV / TXT / DAT) → Dataset.

Layout: the first row holds the axis values of the columns, the first column the axis values of the rows; the
top-left cell is a label (e.g. 'Delay (ps)') or empty. Separators: comma, semicolon, tab or spaces. Header
cells may carry units ('640 nm', '1.1 ps'). Lines starting with # ; % are comments.

Orientation 'auto' decides which axis is time:
  - a top-left label naming time/delay means rows are delays; one naming wavelength/energy means columns are;
  - otherwise header cells with a time unit (ps, fs, ns) mean columns are delays;
  - otherwise rows are delays (the usual TA export, and the NatureStyle / SimData ta format).
Units. Times are converted to ps from fs / ns / µs, cell by cell when the header cells carry units
('0.5ns, 1ps, 2ps' → 500, 1, 2 ps); a header where some delay cells have a unit and others not is refused.
The spectral axis is nm unless the label or header says eV or cm⁻¹. Both can be set explicitly (t_unit,
wl_unit), and the import page shows what was detected.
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


_UNIT = r'(?<![A-Za-z])({})(?![A-Za-z])'


def _time_scale(text: str) -> float | None:
    m = re.search(_UNIT.format('fs|ps|ns|us|µs|μs'), text)
    return TIME_UNITS[m.group(1)] if m else None


def _spectral_unit(text: str) -> str | None:
    low = text.lower()
    if re.search(_UNIT.format('ev'), low) or 'energy' in low:
        return 'eV'
    if re.search(r'cm\s*(?:-1|⁻¹|\^-1)', low) or 'wavenumber' in low:
        return 'cm⁻¹'
    if re.search(_UNIT.format('nm'), low) or 'wavelength' in low:
        return 'nm'
    return None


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


def _number_or_none(cell: str):
    try:
        return float(cell.replace('−', '-'))
    except ValueError:
        return None


def read_irf(path, unit: str = 'auto'):
    """A measured IRF (time, counts) with its times in ps. unit 'auto' reads the unit from the header ('Time (fs)');
    a file without one is refused rather than guessed, so 200 fs never enters a fit as 200 ps."""
    if unit == 'auto':
        head = ' '.join(ln for ln in Path(path).read_text(encoding='utf-8', errors='replace').splitlines()[:5]
                        if ln.strip() and _number_or_none(_split(ln.strip())[0]) is None)
        scale = _time_scale(head)
        if scale is None:
            raise ValueError(f'{Path(path).name}: no time unit in the header (e.g. "Time (ps)"); choose the unit')
    elif unit in TIME_UNITS:
        scale = TIME_UNITS[unit]
    else:
        raise ValueError(f'IRF unit must be auto or one of {", ".join(TIME_UNITS)}')
    t, y = read_columns(path)
    return t * scale, y


def _axis_settings(path, header, keep_cols, orientation, t_unit, wl_unit, row_count):
    label, cells = header[0], header[1:]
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
    cells_kept = [cells[i] for i in keep_cols]
    if orientation == 'columns_are_delays':
        scales = [_time_scale(c) for c in cells_kept]
        wl_found = _spectral_unit(label)
    elif orientation == 'rows_are_delays':
        scales = [_time_scale(label)] * row_count
        wl_found = _spectral_unit(' '.join(cells_kept[:3])) or _spectral_unit(re.split(r'[/\\]', label)[-1])
    else:
        raise ValueError("orientation must be 'auto', 'rows_are_delays' or 'columns_are_delays'")
    given = [x for x in scales if x is not None]
    if t_unit != 'auto':
        if t_unit not in TIME_UNITS:
            raise ValueError(f't_unit must be auto or one of {", ".join(TIME_UNITS)}')
        scales = [TIME_UNITS[t_unit]] * len(scales)
        t_note = f'times in {t_unit} (set)'
    else:
        if given and len(given) != len(scales):
            raise ValueError(f'{path.name}: some delay headers carry a time unit and others not; set the time unit')
        scales = [x if x is not None else 1.0 for x in scales]
        t_note = 'times in ps (no unit written: assumed)' if not given else (
            'times converted to ps per header cell' if len(set(given)) > 1 else
            f'times ×{given[0]:g} to ps (unit from the header)')
    unit = wl_unit if wl_unit != 'auto' else (wl_found or 'nm')
    if unit not in ('nm', 'eV', 'cm⁻¹'):
        raise ValueError("wl_unit must be auto, nm, eV or cm⁻¹")
    wl_note = f'spectral axis in {unit}' + (' (assumed)' if wl_unit == 'auto' and not wl_found else '')
    names = {1e-3: 'fs', 1.: 'ps', 1e3: 'ns', 1e6: 'µs'}
    time = '+'.join(names[value] for value in sorted(set(scales)))
    if t_unit == 'auto' and not given:
        time += '*'
    spectral = unit + ('*' if wl_unit == 'auto' and not wl_found else '')
    return orientation, scales, unit, t_note, wl_note, (time, spectral)


def matrix_units(path, orientation='auto', t_unit='auto', wl_unit='auto'):
    """Read only the header, applying exactly the same choices as read_matrix."""
    path = Path(path)
    with path.open(encoding='utf-8-sig', errors='replace') as source:
        line = next((s for line in source if (s := line.strip()) and s[0] not in '#;%'), '')
    header = _split(line)
    keep = [i for i, cell in enumerate(header[1:]) if _number(cell) is not None]
    if not keep:
        raise ValueError('无法从表头识别坐标')
    return _axis_settings(path, header, keep, orientation, t_unit, wl_unit, 1)[-1]


def read_matrix(path, kind: str = 'TA', orientation: str = 'auto', signal: Signal | None = None,
                name: str | None = None, t_unit: str = 'auto', wl_unit: str = 'auto', cancel=None) -> Dataset:
    path = Path(path)
    lines = [ln.strip() for ln in path.read_text(encoding='utf-8-sig', errors='replace').splitlines()]
    lines = [ln for ln in lines if ln and ln[0] not in '#;%']
    if len(lines) < 3:
        raise ValueError(f'{path.name}: needs a header row and at least two data rows')
    header = _split(lines[0])
    cells = header[1:]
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

    orientation, scales, unit, t_note, wl_note, source_units = _axis_settings(
        path, header, keep_cols, orientation, t_unit, wl_unit, len(body))
    if orientation == 'columns_are_delays':
        t, wl, z = col_axis, row_axis, z.T
    else:
        t, wl = row_axis, col_axis
    t = t * np.asarray(scales, float)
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
            f'({orientation.replace("_", " ")}; {t_note}; {wl_note})')
    return Dataset(t=t, wl=wl, data=z[None], kind=kind, signal=sig, t_unit='ps', wl_unit=unit, name=name or path.stem,
                   meta=dict(source=str(path), source_sha256=sha256(path, cancel=cancel), importer='matrix', orientation=orientation,
                             source_units=source_units, units_detected=f'{t_note}; {wl_note}'),
                   log=(note,))
