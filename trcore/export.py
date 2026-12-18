"""Results → CSV files in the formats the NatureStyle presets read, plus the figure jobs that draw them.

UltraSpecFlow implements no figure styling. It writes each figure's data exactly as the matching preset expects
(the SimData formats), sets axis titles from the dataset's signal, and hands the jobs to NatureStyle's
plot_batch.batch() in the Python that runs the Origin MCP server. Publication figures need Origin; without it
the CSV files and jobs.json are still written and can be drawn later.

Two kinds of output. Figure tables are what a NatureStyle preset can read: its read_csv parses every cell as a
number. A missing series standard error is marked nan and excluded only from error bars. Columns that are NaN everywhere are left out; in a map, a delay row
with a few isolated gaps (≤ 5 % of its columns) has them filled from the neighbouring wavelengths for the
drawing, and a row with more is left out. Every writer returns what it filled or dropped, and the interface shows
it. Data tables (full_map, fit_data) keep every point, with empty cells where there is no value: they are the
record, not a drawing input. Exports are taken from the chirp-aligned view (resampled), like the maps on screen;
fits never are.

recommended_preset() maps what is being drawn and the data kind to a preset (TA kinetics → kinetics_fit or
linlog_kinetics; a TRPL decay fit → decay_residuals; maps → ta_map with a diverging scale for TA and a
sequential one from 0 for TRPL). Writers take time_unit ('ps', 'ns' or None = auto: ns for TRPL spanning
more than 2000 ps); values, headers and titles are converted, the dataset is not.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

from .model import Dataset
from .slices import kinetics, spectrum, normalize as _normalize

HERE = Path(__file__).resolve().parent
DEFAULT_NATURESTYLE = HERE.parent.parent / 'NatureStyle'
DEFAULT_MCP_PYTHON = Path(r'C:\Users\prozh\Documents\Codex\MCP\originlab-mcp\.venv\Scripts\python.exe')

# Origin rich-text: \g() Greek, \i() italic, \+() superscript
_ORIGIN_NAMES = {'ΔA': r'\g(D)\i(A)', 'ΔT/T': r'\g(D)\i(T)/\i(T)', 'PL intensity': 'PL intensity'}
_ORIGIN_UNITS = {'counts s⁻¹': r'counts s\+(-1)', 'mOD': 'mOD', 'OD': 'OD', 'a.u.': 'a.u.', '%': '%'}


def origin_title(name: str, unit: str) -> str:
    n = _ORIGIN_NAMES.get(name, name); u = _ORIGIN_UNITS.get(unit, unit)
    return f'{n} ({u})' if u else n


def axis_titles(ds: Dataset, t_unit: str | None = None) -> dict:
    x = 'Wavelength (nm)' if ds.wl_unit == 'nm' else ('Energy (eV)' if ds.wl_unit == 'eV' else 'Pixel')
    return dict(wl=x, t=f'Time delay ({t_unit or ds.t_unit})', signal=origin_title(ds.signal.name, ds.signal.unit))


_TIME_FACTORS = {'fs': 1e-3, 'ps': 1.0, 'ns': 1e3, 'µs': 1e6}


def time_unit_for(ds: Dataset, time_unit: str | None = None) -> tuple[float, str]:
    """(divide ds.t by this, unit). None/'auto': ns for TRPL data reaching beyond 2000 ps, else the data's unit."""
    if time_unit in (None, 'auto'):
        long = ds.kind == 'TRPL' and ds.t_unit == 'ps' and np.nanmax(ds.t) > 2000
        time_unit = 'ns' if long else ds.t_unit
    if time_unit not in _TIME_FACTORS or ds.t_unit not in _TIME_FACTORS:
        raise ValueError(f'time unit must be one of {", ".join(_TIME_FACTORS)}')
    return _TIME_FACTORS[time_unit] / _TIME_FACTORS[ds.t_unit], time_unit


RECOMMENDED = {
    ('map', 'TA'): 'ta_map', ('map', 'TRPL'): 'ta_map',
    ('spectra', 'TA'): 'spectra_lines', ('spectra', 'TRPL'): 'spectra_lines',
    ('kinetics', 'TA'): 'linlog_kinetics', ('kinetics', 'TRPL'): 'linlog_kinetics',
    ('fit', 'TA'): 'kinetics_fit', ('fit', 'TRPL'): 'decay_residuals',
    ('peaks', 'TA'): 'spectral_peak_fit', ('peaks', 'TRPL'): 'spectral_peak_fit',
    ('components', 'TA'): 'component_spectra', ('components', 'TRPL'): 'component_spectra',
    ('series', 'TA'): 'series_trend', ('series', 'TRPL'): 'series_trend',
}


def recommended_preset(what: str, kind: str) -> str:
    """The NatureStyle preset for a figure of `what` ('map', 'spectra', 'kinetics', 'fit', 'components',
    'series') from data of `kind` ('TA' or 'TRPL')."""
    return RECOMMENDED[(what, kind)]


@dataclass
class FigureJob:
    preset: str
    files: list                 # one path, or several for spectra_lines
    options: dict = field(default_factory=dict)
    name: str | None = None
    title: str = ''             # shown in the job list
    dataset: str = ''           # dataset name it came from

    def to_dict(self):
        d = asdict(self); d['files'] = [str(Path(f).resolve()) for f in self.files]; return d


def _write(path: Path, header: list[str], rows: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([f'{v:.7g}' for v in row])
    return path


def _num(v: float) -> str:
    return f'{v:.4g}'


def _finite_rows(table: np.ndarray) -> tuple[np.ndarray, int]:
    ok = np.isfinite(table).all(axis=1)
    return table[ok], int((~ok).sum())


def _fill_sparse_rows(z: np.ndarray, x: np.ndarray, max_fraction: float = 0.05) -> tuple[np.ndarray, int]:
    """For drawing only: in rows with at most max_fraction missing points, fill them by linear interpolation along
    x (nearest value at the edges). Returns the filled copy and the number of points filled."""
    z = z.copy(); filled = 0
    for i, row in enumerate(z):
        bad = ~np.isfinite(row)
        if bad.any() and bad.sum() <= max_fraction * len(row) and (~bad).sum() >= 2:
            z[i, bad] = np.interp(x[bad], x[~bad], row[~bad]); filled += int(bad.sum())
    return z, filled


def _write_sparse(path: Path, header: list[str], table: np.ndarray, precision=7) -> Path:
    """Like _write, with empty cells for NaN (data tables, not figure input)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in table:
            w.writerow(['' if not np.isfinite(v) else format(v, f'.{precision}g') for v in row])
    return path


def full_map(ds: Dataset, path, time_unit: str | None = None) -> Path:
    """Every delay and column of the (chirp-aligned) map, empty cells where there is no value."""
    ds = ds.aligned()
    f, tu = time_unit_for(ds, time_unit)
    return _write_sparse(Path(path), [f'Delay ({tu}) \\ {ds.wl_unit}'] + [_num(w) for w in ds.wl],
                         np.column_stack([ds.t / f, ds.z]))


def fit_data(result, path, time_unit_factor: float = 1.0, time_unit: str = 'ps') -> Path:
    """A single-trace fit as data: time, observed, between-round σ, fitted, residual (the points fitted)."""
    sig = result.sigma if result.sigma is not None else np.full(len(result.t), np.nan)
    return _write_sparse(Path(path), [f'Time ({time_unit})', 'Observed', 'Sigma', 'Fit', 'Residual'],
                         np.column_stack([result.t / time_unit_factor, result.y, sig, result.predicted,
                                          result.residuals]), precision=17)


def supplied_fit(result, ds, path, center, half_width, irf=None, time_unit=None):
    """Write all measured delays, with numeric NaNs delimiting missing fit values."""
    trace = kinetics(ds, center, half_width)
    t = trace['t']
    rows = np.searchsorted(t, result.t)
    if not np.array_equal(t[rows], result.t):
        raise ValueError('Fit and trace time axes differ')
    pred = np.full(len(t), np.nan)
    residual = pred.copy()
    pred[rows], residual[rows] = result.predicted, result.residuals
    factor, unit = time_unit_for(ds, time_unit)
    header = [f'Time ({unit})', 'Observed', 'Fit', 'Residual']
    cols = [t / factor, trace['y'], pred, residual]
    if trace['sigma'] is not None:
        header.append('Sigma')
        cols.append(trace['sigma'])
    if ds.kind == 'TRPL' and (irf is not None or result.values.get('fwhm', 0) > 0):
        dt = t - result.values['t0']
        if irf is not None:
            from .fit import irf_kernel
            kernel = irf_kernel(*irf)
            response = np.interp(dt, kernel['u'], kernel['w'], left=0, right=0)
        else:
            response = np.exp(-0.5 * (dt * 2.354820045 / result.values['fwhm']) ** 2)
        header.append('IRF')
        cols.append(response * (max(0, np.nanmax(trace['y'])) / max(response.max(), 1e-300)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(zip(*cols))
    options = dict(fit_from='columns', ytitle=axis_titles(ds)['signal'])
    if ds.kind == 'TA':
        # The source table retains all observations. Display the interval used by this fit.
        options['fit_window'] = [float(result.t.min() / factor), float(result.t.max() / factor)]
    return FigureJob(recommended_preset('fit', ds.kind), [path], options, path.stem, '拟合与残差', ds.name)


# ---- writers ----------------------------------------------------------------------------------------------

def ta_map(ds: Dataset, out_dir, name: str | None = None, t_min: float = 0.1, zlim=None,
           time_unit: str | None = None, time_axis: str | None = None, palette=None) -> tuple[FigureJob, dict]:
    """The 2-D map (preset ta_map): first row 'Delay (unit)', wavelengths; one row per delay. t_min is in the
    data's unit. TA gets the symmetric diverging scale, TRPL the sequential one from 0.
    time_axis: 'linear', or 'log' / 'linlog' / None for the log delay axis (from t_min; a map has no linear–log
    axis). palette: colour stops ('#rrggbb', low to high) instead of the scale's own colours."""
    name = name or f'{ds.name}_map'
    ds = ds.aligned()                       # a map needs every column on the same physical time axis
    f, tu = time_unit_for(ds, time_unit)
    z = ds.z
    cols = np.isfinite(z).any(axis=0)
    zf, filled = _fill_sparse_rows(z[:, cols], ds.wl[cols])
    table = np.column_stack([ds.t / f, zf])
    table, dropped = _finite_rows(table)
    titles = axis_titles(ds, tu)
    path = _write(Path(out_dir) / f'{name}.csv', [f'Delay ({tu})'] + [_num(w) for w in ds.wl[cols]], table)
    opts = dict(xtitle=titles['wl'], ytitle=titles['t'], ztitle=titles['signal'], t_min=t_min / f,
                scale='sequential' if ds.kind == 'TRPL' else 'diverging')
    if zlim is not None:
        opts['zlim'] = zlim
    if time_axis == 'linear':
        opts['time_axis'] = 'linear'
    if palette:
        opts['palette'] = list(palette)
    stats = dict(rows_dropped=dropped, columns_dropped=int((~cols).sum()), points_filled=filled)
    if time_axis == 'linlog':
        stats['time_axis'] = 'log'          # a map has no linear–log axis
    return FigureJob('ta_map', [path], opts, name, '二维图', ds.name), stats


def _norm_mode(normalize) -> str:
    if normalize is True:
        return 'peak'
    return normalize or 'none'


def spectra(ds: Dataset, delays, out_dir, name: str | None = None, rel_width: float = 0.05,
            normalize='none', norm_at: float | None = None) -> tuple[FigureJob, dict]:
    """Spectra at delays (preset spectra_lines): one file per delay, named by the delay (the curve label).
    normalize: 'none', 'peak', 'point' (at norm_at on the spectral axis) or 'area', done here exactly as on
    screen (slices.normalize: signed, by magnitude); the preset does not normalize again."""
    # Match the Explore map and align once for the entire stack of slices.
    ds = ds.aligned()
    name = name or f'{ds.name}_spectra'
    folder = Path(out_dir) / name
    files, dropped = [], 0
    titles = axis_titles(ds)
    mode = _norm_mode(normalize)
    for d in delays:
        s = spectrum(ds, d, rel_width, with_sigma=False)
        y = _normalize(ds.wl, s['y'], mode, norm_at)[0]
        table, n = _finite_rows(np.column_stack([ds.wl, y])); dropped += n
        files.append(_write(folder / f'{_num(d)} {ds.t_unit}.csv', [titles['wl'], titles['signal']], table))
    ytitle = titles['signal'] if mode == 'none' else f'Norm. {titles["signal"].split(" (")[0]}'
    opts = dict(xtitle=titles['wl'], ytitle=ytitle, normalize=False)
    return FigureJob('spectra_lines', files, opts, name, '光谱叠加', ds.name), dict(rows_dropped=dropped, normalize=mode)


LOG_SEGMENT_MIN_POINTS = 3      # delays after the 2 ps split that linlog_kinetics needs; fewer → linear axis


def kinetics_table(ds: Dataset, wavelengths, out_dir, name: str | None = None, half_width: float = 2.0,
                   preset: str | None = None, time_unit: str | None = None, normalize='none',
                   norm_at: float | None = None, half_widths=None, time_axis: str | None = None,
                   **preset_options) -> tuple[FigureJob, dict]:
    """Kinetics at wavelengths in one file (presets kinetics_fit / linlog_kinetics): 'Delay (ps)', '615 nm', …
    preset None: linlog_kinetics. In ns, linlog_kinetics keeps its −1…2 ps linear segment (converted).
    time_axis 'linear' or 'log' (with linlog_kinetics): one file per wavelength on that time axis instead."""
    name = name or f'{ds.name}_kinetics'
    preset = preset or recommended_preset('kinetics', ds.kind)
    ds = ds.aligned()                       # one shared time column for all traces
    f, tu = time_unit_for(ds, time_unit)
    titles = axis_titles(ds, tu)
    mode = _norm_mode(normalize)
    # A common width in nm becomes a different width at each energy.
    widths = [half_width] * len(wavelengths) if half_widths is None else half_widths
    if len(widths) != len(wavelengths):
        raise ValueError('Expected one half-width per spectral window')
    traces = [_normalize(ds.t, kinetics(ds, w, h)['y'], mode, norm_at)[0]
              for w, h in zip(wavelengths, widths)]
    labels = [f'{_num(w)} {ds.wl_unit}' for w in wavelengths]
    opts = dict(xtitle=titles['t'],
                ytitle=titles['signal'] if mode == 'none' else f'Norm. {titles["signal"].split(" (")[0]}')
    short = np.count_nonzero(ds.t / f > 2.0 / f) < LOG_SEGMENT_MIN_POINTS
    if preset == 'linlog_kinetics' and (time_axis in ('linear', 'log') or short):
        # On a linear or log time axis, or when the delays end at the split (e.g. −2…2 ps: the log segment
        # would be empty, NatureStyle divides by its zero width), draw one file per wavelength (the curve label).
        axis = time_axis if time_axis in ('linear', 'log') else 'linear'
        if axis == 'log' and np.count_nonzero(ds.t > 0) < 2:
            axis = 'linear'
        files, dropped = [], 0
        for label, y in zip(labels, traces):
            table, n = _finite_rows(np.column_stack([ds.t / f, y])); dropped += n
            files.append(_write(Path(out_dir) / name / f'{label}.csv', [titles['t'], opts['ytitle']], table))
        opts.update(normalize=False, **{k: v for k, v in preset_options.items() if k in ('colors', 'key_corner')})
        if axis == 'log':
            opts['xlog'] = True
        stats = dict(rows_dropped=dropped, normalize=mode)
        if axis != time_axis:
            stats['time_axis'] = axis
        return FigureJob('spectra_lines', files, opts, name, '动力学', ds.name), stats
    table, dropped = _finite_rows(np.column_stack([ds.t / f] + traces))
    header = [f'Delay ({tu})'] + labels
    path = _write(Path(out_dir) / f'{name}.csv', header, table)
    if preset == 'linlog_kinetics' and f != 1:
        opts.update(split=2.0 / f, t_lo=-1.0 / f)
    opts.update(preset_options)
    return FigureJob(preset, [path], opts, name, '动力学', ds.name), dict(rows_dropped=dropped, normalize=mode)


def _tau_label(tau: float, unit: str) -> str:
    if not np.isfinite(tau):
        return 'long-lived'
    if tau >= 1000 and unit == 'ps':
        return f'{tau / 1000:.3g} ns'
    return f'{tau:.3g} {unit}'


def component_spectra(result, ds: Dataset, out_dir, name: str | None = None, which: str = 'das') -> tuple[FigureJob, dict]:
    """DAS or EAS (preset component_spectra): 'Wavelength (nm)', one column per component named by its lifetime."""
    spectra_ = result.das if which == 'das' else result.eas
    if spectra_ is None:
        raise ValueError('No EAS for this result')
    name = name or f'{ds.name}_{which}'
    titles = axis_titles(ds)
    table, dropped = _finite_rows(np.column_stack([result.wl] + list(spectra_)))
    header = [titles['wl']] + [_tau_label(t, ds.t_unit) for t in result.taus]
    path = _write(Path(out_dir) / f'{name}.csv', header, table)
    opts = dict(xtitle=titles['wl'], ytitle=f'{which.upper()} ({_ORIGIN_UNITS.get(ds.signal.unit, ds.signal.unit)})')
    return FigureJob('component_spectra', [path], opts, name, which.upper(), ds.name), dict(rows_dropped=dropped)


def decay_trace(result, ds: Dataset, out_dir, name: str | None = None, irf=None,
                time_unit: str | None = None) -> tuple[FigureJob, dict]:
    """A single-trace fit as data for decay_residuals: 'Time (unit)', 'Decay', 'IRF'. The IRF column is the
    measured IRF (irf=(t, y), interpolated) or the fitted Gaussian, centred at the fitted t0 and scaled to the
    decay's peak. The preset redoes its own tail fit in Origin; it needs a positive decay (TRPL)."""
    if ds.kind != 'TRPL':
        raise ValueError('decay_residuals plots positive decays on a log axis; use kinetics_fit for TA')
    name = name or f'{ds.name}_decay'
    f, tu = time_unit_for(ds, time_unit)
    t, y = np.asarray(result.t, float), np.asarray(result.y, float)
    peak = float(np.nanmax(y))
    if irf is not None:
        g = np.interp(t, np.asarray(irf[0], float) + result.values['t0'], np.asarray(irf[1], float), left=0, right=0)
    else:
        sig = max(result.values.get('fwhm', 0.0), 1e-9) / 2.354820045
        g = np.exp(-(t - result.values['t0']) ** 2 / (2 * sig ** 2))
    g = g / max(np.nanmax(g), 1e-300) * peak
    table, dropped = _finite_rows(np.column_stack([t / f, y, g, result.predicted, result.residuals]))
    # the preset reads the first three columns and fits again in Origin; Fit and Residual are UltraSpecFlow's fit
    path = _write(Path(out_dir) / f'{name}.csv', [f'Time ({tu})', 'Decay', 'IRF', 'Fit', 'Residual'], table)
    opts = dict(time_unit=tu, ytitle=axis_titles(ds)['signal'], tail_from_peak=3 * result.values.get('fwhm', 0.1) / f)
    return FigureJob('decay_residuals', [path], opts, name, '衰减 + 残差', ds.name), dict(rows_dropped=dropped)


def describe_stats(stats: dict) -> str:
    """One line for the interface: what a figure table left out or filled."""
    parts = []
    if stats.get('rows_dropped'):
        parts.append(f'删去 {stats["rows_dropped"]} 行（含缺失值）')
    if stats.get('columns_dropped'):
        parts.append(f'删去 {stats["columns_dropped"]} 列（全为空）')
    if stats.get('points_filled'):
        parts.append(f'补齐 {stats["points_filled"]} 个孤立缺失点（仅用于绘图）')
    if stats.get('time_axis'):
        parts.append('时间轴改用' + {'linear': '线性', 'log': '对数'}[stats['time_axis']])
    return '；'.join(parts)


def peak_table(result, ds, path):
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        w = csv.writer(file)
        w.writerow(['parameter', 'value', 'unit', 'stderr', 'fixed', 'reduced_chi2' if result.weighted
                    else 'residual_variance', 'actual_delay_ps', 'delay_rows', 'warnings'])
        for key, value in result.values.items():
            unit = ds.wl_unit if key.startswith(('center','fwhm')) else ds.signal.unit
            if key.startswith('area'):
                unit += ' ' + ds.wl_unit
            elif key == 'slope':
                unit += '/' + ds.wl_unit
            w.writerow([key, value, unit, result.errors.get(key, ''), key in result.fixed,
                        result.chi, result.delay, result.rows, '；'.join(result.warnings)])


def peak_job(result, ds, folder, name):
    titles = axis_titles(ds)
    x_title = titles['wl'] if ds.wl_unit in ('nm', 'eV') else f'Spectral axis ({ds.wl_unit})'
    header = [x_title, 'Observed', 'Fit', 'Residual', 'Baseline']
    columns = [result.x, result.y, result.total, result.y-result.total, result.base]
    for i, component in enumerate(result.components, 1):
        header.append(f'Peak{i}')
        columns.append(component)
    path = _write_sparse(Path(folder) / f'{name}.csv', header, np.column_stack(columns), precision=17)
    return FigureJob('spectral_peak_fit', [path], dict(ytitle=titles['signal'].replace('PL intensity (', 'PL (')), name, '光谱峰拟合', ds.name)


def fit_table(result, path) -> Path:
    """Fitted parameters as CSV (not a figure): name, value, local SE, between-round SE, fixed."""
    rows = [['parameter', 'value', 'stderr_local', 'stderr_rounds', 'fixed']]
    for r in result.table():
        rows.append([r['name'], f'{r["value"]:.6g}', '' if r['stderr'] is None else f'{r["stderr"]:.3g}',
                     '' if r['round_se'] is None else f'{r["round_se"]:.3g}', 'yes' if r['fixed'] else ''])
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)
    return path


# ---- running NatureStyle ----------------------------------------------------------------------------------

@dataclass
class Plotting:
    naturestyle: Path = DEFAULT_NATURESTYLE
    python: Path = DEFAULT_MCP_PYTHON

    @classmethod
    def from_env(cls):
        return cls(Path(os.getenv('USF_NATURESTYLE') or os.getenv('TRSTUDIO_NATURESTYLE') or DEFAULT_NATURESTYLE),
                   Path(os.getenv('USF_ORIGIN_PYTHON') or os.getenv('TRSTUDIO_ORIGIN_PYTHON') or DEFAULT_MCP_PYTHON))

    def problems(self) -> list[str]:
        """Why figures cannot be drawn here; empty when NatureStyle and the Origin MCP Python are found."""
        out = []
        if not (self.naturestyle / 'plot_batch.py').is_file():
            out.append(f'NatureStyle not found at {self.naturestyle}')
        if not self.python.is_file():
            out.append(f'Origin MCP Python not found at {self.python}')
        return out


def write_jobs(jobs: list[FigureJob], path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(jobs=[j.to_dict() for j in jobs]), ensure_ascii=False, indent=1), encoding='utf-8')
    return path


FIGURE_FILES = ('.opju', '.png', '.pdf')
MOVE_WAIT = 20.0        # s: an Origin instance that has just saved a figure may still be closing


def _move(path: Path, target: Path, wait: float = MOVE_WAIT) -> None:
    """Move a finished figure, waiting while the Origin that saved it is still closing (Windows keeps the file
    locked until then). Raises a readable PermissionError if it is still in use after `wait` seconds."""
    deadline = time.monotonic() + wait
    while True:
        try:
            if path.drive == target.drive:
                os.replace(path, target)
            else:
                shutil.move(str(path), str(target))
            return
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                busy = target if target.exists() else path
                raise PermissionError(f'{busy.name} 正被其他程序占用（多半是打开着它的 Origin），'
                                      f'关掉它后再出图：{busy}') from exc
            time.sleep(0.25)


def run_jobs(jobs: list[FigureJob], out_dir, plotting: Plotting | None = None, workers: int | None = 1,
             timeout: float | None = None) -> dict:
    """Draw the jobs with NatureStyle (Origin). Returns dict(ok, failed, run_dir, log, files, errors)
    and, when a figure failed, log_file (出图失败记录.txt in out_dir, appended to). Blocks until done.

    workers: how many new Origin instances of their own draw the batch (default 1). They never touch an Origin
    the user has open; None uses the regular MCP connection, which takes over an open Origin and leaves the
    last figure's project open in it.

    NatureStyle works in a temporary folder (jobs.json, its run folder, _work, batch_log.csv); only the finished
    figures (.opju, .png, .pdf) are moved to out_dir, replacing earlier versions of the same name."""
    plotting = plotting or Plotting.from_env()
    problems = plotting.problems()
    if problems:
        raise RuntimeError('; '.join(problems))
    out_dir = Path(out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='usf-figures-', ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        spec = write_jobs(jobs, work / 'jobs.json')
        cmd = [str(plotting.python), str(HERE / 'ns_runner.py'), str(plotting.naturestyle), str(spec), str(work)]
        if workers:
            cmd.append(str(workers))
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env,
                              timeout=timeout, cwd=str(plotting.naturestyle),
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        result = dict(ok=False, failed=[j.name for j in jobs], run_dir=None,
                      log=proc.stdout[-4000:] + proc.stderr[-4000:], files=[])
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith('TRSTUDIO_RESULT '):
                result.update(json.loads(line[len('TRSTUDIO_RESULT '):]))
                break
        run_dir = Path(result['run_dir']) if result.get('run_dir') else work
        for path in sorted(run_dir.glob('*')) if run_dir.is_dir() else []:
            if path.suffix.lower() in FIGURE_FILES:
                target = out_dir / path.name
                _move(path, target)
                result['files'].append(str(target))
        log = run_dir / 'batch_log.csv'
        batch_log = log.read_text(encoding='utf-8-sig', errors='replace') if log.is_file() else ''
        result['errors'] = _batch_errors(batch_log)
        if result.get('failed') and batch_log:
            result['log'] += '\n' + batch_log[-4000:]
        result['run_dir'] = str(out_dir)
        if result.get('failed'):
            result['log_file'] = str(_write_failure_log(out_dir, jobs, plotting, proc, result, batch_log))
    return result


FAILURE_LOG = '出图失败记录.txt'


def _batch_errors(text: str) -> dict:
    """name → error of the figures NatureStyle's batch_log.csv records as failed."""
    try:
        rows = list(csv.DictReader(text.splitlines()))
    except csv.Error:
        return {}
    return {r['name']: (r.get('error') or '').strip() for r in rows
            if r.get('name') and r.get('status') == 'failed'}


def failure_reason(result: dict, name: str, limit: int = 600) -> str:
    """Why one figure of a run_jobs result failed: its batch_log error, else the end of the runner's output
    (Origin did not start, the runner crashed …), with where the full record was saved."""
    reason = (result.get('errors') or {}).get(name, '')
    if not reason:
        lines = [l for l in (result.get('log') or '').splitlines() if l.strip()]
        reason = '\n'.join(lines[-8:])[-limit:] or 'NatureStyle 没有给出原因'
    if result.get('log_file'):
        reason += f'\n完整记录：{result["log_file"]}'
    return reason


def _write_failure_log(out_dir: Path, jobs, plotting, proc, result, batch_log) -> Path:
    """Append what a run with failed figures printed to 出图失败记录.txt in the output folder, so the reason
    outlives the session (newest run last)."""
    from . import __version__
    failed = set(result.get('failed') or [])
    parts = [f'===== {time.strftime("%Y-%m-%d %H:%M:%S")} · UltraSpecFlow {__version__} =====',
             f'NatureStyle：{plotting.naturestyle}', f'Origin MCP Python：{plotting.python}',
             f'退出码：{proc.returncode}', '图：']
    for j in jobs:
        mark = '失败' if j.name in failed else '成功'
        parts.append(f'  [{mark}] {j.name} · {j.preset}' + (f' · {result["errors"][j.name]}'
                                                             if result.get('errors', {}).get(j.name) else ''))
    parts += ['--- NatureStyle 输出 ---', proc.stdout.strip(), '--- 错误输出 ---', proc.stderr.strip(),
              '--- batch_log.csv ---', batch_log.strip(), '']
    path = out_dir / FAILURE_LOG
    with path.open('a', encoding='utf-8') as f:
        f.write('\n'.join(parts) + '\n')
    return path


def _trend_label(metric):
    """Use Origin's own Greek and subscript escapes on the published axes."""
    single = {'offset':'Offset', 'slope':'Baseline slope', 't0':r'\i(t)\-(0)',
              'fwhm':'IRF FWHM', 'beta':r'\g(b)', 'k':'Rate constant'}
    for prefix, title in [('center','center'), ('amp','height'), ('area','area'), ('fwhm','FWHM'),
                          ('tau', r'\g(t)'), ('A',r'\i(A)')]:
        index = metric[len(prefix):]
        if metric.startswith(prefix) and index.isdigit():
            if prefix in ('tau', 'A'):
                return title + rf'\-({index})'
            return f'Peak {index} {title}'
    return single.get(metric, metric)


def series_trend(points, folder, axis, metric, yunit, *, errors=None, error_kind='stderr'):
    """Write all replicates, with no interpolation or logarithmic transform."""
    from .series import AXES
    titles = dict(temperature='Temperature', power='Power', excitation='Excitation wavelength',
                  energy='Pulse energy', fluence='Fluence', rate='Repetition rate', spot='Spot diameter')
    if axis not in titles:
        raise ValueError('Origin 趋势图需要数值型系列')
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('趋势图需要至少两个有效结果')
    xtitle = origin_title(titles[axis], AXES[axis][2].replace('cm⁻²', r'cm\+(-2)'))
    ytitle = origin_title(_trend_label(metric), yunit.replace('counts s⁻¹', r'counts s\+(-1)'))
    path = Path(folder) / 'trend.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    header = 'X,Y'
    if errors is not None:
        labels = {'stderr':'Y_local_SE', 'round_se':'Y_round_SE'}
        if error_kind not in labels or len(errors) != len(points):
            raise ValueError('误差类型或数据点数不匹配')
        se = np.asarray(errors, dtype=float)
        if se.ndim != 1 or np.any(se < 0) or np.any(np.isinf(se)):
            raise ValueError('标准误应为有限非负数或缺失')
        if np.any(np.isfinite(se)):
            header += ',' + labels[error_kind]
            points = np.column_stack((points, se))
    np.savetxt(path, points, delimiter=',', header=header, comments='', fmt='%.15g')
    return FigureJob('series_trend', [path], dict(xtitle=xtitle, ytitle=ytitle),
                     'Series_' + metric, '系列趋势', axis)
