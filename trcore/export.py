"""Results → CSV files in the formats the NatureStyle presets read, plus the figure jobs that draw them.

TR Studio implements no figure styling. It writes each figure's data exactly as the matching preset expects
(the SimData formats), sets axis titles from the dataset's signal, and hands the jobs to NatureStyle's
plot_batch.batch() in the Python that runs the Origin MCP server. Publication figures need Origin; without it
the CSV files and jobs.json are still written and can be drawn later.

NatureStyle's read_csv parses every cell as a number, so no file here contains empty or NaN cells: columns that
are NaN everywhere are left out, and rows with a NaN in a kept column are left out (the count is returned).
Exports are taken from the chirp-aligned view (resampled), like the maps on screen; fits never are.

recommended_preset() maps what is being drawn and the data kind to a preset (TA kinetics → kinetics_fit or
linlog_kinetics; a TRPL decay fit → decay_residuals; maps → ta_map with a diverging scale for TA and a
sequential one from 0 for TRPL). Writers take time_unit ('ps', 'ns' or None = auto: ns for TRPL spanning
more than 2000 ps); values, headers and titles are converted, the dataset is not.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

from .model import Dataset
from .slices import kinetics, spectrum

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
    ('components', 'TA'): 'component_spectra', ('components', 'TRPL'): 'component_spectra',
    ('series', 'TA'): 'power_law', ('series', 'TRPL'): 'power_law',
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


# ---- writers ----------------------------------------------------------------------------------------------

def ta_map(ds: Dataset, out_dir, name: str | None = None, t_min: float = 0.1, zlim=None,
           time_unit: str | None = None) -> tuple[FigureJob, dict]:
    """The 2-D map (preset ta_map): first row 'Delay (unit)', wavelengths; one row per delay. t_min is in the
    data's unit. TA gets the symmetric diverging scale, TRPL the sequential one from 0."""
    name = name or f'{ds.name}_map'
    ds = ds.aligned()                       # a map needs every column on the same physical time axis
    f, tu = time_unit_for(ds, time_unit)
    z = ds.z
    cols = np.isfinite(z).any(axis=0)
    table = np.column_stack([ds.t / f, z[:, cols]])
    table, dropped = _finite_rows(table)
    titles = axis_titles(ds, tu)
    path = _write(Path(out_dir) / f'{name}.csv', [f'Delay ({tu})'] + [_num(w) for w in ds.wl[cols]], table)
    opts = dict(xtitle=titles['wl'], ytitle=titles['t'], ztitle=titles['signal'], t_min=t_min / f,
                scale='sequential' if ds.kind == 'TRPL' else 'diverging')
    if zlim is not None:
        opts['zlim'] = zlim
    return (FigureJob('ta_map', [path], opts, name, '二维图', ds.name),
            dict(rows_dropped=dropped, columns_dropped=int((~cols).sum())))


def spectra(ds: Dataset, delays, out_dir, name: str | None = None, rel_width: float = 0.05,
            normalize: bool = False) -> tuple[FigureJob, dict]:
    """Spectra at delays (preset spectra_lines): one file per delay, named by the delay (the curve label)."""
    name = name or f'{ds.name}_spectra'
    folder = Path(out_dir) / name
    files, dropped = [], 0
    titles = axis_titles(ds)
    for d in delays:
        s = spectrum(ds, d, rel_width)
        table, n = _finite_rows(np.column_stack([ds.wl, s['y']])); dropped += n
        files.append(_write(folder / f'{_num(d)} {ds.t_unit}.csv', [titles['wl'], titles['signal']], table))
    opts = dict(xtitle=titles['wl'], ytitle=titles['signal'], normalize=normalize)
    return FigureJob('spectra_lines', files, opts, name, '光谱叠加', ds.name), dict(rows_dropped=dropped)


def kinetics_table(ds: Dataset, wavelengths, out_dir, name: str | None = None, half_width: float = 2.0,
                   preset: str | None = None, time_unit: str | None = None, **preset_options) -> tuple[FigureJob, dict]:
    """Kinetics at wavelengths in one file (presets kinetics_fit / linlog_kinetics): 'Delay (ps)', '615 nm', …
    preset None: linlog_kinetics. In ns, linlog_kinetics keeps its −1…2 ps linear segment (converted)."""
    name = name or f'{ds.name}_kinetics'
    preset = preset or recommended_preset('kinetics', ds.kind)
    ds = ds.aligned()                       # one shared time column for all traces
    f, tu = time_unit_for(ds, time_unit)
    titles = axis_titles(ds, tu)
    traces = [kinetics(ds, w, half_width)['y'] for w in wavelengths]
    table, dropped = _finite_rows(np.column_stack([ds.t / f] + traces))
    header = [f'Delay ({tu})'] + [f'{_num(w)} {ds.wl_unit}' for w in wavelengths]
    path = _write(Path(out_dir) / f'{name}.csv', header, table)
    opts = dict(xtitle=titles['t'], ytitle=titles['signal'])
    if preset == 'linlog_kinetics' and f != 1:
        opts.update(split=2.0 / f, t_lo=-1.0 / f)
    opts.update(preset_options)
    return FigureJob(preset, [path], opts, name, '动力学', ds.name), dict(rows_dropped=dropped)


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
    table, dropped = _finite_rows(np.column_stack([t / f, y, g]))
    path = _write(Path(out_dir) / f'{name}.csv', [f'Time ({tu})', 'Decay', 'IRF'], table)
    opts = dict(time_unit=tu, ytitle=axis_titles(ds)['signal'], tail_from_peak=3 * result.values.get('fwhm', 0.1) / f)
    return FigureJob('decay_residuals', [path], opts, name, '衰减 + 残差', ds.name), dict(rows_dropped=dropped)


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
        return cls(Path(os.environ.get('TRSTUDIO_NATURESTYLE', DEFAULT_NATURESTYLE)),
                   Path(os.environ.get('TRSTUDIO_ORIGIN_PYTHON', DEFAULT_MCP_PYTHON)))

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


def run_jobs(jobs: list[FigureJob], out_dir, plotting: Plotting | None = None, workers: int | None = None,
             timeout: float | None = None) -> dict:
    """Draw the jobs with NatureStyle (Origin). Returns dict(ok, failed, run_dir, log). Blocks until done."""
    plotting = plotting or Plotting.from_env()
    problems = plotting.problems()
    if problems:
        raise RuntimeError('; '.join(problems))
    out_dir = Path(out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    spec = write_jobs(jobs, out_dir / 'jobs.json')
    cmd = [str(plotting.python), str(HERE / 'ns_runner.py'), str(plotting.naturestyle), str(spec), str(out_dir)]
    if workers:
        cmd.append(str(workers))
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env,
                          timeout=timeout, cwd=str(plotting.naturestyle),
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    result = dict(ok=False, failed=[j.name for j in jobs], run_dir=None, log=proc.stdout[-4000:] + proc.stderr[-4000:])
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith('TRSTUDIO_RESULT '):
            result.update(json.loads(line[len('TRSTUDIO_RESULT '):]))
            break
    return result
