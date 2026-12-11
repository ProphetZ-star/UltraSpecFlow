"""Cases from the 2026-12-11 review (TR Studio 审核报告), each built from small synthetic data so they run anywhere,
without the Kerr Studio sample or SimData next to the project."""
import os
from pathlib import Path

import numpy as np
import pytest

from trcore.model import Dataset
from trcore.slices import kinetics, spectrum
from trcore.steps import STEPS
from trcore.fit import fit_trace, evaluate
from trcore.io.matrix import read_matrix, read_irf


def _two_rounds(values, counts=None, saturated=None, kind='TRPL'):
    """values (nr, nt, nw)."""
    values = np.asarray(values, float)
    aux = {}
    if counts is not None:
        aux['frame_counts'] = np.asarray(counts, float)
    if saturated is not None:
        aux['saturated'] = np.asarray(saturated, bool)
    nt, nw = values.shape[1:]
    return Dataset(t=np.arange(nt, dtype=float), wl=600 + np.arange(nw, dtype=float), data=values, kind=kind, aux=aux)


# ---- P1 · rounds, frames and saturation ------------------------------------------------------------------------

def test_frame_weighting_matches_kerr_studio():
    ds = _two_rounds([[[10.0]], [[30.0]]], counts=[[1], [3]])
    equal = STEPS['round_average'].func(ds, weighting='rounds')
    pooled = STEPS['round_average'].func(ds, weighting='frames')
    assert kinetics(equal, 600, 0)['y'][0] == pytest.approx(20)
    assert kinetics(pooled, 600, 0)['y'][0] == pytest.approx(25)      # Kerr Studio: (1·10 + 3·30) / 4
    assert pooled.z[0, 0] == pytest.approx(25)


def test_saturation_window_drops_the_round_point():
    data = [[[np.nan, 10.0]], [[30.0, 30.0]]]          # round 1: one pixel saturated (already NaN), the other 10
    sat = [[[True, False]], [[False, False]]]
    ds = _two_rounds(data, saturated=sat)
    pixel = STEPS['round_average'].func(ds, weighting='rounds', saturation='pixel')
    window = STEPS['round_average'].func(ds, weighting='rounds', saturation='window')
    assert kinetics(pixel, 600.5, 1)['y'][0] == pytest.approx(20)
    k = kinetics(window, 600.5, 1)
    assert k['y'][0] == pytest.approx(30) and k['saturated_dropped'] == 1


def test_crop_after_chirp_leaves_nothing_outside():
    t = np.linspace(-1, 4, 51)
    ds = Dataset(t=t, wl=np.array([500.0, 600.0]), data=np.ones((1, len(t), 2)), aux={'t_shift': np.array([0.0, 1.0])})
    c = STEPS['crop'].func(ds, t_min=1.0, t_max=2.0)
    phys = c.t[:, None] - c.t_shift[None, :]
    finite = np.isfinite(c.data[0])
    assert np.all((phys[finite] >= 1.0 - 1e-9) & (phys[finite] <= 2.0 + 1e-9))


def test_aligned_never_bridges_a_gap():
    t = np.arange(6, dtype=float)
    col = np.array([0, 1, np.nan, 3, 4, 5], float)
    ds = Dataset(t=t, wl=np.array([500.0, 600.0]), data=np.stack([col, col], axis=1)[None],
                 aux={'t_shift': np.array([0.0, 0.5])})
    a = ds.aligned()
    shifted = a.data[0, :, 1]          # samples at t + 0.5: 1.5 and 2.5 straddle the gap
    assert np.isnan(shifted[1]) and np.isnan(shifted[2])
    assert shifted[0] == pytest.approx(0.5) and shifted[3] == pytest.approx(3.5)
    assert np.isnan(a.data[0, 2, 0])


def test_spectrum_error_uses_round_spectra():
    nt = 5
    r0 = np.zeros((nt, 3)); r1 = np.ones((nt, 3))          # each round offset as a whole
    ds = Dataset(t=np.arange(nt, dtype=float), wl=np.array([1.0, 2.0, 3.0]), data=np.stack([r0, r1]))
    s = spectrum(ds, 2.0, rel_width=1.0)
    assert s['sigma'][0] == pytest.approx(0.5)


# ---- P1 · units and defaults ------------------------------------------------------------------------------------

def test_matrix_energy_axis_and_mixed_time_units(tmp_path):
    f = tmp_path / 'm.csv'
    f.write_text('Energy (eV),0.5ns,1ps,2ps\n2.0,1,2,3\n2.1,4,5,6\n2.2,7,8,9\n', encoding='utf-8')
    ds = read_matrix(f)
    assert ds.wl_unit == 'eV'
    assert list(ds.t) == [1.0, 2.0, 500.0]
    g = tmp_path / 'g.csv'
    g.write_text('Energy (eV),0.5ns,1,2\n2.0,1,2,3\n2.1,4,5,6\n2.2,7,8,9\n', encoding='utf-8')
    with pytest.raises(ValueError):
        read_matrix(g)


def test_irf_needs_a_time_unit(tmp_path):
    f = tmp_path / 'irf.csv'
    f.write_text('Time (fs),Counts\n' + ''.join(f'{x},{np.exp(-(x / 100) ** 2):.5f}\n' for x in range(-400, 401, 20)),
                 encoding='utf-8')
    t, _ = read_irf(f)
    assert t.max() == pytest.approx(0.4)
    bare = tmp_path / 'bare.csv'
    bare.write_text(''.join(f'{x},{np.exp(-(x / 100) ** 2):.5f}\n' for x in range(-400, 401, 20)), encoding='utf-8')
    with pytest.raises(ValueError):
        read_irf(bare)
    assert read_irf(bare, 'fs')[0].max() == pytest.approx(0.4)


def test_pre_t0_without_negative_delays_is_skipped_not_fatal():
    ds = Dataset(t=np.linspace(0.1, 10, 20), wl=np.array([500.0]), data=np.ones((1, 20, 1)))
    out = STEPS['subtract_pre_t0'].func(ds, t_max=-0.5)
    assert np.array_equal(out.data, ds.data) and 'NOT subtracted' in out.log[-1]


# ---- P1 · fits --------------------------------------------------------------------------------------------------

def test_fixed_lifetime_keeps_its_name():
    t = np.linspace(-1, 30, 400)
    y = evaluate('exp', dict(A1=1.0, tau1=1.0, A2=0.5, tau2=4.0, t0=0, fwhm=0.1), t, 2)
    r = fit_trace(t, y, model='exp', n=2, fwhm=0.1, offset=False, initial=dict(tau1=4.0), fixed=['tau1'])
    assert 'tau1' in r.fixed and r.values['tau1'] == pytest.approx(4.0)
    assert 'tau1' not in r.stderr
    assert r.values['tau2'] == pytest.approx(1.0, rel=0.05)


def test_bimolecular_negative_amplitude_does_not_diverge():
    t = np.linspace(0, 10, 101)
    y = evaluate('bimolecular', dict(A1=-1.0, k=0.5, t0=0, fwhm=0), t)
    assert np.all(np.isfinite(y)) and np.all(y <= 0)
    assert y[20] == pytest.approx(-1 / (1 + 0.5 * 2.0))


# ---- P1 · exports -----------------------------------------------------------------------------------------------

def test_map_export_fills_isolated_gaps_and_reports(tmp_path):
    from trcore import export
    nt, nw = 6, 40
    z = np.ones((1, nt, nw)); z[0, 2, 7] = np.nan
    ds = Dataset(t=np.arange(nt, dtype=float), wl=500 + np.arange(nw, dtype=float), data=z)
    job, stats = export.ta_map(ds, tmp_path)
    assert stats['rows_dropped'] == 0 and stats['points_filled'] == 1
    assert '补齐 1' in export.describe_stats(stats)
    full = export.full_map(ds, tmp_path / 'full.csv')
    rows = full.read_text(encoding='utf-8').splitlines()
    assert len(rows) == nt + 1 and ',,' in rows[3]


# ---- interface: scope, project, caches --------------------------------------------------------------------------

def _matrix(path, scale=1.0):
    t = np.linspace(-2, 20, 30); wl = np.linspace(500, 600, 12)
    z = scale * np.exp(-np.clip(t, 0, None)[:, None] / 5) * (t[:, None] > 0) + 0 * wl[None, :]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('Delay (ps),' + ','.join(f'{w:g}' for w in wl) + '\n')
        for ti, row in zip(t, z):
            f.write(f'{ti:g},' + ','.join(f'{v:.6g}' for v in row) + '\n')
    return path


@pytest.fixture(scope='module')
def session():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from trgui.session import Session
    return Session()


def test_one_scope_remove_keeps_the_template(session, tmp_path):
    s = session
    s.new_project()
    for name in ('a', 'b'):
        f = _matrix(tmp_path / f'{name}.csv')
        s.add_entry(str(f), 'matrix', dict(kind='TA'), 'TA-默认', {})
    s.set_current(0); s.set_scope('one')
    s.remove_step('subtract_pre_t0')
    assert any(e['step'] == 'subtract_pre_t0' for e in s.project.templates['TA-默认']['entries'])
    assert not [e for e in s.recipe(s.entries[0]).entries if e['step'] == 'subtract_pre_t0'][0]['enabled']
    assert [e for e in s.recipe(s.entries[1]).entries if e['step'] == 'subtract_pre_t0'][0]['enabled']
    s.set_scope('template')


def test_replaced_file_is_read_again_and_marks_figures_stale(session, tmp_path):
    s = session
    s.new_project()
    f = _matrix(tmp_path / 'c.csv')
    s.add_entry(str(f), 'matrix', dict(kind='TA'), 'TA-默认', {})
    s.set_current(0)
    before = float(np.nanmax(s.processed().z))
    spec = s.add_figure('map', {})
    spec.update(status='ok', generated_key=s.figure_key(spec))
    assert s.figure_state(spec) == 'ok'
    import time; time.sleep(0.05)
    _matrix(f, scale=3.0)
    os.utime(f, None)
    assert float(np.nanmax(s.processed().z)) == pytest.approx(3 * before, rel=1e-3)
    assert s.figure_state(spec) == 'stale'


def test_fit_settings_survive_the_project_file(session, tmp_path):
    s = session
    s.new_project()
    f = _matrix(tmp_path / 'd.csv')
    s.add_entry(str(f), 'matrix', dict(kind='TA'), 'TA-默认', {})
    s.set_current(0)
    settings = dict(center=550.0, half_width=10.0, model='exp', n=1, offset=False, t0=0.0, fit_t0=True,
                    fwhm=0.1, fit_fwhm=False, weights='none', skip_svd=True)
    result = s.run_fit(s.fit_dataset(), settings)
    s.record_fit(s.entry, settings, result, (s.data_key(s.entry), ''))
    proj = tmp_path / 'p.trsproj'
    s.save_project(proj)
    from trcore.project import Project
    back = Project.open(proj)
    stored = back.entries[0].analysis['fit']
    assert stored['settings']['center'] == 550.0
    assert stored['values']['tau1'] == pytest.approx(5.0, rel=0.05)
    assert back.check() == []


def test_relative_source_is_checked_where_it_is_loaded(tmp_path):
    from trcore.project import Project, Entry
    f = _matrix(tmp_path / 'e.csv')
    p = Project(entries=[Entry(source='e.csv', importer='matrix', import_options=dict(kind='TA'))],
                path=tmp_path / 'x.trsproj')
    assert p.check() == []
    assert p.load(p.entries[0]).t.size == 30
