"""Regression tests for the two 2026-12-12 review findings."""
import csv
from copy import deepcopy
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PySide6')
pytest.importorskip('pyqtgraph')
from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool
from PySide6.QtWidgets import QCheckBox, QFileDialog
from trcore.slices import kinetics
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.pages.fit import FIX_COL


@pytest.fixture
def win(tmp_path):
    app = make_app([])
    w = MainWindow()
    t = np.linspace(-2, 20, 111)
    wavelengths = [500, 530, 531, 532, 533, 534, 602, 603, 604, 605, 606, 607, 730]
    signal = np.where(t < 0, 0., 4 * np.exp(-t / .7) + 2 * np.exp(-t / 4))
    source = tmp_path / 'signal.csv'
    np.savetxt(source, np.column_stack([t] + [(i+1)**2 * signal for i in range(len(wavelengths))]),
               delimiter=',', header='Delay (ps),' + ','.join(map(str, wavelengths)), comments='')
    w.s.add_entry(source, 'matrix', {}, '', {})
    w.s.set_current(0)
    w.show_page('fit')
    w.pages['fit'].center_wl.setText('604')

    def wait():
        for _ in range(3):
            assert QThreadPool.globalInstance().waitForDone(15000)
            app.processEvents()
        assert not w.s._busy
    w.wait = wait
    yield w
    wait()
    w.s.dirty = False
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _csv(s, spec, folder):
    folder.mkdir(exist_ok=True)
    job = s.build_figure(spec, folder)
    return np.loadtxt(job.files[0], delimiter=',', skiprows=1)


def test_reopen_convert_and_rebuild_all_windows(win, tmp_path):
    s, f = win.s, win.pages['fit']
    f.run(); win.wait(); f.add_figure()
    s.add_figure('kinetics', dict(wavelengths=[532., 604.], half_width=2.))
    s.add_figure('spectra', dict(delays=[1.], normalize='point', norm_at=604.))
    before = [_csv(s, spec, tmp_path/'nm') for spec in s.project.figures]
    assert all(spec['params']['wl_unit'] == 'nm' for spec in s.project.figures)
    path = tmp_path/'unit.trsproj'
    s.save_project(path)
    assert not s.open_project(path)
    s.add_step('to_energy')
    win.wait()
    assert f.result is not None
    ds = s.processed()
    assert f.settings()['wl_unit'] == 'eV'
    assert kinetics(ds, f.settings()['center'], f.settings()['half_width'])['columns'] == 5
    after = [_csv(s, spec, tmp_path/'ev') for spec in s.project.figures]
    np.testing.assert_allclose(before[0][:, 1], after[0][:, 1], atol=1e-10)
    np.testing.assert_allclose(before[1], after[1], atol=1e-10)
    np.testing.assert_allclose(before[2][:, 1], after[2][::-1, 1], atol=1e-10)
    assert s.project.figures[0]['params']['center'] == 604.
    assert s.project.figures[0]['params']['wl_unit'] == 'nm'


def test_repeated_handoff_and_live_unit_change(win):
    e, f = win.pages['explore'], win.pages['fit']
    for wl in (532., 604.):
        win.show_page('explore')
        e.cursor_to(wl, 1.)
        e.to_fit()
        assert f.settings()['center'] == wl
    f.run(); win.wait()
    win.s.add_step('to_energy'); win.wait()
    assert f.result is None and not f.fig_btn.isEnabled()
    assert kinetics(win.s.processed(), float(f.center_wl.text()), float(f.half.text()))['columns'] == 5
    win.show_page('explore')
    assert 0 < float(e.dwl.text()) < .01
    e.dwl.setText('0')
    e.to_fit()
    assert f.settings()['half_width'] == 0


def _legacy_project(win, tmp_path, *, energy=False):
    """Like a7203c7: hash the original unitless tasks, with independent data/figure keys."""
    s, f = win.s, win.pages['fit']
    if energy:
        s.add_step('to_energy'); win.wait()
    f.run(); win.wait(); f.add_figure()
    c, h = f.settings()['center'], f.settings()['half_width']
    s.add_figure('kinetics', dict(wavelengths=[c] if energy else [c, 532.], half_width=h))
    s.add_figure('spectra', dict(delays=[1.], normalize='point', norm_at=c))
    tau = f.result.taus()
    ref = [_csv(s, spec, tmp_path/'reference') for spec in s.project.figures]
    del s.entry.analysis['fit']['settings']['wl_unit']
    for spec in s.project.figures:
        del spec['params']['wl_unit']
        spec.update(status='ok', generated_key=s.figure_key(spec), note='')
    path = tmp_path/'legacy.trsproj'
    s.save_project(path)
    return path, tau, ref


@pytest.mark.parametrize('energy', [False, True])
def test_legacy_matching_keys_preserve_results_silently(win, tmp_path, energy):
    s, f = win.s, win.pages['fit']
    path, tau, ref = _legacy_project(win, tmp_path, energy=energy)
    original = path.read_bytes()
    assert not s.open_project(path)
    assert 'wl_unit' not in s.entry.analysis['fit']['settings']
    win.wait()
    assert f.result.taus() == tau
    assert f.unit_note.isHidden() and not f.unit_note.text()
    unit = 'eV' if energy else 'nm'
    assert s.entry.analysis['fit']['settings']['wl_unit'] == unit
    for spec, expected in zip(s.project.figures, ref):
        assert s.figure_state(spec) == 'ok'
        np.testing.assert_array_equal(_csv(s, spec, tmp_path/'rebuilt'), expected)
        assert spec['params']['wl_unit'] == unit
        assert '旧任务' not in spec['note'] and s.figure_state(spec) == 'ok'
    upgraded = tmp_path/'upgraded.trsproj'
    s.save_project(upgraded)
    assert path.read_bytes() == original
    assert not s.open_project(upgraded)
    assert all(p['params']['wl_unit'] == unit for p in s.project.figures)


def test_legacy_changed_recipe_warns_without_active_conversion(win, tmp_path):
    s, f = win.s, win.pages['fit']
    path, _, _ = _legacy_project(win, tmp_path)
    s.open_project(path)
    s.add_step('crop', t_min=-1., t_max=19.)
    s.add_step('to_energy')
    s.set_enabled('to_energy', False)
    win.wait()
    assert f.result is not None
    assert '按 nm 解释' in f.unit_note.text() and '604 ± 2 nm（5 列）' in f.unit_note.text()
    assert not f.unit_note.isHidden() and '请核对' in f.unit_note.text()
    assert s.entry.analysis['fit']['settings']['wl_unit'] == 'nm'
    for spec in s.project.figures:
        _csv(s, spec, tmp_path/'rebuilt')
        assert '按 nm 解释' in spec['note'] and '请核对' in spec['note']
        assert spec['params']['wl_unit'] == 'nm'
        assert s.figure_state(spec) == 'stale'
    assert '532 ± 2 nm（5 列）' in s.project.figures[1]['note']
    assert '604 ± 2 nm（5 列）' in s.project.figures[1]['note']


def test_legacy_figure_uses_own_key_and_own_entry(win, tmp_path):
    s, f = win.s, win.pages['fit']
    path, _, _ = _legacy_project(win, tmp_path)
    s.open_project(path); win.wait()
    assert f.unit_note.isHidden()
    spec = s.project.figures[1]
    spec.update(status='new', generated_key='')
    s.add_entry(tmp_path/'signal.csv', 'matrix', {}, '', {})
    s.set_current(1); s.add_step('to_energy')
    _csv(s, spec, tmp_path/'other')
    assert '按 nm 解释' in spec['note']
    assert spec['params']['wl_unit'] == 'nm'


def test_legacy_stale_energy_blocked_and_recovers(win, tmp_path):
    s, f = win.s, win.pages['fit']
    path, _, _ = _legacy_project(win, tmp_path)
    s.open_project(path)
    s.add_step('to_energy'); win.wait()
    assert f.result is None and '单位' in f.error.text() and not f.center_wl.text()
    assert 'wl_unit' not in s.entry.analysis['fit']['settings']
    for spec in s.project.figures:
        original = deepcopy(spec)
        with pytest.raises(ValueError, match='旧任务缺少光谱单位，请按当前单位重新选择窗口并重新加入出图'):
            s.build_figure(spec, tmp_path)
        assert spec == original
    s.set_enabled('to_energy', False); win.wait()
    assert f.result is not None and f.settings()['center'] == 604.
    assert '按 nm 解释' in f.unit_note.text()


def test_missing_band_is_still_blocked(win, tmp_path):
    s, f = win.s, win.pages['fit']
    f.run(); win.wait(); f.add_figure()
    p = s.project.figures[0]
    p['params'].update(wl_unit='nm', center=999.)
    with pytest.raises(ValueError, match='超出'):
        s.build_figure(p, tmp_path)
    with pytest.raises(ValueError, match='没有测量通道'):
        s.run_fit(s.processed(), dict(center=570., half_width=1.))
    with pytest.raises(ValueError, match='半宽'):
        s.run_fit(s.processed(), dict(center=604., half_width=-1.))


def test_changed_input_keeps_output_then_fixed_fit_matches_csv(win, tmp_path, monkeypatch):
    s, f = win.s, win.pages['fit']
    path = tmp_path/'table.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(path), 'CSV'))
    f.run(); win.wait()
    assert f.result is not None and f.export_btn.isEnabled()
    f.table.item(1, 1).setText('1.5')
    assert f.result is not None and not f.batch.note.isHidden()
    assert f.table.item(1, 2).text() != '—' and f.resid.listDataItems()
    f.run(); win.wait()
    assert f.result is not None
    f.table.cellWidget(1, FIX_COL).findChild(QCheckBox).setChecked(True)
    assert f.result is not None and f.export_btn.isEnabled() and f.fig_btn.isEnabled()
    f.add_figure(); f.export_table()
    assert path.exists() and not s.project.figures.pop()['params'].get('fixed')
    f.run(); win.wait()
    assert f.result.taus()[0] == 1.5
    f.add_figure(); f.export_table()
    with path.open(encoding='utf-8-sig') as file:
        tau = next(row for row in csv.DictReader(file) if row['parameter'] == 'tau1')
    assert float(tau['value']) == 1.5 and tau['fixed'] == 'yes'
    spec, = s.project.figures
    assert spec['params']['fixed'] == ['tau1']
    assert spec['params']['initial'] == {'tau1': 1.5}
    data = _csv(s, spec, tmp_path/'fixed')
    np.testing.assert_allclose(data[:, 2], f.result.predicted, atol=1e-10)
    f.t0.setText('0.01')
    f.add_figure()
    assert len(s.project.figures) == 2 and f.result is not None
    assert s.project.figures[-1]['params']['t0'] == spec['params']['t0']


def test_edit_while_running_keeps_snapshot(win, monkeypatch):
    s, f = win.s, win.pages['fit']
    tasks = []
    monkeypatch.setattr(s, 'run_async', lambda label, work, done, failed: tasks.append((work, done)))
    f.run()
    work, done = tasks.pop()
    f.table.item(1, 1).setText('1.5')
    f.table.cellWidget(1, FIX_COL).findChild(QCheckBox).setChecked(True)
    done(work())
    assert f.go.isEnabled() and f.result is not None
    assert not s.entry.analysis['fit']['settings'].get('fixed') and s.fits
    assert f.settings()['fixed'] == ['tau1']
    assert f.export_btn.isEnabled() and f.fig_btn.isEnabled()

def test_zero_width_uses_nearest_in_the_original_unit(win):
    s = win.s
    p = s.add_figure('kinetics', dict(wavelengths=[566.], half_width=0.))
    original = kinetics(s.processed(), 566., 0.)['y']
    s.add_step('to_energy')
    ds = s.processed()
    center, half = s.spectral_window(ds, 566., 0., p['params']['wl_unit'])
    np.testing.assert_allclose(kinetics(ds, center, half)['y'], original)


@pytest.mark.parametrize("mode", ["log", "linlog"])
def test_stale_linear_limits_during_log_paint(win, mode):
    axis = win.pages["fit"].resid.getPlotItem().getAxis("bottom")
    axis.scale_.mode = mode
    with np.errstate(all="raise"):
        for lo, hi in [(-500, 3000), (1000, 100000), (-5000, -900), (-2, np.inf)]:
            for spacing, ticks in axis.tickValues(lo, hi, 650):
                assert all(np.isfinite(v) and lo <= v <= hi for v in ticks)
                labels = axis.tickStrings(ticks, 1, spacing)
                assert not any("inf" in t or "nan" in t for t in labels)
        assert axis.tickStrings([3000], 1, 1) == [""]
        end = float(axis.scale_.fwd(3000))
        spacing, major = axis.tickValues(-1, end, 650)[0]
        labels = axis.tickStrings(major, 1, spacing)
        assert all(t in labels for t in ("10", "100", "1000"))


def test_switch_after_linear_fit_with_manual_zoom(win, monkeypatch):
    import sys
    from PySide6.QtCore import Qt
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda typ, exc, tb: errors.append(exc))
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.show()
    f = win.pages["fit"]
    f.tscale.buttons["linear"].click()
    f.run()
    win.wait()
    result = f.result
    assert result is not None
    for mode in ("linlog", "log", "log", "linlog"):
        f.tscale.buttons["linear"].click()
        f.curve.setXRange(-4, 3000, padding=0)
        win.wait()
        f.tscale.buttons[mode].click()
        win.wait()
        win.grab()
        assert not errors
        assert f.result is result
        for plot in (f.curve, f.resid):
            assert plot.scale.mode == mode
            lo, hi = plot.viewRange()[0]
            assert -20 < lo < hi < 30
            assert np.isfinite(plot.listDataItems()[0].xData).all()
