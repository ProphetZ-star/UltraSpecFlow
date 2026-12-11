"""Regression tests for the two 2026-12-12 review findings."""
import csv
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


def test_legacy_task_and_missing_band_are_blocked(win, tmp_path):
    s, f = win.s, win.pages['fit']
    f.run(); win.wait(); f.add_figure()
    p = s.project.figures[0]
    del p['params']['wl_unit']
    del s.entry.analysis['fit']['settings']['wl_unit']
    path = tmp_path/'legacy.trsproj'
    s.save_project(path)
    s.open_project(path); win.wait()
    assert f.result is None and '单位' in f.error.text() and not f.center_wl.text()
    p = s.project.figures[0]
    with pytest.raises(ValueError, match='单位'):
        s.build_figure(p, tmp_path)
    p['params'].update(wl_unit='nm', center=999.)
    with pytest.raises(ValueError, match='超出'):
        s.build_figure(p, tmp_path)
    with pytest.raises(ValueError, match='没有测量通道'):
        s.run_fit(s.processed(), dict(center=570., half_width=1.))
    with pytest.raises(ValueError, match='半宽'):
        s.run_fit(s.processed(), dict(center=604., half_width=-1.))


def test_changed_input_blocks_output_then_fixed_fit_matches_csv(win, tmp_path, monkeypatch):
    s, f = win.s, win.pages['fit']
    path = tmp_path/'table.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(path), 'CSV'))
    f.run(); win.wait()
    assert f.result is not None and f.export_btn.isEnabled()
    f.table.item(1, 1).setText('1.5')
    assert f.result is None and '已过期' in f.stats.text()
    assert f.table.item(1, 2).text() == '—' and not f.resid.listDataItems()
    f.run(); win.wait()
    assert f.result is not None
    f.table.cellWidget(1, FIX_COL).findChild(QCheckBox).setChecked(True)
    assert f.result is None and not f.export_btn.isEnabled() and not f.fig_btn.isEnabled()
    f.add_figure(); f.export_table()
    assert not path.exists() and not s.project.figures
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
    assert len(s.project.figures) == 1 and f.result is None


def test_edit_while_running_discards_late_result(win, monkeypatch):
    s, f = win.s, win.pages['fit']
    tasks = []
    monkeypatch.setattr(s, 'run_async', lambda label, work, done, failed: tasks.append((work, done)))
    f.run()
    work, done = tasks.pop()
    f.table.item(1, 1).setText('1.5')
    f.table.cellWidget(1, FIX_COL).findChild(QCheckBox).setChecked(True)
    done(work())
    assert f.go.isEnabled() and f.result is None
    assert 'fit' not in (s.entry.analysis or {}) and not s.fits
    assert f.settings()['fixed'] == ['tau1']
    assert not f.export_btn.isEnabled() and not f.fig_btn.isEnabled()

def test_zero_width_uses_nearest_in_the_original_unit(win):
    s = win.s
    p = s.add_figure('kinetics', dict(wavelengths=[566.], half_width=0.))
    original = kinetics(s.processed(), 566., 0.)['y']
    s.add_step('to_energy')
    ds = s.processed()
    center, half = s.spectral_window(ds, 566., 0., p['params']['wl_unit'])
    np.testing.assert_allclose(kinetics(ds, center, half)['y'], original)
