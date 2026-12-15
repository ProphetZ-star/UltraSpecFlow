"""Fixes from the 1.0.4 interface review: top-bar chips, peak table boxes, number fields, plot CSV export,
figure output folder and removing a whole group."""
import csv
import json
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool, Qt
from PySide6.QtWidgets import QCheckBox, QLabel

from trcore import export
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.pages.peaks import FIX_COL
from trgui.plotting import CurvePlot, MapView, plot_rows, write_rows
from trgui.widgets import NumberEdit, concise


@pytest.fixture
def win(tmp_path):
    app = make_app([])
    w = MainWindow()
    w.resize(1440, 900)
    w.show()
    path = tmp_path / 's.csv'
    wl = np.linspace(450.3, 650.7, 41)
    t = np.array([-1, 0, .5, 1, 2, 5, 10])
    z = np.exp(-((wl[None] - 540) / 30) ** 2) * np.exp(-np.clip(t, 0, None)[:, None] / 4)
    np.savetxt(path, np.column_stack([t, z]), delimiter=',', header='Delay (ps),' + ','.join(map(str, wl)), comments='')
    for _ in range(3):
        w.s.add_entry(path, 'matrix', {}, '', {})
    w.s.set_current(0)
    app.processEvents()

    def wait():
        for _ in range(3):
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()
    yield app, w, wait
    w.s.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


def test_template_chip_keeps_its_height(win):
    app, w, wait = win
    w.show_page('pre'); wait()
    chip = w.sidebar.tpl_chip                       # moved from the top bar to the chain section (1.0.5)
    assert chip.isVisible()
    for c in (chip, w.sidebar.badge):
        assert c.sizePolicy().verticalPolicy().name == 'Fixed'
    assert chip.height() <= 30


def test_peak_fixed_column_has_one_box_per_row(win):
    app, w, wait = win
    page = w.pages['fit']; page.mode.setValue('peaks')
    w.show_page('fit'); wait()
    g = page.peak
    first = g.table.cellWidget(0, FIX_COL)
    for n in (2, 1, 3):
        g.n.setValue(n)
        app.processEvents()
        for row in range(g.table.rowCount()):
            assert len(g.table.cellWidget(row, FIX_COL).findChildren(QCheckBox)) == 1
    assert g.table.cellWidget(0, FIX_COL) is first
    g.table.item(0, 1).setText('540')
    g.fixed_box(0).setChecked(True)
    assert g.settings()['fixed'] == [g.names[0]]


def test_number_fields_show_short_values_and_keep_exact_ones(win):
    assert [concise(v) for v in (590.6158357771261, 2.0994123, 0.007, 1234.567, -0.5, 0.0)] == \
        ['590.62', '2.0994', '0.007', '1234.6', '-0.5', '0']
    edit = NumberEdit()
    edit.setText('590.6158357771261')
    assert edit.displayText() == '590.62' and edit.text() == '590.6158357771261' and edit.cursorPosition() == 0
    edit.setText('590.62')
    assert edit.text() == '590.62'
    edit.setText('590.6158357771261')
    edit.selectAll(); edit.insert('600')
    assert edit.text() == '600'
    app, w, wait = win
    fit = w.pages['fit']
    w.show_page('fit'); wait()
    fit.center_wl.setText('530.4123456789')
    assert fit.center_wl.displayText() == '530.41'
    assert fit.settings()['center'] == 530.4123456789


def test_plot_rows_follow_the_display(win, tmp_path):
    app, w, wait = win
    p = CurvePlot(time_axis=True, x_title='延时 (ps)', y_title='ΔA')
    p.set_scale('linlog')
    t = np.array([.5, 1, 10, 100.])
    p.line(t, [1, 2, 3, 4], '#000', name='a')
    hidden = p.line(t, [5, 6, 7, 8], '#000', name='b')
    hidden.hide()
    rows = plot_rows(p.getPlotItem())
    assert rows[0] == ['延时 (ps) · a', 'ΔA · a']
    np.testing.assert_allclose([float(r[0]) for r in rows[1:]], t)
    m = MapView()
    ds = w.s.processed()
    m.set_data(ds)
    rows = plot_rows(m.plot)
    assert rows[0][0].startswith('延时 (ps)') and len(rows[0]) == len(ds.wl) + 1
    assert len(rows) == len(ds.t) + 1 and float(rows[1][0]) == ds.t[0]
    write_rows(tmp_path / 'm.csv', rows)
    with open(tmp_path / 'm.csv', encoding='utf-8-sig') as f:
        assert next(csv.reader(f))[0] == rows[0][0]


def test_figures_folder_keeps_only_figures(tmp_path, monkeypatch):
    out = tmp_path / 'out'

    def fake_run(cmd, **kw):
        assert cmd[5:] == ['1']                 # a new Origin instance of its own, never the user's open Origin
        work = __import__('pathlib').Path(cmd[4])
        run = work / 'run-abc'; (run / '_work').mkdir(parents=True)
        for ext in ('.opju', '.png', '.pdf'):
            (run / f'fig{ext}').write_text('x')
        (run / 'batch_log.csv').write_text('ok')
        line = 'TRSTUDIO_RESULT ' + json.dumps(dict(ok=True, failed=[], run_dir=str(run)))
        return subprocess.CompletedProcess(cmd, 0, line + '\n', '')
    monkeypatch.setattr(export.subprocess, 'run', fake_run)
    plotting = export.Plotting(tmp_path, tmp_path / 'python.exe')
    monkeypatch.setattr(plotting, 'problems', lambda: [])
    job = export.FigureJob('ta_map', [str(tmp_path / 'a.csv')], name='fig')
    result = export.run_jobs([job], out, plotting)
    assert result['ok'] and result['run_dir'] == str(out.resolve())
    assert sorted(p.name for p in out.iterdir()) == ['fig.opju', 'fig.pdf', 'fig.png']
    result = export.run_jobs([job], out, plotting)          # a new version replaces the old one
    assert sorted(p.name for p in out.iterdir()) == ['fig.opju', 'fig.pdf', 'fig.png']


def test_remove_a_whole_group(win):
    app, w, wait = win
    s = w.s
    s.set_current(2)
    keep = s.entries[2]
    for i in range(3):
        s.set_current(i)
        s.add_figure('map', {})
    s.set_current(2)
    s.remove_entries([0, 1])
    assert s.entries == [keep] and s.index == 0
    assert [f['entry'] for f in s.project.figures] == [0]


def test_fit_pages_offer_explore_curves(win):
    app, w, wait = win
    s = w.s
    ds = s.processed()
    w.show_page('explore'); wait()
    explore = w.pages['explore']
    wl = [float(ds.wl[5]), float(ds.wl[20]), float(ds.wl[30])]
    s.entry.pins.clear()                                  # Explore places default pins on first view
    for v in wl:
        s.pin('wl', v)
    s.edit_pin('wl', 0)                                   # hide the first pin
    s.pin('t', float(ds.t[4]))
    explore.cursor_to(float(ds.wl[10]), float(ds.t[2]))
    assert s.fit_sources('wl') == [(wl[1], 1), (wl[2], 2), (float(ds.wl[10]), None)]
    assert s.fit_source('wl') == wl[1] and s.fit_source('t') == float(ds.t[4])
    # 「去拟合」 carries the cursor; the source list shows it after the visible pins
    explore.to_fit(); wait()
    fit = w.pages['fit']
    assert fit.settings()['center'] == float(ds.wl[10])
    assert fit.source.count() == 5 and fit.source.currentIndex() == 3 and fit.source.pins == 2
    assert '2 条可见钉点' in fit.source_field.findChild(QLabel).text()
    assert fit.source_note.isVisibleTo(fit.panel)
    fit.source.activated.emit(1)
    assert fit.settings()['center'] == wl[1] and fit.source.currentIndex() == 1
    fit.center_wl.setText('600')
    assert fit.source.currentText() == '手动输入'
    w.show_page('explore'); wait()
    explore.to_peaks(); wait()
    peak = fit.peak
    assert peak.settings()['delay'] == float(ds.t[2])
    assert peak.source.pins == 1 and peak.source.currentIndex() == 1
    peak.source.activated.emit(0)
    assert peak.settings()['delay'] == float(ds.t[4])


def test_fresh_fit_pages_start_from_the_first_visible_pin(win):
    app, w, wait = win
    s = w.s
    s.set_current(1)
    ds = s.processed()
    s.entry.pins.clear()
    s.pin('wl', float(ds.wl[3])); s.edit_pin('wl', 0)    # hidden: skipped (the old code took it)
    s.pin('wl', float(ds.wl[25]))
    s.pin('t', float(ds.t[5]))
    s.cursor = (float(ds.wl[12]), float(ds.t[1]))
    fit = w.pages['fit']
    w.show_page('fit'); wait()
    assert fit.settings()['center'] == float(ds.wl[25]) and fit.source.currentIndex() == 0
    fit.mode.setValue('peaks'); fit.refresh(); wait()
    assert fit.peak.settings()['delay'] == float(ds.t[5]) and fit.peak.source.currentIndex() == 0


def test_figure_move_waits_for_origin_to_let_go(tmp_path, monkeypatch):
    src, dst = tmp_path / 'fig.opju', tmp_path / 'out' / 'fig.opju'
    src.write_text('x'); dst.parent.mkdir()
    real, calls = export.os.replace, []

    def busy(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(32, 'in use')
        real(a, b)
    monkeypatch.setattr(export.os, 'replace', busy)
    export._move(src, dst, wait=5)
    assert dst.read_text() == 'x' and len(calls) == 3
    (tmp_path / 'g.opju').write_text('y')
    monkeypatch.setattr(export.os, 'replace', lambda a, b: (_ for _ in ()).throw(PermissionError(32, 'in use')))
    with pytest.raises(PermissionError, match='g.opju.*占用'):
        export._move(tmp_path / 'g.opju', tmp_path / 'out' / 'g.opju', wait=0.3)
