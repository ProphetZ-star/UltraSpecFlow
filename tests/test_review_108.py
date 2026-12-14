"""Regression coverage for the 1.0.8 review."""
import csv

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from tests.test_core import _synthetic
from tests.test_fit_consistency import win
from tests.test_trial_ui import ui
from trcore.steps import select_rounds
from trgui.log_text import log_text
from trgui.plotting import plot_rows, write_rows


def test_unmeasurable_round_never_passes_threshold():
    ds = _synthetic(nr=3, noise=.01)
    z = np.random.default_rng(2).normal(size=ds.data.shape)
    z[0] = 0
    mixed = ds.with_(data=z)
    fallback = select_rounds(mixed, min_correlation=.95)
    assert fallback.rounds_in_use == [0, 1, 2]
    assert '1 轮无法计算' in fallback.meta['warnings'][0]
    assert select_rounds(mixed, rounds=[0, 2], min_correlation=.95).rounds_in_use == [0, 2]
    z[2] = z[1]
    passed = select_rounds(ds.with_(data=z), min_correlation=.95)
    assert passed.rounds_in_use == [1, 2]
    assert '2 轮达标' in passed.meta['warnings'][0]
    flat = select_rounds(ds.with_(data=np.zeros_like(z)), min_correlation=-1)
    assert flat.rounds_in_use == [0, 1, 2]
    assert '无法评估' in flat.meta['warnings'][0]
    assert '3 轮无法计算' in log_text(flat.log[-2])
    assert '未按阈值' in log_text(flat.log[-1])


def test_switch_outside_explore(ui, tmp_path):
    app, w, e, path = ui
    s = w.s
    e.cursor_to(500, 1)
    w.show_page('fit')
    path2 = tmp_path / 'two.csv'
    path2.write_bytes(path.read_bytes())
    s.add_entry(path2, 'matrix', {}, '', {})
    s.set_current(1)
    app.processEvents()
    assert not s.cursor_shown and not s.fit_sources('wl')
    s.cursor, s.cursor_shown = (550, 1), True
    s.remove_entry(0)
    assert s.cursor_shown
    project = tmp_path / 'cursor.usf'
    s.save_project(project)
    s.open_project(project)
    assert not s.cursor_shown
    s.cursor_shown = True
    s.remove_entry(0)
    assert not s.cursor_shown


def test_global_guide_cannot_submit_twice(win, monkeypatch):
    win.show_page('ana')
    a = win.pages['ana']
    jobs = []
    monkeypatch.setattr(win.s, 'run_async', lambda *args: jobs.append(args))
    a.guide_run.click()
    a.draw()
    a.guide_run.click()
    a.go.click()
    a.run()
    assert len(jobs) == 1 and not a.go.isEnabled() and not a.guide_run.isEnabled()
    jobs[0][3]('test failure')
    assert a.go.isEnabled() and a.guide_run.isEnabled()
    a.go.click()
    assert len(jobs) == 2
    jobs[1][2](jobs[1][1]())
    assert a.result and a.go.isEnabled() and a.guide_run.isEnabled()


def test_cursor_legend_and_plot_gestures(ui, tmp_path):
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    w.s.pin('wl', 550)
    w.s.pin('t', 0)
    e.set_legends(True)
    app.processEvents()
    e.cursor_to(600, 1)
    app.processEvents()
    menus = []
    def close_menu():
        for menu in app.topLevelWidgets():
            if isinstance(menu, QMenu) and menu.isVisible():
                menus.append([a.text() for a in menu.actions()])
                menu.close()

    for legend in (e.kin_pins, e.spec_pins):
        chip = legend.lay.itemAt(1).widget()
        QTest.mouseClick(chip, Qt.RightButton)
        assert w.s.cursor_shown and chip.isVisible() and chip.parent() is not None
        pos = chip.rect().center()
        QTimer.singleShot(0, close_menu)
        app.sendEvent(chip, QContextMenuEvent(QContextMenuEvent.Mouse, pos, chip.mapToGlobal(pos)))
        assert '移除' in menus[-1]
    for plot in (e.kin, e.spec):
        viewport = plot.viewport()
        QTest.mouseClick(viewport, Qt.RightButton)
        app.processEvents()
        if app.activePopupWidget():
            app.activePopupWidget().close()
        rows = plot_rows(plot.getPlotItem())
        assert w.s.cursor_shown and len(rows[0]) == 4
        path = tmp_path / 'display.csv'
        write_rows(path, rows)
        with path.open(encoding='utf-8-sig') as file:
            assert len(next(csv.reader(file))) == 4
        center = viewport.rect().center()
        QTest.mousePress(viewport, Qt.LeftButton, pos=center-QPoint(40, 20))
        QTest.mouseMove(viewport, center+QPoint(40, 20))
        QTest.mouseRelease(viewport, Qt.LeftButton, pos=center+QPoint(40, 20))
        assert w.s.cursor_shown and len(plot.listDataItems()) == 2
        QTest.mouseClick(viewport, Qt.LeftButton, pos=center)       # a click that does not move hides it
        app.processEvents()
        assert not w.s.cursor_shown and len(plot.listDataItems()) == 1
        e.cursor_to(600, 1)
        app.processEvents()


def test_hidden_normalization_reference(ui):
    app, w, e, _ = ui
    assert not e.cur_wl.text() and not e.cur_t.text() and e.cur_v.text() == '—'
    e.cursor_to(550, 1)
    e.norm.buttons['point'].click()
    w.activateWindow()
    app.processEvents()
    QTest.keyClick(w, Qt.Key_Escape)
    assert not w.s.cursor_shown and not e.pin_axis.isEnabled()
    assert '550 nm' in e.norm_note.text() and '1 ps' in e.norm_note.text()
    assert e.cur_v.text() == '—' and not e.cur_wl.text()
    e.add_kinetics()
    assert w.s.project.figures[-1]['params']['norm_at'] == 1


def test_empty_cursor_box_left_without_typing_is_not_an_error(ui):
    app, w, e, _ = ui
    assert not w.s.cursor_shown and e.cur_wl.text() == ''
    for box in (e.cur_wl, e.cur_t):
        box.editingFinished.emit()
    assert e.cur_error.isHidden() and not w.s.cursor_shown
