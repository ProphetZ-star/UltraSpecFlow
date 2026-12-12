"""Interaction checks for the resizable work area and localized results."""
import csv

import pytest
from PySide6.QtCore import QPointF, Qt, QThreadPool
from PySide6.QtTest import QTest

from trgui.app import make_app
from trgui.mainwindow import MainWindow
from tests.test_series import sources


@pytest.fixture
def workspace(tmp_path):
    app = make_app([])
    win = MainWindow()

    def flush():
        for _ in range(5):
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()

    try:
        win.resize(1180, 760)
        win.show()
        win.activateWindow()
        page = win.pages['import']
        page.add_files(list(sources(tmp_path)))
        flush()
        page.do_import()
        flush()
        yield win, flush
    finally:
        win.s.dirty = False
        win.close()
        win.deleteLater()
        app.processEvents()


def test_panes_and_pending(workspace):
    w, flush = workspace
    assert w.project_label.geometry().right() < w.tab_buttons['import'].parent().x()
    w.show_page('fig')
    flush()
    fig = w.pages['fig']
    assert not fig.prev_card.isVisible()
    w.pane_actions[0].trigger()
    flush()
    assert w.sidebar.isHidden() and fig.prev_card.isVisible()
    w.pane_actions[1].trigger()
    w.open_step('subtract_pre_t0')
    flush()
    pre = w.pages['pre']
    assert pre.scope.isVisible() and w.panels.isVisible()
    w.reset_columns()
    flush()
    assert not pre.scope.isVisible()
    left, _, right = w.columns.sizes()
    w.columns.moveSplitter(left - 30, 1)
    w.columns.moveSplitter(w.columns.width() - right + 20, 2)
    assert w.columns.sizes()[0] < left and w.columns.sizes()[2] < right
    edit = pre.form.inputs['t_max'][1]
    edit.setText('-0.3')
    assert '未应用' in pre.param_title.text()
    assert w.s.step_values(pre.step)['t_max'] != -0.3
    QTest.keyClick(edit, Qt.Key_Return, Qt.ControlModifier)
    flush()
    assert w.s.step_values(pre.step)['t_max'] == -0.3
    assert pre.apply_btn.text() == '应用'


def test_map_and_peak_jump(workspace):
    w, flush = workspace
    w.show_page('explore')
    flush()
    page = w.pages['explore']
    view = page.map
    values = []
    view.hovered.connect(values.append)
    original = w.s.cursor
    vb = view.plot.vb
    view._hover((vb.mapViewToScene(QPointF(500, 0)),))
    assert '500 nm' in values[-1] and w.s.cursor == original
    vb.setXRange(490, 510, padding=0)
    flush()
    pos = view.glw.mapFromScene(vb.sceneBoundingRect().center())
    QTest.mouseDClick(view.glw.viewport(), Qt.LeftButton, Qt.NoModifier, pos)
    QTest.mouseRelease(view.glw.viewport(), Qt.LeftButton, Qt.NoModifier, pos)
    flush()
    assert vb.viewRange()[0][0] <= 450
    page.cursor_to(500, 1)
    width = page._widths()[1]
    page.to_peaks()
    flush()
    fit = w.pages['fit']
    assert w.current == 'fit' and fit.mode.value() == 'peaks'
    assert float(fit.peak.delay.text()) == 1
    assert float(fit.peak.width.text()) == pytest.approx(100 * width)


def test_series_display_and_csv(workspace, tmp_path):
    w, flush = workspace
    s = w.s
    opts = dict(delay=1., wl_unit='nm')
    s.record_peaks(opts, s.run_peaks(s.processed(), opts))
    ana = w.pages['ana']
    ana.sub.setValue('series')
    w.show_page('ana')
    flush()
    g = ana.series
    g.mode.setCurrentIndex(1)
    g.run()
    flush()
    col = g.headers.index('center1 (nm)')
    assert '峰位' in g.table.horizontalHeaderItem(col).text()
    g.write_csv(tmp_path/'series.csv')
    with (tmp_path/'series.csv').open(encoding='utf-8-sig') as file:
        header, first, last = csv.reader(file)
    assert header[col] == 'center1 (nm)'
    for i, value in enumerate(g.values[0][col:], col):
        assert g.table.item(0, i).text() == f'{value:.4g}'
        assert g.table.item(0, i).toolTip() == first[i] == str(value)
