"""Second 1.0.5 review: editing pins in place, one top bar with an icon menu, short data summary, template chip
in the chain section, aligned residual axes, folding groups with one click."""
import numpy as np
import pytest
from PySide6.QtCore import QThreadPool, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest

from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui import style


@pytest.fixture
def win(tmp_path):
    app = make_app([])
    w = MainWindow()
    w.resize(1440, 900)
    w.show()
    wl = np.linspace(450.3, 650.7, 41)
    t = np.array([-1, 0, .5, 1, 2, 5, 10, 50, 200])
    z = 3000 * np.exp(-((wl[None] - 540) / 30) ** 2) * np.exp(-np.clip(t, 0, None)[:, None] / 4)
    for k, name in enumerate(('Sample_5uJ.csv', 'Sample_10uJ.csv', 'Other.csv')):
        path = tmp_path / name
        np.savetxt(path, np.column_stack([t, z * (k + 1)]), delimiter=',',
                   header='Delay (ps),' + ','.join(map(str, wl)), comments='')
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


def test_move_pin_in_place(win):
    app, w, wait = win
    s = w.s
    w.show_page('explore'); wait()
    e = w.pages['explore']
    rows = s.pin_rows('t')
    assert len(rows) >= 3                                   # Explore's default delays
    before = [p['value'] for p, _, _ in rows]
    s.edit_pin('t', 1)                                      # hidden pins are shown again after an edit
    assert e.move_pin('t', 1, '9.2') is None                # snaps to the nearest delay, 10 ps
    app.processEvents()                                     # the page redraws on the next turn
    after = [p['value'] for p, _, _ in s.pin_rows('t')]
    assert after[1] == 10 and after[:1] + after[2:] == before[:1] + before[2:]
    assert not s.pin_rows('t')[1][0]['hidden'] and s.dirty
    assert '10 ps' in ''.join(l.text() for l in e.spec_pins.findChildren(type(e.cur_v)))
    for text, word in (('abc', '不是数值'), ('9999', '超出数据范围'), (str(before[0]), '已有钉点')):
        problem = e.move_pin('t', 1, text)
        assert word in problem and s.pin_rows('t')[1][0]['value'] == 10
    j = len(s.pin_rows('wl')) - 1
    assert e.move_pin('wl', j, '600') is None
    assert s.pin_rows('wl')[j][1] == pytest.approx(600.6)
    # eV: the same edit works in the converted unit
    s.add_step('to_energy'); wait()
    w.show_page('explore'); wait()
    assert e.move_pin('wl', j, '2.3') is None
    p = s.pin_rows('wl')[j][0]
    assert p['unit'] == 'eV' and abs(p['value'] - 2.3) < .02


def test_one_bar_with_icon_menu_and_shortcuts(win):
    app, w, wait = win
    assert not w.menuBar().actions()                        # no native menu bar row
    texts = [a.text() for a in w.app_menu.actions() if a.text()]
    for t in ('新建项目', '打开项目…', '保存', '另存为…', '导入数据文件…', '撤销', '重做', '显示数据栏',
              '显示参数栏', '恢复默认栏宽', '关于 UltraSpecFlow', '退出'):
        assert t in texts
    keys = {a.shortcut().toString() for a in w.actions() if not a.shortcut().isEmpty()}
    assert {'Ctrl+N', 'Ctrl+O', 'Ctrl+S', 'Ctrl+Z', 'Ctrl+Y', 'Ctrl+Return'} <= keys
    assert QKeySequence(QKeySequence.SaveAs).toString() in keys
    w.left_switch.click()
    assert w.sidebar.isHidden() and not w.pane_actions[0].isChecked()
    w.pane_actions[0].setChecked(True)
    assert w.left_switch.isChecked() and w.sidebar.isVisible()
    w.s.add_step('subtract_pre_t0'); wait()
    w.activateWindow(); w.setFocus()
    assert w.s._undo and not w.s._redo
    QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)        # undo works with the menu closed
    app.processEvents()
    assert w.s._redo


def test_short_summary_and_chip_in_chain_section(win):
    app, w, wait = win
    w.show_page('pre'); wait()
    assert w.ds_label.text() == 'Sample_5uJ · 9×41'
    assert '个延时' in w.ds_label.toolTip()
    side = w.sidebar
    assert side.tpl_chip.isVisible() and side.tpl_chip.text() == '独立处理链'
    assert not side.scope_note.isVisible() and '只影响这份数据' in side.tpl_chip.toolTip()
    for e in w.s.entries[:2]:
        e.template = 'TA-默认'
    side.refresh_recipe()
    assert side.tpl_chip.text() == '模板 TA-默认 · 2 个数据在用' and '改模板' in side.tpl_chip.toolTip()
    assert 'UltraSpecFlow' in w.logo.toolTip()


def test_residual_axis_matches_the_fit_axis(win):
    app, w, wait = win
    fit = w.pages['fit']
    w.show_page('fit'); wait()
    fit.run(); wait()
    for _ in range(3):
        fit.curve.repaint(); fit.resid.repaint(); app.processEvents()
    a, b = (p.getPlotItem().getAxis('left') for p in (fit.curve, fit.resid))
    assert a.width() == b.width() > 0
    assert fit.curve.getPlotItem().vb.sceneBoundingRect().left() == pytest.approx(
        fit.resid.getPlotItem().vb.sceneBoundingRect().left(), abs=1)
    right = fit.curve.getPlotItem().layout.getContentsMargins()[2]
    assert right >= 10


def test_group_title_folds_with_one_click(win):
    app, w, wait = win
    s = w.s
    tree = w.sidebar.data
    g = tree.topLevelItem(0)
    assert g.childCount() == 3 and g.isExpanded()
    w.sidebar._pick_data(g)
    assert not g.isExpanded()
    s.entriesChanged.emit(); app.processEvents()           # stays folded when the list is rebuilt
    g = tree.topLevelItem(0)
    assert not g.isExpanded()
    w.sidebar._pick_data(g)
    assert g.isExpanded()
