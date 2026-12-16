import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from PySide6.QtWidgets import QHeaderView
from trgui.app import make_app
from trgui.mainwindow import MainWindow


@pytest.fixture
def ui(tmp_path):
    app = make_app([])
    win = MainWindow()
    path = tmp_path / 's.csv'
    path.write_text('Delay (ps),500,550,600\n-1,1,2,3\n0,2,3,4\n1,3,4,5\n10,2,4,8\n')
    win.s.add_entry(path, 'matrix', {}, '', {})
    win.s.set_current(0)
    win.show()
    win.show_page('explore')
    app.processEvents()
    yield app, win, win.pages['explore'], path
    win.s.dirty = False
    win.close()
    win.deleteLater()
    app.processEvents()


def test_interactive_queue_widths(ui):
    app, win, _, path = ui
    win.show_page('import')
    p = win.pages['import']
    h = p.table.horizontalHeader()
    # An empty queue has file, recognition and status; condition columns appear with data.
    widths = [225, 146, 73]
    assert h.count() == 3
    for i, width in enumerate(widths):
        assert h.sectionResizeMode(i) == QHeaderView.Interactive
        h.resizeSection(i, width)
    p.add_files([str(path)])
    app.processEvents()
    p.clear_queue()
    assert [h.sectionSize(i) for i in range(3)] == widths


def test_time_split(ui):
    _, _, e, _ = ui
    for mode in ('linlog', 'log', 'linear'):
        e.tscale.setValue(mode)
        e.redraw()
        for view in (e.map, e.kin):
            assert view.split.isVisible() == (mode == 'linlog')
            assert view.split.value() == 2.
            assert float(view.scale.inv(view.scale.fwd(15))) == pytest.approx(15)
        assert ('2 ps' in e.map.axis.labelString()) == (mode == 'linlog')


def test_cursor_input_and_validation(ui):
    app, w, e, _ = ui
    for box, value in [(e.cur_wl, '541'), (e.cur_t, '8')]:
        box.setText(value)
        box.editingFinished.emit()
    assert w.s.cursor == (550, 10)
    for bad in ('x', 'inf', '-500'):
        e.cur_t.setText(bad)
        e.cur_t.editingFinished.emit()
        assert w.s.cursor == (550, 10) and not e.cur_error.isHidden()
    w.s.add_step('to_energy')
    app.processEvents()
    e.cur_wl.setText('2.07')
    e.cur_wl.editingFinished.emit()
    assert w.s.cursor[0] == pytest.approx(1239.841984 / 600)
    assert 'eV' in e.wl_label.text()
    e.cur_wl.setText('600')
    e.cur_wl.editingFinished.emit()
    assert w.s.cursor[0] < 3 and not e.cur_error.isHidden()


def test_map_pins_follow_axes_and_visibility(ui):
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    w.s.pin('wl', 550); w.s.pin('t', 10); w.s.pin('wl', 900)
    app.processEvents()
    assert [ln.value() for ln in e.map.pin_lines] == [550, float(e.map.scale.fwd(10))]
    w.s.edit_pin('t', 0); app.processEvents()
    assert len(e.map.pin_lines) == 1
    w.s.add_step('to_energy'); app.processEvents()
    assert e.map.pin_lines[0].value() == pytest.approx(1239.841984 / 550)
    w.s.edit_pin('wl', 0, remove=True); app.processEvents()
    assert not e.map.pin_lines


def test_pin_legend_actions(ui):
    from trgui.widgets import Chip
    from PySide6.QtWidgets import QToolButton
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    w.s.pin('wl', 500)
    app.processEvents()
    e.kin_pins.lay.itemAt(0).widget().toggled.emit(0)
    app.processEvents()
    assert w.s.pins_wl[0][1] and not e.map.pin_lines
    chip = e.kin_pins.lay.itemAt(0).widget()
    assert isinstance(chip, Chip)
    # No ✎ / × buttons; a right press does not toggle the curve (the menu edits or removes it).
    assert not chip.findChildren(QToolButton)
    QTest.mouseClick(chip, Qt.RightButton)
    app.processEvents()
    assert w.s.pins_wl[0][1]
    chip = e.kin_pins.lay.itemAt(0).widget()
    QTest.mouseClick(chip, Qt.LeftButton)
    app.processEvents()
    assert not w.s.pins_wl[0][1]
    chip = e.kin_pins.lay.itemAt(0).widget()
    chip.removed.emit(chip.value)
    app.processEvents()
    assert not w.s.pins_wl
    for i in range(9):
        w.s.pin('wl', 501 + i)
    app.processEvents()
    app.processEvents()
    assert e.kin_pins.horizontalScrollBar().maximum() > 0


def test_map_fills_view(ui):
    _, _, e, _ = ui
    rect = e.map.default_rect
    np.testing.assert_allclose(e.map.plot.vb.viewRange(),
                               [[rect.left(), rect.right()], [rect.top(), rect.bottom()]])


def test_full_frame(ui):
    _, w, e, _ = ui
    for plot in (e.map.plot, e.kin.getPlotItem(), w.pages['ana'].p_s.getPlotItem()):
        assert plot.vb.borderRect.pen().widthF() == 1
        assert not plot.getAxis('top').isVisible()


def test_context_pin_and_restore(ui):
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QMenu
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    menu = QMenu()
    e.map.plot.context_actions(menu, QPointF(540, float(e.map.scale.fwd(8))))
    for action in menu.actions():
        action.trigger()
    app.processEvents()
    assert w.s.pins_wl == [(550, False)] and w.s.pins_t == [(10, False)]
    for plot in (e.map.plot, e.kin.getPlotItem()):
        plot.reset_view()
        old = plot.vb.viewRange()
        plot.vb.scaleBy((.3, .3))
        plot.reset_view()
        np.testing.assert_allclose(old, plot.vb.viewRange())


def test_colorbar_reserves_text_space(ui):
    _, _, e, _ = ui
    axis = e.map.bar.getAxis('right')
    assert axis.fixedWidth is None and axis.style['autoExpandTextSpace']



def test_pin_legend_menu_is_readable(ui):
    """The legend's right-click menu has the app's white menu background (a bare 'background:transparent' on
    the legend body used to reach it, and the menu showed black)."""
    from PySide6.QtGui import QColor
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    w.s.pin('wl', 500)
    app.processEvents()
    menu = e.kin_pins.lay.itemAt(0).widget().context_menu()
    menu.ensurePolished(); menu.adjustSize()
    image = menu.grab().toImage()
    corner = QColor(image.pixel(menu.width() - 4, menu.height() // 2))
    assert corner.alpha() == 255 and min(corner.red(), corner.green(), corner.blue()) > 240


def test_picked_colour_map_survives_redraw(ui):
    """A colour map picked from the colour bar's right-click menu stays when Explore redraws the map (moving a
    pinned slice redraws it, and used to restore the default colours)."""
    import pyqtgraph as pg
    from PySide6.QtCore import QPointF, Qt
    app, w, e, csv = ui

    class RightClick:
        def button(self): return Qt.MouseButton.RightButton
        def screenPos(self): return QPointF(0, 0)
        def accept(self): pass
    bar = e.map.bar
    bar.mouseClickEvent(RightClick())
    bar.colorMapMenu.close()
    pick = pg.colormap.get('CET-L9')
    bar.colorMapMenu.sigColorMapTriggered.emit(pick)
    assert bar.colorMap() is pick
    draws, set_data = [], e.map.set_data
    e.map.set_data = lambda *a, **k: (draws.append(1), set_data(*a, **k))
    w.s.pin('wl', 550)
    for _ in range(3):
        app.processEvents()
    assert draws                            # the map was redrawn
    from trgui.plotting import palette_of
    assert palette_of(e.map.bar.colorMap()) == palette_of(pick)
    assert w.s.project.colormaps['TA'] == palette_of(pick) and w.s.dirty
    # Saved with the project: a reopened project draws its maps with the picked colours.
    path = csv.with_suffix('.usf')
    w.s.save_project(path)
    w.s.open_project(path)
    w.s.set_current(0)
    w.show_page('explore')
    for _i in range(3):
        app.processEvents()
    assert palette_of(e.map.bar.colorMap()) == palette_of(pick)
    w.s.new_project()
    w.s.add_entry(path.with_suffix('.csv'), 'matrix', {}, '', {})
    w.s.set_current(0)
    for _i in range(3):
        app.processEvents()
    assert palette_of(e.map.bar.colorMap()) != palette_of(pick)      # a new project: default colours

def test_pin_legend_rebuilt_in_visible_view(ui):
    app, w, e, _ = ui
    w.resize(1440, 900)
    app.processEvents()
    w.s.entry.pins.clear()
    e.cursor_to(*w.s.cursor)
    for i in range(8):
        w.s.pin('wl', 510 + i)
        w.s.pin('t', i / 2)
    for width, height in [(1440, 900), (1180, 720), (1440, 900)]:
        w.resize(width, height)
        for _ in range(3):
            app.processEvents()
        e.redraw_curves()
        app.processEvents()
        for legend in (e.kin_pins, e.spec_pins):
            assert legend.width() >= 80 and legend.height() >= 20
            assert legend.lay.count() == 9      # the shown cursor and eight pins
            assert legend.lay.itemAt(8).widget().isVisible()
            assert legend.horizontalScrollBar().maximum() > 0


def test_linlog_padded_linear_ticks(ui):
    _, _, e, _ = ui
    e.kin.set_scale('linlog')
    e.map.set_scale('linlog')
    for axis in (e.kin.getPlotItem().getAxis('bottom'), e.map.axis):
        for size in (250, 400, 700):
            for lo in (-1, -1.54, -.3):
                spacing, major = axis.tickValues(lo, float(axis.scale_.fwd(3000)), size)[0]
                text = axis.tickStrings(major, 1, spacing)
                assert '-0' not in text and '0' in text
                if lo <= -1:
                    assert text == ['-1', '0', '1', '2', '10', '100', '1000']


def test_figure_buttons_count_only_exportable_curves(ui):
    app, w, e, _ = ui
    w.s.entry.pins.clear()
    for v in (510, 520, 530, 900):
        w.s.pin('wl', v)
    for v in (1, 2):
        w.s.pin('t', v)
    app.processEvents()
    buttons = (e.map_btn, e.kin_btn, e.spec_btn)
    assert all(b.text() == '加入出图' for b in buttons)
    assert '二维图' in e.map_btn.toolTip()
    assert '3 条动力学' in e.kin_btn.toolTip() and '2 条光谱' in e.spec_btn.toolTip()
    e.cursor_to(*w.s.cursor)                 # a click on the map shows the cursor
    w.s.edit_pin('wl', 0)
    w.s.edit_pin('t', 0)
    w.s.edit_pin('t', 1)
    app.processEvents()
    assert all(b.text() == '加入出图' for b in buttons)
    assert '2 条动力学' in e.kin_btn.toolTip()
    assert '1 条光谱' in e.spec_btn.toolTip() and '光标' in e.spec_btn.toolTip()
    e.add_kinetics()
    e.add_spectra()
    assert w.s.project.figures[-2]['params']['wavelengths'] == [520, 530]
    assert w.s.project.figures[-1]['params']['delays'] == [w.s.cursor[1]]
    w.show_page('fit')
    fit = w.pages['fit']
    assert fit.fig_btn.text() == fit.peak.add.text() == w.pages['ana'].fig_btn.text() == '加入出图'


def test_cursor_hidden_until_map_click_and_hidden_by_click_elsewhere(ui):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app, w, e, _ = ui
    w.s.entry.pins.clear(); w.s.pin('wl', 550); app.processEvents()
    dashed = lambda p: [c for c in p.listDataItems() if c.opts['pen'].style() == Qt.DashLine]
    # opening Explore: no cursor lines, no dashed cursor curves, no legend entry, pin buttons wait for a click
    assert not w.s.cursor_shown and not e.map.vline.isVisible() and not e.map.hline.isVisible()
    assert not dashed(e.kin) and not dashed(e.spec) and not e.kin.marker.isVisible()
    assert e.kin_pins.lay.count() == 1 and not e.pin_axis.isEnabled()
    assert all(i is not None for v, i in w.s.fit_sources('wl'))       # the fit pages are not offered the cursor
    e.cursor_to(600., 1.)
    assert w.s.cursor_shown and e.map.vline.isVisible() and dashed(e.kin) and dashed(e.spec)
    assert e.kin_pins.lay.count() == 2 and e.pin_axis.isEnabled()
    QTest.mouseClick(e.map.glw.viewport(), Qt.LeftButton)     # a press on the map keeps it
    app.processEvents()
    assert w.s.cursor_shown
    QTest.mouseClick(e.kin_btn, Qt.LeftButton)                   # buttons act on the cursor: it stays too
    assert w.s.cursor_shown
    where = w.s.cursor
    QTest.mouseClick(e.kin_card.title, Qt.LeftButton)         # noninteractive area
    app.processEvents()
    assert not w.s.cursor_shown and not e.map.vline.isVisible() and not dashed(e.kin)
    assert w.s.cursor == where and not e.pin_axis.isEnabled()
