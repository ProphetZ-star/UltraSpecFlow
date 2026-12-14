import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from trgui.widgets import NumberListEdit
from tests.test_trial_ui import ui


def test_lifetimes(ui):
    field = NumberListEdit()
    raw = '5.157689663918704, 813.3861668569701'
    field.setText(raw)
    assert field.displayText() == '5.158, 813.4'
    assert field.text() == raw and raw in field.toolTip()
    field.selectAll()
    QTest.keyClicks(field, '1, 2')
    assert field.text() == '1, 2' and not field.toolTip()


@pytest.mark.parametrize('scale', ['linear', 'linlog', 'log'])
@pytest.mark.parametrize('energy', [False, True])
def test_drag(ui, scale, energy):
    app, w, e, _ = ui
    s = w.s
    s.entry.pins.clear()
    if energy:
        s.add_step('to_energy')
    app.processEvents()
    e.tscale.setValue(scale)
    e.redraw()
    a, b, c = map(float, e.view.wl)
    s.pin('wl', a)
    s.pin('t', 1.)
    app.processEvents()
    e.cursor_to(a, 1.)
    m = e.map
    assert m.vline.movable and m.hline.movable
    assert not w.pages['ana'].p_resid.vline.movable
    assert m.pin_lines[0].zValue() > m.vline.zValue()
    line = m.pin_lines[0]
    before = e.kin.listDataItems()[0].yData.copy()
    line.setValue(b)
    line.sigDragged.emit(line)
    assert not np.array_equal(before, e.kin.listDataItems()[0].yData)
    assert s.pins_wl[0][0] == a
    line.sigPositionChangeFinished.emit(line)
    assert s.pins_wl[0][0] == b and s.cursor == (a, 1.)
    s.pin('wl', c)
    app.processEvents()
    messages = []
    s.message.connect(messages.append)
    e._drag_line('wl', 0, c, True)
    assert s.pins_wl[0][0] == b and m.pin_lines[0].value() == b
    assert any('已有钉点' in msg for msg in messages)
    e._drag_line('t', 0, float(m.scale.fwd(9.8)), True)
    assert s.pins_t[0][0] == 10.
    e._drag_line('t', -1, -999, True)
    assert s.cursor == (a, 1. if scale == 'log' else -1.)
    e._drag_line('wl', -1, c, True)
    assert s.cursor == (c, 1. if scale == 'log' else -1.)


def test_mouse_drag_on_pin(ui):
    app, w, e, _ = ui
    s = w.s
    s.entry.pins.clear()
    s.pin('wl', 550.)
    app.processEvents()
    e.cursor_to(550., 1.)
    m = e.map
    viewport = m.glw.viewport()
    def point(x):
        return m.glw.mapFromScene(m.plot.vb.mapViewToScene(QPointF(x, float(m.scale.fwd(3.)))))
    original = m.plot.vb.viewRange()
    QTest.mouseMove(viewport, point(550))
    QTest.qWait(50)
    QTest.mousePress(viewport, Qt.LeftButton, pos=point(550))
    for x in (560, 575, 592):
        QTest.mouseMove(viewport, point(x), 20)
        app.processEvents()
    QTest.mouseRelease(viewport, Qt.LeftButton, pos=point(592))
    app.processEvents()
    assert s.pins_wl == [(600., False)]
    assert s.cursor == (550., 1.)
    np.testing.assert_allclose(m.plot.vb.viewRange(), original)


def test_legend_wrap(ui):
    app, w, e, _ = ui
    w.resize(1180, 720)
    w.s.entry.pins.clear()
    for x in (0., 0.5, 1., 10.):
        w.s.pin('t', x)
    e.set_legends(True)
    e.redraw_curves()
    for _ in range(4):
        app.processEvents()
    legend = e.spec_pins
    assert legend.lay.count() == 4          # four pins; no cursor entry before the map is clicked
    assert max(legend.lay.getItemPosition(i)[0] for i in range(4)) <= 1
    assert legend.horizontalScrollBar().maximum() == 0
    assert all(legend.lay.itemAt(i).widget().geometry().bottom() < legend.height() for i in range(4))


def test_blank_zoom_middle_pan_and_cursor(ui):
    app, w, e, _ = ui
    s = w.s
    s.entry.pins.clear()
    e.tscale.setValue('linear')
    e.redraw()
    e.cursor_to(550., 1.)
    app.processEvents()
    m = e.map
    viewport = m.glw.viewport()

    def drag(button, a, b):
        def point(x, y):
            return m.glw.mapFromScene(m.plot.vb.mapViewToScene(QPointF(x, y)))
        start, end = point(*a), point(*b)
        QTest.mouseMove(viewport, start)
        QTest.qWait(50)
        QTest.mousePress(viewport, button, pos=start)
        QTest.mouseMove(viewport, (start + end) / 2, 20)
        QTest.mouseMove(viewport, end, 20)
        QTest.mouseRelease(viewport, button, pos=end)
        app.processEvents()

    drag(Qt.LeftButton, (525, 1), (525, 9))
    assert s.cursor == (550., 10.)
    drag(Qt.LeftButton, (515, 2), (575, 7))
    zoom = m.plot.vb.viewRange()[0]
    assert zoom[1] - zoom[0] < 80
    drag(Qt.MiddleButton, (520, 3), (528, 4))
    pan = m.plot.vb.viewRange()[0]
    assert pan[0] < zoom[0]
    assert pan[1] - pan[0] == pytest.approx(zoom[1] - zoom[0])
    assert s.cursor == (550., 10.)
