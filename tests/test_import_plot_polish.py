"""Import queue and in-plot styling regressions."""
import time

import h5py
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from trcore.io.matrix import matrix_units, read_matrix
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.session import source_units


@pytest.mark.parametrize('header,expected', [
    ('Delay (fs),500 nm,600 nm', ('fs', 'nm')),
    ('Delay,500,600', ('ps*', 'nm*')),
    ('Energy (eV),1ps,0.2ns', ('ps+ns', 'eV')),
    ('Wavenumber,2fs,3fs', ('fs', 'cm⁻¹')),
])
def test_header_matches_import(tmp_path, header, expected):
    path = tmp_path/'s.csv'
    path.write_text('# note\n' + header + '\n1,2,3\n2,3,4\n')
    assert matrix_units(path) == read_matrix(path).meta['source_units'] == expected
    assert matrix_units(path, t_unit='ns', wl_unit='nm') == ('ns', 'nm')


def test_kerr_header_units(tmp_path):
    path = tmp_path/'s.h5'
    with h5py.File(path, 'w') as f:
        f.create_dataset('frame/spectra', shape=(4, 2), dtype='f4')
    args = (path, 'kerr_h5', 'auto', 'auto', 'auto')
    assert source_units(*args) == ('ps', 'px')
    with h5py.File(path, 'a') as f:
        f['calibration/wavelengths_nm'] = [410., 411.]
    assert source_units(*args) == ('ps', 'nm')


@pytest.fixture
def window():
    app = make_app([])
    win = MainWindow()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    yield app, win
    win.s.dirty = False
    win.close()
    win.deleteLater()
    app.processEvents()


def headers(page):
    return [page.table.horizontalHeaderItem(i).text() for i in range(page.table.columnCount())]


def test_queue_shows_filled_conditions(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    pref = QSettings(str(tmp_path/'prefs.ini'), QSettings.IniFormat)
    monkeypatch.setattr('trgui.pages.importer.filename_prefs', lambda: pref)
    app, win = window
    page = win.pages['import']
    assert headers(page) == ['文件', '识别', '状态']
    page.recognize.setChecked(True)
    page.bare.setCurrentIndex(page.bare.findData('energy'))
    files = [tmp_path/f'Film_TA_{e}uJ.csv' for e in [10, 20]]
    for file in files:
        file.write_text('Delay (fs),500 nm,550 nm\n0,1,2\n100,2,3\n')
    page.add_files(files)
    assert headers(page) == ['文件', '识别', '脉冲能量 (µJ)', '状态']
    assert [page.table.item(i, 2).text() for i in range(2)] == ['10', '20']
    assert page.table.item(0, 3).text() == '就绪'
    assert not page.table.item(0, 3).flags() & Qt.ItemIsEditable
    app.processEvents()
    h = page.table.horizontalHeader()
    assert h.length() == page.table.viewport().width()
    page.clear_queue()
    assert headers(page) == ['文件', '识别', '状态']


def test_shared_edges(window):
    app, win = window
    page = win.pages['import']
    h = page.table.horizontalHeader()
    n = h.count()
    for i in range(n - 1):
        before = [h.sectionSize(j) for j in range(n)]
        p = QPoint(h.sectionViewportPosition(i + 1), 10)
        q = p + QPoint(8, 0)
        QTest.mousePress(h.viewport(), Qt.LeftButton, Qt.NoModifier, p)
        QTest.mouseMove(h.viewport(), q)
        QTest.mouseRelease(h.viewport(), Qt.LeftButton, Qt.NoModifier, q)
        app.processEvents()
        before[i] += 8
        before[i + 1] -= 8
        assert [h.sectionSize(j) for j in range(n)] == before
    win.resize(1180, 720)
    app.processEvents()
    assert h.length() == page.table.viewport().width()


def test_queue_recommendation_and_units(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    pref = QSettings(str(tmp_path/'prefs.ini'), QSettings.IniFormat)
    monkeypatch.setattr('trgui.pages.importer.filename_prefs', lambda: pref)
    app, win = window
    page = win.pages['import']
    page.recognize.setChecked(True)
    page.bare.setCurrentIndex(page.bare.findData('energy'))
    files = [tmp_path/f'Film_TA_{e}uJ.csv' for e in [10, 20, 50, 100, 200]]
    for file in files:
        file.write_text('Delay (fs),500 nm,550 nm\n0,1,2\n100,2,3\n')
    page.add_files(files)
    assert page.series.currentData() == 'auto'
    assert page.series.currentText() == '自动推荐：脉冲能量系列'
    page.bare.setCurrentIndex(page.bare.findData('fluence'))
    assert page.series.currentText() == '自动推荐：通量系列'
    page.table.selectRow(0)
    page.t_unit.setCurrentIndex(page.t_unit.findData('ns'))
    end = time.monotonic() + 10
    while win.s._busy and time.monotonic() < end:
        app.processEvents()
        time.sleep(.005)
    assert not win.s._busy
    assert 'ns / nm' in page.table.item(0, 1).text()
    assert all('fs / nm' in page.table.item(i, 1).text() for i in range(1, 5))
    # Only conditions some file has get a column.
    assert headers(page) == ['文件', '识别', '通量 (µJ cm⁻²)', '状态']
    for r, temperature in zip(page.rows[:2], (290, 300)):
        r['meta']['temperature_K'] = temperature
    page.fill_table(); page.metadata_preview()
    assert headers(page) == ['文件', '识别', '温度 (K)', '通量 (µJ cm⁻²)', '状态']
    assert '不分系列' in page.series.currentText()
    page.table.item(2, 2).setText('295')
    assert page.rows[2]['meta']['temperature_K'] == 295


def test_frame_legend_and_bar(window, tmp_path):
    app, win = window
    path = tmp_path/'s.csv'
    path.write_text('Delay (ps),500,600\n-1,2,3\n0,5,6\n5,1,2\n')
    win.s.add_entry(path, 'matrix', {}, '', {})
    win.s.set_current(0)
    win.show_page('explore')
    app.processEvents()
    e = win.pages['explore']
    for plot in (e.map.plot, e.kin.getPlotItem(), e.spec.getPlotItem()):
        for side in ('left', 'bottom'):
            axis = plot.getAxis(side)
            assert axis.pen().style() == Qt.NoPen and axis.tickPen().style() != Qt.NoPen
        assert plot.vb.borderRect.pen().style() != Qt.NoPen
    bar = e.map.bar
    assert bar.getAxis('right').pen().style() == Qt.NoPen
    # The scene transform is finalized on the first paint.
    app.processEvents()
    image = e.map.glw.grab().toImage()
    frame = bar.vb.borderRect.sceneBoundingRect()
    assert frame.width() > 5 and frame.height() > 30
    assert bar.bar.sceneBoundingRect().contains(frame.adjusted(1, 1, -1, -1))
    scale = image.devicePixelRatio()
    x = round(frame.center().x() * scale)
    for y in range(round(frame.top() * scale) + 1, round(frame.bottom() * scale) - 1):
        assert image.pixelColor(x, y).name() != '#ffffff'
    for key in (e.kin_pins, e.spec_pins):
        assert not key.widget().autoFillBackground()
        assert 'background: transparent' in key.styleSheet()


def drag(app, view, button, a, b, steps=6):
    """Press at a, move to b with the button held, release (view coordinates of a GraphicsView)."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    port = view.viewport()

    def send(kind, pos, held, which):
        pos = QPointF(pos)
        app.sendEvent(port, QMouseEvent(kind, pos, QPointF(port.mapToGlobal(pos.toPoint())), which, held, Qt.NoModifier))
        app.processEvents()
    send(QEvent.MouseButtonPress, a, button, button)
    for k in range(1, steps + 1):
        send(QEvent.MouseMove, a + (b - a) * k / steps, button, Qt.NoButton)
    send(QEvent.MouseButtonRelease, b, Qt.NoButton, button)


def test_map_box_zoom_middle_pan_and_limits(window, tmp_path):
    from PySide6.QtCore import QPointF
    app, win = window
    path = tmp_path/'s.csv'
    path.write_text('Delay (ps),500,520,540,560,580,600\n' +
                    ''.join(f'{t},1,2,3,4,5,6\n' for t in (-1, 0, 1, 2, 3, 4, 5)))
    win.s.add_entry(path, 'matrix', {}, '', {})
    win.s.set_current(0)
    win.show_page('explore')
    app.processEvents()
    m = win.pages['explore'].map
    m.scale.mode = 'linear'; m.set_data(m.ds)
    vb, rect = m.plot.vb, m.default_rect
    app.processEvents()
    cursor = win.s.cursor
    to_view = lambda x, y: m.glw.mapFromScene(vb.mapViewToScene(QPointF(x, y)))
    # Left drag: zoom to the drawn box, the cursor stays.
    drag(app, m.glw, Qt.LeftButton, to_view(520, 0.5), to_view(560, 3.5))
    (x0, x1), (y0, y1) = vb.viewRange()
    assert x0 == pytest.approx(520, abs=2) and x1 == pytest.approx(560, abs=2)
    assert y0 == pytest.approx(.5, abs=.2) and y1 == pytest.approx(3.5, abs=.2)
    assert win.s.cursor == cursor
    # Middle drag pans without changing the zoom.
    width = x1 - x0
    drag(app, m.glw, Qt.MiddleButton, to_view(540, 2), to_view(530, 2))
    (p0, p1), _ = vb.viewRange()
    assert p1 - p0 == pytest.approx(width, rel=1e-3) and p0 > x0 + 3
    # ...but never past the data.
    drag(app, m.glw, Qt.MiddleButton, to_view(530, 2), to_view(400, 2), steps=12)
    (p0, p1), _ = vb.viewRange()
    assert p1 <= rect.right() + 1e-6 and p1 - p0 == pytest.approx(width, rel=1e-3)
    vb.scaleBy((20, 20))
    (p0, p1), (q0, q1) = vb.viewRange()
    assert rect.left() - 1e-6 <= p0 and p1 <= rect.right() + 1e-6
    assert rect.top() - 1e-6 <= q0 and q1 <= rect.bottom() + 1e-6
    m.restore_view()
    assert vb.viewRange()[0] == pytest.approx([rect.left(), rect.right()])


@pytest.mark.parametrize('kind,unit,amp', [('TA', 'mOD', 0.002), ('TRPL', 'counts s⁻¹', 15000.0)])
def test_colorbar_has_no_title_and_no_hidden_factor(kind, unit, amp):
    """The card title names the signal; the colour bar shows plain ticks in data units."""
    import numpy as np
    from types import SimpleNamespace
    from trcore.model import Signal
    from trgui.plotting import MapView
    app = make_app()
    t = np.linspace(-1, 10, 30); wl = np.linspace(500, 700, 40)
    z = amp * np.outer(np.exp(-np.clip(t, 0, None) / 3), np.sin(wl / 30))
    if kind == 'TRPL':
        z = np.abs(z)
    view = MapView()
    view.resize(600, 400)
    view.set_data(SimpleNamespace(t=t, wl=wl, z=z, kind=kind, wl_unit='nm', t_unit='ps',
                                  signal=Signal('ΔA' if kind == 'TA' else 'PL', unit)))
    view.show(); app.processEvents()
    axis = view.bar.getAxis('right')
    assert not axis.autoSIPrefix and axis.autoSIPrefixScale == 1
    assert not axis.label.isVisible() and not axis.labelText
    lo, hi = view.bar.levels()
    ticks = [float(s.replace('−', '-')) for level in axis.tickValues(lo, hi, 300)
             for s in axis.tickStrings(level[1], axis.scale * axis.autoSIPrefixScale, level[0])]
    assert max(abs(v) for v in ticks) > amp / 10
    view.close()


def test_source_picker_shows_only_values():
    """Filled dot = pin, hollow dot = cursor; the text is the value, which pin it is goes in the tooltip."""
    from PySide6.QtCore import Qt
    from trgui.widgets import SourcePicker
    make_app()
    box = SourcePicker()
    box.set_sources([(605.87, 0), (650.0, 1), (700.0, None)], 'nm')
    assert [box.itemText(i) for i in range(box.count())] == ['全部曲线（2 条）', '605.87 nm', '650 nm', '700 nm', '手动输入']
    assert box.kinds == ['all', 'pin', 'pin', 'cursor', 'manual']
    assert box.itemData(1, Qt.ToolTipRole) == '探索页钉点 1' and box.itemData(3, Qt.ToolTipRole) == '探索页光标'
    box.setItemText(1, '605.87 nm · 已拟合'); box.setItemData(1, '失败原因', Qt.ToolTipRole)
    box.add_extra('其他已保存 · 720 nm')
    box.clear_extra()
    assert box.count() == 5 and box.itemText(1) == '605.87 nm' and box.itemData(1, Qt.ToolTipRole) == '探索页钉点 1'
