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


def test_shared_edges(window):
    app, win = window
    page = win.pages['import']
    h = page.table.horizontalHeader()
    for i in range(4):
        before = [h.sectionSize(j) for j in range(5)]
        p = QPoint(h.sectionViewportPosition(i + 1), 10)
        q = p + QPoint(8, 0)
        QTest.mousePress(h.viewport(), Qt.LeftButton, Qt.NoModifier, p)
        QTest.mouseMove(h.viewport(), q)
        QTest.mouseRelease(h.viewport(), Qt.LeftButton, Qt.NoModifier, q)
        app.processEvents()
        before[i] += 8
        before[i + 1] -= 8
        assert [h.sectionSize(j) for j in range(5)] == before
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
    page.table.item(0, 3).setText('290')
    page.table.item(1, 3).setText('300')
    assert '不分系列' in page.series.currentText()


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
