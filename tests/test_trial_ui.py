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
    widths = [225, 146, 111, 93, 73]
    for i, width in enumerate(widths):
        assert h.sectionResizeMode(i) == QHeaderView.Interactive
        h.resizeSection(i, width)
    p.add_files([str(path)])
    app.processEvents()
    p.clear_queue()
    assert [h.sectionSize(i) for i in range(5)] == widths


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
