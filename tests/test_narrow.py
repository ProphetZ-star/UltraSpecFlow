from trgui.app import make_app
from trgui.mainwindow import MainWindow


def test_narrow_task_table(tmp_path):
    app = make_app([])
    win = MainWindow()
    win.show()
    path = tmp_path / 'signal.csv'
    path.write_text(chr(10).join(['Delay (ps),500,600','0,1,2','1,2,3']))
    win.s.add_entry(path,'matrix',{},'',{})
    win.s.set_current(0)
    win.s.add_figure('map',{})
    win.show_page('fig')
    win.resize(1180,720)
    app.processEvents()
    page = win.pages['fig']
    from PySide6.QtCore import Qt
    assert page.split.orientation() == Qt.Vertical
    assert not page.prev_card.isHidden()
    assert page.table.horizontalScrollBar().maximum() == 0
    win.resize(1440,900)
    app.processEvents()
    assert not page.prev_card.isHidden()
    win.s.dirty = False
    win.close()
