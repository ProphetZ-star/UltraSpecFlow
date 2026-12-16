"""Sidebar series: each import batch of ungrouped data is its own group; datasets are dragged between groups;
a right-click on the blank area makes a new (empty) series."""
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QPoint, QPointF, Qt, QThreadPool
from PySide6.QtGui import QDropEvent

from trcore.project import Entry
from trcore.series import batch_group, group_entries
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.sidebar import GROUP_KEY


def entry(name, meta=None, series='', importer='matrix'):
    return Entry(source=name, importer=importer, meta=dict(meta or {}), series=series)


def titles(entries):
    return [(title, [i for i, _ in items]) for _, title, items in group_entries(entries)]


def test_ungrouped_groups_follow_series_name():
    data = [entry('a'), entry('b', {'group': '未分组 2'}), entry('c', {'group': '未分组'}),
            entry('d', {'fluence_uJcm2': 1.0, 'group': '未分组 2'}, 'fluence')]
    assert titles(data)[:2] == [('未分组', [0, 2]), ('未分组 2', [1])]
    assert batch_group([]) == ''
    assert batch_group(data[1:2]) == ''                    # no plain 未分组 group yet
    assert batch_group(data) == '未分组 3'                  # '未分组 2' is taken (also by a fluence series)
    assert batch_group(data, taken=['未分组 3']) == '未分组 4'


def _files(tmp_path, names):
    out = []
    for name in names:
        path = tmp_path / (name + '.csv')
        path.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')
        out.append(path)
    return out


def _settle(app, check):
    stop = time.monotonic() + 8
    while not check() and time.monotonic() < stop:
        app.processEvents()
        time.sleep(.005)
    assert check()


def _close(app, win):
    QThreadPool.globalInstance().waitForDone()
    app.processEvents()
    win.s.dirty = False
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _groups(bar):
    tree = bar.data
    out = []
    for k in range(tree.topLevelItemCount()):
        g = tree.topLevelItem(k)
        out.append((g.text(0), [g.child(j).text(0) for j in range(g.childCount())]))
    return out


def _item(bar, text):
    tree = bar.data
    for k in range(tree.topLevelItemCount()):
        g = tree.topLevelItem(k)
        if g.text(0) == text:
            return g
        for j in range(g.childCount()):
            if g.child(j).text(0) == text:
                return g.child(j)
    raise KeyError(text)


def test_batches_drag_and_new_series(tmp_path, monkeypatch):
    app = make_app([])
    win = MainWindow()
    p, s, bar = win.pages['import'], win.s, win.sidebar
    first, second, third = _files(tmp_path, ['first', 'second', 'third'])
    try:
        for batch in ([first], [second, third]):
            win.show_page('import')
            p.add_files(batch)
            n = len(s.entries)
            p.do_import()
            _settle(app, lambda: not s._busy and p._cancel is None and len(s.entries) == n + len(batch))
        assert _groups(bar) == [('未分组', ['first']), ('未分组 2', ['second', 'third'])]

        # Right-click the blank area → 新建系列…, then drag a dataset into it with a real drop event.
        monkeypatch.setattr('trgui.sidebar.QInputDialog.getText', lambda *a, **k: ('退火后', True))
        bar.new_group()
        assert _groups(bar)[-1] == ('退火后', ['把数据拖到这里'])
        source, target = _item(bar, 'third'), _item(bar, '把数据拖到这里')
        bar.data.setCurrentItem(source)
        tree = bar.data
        where = tree.visualItemRect(target).center()
        drop = QDropEvent(QPointF(where), Qt.MoveAction, QMimeData(), Qt.LeftButton, Qt.NoModifier)
        tree.dropEvent(drop)
        _settle(app, lambda: _groups(bar)[-1] == ('退火后', ['third']))
        assert s.entries[2].meta['group'] == '退火后' and s.dirty
        assert _groups(bar) == [('未分组', ['first']), ('未分组 2', ['second']), ('退火后', ['third'])]

        # Into the plain 未分组 group: the 系列名 is dropped.
        bar._move(1, _item(bar, '未分组').data(0, GROUP_KEY))
        assert 'group' not in s.entries[1].meta
        assert _groups(bar) == [('未分组', ['first', 'second']), ('退火后', ['third'])]

        # An empty series can be deleted again; a third batch takes the next free name.
        bar.new_group()                  # the dialog still answers 退火后: refused, it exists
        monkeypatch.setattr('trgui.sidebar.QInputDialog.getText', lambda *a, **k: ('空的', True))
        bar.new_group()
        assert _groups(bar)[-1] == ('空的', ['把数据拖到这里'])
        assert s.empty_groups == ['空的']
    finally:
        _close(app, win)


def test_drop_into_a_series_with_other_conditions_is_refused():
    from trgui.session import Session
    s = Session()
    s.entries.extend([entry('a', {'sample': 'A', 'fluence_uJcm2': 1.0}, 'fluence'),
                      entry('b', {'sample': 'B', 'fluence_uJcm2': 2.0}),
                      entry('c', {'sample': 'A', 'fluence_uJcm2': 3.0}),
                      entry('d', {'sample': 'A'})])
    messages = []
    s.message.connect(messages.append)
    from trcore.series import group_key
    key = group_key(s.entries[0])[0]
    assert '样品不同' in s.move_to_group(1, key)
    assert '没有通量' in s.move_to_group(3, key)
    assert s.entries[1].series == '' and s.entries[3].series == ''
    assert s.move_to_group(2, key) == ''
    assert s.entries[2].series == 'fluence' and s.entries[2].series_value == 3.0
    assert [i for i, _ in next(group_entries(s.entries))[2]] == [0, 2]


def test_sidebar_marks_a_dataset_while_it_loads(tmp_path):
    """A click on a dataset that is read and processed in the background marks it 载入中 until it is shown."""
    from threading import Event
    from PySide6.QtCore import Qt
    app = make_app([])
    win = MainWindow()
    s, bar = win.s, win.sidebar
    a, b = _files(tmp_path, ['a', 'b'])
    release = Event()
    read = s.read_source

    def slow(path, *args, **kw):
        if Path(path).name == 'b.csv':
            assert release.wait(8)
        return read(path, *args, **kw)
    try:
        for path in (a, b):
            s.add_entry(path, 'matrix', {}, '', {})
        s.set_current(0)
        s.entriesChanged.emit()
        s._raw.clear(); s._proc.clear()
        s.read_source = slow
        bar._pick_data(_item(bar, 'b'))
        assert s.pending_index == 1 and s.index == 0
        assert _groups(bar) == [('未分组', ['a', 'b  · 载入中…'])]
        release.set()
        _settle(app, lambda: s.index == 1)
        assert s.pending_index is None
        assert _groups(bar) == [('未分组', ['a', 'b'])]
    finally:
        release.set()
        _close(app, win)
