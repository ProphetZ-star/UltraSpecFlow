from pathlib import Path

from trgui.session import Session
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool


def test_row_options_and_cache(tmp_path):
    app = make_app([])
    session = Session(raw_cache_bytes=1)
    win = MainWindow(session)
    files = [tmp_path / (name + '.csv') for name in ('a', 'b')]
    for path in files:
        path.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')
    page = win.pages['import']
    page.add_files(files)
    page.table.selectRow(0)
    page.t_unit.setCurrentIndex(page.t_unit.findData('ns'))
    assert page.options(str(files[0]))['t_unit'] == 'ns'
    assert 't_unit' not in page.options(str(files[1]))
    page.apply_to_kind()
    assert page.options(str(files[1]))['t_unit'] == 'ns'
    entry = session.add_entry(files[0], 'matrix', {}, 'TA-默认', {})
    entry.overrides = {'subtract_pre_t0': {'enabled': False}}
    session.set_current(0)
    spec = session.add_figure('map', {})
    spec.update(status='ok', generated_key=session.figure_key(spec))
    ds = session.read_source(files[0], 'matrix', {'t_unit': 'ns'})
    session.accept_import(entry, ds, 'matrix', {'t_unit': 'ns'})
    assert session.figure_state(spec) == 'stale'
    assert entry.overrides['subtract_pre_t0']['enabled'] is False
    assert entry.sha256 == ds.meta['source_sha256']
    session.raw()
    assert len(session._raw) == 0
    QThreadPool.globalInstance().waitForDone()
    app.processEvents()
    win.s.dirty = False
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()

def test_replacement_during_reimport_keeps_old_entry(tmp_path):
    import pytest
    path = tmp_path / 'signal.csv'
    path.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')
    session = Session()
    entry = session.add_entry(path, 'matrix', {}, 'TA-默认', {})
    old_hash = entry.sha256
    result = session.read_source(path, 'matrix', {'t_unit': 'ns'})
    path.unlink()
    with pytest.raises(ValueError, match='源文件'):
        session.accept_import(entry, result, 'matrix', {'t_unit': 'ns'})
    assert entry.sha256 == old_hash and entry.import_options == {}


def test_preview_after_removal_and_import_settings_while_busy(tmp_path):
    import time
    from threading import Event
    app = make_app([])
    win = MainWindow()
    p, s = win.pages['import'], win.s
    files = [tmp_path / (name + '.csv') for name in ('first', 'second')]
    for file in files:
        file.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')
    read = s.read_source
    release, started = Event(), Event()
    messages = []
    s.message.connect(messages.append)

    def settle(check):
        stop = time.monotonic() + 8
        while not check() and time.monotonic() < stop:
            app.processEvents()
            time.sleep(.005)
        assert check()

    def delayed(path, kind, opts, cancel=None):
        if (Path(path) == files[0] and cancel is None) or cancel is not None:
            started.set()
            assert release.wait(7)
            if cancel is None:
                raise ValueError('obsolete-preview')
        return read(path, kind, opts, cancel)

    try:
        s.read_source = delayed
        p.add_files(files)
        p.table.selectRow(0)
        settle(started.is_set)
        p.remove_selected()
        if p._selected() is None:
            p.table.selectRow(0)
        settle(lambda: 'second.csv' in p.pv_log.toolTip())
        release.set()
        settle(lambda: not s._busy)
        assert p.pv_name.text() == 'second.csv'
        assert all('obsolete-preview' not in x for x in messages)
        assert not p.pv_error.text()
        release.clear(); started.clear()
        p.do_import()
        settle(started.is_set)
        assert not p.t_unit.isEnabled() and p.cancel_btn.isEnabled()
        p.t_unit.setCurrentIndex(p.t_unit.findData('ns'))
        assert p.t_unit.currentData() == 'auto'
        release.set()
        settle(lambda: not s._busy and p._cancel is None)
        assert s.raw().t.max() == 1
        assert p.rows[0]['opts'] == s.entry.import_options
        p.clear_queue()
        assert p.pv_name.text() == p.pv_summary.text() == p.pv_log.text() == p.pv_log.toolTip() == ''
    finally:
        release.set()
        QThreadPool.globalInstance().waitForDone(10000)
        app.processEvents()
        s.dirty = False
        win.close(); win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_removed_data_can_be_imported_again(tmp_path):
    """Removing imported data puts its file back in the queue as ready (it stayed '已导入' and could not be
    imported again); data still in the project stay '已导入'."""
    import time
    app = make_app([])
    win = MainWindow()
    p, s = win.pages['import'], win.s
    files = [tmp_path / (name + '.csv') for name in ('kept', 'removed')]
    for file in files:
        file.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')

    def settle(check):
        stop = time.monotonic() + 8
        while not check() and time.monotonic() < stop:
            app.processEvents()
            time.sleep(.005)
        assert check()

    try:
        win.show_page('import')
        p.add_files(files)
        p.do_import()
        settle(lambda: not s._busy and p._cancel is None and len(s.entries) == 2)
        assert [r['status'] for r in p.rows] == ['已导入', '已导入']
        s.remove_entries([1])
        win.show_page('import')
        settle(lambda: p.rows[1]['status'] == '就绪')
        assert p.rows[0]['status'] == '已导入'
        assert p.go.isEnabled() and '1 个文件' in p.go.text()
        p.do_import()
        settle(lambda: not s._busy and p._cancel is None and len(s.entries) == 2)
        assert [Path(e.source).name for e in s.entries] == ['kept.csv', 'removed.csv']
        assert [r['status'] for r in p.rows] == ['已导入', '已导入']
    finally:
        QThreadPool.globalInstance().waitForDone()
        app.processEvents()
        win.s.dirty = False
        win.close()
        win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
