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
