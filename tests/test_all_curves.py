import csv
from copy import deepcopy

from PySide6.QtWidgets import QFileDialog, QTableWidget
from tests.test_fit_consistency import win
from tests.test_series import sources
from trgui.plotting import plot_rows


def pins(win):
    for x in (532., 604., 530.):
        win.s.pin('wl', x)
    win.wait()
    return win.pages['fit']


def test_visible_scope_and_draft(win, tmp_path, monkeypatch):
    s, f = win.s, pins(win)
    f.batch.batch()
    win.wait()
    s.edit_pin('wl', 2)
    s.pin('wl', 606.)
    win.wait()
    f.table.item(1, 1).setText('1.234567890123')
    f.half.setText('1')
    draft = f.settings()
    f.source.activated.emit(0)
    view = f.batch.compare
    assert view.active and f.source.kinds[0] == 'all'
    assert f.source.kinds[f.source.manual] == 'manual'
    assert len(f.source.kinds) == len(f.batch.options) == f.source.count()
    assert f.source.itemText(f.source.manual) == '手动输入'
    assert f.curve.legend_strip.lay.count() == 3
    assert any('(ps)' in view.table.horizontalHeaderItem(i).text() for i in range(view.table.columnCount()))
    assert view.table.editTriggers() == QTableWidget.NoEditTriggers
    assert view.table.rowCount() == 3 and view.table.item(2, 1).text() == '未拟合'
    assert view.table.item(0, 1).text() == '参数已修改'
    assert '上次 2 nm' in view.table.item(0, 1).toolTip()
    assert not any(w.isEnabled() for w in view.actions)
    assert f.batch.queue.text() == '加入显示的 2 条'
    assert len(f.curve.listDataItems()) == 5 and len(f.resid.listDataItems()) == 2
    assert len(plot_rows(f.curve.getPlotItem())[0]) == 10
    f.batch.add_all()
    assert [r['params']['center'] for r in s.project.figures] == [532., 604.]
    assert all(r['params']['half_width'] == 2 for r in s.project.figures)
    path = tmp_path / 'shown.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(path), ''))
    f.batch.export()
    with path.open(encoding='utf-8-sig') as file:
        assert [float(row['center']) for row in csv.DictReader(file)] == [532., 604.]
    f.source.activated.emit(f.source.manual)
    assert not view.active and f.settings() == draft
    assert f.batch.queue.text() == '全部加入（3 条）'
    assert f.center_wl.isEnabled() and f.go.isEnabled()


def test_restore_no_writes_and_cancel(win, tmp_path, monkeypatch):
    s, f = win.s, pins(win)
    f.batch.batch()
    win.wait()
    path = tmp_path / 'multi.usf'
    s.save_project(path)
    s.open_project(path)
    snapshot = deepcopy(s.entry.analysis)
    win.wait()
    f.source.activated.emit(0)
    assert f.batch.compare.token and len(f.curve.listDataItems()) == 4
    win.wait()
    assert len(f.curve.listDataItems()) == 6 and len(f.resid.listDataItems()) == 3
    assert not s.dirty and snapshot == s.entry.analysis
    f.batch.cache.clear()
    tasks = []
    monkeypatch.setattr(s, 'run_async', lambda name, fn, done, failed: tasks.append((fn, done)))
    f.batch.compare.restore()
    work, done = tasks.pop()
    f.batch.compare.cancel.click()
    assert work() == []
    done([])
    assert not tasks and f.batch.compare.active and not f.batch.cache
    f.batch.compare.restore()
    work, done = tasks.pop()
    win.show_page('ana')
    assert work() == []
    done([])
    assert not f.batch.compare.active and not s.dirty and snapshot == s.entry.analysis


def test_all_batch_mixed_models(win):
    f = pins(win)
    f.source.activated.emit(0)
    f.batch.batch()
    win.wait()
    assert f.batch.compare.active and len(f.resid.listDataItems()) == 3
    f.source.activated.emit(1)
    f.n.setValue(1)
    f.run()
    win.wait()
    f.source.activated.emit(0)
    table = f.batch.compare.table
    assert table.horizontalHeaderItem(2).text() == '模型'
    assert table.item(0, 2).text() != table.item(1, 2).text()
    assert any(not table.item(0, j).text() and table.item(1, j).text()
               for j in range(3, table.columnCount()))
    win.s.edit_pin('wl', 0)
    win.s.edit_pin('wl', 1)
    win.wait()
    assert not f.batch.compare.active and f.go.isEnabled()


def test_peaks_compare_no_components(win, tmp_path):
    s = win.s
    s.add_entry(next(sources(tmp_path)), 'matrix', {}, '', {})
    s.set_current(1)
    f = win.pages['fit']
    f.mode.setValue('peaks')
    win.wait()
    p = f.peak
    s.pin('t', 0.)
    s.pin('t', 1.)
    win.wait()
    p.source.activated.emit(0)
    p.batch.batch()
    win.wait()
    assert len(p.curve.listDataItems()) == 4
    assert len(p.resid.listDataItems()) == 2
    assert not p.curve.legend_strip.isHidden() and not p.add.isEnabled()
    assert p.curve.legend_strip.lay.count() == 2
    table = p.batch.compare.table
    assert any('(nm)' in table.horizontalHeaderItem(i).text() for i in range(table.columnCount()))
    p.source.activated.emit(1)
    assert p.current() and p.add.isEnabled() and p.delay.isEnabled()
    assert len(p.curve.listDataItems()) == 3
    assert not p.curve.legend_strip.isHidden()


def test_refit_width_in_comparison(win):
    f = pins(win)
    f.batch.batch()
    win.wait()
    f.source.activated.emit(0)
    f.half.setText('1')
    assert all(r['settings']['half_width'] == 2 for r in f.batch.output_records())
    f.batch.batch()
    win.wait()
    assert len(f.batch.records()) == 6
    assert all(r['settings']['half_width'] == 1 for r in f.batch.output_records())
    f.half.setText('3')
    f.source.activated.emit(1)
    assert f.batch.cfg['half_width'] == 1 and f.settings()['half_width'] == 3
    assert f.result and not f.batch.note.isHidden()
