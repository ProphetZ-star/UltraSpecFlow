import csv
import numpy as np
from PySide6.QtWidgets import QFileDialog
from tests.test_fit_consistency import win
from trgui.plotting import plot_rows, MapView, CurvePlot


def test_multi(win, monkeypatch, tmp_path):
    s, f = win.s, win.pages['fit']
    s.pin('wl',532.)
    s.pin('wl',604.)
    f.batch.batch()
    win.wait()
    assert len(f.batch.records()) == 2
    f.batch.select(f.source.kinds.index('pin'))
    old = f.result
    assert f.batch.cfg['center'] == 532.
    f.center_wl.setText('604')
    assert f.result is old and not f.batch.note.isHidden()
    f.add_figure()
    assert s.project.figures.pop()['params']['center'] == 532.
    run = s.run_fit
    def selective(ds, cfg):
        if cfg['center'] == 532.:
            raise ValueError('bad trace')
        return run(ds,cfg)
    monkeypatch.setattr(s,'run_fit',selective)
    f.batch.batch()
    win.wait()
    assert len(f.batch.records()) == 2 and f.batch.failed
    s.move_pin('wl',0,531.)
    f.batch.refresh()
    assert f.batch.options[-1][2]
    f.batch.add_all()
    assert len(s.project.figures) == 2
    path = tmp_path / 'params.csv'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a:(str(path),''))
    f.batch.export()
    assert len(list(csv.DictReader(path.open(encoding='utf-8-sig')))) == 2
    path = tmp_path / 'test.usf'
    s.save_project(path)
    s.open_project(path)
    win.wait()
    assert len(f.batch.records()) == 2


def test_global(win):
    s, f = win.s, win.pages['fit']
    f.run()
    win.wait()
    win.show_page('ana')
    a = win.pages['ana']
    assert a.settings()['taus'] == list(f.result.taus())
    a.fwhm.setText('0.123456789012345')
    a.run()
    win.wait()
    assert a.result is not None, a.error.text()
    a.fwhm.setText('0.2')
    assert not a.pending.isHidden()
    a.add_figure()
    assert s.project.figures[-1]['params']['fwhm'] == 0.123456789012345
    plan = s.series_plan([0],'global',s.entry.analysis['global']['settings'])
    s.store_series(plan,s.calculate_series(plan))
    record = s.series_record(s.entry,'global')
    assert 'tau1' in record['values'] and 'rms' in record['values']
    assert 'residual' not in record and 'spectra' not in record
    from threading import Event
    cancel = Event()
    cancel.set()
    assert s.calculate_series(plan, cancel) is None
    assert s.series_record(s.entry,'global') == record
    a.loading = True
    a.apply_settings(record['settings'])
    a.loading = False
    assert a.settings() == record['settings']
    assert a._key() == a.result_key
    s.add_step('subtract_pre_t0')
    win.wait()
    assert a.result is None and not a.fig_btn.isEnabled()


def test_zoom(win):
    p = CurvePlot(time_axis=True)
    p.set_scale('log')
    p.line(np.array([1.,10.,100.]),[1,2,3],'#000')
    p.setXRange(.9,1.1,padding=0)
    p.setYRange(20,30,padding=0)
    rows = plot_rows(p.getPlotItem())
    assert len(rows)==2 and float(rows[1][0])==10
    m = MapView()
    m.set_data(win.s.processed())
    m.plot.setXRange(531.9,532.1,padding=0)
    m.plot.setYRange(-.01,.01,padding=0)
    rows = plot_rows(m.plot)
    assert len(rows)==2 and len(rows[0])==2 and float(rows[0][1])==532


def test_pending(win, monkeypatch):
    s = win.s
    s.add_step('subtract_pre_t0')
    win.wait()
    win.open_step('subtract_pre_t0')
    page = win.pages['pre']
    calls = []
    monkeypatch.setattr(win,'pending_choice',lambda: calls.append(True) or 'cancel')
    page.form.inputs['t_max'][1].setText('-0.3')
    entry = s.entry
    for i, leave in enumerate([lambda: win.open_step('to_energy'),lambda: s.set_current(-1),
                               lambda: s.set_scope('one'),lambda: win.show_page('ana'),
                               win.new_project,win.open_project,win.close],1):
        leave()
        assert len(calls)==i and page.pending()
        assert s.entry is entry and win.current=='pre' and page.step=='subtract_pre_t0'
    monkeypatch.setattr(win,'pending_choice',lambda:'discard')
    win.show_page('fit')
    assert s.step_values(page.step)['t_max'] != -.3
    win.open_step('subtract_pre_t0')
    page.form.inputs['t_max'][1].setText('-0.3')
    monkeypatch.setattr(win,'pending_choice',lambda:'apply')
    win.show_page('fit')
    assert win.current=='fit' and s.step_values(page.step)['t_max']==-.3


def test_peak_series_positions(win, tmp_path):
    from tests.test_series import sources
    s = win.s
    s.add_entry(next(sources(tmp_path)), 'matrix', {}, '', {})
    s.set_current(1)
    f = win.pages['fit']
    f.mode.setValue('peaks')
    win.wait()
    p = f.peak
    for t in (0.,1.):
        s.pin('t',t)
    p.batch.batch()
    win.wait()
    assert len(p.batch.records()) == 2
    for r in p.batch.records():
        plan = s.series_plan([1],'peaks',r['settings'])
        s.store_series(plan,s.calculate_series(plan))
    for r in p.batch.records():
        assert 'values' in s.series_record(s.entry,'peaks',r['settings'])
    p.batch.add_all()
    assert [r['title'] for r in s.project.figures] == ['光谱峰拟合 · 0 ps', '光谱峰拟合 · 1 ps']
    p.batch.select(p.source.kinds.index('pin'))
    p.delay.setText('1')
    assert p.current() and p.result.delay == 0.
    del s.entry.analysis['peak_fits']
    s.entry.analysis['peaks'].pop('input_key')
    path = tmp_path / 'legacy.usf'
    s.save_project(path)
    s.open_project(path)
    s.set_current(1)
    win.wait()
    assert p.current() and len(p.batch.records()) == 1

def test_switch_while_running(win, tmp_path, monkeypatch):
    from tests.test_series import sources
    s, f = win.s, win.pages['fit']
    original = s.entry
    s.pin('wl',532.)
    s.pin('wl',604.)
    calls = []
    monkeypatch.setattr(s,'run_async',lambda label, work, done: calls.append((work,done)))
    f.batch.batch()
    work, done = calls.pop()
    s.add_entry(next(sources(tmp_path)), 'matrix', {}, '', {})
    s.set_current(1)
    win.wait()
    done(work())
    assert len(s.history(original,'fit')) == 2
    assert not s.history(s.entry,'fit') and f.result is None


def test_one_curve_list_with_status(win):
    # The 来源 picker is the only list of curves; pins carry the status of their own results.
    s, f = win.s, win.pages['fit']
    assert f.batch.box is f.source
    s.pin('wl', 532.)
    s.pin('wl', 604.)
    f.batch.batch()
    win.wait()
    pins = [f.source.itemText(i) for i, kind in enumerate(f.source.kinds) if kind == 'pin']
    assert len(pins) >= 2 and all(t.endswith(('已拟合', '有警告')) for t in pins[:2])
    assert not any(other for _, _, other in f.batch.options)
    f.source.activated.emit(1)
    assert f.batch.cfg['center'] == 532. and f.source.currentIndex() == 1


def test_manual_result_is_not_listed_as_other(win):
    s, f = win.s, win.pages['fit']
    f.run()
    win.wait()
    manual = f.source.manual
    assert f.source.currentIndex() == manual and f.source.itemText(manual).startswith('手动输入 · 604')
    assert not any(other for _, _, other in f.batch.options)
    f.center_wl.setText('603')         # typed elsewhere: the 604 result becomes one saved at another position
    f.batch.refresh()
    assert f.source.currentIndex() == manual and f.source.itemText(manual) == '手动输入'
    others = [i for i, (_, _, other) in enumerate(f.batch.options) if other]
    assert len(others) == 1 and f.source.itemText(others[0]).startswith('其他已保存 · 604')
    f.source.activated.emit(others[0])     # choosing it brings its window back
    assert f.center_wl.text() == '604.0' and f.source.currentIndex() == manual
    assert not any(other for _, _, other in f.batch.options)


def test_svd_layout_and_emphasis(win):
    from PySide6.QtCore import Qt
    win.show_page('ana')
    a = win.pages['ana']
    assert list(a.sub.buttons) == ['global', 'oscillation', 'series']
    assert a.view.value() == 'spectra' and a.views.currentWidget() is a.guide    # no result: the guide
    t = a.guide_text                     # the wrapped guide gets the full height its lines need
    assert '\n' in t.text() and t.height() >= t.heightForWidth(t.width())
    assert a.tau_card.isHidden()
    a.guide_svd.click()
    assert a.view.value() == 'svd'
    assert a.svd_split.orientation() == Qt.Vertical
    top = a.svd_split.widget(0)
    assert top.orientation() == Qt.Horizontal and top.widget(0) is a.p_s and top.widget(1) is a.p_u
    assert a.svd_split.widget(1) is a.p_v
    assert a.tau_card.isHidden()
    curves = a.p_v.listDataItems()
    assert a.svd_legend.lay.count() == len(curves)
    a.svd_legend.lay.itemAt(1).widget().toggled.emit(1)        # click 分量 2: hidden in u and v
    assert not a.p_u.listDataItems()[1].isVisible() and not a.p_v.listDataItems()[1].isVisible()
    assert a.p_v.listDataItems()[0].isVisible()
    a.svd_legend.lay.itemAt(1).widget().toggled.emit(1)
    assert a.p_v.listDataItems()[1].isVisible()
    curves = a.p_v.listDataItems()
    a.k.setValue(1)
    assert curves[0].opts['pen'].widthF() > curves[1].opts['pen'].widthF()
    a.k.setValue(2)
    a.run()
    win.wait()
    a.view.setValue('spectra')
    a.draw()
    assert a.result and a.views.currentWidget() is not a.guide     # results replace the guide
    a.view.setValue('svd')
    a.draw()
    assert a.result and not a.tau_card.isHidden()
