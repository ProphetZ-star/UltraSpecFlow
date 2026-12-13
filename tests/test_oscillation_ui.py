from copy import deepcopy
import numpy as np
from tests.test_fit_consistency import win
from trgui.plotting import plot_rows


def open_osc(win):
    win.show_page('ana')
    a = win.pages['ana']
    a.sub.setValue('oscillation')
    a.refresh()
    win.wait()
    return a.oscillation


def test_single_oscillation(win, tmp_path):
    p = open_osc(win)
    assert not p.go.isEnabled()
    win.show_page('fit')
    win.pages['fit'].run()
    win.wait()
    p = open_osc(win)
    assert p.kind == 'fit' and p.data is not None
    assert not p.view.buttons['map'].isEnabled()
    p.lo.setText('0.4')
    p.run()
    win.wait()
    assert p.result is not None, p.error.text()
    assert p.result.values.shape[1] == 1
    p.unit.setCurrentIndex(1)
    assert 'cm⁻¹' in plot_rows(p.line.getPlotItem())[0][0]
    p.method.setValue('ls')
    p.changed()
    p.metric.setCurrentIndex(1)
    p.run()
    win.wait()
    assert p.quantity == '归一化功率'
    assert np.nanmax(p.result.values) <= 1+1e-8
    settings = deepcopy(win.s.entry.analysis['oscillation'])
    assert all(not isinstance(v,(list, dict, np.ndarray)) for v in settings.values())
    path = tmp_path/'s.usf'
    win.s.save_project(path)
    win.s.open_project(path)
    win.wait()
    assert p.result is None and p.data is not None and not win.s.dirty
    assert p.method.value() == 'ls' and p.unit.currentText() == 'cm⁻¹'
    assert win.s.entry.analysis['oscillation'] == settings
    win.s.add_step('subtract_pre_t0')
    win.wait()
    assert p.data is None and not p.go.isEnabled()


def test_global_oscillation(win):
    win.show_page('ana')
    a = win.pages['ana']
    a.run()
    win.wait()
    p = open_osc(win)
    assert p.index == np.nanargmax(np.nanmean(p.y**2, axis=0))
    assert p.kind == 'global'
    p.run()
    win.wait()
    assert p.result is not None, p.error.text()
    assert p.result.values.shape[1] == len(a.result.wl)
    p.view.setValue('map')
    p.render()
    assert p.cancel.isHidden()
    assert not p.bar.getAxis('left').isVisible()
    p.graph.setXRange(531.5, 533.5, padding=0)
    p.graph.setYRange(.1, .2, padding=0)
    rows = plot_rows(p.graph)
    assert len(rows[0]) == 3 and float(rows[0][1]) == 532
    assert len(rows)>1 and all(.1 <= float(row[0]) <= .2 for row in rows[1:])
    p.graph.reset_view()
    np.testing.assert_allclose(p.graph.vb.viewRange()[0], [485, 791.5])
    p.channel.setCurrentIndex(2)
    assert p.index == 2
    p.view.setValue('line')
    p.render()
    assert 'FFT' in plot_rows(p.line.getPlotItem())[0][0]


def test_cancel_and_draft(win, monkeypatch):
    f = win.pages['fit']
    f.run()
    win.wait()
    p = open_osc(win)
    jobs = []
    monkeypatch.setattr(win.s,'run_async',lambda title, work, done, failed, **kw: jobs.append((work,done,failed)))
    p.run()
    work, done, failed = jobs.pop()
    result = work()
    p.stop()
    done(result)
    assert p.result is None and 'oscillation' not in win.s.entry.analysis
    p.run()
    work, done, failed = jobs.pop()
    p.lo.setText('1.5')
    done(work())
    assert p.used['lo'] is None and '上次' in p.note.text()


def test_nonuniform_segment_and_stale_export(win, tmp_path):
    t = np.r_[np.arange(-1, 3, .025), np.geomspace(3, 35, 40)]
    y = np.where(t>0, 3*np.exp(-t/2)+.3*np.sin(2*np.pi*3*t), 0.)
    path = tmp_path / 'irregular.csv'
    np.savetxt(path, np.column_stack([t, y, y, y]), delimiter=',',
               header='Delay (ps),502,604,701', comments='')
    win.s.add_entry(path,'matrix',{},'',{})
    win.s.set_current(1)
    win.wait()
    f = win.pages['fit']
    f.center_wl.setText('604')
    f.n.setValue(1)
    f.run()
    win.wait()
    p = open_osc(win)
    assert p.data is not None
    assert not p.go.isEnabled() and p.runs.count() >= 2
    p.use_run(1)
    assert p.go.isEnabled()
    p.run()
    win.wait()
    assert p.result is not None
    i = p.result.values[:,0].argmax()
    assert abs(p.result.frequency[i] - 3) < 1 / p.result.sampling.span
    assert plot_rows(p.line.getPlotItem())
    with path.open('a') as file:
        file.write('\n')
    assert not plot_rows(p.line.getPlotItem())
    assert not plot_rows(p.trace.getPlotItem())
