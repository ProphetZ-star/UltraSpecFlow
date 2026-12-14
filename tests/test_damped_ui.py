import numpy as np

from tests.test_fit_consistency import win
from tests.test_oscillation_ui import open_osc
from trgui.plotting import plot_rows


def test_doas_switch_save(win, tmp_path):
    win.show_page('ana')
    win.pages['ana'].run()
    win.wait()
    win.s.cursor = (603., 0.)
    win.s.cursor_shown = True          # as after a click on the Explore map
    p = open_osc(win)
    assert p.wl[p.index] == 603.
    d = p.damped
    p.y = np.outer(np.exp(-(p.t-p.t.min())/30)*np.cos(.2*np.pi*p.t),
                   np.linspace(1, 2, len(p.wl)))
    d.mode.buttons['doas'].click()
    d.freq.setText('0.1')
    d.tau.setText('30')
    p.run()
    win.wait()
    assert 'doas' in d.cache, p.error.text()
    assert len(plot_rows(p.trace.getPlotItem())[0]) == 4
    p.unit.setCurrentIndex(1)
    assert 'cm⁻¹' in d.table.horizontalHeaderItem(1).text()
    assert np.isclose(float(d.freq.text()), .1*p.scale)
    d.view.buttons['phase'].click()
    assert 'rad' in plot_rows(d.plot.getPlotItem())[0][1]
    d.mode.buttons['single'].click()
    p.run()
    win.wait()
    assert p.index in d.cache, p.error.text()
    p.channel.setCurrentIndex(2)
    assert len(plot_rows(p.trace.getPlotItem())[0]) == 2
    d.mode.buttons['doas'].click()
    settings = p.entry.analysis['oscillation']
    assert settings['channel'] == 2 and settings['mode'] == 'doas'
    assert all(not isinstance(v, (list, dict, np.ndarray)) for v in settings.values())
    path = tmp_path/'d.usf'
    win.s.save_project(path)
    win.s.open_project(path)
    win.wait()
    assert p.index == 2
    assert not d.cache and d.mode.value() == 'doas'
    assert np.isclose(float(d.freq.text()), .1*p.scale)
    assert not win.s.dirty


def test_kinetic_source(win):
    win.show_page('fit')
    win.pages['fit'].run()
    win.wait()
    p = open_osc(win)
    d = p.damped
    assert not d.mode.buttons['doas'].isEnabled()
    d.mode.buttons['single'].click()
    p.y = (np.exp(-(p.t-p.t.min())/30)*np.cos(.2*np.pi*p.t))[:,None]
    d.freq.setText('.1')
    p.run()
    win.wait()
    assert 0 in d.cache, p.error.text()
    assert np.isclose(d.cache[0][0].frequency[0], .1)
    win.s.add_step('subtract_pre_t0')
    win.wait()
    assert not d.cache and not plot_rows(p.trace.getPlotItem())
