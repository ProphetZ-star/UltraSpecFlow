"""The fit offset (decided 2026-12-11): by default fixed at the mean before time zero, not fitted."""
import numpy as np
import pytest

from trcore.fit import conv_exp, fit_trace


def _trace(level=2.0, rise_at=None):
    t = np.r_[np.linspace(-3, -0.3, 28), np.linspace(-0.2, 30, 152)]
    y = level + 500 * conv_exp(t, 0.7, 0.1 / 2.3548) + 300 * conv_exp(t, 5.0, 0.1 / 2.3548)
    y = y + np.random.default_rng(3).normal(0, 0.3, t.size)
    if rise_at is not None:                     # a response wider than the FWHM given: the rise starts early
        y[np.isclose(t, rise_at)] += 150.0
    return t, y


def test_pre_t0_offset_is_fixed_at_the_baseline():
    t, y = _trace(level=2.0)
    r = fit_trace(t, y, n=2, fwhm=0.1)
    assert r.settings['offset'] == 'pre_t0' and 'offset' in r.fixed and 'offset' not in r.stderr
    assert r.values['offset'] == pytest.approx(np.mean(y[t < -0.2]))
    assert r.values['offset'] == pytest.approx(2.0, abs=0.2)
    assert sorted([r.values['tau1'], r.values['tau2']]) == pytest.approx([0.7, 5.0], rel=0.05)


def test_points_already_on_the_rise_are_left_out():
    t, y = _trace(level=2.0, rise_at=-0.3)
    r = fit_trace(t, y, n=2, fwhm=0.1)
    pre = r.settings['pre_t0']
    assert pre['dropped'] == 1 and r.values['offset'] == pytest.approx(2.0, abs=0.2)


def test_no_delays_before_t0_falls_back_to_a_free_offset():
    t, y = _trace()
    keep = t > -0.15
    r = fit_trace(t[keep], y[keep], n=2, fwhm=0.1)
    assert r.settings['offset'] == 'free' and 'offset' not in r.fixed
    assert any('offset' in w for w in r.warnings)


def test_old_true_false_settings_still_mean_free_and_none():
    t, y = _trace()
    assert fit_trace(t, y, n=2, fwhm=0.1, offset=True).settings['offset'] == 'free'
    none = fit_trace(t, y, n=2, fwhm=0.1, offset=False)
    assert none.settings['offset'] == 'none' and 'offset' not in none.values
    with pytest.raises(ValueError):
        fit_trace(t, y, offset='later')


def test_fit_page_reads_old_offset_settings():
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    make_app([])
    win = MainWindow(); page = win.pages['fit']
    page.center_wl.setText('600')
    assert page.settings()['offset'] == 'pre_t0'
    assert 'offset' not in page.settings().get('initial', {})          # computed from the trace, not an input
    for old, new in ((True, 'free'), (False, 'none'), ('pre_t0', 'pre_t0')):
        page.apply_settings(dict(page.settings(), offset=old))
        assert page.offset.currentData() == new
    win.s.dirty = False; win.close()


def test_manual_baseline_and_initial_time_zero():
    t, y = _trace()
    fitted = fit_trace(t, y, initial={'t0': -.4, 'fwhm': .2}, fit_t0=False)
    assert fitted.settings['pre_t0']['edge'] == pytest.approx(-.8)
    r = fit_trace(t, y, baseline_range=(-2, -1), t_range=(1, 20))
    assert r.settings['pre_t0']['dropped_delays'] == []
    assert r.values['offset'] == pytest.approx(y[(t >= -2) & (t <= -1)].mean())
    with pytest.raises(ValueError, match='Baseline window'):
        fit_trace(t, y, baseline_range=(-1, .2))


@pytest.mark.parametrize('jitter', [0., .001])
def test_bipolar_baseline_does_not_trim_one_side(jitter):
    t, y = _trace()
    mask = t < -.2
    before = np.sin(np.arange(mask.sum())) * jitter
    before[-3:] = [-.7, 0., .7]
    y[mask] = before
    r = fit_trace(t, y, n=1)
    assert r.settings['pre_t0']['dropped'] == 0
    assert r.values['offset'] == pytest.approx(before.mean())


def test_offset_controls_after_a_completed_fit(tmp_path):
    from PySide6.QtWidgets import QCheckBox
    from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from trgui.pages.fit import FIX_COL
    app = make_app([])
    win = MainWindow()
    t, y = _trace()
    file = tmp_path / 'trace.csv'
    np.savetxt(file, np.column_stack((t, y)), delimiter=',', header='Delay (ps),550', comments='')
    win.s.add_entry(file, 'matrix', {}, '', {})
    win.s.set_current(0)
    win.show_page('fit')
    page = win.pages['fit']
    page.center_wl.setText('550')

    def fit():
        page.run()
        assert QThreadPool.globalInstance().waitForDone(15000)
        app.processEvents()
        assert page.result is not None
        return page.table.cellWidget(page.table.rowCount()-1, FIX_COL).findChild(QCheckBox)

    assert fit().isChecked()
    page.offset.setCurrentIndex(page.offset.findData('free'))
    assert not fit().isChecked() and 'offset' not in page.result.fixed
    page.offset.setCurrentIndex(page.offset.findData('pre_t0'))
    page.base_lo.setText('-8'); page.base_hi.setText('-7')
    assert not fit().isChecked()
    assert page.result.settings['offset'] == 'free'
    assert '自由拟合' in page.warn.text()
    assert '自由拟合' in page.table.item(page.table.rowCount()-1, 1).text()
    assert win.s.entry.analysis['fit']['pre_t0']['points'] == 0
    win.s.dirty = False
    win.close(); win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
