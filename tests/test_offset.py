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
