import numpy as np
import pytest
from threading import Event
from trcore.oscillation import analyze, sampling, segments, factor, NATIVE, artifact_warning


@pytest.mark.parametrize('unit,scale,native', [('fs',1000,'PHz'), ('ps',1,'THz'), ('ns',.001,'GHz')])
def test_units(unit, scale, native):
    t = np.arange(400)*.01
    r = analyze(t*scale, 4+2.5*np.cos(2*np.pi*3*t))
    peak = np.argmax(r.values[:,0])
    assert NATIVE[unit] == native
    assert r.frequency[peak] == pytest.approx(3/scale)
    assert r.frequency[peak]*factor(unit, 'cm⁻¹') == pytest.approx(100.06923, rel=1e-5)
    assert r.frequency[peak]*factor(unit, 'meV') == pytest.approx(12.407, rel=1e-4)
    assert r.values[peak,0] == pytest.approx(2.5)


def test_sampling():
    t = np.r_[np.arange(100)*.01, np.geomspace(1,10,20)]
    assert segments(t)[0][2] == 101
    with pytest.raises(ValueError, match='不等间距'):
        analyze(t, np.ones_like(t))
    assert analyze(t, np.ones_like(t), hi=.99).sampling.nyquist == pytest.approx(50)
    with pytest.raises(ValueError, match='重复'):
        sampling(np.r_[t,0])
    with pytest.raises(ValueError):
        sampling(t, 2, 1)
    assert artifact_warning(sampling(t), [0,20], .1).startswith('1 列')
    assert not artifact_warning(sampling(t,1), [0,.5], .1)


def test_irregular():
    t = np.sort(np.random.default_rng(42).uniform(0, 10, 500))
    y = 7+2.2*np.sin(2*np.pi*2*t)
    y[10] = np.nan
    for metric, expected in [('amplitude',2.2), ('power',1.)]:
        r = analyze(t[::-1], y[::-1], method='ls', metric=metric, low=2, high=4)
        assert r.sampling.nyquist is None
        assert r.values[0,0] == pytest.approx(expected, rel=1e-6)


def test_edges():
    t = np.arange(128.)
    r = analyze(t, 3+(-1.)**t, demean=False, window='boxcar')
    assert r.values[0,0] == pytest.approx(3)
    assert r.values[-1,0] == pytest.approx(1)
    y = np.column_stack([t,t])
    y[4,0] = np.nan
    r = analyze(t,y)
    assert r.excluded == 1 and np.isnan(r.values[:,0]).all()
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        analyze(t, y, cancel=stop)


def test_damped_doublet():
    t = np.arange(1000)*.01
    bg = 3*np.exp(-t/3)
    y = bg + np.exp(-t/5)*(2*np.cos(2*np.pi*3*t)+np.sin(2*np.pi*6*t))
    r = analyze(t, y-bg, window='boxcar')
    assert r.frequency[r.values[:,0].argmax()] == pytest.approx(3)
    for k in (30, 60):
        # Both damped components leak into each other's bins. Project the complete known waveform.
        truth = 2*abs(np.mean((y-bg)*np.exp(-2j*np.pi*k*t/10)))
        assert r.values[k,0] == pytest.approx(truth, rel=1e-8)


def test_ls_nyquist_noise_does_not_create_spurious_peak():
    t = np.arange(200)*.01
    z = np.sin(2*np.pi*3*t) + np.random.default_rng(42).normal(0, .01, len(t))
    r = analyze(t, z, method='ls')
    k = r.values[:,0].argmax()
    assert abs(r.frequency[k]-3) < .1
    assert r.values[k,0] == pytest.approx(1, abs=.03)
    assert r.frequency[-1] <= r.sampling.nyquist - .5/r.sampling.span
