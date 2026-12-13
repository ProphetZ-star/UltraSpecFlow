from threading import Event

import numpy as np
import pytest

from trcore.damped import fit_damped


@pytest.mark.parametrize('uneven', [False, True])
@pytest.mark.parametrize('n', [1, 2, 3])
def test_recovery(n, uneven):
    rng = np.random.default_rng(42)
    t = np.linspace(.2, 7, 341)
    if uneven:
        t += rng.uniform(-.003, .003, len(t))
    x = np.linspace(0, 1, 17)
    f = np.array([2.5, 4., 6.])[:n]
    tau = np.array([3., 4., 2.])[:n]
    amp = np.array([.6+.3*np.sin(x+i) for i in range(n)])
    phi = np.array([8*x+i for i in range(n)])
    y = sum(np.exp(-t[:,None]/b)*a*np.cos(2*np.pi*v*t[:,None]+p)
            for v, b, a, p in zip(f, tau, amp, phi))
    y += .1 + rng.normal(0, .003, y.shape)
    for z in (y, y[:,0]):
        r = fit_damped(t, z, n=n)
        m = r.amplitude.shape[1]
        np.testing.assert_allclose(r.frequency, f, atol=.001)
        np.testing.assert_allclose(r.tau, tau, rtol=.015)
        np.testing.assert_allclose(r.amplitude, amp[:,:m], atol=.005)
        np.testing.assert_allclose(r.phase, phi[:,:m], atol=.01)
        np.testing.assert_allclose(r.offset, .1, atol=.001)
        assert np.all(r.frequency_se > 0) and np.all(r.tau_se > 0)
        assert r.dof == z.size - (2*n+1)*m - 2*n
        assert np.std(r.fitted-z.reshape(len(t), m)) < .0035


def test_gaps_and_weak():
    t = np.arange(200)*.02
    y = np.outer(np.exp(-t/2)*np.cos(8*np.pi*t), [1, .001, 1, 1])
    y[10,0] = np.nan
    y[:,2] = np.nan
    r = fit_damped(t, y, frequencies=[4], taus=[2])
    assert np.isnan(r.fitted[10,0])
    assert np.isnan(r.phase).tolist() == [[False, True, True, False]]
    assert r.points == 599
    with pytest.raises(ValueError):
        fit_damped(t, y, frequencies=[26])
    token = Event()
    token.set()
    with pytest.raises(InterruptedError):
        fit_damped(t, y, cancel=token)
