import numpy as np
from trcore.model import Dataset
from trcore.fit import conv_exp, fit_trace
from trcore.export import supplied_fit, fit_data


def test_fit_precision_and_gaps(tmp_path):
    t = np.linspace(-1, 25, 151)
    y = 2 * conv_exp(t, 1, .1) + conv_exp(t, 6, .1)
    y += np.random.default_rng(42).normal(0, .002, t.size)
    y[41] = np.nan
    ds = Dataset(t, np.array([550.]), y[:, None])
    r = fit_trace(t, y, n=2, t_range=(0, 20), fwhm=.235482)
    job = supplied_fit(r, ds, tmp_path / 'figure.csv', 550, 0, time_unit='ns')
    assert job.options['fit_from'] == 'columns'
    tab = np.loadtxt(job.files[0], delimiter=',', skiprows=1)
    ok = np.isfinite(tab[:, 2])
    np.testing.assert_allclose(tab[ok, 0] * 1000, r.t)
    np.testing.assert_array_equal(tab[ok, 2], r.predicted)
    np.testing.assert_array_equal(tab[ok, 3], tab[ok, 1] - tab[ok, 2])
    assert not ok[41] and not ok[0] and not ok[-1]
    archive = fit_data(r, tmp_path / 'archive.csv')
    np.testing.assert_array_equal(np.genfromtxt(archive, delimiter=',', skip_header=1)[:, 3], r.predicted)
