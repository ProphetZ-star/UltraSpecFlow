import threading
import warnings

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool

from trcore.steps import _round_medians, despike, Recipe
from trcore.model import Dataset
from trgui.app import make_app
from trgui.mainwindow import MainWindow


@pytest.mark.parametrize('rounds', [3, 4, 7, 18, 182])
def test_excluded_round_medians(rounds):
    rng = np.random.default_rng(rounds)
    x = rng.integers(-4, 5, (rounds, 2, 10)).astype(float)
    x[rng.random(x.shape) < .3] = np.nan
    x[:, 0, :2] = np.nan
    x[0, 0, 0] = 2.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref, others = _round_medians(x)
        np.testing.assert_array_equal(ref, np.nanmedian(x, axis=0))
        for i in range(rounds):
            np.testing.assert_array_equal(others[i], np.nanmedian(np.delete(x, i, axis=0), axis=0))


def test_despike_cancel_and_mean_invalidation():
    ds = Dataset(np.arange(5), np.arange(30), np.ones((4, 5, 30)))
    assert ds.z is ds.z
    assert np.all(ds.with_(data=ds.data*2).z == 2)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        despike(ds, cancel=cancel)


def test_batch_warmup_and_latest_selection(tmp_path, monkeypatch):
    app = make_app([])
    w = MainWindow()
    p, s = w.pages['import'], w.s
    paths = []
    for i in range(10):
        path = tmp_path / f'sample{i}.csv'
        path.write_text(f'Delay (ps),500,600\n0,1,1\n1,2,{i}\n')
        paths.append(path)
    s.raw_cache_bytes = 180
    calls = []
    apply = Recipe.apply

    def track(*args, **kwargs):
        calls.append(threading.get_ident())
        return apply(*args, **kwargs)

    def wait():
        for _ in range(4):
            assert QThreadPool.globalInstance().waitForDone(15000)
            app.processEvents()
        assert not s.is_busy

    try:
        monkeypatch.setattr(Recipe, 'apply', track)
        p.add_files(paths)
        wait()
        p.do_import()
        wait()
        assert len(s.entries) == 10 and s.index == 0
        assert s.raw().data[0, 1, 1] == 0
        assert calls and threading.get_ident() not in calls
        assert sum(s._bytes(v) for v in s._raw.values()) <= s.raw_cache_bytes
        s.request_current(3)
        s.request_current(7)
        wait()
        assert s.index == 7 and s.raw().data[0, 1, 1] == 7
        assert threading.get_ident() not in calls
        s.request_current(2)
        s.request_current(7)
        wait()
        assert s.index == 7
    finally:
        s.dirty = False
        w.close()
        w.deleteLater()


@pytest.mark.parametrize('width', [3, 37, 1024])
def test_local_floor_stays_within_each_spectrum(width):
    from scipy.ndimage import median_filter
    from trcore.steps import _step_floor
    x = np.random.default_rng(width).normal(size=(4, 6, width))
    x[1, 0, 0] = np.nan
    x[2] *= 10000
    step = np.abs(np.diff(x, axis=-1, append=x[..., -1:])) / np.sqrt(2)
    ref = median_filter(np.nan_to_num(step), size=(1, 1, 21), mode='mirror')
    np.testing.assert_array_equal(_step_floor(x, 5), 1.4826 * ref)
