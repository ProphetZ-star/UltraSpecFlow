import json
import h5py
from tests.test_core import _fake_kerr
from trcore.io.kerr_h5 import read_kerr
from trcore.steps import apply_response


def test_planned_rounds_and_rejections(tmp_path):
    p = _fake_kerr(tmp_path / 'q.h5', rounds=1, response=True)
    with h5py.File(p, 'a') as f:
        f['acquisition'].attrs['rounds'] = 2
        f['acquisition']['delays_ps'] = [-1,0,1,2,5,10]
        f.create_group('request').attrs['frames_per_point'] = 1
        f['frame/temperature_state'][0] = 1
        f['frame/stage_reported_mm'][1] = 1
        f['frame/spectra'][2, :] = 65535
    ds = read_kerr(p, exclude_unstable=True, position_tolerance_um=5)
    q = ds.meta['import_quality']
    json.dumps(q, allow_nan=False)
    first, empty = q['rounds']
    assert [first[k] for k in ('planned','recorded','valid','temperature','position','fully_saturated')] == [6,5,2,1,1,1]
    assert first['missing_delays_ps'] == [10.] and empty['empty_reason'] == 'not acquired'
    assert apply_response(ds,min_fraction=.9).meta['import_quality']['response_ranges'][0][0] > 500


def test_fully_saturated_counts_frames_not_points(tmp_path):
    """Two frames at the same round and delay: each with half its pixels at full scale is no frame lost to
    saturation; one frame wholly at full scale next to a normal one is one frame lost, not two."""
    import numpy as np

    def count(first, second):
        p = _fake_kerr(tmp_path / f'{first}{second}.h5', rounds=2)
        with h5py.File(p, 'a') as f:
            f['frame/index'][5] = [0, 0, 0]          # frame 5 joins frame 0 at round 1, delay -1 ps
            spectra = f['frame/spectra']
            for row, cols in ((0, first), (5, second)):
                block = spectra[row]
                block[cols] = 65535
                spectra[row] = block
        rounds = read_kerr(p).meta['import_quality']['rounds']
        return sum(r['fully_saturated'] for r in rounds)

    half, rest = slice(0, 8), slice(8, 16)
    assert count(half, rest) == 0
    assert count(slice(0, 16), slice(0, 0)) == 1
