"""Core checks against data with a known answer: the Kerr Studio sample run and SimData (fixed seed, manifest)."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from trcore.io import load, read_kerr
from trcore.model import Dataset, Signal
from trcore.steps import Recipe, STEPS, chirp_curve, estimate_chirp, fit_chirp, round_correlation
from trcore.fit import fit_trace, evaluate, fit_rounds
from trcore.globalfit import global_fit, svd, sequential_matrix
from trcore import export
from trcore.project import Project

ROOT = Path(__file__).resolve().parents[2]
KERR = ROOT / 'Kerr studio' / 'data' / 'Sample 01 TRPL.h5'
SIM = ROOT / 'SimData'
needs_kerr = pytest.mark.skipif(not KERR.is_file(), reason='Kerr Studio sample file not found')
needs_sim = pytest.mark.skipif(not (SIM / 'ta').is_dir(), reason='SimData not found')


# ---- import -----------------------------------------------------------------------------------------------

@needs_kerr
def test_kerr_import_matches_manual_reduction():
    raw_ds = read_kerr(KERR)                                       # raw counts per second; calibration is a recipe
    ds = Recipe().add('subtract_recorded_background').apply(raw_ds)
    with h5py.File(KERR, 'r') as f:
        n = int(f['frame'].attrs['committed_frames'])
        raw = f['frame/spectra'][:n].astype(float); delay = f['frame/delay_ps'][:n]
        bg = f['background/spectrum'][:]; exposure = float(f['acquisition'].attrs['exposure_s'])
    assert ds.kind == 'TRPL' and ds.data.shape == (1, len(np.unique(delay)), raw.shape[1])
    i = len(delay) // 2
    row = np.flatnonzero(ds.t == np.round(delay[i], 9))[0]
    expected = (raw[delay == delay[i]] - bg).mean(axis=0) / exposure
    assert np.allclose(ds.data[0, row], expected)
    assert np.allclose(raw_ds.data[0, row], raw[delay == delay[i]].mean(axis=0) / exposure)
    assert np.allclose(read_kerr(KERR, subtract_background=True).data, ds.data, equal_nan=True)


def _fake_kerr(path, rounds=3, saturate=None, background=True, response=False):
    """A small schema-2 file with several rounds; optionally one saturated pixel in one frame."""
    t = np.array([-1.0, 0.0, 1.0, 2.0, 5.0]); px = 16
    with h5py.File(path, 'w') as f:
        f.attrs['schema_version'] = 2
        frame = f.create_group('frame'); n = rounds * len(t)
        frame.attrs['committed_frames'] = n
        idx = np.array([[r, p, 0] for r in range(rounds) for p in range(len(t))], dtype='i4')
        frame['index'] = idx; frame['delay_ps'] = t[idx[:, 1]]
        spectra = np.array([[100 + 10 * r + 50 * np.exp(-max(t[p], 0) / 2) * (t[p] >= 0)] * px for r, p, _ in idx], dtype='i4')
        if saturate is not None:
            spectra[saturate[0], saturate[1]] = 65535
        frame['spectra'] = spectra
        frame['temperature_state'] = np.full(n, 3, 'i1'); frame['stage_reported_mm'] = np.zeros(n)
        acq = f.create_group('acquisition'); acq.attrs['exposure_s'] = 2.0; acq['targets_mm'] = np.zeros(len(t))
        cal = f.create_group('calibration'); cal['wavelengths_nm'] = np.linspace(500, 600, px)
        cam = f.create_group('instrument').create_group('camera'); cam.attrs['full_scale'] = 65535.0
        if background:
            bg = f.create_group('background'); bg.attrs['present'] = True; bg['spectrum'] = np.full(px, 100.0)
        if response:
            cal['response_wavelengths_nm'] = np.linspace(490, 610, 7); cal['response'] = np.linspace(0.5, 2.0, 7)
    return path


def test_kerr_rounds_and_saturation(tmp_path):
    path = _fake_kerr(tmp_path / 'r.h5', rounds=3, saturate=(6, 4))    # round 1, delay index 1, pixel 4
    ds = read_kerr(path, subtract_background=True)
    assert ds.n_rounds == 3 and ds.data.shape == (3, 5, 16)
    assert np.isnan(ds.data[1, 1, 4]) and np.isfinite(ds.data[1, 1, 5])
    assert np.allclose(ds.data[2, 0], (120 - 100) / 2.0)        # (raw − background) / exposure
    assert ds.meta['saturated_points'] == 1
    kept = read_kerr(path, subtract_background=True, exclude_saturated=False)
    assert np.isfinite(kept.data[1, 1, 4])
    # between-round error exists with three rounds; selecting one round removes it
    assert ds.sigma is not None
    one = STEPS['select_rounds'].func(ds, rounds=[0])
    assert one.rounds_in_use == [0] and one.sigma is None


@needs_sim
def test_matrix_orientation():
    ta = load(SIM / 'ta' / 'TA_001.csv')
    assert ta.data.shape == (1, 110, 151) and ta.t[0] == -1 and ta.wl[0] == 450
    das = load(SIM / 'das' / 'DAS_001.csv')                     # rows are wavelengths, header in ps
    assert len(das.wl) == 151 and list(das.t) == [1.1, 5.2, 973.0]


def test_matrix_units(tmp_path):
    p = tmp_path / 'fs.csv'
    p.write_text('Delay (fs),500,510\n-100,0,0\n0,1,2\n1000,3,4\n', encoding='utf-8')
    ds = load(p)
    assert list(ds.t) == [-0.1, 0.0, 1.0]


# ---- steps ------------------------------------------------------------------------------------------------

def _synthetic(chirp_coef=(0.0,), nr=1, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(-2, 2, 0.02), np.geomspace(2, 1000, 60)])
    wl = np.linspace(450, 750, 61)
    shift = chirp_curve(wl, chirp_coef, 600)
    s1 = -np.exp(-((wl - 600) / 20) ** 2); s2 = 0.5 * np.exp(-((wl - 520) / 40) ** 2)
    data = []
    for _ in range(nr):
        z = np.zeros((len(t), len(wl)))
        for j in range(len(wl)):
            tt = t - shift[j]
            z[:, j] = (s1[j] * evaluate('exp', dict(A1=1, tau1=5, t0=0, fwhm=0.1), tt)
                       + s2[j] * evaluate('exp', dict(A1=1, tau1=300, t0=0, fwhm=0.1), tt))
        data.append(z + rng.normal(0, noise, z.shape))
    return Dataset(t=t, wl=wl, data=np.array(data), kind='TA', name='syn')


def test_recipe_roundtrip_and_order():
    ds = _synthetic(nr=2, noise=0.01)
    r = Recipe(name='t').add('subtract_pre_t0', t_max=-1).add('mask_wavelengths', ranges=[[590, 610]]).add('crop', t_max=500)
    r2 = Recipe.from_json(r.to_json())
    a, b = r.apply(ds), r2.apply(ds)
    assert np.array_equal(a.data, b.data, equal_nan=True) and len(a.log) == 3
    assert np.isnan(a.z[:, (a.wl >= 590) & (a.wl <= 610)]).all()
    assert a.t.max() <= 500 and ds.t.max() > 500            # the input is unchanged
    r.entries[1]['enabled'] = False
    assert np.isfinite(r.apply(ds).z[50, 30])


def test_chirp_estimate_and_correct():
    coef = [0.0, 2e-3, 5e-6]                                  # t0 = 2 fs/nm·(λ−600) + …
    ds = _synthetic(chirp_coef=coef)
    w, t0, _ = estimate_chirp(ds, t_window=(-1, 1.5), wl_step=10)
    fitted, ref, rms, keep = fit_chirp(w, t0, order=2, reference=600)
    true = chirp_curve(w, coef, 600)
    assert np.max(np.abs(chirp_curve(w, fitted, ref) - true)) < 0.03
    flat = STEPS['chirp'].func(ds, coefficients=fitted, reference=ref)
    w2, t2, _ = estimate_chirp(flat, t_window=(-1, 1.5), wl_step=10)
    assert np.ptp(t2) < np.ptp(t0) / 3


def test_bin_and_energy():
    ds = _synthetic()
    b = STEPS['bin_wavelength'].func(ds, factor=2)
    assert len(b.wl) == 30 and np.isclose(b.wl[0], ds.wl[:2].mean())
    pl = ds.with_(kind='TRPL')
    e = STEPS['to_energy'].func(pl)
    assert e.wl_unit == 'eV' and np.all(np.diff(e.wl) > 0)
    assert np.isclose(e.data[0, 100, -1], pl.data[0, 100, 0])          # per channel: values unchanged
    j = STEPS['to_energy'].func(pl, jacobian=True)
    assert np.isclose(j.data[0, 100, -1], pl.data[0, 100, 0] * pl.wl[0] ** 2 / 1239.841984)
    assert 'eV⁻¹' in j.signal.unit or j.signal.unit == 'a.u.'


def test_round_correlation_flags_bad_round():
    ds = _synthetic(nr=4, noise=0.01)
    data = ds.data.copy(); data[2] = np.random.default_rng(5).normal(0, 0.3, data[2].shape)
    bad = ds.with_(data=data)
    corr = round_correlation(bad)
    assert corr[2] < 0.5 < min(corr[[0, 1, 3]])
    sel = STEPS['select_rounds'].func(bad, min_correlation=0.9)
    assert sel.rounds_in_use == [0, 1, 3]


def test_round_threshold_no_round_reaches_keeps_all():
    """Noise-dominated rounds (a weak signal) all fall under the threshold: keep them and say so."""
    from trgui.log_text import log_text
    ds = _synthetic(nr=3, noise=0.01)
    noise = ds.with_(data=np.random.default_rng(2).normal(0, 1, ds.data.shape))
    sel = STEPS['select_rounds'].func(noise, min_correlation=0.95)
    assert sel.rounds_in_use == [0, 1, 2]
    assert sel.meta['warnings'] and '可能信号太弱' in log_text(sel.log[-1])
    sel = STEPS['select_rounds'].func(noise, rounds=[0, 2], min_correlation=0.95)    # the explicit choice stays
    assert sel.rounds_in_use == [0, 2]
    with pytest.raises(ValueError):
        STEPS['select_rounds'].func(noise, rounds=[5])


# ---- fits -------------------------------------------------------------------------------------------------

def test_fit_recovers_biexponential():
    rng = np.random.default_rng(1)
    t = np.concatenate([np.arange(-2, 2, 0.02), np.geomspace(2, 3000, 80)])
    true = dict(A1=-4.0, tau1=3.8, A2=-2.3, tau2=410.0, t0=0.05, fwhm=0.12, offset=0.0)
    r = fit_trace(t, evaluate('exp', true, t, 2) + rng.normal(0, 0.05, len(t)), model='exp', n=2, fwhm=0.12)
    for k in ('tau1', 'tau2', 'A1', 'A2', 't0'):
        assert abs(r.values[k] - true[k]) < 4 * r.stderr[k] + 1e-3, k


@pytest.mark.parametrize('beta', [0.4, 0.6, 0.9])
def test_fit_stretched(beta):
    rng = np.random.default_rng(2)
    t = np.concatenate([np.arange(-2, 2, 0.02), np.geomspace(2, 3000, 80)])
    y = evaluate('stretched', dict(A1=3, tau1=50, beta=beta, t0=0, fwhm=0.12), t) + rng.normal(0, 0.03, len(t))
    r = fit_trace(t, y, model='stretched', fwhm=0.12)
    assert abs(r.values['beta'] - beta) < 0.03 and abs(r.values['tau1'] / 50 - 1) < 0.08


def test_fit_rounds_gives_round_error():
    ds = _synthetic(nr=4, noise=0.02)
    r = fit_rounds(ds, 600, 5, model='exp', n=1, fwhm=0.1)
    assert r.rounds_fitted == 4 and r.round_se['tau1'] > 0
    assert abs(r.values['tau1'] - 5) < 0.5


# ---- global analysis ----------------------------------------------------------------------------------------

def test_sequential_matrix_two_states():
    b = sequential_matrix([2.0, 10.0])
    k1, k2 = 0.5, 0.1
    assert np.allclose(b, [[1, k1 / (k2 - k1)], [0, k1 / (k1 - k2)]])


@needs_sim
@pytest.mark.parametrize('name', ['TA_001.csv', 'TA_002.csv', 'TA_003.csv', 'TA_004.csv', 'TA_005.csv'])
def test_global_fit_simdata(name):
    m = {r['file']: r for r in csv.DictReader(open(SIM / 'ta' / 'manifest.csv', encoding='utf-8'))}[name]
    ds = Recipe().add('subtract_pre_t0', t_max=-0.5).apply(load(SIM / 'ta' / name))
    longlived = float(m['long_lived_fraction']) > 0
    r = global_fit(ds, k=2 + longlived, model='sequential', fwhm=0.15, fit_fwhm=True, infinite_last=longlived,
                   t_range=(-1, None))
    for i, key in enumerate(('tau1_ps', 'tau2_ps')):
        assert abs(r.taus[i] / float(m[key]) - 1) < 0.05, (key, r.taus[i], m[key])
    assert abs(r.t0 - float(m['t0_ps'])) < 0.02
    assert r.rms < 2 * float(m['noise_mOD'])
    assert svd(ds)['s'][0] > svd(ds)['s'][3] * 5


# ---- export and project -------------------------------------------------------------------------------------

def test_exports_have_no_empty_cells(tmp_path):
    ds = Recipe().add('mask_wavelengths', ranges=[[590, 610]]).apply(_synthetic(chirp_coef=[0, 3e-3]))
    ds = STEPS['chirp'].func(ds, coefficients=[0, 3e-3], reference=600)
    job, info = export.ta_map(ds, tmp_path)
    rows = list(csv.reader(open(job.files[0], encoding='utf-8')))
    assert info['columns_dropped'] > 0 and info['rows_dropped'] > 0
    assert all(cell != '' and 'nan' not in cell for row in rows[1:] for cell in row)
    assert rows[0][0] == 'Delay (ps)' and job.options['ztitle'] == r'\g(D)\i(A) (mOD)'
    sjob, _ = export.spectra(ds, [0.5, 5, 50], tmp_path)
    assert [Path(f).stem for f in sjob.files] == ['0.5 ps', '5 ps', '50 ps']
    kjob, _ = export.kinetics_table(ds, [520, 600], tmp_path)
    assert open(kjob.files[0], encoding='utf-8').readline().strip() == 'Delay (ps),520 nm,600 nm'
    g = global_fit(ds, k=2, fwhm=0.1)
    cjob, _ = export.component_spectra(g, ds, tmp_path)
    head = open(cjob.files[0], encoding='utf-8').readline().strip().split(',')
    assert head[0] == 'Wavelength (nm)' and head[1].endswith('ps')



def test_kinetics_ending_at_the_split_use_a_linear_time_axis(tmp_path):
    """Delays −2…2 ps leave the 2 ps lin-log split no log segment (NatureStyle divided by zero): the export
    switches to a linear time axis, one curve file per wavelength named by it."""
    ds = _synthetic()
    short = ds.with_(t=ds.t[ds.t <= 2.0], data=ds.data[:, ds.t <= 2.0])
    job, info = export.kinetics_table(short, [520, 600], tmp_path, name='k')
    assert job.preset == 'spectra_lines' and info['time_axis'] == 'linear'
    assert [Path(f).stem for f in job.files] == ['520 nm', '600 nm']
    rows = list(csv.reader(open(job.files[1], encoding='utf-8')))
    assert rows[0] == ['Time delay (ps)', job.options['ytitle']] and float(rows[1][0]) == -2.0
    assert job.options['xtitle'] == 'Time delay (ps)' and 'split' not in job.options
    long, _ = export.kinetics_table(ds, [520, 600], tmp_path, name='k2')
    assert long.preset == 'linlog_kinetics' and len(long.files) == 1

@needs_kerr
def test_project_roundtrip(tmp_path):
    p = Project()
    p.add(KERR, Recipe().add('crop', wl_min=550, wl_max=650))
    path = p.save(tmp_path / 'a.trsproj')
    q = Project.open(path)
    assert q.check() == []
    ds = q.entries[0].load()
    assert ds.wl.min() >= 550 and ds.wl.max() <= 650


# ---- review changes (2026-12-10): chirp as a shift, stage order, templates ----------------------------------

def test_chirp_is_a_shift_not_a_resampling():
    coef = [0.0, 3e-3]
    ds = _synthetic(chirp_coef=coef)
    c = STEPS['chirp'].func(ds, coefficients=coef, reference=600)
    assert np.array_equal(c.data, ds.data)                        # data untouched
    assert np.allclose(c.t_shift, chirp_curve(ds.wl, coef, 600))
    a = c.aligned()                                                # display view is resampled
    w, t0, _ = estimate_chirp(c, t_window=(-1, 1.5))
    assert np.ptp(t0) < 0.1 and not a.has_shift


def test_global_fit_uses_chirp_analytically_and_refines_it():
    coef = [0.0, 3e-3, 4e-6]
    ds = _synthetic(chirp_coef=coef, noise=0.005)
    exact = STEPS['chirp'].func(ds, coefficients=coef, reference=600)
    g = global_fit(exact, k=2, fwhm=0.1)
    assert abs(g.taus[0] / 5 - 1) < 0.02 and abs(g.taus[1] / 300 - 1) < 0.02
    rough = STEPS['chirp'].func(ds, coefficients=coef[:2], reference=600)      # quadratic term missing
    g0 = global_fit(rough, k=2, fwhm=0.1)
    g2 = global_fit(rough, k=2, fwhm=0.1, refine_chirp=2, chirp_reference=600)
    assert g2.rms < g0.rms * 0.7
    assert abs(g2.taus[0] / 5 - 1) < 0.03


def test_pre_t0_background_follows_chirp():
    coef = [0.0, 8e-3]                                             # ±1.2 ps across the spectrum
    ds = _synthetic(chirp_coef=coef)
    data = ds.data + 0.2                                           # a constant offset to remove
    ds = ds.with_(data=data)
    plain = STEPS['subtract_pre_t0'].func(ds, t_max=-0.3)
    aware = STEPS['subtract_pre_t0'].func(STEPS['chirp'].func(ds, coefficients=coef, reference=600), t_max=-0.3)
    early = ds.t < -1.6
    assert np.abs(aware.data[0][early]).max() < 1e-9               # offset gone, no signal leaked in
    assert np.abs(plain.data[0][early]).max() > 1e-3               # absolute window catches signal at the red end


def test_recipe_stage_order():
    r = Recipe().add('bin_wavelength', factor=2).add('subtract_pre_t0').add('chirp', coefficients=[0.1]).add('select_rounds')
    assert [e['step'] for e in r.entries] == ['select_rounds', 'chirp', 'subtract_pre_t0', 'bin_wavelength']
    r.add('chirp', coefficients=[0.2])                             # once-only: replaced, not duplicated
    assert [e['step'] for e in r.entries].count('chirp') == 1 and r.entries[1]['params']['coefficients'] == [0.2]
    bad = Recipe(entries=[dict(step='svd_denoise', params={}), dict(step='mask_wavelengths', params={})])
    assert any('stage order' in p for p in bad.check())
    assert [e['step'] for e in bad.ordered()] == ['mask_wavelengths', 'svd_denoise']


def test_svd_denoise_keeps_masks():
    ds = Recipe().add('mask_wavelengths', ranges=[[590, 610]]).add('svd_denoise', k=2).apply(_synthetic(noise=0.02))
    cols = (ds.wl >= 590) & (ds.wl <= 610)
    assert np.isnan(ds.z[:, cols]).all() and np.isfinite(ds.z[:, ~cols]).all()


def test_normalize_bipolar():
    from trcore.slices import normalize
    x = np.linspace(0, 1, 101); y = np.sin(2 * np.pi * x)        # ∫y = 0
    yp, f = normalize(x, y, 'peak'); assert np.isclose(np.abs(yp).max(), 1)
    ya, f = normalize(x, y, 'area'); assert np.isclose(np.trapezoid(np.abs(ya), x), 1)
    with pytest.raises(ValueError):
        normalize(x, y, 'point', at=0.5)


def test_template_with_override(tmp_path):
    from trcore.project import Entry
    templates = {'TA-默认': json.loads(Recipe(name='TA-默认').add('select_rounds', min_correlation=0.9)
                                        .add('subtract_pre_t0', t_max=-0.5).to_json())}
    e = Entry(source='x', importer='matrix', template='TA-默认', overrides={'select_rounds': {'rounds': [0, 1, 3]}})
    r = e.effective_recipe(templates)
    assert r.entries[0]['params'] == {'min_correlation': 0.9, 'rounds': [0, 1, 3]}
    assert templates['TA-默认']['entries'][0]['params'] == {'min_correlation': 0.9}   # template unchanged
    e2 = Entry(source='x', importer='matrix', template='TA-默认', overrides={'subtract_pre_t0': {'enabled': False}})
    assert e2.effective_recipe(templates).entries[1]['enabled'] is False


def test_kerr_calibration_steps_match_frame_reduction(tmp_path):
    """Background and response as recipe steps after averaging = the per-frame (raw − B)/R/exposure."""
    path = _fake_kerr(tmp_path / 'c.h5', rounds=2, background=False, response=True)
    with h5py.File(path, 'r') as f:
        raw = f['frame/spectra'][:].astype(float); idx = f['frame/index'][:]
        wl = f['calibration/wavelengths_nm'][:]
    r = np.interp(wl, np.linspace(490, 610, 7), np.linspace(0.5, 2.0, 7))
    base = np.percentile(raw, 5, axis=1)[:, None]
    expected = (raw - base) / r / 2.0                              # per frame, exposure 2 s
    ds = Recipe(name='Kerr-默认').add('apply_response').add('subtract_recorded_background').apply(read_kerr(path))
    assert [e['step'] for e in Recipe().add('apply_response').add('subtract_recorded_background').entries] ==         ['subtract_recorded_background', 'apply_response']         # fixed order inside the stage
    k = 3                                                          # round 0, delay 3 (one frame each)
    assert np.allclose(ds.data[idx[k, 0], idx[k, 1]], expected[k])
    assert ds.signal.unit == 'a.u.'
    other = tmp_path / 'r2.csv'; other.write_text('nm,R\n480,1\n620,1\n', encoding='utf-8')
    flat = Recipe().add('subtract_recorded_background').add('apply_response', file=str(other)).apply(read_kerr(path))
    assert np.allclose(flat.data[idx[k, 0], idx[k, 1]], expected[k] * r)    # a new response file, no re-import


def test_grid_stage_order_and_svd_skip():
    r = Recipe().add('to_energy').add('svd_denoise', k=2).add('bin_wavelength')
    assert [e['step'] for e in r.entries] == ['bin_wavelength', 'svd_denoise', 'to_energy']
    ds = _synthetic(noise=0.02)
    assert Recipe().add('svd_denoise', k=2).apply(ds).meta.get('denoised')
    assert not Recipe().add('svd_denoise', k=2).apply(ds, skip=('svd_denoise',)).meta.get('denoised')
    f = fit_rounds(Recipe().add('svd_denoise', k=2).apply(ds), 600, model='exp', n=2, fwhm=0.1)
    assert any('denois' in w for w in f.warnings)


def test_measured_irf_reconvolution():
    from trcore.fit import irf_kernel
    t = np.concatenate([np.linspace(-2, 3, 120), np.geomspace(3.05, 400, 80)])
    ti = np.linspace(-1.5, 1.5, 301)
    g = np.where(ti < 0, np.exp(-ti ** 2 / (2 * 0.12 ** 2)), np.exp(-ti ** 2 / (2 * 0.3 ** 2)))  # asymmetric tail
    kern = irf_kernel(ti, g)
    truth = dict(A1=1.0, tau1=4.0, A2=0.5, tau2=80.0, t0=0.2, offset=0.0)
    y = evaluate('exp', truth, t, 2, kern) + np.random.default_rng(3).normal(0, 0.004, len(t))
    good = fit_trace(t, y, model='exp', n=2, irf=(ti, g), offset=False)
    assert abs(good.values['tau1'] / 4 - 1) < 0.03 and abs(good.values['t0'] - 0.2) < 0.02
    gauss = fit_trace(t, y, model='exp', n=2, fwhm=0.4, fit_fwhm=True, offset=False)
    assert good.chi2_red < gauss.chi2_red
    s = fit_trace(t, evaluate('stretched', dict(A1=1, tau1=20, beta=0.6, t0=0), t, 1, kern), model='stretched',
                  irf=(ti, g), offset=False)
    assert abs(s.values['beta'] - 0.6) < 0.03


def test_presets_time_units_and_series_names(tmp_path):
    from trcore.project import guess_series
    assert export.recommended_preset('fit', 'TRPL') == 'decay_residuals'
    assert export.recommended_preset('fit', 'TA') == 'kinetics_fit'
    ds = _synthetic().with_(kind='TRPL', signal=Signal('PL intensity', 'counts s⁻¹'), t=np.linspace(-5, 5000, 260))
    assert export.time_unit_for(ds) == (1000.0, 'ns')
    job, _ = export.ta_map(ds.with_(data=np.abs(ds.data)), tmp_path)
    assert job.options['scale'] == 'sequential' and job.options['ytitle'] == 'Time delay (ns)'
    with open(job.files[0], encoding='utf-8') as f:
        first = next(csv.reader(f))[0]
    assert first == 'Delay (ns)'
    kj, _ = export.kinetics_table(ds, [600], tmp_path, time_unit='ns')
    assert np.isclose(kj.options['split'], 0.002)
    assert guess_series('MAPbI3_25uJ_295K.csv') == {'fluence_uJcm2': 25.0, 'temperature_K': 295.0}
    assert guess_series('S1 0p5mW perp.h5') == {'power_mW': 0.5, 'polarization': '⊥'}


def _spiky(nr, seed=3):
    """Smooth PL-like data whose noise grows with the signal (shot noise), plus 40 isolated spikes."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-2, 20, 60); wl = np.linspace(550, 750, 400)
    clean = 5000 * np.exp(-((wl - 640) / 15) ** 2)[None, :] * np.exp(-np.clip(t, 0, None) / 8)[:, None] + 50
    data = np.stack([rng.poisson(clean).astype(float) for _ in range(nr)])
    noisy = data.copy()
    r = rng.integers(0, nr, 40); ti = rng.integers(0, len(t), 40); wi = rng.integers(0, len(wl), 40)
    data[r, ti, wi] += 3000 + 50 * np.sqrt(clean[ti, wi])
    ds = Dataset(t=t, wl=wl, data=data, kind='TRPL', round_used=np.ones(nr, bool))
    return ds, noisy, (r, ti, wi)


@pytest.mark.parametrize('nr', [1, 3, 6])
def test_despike_finds_spikes_and_leaves_shot_noise_alone(nr):
    from trcore.steps import STEPS
    ds, noisy, (r, ti, wi) = _spiky(nr)
    out = STEPS['despike'].func(ds)
    spikes = np.zeros(ds.data.shape, bool); spikes[r, ti, wi] = True
    assert (out.data[spikes] != ds.data[spikes]).all()                          # every spike replaced
    assert np.abs(out.data[spikes] - noisy[spikes]).max() < 0.2 * 3000          # by something close to the truth
    wrongly = (out.data != ds.data) & ~spikes
    assert wrongly.mean() < 5e-4, wrongly.sum()                                 # shot noise on the peak is kept
    assert ('rounds compared' in out.log[-1]) == (nr >= 3)


def test_despike_compares_only_rounds_in_use():
    from trcore.steps import STEPS
    ds, _, _ = _spiky(4)
    bad = ds.data.copy(); bad[3] *= 0.2                                         # a dropped round, far off
    ds = ds.with_(data=bad, round_used=np.array([True, True, True, False]))
    out = STEPS['despike'].func(ds)
    assert np.array_equal(out.data[3], bad[3], equal_nan=True)                  # left as it is
    assert 'rounds compared (3 in use)' in out.log[-1]


def test_despike_catches_a_spike_on_the_first_pixel():
    from trcore.steps import STEPS
    t = np.linspace(0, 10, 20); wl = np.linspace(400, 700, 150)
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, (1, 20, 150)); data[0, 5, 0] += 40; data[0, 9, -1] -= 40
    out = STEPS['despike'].func(Dataset(t=t, wl=wl, data=data, kind='TA'))
    assert abs(out.data[0, 5, 0]) < 5 and abs(out.data[0, 9, -1]) < 5


def test_despike_leaves_a_broad_difference_of_one_round_alone():
    """A round that differs over a band (drift, a flash over one frame) is not a spike: dropping or keeping that
    round is the round selection's call."""
    from trcore.steps import STEPS
    ds, noisy, _ = _spiky(6)
    x = noisy.copy(); x[5, 20:23, 200:260] += 400                               # 60 px wide, 3 delays, round 6
    out = STEPS['despike'].func(ds.with_(data=x))
    assert np.array_equal(out.data, x)


def test_despike_keeps_smooth_noise_free_peaks():
    from trcore.steps import STEPS
    wl = np.linspace(450, 650, 61); t = np.array([-1.0, 0.0, 1.0])
    y = np.exp(-((wl - 515) / 20) ** 2)
    ds = Dataset(t=t, wl=wl, data=np.stack([y * 0, y, y * .7])[None], kind='TA')
    assert np.array_equal(STEPS['despike'].func(ds).data, ds.data)
    narrow = ds.data.copy(); narrow[0, 1, 40] += 2.0                            # a real spike is still found
    assert STEPS['despike'].func(ds.with_(data=narrow)).data[0, 1, 40] < 0.5


def test_despike_keeps_rounds_that_differ_by_a_scale_factor():
    from trcore.steps import STEPS
    wl = np.linspace(450, 650, 61); t = np.array([-1.0, 0.0, 1.0])
    y = np.exp(-((wl - 515) / 20) ** 2)
    one = np.stack([y * 0, y, y * .7])
    ds = Dataset(t=t, wl=wl, data=np.stack([one, one * .5, one * 2]), kind='TA', round_used=np.ones(3, bool))
    assert np.array_equal(STEPS['despike'].func(ds).data, ds.data)


def _detector(nr=4, seed=5, dead=None, bg_only=None):
    """Poisson PL on a recorded background; `dead`: a column with 20 % response in data and background alike;
    `bg_only`: a dead column (20 % response) in the background only."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-2, 20, 40); wl = np.linspace(590, 720, 600)
    bgl = 500 + 3000 * np.exp(-((wl - 700) / 10) ** 2)
    sig = 200 * np.exp(-((wl - 640) / 12) ** 2)[None, :] * np.exp(-np.clip(t, 0, None) / 6)[:, None]
    gain = np.ones(len(wl))
    if dead is not None:
        gain[dead] = 0.2
    data = np.stack([rng.poisson((bgl + sig) * gain).astype(float) for _ in range(nr)])
    bg = rng.poisson(bgl * gain).astype(float)
    if bg_only is not None:
        bg[bg_only] *= 0.2
    return Dataset(t=t, wl=wl, data=data, kind='TRPL', round_used=np.ones(nr, bool), aux={'background': bg})


def test_bad_pixels_found_in_data_and_background_and_repaired():
    from trcore.steps import STEPS
    ds = _detector(dead=300)
    out = STEPS['fix_bad_pixels'].func(ds)
    assert 'Bad pixels: 1 column(s)' in out.log[-1] and f'{ds.wl[300]:.2f}' in out.log[-1]
    sub = STEPS['subtract_recorded_background'].func(out, source='recorded')
    z = np.nanmean(sub.z, axis=0)
    assert abs(z[300] - (z[299] + z[301]) / 2) < 15                              # no pit left
    assert np.array_equal(np.delete(out.data, 300, axis=2), np.delete(ds.data, 300, axis=2))   # others untouched


def test_bad_pixel_only_in_the_background_is_found():
    from trcore.steps import STEPS
    ds = _detector(bg_only=420)
    out = STEPS['fix_bad_pixels'].func(ds)
    assert f'{ds.wl[420]:.2f}' in out.log[-1]
    bg = out.aux['background']
    assert abs(bg[420] - (bg[419] + bg[421]) / 2) < 6 * np.sqrt(bg[420])


def test_bad_pixels_keep_smooth_peaks_and_wider_features():
    from trcore.steps import STEPS
    ds = _detector()
    assert 'none found' in STEPS['fix_bad_pixels'].func(ds).log[-1]           # Poisson noise, smooth peaks
    wl = np.linspace(450, 650, 61); y = np.exp(-((wl - 515) / 20) ** 2)
    clean = Dataset(t=np.array([0.0, 1.0]), wl=wl, data=np.stack([y, y * .5])[None], kind='TA')
    assert 'none found' in STEPS['fix_bad_pixels'].func(clean).log[-1]        # no noise at all
    three = ds.data.copy(); three[:, :, 200:203] += 400                       # three pixels wide: a feature
    assert 'none found' in STEPS['fix_bad_pixels'].func(ds.with_(data=three)).log[-1]
