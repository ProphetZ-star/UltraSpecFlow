import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from trcore.model import Dataset
from trcore.peaks import fit_peaks
from trcore import export


def spectra():
    x = np.linspace(450, 650, 401)
    y = .2 + .003*(x-550) - 2*np.exp(-4*np.log(2)*((x-505)/31)**2)
    y += 1.5*np.exp(-4*np.log(2)*((x-600)/23)**2)
    return Dataset(np.arange(3.), x, y + np.random.default_rng(42).normal(0, .003, (5,3,len(x))))


def test_opposite_gaussians_and_uncertainty(tmp_path):
    ds = spectra()
    r = fit_peaks(ds, 1., n=2, baseline='linear', weights='sigma')
    assert r.weighted and r.rows == 1 and r.chi > 0
    for i, (center, width, amp) in enumerate([(505,31,-2), (600,23,1.5)], 1):
        for k, v in [('center',center), ('fwhm',width), ('amp',amp)]:
            assert r.values[k+str(i)] == pytest.approx(v, abs=.05)
        assert r.values[f'area{i}'] == pytest.approx(amp*width*np.sqrt(np.pi/(4*np.log(2))), rel=.005)
        assert r.errors[f'area{i}'] > 0
    assert r.values['slope'] == pytest.approx(.003, abs=.0001)
    job = export.peak_job(r, ds, tmp_path, 'a')
    a = np.loadtxt(job.files[0], delimiter=',', skiprows=1)
    np.testing.assert_allclose(a[:, 2], a[:, 4:].sum(axis=1), atol=1e-14)
    np.testing.assert_allclose(a[:, 3], a[:, 1]-a[:, 2])
    assert job.preset == 'spectral_peak_fit'


def test_lorentzian_fixed_and_unit():
    x = np.linspace(1., 3., 201)
    y = -.8/(1+4*((x-2.1)/.13)**2)
    ds = Dataset(np.array([1.]), x, y[None,None,:], wl_unit='eV')
    r = fit_peaks(ds, 1., shape='lorentzian', baseline='none', initial={'center1':2.1},
                  fixed=['center1'], weights='sigma')
    assert not r.weighted and r.warnings
    assert r.values['center1'] == 2.1 and 'center1' not in r.errors
    assert r.values['fwhm1'] == pytest.approx(.13)
    assert r.values['area1'] == pytest.approx(-.8*.13*np.pi/2)
    with pytest.raises(ValueError, match='单位'):
        fit_peaks(ds, 1., wl_unit='nm')
    with pytest.raises(ValueError, match='初值'):
        fit_peaks(ds, 1., fixed=['fwhm1'])


def test_coincident_and_fixed_peaks():
    p = {k+str(i):v for i in [1,2,3,4] for k,v in [('center',505.), ('fwhm',31.), ('amp',-.5)]}
    r = fit_peaks(spectra(), 1., n=4, baseline='none', fixed=list(p), initial=p)
    assert any('重合' in w for w in r.warnings)
    assert all(r.values[k] == v for k,v in p.items())


def test_peak_page_roundtrip_and_stale(tmp_path):
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from PySide6.QtCore import QThreadPool
    app = make_app([])
    win = MainWindow()
    def wait():
        for _ in range(3):
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()
    ds = spectra()
    path = tmp_path/'s.csv'
    np.savetxt(path,np.column_stack([ds.t,ds.z]),delimiter=',',
               header='Delay (ps),'+','.join(map(str,ds.wl)),comments='')
    s = win.s
    s.add_entry(path,'matrix',{},'',{})
    s.set_current(0);s.cursor=(500.,1.)
    page=win.pages['fit'];page.mode.setValue('peaks')
    win.show_page('fit');wait()
    g=page.peak
    g.n.setValue(2);g.base.setCurrentIndex(g.base.findData('linear'))
    g.run();wait()
    assert g.current() and g.result.delay == 1.
    g.add_figure()
    job = s.build_figure(s.project.figures[0], tmp_path)
    assert job.preset=='spectral_peak_fit'
    expected = g.result.values
    project = tmp_path/'saved.trsproj'
    s.save_project(project)
    s.open_project(project);wait()
    assert g.current() and g.result.values == expected
    g.table.item(0,1).setText('505')
    assert g.current() and g.export.isEnabled() and g.result.values == expected
    g.add_figure()
    assert len(s.project.figures) == 2
    g.fixed_box(0).setChecked(True)
    g.run();wait()
    assert g.current() and g.result.values['center1'] == 505.
    g.lo.setText('490')
    assert g.current() and g.result.values['center1'] == 505.
    s.dirty=False;win.close();win.deleteLater();app.processEvents()
