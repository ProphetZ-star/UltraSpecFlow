"""Window smoke test (offscreen): import the Kerr sample and a SimData TA file, visit every page, edit the recipe in
both scopes, fit, run global analysis, queue figures and round-trip the project file. No Origin needed."""
import os
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PySide6')
pytest.importorskip('pyqtgraph')

from PySide6.QtCore import QThreadPool  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KERR = ROOT / 'Kerr studio' / 'data' / 'Sample 01 TRPL.h5'
TA = ROOT / 'SimData' / 'ta' / 'TA_001.csv'
pytestmark = pytest.mark.skipif(not (KERR.is_file() and TA.is_file()), reason='sample data not found')


@pytest.fixture(scope='module')
def win():
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    app = make_app([])
    w = MainWindow(); w.show()
    w.wait = lambda: (QThreadPool.globalInstance().waitForDone(120000), app.processEvents(), app.processEvents())
    yield w
    w.s.dirty = False
    w.close()


def test_import_two_kinds(win):
    page = win.pages['import']
    page.add_files([str(KERR), str(TA)])
    assert [r['status'] for r in page.rows] == ['就绪', '就绪']
    page.do_import(); win.wait()
    s = win.s
    assert len(s.entries) == 2
    assert s.entries[0].template == 'Kerr-默认' and s.entries[1].template == 'TA-默认'
    assert s.processed(entry=s.entries[0]).kind == 'TRPL'
    assert s.processed(entry=s.entries[1]).kind == 'TA'


def test_every_page_renders(win):
    for i in (0, 1):
        win.s.set_current(i); win.wait()
        for key in ('pre', 'explore', 'fit', 'ana', 'fig', 'import'):
            win.show_page(key); win.wait()
    assert 'UltraSpecFlow' in win.windowTitle()


def test_scopes_template_vs_override(win):
    s = win.s
    s.set_current(1)
    s.set_params('subtract_pre_t0', dict(t_min=None, t_max=-0.3), scope='one')
    assert s.overridden('subtract_pre_t0') and s.override_count() == 1
    assert s.step_values('subtract_pre_t0')['t_max'] == -0.3
    assert s.step_values('subtract_pre_t0', 'template')['t_max'] == -0.5
    s.clear_override('subtract_pre_t0')
    assert not s.overridden('subtract_pre_t0')
    s.add_step('chirp', scope='template')
    assert 'chirp' in [e['step'] for e in s.project.templates['TA-默认']['entries']]
    pre = win.pages['pre']; pre.select_step('chirp'); win.show_page('pre'); win.wait()
    pre.estimate(); pre.fit_write(); win.wait()
    assert any(s.step_values('chirp')['coefficients'])
    s.set_enabled('chirp', False, scope='one')
    assert s.overridden('chirp') and not [e for e in s.recipe().entries if e['step'] == 'chirp'][0].get('enabled', True)
    s.clear_override('chirp')


def test_fit_and_global(win):
    s = win.s
    s.set_current(0); win.show_page('fit'); win.wait()
    fit = win.pages['fit']
    fit.center_wl.setText('604'); fit.run(); win.wait()
    r = fit.result
    assert r is not None and 0.2 < sorted(r.taus())[0] < 2 and 2 < sorted(r.taus())[1] < 10
    s.set_current(1); win.show_page('ana'); win.wait()
    ana = win.pages['ana']; ana.run(); win.wait()
    assert ana.result is not None and len(ana.result.taus) == 2


def test_figures_and_project_roundtrip(win, tmp_path):
    s = win.s
    s.set_current(0)
    win.pages['explore'].add_map(); win.pages['fit'].add_figure()
    assert len(s.project.figures) == 2 and s.figure_state(s.project.figures[0]) == 'new'
    job = s.build_figure(s.project.figures[0], tmp_path)
    assert job.preset == 'ta_map' and job.options['width_mm'] == 60 and Path(job.files[0]).is_file()
    path = tmp_path / 'p.trsproj'
    s.save_project(str(path))
    from trgui.session import Session
    other = Session()
    assert other.open_project(str(path)) == []
    assert len(other.entries) == 2 and len(other.project.figures) == 2
    assert other.processed(entry=other.entries[1]).summary() == s.processed(entry=s.entries[1]).summary()
