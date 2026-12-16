"""Figures: a chosen output folder (saved with the project), and figures that keep the on-screen time axis
and a colour map picked from the colour bar."""
import numpy as np
import pyqtgraph as pg
import pytest

from trcore import export
from trcore.model import Dataset
from trcore.project import Project
from trgui.app import make_app
from trgui.mainwindow import MainWindow
from trgui.plotting import palette_of


def dataset(kind='TA'):
    t = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 5.0, 20.0, 100.0, 800.0])
    wl = np.array([500.0, 550.0, 600.0])
    z = np.exp(-np.clip(t, 0, None)[:, None] / 50.0) * np.array([1.0, 2.0, 3.0])
    return Dataset(t=t, wl=wl, data=z[None], kind=kind, name='d')


def test_map_writer_options(tmp_path):
    ds = dataset()
    job, stats = export.ta_map(ds, tmp_path, 'm')
    assert 'time_axis' not in job.options and 'palette' not in job.options and 'time_axis' not in stats
    job, _ = export.ta_map(ds, tmp_path, 'm', time_axis='linear', palette=['#000000', '#ffffff'])
    assert job.options['time_axis'] == 'linear' and job.options['palette'] == ['#000000', '#ffffff']
    job, stats = export.ta_map(ds, tmp_path, 'm', time_axis='linlog')
    assert 'time_axis' not in job.options and stats['time_axis'] == 'log'
    assert '时间轴改用对数' in export.describe_stats(stats)


def test_kinetics_writer_follows_the_time_axis(tmp_path):
    ds = dataset()
    for axis in (None, 'linlog'):
        job, stats = export.kinetics_table(ds, [550.0], tmp_path, f'k{axis}', time_axis=axis)
        assert job.preset == 'linlog_kinetics' and 'time_axis' not in stats
    job, stats = export.kinetics_table(ds, [500.0, 600.0], tmp_path, 'klin', time_axis='linear')
    assert job.preset == 'spectra_lines' and len(job.files) == 2 and 'xlog' not in job.options
    assert 'time_axis' not in stats
    job, stats = export.kinetics_table(ds, [500.0, 600.0], tmp_path, 'klog', time_axis='log')
    assert job.preset == 'spectra_lines' and job.options['xlog'] is True and 'time_axis' not in stats
    # Delays that end at the split still fall back to a linear axis, as before.
    short = Dataset(t=ds.t[:7], wl=ds.wl, data=ds.data[:, :7], kind='TA', name='s')
    job, stats = export.kinetics_table(short, [550.0], tmp_path, 'ks')
    assert job.preset == 'spectra_lines' and stats['time_axis'] == 'linear'


def test_palette_of_samples_the_colour_map():
    stops = palette_of(pg.ColorMap([0.0, 1.0], ['#000000', '#ffffff']), n=3)
    assert stops[0] == '#000000' and stops[-1] == '#ffffff' and len(stops) == 3


def test_figures_dir_is_saved_with_the_project(tmp_path):
    project = Project()
    project.figures_dir = str(tmp_path / 'figs')
    path = project.save(tmp_path / 'p.usf')
    assert Project.open(path).figures_dir == str(tmp_path / 'figs')
    plain = Project().save(tmp_path / 'q.usf')
    assert 'figures_dir' not in plain.read_text(encoding='utf-8')
    assert Project.open(plain).figures_dir == ''


@pytest.fixture
def win(tmp_path):
    app = make_app([])
    w = MainWindow()
    path = tmp_path / 's.csv'
    path.write_text('Delay (ps),500,550,600\n-1,1,2,3\n0,2,3,4\n1,3,4,5\n10,2,4,8\n')
    w.s.add_entry(path, 'matrix', {}, '', {})
    w.s.set_current(0)
    w.show()
    w.show_page('explore')
    app.processEvents()
    yield app, w
    w.s.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


def test_explore_figures_keep_time_axis_and_colour_map(win):
    app, w = win
    e, s = w.pages['explore'], w.s
    e.tscale.setValue('linear')
    e.add_map()
    assert s.project.figures[-1]['options']['time_axis'] == 'linear'
    assert 'palette' not in s.project.figures[-1]['options']          # default colours: the preset's own
    e.map._pick_cmap(pg.ColorMap([0.0, 1.0], ['#000000', '#ff0000']))
    e.tscale.setValue('log')
    e.add_map()
    o = s.project.figures[-1]['options']
    assert o['time_axis'] == 'log' and o['palette'][0] == '#000000' and o['palette'][-1] == '#ff0000'
    s.cursor_shown = True
    e.add_kinetics()
    assert s.project.figures[-1]['what'] == 'kinetics'
    assert s.project.figures[-1]['options']['time_axis'] == 'log'
    job = s.build_figure(s.project.figures[1], w.s.figures_out_dir())
    assert job.options['palette'] == o['palette'] and 'time_axis' not in job.options     # log: the default


def test_figures_page_output_folder_and_time_axis(win, tmp_path, monkeypatch):
    app, w = win
    s, page = w.s, w.pages['fig']
    w.pages['explore'].add_map()
    w.show_page('fig')
    app.processEvents()
    assert '（默认）' in page.out_dir.text() and not page.out_default.isVisible()
    target = tmp_path / 'my figures'
    monkeypatch.setattr('trgui.pages.figures.QFileDialog.getExistingDirectory', lambda *a, **k: str(target))
    page.change_out()
    app.processEvents()
    assert s.figures_out_dir() == target.resolve() and s.dirty
    assert str(target.resolve()) in page.out_dir.text() and page.out_default.isVisible()
    page.table.selectRow(0)
    app.processEvents()
    assert page.taxis.isEnabled() and page.taxis.currentData() == 'linlog'
    s.project.figures[0]['status'] = 'ok'
    page.taxis.setCurrentIndex(page.taxis.findData('linear'))
    assert s.project.figures[0]['options']['time_axis'] == 'linear'
    assert s.project.figures[0]['status'] == 'changed'
    s.set_figures_dir(None)
    app.processEvents()
    assert s.figures_out_dir().name == 'UltraSpecFlow 出图' and not page.out_default.isVisible()
