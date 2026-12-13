"""1.0.2: peak fits see the same data as kinetic fits (no SVD by default), and small layout fixes."""
import numpy as np
import pytest
from PySide6.QtCore import QThreadPool


@pytest.fixture
def win(tmp_path):
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    app = make_app([])
    w = MainWindow()
    rng = np.random.default_rng(3)
    t = np.array([-1, 0, 0.5, 1, 2, 5, 10, 50, 100.])
    wl = np.linspace(450, 650, 81)
    z = np.exp(-np.maximum(t, 0)[:, None] / 20) * np.exp(-((wl - 540) / 30) ** 2)[None, :] * (t[:, None] >= 0)
    z = z + rng.normal(0, 0.05, z.shape)
    path = tmp_path / 'MAPbI3_ex400nm_50uJcm2_80K_HH_a_rather_long_name_for_the_top_bar.csv'
    np.savetxt(path, np.column_stack([t, z]), delimiter=',', header='Delay (ps),' + ','.join(map(str, wl)), comments='')
    w.s.add_entry(path, 'matrix', {}, '', {})
    w.s.set_current(0)
    w.resize(1180, 720); w.show()

    def wait():
        for _ in range(3):
            assert QThreadPool.globalInstance().waitForDone(60000)
            app.processEvents()
    w.wait = wait
    wait()
    yield w
    w.s.dirty = False; w.close(); w.deleteLater(); app.processEvents()


def test_peak_fit_skips_svd_like_kinetic_fit(win, tmp_path):
    s = win.s
    s.add_step('svd_denoise', k=1)
    win.wait()
    page = win.pages['fit']; page.mode.setValue('peaks'); win.show_page('fit'); win.wait()
    g = page.peak
    assert g.skip_svd.isChecked() and g.settings()['skip_svd'] is True
    raw, denoised = s.fit_dataset(True), s.processed()
    assert not np.allclose(raw.z, denoised.z)                     # the SVD step really changes the data
    assert np.array_equal(g.data().z, raw.z)
    g.run(); win.wait()
    assert g.current()
    expected = s.run_peaks(raw, g.settings()).values               # skip_svd is not passed on as a fit parameter
    assert g.result.values == pytest.approx(expected)
    # the figure task and the series batch use the same data choice
    g.add_figure()
    spec = s.project.figures[-1]
    assert spec['params']['skip_svd'] is True
    s.build_figure(spec, tmp_path)
    g.skip_svd.setChecked(False)
    assert g.current() and np.array_equal(g.data().z, denoised.z)
    assert g.result.values == pytest.approx(expected)
    g.add_figure()
    assert s.project.figures[-1]['params']['skip_svd'] is True
    g.run(); win.wait()
    assert g.current() and g.batch.cfg['skip_svd'] is False


def test_series_peaks_skip_svd(win):
    from trgui.session import Session
    s = win.s
    s.add_step('svd_denoise', k=1)
    e = s.entry
    settings = dict(n=1, baseline='constant', shape='gaussian', delay=5., rel_width=.05, bounds=[None, None],
                    initial={}, fixed=[], weights='none', wl_unit='nm', skip_svd=True)
    row = (0, 'k', str(e.path(s.project.base)), e, s.recipe(e))
    ((record, _),) = Session.calculate_series(('peaks', settings, [row]))
    assert 'error' not in record
    without = Session.run_peaks(s.fit_dataset(True), settings).values
    with_svd = Session.run_peaks(s.processed(), settings).values
    assert record['values'] == pytest.approx(without)
    assert record['values'] != pytest.approx(with_svd, rel=1e-9, abs=1e-12)


def test_fit_pages_share_table_layout(win):
    page = win.pages['fit']; win.show_page('fit'); win.wait()
    kin = [page.table.horizontalHeaderItem(i).text() for i in range(page.table.columnCount())]
    page.mode.setValue('peaks'); win.wait()
    g = page.peak
    peak = [g.table.horizontalHeaderItem(i).text() for i in range(g.table.columnCount())]
    assert kin[-1] == peak[-1] == '固定' and peak[1] == '初值' and peak[2] == '拟合值'
    assert g.table.verticalHeader().defaultSectionSize() == page.table.verticalHeader().defaultSectionSize() == 24
    assert not page.curve.getPlotItem().getAxis('bottom').style['showValues']
    assert page.resid.getPlotItem().getAxis('bottom').style['showValues']


def test_top_bar_elides_and_keeps_full_text(win):
    label = win.ds_label
    # Short text (name · grid), the full summary in the tooltip; shortened with … when space runs out.
    assert label.text().endswith(' · 9×81') and label.text().startswith('MAPbI3_ex400nm')
    assert label.toolTip().startswith(label.text().split(' · ')[0]) and '个延时' in label.toolTip()
    label.resize(160, label.height())
    shown = super(type(label), label).text()
    assert shown.endswith('…') and label.fontMetrics().horizontalAdvance(shown) <= label.width()


def test_single_round_hides_empty_axis_and_empty_chain_form(win):
    pre = win.pages['pre']
    win.s.add_step('select_rounds'); win.wait()
    win.show_page('pre'); pre.select_step('select_rounds'); win.wait()
    assert pre.r_plot.isHidden() and not pre.r_empty.isHidden() and '无需按轮次剔除' in pre.r_empty.text()
    # empty chain: no 'wavelength → energy' form appears
    for entry in list(win.s.recipe(win.s.entry).ordered()):
        pre.select_step(entry['step']); pre.remove(); win.wait()
    assert not win.s.recipe(win.s.entry).ordered()
    pre.refresh(); win.wait()
    assert pre.step is None and not pre.form.inputs


def test_explore_note_matches_energy_default(win):
    from trcore.steps import to_energy
    import inspect
    assert inspect.signature(to_energy).parameters['jacobian'].default is False
    ex = win.pages['explore']; win.show_page('explore'); win.wait()
    assert 'TRPL 会乘' not in ex.ev_note.text() and '默认不乘' in ex.ev_note.text()


def test_figure_table_widths_and_metadata_note(win, tmp_path):
    ex = win.pages['explore']; win.show_page('explore'); win.wait()
    ex.add_map(); win.resize(1440, 900); win.show_page('fig'); win.wait()
    fig = win.pages['fig']
    t = fig.table
    right = sum(t.columnWidth(c) for c in range(t.columnCount()))
    assert right <= t.viewport().width() + 1            # no column pushed out of view
    assert t.columnWidth(1) >= 60 and t.item(0, 1).toolTip()
    for c in (2, 3, 4):                                  # preset, size and state are never cut
        assert t.columnWidth(c) >= t.fontMetrics().horizontalAdvance(t.item(0, c).text())
    from trgui.pages.metadata import MetadataDialog
    rows = [dict(path=str(tmp_path / f'A_{k}K.csv'), meta={'sample': 'A', 'temperature_K': k}, notes=[], kind='TA')
            for k in (80, 120)]
    d = MetadataDialog(None, rows)
    assert '0 份未分组' in d.note.text() and d.note.objectName() == 'quiet'
    d.rows[0]['meta'].pop('temperature_K'); d.rows[1]['meta'].pop('temperature_K'); d.preview()
    assert d.note.objectName() == 'warn'
    d.reject()


def test_old_peak_results_with_svd_are_outdated(win, tmp_path):
    """Projects from before 1.0.2 saved peak settings without skip_svd; their numbers came from SVD data."""
    s = win.s
    page = win.pages['fit']; page.mode.setValue('peaks'); win.show_page('fit'); win.wait()
    g = page.peak; g.run(); win.wait(); g.add_figure()
    spec = s.project.figures[-1]
    old = {k: v for k, v in g.settings().items() if k != 'skip_svd'}
    e = s.entry
    s.store_series(('peaks', old, [(e, s.data_key(e, old))]),
                   [(dict(key=s.data_key(e, old), settings=old, values={}), None)])
    spec['params'].pop('skip_svd'); s.build_figure(spec, tmp_path); spec['params'].pop('skip_svd')
    spec['status'] = 'ok'; spec['generated_key'] = s.figure_key(spec)
    assert 'error' not in s.series_record(e, 'peaks') and s.figure_state(spec) == 'ok'   # no SVD step: still valid
    s.add_step('svd_denoise', k=1); win.wait()
    spec['generated_key'] = s.figure_key(spec)
    assert s.series_record(e, 'peaks')['error'].startswith('已过期')
    assert s.figure_state(spec) == 'stale'
    s.build_figure(spec, tmp_path)                       # regenerating records the new rule
    assert spec['params']['skip_svd'] is True
    spec['generated_key'] = s.figure_key(spec)
    assert s.figure_state(spec) == 'ok'
