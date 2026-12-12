import csv
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from PySide6.QtCore import QThreadPool

from trcore.series import DEFAULT_PATTERN, convert, group_entries, parse_name, suggested
from trcore.project import Entry
from trcore.export import series_trend
from trgui.session import Session


def test_scientific_units_and_ambiguity():
    meta, notes = parse_name('MAPbI3_TRPL_ex400nm_500μW_300K_HH_Rep02_20261212_Air_1MHz_Spot80um_Annealed.h5')
    assert meta == dict(sample='MAPbI3', excitation_nm=400, power_mW=.5, temperature_K=300,
                        polarization='HH', rep='02', date='2026-12-12', environment='Air', rate_kHz=1000,
                        spot_um=80, tags='Annealed')
    assert not notes
    assert parse_name('S-01_2026-12-12_405nm_10mW.h5')[0]['sample'] == 'S-01'
    assert parse_name('S-01_2026-12-12_405nm_10mW.h5')[0]['date'] == '2026-12-12'
    assert parse_name('S_1MW.h5')[0].get('power_mW') is None
    meta, _ = parse_name('S1 0p5mW perp.h5')
    assert meta['polarization'] == '⊥' and meta['power_mW'] == .5
    meta, _ = parse_name('B_10uJ_20µJcm2_-20°C_Par_Run07.csv')
    assert meta['energy_uJ'] == 10 and meta['fluence_uJcm2'] == 20
    assert meta['temperature_K'] == 253.15 and meta['run'] == '07'
    meta, note = parse_name('Film_400nm_700nm_2mW_3mW.csv')
    assert 'excitation_nm' not in meta and 'power_mW' not in meta and len(note) >= 2
    assert parse_name('TA_001.csv')[0] == {'run': '001'}
    assert parse_name('S_1uJ.csv')[0].get('fluence_uJcm2') is None
    meta, notes = parse_name('TA 通量系列/Film_TA_10uJ.csv')
    assert meta['energy_uJ'] == 10 and notes  # directory names have no physical meaning
    for bad in ['nan', 'inf', '-2', '1e500']:
        with pytest.raises(ValueError):
            convert('power_mW', bad)


def test_user_template():
    meta, _ = parse_name('S_03_405nm_0.5mW_295K_HV_Rep10.csv', DEFAULT_PATTERN)
    assert meta['sample'] == 'S_03' and meta['rep'] == '10' and meta['polarization'] == 'HV'
    meta, _ = parse_name('S-7_500uW_25°C.csv', '{样品}_{功率}uW_{温度}°C')
    assert meta['temperature_K'] == 298.15 and meta['power_mW'] == .5
    for pattern in ['{未知}', '{功率}_{功率}', '{功率}K', DEFAULT_PATTERN]:
        with pytest.raises(ValueError):
            parse_name('500K.csv', pattern)


def test_conservative_views_and_replicates():
    entries = [Entry('s', 'matrix', meta=dict(sample='S', temperature_K=t, power_mW=p, rep=n), series='power')
               for n, (t, p) in enumerate([(80, 10), (80, 2), (80, 2), (200, 2)], 1)]
    assert suggested([('TA', e.meta) for e in entries]) == [''] * 4
    first, second = group_entries(entries)
    assert first[2] == [(1, 2), (2, 2), (0, 10)] and second[2] == [(3, 2)]
    assert list(group_entries(entries, 'temperature'))[1][2] == [(1, 80), (2, 80), (3, 200)]
    assert all(e.series == 'power' for e in entries)
    entries[1].meta['sample'] = 'Z'
    assert len(list(group_entries(entries))) == 3
    assert suggested([('TA', e.meta) for e in entries[:3]]) == ['power', '', 'power']
    for e, pol in zip(entries, ('HH','HV','HH','VV')):
        e.meta['polarization'] = pol
    assert list(group_entries(entries, 'polarization'))[0][2] == [(0, 'HH')]


def sources(tmp_path):
    wl = np.linspace(450, 650, 61)
    for temp in (300, 80):
        path = tmp_path / f'A_{temp}K_ex400nm_HH.csv'
        y = np.exp(-((wl-500-temp/20)/20)**2)
        np.savetxt(path, np.column_stack(([-1,0,1], [y*0, y, y*.7])), delimiter=',',
                   header='Delay (ps),'+','.join(map(str,wl)), comments='')
        yield path


def test_batch_failure_isolated_and_stale_blocked(tmp_path):
    s = Session()
    files = list(sources(tmp_path))
    for f in files:
        s.add_entry(f, 'matrix', {}, '', parse_name(f)[0])
    settings = dict(delay=1, wl_unit='nm')
    plan = s.series_plan([0,1], 'peaks', settings)
    good = s.calculate_series(plan)
    assert good[0][0]['values']['center1'] == pytest.approx(515)
    s.entries[0].meta['power_mW'] = 1
    with pytest.raises(ValueError):
        s.store_series(plan, good)
    assert not any(e.analysis for e in s.entries)
    files[0].write_text('changed')
    plan = s.series_plan([0,1], 'peaks', settings)
    partial = s.calculate_series(plan)
    s.store_series(plan, partial)
    assert 'error' in s.series_record(s.entries[0], 'peaks')
    assert s.series_record(s.entries[1], 'peaks')['values']['center1'] == pytest.approx(504)
    s.entries[1].meta['power_mW'] = 2
    assert '过期' in s.series_record(s.entries[1], 'peaks')['error']


def test_gui_metadata_series_roundtrip(tmp_path):
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from trgui.pages.metadata import MetadataDialog
    app = make_app([])
    win = MainWindow()
    s = win.s

    def wait():
        for _ in range(4):
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()
    try:
        p = win.pages['import']
        files = list(sources(tmp_path))
        p.add_files(files + files)
        wait()
        assert len(p.rows) == 2
        d = MetadataDialog(p.center, p.with_kind(p.queue_rows()))
        d.field.setCurrentIndex(d.field.findData('sample'))
        d.value.setText('new')
        d.apply_selection()
        assert all(r['meta']['sample'] == 'new' for r in d.rows)
        d.reject()
        assert all(r['meta']['sample'] == 'A' for r in p.rows)
        p.excitation.setText('515')
        p.do_import()
        wait()
        assert all(e.meta['excitation_nm'] == 400 for e in s.entries)
        assert [e.series_value for e in s.entries] == [300,80]
        s.record_peaks(dict(delay=1., wl_unit='nm'), s.run_peaks(s.processed(), dict(delay=1., wl_unit='nm')))
        original = s.entry.analysis['peaks']
        a = win.pages['ana']
        a.sub.setValue('series')
        win.show_page('ana')
        wait()
        g = a.series
        g.mode.setCurrentIndex(1)
        g.run()
        wait()
        assert s.entries[0].analysis['peaks'] == original
        import pyqtgraph as pg
        assert [x for x,y in g.points] == [80,300]
        assert g.uncertainty.currentData() == 'stderr'
        assert len(g.errors) == 2 and all(e is not None for e in g.errors)
        assert any(isinstance(i, pg.ErrorBarItem) for i in g.plot.getPlotItem().items)
        g.uncertainty.setCurrentIndex(2)
        assert not any(isinstance(i, pg.ErrorBarItem) for i in g.plot.getPlotItem().items)
        g.uncertainty.setCurrentIndex(0)
        assert [y for x,y in g.points] == pytest.approx([504,515])
        job = series_trend(g.points, tmp_path, 'temperature', 'center1', 'nm')
        assert job.options['xtitle'] == 'Temperature (K)'
        g.write_csv(tmp_path/'result.csv')
        with (tmp_path/'result.csv').open(encoding='utf-8-sig') as file:
            header, first, last = csv.reader(file)
        assert 'center1_SE' in header and float(first[1]) == 80
        assert 'center1_round_SE' in header and first[header.index('_SE 类型')] == '局部标准误'
        assert float(first[header.index('center1_SE')]) == pytest.approx(g.errors[0])
        s.save_project(tmp_path/'test.trsproj')
        s.open_project(tmp_path/'test.trsproj')
        wait()
        assert s.entries[0].series == 'temperature' and len(g.points) == 2
        g.axis.setCurrentIndex(g.axis.findData('polarization'))
        assert s.entry.series == 'temperature' and len(s.entries) == 2
        assert not g.origin_btn.isEnabled()
        files[0].write_text('external change')
        with pytest.raises(ValueError, match='刷新'):
            g.write_csv(tmp_path/'stale.csv')
        assert not (tmp_path/'stale.csv').exists()
    finally:
        s.dirty = False
        win.close()
        win.deleteLater()
        wait()


def test_independent_wavelengths_and_disabled_recognition(tmp_path):
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    app = make_app([])
    win = MainWindow()
    p = win.pages['import']
    paths = []
    for nm in (400,515,600):
        f = tmp_path / f'S_Exc{nm}nm_20mW.csv'
        f.write_text('Delay (ps),500,600\n0,1,1\n1,2,2\n')
        paths.append(f)
    p.add_files(paths[:2])
    p.recognize.setChecked(False)
    p.add_files(paths[2:])
    assert [r['meta'].get('excitation_nm') for r in p.rows] == [400,515,None]
    assert not p.excitation.text()
    assert QThreadPool.globalInstance().waitForDone(30000)
    app.processEvents()
    win.close()
    win.deleteLater()
    app.processEvents()


@pytest.mark.parametrize('mode', ['fluence', 'energy'])
def test_uJ_explicit_dimensions_and_folder_independence(mode):
    for name in ['20uJcm-2', '20 µJ cm⁻²', '20μJ cm^-2', '20uJcm2', 'fluence_20uJ', '通量20µJ']:
        meta, _ = parse_name('S_' + name + '.csv', bare_uj=mode)
        assert meta == {'sample': 'S', 'fluence_uJcm2': 20}
    for path in ['通量系列/S_20uJ.csv', 'X/S_20µJ.csv', 'S_20 μJ.csv']:
        m, notes = parse_name(path, bare_uj=mode)
        key = 'energy_uJ' if mode == 'energy' else 'fluence_uJcm2'
        assert m == {'sample':'S', key:20} and '导入设置' in notes[0]
    assert parse_name('A_2mJ.csv', bare_uj=mode)[0]['energy_uJ'] == 2000


def test_queue_reading_preference_and_saved_entries(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from trgui.pages import metadata
    app = make_app([])
    pref = QSettings(str(tmp_path/'prefs.ini'), QSettings.IniFormat)
    monkeypatch.setattr(metadata, 'filename_prefs', lambda: pref)
    monkeypatch.setattr('trgui.pages.importer.filename_prefs', lambda: pref)
    w = MainWindow()
    p = w.pages['import']
    def wait():
        for _ in range(4):
            assert QThreadPool.globalInstance().waitForDone(30000)
            app.processEvents()
    try:
        paths = []
        folder = tmp_path/'Kerr 通量系列'
        folder.mkdir()
        for value in (5,10,20,50,100):
            f = folder/f'S_{value}uJ.csv'
            f.write_text('Delay (ps),500,600\n-1,0,0\n0,1,1\n1,2,2\n')
            paths.append(f)
        p.add_files(paths)
        wait()
        assert p.bare.currentData() == 'energy'
        assert metadata.resolve(p.with_kind(p.queue_rows()), 'auto') == ['energy']*5
        def col(title):
            return [p.table.horizontalHeaderItem(i).text() for i in range(p.table.columnCount())].index(title)
        assert '温度 (K)' not in [p.table.horizontalHeaderItem(i).text() for i in range(p.table.columnCount())]
        p.rows[1]['meta']['temperature_K'] = 295.     # one file with a temperature shows the column
        p.fill_table()
        p.table.item(0, col('温度 (K)')).setText('290')
        p.bare.setCurrentIndex(1)
        assert p.rows[0]['meta']['temperature_K'] == 290
        p.table.item(0, col('温度 (K)')).setText('')
        p.rows[1]['meta'].pop('temperature_K')
        assert [p.table.item(i, col('通量 (µJ cm⁻²)')).text() for i in range(5)] == ['5','10','20','50','100']
        assert '按通量' in p.rows[0]['notes'][0] and metadata.bare_mode() == 'fluence'
        assert metadata.resolve(p.with_kind(p.queue_rows()), 'auto') == ['fluence']*5
        p.do_import()
        wait()
        p.bare.setCurrentIndex(0)
        assert len(w.s.entries) == 5
        assert all(e.series == 'fluence' for e in w.s.entries)
        assert [e.series_value for e in w.s.entries] == [5,10,20,50,100]
        w.s.save_project(tmp_path/'old.trsproj')
        w.s.open_project(tmp_path/'old.trsproj')
        assert w.s.entries[0].meta['fluence_uJcm2'] == 5
    finally:
        w.s.dirty = False
        w.close()
        w.deleteLater()
        wait()


def test_candidate_review_never_guesses_or_overwrites():
    from trgui.app import make_app
    from trgui.pages.metadata import MetadataDialog
    app = make_app([])
    rows = []
    for path in ('TA_600nm_probe.csv', 'PL_604nm_10mW.h5', 'A_ex400nm_600nm.csv', 'A_400nm_600nm.csv'):
        meta, notes = parse_name(path)
        assert any('候选' in msg for msg in notes)
        rows.append(dict(path=path, meta=meta, notes=notes, kind='TA'))
    assert [r['meta'].get('excitation_nm') for r in rows] == [None,None,400,None]
    d = MetadataDialog(None, rows)
    assert '600' in d.table.item(0, 2).text()
    d.confirm_nm.click()
    assert [r['meta'].get('excitation_nm') for r in d.rows] == [600,604,400,None]
    d.reject()
    assert 'excitation_nm' not in rows[0]['meta']
    for prefix in ('ex', 'exc', 'pump', '激发'):
        assert parse_name('S_'+prefix+'_400nm.csv')[0]['excitation_nm'] == 400
    assert parse_name('S_515nm.csv', '{样品}_{激发波长}nm')[0]['excitation_nm'] == 515
    d.deleteLater()
    app.processEvents()


@pytest.mark.parametrize('name,title', [('center1', 'Peak 1 center'), ('tau2', r'\g(t)\-(2)'),
                                        ('amp3', 'Peak 3 height'), ('fwhm4', 'Peak 4 FWHM'),
                                        ('area1', 'Peak 1 area'), ('A2',r'\i(A)\-(2)')])
def test_origin_parameter_labels(name, title):
    from trcore.export import _trend_label
    assert _trend_label(name) == title


def test_error_export_with_missing_duplicate_and_negative_signal(tmp_path):
    points = [(1,-2), (1,3), (2,1)]
    for kind, title in [('stderr','Y_local_SE'), ('round_se','Y_round_SE')]:
        job = series_trend(points, tmp_path, 'power', 'A1', 'mOD',
                           errors=[.4,None,.8], error_kind=kind)
        assert job.files[0].read_text().splitlines()[0] == 'X,Y,' + title
        table = np.loadtxt(job.files[0], delimiter=',', skiprows=1)
        np.testing.assert_array_equal(table[:,:2], points)
        np.testing.assert_allclose(table[:,2], [.4, np.nan, .8])
    for errors in (None, [None]*3):
        job = series_trend(points, tmp_path, 'power', 'A1', 'mOD', errors=errors)
        assert job.files[0].read_text().splitlines()[0] == 'X,Y'
    for errors in ([1], [1,2,-1], [1,float('inf'),2]):
        with pytest.raises(ValueError):
            series_trend(points, tmp_path, 'power', 'A1', 'mOD', errors=errors)


def test_errors_never_mix_local_and_between_rounds():
    from trgui.pages.series import standard_error
    row = dict(stderr={'tau1':.1, 'tau2':float('nan')}, round_se={'tau1':.2, 'tau2':.3})
    assert standard_error(row, 'tau1', 'stderr') == .1
    assert standard_error(row, 'tau1', 'round_se') == .2
    assert standard_error(row, 'tau2', 'stderr') is None
    assert standard_error(row, 'tau2', 'round_se') == .3
    assert standard_error(row, 'fixed', 'stderr') is None
