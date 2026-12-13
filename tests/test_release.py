from pathlib import Path

from trcore import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_documented_version():
    assert f'当前版本 **{__version__}**' in (ROOT/'README.md').read_text(encoding='utf-8')
    assert (ROOT/'CHANGELOG.md').read_text(encoding='utf-8').splitlines()[2].startswith(f'## {__version__}（')


def test_application_icon():
    from trgui.app import make_app
    app = make_app([])
    icon = app.windowIcon()
    assert {16, 32, 48, 256} <= {s.width() for s in icon.availableSizes()}
    for n in (16, 32, 48, 256):
        assert not icon.pixmap(n, n).isNull()


def test_legends_persist_without_touching_user_settings(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    from trgui.pages import explore

    app = make_app()
    path = str(tmp_path/'explore.ini')
    class Settings(QSettings):
        def __init__(self, *_):
            super().__init__(path, QSettings.IniFormat)
    monkeypatch.setattr(explore, 'QSettings', Settings)
    data = tmp_path/'s.csv'
    data.write_text('Delay (ps),500,550,600\n-1,1,2,3\n0,2,3,4\n1,3,4,5\n10,2,4,8\n')
    for size, initial in [((1440,900), True), ((1180,720), False)]:
        w = MainWindow()
        w.resize(*size)
        w.s.add_entry(data, 'matrix', {}, '', {})
        w.s.set_current(0)
        w.show()
        w.show_page('explore')
        app.processEvents()
        e = w.pages['explore']
        w.s.entry.pins.clear()
        for i in range(8):
            w.s.pin('wl', 510+i)
            w.s.pin('t', i)
        app.processEvents()
        for legend in (e.kin_pins, e.spec_pins):
            assert legend.isVisible() == initial
        if initial:
            e.legend_button.click()
        e.redraw_curves()
        app.processEvents()
        assert e.kin_pins.isHidden() and e.spec_pins.isHidden()
        assert len(e.map.pin_lines) == 16
        e.legend_settings.sync()
        if not initial:
            e.legend_button.click()
            app.processEvents()
            for legend in (e.kin_pins, e.spec_pins):
                assert legend.isVisible() and legend.horizontalScrollBar().maximum() > 0
        w.s.dirty = False
        w.close()
        w.deleteLater()
        app.processEvents()


def test_series_recommendations_match_figure_job(tmp_path):
    from trcore.export import recommended_preset, series_trend
    job = series_trend([(1, 1), (2, -1)], tmp_path, 'power', 'A1', 'mOD')
    for kind in ('TA', 'TRPL'):
        assert recommended_preset('series', kind) == job.preset == 'series_trend'
