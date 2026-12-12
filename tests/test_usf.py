import json
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog

from trcore.export import Plotting
from trgui.app import make_app, project_argument
from trgui.mainwindow import MainWindow
from trgui.pages.metadata import migrate_filename_prefs


def test_file_menu_and_legacy_save(tmp_path, monkeypatch):
    app = make_app([])
    win = MainWindow()
    try:
        assert app.applicationName() == 'UltraSpecFlow'
        assert app.applicationVersion() in win.about_dialog().text()
        assert win.s.figures_out_dir().name == 'UltraSpecFlow 出图'
        calls = []
        def select(_, title, default, filters):
            calls.append((default, filters))
            return str(tmp_path / ('new' if len(calls) == 1 else 'copy.usf')), filters
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', select)
        assert win.save_project()
        assert win.s.project.path == tmp_path/'new.usf'
        legacy = tmp_path/'original.trsproj'
        legacy.write_bytes((tmp_path/'new.usf').read_bytes())
        initial = json.loads(legacy.read_text(encoding='utf-8'))
        win.load_project(str(legacy))
        assert win.s.project.path == legacy
        win.s.project.templates['custom'] = {'entries':[]}
        assert win.save_project()
        assert not (tmp_path/'original.usf').exists()
        updated = json.loads(legacy.read_text(encoding='utf-8'))
        assert 'custom' in updated['templates'] and initial.keys() == updated.keys()
        assert win.save_as()
        assert all(Path(path).suffix == '.usf' for path, _ in calls)
        assert json.loads((tmp_path/'copy.usf').read_text(encoding='utf-8')) == updated
        win.load_project(str(tmp_path/'copy.usf'))
        assert 'custom' in win.s.project.templates
    finally:
        win.s.dirty = False
        win.close()
        win.deleteLater()
        app.processEvents()


def test_project_arguments():
    for path in ('sample.usf', 'S.USF', 'old.trsproj', 'OLD.TRSPROJ'):
        assert project_argument(['scan.h5',path]) == path
    assert project_argument(['abc.csv','x.usf.csv']) is None


def test_preferences_migrate_once(tmp_path):
    old, new = [QSettings(str(tmp_path / name), QSettings.IniFormat) for name in ('old.ini','new.ini')]
    old.setValue('patterns', json.dumps({'旧':'{样品}', '共享':'old'}))
    new.setValue('patterns', json.dumps({'新':'new', '共享':'current'}))
    old.setValue('bare_uj', 'fluence')
    migrate_filename_prefs(old, new)
    assert json.loads(new.value('patterns')) == {'旧':'{样品}', '共享':'current', '新':'new'}
    assert new.value('bare_uj') == 'fluence'
    new.setValue('bare_uj', 'energy')
    migrate_filename_prefs(old, new)
    assert new.value('bare_uj') == 'energy' and old.value('bare_uj') == 'fluence'


def test_environment_aliases(monkeypatch):
    for suffix in ('NATURESTYLE','ORIGIN_PYTHON'):
        monkeypatch.delenv('USF_'+suffix, raising=False)
        monkeypatch.setenv('TRSTUDIO_'+suffix, 'legacy')
    assert Plotting.from_env() == Plotting(Path('legacy'), Path('legacy'))
    for suffix in ('NATURESTYLE','ORIGIN_PYTHON'):
        monkeypatch.setenv('USF_'+suffix, 'new')
    assert Plotting.from_env() == Plotting(Path('new'), Path('new'))
