import hashlib
from pathlib import Path

import pytest

from tools import startup


def test_runtime_lock():
    pins = startup.pins()
    assert set(pins) == {'numpy', 'scipy', 'h5py', 'PySide6-Essentials',
                         'shiboken6', 'pyqtgraph', 'colorama'}
    for name, version in pins.items():
        assert startup.importlib.metadata.version(name) == version
    assert (startup.ROOT/'requirements.txt').read_text().splitlines()[0] == '-r requirements.lock'


@pytest.mark.skipif(startup.sys.platform != 'win32', reason='Windows setup lock')
@pytest.mark.parametrize('bad', [False, True])
def test_setup_retry_and_fingerprint(tmp_path, monkeypatch, bad):
    import io
    calls = []
    mark = tmp_path/'fingerprint'
    monkeypatch.setattr(startup, 'MARK', mark)
    monkeypatch.setattr(startup, 'LOGS', tmp_path/'logs')
    monkeypatch.setattr(startup, 'PY', Path(startup.sys.executable))
    monkeypatch.setattr(startup, 'ENV', tmp_path)
    (tmp_path/'pyvenv.cfg').touch()
    pip = tmp_path/'Lib/site-packages/pip/__main__.py'
    pip.parent.mkdir(parents=True)
    pip.touch()
    class Window:
        def __init__(self):
            self.win = self
        def step(self, text):
            pass
        def tick(self):
            pass
        def destroy(self):
            pass
    monkeypatch.setattr(startup, 'Progress', Window)
    def install(args, *rest):
        calls.append(args)
        raise RuntimeError('模拟离线')
    monkeypatch.setattr(startup, 'install_command', install)
    monkeypatch.setattr(startup, 'launch', lambda *_: 'numpy' if bad else 'ok')
    if bad:
        with pytest.raises(RuntimeError, match='模拟离线'):
            startup.prepare(io.StringIO())
        assert len(calls) == 2 and not mark.exists()
    else:
        startup.prepare(io.StringIO())
        startup.prepare(io.StringIO())
        assert not calls
        assert mark.read_text() == hashlib.sha256(startup.LOCK.read_bytes()).hexdigest()


def test_no_plot_tools(monkeypatch, tmp_path):
    from trgui.app import make_app
    from trgui.mainwindow import MainWindow
    monkeypatch.setenv('USF_NATURESTYLE', str(tmp_path/'missing'))
    monkeypatch.setenv('USF_ORIGIN_PYTHON', str(tmp_path/'missing.exe'))
    app = make_app([])
    win = MainWindow()
    try:
        win.show_page('fig')
        app.processEvents()
        page = win.pages['fig']
        assert '只导出 CSV' in page.env.text()
        assert not page.go.isEnabled() and not page.go_sel.isEnabled()
    finally:
        win.close()
