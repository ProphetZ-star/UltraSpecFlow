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


def test_cache_and_install_progress(tmp_path, monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr(startup, 'ENV', tmp_path)
    monkeypatch.setattr(startup, 'pins', lambda: {'numpy': '2.5.5', 'PySide6-Essentials': '6.12.1'})
    marker = tmp_path/'Lib/site-packages/numpy-2.5.5.dist-info/INSTALLER'
    marker.parent.mkdir(parents=True)
    marker.write_text('pip')
    ui = startup.Progress.__new__(startup.Progress)
    ui.win, ui.bar, ui.title, ui.info, ui.note = (Mock() for _ in range(5))
    ui.start = startup.time.monotonic()
    ui.step('正在检查并下载依赖')
    ui.begin_command()
    ui.tick('Collecting numpy==2.5.5 (from -r requirements.lock (line 1))')
    assert 'numpy' in ui.info.config.call_args.kwargs['text']
    ui.tick('Using cached numpy-2.5.5-cp314-win_amd64.whl.metadata (6.6 kB)')
    ui.tick('Using cached numpy-2.5.5-cp314-win_amd64.whl (12.7 MB)')
    assert '读取缓存' in ui.info.config.call_args.kwargs['text']
    ui.tick('Installing collected packages: numpy, PySide6-Essentials')
    assert '0/2' in ui.info.config.call_args.kwargs['text']
    import os
    os.utime(marker, (100, 100))
    ui.tick()
    assert 'PySide6-Essentials' in ui.info.config.call_args.kwargs['text']
    assert '缓存命中 1 项' in ui.info.config.call_args.kwargs['text']
    ui.bar.config.assert_called_with(mode='determinate', maximum=2, value=1)
    ui.step('正在验证组件并打开软件')
    assert not ui.installing and not ui.cached
    ui.tick('Downloading scipy-1.18.1-cp314.whl (37.4 MB)')
    ui.tick('Progress 1000000 of 37400000')
    assert '1.0 / 37.4 MB' in ui.info.config.call_args.kwargs['text']


@pytest.mark.skipif(startup.sys.platform != 'win32', reason='Windows Script Host')
@pytest.mark.parametrize('code,expected,message', [
    (0, 0, ''), (43, 1, ''), (42, 1, '未找到 64 位 Python'),
    (1, 1, '退出码 1'), (17, 1, '退出码 17'),
])
def test_launcher_exit_codes(tmp_path, code, expected, message):
    import subprocess
    # Exercise the actual dispatch without opening dialogs or starting Python.
    script = (startup.ROOT/'Start.vbs').read_text('utf-16')
    (tmp_path/'tools').mkdir()
    (tmp_path/'tools/startup.py').touch()
    script = script.replace('If Not fs.FileExists(exe) Then Exit Sub', '')
    script = script.replace(next(line for line in script.splitlines() if 'code = sh.Run(' in line),
                            f'    code = {code}')
    # Use one synthetic candidate, independent of registry and machine PATH.
    script = (script[:script.index('For Each hive')] + 'TryPython "candidate"\n'
              + script[script.index('If Len(runError)'):])
    script = script.replace('MsgBox ', 'Capture ')
    script += r"""
Sub Capture(message, kind, title)
    Dim output
    Set output = fs.CreateTextFile(root & "\message.txt", True, True)
    output.Write message
    output.Close
End Sub
"""
    file = tmp_path/'Start.vbs'
    file.write_bytes(script.encode('utf-16'))
    result = subprocess.run(['cscript.exe', '//Nologo', str(file)],
                            capture_output=True, timeout=10)
    output = tmp_path/'message.txt'
    text = output.read_text('utf-16') if output.exists() else ''
    assert not result.stderr
    assert result.returncode == expected
    assert message in text if message else not text
    if code in (1, 17):
        assert 'setup.log' in text and '未找到' not in text
