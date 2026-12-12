"""Windows setup supervisor and checked, windowless Qt entry point."""
import sys

if __name__ == '__main__' and (sys.version_info[:2] != (3, 14) or sys.maxsize < 2**32
                               or getattr(sys, '_is_gil_enabled', lambda: True)() is False):
    sys.exit(42)

import ctypes
import hashlib
import importlib
import importlib.metadata
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / '.venv'
PY = ENV / 'Scripts' / 'python.exe'
GUI = PY.with_name('pythonw.exe')
LOCK = ROOT / 'requirements.lock'
LOGS = ROOT / '_out' / 'logs'
MARK = LOGS.parent / 'runtime.sha256'
MODULES = {'PySide6-Essentials': 'PySide6.QtWidgets', 'scipy': 'scipy.optimize'}


def pins():
    return dict(line.split('==') for line in LOCK.read_text('utf-8').splitlines() if line)


def report(signal, value):
    tmp = signal.with_suffix('.tmp')
    tmp.write_text(value, encoding='ascii')
    tmp.replace(signal)


def checked_launch(signal):
    # Reuse imports in the actual GUI process. The parent owns the setup lock.
    if Path(sys.prefix).resolve() != ENV.resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError('项目环境路径不正确')
    for name, version in pins().items():
        try:
            if importlib.metadata.version(name) != version:
                raise RuntimeError(f'{name} 需要 {version}')
            module = importlib.import_module(MODULES.get(name, name))
            if not getattr(module, '__file__', None):
                raise ImportError(f'{name} 缺少入口文件')
            if name == 'PySide6-Essentials':
                from PySide6 import QtCore
                if not (Path(QtCore.__file__).parent / 'plugins/platforms/qwindows.dll').is_file():
                    raise ImportError('qwindows.dll')
        except Exception:
            report(signal, name)
            raise
    report(signal, 'ok')
    sys.argv = [str(ROOT / 'UltraSpecFlow.pyw')]
    runpy.run_path(sys.argv[0], run_name='__main__')


class Progress:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.win = w = tk.Tk()
        w.title('UltraSpecFlow · 准备运行环境')
        try:
            w.iconbitmap(default=str(ROOT/'trgui/assets/UltraSpecFlow.ico'))
        except tk.TclError:
            pass  # A missing icon should not prevent environment repair.
        w.resizable(False, False)
        w.protocol('WM_DELETE_WINDOW', w.iconify)
        w.geometry(f'+{max(0,w.winfo_screenwidth()//2-250)}+{max(0,w.winfo_screenheight()//2-105)}')
        self.title = tk.Label(w, font=('Microsoft YaHei UI', 13, 'bold'), fg='#15396b')
        self.title.pack(anchor='w', padx=24, pady=(20, 6))
        self.info = tk.Label(w, font=('Microsoft YaHei UI', 10), anchor='w')
        self.info.pack(fill='x', padx=24)
        self.bar = ttk.Progressbar(w, length=460, mode='indeterminate')
        self.bar.pack(padx=24, pady=14)
        self.note = tk.Label(w, fg='#45596e')
        self.note.pack(anchor='w', padx=24, pady=(0, 20))
        self.start = time.monotonic()
        self.step('准备安装')

    def step(self, text):
        self.title.config(text=text)
        self.installing = []
        self.cached = set()
        self.info.config(text='请稍候，正在处理本地文件…')
        self.reset()
        self.tick()

    def reset(self):
        self.bar.stop()
        self.bar.config(mode='indeterminate')
        self.bar.start(20)

    @staticmethod
    def installed_at(marker):
        try:
            return marker.stat().st_mtime_ns
        except OSError:
            return None

    def begin_command(self):
        # pip raw reports download bytes but no installation progress. INSTALLER
        # is written after unpacking each wheel. Ignore unchanged prior installs.
        site = ENV/'Lib/site-packages'
        self.installing = []
        self.markers = {}
        for name, version in pins().items():
            key = name.lower().replace('-', '_')
            marker = site/f'{key}-{version}.dist-info/INSTALLER'
            self.markers[key] = (marker, self.installed_at(marker))

    def show_installation(self):
        remaining = []
        for name in self.installing:
            marker, before = self.markers[name.lower().replace('-', '_')]
            current = self.installed_at(marker)
            if current is None or current == before:
                remaining.append(name)
        total = len(self.installing)
        done = total - len(remaining)
        self.bar.stop()
        self.bar.config(mode='determinate', maximum=total, value=done)
        detail = f'正在安装 {remaining[0]}' if remaining else '正在完成安装'
        cache = f' · 缓存命中 {len(self.cached)} 项' if self.cached else ''
        self.info.config(text=f'{detail}  ·  已写入 {done}/{total}{cache}')

    def tick(self, line=''):
        msg = line.strip()
        if msg.startswith(('Downloading ', 'Using cached ', 'Collecting ')):
            self.reset()
            token = msg.split()[2 if msg.startswith('Using') else 1].rsplit('/', 1)[-1]
            self.item = re.split(r'==|-\d', token, maxsplit=1)[0][:30]
            size = re.search(r'\(([^)]+[kMG]?B)\)', msg)
            cached = msg.startswith('Using')
            if cached and token.endswith('.whl'):
                self.cached.add(token)
            self.info.config(text=('读取缓存  ' if cached else '获取  ') +
                             self.item + ('  ' + size[1] if size else ''))
        elif msg.startswith('Installing collected packages:'):
            names = [name.strip() for name in msg.split(':', 1)[1].split(',')]
            self.title.config(text='正在安装依赖')
            if all(name.lower().replace('-', '_') in self.markers for name in names):
                self.installing = names
        elif m := re.fullmatch(r'Progress (\d+) of (\d+)', msg):
            done, total = map(int, m.groups())
            if total > 1024:
                self.bar.stop()
                self.bar.config(mode='determinate', maximum=total, value=done)
                self.info.config(text=f'{getattr(self,"item","下载")}   {done/1e6:.1f} / {total/1e6:.1f} MB')
        if self.installing:
            self.show_installation()
        self.note.config(text=f'已等待 {int(time.monotonic()-self.start)} 秒 · 请保持联网，完成后会自动打开软件。')
        self.win.update()


def install_command(args, progress, log):
    import queue
    import threading
    progress.begin_command()
    lines = queue.Queue()
    with subprocess.Popen([str(args[0]), '-I', '-B', '-X', 'utf8', '-u', *args[1:]], creationflags=subprocess.CREATE_NO_WINDOW,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding='utf-8', errors='replace') as proc:
        def read():
            try:
                for line in proc.stdout:
                    lines.put(line)
            finally:
                lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        while True:
            try:
                line = lines.get(timeout=.1)
            except queue.Empty:
                line = ''
            if line is None:
                break
            log.write(line)
            progress.tick(line)
        if proc.wait():
            raise RuntimeError('安装失败，请检查网络、磁盘空间、目录写入权限以及软件是否仍在运行。')


def launch(log, progress):
    if not GUI.exists() or not PY.exists() or not (ENV/'pyvenv.cfg').exists():
        return 'venv'
    with tempfile.TemporaryDirectory(dir=LOGS) as tmp:
        signal = Path(tmp)/'ready'
        proc = subprocess.Popen([GUI, '-I', '-B', '-X', 'utf8', __file__, '--run', signal], stdout=log, stderr=log)
        start = time.monotonic()
        while not signal.exists() and proc.poll() is None:
            if progress:
                progress.tick()
            if time.monotonic() - start > 120:
                proc.kill()
                proc.wait()
                raise RuntimeError('导入依赖超时，请检查磁盘和系统负载。')
            time.sleep(.05)
        if not signal.exists():
            return 'venv' if proc.returncode in (42, 103, 106, 107) else 'unknown'
        # The writer closes the file before entering Qt.
        status = signal.read_text('ascii')
        if status != 'ok':
            proc.wait()
        return status


def prepare(log):
    import msvcrt
    with (LOGS.parent/'setup.lock').open('a+b') as handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            notify('已有启动或安装任务，请等待它完成。')
            return
        if not LOCK.is_file():
            raise RuntimeError('缺少 requirements.lock，请完整解压软件。')
        if not (ROOT/'UltraSpecFlow.pyw').is_file():
            raise RuntimeError('缺少 UltraSpecFlow.pyw，请重新完整解压软件。')
        if ENV.is_symlink() or ENV.is_junction():
            raise RuntimeError('为保护外部环境，请使用软件目录内独立的 .venv。')
        digest = hashlib.sha256(LOCK.read_bytes()).hexdigest()
        previous = MARK.read_bytes().strip() if MARK.exists() else b''
        progress = None
        try:
            for attempt in range(2):
                try:
                    status = launch(log, progress)
                    if status != 'ok':
                        if progress is None:
                            progress = Progress()
                        if status == 'venv' or not (ENV/'Lib/site-packages/pip/__main__.py').is_file():
                            progress.step('正在创建本地 Python 环境')
                            install_command([sys.executable, '-m', 'venv', ENV], progress, log)
                        if not (ENV/'pyvenv.cfg').is_file() or not PY.is_file():
                            raise RuntimeError('虚拟环境不完整，请检查 Python 安装。')
                        progress.step('正在检查并下载依赖')
                        base = [PY, '-m', 'pip', '--require-virtualenv', '--isolated', '--disable-pip-version-check',
                                'install', '--only-binary=:all:', '--progress-bar', 'raw',
                                '--retries', '1', '--timeout', '30', '--no-deps']
                        # Keep healthy packages. A missing file can leave intact dist-info.
                        if status in pins():
                            install_command([*base, '--force-reinstall', f'{status}=={pins()[status]}'], progress, log)
                        force = ['--force-reinstall'] if status == 'unknown' else []
                        install_command([*base, *force, '-r', LOCK], progress, log)
                        progress.step('正在验证组件并打开软件')
                        if launch(log, progress) != 'ok':
                            raise RuntimeError('组件验证失败，请检查 Python 或已下载的安装包。')
                    print('环境验证通过', digest, '已复用' if previous == digest.encode() else '已确认版本', file=log)
                    if previous != digest.encode():
                        MARK.write_text(digest, encoding='ascii')
                    return
                except Exception:
                    traceback.print_exc(file=log)
                    if attempt:
                        raise
                    if progress:
                        progress.step('首次尝试失败，正在重试一次')
                        for _ in range(10):
                            progress.tick()
                            time.sleep(.1)
        finally:
            if progress:
                progress.win.destroy()


def notify(message):
    ctypes.windll.user32.MessageBoxW(None, message, 'UltraSpecFlow · 启动提示', 0x30)


def main():
    path = LOGS / 'setup.log'
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8', buffering=1) as log:
            print(time.strftime('%Y-%m-%d %H:%M:%S'), sys.version, file=log)
            prepare(log)
    except Exception as exc:
        reason = str(exc) if isinstance(exc, RuntimeError) else '请检查文件夹写入权限及 Python 3.14 安装（含 Tcl/Tk）。'
        notify(f'{reason}\n\n日志位置：{path}\n解决问题后请重新双击启动。')
        return 43  # Start.vbs: already notified. Exit 1 may be an unhandled Python error.


if __name__ == '__main__':
    if sys.argv[1:2] == ['--run']:
        checked_launch(Path(sys.argv[2]))
    else:
        sys.exit(main())
