"""Double-click entry for UltraSpecFlow (USF) (runs without a console window).

Start it with the project's own interpreter:  .venv\\Scripts\\pythonw.exe UltraSpecFlow.pyw [project.usf | project.trsproj | data files…]
The working directory is left as it is, so file dialogs open where the shortcut's "Start in" points.
Output and uncaught errors go to _out\\logs\\UltraSpecFlow YYYY-MM-DD.log; an uncaught error is also shown in a dialog.
"""
from __future__ import annotations

import datetime
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / '_out' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / f'UltraSpecFlow {datetime.date.today():%Y-%m-%d}.log'
_log = open(LOG_PATH, 'a', encoding='utf-8', buffering=1)
_log.write(f'\n=== 启动 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} · 工作目录 {Path.cwd()} ===\n')
sys.stdout = sys.stderr = _log                      # pythonw has no console: keep prints and Qt warnings


def _report(kind, value, tb):
    text = ''.join(traceback.format_exception(kind, value, tb))
    _log.write(text)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is not None:
            QMessageBox.critical(None, 'UltraSpecFlow 出错',
                                 f'{kind.__name__}: {value}\n\n详细信息已写入日志：\n{LOG_PATH}')
    except Exception:
        pass


sys.excepthook = _report

try:
    from trgui.app import main
except Exception:
    _report(*sys.exc_info())
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, f'UltraSpecFlow 无法启动，详细信息见日志：\n{LOG_PATH}', 'UltraSpecFlow', 0x10)
    sys.exit(1)

main()
