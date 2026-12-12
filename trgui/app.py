"""Start the window:  .venv\\Scripts\\python.exe -m trgui [project.usf | project.trsproj | data files…]"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from trcore import __version__
from . import style


def project_argument(args):
    return next((a for a in args if a.lower().endswith(('.usf', '.trsproj'))), None)


def make_app(argv=None) -> QApplication:
    if sys.platform == 'win32' and QApplication.instance() is None:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('UltraSpecFlow.Desktop')
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).parent / 'assets' / 'UltraSpecFlow.ico')))
    app.setApplicationName('UltraSpecFlow')
    app.setApplicationVersion(__version__)
    app.setFont(QFont(style.FONT, 9))
    app.setStyleSheet(style.QSS)
    return app


def main():
    app = make_app()
    from .mainwindow import MainWindow
    from .pages.metadata import migrate_filename_prefs
    migrate_filename_prefs()
    win = MainWindow()
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    project = project_argument(args)
    if project:
        win.load_project(project)
    elif args:
        win.pages['import'].add_files([str(Path(a)) for a in args])
    win.show()
    sys.exit(app.exec())
