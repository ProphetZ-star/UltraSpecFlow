"""Start the window:  .venv\\Scripts\\python.exe -m trgui [project.trsproj | data files…]"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from . import style


def make_app(argv=None) -> QApplication:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName('TR Studio')
    app.setFont(QFont(style.FONT, 9))
    app.setStyleSheet(style.QSS)
    return app


def main():
    app = make_app()
    from .mainwindow import MainWindow
    win = MainWindow()
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    projects = [a for a in args if a.lower().endswith('.trsproj')]
    if projects:
        win.load_project(projects[0])
    elif args:
        win.pages['import'].add_files([str(Path(a)) for a in args])
    win.show()
    sys.exit(app.exec())
