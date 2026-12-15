"""Drain Qt deferred deletes even in tests without an application event loop."""
import sys
import gc
import pytest


@pytest.fixture(autouse=True, scope='session')
def isolated_settings(tmp_path_factory):
    """Keep tests off the user's own preferences (e.g. legends hidden in Explore) and leave them untouched:
    every QSettings, native or ini, goes to a fresh folder for the session."""
    from PySide6.QtCore import QSettings
    folder = str(tmp_path_factory.mktemp('settings'))
    QSettings.setDefaultFormat(QSettings.IniFormat)
    for scope in (QSettings.UserScope, QSettings.SystemScope):
        QSettings.setPath(QSettings.IniFormat, scope, folder)
    yield


@pytest.fixture(autouse=True)
def release_test_windows():
    yield
    if 'PySide6.QtWidgets' not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        return
    for window in app.topLevelWidgets():
        if type(window).__name__ == 'MainWindow' and not window.isVisible():
            window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    if 'pyqtgraph' in sys.modules:
        import pyqtgraph as pg
        from shiboken6 import isValid
        for view in list(pg.ViewBox.AllViews):
            if not isValid(view):
                view.unregister()
        gc.collect()
