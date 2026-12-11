"""What every page has: a centre area, a right-hand panel and a refresh() that rebuilds both from the session."""
from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget, QStackedLayout

from ..widgets import Panel, label


class Page:
    title = ''
    needs_data = True

    def __init__(self, session, window):
        self.s, self.win = session, window
        self.center = QWidget(); self.center.setObjectName('canvas')
        self.panel = Panel()
        self.stale = True

    def refresh(self):
        """Rebuild from the session. Called when the page is shown and something it reads has changed."""

    def empty(self, text='还没有数据。先在“导入”页添加文件。'):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addStretch(1); lab = label(text, 'quiet'); lay.addWidget(lab); lay.addStretch(1)
        return w


class Switch(QWidget):
    """A centre area that shows either its content or a placeholder (no data yet)."""

    def __init__(self, content: QWidget, placeholder: QWidget):
        super().__init__()
        self.stack = QStackedLayout(self)
        self.stack.addWidget(content); self.stack.addWidget(placeholder)

    def show_content(self, on: bool):
        self.stack.setCurrentIndex(0 if on else 1)
