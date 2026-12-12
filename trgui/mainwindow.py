"""Main window: top bar (pages, template in use), sidebar, centre and right panel of the page in view."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSplitter, QToolButton, QStackedWidget, QVBoxLayout, QWidget)

from trcore import __version__
from . import style
from .session import Session
from .sidebar import Sidebar
from .widgets import ElidedLabel, label, dataset_summary

PAGES = [('import', '导入'), ('pre', '预处理'), ('explore', '探索'), ('fit', '拟合'), ('ana', '分析'), ('fig', '出图')]


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None):
        super().__init__()
        self.s = session or Session()
        self.resize(1440, 900)
        self.setMinimumSize(1180, 720)

        from .pages.importer import ImportPage
        from .pages.pre import PrePage
        from .pages.explore import ExplorePage
        from .pages.fit import FitPage
        from .pages.analysis import AnalysisPage
        from .pages.figures import FiguresPage
        classes = dict(import_=ImportPage, pre=PrePage, explore=ExplorePage, fit=FitPage, ana=AnalysisPage,
                       fig=FiguresPage)

        root = QWidget(); root.setObjectName('canvas')
        outer = QVBoxLayout(root); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
        outer.addWidget(self._topbar())
        self.columns = body = QSplitter(Qt.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(4)
        self.sidebar = Sidebar(self.s)
        self.sidebar.stepClicked.connect(self.open_step)
        body.addWidget(self.sidebar)
        self.centers = QStackedWidget(); self.panels = QStackedWidget()
        self.panels.setMinimumWidth(264)
        self.centers.setMinimumWidth(500)
        body.addWidget(self.centers)
        body.addWidget(self.panels)
        body.setStretchFactor(1, 1)
        outer.addWidget(body, 1)
        self.setCentralWidget(root)

        self.pages = {}
        for key, _ in PAGES:
            page = classes['import_' if key == 'import' else key](self.s, self)
            self.pages[key] = page
            self.centers.addWidget(page.center); self.panels.addWidget(page.panel)
        body.setSizes([268, 858, 304])
        for i in (1, 2):
            body.handle(i).setToolTip('拖动调整栏宽')
        body.splitterMoved.connect(lambda *_: self.pages['fig'].layout_preview())
        self._menus()
        self._status()
        pre = self.pages['pre']
        for view in (pre.g_map, pre.c_map, self.pages['explore'].map, self.pages['ana'].p_resid):
            view.hovered.connect(lambda text: self.statusBar().showMessage(text, 1800))

        for sig in (self.s.entriesChanged, self.s.currentChanged, self.s.recipeChanged, self.s.pinsChanged,
                    self.s.figuresChanged, self.s.scopeChanged):
            sig.connect(self._data_changed)
        self.s.entriesChanged.connect(self._update_top); self.s.currentChanged.connect(self._update_top)
        self.s.recipeChanged.connect(self._update_top)
        self.s.message.connect(self.show_message)
        self.s.busyChanged.connect(self._busy)
        self.current = None
        self.show_page('import')
        self._update_top()

    # ---- layout ---------------------------------------------------------------------------------------------
    def _topbar(self):
        bar = QFrame(); bar.setObjectName('topbar'); bar.setFixedHeight(46)
        lay = QHBoxLayout(bar); lay.setContentsMargins(14, 0, 14, 0); lay.setSpacing(10)
        symbol = QLabel()
        symbol.setPixmap(self.windowIcon().pixmap(24, 24))
        lay.addWidget(symbol)
        name = QLabel('UltraSpecFlow'); name.setObjectName('title')
        lay.addWidget(name)
        self.project_label = ElidedLabel('quiet')
        self.project_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.project_label.setMaximumWidth(150)
        self.project_label.setMinimumWidth(86)
        lay.addWidget(self.project_label)
        lay.addSpacing(16)
        tabs = QFrame(); tabs.setObjectName('tabs')
        tl = QHBoxLayout(tabs); tl.setContentsMargins(0, 0, 0, 0); tl.setSpacing(0)
        self.tab_group = QButtonGroup(self); self.tab_buttons = {}
        for key, text in PAGES:
            b = QPushButton(text); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            self.tab_group.addButton(b); tl.addWidget(b); self.tab_buttons[key] = b
        lay.addWidget(tabs)
        self.ds_label = ElidedLabel('quiet')
        self.ds_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.ds_label, 1)
        self.tpl_chip = QLabel(); self.tpl_chip.setObjectName('chipTpl')
        self.badge = QLabel(); self.badge.setObjectName('badge')
        for chip in (self.tpl_chip, self.badge):
            # Natural height, centred: a Preferred label would stretch to the full bar height.
            chip.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            lay.addWidget(chip, 0, Qt.AlignVCenter)
        self.pane_buttons = QWidget()
        row = QHBoxLayout(self.pane_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        lay.addWidget(self.pane_buttons)
        return bar

    def reset_columns(self):
        for action in self.pane_actions:
            action.setChecked(True)
        self.columns.setSizes([268, max(500, self.columns.width()-582), 304])

    def run_current(self):
        if self.s.entry is None or self.s._busy:
            return
        page = self.pages[self.current]
        if self.current == 'pre':
            button = page.apply_btn
        elif self.current == 'fit':
            fit = page.peak if page.mode.value() == 'peaks' else page
            # A shortcut bypasses the focus change caused by clicking the button.
            # Let the table delegate commit the editor before run() reads settings.
            editor = self.focusWidget()
            if editor is not None and fit.table.viewport().isAncestorOf(editor):
                fit.table.setFocus(Qt.ShortcutFocusReason)
            button = fit.go
        elif self.current == 'ana' and page.sub.value() == 'global':
            button = page.go
        else:
            return
        if button.isEnabled():
            button.click()

    def _menus(self):
        m = self.menuBar().addMenu('文件')
        view = self.menuBar().addMenu('视图')
        self.pane_actions = []
        for title, pane in [('数据栏', self.sidebar), ('参数栏', self.panels)]:
            action = view.addAction('显示' + title)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(pane.setVisible)
            toggle = QToolButton()
            toggle.setObjectName('paneSwitch')
            action.setIconText(title)
            action.setToolTip('收起或展开' + title)
            action.toggled.connect(lambda _: QTimer.singleShot(0, self.pages['fig'].layout_preview))
            toggle.setDefaultAction(action)
            toggle.setCursor(Qt.PointingHandCursor)
            self.pane_buttons.layout().addWidget(toggle)
            self.pane_actions.append(action)
        self.pane_actions[0].toggled.connect(self.pages['pre'].sync_scope)
        view.addAction('恢复默认栏宽', self.reset_columns)
        run = QAction('执行当前页主要操作', self)
        run.setShortcuts([QKeySequence('Ctrl+Return'), QKeySequence('Ctrl+Enter')])
        run.triggered.connect(self.run_current)
        self.addAction(run)
        for text, key, slot in [('新建项目', QKeySequence.New, self.new_project), ('打开项目…', QKeySequence.Open, self.open_project),
                                ('保存', QKeySequence.Save, self.save_project), ('另存为…', QKeySequence.SaveAs, self.save_as)]:
            a = QAction(text, self); a.setShortcut(key); a.triggered.connect(slot); m.addAction(a)
        m.addSeparator()
        a = QAction('导入数据文件…', self); a.triggered.connect(lambda: (self.show_page('import'), self.pages['import'].pick_files()))
        m.addAction(a)
        m.addSeparator()
        a = QAction('退出', self); a.triggered.connect(self.close); m.addAction(a)

        edits = self.menuBar().addMenu('编辑')
        undo = edits.addAction('撤销')
        redo = edits.addAction('重做')
        undo.setShortcut('Ctrl+Z')
        redo.setShortcut('Ctrl+Y')
        undo.triggered.connect(self.s.undo)
        redo.triggered.connect(self.s.redo)
        def update_history():
            undo.setEnabled(bool(self.s._undo))
            redo.setEnabled(bool(self.s._redo))
        self.s.historyChanged.connect(update_history)
        update_history()
        help_menu = self.menuBar().addMenu('帮助')
        help_menu.addAction('关于 UltraSpecFlow', self.show_about)

    def about_dialog(self):
        box = QMessageBox(self)
        box.setWindowTitle('关于 UltraSpecFlow')
        box.setIconPixmap(self.windowIcon().pixmap(56, 56))
        box.setTextFormat(Qt.RichText)
        box.setText(f'<h2>UltraSpecFlow · USF</h2>'
                    '超快光谱数据处理与分析平台<br>'
                    'Ultrafast Spectroscopy Data Processing and Analysis Platform'
                    f'<p>版本 {__version__}　·　项目文件 .usf</p>')
        box.setStandardButtons(QMessageBox.Ok)
        box.button(QMessageBox.Ok).setText('确定')
        return box

    def show_about(self):
        box = self.about_dialog()
        box.exec()
        box.deleteLater()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'pages') and 'fig' in self.pages:
            self.pages['fig'].layout_preview()

    def _status(self):
        sb = self.statusBar()
        self.msg = QLabel(''); sb.addWidget(self.msg, 1)
        self.busy = QProgressBar(); self.busy.setRange(0, 0); self.busy.setFixedWidth(120); self.busy.setFixedHeight(10)
        self.busy.setTextVisible(False); self.busy.hide()
        self.busy_label = QLabel('')
        sb.addPermanentWidget(self.busy_label); sb.addPermanentWidget(self.busy)

    # ---- navigation -----------------------------------------------------------------------------------------
    def show_page(self, key):
        page = self.pages[key]
        self.current = key
        self.tab_buttons[key].setChecked(True)
        self.centers.setCurrentWidget(page.center); self.panels.setCurrentWidget(page.panel)
        self._refresh_current()

    def open_step(self, step):
        self.pane_actions[1].setChecked(True)
        self.pages['pre'].select_step(step)
        self.show_page('pre')

    def _data_changed(self):
        for p in self.pages.values():
            p.stale = True
        QTimer.singleShot(0, self._refresh_current)    # coalesce bursts of signals into one rebuild

    def _refresh_current(self):
        page = self.pages.get(self.current)
        if page is None or not page.stale:
            return
        page.stale = False
        try:
            page.refresh()
        except Exception as exc:          # a bad parameter must not take the window down
            import traceback; traceback.print_exc()
            self.show_message(f'{page.title}：{exc}')

    def _update_top(self):
        has = self.s.entry is not None
        for key, b in self.tab_buttons.items():
            b.setEnabled(has or not self.pages[key].needs_data)
        e = self.s.entry
        if e is None:
            self.ds_label.setText(''); self.tpl_chip.hide(); self.badge.hide()
        else:
            try:
                self.ds_label.setText(f'{self.s.name_of(e)} · {dataset_summary(self.s.processed())}')
            except Exception as exc:
                self.ds_label.setText(f'{self.s.name_of(e)} · 处理出错：{exc}')
            if e.template:
                self.tpl_chip.setText(f'模板 {e.template} · {self.s.template_users(e.template)} 个数据在用')
            else:
                self.tpl_chip.setText('独立处理链')
            self.tpl_chip.show()
            n = self.s.override_count()
            self.badge.setText(f'本数据 {n} 项覆盖'); self.badge.setVisible(n > 0)
        name = self.s.project.path.name if self.s.project.path else '未命名项目'
        self.project_label.setText(name + (' *' if self.s.dirty else ''))
        self.setWindowTitle(f'UltraSpecFlow — {name}{" *" if self.s.dirty else ""}')

    def show_message(self, text):
        self.msg.setText(text)

    def _busy(self, label_text):
        self.busy.setVisible(bool(label_text)); self.busy_label.setText(f'{label_text}…' if label_text else '')

    # ---- project files ----------------------------------------------------------------------------------------
    def _confirm_discard(self) -> bool:
        if not self.s.dirty:
            return True
        r = QMessageBox.question(self, '未保存的修改', '当前项目有未保存的修改。先保存吗？',
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def new_project(self):
        if self._confirm_discard():
            self.s.new_project(); self.show_page('import'); self._update_top()

    def open_project(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, '打开项目', '', 'UltraSpecFlow 项目 (*.usf *.trsproj)')
        if path:
            self.load_project(path)

    def load_project(self, path):
        try:
            problems = self.s.open_project(path)
        except Exception as exc:
            QMessageBox.warning(self, '打开项目', f'打不开这个项目：{exc}')
            return
        if problems:
            QMessageBox.warning(self, '打开项目', '有原始文件需要检查：\n' + '\n'.join(problems))
        self.show_page('explore' if self.s.entries else 'import')
        self._update_top()

    def save_project(self) -> bool:
        if self.s.project.path is None:
            return self.save_as()
        self.s.save_project(); self._update_top(); self.show_message(f'已保存 {self.s.project.path}')
        return True

    def save_as(self) -> bool:
        previous = self.s.project.path
        suggested = previous.with_suffix('.usf') if previous else Path.home() / 'Documents' / '未命名.usf'
        path, _ = QFileDialog.getSaveFileName(self, '另存为 UltraSpecFlow 项目', str(suggested),
                                              'UltraSpecFlow 项目 (*.usf)')
        if not path:
            return False
        if not path.lower().endswith(('.usf', '.trsproj')):
            path += '.usf'
            if Path(path).exists() and QMessageBox.question(
                    self, '确认覆盖', f'{path} 已存在，覆盖此文件吗？') != QMessageBox.Yes:
                return False
        self.s.save_project(path); self._update_top(); self.show_message(f'已保存 {path}')
        return True

    def closeEvent(self, e):
        if self._confirm_discard():
            e.accept()
        else:
            e.ignore()
