"""Main window: top bar (pages, template in use), sidebar, centre and right panel of the page in view."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSplitter, QToolButton, QStackedWidget, QVBoxLayout, QWidget)

from trcore import __version__
from . import style
from .session import Session
from .sidebar import Sidebar
from .widgets import ElidedLabel, label, dataset_summary

PAGES = [('import', '导入'), ('pre', '预处理'), ('explore', '探索'), ('fit', '拟合'), ('ana', '分析'), ('fig', '出图')]


class PageCache(dict):
    # Build expensive plots only on first access, including cross-page handoffs.
    def __init__(self, owner, classes):
        super().__init__()
        self.owner = owner
        self.classes = classes

    def __missing__(self, key):
        w = self.owner
        page = self.classes[key](w.s, w)
        self[key] = page
        w.centers.addWidget(page.center)
        w.panels.addWidget(page.panel)
        if key == 'pre':
            w.pane_actions[0].toggled.connect(page.sync_scope)
        for name in ('g_map', 'c_map', 'map', 'p_resid'):
            view = getattr(page, name, None)
            if hasattr(view, 'hovered'):
                view.hovered.connect(w.show_hover)
        return page


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None):
        super().__init__()
        self.s = session or Session()
        if session is None:
            self.s.setParent(self)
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

        classes['import'] = classes.pop('import_')
        self.pages = PageCache(self, classes)
        body.setSizes([268, 858, 304])
        for i in (1, 2):
            body.handle(i).setToolTip('拖动调整栏宽')
        body.splitterMoved.connect(self.layout_figures)
        self._menus()
        self._status()
        self.s.confirm_leave = self.confirm_leave
        for sig in (self.s.entriesChanged, self.s.currentChanged, self.s.recipeChanged, self.s.pinsChanged,
                    self.s.figuresChanged, self.s.scopeChanged):
            sig.connect(self._data_changed)
        self.s.entriesChanged.connect(self._update_top); self.s.currentChanged.connect(self._update_top)
        self.s.recipeChanged.connect(self._update_top)
        self.s.message.connect(self.show_message)
        self.s.busyChanged.connect(self._busy)
        self._waiting = None
        self.current = None
        self.show_page('import')
        self._update_top()

    # ---- layout ---------------------------------------------------------------------------------------------
    def show_hover(self, text):
        self.statusBar().showMessage(text, 1800)

    def layout_figures(self, *_):
        if 'fig' in self.pages:
            self.pages['fig'].layout_preview()

    def _topbar(self):
        bar = QFrame(); bar.setObjectName('topbar'); bar.setFixedHeight(46)
        # One bar: menu, data-pane switch on the left, page tabs, the data summary, then the
        # parameter-pane switch on the right (each switch above its pane). The window title names the project.
        lay = QHBoxLayout(bar); lay.setContentsMargins(8, 0, 10, 0); lay.setSpacing(4)
        self.menu_btn = self._icon_button('menu', '菜单')
        self.menu_btn.setPopupMode(QToolButton.InstantPopup)
        self.app_menu = QMenu(self.menu_btn)
        self.menu_btn.setMenu(self.app_menu)
        lay.addWidget(self.menu_btn)
        self.left_switch = self._icon_button('sidebar-left', '收起或展开数据栏')
        lay.addWidget(self.left_switch)
        lay.addSpacing(8)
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
        lay.addSpacing(12)
        lay.addWidget(self.ds_label, 1)
        lay.addSpacing(8)
        self.right_switch = self._icon_button('sidebar-right', '收起或展开参数栏')
        lay.addWidget(self.right_switch)
        return bar

    @staticmethod
    def _icon_button(name, tip):
        b = QToolButton()
        b.setObjectName('iconButton')
        icon = QIcon(f'{style.ICONS}/{name}.svg')
        if name.startswith('sidebar'):
            icon.addFile(f'{style.ICONS}/{name}-on.svg', QSize(), QIcon.Normal, QIcon.On)
        b.setIcon(icon)
        b.setIconSize(QSize(18, 18))
        b.setFixedSize(28, 28)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        return b

    def reset_columns(self):
        for action in self.pane_actions:
            action.setChecked(True)
        self.columns.setSizes([268, max(500, self.columns.width()-582), 304])

    def run_current(self):
        if self.s.entry is None or self.s.is_busy:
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
        elif self.current == 'ana' and page.sub.value() == 'oscillation':
            button = page.oscillation.go
        elif self.current == 'ana' and page.sub.value() == 'global':
            button = page.go
        else:
            return
        if button.isEnabled():
            button.click()

    def _menus(self):
        # No native menu bar: everything is in the ≡ menu of the top bar. Every action is also added to the
        # window, so its shortcut works while the menu is closed.
        m = self.app_menu

        def act(text, slot, key=None, checkable=False):
            a = QAction(text, self)
            if key is not None:
                a.setShortcut(key)
            a.setCheckable(checkable)
            a.triggered.connect(slot) if not checkable else None
            self.addAction(a)
            m.addAction(a)
            return a
        for text, key, slot in [('新建项目', QKeySequence.New, self.new_project),
                                ('打开项目…', QKeySequence.Open, self.open_project),
                                ('保存', QKeySequence.Save, self.save_project),
                                ('另存为…', QKeySequence.SaveAs, self.save_as)]:
            act(text, slot, key)
        act('导入数据文件…', lambda: (self.show_page('import'), self.pages['import'].pick_files()))
        m.addSeparator()
        undo = act('撤销', self.s.undo, QKeySequence('Ctrl+Z'))
        redo = act('重做', self.s.redo, QKeySequence('Ctrl+Y'))
        def update_history():
            undo.setEnabled(bool(self.s._undo))
            redo.setEnabled(bool(self.s._redo))
        self.s.historyChanged.connect(update_history)
        update_history()
        m.addSeparator()
        self.pane_actions = []
        for title, pane, switch in [('数据栏', self.sidebar, self.left_switch), ('参数栏', self.panels, self.right_switch)]:
            action = act('显示' + title, None, checkable=True)
            action.setChecked(True)
            action.toggled.connect(pane.setVisible)
            action.toggled.connect(lambda _: QTimer.singleShot(0, self.layout_figures))
            # The switch mirrors the action: checked = pane shown.
            switch.setCheckable(True)
            switch.setChecked(True)
            switch.toggled.connect(action.setChecked)
            action.toggled.connect(switch.setChecked)
            self.pane_actions.append(action)
        act('恢复默认栏宽', self.reset_columns)
        m.addSeparator()
        act('关于 UltraSpecFlow', self.show_about)
        act('退出', self.close)
        run = QAction('执行当前页主要操作', self)
        run.setShortcuts([QKeySequence('Ctrl+Return'), QKeySequence('Ctrl+Enter')])
        run.triggered.connect(self.run_current)
        self.addAction(run)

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
    def pending_choice(self):
        box = QMessageBox(self)
        box.setWindowTitle('预处理')
        box.setText('当前步骤有未应用的参数。离开前是否应用？')
        apply = box.addButton('应用', QMessageBox.AcceptRole)
        discard = box.addButton('不应用', QMessageBox.DestructiveRole)
        cancel = box.addButton('取消', QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return {apply:'apply', discard:'discard'}.get(box.clickedButton(), 'cancel')

    def confirm_leave(self):
        if self.current != 'pre' or not self.s.entry:
            return True
        page = self.pages['pre']
        if not page.pending():
            return True
        choice = self.pending_choice()
        if choice == 'apply':
            page.apply()
            if not page.pending():
                return True
        elif choice == 'discard':
            page.refresh()
            return True
        self.sidebar.refresh()
        self.sidebar.highlight(page.step)
        page.scope.setValue(self.s.scope)
        self.sidebar.scope.setValue(self.s.scope)
        self.tab_buttons['pre'].setChecked(True)
        return False

    def show_page(self, key):
        if key != 'pre' and not self.confirm_leave():
            return
        if self.current == 'fit' and key != 'fit':
            fit = self.pages['fit']
            fit.leave_comparison()
            fit.stale = True
        page = self.pages[key]
        if key == 'ana' and self.current != key:
            page.stale = True
        if key != self.current:
            self._cancel_refresh()
        self.current = key
        self.tab_buttons[key].setChecked(True)
        self.centers.setCurrentWidget(page.center); self.panels.setCurrentWidget(page.panel)
        self._refresh_current()

    def open_step(self, step):
        if self.current == 'pre' and self.pages['pre'].step == step and self.pages['pre'].pending():
            self.pane_actions[1].setChecked(True)
            return
        if not self.confirm_leave():
            return
        self.pane_actions[1].setChecked(True)
        self.pages['pre'].select_step(step)
        self.show_page('pre')

    def _cancel_refresh(self):
        if self._waiting is not None:
            token, page = self._waiting
            token.set()
            self._waiting = None
            page.stale = True

    def _data_changed(self):
        self._cancel_refresh()
        for p in self.pages.values():
            p.stale = True
        QTimer.singleShot(0, self._refresh_current)    # coalesce bursts of signals into one rebuild

    def _refresh_current(self):
        page = self.pages.get(self.current)
        if page is None or not page.stale:
            return
        page.stale = False
        try:
            if self.current in ('explore', 'fit', 'ana') and self.s.large_input():
                requests = [(None, ())]
                if self.current in ('fit', 'ana') and page.skip_svd.isChecked():
                    requests.append((None, ('svd_denoise',)))
                missing = [req for req in requests if self.s.cached_view(*req) is None]
                if missing:
                    token = Event()
                    self._waiting = token, page
                    page.center.setEnabled(False)
                    page.panel.setEnabled(False)

                    def finish(results=None, error=None):
                        if token.is_set():
                            return
                        self._waiting = None
                        if error is not None:
                            page.stale = True
                            self.show_message(f'{page.title}：{error}')
                            return
                        self._update_top()
                        self._render_page(page)

                    self.s.prepare_views(missing, token, finish, lambda msg: finish(error=msg))
                    return
            self._render_page(page)
        except Exception as exc:
            self._cancel_refresh()
            page.stale = True
            self.show_message(f'{page.title}：{exc}')

    def _render_page(self, page):
        try:
            page.center.setEnabled(True)
            page.panel.setEnabled(True)
            page.refresh()
        except Exception as exc:          # a bad parameter must not take the window down
            import traceback; traceback.print_exc()
            self.show_message(f'{page.title}：{exc}')

    def _update_top(self):
        has = self.s.entry is not None
        for key, b in self.tab_buttons.items():
            b.setEnabled(has or not self.pages.classes[key].needs_data)
        e = self.s.entry
        if e is None:
            self.ds_label.setText('')
        else:
            # Short: name, grid size and rounds when more than one; the full summary is in the tooltip.
            name = self.s.name_of(e)
            try:
                # A summary must never force a full large recipe evaluation.
                ds = self.s.cached_view() if self.s.large_input() else self.s.processed()
                if ds is None:
                    self.ds_label.setText(f'{name} · 待生成处理结果')
                    self.ds_label.setToolTip(e.source)
                else:
                    rounds = f' · {ds.n_rounds} 轮' if ds.n_rounds > 1 else ''
                    self.ds_label.setText(f'{name} · {len(ds.t)}×{len(ds.wl)}{rounds}')
                    self.ds_label.setToolTip(f'{name} · {dataset_summary(ds)}\n{e.source}')
            except Exception as exc:
                self.ds_label.setText(f'{name} · 处理出错：{exc}')
        name = self.s.project.path.name if self.s.project.path else '未命名项目'

        self.setWindowTitle(f'UltraSpecFlow — {name}{" *" if self.s.dirty else ""}')

    def show_message(self, text):
        self.msg.setText(text)

    def _busy(self, label_text):
        self.busy.setVisible(bool(label_text)); self.busy_label.setText(f'{label_text}…' if label_text else '')

    # ---- project files ----------------------------------------------------------------------------------------
    def _confirm_discard(self) -> bool:
        if not self.confirm_leave():
            return False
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
        if not self.confirm_leave():
            return False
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
