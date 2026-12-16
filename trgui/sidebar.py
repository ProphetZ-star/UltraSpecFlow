"""Left column: the datasets of the project (grouped by series) and the processing chain of the one in view.

A step's checkbox switches it on or off in place (in the scope chosen at the top of the chain); clicking its name
opens it on the Preprocess page.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QInputDialog, QLabel, QLineEdit, QMenu, QSizePolicy,
                               QStyleFactory, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QSplitter,
                               QWidget, QHBoxLayout, QMessageBox)

from trcore.steps import STAGES, STAGE_TITLES, STEPS, STEP_ORDER

from . import style
from .widgets import Segmented, label

from .session import AXES, display, group_entries, group_key

GROUP_KEY = Qt.UserRole + 1          # a group title's (axis, kind, constants), as trcore.series.group_key gives


class DataTree(QTreeWidget):
    """The datasets, grouped. A dataset dragged onto a group (or onto a dataset in it) is reported by `dropped`
    (dataset index, group key); the tree itself does not move anything, the session regroups and it is rebuilt."""
    dropped = Signal(int, object)

    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)

    @staticmethod
    def group_of(item):
        while item is not None and item.data(0, GROUP_KEY) is None:
            item = item.parent()
        return item

    def dragMoveEvent(self, ev):
        super().dragMoveEvent(ev)
        group = self.group_of(self.itemAt(ev.position().toPoint()))
        source = self.currentItem()
        if group is None or source is None or source.data(0, Qt.UserRole) is None or source.parent() is group:
            ev.ignore()
        else:
            ev.setDropAction(Qt.MoveAction)
            ev.accept()

    def dropEvent(self, ev):
        group = self.group_of(self.itemAt(ev.position().toPoint()))
        source = self.currentItem()
        ev.setDropAction(Qt.IgnoreAction)
        ev.accept()
        if group is None or source is None or source.data(0, Qt.UserRole) is None or source.parent() is group:
            return
        index, key = int(source.data(0, Qt.UserRole)), group.data(0, GROUP_KEY)
        # Rebuild the tree after the drop has finished.
        QTimer.singleShot(0, lambda: self.dropped.emit(index, key))


def step_detail(step: str, p: dict, wl_unit: str = 'nm') -> str:
    """One short line under a step's name (what it is set to)."""
    f = lambda v: f'{v:g}' if isinstance(v, (int, float)) else str(v)
    if step == 'select_rounds':
        parts = []
        if p.get('rounds'):
            parts.append('轮次 ' + ', '.join(str(r + 1) for r in p['rounds']))
        if p.get('min_correlation') is not None:
            parts.append(f'r ≥ {f(p["min_correlation"])} 自动')
        return ' · '.join(parts) or '全部轮次'
    if step == 'subtract_recorded_background':
        return {'auto': '自动选择来源', 'recorded': '记录的背景谱', 'frame_baseline': '帧基线'}.get(p.get('source'), '')
    if step == 'apply_response':
        return '另选文件' if p.get('file') else '数据自带的 R(λ)'
    if step == 'round_average':
        return (('按帧' if p.get('weighting', 'frames') == 'frames' else '按轮等权') + ' · 饱和'
                + ('按窗口' if p.get('saturation', 'window') == 'window' else '按像素'))
    if step == 'to_energy':
        return '乘 λ²/hc' if p.get('jacobian') else '数值不变'
    if step == 'chirp':
        c = p.get('coefficients') or [0]
        return f'{len(c) - 1} 阶 · 只记曲线' if any(c) else '未设置'
    if step == 'subtract_pre_t0':
        return f't < t₀(λ) {f(p.get("t_max", -0.5))} ps'
    if step == 'mask_wavelengths':
        return ', '.join(f'{f(a)}–{f(b)}' for a, b in p.get('ranges') or []) or '无区间'
    if step == 'crop':
        bits = []
        if p.get('wl_min') is not None or p.get('wl_max') is not None:
            bits.append(f'{f(p.get("wl_min")) if p.get("wl_min") is not None else "…"}–'
                        f'{f(p.get("wl_max")) if p.get("wl_max") is not None else "…"} {wl_unit}')
        if p.get('t_min') is not None:
            bits.append(f't ≥ {f(p["t_min"])} ps')
        if p.get('t_max') is not None:
            bits.append(f't ≤ {f(p["t_max"])} ps')
        return ' · '.join(bits) or '不裁剪'
    if step == 'bin_wavelength':
        return f'× {p.get("factor", 2)}'
    if step == 'svd_denoise':
        return f'k = {p.get("k", 5)} · 拟合时跳过'
    if step == 'shift_time':
        return f't₀ = {f(p.get("t0", 0))} ps'
    if step == 'subtract_baseline':
        return f'每谱 {f(p.get("percentile", 5))} % 分位数'
    if step == 'fix_bad_pixels':
        return f'自动识别 · {f(p.get("threshold", 8))} 倍'
    if step == 'despike':
        return f'窗口 {p.get("size", 5)} · {f(p.get("threshold", 6))} σ'
    if step == 'scale':
        return f'× {f(p.get("factor", 1000))} → {p.get("unit", "")}'
    return ''


def _section(split, title, action=None, divider=False):
    pane = QFrame()
    pane.setObjectName('sidebarPane')
    pane.setProperty('divider', divider)
    layout = QVBoxLayout(pane)
    layout.setContentsMargins(8, 8, 8, 0)    # the header sits inside the white sidebar
    layout.setSpacing(0)
    header = QFrame()
    header.setObjectName('sidebarHeader')
    row = QHBoxLayout(header)
    row.setContentsMargins(12, 4, 8, 4)
    row.setSpacing(8)
    mark = QFrame()
    mark.setObjectName('sidebarMark')
    mark.setFixedSize(3, 16)
    row.addWidget(mark)
    row.addWidget(label(title, 'sidebarTitle'), 1)
    if action is not None:
        row.addWidget(action)
    layout.addWidget(header)
    body = QVBoxLayout()
    body.setContentsMargins(4, 8, 0, 6)
    body.setSpacing(6)
    layout.addLayout(body, 1)
    split.addWidget(pane)
    return body


class Sidebar(QFrame):
    stepClicked = Signal(str)

    def __init__(self, session):
        super().__init__()
        self.s = session
        self.setObjectName('sidebar')
        self.setMinimumWidth(212)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        split = QSplitter(Qt.Vertical); split.setChildrenCollapsible(False)
        lay.addWidget(split)

        data_body = _section(split, '数据')
        self.empty_data = label('请在“导入”页添加数据', 'sidebarHint', wrap=True)
        data_body.addWidget(self.empty_data)
        self.data = DataTree(); self.data.setObjectName('dataTree')
        self.data.dropped.connect(self._move)
        self.data.setHeaderHidden(True); self.data.setIndentation(10)
        # The Windows 11 style paints the indent of a hovered or selected row as a separate block with a blue
        # marker (it looks like a checkbox); Fusion follows the stylesheet: one band per row.
        self._tree_style = QStyleFactory.create('Fusion')
        self.data.setStyle(self._tree_style)
        self.data.setExpandsOnDoubleClick(False)      # a single click on a group title folds it
        self._collapsed, self._rebuilding = set(), False   # folded group titles survive a rebuild
        self.data.itemCollapsed.connect(lambda item: self._rebuilding or self._collapsed.add(item.text(0)))
        self.data.itemExpanded.connect(lambda item: self._rebuilding or self._collapsed.discard(item.text(0)))
        self.data.itemClicked.connect(self._pick_data)
        self.data.setContextMenuPolicy(Qt.CustomContextMenu)
        self.data.customContextMenuRequested.connect(self._data_menu)
        data_body.addWidget(self.data, 1)

        self.add_btn = QToolButton()
        self.add_btn.setText('＋ 添加步骤')
        self.add_btn.setPopupMode(QToolButton.InstantPopup)
        self.add_btn.setCursor(Qt.PointingHandCursor)
        self.add_menu = QMenu(self); self.add_btn.setMenu(self.add_menu)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        chain_body = _section(split, '处理链', self.add_btn, divider=True)
        self.scope = Segmented([('template', '改模板'), ('one', '仅此数据')], 'template')
        self.scope.changed.connect(self.s.set_scope)
        chain_body.addWidget(self.scope)
        # One line instead of an explanation: the template in use (or 独立处理链) and the overrides badge.
        # The explanation is in their tooltips.
        self.tpl_chip = QLabel(); self.tpl_chip.setObjectName('chipTpl')
        self.badge = QLabel(); self.badge.setObjectName('badge')
        chips = QHBoxLayout(); chips.setContentsMargins(0, 0, 0, 0); chips.setSpacing(6)
        for chip in (self.tpl_chip, self.badge):
            chip.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            chips.addWidget(chip, 0, Qt.AlignVCenter)
        chips.addStretch(1)
        chain_body.addLayout(chips)
        self.scope_note = label('', 'sidebarHint', wrap=True)
        chain_body.addWidget(self.scope_note)
        self.tree = QTreeWidget(); self.tree.setObjectName('chainTree')
        self.tree.setHeaderHidden(True); self.tree.setColumnCount(2)
        self.tree.setIndentation(8); self.tree.setRootIsDecorated(False)
        self.tree.header().setStretchLastSection(False)
        self.tree.setColumnWidth(1, 58)
        self.tree.header().setSectionResizeMode(0, self.tree.header().ResizeMode.Stretch)
        self.tree.itemChanged.connect(self._checked)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._step_menu)
        chain_body.addWidget(self.tree, 1)
        split.setSizes([210, 520])

        self._filling = False
        self.s.entriesChanged.connect(self.refresh_data)
        self.s.currentChanged.connect(self.refresh)
        self.s.recipeChanged.connect(self.refresh_recipe)
        self.s.scopeChanged.connect(self._scope_changed)
        self.refresh()

    # ---- datasets -------------------------------------------------------------------------------------------
    def refresh(self):
        self.refresh_data(); self.refresh_recipe()

    def refresh_data(self):
        self._rebuilding = True          # selecting the current file would otherwise unfold its group
        self.data.clear()
        groups = list(group_entries(self.s.entries))
        named = {title for axis, title, _ in groups if not axis}
        self.s.empty_groups[:] = [n for n in self.s.empty_groups if n not in named]
        for name in self.s.empty_groups:
            groups.append(('', name, []))
        for axis, title, items in groups:
            g = QTreeWidgetItem([title])
            g.setToolTip(0, title)
            g.setFlags(Qt.ItemIsEnabled | Qt.ItemIsDropEnabled)
            g.setData(0, GROUP_KEY, group_key(self.s.entries[items[0][0]])[0] if items
                      else ('', (), (('group', title),)))
            g.setForeground(0, QBrush(QColor(style.TEXT_2)))
            f = g.font(0); f.setPointSizeF(8.5); g.setFont(0, f)
            self.data.addTopLevelItem(g)
            if not items:
                hint = QTreeWidgetItem(['把数据拖到这里'])
                hint.setFlags(Qt.ItemIsEnabled | Qt.ItemIsDropEnabled)
                hint.setForeground(0, QBrush(QColor(style.TEXT_3)))
                g.addChild(hint)
            for i, value in items:
                e = self.s.entries[i]
                prefix = f'{display(value)} {AXES[axis][2]}  ·  ' if axis else ''
                it = QTreeWidgetItem([prefix + self.s.name_of(e)])
                if i == self.s.pending_index and i != self.s.index:
                    # Reading and processing a large file takes a while: say so where it was clicked.
                    it.setText(0, it.text(0) + '  · 载入中…')
                    it.setForeground(0, QBrush(QColor(style.TEXT_3)))
                    f = it.font(0); f.setItalic(True); it.setFont(0, f)
                it.setData(0, Qt.UserRole, i)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled)
                it.setToolTip(0, e.source + '\n拖到其他系列可以改变分组')
                g.addChild(it)
                if i == self.s.index:
                    self.data.setCurrentItem(it)
        for k in range(self.data.topLevelItemCount()):
            g = self.data.topLevelItem(k)
            g.setExpanded(g.text(0) not in self._collapsed)
        self._rebuilding = False
        self.empty_data.setVisible(not self.s.entries)

    def _pick_data(self, item):
        i = item.data(0, Qt.UserRole)
        if i is not None:
            self.s.request_current(int(i))
            if self.s.index != i:
                # The plots and controls still belong to the previous file.
                self.refresh_data()
        elif item.childCount():
            fold = item.isExpanded()
            (self._collapsed.add if fold else self._collapsed.discard)(item.text(0))
            item.setExpanded(not fold)

    def _move(self, index, key):
        problem = self.s.move_to_group(index, key)
        if problem:
            self.s.message.emit(problem)

    def new_group(self):
        name, ok = QInputDialog.getText(self, '新建系列', '系列名（之后把数据拖进这个系列）',
                                        QLineEdit.Normal, self.s.new_group_name())
        name = name.strip()
        if not ok or not name:
            return
        titles = {self.data.topLevelItem(k).text(0) for k in range(self.data.topLevelItemCount())}
        if name in titles or name == '未分组':
            self.s.message.emit(f'已有名为“{name}”的系列')
            return
        self.s.empty_groups.append(name)
        self.refresh_data()

    def _data_menu(self, pos):
        item = self.data.itemAt(pos)
        if item is None:
            m = QMenu(self)
            new = m.addAction('新建系列…')
            if m.exec(self.data.viewport().mapToGlobal(pos)) == new:
                self.new_group()
            return
        if item.data(0, Qt.UserRole) is None:
            self._group_menu(DataTree.group_of(item), pos)
            return
        i = int(item.data(0, Qt.UserRole))
        m = QMenu(self)
        info = m.addAction('导入质量…')
        rm = m.addAction('从项目移除（原始文件不动）')
        action = m.exec(self.data.viewport().mapToGlobal(pos))
        if action == info:
            from .session import quality_table
            entry = self.s.entries[i]
            self.s.run_async('读取质量信息', lambda: quality_table(self.s.processed(entry=entry)),
                             lambda table: QMessageBox.information(self, '导入质量', table))
        if action == rm:
            if QMessageBox.question(self, '移除数据', f'从项目移除 {self.s.name_of(self.s.entries[i])}？\n'
                                    '原始文件不会被删除；它的出图任务一起移除。') == QMessageBox.Yes:
                self.s.remove_entry(i)

    def _group_menu(self, item, pos):
        indices = [int(item.child(k).data(0, Qt.UserRole)) for k in range(item.childCount())
                   if item.child(k).data(0, Qt.UserRole) is not None]
        if not indices:
            m = QMenu(self)
            drop = m.addAction('删除这个空系列')
            if m.exec(self.data.viewport().mapToGlobal(pos)) == drop and item.text(0) in self.s.empty_groups:
                self.s.empty_groups.remove(item.text(0))
                self.refresh_data()
            return
        m = QMenu(self)
        rm = m.addAction(f'从项目移除整组（{len(indices)} 份数据，原始文件不动）')
        if m.exec(self.data.viewport().mapToGlobal(pos)) != rm:
            return
        jobs = sum(1 for f in self.s.project.figures if f.get('entry') in indices)
        box = QMessageBox(QMessageBox.Question, '移除整组',
                          f'从项目移除“{item.text(0)}”中的 {len(indices)} 份数据？\n'
                          f'原始文件不会被删除；这些数据的出图任务（{jobs} 个）会一起移除。',
                          QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() == QMessageBox.Yes:
            self.s.remove_entries(indices)

    # ---- recipe ---------------------------------------------------------------------------------------------
    def _scope_changed(self):
        self.scope.setValue(self.s.scope)
        self.refresh_recipe()

    def refresh_recipe(self):
        self._filling = True
        self.tree.clear()
        e = self.s.entry
        self.add_btn.setEnabled(e is not None)
        follows = bool(e and e.template)
        self.scope.setVisible(follows)
        self.scope_note.setVisible(e is None)
        self.tpl_chip.setVisible(e is not None)
        self.badge.hide()
        if e is None:
            self.scope_note.setText('选择数据后可编辑处理步骤')
            self._filling = False
            return
        if follows:
            n = self.s.template_users(e.template)
            self.tpl_chip.setText(f'模板 {e.template} · {n} 个数据在用')
            tip = (f'跟随模板 {e.template}（{n} 个数据在用）。\n「改模板」的改动影响这 {n} 份数据；'
                   f'「仅此数据」的改动存为 {self.s.name_of(e)} 的覆盖，优先于模板。')
        else:
            self.tpl_chip.setText('独立处理链')
            tip = '独立处理链：改动只影响这份数据。'
        self.tpl_chip.setToolTip(tip)
        self.scope.setToolTip(tip)
        overrides = self.s.override_count()
        self.badge.setText(f'本数据 {overrides} 项覆盖')
        self.badge.setToolTip('标“仅此数据”的步骤只对这份数据成立，优先于模板。')
        self.badge.setVisible(overrides > 0)
        try:
            wl_unit = self.s.raw().wl_unit
        except Exception:
            wl_unit = 'nm'
        steps = self.s.ordered_steps()
        by_stage = {}
        for st in steps:
            by_stage.setdefault(STEPS[st['step']].stage, []).append(st)
        bold = QFont(); bold.setPointSizeF(8.5); bold.setBold(True)
        for stage in STAGES:
            if stage not in by_stage:
                continue
            h = QTreeWidgetItem([STAGE_TITLES[stage], '']); h.setFlags(Qt.ItemIsEnabled)
            h.setFont(0, bold); h.setForeground(0, QBrush(QColor(style.TEXT_2)))
            self.tree.addTopLevelItem(h)
            for st in by_stage[stage]:
                name = st['step']
                params = {**STEPS[name].defaults, **(st.get('params') or {})}
                it = QTreeWidgetItem([STEPS[name].title, ''])
                it.setData(0, Qt.UserRole, name)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                it.setCheckState(0, Qt.Checked if st.get('enabled', True) else Qt.Unchecked)
                it.setToolTip(0, step_detail(name, params, wl_unit))
                detail = step_detail(name, params, wl_unit)
                it.setText(0, f'{STEPS[name].title}\n{detail}' if detail else STEPS[name].title)
                if self.s.overridden(name):
                    it.setText(1, '仅此数据'); it.setForeground(1, QBrush(QColor(style.WARN)))
                    f = it.font(1); f.setPointSizeF(8); f.setBold(True); it.setFont(1, f)
                if not st.get('enabled', True):
                    it.setForeground(0, QBrush(QColor(style.TEXT_3)))
                self.tree.addTopLevelItem(it)
        if not steps:
            it = QTreeWidgetItem(['点击“添加步骤”开始处理', ''])
            it.setFlags(Qt.ItemIsEnabled)
            it.setForeground(0, QBrush(QColor(style.TEXT_2)))
            self.tree.addTopLevelItem(it)
            it.setFirstColumnSpanned(True)
        self._filling = False

    def highlight(self, name):
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if name and item.data(0, Qt.UserRole) == name:
                self.tree.setCurrentItem(item)
                return
        self.tree.clearSelection()

    def _checked(self, item, col):
        if self._filling or col != 0:
            return
        name = item.data(0, Qt.UserRole)
        if name:
            on = item.checkState(0) == Qt.Checked
            self._skip_click = True          # the click that toggled the box must not open the step
            QTimer.singleShot(0, lambda: self.s.set_enabled(name, on))

    def _clicked(self, item, col):
        if getattr(self, '_skip_click', False):
            self._skip_click = False
            return
        name = item.data(0, Qt.UserRole)
        if name:
            self.stepClicked.emit(name)

    def _fill_add_menu(self):
        self.add_menu.clear()
        e = self.s.entry
        if e is None:
            return
        try:
            kind = self.s.raw().kind
        except Exception:
            kind = 'TA'
        have = {st['step'] for st in self.s.ordered_steps()}
        for stage in STAGES:
            names = [n for n in STEP_ORDER if STEPS[n].stage == stage and kind in STEPS[n].kinds and n not in have]
            if not names:
                continue
            self.add_menu.addSection(STAGE_TITLES[stage])
            for n in names:
                act = self.add_menu.addAction(STEPS[n].title)
                act.triggered.connect(lambda _=False, n=n: self._add(n))

    def _add(self, name):
        if not self.s.confirm_leave():
            return
        self.s.add_step(name)
        self.stepClicked.emit(name)

    def _step_menu(self, pos):
        item = self.tree.itemAt(pos)
        name = item.data(0, Qt.UserRole) if item else None
        if not name:
            return
        m = QMenu(self)
        text, n = self.s.remove_text()
        rm = m.addAction(text)
        clear = m.addAction('清除这份数据的覆盖') if self.s.overridden(name) else None
        act = m.exec(self.tree.viewport().mapToGlobal(pos))
        if act == rm:
            if n > 1 and QMessageBox.question(self, '移除步骤', f'{text}？\n只改这份数据请切到“仅此数据”。') \
                    != QMessageBox.Yes:
                return
            self.s.remove_step(name)
        elif clear is not None and act == clear:
            self.s.clear_override(name)
