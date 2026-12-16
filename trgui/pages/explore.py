"""Explore: the processed map with a cursor, kinetics at pinned wavelengths and spectra at pinned delays."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QAbstractButton, QApplication, QSplitterHandle
from PySide6.QtWidgets import QComboBox, QGridLayout, QLineEdit, QSplitter, QVBoxLayout, QWidget

from trcore.export import recommended_preset
from trcore.model import nearest
from trcore.slices import kinetics, normalize, spectrum

from .. import style
from ..widgets import CursorLegend
from ..plotting import spectral_name, spectral_title, CurvePlot, MapView, palette_of
from ..widgets import NumberEdit, concise, preset_title, Card, PinLegend, Segmented, button, field, fmt, hbox, hr, label, parse_float, sec
from .base import Page, Switch

NORM = [('none', '无'), ('peak', '峰 |Z|'), ('point', '某点'), ('area', '∫|Z|')]


class _OutsideClick(QObject):
    """Dismiss the cursor on a left click outside the map. On blank areas the press does it; inside the curve
    plots only a click that does not move (a drag zooms, a right click opens the menu, and those keep it).
    The map, the legends, buttons and splitter handles never dismiss it."""

    def __init__(self, area, keep, plots, hide):
        super().__init__(area)          # lives and dies with the area
        self.area, self.keep, self.plots, self.hide = area, keep, plots, hide
        self._press = None              # global position of a left press inside a curve plot
        QApplication.instance().installEventFilter(self)

    @staticmethod
    def _under(widget, roots):
        return any(widget is root or root.isAncestorOf(widget) for root in roots)

    def eventFilter(self, obj, event):
        kind = event.type()
        if (kind not in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick)
                or event.button() != Qt.LeftButton or not isinstance(obj, QWidget) or not self.area.isVisible()
                or not (obj is self.area or self.area.isAncestorOf(obj)) or obj.window() is not self.area.window()):
            return False
        at = event.globalPosition().toPoint()
        if kind == QEvent.MouseButtonRelease:
            press, self._press = self._press, None
            if press is not None and (at - press).manhattanLength() < QApplication.startDragDistance():
                self.hide()
            return False
        self._press = None
        if kind == QEvent.MouseButtonDblClick or QApplication.activePopupWidget():
            return False
        # A child can ignore a press and let Qt deliver it again to the card.
        target = self.area.childAt(self.area.mapFromGlobal(at)) or obj
        for widget in (obj, target):
            if isinstance(widget, (QAbstractButton, QSplitterHandle)) or self._under(widget, self.keep):
                return False
        if self._under(obj, self.plots) or self._under(target, self.plots):
            self._press = at            # decided on release: a drag is a zoom, not a dismissal
            return False
        self.hide()
        return False


class ExplorePage(Page):
    title = '探索'

    def __init__(self, session, window):
        super().__init__(session, window)
        self.ds = None
        self.round_view = None          # None: the mean of the rounds in use; r: round r alone (Explore only)
        self._entry_seen = None
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8)
        content = QSplitter(Qt.Vertical); content.setChildrenCollapsible(False); content.setHandleWidth(8)

        self.map_card = Card('二维图')
        self.legend_settings = QSettings(QSettings.IniFormat, QSettings.UserScope, 'UltraSpecFlow', 'Explore')
        self.legend_button = self.map_card.add_head(button('', 'small', self.toggle_legends))
        self.legend_button.setToolTip('同时收起或展开下方动力学和光谱图例，保留所有钉点')
        self.map_btn = self.map_card.add_head(button('加入出图', 'small', self.add_map))
        self.map = MapView(draggable=True)
        self.map.clicked.connect(self.cursor_to)
        self.map.lineMoved.connect(self._drag_line)
        self.map.plot.context_actions = self._map_menu
        self.map_card.add(self.map)
        content.addWidget(self.map_card)

        lower = QSplitter(Qt.Horizontal); lower.setChildrenCollapsible(False); lower.setHandleWidth(8)
        self.kin_card = Card('动力学')
        self.kin_card.add_head(button('去拟合', 'small', self.to_fit))
        self.kin_btn = self.kin_card.add_head(button('加入出图', 'small', self.add_kinetics))
        self.kin = CurvePlot(time_axis=True); self.kin_card.add(self.kin)
        self.kin_pins = CursorLegend(self.kin)
        self.kin_card.add(self.kin_pins, 0)
        self.kin_pins.toggled.connect(lambda v: self.s.edit_pin('wl', v))
        self.kin_pins.removed.connect(lambda v: self.s.edit_pin('wl', v, remove=True))
        self.kin_pins.edited.connect(lambda v: self.ask_pin('wl', int(v)))
        self.spec_card = Card('光谱')
        self.spec_card.add_head(button('去峰拟合', 'small', self.to_peaks))
        self.spec_btn = self.spec_card.add_head(button('加入出图', 'small', self.add_spectra))
        self.spec = CurvePlot(time_axis=False); self.spec_card.add(self.spec)
        self.spec_pins = CursorLegend(self.spec)
        self.spec_card.add(self.spec_pins, 0)
        self.spec_pins.toggled.connect(lambda v: self.s.edit_pin('t', v))
        self.spec_pins.removed.connect(lambda v: self.s.edit_pin('t', v, remove=True))
        self.spec_pins.edited.connect(lambda v: self.ask_pin('t', int(v)))
        self._outside = _OutsideClick(self.center, (self.map, self.kin_pins, self.spec_pins),
                                      (self.kin, self.spec), self.hide_cursor)
        self.escape = QShortcut(Qt.Key_Escape, self.center)
        self.escape.activated.connect(self.hide_cursor)
        self.set_legends(self.legend_settings.value('legends', True, type=bool))
        lower.addWidget(self.kin_card); lower.addWidget(self.spec_card)
        content.addWidget(lower)
        content.setSizes([430, 330])
        self.switch = Switch(content, self.empty())
        outer.addWidget(self.switch)
        self._build_panel()

    def set_legends(self, visible):
        self.legend_button.setText('收起图例' if visible else '展开图例')
        for legend in (self.kin_pins, self.spec_pins):
            legend.expanded = visible
            legend.setVisible(visible)
            if visible:
                legend.place()

    def toggle_legends(self):
        visible = not self.kin_pins.expanded
        self.set_legends(visible)
        self.legend_settings.setValue('legends', visible)

    def _build_panel(self):
        p = self.panel
        # Which rounds the views show. Only for data with several rounds; only Explore changes.
        self.round_section = QWidget()
        rl = QVBoxLayout(self.round_section); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(p.body.spacing())
        rl.addWidget(sec('轮次'))
        self.round_pick = QComboBox()
        self.round_pick.currentIndexChanged.connect(self._pick_round)
        rl.addWidget(self.round_pick)
        rl.addWidget(label('单独查看某一轮只改变探索页的显示；拟合、分析和出图仍用各轮平均。', 'quiet', wrap=True))
        rl.addWidget(hr())
        p.add(self.round_section)
        p.add(sec('光标'))
        self.cur_wl, self.cur_t = NumberEdit(), NumberEdit()
        self.wl_label, self.t_label = label('光谱轴'), label('延时')
        # Both inputs follow the wider label, including when switching to eV.
        cursor = QWidget()
        grid = QGridLayout(cursor)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(p.body.spacing())
        grid.setColumnStretch(1, 1)
        for row, (title, editor) in enumerate(((self.wl_label, self.cur_wl), (self.t_label, self.cur_t))):
            editor.setPlaceholderText('点击二维图或输入')
            title.setBuddy(editor)
            grid.addWidget(title, row, 0)
            grid.addWidget(editor, row, 1)
        p.add(cursor)
        self.cur_error = p.add(label('', 'bad', wrap=True))
        self.cur_error.hide()
        self.cur_wl.editingFinished.connect(lambda: self._typed(0))
        self.cur_t.editingFinished.connect(lambda: self._typed(1))
        self.cur_v_title, self.cur_v = label('值'), label('')
        p.add(hbox(self.cur_v_title, None, self.cur_v))
        self.pin_axis = button('钉住此波长', '', lambda: self.pin('wl'))
        self.pin_t = button('钉住此延时', '', lambda: self.pin('t'))
        p.add(hbox(self.pin_axis, self.pin_t))
        p.add(label('拖动二维图上的线可调整波长或延时，单击移动光标；按 Esc，或在二维图以外单击（含下方曲线图，拖动除外）隐藏。图内左拖放大，中键平移，双击还原。左键点击图例切换显隐，右键修改或移除。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('切片'))
        self.dwl = NumberEdit('2'); self.dt = NumberEdit('5')
        self.dwl_field = field('光谱轴（±）', self.dwl)
        p.add(hbox(self.dwl_field, field('延时（± %）', self.dt)))
        for w in (self.dwl, self.dt):
            w.editingFinished.connect(self.redraw_curves)
        p.add(label('时间轴'))
        self.tscale = Segmented([('linear', '线性'), ('linlog', '线性–对数'), ('log', '对数')], 'linlog')
        self.tscale.changed.connect(self.redraw)
        p.add(self.tscale)
        p.add(label('归一化（保留符号）'))
        self.norm = Segmented(NORM, 'none'); self.norm.changed.connect(self.redraw_curves)
        p.add(self.norm)
        self.norm_note = p.add(label('', 'quiet', wrap=True))
        p.add(label('色标'))
        self.cmode = Segmented([('auto', '自动'), ('manual', '手动')], 'auto'); self.cmode.changed.connect(self.redraw_map)
        p.add(self.cmode)
        self.zlo = NumberEdit(); self.zhi = NumberEdit()
        for w in (self.zlo, self.zhi):
            w.editingFinished.connect(self.redraw_map)
        p.add(hbox(field('下限', self.zlo), field('上限', self.zhi)))
        self.ev_note = p.add(label('', 'quiet', wrap=True))
        p.end()

    # ---- data -------------------------------------------------------------------------------------------------
    def refresh(self):
        has = self.s.entry is not None
        self.switch.show_content(has); self.panel.setEnabled(has)
        if not has:
            return
        previous = self.ds
        switched = self._entry_seen is not self.s.entry
        if switched:
            self.round_view = None              # new data opens on the mean
        full = self.s.processed()
        self._fill_rounds(full)
        self.ds = self._one_round(full)
        if previous is not self.ds:
            self.view = self.ds.aligned()
        if switched:
            self._entry_seen = self.s.entry
            self.s.cursor_shown = False         # new data: no cursor until the map is clicked
            self._default_pins()
        wl, t = self.s.cursor
        if previous is None and self.ds.wl_unit != 'nm':
            self.dwl.setText('0')
        elif previous is not None and previous.wl_unit != self.ds.wl_unit and wl is None:
            self.dwl.setText('2' if self.ds.wl_unit == 'nm' else '0')
        elif previous is not None and previous.wl_unit != self.ds.wl_unit:
            # One displayed width for all live cuts. Convert it at the cursor. Queued
            # multi-trace figures instead convert each window independently.
            try:
                wl, h = self.s.spectral_window(self.ds, wl, self._widths()[0], previous.wl_unit)
                self.dwl.setText(str(h))
            except ValueError:
                wl = None
                self.dwl.setText('2' if self.ds.wl_unit == 'nm' else '0')
        if wl is None or not (self.view.wl.min() <= wl <= self.view.wl.max()):
            wl = self.s.pins_wl[0][0] if self.s.pins_wl else float(np.median(self.view.wl))
        if t is None or not (self.view.t.min() <= t <= self.view.t.max()):
            t = self.s.pins_t[0][0] if self.s.pins_t else float(self.view.t[len(self.view.t) // 2])
        self.s.cursor = self._snap(wl, t)
        self.cur_error.hide()
        u = self.ds.wl_unit
        self.axis_name = spectral_name(u)
        self.pin_axis.setText('钉住此' + self.axis_name)
        self.dwl_field.findChild(type(label(''))).setText(f'{self.axis_name}（± {u}）')
        self.ev_note.setText('光谱轴单位由处理链决定。要用 eV：在预处理“网格与单位”加“波长 → 能量”'
                             '，切片宽度随之按 eV 输入；该步默认不乘 λ²/hc。')
        self.map_btn.setToolTip('二维图 · ' + ('顺序色标' if self.ds.kind == 'TRPL' else '发散色标'))
        self.redraw()

    def _fill_rounds(self, full):
        n = full.n_rounds
        self.round_section.setVisible(n >= 2)
        if self.round_view is not None and self.round_view >= n:
            self.round_view = None
        used = full.round_used
        items = [(f'平均（{int(used.sum())}/{n} 轮）', None)]
        items += [(f'第 {r + 1} 轮' + ('' if used[r] else '（已剔除，不参与平均）'), r) for r in range(n)]
        self.round_pick.blockSignals(True)
        self.round_pick.clear()
        for text, r in items:
            self.round_pick.addItem(text, r)
        self.round_pick.setCurrentIndex(0 if self.round_view is None else self.round_view + 1)
        self.round_pick.blockSignals(False)

    def _one_round(self, full):
        """The processed data as Explore shows it: all rounds in use, or only the chosen one (also a dropped one)."""
        if self.round_view is None:
            return full
        used = np.zeros(full.n_rounds, bool)
        used[self.round_view] = True
        return full.with_(round_used=used)

    def _round_suffix(self):
        return '' if self.round_view is None else f' · 第 {self.round_view + 1} 轮'

    def _pick_round(self, index):
        self.round_view = self.round_pick.itemData(index)
        if self.s.entry is not None:
            self.refresh()

    def _default_pins(self):
        if self.s.entry.pins:
            return
        z = np.abs(np.nan_to_num(self.view.z))
        if not z.size:
            return
        j = int(np.argmax(np.mean(z, axis=0)))     # strongest column on average, not a single noisy point
        self.s.pin('wl', self.view.wl[j], notify=False)
        tmax = float(self.view.t.max())
        for t in (0.5, 5.0, 50.0, 500.0):
            if t < tmax * 0.8:
                self.s.pin('t', self.view.t[nearest(self.view.t, t)], notify=False)

    def redraw(self, *_):
        self.map.set_scale(self.tscale.value()); self.kin.set_scale(self.tscale.value())
        self.redraw_map(); self.redraw_curves()

    def levels(self):
        if self.cmode.value() == 'manual':
            try:
                lo, hi = parse_float(self.zlo.text()), parse_float(self.zhi.text())
                if hi > lo:
                    return (lo, hi)
            except ValueError:
                pass
        return None

    def redraw_map(self, *_):
        if self.ds is None:
            return
        self.map_card.setTitle(f'二维图 · {self.view.signal.label}' + (' · 已按 t₀(λ) 对齐' if self.ds.has_shift else '')
                               + self._round_suffix())
        self.map.set_data(self.view, self.levels())
        if self.cmode.value() == 'auto':
            lv = self.map.image.getLevels()
            if lv is not None:
                self.zlo.setText(fmt(lv[0], 3)); self.zhi.setText(fmt(lv[1], 3))
        self._cursor_ui()

    def _cursor_ui(self):
        wl, t = self.s.cursor
        shown = self.s.cursor_shown
        self.map.set_cursor(wl if shown else None, t)
        v = self.view
        i, j = nearest(v.t, t), nearest(v.wl, wl)
        self.wl_label.setText(spectral_title(v.wl_unit))
        self.t_label.setText(f'延时 ({v.t_unit})')
        self.cur_wl.setText(fmt(v.wl[j], 12) if shown else '')
        self.cur_t.setText(fmt(v.t[i], 12) if shown else '')
        self.cur_v_title.setText(v.signal.name)
        self.cur_v.setText(f'{fmt(v.z[i, j], 4)} {v.signal.unit}' if shown else '—')
        if self.norm.value() == 'point':
            prefix = '光标参考' if shown else '光标已隐藏，归一化参考'
            self.norm_note.setText(f'{prefix} · 动力学 {fmt(t, 7)} {v.t_unit}，光谱 {fmt(wl, 7)} {v.wl_unit}')
        else:
            self.norm_note.setText('“某点”使用参考延时和参考光谱位置。点击二维图可调整。')
        self.kin.set_marker(t if shown else None); self.spec.set_marker(wl if shown else None)
        for b in (self.pin_axis, self.pin_t):
            b.setEnabled(shown)
            b.setToolTip('' if shown else '先在二维图上点一个位置；也可以右键二维图直接钉住')

    def _widths(self):
        try:
            dwl = max(parse_float(self.dwl.text()), 0.0)
        except ValueError:
            dwl = 2.0 if self.ds.wl_unit == 'nm' else 0.0
        try:
            dt = max(parse_float(self.dt.text()), 0.0) / 100
        except ValueError:
            dt = 0.05
        return dwl, dt

    def _drag_line(self, axis, index, position, finished):
        if self.view is None:
            return
        grid = self.view.wl if axis == 'wl' else self.view.t
        if axis == 't':
            grid = grid[self.map.scale.valid(grid)]
            if not len(grid):
                return
            bounds = self.map.scale.fwd(grid)
            position = float(self.map.scale.inv(np.clip(position, bounds.min(), bounds.max())))
        value = float(grid[nearest(grid, position)])
        if index < 0:
            coords = list(self.s.cursor)
            coords[0 if axis == 'wl' else 1] = value
            self.s.cursor = tuple(coords)
            self.cur_error.hide()
        elif finished:
            problem = self.move_pin(axis, index, str(value))
            if problem:
                self.s.message.emit(problem)
        if finished:
            self.redraw_curves()
        else:
            self.redraw_curves(preview=(axis, index, value))

    def redraw_curves(self, *_, preview=None, cursor_only=False):
        if self.ds is None or self.s.entry is None:
            return
        dwl, dt = self._widths()
        wl_c, t_c = self.s.cursor
        mode = self.norm.value()
        unit = self.ds.wl_unit
        # Cursor motion leaves pinned curves unchanged except when their
        # normalization depends on the cursor itself.
        key = (id(self.ds), mode, dwl, dt, self.tscale.value(),
               tuple((axis, p['value'], p['unit'], p['hidden'])
                     for axis in ('wl', 't') for p in self.s.entry.pins.get(axis, [])))
        reuse = cursor_only and mode != 'point' and key == getattr(self, '_pinned_key', None)
        moving = reuse and self.s.cursor_shown and len(self._cursor_items) == 2
        old = dict(self._cursor_items) if moving else {}
        if not reuse:
            self.kin.reset(); self.spec.reset()
        elif not moving:
            for plot, item in self._cursor_items:
                plot.removeItem(item)
        self._cursor_items = []
        self._pinned_key = key if preview is None else None
        rows = {axis: [] if moving else list(self.s.pin_rows(axis)) for axis in ('wl', 't')}
        # The scene must keep the original drag target until mouse release.
        if moving:
            self.kin_pins.move_cursor(wl_c, unit)
            self.spec_pins.move_cursor(t_c, self.ds.t_unit)
        elif preview is None:
            if not reuse:
                self.map.set_pins(rows['wl'], rows['t'])
            shown = self.s.cursor_shown
            self.kin_pins.set_pins(rows['wl'], unit, style.PIN_COLORS, wl_c if shown else None)
            self.spec_pins.set_pins(rows['t'], self.ds.t_unit, style.PIN_COLORS, t_c if shown else None)
        else:
            axis, index, value = preview
            if index >= 0:
                pin, _, valid = rows[axis][index]
                rows[axis][index] = pin, value, valid
        problems = []

        def norm(x, y, at):
            try:
                return normalize(x, y, mode, at)[0]
            except ValueError as exc:
                problems.append(str(exc)); return y

        # colours follow the chips (pin_rows, out-of-range pins included), so a chip and its curve match
        for i, (pin, w, valid) in enumerate(rows['wl']):
            if not reuse and valid and not pin['hidden']:
                k = kinetics(self.ds, w, dwl)
                self.kin.line(k['t'], norm(k['t'], k['y'], t_c), style.PIN_COLORS[i % len(style.PIN_COLORS)],
                              1.5, cache=mode != 'point')
        if self.s.cursor_shown:
            k = kinetics(self.ds, wl_c, dwl)
            item = self.kin.line(k['t'], norm(k['t'], k['y'], t_c), style.TEXT, 1.0, dash=True, reuse=old.get(self.kin))
            self._cursor_items.append((self.kin, item))
        for i, (pin, t, valid) in enumerate(rows['t']):
            if not reuse and valid and not pin['hidden']:
                sp = spectrum(self.view, t, dt, with_sigma=False)
                self.spec.line(sp['wl'], norm(sp['wl'], sp['y'], wl_c), style.PIN_COLORS[i % len(style.PIN_COLORS)],
                              1.5, cache=mode != 'point')
        if self.s.cursor_shown:
            sp = spectrum(self.view, t_c, dt, with_sigma=False)
            item = self.spec.line(sp['wl'], norm(sp['wl'], sp['y'], wl_c), style.TEXT, 1.0, dash=True, reuse=old.get(self.spec))
            self._cursor_items.append((self.spec, item))
        if not moving:
            ylab = self.ds.signal.label if mode == 'none' else f'{self.ds.signal.name}（归一化）'
            self.kin.getPlotItem().getAxis('left').setLabel(ylab); self.spec.getPlotItem().getAxis('left').setLabel(ylab)
            self.kin.getPlotItem().getAxis('bottom').setLabel(f'延时 ({self.ds.t_unit})')
            self.spec.getPlotItem().getAxis('bottom').setLabel(spectral_title(unit))
            self.kin_card.title.setToolTip(f'动力学 · {self.axis_name}切片半宽 {fmt(dwl)} {unit}')
            self.spec_card.title.setToolTip(f'光谱 · 延时切片半宽 {fmt(dt * 100)}%')
            for btn, axis, name, what in ((self.kin_btn, 'wl', '动力学', 'kinetics'),
                                          (self.spec_btn, 't', '光谱', 'spectra')):
                values, cursor = self._export_values(axis)
                source = '当前光标' if cursor else '可见钉点'
                btn.setToolTip(f'{len(values)} 条{name} · {source} · {preset_title(recommended_preset(what, self.ds.kind))}')
            self.kin_card.setTitle('动力学' + self._round_suffix())
            self.spec_card.setTitle('光谱' + self._round_suffix())
            single = self.round_view is not None
            for btn in (self.map_btn, self.kin_btn, self.spec_btn):
                btn.setEnabled(not single)          # figures are made from the mean of the rounds
                if single:
                    btn.setToolTip('出图使用各轮平均：先把「轮次」切回「平均」再加入')
        if problems:
            self.s.message.emit('归一化：' + problems[0])
        self._cursor_ui()

    # ---- actions ----------------------------------------------------------------------------------------------
    def _snap(self, wl, t):
        return float(self.view.wl[nearest(self.view.wl, wl)]), float(self.view.t[nearest(self.view.t, t)])

    def _typed(self, axis):
        if self.ds is None:
            return
        grid, unit, field = ((self.view.wl, self.view.wl_unit, self.cur_wl),
                             (self.view.t, self.view.t_unit, self.cur_t))[axis]
        if not field.text().strip():        # left empty (the hidden cursor shows none): nothing to do
            self.cur_error.hide()
            return
        try:
            value = parse_float(field.text())
            if not np.isfinite(value) or not grid.min() <= value <= grid.max():
                raise ValueError
        except ValueError:
            self.cur_error.setText(f'请输入 {grid.min():.7g} 至 {grid.max():.7g} {unit} 范围内的数值')
            self.cur_error.show()
            self._cursor_ui()
            return
        pos = list(self.s.cursor)
        pos[axis] = value
        self.cursor_to(*pos)

    def cursor_to(self, wl, t):
        self.cur_error.hide()
        self.s.cursor = self._snap(wl, t)
        self.s.cursor_shown = True
        self.redraw_curves(cursor_only=True)

    def hide_cursor(self):
        """A click outside the map: the cursor, its dashed curves and its legend entry go; the position stays."""
        if self.s.cursor_shown and self.ds is not None:
            self.s.cursor_shown = False
            self.cur_error.hide()
            self.redraw_curves(cursor_only=True)

    def _map_menu(self, menu, point):
        if self.ds is None:
            return
        wl, t = self._snap(point.x(), float(self.map.scale.inv(point.y())))
        for key, symbol, value, unit in [('wl', self.axis_name, wl, self.ds.wl_unit), ('t', '延时', t, self.ds.t_unit)]:
            title = f'{symbol} · {value:.6g} {unit}'
            menu.addAction('钉住此 ' + title, lambda checked=False, a=key, v=value: self.s.pin(a, v))
            for i, (_, pos, valid) in enumerate(self.s.pin_rows(key)):
                if valid and abs(pos-value) < 1e-9:
                    menu.addAction('移除 ' + title,
                                   lambda checked=False, a=key, n=i: self.s.edit_pin(a, n, remove=True))

    def ask_pin(self, axis, index):
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        pin, value, _ = self.s.pin_rows(axis)[index]
        name, unit = (self.axis_name, self.ds.wl_unit) if axis == 'wl' else ('延时', self.ds.t_unit)
        text, ok = QInputDialog.getText(self.center, '修改钉点', f'新的{name}（{unit}）：',
                                        text='' if value is None else concise(value))
        if ok:
            problem = self.move_pin(axis, index, text)
            if problem:
                QMessageBox.warning(self.center, '钉点未修改', problem)

    def move_pin(self, axis, index, text):
        """Move pin `index` to the typed value, snapped to the nearest sample like a click on the map.
        Returns a message (and changes nothing) when the value cannot be used."""
        grid, unit = (self.view.wl, self.ds.wl_unit) if axis == 'wl' else (self.view.t, self.ds.t_unit)
        try:
            value = parse_float(text)
        except ValueError:
            return f'“{text}”不是数值，钉点保持原值。'
        if not grid.min() - 1e-9 <= value <= grid.max() + 1e-9:
            return f'{concise(value)} {unit} 超出数据范围（{concise(grid.min())}…{concise(grid.max())} {unit}），钉点保持原值。'
        value = float(grid[nearest(grid, value)])
        for i, (_, other, valid) in enumerate(self.s.pin_rows(axis)):
            if i != index and other is not None and abs(other - value) <= 1e-9 * max(1., abs(value)):
                return f'最近的采样点 {concise(value)} {unit} 已有钉点，钉点保持原值。'
        self.s.move_pin(axis, index, value)
        return None

    def pin(self, axis):
        wl, t = self.s.cursor
        if axis == 'wl':
            self.s.pin('wl', float(self.view.wl[nearest(self.view.wl, wl)]))
        else:
            self.s.pin('t', float(self.view.t[nearest(self.view.t, t)]))

    def to_peaks(self):
        fit = self.win.pages['fit']
        self.s.fit_center = None
        fit.mode.setValue('peaks')
        fit.stale = True
        self.win.show_page('fit')
        peak = fit.peak
        if peak.entry is self.s.entry and self.s.cursor_shown:
            peak.loading = True
            try:
                peak.delay.setText(str(float(self.s.cursor[1])))
                peak.width.setText(f'{100*self._widths()[1]:.12g}')
            finally:
                peak.loading = False
            if not peak.current():
                peak.edited()

    def to_fit(self):
        # The shown cursor goes to the fit page; without one the fit page keeps its own position.
        self.s.fit_center = (self.s.cursor[0], self._widths()[0]) if self.s.cursor_shown else None
        self.win.pages['fit'].stale = True
        self.win.show_page('fit')

    def add_map(self):
        # The figure keeps the time axis and a colour map picked from the colour bar, as on screen.
        options = dict(zlim=list(self.levels()) if self.levels() else None, time_axis=self.tscale.value())
        cmap = self.map.picked.get(self.ds.kind) if self.ds is not None else None
        if cmap is not None:
            options['palette'] = palette_of(cmap)
        self.s.add_figure('map', {}, '二维图', options=options)

    def _export_values(self, axis):
        pins = self.s.pins_wl if axis == 'wl' else self.s.pins_t
        values = [v for v, hidden in pins if not hidden]
        if values or not self.s.cursor_shown:
            return values, False
        return [self.s.cursor[0 if axis == 'wl' else 1]], True

    def add_kinetics(self):
        dwl, _ = self._widths()
        wls, _ = self._export_values('wl')
        if not wls:
            self.s.message.emit('没有可见的钉点或光标：先在二维图上点一个位置或钉住波长'); return
        mode = self.norm.value()
        self.s.add_figure('kinetics', dict(wavelengths=wls, half_width=dwl, normalize=mode,
                                           norm_at=self.s.cursor[1] if mode == 'point' else None),
                          '动力学' + ('' if mode == 'none' else f' · 归一化（{dict(NORM)[mode]}）'),
                          options=dict(time_axis=self.tscale.value()))

    def add_spectra(self):
        _, dt = self._widths()
        ts, _ = self._export_values('t')
        if not ts:
            self.s.message.emit('没有可见的钉点或光标：先在二维图上点一个位置或钉住延时'); return
        mode = self.norm.value()
        self.s.add_figure('spectra', dict(delays=ts, rel_width=dt, normalize=mode,
                                          norm_at=self.s.cursor[0] if mode == 'point' else None),
                          '多延时光谱' + ('' if mode == 'none' else f' · 归一化（{dict(NORM)[mode]}）'))
