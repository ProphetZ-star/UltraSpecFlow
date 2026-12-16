"""Small building blocks shared by the pages: segmented buttons, cards, the right panel, pin chips and the
form that edits a processing step's parameters."""
from __future__ import annotations

import math
import re
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QSizePolicy, QStyledItemDelegate, QSpinBox, QToolButton, QVBoxLayout,
                               QWidget)

from . import style
from .step_help import choices


class ElidedLabel(QLabel):
    """One line that shortens itself with … to the space it gets; the full text is in the tooltip."""

    def __init__(self, kind: str = 'lbl'):
        super().__init__()
        self.setObjectName(kind)
        self._full = ''
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(40)

    def setText(self, text: str):
        self._full = text or ''
        self.setToolTip(self._full)
        self._elide()

    def clear(self):
        self.setText('')

    def text(self) -> str:
        return self._full

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()

    def _elide(self):
        super().setText(self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(0, self.width() - 2)))


def set_kind(w: QLabel, kind: str):
    """Change a label's style class (e.g. quiet ↔ warn) and repaint it."""
    if w.objectName() != kind:
        w.setObjectName(kind)
        w.style().unpolish(w); w.style().polish(w)


def label(text: str, kind: str = 'lbl', wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(kind)
    w.setWordWrap(wrap)
    if wrap:   # Ignored: a long path without break points must not widen the panel
        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
    return w


def clear_layout(lay):
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide(); w.setParent(None); w.deleteLater()


def sec(text: str) -> QLabel:
    return label(text, 'sec')


def hr() -> QFrame:
    f = QFrame(); f.setObjectName('hr'); return f


def button(text: str, kind: str = '', slot=None, tip: str = '') -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def hbox(*items, spacing=6, margins=(0, 0, 0, 0)) -> QWidget:
    w = QWidget(); lay = QHBoxLayout(w); lay.setContentsMargins(*margins); lay.setSpacing(spacing)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, int):
            lay.addSpacing(it)
        else:
            lay.addWidget(it)
    return w


def field(title: str, widget: QWidget, note: str = '') -> QWidget:
    """A label above its input (the prototype's form rows)."""
    w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(3)
    head = QHBoxLayout(); head.setSpacing(4)
    head.addWidget(label(title)); head.addStretch(1)
    if note:
        n = label(note, 'quiet'); head.addWidget(n)
    lay.addLayout(head); lay.addWidget(widget)
    return w


def preset_title(name):
    return {'ta_map':'二维图', 'spectra_lines':'多延时光谱', 'linlog_kinetics':'线性–对数动力学',
            'kinetics_fit':'动力学拟合', 'decay_residuals':'衰减与残差', 'spectral_peak_fit':'光谱峰拟合',
            'component_spectra':'成分谱', 'series_trend':'系列趋势'}.get(name, name)


def dataset_summary(ds):
    rounds = f'{ds.n_rounds} 轮'
    if ds.n_rounds != len(ds.rounds_in_use):
        rounds += f'（使用 {len(ds.rounds_in_use)} 轮）'
    return (f'{ds.kind} · {len(ds.t)} 个延时 × {len(ds.wl)} 个光谱点 · {rounds} · '
            f'{ds.t.min():g}…{ds.t.max():g} {ds.t_unit} · {ds.wl.min():.1f}…{ds.wl.max():.1f} {ds.wl_unit}')


class InitialDelegate(QStyledItemDelegate):
    # Leave EditRole and the underlying string untouched, even during a rebuild.
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if option.text and option.text == index.data(Qt.UserRole):
            option.text = concise(option.text)

    def setModelData(self, editor, model, index):
        # One notification: changing tooltip first would reload the old editor value.
        model.setItemData(index, {Qt.EditRole: editor.text(), Qt.UserRole: None,
                                  Qt.ToolTipRole: '双击填写初值，留空时由模型估计'})


def loaded_initial(item, text):
    item.setText(text)
    item.setData(Qt.UserRole, text)
    item.setToolTip('精确值：' + text if text else '双击填写初值，留空时由模型估计')


def mark_input(item):
    from PySide6.QtGui import QColor
    if item.flags() & Qt.ItemIsEditable:
        item.setBackground(QColor('#f0f6ff'))
        item.setToolTip('双击填写初值，留空时由模型估计')


def fmt(v, digits=4) -> str:
    if v is None:
        return ''
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:
        return '—'
    return f'{v:.{digits}g}'


def concise(value) -> str:
    """Short display of a number: 5 significant digits, no exponent in the usual range, no trailing zeros."""
    v = float(value)
    if not math.isfinite(v):
        return f'{v:g}'
    a = abs(v)
    if a == 0:
        return '0'
    if a < 1e-4:
        return f'{v:.5g}'
    s = f'{v:.{max(0, 4 - math.floor(math.log10(a)))}f}'
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return '0' if s == '-0' else s


class NumberEdit(QLineEdit):
    """A number field. A value the program puts in is shown short (see concise) with the leading digits in view;
    text() still returns that exact value until the user edits the field, so settings and keys keep full precision."""

    def __init__(self, text=''):
        super().__init__()
        self._exact = None
        self.setText(text)

    def format_value(self, text):
        return concise(text.strip().replace('−', '-')) if text.strip() else text

    def setText(self, text):
        text = '' if text is None else str(text)
        try:
            shown = self.format_value(text)
        except ValueError:
            shown = text
        self._exact = (shown, text) if shown != text else None
        super().setText(shown)
        self.setToolTip(f'精确值：{text}' if self._exact else '')
        self.setCursorPosition(0)

    def text(self) -> str:
        shown = super().text()
        return self._exact[1] if self._exact and shown == self._exact[0] else shown


class NumberListEdit(NumberEdit):
    def __init__(self):
        super().__init__()
        self.textEdited.connect(self._manual_edit)

    def _manual_edit(self):
        self._exact = None
        self.setToolTip('')

    def format_value(self, text):
        return ', '.join(f'{v:.4g}' for v in parse_floats(text))


def _dot(color, hollow=False) -> QIcon:
    pix = QPixmap(12, 12); pix.fill(Qt.transparent)
    p = QPainter(pix); p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), 1.6)); p.setBrush(Qt.NoBrush if hollow else QColor(color))
    p.drawEllipse(2, 2, 8, 8); p.end()
    return QIcon(pix)


class SourcePicker(QComboBox):
    """Which Explore curve a fit page uses: the visible pins (in their chip colours), then the cursor, and
    「手动输入」 for a typed value. The fit page may append saved results at other positions after these (see
    add_extra). picked(value) is emitted only when the user chooses a pin or the cursor."""
    picked = Signal(float)

    def __init__(self):
        super().__init__()
        self.kinds = []
        self.pins = 0
        self.base = []                 # the texts set_sources gave, before any status was added
        self.tips = []                 # their tooltips: which pin, or the cursor
        self.activated.connect(self._activated)

    def set_sources(self, sources, unit, current=None):
        with QSignalBlocker(self):
            self.clear()
            self.pins = sum(i is not None for _, i in sources)
            self.kinds = []
            # The filled coloured dot marks a pin, the hollow one the cursor: the text is just the value.
            self.tips = []
            if self.pins >= 2:
                self.kinds.append('all')
                self.addItem(f'全部曲线（{self.pins} 条）', None)
                self.tips.append('比较所有可见钉点的观测和拟合结果')
            for value, chip in sources:
                self.kinds.append('cursor' if chip is None else 'pin')
                if chip is None:
                    self.addItem(_dot(style.TEXT, True), f'{concise(value)} {unit}', float(value))
                    self.tips.append('探索页光标')
                else:
                    self.addItem(_dot(style.PIN_COLORS[chip % len(style.PIN_COLORS)]),
                                 f'{concise(value)} {unit}', float(value))
                    self.tips.append(f'探索页钉点 {chip + 1}')
            self.kinds.append('manual')
            self.addItem('手动输入', None)
            self.tips.append('')
            self.base = [self.itemText(i) for i in range(self.count())]
            for i, tip in enumerate(self.tips):
                self.setItemData(i, tip or None, Qt.ToolTipRole)
        self.show_value(current)

    @property
    def manual(self) -> int:
        """The index of 「手动输入」."""
        return self.kinds.index('manual') if self.kinds else -1

    def clear_extra(self):
        """Drop the appended items and any status text, back to what set_sources gave."""
        with QSignalBlocker(self):
            del self.kinds[len(self.base):]
            while self.count() > len(self.base):
                self.removeItem(self.count() - 1)
            for i, text in enumerate(self.base):
                self.setItemText(i, text)
                self.setItemData(i, self.tips[i] or None, Qt.ToolTipRole)

    def add_extra(self, text, tip=''):
        with QSignalBlocker(self):
            self.kinds.append('saved')
            self.addItem(_dot(style.TEXT_3, True), text, None)
            i = self.count() - 1
            self.setItemData(i, QColor(style.TEXT_3), Qt.ForegroundRole)
            if tip:
                self.setItemData(i, tip, Qt.ToolTipRole)
        return i

    def show_value(self, value):
        index = self.manual
        if value is not None:
            for i, kind in enumerate(self.kinds):
                if kind not in ('pin', 'cursor'):
                    continue
                v = self.itemData(i)
                if abs(v - value) <= 1e-9 * max(1., abs(v)):
                    index = i
                    break
        with QSignalBlocker(self):
            self.setCurrentIndex(index)

    def _activated(self, index):
        value = self.itemData(index) if self.kinds[index] in ('pin', 'cursor') else None
        if value is not None:
            self.picked.emit(float(value))


def source_title(picker: SourcePicker) -> str:
    n = picker.pins
    return f'来自探索页 · {n} 条可见钉点' if n else '来自探索页 · 光标（无可见钉点）'


def parse_float(text: str, optional=False):
    text = (text or '').strip().replace('−', '-').replace('，', ',')
    if not text:
        if optional:
            return None
        raise ValueError('需要一个数值')
    return float(text)


def parse_floats(text: str) -> list[float]:
    parts = [p for p in re.split(r'[,\s，;]+', (text or '').replace('−', '-').strip()) if p]
    return [float(p) for p in parts]


def parse_ranges(text: str) -> list[list[float]]:
    out = []
    for part in re.split(r'[,，;]+', text or ''):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r'(-?[\d.]+)\s*(?:–|—|-|~|to)\s*(-?[\d.]+)', part.replace('−', '-'))
        if not m:
            raise ValueError(f'看不懂的区间：{part}（写成 508–522）')
        out.append([float(m.group(1)), float(m.group(2))])
    return out


class Segmented(QFrame):
    """A row of mutually exclusive buttons (the prototype's .seg)."""
    changed = Signal(str)

    def __init__(self, options, value=None, parent=None):
        super().__init__(parent)
        self.setObjectName('seg')
        lay = QHBoxLayout(self); lay.setContentsMargins(2, 2, 2, 2); lay.setSpacing(2)
        self.group = QButtonGroup(self); self.group.setExclusive(True)
        self.buttons = {}
        for key, text in options:
            b = QPushButton(text); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self._clicked(k))
            self.group.addButton(b); lay.addWidget(b); self.buttons[key] = b
        self.setValue(value if value is not None else options[0][0])

    def _clicked(self, key):
        self.changed.emit(key)

    def value(self) -> str:
        for k, b in self.buttons.items():
            if b.isChecked():
                return k
        return ''

    def setValue(self, key):
        if key in self.buttons:
            self.buttons[key].setChecked(True)

    def setKeyEnabled(self, key, on: bool, tip: str = ''):
        self.buttons[key].setEnabled(on)
        self.buttons[key].setToolTip(tip)


class Card(QFrame):
    """White rounded panel with a small header line (title left, buttons right)."""

    def __init__(self, title: str = '', parent=None):
        super().__init__(parent)
        self.setObjectName('card')
        self.lay = QVBoxLayout(self); self.lay.setContentsMargins(1, 1, 1, 1); self.lay.setSpacing(0)
        self.head = QWidget(); self.head.setObjectName('cardhead')
        h = QHBoxLayout(self.head); h.setContentsMargins(10, 5, 6, 3); h.setSpacing(4)
        self.title = label(title)
        h.addWidget(self.title); h.addStretch(1)
        self._headlay = h
        self.lay.addWidget(self.head)
        if not title:
            self.head.hide()

    def add_head(self, widget):
        self._headlay.addWidget(widget)
        self.head.show()
        return widget

    def add(self, widget, stretch=1):
        self.lay.addWidget(widget, stretch)
        return widget

    def setTitle(self, text):
        self.title.setText(text)
        self.head.show()


class Panel(QFrame):
    """The right-hand settings column: a scrolling body and a fixed footer for the main actions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('rightpanel')
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget(); inner.setObjectName('rightpanel')
        self.body = QVBoxLayout(inner); self.body.setContentsMargins(16, 14, 16, 14); self.body.setSpacing(9)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        self.foot_frame = QFrame(); self.foot_frame.setObjectName('panelfoot')
        self.foot = QVBoxLayout(self.foot_frame); self.foot.setContentsMargins(16, 10, 16, 10); self.foot.setSpacing(8)
        outer.addWidget(self.foot_frame)
        self._stretched = False

    def add(self, widget):
        self.body.addWidget(widget)
        return widget

    def end(self):
        if not self._stretched:
            self.body.addStretch(1); self._stretched = True

    def add_foot(self, widget):
        self.foot.addWidget(widget)
        return widget


class Chip(QFrame):
    toggled = Signal(float)
    removed = Signal(float)
    edited = Signal(float)

    def __init__(self, value: float, text: str, color: str, hidden: bool, tip: str = '', menu: bool = True):
        super().__init__()
        self.value = value
        self.menu = menu
        self.setObjectName('pinChip')
        self.setAttribute(Qt.WA_Hover)
        self.setStyleSheet(f'QFrame#pinChip {{ background: transparent; border: 0; border-radius: 4px; }}'
                           f'QFrame#pinChip:hover {{ background: {style.FIELD}; }}')
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip or '左键隐藏 / 显示；右键修改数值或移除')
        lay = QHBoxLayout(self); lay.setContentsMargins(6, 1, 6, 1); lay.setSpacing(5)
        dot = QLabel('●'); dot.setStyleSheet(f'color: {color}; font-size: 9pt;')
        txt = QLabel(text)
        if hidden:
            txt.setStyleSheet(f'color: {style.TEXT_3}; text-decoration: line-through;')
            dot.setStyleSheet(f'color: {style.TEXT_3}; font-size: 9pt;')
        lay.addWidget(dot); lay.addWidget(txt)

    def mousePressEvent(self, event):
        # Only the left button toggles; the right button opens the menu without hiding the curve first.
        if event.button() == Qt.LeftButton:
            self.toggled.emit(self.value)
        event.accept()

    def contextMenuEvent(self, event):
        if not self.menu:
            event.ignore(); return
        self.context_menu().exec(event.globalPos())

    def context_menu(self):
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        menu.addAction('修改数值…', lambda: self.edited.emit(self.value))
        menu.addAction('移除', lambda: self.removed.emit(self.value))
        return menu


class PinLegend(QScrollArea):
    """A compact, scrollable external key. Each chip operates on the original pin index."""
    toggled = Signal(float)
    removed = Signal(float)
    edited = Signal(float)

    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.expanded = True
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet('QScrollArea { border: 0; background: transparent; }')
        self.viewport().setAutoFillBackground(False)
        body = QWidget()
        # Only the body itself: a bare 'background:transparent' also reached the chips' right-click menu,
        # which then showed black.
        body.setObjectName('pinBody')
        body.setStyleSheet('QWidget#pinBody { background: transparent; }')
        self.setWidget(body)
        body.setAutoFillBackground(False)
        self.lay = QGridLayout(body)
        self.lay.setAlignment(Qt.AlignLeft)
        self.lay.setContentsMargins(2, 1, 2, 1)
        self.lay.setSpacing(1)
        self.setStyleSheet(self.styleSheet() + 'QLabel, QToolButton { font-size: 8pt; }')
        self.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'lay'):
            self.place()

    def place(self, *_):
        items = [self.lay.itemAt(i).widget() for i in range(self.lay.count())]
        if not items:
            return
        width = self.width()
        widths = [item.sizeHint().width() + 1 for item in items]
        columns = len(items) if sum(widths) + 4 <= width else (len(items) + 1) // 2
        if any(self.lay.getItemPosition(i)[:2] != divmod(i, columns) for i in range(len(items))):
            while self.lay.count():
                self.lay.takeAt(0)
            for i, item in enumerate(items):
                self.lay.addWidget(item, *divmod(i, columns), Qt.AlignLeft)
        size = self.lay.sizeHint()
        self.widget().setMinimumWidth(size.width())
        bar = self.horizontalScrollBar().sizeHint().height() if size.width() > width else 0
        self.setFixedHeight(size.height() + bar)

    def sync_curves(self, *_):
        entries = []
        for curve in self.plot.listDataItems():
            if not curve.name():
                continue
            pen = curve.opts.get('pen') or curve.opts.get('symbolPen')
            if isinstance(pen, QPen):
                pen = pen.color()
            color = QColor(pen).name() if isinstance(pen, (str, QColor)) else style.TEXT_2
            entries.append((curve.name(), color))
        self.set_entries(entries)

    def set_entries(self, entries, hidden=None, tip=''):
        """Plain keys, or, given the set of hidden indices, chips a left click toggles (toggled(index))."""
        clear_layout(self.lay)
        for i, (name, color) in enumerate(entries):
            if hidden is None:
                key = label('● ' + name)
                key.setStyleSheet(f'color:{color}; padding: 2px 6px')
            else:
                key = Chip(i, name, color, i in hidden, tip=tip, menu=False)
                key.toggled.connect(self.toggled)
            self.lay.addWidget(key, 0, self.lay.count(), Qt.AlignLeft)
            key.show()
        self.place()
        self.setVisible(bool(self.lay.count()) and self.expanded)


def external_plot(plot):
    wrapper = QWidget()
    lay = QVBoxLayout(wrapper)
    lay.setContentsMargins(0,0,0,0)
    lay.setSpacing(0)
    lay.addWidget(plot, 1)
    strip = PinLegend(plot)
    lay.addWidget(strip)
    plot.legend_strip = strip
    return wrapper


class CursorLegend(PinLegend):
    def move_cursor(self, cursor, unit):
        text = f'┄ 光标 {fmt(cursor, 5)} {unit}'
        if self.cursor_label.text() != text:
            self.cursor_label.setText(text)
            self.lay.invalidate()
            self.place()

    def set_pins(self, pins, unit, colors, cursor):
        clear_layout(self.lay)
        self.cursor_label = None
        if cursor is not None:
            self.cursor_label = label(f'┄ 光标 {fmt(cursor, 5)} {unit}', 'quiet')
            self.lay.addWidget(self.cursor_label, 0, self.lay.count(), Qt.AlignLeft)
        if not pins:
            self.lay.addWidget(label('右键二维图钉住', 'quiet'), 0, self.lay.count(), Qt.AlignLeft)
        for i, (pin, v, available) in enumerate(pins):
            text = f'{fmt(v, 5)} {unit}' if v is not None else f'{fmt(pin["value"])} {pin["unit"]}'
            c = Chip(i, text if available else text + '（超范围）', colors[i % len(colors)], pin['hidden'] or not available)
            c.toggled.connect(self.toggled); c.removed.connect(self.removed); c.edited.connect(self.edited)
            self.lay.addWidget(c, 0, self.lay.count(), Qt.AlignLeft)
        # Qt normally queues showing new children of an already visible layout.
        # Hidden rows contribute zero size until then, even if the plot never resizes.
        for i in range(self.lay.count()):
            self.lay.itemAt(i).widget().show()
        self.lay.invalidate()
        self.lay.activate()
        self.place()
        self.setVisible(self.expanded)


# ---- step parameter form ---------------------------------------------------------------------------------------

SOURCE_CHOICES = choices('subtract_recorded_background', 'source')

# step → [(param, label, kind, extra)]; kinds: float, float?, int, choice, ranges, floats, rounds, file, str
PARAM_UI = {
    'subtract_recorded_background': [('source', '背景来源', 'choice', SOURCE_CHOICES)],
    'apply_response': [('file', '响应文件（空 = 用数据自带的 R(λ)）', 'file', '两列文件 (*.csv *.txt *.dat);;所有文件 (*)'),
                       ('min_fraction', '低于峰值的此比例视为无响应（Kerr Studio 用 0.05）', 'float', None)],
    'round_average': [('weighting', '多轮合并', 'choice', choices('round_average', 'weighting')),
                      ('saturation', '饱和点', 'choice', choices('round_average', 'saturation'))],
    'select_rounds': [('rounds', '使用的轮次（空 = 全部；如 1, 2, 4）', 'rounds', None),
                      ('min_correlation', '自动剔除阈值 r（空 = 不自动剔除）', 'float?', None)],
    'fix_bad_pixels': [('threshold', '识别阈值（倍局部尺度）', 'float', None)],
    'despike': [('size', '中位数窗口（点）', 'int', (3, 51)), ('threshold', '阈值（倍局部噪声）', 'float', None)],
    'shift_time': [('t0', '新的零点 t₀ (ps)', 'float', None)],
    'chirp': [('coefficients', '多项式系数 c₀, c₁, c₂, …（从常数项起）', 'floats', None),
              ('reference', '参考波长 (nm)', 'float', None)],
    'subtract_pre_t0': [('t_min', '窗口起点 (ps，空 = 最早)', 'float?', None),
                        ('t_max', '窗口终点 (ps，相对各列 t₀)', 'float', None)],
    'subtract_baseline': [('percentile', '百分位', 'float', None)],
    'mask_wavelengths': [('ranges', '掩膜区间（如 508–522, 640–645）', 'ranges', None)],
    'crop': [('t_min', 't 下限 (ps，空 = 不限)', 'float?', None), ('t_max', 't 上限 (ps)', 'float?', None),
             ('wl_min', 'λ 下限', 'float?', None), ('wl_max', 'λ 上限', 'float?', None)],
    'bin_wavelength': [('factor', '每箱合并的列数', 'int', (1, 64))],
    'svd_denoise': [('k', '保留的分量数 k', 'int', (1, 50))],
    'scale': [('factor', '乘以', 'float', None), ('unit', '新单位', 'str', None)],
    'to_energy': [('jacobian', '数值', 'choice', choices('to_energy', 'jacobian'))],
}

STEP_HINTS = {
    'subtract_recorded_background': '扣除仪器记录的背景（每秒计数）；文件没有背景谱时用每帧的低位基线',
    'apply_response': '除以强度响应 R(λ)；换响应文件不用重新导入。没有响应时只记一条说明，不改数据',
    'select_rounds': '每轮与中位矩阵的相关系数；点柱子切换保留 / 剔除',
    'fix_bad_pixels': '探测器上每帧都读数异常的像素（坏点、弱响应、热像素），用两侧正常像素插值修补',
    'despike': '去掉宇宙射线等孤立尖峰：三轮以上与其他轮比较，否则沿光谱与滑动中位数比较；噪声按局部估计',
    'shift_time': '把整个时间轴平移到新的零点',
    'chirp': '只记录 t₀(λ) 曲线，不插值；拟合按各列的物理时间，二维图和导出才对齐',
    'subtract_pre_t0': '每轮每列减去零点前窗口的平均；窗口按各列自己的 t₀',
    'subtract_baseline': '每条光谱减去它的低百分位值（没有记录背景的 TRPL）',
    'mask_wavelengths': '把泵浦散射等区间设为缺失；数据不删除',
    'crop': '按物理时间和波长裁剪',
    'bin_wavelength': '相邻几列取平均，提高信噪比',
    'svd_denoise': '只保留前 k 个奇异分量；仅用于看图，拟合默认跳过这一步',
    'scale': '乘一个系数并改单位（如 OD → mOD）',
    'to_energy': '波长换成光子能量；只有数据是每 nm 的谱密度时才乘 λ²/hc，单位随之改为每 eV',
    'round_average': '多轮怎样合并、饱和点怎样去掉；Kerr 数据默认与 Kerr Studio 相同（按帧、按窗口）',
}


def fit_panel(combo: QComboBox) -> QComboBox:
    """A combo that takes the width its panel gives it instead of the width of its longest item (which would
    push the panel wider than the window and cut the box off); the list that opens stays wide enough to read."""
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(4)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + 24)
    return combo


class ParamForm(QWidget):
    """Edits one step's parameters. values() parses and raises ValueError with a readable message."""
    edited = Signal()

    def __init__(self):
        super().__init__()
        self.lay = QVBoxLayout(self); self.lay.setContentsMargins(0, 0, 0, 0); self.lay.setSpacing(8)
        self.inputs = {}
        self.spec = []

    def build(self, step: str, values: dict, template: dict | None = None, wl_unit: str = 'nm', placeholder=''):
        clear_layout(self.lay)
        self.inputs, self.spec = {}, PARAM_UI.get(step, [])
        if not self.spec:
            self.lay.addWidget(label(placeholder or '这一步没有参数。', 'quiet', wrap=bool(placeholder)))
        for name, title, kind, extra in self.spec:
            title = title.replace('(nm)', f'({wl_unit})') if wl_unit != 'nm' else title
            v = values.get(name)
            if kind == 'choice':
                w = QComboBox()
                for key, text in extra:
                    w.addItem(text, key)
                i = w.findData(v); w.setCurrentIndex(max(0, i))
                fit_panel(w)
                w.currentIndexChanged.connect(self.edited)
            elif kind == 'int':
                w = QSpinBox(); lo, hi = extra or (0, 10 ** 6); w.setRange(lo, hi); w.setValue(int(v or lo))
                w.valueChanged.connect(self.edited)
            elif kind == 'file':
                w = _FileInput(extra); w.setText(v or ''); w.edit.textChanged.connect(self.edited)
            else:
                w = QLineEdit(self._text(kind, v)); w.textChanged.connect(self.edited)
            note = ''
            if template is not None and name in template and template.get(name) != v:
                tv = template.get(name)
                note = '模板：' + ((dict(extra).get(tv, str(tv)) if kind == 'choice' else self._text(kind, tv)) or '空')
            self.inputs[name] = (kind, w)
            self.lay.addWidget(field(title, w, note))

    @staticmethod
    def _text(kind, v):
        if v is None:
            return ''
        if kind == 'ranges':
            return ', '.join(f'{fmt(a)}–{fmt(b)}' for a, b in v)
        if kind == 'floats':
            return ', '.join(fmt(x, 6) for x in v)
        if kind == 'rounds':
            return ', '.join(str(int(r) + 1) for r in v)
        if kind in ('float', 'float?'):
            return fmt(v, 6)
        if kind == 'choice':
            return dict(SOURCE_CHOICES).get(v, str(v))
        return str(v)

    def values(self) -> dict:
        out = {}
        for name, (kind, w) in self.inputs.items():
            try:
                if kind == 'choice':
                    out[name] = w.currentData()
                elif kind == 'int':
                    out[name] = int(w.value())
                elif kind == 'file':
                    out[name] = w.text().strip() or None
                elif kind == 'float':
                    out[name] = parse_float(w.text())
                elif kind == 'float?':
                    out[name] = parse_float(w.text(), optional=True)
                elif kind == 'ranges':
                    out[name] = parse_ranges(w.text())
                elif kind == 'floats':
                    out[name] = parse_floats(w.text()) or [0.0]
                elif kind == 'rounds':
                    r = [int(x) - 1 for x in parse_floats(w.text())]
                    out[name] = r or None
                else:
                    out[name] = w.text().strip()
                if isinstance(w, QLineEdit):
                    w.setProperty('invalid', False); w.style().polish(w)
            except ValueError as exc:
                if isinstance(w, QLineEdit):
                    w.setProperty('invalid', True); w.style().polish(w)
                title = [t for n, t, *_ in self.spec if n == name][0]
                raise ValueError(f'{title}：{exc}') from None
        return out


class _FileInput(QWidget):
    def __init__(self, filt):
        super().__init__()
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)
        self.edit = QLineEdit(); self.filt = filt
        b = button('选择…', 'small', self._pick)
        lay.addWidget(self.edit, 1); lay.addWidget(b)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择文件', '', self.filt or '')
        if path:
            self.edit.setText(path)

    def text(self):
        return self.edit.text()

    def setText(self, t):
        self.edit.setText(t)


def fit_checkbox(parameter: str, checked=False) -> QCheckBox:
    # Identical captions keep the neighbouring parameter editors the same width.
    box = checkbox('参与拟合', checked, tip=f'勾选后拟合 {parameter}，取消勾选则固定为输入值')
    box.setAccessibleName(f'拟合 {parameter}')
    return box


def checkbox(text: str, checked=False, slot=None, tip='') -> QCheckBox:
    c = QCheckBox(text); c.setChecked(checked)
    if slot:
        c.toggled.connect(slot)
    if tip:
        c.setToolTip(tip)
    return c
