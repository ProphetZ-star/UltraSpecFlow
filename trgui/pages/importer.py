"""Import: a queue of files with their series variables prefilled from the file names, a preview of the selected
file as it will be read, and the settings that become the dataset's import options."""
from __future__ import annotations

from copy import deepcopy
from threading import Event
from PySide6.QtWidgets import QMessageBox
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
                               QLineEdit, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.io import load, importer_for
from trcore.series import batch_group, group_name
from ..session import source_units, AXES, FIELDS, convert, display, parse_name, point
from .metadata import CHOICES, MetadataDialog, bare_mode, field_label, filename_prefs, resolve, show_recommendation

from .. import style
from ..plotting import MapView
from ..session import Session, _stat, default_template_for, quality_table
from ..widgets import Card, ElidedLabel, Segmented, dataset_summary, button, checkbox, field, hbox, hr, label, parse_float, sec
from ..log_text import log_text
from .base import Page

SIGNALS = [('TA · ΔA (mOD)', 'TA', 'ΔA', 'mOD'), ('TA · ΔA (OD)', 'TA', 'ΔA', 'OD'), ('TA · ΔT/T', 'TA', 'ΔT/T', ''),
           ('TRPL · PL (counts s⁻¹)', 'TRPL', 'PL intensity', 'counts s⁻¹'), ('TRPL · PL (a.u.)', 'TRPL', 'PL intensity', 'a.u.')]
FILTER = '时间分辨数据 (*.h5 *.hdf5 *.csv *.txt *.dat *.tsv);;所有文件 (*)'


class DropZone(QFrame):
    def __init__(self, on_files, on_pick):
        super().__init__()
        self.on_files = on_files
        self.setAcceptDrops(True)
        self.setStyleSheet(f'QFrame {{ border: 2px dashed #b9cde9; background: #f5f8fd; border-radius: 10px; }}'
                           'QLabel { border: 0; background: transparent; }')
        self.setFixedHeight(64)
        lay = QHBoxLayout(self); lay.setContentsMargins(16, 0, 16, 0)
        lay.addStretch(1)
        lay.addWidget(label('拖入文件（Kerr Studio .h5、矩阵 .csv / .txt / .dat），或'))
        lay.addWidget(button('选择文件…', 'primary', on_pick))
        lay.addStretch(1)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.on_files([u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()])


class QueueHeader(QHeaderView):
    # Drag the shared edge, leaving both outside edges of the queue in place.
    def __init__(self, table):
        super().__init__(Qt.Horizontal, table)
        self.drag = None
        self.setMouseTracking(True)
        self.setStyleSheet('QHeaderView::section:!last {border-right: 1px solid #ced6e1;}')
        self.setToolTip('拖动表头分隔线调整相邻列宽')

    def edge(self, x):
        for i in range(self.count() - 1):
            if abs(x - self.sectionViewportPosition(i + 1)) <= 7:
                return i
        return None

    def mousePressEvent(self, event):
        x = event.position().x()
        i = self.edge(x)
        if event.button() == Qt.LeftButton and i is not None:
            self.drag = (i, x, self.sectionSize(i), self.sectionSize(i + 1))
            event.accept()
            return
        if x < self.sectionViewportPosition(self.count() - 1) + self.sectionSize(self.count() - 1) - 7:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self.drag is not None:
            i, start, left, right = self.drag
            limit = self.minimumSectionSize()
            shift = max(limit - left, min(right - limit, round(x - start)))
            # Shrink first so that Qt never needs a transient scrollbar.
            pair = [(i, left + shift), (i + 1, right - shift)]
            for column, width in sorted(pair, key=lambda p: p[1] - self.sectionSize(p[0])):
                self.resizeSection(column, width)
            return
        self.viewport().setCursor(Qt.SplitHCursor if self.edge(x) is not None else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self.drag is not None:
            self.drag = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.edge(event.position().x()) is None:
            return
        self.mousePressEvent(event)


class ImportPage(Page):
    title = '导入'
    needs_data = False

    def __init__(self, session, window):
        super().__init__(session, window)
        self.rows: list[dict] = []
        self._preview_version = 0
        self._preview_cancel = None
        self._preview_source = None
        self._syncing = False
        self._cancel = None
        lay = QVBoxLayout(self.center); lay.setContentsMargins(4, 8, 4, 8); lay.setSpacing(10)
        lay.addWidget(DropZone(self.add_files, self.pick_files))

        self.queue = Card('')
        self.recognize = checkbox('识别文件名', True)
        self.recognize.setToolTip('添加新文件时自动填写实验条件')
        head = hbox(sec('待导入'), self.recognize, button('元数据与系列…', 'small', self.metadata),
                    None, button('移除选中', 'small', self.remove_selected),
                    button('清空队列', 'small', self.clear_queue), margins=(10, 6, 8, 4))
        self.queue.add(head, 0)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeader(QueueHeader(self.table))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setTextElideMode(Qt.ElideMiddle)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setMinimumSectionSize(56)
        self.meta_keys = None
        self._file_auto = True
        self._set_columns([])
        hh.sectionResized.connect(self._manual_width)
        hh.geometriesChanged.connect(self._fit_file_width)
        self.table.itemSelectionChanged.connect(self.preview_selected)
        self.table.itemChanged.connect(self._cell_edited)
        self.table.setMinimumHeight(120)
        self.queue.add(self.table)

        self.preview = Card('导入预览')
        self.preview_scale = self.preview.add_head(Segmented([('linear','线性'), ('linlog','线性–对数')], 'linlog'))
        self.preview_scale.changed.connect(self.update_preview_scale)
        pv = QWidget(); pl = QHBoxLayout(pv); pl.setContentsMargins(10, 4, 10, 10); pl.setSpacing(12)
        info = QWidget(); il = QVBoxLayout(info); il.setContentsMargins(0, 0, 0, 0); il.setSpacing(6)
        self.pv_name = ElidedLabel('title'); self.pv_summary = label('', 'lbl', wrap=True)
        self.pv_log = label('', 'quiet', wrap=True)
        self.pv_error = label('', 'bad', wrap=True); self.pv_error.hide()
        for w in (self.pv_name, self.pv_summary, self.pv_log, self.pv_error):
            il.addWidget(w)
        self.pv_meta = label('', 'quiet', wrap=True)
        il.addWidget(self.pv_meta)
        il.addStretch(1)
        info.setMinimumWidth(260)
        self.pv_map = MapView(compact=True)
        self.pv_map.set_scale(self.preview_scale.value())
        pl.addWidget(info, 2); pl.addWidget(self.pv_map, 3)
        self.preview.add(pv)

        split = QSplitter(Qt.Vertical); split.setChildrenCollapsible(False)
        split.addWidget(self.queue); split.addWidget(self.preview)
        split.setSizes([155, 445])
        lay.addWidget(split, 1)
        self._build_panel()
        self.update_format_fields()

    # ---- right panel ------------------------------------------------------------------------------------------
    def _build_panel(self):
        p = self.panel
        p.add(sec('识别设置'))
        self.fmt = QComboBox()
        for key, text in [('auto', '自动（按扩展名）'), ('kerr_h5', 'Kerr Studio HDF5'), ('matrix', '通用矩阵 CSV / TXT')]:
            self.fmt.addItem(text, key)
        p.add(field('格式', self.fmt))
        self.signal = QComboBox()
        for text, *_ in SIGNALS:
            self.signal.addItem(text)
        self.matrix_fields = []
        self.matrix_fields.append(p.add(field('信号类型（矩阵文件）', self.signal)))
        self.orient = QComboBox()
        for key, text in [('auto', '自动'), ('rows_are_delays', '行 = 延时'), ('columns_are_delays', '列 = 延时')]:
            self.orient.addItem(text, key)
        self.matrix_fields.append(p.add(field('轴方向（矩阵文件）', self.orient)))
        self.t_unit = QComboBox()
        for key, text in [('auto', '自动'), ('fs', 'fs'), ('ps', 'ps'), ('ns', 'ns')]:
            self.t_unit.addItem(text, key)
        self.wl_unit = QComboBox()
        for key, text in [('auto', '自动'), ('nm', 'nm'), ('eV', 'eV'), ('cm⁻¹', 'cm⁻¹')]:
            self.wl_unit.addItem(text, key)
        for w in (self.t_unit, self.wl_unit):
            w.setToolTip('自动：按表头写的单位；没写时时间按 ps、光谱轴按 nm，预览会写明是不是“假定”的')
            w.setMinimumContentsLength(4); w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.matrix_fields.append(p.add(hbox(field('时间单位', self.t_unit), field('光谱轴单位', self.wl_unit))))
        p.add(hr())
        self.kerr_fields = [p.add(sec('Kerr 逐帧筛选'))]
        self.k_sat = checkbox('剔除饱和像素', True)
        self.k_unstable = checkbox('剔除 CCD 温度未稳定的帧')
        self.k_pos = QLineEdit(); self.k_pos.setPlaceholderText('空 = 不按位移剔除')
        for w in (self.k_sat, self.k_unstable):
            self.kerr_fields.append(p.add(w))
        self.kerr_fields.append(p.add(field('位移容差 (µm)', self.k_pos)))
        self.kerr_fields.append(p.add(label('这三项需要单帧数据，所以在导入时完成；阈值存进项目，改了会重读原始帧。'
                    '扣背景和除 R(λ) 在处理链的“仪器校正”里。', 'quiet', wrap=True)))
        p.add(hr())
        p.add(sec('元数据与系列'))
        self.bare = QComboBox()
        self.bare.addItem('脉冲能量 (µJ)', 'energy')
        self.bare.addItem('通量 (µJ cm⁻²)', 'fluence')
        self.bare.setCurrentIndex(self.bare.findData(bare_mode()))
        self.bare.setToolTip('只影响待导入文件。已标明面积或写有 fluence、通量的始终按通量读取。')
        self.bare.currentIndexChanged.connect(self.change_bare)
        p.add(field('文件名中不带面积的 µJ 视为', self.bare))
        p.add(label('以下三项仅补空，保留逐文件设置。', 'quiet'))
        self.sample = QLineEdit(); p.add(field('样品', self.sample))
        self.excitation = QLineEdit(); self.excitation.setPlaceholderText('如 515')
        self.polar = QComboBox()
        for t in ['', '魔角', '∥', '⊥']:
            self.polar.addItem(t or '（不填）', t)
        p.add(hbox(field('激发 (nm)', self.excitation), field('偏振', self.polar)))
        self.series = QComboBox()
        self.series.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for key, text in CHOICES:
            self.series.addItem(text, key)
        p.add(field('加入系列', self.series))
        self.series.currentIndexChanged.connect(self.metadata_preview)
        self.sample.textChanged.connect(self.metadata_preview)
        self.excitation.textChanged.connect(self.metadata_preview)
        self.polar.currentIndexChanged.connect(self.metadata_preview)
        self.template = QComboBox()
        p.add(field('处理链', self.template))
        p.add(button('应用到同类文件', '', self.apply_to_kind))
        self.reimport = p.add(button('重导当前数据…', '', self.prepare_reimport))
        self.reimport.setEnabled(self.s.entry is not None)
        self.s.currentChanged.connect(lambda *_: self.reimport.setEnabled(self.s.entry is not None))
        p.end()
        self.go = button('导入', 'primary', self.do_import)
        p.add_foot(self.go)
        self.cancel_btn = button('取消导入', '', lambda: self._cancel and self._cancel.set())
        self.cancel_btn.hide()
        p.add_foot(self.cancel_btn)
        for w in (self.fmt, self.signal, self.orient, self.t_unit, self.wl_unit):
            w.currentIndexChanged.connect(self.settings_changed)
        for w in (self.k_sat, self.k_unstable):
            w.toggled.connect(self.settings_changed)
        self.k_pos.editingFinished.connect(self.settings_changed)

    def refresh(self):
        current = self.template.currentData()
        self.template.blockSignals(True); self.template.clear()
        self.template.addItem('自动（按数据类型选用默认模板）', '*auto*')
        for name in self.s.project.templates:
            self.template.addItem(f'跟随模板 {name}（{self.s.template_users(name)} 个数据在用）', name)
        self.template.addItem('独立处理链（从空白开始）', '')
        i = self.template.findData(current); self.template.setCurrentIndex(max(0, i))
        self.template.blockSignals(False)
        self._follow_project()
        self._update_go()

    def _follow_project(self):
        """The queue follows the project: a file whose data were removed (or a project without it) can be imported
        again, and a re-import whose data were removed becomes an ordinary import."""
        if self._cancel is not None:
            return                      # an import in progress sets the rows itself
        here = {str(Path(e.path(self.s.project.base)).resolve()) for e in self.s.entries}
        changed = False
        for r in self.rows:
            if r.get('target') is not None and not any(e is r['target'] for e in self.s.entries):
                r.pop('target'); r['status'], r['error'] = '就绪', ''
                changed = True
            elif r['status'] == '已导入' and r['path'] not in here:
                r['status'], r['error'] = '就绪', ''
                changed = True
        if changed:
            self.fill_table()
            self.metadata_preview()

    # ---- queue ----------------------------------------------------------------------------------------------
    def pick_files(self):
        if self._cancel is not None:
            return
        paths, _ = QFileDialog.getOpenFileNames(self.center, '选择数据文件', '', FILTER)
        self.add_files(paths)

    def add_files(self, paths):
        known = {r['path'] for r in self.rows}
        for path in paths:
            path = str(Path(path).resolve())
            if path in known or not Path(path).is_file():
                continue
            known.add(path)
            automatic = self.recognize.isChecked()
            meta, notes = parse_name(path, bare_uj=self.bare.currentData()) if automatic else ({}, [])
            self.rows.append(dict(path=path, fmt='auto', opts={}, meta=meta, notes=notes, automatic=automatic, manual=set(), status='就绪', error=''))
        self.fill_table()
        if self.rows and not self.table.selectedItems():
            self.table.selectRow(len(self.rows) - 1)
        self.metadata_preview()

    def change_bare(self):
        mode = self.bare.currentData()
        filename_prefs().setValue('bare_uj', mode)
        for row in self.queue_rows():
            if not row.get('automatic'):
                continue
            meta, notes = parse_name(row['path'], bare_uj=mode)
            # Do not undo hand corrections, template mappings or unrelated metadata.
            if row['manual'].intersection(('fluence_uJcm2', 'energy_uJ')):
                if any('未标面积' in msg for msg in notes):
                    notes = [msg for msg in notes if '未标面积' not in msg] + ['能量或通量已手动校对，保留原值']
            else:
                for key in ('fluence_uJcm2', 'energy_uJ'):
                    row['meta'].pop(key, None)
                    if key in meta:
                        row['meta'][key] = meta[key]
            row['notes'] = notes
        self.fill_table()
        self.metadata_preview()

    def queue_rows(self):
        return [r for r in self.rows if r['status'] != '已导入' and not r.get('target')]

    def metadata(self):
        rows = self.queue_rows()
        if not rows:
            self.s.message.emit('请先加入新文件，已导入的数据请在分析 → 系列汇总中修改')
            return
        dialog = MetadataDialog(self.center, self.with_kind(rows), self.series.currentData())
        if dialog.exec():
            for r, edited in zip(rows, dialog.rows):
                r.update(meta=edited['meta'], notes=edited['notes'], automatic=edited['automatic'],
                         manual=edited['manual'])
            self.series.setCurrentIndex(self.series.findData(dialog.choice.currentData()))
            self.fill_table()
            self.metadata_preview()
        dialog.deleteLater()

    def with_kind(self, rows):
        return [dict(r, kind=(r['fmt'] if r['fmt'] != 'auto' else importer_for(r['path']),
                              r['opts'].get('kind', 'TA'))) for r in rows]

    def pending_rows(self):
        defaults = dict(sample=self.sample.text().strip(), polarization=self.polar.currentData(),
                        excitation_nm=convert('excitation_nm', self.excitation.text()))
        defaults = {k: v for k, v in defaults.items() if v not in ('', None)}
        return [dict(r, meta={**defaults, **r['meta']}) for r in self.queue_rows()]

    def metadata_preview(self):
        r = self._selected()
        rows = self.queue_rows()
        try:
            pending = self.with_kind(self.pending_rows())
        except ValueError:
            pending = []
            self.series.setItemText(self.series.findData('auto'), '自动推荐：请检查激发波长')
        else:
            show_recommendation(self.series, resolve(pending, 'auto'))
        if not r:
            self.pv_meta.clear()
            return
        info = '  ·  '.join(f'{field_label(k)} {display(r["meta"][k])}' for k in FIELDS if k in r['meta'])
        if pending and r in rows:
            axis = resolve(pending, self.series.currentData())[rows.index(r)]
            info = ('建议按' + AXES[axis][1] + '分组' if axis else '未分组') + '  ·  ' + info
        self.pv_meta.setText((info or '可在“元数据与系列”中填写实验条件') +
                             ('\n' + '，'.join(r['notes']) if r['notes'] else ''))

    def _set_columns(self, keys):
        """Queue columns: file, recognition, then only the conditions some file has, then status."""
        if keys == self.meta_keys:
            return
        hh = self.table.horizontalHeader()
        first = self.meta_keys is None
        old = {k: hh.sectionSize(i + 2) for i, k in enumerate(self.meta_keys or [])}
        fixed = (160, 70) if first else (hh.sectionSize(1), hh.sectionSize(hh.count() - 1))
        self.meta_keys = list(keys)
        self._resizing = True
        self.table.setColumnCount(3 + len(keys))
        self.table.setHorizontalHeaderLabels(['文件', '识别'] + [field_label(k) for k in keys] + ['状态'])
        self.table.horizontalHeaderItem(1).setToolTip('时间 / 光谱轴。* 表示文件未注明，使用假定单位。')
        for i, k in enumerate(keys, 2):
            self.table.horizontalHeaderItem(i).setToolTip('双击单元格修改；更多条件见“元数据与系列…”')
            hh.resizeSection(i, old.get(k) or max(78, hh.sectionSizeFromContents(i).width() + 12))
        hh.resizeSection(1, fixed[0])
        hh.resizeSection(hh.count() - 1, fixed[1])
        if first:
            hh.resizeSection(0, 190)
        self._resizing = False
        if not first:
            self._fit_file_width()

    def _manual_width(self, column, old, new):
        if column == 0 and not getattr(self, '_resizing', False) and self.table.horizontalHeader().drag is None:
            self._file_auto = False

    def _fit_file_width(self):
        if self._file_auto and not getattr(self, '_resizing', False) and self.table.horizontalHeader().drag is None:
            hh = self.table.horizontalHeader()
            rest = hh.length() - hh.sectionSize(0)
            self._resizing = True
            available = self.table.viewport().width()
            minimum = hh.minimumSectionSize()
            if available >= minimum * hh.count():
                # On a narrower window, reclaim space from the widest columns once the file column is
                # down to a readable width (names are elided in the middle, so their endings stay visible).
                floor = max(minimum, min(150, available - minimum * (hh.count() - 1)))
                for i in sorted(range(1, hh.count()), key=hh.sectionSize, reverse=True):
                    excess = rest + floor - available
                    if excess <= 0:
                        break
                    take = min(excess, hh.sectionSize(i) - minimum)
                    hh.resizeSection(i, hh.sectionSize(i) - take)
                    rest -= take
                hh.resizeSection(0, available - rest)
            self._resizing = False

    def fill_table(self):
        self.table.blockSignals(True)
        # Experimental conditions that at least one file has; the sample name stays in the preview and dialog.
        self._set_columns([key for key, _, _ in AXES.values() if key != 'sample'
                           and any(r['meta'].get(key) not in ('', None) for r in self.rows)])
        self.table.setRowCount(len(self.rows))
        probes = []
        for i, r in enumerate(self.rows):
            key = self.unit_key(r)
            if r.get('unit_key') != key:
                r.update(unit_key=key, units=None, unit_error='')
                probes.append((r, key))
            kind = self.kind_text(r)
            cells = ([Path(r['path']).name, kind] + [display(r['meta'].get(k)) for k in self.meta_keys]
                     + [r['status']])
            last = len(cells) - 1
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c in (0, 1, last) or r.get('target') or r['status'] == '已导入':
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if c == 0:
                    it.setToolTip(r['path'])
                if c == 1:
                    it.setToolTip(self.unit_tip(r))
                if c == last:
                    color = {'就绪': style.GOOD, '已导入': style.TEXT_3}.get(r['status'], style.BAD)
                    it.setForeground(QColor(color))
                    if r['error']:
                        it.setToolTip(r['error'])
                self.table.setItem(i, c, it)
        self.table.blockSignals(False)
        self._update_go()
        if probes:
            self.probe_units(probes)

    def _cell_edited(self, item):
        r = self.rows[item.row()]
        c = item.column() - 2
        key = self.meta_keys[c] if 0 <= c < len(self.meta_keys) else None
        if key:
            try:
                value = convert(key, item.text())
                r['manual'].add(key)
                if value is None:
                    r['meta'].pop(key, None)
                else:
                    r['meta'][key] = value
            except ValueError as exc:
                self.s.message.emit(str(exc))
            self.table.blockSignals(True)
            item.setText(display(r['meta'].get(key)))
            self.table.blockSignals(False)
            self.metadata_preview()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for i in rows:
            self.rows.pop(i)
        self.fill_table()
        self.preview_selected()

    def clear_queue(self):
        self.rows = []
        self.fill_table()
        self.preview_selected()

    def _update_go(self):
        n = sum(1 for r in self.rows if r['status'] != '已导入')
        self.go.setText(f'导入队列中 {n} 个文件' if n else '导入')
        self.go.setEnabled(n > 0 and self._cancel is None)

    # ---- settings → import options --------------------------------------------------------------------------
    def importer(self, path):
        f = next(r['fmt'] for r in self.rows if r['path'] == path)
        return importer_for(path) if f == 'auto' else f

    @staticmethod
    def unit_key(row):
        opts = row['opts']
        fmt = row['fmt'] if row['fmt'] != 'auto' else importer_for(row['path'])
        return (row['path'], fmt, opts.get('orientation', 'auto'),
                opts.get('t_unit', 'auto'), opts.get('wl_unit', 'auto'))

    @staticmethod
    def kind_text(row):
        prefix = ('Kerr HDF5 · TRPL' if row['unit_key'][1] == 'kerr_h5'
                  else '矩阵 · ' + row['opts'].get('kind', 'TA'))
        units = ' / '.join(row['units']) if row.get('units') else ('待核对' if row.get('unit_error') else '读取中…')
        return prefix + ' · ' + units

    def unit_tip(self, row):
        text = self.kind_text(row)
        if row.get('unit_error'):
            return text + '\n' + row['unit_error']
        return text + '\n时间 / 光谱轴。* 表示文件未注明，使用假定单位。时间导入后统一换算为 ps。'

    def probe_units(self, probes):
        def work():
            out = []
            for row, key in probes:
                try:
                    out.append((row, key, source_units(*key), ''))
                except Exception as exc:
                    out.append((row, key, None, str(exc)))
            return out

        def done(results):
            indices = {id(r): i for i, r in enumerate(self.rows)}
            for row, key, units, error in results:
                if id(row) in indices and row.get('unit_key') == key and not row.get('units'):
                    row.update(units=units, unit_error=error)
                    self.update_units(indices[id(row)], row)
        self.s.run_async('识别单位', work, done, report_failure=False)

    def update_units(self, index, row):
        item = self.table.item(index, 1)
        item.setText(self.kind_text(row))
        item.setToolTip(self.unit_tip(row))

    def options(self, path):
        return dict(next(r['opts'] for r in self.rows if r['path'] == path))

    def _widget_options(self, path) -> dict:
        if self.importer(path) == 'kerr_h5':
            opts = dict(exclude_saturated=self.k_sat.isChecked(), exclude_unstable=self.k_unstable.isChecked())
            try:
                tol = parse_float(self.k_pos.text(), optional=True)
            except ValueError:
                tol = None
            if tol is not None:
                opts['position_tolerance_um'] = tol
            return opts
        _, kind, name, unit = SIGNALS[self.signal.currentIndex()]
        opts = dict(kind=kind, orientation=self.orient.currentData(), signal=dict(name=name, unit=unit))
        if self.t_unit.currentData() != 'auto':
            opts['t_unit'] = self.t_unit.currentData()
        if self.wl_unit.currentData() != 'auto':
            opts['wl_unit'] = self.wl_unit.currentData()
        return opts

    def _selected(self):
        indices = self.table.selectionModel().selectedRows()
        return self.rows[indices[0].row()] if indices and indices[0].row() < len(self.rows) else None

    def settings_changed(self):
        row = self._selected()
        if self._syncing or row is None:
            return
        if self._cancel is not None or row['status'] == '已导入':
            self._show_settings(row)
            return
        row['fmt'] = self.fmt.currentData()
        row['opts'] = self._widget_options(row['path'])
        self.fill_table()
        self.preview_selected()

    def apply_to_kind(self):
        row = self._selected()
        if not row:
            return
        for other in self.rows:
            if other['status'] != '已导入' and self.importer(other['path']) == self.importer(row['path']):
                other['opts'] = row['opts'].copy()
        self.fill_table()
        self.metadata_preview()

    def _show_settings(self, row):
        opts = row['opts']
        self._syncing = True
        try:
            for widget, value in [(self.fmt, row['fmt']), (self.orient, opts.get('orientation', 'auto')),
                                  (self.t_unit, opts.get('t_unit', 'auto')), (self.wl_unit, opts.get('wl_unit', 'auto'))]:
                widget.setCurrentIndex(max(0, widget.findData(value)))
            signal = opts.get('signal', {})
            self.signal.setCurrentIndex(next((i for i, (_, kind, name, unit) in enumerate(SIGNALS)
                if kind == opts.get('kind', 'TA') and name == signal.get('name') and unit == signal.get('unit')), 0))
            self.k_sat.setChecked(opts.get('exclude_saturated', True))
            self.k_unstable.setChecked(opts.get('exclude_unstable', False))
            self.k_pos.setText(str(opts.get('position_tolerance_um', '')))
        finally:
            self._syncing = False

    def prepare_reimport(self):
        entry = self.s.entry
        if entry is None:
            return
        path = str(entry.path(self.s.project.base))
        if not Path(path).is_file():
            self.s.message.emit('源文件不存在，请先重新定位文件')
            return
        self.add_files([path])
        row = next(r for r in self.rows if r['path'] == path)
        row.update(target=entry, meta=dict(entry.meta), notes=['重导保留项目元数据'], fmt=entry.importer, opts=dict(entry.import_options), status='待重导')
        self.fill_table()
        self.table.selectRow(self.rows.index(row))
        self.preview_selected()

    def update_format_fields(self, path=None):
        fmt = self.importer(path) if path else self.fmt.currentData()
        for w in self.kerr_fields:
            w.setVisible(fmt == 'kerr_h5')
        for w in self.matrix_fields:
            w.setVisible(fmt != 'kerr_h5')

    def update_preview_scale(self, mode):
        self.pv_map.set_scale(mode)
        self.pv_map.set_data(self.pv_map.ds)

    def preview_selected(self, *, loaded=None):
        self.metadata_preview()
        if self._preview_cancel is not None:
            self._preview_cancel.set()
        self._preview_source = None
        self._preview_version += 1
        version = self._preview_version
        row = self._selected()
        self.update_format_fields(row['path'] if row else None)
        editable = row is not None and row['status'] != '已导入'
        for widget in (self.fmt, *self.kerr_fields, *self.matrix_fields):
            widget.setEnabled(editable)
        self.pv_log.setToolTip('')
        self.pv_error.clear()
        self.pv_error.hide()
        if row is None:
            self.pv_name.clear()
            self.pv_summary.clear()
            self.pv_log.clear()
            self.pv_map.set_data(None)
            return
        self._show_settings(row)
        path = row['path']
        imp, opts = self.importer(path), self.options(path)
        self.pv_name.setText(Path(path).name)
        self.pv_summary.setText('正在读取…')
        self.pv_error.hide()
        self.pv_log.clear()
        self.pv_map.set_data(None)
        def active():
            return version == self._preview_version and self._selected() is row
        def done(ds):
            if active():
                row.update(units=ds.meta.get('source_units', (ds.t_unit, ds.wl_unit)), unit_error='')
                self.update_units(self.rows.index(row), row)
                units = ds.meta.get('units_detected')
                self.pv_summary.setText(dataset_summary(ds) + f'\n信号：{ds.signal.label}'
                                        + (f'\n单位：{log_text(units)}（不对就在右侧改）' if units else ''))
                self.pv_log.setText(self._preview_log(ds))
                self.pv_log.setToolTip(ds.log[-1] if ds.log else '')
                self.pv_map.set_data(ds.aligned())
                self._preview_source = (path, imp, opts, ds)
        def failed(message):
            if active():
                self.pv_summary.clear()
                self.pv_error.setText(message)
                self.pv_error.show()
                self.s.message.emit(f'预览失败：{message}')
        if loaded is not None:
            done(loaded)
            return
        token = self._preview_cancel = Event()

        def read_preview():
            if token.is_set():
                raise InterruptedError()
            ds = self.s.read_source(path, imp, opts, token if imp == 'kerr_h5' else None)
            if not token.is_set():
                _ = ds.z  # compute the immutable preview mean off the GUI thread
            return ds

        self.s.run_async('预览', read_preview, done, failed, report_failure=False)

    @staticmethod
    def _preview_log(ds) -> str:
        """The import note in Chinese (WP8; the original is the tooltip), then the per-round quality table (WP3)."""
        from html import escape
        note = log_text(ds.log[-1]) if ds.log else ''
        if ds.meta.get('importer') == 'matrix':
            return '行是延时，列是光谱轴' if ds.meta.get('orientation') == 'rows_are_delays' else '行是光谱轴，列是延时'
        return escape(note) + '<br>' + quality_table(ds)

    # ---- import -----------------------------------------------------------------------------------------------
    def do_import(self):
        todo = [r for r in self.rows if r['status'] != '已导入']
        if self._cancel is not None or not todo:
            return
        settings = [(r, self.unit_key(r)[1], dict(r['opts'])) for r in todo]
        choice = self.series.currentData()
        try:
            pending = self.pending_rows()
        except ValueError as exc:
            self.s.message.emit(str(exc))
            return
        axes = resolve(self.with_kind(pending), choice)
        # Each import batch of ungrouped data starts as its own group (系列名 '未分组 N') when the project
        # already has ungrouped data; a 系列名 given in the metadata is kept.
        batch = batch_group(self.s.entries, self.s.empty_groups)
        for r, a in zip(pending, axes):
            if batch and (a not in AXES or point(r['meta'], a) in (None, '')) and not group_name(r['meta']):
                r['meta']['group'] = batch
        prepared = {r['path']: (r['meta'], a) for r, a in zip(pending, axes)}
        tpl_choice = self.template.currentData()
        self.go.setEnabled(False)

        cancel = self._cancel = Event()
        project = self.s.project
        self.cancel_btn.show()
        self.center.setEnabled(False)
        self.panel.body.parentWidget().setEnabled(False)

        templates = deepcopy(project.templates)
        budget = self.s.raw_cache_bytes
        selected = self._selected()
        preview = self._preview_source
        self._preview_version += 1
        if self._preview_cancel:
            self._preview_cancel.set()

        def work():
            # A private staging session bounds raw memory while the window's
            # project and its caches remain exclusively owned by the UI thread.
            staged = Session(budget)
            staged.project.templates = templates
            out, first, warning, selected_data = [], None, '', None
            for i, (r, imp, opts) in enumerate(settings, 1):
                if cancel.is_set():
                    break
                path = r['path']
                if i == 1 or i % 10 == 0 or i == len(settings):
                    self.s.message.emit(f'正在读取 {i}/{len(settings)} · {Path(path).name}')
                try:
                    if (imp == 'kerr_h5' and preview and preview[:3] == (path, imp, opts)
                            and preview[3].meta['source_stat_at_read'] == _stat(path)):
                        ds = preview[3]
                    else:
                        ds = self.s.read_source(path, imp, opts, cancel)
                    if cancel.is_set():
                        break
                    units = ds.meta.get('source_units', (ds.t_unit, ds.wl_unit))
                    stamp = ds.meta['source_stat_at_read']
                    if r is selected:
                        selected_data = ds
                        _ = ds.z
                    before = None
                    if r.get('target'):
                        try:
                            before = self.s.read_source(path, r['target'].importer, r['target'].import_options, cancel)
                        except (OSError, ValueError):
                            if cancel.is_set():
                                break
                        item = ds
                    else:
                        tpl = default_template_for(imp, ds.kind) if tpl_choice == '*auto*' else tpl_choice
                        meta, series = prepared[path]
                        value = point(meta, series)
                        item = staged.add_entry(path, imp, opts, tpl, meta, series,
                                                value if isinstance(value, (int, float)) else None, loaded=ds)
                        if first is None:
                            first = (item, ds)
                    out.append((r, imp, opts, item, before, stamp, units, ''))
                except InterruptedError:
                    break
                except Exception as e:
                    out.append((r, imp, opts, None, None, None, None, str(e)))
            if first and not cancel.is_set():
                entry, raw = first
                self.s.message.emit('正在后台处理首个数据集 · ' + staged.name_of(entry))
                try:
                    # Reinsert the first file if a large batch has evicted it.
                    staged.raw_cache_bytes = max(budget, staged._bytes(raw))
                    staged.accept_import(entry, raw, entry.importer, entry.import_options)
                    result = staged.processed(entry=entry, cancel=cancel)
                    _ = result.z
                except Exception as exc:
                    warning = str(exc)
            return out, staged._raw, staged._proc, warning, selected_data

        def unlock():
            self._cancel = None
            self.cancel_btn.hide()
            self.center.setEnabled(True)
            self.panel.body.parentWidget().setEnabled(True)
            self._update_go()

        def done(results):
            first = None
            registered = 0
            if self.s.project is not project:
                unlock()
                self.refresh()
                return
            rows, raw_cache, processed_cache, warning, selected_data = results
            for key, data in raw_cache.items():
                self.s.cache_raw(key, data)
            for key, data in processed_cache.items():
                self.s.cache_processed(key, data)
            for r, imp, opts, item, before, stamp, units, err in rows:
                if item is None:
                    r['status'], r['error'] = '读取失败', err
                    continue
                r.update(units=units, unit_error='')
                if r.get('target') is not None:
                    ds = item
                    entry = r['target']
                    if not any(e is entry for e in self.s.entries):
                        continue
                    def summary(data):
                        counts = data.aux.get('frame_counts')
                        return dataset_summary(data) + (f' · 有效帧 {int(counts.sum())}' if counts is not None else '')
                    previous = summary(before) if before is not None else '原设置已无法读取当前文件'
                    details = f'原设置（按当前源文件）：{previous}\n新设置：{summary(ds)}'
                    if entry.sha256 != ds.meta['source_sha256']:
                        details += '\n源文件内容与项目记录不同，确认后更新文件指纹。'
                    if QMessageBox.question(self.center, '确认重导', details) != QMessageBox.Yes:
                        continue
                    try:
                        self.s.accept_import(entry, ds, imp, opts)
                    except ValueError as exc:
                        r['status'], r['error'] = '读取失败', str(exc)
                        continue
                    self.s.recipeChanged.emit()
                    self.s.figuresChanged.emit()
                    r.pop('target', None)
                else:
                    if stamp != _stat(r['path']):
                        r['status'], r['error'] = '读取失败', '读取后源文件已改变或移除，请重新导入'
                        continue
                    entry = item
                    self.s.entries.append(entry)
                    self.s.dirty = True
                    r['meta'] = prepared[r['path']][0]
                registered += 1
                r['status'] = '已导入'
                if first is None:
                    first = next(i for i, e in enumerate(self.s.entries) if e is entry)
            unlock()
            self.fill_table()
            # Reuse the selected source even if the user started the import
            # before its initial preview finished. Never launch a third read.
            if selected is self._selected() and selected_data is not None and selected['status'] == '已导入':
                self.preview_selected(loaded=selected_data)
            elif self._preview_source is None or selected is not self._selected():
                self.preview_selected()
            else:
                self.metadata_preview()
            self.s.entriesChanged.emit()
            if cancel.is_set():
                self.s.message.emit(f'已取消，已导入 {registered} 个文件')
            elif warning:
                self.s.message.emit(f'已导入 {registered} 个文件，首个文件预处理失败：{warning}')
            elif first is not None:
                self.s.set_current(first)
                self.s.message.emit(f'已导入 {registered} 个文件')
                self.win.show_page('explore')
            self.refresh()

        def failed(message):
            unlock()

        self.s.run_async('导入', work, done, failed)
