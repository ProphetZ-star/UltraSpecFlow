"""Import: a queue of files with their series variables prefilled from the file names, a preview of the selected
file as it will be read, and the settings that become the dataset's import options."""
from __future__ import annotations

from threading import Event
from PySide6.QtWidgets import QMessageBox
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
                               QLineEdit, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.io import load, importer_for
from trcore.project import guess_series

from .. import style
from ..plotting import MapView
from ..session import default_template_for, quality_table
from ..widgets import Card, button, checkbox, field, hbox, hr, label, parse_float, sec
from ..log_text import log_text
from .base import Page

SIGNALS = [('TA · ΔA (mOD)', 'TA', 'ΔA', 'mOD'), ('TA · ΔA (OD)', 'TA', 'ΔA', 'OD'), ('TA · ΔT/T', 'TA', 'ΔT/T', ''),
           ('TRPL · PL (counts s⁻¹)', 'TRPL', 'PL intensity', 'counts s⁻¹'), ('TRPL · PL (a.u.)', 'TRPL', 'PL intensity', 'a.u.')]
SERIES = [('', '不分系列'), ('fluence', '通量系列（按通量排序）'), ('temperature', '温度系列'), ('power', '功率系列')]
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


class ImportPage(Page):
    title = '导入'
    needs_data = False

    def __init__(self, session, window):
        super().__init__(session, window)
        self.rows: list[dict] = []
        self._preview_version = 0
        self._syncing = False
        self._cancel = None
        lay = QVBoxLayout(self.center); lay.setContentsMargins(12, 12, 12, 12); lay.setSpacing(10)
        lay.addWidget(DropZone(self.add_files, self.pick_files))

        self.queue = Card('')
        head = hbox(sec('待导入'), None, button('移除选中', 'small', self.remove_selected),
                    button('清空队列', 'small', self.clear_queue), margins=(10, 6, 8, 4))
        self.queue.add(head, 0)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['文件', '识别', '通量 (µJ cm⁻²)', '温度 (K)', '状态'])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setMinimumSectionSize(44)
        for i, width in enumerate((190, 160, 104, 78, 70)):
            hh.resizeSection(i, width)
        self._file_auto = True
        hh.sectionResized.connect(self._manual_width)
        hh.geometriesChanged.connect(self._fit_file_width)
        self.table.itemSelectionChanged.connect(self.preview_selected)
        self.table.itemChanged.connect(self._cell_edited)
        self.table.setMinimumHeight(120)
        self.queue.add(self.table)

        self.preview = Card('预览 · 按右侧设置读取的结果')
        pv = QWidget(); pl = QHBoxLayout(pv); pl.setContentsMargins(10, 4, 10, 10); pl.setSpacing(12)
        info = QWidget(); il = QVBoxLayout(info); il.setContentsMargins(0, 0, 0, 0); il.setSpacing(6)
        self.pv_name = label('', 'title'); self.pv_summary = label('', 'lbl', wrap=True)
        self.pv_log = label('', 'quiet', wrap=True)
        self.pv_error = label('', 'bad', wrap=True); self.pv_error.hide()
        for w in (self.pv_name, self.pv_summary, self.pv_log, self.pv_error):
            il.addWidget(w)
        il.addWidget(label('表中的通量、温度从文件名识别，可直接改。识别不对时在右侧改格式、信号类型或轴方向，'
                           '预览立即按新设置重读。导入只读取文件，不会修改它。', 'quiet', wrap=True))
        il.addStretch(1)
        info.setMinimumWidth(260)
        self.pv_map = MapView(compact=True)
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
        p.add(sec('元数据 · 应用到这次导入的全部文件'))
        self.sample = QLineEdit(); p.add(field('样品', self.sample))
        self.excitation = QLineEdit(); self.excitation.setPlaceholderText('如 515')
        self.polar = QComboBox()
        for t in ['', '魔角', '∥', '⊥']:
            self.polar.addItem(t or '（不填）', t)
        p.add(hbox(field('激发 (nm)', self.excitation), field('偏振', self.polar)))
        self.series = QComboBox()
        for key, text in SERIES:
            self.series.addItem(text, key)
        p.add(field('加入系列', self.series))
        self.template = QComboBox()
        p.add(field('处理链', self.template))
        p.add(button('应用到同类文件', '', self.apply_to_kind))
        p.add(button('重导当前数据…', '', self.prepare_reimport))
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
        self.template.addItem('自动：Kerr → Kerr-默认，TA → TA-默认，TRPL → TRPL-默认', '*auto*')
        for name in self.s.project.templates:
            self.template.addItem(f'跟随模板 {name}（{self.s.template_users(name)} 个数据在用）', name)
        self.template.addItem('独立处理链（从空白开始）', '')
        i = self.template.findData(current); self.template.setCurrentIndex(max(0, i))
        self.template.blockSignals(False)
        self._update_go()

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
            g = guess_series(path)
            self.rows.append(dict(path=path, fmt='auto', opts={}, flu=g.get('fluence_uJcm2'), temp=g.get('temperature_K'),
                                  power=g.get('power_mW'), exc=g.get('excitation_nm'), pol=g.get('polarization'),
                                  status='就绪', error=''))
        self.fill_table()
        if self.rows and not self.table.selectedItems():
            self.table.selectRow(len(self.rows) - 1)
        if any(r.get('exc') for r in self.rows) and not self.excitation.text():
            self.excitation.setText(f'{[r["exc"] for r in self.rows if r.get("exc")][0]:g}')
        if any(r.get('flu') is not None for r in self.rows) and not self.series.currentData():
            self.series.setCurrentIndex(self.series.findData('fluence'))

    def _manual_width(self, column, old, new):
        if column == 0 and not getattr(self, '_resizing', False):
            self._file_auto = False

    def _fit_file_width(self):
        if self._file_auto:
            hh = self.table.horizontalHeader()
            rest = hh.length() - hh.sectionSize(0)
            self._resizing = True
            hh.resizeSection(0, max(152, self.table.viewport().width() - rest))
            self._resizing = False

    def fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            imp = self.importer(r['path'])
            kind = self.kind_text(r['path'])
            cells = [Path(r['path']).name, kind, '' if r['flu'] is None else f'{r["flu"]:g}',
                     '' if r['temp'] is None else f'{r["temp"]:g}', r['status']]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c in (0, 1, 4):
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if c == 0:
                    it.setToolTip(r['path'])
                if c == 4:
                    color = {'就绪': style.GOOD, '已导入': style.TEXT_3}.get(r['status'], style.BAD)
                    it.setForeground(QColor(color))
                    if r['error']:
                        it.setToolTip(r['error'])
                self.table.setItem(i, c, it)
        self.table.blockSignals(False)
        self._update_go()

    def _cell_edited(self, item):
        r = self.rows[item.row()]
        key = {2: 'flu', 3: 'temp'}.get(item.column())
        if key:
            try:
                r[key] = parse_float(item.text(), optional=True)
            except ValueError:
                item.setText('' if r[key] is None else f'{r[key]:g}')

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

    def kind_text(self, path):
        if self.importer(path) == 'kerr_h5':
            return 'Kerr HDF5 · TRPL · ps / 文件光谱轴'
        opts = self.options(path)
        return '矩阵 · {} · {} / {}'.format(opts.get('kind', 'TA'), opts.get('t_unit', '自动'), opts.get('wl_unit', '自动'))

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
        row.update(target=entry, fmt=entry.importer, opts=dict(entry.import_options), status='待重导')
        self.fill_table()
        self.table.selectRow(self.rows.index(row))
        self.preview_selected()

    def update_format_fields(self, path=None):
        fmt = self.importer(path) if path else self.fmt.currentData()
        for w in self.kerr_fields:
            w.setVisible(fmt == 'kerr_h5')
        for w in self.matrix_fields:
            w.setVisible(fmt != 'kerr_h5')

    def preview_selected(self):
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
                units = ds.meta.get('units_detected')
                self.pv_summary.setText(ds.summary() + f'\n信号：{ds.signal.label}'
                                        + (f'\n单位：{log_text(units)}（不对就在右侧改）' if units else ''))
                self.pv_log.setText(self._preview_log(ds))
                self.pv_log.setToolTip(ds.log[-1] if ds.log else '')
                self.pv_map.set_data(ds.aligned())
        def failed(message):
            if active():
                self.pv_summary.clear()
                self.pv_error.setText(message)
                self.pv_error.show()
                self.s.message.emit(f'预览失败：{message}')
        self.s.run_async('预览', lambda: self.s.read_source(path, imp, opts), done, failed, report_failure=False)

    @staticmethod
    def _preview_log(ds) -> str:
        """The import note in Chinese (WP8; the original is the tooltip), then the per-round quality table (WP3)."""
        from html import escape
        note = log_text(ds.log[-1]) if ds.log else ''
        return escape(note) + '<br>' + quality_table(ds)

    # ---- import -----------------------------------------------------------------------------------------------
    def do_import(self):
        todo = [r for r in self.rows if r['status'] != '已导入']
        if self._cancel is not None or not todo:
            return
        settings = [(r, self.importer(r['path']), self.options(r['path'])) for r in todo]
        series = self.series.currentData()
        meta_all = dict(sample=self.sample.text().strip(), polarization=self.polar.currentData())
        try:
            exc = parse_float(self.excitation.text(), optional=True)
        except ValueError:
            exc = None
        if exc is not None:
            meta_all['excitation_nm'] = exc
        tpl_choice = self.template.currentData()
        self.go.setEnabled(False)

        cancel = self._cancel = Event()
        project = self.s.project
        self.cancel_btn.show()
        self.center.setEnabled(False)
        self.panel.body.parentWidget().setEnabled(False)

        def work():
            out = []
            for r, imp, opts in settings:
                try:
                    if cancel.is_set():
                        break
                    ds = self.s.read_source(r['path'], imp, opts, cancel)
                    if cancel.is_set():
                        break
                    before = None
                    if r.get('target'):
                        try:
                            before = self.s.read_source(r['path'], r['target'].importer, r['target'].import_options, cancel)
                        except InterruptedError:
                            raise
                        except (OSError, ValueError):
                            pass  # The old settings may no longer fit a replacement file.
                    out.append((r, imp, opts, ds, before, ''))
                except InterruptedError:
                    break
                except Exception as e:
                    out.append((r, imp, opts, None, None, str(e)))
            return out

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
            for r, imp, opts, ds, before, err in results:
                if ds is None:
                    r['status'], r['error'] = '读取失败', err
                    continue
                tpl = default_template_for(imp, ds.kind) if tpl_choice == '*auto*' else tpl_choice
                meta = dict(meta_all)
                if r['flu'] is not None: meta['fluence_uJcm2'] = r['flu']
                if r['temp'] is not None: meta['temperature_K'] = r['temp']
                if r.get('pol') and not meta.get('polarization'): meta['polarization'] = r['pol']
                value = {'fluence': r['flu'], 'temperature': r['temp'], 'power': r.get('power')}.get(series)
                if r.get('target') is not None:
                    entry = r['target']
                    if not any(e is entry for e in self.s.entries):
                        continue
                    def summary(data):
                        counts = data.aux.get('frame_counts')
                        return data.summary() + (f' · 有效帧 {int(counts.sum())}' if counts is not None else '')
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
                    try:
                        entry = self.s.add_entry(r['path'], imp, opts, tpl, meta, series or '', value, loaded=ds)
                    except ValueError as exc:
                        r['status'], r['error'] = '读取失败', str(exc)
                        continue
                registered += 1
                r['status'] = '已导入'
                if first is None:
                    first = next(i for i, e in enumerate(self.s.entries) if e is entry)
            unlock()
            self.fill_table()
            self.preview_selected()
            self.s.entriesChanged.emit()
            if first is not None:
                self.s.set_current(first)
                self.s.message.emit(f'已导入 {registered} 个文件')
                self.win.show_page('explore')
            self.refresh()

        def failed(message):
            unlock()

        self.s.run_async('导入', work, done, failed)
