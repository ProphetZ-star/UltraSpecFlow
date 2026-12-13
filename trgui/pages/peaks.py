"""One delay slice, fitted in the current spectral unit."""
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (QCheckBox, QLabel, QComboBox, QFileDialog, QHeaderView, QLineEdit, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from ..widgets import Card, button, checkbox, label, sec, field, fmt, hbox, hr, parse_float
from ..plotting import spectral_title, CurvePlot, align_left_axes
from .. import style
from ..widgets import external_plot
from ..widgets import InitialDelegate, loaded_initial, NumberEdit, SourcePicker, mark_input, source_title
from .base import Page
from .comparison import table_stack
from .curve_results import CurveResults

# Same column order as the kinetics table: inputs, results, then 固定 last.
INIT_COL, VALUE_COL, ERR_COL, FIX_COL = 1, 2, 3, 4


class PeakPage(Page):
    def __init__(self, session, window):
        super().__init__(session, window)
        self.entry = self.result = self.key = self.unit = None
        self.loading = True
        outer = QVBoxLayout(self.center)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QSplitter(Qt.Vertical); content.setChildrenCollapsible(False); content.setHandleWidth(8)
        self.card = Card('光谱峰拟合')
        self.add = self.card.add_head(button('加入出图', 'small', self.add_figure, tip='光谱峰拟合'))
        self.curve, self.resid = CurvePlot(False), CurvePlot(False)
        self.resid.setXLink(self.curve)
        align_left_axes(self.curve, self.resid)
        self.resid.setMinimumHeight(98)
        self.resid.setMaximumHeight(145)
        self.curve.getPlotItem().getAxis('bottom').setStyle(showValues=False)
        self.card.add(external_plot(self.curve), 3)
        self.card.add(self.resid, 1)
        content.addWidget(self.card)
        box = Card('峰参数 · 初值留空自动估计')
        self.export = box.add_head(button('导出参数表…', 'small', self.export_csv))
        self.table = QTableWidget(0, 5)
        self.table.setItemDelegateForColumn(1, InitialDelegate(self.table))
        self.table.setHorizontalHeaderLabels(['参数', '初值', '拟合值', '标准误', '固定'])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.table.setColumnWidth(0, 184)
        self.table.horizontalHeader().setSectionResizeMode(FIX_COL, QHeaderView.ResizeToContents)
        table_stack(self, box)
        self.status = label('', 'quiet', wrap=True)
        self.warn = label('', 'warn', wrap=True)
        self.warn.hide()
        box.add(hbox(self.status, margins=(10, 3, 10, 2)), 0)
        box.add(hbox(self.warn, margins=(10, 0, 10, 3)), 0)
        content.addWidget(box)
        content.setSizes([470, 290])
        outer.addWidget(content)
        p = self.panel
        p.add(sec('光谱切片'))
        self.source = SourcePicker()
        self.source_field = field(source_title(self.source), self.source)
        p.add(self.source_field)
        self.source_note = p.add(label('每条光谱单独拟合，拟合用原始信号，不受探索页归一化影响。', 'quiet', wrap=True))
        self.source_note.hide()
        self.delay, self.width = NumberEdit(), NumberEdit('5')
        p.add(hbox(field('延时 (ps)', self.delay), field('半宽 (± %)', self.width)))
        self.lo, self.hi = NumberEdit(), NumberEdit()
        self.lo.setPlaceholderText('全谱'); self.hi.setPlaceholderText('全谱')
        self.unit_label = p.add(label('光谱范围'))
        p.add(hbox(self.lo, self.hi))
        p.add(hr())
        p.add(sec('峰模型'))
        self.n = QSpinBox(); self.n.setRange(1, 4)
        self.shape, self.base, self.weights = QComboBox(), QComboBox(), QComboBox()
        for box, items in [(self.shape, [('高斯', 'gaussian'), ('洛伦兹', 'lorentzian')]),
                           (self.base, [('常数', 'constant'), ('线性', 'linear'), ('无', 'none')]),
                           (self.weights, [('不加权', 'none'), ('按轮间标准误加权', 'sigma')])]:
            for text, value in items:
                box.addItem(text, value)
        p.add(hbox(field('峰数', self.n), field('峰型', self.shape)))
        p.add(field('基线', self.base))
        p.add(label('幅度可正可负。面积是扣除基线后的全峰有符号积分。各分量以零为基准。线性基线的截距取拟合区间中点。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('权重与数据'))
        p.add(field('权重', self.weights))
        self.skip_svd = checkbox('跳过 SVD 降噪步骤（推荐）', True,
                                 tip='降噪后的残差和标准误偏小；与动力学拟合一样，默认用不含 SVD 的数据')
        p.add(self.skip_svd)
        self.go = button('拟合光谱峰', 'primary', self.run)
        self.go.setToolTip('Ctrl+Enter')
        p.end(); self.batch = CurveResults(self,p,'peaks')
        self.n.valueChanged.connect(self.rebuild)
        self.base.currentIndexChanged.connect(self.rebuild)
        self.weights.currentIndexChanged.connect(self.edited)
        self.shape.currentIndexChanged.connect(self.edited)
        self.skip_svd.toggled.connect(self.edited)
        self.table.itemChanged.connect(self.edited)
        for field_ in (self.delay, self.width, self.lo, self.hi):
            field_.textChanged.connect(self.edited)
        self.delay.textChanged.connect(self._show_source)
        self.s.pinsChanged.connect(self._update_source)
        self.loading = False

    def rebuild(self, *_, initial=None, fixed=()):
        if self.loading or self.s.entry is None:
            return
        loaded = (set(initial) if initial is not None else
                  {k for i,k in enumerate(self.names) if self.table.item(i, INIT_COL).text()
                   == self.table.item(i, INIT_COL).data(Qt.UserRole)})
        if initial is None:
            initial = {k:self.table.item(i,INIT_COL).text() for i,k in enumerate(self.names)}
            fixed = {k for i,k in enumerate(self.names) if self.fixed_box(i).isChecked()}
        ds = self.data()
        wl, y = ds.wl_unit, ds.signal.unit
        rows = []
        for i in range(1, self.n.value()+1):
            for k, title, unit in [('center','中心',wl), ('fwhm','FWHM',wl),
                                   ('amp','幅度',y), ('area','面积',f'{y}·{wl}')]:
                rows.append((k+str(i), f'峰 {i} {title} ({unit})'))
        if self.base.currentData() != 'none':
            rows.append(('offset', f'截距 ({y})'))
        if self.base.currentData() == 'linear':
            rows.append(('slope', f'斜率 ({y}/{wl})'))
        self.names = [key for key, title in rows]
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(rows))
            for i, (key, title) in enumerate(rows):
                area = key.startswith('area')
                for j, value in [(0, title), (INIT_COL, str(initial.get(key, ''))), (VALUE_COL, '—'), (ERR_COL, '—')]:
                    it = QTableWidgetItem(value)
                    if j != INIT_COL or area:
                        it.setFlags(Qt.ItemIsEnabled)
                    if j == INIT_COL:
                        mark_input(it)
                        if key in loaded and not area:
                            loaded_initial(it, value)
                    self.table.setItem(i, j, it)
                # Reuse the row's box like the kinetics table: replacing a cell widget leaves the old one
                # painted until Qt deletes it.
                cell = self.table.cellWidget(i, FIX_COL)
                if cell is None:
                    check = QCheckBox()
                    check.toggled.connect(self.edited)
                    cell = QWidget(); lay = QVBoxLayout(cell); lay.setContentsMargins(0, 0, 0, 0); lay.setAlignment(Qt.AlignCenter)
                    lay.addWidget(check)
                    self.table.setCellWidget(i, FIX_COL, cell)
                check = cell.findChild(QCheckBox)
                with QSignalBlocker(check):
                    check.setChecked(key in fixed); check.setEnabled(not area)
        self.edited()

    def fixed_box(self, row) -> QCheckBox:
        return self.table.cellWidget(row, FIX_COL).findChild(QCheckBox)

    def data(self):
        """The data the peak fit sees: like the kinetics fit, without SVD denoising unless asked."""
        return self.s.fit_dataset(self.skip_svd.isChecked())

    def refresh(self):
        e = self.s.entry
        self.panel.setEnabled(e is not None)
        self.center.setEnabled(e is not None)
        if e is None:
            self.result = self.entry = None
            self.curve.reset(); self.resid.reset(); self.table.setRowCount(0)
            return
        ds = self.data()
        if self.entry is e and self.unit == ds.wl_unit:
            self._update_source()
            if self.batch.compare.active:
                return
            self.edited()
            return
        self.key = self.result = None
        self.batch.cfg = None
        self.entry, self.unit = e, ds.wl_unit
        self.loading = True
        self.unit_label.setText(f'光谱范围（起止，{self.unit}）')
        saved = (e.analysis or {}).get('peaks', {}).get('settings', {})
        changed = saved and saved.get('wl_unit') != self.unit
        if changed:
            saved = {}
        delay = self.s.fit_source('t')          # first visible delay pin in Explore, else the cursor
        if delay is None or not ds.t.min() <= delay <= ds.t.max():
            delay = float(ds.t[len(ds.t)//2])
        self.delay.setText(str(saved.get('delay', delay)))
        self.width.setText(str(100*saved.get('rel_width', .05)))
        for field_, val in zip((self.lo, self.hi), saved.get('bounds', (None, None))):
            field_.setText('' if val is None else str(val))
        self.n.setValue(saved.get('n', 1))
        for box, key, default in [(self.base,'baseline','constant'), (self.shape,'shape','gaussian'),
                                  (self.weights,'weights','none')]:
            box.setCurrentIndex(box.findData(saved.get(key, default)))
        self.skip_svd.setChecked(bool(saved.get('skip_svd', True)))
        self._update_source()
        self.loading = False
        self.rebuild(initial=saved.get('initial', {}), fixed=saved.get('fixed', []))
        if changed:
            self.warn.show()
            self.warn.setText('光谱单位已改变，请使用新单位重新选区和拟合')
        elif saved:
            record = e.analysis['peaks']
            if self.batch.valid(record):
                self.batch.compute([record['settings']], restore=True)
            else:
                self.warn.setText('数据已改变，请重新拟合')
                self.warn.show()

    def _update_source(self):
        if self.entry is None or self.entry is not self.s.entry:
            return
        self.source.set_sources(self.s.fit_sources('t'), self.data().t_unit, self._delay_value())
        self.source_field.findChild(QLabel).setText(source_title(self.source))
        self.source_note.setVisible(self.source.pins > 1)
        if not self.loading:
            self.batch.refresh()

    def _delay_value(self):
        try:
            return parse_float(self.delay.text(), True)
        except ValueError:
            return None

    def _show_source(self, *_):
        self.source.show_value(self._delay_value())

    def settings(self):
        initial, fixed = {}, []
        for i, key in enumerate(self.names):
            v = parse_float(self.table.item(i, INIT_COL).text(), True)
            if v is not None:
                initial[key] = v
            if self.fixed_box(i).isChecked():
                if v is None:
                    raise ValueError('固定参数需要填写初值')
                fixed.append(key)
        return dict(n=self.n.value(), baseline=self.base.currentData(), shape=self.shape.currentData(),
                    delay=parse_float(self.delay.text()), rel_width=parse_float(self.width.text())/100,
                    bounds=[parse_float(box.text(), True) for box in (self.lo, self.hi)],
                    initial=initial, fixed=fixed, weights=self.weights.currentData(), wl_unit=self.unit,
                    skip_svd=self.skip_svd.isChecked())

    def fingerprint(self):
        try:
            return self.s.data_key(self.entry, self.settings()) if self.s.entry is self.entry else None
        except ValueError:
            return None

    def current(self):
        return (self.result is not None and self.entry is self.s.entry and self.batch.cfg is not None
                and self.key == self.s.data_key(self.entry,self.batch.cfg))

    def edited(self, *_):
        if self.loading:
            return
        self.batch.refresh()
        if self.batch.compare.active:
            return
        if self.current():
            self.show_result(self.batch.cfg,self.result,self.key)
            return
        self.key = self.result = None
        self.add.setEnabled(False); self.export.setEnabled(False)
        self.status.setText('请按当前设置拟合后导出')
        self.warn.clear(); self.warn.hide()
        with QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                for j in (VALUE_COL, ERR_COL):
                    self.table.item(i,j).setText('—')
                    self.table.item(i,j).setToolTip('')
        self.preview()

    def preview(self):
        self.curve.legend_strip.hide()
        self.curve.reset(); self.resid.reset()
        ds = self.data()
        if ds is None:
            return
        self.curve.getPlotItem().getAxis('left').setLabel(ds.signal.label)
        self.resid.getPlotItem().getAxis('left').setLabel('残差')
        self.resid.getPlotItem().getAxis('bottom').setLabel(spectral_title(self.unit))
        r = self.result
        if r is None:
            self.card.setTitle('光谱峰拟合')
            try:
                delay, width = parse_float(self.delay.text()), parse_float(self.width.text())/100
                if ds.t.min() <= delay <= ds.t.max() and 0 <= width < float('inf'):
                    trace = self.s.peak_trace(delay, width, self.skip_svd.isChecked())
                    self.curve.line(trace['wl'], trace['y'], style.TEXT_2)
            except ValueError:
                pass
            return
        self.card.setTitle(f'光谱 · {r.delay:.6g} ps（{r.rows} 行）')
        self.curve.line(r.x, r.y, style.TEXT_2, width=0, symbol='o', name='观测')
        for i, part in enumerate(r.components):
            self.curve.line(r.x, part, style.PIN_COLORS[i], dash=True, name=f'峰 {i+1}')
        self.curve.line(r.x, r.total, style.BAD, 2, name='总拟合')
        self.curve.legend_strip.sync_curves()
        self.resid.line(r.x, r.y-r.total, style.ACCENT, 1)

    def run(self):
        if self.s.entry is None or self.batch.compare.active:
            return
        try:
            settings = self.settings()
        except ValueError:
            self.warn.show()
            self.warn.setText('请核对数值，并为所有固定项填写初值')
            return
        key, entry, ds = self.fingerprint(), self.entry, self.data()
        self.go.setEnabled(False)

        def done(r):
            self.go.setEnabled(True)
            if not any(e is entry for e in self.s.entries) or key != self.s.data_key(entry,settings):
                return
            self.s.record_peaks(settings,r,entry)
            self.batch.failed.pop((id(entry), self.batch.key(settings)), None)
            if entry is self.s.entry and self.entry is entry:
                self.batch.display(settings,r)

        def failed(message):
            self.go.setEnabled(True)
            if entry is self.s.entry and key == self.fingerprint():
                self.warn.show()
                self.warn.setText('拟合失败，请核对范围和初值。' + message.strip().splitlines()[-1].split(': ',1)[-1])

        self.s.run_async('光谱峰拟合', lambda: self.s.run_peaks(ds, settings), done, failed, report_failure=False)

    def show_result(self, settings, r, key):
        self.key, self.result = key, r
        self.add.setEnabled(True); self.export.setEnabled(True)
        with QSignalBlocker(self.table):
            for i,k in enumerate(self.names):
                for col, number, digits in ((VALUE_COL, r.values.get(k), 4), (ERR_COL, r.errors.get(k), 2)):
                    cell = self.table.item(i, col)
                    cell.setText(fmt(number, digits) or '—')
                    cell.setToolTip(str(number) if number is not None else '')
        desc = 'χ²ᵣ（按轮间标准误加权）' if r.weighted else '残差方差（未加权，信号²）'
        self.status.setText(f'{desc} = {r.chi:.6g} · {len(r.x)} 点')
        self.warn.setText('；'.join(r.warnings))
        self.warn.setVisible(bool(r.warnings))
        self.preview()

    def add_figure(self):
        if self.batch.compare.active or not self.current():
            self.s.message.emit('请先对当前数据重新拟合')
            return
        self.s.add_figure('peaks', self.batch.cfg, f'光谱峰拟合 · {self.result.delay:.6g} ps')

    def export_csv(self):
        if self.batch.compare.active or not self.current():
            self.s.message.emit('请先对当前数据重新拟合')
            return
        path, _ = QFileDialog.getSaveFileName(self.center, '导出峰参数', 'peaks.csv', 'CSV (*.csv)')
        if path and self.current():
            self.s.export_peaks(self.result, path, self.batch.cfg.get('skip_svd',True))
