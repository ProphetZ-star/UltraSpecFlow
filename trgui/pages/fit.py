"""Fit: one wavelength window of the dataset in view, fitted with an exponential (n components), stretched or
bimolecular model convolved with a Gaussian or measured IRF. Each round in use is refitted on its own for a
between-round standard error. The parameter table takes starting values and which parameters to hold fixed."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QLabel, QComboBox, QFileDialog, QHeaderView, QLineEdit, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.export import fit_table
from trcore.slices import kinetics

from .. import style
from ..widgets import external_plot, InitialDelegate, loaded_initial, NumberEdit, SourcePicker, mark_input, source_title
from ..log_text import log_text
from ..plotting import CurvePlot, align_left_axes, spectral_title
from ..widgets import (Card, Segmented, button, checkbox, field, fit_checkbox, fmt, hbox, hr, label, parse_float, sec)
from .base import Page, Switch
from .peaks import PeakPage
from .comparison import table_stack
from .curve_results import CurveResults
from PySide6.QtWidgets import QStackedWidget

FIX_COL = 5
OFFSET_CHOICES = [('pre_t0', '零点前平均（固定）'), ('free', '拟合'), ('none', '无')]
PARAM_TITLES = {'t0': 't₀', 'fwhm': 'IRF FWHM', 'offset': '偏置', 'beta': 'β', 'k': 'k（双分子）'}


def _number(value):
    # Round-trip even narrow windows at a channel boundary.
    return '' if value is None else str(value)


class FitPage(Page):
    title = '拟合'

    def __init__(self, session, window):
        super().__init__(session, window)
        self._entry_seen = None
        self._unit = None
        self._unit_blocked = False
        self._syncing = False
        self.result = None
        self.result_key = None
        self._expired = False
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8)
        content = QSplitter(Qt.Vertical); content.setChildrenCollapsible(False); content.setHandleWidth(8)

        self.curve_card = Card('动力学与拟合')
        self.fig_btn = self.curve_card.add_head(button('加入出图', 'small', self.add_figure, tip='动力学拟合与残差'))
        self.curve = CurvePlot(time_axis=True)
        self.resid = CurvePlot(time_axis=True)
        self.resid.setMinimumHeight(98)
        self.resid.setMaximumHeight(150)
        self.resid.setXLink(self.curve)
        align_left_axes(self.curve, self.resid)
        self.curve.getPlotItem().getAxis('bottom').setStyle(showValues=False)  # the residual plot carries the time ticks
        self.curve_card.add(external_plot(self.curve), 3)
        self.curve_card.add(self.resid, 1)
        content.addWidget(self.curve_card)

        self.table_card = Card('参数 · 填“初值”作为起点；勾“固定”则保持该值不拟合')
        self.export_btn = self.table_card.add_head(button('导出参数表…', 'small', self.export_table))
        self.table = QTableWidget(0, 6)
        self.table.setItemDelegateForColumn(1, InitialDelegate(self.table))
        self.table.setHorizontalHeaderLabels(['参数', '初值（输入）', '拟合值', '± 局部', '± 轮间', '固定'])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        table_stack(self, self.table_card)
        self.warn = label('', 'warn', wrap=True); self.warn.hide()
        self.stats = label('', 'quiet', wrap=True)
        self.table_card.add(hbox(self.stats, margins=(10, 4, 10, 2)), 0)
        self.table_card.add(hbox(self.warn, margins=(10, 0, 10, 8)), 0)
        content.addWidget(self.table_card)
        content.setSizes([470, 290])
        self.switch = Switch(content, self.empty())
        self.mode = Segmented([('kinetics', '动力学'), ('peaks', '光谱峰拟合')], 'kinetics')
        outer.addWidget(hbox(self.mode, None))
        self._peak = None
        self.views = QStackedWidget()
        self.views.addWidget(self.switch)
        outer.addWidget(self.views)
        with self._sync():
            self._build_panel()
        dynamics_panel = self.panel
        self.panel = QStackedWidget()
        self.panel.addWidget(dynamics_panel)
        self.mode.changed.connect(lambda *_: self.refresh())
        self.table.itemChanged.connect(self._edited)
        for field in (self.center_wl, self.half):
            field.textChanged.connect(self._window_edited)
        self.center_wl.textChanged.connect(self._show_source)
        self.s.pinsChanged.connect(self._update_source)
        for field in (self.t_lo, self.t_hi, self.base_lo, self.base_hi,
                      self.t0, self.fwhm, self.irf_file):
            field.textChanged.connect(self._edited)
        for box in (self.fit_t0, self.fit_fwhm, self.skip_svd):
            box.toggled.connect(self._edited)
        self.weights.currentIndexChanged.connect(self._edited)
        self.irf_unit.currentIndexChanged.connect(self._edited)
        self.irf.changed.connect(self._edited)
        self._enable_outputs(False)

    @contextmanager
    def _sync(self):
        previous, self._syncing = self._syncing, True
        try:
            yield
        finally:
            self._syncing = previous

    def _enable_outputs(self, enabled):
        self.fig_btn.setEnabled(enabled)
        self.export_btn.setEnabled(enabled)

    def _window_edited(self, *_):
        if not self._syncing:
            self.unit_note.clear()
            self.unit_note.hide()
            self._unit_blocked = False
            self._edited()

    def _edited(self, *_):
        if not self._syncing and self.s.entry is not None and self._entry_seen is self.s.entry:
            self.draw()

    # ---- panel ------------------------------------------------------------------------------------------------
    def _build_panel(self):
        p = self.panel
        p.add(sec('曲线'))
        self.source = SourcePicker()
        self.source_field = field(source_title(self.source), self.source)
        p.add(self.source_field)
        self.source_note = p.add(label('每条曲线单独拟合；几条共用寿命请用「分析 → 全局分析」。', 'quiet', wrap=True))
        self.source_note.hide()
        self.center_wl = NumberEdit(); self.half = NumberEdit('2')
        self.wl_field = field('中心位置', self.center_wl)
        p.add(hbox(self.wl_field, field('半宽 ±', self.half)))
        self.unit_note = p.add(label('', 'warn', wrap=True))
        self.unit_note.hide()
        self.t_lo = NumberEdit(); self.t_hi = NumberEdit()
        self.t_lo.setPlaceholderText('最早'); self.t_hi.setPlaceholderText('最晚')
        p.add(hbox(field('拟合起 (ps)', self.t_lo), field('拟合止 (ps)', self.t_hi)))
        self.tscale = Segmented([('linear', '线性'), ('linlog', '线性–对数'), ('log', '对数')], 'linlog')
        self.tscale.changed.connect(self.draw)
        p.add(field('时间轴', self.tscale))
        p.add(hr())
        p.add(sec('模型'))
        self.model = Segmented([('exp', '多指数'), ('stretched', '拉伸指数'), ('bimolecular', '双分子')], 'exp')
        self.model.changed.connect(self._model_changed)
        p.add(self.model)
        self.n = QSpinBox(); self.n.setRange(1, 5); self.n.setValue(2)
        self.n.valueChanged.connect(self._model_changed)
        self.n_field = p.add(field('指数分量数', self.n))
        self.offset = QComboBox()
        for key, text in OFFSET_CHOICES:
            self.offset.addItem(text, key)
        self.offset.setToolTip('零点前平均：取 t < t₀ − 2·FWHM 的点的平均（自动窗仅剔除单侧、连续的边界异常点），固定不拟合。\n'
                               '拟合：作为自由参数（不加权时会被峰值附近的大数值左右，可能远高于零点前的水平）。')
        self.offset.currentIndexChanged.connect(self._offset_changed)
        p.add(field('常数偏置', self.offset))
        self.base_lo, self.base_hi = NumberEdit(), NumberEdit()
        for box in (self.base_lo, self.base_hi):
            box.setPlaceholderText('自动')
        self.base_row = p.add(hbox(field('基线起 (ps)', self.base_lo), field('基线止 (ps)', self.base_hi)))
        self.base_row.setToolTip('留空按初始 t₀ 和 IRF 宽度自动选点。填写两端后，对窗口内全部有效点直接取平均；结束须早于初始 t₀。')
        p.add(hr())
        p.add(sec('仪器响应'))
        self.irf = Segmented([('gaussian', '高斯'), ('measured', '实测'), ('none', '无')], 'gaussian')
        self.irf.changed.connect(self._irf_changed)
        p.add(self.irf)
        self.fwhm = NumberEdit('0.1'); self.fit_fwhm = fit_checkbox('FWHM')
        self.fwhm_row = p.add(field('FWHM (ps)', hbox(self.fwhm, self.fit_fwhm)))
        self.irf_file = QLineEdit(); self.irf_pick = button('选择…', 'small', self._pick_irf)
        self.irf_unit = QComboBox()
        for key, text in [('auto', '按表头'), ('fs', 'fs'), ('ps', 'ps'), ('ns', 'ns')]:
            self.irf_unit.addItem(text, key)
        self.irf_row = p.add(field('实测 IRF 文件（两列：t, y）', hbox(self.irf_file, self.irf_pick)))
        self.irf_unit_row = p.add(field('IRF 时间单位（表头没写单位时必须选）', self.irf_unit))
        self.t0 = NumberEdit('0'); self.fit_t0 = fit_checkbox('t₀', True)
        p.add(field('t₀ (ps)', hbox(self.t0, self.fit_t0)))
        p.add(hr())
        p.add(sec('权重与数据'))
        self.weights = QComboBox()
        for key, text in [('sigma', '按轮间标准差 σ'), ('poisson', '泊松 1/√|y|（原始计数）'), ('none', '不加权')]:
            self.weights.addItem(text, key)
        p.add(self.weights)
        self.skip_svd = checkbox('跳过 SVD 降噪步骤（推荐）', True,
                                 tip='降噪后的残差和 χ²ᵣ 偏小；拟合默认用不含 SVD 的数据')
        p.add(self.skip_svd)
        self.error = p.add(label('', 'bad', wrap=True)); self.error.hide()
        p.end()
        self.go = button('拟合', 'primary', self.run)
        self.go.setToolTip('Ctrl+Enter')
        self.batch = CurveResults(self,p,'fit')
        self._model_changed(); self._irf_changed()

    def _model_changed(self, *_):
        self.n_field.setVisible(self.model.value() == 'exp')
        self.table.setRowCount(0)
        self._fill_table(self.result)
        self._edited()

    def _offset_changed(self, *_):
        self.base_row.setVisible(self.offset.currentData() == 'pre_t0')
        self._fill_table(self.result)
        self._edited()

    def _irf_changed(self, *_):
        mode = self.irf.value()
        self.fwhm_row.setVisible(mode == 'gaussian'); self.irf_row.setVisible(mode == 'measured')
        self.irf_unit_row.setVisible(mode == 'measured')

    def _pick_irf(self):
        path, _ = QFileDialog.getOpenFileName(self.center, '实测 IRF', '', '两列文件 (*.csv *.txt *.dat);;所有文件 (*)')
        if path:
            self.irf_file.setText(path)

    # ---- settings ---------------------------------------------------------------------------------------------
    def settings(self) -> dict:
        model = self.model.value()
        s = dict(center=parse_float(self.center_wl.text()), half_width=parse_float(self.half.text()), model=model,
                 n=self.n.value() if model == 'exp' else 1, offset=self.offset.currentData(),
                 t0=parse_float(self.t0.text()), fit_t0=self.fit_t0.isChecked(),
                 weights=self.weights.currentData(), skip_svd=self.skip_svd.isChecked())
        if self._unit is not None:
            s['wl_unit'] = self._unit
        if s['offset'] == 'pre_t0' and (self.base_lo.text().strip() or self.base_hi.text().strip()):
            lo = parse_float(self.base_lo.text(), True)
            hi = parse_float(self.base_hi.text(), True)
            if lo is None or hi is None or not lo < hi < s['t0']:
                raise ValueError('请填写完整的基线窗，起点须小于终点，终点须早于初始 t₀')
            s['baseline_range'] = [lo, hi]
        mode = self.irf.value()
        if mode == 'gaussian':
            s.update(fwhm=parse_float(self.fwhm.text()), fit_fwhm=self.fit_fwhm.isChecked())
        elif mode == 'measured':
            if not self.irf_file.text().strip():
                raise ValueError('选“实测”时要给 IRF 文件')
            s.update(irf_file=self.irf_file.text().strip(), irf_unit=self.irf_unit.currentData())
        else:
            s.update(fwhm=0.0, fit_fwhm=False)
        lo, hi = parse_float(self.t_lo.text(), True), parse_float(self.t_hi.text(), True)
        if lo is not None or hi is not None:
            s['t_range'] = [lo, hi]
        initial, fixed = {}, []
        for r in range(self.table.rowCount()):
            name = self.table.item(r, 0).data(Qt.UserRole)
            text = self.table.item(r, 1).text().strip()
            fix = self.table.cellWidget(r, FIX_COL).findChild(QCheckBox).isChecked()
            if name in ('t0', 'fwhm') or (name == 'offset' and self.offset.currentData() == 'pre_t0'):
                continue          # set by the fields above (the pre-t0 offset is computed from the trace)
            if text:
                try:
                    initial[name] = parse_float(text)
                except ValueError:
                    raise ValueError(f'{name} 的初值看不懂：{text}') from None
            if fix:
                if not text:
                    raise ValueError(f'固定 {name} 需要一个初值')
                fixed.append(name)
        if fixed:
            s['fixed'] = fixed
        if initial:
            s['initial'] = initial
        return s

    def apply_settings(self, s: dict):
        with self._sync():
            self._apply_settings(s)
        self._edited()

    def _apply_settings(self, s):
        self.center_wl.setText(_number(s.get('center'))); self.half.setText(_number(s.get('half_width', 2)))
        self.model.setValue(s.get('model', 'exp')); self.n.setValue(int(s.get('n', 2)))
        offset = {True: 'free', False: 'none'}.get(s.get('offset', 'pre_t0'), s.get('offset', 'pre_t0'))
        self.offset.setCurrentIndex(max(0, self.offset.findData(offset)))     # True / False: projects before 12-11
        self.t0.setText(_number(s.get('t0', 0))); self.fit_t0.setChecked(bool(s.get('fit_t0', True)))
        if s.get('irf_file'):
            self.irf.setValue('measured'); self.irf_file.setText(s['irf_file'])
            self.irf_unit.setCurrentIndex(max(0, self.irf_unit.findData(s.get('irf_unit', 'auto'))))
        elif s.get('fwhm', 0.1) == 0:
            self.irf.setValue('none')
        else:
            self.irf.setValue('gaussian'); self.fwhm.setText(_number(s.get('fwhm', 0.1)))
            self.fit_fwhm.setChecked(bool(s.get('fit_fwhm')))
        lo, hi = s.get('baseline_range') or (None, None)
        self.base_lo.setText(_number(lo)); self.base_hi.setText(_number(hi))
        tr = s.get('t_range') or [None, None]
        self.t_lo.setText(_number(tr[0])); self.t_hi.setText(_number(tr[1]))
        self.weights.setCurrentIndex(max(0, self.weights.findData(s.get('weights', 'sigma'))))
        self.skip_svd.setChecked(bool(s.get('skip_svd', True)))
        self.n_field.setVisible(self.model.value() == 'exp'); self._irf_changed()
        self._fill_table(None)
        initial, fixed = s.get('initial') or {}, set(s.get('fixed') or [])
        for i in range(self.table.rowCount()):
            name = self.table.item(i, 0).data(Qt.UserRole)
            if name == 'offset' and offset == 'pre_t0':
                continue
            if name not in ('t0', 'fwhm'):
                loaded_initial(self.table.item(i, 1), _number(initial.get(name)))
                self.table.cellWidget(i, FIX_COL).findChild(QCheckBox).setChecked(name in fixed)

    def _update_source(self):
        if self.s.entry is None or self._unit is None or self._entry_seen is not self.s.entry:
            return
        self.source.set_sources(self.s.fit_sources('wl'), self._unit, self._center_value())
        self.source_field.findChild(QLabel).setText(source_title(self.source))
        self.source_note.setVisible(self.source.pins > 1)
        self.batch.refresh()

    def _center_value(self):
        try:
            return parse_float(self.center_wl.text(), True)
        except ValueError:
            return None

    def _show_source(self, *_):
        self.source.show_value(self._center_value())

    # ---- refresh / draw ---------------------------------------------------------------------------------------
    @property
    def peak(self):
        if self._peak is None:
            self._peak = PeakPage(self.s, self.win)
            self.views.addWidget(self._peak.center)
            self.panel.addWidget(self._peak.panel)
        return self._peak

    def leave_comparison(self):
        self.batch.compare.leave()
        if self._peak is not None:
            self._peak.batch.compare.leave()

    def refresh(self):
        if self.s.fit_center is not None:
            self.mode.setValue('kinetics')
        peaks = self.mode.value() == 'peaks'
        if peaks:
            self.batch.compare.leave()
            self.views.setCurrentWidget(self.peak.center)
        elif self._peak is not None:
            self._peak.batch.compare.leave()
        self.views.setCurrentIndex(int(peaks))
        self.panel.setCurrentIndex(int(peaks))
        self.panel.setEnabled(self.s.entry is not None)
        if peaks:
            self.peak.refresh()
            return
        has = self.s.entry is not None
        self.switch.show_content(has); self.panel.setEnabled(has)
        if not has:
            return
        with self._sync():
            refit = self._load_entry()
        self._update_source()
        self.draw()
        if refit:
            record = self.s.entry.analysis['fit']
            if record.get('input_key') and self.batch.valid(record):
                self.batch.compute([record['settings']], restore=True)
            else:
                self.run()

    def _load_entry(self):
        e = self.s.entry
        ds = self.s.fit_dataset(self.skip_svd.isChecked())
        self.wl_field.findChild(type(label(''))).setText(f'中心{spectral_title(ds.wl_unit)}')
        previous, self._unit = self._unit, ds.wl_unit
        handed, self.s.fit_center = self.s.fit_center, None
        refit = False
        problem = None
        if self._entry_seen is not e or previous != self._unit or handed is not None:
            self.unit_note.clear()
            self.unit_note.hide()
        if self._entry_seen is not e or self._unit_blocked:
            self._unit_blocked = False
            self._entry_seen = e
            self.batch.cfg = None
            self._expired = False
            self.result = self.result_key = None
            self.error.hide()
            self.table.setRowCount(0)
            saved = self.s.fits.get(id(e))
            stored = (e.analysis or {}).get('fit') or {}
            settings = saved[0] if saved else stored.get('settings')
            if settings:
                try:
                    settings, notice = self.s.legacy_spectral_params(e, ds, settings)
                    settings = self.s.fit_settings_for(ds, settings)
                    if notice and handed is None:
                        self.unit_note.setText(notice)
                        self.unit_note.show()
                except ValueError as exc:
                    self._unit_blocked = not settings.get('wl_unit')
                    problem = str(exc)
                    settings = dict(settings, center=None, half_width=None)
                self._apply_settings(settings)
                if not problem:
                    if saved:
                        self.batch.cfg = saved[0]
                        self.result, self.result_key = saved[1], saved[2]
                    else:
                        refit = True
            else:
                wl = self.s.fit_source('wl')
                wl = float(np.median(ds.wl)) if wl is None else wl
                self.center_wl.setText(_number(wl))
                self.half.setText('2' if ds.wl_unit == 'nm' else '0')
                if ds.kind == 'TRPL':
                    self.weights.setCurrentIndex(self.weights.findData('sigma'))
        elif previous != self._unit and handed is None:
            try:
                c, h = self.s.spectral_window(ds, parse_float(self.center_wl.text()),
                                               parse_float(self.half.text()), previous)
                self.center_wl.setText(_number(c)); self.half.setText(_number(h))
            except ValueError as exc:
                problem = str(exc)
                self.center_wl.clear(); self.half.clear()
        if handed is not None:
            center, half = handed
            self.center_wl.setText(_number(center)); self.half.setText(_number(half))
            self._unit_blocked = False
            problem, refit = None, False
            self.error.hide()
        if problem:
            self.error.setText(problem); self.error.show()
        self._fill_table(self.result)
        return refit

    def draw(self, *_):
        if self.s.entry is None:
            return
        cfg = self.batch.cfg
        stale = self.result is not None and (not cfg or self.result_key[1] != self.s.data_key(self.s.entry,cfg))
        if stale:
            self.result = self.result_key = None
            self._fill_table(None)
            self._expired = True
        if self._expired:
            self.stats.setText('数据或设置已改，拟合结果已过期，请重新拟合后导出。')
        self._enable_outputs(self.result is not None)
        self.batch.refresh()
        mode = self.tscale.value()
        if mode != self.curve.scale.mode:
            # A manual zoom is in the old coordinates. The residual follows this X axis.
            self.curve.getViewBox().enableAutoRange(x=True)
        self.curve.set_scale(mode); self.resid.set_scale(mode)
        if self.batch.compare.active:
            return
        self.curve.legend_strip.hide()
        self.curve.reset(); self.resid.reset()
        ds = self.s.fit_dataset(cfg.get('skip_svd',True) if self.result else self.skip_svd.isChecked())
        try:
            center, half = ((cfg['center'],cfg['half_width']) if self.result else
                            (parse_float(self.center_wl.text()),parse_float(self.half.text())))
            center, half = self.s.spectral_window(ds, center, half, self._unit)
            k = kinetics(ds, center, half)
        except ValueError as exc:
            self.curve_card.setTitle(f'动力学：{exc}'); return
        r = self.result
        self.curve.line(k['t'], k['y'], '#9aa3af', width=0, symbol='o')
        if r is not None:
            self.curve.line(r.t, r.y, style.TEXT_2, width=0, symbol='o')
            self.curve.line(r.curve_t, r.curve_y, style.BAD, 2)
            self.resid.line(r.t, r.residuals, style.ACCENT, 1)
        self.curve.getPlotItem().getAxis('left').setLabel(ds.signal.label)
        self.resid.getPlotItem().getAxis('left').setLabel('残差')
        self.resid.getPlotItem().getAxis('bottom').setLabel(f'延时 ({ds.t_unit})')
        title = f'动力学 · {fmt(k["center"], 5)} ± {fmt(half)} {ds.wl_unit}（{k["columns"]} 列）'
        if r is not None:
            title += ' · 红线为拟合'
        elif self._expired:
            title += ' · 已过期，请重新拟合'
        self.curve_card.setTitle(title)

    def _key(self):
        try:
            s = self.settings()
        except ValueError:
            return None
        return (self.s.data_key(self.s.entry), self.s.data_key(self.s.entry, s))

    def _fill_table(self, r):
        with self._sync():
            self._write_table(r)

    def _write_table(self, r):
        model = self.model.value()
        n = self.n.value() if model == 'exp' else 1
        from trcore.fit import _names
        names = _names(model, n) + ['t0', 'fwhm'] + (['offset'] if self.offset.currentData() != 'none' else [])
        loaded = set()
        old = {}
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None:
                given = self.table.item(i, 1)       # only what the user typed: not '—' or the pre-t0 label
                box = self.table.cellWidget(i, FIX_COL).findChild(QCheckBox)
                if given.text() == given.data(Qt.UserRole):
                    loaded.add(it.data(Qt.UserRole))
                old[it.data(Qt.UserRole)] = ((given.text(), box.isChecked()) if given.flags() & Qt.ItemIsEditable
                                             else ('', False))
        self.table.setRowCount(len(names))
        for i, name in enumerate(names):
            title = PARAM_TITLES.get(name, name.replace('tau', 'τ'))
            unit = ' (ps)' if name.startswith('tau') or name in ('t0', 'fwhm') else ''
            a = QTableWidgetItem(title + unit); a.setData(Qt.UserRole, name); a.setFlags(Qt.ItemIsEnabled)
            given, was_fixed = old.get(name, ('', False))
            b = QTableWidgetItem(given)
            if name in ('t0', 'fwhm'):
                b = QTableWidgetItem('—'); b.setFlags(Qt.ItemIsEnabled); b.setToolTip('在右侧设置')
            elif name == 'offset' and self.offset.currentData() == 'pre_t0':
                fallback = r is not None and r.settings.get('offset') == 'free'
                b = QTableWidgetItem('基线不足，已自由拟合' if fallback else '零点前平均')
                b.setFlags(Qt.ItemIsEnabled)
                pre = (r.settings.get('pre_t0') if r is not None else None) or {}
                if pre:
                    boundary = ('手动窗口 ' + '…'.join(f'{v:g}' for v in pre['range'])
                                if pre.get('range') else f"自动窗口 t < {pre['edge']:.6g}")
                    dropped = ', '.join(f'{v:g}' for v in pre.get('dropped_delays', [])) or '无'
                    b.setToolTip(f"{boundary} ps，采用 {pre['points']} 点，剔除延时 (ps)：{dropped}")
                else:
                    b.setToolTip('按手动窗口或初始 t₀ − 2·FWHM 确定基线')
            fitted = r.values.get(name) if r is not None else None
            v = QTableWidgetItem(fmt(fitted, 4) if fitted is not None else '—'); v.setFlags(Qt.ItemIsEnabled)
            se = r.stderr.get(name) if r is not None else None
            rs = (r.round_se or {}).get(name) if r is not None else None
            c = QTableWidgetItem(fmt(se, 2) if se is not None else '—'); c.setFlags(Qt.ItemIsEnabled)
            d = QTableWidgetItem(fmt(rs, 2) if rs is not None else '—'); d.setFlags(Qt.ItemIsEnabled)
            for cell, number in ((v, fitted), (c, se), (d, rs)):
                if number is not None:
                    cell.setToolTip(str(number))
            for col, it in enumerate((a, b, v, c, d)):
                if col == 1:
                    mark_input(it)
                    if name in loaded and it.flags() & Qt.ItemIsEditable:
                        loaded_initial(it, given)
                self.table.setItem(i, col, it)
            box = self.table.cellWidget(i, FIX_COL)
            if box is None:
                box = QWidget(); bl = QVBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.setAlignment(Qt.AlignCenter)
                check = QCheckBox()
                check.toggled.connect(self._edited)
                bl.addWidget(check); self.table.setCellWidget(i, FIX_COL, box)
            cb = box.findChild(QCheckBox); cb.setEnabled(True)
            if name == 't0':
                cb.setChecked(not self.fit_t0.isChecked()); cb.setEnabled(False)
            elif name == 'fwhm':
                cb.setChecked(not self.fit_fwhm.isChecked() or self.irf.value() != 'gaussian'); cb.setEnabled(False)
            elif name == 'offset' and self.offset.currentData() == 'pre_t0':
                cb.setChecked(not fallback); cb.setEnabled(False)
            else:
                cb.setChecked(was_fixed)
        if r is not None:
            used = f'，{r.rounds_fitted} 轮单独拟合得轮间误差' if r.rounds_fitted else '（只有一轮：没有轮间误差）'
            what = ('χ²ᵣ（按 σ 加权）' if r.weighted else '残差方差（未加权，单位为信号²，不是拟合优度）')
            self.stats.setText(f'{what} = {fmt(r.chi2_red, 4)} · {len(r.t)} 点{used}')
            self.warn.setText('\n'.join('⚠ ' + log_text(w) for w in r.warnings)); self.warn.setVisible(bool(r.warnings))
        else:
            self.stats.setText('还没有拟合。初值留空则自动估计。'); self.warn.hide()

    # ---- actions ----------------------------------------------------------------------------------------------
    def run(self):
        if self.batch.compare.active:
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        self.error.hide()
        ds = self.s.fit_dataset(settings.get('skip_svd', True))
        try:
            self.s.fit_settings_for(ds, settings)
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        entry, key = self.s.entry, self._key()
        self.go.setEnabled(False)

        def done(result):
            self.go.setEnabled(True)
            if not any(item is entry for item in self.s.entries) or self.s.data_key(entry, settings) != key[1]:
                return
            self.s.record_fit(entry, settings, result, key)
            if entry is self.s.entry and self._entry_seen is entry:
                self.batch.failed.pop((id(entry), self.batch.key(settings)), None)
                self.batch.display(settings,result)
            taus = ', '.join(f'{fmt(t, 3)}' for t in result.taus())
            self.s.message.emit(f'拟合完成 · {result.chi2_label} {fmt(result.chi2_red, 3)}'
                                + (f' · τ = {taus} ps' if taus else ''))

        def failed(detail):
            self.go.setEnabled(True)
            self.error.setText(f'拟合失败：{detail}'); self.error.show()

        self.s.run_async('拟合', lambda: self.s.run_fit(ds, settings), done, failed)

    def _current_result(self):
        if (self.batch.compare.active or self.s.entry is None or self._entry_seen is not self.s.entry or
                self.result is None or not self.batch.cfg or self.result_key[1] != self.s.data_key(self.s.entry,self.batch.cfg)):
            self._enable_outputs(False)
            self.s.message.emit('请先按当前设置重新拟合，再导出或加入出图')
            return False
        return True

    def add_figure(self):
        if self._current_result():
            settings = self.batch.cfg
            self.s.add_figure('fit', settings, f'拟合 · {settings["center"]:g} ± {settings["half_width"]:g} {self._unit}',
                              options=dict(time_axis=self.tscale.value()))

    def export_table(self):
        if not self._current_result():
            return
        path, _ = QFileDialog.getSaveFileName(self.center, '导出参数表', f'{self.s.name_of(self.s.entry)}_fit.csv',
                                              'CSV (*.csv)')
        if path and self._current_result():
            fit_table(self.result, path)
            self.s.message.emit(f'已导出 {path}')
