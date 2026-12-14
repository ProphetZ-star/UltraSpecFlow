"""Spectral analysis of successful, current fits only."""
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QComboBox, QStackedWidget, QVBoxLayout, QSplitter

from trcore.oscillation import NATIVE, analyze, artifact_warning, factor, sampling, segments
from .. import style
from ..plotting import style_colorbar, CurvePlot, styled_plot, spectral_title, sequential_map, _number
from ..widgets import (Card, NumberEdit, Segmented, button, checkbox, field,
                       hbox, hr, label, parse_float, sec)
from .base import Page
from .damped import DampedPane


def combo(items):
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    for title, key in items:
        box.addItem(title, key)
    return box


def edges(x):
    if len(x) == 1:
        return np.array([x[0]-.5, x[0]+.5])
    return np.r_[x[0]-(x[1]-x[0])/2, (x[:-1]+x[1:])/2, x[-1]+(x[-1]-x[-2])/2]


class OscillationPage(Page):
    def __init__(self, session, window):
        super().__init__(session, window)
        self.entry = self.result = self.data = self.key = self.token = None
        self.loading = False
        self.index = 0
        self.sources = []
        outer = QVBoxLayout(self.center)
        outer.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        outer.addWidget(split)
        self.card = Card('振荡频谱')
        split.addWidget(self.card)
        self.view = Segmented([('line','频谱图'), ('map','频率矩阵')], 'line')
        self.card.add_head(self.view)
        self.stack = self.card.add(QStackedWidget())
        self.line = CurvePlot(False)
        self.stack.addWidget(self.line)
        gl = pg.GraphicsLayoutWidget()
        self.stack.addWidget(gl)
        self.graph = styled_plot(gl.addPlot(enableMenu=False), pad_right=False)
        self.graph.export_rows = self.matrix_rows
        self.mesh = pg.PColorMeshItem(colorMap=sequential_map())
        self.graph.addItem(self.mesh)
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=sequential_map(), interactive=False, width=12)
        self.bar.ctrlMenu.setParent(gl, Qt.Popup)
        self.bar.setImageItem(self.mesh, insert_in=self.graph)
        style_colorbar(self.bar)
        self.graph.reset_view = self.restore_matrix
        self.graph.scene().sigMouseClicked.connect(self.pick)
        self.line.scene().sigMouseClicked.connect(self.pick)
        self.readout = label('', 'quiet', wrap=True)
        self.card.add(hbox(self.readout, margins=(10,3,10,5)), 0)
        self.bottom = Card('拟合残差')
        split.addWidget(self.bottom)
        self.trace = self.bottom.add(CurvePlot(False))
        self.region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(35,104,191,25))
        self.trace.addItem(self.region, ignoreBounds=True)
        self.region.hide()
        self.caution = label('', 'warn', wrap=True)
        self.bottom.add(hbox(self.caution, margins=(10,3,10,5)), 0)
        split.setSizes([440,230])

        p = self.panel
        p.add(sec('残差来源'))
        self.source = combo([])
        p.add(self.source)
        self.links = p.add(hbox(button('去全局分析', 'small', self.to_global),
                                button('去动力学拟合', 'small', self.to_fit)))
        self.channel = combo([])
        p.add(self.channel)
        self.damped = DampedPane(self)
        p.add(hr())
        self.time_label = p.add(sec('时间窗'))
        self.lo, self.hi = NumberEdit(), NumberEdit()
        p.add(hbox(field('起点', self.lo), field('终点', self.hi)))
        self.runs = combo([])
        p.add(self.runs)
        self.diagnostic = p.add(label('', 'quiet', wrap=True))
        p.add(hr())
        self.settings_title = p.add(sec('频谱设置'))
        self.method = Segmented([('fft','FFT'), ('ls','Lomb–Scargle')], 'fft')
        p.add(self.method)
        self.window = combo([('Hann 窗','hann'), ('矩形窗','boxcar')])
        self.mean = checkbox('去均值', True)
        p.add(hbox(self.window, self.mean))
        self.metric = combo([('振幅','amplitude'), ('归一化功率','power')])
        self.unit = combo([])
        p.add(hbox(self.metric, self.unit))
        self.low, self.high = NumberEdit(), NumberEdit()
        self.damped.controls()
        self.band = p.add(hbox(field('频率下限', self.low), field('频率上限', self.high)))
        for edit in (self.lo, self.hi, self.low, self.high):
            edit.setPlaceholderText('自动')
            edit.textChanged.connect(self.changed)
        self.note = p.add(label('', 'quiet', wrap=True))
        self.error = p.add(label('', 'bad', wrap=True))
        self.error.hide()
        p.end()
        self.go = button('运行振荡分析', 'primary', self.run)
        self.cancel = button('取消', '', self.stop)
        self.cancel.hide()
        p.add_foot(hbox(self.go, self.cancel))
        self.source.currentIndexChanged.connect(self.select)
        self.channel.currentIndexChanged.connect(self.change_channel)
        self.method.changed.connect(self.changed)
        self.metric.currentIndexChanged.connect(self.changed)
        self.mean.toggled.connect(self.changed)
        self.window.currentIndexChanged.connect(self.changed)
        self.unit.currentIndexChanged.connect(self.convert)
        self.runs.activated.connect(self.use_run)
        self.view.changed.connect(self.render)
        self.s.currentChanged.connect(self.stop)
        for plot in (self.line.getPlotItem(), self.trace.getPlotItem(), self.graph):
            plot.export_valid = self.valid

    def restore_matrix(self):
        if self.mesh.isVisible() and self.result is not None:
            self.graph.vb.setRange(xRange=edges(self.wl)[[0,-1]].tolist(),
                                   yRange=edges(self.freq)[[0,-1]].tolist(), padding=0)

    def valid(self):
        return (self.entry is not None and self.entry is self.s.entry and self.data is not None
                and self.key == self.s.data_key(self.entry, self.cfg))

    def to_global(self):
        page = self.win.pages['ana']
        page.sub.setValue('global')
        page.refresh()

    def to_fit(self):
        fit = self.win.pages['fit']
        fit.mode.setValue('kinetics')
        fit.stale = True
        self.win.show_page('fit')

    def stop(self):
        if self.token:
            self.token.set()
            self.cancel.hide()

    def message(self, text=''):
        self.error.setText(text)
        self.error.setVisible(bool(text))

    def refresh(self):
        e = self.s.entry
        if not e:
            return
        stored = (e.analysis or {}).get('oscillation', {})
        previous = self.source.currentData() if self.entry is e else stored.get('source')
        self.entry = e
        self.ds = self.s.processed()
        self.sources = self.s.residual_sources(e)
        with QSignalBlocker(self.source):
            self.source.clear()
            for name, kind, cfg, key, cached in self.sources:
                self.source.addItem(name, key)
            if self.sources:
                self.source.setCurrentIndex(max(0, self.source.findData(previous)))
        self.select()

    def select(self, *_):
        i = self.source.currentIndex()
        self.links.setVisible(i < 0)
        key = self.source.currentData()
        if self.data is not None and key and key == self.key and self.owner is self.entry:
            self.changed()
            self.render()
            return
        self.stop()
        self.token = None
        self.key = key
        self.owner = self.entry
        self.data = self.result = None
        self.damped.cache.clear()
        self.damped.plot.reset()
        self.damped.table.setRowCount(0)
        self.damped.mode.setValue('spectrum')
        self.damped.mode.setEnabled(False)
        self.damped.switch()
        self.trace.reset()
        self.region.hide()
        self.line.reset()
        self.line.set_marker(None)
        self.bottom.setTitle('拟合残差')
        self.mesh.hide()
        self.stack.setCurrentIndex(0)
        self.view.setValue('line')
        self.view.setKeyEnabled('map', False)
        self.channel.clear()
        self.runs.clear()
        self.readout.clear()
        self.caution.clear()
        self.diagnostic.clear()
        self.card.setTitle('振荡频谱')
        self.go.setEnabled(False)
        self.message()
        if i < 0:
            self.source.setToolTip('')
            self.source.setPlaceholderText('暂无有效拟合残差')
            self.note.setText('请先在「全局分析」或「拟合 → 动力学」完成拟合。')
            return
        name, kind, cfg, key, cached = self.sources[i]
        if self.ds.t_unit not in NATIVE:
            self.message('暂不支持该时间单位，请核对导入设置')
            return
        self.kind = kind
        self.cfg = cfg
        self.source.setToolTip(name)
        if cached is not None:
            self.load(cached)
            return
        ds = self.s.fit_dataset(cfg.get('skip_svd', True))
        runner = self.s.run_global if kind == 'global' else self.s.run_fit
        self.note.setText('正在按原设置恢复拟合残差…')
        self.task('恢复拟合残差', lambda token: runner(ds, cfg), self.load)

    def task(self, title, work, accept):
        token = self.token = Event()
        key, entry = self.key, self.entry
        self.go.setEnabled(False)
        self.cancel.show()

        def finish(result=None, error=None):
            if self.token is not token:
                return
            self.token = None
            self.cancel.hide()
            if self.s.entry is not entry or self.key != key:
                return
            self.go.setEnabled(True)
            if token.is_set():
                self.note.setText('已取消，保留上次成功结果')
            elif self.s.data_key(entry, self.cfg) != key:
                self.refresh()
                self.message('数据已改变，请重新拟合')
            elif error:
                self.message(error.strip().splitlines()[-1])
                self.note.setText('请核对输入后重试')
            else:
                accept(result)

        self.s.run_async(title, lambda: work(token), finish, lambda text: finish(error=text),
                         report_failure=False)

    def load(self, r):
        self.loading = True
        if self.kind == 'global':
            keep = r.rows
            self.t, self.y, self.wl = r.t[keep], r.residual[keep], r.wl
            self.zeros = r.t0 + np.asarray(r.settings['t_shift'])
            self.fwhm = r.fwhm
        else:
            self.t, self.y = r.t, r.residuals[:, None]
            self.wl = np.array([self.cfg['center']])
            self.zeros = [r.values.get('t0', 0.)]
            self.fwhm = r.values.get('fwhm') if not self.cfg.get('irf_file') else None
        self.data = r
        self.channel.clear()
        for j, x in enumerate(self.wl):
            if np.isfinite(self.y[:, j]).any():
                self.channel.addItem(f'{x:.7g} {self.ds.wl_unit}', j)
        self.channel.setEnabled(self.kind == 'global')
        self.view.setKeyEnabled('map', self.kind == 'global')
        stored = (self.entry.analysis or {}).get('oscillation', {})
        if stored.get('source') != self.key:
            stored = {}
        pos = self.channel.findData(stored.get('channel'))
        if pos < 0 and self.channel.count():
            cols = np.array([self.channel.itemData(i) for i in range(self.channel.count())])
            cursor = self.s.cursor[0] if self.s.cursor_shown else None
            if cursor is not None and np.isfinite(cursor) and self.wl.min() <= cursor <= self.wl.max():
                pos = int(np.argmin(abs(self.wl[cols]-cursor)))
            else:
                values = self.y[:, cols]
                pos = int(np.argmax(np.nanmean(np.where(np.isfinite(values), values**2, np.nan), axis=0)))
        self.channel.setCurrentIndex(pos)
        self.index = self.channel.currentData() or 0
        self.time_label.setText(f'时间窗 ({self.ds.t_unit})')
        self.runs.addItem('选择等间距区段…')
        for lo, hi, n in segments(self.t):
            self.runs.addItem(f'{lo:.6g} … {hi:.6g} · {n} 点', (lo, hi))
        self.runs.setEnabled(self.runs.count() > 1)
        self.unit.clear()
        for u in (NATIVE[self.ds.t_unit], 'cm⁻¹', 'meV'):
            self.unit.addItem(u, u)
        self.unit.setCurrentIndex(max(0, self.unit.findData(stored.get('unit'))))
        self.scale = factor(self.ds.t_unit, self.unit.currentData())
        self.method.setValue(stored.get('method', 'fft'))
        self.window.setCurrentIndex(max(0, self.window.findData(stored.get('window'))))
        self.mean.setChecked(stored.get('demean', True))
        self.metric.setCurrentIndex(max(0, self.metric.findData(stored.get('metric'))))
        self.lo.setText(stored.get('lo'))
        self.hi.setText(stored.get('hi'))
        for box, k in ((self.low, 'low'), (self.high, 'high')):
            v = stored.get(k)
            box.setText(None if v is None else v*self.scale)
        self.damped.mode.setEnabled(True)
        self.damped.load(stored)
        self.loading = False
        self.damped.switch()

    def options(self):
        opts = dict(method=self.method.value(), metric=self.metric.currentData(),
                    window=self.window.currentData(), demean=self.mean.isChecked())
        for box, k in ((self.lo,'lo'), (self.hi,'hi'), (self.low,'low'), (self.high,'high')):
            v = parse_float(box.text(), True)
            opts[k] = v/self.scale if v is not None and k in ('low','high') else v
        return opts

    def use_run(self, i):
        bounds = self.runs.itemData(i)
        if bounds:
            self.lo.setText(bounds[0])
            self.hi.setText(bounds[1])
            self.runs.setCurrentIndex(0)

    def change_channel(self, *_):
        if self.loading or self.data is None or self.channel.currentIndex() < 0:
            return
        self.index = self.channel.currentData()
        self.changed()
        self.render()

    def convert(self, *_):
        if self.loading or self.data is None:
            return
        new = factor(self.ds.t_unit, self.unit.currentData())
        self.loading = True
        for box in (self.low, self.high):
            try:
                v = parse_float(box.text(), True)
                if v is not None:
                    box.setText(v*new/self.scale)
            except ValueError:
                box.clear()
        self.damped.convert(new/self.scale)
        self.scale = new
        self.loading = False
        self.changed()
        self.render()

    def changed(self, *_):
        if self.loading or self.data is None:
            return
        self.message()
        fit = self.damped.active()
        is_fft = not fit and self.method.value() == 'fft'
        self.window.setVisible(is_fft)
        self.mean.setVisible(is_fft)
        self.metric.setEnabled(not is_fft)
        if is_fft:
            self.metric.setCurrentIndex(0)
        self.go.setEnabled(False)
        self.region.hide()
        self.caution.clear()
        self.diagnostic.clear()
        self.note.setText('请检查拟合设置' if fit else '谱振幅反映所选时间窗，不等于初始振幅。谱峰归属需独立验证。')
        try:
            opts = self.damped.options() if fit else self.options()
            sample = sampling(self.t, opts['lo'], opts['hi'])
        except ValueError as exc:
            self.message(str(exc))
            return
        self.region.setRegion([sample.times[0], sample.times[-1]])
        self.region.show()
        u = self.unit.currentText()
        text = f'{len(sample.times)} 点 · 窗长 {sample.span:.5g} {self.ds.t_unit} · 1/T ≈ {self.scale/sample.span:.4g} {u}'
        if sample.uniform:
            text += f'\n等间距 · 采样上限 {sample.nyquist*self.scale:.5g} {u}'
            if is_fft:
                text += f'\nFFT 间隔 {self.scale/(len(sample.times)*sample.dt):.5g} {u}'
            elif not fit:
                edge = sample.nyquist - .5/sample.span
                upper = min(opts['high'] or edge, edge)
                text += f'\n搜索上限 {upper*self.scale:.5g} {u}（避开采样边界）'
        else:
            d = np.diff(sample.times)
            text += f'\n非等距 · 步长 {d.min():.4g}–{d.max():.4g} {self.ds.t_unit}'
            if not is_fft and not fit:
                upper = opts['high'] or .5/sample.dt
                text += f'\n搜索上限 {upper*self.scale:.4g} {u}（非等距无统一奈奎斯特上限，注意混叠）'
        if fit and not sample.uniform:
            text += ' · 注意混叠'
        self.diagnostic.setText(text)
        self.caution.setText(artifact_warning(sample, self.zeros, self.fwhm))
        if fit:
            last = self.damped.cache.get(self.damped.key())
            self.note.setText('设置已改，仍显示上次拟合。请重新运行。' if last and last[1] != opts
                              else '振幅和相位以 t = 0 为准。弱信号相位留空。')
            self.go.setEnabled(self.token is None)
            return
        if is_fft and not sample.uniform:
            self.message('不能直接 FFT。请选择等间距区段或 Lomb–Scargle。')
            return
        if not is_fft:
            self.note.setText('浮动均值拟合，排除不足一个周期的频率。振幅并非初始振幅，谱峰归属需独立验证。')
        if self.result is not None and opts != self.used:
            self.note.setText('设置已改，频谱仍显示上次结果。请重新运行。')
        self.go.setEnabled(self.token is None)

    def run(self):
        if self.token or self.s.entry is not self.entry:
            return
        if self.data is None:
            self.select()
            return
        if self.s.data_key(self.entry, self.cfg) != self.key:
            self.refresh()
            self.message('数据已改变，请重新拟合')
            return
        if self.damped.active():
            self.damped.run()
            return
        try:
            opts = self.options()
        except ValueError as exc:
            self.message(str(exc))
            return
        t, y = self.t, self.y
        self.message()
        self.note.setText('正在计算频谱…')

        def accept(result):
            self.result = result
            self.used = opts
            self.save_settings()
            self.changed()
            self.render()

        self.task('计算振荡频谱', lambda token: analyze(t, y, cancel=token, **opts), accept)

    def save_settings(self):
        if self.damped.active() or self.result is None or self.entry is not self.s.entry:
            return
        settings = dict(self.used, source=self.key, channel=self.index, unit=self.unit.currentData())
        if self.entry.analysis.get('oscillation') != settings:
            self.entry.analysis['oscillation'] = settings
            self.s.dirty = True

    def render(self, *_):
        if self.data is None:
            return
        if not self.valid():
            self.refresh()
            self.message('数据已改变，请重新拟合')
            return
        self.save_settings()
        self.trace.reset()
        self.trace.plot(self.t, self.y[:, self.index], pen=pg.mkPen(style.ACCENT, width=1.5),
                        connect='finite', name=self.channel.currentText())
        self.trace.getPlotItem().setLabel('bottom', f'延时 ({self.ds.t_unit})')
        self.trace.getPlotItem().setLabel('left', self.ds.signal.label)
        self.bottom.setTitle('拟合残差 · ' + self.channel.currentText())
        self.trace.getViewBox().autoRange()
        if self.damped.active():
            self.damped.render()
            return
        if self.result is None:
            self.readout.setText('蓝色区间为待分析时间窗')
            return
        result = self.result
        self.freq = result.frequency*self.scale
        u = self.unit.currentText()
        amplitude = self.used['metric'] == 'amplitude'
        self.quantity = f'振幅 ({self.ds.signal.unit})' if amplitude else '归一化功率'
        method = 'Lomb–Scargle · 浮动均值' if self.used['method'] == 'ls' else (
            'FFT · ' + ('Hann 窗' if self.used['window'] == 'hann' else '矩形窗'))
        self.card.setTitle(method + ' · ' + self.quantity)
        t = result.sampling.times
        preprocess = (' · 去均值' if self.used['demean'] else ' · 保留均值') if self.used['method'] == 'fft' else ''
        self.caption = (f'{self.source.currentText()} · {method}{preprocess} · '
                        f'{t[0]:.7g}…{t[-1]:.7g} {self.ds.t_unit}')
        values = result.values[:, self.index]
        self.line.reset()
        self.line.set_marker(None)
        self.line.getPlotItem().setLabel('bottom', f'频率 ({u})')
        self.line.getPlotItem().setLabel('left', self.quantity)
        self.line.line(self.freq, values, style.ACCENT, 1.7,
                       name=f'{self.channel.currentText()} · {self.caption}',
                       symbol='o' if len(self.freq) < 30 else None)
        self.line.getViewBox().autoRange()
        show_map = self.view.value() == 'map' and self.kind == 'global'
        self.stack.setCurrentIndex(int(show_map))
        if show_map:
            self.graph.setLabel('bottom', spectral_title(self.ds.wl_unit))
            self.graph.setLabel('left', f'频率 ({u})')
            # Bound the number of Qt polygons. Display maxima of adjacent blocks;
            # picking, line spectra and zoomed CSV always use the full resolution.
            sx = max(1, int(np.ceil(len(self.wl)/750)))
            sy = max(1, int(np.ceil(len(self.freq)/500)))
            col = np.arange(0, len(self.wl), sx)
            row = np.arange(0, len(self.freq), sy)
            shown = np.fmax.reduceat(np.fmax.reduceat(result.values, row, axis=0), col, axis=1)
            xx, yy = np.meshgrid(edges(self.wl)[np.r_[col,-1]], edges(self.freq)[np.r_[row,-1]])
            if sx > 1 or sy > 1:
                self.card.setTitle(self.card.title.text() + ' · 分块最大值预览')
            top = max(float(np.nanmax(result.values)), 1e-15)
            self.mesh.setData(xx, yy, shown, autoLevels=False)
            self.bar.setLevels((0, top))
            self.mesh.show()
            self.graph.reset_view()
        if np.isfinite(values).any():
            self.read_frequency(int(np.nanargmax(values)))
        else:
            self.readout.setText('该列有效点不足或有缺失值，请选择其他位置')

    def read_frequency(self, i):
        f = self.result.frequency[i]
        units = '  ·  '.join(f'{f*factor(self.ds.t_unit, u):.5g} {u}' for u in ('THz','cm⁻¹','meV'))
        suffix = f' · 已排除 {self.result.excluded} 列' if self.result.excluded else ''
        self.readout.setText(f'{self.channel.currentText()}  ·  {units}{suffix}')
        self.line.set_marker(self.freq[i])

    def pick(self, ev):
        if self.result is None or ev.button() != Qt.LeftButton or ev.double():
            return
        is_map = self.stack.currentIndex() == 1
        vb = self.graph.vb if is_map else self.line.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        point = vb.mapSceneToView(ev.scenePos())
        if is_map:
            col = int(np.argmin(abs(self.wl-point.x())))
            if not np.isfinite(self.result.values[:, col]).any():
                self.readout.setText('该列无有效频谱')
                return
            self.view.setValue('line')
            self.channel.setCurrentIndex(self.channel.findData(col))
            self.render()
        self.read_frequency(int(np.argmin(abs(self.freq-(point.y() if is_map else point.x())))))

    def matrix_rows(self):
        if self.result is None or not self.valid():
            return []
        (x0, x1), (y0, y1) = self.graph.vb.viewRange()
        cols = (self.wl >= x0) & (self.wl <= x1)
        rows = (self.freq >= y0) & (self.freq <= y1)
        if not cols.any() or not rows.any():
            return []
        heading = f'{self.caption} · {self.quantity} · 频率 ({self.unit.currentText()}) / {spectral_title(self.ds.wl_unit)}'
        return [[heading, *map(_number, self.wl[cols])]] + [
            [_number(f), *map(_number, v)] for f, v in zip(self.freq[rows], self.result.values[np.ix_(rows,cols)])]
