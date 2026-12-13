"""Analysis: global analysis (parallel → DAS, sequential → EAS) of the dataset in view, with SVD to choose the
number of components. Series fits and trends live in a separate view."""
from __future__ import annotations

from functools import cached_property
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QSpinBox, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.globalfit import svd
from trcore.model import Signal

from .. import style
from ..widgets import NumberEdit, NumberListEdit, PinLegend, external_plot
from ..log_text import log_text
from ..plotting import spectral_title, CurvePlot, MapView, styled_plot
from ..widgets import (Card, Segmented, button, checkbox, field, fit_checkbox, fmt, hbox, hr, label, parse_float, parse_floats, sec)
from .base import Page, Switch

from .series import SeriesPage
from .oscillation import OscillationPage


class AnalysisPage(Page):
    title = '分析'

    def __init__(self, session, window):
        super().__init__(session, window)
        self._entry_seen = None
        self.result = None
        self.result_key = None
        self.drafts = {}
        self.s.entriesChanged.connect(self.prune_drafts)
        self.loading = False
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8); outer.setSpacing(8)
        content = QWidget(); lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(8)
        self.sub = Segmented([('global', '全局分析'), ('series', '系列汇总'), ('oscillation', '振荡分析')], 'global')
        self.sub.changed.connect(lambda *_: self.refresh())
        lay.addWidget(hbox(self.sub, None))
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)

        # global analysis
        g = QSplitter(Qt.Vertical); g.setChildrenCollapsible(False); g.setHandleWidth(8)
        self.view_card = Card('')
        self.view = Segmented([('spectra', '成分谱'), ('conc', '浓度'), ('resid', '残差'), ('svd', 'SVD')], 'svd')
        self.view.changed.connect(self.draw)
        self.view_card.add_head(self.view)
        self.views = QStackedWidget()
        self.p_spec = CurvePlot(time_axis=False)
        self.p_conc = CurvePlot(time_axis=True)
        self.p_resid = MapView()
        svdw = QWidget()
        sl = QVBoxLayout(svdw)
        sl.setContentsMargins(0, 0, 0, 0)
        self.svd_split = QSplitter(Qt.Horizontal)
        vectors = QSplitter(Qt.Vertical)
        for splitter in (self.svd_split, vectors):
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(6)
        self.p_s = pg.PlotWidget(enableMenu=False); styled_plot(self.p_s.getPlotItem(), '分量', 'log₁₀ 奇异值')
        self.p_u = CurvePlot(time_axis=True, x_title='延时 (ps)', y_title='时间向量 u')
        self.p_v = CurvePlot(time_axis=False, y_title='光谱向量 v')
        self.svd_split.addWidget(self.p_s)
        self.svd_split.addWidget(vectors)
        vectors.addWidget(self.p_u)
        vectors.addWidget(self.p_v)
        self.svd_split.setSizes([360, 640])
        vectors.setSizes([300, 300])
        sl.addWidget(self.svd_split, 1)
        self.svd_legend = PinLegend(self.p_u)
        sl.addWidget(self.svd_legend)
        for w in (external_plot(self.p_spec), external_plot(self.p_conc), self.p_resid, svdw):
            self.views.addWidget(w)
        self.view_card.add(self.views)
        g.addWidget(self.view_card)
        self.tau_card = Card('寿命')
        self.tau_table = QTableWidget(0, 3)
        self.tau_table.setHorizontalHeaderLabels(['分量', 'τ', '± 标准误'])
        self.tau_table.verticalHeader().hide()
        self.tau_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tau_card.add(self.tau_table)
        self.stats = label('', 'quiet', wrap=True); self.warn = label('', 'warn', wrap=True); self.warn.hide()
        self.tau_card.add(hbox(self.stats, margins=(10, 4, 10, 2)), 0)
        self.tau_card.add(hbox(self.warn, margins=(10, 0, 10, 8)), 0)
        g.addWidget(self.tau_card)
        g.setSizes([500, 220])
        self.stack.addWidget(g)
        self.switch = Switch(content, self.empty())
        outer.addWidget(self.switch)
        self._build_panel()
        global_panel = self.panel
        self.panel = QStackedWidget()
        self.panel.addWidget(global_panel)

    def _attach(self, page):
        self.stack.addWidget(page.center)
        self.panel.addWidget(page.panel)
        return page

    @cached_property
    def series(self):
        return self._attach(SeriesPage(self.s, self.win))

    @cached_property
    def oscillation(self):
        return self._attach(OscillationPage(self.s, self.win))

    def _build_panel(self):
        p = self.panel
        p.add(sec('全局分析'))
        self.model = Segmented([('parallel', '平行 → DAS'), ('sequential', '指定顺序模型 → EAS')], 'parallel')
        p.add(self.model)
        self.k = QSpinBox(); self.k.setRange(1, 6); self.k.setValue(2)
        self.refine = QSpinBox(); self.refine.setRange(0, 3)
        p.add(hbox(field('分量数 k', self.k), field('啁啾修正阶数', self.refine)))
        self.infinite = checkbox('末分量寿命为 ∞（长寿命背景）', tip='将最后一个分量的寿命固定为无穷大，表示长寿命背景')
        p.add(self.infinite)
        self.multistart = checkbox('用 5 组初始寿命检验稳定性')
        p.add(self.multistart)
        self.taus = NumberListEdit(); self.taus.setPlaceholderText('空 = 自动；如 0.5, 20')
        p.add(field('初始寿命 (ps)', self.taus))
        p.add(label('奇异值在噪声底之上的个数是 k 的起点；看 SVD 视图。啁啾修正在已有 t₀(λ) 上再拟合一个'
                    '低阶多项式，处理链里没做啁啾时才需要。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('仪器响应与时间'))
        self.fwhm = NumberEdit('0.1'); self.fit_fwhm = fit_checkbox('FWHM')
        p.add(field('FWHM (ps)', hbox(self.fwhm, self.fit_fwhm)))
        self.t0 = NumberEdit('0'); self.fit_t0 = fit_checkbox('t₀', True)
        p.add(field('t₀ (ps)', hbox(self.t0, self.fit_t0)))
        self.t_lo = NumberEdit(); self.t_hi = NumberEdit()
        self.t_lo.setPlaceholderText('最早'); self.t_hi.setPlaceholderText('最晚')
        p.add(hbox(field('拟合起 (ps)', self.t_lo), field('拟合止 (ps)', self.t_hi)))
        self.skip_svd = checkbox('跳过 SVD 降噪步骤（推荐）', True)
        p.add(self.skip_svd)
        p.add(hr())
        p.add(sec('显示'))
        self.tscale = Segmented([('linear', '线性'), ('linlog', '线性–对数'), ('log', '对数')], 'linlog')
        self.tscale.changed.connect(self.draw)
        p.add(self.tscale)
        self.error = p.add(label('', 'bad', wrap=True)); self.error.hide()
        self.go = button('运行全局分析', 'primary', self.run)
        self.fig_btn = button('加入出图', '', self.add_figure, tip='成分谱')
        self.pending = p.add(label('', 'quiet', wrap=True))
        self.pending.hide()
        p.end()
        self.fig_btn.setEnabled(False)
        for box in (self.fwhm, self.t0, self.taus, self.t_lo, self.t_hi):
            box.textChanged.connect(self.changed)
        for box in (self.k, self.refine):
            box.valueChanged.connect(self.changed)
        self.k.valueChanged.connect(self.update_svd_emphasis)
        self.model.changed.connect(self.changed)
        for box in (self.multistart, self.fit_fwhm, self.fit_t0, self.skip_svd, self.infinite):
            box.toggled.connect(self.changed)
        self.go.setToolTip('Ctrl+Enter')
        p.add_foot(self.go); p.add_foot(self.fig_btn)

    # ---- settings ---------------------------------------------------------------------------------------------
    def settings(self):
        s = dict(k=self.k.value(), model=self.model.value(), fwhm=parse_float(self.fwhm.text()),
                 fit_fwhm=self.fit_fwhm.isChecked(), t0=parse_float(self.t0.text()), fit_t0=self.fit_t0.isChecked(),
                 infinite_last=self.infinite.isChecked(), refine_chirp=self.refine.value(),
                 skip_svd=self.skip_svd.isChecked())
        if self.multistart.isChecked():
            s['starts'] = 5
        taus = parse_floats(self.taus.text())
        if taus:
            need = s['k'] - int(s['infinite_last'])
            if len(taus) != need:
                raise ValueError(f'初始寿命要 {need} 个（现在 {len(taus)} 个）')
            s['taus'] = taus
        lo, hi = parse_float(self.t_lo.text(), True), parse_float(self.t_hi.text(), True)
        if lo is not None or hi is not None:
            s['t_range'] = [lo, hi]
        return s

    def apply_settings(self, s):
        self.multistart.setChecked(s.get('starts', 1) > 1)
        self.k.setValue(s.get('k', 2)); self.model.setValue(s.get('model', 'parallel'))
        self.fwhm.setText(s.get('fwhm', 0.1)); self.fit_fwhm.setChecked(bool(s.get('fit_fwhm')))
        self.t0.setText(s.get('t0', 0)); self.fit_t0.setChecked(bool(s.get('fit_t0', True)))
        self.infinite.setChecked(bool(s.get('infinite_last'))); self.refine.setValue(int(s.get('refine_chirp', 0)))
        self.taus.setText(', '.join(str(t) for t in s.get('taus') or []))
        tr = s.get('t_range') or [None, None]
        self.t_lo.setText(tr[0]); self.t_hi.setText(tr[1])
        self.skip_svd.setChecked(bool(s.get('skip_svd', True)))

    def _key(self):
        try:
            s = self.settings()
        except ValueError:
            return None
        return (self.s.data_key(self.s.entry), repr(sorted(s.items())))

    # ---- refresh / draw ---------------------------------------------------------------------------------------
    def prune_drafts(self):
        live = {id(e) for e in self.s.entries}
        self.drafts = {k:v for k,v in self.drafts.items() if k in live}

    def changed(self, *_):
        if self.loading or self.s.entry is None or self._entry_seen is not self.s.entry:
            return
        try:
            self.drafts[id(self.s.entry)] = (self.s.entry, self.settings())
        except ValueError:
            pass
        self.pending.setText('参数已修改，当前显示上次拟合结果')
        self.pending.setVisible(self.result is not None and self.result_key != self._key())

    def seed(self, e):
        selected = self.s.fits.get(id(e))
        if selected and selected[2] and selected[2][1] == self.s.data_key(e,selected[0]):
            cfg, vals = selected[0], selected[1].values
        else:
            rec = next((r for r in reversed(self.s.history(e,'fit'))
                        if r.get('data_key') == self.s.data_key(e)
                        and (not r.get('input_key') or r['input_key'] == self.s.data_key(e,r['settings']))), None)
            if not rec:
                return {}
            cfg, vals = rec['settings'], rec['values']
        out = {}
        if cfg.get('model','exp') == 'exp':
            taus = [vals.get(f'tau{i+1}') for i in range(cfg.get('n',2))]
            if taus and all(t and t > 0 and np.isfinite(t) for t in taus):
                out.update(k=len(taus), taus=sorted(taus))
        for k in ('t0','fwhm'):
            v = vals.get(k, cfg.get(k))
            if v is not None and np.isfinite(v) and (k=='t0' or (not cfg.get('irf_file') and v>0)):
                out[k] = v
        return out

    def refresh(self):
        has = self.s.entry is not None
        self.switch.show_content(has)
        self.panel.setEnabled(has)
        key = self.sub.value()
        index = 0 if key == 'global' else self.stack.indexOf(getattr(self, key).center)
        self.stack.setCurrentIndex(index)
        self.panel.setCurrentIndex(index)
        if not has:
            return
        if key == 'oscillation':
            self.oscillation.refresh()
            return
        if key == 'series':
            self.series.refresh()
            return
        e = self.s.entry
        saved = self.s.globals.get(id(e))
        if self._entry_seen is not e or (id(e) not in self.drafts and not (e.analysis or {}).get('global')):
            switched = self._entry_seen is not e
            self._entry_seen = e
            self.loading = True
            stored = ((e.analysis or {}).get('global') or {}).get('settings')
            draft = self.drafts.get(id(e))
            self.apply_settings(draft[1] if draft and draft[0] is e else stored or self.seed(e))
            self.loading = False
            if switched:
                self.view.setValue('spectra' if saved else 'svd')
        if saved and saved[2][0] == self.s.data_key(e):
            self.result, self.result_key = saved[1:]
        else:
            self.result = self.result_key = None
            self.p_resid.set_data(None)
            self.p_spec.reset(); self.p_conc.reset()
        self.fig_btn.setEnabled(self.result is not None)
        self.pending.setVisible(self.result is not None and self.result_key != self._key())
        self.pending.setText('参数已修改，当前显示上次拟合结果')
        self.draw()

    def draw(self, *_):
        if self.s.entry is None:
            return
        saved = self.s.globals.get(id(self.s.entry))
        if self.result is not None and (not self.result_key or self.result_key[0] != self.s.data_key(self.s.entry)):
            self.result = self.result_key = None
            self.fig_btn.setEnabled(False)
            self.pending.hide()
            self.p_spec.reset()
            self.p_conc.reset()
            self.p_resid.set_data(None)
        skip = saved[0]['skip_svd'] if saved and self.result is not None and self.view.value() != 'svd' else self.skip_svd.isChecked()
        ds = self.s.fit_dataset(skip)
        mode = self.tscale.value()
        for p in (self.p_conc, self.p_u):
            p.set_scale(mode)
        self.p_resid.set_scale(mode)
        which = self.view.value()
        self.views.setCurrentIndex(['spectra', 'conc', 'resid', 'svd'].index(which))
        r = self.result
        self.tau_card.setVisible(r is not None or which != 'svd')
        self._fill_taus(r, ds)
        if which == 'svd':
            self._draw_svd(ds); return
        if r is None:
            self.view_card.setTitle('还没有结果：在右侧设置后运行全局分析（先看 SVD 选 k）')
            for p in (self.p_spec, self.p_conc):
                p.reset()
                p.legend_strip.sync_curves()
            self.p_resid.set_data(None)
            return
        colors = style.PIN_COLORS
        labels = [self._tau_text(t, ds.t_unit) for t in r.taus]
        if which == 'spectra':
            spectra = r.spectra()
            kind = 'EAS' if spectra is r.eas and r.model == 'sequential' else 'DAS'
            self.p_spec.reset()
            for i, sp in enumerate(spectra):
                self.p_spec.line(r.wl, sp, colors[i % len(colors)], 1.8, name=labels[i])
            self.p_spec.legend_strip.sync_curves()
            self.p_spec.getPlotItem().getAxis('bottom').setLabel(spectral_title(ds.wl_unit))
            self.p_spec.getPlotItem().getAxis('left').setLabel(f'{kind} ({ds.signal.unit})')
            self.view_card.setTitle(f'{kind} · {"顺序" if r.model == "sequential" else "平行"}模型')
        elif which == 'conc':
            self.p_conc.reset()
            for i in range(r.concentrations.shape[1]):
                self.p_conc.line(r.t - r.t0, r.concentrations[:, i], colors[i % len(colors)], 1.8, name=labels[i])
            self.p_conc.legend_strip.sync_curves()
            self.p_conc.getPlotItem().getAxis('bottom').setLabel(f'延时 − t₀ ({ds.t_unit})')
            self.p_conc.getPlotItem().getAxis('left').setLabel('浓度（归一化）')
            self.view_card.setTitle(f'浓度 · {"顺序" if r.model == "sequential" else "平行"}模型')
        else:
            view = SimpleNamespace(t=r.t, wl=r.wl, z=r.residual, kind='TA', wl_unit=ds.wl_unit, t_unit=ds.t_unit,
                                   signal=Signal('残差', ds.signal.unit))
            self.p_resid.set_data(view)
            self.view_card.setTitle(f'{view.signal.label} · 均方根残差 {fmt(r.rms, 3)}（各列物理时间，未按啁啾对齐）')

    def update_svd_emphasis(self, *_):
        k = self.k.value()
        if hasattr(self, 'cutoff'):
            self.cutoff.setValue(k + .5)
        for i, curve in enumerate(self.p_v.listDataItems()):
            color = pg.mkColor(style.PIN_COLORS[i % len(style.PIN_COLORS)])
            if i >= k:
                color.setAlpha(70)
            curve.setPen(pg.mkPen(color, width=1.4 if i < k else .8))

    def _draw_svd(self, ds):
        self.svd_legend.hide()
        self.p_s.clear(); self.p_u.reset(); self.p_v.reset()
        try:
            d = svd(ds, n=4)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.view_card.setTitle(f'SVD：{exc}'); return
        s = d['s'][:15]
        self.p_s.plot(np.arange(1, len(s) + 1), np.log10(s), pen=pg.mkPen(style.ACCENT, width=1.5), symbol='o',
                      symbolSize=6, symbolBrush=style.ACCENT, symbolPen=None)
        self.cutoff = pg.InfiniteLine(pos=self.k.value()+.5, angle=90, pen=pg.mkPen(style.BAD, style=Qt.DashLine))
        self.p_s.addItem(self.cutoff)
        entries = []
        for i in range(d['u'].shape[1]):
            c = style.PIN_COLORS[i % len(style.PIN_COLORS)]
            entries.append((f'分量 {i+1}', c))
            self.p_u.line(d['t'], d['u'][:, i] * d['s'][i], c, 1.4)
            self.p_v.line(d['wl'], d['v'][i], c, 1.4)
        self.update_svd_emphasis()
        self.svd_legend.set_entries(entries)
        self.p_v.getPlotItem().getAxis('bottom').setLabel(spectral_title(ds.wl_unit))
        self.view_card.setTitle(f'SVD · 前 {d["u"].shape[1]} 个分量（u 已乘奇异值）· {d["rows"].sum()} 行 × {d["cols"].sum()} 列 · 覆盖 {d["coverage"]:.1%}')

    @staticmethod
    def _tau_text(tau, unit):
        if not np.isfinite(tau):
            return 'τ = ∞'
        if unit == 'ps' and tau >= 1000:
            return f'τ = {tau / 1000:.3g} ns'
        return f'τ = {tau:.3g} {unit}'

    def _fill_taus(self, r, ds):
        if r is None:
            self.tau_table.setRowCount(0); self.stats.setText(''); self.warn.hide(); return
        self.tau_table.setRowCount(len(r.taus))
        for i, (t, se) in enumerate(zip(r.taus, r.tau_stderr)):
            cells = [f'{i + 1}', '∞' if not np.isfinite(t) else f'{fmt(t, 4)} {ds.t_unit}',
                     '—' if not np.isfinite(t) else fmt(se, 3)]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text); it.setFlags(Qt.ItemIsEnabled)
                if c == 0:
                    it.setForeground(pg.mkColor(style.PIN_COLORS[i % len(style.PIN_COLORS)]))
                self.tau_table.setItem(i, c, it)
        extra = ''
        if r.settings.get('chirp_correction'):
            extra = ' · 啁啾修正系数 ' + ', '.join(fmt(c, 3) for c in r.settings['chirp_correction'])
        trials = r.settings.get('trials', [])
        if len(trials) > 1:
            spread = np.ptp([row['taus'] for row in trials], axis=0)
            extra += ' · 寿命极差 (ps) ' + ', '.join(fmt(v, 3) for v in spread)
            extra += ' · 各起点残差平方和 ' + ', '.join(fmt(row['rss'], 4) for row in trials)
        self.stats.setText(f't₀ = {fmt(r.t0, 4)} · FWHM = {fmt(r.fwhm, 3)} · 均方根残差 {fmt(r.rms, 3)} · '
                           f'{r.points_used} 点 · {r.rows.sum()} 行 / {r.cols_used} 列 · 覆盖 {r.coverage:.1%}{extra}')
        self.warn.setText('\n'.join('⚠ ' + log_text(w) for w in r.warnings)); self.warn.setVisible(bool(r.warnings))

    # ---- actions ----------------------------------------------------------------------------------------------
    def run(self):
        try:
            settings = self.settings()
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        self.error.hide()
        ds = self.s.fit_dataset(settings['skip_svd'])
        entry, key = self.s.entry, self._key()
        self.go.setEnabled(False)

        def done(result):
            self.go.setEnabled(True)
            if not any(x is entry for x in self.s.entries) or key[0] != self.s.data_key(entry):
                self.s.message.emit('数据已改变，请重新拟合')
                return
            self.s.record_global(entry, settings, result, key)
            if entry is self.s.entry:
                self.result, self.result_key = result, key
                self.fig_btn.setEnabled(True)
                self.changed()
                if self.view.value() == 'svd':
                    self.view.setValue('spectra')
                self.draw()
            self.s.message.emit('全局分析完成 · τ = ' + ', '.join(self._tau_text(t, ds.t_unit)[4:] for t in result.taus))

        def failed(detail):
            self.go.setEnabled(True); self.error.setText(f'全局分析失败：{detail}'); self.error.show()

        self.s.run_async('全局分析', lambda: self.s.run_global(ds, settings), done, failed)

    def add_figure(self):
        saved = self.s.globals.get(id(self.s.entry))
        if not saved or saved[2][0] != self.s.data_key(self.s.entry) or self.result is not saved[1]:
            self.s.message.emit('请先对当前数据运行全局分析')
            return
        settings = saved[0]
        which = 'eas' if settings['model'] == 'sequential' else 'das'
        self.s.add_figure('components', dict(settings, which=which), f'{which.upper()} · k = {settings["k"]}')
