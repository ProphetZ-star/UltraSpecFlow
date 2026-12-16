"""Analysis: global analysis (parallel → DAS, sequential → EAS) of the dataset in view, with SVD to choose the
number of components. Series fits and trends live in a separate view."""
from __future__ import annotations

from functools import cached_property
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QSizePolicy, QSpinBox, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.globalfit import svd
from trcore.model import Signal

from .. import style
from ..widgets import NumberEdit, NumberListEdit, PinLegend, external_plot
from ..log_text import log_text
from ..plotting import align_left_axes, spectral_title, CurvePlot, MapView, styled_plot
from ..widgets import (Card, Segmented, button, checkbox, field, fit_checkbox, fmt, hbox, hr, label, parse_float, parse_floats, sec)
from .base import Page, Switch

from .series import SeriesPage
from .oscillation import OscillationPage


class AnalysisPage(Page):
    title = '分析'

    def __init__(self, session, window):
        super().__init__(session, window)
        self._entry_seen = None
        self._running = False
        self.result = None
        self.result_key = None
        self.drafts = {}
        self.s.entriesChanged.connect(self.prune_drafts)
        self.loading = False
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8); outer.setSpacing(8)
        content = QWidget(); lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(8)
        self.sub = Segmented([('global', '全局分析'), ('oscillation', '振荡分析'), ('series', '系列汇总')], 'global')
        self.sub.changed.connect(lambda *_: self.refresh())
        lay.addWidget(hbox(self.sub, None))
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)

        # global analysis
        g = QSplitter(Qt.Vertical); g.setChildrenCollapsible(False); g.setHandleWidth(8)
        self.view_card = Card('')
        self.view = Segmented([('spectra', '成分谱'), ('conc', '浓度'), ('resid', '残差'), ('svd', 'SVD')], 'spectra')
        self.view.changed.connect(self.draw)
        self.view_card.add_head(self.view)
        self.views = QStackedWidget()
        # The guide needs no plotting scenes. Construct each view on first use.
        self.svd_hidden = set()
        self._svd_cache = None
        self.guide = self._guide()
        self.views.addWidget(self.guide)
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

    @cached_property
    def p_spec(self):
        plot = CurvePlot(time_axis=False)
        self.views.addWidget(external_plot(plot))
        return plot

    @cached_property
    def p_conc(self):
        plot = CurvePlot(time_axis=True)
        self.views.addWidget(external_plot(plot))
        return plot

    @cached_property
    def p_resid(self):
        plot = MapView()
        plot.hovered.connect(self.win.show_hover)
        self.views.addWidget(plot)
        return plot

    @cached_property
    def _svd_panel(self):
        svdw = QWidget()
        sl = QVBoxLayout(svdw)
        sl.setContentsMargins(0, 0, 0, 0)
        # Two rows: singular values beside u, then v across the full width.
        svd_split = QSplitter(Qt.Vertical)
        top = QSplitter(Qt.Horizontal)
        for splitter in (svd_split, top):
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(6)
        p_s = pg.PlotWidget(enableMenu=False); styled_plot(p_s.getPlotItem(), '分量', 'log₁₀ 奇异值')
        p_u = CurvePlot(time_axis=True, x_title='延时 (ps)', y_title='时间向量 u')
        p_v = CurvePlot(time_axis=False, y_title='光谱向量 v')
        top.addWidget(p_s)
        top.addWidget(p_u)
        top.setSizes([380, 620])
        svd_split.addWidget(top)
        svd_split.addWidget(p_v)
        svd_split.setSizes([320, 320])
        align_left_axes(p_s, p_v)      # the two left frames line up
        sl.addWidget(svd_split, 1)
        svd_legend = PinLegend(p_u)
        svd_legend.toggled.connect(self.toggle_component)
        sl.addWidget(svd_legend)
        self.views.addWidget(svdw)
        return SimpleNamespace(widget=svdw, split=svd_split, legend=svd_legend, s=p_s, u=p_u, v=p_v)

    @property
    def p_s(self):
        return self._svd_panel.s

    @property
    def p_u(self):
        return self._svd_panel.u

    @property
    def p_v(self):
        return self._svd_panel.v

    @property
    def svd_split(self):
        return self._svd_panel.split

    @property
    def svd_legend(self):
        return self._svd_panel.legend

    def _clear_results(self):
        for name in ('p_spec', 'p_conc'):
            plot = vars(self).get(name)
            if plot is not None:
                plot.reset()
                plot.legend_strip.sync_curves()
        if 'p_resid' in vars(self):
            self.p_resid.set_data(None)

    def _guide(self):
        """What the result views show before the first run: what global analysis does, and the two next steps."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addStretch(2)
        text = label('用同一组共享寿命同时拟合全部波长，得到各寿命对应的成分谱（平行模型 → DAS，顺序模型 → EAS）。\n'
                     '在右侧确认分量数 k 后即可运行；不确定 k 时，可先看 SVD 作参考。', 'quiet', wrap=True)
        text.setAlignment(Qt.AlignCenter)
        # Centred by stretches, not an alignment flag: an aligned item gets its size hint's height, which
        # at fractional display scaling is less than the wrapped lines need. Without the flag the layouts
        # ask the label for its height at the width it actually gets.
        text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        text.setMaximumWidth(520)
        self.guide_text = text
        row = QHBoxLayout()
        row.addStretch(1); row.addWidget(text, 8); row.addStretch(1)     # the label takes the width, up to 520
        lay.addLayout(row)
        self.guide_run = button('运行全局分析', 'primary', self.run)
        self.guide_svd = button('查看 SVD 参考分量数', '', self.show_svd)
        lay.addSpacing(10)
        lay.addWidget(hbox(None, self.guide_run, self.guide_svd, None))
        lay.addStretch(3)
        return w

    def show_svd(self):
        self.view.setValue('svd')
        self.draw()

    def toggle_component(self, index):
        self.svd_hidden ^= {int(index)}
        if self.view.value() == 'svd' and self.s.entry is not None:
            self.draw()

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
        p.add(label('不确定 k 时可切到 SVD 视图参考：噪声底之上的奇异值个数可作为 k 的起点。啁啾修正在已有 t₀(λ) 上再拟合一个'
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
                self.view.setValue('spectra')
                self.svd_hidden.clear()
        if saved and saved[2][0] == self.s.data_key(e):
            self.result, self.result_key = saved[1:]
        else:
            self.result = self.result_key = None
            self._clear_results()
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
            self._clear_results()
        which = self.view.value()
        r = self.result
        self.tau_card.setVisible(r is not None)
        if r is None and which != 'svd':
            self._fill_taus(None, None)
            self.view_card.setTitle('全局分析 · 还没有结果')
            self.views.setCurrentWidget(self.guide)
            return
        skip = saved[0]['skip_svd'] if saved and r is not None and which != 'svd' else self.skip_svd.isChecked()
        ds = self.s.fit_dataset(skip)
        self._fill_taus(r, ds)
        if which == 'svd':
            self.views.setCurrentWidget(self._svd_panel.widget)
            self.p_u.set_scale(self.tscale.value())
            self._draw_svd(ds)
            return
        colors = style.PIN_COLORS
        labels = [self._tau_text(t, ds.t_unit) for t in r.taus]
        if which == 'spectra':
            self.views.setCurrentWidget(self.p_spec.parentWidget())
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
            self.views.setCurrentWidget(self.p_conc.parentWidget())
            self.p_conc.set_scale(self.tscale.value())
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
            self.views.setCurrentWidget(self.p_resid)
            self.p_resid.set_scale(self.tscale.value())
            self.p_resid.set_data(view)
            self.view_card.setTitle(f'{view.signal.label} · 均方根残差 {fmt(r.rms, 3)}（各列物理时间，未按啁啾对齐）')

    def update_svd_emphasis(self, *_):
        if '_svd_panel' not in vars(self):
            return
        k = self.k.value()
        if hasattr(self, 'cutoff'):
            self.cutoff.setValue(k + .5)
        for i, curve in enumerate(self.p_v.listDataItems()):     # hidden components stay in the list
            color = pg.mkColor(style.PIN_COLORS[i % len(style.PIN_COLORS)])
            if i >= k:
                color.setAlpha(70)
            curve.setPen(pg.mkPen(color, width=1.4 if i < k else .8))

    def _draw_svd(self, ds):
        self.svd_legend.hide()
        self.p_s.clear(); self.p_u.reset(); self.p_v.reset()
        try:
            # Changing visibility or time scales only changes presentation.
            # Do not keep a large evicted dataset or the full SVD bases alive.
            if self._svd_cache is None or self._svd_cache[0]() is not ds:
                d = svd(ds, n=4)
                d['u'], d['v'] = d['u'].copy(), d['v'].copy()
                self._svd_cache = ref(ds), d
            else:
                d = self._svd_cache[1]
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.view_card.setTitle(f'SVD：{exc}'); return
        s = d['s'][:15]
        self.p_s.plot(np.arange(1, len(s) + 1), np.log10(s), pen=pg.mkPen(style.ACCENT, width=1.5), symbol='o',
                      symbolSize=6, symbolBrush=style.ACCENT, symbolPen=None)
        self.cutoff = pg.InfiniteLine(pos=self.k.value()+.5, angle=90, pen=pg.mkPen(style.BAD, style=Qt.DashLine))
        self.p_s.addItem(self.cutoff)
        entries = []
        n = d['u'].shape[1]
        self.svd_hidden &= set(range(n))
        for i in range(n):
            c = style.PIN_COLORS[i % len(style.PIN_COLORS)]
            entries.append((f'分量 {i+1}', c))
            shown = i not in self.svd_hidden
            # Hidden curves are kept (invisible) so the index stays the component number;
            # the right-click CSV only takes visible curves.
            for curve in (self.p_u.line(d['t'], d['u'][:, i] * d['s'][i], c, 1.4),
                          self.p_v.line(d['wl'], d['v'][i], c, 1.4)):
                curve.setVisible(shown)
        self.update_svd_emphasis()
        self.svd_legend.set_entries(entries, hidden=self.svd_hidden, tip='左键点击隐藏 / 显示分量')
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
    def _set_running(self, running):
        self._running = running
        self.go.setEnabled(not running)
        self.guide_run.setEnabled(not running)

    def run(self):
        if self._running or self.s.entry is None:
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        self.error.hide()
        ds = self.s.fit_dataset(settings['skip_svd'])
        entry, key = self.s.entry, self._key()
        self._set_running(True)

        def done(result):
            self._set_running(False)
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
            self._set_running(False)
            if self.s.entry is not entry or key[0] != self.s.data_key(entry):
                return
            self.error.setText(f'全局分析失败：{detail}'); self.error.show()

        try:
            self.s.run_async('全局分析', lambda: self.s.run_global(ds, settings), done, failed)
        except Exception:
            self._set_running(False)
            raise

    def add_figure(self):
        saved = self.s.globals.get(id(self.s.entry))
        if not saved or saved[2][0] != self.s.data_key(self.s.entry) or self.result is not saved[1]:
            self.s.message.emit('请先对当前数据运行全局分析')
            return
        settings = saved[0]
        which = 'eas' if settings['model'] == 'sequential' else 'das'
        self.s.add_figure('components', dict(settings, which=which), f'{which.upper()} · k = {settings["k"]}')
