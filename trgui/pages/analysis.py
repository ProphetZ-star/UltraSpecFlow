"""Analysis: global analysis (parallel → DAS, sequential → EAS) of the dataset in view, with SVD to choose the
number of components. Series summary, spectral features and anisotropy are planned (v2)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QLineEdit, QSpinBox, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.globalfit import svd

from .. import style
from ..log_text import log_text
from ..plotting import CurvePlot, MapView, styled_plot
from ..widgets import (Card, Segmented, button, checkbox, field, fmt, hbox, hr, label, parse_float, parse_floats, sec)
from .base import Page, Switch

V2 = {'series': ('系列汇总', '同一系列（通量 / 温度）的数据并排：各自的拟合寿命、幅度随系列变量的变化，'
                 '以及归一化动力学叠图。计划在 v2。'),
      'features': ('谱特征', '逐延时追踪峰位、半高宽和积分面积（光谱扩散、红移）。计划在 v2。'),
      'aniso': ('各向异性', '由 ∥ 与 ⊥ 两份数据算 r(t) = (I∥ − I⊥)/(I∥ + 2I⊥) 并拟合。计划在 v2。')}


class AnalysisPage(Page):
    title = '分析'

    def __init__(self, session, window):
        super().__init__(session, window)
        self._entry_seen = None
        self.result = None
        self.result_key = None
        outer = QVBoxLayout(self.center); outer.setContentsMargins(12, 12, 12, 12); outer.setSpacing(8)
        content = QWidget(); lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(8)
        self.sub = Segmented([('global', '全局分析'), ('series', '系列汇总 · v2'), ('features', '谱特征 · v2'),
                              ('aniso', '各向异性 · v2')], 'global')
        self.sub.changed.connect(self._sub)
        self.sub.hide()        # the v2 views appear in the navigation once they exist (review 2026-12-11)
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
        svdw = QWidget(); sl = QHBoxLayout(svdw); sl.setContentsMargins(0, 0, 0, 0); sl.setSpacing(4)
        self.p_s = pg.PlotWidget(); styled_plot(self.p_s.getPlotItem(), '分量', 'log₁₀ 奇异值')
        self.p_u = CurvePlot(time_axis=True, x_title='Delay (ps)', y_title='时间向量 u')
        self.p_v = CurvePlot(time_axis=False, y_title='光谱向量 v')
        sl.addWidget(self.p_s, 2); sl.addWidget(self.p_u, 3); sl.addWidget(self.p_v, 3)
        for w in (self.p_spec, self.p_conc, self.p_resid, svdw):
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
        self.placeholders = {}
        for key, (title, text) in V2.items():
            w = QWidget(); pl = QVBoxLayout(w); pl.addStretch(1)
            pl.addWidget(label(title, 'title'), 0, Qt.AlignHCenter)
            t = label(text, 'quiet', wrap=True); t.setMaximumWidth(520); pl.addWidget(t, 0, Qt.AlignHCenter)
            pl.addStretch(2)
            self.stack.addWidget(w); self.placeholders[key] = w
        self.switch = Switch(content, self.empty())
        outer.addWidget(self.switch)
        self._build_panel()

    def _build_panel(self):
        p = self.panel
        p.add(sec('全局分析'))
        self.model = Segmented([('parallel', '平行 → DAS'), ('sequential', '指定顺序模型 → EAS')], 'parallel')
        p.add(self.model)
        self.k = QSpinBox(); self.k.setRange(1, 6); self.k.setValue(2)
        self.refine = QSpinBox(); self.refine.setRange(0, 3)
        p.add(hbox(field('分量数 k', self.k), field('啁啾修正阶数', self.refine)))
        self.infinite = checkbox('最后一个分量寿命无限长（长寿命背景）')
        p.add(self.infinite)
        self.multistart = checkbox('用 5 组初始寿命检验稳定性')
        p.add(self.multistart)
        self.taus = QLineEdit(); self.taus.setPlaceholderText('空 = 自动；如 0.5, 20')
        p.add(field('初始寿命 (ps)', self.taus))
        p.add(label('奇异值在噪声底之上的个数是 k 的起点；看 SVD 视图。啁啾修正在已有 t₀(λ) 上再拟合一个'
                    '低阶多项式，处理链里没做啁啾时才需要。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('仪器响应与时间'))
        self.fwhm = QLineEdit('0.1'); self.fit_fwhm = checkbox('拟合 FWHM')
        p.add(hbox(field('FWHM (ps)', self.fwhm), self.fit_fwhm))
        self.t0 = QLineEdit('0'); self.fit_t0 = checkbox('拟合 t₀', True)
        p.add(hbox(field('t₀ (ps)', self.t0), self.fit_t0))
        self.t_lo = QLineEdit(); self.t_hi = QLineEdit()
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
        p.end()
        self.go = button('运行全局分析', 'primary', self.run)
        self.fig_btn = button('加入出图 · component_spectra', '', self.add_figure)
        p.add_foot(self.go); p.add_foot(self.fig_btn)

    def _sub(self, key):
        self.stack.setCurrentIndex(0 if key == 'global' else list(V2).index(key) + 1)
        self.panel.setEnabled(key == 'global' and self.s.entry is not None)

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
        self.fwhm.setText(fmt(s.get('fwhm', 0.1))); self.fit_fwhm.setChecked(bool(s.get('fit_fwhm')))
        self.t0.setText(fmt(s.get('t0', 0))); self.fit_t0.setChecked(bool(s.get('fit_t0', True)))
        self.infinite.setChecked(bool(s.get('infinite_last'))); self.refine.setValue(int(s.get('refine_chirp', 0)))
        self.taus.setText(', '.join(fmt(t) for t in s.get('taus') or []))
        tr = s.get('t_range') or [None, None]
        self.t_lo.setText(fmt(tr[0])); self.t_hi.setText(fmt(tr[1]))
        self.skip_svd.setChecked(bool(s.get('skip_svd', True)))

    def _key(self):
        try:
            s = self.settings()
        except ValueError:
            return None
        return (self.s.data_key(self.s.entry), repr(sorted(s.items())))

    # ---- refresh / draw ---------------------------------------------------------------------------------------
    def refresh(self):
        has = self.s.entry is not None
        self.switch.show_content(has)
        self.panel.setEnabled(has and self.sub.value() == 'global')
        if not has:
            return
        e = self.s.entry
        if self._entry_seen is not e:
            self._entry_seen = e
            saved = self.s.globals.get(id(e))
            if saved:
                self.apply_settings(saved[0]); self.result, self.result_key = saved[1], saved[2]
                self.view.setValue('spectra')
            else:
                self.result = None; self.view.setValue('svd')
                stored = (e.analysis or {}).get('global')
                if stored and stored.get('settings'):      # a reopened project: settings back, run again to see it
                    self.apply_settings(stored['settings'])
                    taus = ', '.join(fmt(t, 3) for t in stored.get('taus') or [])
                    self.s.message.emit(f'上次全局分析（{stored.get("when", "")}）：τ = {taus}；点“运行”重新计算')
        self.draw()

    def draw(self, *_):
        if self.s.entry is None:
            return
        ds = self.s.fit_dataset(self.skip_svd.isChecked())
        mode = self.tscale.value()
        for p in (self.p_conc, self.p_u):
            p.set_scale(mode)
        self.p_resid.set_scale(mode)
        which = self.view.value()
        self.views.setCurrentIndex(['spectra', 'conc', 'resid', 'svd'].index(which))
        r = self.result
        stale = r is not None and self.result_key != self._key()
        self._fill_taus(r, ds)
        if which == 'svd':
            self._draw_svd(ds); return
        if r is None:
            self.view_card.setTitle('还没有结果：在右侧设置后运行全局分析（先看 SVD 选 k）')
            for p in (self.p_spec, self.p_conc):
                p.reset()
            self.p_resid.set_data(None)
            return
        note = ' · 结果已过期（数据或设置变了），重新运行' if stale else ''
        colors = style.PIN_COLORS
        labels = [self._tau_text(t, ds.t_unit) for t in r.taus]
        if which == 'spectra':
            spectra = r.spectra()
            kind = 'EAS' if spectra is r.eas and r.model == 'sequential' else 'DAS'
            self.p_spec.reset()
            self.p_spec.getPlotItem().addLegend(offset=(-10, 10))
            for i, sp in enumerate(spectra):
                self.p_spec.line(r.wl, sp, colors[i % len(colors)], 1.8, name=labels[i])
            self.p_spec.getPlotItem().getAxis('bottom').setLabel(f'λ ({ds.wl_unit})')
            self.p_spec.getPlotItem().getAxis('left').setLabel(f'{kind} ({ds.signal.unit})')
            self.view_card.setTitle(f'{kind} · {r.model}{note}')
        elif which == 'conc':
            self.p_conc.reset()
            self.p_conc.getPlotItem().addLegend(offset=(-10, 10))
            for i in range(r.concentrations.shape[1]):
                self.p_conc.line(r.t - r.t0, r.concentrations[:, i], colors[i % len(colors)], 1.8, name=labels[i])
            self.p_conc.getPlotItem().getAxis('bottom').setLabel(f'Delay − t₀ ({ds.t_unit})')
            self.p_conc.getPlotItem().getAxis('left').setLabel('浓度（归一化）')
            self.view_card.setTitle(f'浓度 · {"顺序" if r.model == "sequential" else "平行"}模型{note}')
        else:
            view = SimpleNamespace(t=r.t, wl=r.wl, z=r.residual, kind='TA', wl_unit=ds.wl_unit, t_unit=ds.t_unit,
                                   signal=SimpleNamespace(label=f'残差 ({ds.signal.unit})'))
            self.p_resid.set_data(view)
            self.view_card.setTitle(f'残差图 · rms {fmt(r.rms, 3)}（各列物理时间，未按啁啾对齐）{note}')

    def _draw_svd(self, ds):
        self.p_s.clear(); self.p_u.reset(); self.p_v.reset()
        try:
            d = svd(ds, n=4)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.view_card.setTitle(f'SVD：{exc}'); return
        s = d['s'][:15]
        self.p_s.plot(np.arange(1, len(s) + 1), np.log10(s), pen=pg.mkPen(style.ACCENT, width=1.5), symbol='o',
                      symbolSize=6, symbolBrush=style.ACCENT, symbolPen=None)
        self.p_s.addItem(pg.InfiniteLine(pos=self.k.value() + 0.5, angle=90, pen=pg.mkPen(style.BAD, style=Qt.DashLine)))
        for i in range(d['u'].shape[1]):
            c = style.PIN_COLORS[i % len(style.PIN_COLORS)]
            self.p_u.line(d['t'], d['u'][:, i] * d['s'][i], c, 1.4)
            self.p_v.line(d['wl'], d['v'][i], c, 1.4)
        self.p_v.getPlotItem().getAxis('bottom').setLabel(f'λ ({ds.wl_unit})')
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
        self.stats.setText(f't₀ = {fmt(r.t0, 4)} · FWHM = {fmt(r.fwhm, 3)} · rms {fmt(r.rms, 3)} · '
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
            self.s.record_global(entry, settings, result, key)
            if entry is self.s.entry:
                self.result, self.result_key = result, key
                if self.view.value() == 'svd':
                    self.view.setValue('spectra')
                self.draw()
            self.s.message.emit('全局分析完成 · τ = ' + ', '.join(self._tau_text(t, ds.t_unit)[4:] for t in result.taus))

        def failed(detail):
            self.go.setEnabled(True); self.error.setText(f'全局分析失败：{detail}'); self.error.show()

        self.s.run_async('全局分析', lambda: self.s.run_global(ds, settings), done, failed)

    def add_figure(self):
        try:
            settings = self.settings()
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        which = 'eas' if settings['model'] == 'sequential' else 'das'
        self.s.add_figure('components', dict(settings, which=which), f'{which.upper()} · k = {settings["k"]}')
