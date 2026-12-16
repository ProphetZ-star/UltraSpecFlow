"""Preprocess: one step of the chain at a time, its data before and after, and its parameters.

Views by step: rounds → correlation bars (click a bar to keep / drop that round, saved as this dataset's
override); chirp → the map before correction with t0(λ) points and curve; SVD → singular values; every other
step → the map and the spectrum at the cursor delay, before and after the step.
"""
from __future__ import annotations

from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QLineEdit, QSpinBox, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from trcore.globalfit import svd
from trcore.slices import mean_spectrum
from trcore.steps import STAGE_TITLES, STEPS, chirp_curve, estimate_chirp, fit_chirp, round_correlation

from .. import style
from ..plotting import spectral_title, CurvePlot, MapView, styled_plot
from ..widgets import (Card, ParamForm, STEP_HINTS, Segmented, button, field, fmt, hbox, hr, label, parse_float, sec)
from ..log_text import log_text
from ..step_help import explain
from .base import Page, Switch


class PrePage(Page):
    title = '预处理'

    def __init__(self, session, window):
        super().__init__(session, window)
        self.step = None
        self.view_after = False
        self.chirp_pts = None          # (wl, t0, strength) from estimate_chirp
        self.chirp_keep = None
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8); outer.setSpacing(8)
        content = QWidget(); lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(8)

        head = QWidget(); hl = QHBoxLayout(head); hl.setContentsMargins(4, 0, 0, 0); hl.setSpacing(8)
        tl = QVBoxLayout(); tl.setSpacing(2)
        self.h_stage = label('', 'quiet'); self.h_title = label('', 'title'); self.h_hint = label('', 'lbl', wrap=True)
        tl.addWidget(self.h_stage); tl.addWidget(self.h_title); tl.addWidget(self.h_hint)
        hl.addLayout(tl, 1)
        self.seg = Segmented([('before', '处理前'), ('after', '处理后')], 'after')
        self.seg.setFixedWidth(170)
        self.seg.changed.connect(self._seg)
        self.tscale = Segmented([('linear', '线性'), ('linlog', '线性–对数')], 'linlog')
        self.tscale.setFixedWidth(170)
        self.tscale.changed.connect(lambda _k: self._show_views())
        hl.addWidget(self.tscale, 0, Qt.AlignTop)
        hl.addWidget(self.seg, 0, Qt.AlignTop)
        lay.addWidget(head)

        self.views = QStackedWidget()
        # generic: map + spectrum
        gen = QSplitter(Qt.Vertical); gen.setChildrenCollapsible(False)
        self.g_card = Card('二维图'); self.g_map = MapView(); self.g_card.add(self.g_map)
        self.g_map.clicked.connect(self._map_click)
        self.s_card = Card('光谱 · 光标延时，处理前（灰）与处理后（蓝）')
        self.g_spec = CurvePlot(time_axis=False); self.s_card.add(self.g_spec)
        gen.addWidget(self.g_card); gen.addWidget(self.s_card); gen.setSizes([520, 260])
        self.views.addWidget(gen)
        # rounds
        self.r_card = Card('每轮与中位矩阵的相关系数 · 点柱子切换保留 / 剔除（存为本数据覆盖）')
        self.r_plot = pg.PlotWidget(enableMenu=False); styled_plot(self.r_plot.getPlotItem(), '轮次', '相关系数 r')
        self.r_plot.scene().sigMouseClicked.connect(self._round_click)
        self.r_note = label('', 'lbl', wrap=True)
        self.r_empty = label('', 'quiet', wrap=True); self.r_empty.setAlignment(Qt.AlignCenter); self.r_empty.hide()
        self.r_card.add(self.r_plot); self.r_card.add(self.r_empty)
        self.r_card.add(hbox(self.r_note, margins=(10, 4, 10, 8)), 0)
        self.views.addWidget(self.r_card)
        # chirp
        self.c_card = Card('处理前的二维图 · 白线为当前 t₀(λ)，圆点为估计点（× 为剔除的离群点）')
        self.c_map = MapView(); self.c_card.add(self.c_map)
        self.views.addWidget(self.c_card)
        # svd
        self.v_card = Card('奇异值（对数）· 虚线为保留的分量数 k')
        self.v_plot = pg.PlotWidget(enableMenu=False); styled_plot(self.v_plot.getPlotItem(), '分量', 'log₁₀ 奇异值')
        self.v_card.add(self.v_plot)
        self.views.addWidget(self.v_card)
        lay.addWidget(self.views, 1)
        self.switch = Switch(content, self.empty())
        outer.addWidget(self.switch)
        self._build_panel()

    # ---- panel ------------------------------------------------------------------------------------------------
    def _build_panel(self):
        p = self.panel
        self.scope_title = p.add(sec('修改作用于'))
        self.scope = Segmented([('template', '模板'), ('one', '仅此数据（覆盖）')], 'template')
        self.scope.changed.connect(self.s.set_scope)
        p.add(self.scope)
        self.scope_note = p.add(label('', 'quiet', wrap=True))
        self.scope_rule = p.add(hr())
        self.param_title = p.add(sec('步骤参数'))
        self.form = ParamForm(); p.add(self.form)
        self.error = p.add(label('', 'bad', wrap=True)); self.error.hide()
        # chirp tools
        self.chirp_box = QWidget(); cl = QVBoxLayout(self.chirp_box); cl.setContentsMargins(0, 4, 0, 0); cl.setSpacing(8)
        cl.addWidget(hr()); cl.addWidget(sec('啁啾估计'))
        self.c_lo = QLineEdit('-1'); self.c_hi = QLineEdit('2'); self.c_step = QLineEdit('10')
        self.c_order = QSpinBox(); self.c_order.setRange(0, 5); self.c_order.setValue(3)
        cl.addWidget(hbox(field('窗口起 (ps)', self.c_lo), field('窗口止 (ps)', self.c_hi)))
        cl.addWidget(hbox(field('波长步长', self.c_step), field('多项式阶数', self.c_order)))
        cl.addWidget(hbox(button('估计 t₀ 点', '', self.estimate), button('拟合并写入', 'primary', self.fit_write), None))
        self.c_info = label('', 'quiet', wrap=True); cl.addWidget(self.c_info)
        p.add(self.chirp_box)
        p.add(hr())
        p.add(sec('这一步做了什么'))
        # what the step does with the parameters now in the form, and how the options differ: follows the form
        # at once, before 应用
        self.explain = p.add(label('', 'lbl', wrap=True)); self.explain.setTextFormat(Qt.RichText)
        self.result_cap = p.add(label('结果', 'quiet', wrap=True))
        self.diag = p.add(label('', 'lbl', wrap=True))
        self._explain_timer = QTimer(self.panel); self._explain_timer.setSingleShot(True); self._explain_timer.setInterval(250)
        self._explain_timer.timeout.connect(self._update_explain)
        self._applied_lines = []
        self._maps = None
        self.before = None
        self._loading = self._preview = None
        p.end()
        self.reset_btn = button('清除覆盖', '', self.reset)
        self.apply_btn = button('应用', 'primary', self.apply, '应用当前参数  Ctrl+Enter')
        self.form.edited.connect(self.mark_pending)
        self.form.edited.connect(self._explain_timer.start)
        p.add_foot(hbox(self.reset_btn, self.apply_btn))
        self.remove_btn = p.add_foot(button('从处理链移除这一步', 'link', self.remove))

    # ---- state ------------------------------------------------------------------------------------------------
    def sync_scope(self, *_):
        show = (self.s.entry is not None and self.s.follows_template()
                and self.win.sidebar.isHidden())
        for widget in (self.scope_title, self.scope, self.scope_note, self.scope_rule):
            widget.setVisible(show)

    def pending(self):
        if not self.step or not hasattr(self, "_initial_form"):
            return False
        try:
            changed = self.form.values() != self._initial_form
        except ValueError:
            changed = True
        return changed

    def _stop_preview(self):
        if self._preview is not None:
            self._preview.set()
            self._preview = None

    def mark_pending(self):
        self._stop_preview()
        changed = self.pending()
        self.apply_btn.setText('应用 *' if changed else '应用')
        self.param_title.setText(f'步骤参数 · {STEPS[self.step].title}' + ('（未应用）' if changed else ''))

    def select_step(self, step):
        if step != self.step:
            self.chirp_pts = self.chirp_keep = None
        self.step = step
        self.stale = True

    def _seg(self, key):
        self.view_after = key == 'after'
        self._show_views()

    def _map_click(self, wl, t):
        if self._maps is None or self.stale:
            return
        self.s.cursor = (wl, t)
        self._draw_slices(self.g_map.ds)

    def refresh(self):
        self.stale = False
        self._stop_preview()
        self._explain_timer.stop()
        if self._loading is not None:
            self._loading.set()
            self._loading = None
        self._maps = None
        self.before = self.after = None
        has = self.s.entry is not None
        self.switch.show_content(has)
        self.panel.setEnabled(has)
        if not has:
            return
        steps = [e['step'] for e in self.s.ordered_steps()]
        if self.step not in steps:
            self.step = steps[0] if steps else None
        follows = self.s.follows_template()
        self.sync_scope()
        self.win.sidebar.highlight(self.step)
        self.apply_btn.setText('应用')
        self.scope.setValue(self.s.scope)
        e = self.s.entry
        if follows:
            self.scope_note.setText(f'改模板 {e.template} 会影响跟随它的 {self.s.template_users(e.template)} 个数据。'
                                    if self.s.scope == 'template' else
                                    '只对这份数据成立的改动（剔除某一轮、手放的 t₀ 点）存为覆盖，优先于模板。')
        if self.step is None:
            self.views.hide()
            self.param_title.setText('步骤参数')
            self.h_stage.setText(''); self.h_title.setText('处理链是空的'); self.h_hint.setText('用左侧“添加步骤”。')
            self.form.build('', {}, placeholder='处理链里还没有步骤，没有可编辑的参数。'); self.diag.setText('')
            self.explain.setText(''); self.result_cap.hide()
            self.apply_btn.setEnabled(False); self.reset_btn.setEnabled(False); self.remove_btn.setEnabled(False)
            return
        st = STEPS[self.step]
        self.h_stage.setText(STAGE_TITLES[st.stage]); self.h_title.setText(st.title)
        self.h_hint.setText(STEP_HINTS.get(self.step, ''))
        values = self.s.step_values(self.step)
        tpl = self.s.step_values(self.step, 'template') if (follows and self.s.scope == 'one'
                                                            and self.s.template_entry(self.step)) else None
        raw = self.s.raw()
        self.form.build(self.step, values, tpl, raw.wl_unit)
        try:
            self._initial_form = self.form.values()
        except ValueError:
            self._initial_form = None
        self.param_title.setText(f'步骤参数 · {st.title}')
        self.error.hide()
        self.apply_btn.setEnabled(True)
        self.reset_btn.setVisible(follows)
        self.reset_btn.setEnabled(self.s.overridden(self.step))
        self.remove_btn.setEnabled(True)
        self.remove_btn.setText(self.s.remove_text()[0])
        self.chirp_box.setVisible(self.step == 'chirp')
        self.seg.setVisible(self.step not in ('select_rounds', 'svd_denoise'))
        self.seg.setValue('after' if self.view_after else 'before')
        self._compute()

    def _compute(self):
        steps = self.s.ordered_steps()
        names = [e['step'] for e in steps]
        idx = names.index(self.step)
        enabled = steps[idx].get('enabled', True)
        if self.s.large_input():
            token = self._loading = Event()
            step = self.step
            self.views.hide()
            self.chirp_box.setEnabled(False)
            self.diag.setText('正在后台计算处理前后的数据…')
            self.diag.setToolTip('')
            self.explain.clear()

            def finish(pair=None, error=None):
                if token.is_set() or self.stale or self.step != step:
                    return
                self._loading = None
                if error is not None:
                    self.diag.setText(f'无法计算：{error}')
                    return
                self.views.show()
                self.chirp_box.setEnabled(True)
                try:
                    self._present(pair, enabled)
                    if self.s.cached_view() is not None:
                        self.win._update_top()
                except Exception as exc:
                    self.diag.setText(f'无法显示：{exc}')

            self.s.prepare_views([(idx, ()), (idx+1, ())], token, finish, lambda msg: finish(error=msg))
            return
        self.views.show()
        self.chirp_box.setEnabled(True)
        self._present((self.s.processed(upto=idx), self.s.processed(upto=idx+1)), enabled)

    def _present(self, pair, enabled):
        self.before, self.after = pair
        lines = list(self.after.log[len(self.before.log):])
        if not enabled:
            lines = ['这一步已停用（左侧复选框），数据不经过它。']
        self._applied_lines = lines
        self._update_explain()
        self._show_views()

    def _update_explain(self):
        """Explain the step with the parameters in the form; when they differ from the applied ones, run the step
        on the data that enter it to show what it would do (nothing is stored until 应用)."""
        self._stop_preview()
        if self.step is None or self.before is None or self.stale:
            return
        st = STEPS[self.step]
        applied = self.s.step_values(self.step)
        try:
            values = {**applied, **self.form.values()}
        except ValueError as ex:
            self.explain.setText(explain(self.step, applied, self.before))
            self.result_cap.setText('结果'); self.result_cap.show()
            self.diag.setText(f'参数有误：{ex}')
            return
        self.explain.setText(explain(self.step, values, self.before))
        lines, cap = self._applied_lines, '结果'
        if self.pending() and self._applied_lines[:1] != ['这一步已停用（左侧复选框），数据不经过它。']:
            cap = '结果 · 按当前选择预览，点「应用」后生效'
            try:
                if self.before.kind not in st.kinds:
                    lines = [f'{self.step}: skipped (not for {self.before.kind})']
                elif self.before.data.nbytes >= 8 << 20:
                    token = self._preview = Event()
                    before = self.before
                    params = {**st.defaults, **values}
                    if st.name == 'despike':
                        params['cancel'] = token

                    def work():
                        if token.is_set():
                            raise InterruptedError()
                        return list(st.func(before, **params).log[len(before.log):])

                    def finish(result):
                        if not token.is_set() and before is self.before and not self.stale:
                            self._display_lines(cap, result)

                    self._display_lines(cap, ['正在后台预览…'])
                    self.s.run_async('预览处理步骤', work, finish,
                                     lambda msg: finish([f'无法预览：{msg}']), report_failure=False)
                    return
                else:
                    preview = st.func(self.before, **{**st.defaults, **values})
                    lines = list(preview.log[len(self.before.log):])
            except Exception as ex:          # e.g. a file being typed, or a selection that leaves no round
                lines = [f'无法预览：{ex}']
        self._display_lines(cap, lines)

    def _display_lines(self, cap, lines):
        self.result_cap.setText(cap); self.result_cap.show()
        self.diag.setToolTip('\n'.join(lines))
        self.diag.setText('\n'.join(log_text(line) for line in lines) or '—')

    def _show_views(self):
        if self.s.entry is None or self.step is None or self.before is None:
            return
        for m in (self.g_map, self.c_map):
            m.set_scale(self.tscale.value())
        self.tscale.setVisible(self.step not in ('select_rounds', 'svd_denoise'))
        if self.step == 'select_rounds':
            self.views.setCurrentWidget(self.r_card); self._rounds_view()
        elif self.step == 'chirp':
            self.views.setCurrentIndex(2); self._chirp_view()
        elif self.step == 'svd_denoise':
            self.views.setCurrentIndex(3); self._svd_view()
        else:
            self.views.setCurrentIndex(0); self._generic_view()

    # ---- views ------------------------------------------------------------------------------------------------
    def _generic_view(self):
        # Maps, shared colour limits and both traces use the same physical time grid.
        before = self.before.aligned()
        after = before if self.before is self.after else self.after.aligned()
        view = after if self.view_after else before
        # Before and after share one colour range when the signal unit is the same, so switching shows what the step
        # did and not a rescaled colour bar; a step that changes the unit (e.g. R(λ) → a.u.) gets its own range.
        levels, note = None, ''
        if self.before.signal.unit == self.after.signal.unit and self.before.kind == self.after.kind:
            from ..plotting import auto_levels
            a, b = auto_levels(before.z, view.kind), auto_levels(after.z, view.kind)
            levels, note = (min(a[0], b[0]), max(a[1], b[1])), ' · 前后共用色标'
        else:
            note = ' · 单位改变：前后色标各自独立'
        self.g_card.setTitle(f'二维图 · {"处理后" if self.view_after else "处理前"} · {view.signal.label}{note}')
        self.g_map.set_data(view, levels=levels)
        # Keep only the two means for subsequent clicks, not another round stack.
        self._maps = [(d.t, d.wl, d.z) for d in (before, after)]
        self._draw_slices(view)

    def _draw_slices(self, view):
        wl, t = self.s.cursor
        if t is None or not (view.t.min() <= t <= view.t.max()):
            t = float(view.t[np.argmax(np.nanmax(np.abs(np.nan_to_num(view.z)), axis=1))])
        if wl is None:
            wl = float(np.median(view.wl))
        self.s.cursor = (wl, t)
        self.g_map.set_cursor(wl, t)
        self.g_spec.reset()
        for (times, axis, z), color, width in zip(self._maps, ('#9aa3af', style.ACCENT), (1.2, 1.6)):
            y, _ = mean_spectrum(times, z, t)
            self.g_spec.line(axis, y, color, width)
        self.g_spec.getPlotItem().getAxis('bottom').setLabel(spectral_title(self.after.wl_unit))
        self.g_spec.getPlotItem().getAxis('left').setLabel(self.after.signal.label)
        self.s_card.setTitle(f'光谱 · {fmt(t, 3)} ps，处理前（灰）与处理后（蓝）')

    def _rounds_view(self):
        self.r_plot.clear()
        corr = round_correlation(self.before)
        used = self.after.round_used
        n = len(corr)
        # One round: an empty axis would only show meaningless ticks, so say it in the middle of the card.
        self.r_plot.setVisible(n >= 2); self.r_empty.setVisible(n < 2); self.r_note.setVisible(n >= 2)
        if n < 2:
            self.r_empty.setText(f'这份数据只有 {n} 轮，没有可比较的轮次，无需按轮次剔除。')
            return
        x = np.arange(1, n + 1)
        step = max(1, int(np.ceil(n / 20)))
        self.r_plot.getPlotItem().getAxis('bottom').setTicks([[(int(i), str(int(i))) for i in x[::step]], []])
        y = np.nan_to_num(corr, nan=0.0)
        self.r_plot.addItem(pg.BarGraphItem(x=x, height=y, width=0.6,
                                            brushes=[pg.mkBrush(style.ACCENT if u else '#c9ced6') for u in used],
                                            pens=[pg.mkPen(None)] * n))
        thr = self.s.step_values('select_rounds').get('min_correlation')
        if thr is not None:
            self.r_plot.addItem(pg.InfiniteLine(pos=thr, angle=0, pen=pg.mkPen(style.BAD, style=Qt.DashLine)))
        lo = min(0.0, float(np.nanmin(y)))
        self.r_plot.setYRange(lo, 1.02); self.r_plot.setXRange(0.4, n + 0.6)
        dropped = [str(i + 1) for i in range(n) if not used[i]]
        finite = np.isfinite(corr)
        unmet = thr is not None and not (used & finite & (corr >= thr)).any()
        unknown = int((~finite).sum())
        self.r_note.setText(f'使用 {int(used.sum())}/{n} 轮' + (f'，剔除 #{", #".join(dropped)}' if dropped else '')
                            + (f'；阈值 r ≥ {thr:g}' if thr is not None else '') +
                            (f'。共 {unknown} 轮无法计算相关系数' if unknown else '') +
                            ('。无法评估所选轮次，未按阈值剔除，请检查数据。' if unmet and not finite[used].any() else
                             '。没有轮次达到阈值，可能信号太弱，本次未按阈值剔除；点柱子可手动切换。' if unmet else
                             '。手动切换存为这份数据的覆盖；低于阈值的轮次即使手动保留也会被阈值剔除。'))

    def _round_click(self, ev):
        if self.step != 'select_rounds' or ev.button() != Qt.LeftButton:
            return
        p = self.r_plot.getPlotItem().vb.mapSceneToView(ev.scenePos())
        r = int(round(p.x())) - 1
        n = self.before.n_rounds
        if not (0 <= r < n):
            return
        values = self.s.step_values('select_rounds')
        current = values.get('rounds')
        keep = set(range(n)) if current is None else set(current)
        keep ^= {r}
        if not keep:
            self.s.message.emit('至少要保留一轮'); return
        values['rounds'] = None if keep == set(range(n)) else sorted(keep)
        self.s.set_params('select_rounds', values, scope='one')

    def _chirp_view(self):
        if self.view_after:
            self.c_card.setTitle(f'处理后的二维图 · {self.after.signal.label} · 已按 t₀(λ) 对齐')
            self.c_map.set_data(self.after.aligned())
            self.c_map.set_overlay()
            return
        self.c_card.setTitle(f'处理前的二维图 · {self.before.signal.label} · 白线为当前 t₀(λ)，圆点为估计点（× 为剔除的离群点）')
        base = self.before.aligned()
        self.c_map.set_data(base)
        v = self.s.step_values('chirp')
        curve = chirp_curve(base.wl, v.get('coefficients') or [0], v.get('reference', 550.0))
        pts = bad = None
        if self.chirp_pts is not None:
            w, t0, _ = self.chirp_pts
            keep = self.chirp_keep if self.chirp_keep is not None else np.ones(len(w), bool)
            pts, bad = (w[keep], t0[keep]), (w[~keep], t0[~keep])
        self.c_map.set_overlay(base.wl, curve, pts, bad)

    def _svd_view(self):
        self.v_plot.clear()
        try:
            r = svd(self.before, n=20)
        except ValueError as exc:
            self.v_card.setTitle(f'奇异值：{exc}'); return
        s = r['s'][:20]
        self.v_plot.plot(np.arange(1, len(s) + 1), np.log10(s), pen=pg.mkPen(style.ACCENT, width=1.5),
                         symbol='o', symbolSize=6, symbolBrush=style.ACCENT, symbolPen=None)
        k = self.s.step_values('svd_denoise').get('k', 5)
        self.v_plot.addItem(pg.InfiniteLine(pos=k + 0.5, angle=90, pen=pg.mkPen(style.BAD, style=Qt.DashLine)))

    # ---- actions ----------------------------------------------------------------------------------------------
    def apply(self):
        try:
            values = self.form.values()
        except ValueError as exc:
            self.error.setText(str(exc)); self.error.show(); return
        try:
            self.s.set_params(self.step, values)
            self._initial_form = values
            self.mark_pending()
        except Exception as exc:
            self.error.setText(f'没有应用：{exc}'); self.error.show()

    def reset(self):
        self.s.clear_override(self.step)

    def remove(self):
        text, n = self.s.remove_text()
        if n > 1 and QMessageBox.question(self.center, '移除步骤', f'{text}？\n其他数据也会失去这一步；只改这份数据请切到“仅此数据”。') \
                != QMessageBox.Yes:
            return
        self.s.remove_step(self.step)

    def estimate(self):
        try:
            lo, hi = parse_float(self.c_lo.text()), parse_float(self.c_hi.text())
            step = parse_float(self.c_step.text())
            self.chirp_pts = estimate_chirp(self.before, t_window=(lo, hi), wl_step=step)
            self.chirp_keep = None
        except ValueError as exc:
            self.c_info.setText(f'估计失败：{exc}'); return
        self.c_info.setText(f'{len(self.chirp_pts[0])} 个点（每 {fmt(step)} {self.before.wl_unit} 一个）。'
                            '“拟合并写入”用多项式拟合并剔除离群点。')
        self.view_after = False; self.seg.setValue('before')
        self._chirp_view()

    def fit_write(self):
        if self.chirp_pts is None:
            self.estimate()
            if self.chirp_pts is None:
                return
        w, t0, _ = self.chirp_pts
        coef, ref, rms, keep = fit_chirp(w, t0, order=self.c_order.value())
        self.chirp_keep = keep
        old = self.s.step_values('chirp')
        if any(old.get('coefficients') or [0]):
            # the points were measured on data with the old chirp applied before this step? No: estimates use the
            # data before this step, so the new curve replaces the old one.
            pass
        self.c_info.setText(f'拟合 {int(keep.sum())}/{len(keep)} 点，残差 rms {fmt(rms, 3)} ps，阶数 {len(coef) - 1}。')
        self.s.set_params('chirp', dict(coefficients=coef, reference=round(ref, 3)))
