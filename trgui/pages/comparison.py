"""Read-only comparison of visible pins. No change to the single-curve editor."""
from threading import Event

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QStackedWidget, QTableWidget, QTableWidgetItem

from trcore.slices import kinetics, spectrum
from .series import metric_name, unit_of
from .. import style
from ..plotting import spectral_title
from ..widgets import button, concise, fmt


def table_stack(page, card):
    page.table_card = card
    page.table_stack = QStackedWidget()
    page.table_stack.addWidget(page.table)
    card.add(page.table_stack)


def model_name(cfg):
    name = cfg.get('shape', cfg.get('model', 'exp'))
    title = {'exp': '指数', 'stretched': '拉伸指数', 'bimolecular': '双分子',
             'gaussian': '高斯', 'lorentzian': '洛伦兹'}.get(name, name)
    return f"{title} × {cfg.get('n', 1)}"


class Comparison(QObject):
    progress = Signal(object, int, int)

    def __init__(self, batch):
        p = batch.page
        super().__init__(p.table_stack)
        self.batch, self.page, self.s = batch, p, batch.s
        self.kinetic = batch.mode == 'fit'
        self.coord = batch.coord
        self.entry = None
        self.token = None
        self.pending_single = None
        self.inflight = False
        self.resume_after_cancel = False
        self.errors = {}
        self.preferred = None
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(25)
        p.table_stack.addWidget(self.table)
        self.title = p.table_card.title.text()
        self.cancel = p.table_card.add_head(button('取消恢复', 'small', self.stop))
        self.cancel.hide()
        self.progress.connect(self.report)
        self.position = p.center_wl if self.kinetic else p.delay
        self.actions = [p.go, self.position, p.fig_btn if self.kinetic else p.add,
                        p.export_btn if self.kinetic else p.export]
        self.tips = [w.toolTip() for w in self.actions]
        self.status = p.stats if self.kinetic else p.status
        self.s.currentChanged.connect(self.leave)

    @property
    def active(self):
        return self.entry is not None

    def enter(self):
        if not self.active:
            self.entry = self.s.entry
            self.preferred = self.batch.cfg
            self.errors.clear()
            self.page.table_stack.setCurrentIndex(1)
            self.status.hide()
            self.page.warn.hide()
        self.resume_after_cancel = self.inflight and self.token is None
        self.batch.refresh()
        self.restore()

    def leave(self):
        if not self.active:
            return
        self.stop()
        self.entry = None
        self.page.table_stack.setCurrentIndex(0)
        self.page.table_card.setTitle(self.title)
        self.status.show()
        self.batch.box.setEnabled(True)
        for widget, tip in zip(self.actions, self.tips):
            widget.setToolTip(tip)
        self.position.setEnabled(True)
        self.page.go.setEnabled(not self.s.is_busy)

    def stop(self):
        self.resume_after_cancel = False
        if self.token:
            self.token.set()
            self.token = None
            self.cancel.hide()
            self.page.table_card.setTitle('参数汇总 · 已取消恢复')

    def report(self, token, done, total):
        if self.token is token:
            self.page.table_card.setTitle(f'参数汇总 · 恢复拟合线 {done}/{total}')

    def rows(self, records):
        # Prefer an explicitly selected result, then the latest success at each pin.
        by_position = {r['settings'][self.coord]: r for r in records}
        selected = self.preferred
        if selected:
            key = self.batch.key(selected)
            for rec in records:
                if self.batch.key(rec['settings']) == key:
                    by_position[selected[self.coord]] = rec
        return [(x, i, by_position.get(x)) for x, i in self.s.fit_sources(self.batch.axis) if i is not None]

    def restore(self):
        if not self.active or self.s.is_busy:
            return
        entry = self.entry
        jobs = []
        for _, _, rec in self.rows(self.batch.records()):
            if rec:
                cfg = rec['settings']
                key = self.s.data_key(entry, cfg)
                if key not in self.batch.cache and key not in self.errors:
                    jobs.append((key, cfg, self.s.fit_dataset(cfg.get('skip_svd', True))))
        if not jobs:
            return
        self.pending_single = None
        token = self.token = Event()
        self.inflight = True
        run = self.s.run_fit if self.kinetic else self.s.run_peaks
        self.cancel.show()
        self.report(token, 0, len(jobs))

        def work():
            results = []
            for key, cfg, ds in jobs:
                if token.is_set():
                    break
                try:
                    results.append((key, cfg, run(ds, cfg), None))
                except Exception as exc:
                    results.append((key, cfg, None, str(exc)))
                self.progress.emit(token, len(results), len(jobs))
            return results

        def done(results):
            self.inflight = False
            if self.token is not token:
                pending, self.pending_single = self.pending_single, None
                if pending and self.s.entry is entry and not self.active and self.page.win.current == 'fit':
                    self.batch.compute([pending], restore=True)
                elif self.active and self.resume_after_cancel:
                    self.resume_after_cancel = False
                    self.restore()
                return
            self.token = None
            self.cancel.hide()
            if self.entry is not entry or self.s.entry is not entry:
                return
            for key, cfg, result, error in results:
                if key != self.s.data_key(entry, cfg):
                    continue
                if result is None:
                    self.errors[key] = error
                else:
                    self.batch.cache[key] = result
            self.batch.refresh()

        self.s.run_async('恢复拟合线', work, done, lambda _: done([]))

    def draw(self, draft, rows):
        p, b = self.page, self.batch
        for widget in self.actions:
            widget.setEnabled(False)
            widget.setToolTip('切回单条曲线后使用')
        p.warn.hide()
        b.box.setCurrentIndex(0)
        if self.kinetic:
            mode = p.tscale.value()
            if mode != p.curve.scale.mode:
                p.curve.getViewBox().enableAutoRange(x=True)
            p.curve.set_scale(mode)
            p.resid.set_scale(mode)
        else:
            p.curve.legend_strip.hide()
        p.curve.reset()
        p.resid.reset()
        ds = self.s.fit_dataset(p.skip_svd.isChecked())
        unit = ds.wl_unit if self.kinetic else ds.t_unit
        p.curve.getPlotItem().setLabel('left', ds.signal.label)
        p.resid.getPlotItem().setLabel('left', '残差')
        p.resid.getPlotItem().setLabel('bottom', f'延时 ({ds.t_unit})' if self.kinetic else spectral_title(ds.wl_unit))
        records = [r for _, _, r in rows if r]
        names = list(dict.fromkeys(k for r in records for k in r['values']))
        mixed = len({model_name(r['settings']) for r in records}) > 1
        headers = [('光谱位置' if self.kinetic else '延时') + f' ({unit})', '状态']
        if mixed:
            headers.append('模型')
        table = self.table
        table.setColumnCount(len(headers) + len(names))
        units = dict(unit=ds.signal.unit, wl_unit=ds.wl_unit)
        table.setHorizontalHeaderLabels(headers + [
            metric_name(k) + (f' ({u})' if (u := unit_of(k, units)) else '') for k in names])
        for i, key in enumerate(names, len(headers)):
            table.horizontalHeaderItem(i).setToolTip(f'{key}  {unit_of(key, units)}')
        table.setRowCount(len(rows))
        entries = []
        changed = False
        for j, (x, chip, rec) in enumerate(rows):
            color = style.PIN_COLORS[chip % len(style.PIN_COLORS)]
            label = f'{x:.9g} {unit}'
            cfg = rec['settings'] if rec else dict(draft, **{self.coord: x})
            key = self.s.data_key(self.entry, cfg)
            r = b.cache.get(key) if rec else None
            state = b.status(draft, cfg, rec) or '未拟合'
            if rec and (not draft or dict(draft, **{self.coord: x}) != cfg):
                changed = True
                if not state.startswith('失败'):
                    state = '参数已修改'
            if rec and r is None:
                state += ' · 恢复失败' if key in self.errors else ' · 待恢复'
            try:
                self.plot_row(x, cfg, r, color, label)
                entries.append((label, color))
            except ValueError as exc:
                state = str(exc)
            values = [concise(x), state]
            if mixed:
                values.append(model_name(cfg) if rec else '')
            metrics = rec['values'] if rec else {}
            values.extend(fmt(metrics[k], 4) if metrics.get(k) is not None else '' for k in names)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setForeground(QColor(color))
                    item.setText('● ' + value)
                if col == 1:
                    tip = self.errors.get(key) or b.failed.get((id(self.entry), b.key(cfg))) or (
                        '；'.join(rec.get('warnings', [])) if rec else '') or state
                    if rec and draft:
                        width = 'half_width' if self.kinetic else 'rel_width'
                        if width in cfg and width in draft and cfg[width] != draft[width]:
                            unit_text = ds.wl_unit if self.kinetic else '%'
                            factor = 1 if self.kinetic else 100
                            tip += (f"\n半宽：上次 {factor*cfg[width]:g} {unit_text}，"
                                    f"当前 {factor*draft[width]:g} {unit_text}")
                    item.setToolTip(tip)
                if col >= len(headers):
                    name = names[col-len(headers)]
                    value = metrics.get(name)
                    if value is not None:
                        se = (rec.get('stderr') or {}).get(name)
                        error = f' ± {se}' if se is not None else ''
                        item.setToolTip(f'{value}{error} {unit_of(name, units)}')
                table.setItem(j, col, item)
        p.curve.legend_strip.set_entries(entries)
        table.resizeColumnsToContents()
        for col in range(table.columnCount()):
            table.setColumnWidth(col, table.columnWidth(col) + 18)
        card = p.curve_card if self.kinetic else p.card
        card.setTitle(f'全部曲线 · {len(rows)} 条   同色点为观测，实线为拟合')
        if not self.token:
            p.table_card.setTitle(f'参数汇总 · {len(records)}/{len(rows)} 条有结果')
        b.note.setText('参数已修改，图表保留各条上次成功结果')
        b.note.setVisible(changed)

    def plot_row(self, x, cfg, r, color, label):
        p = self.page
        if r is not None:
            axis = r.t if self.kinetic else r.x
            p.curve.line(axis, r.y, color, 0, symbol='o', name=label + ' 观测')
            fit_x, fit_y = (r.curve_t, r.curve_y) if self.kinetic else (r.x, r.total)
            p.curve.line(fit_x, fit_y, color, name=label + ' 总拟合')
            p.resid.line(axis, r.residuals if self.kinetic else r.y-r.total, color, name=label + ' 残差')
        else:
            ds = self.s.fit_dataset(cfg.get('skip_svd', p.skip_svd.isChecked()))
            if self.kinetic:
                data = kinetics(ds, x, cfg.get('half_width', 0))
                axis = data['t']
            else:
                data = spectrum(ds, x, cfg.get('rel_width', .05))
                axis = data['wl']
            p.curve.line(axis, data['y'], color, 0, symbol='o', name=label + ' 观测')
