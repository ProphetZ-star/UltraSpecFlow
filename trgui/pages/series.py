"""Series are views over entries, with independent per-file batch results."""
import csv
from threading import Event
from ..widgets import external_plot
import json
import tempfile
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QAbstractItemView, QProgressDialog, QComboBox, QFileDialog, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)
from ..session import AXES, FIELDS, axis_text, display, group_entries, kind_key
from ..plotting import styled_plot
from ..widgets import Card, ElidedLabel, button, hbox, label, sec, field, hr
from .base import Page
from .metadata import MetadataDialog, field_label


def combo():
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(7)
    return box


def unit_of(name, row):
    signal, wl = row.get('unit', ''), row.get('wl_unit', '')
    if name == 'rms': return signal
    if name.startswith('tau') or name in ('t0', 'fwhm'):
        return 'ps'
    if name.startswith(('center', 'fwhm')):
        return wl
    if name == 'slope':
        return (signal or '1') + ' / ' + wl
    if name == 'k':
        return f'1 / ({signal} · ps)' if signal else '1 / ps'
    if name.startswith('area'):
        return f'{signal} · {wl}'.strip(' ·')
    if name.startswith(('A', 'amp')) or name in ('offset','base'):
        return signal
    return ''


def standard_error(record, key, kind):
    value = (record.get(kind) or {}).get(key)
    if value is not None and math.isfinite(value) and value >= 0:
        return value
    return None


def metric_name(key):
    for prefix, title in [('center','峰位 '), ('amp','峰高 '), ('area','峰面积 '),
                          ('fwhm','半高全宽 '), ('tau','寿命 τ'), ('A','幅度 A')]:
        suffix = key[len(prefix):]
        if key.startswith(prefix) and suffix.isdigit():
            if prefix in ('tau', 'A'):
                suffix = suffix.translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉'))
            return title + suffix
    return {'rms':'均方根残差', 'offset':'偏置', 'slope':'基线斜率', 't0':'时间零点 t₀', 'fwhm':'IRF FWHM',
            'beta':'拉伸指数 β', 'k':'速率常数 k', 'base':'基线'}.get(key, key)


class SeriesPage(Page):
    def __init__(self, session, window):
        super().__init__(session, window)
        self.groups, self.curves = [], {}
        self.last = None
        self.running = False
        lay = QVBoxLayout(self.center)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(8)
        self.chart = Card('系列趋势')
        self.head = ElidedLabel('quiet')
        self.chart.add_head(self.head)
        self.chart._headlay.setStretch(1, 0)
        self.chart._headlay.setStretch(2, 1)
        self.edit = self.chart.add_head(button('编辑元数据…', 'small', self.metadata))
        self.plot = pg.PlotWidget(enableMenu=False)
        styled_plot(self.plot.getPlotItem())
        self.chart.add(external_plot(self.plot))
        self.note = label('', 'quiet', wrap=True)
        self.chart.add(hbox(self.note, margins=(10, 4, 10, 9)), 0)
        split.addWidget(self.chart)
        self.results = Card('逐文件结果')
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.results.add(self.table)
        split.addWidget(self.results)
        split.setSizes([360, 185])
        lay.addWidget(split, 1)
        p = self.panel
        p.add(sec('系列汇总'))
        self.axis, self.group, self.mode, self.source, self.metric = [combo() for _ in range(5)]
        self.axis.addItem('项目中的系列', None)
        for key in AXES:
            self.axis.addItem(axis_text(key), key)
        p.add(field('按变量查看', self.axis))
        p.add(field('固定其他条件', self.group))
        p.add(label('切换变量只改变视图。要保存分组，请用“编辑元数据”。', 'quiet', wrap=True))
        p.add(hr())
        self.mode.addItem('动力学', 'fit')
        self.mode.addItem('光谱峰', 'peaks')
        self.mode.addItem('全局分析', 'global')
        p.add(sec('批量拟合'))
        p.add(field('拟合类型', self.mode))
        p.add(field('复用组内拟合设置', self.source))
        self.details = p.add(label('', 'quiet', wrap=True))
        self.run_btn = button('批量拟合本组', 'primary', self.run)
        p.add(label('保留每份数据的处理链和单独拟合。重新运行会更新本组同类型的批量结果。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('趋势图'))
        p.add(field('显示指标', self.metric))
        self.uncertainty = combo()
        self.uncertainty.addItem('局部标准误', 'stderr')
        self.uncertainty.addItem('轮间标准误', 'round_se')
        self.uncertainty.addItem('不显示', '')
        p.add(field('误差棒（±1 标准误）', self.uncertainty))
        self.uncertainty.currentIndexChanged.connect(self.draw)
        p.end()
        self.csv_btn = button('导出 CSV…', '', self.save)
        self.origin_btn = button('绘制趋势…', '', self.origin)
        self.origin_btn.setToolTip('使用 Origin 绘制趋势图')
        p.add_foot(self.run_btn)
        p.add_foot(hbox(self.csv_btn, self.origin_btn))
        self.axis.currentIndexChanged.connect(self.refresh)
        self.group.currentIndexChanged.connect(self.populate)
        self.mode.currentIndexChanged.connect(self.populate)
        self.source.currentIndexChanged.connect(lambda *_: (self.describe(), self.load_rows()))
        self.metric.currentIndexChanged.connect(self.draw)

    def metadata(self):
        rows = [dict(path=e.source, kind=kind_key(e), meta=dict(e.meta), axis=e.series) for e in self.s.entries]
        for e, row in zip(self.s.entries, rows):
            if e.series in AXES and e.series_value is not None:
                row['meta'].setdefault(AXES[e.series][0], e.series_value)
        dialog = MetadataDialog(self.center, rows, 'keep')
        if dialog.exec():
            self.s.update_metadata([(e, r['meta'], a) for e, r, a in zip(self.s.entries, dialog.rows, dialog.axes)])
            with QSignalBlocker(self.axis):
                self.axis.setCurrentIndex(0)
            self.refresh()
        dialog.deleteLater()

    def refresh(self):
        previous = self.group.currentText()
        self.groups = [g for g in group_entries(self.s.entries, self.axis.currentData()) if g[0]]
        with QSignalBlocker(self.group):
            self.group.clear()
            active = -1
            for j, (_, title, items) in enumerate(self.groups):
                self.group.addItem(f'{title}  ({len(items)})')
                if self.s.index in dict(items):
                    active = j
            old = self.group.findText(previous)
            if old >= 0 and self.last is self.s.entry:
                active = old
            self.group.setCurrentIndex(max(active, 0))
        self.last = self.s.entry
        self.populate()

    def populate(self):
        j = self.group.currentIndex()
        self.variable, title, self.items = self.groups[j] if j >= 0 else ('', '还没有系列', [])
        self.head.setText(title)
        self.group.setToolTip(title)
        self.kind = self.mode.currentData()
        with QSignalBlocker(self.uncertainty):
            self.uncertainty.model().item(1).setEnabled(self.kind == 'fit')
            if self.kind != 'fit' and self.uncertainty.currentData() == 'round_se':
                self.uncertainty.setCurrentIndex(0)
        with QSignalBlocker(self.source):
            old = self.source.currentText()
            self.source.clear()
            for i, value in self.items:
                e = self.s.entries[i]
                if self.kind == 'global':
                    settings = ((e.analysis or {}).get('global') or {}).get('settings')
                    if settings:
                        self.source.addItem(self.s.name_of(e), settings)
                    continue
                for rec in reversed(self.s.history(e,self.kind)):
                    settings = rec['settings']
                    if settings.get('wl_unit'):
                        loc = (f"{settings['center']:g} ± {settings['half_width']:g} {settings['wl_unit']}"
                               if self.kind == 'fit' else f"{settings['delay']:g} ps ± {100*settings.get('rel_width',.05):g}%")
                        self.source.addItem(self.s.name_of(e)+' · '+loc, settings)
            if not self.source.count():
                self.source.addItem('请先拟合组内任一文件')
            self.source.setCurrentIndex(max(0, self.source.findText(old)))
        self.describe()
        self.load_rows()

    def describe(self):
        settings = self.source.currentData()
        details = json.dumps(settings, ensure_ascii=False, indent=1) if settings else ''
        self.source.setToolTip(f'{self.source.currentText()}\n{details}' if settings else '')
        self.run_btn.setEnabled(bool(settings) and not self.running)
        if not settings:
            text = '先完成一次对应类型的拟合或全局分析，再回到这里。'
        elif self.kind == 'global':
            text = f"全局分析 · {settings['k']} 分量，寿命按大小排序，次序交叉时请核对分量对应关系。"
        elif self.kind == 'fit':
            model = {'exp':'指数', 'stretched':'拉伸指数', 'bimolecular':'双分子'}.get(settings.get('model','exp'), '自定义')
            if settings.get('model', 'exp') == 'exp':
                model = f'{settings.get("n", 2)} 分量指数'
            text = f'{settings["center"]:g} ± {settings["half_width"]:g} {settings["wl_unit"]}  ·  {model}'
        else:
            shape = '洛伦兹' if settings.get('shape') == 'lorentzian' else '高斯'
            text = (f'{settings["delay"]:g} ps  ·  {shape} × {settings.get("n", 1)}'
                    '。多峰按原编号显示，请核对峰序。')
        self.details.setText(text)
        self.details.setToolTip(details or text)

    def busy(self, state):
        self.running = state
        self.panel.setEnabled(not state)
        self.edit.setEnabled(not state)

    def run(self):
        if self.running or not self.source.currentData():
            return
        try:
            plan = self.s.series_plan([i for i, _ in self.items], self.kind, self.source.currentData())
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        self.busy(True)
        self.note.setText('逐文件计算中…')
        cancel = Event()
        progress = QProgressDialog('逐文件拟合，取消将在当前文件完成后生效。', '取消', 0, len(plan[2]), self.center)
        progress.setWindowTitle('系列拟合')
        progress.setMinimumDuration(0)
        progress.canceled.connect(cancel.set)
        self.s.seriesProgress.connect(progress.setValue)
        progress.setValue(0)

        def finish():
            self.s.seriesProgress.disconnect(progress.setValue)
            progress.reset()
            progress.deleteLater()
            self.busy(False)

        def done(results):
            finish()
            if results is None or cancel.is_set():
                self.note.setText('已取消，保留上次系列结果')
                return
            try:
                self.s.store_series(plan, results)
            except ValueError as exc:
                self.note.setText(str(exc))
                return
            if plan[0] == 'fit':
                self.curves = {(id(e), key): curve for (e, key, *_), (_, curve) in zip(plan[2], results) if curve}
            self.refresh()

        def failed(message):
            finish()
            self.note.setText(message)
        self.s.run_async('系列拟合', lambda: self.s.calculate_series(plan, cancel, self.s.seriesProgress.emit), done, failed)

    def load_rows(self):
        self.records = [self.s.series_record(self.s.entries[i], self.kind, self.source.currentData()) for i, _ in self.items]
        valid = [r for r in self.records if 'values' in r]
        signatures = {(r['signal'], r['unit'], r['wl_unit'], json.dumps(r['settings'], sort_keys=True)) for r in valid}
        self.mixed = len(signatures) > 1
        self.names = list(dict.fromkeys(k for r in valid for k in r['values']))
        self.names.sort(key=lambda k: next((i for i, prefix in enumerate(
            ('tau','center','A','amp','fwhm','area')) if k.startswith(prefix)), 6))
        self.units = {k:unit_of(k, valid[0]) for k in self.names}
        self.headers = ['文件', axis_text(self.variable), '状态']
        if self.kind == 'peaks':
            self.headers.append('实际延时 (ps)')
        for k in self.names:
            self.headers.append(k + (f' ({self.units[k]})' if self.units[k] else ''))
        self.table.setColumnCount(len(self.headers))
        # CSV retains its stable machine-readable parameter keys.
        self.results.setTitle(f'逐文件结果 · {len(valid)} / {len(self.items)} 份有效')
        self.display_names = {k: metric_name(k) + (f' ({self.units[k]})' if self.units[k] else '')
                              for k in self.names}
        self.table.setHorizontalHeaderLabels(self.headers[:len(self.headers)-len(self.names)]
                                             + list(self.display_names.values()))
        self.table.setRowCount(len(self.items))
        self.values = []
        for j, ((i, x), record) in enumerate(zip(self.items, self.records)):
            status = record.get('error') or '，'.join(record.get('warnings', [])) or '完成'
            row = [self.s.name_of(self.s.entries[i]), x, status]
            if self.kind == 'peaks':
                row.append(record.get('actual_delay'))
            row.extend(record.get('values', {}).get(k) for k in self.names)
            self.values.append(row)
            for col, value in enumerate(row):
                numeric = isinstance(value, (float, np.floating))
                cell = QTableWidgetItem(f'{value:.4g}' if numeric else display(value))
                cell.setToolTip(str(value) if numeric else display(value))
                if numeric:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(j, col, cell)
        self.table.setColumnWidth(0, 168)
        self.table.setColumnWidth(1, max(84, self.table.horizontalHeader().sectionSizeHint(1)+12))
        self.table.setColumnWidth(2, 74)
        for col in range(3, len(self.headers)):
            self.table.resizeColumnToContents(col)
        with QSignalBlocker(self.metric):
            previous = self.metric.currentData()
            self.metric.clear()
            for k in self.names:
                self.metric.addItem(self.display_names[k], k)
            if self.kind == 'fit' and valid:
                self.metric.addItem('归一化动力学叠图', 'overlay')
            self.metric.setCurrentIndex(max(0, self.metric.findData(previous)))
        self.draw()

    def draw(self):
        self.chart.setTitle('动力学叠图' if self.metric.currentData() == 'overlay' else '系列趋势')
        self.plot.clear()
        self.plot.legend_strip.hide()
        graph = self.plot.getPlotItem()
        graph.getAxis('bottom').setTicks(None)
        graph.setLabel('bottom', axis_text(self.variable))
        graph.setLabel('left', self.metric.currentText())
        self.origin_btn.setEnabled(False)
        self.csv_btn.setEnabled(bool(self.items))
        self.points, self.errors = [], []
        graph.export_rows = None
        metric = self.metric.currentData()
        self.uncertainty.setEnabled(bool(metric and metric != 'overlay'))
        error_kind = self.uncertainty.currentData()
        if not self.items:
            self.note.setText('请编辑元数据并指定系列，或在右侧选择有记录的变量。')
            return
        if self.mixed:
            self.note.setText('本组结果的单位或拟合设置不一致，已暂停绘图。请统一后批量拟合。')
            return
        if not metric:
            self.note.setText('尚无有效结果。检查右侧拟合设置和表中状态。')
            return
        if metric == 'overlay':
            graph.setLabel('bottom', '延时 (ps)')
            graph.setLabel('left', '信号 / 最大绝对值')
            for j, ((i, x), record) in enumerate(zip(self.items, self.records)):
                curve = self.curves.get((id(self.s.entries[i]), record.get('key')))
                if curve is not None and np.nanmax(abs(curve[1])) > 0:
                    t, y = curve
                    self.plot.plot(t, y/np.nanmax(abs(y)), pen=pg.mkPen(
                                       ['#2368bf', '#da752a', '#198671', '#8348b6', '#bd4158'][j % 5], width=1.6),
                                   name=display(x) + ' ' + AXES[self.variable][2])
            self.note.setText('仅显示本次计算的有效曲线，重开项目后请重新运行。')
        else:
            categories = {}
            numeric = bool(AXES[self.variable][2])
            for (_, x), r in zip(self.items, self.records):
                y = r.get('values', {}).get(metric)
                if y is None or not math.isfinite(y):
                    continue
                if not numeric:
                    x = categories.setdefault(display(x), len(categories)+1)
                self.points.append((x, y))
                self.errors.append(standard_error(r, metric, error_kind))
            if categories:
                graph.getAxis('bottom').setTicks([[(v,k) for k,v in categories.items()]])
            names = {v: k for k, v in categories.items()}
            graph.export_x = [x for x, _ in self.points]
            graph.export_rows = lambda: [[axis_text(self.variable), self.metric.currentText(),
                                          f'±1 {self.uncertainty.currentText()}' if error_kind else '误差']] + [
                [names.get(x, x) if names else f'{x:.15g}', f'{y:.15g}', '' if se is None else f'{se:.15g}']
                for (x, y), se in zip(self.points, self.errors)]
            bars = [(x,y,se) for (x,y),se in zip(self.points,self.errors) if se is not None]
            if bars:
                xs, ys, err = np.asarray(bars, dtype=float).T
                # Axis units, with a cap narrow enough for closely spaced measurements.
                gaps = np.diff(np.unique([x for x,_ in self.points]))
                beam = min(float(np.min(gaps)) * .2, float(np.ptp(xs)) * .025) if len(gaps) > 0 and np.ptp(xs) else 0
                self.plot.addItem(pg.ErrorBarItem(x=xs, y=ys, top=err, bottom=err, beam=beam,
                                                   pen=pg.mkPen('#2368bf', width=1.3)))
            if self.points:
                x, y = zip(*self.points)
                self.plot.plot(list(x), list(y), pen=None, symbol='o', symbolSize=9, symbolBrush='#2368bf', symbolPen='w')
            self.origin_btn.setEnabled(numeric and len(self.points) >= 2)
            different = len({self.s.recipe(self.s.entries[i]).to_json() for i, _ in self.items}) > 1
            error_note = (f'{self.uncertainty.currentText()} {len(bars)}/{len(self.points)} 点，缺失时只画点。'
                          if error_kind else '未显示误差棒。')
            self.note.setText(('处理链不同，请核对。' if different else '') + error_note +
                              f'{len(self.points)} / {len(self.items)} 个有效结果。重复测量各自保留，失败和过期结果不参与绘图。'
                              + ('' if numeric else '分类变量可导出 CSV。'))
        graph.vb.autoRange()
        if metric == 'overlay':
            self.plot.legend_strip.sync_curves()

    def ensure_current(self):
        # Source files, auxiliary calibration files and IRFs can change while a view is open.
        if any(self.s.series_record(self.s.entries[i], self.kind, self.source.currentData()) != record
               for (i, _), record in zip(self.items, self.records)):
            self.load_rows()
            raise ValueError('结果已变，已刷新表格。请核对后重新导出。')

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self.center, '导出系列', 'series.csv', 'CSV (*.csv)')
        if path:
            try:
                self.write_csv(path)
                self.note.setText('已保存 ' + path)
            except (ValueError, OSError) as exc:
                self.note.setText(str(exc))

    def write_csv(self, path):
        self.ensure_current()
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(self.headers + [k + '_SE' for k in self.names]
                            + [k + '_round_SE' for k in self.names] + ['_SE 类型', '_round_SE 类型', '当前误差棒']
                            + [field_label(k) for k in FIELDS]
                            + ['源文件', '加权', '拟合设置'])
            for (i, _), row, r in zip(self.items, self.values, self.records):
                e = self.s.entries[i]
                writer.writerow(row + [standard_error(r, k, 'stderr') for k in self.names]
                                + [standard_error(r, k, 'round_se') for k in self.names]
                                + ['局部标准误', '轮间标准误', self.uncertainty.currentText()
                                   if self.uncertainty.isEnabled() else '不适用']
                                + [e.meta.get(k) for k in FIELDS] + [e.source, r.get('weighted'),
                                   json.dumps(r.get('settings'), ensure_ascii=False)])

    def origin(self):
        folder = QFileDialog.getExistingDirectory(self.center, '系列图输出位置', str(self.s.figures_out_dir().parent))
        if not folder:
            return
        # Only the figure (.opju, .png, .pdf) goes to the folder; 「导出 CSV…」 writes the table.
        work = tempfile.TemporaryDirectory(prefix='usf-trend-', ignore_cleanup_errors=True)
        metric = self.metric.currentData()
        try:
            self.ensure_current()
            error_kind = self.uncertainty.currentData()
            job = self.s.series_trend(self.points, Path(work.name), self.variable, metric, self.units[metric],
                                      errors=self.errors if error_kind else None, error_kind=error_kind)
            job.name = f'{job.name}_{uuid4().hex[:8]}'
        except (ValueError, OSError) as exc:
            work.cleanup()
            self.note.setText(str(exc))
            return
        self.busy(True)
        def done(result):
            work.cleanup()
            self.busy(False)
            self.note.setText('已出图 ' + str(result['run_dir']) if result['ok'] else '出图失败，请查看输出日志')
            self.note.setToolTip(result['log'])
        def failed(message):
            work.cleanup()
            self.busy(False)
            self.note.setText(message)
        self.s.run_async('系列出图', lambda: self.s.draw_trend(job, folder), done, failed)
