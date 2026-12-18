"""Figures: the project's figure jobs. Each job stores what to draw and from which dataset, never the numbers:
when it runs, its CSV is rewritten from the current data (refits included), so a job whose data changed since
it was last drawn is shown as stale. Drawing needs Origin and NatureStyle on this PC; CSV export always works."""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
import tempfile

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHeaderView, QLabel, QLineEdit, QSizePolicy, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from trcore import export

from .. import style
from ..plotting import spectral_title
from ..widgets import preset_title, Card, Segmented, button, field, hbox, hr, label, sec
from .base import Page

STATE = {'new': ('未生成', style.TEXT_3), 'ok': ('已是最新', style.GOOD), 'stale': ('需要重新生成', style.WARN),
         'failed': ('失败', style.BAD)}
WIDTHS = [('60', '60'), ('89', '89 单栏'), ('120', '120'), ('183', '183 双栏')]
TIME_AXES = [('', '自动'), ('linear', '线性'), ('linlog', '线性–对数'), ('log', '对数')]


class FiguresPage(Page):
    title = '出图'
    needs_data = False

    def __init__(self, session, window):
        super().__init__(session, window)
        self._filling = False
        outer = QVBoxLayout(self.center); outer.setContentsMargins(4, 8, 4, 8)
        self.split = split = QSplitter(Qt.Vertical); split.setChildrenCollapsible(False); split.setHandleWidth(8)
        self.list_card = Card('出图任务')
        self.list_card.add_head(button('复制', 'small', self.duplicate))
        self.list_card.add_head(button('删除', 'small', self.delete))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['图', '数据', '预设', '尺寸 (mm)', '状态'])
        self.table.horizontalHeaderItem(2).setToolTip('NatureStyle 预设')
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        # 图, 预设, 尺寸 and 状态 keep their full text; the data name takes what is left and is shortened in the
        # middle (full name in the tooltip), so no column is pushed out of view by a long file name.
        hh.setSectionResizeMode(QHeaderView.Interactive); self.table.setColumnWidth(0, 136)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self._pixmap = None
        self.table.itemSelectionChanged.connect(self._selected)
        self.list_card.add(self.table)
        self.empty_note = label('还没有出图任务。在“探索”“拟合”“分析”页点“加入出图”。', 'quiet', wrap=True)
        self.list_card.add(hbox(self.empty_note, margins=(10, 6, 10, 10)), 0)
        split.addWidget(self.list_card)
        self.prev_card = Card('预览')
        self.preview = QLabel(); self.preview.setAlignment(Qt.AlignCenter); self.preview.setMinimumSize(280, 240)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)   # the pixmap must not resize the panel
        self.preview.setStyleSheet('background: #ffffff;')
        self.prev_card.add(self.preview)
        self.prev_info = label('', 'quiet', wrap=True)
        self.prev_card.add(hbox(self.prev_info, margins=(10, 4, 10, 8)), 0)
        split.addWidget(self.prev_card)
        split.setSizes([340, 660])
        split.splitterMoved.connect(lambda *_: self._scale_preview())
        outer.addWidget(split)
        self._build_panel()

    def _build_panel(self):
        p = self.panel
        p.add(sec('选中的任务'))
        self.title_edit = QLineEdit(); self.title_edit.editingFinished.connect(self._options_changed)
        p.add(field('标题', self.title_edit))
        self.width = Segmented(WIDTHS, '60'); self.width.changed.connect(self._options_changed)
        p.add(field('宽度 (mm)', self.width))
        self.height = QSpinBox(); self.height.setRange(30, 240); self.height.setValue(50)
        self.height.valueChanged.connect(self._options_changed)
        self.tunit = QComboBox()
        for key, text in [('', '自动'), ('fs', 'fs'), ('ps', 'ps'), ('ns', 'ns')]:
            self.tunit.addItem(text, key)
        self.tunit.currentIndexChanged.connect(self._options_changed)
        p.add(hbox(field('高度 (mm)', self.height), field('时间单位', self.tunit)))
        self.taxis = QComboBox()
        for key, text in TIME_AXES:
            self.taxis.addItem(text, key)
        self.taxis.currentIndexChanged.connect(self._options_changed)
        p.add(field('时间轴', self.taxis))
        self.opt_box = [self.title_edit, self.width, self.height, self.tunit]
        p.add(label('Nature 单栏 89 mm、双栏 183 mm。时间单位“自动”按数据的时间跨度选。', 'quiet', wrap=True))
        p.add(hr())
        p.add(sec('Origin 与 NatureStyle'))
        self.env = p.add(label('', 'lbl', wrap=True))
        self.out_dir = p.add(label('', 'quiet', wrap=True))
        self.out_default = button('恢复默认', 'link', lambda: self.s.set_figures_dir(None))
        p.add(hbox(button('打开输出文件夹', 'link', self.open_out), button('更改…', 'link', self.change_out),
                   self.out_default))
        self.error = p.add(label('', 'bad', wrap=True)); self.error.hide()
        p.end()
        self.go = button('生成需要更新的图', 'primary', lambda: self.generate(False))
        self.go_sel = button('生成选中', '', lambda: self.generate(True))
        self.csv = button('只导出 CSV…', '', self.export_csv)
        p.add_foot(self.go); p.add_foot(hbox(self.go_sel, self.csv))

    # ---- list -------------------------------------------------------------------------------------------------
    def refresh(self):
        self._filling = True
        figs = self.s.project.figures
        sel = self._selection()
        self.table.setRowCount(len(figs))
        for i, f in enumerate(figs):
            entry_ok = 0 <= f.get('entry', -1) < len(self.s.entries)
            data = self.s.name_of(self.s.entries[f['entry']]) if entry_ok else '（数据已移除）'
            state = self.s.figure_state(f)
            text, color = STATE[state]
            o = f['options']
            preset = self.s.preset_for(f) if entry_ok else '—'
            cells = [f['title'], data, preset_title(preset),
                     f'{o.get("width_mm", 60)} × {o.get("height_mm", 50)}', text]
            for c, t in enumerate(cells):
                it = QTableWidgetItem(t)
                it.setToolTip(f'{t}（{preset}）' if c == 2 else t)
                if c == 4:
                    it.setForeground(QColor(color))
                    if f.get('error'):
                        it.setToolTip('失败原因：' + f['error'])
                self.table.setItem(i, c, it)
        self.empty_note.setVisible(not figs)
        self._fit_columns()
        # A table filled while its page is hidden has no visible rows to measure: size the columns again
        # once the event loop has laid the page out.
        QTimer.singleShot(0, self._fit_columns)
        self.table.clearSelection()
        for i in sel:
            if i < len(figs):
                self.table.selectRow(i)
        if not sel and figs:
            self.table.selectRow(len(figs) - 1)
        self._filling = False
        problems = export.Plotting.from_env().problems()
        if problems:
            problems = [msg.replace(' not found at ', ' 未找到，路径为 ') for msg in problems]
            self.env.setText('这台电脑不能出图：' + '；'.join(problems) + '。仍可“只导出 CSV”，到装 Origin 的电脑上出图。')
            self.env.setObjectName('warn')
        else:
            self.env.setText('已找到 NatureStyle 与 Origin 的 Python，可以出图。')
            self.env.setObjectName('good')
        self.env.style().polish(self.env)
        self.go.setEnabled(not problems and any(self.s.figure_state(f) != 'ok' for f in figs))
        self.go_sel.setEnabled(not problems and bool(figs))
        self.csv.setEnabled(bool(figs))
        custom = bool(self.s.project.figures_dir)
        self.out_dir.setText(f'输出到 {self.s.figures_out_dir()}' + ('' if custom else '（默认）'))
        self.out_default.setVisible(custom)
        self._selected()

    def _selection(self):
        if self.table.selectionModel() is None:
            return []
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()})

    def _spec(self):
        sel = self._selection()
        return self.s.project.figures[sel[0]] if sel else None

    def layout_preview(self):
        self._scale_preview()
        self._fit_columns()

    def _fit_columns(self):
        # 预设, 尺寸 and 状态 get their full text plus slack: at fractional display scaling the drawn text is a few
        # pixels wider than Qt measures it, and an exact fit would still be shortened with "…".
        hh = self.table.horizontalHeader()
        for c in (0, 2, 3, 4):
            texts = [self.table.item(r, c).text() for r in range(self.table.rowCount()) if self.table.item(r, c)]
            need = max([self.table.fontMetrics().horizontalAdvance(t) for t in texts] + [hh.sectionSizeHint(c)])
            width = need + 20
            self.table.setColumnWidth(c, min(width, max(136, self.table.width()//3)) if c == 0 else width)

    def _scale_preview(self):
        if self._pixmap is not None and not self._pixmap.isNull():
            self.preview.setPixmap(self._pixmap.scaled(self.preview.size() * 0.95, Qt.KeepAspectRatio,
                                                       Qt.SmoothTransformation))

    def _selected(self):
        if self._filling:
            return
        f = self._spec()
        self.layout_preview()
        for w in self.opt_box:
            w.setEnabled(f is not None)
        if f is None:
            self._pixmap = None
            self.preview.clear(); self.prev_info.setText(''); return
        self._filling = True
        o = f['options']
        self.title_edit.setText(f['title'])
        w = str(o.get('width_mm', 60))
        if w not in dict(WIDTHS):
            w = '60'
        self.width.setValue(w); self.height.setValue(int(o.get('height_mm', 50)))
        self.tunit.setCurrentIndex(max(0, self.tunit.findData(o.get('time_unit') or '')))
        timed = f['what'] in ('map', 'kinetics', 'fit')
        self.taxis.setEnabled(timed)
        self.taxis.setCurrentIndex(max(0, self.taxis.findData(o.get('time_axis') or '')) if timed else 0)
        self.taxis.setToolTip('加入出图时沿用页面上的时间轴设置；二维图没有线性–对数轴，选它时按对数画。'
                              if timed else '这类图的横轴不是时间')
        self._filling = False
        png = f.get('png')
        if png and Path(png).is_file():
            self._pixmap = QPixmap(png)
            self._scale_preview()
            info = f'{f.get("last", "")} · {png}'
        else:
            self._pixmap = None
            self.preview.clear(); self.preview.setText('（还没有生成）')
            info = ''
        params = f.get('params', {})
        detail = []
        if f['what'] == 'kinetics':
            unit = params.get('wl_unit')
            axis = spectral_title(unit) if unit else '光谱位置'
            detail.append(axis + '  ' + ', '.join(f'{w:g}' for w in params.get('wavelengths', [])))
        if f['what'] == 'spectra':
            detail.append('延时 (ps)  ' + ', '.join(f'{t:.3g}' for t in params.get('delays', [])))
        if f['what'] in ('fit', 'components'):
            detail.append('运行时按保存的设置重新拟合')
        if params.get('normalize') not in (None, 'none', False):
            mode = {'peak':'峰值 |Z|', 'area':'绝对值积分', 'point':'光标位置'}
            detail.append('归一化：' + mode.get(params['normalize'], '已启用'))
        if f.get('note'):
            detail.append(f['note'])
        if f.get('error'):
            detail.append('上次失败：' + f['error'])
        self.prev_info.setText(' · '.join(detail + ([info] if info else [])))
        self.prev_card.setTitle(f'预览 · {f["title"]}')

    def _options_changed(self, *_):
        if self._filling:
            return
        f = self._spec()
        if f is None:
            return
        o = f['options']
        new = dict(width_mm=int(self.width.value()), height_mm=self.height.value(),
                   time_unit=self.tunit.currentData() or None)
        if f['what'] in ('map', 'kinetics', 'fit'):
            new['time_axis'] = self.taxis.currentData() or None
        title = self.title_edit.text().strip() or f['title']
        if any(o.get(k) != v for k, v in new.items()) or title != f['title']:
            o.update(new); f['title'] = title
            if f.get('status') == 'ok':
                f['status'] = 'changed'
                f['generated_key'] = ''
            self.s.dirty = True
            self.s.figuresChanged.emit()

    def duplicate(self):
        import copy, time
        for i in self._selection():
            f = copy.deepcopy(self.s.project.figures[i])
            f.update(id=f'{int(time.time() * 1000) % 10 ** 9:09d}{i}', status='new', generated_key='', png='',
                     error='', title=f['title'] + ' 副本')
            self.s.project.figures.append(f)
        self.s.dirty = True; self.s.figuresChanged.emit()

    def delete(self):
        sel = set(self._selection())
        if sel:
            self.s.project.figures[:] = [f for i, f in enumerate(self.s.project.figures) if i not in sel]
            self.s.dirty = True; self.s.figuresChanged.emit()

    def change_out(self):
        d = QFileDialog.getExistingDirectory(self.center, '图输出到', str(self.s.figures_out_dir()))
        if d:
            self.s.set_figures_dir(d)

    def open_out(self):
        d = self.s.figures_out_dir(); d.mkdir(parents=True, exist_ok=True)
        os.startfile(str(d))

    # ---- generate ---------------------------------------------------------------------------------------------
    def _targets(self, selected):
        figs = self.s.project.figures
        if selected:
            return [figs[i] for i in self._selection()]
        return [f for f in figs if self.s.figure_state(f) != 'ok']

    def _build(self, specs, csv_dir):
        jobs, built = [], []
        for f in specs:
            try:
                job = self.s.build_figure(f, csv_dir)
                jobs.append(job); built.append((f, job, self.s.figure_key(f)))
            except Exception as exc:
                f['status'], f['error'] = 'failed', str(exc)
        return jobs, built

    def _show_failures(self, specs, log_file):
        """Say on the page, not only in a tooltip, which figures failed and why."""
        bad = [f for f in specs if f.get('status') == 'failed']
        if not bad:
            self.error.hide(); return
        first = bad[0]['error'].split('\n完整记录：')[0].strip().splitlines()
        reason = first[-1][:200] if first else ''
        text = (f'{len(bad)} 张图失败' + (f'：{reason}' if reason else '')
                + '。把鼠标停在「失败」上可以看每张图的原因')
        if log_file:
            text += f'；完整记录在 {log_file}'
        self.error.setText(text + '。'); self.error.show()

    def generate(self, selected):
        specs = self._targets(selected)
        if not specs:
            return
        out = self.s.figures_out_dir()
        self.go.setEnabled(False); self.go_sel.setEnabled(False); self.error.hide()

        unbuilt = []                    # figures whose CSV could not be written keep that more precise reason

        def work():
            # The CSVs only feed NatureStyle: the output folder keeps just .opju, .png and .pdf.
            # (「只导出 CSV…」 still writes the CSVs and jobs.json for a computer with Origin.)
            with tempfile.TemporaryDirectory(prefix='usf-data-', ignore_cleanup_errors=True) as tmp:
                jobs, built = self._build(specs, Path(tmp))
                done_ids = {id(b[0]) for b in built}
                unbuilt.extend(id(f) for f in specs if id(f) not in done_ids)
                result = export.run_jobs(jobs, out) if jobs else dict(ok=True, failed=[], run_dir=str(out), log='')
            return built, result

        def done(res):
            built, result = res
            run_dir = Path(result.get('run_dir') or out)
            failed = set(result.get('failed') or [])
            now = _dt.datetime.now().strftime('%Y-%m-%d %H:%M')
            for f, job, key in built:
                if job.name in failed:
                    f['status'], f['error'] = 'failed', export.failure_reason(result, job.name)
                else:
                    f.update(status='ok', generated_key=key, last=now, error='', png=str(run_dir / f'{job.name}.png'))
            self.s.dirty = True
            self.s.figuresChanged.emit()
            n_ok = sum(1 for f, j, _ in built if j.name not in failed)
            self.s.message.emit(f'出图完成：{n_ok} 张成功' + (f'，{len(specs) - n_ok} 张失败' if len(specs) > n_ok else '')
                                + f' · {run_dir}')
            self._show_failures(specs, result.get('log_file'))

        def failed(detail):
            # The run itself stopped (NatureStyle or Origin not found, …): every figure of it failed for that reason.
            for f in specs:
                if id(f) not in unbuilt:
                    f['status'], f['error'] = 'failed', str(detail)
            self.s.dirty = True
            self.s.figuresChanged.emit()
            self.error.setText(f'出图失败：{detail}'); self.error.show(); self.refresh()

        self.s.run_async('出图', work, done, failed)

    def export_csv(self):
        specs = self._targets(True) or self.s.project.figures
        d = QFileDialog.getExistingDirectory(self.center, '导出 CSV 与 jobs.json 到', str(self.s.figures_out_dir()))
        if not d:
            return
        jobs, built = self._build(specs, Path(d))
        if jobs:
            path = export.write_jobs(jobs, Path(d) / 'jobs.json')
            self.s.message.emit(f'已导出 {len(jobs)} 份 CSV 和 {path.name}（在装 Origin 的电脑上用 NatureStyle 出图）')
        self.s.figuresChanged.emit()
