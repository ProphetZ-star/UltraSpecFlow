"""Damped residual fit controls and per-channel results."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from trcore.damped import fit_damped
from .. import style
from ..plotting import CurvePlot, spectral_title
from ..widgets import NumberListEdit, Segmented, field, hbox, parse_float, parse_floats


class DampedPane:
    def __init__(self, page):
        self.p = page
        self.mode = Segmented([('spectrum','频谱'), ('single','阻尼拟合'), ('doas','DOAS')], 'spectrum')
        page.panel.add(self.mode)
        self.mode.changed.connect(self.switch)
        self.view = Segmented([('amplitude','振幅谱'), ('phase','相位谱')], 'amplitude')
        page.card.add_head(self.view)
        self.view.changed.connect(page.render)
        self.view.hide()
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(5, 0, 5, 0)
        self.plot = CurvePlot(False)
        self.plot.getPlotItem().export_valid = page.valid
        layout.addWidget(self.plot, 1)
        self.table = QTableWidget(0, 5)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.Interactive)
        head.setStretchLastSection(True)
        head.setMinimumSectionSize(45)
        layout.addWidget(self.table)
        page.stack.addWidget(box)
        self.cache = {}

    def controls(self):
        self.count = QSpinBox()
        self.count.setRange(1, 3)
        self.freq, self.tau = NumberListEdit(), NumberListEdit()
        self.freq.setPlaceholderText('自动取谱峰')
        self.tau.setPlaceholderText('默认半窗长')
        p = self.p
        self.fields = p.panel.add(hbox(field('分量', self.count), field('频率初值', self.freq),
                                       field('τ 初值', self.tau)))
        self.fields.hide()
        self.view.setToolTip('相位仅在连续可靠区间内解缠绕。振幅须超过 3 倍标准误及峰值的 1%，相位标准误须小于 1 rad。')
        self.count.valueChanged.connect(p.changed)
        for edit in (self.freq, self.tau):
            edit.textChanged.connect(p.changed)

    def active(self):
        return self.mode.value() != 'spectrum'

    def switch(self, *_):
        p = self.p
        fit = self.active()
        self.view.setVisible(self.mode.value() == 'doas')
        p.view.setVisible(not fit)
        p.metric.setVisible(not fit)
        p.method.setVisible(not fit)
        p.band.setVisible(not fit)
        self.fields.setVisible(fit)
        p.settings_title.setText('初值 · 多个数用逗号分隔' if fit else '频谱设置')
        p.go.setText('运行阻尼拟合' if fit else '运行振荡分析')
        p.stack.setCurrentIndex(2 if fit else 0)
        p.card.setTitle('振荡频谱')
        p.changed()
        p.render()

    def load(self, settings):
        p = self.p
        self.mode.setKeyEnabled('doas', p.kind == 'global')
        mode = settings.get('mode', 'spectrum')
        self.mode.setValue('spectrum' if mode == 'doas' and p.kind != 'global' else mode)
        self.count.setValue(settings.get('n', 1))
        for key, edit, scale in [('f', self.freq, p.scale), ('tau', self.tau, 1)]:
            edit.setText(', '.join(str(settings[key+str(i)]*scale) for i in range(3)
                                   if settings.get(key+str(i)) is not None))

    def convert(self, ratio):
        try:
            self.freq.setText(', '.join(str(v*ratio) for v in parse_floats(self.freq.text())))
        except ValueError:
            self.freq.clear()

    def options(self):
        p = self.p
        freq = [v/p.scale for v in parse_floats(self.freq.text())]
        return dict(n=self.count.value(), frequencies=freq or None,
                    taus=parse_floats(self.tau.text()) or None,
                    lo=parse_float(p.lo.text(), True), hi=parse_float(p.hi.text(), True))

    def key(self):
        return self.p.index if self.mode.value() == 'single' else 'doas'

    def run(self):
        p = self.p
        try:
            opts = self.options()
        except ValueError:
            p.message('请检查时间窗和初值格式')
            return
        key = self.key()
        t, y = p.t, p.y if key == 'doas' else p.y[:, key]
        p.message()
        p.note.setText('正在拟合阻尼振荡…')

        def accept(result):
            self.cache[key] = result, opts
            p.changed()
            p.render()

        p.task('阻尼振荡拟合', lambda token: fit_damped(t, y, cancel=token, **opts), accept)

    def render(self):
        p = self.p
        key = self.key()
        shared = key == 'doas'
        p.card.setTitle('DOAS · 共享频率与衰减时间' if shared else '阻尼拟合 · 剩余残差')
        self.plot.reset()
        self.table.setVisible(key in self.cache)
        if key not in self.cache:
            p.readout.setText('选择时间窗和分量数，再运行拟合')
            return
        r, opts = self.cache[key]
        j = p.index if shared else 0
        unit = p.unit.currentText()
        settings = dict(mode=self.mode.value(), source=p.key, channel=p.index, unit=unit,
                        n=opts['n'], lo=opts['lo'], hi=opts['hi'])
        for name, values in [('f', opts['frequencies']), ('tau', opts['taus'])]:
            for i, v in enumerate(values or []):
                settings[name+str(i)] = v
        if p.entry.analysis.get('oscillation') != settings:
            p.entry.analysis['oscillation'] = settings
            p.s.dirty = True
        u = p.ds.signal.unit
        table = self.table
        table.setHorizontalHeaderLabels(['分量', f'f ({unit})', f'τ ({p.ds.t_unit})', f'A ({u})', 'φ (rad)'])
        table.setRowCount(len(r.frequency))
        axis = self.plot.getPlotItem()
        phase = self.view.value() == 'phase'
        axis.setLabel('bottom', spectral_title(p.ds.wl_unit) if shared else f'延时 ({p.ds.t_unit})')
        axis.setLabel('left', ('相位 (rad)' if phase else f'振幅 ({u})') if shared else p.ds.signal.label)
        for i, f in enumerate(r.frequency):
            color = style.PIN_COLORS[i]
            item = QTableWidgetItem(f'● {i+1}')
            item.setForeground(pg.mkColor(color))
            table.setItem(i, 0, item)
            for k, (v, err) in enumerate([(f*p.scale, r.frequency_se[i]*p.scale),
                                          (r.tau[i], r.tau_se[i]),
                                          (r.amplitude[i,j], r.amplitude_se[i,j]),
                                          (r.phase[i,j], r.phase_se[i,j])], 1):
                cell = QTableWidgetItem(f'{v:.4g} ± {err:.2g}' if np.isfinite(v) else
                                        ('不可靠' if k == 4 else '无数据'))
                cell.setToolTip(f'{v} ± {err}')
                table.setItem(i, k, cell)
            if shared:
                self.plot.plot(p.wl, (r.phase if phase else r.amplitude)[i], connect='finite',
                               pen=pg.mkPen(color, width=1.7), name=f'{i+1} · {f*p.scale:.6g} {unit}')
        table.resizeRowsToContents()
        head = table.horizontalHeader()
        needed = [max(table.sizeHintForColumn(k), head.sectionSizeHint(k)) + 8 for k in range(5)]
        spare = max(0, table.viewport().width() - sum(needed))
        for k, width in enumerate(needed):
            table.setColumnWidth(k, width + (spare//4 if k else 0))
        table.setFixedHeight(table.horizontalHeader().height()+table.verticalHeader().length()+5)
        if not shared:
            ids = np.argsort(p.t)
            raw = p.y[ids[np.searchsorted(p.t[ids], r.t)], p.index]
            self.plot.plot(r.t, raw-r.fitted[:,0], connect='finite', pen=style.ACCENT, name='剩余残差')
        self.plot.getViewBox().autoRange()
        p.trace.plot(r.t, r.fitted[:,j], connect='finite', pen=pg.mkPen(style.BAD, width=1.7),
                     name='阻尼拟合 · '+p.channel.currentText())
        p.bottom.setTitle('蓝 · 残差   红 · 阻尼拟合   '+p.channel.currentText())
        p.trace.getViewBox().autoRange()
        weak = np.count_nonzero(~r.reliable)
        location = f'A、φ 为 {p.channel.currentText()} 处 · ' if shared else ''
        p.readout.setText(location + f'{r.points} 点 · {r.t[0]:.5g}–{r.t[-1]:.5g} {p.ds.t_unit} · '
                          f'偏置 {r.offset[j]:.4g} {u} · 标准误按残差独立假设估计'
                          + (f' · {weak} 处相位不可靠，已留空' if weak else '')
                          + ''.join(' · '+w for w in r.warnings))
