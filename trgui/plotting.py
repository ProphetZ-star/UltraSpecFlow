"""pyqtgraph views: time axes (linear, linear–log, log), the 2-D map with its cursor, and curve plots.

Delays are usually not evenly spaced, so the map is resampled for display only: rows evenly spaced in the chosen
time scale, columns evenly spaced in wavelength. Values under the cursor are read from the dataset itself.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.widgets.ColorMapMenu import ColorMapMenu
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QFileDialog, QGraphicsItem, QMenu, QVBoxLayout, QWidget

from . import style

pg.setConfigOptions(imageAxisOrder='row-major', antialias=True, background='w', foreground=style.TEXT_2)

SPLIT = 2.0          # ps, shared with the NatureStyle linlog and supplied TA presets
DECADE = 2.0         # width of one decade in the linear–log scale, in units of the linear part


class TimeScale:
    def __init__(self, mode: str = 'linear'):
        self.mode = mode

    def fwd(self, t):
        t = np.asarray(t, float)
        if self.mode == 'log':
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.where(t > 0, np.log10(np.where(t > 0, t, 1)), np.nan)
        if self.mode == 'linlog':
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.where(t <= SPLIT, t, SPLIT + DECADE * np.log10(np.where(t > SPLIT, t, SPLIT) / SPLIT))
        return t

    def inv(self, x):
        x = np.asarray(x, float)
        if self.mode == 'log':
            return 10.0 ** x
        if self.mode == 'linlog':
            return np.where(x <= SPLIT, x, SPLIT * 10.0 ** ((x - SPLIT) / DECADE))
        return x

    def valid(self, t):
        t = np.asarray(t, float)
        return np.isfinite(t) & (t > 0) if self.mode == 'log' else np.isfinite(t)


def _nice_linear(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 5, 10) if s * mag >= raw), default=mag * 10)
    start = np.ceil(lo / step) * step
    return list(np.arange(start, hi + step * 1e-6, step))


class TimeAxisItem(pg.AxisItem):
    """An axis whose positions are TimeScale.fwd(t) but whose labels are t."""

    def __init__(self, orientation, scale: TimeScale):
        self.scale_ = scale
        super().__init__(orientation)
        self.setStyle(tickFont=QFont(style.FONT, 8))
        self.enableAutoSIPrefix(False)

    def labelString(self):
        base = super().labelString()
        if self.scale_.mode == 'linlog':
            return base + f'  ·  ≤ {SPLIT:g} ps 线性，之后对数'
        return base

    def refresh_scale(self):
        self.picture = None
        self.setLabel(self.labelText)
        self.update()

    def tickValues(self, minVal, maxVal, size):
        mode = self.scale_.mode
        if not (np.isfinite(minVal) and np.isfinite(maxVal) and maxVal > minVal):
            return []
        if mode == 'linear':
            return super().tickValues(minVal, maxVal, size)
        major, minor = [], []
        if mode == 'linlog':
            lin_hi = min(maxVal, SPLIT)
            if minVal < lin_hi:
                major += [v for v in _nice_linear(minVal, lin_hi, 4) if v <= SPLIT + 1e-9]
        # Qt can paint the new scale with the previous linear view limits.
        # Work in log10(time) directly: never exponentiate a stale limit in ps.
        width = DECADE if mode == 'linlog' else 1.0
        origin = SPLIT - width * np.log10(SPLIT) if mode == 'linlog' else 0.0
        left = max(minVal, SPLIT) if mode == 'linlog' else minVal
        lo = max(-307., (left - origin) / width)
        hi = min(308., (maxVal - origin) / width)
        self._px_decade = size * width / (maxVal - minVal)
        if hi >= lo:
            # Thin out transient, very wide ranges to keep painting responsive.
            stride = max(1, int(np.ceil((hi - lo) / max(1, size / 24))))
            for d in range(int(np.floor(lo)), int(np.floor(hi)) + 1, stride):
                for m in range(1, 10 if stride == 1 else 2):
                    exponent = d + np.log10(m)
                    if lo - 1e-12 <= exponent <= hi + 1e-12:
                        pos = origin + width * exponent
                        (major if m == 1 else minor).append(float(pos))
        if mode == 'linlog' and minVal <= SPLIT <= maxVal:
            major.append(SPLIT)
        major = sorted(set(round(v, 9) for v in major))
        return [(1.0, major), (0.1, sorted(set(round(v, 9) for v in minor) - set(major)))]

    def tickStrings(self, values, scale, spacing):
        if self.scale_.mode == 'linear':
            return super().tickStrings(values, scale, spacing)
        # label 1·10ⁿ always, 2 and 5 when a decade is wide enough, the rest only when very wide (no crowding)
        px = getattr(self, '_px_decade', 200.0)
        shown = {1} | ({2, 5} if px >= 110 else set()) | (set(range(3, 10)) if px >= 420 else set())
        out = []
        for v in values:
            # A queued label request can also belong to the previous scale.
            if not np.isfinite(v):
                out.append('')
                continue
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                t = float(self.scale_.inv(v))
            if not np.isfinite(t) or (self.scale_.mode == 'log' and t < np.finfo(float).tiny):
                out.append('')
                continue
            if t == 0:
                t = 0.0  # numpy ceil can produce a signed zero
            log_part = self.scale_.mode == 'log' or t > SPLIT + 1e-9
            m = int(round(t / 10 ** np.floor(np.log10(t)))) if log_part and t > 0 else 1
            if log_part and m not in shown:
                out.append('')
            else:
                out.append(f'{t:g}' if abs(t) < 1e4 else f'{t:.0e}')
        return out


def diverging_map():
    return pg.ColorMap([0.0, 0.25, 0.5, 0.75, 1.0], ['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b'])


def sequential_map():
    try:
        return pg.colormap.get('viridis')
    except Exception:
        return pg.ColorMap([0, 1], ['#440154', '#fde725'])


def auto_levels(z, kind):
    finite = z[np.isfinite(z)]
    if not finite.size:
        return (-1.0, 1.0)
    if kind == 'TA':
        m = float(np.percentile(np.abs(finite), 99.5)) or 1.0
        return (-m, m)
    hi = float(np.percentile(finite, 99.5)) or 1.0
    return (min(0.0, float(np.percentile(finite, 0.5))), hi)


def resample(t, wl, z, scale: TimeScale, nrows=360):
    """Display grid: rows evenly spaced in scale.fwd(t), columns evenly spaced in wl. Returns img, rect."""
    if len(wl) > 1 and np.any(np.diff(wl) < 0):
        # Spectrometers can store pixels from long to short wavelength; the grid and np.interp need them rising.
        order = np.argsort(wl, kind='stable')
        wl, z = np.asarray(wl)[order], np.asarray(z)[:, order]
    ok = scale.valid(t)
    t, z = t[ok], z[ok]
    if len(t) < 2:
        return None, None
    y = scale.fwd(t)
    yg = np.linspace(y.min(), y.max(), nrows)
    tg = scale.inv(yg)
    idx = np.clip(np.searchsorted(t, tg) - 1, 0, len(t) - 2)
    w = ((tg - t[idx]) / (t[idx + 1] - t[idx]))[:, None]
    rows = z[idx] * (1 - w) + z[idx + 1] * w
    dw = np.diff(wl)
    if len(wl) > 2 and np.std(dw) > 0.02 * abs(np.mean(dw)):
        wg = np.linspace(wl.min(), wl.max(), len(wl))
        rows = np.array([np.interp(wg, wl, r, left=np.nan, right=np.nan) for r in rows])
    else:
        wg = wl
    half = (wg[-1] - wg[0]) / (len(wg) - 1) / 2 if len(wg) > 1 else .5
    hy = (yg[-1] - yg[0]) / max(nrows - 1, 1) / 2
    return rows, QRectF(wg[0] - half, yg[0] - hy, wg[-1] - wg[0] + 2 * half, yg[-1] - yg[0] + 2 * hy)


def spectral_name(unit):
    return {'nm': '波长', 'eV': '光子能量', 'cm⁻¹': '波数', 'px': '像素'}.get(unit, '光谱轴')


def spectral_title(unit):
    return f'{spectral_name(unit)} ({unit})'


def palette_of(cmap, n=64):
    """A colour map as n evenly spaced '#rrggbb' stops, low to high (the figure palette)."""
    rgba = cmap.map(np.linspace(0.0, 1.0, n), mode='byte')
    return ['#%02x%02x%02x' % tuple(int(v) for v in c[:3]) for c in rgba]


class ColorBar(pg.ColorBarItem):
    """A colour bar that reports a colour map picked from its right-click menu (`picked(cmap)`), so the map can
    keep it when it is redrawn. pyqtgraph builds that menu on the first right-click."""
    picked = None

    def mouseClickEvent(self, ev):
        fresh = not isinstance(self.colorMapMenu, ColorMapMenu)
        super().mouseClickEvent(ev)
        if fresh and isinstance(self.colorMapMenu, ColorMapMenu):
            self.colorMapMenu.sigColorMapTriggered.connect(lambda cmap: self.picked and self.picked(cmap))


def style_colorbar(bar):
    for side in ('left', 'top', 'bottom'):
        bar.hideAxis(side)
    axis = bar.getAxis('right')
    axis.setTickPen(pg.mkPen('#9aa3af'))
    axis.setPen(pg.mkPen(None))
    axis.setWidth(None)
    axis.setStyle(tickFont=QFont(style.FONT, 8), autoExpandTextSpace=True, tickTextOffset=5)
    axis.enableAutoSIPrefix(False)
    _single_frame(bar.vb)


def _single_frame(view):
    # ViewBox.setBorder paints both the view and its foreground rect. Use just
    # the foreground so the image cannot cover the frame.
    view.borderRect.setPen(pg.mkPen('#9aa3af', width=1))

    def align():
        # Stay inside the ViewBox clip, including at fractional Windows scaling.
        view.borderRect.setRect(view.rect().adjusted(.5, .5, -.5, -.5))

    view.sigResized.connect(align)
    align()


def _axis_title(axis) -> str:
    text = axis.labelText or ''
    return text + (f' ({axis.labelUnits})' if axis.labelUnits else '')


def _number(v) -> str:
    v = float(v)
    return f'{v:.15g}' if np.isfinite(v) else ''


def plot_rows(plot: pg.PlotItem) -> list[list]:
    """What the plot shows, as CSV rows. A view can supply plot.export_rows; otherwise every visible curve
    gives an x and a y column, in the data's own units (time axes are mapped back from the display scale)."""
    valid = getattr(plot, 'export_valid', None)
    if valid is not None and not valid():
        return []
    plot.vb.updateAutoRange()
    custom = getattr(plot, 'export_rows', None)
    if custom is not None:
        rows = custom()
        if getattr(plot, 'export_x', None) is not None:
            lo, hi = plot.vb.viewRange()[0]
            rows = rows[:1] + [r for x, r in zip(plot.export_x, rows[1:]) if lo <= x <= hi]
        return rows
    x_title = _axis_title(plot.getAxis('bottom')) or 'x'
    y_title = _axis_title(plot.getAxis('left')) or 'y'
    to_data = getattr(plot, 'x_from_view', None)
    headers, columns = [], []
    for k, item in enumerate(plot.listDataItems(), 1):
        if not item.isVisible():
            continue
        x, y = (item.xData, item.yData) if hasattr(item, 'xData') else item.getData()
        if x is None or y is None or len(x) == 0:
            continue
        x = np.asarray(x, float)
        lo, hi = plot.vb.viewRange()[0]
        keep = (x >= lo) & (x <= hi)
        x, y = x[keep], np.asarray(y)[keep]
        if to_data is not None:
            x = np.asarray(to_data(x), float)
        name = item.name() if hasattr(item, 'name') and item.name() else f'曲线 {k}'
        headers += [f'{x_title} · {name}', f'{y_title} · {name}']
        columns += [x, np.asarray(y, float)]
    if not columns:
        return []
    n = max(len(c) for c in columns)
    return [headers] + [[_number(c[r]) if r < len(c) else '' for c in columns] for r in range(n)]


def export_plot_csv(plot: pg.PlotItem, parent=None):
    rows = plot_rows(plot)
    if len(rows) < 2:
        return None
    path, _ = QFileDialog.getSaveFileName(parent, '导出当前显示范围的数据', str(Path.home() / 'Documents' / '图表数据.csv'),
                                          'CSV (*.csv)')
    if path:
        write_rows(path, rows)
    return path or None


def write_rows(path, rows):
    # utf-8 with BOM: Excel and Origin read the Chinese headers directly.
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerows(rows)


def align_left_axes(*plots):
    """Stacked plots (a fit over its residuals) share one left-axis width, that of the widest tick labels,
    so their frames and the time marks line up. Each axis still measures its own labels, so the width
    follows the data and shrinks again for narrower numbers."""
    axes = [(p.getPlotItem() if hasattr(p, 'getPlotItem') else p).getAxis('left') for p in plots]
    own = {id(a): a.textWidth for a in axes}

    def measured(a):
        def update(x):
            o = own[id(a)]
            if x > o or x < o - 10:              # pyqtgraph's own hysteresis (autoReduceTextSpace)
                own[id(a)] = x
            width = max(own.values())
            for b in axes:
                if b.textWidth != width:
                    b.textWidth = width
                    b._updateWidth()
            a._updateWidth()
        return update
    for a in axes:
        a._updateMaxTextSize = measured(a)
    return axes


def styled_plot(plot: pg.PlotItem, x_title='', y_title='', pad_right=True):
    plot.showGrid(x=False, y=False)
    _single_frame(plot.vb)
    left, top, right, bottom = plot.layout.getContentsMargins()
    # The top tick label must not be cut; the frame keeps 10 px off the card edge on the right
    # (a colour bar sits there on maps, so they keep their own spacing).
    plot.layout.setContentsMargins(left, max(top, 7), max(right, 10) if pad_right else right, max(bottom, 4))
    font = QFont(style.FONT, 8)
    for side in ('left', 'bottom'):
        ax = plot.getAxis(side)
        ax.setStyle(tickFont=font, tickLength=-4)
        ax.setPen(pg.mkPen(None))
        ax.setTickPen(pg.mkPen('#9aa3af'))
        ax.setTextPen(pg.mkPen(style.TEXT_2))
        ax.enableAutoSIPrefix(False)
    plot.getAxis('bottom').setLabel(x_title, color=style.TEXT_2, **{'font-size': '8pt'})
    plot.getAxis('left').setLabel(y_title, color=style.TEXT_2, **{'font-size': '8pt'})
    # pyqtgraph creates a parentless Plot Options menu even with our own context menu.
    plot.ctrlMenu.setParent(plot.getViewWidget(), Qt.Popup)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.reset_view = lambda: plot.vb.autoRange()
    plot.context_actions = None

    def menu_at(ev):
        if ev.button() == Qt.LeftButton and ev.double() and plot.sceneBoundingRect().contains(ev.scenePos()):
            plot.reset_view()
            ev.accept()
            return
        if ev.button() != Qt.RightButton or not plot.vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        menu = QMenu(plot.getViewWidget())
        menu.setAttribute(Qt.WA_DeleteOnClose)
        if plot.context_actions:
            plot.context_actions(menu, plot.vb.mapSceneToView(ev.scenePos()))
            menu.addSeparator()
        export = menu.addAction('导出当前显示范围的数据为 CSV…', lambda: export_plot_csv(plot, plot.getViewWidget()))
        export.setEnabled(len(plot_rows(plot)) > 1)
        menu.addAction('还原默认显示', plot.reset_view)
        menu.popup(ev.screenPos().toPoint() if hasattr(ev.screenPos(), 'toPoint') else ev.screenPos())
        ev.accept()

    plot.scene().sigMouseClicked.connect(menu_at)
    return plot


def split_marker(plot, angle):
    line = pg.InfiniteLine(pos=SPLIT, angle=angle, pen=pg.mkPen('#798798', style=Qt.DotLine, width=1.3))
    line.setZValue(3)
    plot.addItem(line, ignoreBounds=True)
    line.hide()
    return line


def box_and_pan(vb: pg.ViewBox):
    """Left drag zooms to the drawn box, middle drag pans. (In pyqtgraph's RectMode both buttons draw boxes.)"""
    vb.setMouseMode(pg.ViewBox.RectMode)
    vb.rbScaleBox.setPen(pg.mkPen(style.ACCENT, width=1))
    vb.rbScaleBox.setBrush(pg.mkBrush(QColor(style.ACCENT).red(), QColor(style.ACCENT).green(),
                                      QColor(style.ACCENT).blue(), 40))
    drag = vb.mouseDragEvent

    def mouse_drag(ev, axis=None):
        if ev.button() != Qt.MiddleButton:
            return drag(ev, axis)
        vb.state['mouseMode'] = pg.ViewBox.PanMode
        try:
            drag(ev, axis)
        finally:
            vb.state['mouseMode'] = pg.ViewBox.RectMode

    vb.mouseDragEvent = mouse_drag


class MapView(QWidget):
    """2-D map with a cross-hair cursor; click sets the cursor. Overlays: a curve and points (chirp)."""
    hovered = Signal(str)
    clicked = Signal(float, float)       # λ, t

    lineMoved = Signal(str, int, float, bool)

    def __init__(self, compact=False, *, draggable=False):
        self.draggable = draggable
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.scale = TimeScale('linear')
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.ci.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.glw)
        self.axis = TimeAxisItem('left', self.scale)
        self.plot = styled_plot(self.glw.addPlot(enableMenu=False, row=0, col=0, axisItems={'left': self.axis}), pad_right=False)
        self.plot.setMouseEnabled(x=True, y=True)
        # Left drag draws a zoom box, middle drag pans; limits (set_data) keep the view on the data.
        box_and_pan(self.plot.vb)
        self.split = split_marker(self.plot, 0)
        self.plot.reset_view = self.restore_view
        self.plot.export_rows = self.export_rows
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.bar = None
        self._own_palettes = {}     # used when the map is not in a project window (see _palettes)
        self.compact = compact
        pen = pg.mkPen('#1c2430', width=1, style=Qt.DashLine)
        self.vline = pg.InfiniteLine(angle=90, pen=pen); self.hline = pg.InfiniteLine(angle=0, pen=pen)
        for ln in (self.vline, self.hline):
            ln.setZValue(10); self.plot.addItem(ln, ignoreBounds=True); ln.hide()
        self.curve = pg.PlotDataItem(pen=pg.mkPen('#ffffff', width=2.5)); self.curve.setZValue(11)
        self.curve2 = pg.PlotDataItem(pen=pg.mkPen('#1c2430', width=1.2)); self.curve2.setZValue(12)
        self.points = pg.ScatterPlotItem(size=7, pen=pg.mkPen('#1c2430'), brush=pg.mkBrush('#ffffff')); self.points.setZValue(13)
        self.outliers = pg.ScatterPlotItem(size=7, pen=pg.mkPen('#b3263a'), brush=pg.mkBrush(None), symbol='x'); self.outliers.setZValue(13)
        for it in (self.curve, self.curve2, self.points, self.outliers):
            self.plot.addItem(it, ignoreBounds=True)
        self.plot.scene().sigMouseClicked.connect(self._click)
        self._hover_proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=30,
                                           delay=.035, slot=self._hover)
        self.ds = None
        self.default_rect = None
        self.pin_lines = []
        if draggable:
            self._enable_drag(self.vline, 'wl', -1)
            self._enable_drag(self.hline, 't', -1)

    def _enable_drag(self, line, axis, index):
        line.drag_target = (axis, index)
        line.setMovable(True)
        line.setHoverPen(pg.mkPen(line.pen.color(), width=2.7))
        line.setCursor(Qt.SizeHorCursor if axis == 'wl' else Qt.SizeVerCursor)
        line.sigDragged.connect(self._dragging)
        line.sigPositionChangeFinished.connect(self._dropped)

    def _dragging(self, line):
        self.lineMoved.emit(*line.drag_target, line.value(), False)

    def _dropped(self, line):
        self.lineMoved.emit(*line.drag_target, line.value(), True)

    def set_scale(self, mode):
        self.scale.mode = mode
        self.axis.refresh_scale()
        self.split.setVisible(mode == 'linlog')

    def set_data(self, ds, levels=None, title=''):
        """ds: a Dataset (its z is shown as is: pass ds.aligned() for chirp-corrected maps)."""
        self.ds = ds
        self.default_rect = None
        self.plot.vb.setLimits(xMin=None, xMax=None, yMin=None, yMax=None)
        if ds is None:
            self.image.clear(); return
        self._z = z = ds.z
        img, rect = resample(ds.t, ds.wl, z, self.scale)
        if img is None:
            self.image.clear(); return
        lv = levels or auto_levels(z, ds.kind)
        stops = self.palette(ds.kind)
        if stops:
            cmap = pg.ColorMap(np.linspace(0.0, 1.0, len(stops)), stops)
        else:
            cmap = diverging_map() if ds.kind == 'TA' else sequential_map()
        self.image.setImage(np.nan_to_num(img, nan=lv[0] if ds.kind != 'TA' else 0.0), levels=lv)
        self.image.setRect(rect)
        if self.bar is None:
            self.bar = ColorBar(values=lv, colorMap=cmap, interactive=False, width=12)
            self.bar.picked = self._pick_cmap
            self.bar.ctrlMenu.setParent(self.glw, Qt.Popup)
            self.bar.setImageItem(self.image, insert_in=self.plot)
            style_colorbar(self.bar)
        else:
            self.bar.setColorMap(cmap); self.bar.setLevels(lv)
        self.image.setLevels(lv)
        self.plot.getAxis('bottom').setLabel(spectral_title(ds.wl_unit),
                                             color=style.TEXT_2)
        self.plot.getAxis('left').setLabel(f'延时 ({ds.t_unit})', color=style.TEXT_2)
        bar_axis = self.bar.getAxis('right')
        bar_axis.setWidth(None)  # let AxisItem reserve the measured tick width
        bar_axis.setStyle(autoExpandTextSpace=True, tickTextOffset=5)
        self.plot.setTitle(title, color=style.TEXT_2, size='8pt') if title else self.plot.setTitle(None)
        self.default_rect = rect
        self.plot.vb.setLimits(xMin=rect.left(), xMax=rect.right(), yMin=rect.top(), yMax=rect.bottom())
        self.restore_view()

    def _palettes(self):
        """Data kind -> colour map ('#rrggbb' stops) picked from a colour bar. In the main window these are the
        project's (saved with it, shared by all its maps); otherwise the map's own."""
        session = getattr(self.window(), 's', None)
        project = getattr(session, 'project', None)
        return project.colormaps if project is not None else self._own_palettes

    def palette(self, kind):
        return self._palettes().get(kind)

    def _pick_cmap(self, cmap):
        if self.ds is None:
            return
        store = self._palettes()
        if cmap is None:
            store.pop(self.ds.kind, None)
        else:
            store[self.ds.kind] = palette_of(cmap)
        session = getattr(self.window(), 's', None)
        if session is not None and store is not self._own_palettes:
            session.dirty = True

    def export_rows(self):
        """The shown matrix: first row the spectral axis, first column the delays (data units)."""
        ds = self.ds
        if ds is None or self.default_rect is None:
            return []
        (xl, xh), (yl, yh) = self.plot.vb.viewRange()
        t = self.scale.fwd(ds.t)
        rows = (yl <= t) & (t <= yh)
        cols = (xl <= ds.wl) & (ds.wl <= xh)
        if not rows.any() or not cols.any():
            return []
        z = ds.z[np.ix_(rows, cols)]
        corner = f'延时 ({ds.t_unit}) \\ {spectral_title(ds.wl_unit)}'
        return ([[corner] + [_number(w) for w in ds.wl[cols]]]
                + [[_number(t)] + [_number(v) for v in row] for t, row in zip(ds.t[rows], z)])

    def restore_view(self):
        if self.default_rect is not None:
            self.plot.vb.setRange(rect=self.default_rect, padding=0)

    def set_pins(self, wavelengths, delays):
        for line in self.pin_lines:
            self.plot.removeItem(line)
        self.pin_lines.clear()
        for angle, rows in ((90, wavelengths), (0, delays)):
            for i, (pin, value, valid) in enumerate(rows):
                if not valid or pin['hidden']:
                    continue
                x = float(self.scale.fwd(value)) if angle == 0 else value
                if not np.isfinite(x):
                    continue
                color = style.PIN_COLORS[i % len(style.PIN_COLORS)]
                line = pg.InfiniteLine(pos=x, angle=angle, pen=pg.mkPen(color, width=1.5))
                if self.draggable:
                    self._enable_drag(line, 'wl' if angle == 90 else 't', i)
                line.setZValue(14 if self.draggable else 6)
                self.plot.addItem(line, ignoreBounds=True)
                self.pin_lines.append(line)

    def set_cursor(self, wl, t):
        if wl is None or t is None:
            self.vline.hide(); self.hline.hide(); return
        y = float(self.scale.fwd(t))
        self.vline.setValue(wl); self.vline.show()
        if np.isfinite(y):
            self.hline.setValue(y); self.hline.show()
        else:
            self.hline.hide()

    def set_overlay(self, wl=None, t=None, pts=None, bad=None, wl2=None, t2=None):
        def xy(w, tt):
            if w is None:
                return [], []
            y = self.scale.fwd(np.asarray(tt, float)); ok = np.isfinite(y)
            return np.asarray(w, float)[ok], y[ok]
        self.curve.setData(*xy(wl, t)); self.curve2.setData(*xy(wl, t))
        if wl2 is not None:
            self.curve2.setData(*xy(wl2, t2))
        self.points.setData(*xy(*(pts if pts is not None else (None, None))))
        self.outliers.setData(*xy(*(bad if bad is not None else (None, None))))

    def _hover(self, args):
        ds = self.ds
        pos = args[0]
        if ds is None or self.default_rect is None or not self.plot.vb.sceneBoundingRect().contains(pos):
            return
        pt = self.plot.vb.mapSceneToView(pos)
        if not self.default_rect.contains(pt):
            return
        # Read the closest original sample, never the interpolated display pixel.
        t = float(self.scale.inv(pt.y()))
        i = int(np.argmin(np.where(self.scale.valid(ds.t), abs(ds.t - t), np.inf)))
        j = int(np.argmin(abs(ds.wl - pt.x())))
        z = self._z[i, j]
        value = f'{z:.6g} {ds.signal.unit}' if np.isfinite(z) else '无数据'
        self.hovered.emit(f'最近采样点   {ds.wl[j]:.6g} {ds.wl_unit}   ·   {ds.t[i]:.6g} {ds.t_unit}   ·   {ds.signal.name}  {value}')

    def _click(self, ev):
        if ev.double():
            return
        if ev.button() != Qt.LeftButton or self.ds is None:
            return
        p = self.plot.vb.mapSceneToView(ev.scenePos())
        if not self.plot.vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        t = float(self.scale.inv(p.y()))
        self.clicked.emit(float(p.x()), t)


class CurvePlot(pg.PlotWidget):
    """Curves against time (with a TimeAxisItem) or against wavelength."""

    def __init__(self, time_axis=True, x_title='', y_title=''):
        self.scale = TimeScale('linear')
        axis = {'bottom': TimeAxisItem('bottom', self.scale)} if time_axis else {}
        super().__init__(axisItems=axis, enableMenu=False)
        self.time_axis = time_axis
        self.split = split_marker(self, 90) if time_axis else None
        styled_plot(self.getPlotItem(), x_title, y_title)
        if time_axis:
            self.getPlotItem().x_from_view = self.scale.inv
        self.zero = pg.InfiniteLine(angle=0, pen=pg.mkPen('#c9ced6', width=1)); self.addItem(self.zero, ignoreBounds=True)
        self.marker = pg.InfiniteLine(angle=90, pen=pg.mkPen('#1c2430', width=1, style=Qt.DashLine))
        self.addItem(self.marker, ignoreBounds=True); self.marker.hide()

    def set_scale(self, mode):
        if self.time_axis:
            self.scale.mode = mode
            self.getPlotItem().getAxis('bottom').refresh_scale()
            self.split.setVisible(mode == 'linlog')

    def x(self, t):
        return self.scale.fwd(t) if self.time_axis else np.asarray(t, float)

    def line(self, x, y, color, width=1.5, dash=False, name=None, symbol=None, *, reuse=None, cache=False):
        x = np.asarray(x, float); y = np.asarray(y, float)
        xs = self.x(x)
        ok = np.isfinite(xs) & np.isfinite(y)
        if reuse is not None:
            # Same style and plot, only the slice changed.
            reuse.setData(xs[ok], y[ok])
            return reuse
        pen = pg.mkPen(color, width=width, style=Qt.DashLine if dash else Qt.SolidLine) if width else None
        kw = dict(symbol=symbol, symbolSize=4, symbolPen=None, symbolBrush=color) if symbol else {}
        item = self.plot(xs[ok], y[ok], pen=pen, name=name, **kw)
        if cache and len(xs) >= 512:
            # Cache only stationary paths. Qt regenerates the device image on zoom.
            item.curve.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        return item

    def set_marker(self, x):
        if x is None:
            self.marker.hide(); return
        v = float(self.x(x))
        if np.isfinite(v):
            self.marker.setValue(v); self.marker.show()
        else:
            self.marker.hide()

    def reset(self):
        for it in list(self.getPlotItem().listDataItems()):
            self.removeItem(it)
