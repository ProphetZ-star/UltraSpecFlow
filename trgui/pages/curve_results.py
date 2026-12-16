"""Curve results are independent of the draft model shared by the fit panel."""
import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox

from .comparison import Comparison
from ..widgets import button, hbox, label


class CurveResults:
    """Per-curve results of one fit page. The page's 来源 picker is the one list of curves: each pin, the cursor
    and 「手动输入」 carry the status of the result at that position, and results saved at other positions follow
    in grey as 「其他已保存」."""

    def __init__(self, page, panel, mode):
        self.page, self.s, self.mode = page, page.s, mode
        self.axis, self.coord = ('wl', 'center') if mode == 'fit' else ('t', 'delay')
        self.box = page.source
        self.box.setContextMenuPolicy(Qt.CustomContextMenu)
        self.box.customContextMenuRequested.connect(self.menu)
        self.box.activated.connect(self.select)
        self.box.setToolTip('选择要拟合或查看的曲线。灰色为其他位置保存的结果；右键可删除当前曲线的结果。')
        self.note = label('', 'quiet', wrap=True)
        self.note.hide()
        panel.body.insertWidget(panel.body.indexOf(page.source_note) + 1, self.note)
        self.all = button('拟合全部', '', self.batch)
        self.queue = button('全部加入', 'small', self.add_all)
        self.csv = button('导出全部', 'small', self.export)
        page.go.setText('拟合当前')
        panel.add_foot(hbox(page.go, self.all))
        panel.add_foot(hbox(self.queue, self.csv))
        self.s.busyChanged.connect(self.busy)
        self.cache = {}
        self.failed = {}
        self.options = []
        self.s.entriesChanged.connect(self.cache.clear)
        self.s.entriesChanged.connect(self.failed.clear)
        self.cfg = None
        self.compare = Comparison(self)

    def busy(self, label):
        self.all.setEnabled(not label and bool(self.s.entry) and bool(self.targets()))
        self.box.setEnabled(not label or self.compare.inflight)
        self.page.go.setEnabled(not label and not self.compare.active)

    def valid(self, record):
        cfg = record['settings']
        if self.mode == 'peaks' and self.s.peaks_used_svd(self.s.entry, cfg):
            return False
        if record.get('input_key'):
            return self.s.data_key(self.s.entry, cfg) == record['input_key']
        return record.get('data_key') == self.s.data_key(self.s.entry) and bool(cfg.get('wl_unit'))

    def records(self):
        return [r for r in self.s.history(self.s.entry, self.mode) if self.valid(r)]

    def key(self, cfg):
        return self.s.position(self.mode, cfg)

    def targets(self):
        sources = self.s.fit_sources(self.axis)
        pins = [v for v, i in sources if i is not None]
        return list(dict.fromkeys(pins or [v for v, i in sources]))

    def status(self, draft, cfg, rec):
        """'' for a position without a result, else its state."""
        failure = self.failed.get((id(self.s.entry), self.key(cfg)))
        if failure:
            return '失败，保留上次结果' if rec else '失败'
        if not rec:
            return ''
        if draft and dict(draft, **{self.coord: cfg[self.coord]}) != rec['settings']:
            return '参数已修改'
        return '有警告' if rec.get('warnings') else '已拟合'

    def output_records(self):
        records = self.records()
        if self.compare.active:
            return [r for _, _, r in self.compare.rows(records) if r]
        return records

    def refresh(self):
        p, box = self.page, self.box
        if not self.s.entry or not box.base:
            return
        try:
            draft = p.settings()
        except ValueError:
            draft = {}
        targets = self.targets()
        records = {self.key(r['settings']):r for r in self.records()}
        self.all.setText(f'拟合全部（{len(targets)} 条）')
        self.all.setEnabled(bool(targets) and not self.s.is_busy)
        if self.compare.active and (box.pins < 2 or self.compare.entry is not self.s.entry):
            self.compare.leave()
        rows = self.compare.rows(list(records.values())) if self.compare.active else []
        count = sum(bool(r) for _, _, r in rows) if self.compare.active else len(records)
        for btn, action in ((self.queue, '加入'), (self.csv, '导出')):
            if self.compare.active:
                btn.setText(f'{action}显示的 {count} 条')
                btn.setToolTip(f'仅{action}当前可见钉点的 {count} 条有效结果，排除隐藏钉点和其他已保存结果')
            else:
                btn.setText(f'全部加入（{count} 条）' if action == '加入' else f'导出全部（{count} 条）')
                btn.setToolTip(f'{action}本文件全部 {count} 条有效结果，含隐藏钉点及其他已保存结果')
            btn.setEnabled(count > 0)
        unit = draft.get('wl_unit', p._unit or '') if self.mode == 'fit' else 'ps'
        box.clear_extra()
        self.options, shown = [], set()
        for i in range(len(box.base)):
            kind = box.kinds[i]
            if kind == 'all':
                self.options.append((None, None, False))
                continue
            value = draft.get(self.coord) if kind == 'manual' else box.itemData(i)
            cfg = dict(draft, **{self.coord: value}) if draft and value is not None else None
            rec = records.get(self.key(cfg)) if cfg else None
            duplicate = kind == 'manual' and cfg and self.key(cfg) in shown
            if cfg:
                shown.add(self.key(cfg))
            state = self.status(draft, cfg, rec) if cfg else ''
            if kind != 'manual':
                text = box.base[i] + (f' · {state}' if state else '')
            else:
                text = f'手动输入 · {cfg[self.coord]:.7g} {unit} · {state}' if state and not duplicate else box.base[i]
            box.setItemText(i, text)
            failure = self.failed.get((id(self.s.entry), self.key(cfg))) if cfg else None
            if failure and not duplicate:
                box.setItemData(i, failure, Qt.ToolTipRole)
            self.options.append((cfg, rec, False))
        for key, rec in records.items():
            if key in shown:
                continue
            cfg = rec['settings']
            unit_ = cfg.get('wl_unit', '') if self.mode == 'fit' else 'ps'
            state = self.status(draft, cfg, rec)
            box.add_extra(f'其他已保存 · {cfg[self.coord]:.7g} {unit_} · {state}', self.failed.get((id(self.s.entry), key), ''))
            self.options.append((cfg, rec, True))
        if self.compare.active:
            self.compare.draw(draft, rows)
            return
        box.show_value(draft.get(self.coord))
        self.note.setText('参数已修改，当前显示上次拟合结果')
        self.note.setVisible(bool(self.cfg and p.result is not None and draft != self.cfg))

    def menu(self, pos):
        idx = self.box.currentIndex()
        if not 0 <= idx < len(self.options) or not self.options[idx][1]:
            return
        cfg, rec, _ = self.options[idx]
        menu = QMenu(self.box)
        delete = menu.addAction('删除这条曲线的拟合结果')
        if menu.exec(self.box.mapToGlobal(pos)) != delete:
            return
        if QMessageBox.question(self.box, '删除结果', '删除此曲线的拟合记录？', QMessageBox.Yes|QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        e = self.s.entry
        rows = self.s.history(e, self.mode)
        rows.remove(rec)
        e.analysis['fits' if self.mode == 'fit' else 'peak_fits'] = rows
        if rows:
            e.analysis[self.mode] = rows[-1]
        else:
            e.analysis.pop(self.mode, None)
        self.cache.pop(self.s.data_key(e, cfg), None)
        if self.mode == 'fit':
            self.s.fits.pop(id(e), None)
        self.s.dirty = True
        self.clear()
        self.refresh()

    def clear(self):
        self.cfg = None
        p = self.page
        p.result = None
        if self.mode == 'fit':
            self.s.fits.pop(id(self.s.entry), None)
            p.result_key = None
            p._fill_table(None)
            p.draw()
        else:
            p.edited()

    def select(self, index):
        if not 0 <= index < len(self.options):
            return
        kind = self.box.kinds[index]
        if kind == 'all':
            self.compare.enter()
            return
        cfg, rec, other = self.options[index]
        p = self.page
        was_all = self.compare.active
        restoring = self.compare.inflight
        self.compare.leave()
        if kind == 'pin' and was_all:
            # Follow the overlaid result even when the shared draft width changed.
            position = self.box.itemData(index)
            rec = next((r for x, _, r in self.compare.rows(self.records()) if x == position), None)
            if rec:
                cfg = rec['settings']
        if kind in ('pin', 'cursor'):
            self.compare.position.setText(str(self.box.itemData(index)))
        if was_all:
            if self.mode == 'fit':
                p._fill_table(p.result)
                p.draw()
            else:
                p.edited()
            if kind == 'manual':
                return
        if other:
            # Saved results include the original window width.
            box = p.center_wl if self.mode == 'fit' else p.delay
            width = p.half if self.mode == 'fit' else p.width
            box.setText(str(cfg[self.coord]))
            width.setText(str(cfg['half_width']) if self.mode == 'fit' else f"{100 * cfg.get('rel_width', .05):g}")
        if cfg is None:
            return
        if not rec:
            self.clear()
            return
        cfg = rec['settings']
        key = self.s.data_key(self.s.entry, cfg)
        if key in self.cache:
            self.display(cfg, self.cache[key])
        elif restoring and self.s.is_busy:
            self.clear()
            self.compare.pending_single = cfg
        else:
            self.compute([cfg], restore=True)

    def display(self, cfg, r):
        p, e = self.page, self.s.entry
        self.cfg = cfg
        key = self.s.data_key(e, cfg)
        self.cache[key] = r
        if self.mode == 'fit':
            p.result_key = (self.s.data_key(e), key)
            p.result, p._expired = r, False
            self.s.fits[id(e)] = (cfg, r, p.result_key)
            p._fill_table(r)
            p.draw()
        else:
            p.show_result(cfg, r, key)
        self.refresh()

    def batch(self):
        try:
            cfg = self.page.settings()
        except ValueError as exc:
            self.s.message.emit(str(exc))
            return
        self.compute([dict(cfg, **{self.coord:x}) for x in self.targets()])

    def compute(self, configs, restore=False):
        if not configs or self.s.is_busy:
            return
        s, e = self.s, self.s.entry
        ds = s.fit_dataset(configs[0].get('skip_svd', True))
        jobs = [(c, s.data_key(e, c)) for c in configs]
        run = s.run_fit if self.mode == 'fit' else s.run_peaks
        def work():
            out = []
            for cfg, key in jobs:
                try:
                    out.append((cfg, key, run(ds, cfg), None))
                except Exception as exc:
                    out.append((cfg, key, None, str(exc)))
            return out
        def done(rows):
            self.all.setEnabled(True)
            self.page.go.setEnabled(True)
            if not any(x is e for x in s.entries) or any(s.data_key(e, c)!=key for c, key in jobs):
                s.message.emit('数据已改变，请重新拟合')
                return
            good = []
            for cfg, key, r, error in rows:
                idx = (id(e), self.key(cfg))
                if r is None:
                    self.failed[idx] = error
                    continue
                self.failed.pop(idx, None)
                if not restore:
                    if self.mode == 'fit':
                        s.record_fit(e, cfg, r, (s.data_key(e), key))
                    else:
                        s.record_peaks(cfg, r, e)
                self.cache[key] = r
                good.append((cfg, r))
            displayed = self.page._entry_seen if self.mode == 'fit' else self.page.entry
            if s.entry is not e or displayed is not e:
                s.message.emit(f'{s.name_of(e)} · 成功 {len(good)} / {len(rows)} 条')
                return
            if self.compare.active:
                # A successful batch supersedes the earlier selected window at that pin.
                current = self.compare.position.text()
                try:
                    current = float(current)
                except ValueError:
                    current = None
                selected = next(((c, r) for c, r in good if c[self.coord] == current), None)
                if selected:
                    self.cfg, self.page.result = selected
                    key = s.data_key(e, self.cfg)
                    if self.mode == 'fit':
                        self.page.result_key = (s.data_key(e), key)
                        s.fits[id(e)] = (self.cfg, self.page.result, self.page.result_key)
                    else:
                        self.page.key = key
                if good and self.compare.preferred and any(
                        c[self.coord] == self.compare.preferred[self.coord] for c, _ in good):
                    self.compare.preferred = None
                self.compare.errors.clear()
                self.refresh()
                s.message.emit(f'成功 {len(good)} / {len(rows)} 条')
                return
            if good:
                box = self.page.center_wl if self.mode == 'fit' else self.page.delay
                try:
                    selected = float(box.text())
                except ValueError:
                    selected = None
                cfg, r = next(((c, v) for c, v in good if c[self.coord] == selected), good[-1])
                if cfg[self.coord] != selected:
                    box.setText(str(cfg[self.coord]))      # the picker and the input follow the curve shown
                self.display(cfg, r)
            self.refresh()
            s.message.emit(f'成功 {len(good)} / {len(rows)} 条，失败项可悬停查看原因')
        self.page.go.setEnabled(False)
        self.all.setEnabled(False)
        s.run_async('逐条拟合', work, done)

    def add_all(self):
        records = self.output_records()
        if not records:
            self.s.message.emit('数据已改变，请重新拟合')
            return
        for rec in records:
            cfg = rec['settings']
            unit = cfg['wl_unit'] if self.mode == 'fit' else 'ps'
            if self.mode == 'peaks':
                title = f"光谱峰拟合 · {rec.get('actual_delay', cfg['delay']):.6g} ps"
            else:
                title = f"拟合 · {cfg['center']:g} ± {cfg['half_width']:g} {unit}"
            tscale = getattr(self.page, 'tscale', None) if self.mode == 'fit' else None
            self.s.add_figure(self.mode, cfg, title,
                              options=dict(time_axis=tscale.value()) if tscale is not None else None)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self.box, '导出全部', 'fits.csv', 'CSV (*.csv)')
        if not path:
            return
        rows = self.output_records()
        if not rows:
            self.s.message.emit('数据已改变，请重新拟合')
            return
        names = list(dict.fromkeys(k for r in rows for k in r['values']))
        try:
            with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                out = csv.writer(f)
                out.writerow([self.coord, '单位', '半宽', '实际延时 (ps)', *names, *[k+'_SE' for k in names], '拟合设置', '警告'])
                for r in rows:
                    cfg = r['settings']
                    out.writerow([cfg[self.coord], cfg['wl_unit'] if self.mode == 'fit' else 'ps',
                                  cfg.get('half_width', cfg.get('rel_width')), r.get('actual_delay'),
                                  *[r['values'].get(k) for k in names], *[(r.get('stderr') or {}).get(k) for k in names],
                                  json.dumps(cfg, ensure_ascii=False), '；'.join(r.get('warnings', []))])
        except OSError as exc:
            self.s.message.emit(str(exc))
