"""Curve results are independent of the draft model shared by the fit panel."""
import csv
import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QFileDialog, QMenu, QMessageBox

from ..widgets import button, hbox, label


class CurveResults:
    def __init__(self, page, panel, mode):
        self.page, self.s, self.mode = page, page.s, mode
        self.axis, self.coord = ('wl','center') if mode == 'fit' else ('t','delay')
        self.box = QComboBox()
        self.box.setMinimumContentsLength(8)
        self.box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.box.setContextMenuPolicy(Qt.CustomContextMenu)
        self.box.customContextMenuRequested.connect(self.menu)
        self.box.activated.connect(self.select)
        panel.body.insertWidget(2, self.box)
        self.note = label('', 'quiet', wrap=True)
        self.note.hide()
        panel.body.insertWidget(3, self.note)
        self.all = button('拟合全部', '', self.batch)
        self.queue = button('全部加入', 'small', self.add_all)
        self.csv = button('导出全部', 'small', self.export)
        page.go.setText('拟合当前')
        panel.add_foot(hbox(page.go,self.all))
        panel.add_foot(hbox(self.queue,self.csv))
        self.s.busyChanged.connect(self.busy)
        self.cache = {}
        self.failed = {}
        self.s.entriesChanged.connect(self.cache.clear)
        self.s.entriesChanged.connect(self.failed.clear)
        self.cfg = None

    def busy(self, label):
        self.all.setEnabled(not label and bool(self.s.entry) and bool(self.targets()))
        self.box.setEnabled(not label)
        self.page.go.setEnabled(not label)

    def valid(self, record):
        cfg = record['settings']
        if self.mode == 'peaks' and self.s.peaks_used_svd(self.s.entry,cfg):
            return False
        if record.get('input_key'):
            return self.s.data_key(self.s.entry,cfg) == record['input_key']
        return record.get('data_key') == self.s.data_key(self.s.entry) and bool(cfg.get('wl_unit'))

    def records(self):
        return [r for r in self.s.history(self.s.entry,self.mode) if self.valid(r)]

    def key(self,cfg):
        return self.s.position(self.mode,cfg)

    def targets(self):
        sources = self.s.fit_sources(self.axis)
        pins = [v for v,i in sources if i is not None]
        return list(dict.fromkeys(pins or [v for v,i in sources]))

    def refresh(self):
        p = self.page
        if not self.s.entry:
            return
        try:
            draft = p.settings()
        except ValueError:
            draft = {}
        self.box.clear()
        targets = self.targets()
        active = self.key(self.cfg) if self.cfg and p.result is not None else None
        records = {self.key(r['settings']):r for r in self.records()}
        self.options = []
        self.all.setText(f'拟合全部（{len(targets)} 条）')
        self.all.setEnabled(bool(targets) and not self.s._busy)
        self.queue.setEnabled(bool(records))
        self.csv.setEnabled(bool(records))
        options = [(dict(draft, **{self.coord:x}),False) for x in targets]
        keys = {self.key(c) for c,_ in options}
        options.extend((r['settings'],True) for k,r in records.items() if k not in keys)
        for cfg,other in options:
            key = self.key(cfg)
            rec = records.get(key)
            status = '未拟合'
            if rec:
                status = '有警告' if rec.get('warnings') else '已拟合'
                if dict(draft, **{self.coord:cfg[self.coord]}) != rec['settings']:
                    status = '参数已修改'
            failure = self.failed.get((id(self.s.entry),key))
            if failure:
                status = '失败，保留上次结果' if rec else '失败'
            unit = cfg.get('wl_unit','') if self.mode == 'fit' else 'ps'
            text = f"{cfg[self.coord]:.7g} {unit} · {status}"
            self.box.addItem(('其他已保存 · ' if other else '') + text)
            i = len(self.options)
            self.options.append((cfg,rec,other))
            if other:
                self.box.setItemData(i, QColor('#717984'), Qt.ForegroundRole)
            if failure:
                self.box.setItemData(i,failure,Qt.ToolTipRole)
            if key == active or (not active and draft.get(self.coord)==cfg[self.coord]):
                self.box.setCurrentIndex(i)
        if active is None and not any(c.get(self.coord)==draft.get(self.coord) for c,_,_ in self.options):
            self.box.setCurrentIndex(-1)
        self.box.setPlaceholderText('手动输入')
        self.box.setToolTip('切换查看各条曲线的结果。右键可删除其他已保存结果。')
        self.note.setText('参数已修改，当前显示上次拟合结果')
        self.note.setVisible(bool(active and draft != self.cfg))

    def menu(self,pos):
        idx = self.box.currentIndex()
        if idx < 0 or not self.options[idx][2]:
            return
        cfg,rec,_ = self.options[idx]
        menu = QMenu(self.box)
        delete = menu.addAction('删除此保存结果')
        if menu.exec(self.box.mapToGlobal(pos)) != delete:
            return
        if QMessageBox.question(self.box,'删除结果','删除此曲线的拟合记录？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No) != QMessageBox.Yes:
            return
        e = self.s.entry
        rows = self.s.history(e,self.mode)
        rows.remove(rec)
        e.analysis['fits' if self.mode=='fit' else 'peak_fits'] = rows
        if rows:
            e.analysis[self.mode] = rows[-1]
        else:
            e.analysis.pop(self.mode,None)
        self.cache.pop(self.s.data_key(e,cfg),None)
        if self.mode == 'fit':
            self.s.fits.pop(id(e),None)
        self.s.dirty = True
        self.clear()
        self.refresh()

    def clear(self):
        self.cfg = None
        p = self.page
        p.result = None
        if self.mode == 'fit':
            self.s.fits.pop(id(self.s.entry),None)
            p.result_key = None
            p._fill_table(None)
            p.draw()
        else:
            p.edited()

    def select(self,index):
        if index < 0:
            return
        cfg,rec,_ = self.options[index]
        p = self.page
        box = p.center_wl if self.mode == 'fit' else p.delay
        box.setText(str(cfg[self.coord]))
        if not rec:
            self.clear()
            return
        cfg = rec['settings']
        key = self.s.data_key(self.s.entry,cfg)
        if key in self.cache:
            self.display(cfg,self.cache[key])
        else:
            self.compute([cfg], restore=True)

    def display(self,cfg,r):
        p, e = self.page,self.s.entry
        self.cfg = cfg
        key = self.s.data_key(e,cfg)
        self.cache[key] = r
        if self.mode == 'fit':
            p.result_key = (self.s.data_key(e),key)
            p.result, p._expired = r,False
            self.s.fits[id(e)] = (cfg,r,p.result_key)
            p._fill_table(r)
            p.draw()
        else:
            p.show_result(cfg,r,key)
        self.refresh()

    def batch(self):
        try:
            cfg = self.page.settings()
        except ValueError as exc:
            self.s.message.emit(str(exc))
            return
        self.compute([dict(cfg, **{self.coord:x}) for x in self.targets()])

    def compute(self, configs, restore=False):
        if not configs or self.s._busy:
            return
        s, e = self.s,self.s.entry
        ds = s.fit_dataset(configs[0].get('skip_svd',True))
        jobs = [(c,s.data_key(e,c)) for c in configs]
        run = s.run_fit if self.mode == 'fit' else s.run_peaks
        def work():
            out = []
            for cfg,key in jobs:
                try:
                    out.append((cfg,key,run(ds,cfg),None))
                except Exception as exc:
                    out.append((cfg,key,None,str(exc)))
            return out
        def done(rows):
            self.all.setEnabled(True)
            self.page.go.setEnabled(True)
            if not any(x is e for x in s.entries) or any(s.data_key(e,c)!=key for c,key in jobs):
                s.message.emit('数据已改变，请重新拟合')
                return
            good = []
            for cfg,key,r,error in rows:
                idx = (id(e), self.key(cfg))
                if r is None:
                    self.failed[idx] = error
                    continue
                self.failed.pop(idx,None)
                if not restore:
                    if self.mode == 'fit':
                        s.record_fit(e,cfg,r,(s.data_key(e),key))
                    else:
                        s.record_peaks(cfg,r,e)
                self.cache[key] = r
                good.append((cfg,r))
            displayed = self.page._entry_seen if self.mode == 'fit' else self.page.entry
            if s.entry is not e or displayed is not e:
                s.message.emit(f'{s.name_of(e)} · 成功 {len(good)} / {len(rows)} 条')
                return
            if good:
                box = self.page.center_wl if self.mode == 'fit' else self.page.delay
                try:
                    selected = float(box.text())
                except ValueError:
                    selected = None
                cfg,r = next(((c,v) for c,v in good if c[self.coord] == selected),good[-1])
                self.display(cfg,r)
            self.refresh()
            s.message.emit(f'成功 {len(good)} / {len(rows)} 条，失败项可悬停查看原因')
        self.page.go.setEnabled(False)
        self.all.setEnabled(False)
        s.run_async('逐条拟合',work,done)

    def add_all(self):
        records = self.records()
        if not records:
            self.s.message.emit('数据已改变，请重新拟合')
            return
        for rec in records:
            cfg = rec['settings']
            unit = cfg['wl_unit'] if self.mode=='fit' else 'ps'
            self.s.add_figure(self.mode,cfg,f"拟合 · {cfg[self.coord]:g} {unit}")

    def export(self):
        path,_ = QFileDialog.getSaveFileName(self.box,'导出全部','fits.csv','CSV (*.csv)')
        if not path:
            return
        rows = self.records()
        if not rows:
            self.s.message.emit('数据已改变，请重新拟合')
            return
        names = list(dict.fromkeys(k for r in rows for k in r['values']))
        try:
            with open(path,'w',encoding='utf-8-sig',newline='') as f:
                out = csv.writer(f)
                out.writerow([self.coord,'单位','半宽','实际延时 (ps)',*names,*[k+'_SE' for k in names],'拟合设置','警告'])
                for r in rows:
                    cfg = r['settings']
                    out.writerow([cfg[self.coord],cfg['wl_unit'] if self.mode=='fit' else 'ps',
                                  cfg.get('half_width',cfg.get('rel_width')),r.get('actual_delay'),
                                  *[r['values'].get(k) for k in names],*[(r.get('stderr') or {}).get(k) for k in names],
                                  json.dumps(cfg,ensure_ascii=False),'；'.join(r.get('warnings',[]))])
        except OSError as exc:
            self.s.message.emit(str(exc))
