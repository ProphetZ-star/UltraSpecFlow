"""Transactional metadata editor shared by the queue and imported project."""
from pathlib import Path
import json

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QAbstractItemView, QPushButton, QComboBox, QDialog, QInputDialog, QLineEdit,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)
from ..session import (AXES, FIELDS, UNITS, DEFAULT_PATTERN, convert, display, parse_name,
                           point, suggested)
from ..widgets import checkbox, button, hbox, label, sec, set_kind

CHOICES = [('auto', '自动推荐'), ('', '不分系列')] + [(a, v[1] + '系列') for a, v in AXES.items()]


def filename_prefs():
    return QSettings('UltraSpecFlow', 'FilenameTemplates')


def migrate_filename_prefs(old=None, current=None):
    if old is None:
        old = QSettings('TR Studio', 'FilenameTemplates')
    if current is None:
        current = filename_prefs()
    if current.value('legacy_imported', False, type=bool):
        return
    for key in old.allKeys():
        if not current.contains(key):
            current.setValue(key, old.value(key))
        elif key == 'patterns':
            try:
                legacy = json.loads(old.value(key))
                existing = json.loads(current.value(key))
            except (TypeError, ValueError):
                continue
            if isinstance(legacy, dict) and isinstance(existing, dict):
                current.setValue(key, json.dumps({**legacy, **existing}, ensure_ascii=False))
    if old.allKeys():
        current.setValue('legacy_imported', True)
        current.sync()


def bare_mode():
    return 'fluence' if filename_prefs().value('bare_uj') == 'fluence' else 'energy'


def field_label(k):
    return FIELDS[k] + (f' ({UNITS[k]})' if UNITS.get(k) else '')


def resolve(rows, choice):
    auto = suggested([(r['kind'], r['meta']) for r in rows])
    out = []
    for r, prediction in zip(rows, auto):
        axis = r.get('axis', '') if choice == 'keep' else choice
        if axis == 'auto':
            axis = prediction
        out.append(axis if point(r['meta'], axis) not in (None, '') else '')
    return out


def show_recommendation(combo, axes):
    """Keep automatic mode selected by key even as its visible result changes."""
    titles = [AXES[a][1] + '系列' if a else '不分系列' for a in dict.fromkeys(axes)]
    summary = '、'.join(titles)
    if len(titles) > 2:
        summary = f'{len(titles)} 种结果（逐文件查看）'
    index = combo.findData('auto')
    combo.setItemText(index, '自动推荐' + ('：' + summary if summary else ''))
    details = '，'.join(f'{name} {axes.count(a)} 份' for a, name in zip(dict.fromkeys(axes), titles))
    combo.setItemData(index, details, Qt.ToolTipRole)
    combo.setToolTip(details if combo.currentData() == 'auto' else combo.currentText())


class MetadataDialog(QDialog):
    def __init__(self, parent, rows, choice='auto'):
        super().__init__(parent)
        self.setWindowTitle('文件名与实验条件')
        self.resize(1120, 570)
        self.rows = [dict(r, meta=dict(r['meta']), notes=list(r.get('notes', [])),
                          manual=set(r.get('manual', ()))) for r in rows]
        for r in self.rows:
            r['candidates'] = []
            if r.get('automatic', True):
                parse_name(r['path'], candidates=r['candidates'])
        self.prefs = filename_prefs()
        try:
            self.patterns = json.loads(self.prefs.value('patterns', '{}'))
            if not isinstance(self.patterns, dict):
                self.patterns = {}
        except (ValueError, TypeError):
            self.patterns = {}
        outer = QVBoxLayout(self)
        self.names = QComboBox()
        self.names.addItem('自动识别', '')
        self.names.addItem('命名示例', DEFAULT_PATTERN)
        for name, pattern in self.patterns.items():
            self.names.addItem(name, pattern)
        self.pattern = QLineEdit()
        self.pattern.setPlaceholderText('留空按单位识别，或选择命名示例后编辑')
        self.pattern.setToolTip('可用字段：' + ' '.join('{' + n + '}' for n in FIELDS.values()))
        self.names.currentIndexChanged.connect(lambda: self.pattern.setText(self.names.currentData()))
        outer.addWidget(hbox(sec('命名模板'), self.names, self.pattern,
                             button('保存模板…', '', self.save_pattern),
                             button('重新识别选中行', '', self.parse)))
        reading = '通量' if bare_mode() == 'fluence' else '脉冲能量'
        outer.addWidget(label('双击改单项，按 Ctrl 或 Shift 多选。重新识别将替换选中行的实验条件，取消可放弃本次修改。'
                              f'  未标面积的 µJ 按{reading}读取，可在导入设置中修改。', 'quiet', wrap=True))
        self.confirm_nm = button('将选中行的候选填为激发波长', '', self.accept_nm)
        self.confirm_nm.setToolTip('仅填写有一个候选、且激发波长为空的行。多个候选请双击激发波长列填写。')
        self.nm_line = hbox(self.confirm_nm, label('仅补空，有多个候选时请手填。', 'quiet'), None)
        outer.addWidget(self.nm_line)
        self.table = QTableWidget(len(rows), len(FIELDS)+3)
        self.table.setHorizontalHeaderLabels(['文件', '分组预览', '核对提示', *map(field_label, FIELDS)])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setColumnWidth(0, 218)
        self.table.setColumnWidth(1, 86)
        self.table.setColumnWidth(2, 170)
        self.table.setColumnWidth(3, 125)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.compact = checkbox('仅显示常用和已填写的列', True)
        self.compact.toggled.connect(self.preview)
        outer.addWidget(self.compact)
        outer.addWidget(self.table, 1)
        self.field = QComboBox()
        for k in FIELDS:
            self.field.addItem(field_label(k), k)
        self.value = QLineEdit()
        self.value.setPlaceholderText('空值可清除')
        self.value.setMaximumWidth(145)
        self.choice = QComboBox()
        if choice == 'keep':
            self.choice.addItem('保留各自分组', 'keep')
        for k, text in CHOICES:
            self.choice.addItem(text, k)
        self.choice.setCurrentIndex(self.choice.findData(choice))
        self.choice.currentIndexChanged.connect(self.preview)
        outer.addWidget(hbox(self.field, self.value, button('填写选中行', '', self.apply_selection),
                             None, label('系列变量'), self.choice))
        self.note = label('', 'warn', wrap=True)
        footer = hbox(self.note, button('取消', '', self.reject), button('确认', 'primary', self.accept))
        footer.layout().setStretch(0, 1)
        outer.addWidget(footer)
        self.table.itemChanged.connect(self.edited)
        for i in range(len(rows)):
            self.render(i)
        self.preview()
        self.table.selectAll()
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)

    def selected(self):
        return [r.row() for r in self.table.selectionModel().selectedRows()]

    def render(self, i):
        self.table.blockSignals(True)
        r = self.rows[i]
        vals = [Path(r['path']).name, '', self.hint(r), *(display(r['meta'].get(k)) for k in FIELDS)]
        for col, value in enumerate(vals):
            item = QTableWidgetItem(value)
            item.setToolTip(r['path'] if col == 0 else value)
            if col < 3:
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, col, item)
        self.table.blockSignals(False)

    @staticmethod
    def hint(row):
        notes = [msg for msg in row['notes'] if not msg.startswith('候选 ')]
        if row['candidates']:
            notes.insert(0, '候选 ' + ' / '.join(map(display, row['candidates'])) + ' nm')
        return ' · '.join(notes)

    def accept_nm(self):
        changed = 0
        for i in self.selected():
            row = self.rows[i]
            if len(row['candidates']) == 1 and not row['meta'].get('excitation_nm'):
                self.set_value(i, 'excitation_nm', row['candidates'][0])
                changed += 1
        self.preview()
        self.note.setText(f'已填入 {changed} 行。已有值及多个候选的行保持不变。')

    def preview(self):
        self.nm_line.setVisible(any(r['candidates'] for r in self.rows))
        self.table.setColumnHidden(2, not any(self.hint(r) for r in self.rows))
        for col, key in enumerate(FIELDS, 3):
            common = key in ('sample', 'temperature_K', 'power_mW', 'polarization', 'excitation_nm')
            filled = any(r['meta'].get(key) not in ('', None) for r in self.rows)
            self.table.setColumnHidden(col, self.compact.isChecked() and not common and not filled)
        show_recommendation(self.choice, resolve(self.rows, "auto"))
        self.axes = resolve(self.rows, self.choice.currentData())
        self.table.blockSignals(True)
        for i, a in enumerate(self.axes):
            item = self.table.item(i, 1)
            item.setText(AXES[a][1] + '系列' if a else '未分组')
        self.table.blockSignals(False)
        n = len(self.axes)
        count = self.axes.count('')
        note = f'{n} 份数据，{count} 份未分组。'
        if count:
            note += '请补齐条件或选择系列变量。'
        if any(r['notes'] for r in self.rows):
            note += '鼠标悬停可查看完整核对提示。'
        self.note.setText(note)
        set_kind(self.note, 'warn' if count else 'quiet')

    def set_value(self, i, key, value, *, edited=True):
        if edited:
            self.rows[i]['manual'].add(key)
        meta = self.rows[i]['meta']
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
        self.table.blockSignals(True)
        item = self.table.item(i, list(FIELDS).index(key)+3)
        item.setText(display(value))
        item.setToolTip(display(value))
        self.table.blockSignals(False)

    def edited(self, item):
        i, k = item.row(), list(FIELDS)[item.column()-3]
        try:
            self.set_value(i, k, convert(k, item.text()))
        except ValueError as exc:
            self.set_value(i, k, self.rows[i]['meta'].get(k), edited=False)
            self.note.setText(str(exc) + '，已恢复原值'); set_kind(self.note, 'warn')
            return
        self.preview()

    def apply_selection(self):
        k = self.field.currentData()
        try:
            value = convert(k, self.value.text())
        except ValueError as exc:
            self.note.setText(str(exc)); set_kind(self.note, 'warn')
            return
        if not self.selected():
            self.note.setText('请先选中行')
            return
        for i in self.selected():
            self.set_value(i, k, value)
        self.table.scrollToItem(self.table.item(i, list(FIELDS).index(k)+3))
        self.preview()

    def parse(self):
        selected = self.selected()
        if not selected:
            self.note.setText('请先选中行')
            return
        for i in selected:
            r = self.rows[i]
            try:
                pattern = self.pattern.text().strip()
                candidates = []
                meta, notes = parse_name(r['path'], pattern, bare_uj=bare_mode(), candidates=candidates)
                r['candidates'] = candidates
                r.update(automatic=not pattern, manual=set())
                r.update(meta={**{k:v for k,v in r['meta'].items() if k not in FIELDS}, **meta}, notes=notes)
            except ValueError as exc:
                r['notes'] = [str(exc) + '，保留原值']
            self.render(i)
        self.preview()

    def save_pattern(self):
        pattern = self.pattern.text().strip()
        if not pattern:
            self.note.setText('请先填写命名模板')
            return
        try:
            parse_name(self.rows[self.selected()[0] if self.selected() else 0]['path'], pattern)
        except ValueError as exc:
            self.note.setText(str(exc) + '，请先选中符合模板的样本')
            return
        name, ok = QInputDialog.getText(self, '保存到本机', '模板名')
        if ok and name.strip():
            name = name.strip()
            if self.names.findText(name) >= 0:
                self.note.setText('模板名已使用，请换一个名称')
                return
            self.patterns[name] = pattern
            self.prefs.setValue('patterns', json.dumps(self.patterns, ensure_ascii=False))
            self.names.addItem(name, pattern)
            self.names.setCurrentIndex(self.names.count()-1)
