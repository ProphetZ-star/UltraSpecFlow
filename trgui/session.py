"""The state behind the window: the project, the dataset in view, and cached results.

Everything the pages show is derived here from the project (raw files + import options + recipes), so a page never
holds data of its own that could go stale. Edits to a recipe go through set_params / set_enabled / add_step with a
scope: 'template' changes the template every dataset following it uses, 'one' stores an override on the current
dataset only (its own recipe when it follows no template).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from functools import wraps
from threading import Event
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from trcore import export
from trcore.series import (AXES, FIELDS, UNITS, DEFAULT_PATTERN, axis_text, batch_group, convert, display,
                           group_entries, group_key, group_names, group_title, kind_key, parse_name, point,
                           suggested)
from trcore.peaks import fit_peaks
from trcore.slices import spectrum
from trcore.fit import fit_rounds
from trcore.globalfit import global_fit
from trcore.io import load
from trcore.io.matrix import read_irf, matrix_units
from trcore.io.kerr_h5 import kerr_units
from trcore.project import Project, Entry
from trcore.slices import window_mask
from trcore.steps import Recipe, STEPS

def source_units(path, importer, orientation, time, spectral):
    if importer == 'kerr_h5':
        return kerr_units(path)
    return matrix_units(path, orientation, time, spectral)


DEFAULT_TEMPLATES = {
    # despike after the round selection: it compares only the rounds in use, so a dropped round is not patched
    'TA-默认': (Recipe(name='TA-默认').add('select_rounds', min_correlation=0.9).add('despike')
              .add('subtract_pre_t0', t_max=-0.5)),
    'Kerr-默认': (Recipe(name='Kerr-默认').add('fix_bad_pixels').add('subtract_recorded_background', source='auto')
                .add('apply_response')
                .add('select_rounds', min_correlation=0.95).add('despike')
                .add('round_average', weighting='frames', saturation='window')),   # Kerr Studio's rules
    'TRPL-默认': (Recipe(name='TRPL-默认').add('select_rounds', min_correlation=0.95).add('despike')
                .add('subtract_baseline', percentile=5.0)),
}
WHAT_TITLES = {'peaks': '光谱峰拟合', 'map': '二维图', 'kinetics': '动力学', 'spectra': '多延时光谱', 'fit': '拟合', 'components': '成分谱'}


def _stat(path) -> list:
    """[size, mtime] of a file, or None: cheap evidence that a file changed on disk."""
    try:
        st = Path(path).stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _files_in(obj) -> list[str]:
    """Paths given as 'file' / 'irf_file' parameters anywhere in a recipe or settings."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('file', 'irf_file') and isinstance(v, str) and v:
                out.append(v)
            else:
                out += _files_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _files_in(v)
    return out


def _plain(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))


EMPTY_REASONS = {'not acquired': '未采集', 'no valid frames after filtering': '筛选后无有效信号'}


def quality_table(ds):
    from html import escape
    quality = ds.meta.get('import_quality')
    if not quality or not quality.get('rounds'):
        return '逐帧质量信息：不适用'
    rows = ['<table cellpadding="3"><tr><th>轮次</th><th>有效/计划</th><th>剔除（温度/位移/全饱和）</th><th>缺失延时 (ps)</th></tr>']
    for info in quality['rounds']:
        missing = info['missing_delays_ps']
        gaps = '未知' if missing is None else ', '.join(f'{v:g}' for v in missing) or '无'
        planned = info['planned'] if info['planned'] is not None else '未知'
        reason = EMPTY_REASONS.get(info['empty_reason'], info['empty_reason'])
        rows.append(f"<tr><td>{info['round']+1}</td><td>{info['valid']}/{planned} {reason}</td>"
                    f"<td>{info['temperature']}/{info['position']}/{info['fully_saturated']}</td><td>{gaps}</td></tr>")
    intervals = quality.get('response_ranges')
    coverage = '无记录' if intervals is None else ', '.join(f'{a:g}–{b:g}' for a,b in intervals) or '无有效区间'
    return ''.join(rows) + '</table>响应覆盖 (nm) · ' + escape(coverage)


def recipe_dict(recipe: Recipe) -> dict:
    return json.loads(recipe.to_json())


def default_template_for(importer: str, kind: str) -> str:
    if importer == 'kerr_h5':
        return 'Kerr-默认'
    return 'TA-默认' if kind == 'TA' else 'TRPL-默认'


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.signals = fn, _Signals()

    def run(self):
        try:
            result = self.fn()
        except Exception as exc:   # reported in the window, never raised in the thread
            detail = ''.join(traceback.format_exception_only(type(exc), exc)).strip()
            self.signals.failed.emit(detail)
            return
        self.signals.done.emit(result)


def recipe_edit(method):
    @wraps(method)
    def record(session, *args, **kwargs):
        entry = session.entry
        before = session._recipe_state(entry)
        result = method(session, *args, **kwargs)
        after = session._recipe_state(entry)
        if before != after:
            session._undo.append((entry, before, after))
            session._redo.clear()
            session.historyChanged.emit()
        return result
    return record


class Session(QObject):
    historyChanged = Signal()
    entriesChanged = Signal()          # datasets added, removed or renamed
    currentChanged = Signal()          # another dataset is in view
    recipeChanged = Signal()           # the recipe of the dataset in view changed (or its import options)
    pinsChanged = Signal()
    figuresChanged = Signal()
    seriesProgress = Signal(int)
    busyChanged = Signal(str)          # '' when idle
    message = Signal(str)              # one line for the status bar
    scopeChanged = Signal()

    def __init__(self, raw_cache_bytes=1 << 30):
        super().__init__()
        self.raw_cache_bytes = raw_cache_bytes
        self.project = Project(templates={k: recipe_dict(v) for k, v in DEFAULT_TEMPLATES.items()})
        self.index = -1
        self.scope = 'template'
        self._undo, self._redo = [], []
        self.dirty = False
        self._raw: OrderedDict = OrderedDict()
        self._proc: OrderedDict = OrderedDict()
        self.fits: dict = {}           # id(entry) -> (settings, FitResult)
        self.globals: dict = {}        # id(entry) -> (settings, GlobalResult)
        self.empty_groups: list = []   # 系列名 of series made in the sidebar that hold no data yet (not saved)
        self._pending_selection = None
        self.pending_index = None      # the dataset being read in the background after a click in the sidebar
        self._reset_cursor()
        self._pool = QThreadPool.globalInstance()
        self._tasks = set()
        self._busy = 0
        self.confirm_leave = lambda: True

    # ---- datasets -------------------------------------------------------------------------------------------
    @property
    def is_busy(self) -> bool:
        return self._busy > 0

    @property
    def entries(self) -> list[Entry]:
        return self.project.entries

    @property
    def entry(self) -> Entry | None:
        return self.entries[self.index] if 0 <= self.index < len(self.entries) else None

    def name_of(self, entry: Entry) -> str:
        return entry.meta.get('name') or Path(entry.source).stem

    def _cancel_selection(self):
        if self._pending_selection is not None:
            self._pending_selection.set()
            self._pending_selection = None
        self.pending_index = None

    def _reset_cursor(self):
        self._cancel_selection()
        self.cursor = (None, None)
        self.cursor_shown = False
        self.fit_center = None

    def set_current(self, index: int):
        if index != self.index:
            if not self.confirm_leave():
                return
            self._reset_cursor()
            self.index = index
            self.currentChanged.emit()

    def request_current(self, index):
        # Keep displaying the old entry until the new selection is ready.
        self._cancel_selection()
        if index == self.index:
            return
        entry = self.entries[index]
        key = self._processed_key(entry)
        raw_key = self._raw_key(entry)
        if key in self._proc and raw_key in self._raw:
            self.set_current(index)
            return
        token = self._pending_selection = Event()
        self.pending_index = index
        raw = self._raw.get(raw_key)
        processed = self._proc.get(key)
        path = entry.path(self.project.base)
        options = copy.deepcopy(entry.import_options)
        importer, name = entry.importer, self.name_of(entry)
        meta = {k: v for k, v in entry.meta.items() if v not in (None, '')}
        plan = self._plan(entry)
        budget = self.raw_cache_bytes
        cache = OrderedDict()

        def work():
            data = raw if raw is not None else self.read_source(path, importer, options, token)
            result = processed
            if result is None:
                view = data.with_(meta={**data.meta, **meta}, name=name)
                result = Session._evaluate(plan, cache, lambda: view,
                                           lambda k, d: Session._store_result(cache, k, d, budget), token)
                _ = result.z
            return data, result

        def finish(pair=None, error=None):
            if self._pending_selection is not token:
                return
            self._pending_selection = None
            self.pending_index = None
            if error or index >= len(self.entries) or self.entries[index] is not entry or key != self._processed_key(entry):
                self.message.emit(error or '数据已改变，请重新选择')
                self.entriesChanged.emit()
                return
            data, result = pair
            self.cache_raw(raw_key, data)
            for prefix, ds in cache.items():
                self.cache_processed(prefix, ds)
            self.cache_processed(key, result)
            self.set_current(index)
            if self.index != index:
                self.entriesChanged.emit()      # the switch was declined: drop the 载入中 mark

        self.run_async('读取并处理 ' + name, work, finish, lambda msg: finish(error=msg), report_failure=False)

    def _raw_key(self, entry):
        path = entry.path(self.project.base)
        return (str(path), str(_stat(path)), entry.importer,
                json.dumps(entry.import_options, sort_keys=True, ensure_ascii=False))

    def raw(self, entry: Entry | None = None):
        entry = entry or self.entry
        if entry is None:
            return None
        path = entry.path(self.project.base)
        # the file's size and time are in the key, so a file replaced on disk is read again
        key = self._raw_key(entry)
        if key in self._raw:
            ds = self._raw[key]
            self._raw.move_to_end(key)
        else:
            ds = self.read_source(path, entry.importer, entry.import_options)
            self.cache_raw(key, ds)
        meta = {k: v for k, v in entry.meta.items() if v not in (None, '')}
        return ds.with_(meta={**ds.meta, **meta}, name=self.name_of(entry))

    @staticmethod
    def read_source(path, importer, options, cancel=None):
        stamp = _stat(path)
        ds = load(path, importer, cancel=cancel, **options)
        if stamp != _stat(path):
            raise ValueError('读取期间文件发生变化，请重新读取')
        return ds.with_(meta={**ds.meta, 'source_stat_at_read': stamp})

    @staticmethod
    def _bytes(data):
        arrays = [data.t, data.wl, data.data, data.round_used, *data.aux.values(), vars(data).get('z')]
        return sum(getattr(v, 'nbytes', 0) for v in arrays)

    def cache_raw(self, key, ds):
        self._raw[key] = ds
        self._raw.move_to_end(key)
        total = sum(self._bytes(item) for item in self._raw.values())
        while total > max(0, self.raw_cache_bytes) and self._raw:
            total -= self._bytes(self._raw.popitem(last=False)[1])

    def accept_import(self, entry, ds, importer, options):
        stamp = _stat(entry.path(self.project.base))
        if stamp is None or ds.meta.get('source_stat_at_read', stamp) != stamp:
            raise ValueError('读取后源文件已改变或移除，请重新导入')
        entry.importer, entry.import_options = importer, dict(options)
        entry.sha256 = ds.meta['source_sha256']
        path = entry.path(self.project.base)
        key = (str(path), str(stamp), importer, json.dumps(options, sort_keys=True, ensure_ascii=False))
        self.cache_raw(key, ds)
        self.dirty = True

    def recipe(self, entry: Entry | None = None) -> Recipe:
        entry = entry or self.entry
        return entry.effective_recipe(self.project.templates)

    def _plan(self, entry, upto=None, skip=()):
        # Only actual operations belong in the key. A change to a later
        # operation must not invalidate earlier intermediates.
        steps = [e for e in self.recipe(entry).ordered()[:upto]
                 if e.get('enabled', True) and e['step'] not in skip]
        base = (id(entry), self._raw_key(entry), self.name_of(entry),
                json.dumps(entry.meta, sort_keys=True, ensure_ascii=False, default=str))
        parts = []
        for step in steps:
            obj = _plain(step)
            parts.append(json.dumps([obj, [_stat(f) for f in _files_in(obj)]], sort_keys=True))
        return copy.deepcopy(steps), (base, tuple(parts))

    def _processed_key(self, entry, upto=None, skip=()):
        return self._plan(entry, upto, skip)[1]

    @staticmethod
    def _evaluate(plan, cache, get_raw, store, cancel):
        steps, (base, parts) = plan
        if (base, parts) in cache:
            cache.move_to_end((base, parts))
            return cache[base, parts]
        for start in range(len(parts)-1, 0, -1):
            key = base, parts[:start]
            if key in cache:
                ds = cache[key]
                cache.move_to_end(key)
                break
        else:
            start = 0
            ds = get_raw()
            if not steps:
                ds = Recipe().apply(ds, cancel=cancel)
                store((base, parts), ds)
        for i in range(start, len(steps)):
            ds = Recipe([steps[i]]).apply(ds, cancel=cancel)
            store((base, parts[:i+1]), ds)
        return ds

    def processed(self, upto: int | None = None, skip=(), entry: Entry | None = None, *, cancel=None):
        entry = entry or self.entry
        if entry is None:
            return None
        plan = self._plan(entry, upto, skip)
        return self._evaluate(plan, self._proc, lambda: self.raw(entry), self.cache_processed, cancel)

    @classmethod
    def _store_result(cls, cache, key, ds, budget):
        cache[key] = ds
        cache.move_to_end(key)
        # Steps such as round selection share the input matrix. Count each
        # allocation once, including views retaining their parent matrix.
        seen = set()
        total = 0
        for rank, k in enumerate(reversed(list(cache))):
            item = cache[k]
            for arr in (item.t, item.wl, item.data, item.round_used, *item.aux.values(), vars(item).get('z')):
                while isinstance(getattr(arr, 'base', None), np.ndarray):
                    arr = arr.base
                if id(arr) not in seen:
                    total += getattr(arr, 'nbytes', 0)
                    seen.add(id(arr))
            if k != key and (total > budget or rank >= 24):
                del cache[k]

    def cache_processed(self, key, ds):
        self._store_result(self._proc, key, ds, self.raw_cache_bytes)

    def cached_view(self, upto=None, skip=()):
        return self._proc.get(self._processed_key(self.entry, upto, skip)) if self.entry else None

    def large_input(self):
        entry = self.entry
        if entry is None:
            return False
        raw = self._raw.get(self._raw_key(entry))
        if raw is not None:
            return raw.data.nbytes >= (8 << 20)
        # A large source may no longer fit in the raw LRU.
        stamp = _stat(entry.path(self.project.base))
        return bool(stamp and (stamp[0] >= (8 << 20) or entry.importer == 'kerr_h5'))

    def prepare_views(self, requests, token, done, failed):
        """Freeze only relevant prefixes on the GUI thread. Publish on success in the same context."""
        entry = self.entry
        plans = [self._plan(entry, upto, skip) for upto, skip in requests]
        raw_key = self._raw_key(entry)
        source = self._raw.get(raw_key)
        path, importer = entry.path(self.project.base), entry.importer
        options, name = copy.deepcopy(entry.import_options), self.name_of(entry)
        meta = copy.deepcopy({k: v for k, v in entry.meta.items() if v not in (None, '')})
        budget = self.raw_cache_bytes
        cache = OrderedDict()
        for _, (base, parts) in plans:
            for n in range(len(parts), -1, -1):
                key = base, parts[:n]
                if key in self._proc:
                    cache[key] = self._proc[key]
                    break

        def store(key, ds):
            Session._store_result(cache, key, ds, budget)

        def get_raw():
            nonlocal source
            if source is None:
                source = Session.read_source(path, importer, options, token)
            return source.with_(meta={**source.meta, **meta}, name=name)

        def work():
            results = []
            for plan in plans:
                if token.is_set():
                    raise InterruptedError()
                ds = Session._evaluate(plan, cache, get_raw, store, token)
                _ = ds.z
                results.append(ds)
            return results

        def finish(results=None, error=None):
            if token.is_set():
                return
            if entry is not self.entry or any(plan[1] != self._processed_key(entry, *req)
                                              for plan, req in zip(plans, requests)):
                failed('输入已变化，请重新选择')
                return
            if error is not None:
                failed(error)
                return
            if source is not None:
                self.cache_raw(raw_key, source)
            for key, ds in cache.items():
                self.cache_processed(key, ds)
            done(results)

        self.run_async('正在处理数据', work, finish, lambda msg: finish(error=msg), report_failure=False)

    def data_key(self, entry: Entry, extra=None) -> str:
        """Changes when anything that feeds the entry's data changes (for 'needs regenerating'): the source file
        and every file the recipe reads (their size and time on disk), import options, recipe, metadata, and
        `extra` (e.g. a figure's own settings, whose IRF file counts too)."""
        recipe = self.recipe(entry).to_json()
        files = [str(entry.path(self.project.base))] + _files_in(json.loads(recipe)) + _files_in(extra or {})
        text = json.dumps([entry.source, entry.importer, entry.import_options, recipe, entry.meta,
                           [(f, _stat(f)) for f in files], extra], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]

    def add_entry(self, source, importer, import_options, template, meta, series='', series_value=None, loaded=None) -> Entry:
        if loaded is None:
            entry = self.project.add(source, importer=importer, **import_options)
        else:
            entry = Entry(source=str(Path(source).resolve()), importer=importer)
            self.accept_import(entry, loaded, importer, import_options)
            self.entries.append(entry)
        entry.template = template or ''
        entry.meta = {k: v for k, v in meta.items() if v not in (None, '')}
        entry.series, entry.series_value = series, series_value
        self.dirty = True
        return entry

    def remove_entry(self, index: int):
        self.remove_entries([index])

    def remove_entries(self, indices):
        """Remove several entries at once; their figure jobs go too and the others are renumbered."""
        gone = sorted({int(i) for i in indices if 0 <= int(i) < len(self.entries)})
        if not gone:
            return
        current = self.entries[self.index] if 0 <= self.index < len(self.entries) else None
        for i in gone:
            entry = self.entries[i]
            self.fits.pop(id(entry), None); self.globals.pop(id(entry), None)
        keep = [i for i in range(len(self.entries)) if i not in set(gone)]
        new_index = {old: new for new, old in enumerate(keep)}
        self.entries[:] = [self.entries[i] for i in keep]
        self.project.figures = [f for f in self.project.figures if f.get('entry') not in set(gone)]
        for f in self.project.figures:
            if f.get('entry') in new_index:
                f['entry'] = new_index[f['entry']]
        if current is not None and any(e is current for e in self.entries):
            self.index = next(i for i, e in enumerate(self.entries) if e is current)
        else:
            self._reset_cursor()
            self.index = min(gone[0], len(self.entries) - 1)
        self.dirty = True
        self.entriesChanged.emit(); self.currentChanged.emit(); self.figuresChanged.emit()

    def set_import_options(self, options: dict):
        self.entry.import_options = options
        self.dirty = True
        self.recipeChanged.emit()

    # ---- recipe editing -------------------------------------------------------------------------------------
    def follows_template(self) -> bool:
        return bool(self.entry and self.entry.template)

    def template_users(self, name: str) -> int:
        return sum(1 for e in self.entries if e.template == name)

    @recipe_edit
    def set_scope(self, scope: str):
        if scope != self.scope:
            if not self.confirm_leave():
                return
            self.scope = scope
            self.scopeChanged.emit()

    def _recipe_state(self, entry):
        local = (entry.template, entry.recipe, entry.overrides) if entry else None
        return copy.deepcopy((self.scope, self.project.templates, local))

    def undo(self):
        self._restore_edit(self._undo, self._redo, False)

    def redo(self):
        self._restore_edit(self._redo, self._undo, True)

    def _restore_edit(self, source, target, forward):
        if not source:
            return
        entry, before, after = edit = source.pop()
        scope, templates, local = copy.deepcopy(after if forward else before)
        changed = {key for key, value in templates.items() if self.project.templates.get(key) != value}
        self.scope, self.project.templates = scope, templates
        present = any(e is entry for e in self.entries)
        if present:
            entry.template, entry.recipe, entry.overrides = local
        affected = sum(self.template_users(name) for name in changed)
        target.append(edit)
        self.dirty = True
        self.scopeChanged.emit()
        self.recipeChanged.emit()
        self.entriesChanged.emit()
        self.figuresChanged.emit()
        self.historyChanged.emit()
        self.message.emit(('已重做' if forward else '已撤销') + (f'模板修改，影响 {affected} 份数据' if changed else '处理链操作'))

    def _clear_history(self):
        self._undo.clear()
        self._redo.clear()
        self.historyChanged.emit()

    def _base(self) -> Recipe:
        """The recipe edits in 'template' scope go to: the template, or the dataset's own recipe."""
        e = self.entry
        raw = self.project.templates[e.template] if e.template else e.recipe
        return Recipe(entries=copy.deepcopy(raw.get('entries', [])), name=raw.get('name', ''))

    def _store_base(self, recipe: Recipe):
        e = self.entry
        if e.template:
            self.project.templates[e.template] = recipe_dict(recipe)
        else:
            e.recipe = recipe_dict(recipe)
        self._changed()

    def _changed(self):
        self.dirty = True
        self.recipeChanged.emit()

    def template_entry(self, step: str) -> dict | None:
        hit = [e for e in self._base().entries if e['step'] == step]
        return hit[0] if hit else None

    def step_values(self, step: str, which: str = 'effective') -> dict:
        """Parameter values with the step's defaults filled in: 'effective' (what runs) or 'template'."""
        if which == 'template':
            e = self.template_entry(step)
        else:
            hit = [e for e in self.recipe().entries if e['step'] == step]
            e = hit[0] if hit else None
        return {**STEPS[step].defaults, **((e or {}).get('params') or {})}

    def overridden(self, step: str) -> bool:
        return bool(self.entry and self.entry.template and step in self.entry.overrides)

    def override_count(self) -> int:
        return len(self.entry.overrides) if self.entry and self.entry.template else 0

    def _scope_is_one(self, scope):
        return (scope or self.scope) == 'one' and self.follows_template()

    @recipe_edit
    def set_params(self, step: str, params: dict, scope: str | None = None):
        if self._scope_is_one(scope):
            base = self.step_values(step, 'template')
            have = self.template_entry(step) is not None
            diff = {k: v for k, v in params.items() if not have or base.get(k) != v}
            change = {k: v for k, v in self.entry.overrides.get(step, {}).items() if k == 'enabled'}
            change.update(diff)
            if change:
                self.entry.overrides[step] = _plain(change)
            else:
                self.entry.overrides.pop(step, None)
            self._changed()
            return
        recipe = self._base()
        hit = [e for e in recipe.entries if e['step'] == step]
        if hit:
            hit[0]['params'] = _plain(params)
        else:
            recipe.add(step, **_plain(params))
        self._store_base(recipe)

    @recipe_edit
    def set_enabled(self, step: str, enabled: bool, scope: str | None = None):
        if self._scope_is_one(scope):
            te = self.template_entry(step)
            change = dict(self.entry.overrides.get(step, {}))
            if te is not None and bool(te.get('enabled', True)) == enabled:
                change.pop('enabled', None)
            else:
                change['enabled'] = enabled
            if change:
                self.entry.overrides[step] = change
            else:
                self.entry.overrides.pop(step, None)
            self._changed()
            return
        recipe = self._base()
        for e in recipe.entries:
            if e['step'] == step:
                e['enabled'] = enabled
        self._store_base(recipe)

    @recipe_edit
    def add_step(self, step: str, scope: str | None = None, **params):
        params = params or {k: v for k, v in STEPS[step].defaults.items()}
        if self._scope_is_one(scope):
            self.entry.overrides[step] = _plain({**params, 'enabled': True})
            self._changed()
            return
        recipe = self._base()
        recipe.add(step, **_plain(params))
        self._store_base(recipe)

    @recipe_edit
    def remove_step(self, step: str, scope: str | None = None):
        """'template' scope: out of the template (or own recipe), for every dataset following it; an override for
        it on this dataset goes too. 'one' scope on a dataset following a template: switched off for this dataset
        only (an override), the template keeps it."""
        if self._scope_is_one(scope):
            if self.template_entry(step) is None:
                self.entry.overrides.pop(step, None)
            else:
                self.entry.overrides[step] = {'enabled': False}
            self._changed()
            return
        if self.entry.template:
            self.entry.overrides.pop(step, None)
        recipe = self._base()
        recipe.entries = [e for e in recipe.entries if e['step'] != step]
        self._store_base(recipe)

    def remove_text(self) -> tuple[str, int]:
        """What removing a step does in the current scope, and how many datasets it changes."""
        e = self.entry
        if self._scope_is_one(None):
            return '对这份数据停用这一步（模板不变）', 1
        if e.template:
            n = self.template_users(e.template)
            return f'从模板“{e.template}”移除（影响 {n} 份数据）', n
        return '从处理链移除这一步', 1

    @recipe_edit
    def clear_override(self, step: str):
        if self.entry and self.entry.overrides.pop(step, None) is not None:
            self._changed()

    @recipe_edit
    def detach(self):
        """Stop following the template: its effective recipe becomes the dataset's own."""
        e = self.entry
        e.recipe = recipe_dict(self.recipe())
        e.template, e.overrides = '', {}
        self._changed(); self.entriesChanged.emit()

    def ordered_steps(self) -> list[dict]:
        return self.recipe().ordered() if self.entry else []

    # ---- pins -------------------------------------------------------------------------------------------------
    @staticmethod
    def convert_pin(value, unit, target):
        from trcore.steps import HC_EV_NM
        if unit == target:
            return value
        if unit in ('ps', 'ns') and target in ('ps', 'ns'):
            return value * (1000. if unit == 'ns' else .001)
        if value <= 0 or unit not in ('nm', 'eV', 'cm⁻¹') or target not in ('nm', 'eV', 'cm⁻¹'):
            return None
        nm = value if unit == 'nm' else (HC_EV_NM if unit == 'eV' else 1e7) / value
        return nm if target == 'nm' else (HC_EV_NM if target == 'eV' else 1e7) / nm

    @classmethod
    def spectral_window(cls, ds, center, half, unit):
        """Map both boundaries, not just the centre. Never clamp a missing band to an axis end."""
        if not unit:
            raise ValueError('旧任务缺少光谱单位，请按当前单位重新选择窗口并重新加入出图')
        if not math.isfinite(center) or not math.isfinite(half) or half < 0:
            raise ValueError('中心和半宽必须是有限数，半宽不能为负')
        target = ds.wl_unit
        mid = cls.convert_pin(center, unit, target)
        if mid is None or not ds.wl.min()-1e-10 <= mid <= ds.wl.max()+1e-10:
            raise ValueError(f'中心 {center:g} {unit} 超出当前光谱范围，请重新选择')
        if unit != target:
            edges = [cls.convert_pin(v, unit, target) for v in (center-half, center+half)]
            if any(v is None or not math.isfinite(v) for v in edges):
                raise ValueError('光谱窗口边界无法换算，请重新选择')
            if half == 0:
                # The nearest channel can differ in reciprocal coordinates. Resolve it in the source unit.
                pixel = min(ds.wl, key=lambda x: abs(cls.convert_pin(x, target, unit) - center))
                return float(pixel), 0.
            lo, hi = sorted(edges)
            center, half = (lo + hi) / 2, (hi - lo) / 2
        if half > 0 and not window_mask(ds, center, half).any():
            raise ValueError('光谱窗口内没有测量通道，请调整窗口，或将半宽设为 0 选最近通道')
        return center, half

    def legacy_spectral_params(self, entry, ds, params, *, spec=None):
        """Resolve pre-unit project fields against the original fingerprint, before adding wl_unit.

        Return a copy. Only a completed fit or a successfully built figure may adopt the unit.
        A figure has its own settings/history, independent of the last fit for this entry.
        """
        if params.get('wl_unit'):
            return params, ''
        if spec is None:
            stored = (entry.analysis or {}).get('fit') or {}
            unchanged = stored.get('data_key') == self.data_key(entry)
        else:
            unchanged = spec.get('generated_key') == self.figure_key(spec)
        unit = ds.wl_unit
        if unchanged:
            return dict(params, wl_unit=unit), ''
        if any(step['step'] == 'to_energy' and step.get('enabled', True)
               for step in self.recipe(entry).entries):
            raise ValueError('旧任务缺少光谱单位，请按当前单位重新选择窗口并重新加入出图')
        if 'center' in params:
            windows = [(params['center'], params['half_width'])]
        elif 'wavelengths' in params:
            windows = [(w, params.get('half_width', 2.)) for w in params['wavelengths']]
        else:
            windows = [(params['norm_at'], 0.)]
        detail = '、'.join(self.window_description(ds, c, h) for c, h in windows)
        return dict(params, wl_unit=unit), f'旧任务未记录单位，按 {unit} 解释：{detail}，请核对'

    @staticmethod
    def window_description(ds, center, half):
        count = int(window_mask(ds, center, half).sum()) or 1
        return f'{center:.8g} ± {half:.6g} {ds.wl_unit}（{count} 列）'

    @classmethod
    def fit_settings_for(cls, ds, settings):
        c, h = cls.spectral_window(ds, settings['center'], settings['half_width'], settings.get('wl_unit'))
        return dict(settings, center=c, half_width=h, wl_unit=ds.wl_unit)

    def pin_rows(self, axis):
        if not self.entry:
            return []
        ds = self.processed()
        grid, unit = (ds.wl, ds.wl_unit) if axis == 'wl' else (ds.t, ds.t_unit)
        rows = []
        for pin in self.entry.pins.get(axis, []):
            value = self.convert_pin(pin['value'], pin['unit'], unit)
            valid = value is not None and grid.min()-1e-10 <= value <= grid.max()+1e-10
            rows.append((pin, value, bool(valid)))
        return rows

    def _active_pins(self, axis):
        return [(value, pin['hidden']) for pin, value, valid in self.pin_rows(axis) if valid]

    def fit_sources(self, axis):
        """The curves Explore draws along one axis, for the fit pages: the visible pins in chip order, each with
        its chip index (for the colour), then the cursor when it is shown, in range and not on a pin. Processed units."""
        out = [(value, i) for i, (pin, value, valid) in enumerate(self.pin_rows(axis)) if valid and not pin['hidden']]
        cursor = self.cursor[0 if axis == 'wl' else 1] if self.cursor_shown else None
        if cursor is not None and self.entry is not None:
            ds = self.processed()
            grid = ds.wl if axis == 'wl' else ds.t
            if (grid.min()-1e-10 <= cursor <= grid.max()+1e-10
                    and not any(abs(v-cursor) <= 1e-9*max(1., abs(v)) for v, _ in out)):
                out.append((float(cursor), None))
        return out

    def fit_source(self, axis):
        """What a fit page takes from Explore: the first visible pin, else the cursor (None if neither)."""
        sources = self.fit_sources(axis)
        return sources[0][0] if sources else None

    @property
    def pins_wl(self):
        return self._active_pins('wl')

    @property
    def pins_t(self):
        return self._active_pins('t')

    def pin(self, axis, value, notify=True):
        if any(v is not None and abs(v-value) < 1e-9 for _, v, _ in self.pin_rows(axis)):
            return
        ds = self.processed()
        unit = ds.wl_unit if axis == 'wl' else ds.t_unit
        self.entry.pins.setdefault(axis, []).append(dict(value=float(value), unit=unit, hidden=False))
        if notify:
            self.dirty = True
            self.pinsChanged.emit()

    def move_pin(self, axis, index, value):
        """Give an existing pin a new value in the current units; it keeps its place (and so its colour)
        and is shown again. The caller snaps the value to the grid and checks range and duplicates."""
        ds = self.processed()
        p = self.entry.pins[axis][int(index)]
        p.update(value=float(value), unit=ds.wl_unit if axis == 'wl' else ds.t_unit, hidden=False)
        self.dirty = True
        self.pinsChanged.emit()

    def edit_pin(self, axis, index, remove=False):
        pins = self.entry.pins[axis]
        if remove:
            pins.pop(int(index))
        else:
            p = pins[int(index)]
            p['hidden'] = not p['hidden']
        self.dirty = True
        self.pinsChanged.emit()

    # ---- fits -------------------------------------------------------------------------------------------------
    def fit_dataset(self, skip_svd: bool = True):
        return self.processed(skip=('svd_denoise',) if skip_svd else ())

    @staticmethod
    def run_fit(ds, settings: dict):
        # Direct, unsaved calls use the supplied dataset's units. Persisted inputs must declare them.
        s = Session.fit_settings_for(ds, {'wl_unit': ds.wl_unit, **settings})
        s.pop('wl_unit')
        center, half = s.pop('center'), s.pop('half_width')
        irf_file, irf_unit = s.pop('irf_file', None), s.pop('irf_unit', 'auto')
        s.pop('skip_svd', None)
        if irf_file:
            s['irf'] = read_irf(irf_file, irf_unit)
        return fit_rounds(ds, center, half_width=half, **s)

    @staticmethod
    def run_peaks(ds, settings):
        # skip_svd chooses the data (see fit_dataset); it is not a fit parameter.
        return fit_peaks(ds, **{k: v for k, v in settings.items() if k != 'skip_svd'})

    def peak_trace(self, delay, rel_width, skip_svd: bool = True):
        return spectrum(self.fit_dataset(skip_svd), delay, rel_width)

    def export_peaks(self, result, path, skip_svd: bool = True):
        export.peak_table(result, self.fit_dataset(skip_svd), path)

    # ---- series: fit snapshots, independent of each entry's interactive fit ----
    def update_metadata(self, edits):
        changed = False
        for e, meta, axis in edits:
            value = point(meta, axis)
            if value is None and axis == e.series:
                value = e.series_value
            numeric = value if isinstance(value, (int, float)) else None
            if (e.meta, e.series, e.series_value) != (meta, axis, numeric):
                e.meta, e.series, e.series_value = dict(meta), axis, numeric
                changed = True
        if changed:
            self.dirty = True
            self.entriesChanged.emit()
            self.figuresChanged.emit()

    def move_to_group(self, index, key):
        """Put a dataset in the sidebar group `key` (see trcore.series.group_key) by setting its 系列名 and series
        axis. Returns '' or, when its other conditions keep it out of that group, why."""
        e = self.entries[index]
        axis, kind, constants = key
        name = dict(constants).get('group', '')
        meta = {k: v for k, v in e.meta.items() if k != 'group'}
        if name:
            meta['group'] = name
        trial = copy.copy(e)
        trial.meta, trial.series = meta, axis
        trial.series_value = e.series_value if axis == e.series else None
        got = group_key(trial)[0]
        if got == key:
            self.update_metadata([(e, meta, axis)])
            return ''
        title = group_title(key)
        if kind != kind_key(e):
            why = '数据类型或信号不同'
        elif not got[0]:
            why = f'这份数据没有{AXES[axis][1]}'
        else:
            want, have = dict(constants), dict(got[2])
            why = '、'.join(FIELDS[k] for k in FIELDS if want.get(k) != have.get(k)) + '不同'
        return f'不能放进“{title}”：{why}。可在 分析 → 系列汇总 → 元数据 中修改。'

    def new_group_name(self):
        used = group_names(self.entries) | set(self.empty_groups)
        n = 1
        while f'新系列 {n}' in used:
            n += 1
        return f'新系列 {n}'

    series_trend = staticmethod(export.series_trend)

    @staticmethod
    def draw_trend(job, folder):
        return export.run_jobs([job], folder, workers=1)

    @staticmethod
    def position(mode, cfg):
        fields = ('center','half_width','wl_unit') if mode == 'fit' else ('delay','rel_width','wl_unit')
        return json.dumps([cfg.get(k) for k in fields], ensure_ascii=False)

    def history(self, entry, mode):
        a = entry.analysis or {}
        key = 'fits' if mode == 'fit' else 'peak_fits'
        return a.get(key, [a[mode]] if a.get(mode) else [])

    def remember(self, entry, mode, old):
        a = entry.analysis
        key = 'fits' if mode == 'fit' else 'peak_fits'
        record = a[mode]
        record['input_key'] = self.data_key(entry, record['settings'])
        pos = self.position(mode, record['settings'])
        a[key] = [r for r in old if self.position(mode, r['settings']) != pos] + [record]

    def series_plan(self, indices, mode, settings):
        """Freeze all inputs on the GUI thread. The worker uses neither GUI state nor session caches."""
        if mode != 'global' and (mode not in ('fit', 'peaks') or not settings.get('wl_unit')):
            raise ValueError('请先在拟合页完成一次带光谱单位的拟合')
        rows = []
        for i in indices:
            e = self.entries[i]
            rows.append((e, self.data_key(e, settings), e.path(self.project.base),
                         copy.deepcopy(e), self.recipe(e)))
        return mode, copy.deepcopy(settings), rows

    @classmethod
    def calculate_series(cls, plan, cancel=None, progress=None):
        mode, settings, rows = plan
        out = []
        for _, key, path, entry, recipe in rows:
            if cancel is not None and cancel.is_set():
                return None
            if progress:
                progress(len(out))
            try:
                ds = cls.read_source(path, entry.importer, entry.import_options)
                if entry.sha256 and ds.meta['source_sha256'] != entry.sha256:
                    raise ValueError('文件内容已变，请核对后重导')
                ds = ds.with_(meta={**ds.meta, **entry.meta})
                skip = ('svd_denoise',) if settings.get('skip_svd', True) else ()
                ds = recipe.apply(ds, skip=skip)
                if mode == 'global':
                    g = cls.run_global(ds, settings)
                    hits = [(f'tau{i+1}',v,se) for i,(v,se) in enumerate(zip(g.taus,g.tau_stderr)) if math.isfinite(v)]
                    values = {k:v for k,v,_ in hits}
                    values.update(rms=g.rms, t0=g.t0, fwhm=g.fwhm)
                    record = _plain(dict(key=key, settings=settings, values=values, warnings=g.warnings,
                                         stderr={k:se for k,_,se in hits if math.isfinite(se)}, weighted=False,
                                         signal=ds.signal.name, unit=ds.signal.unit, wl_unit=ds.wl_unit))
                    out.append((record,None))
                    continue
                if settings['wl_unit'] != ds.wl_unit:
                    raise ValueError('光谱单位不一致，请统一后运行')
                if mode == 'peaks':
                    result = cls.run_peaks(ds, settings)
                    extra = dict(actual_delay=result.delay, rows=result.rows, stderr=result.errors, chi=result.chi)
                else:
                    result = cls.run_fit(ds, settings)
                    extra = dict(stderr=result.stderr, round_se=result.round_se, chi=result.chi2_red)
                record = _plain(dict(key=key, settings=settings, values=result.values, warnings=result.warnings,
                                     weighted=result.weighted, signal=ds.signal.name, unit=ds.signal.unit,
                                     wl_unit=ds.wl_unit, **extra))
                curve = (result.t, result.y) if mode == 'fit' else None
                out.append((record, curve))
            except Exception as exc:
                out.append((dict(key=key, settings=settings, error=str(exc)), None))
        return out

    def store_series(self, plan, results):
        mode, settings, rows = plan
        live = {id(e) for e in self.entries}
        if len(results) != len(rows) or any(id(e) not in live or key != self.data_key(e, settings)
                                            for e, key, *_ in rows):
            raise ValueError('计算期间数据或设置已变，请重新运行')
        for (e, *_), (record, _) in zip(rows, results):
            e.analysis = dict(e.analysis or {})
            if mode != 'global':
                bucket = e.analysis.setdefault('series_by_position', {}).setdefault(mode, {})
                old = e.analysis.get('series_' + mode)
                if old:
                    bucket.setdefault(self.position(mode, old['settings']), old)
                bucket[self.position(mode, settings)] = record
            e.analysis['series_' + mode] = record
        self.dirty = True

    def series_record(self, entry, mode, selected=None):
        record = (entry.analysis or {}).get('series_' + mode)
        if selected and mode != 'global':
            pos = self.position(mode, selected)
            if record and self.position(mode,record['settings']) != pos:
                record = entry.analysis.get('series_by_position',{}).get(mode,{}).get(pos)
        if not record:
            return dict(error='待计算')
        if selected and record['settings'] != selected:
            return dict(error='设置已变，请重新运行')
        if self.data_key(entry, record['settings']) != record['key'] \
                or (mode == 'peaks' and self.peaks_used_svd(entry, record['settings'])):
            return dict(error='已过期，请重新运行')
        return record

    def peaks_used_svd(self, entry, params) -> bool:
        """A peak result or figure from before 1.0.2 (no 'skip_svd' saved) was computed on SVD-denoised data; it
        is outdated when the entry's chain really has an SVD step, since peak fits now leave that step out."""
        return 'skip_svd' not in (params or {}) and any(
            e['step'] == 'svd_denoise' and e.get('enabled', True) for e in self.recipe(entry).entries)

    def record_peaks(self, settings, result, entry=None):
        entry = self.entry if entry is None else entry
        entry.analysis = dict(entry.analysis or {})
        old = self.history(entry, 'peaks')
        entry.analysis['peaks'] = _plain(dict(settings=settings, data_key=self.data_key(entry),
            values=result.values, stderr=result.errors, chi=result.chi, weighted=result.weighted,
            warnings=result.warnings, when=time.strftime('%Y-%m-%d %H:%M'), actual_delay=result.delay, rows=result.rows))
        self.remember(entry, 'peaks', old)
        self.dirty = True

    def record_fit(self, entry: Entry, settings: dict, result, key):
        """Keep a fit in memory and its settings and numbers in the project (saved with it)."""
        if 'wl_unit' not in settings:
            settings = dict(settings, wl_unit=self.processed(entry=entry).wl_unit)
        self.fits[id(entry)] = (settings, result, key)
        entry.analysis = dict(entry.analysis or {})
        old = self.history(entry,'fit')
        entry.analysis['fit'] = _plain(dict(settings=settings, data_key=key[0] if key else '',
                                           values=result.values, stderr=result.stderr, round_se=result.round_se,
                                           fixed=result.fixed, offset_mode=result.settings['offset'],
                                           pre_t0=result.settings.get('pre_t0'), chi2=result.chi2_red, weighted=result.weighted,
                                           warnings=result.warnings, when=time.strftime('%Y-%m-%d %H:%M')))
        self.remember(entry,'fit',old)
        self.dirty = True

    def residual_sources(self, entry):
        # The source identifier includes the recipe, auxiliary files and frozen fit inputs.
        sources = []
        data_key = self.data_key(entry)
        global_rec = (entry.analysis or {}).get('global')
        if global_rec and global_rec.get('data_key') == data_key:
            cfg = global_rec['settings']
            cached = self.globals.get(id(entry))
            result = cached[1] if cached and cached[0] == cfg and cached[2][0] == data_key else None
            sources.append(('全局拟合残差', 'global', cfg, self.data_key(entry, cfg), result))
        for rec in reversed(self.history(entry, 'fit')):
            cfg = rec['settings']
            key = self.data_key(entry, cfg)
            if (rec.get('data_key') != data_key or rec.get('input_key', key) != key
                    or not cfg.get('wl_unit') or ('irf_file' in cfg and not rec.get('input_key'))):
                continue
            cached = self.fits.get(id(entry))
            result = cached[1] if cached and cached[2] and cached[2][1] == key else None
            name = f"单曲线 · {cfg['center']:g} ± {cfg['half_width']:g} {cfg['wl_unit']}"
            sources.append((name, 'fit', cfg, key, result))
        return sources

    def record_global(self, entry: Entry, settings: dict, result, key):
        self.globals[id(entry)] = (settings, result, key)
        entry.analysis = dict(entry.analysis or {})
        entry.analysis['global'] = _plain(dict(settings=settings, data_key=key[0] if isinstance(key, tuple) else key,
                                              taus=list(result.taus), tau_stderr=getattr(result, 'tau_stderr', None),
                                              rms=getattr(result, 'rms', None),
                                              when=time.strftime('%Y-%m-%d %H:%M')))
        self.dirty = True

    @staticmethod
    def run_global(ds, settings: dict):
        s = dict(settings)
        s.pop('skip_svd', None)
        return global_fit(ds, **s)

    # ---- figures ----------------------------------------------------------------------------------------------
    def add_figure(self, what: str, params: dict, title: str = '', options: dict | None = None):
        entry = self.entry
        if what in ('fit', 'kinetics', 'spectra') and 'wl_unit' not in params:
            params = dict(params, wl_unit=self.processed().wl_unit)
        spec = dict(id=f'{int(time.time() * 1000) % 10 ** 9:09d}', what=what, entry=self.index,
                    title=title or WHAT_TITLES.get(what, what), params=_plain(params),
                    options=dict(width_mm=60, height_mm=50, time_unit=None, **(options or {})),
                    status='new', generated_key='', last='', png='', error='')
        self.project.figures.append(spec)
        self.dirty = True
        self.figuresChanged.emit()
        self.message.emit(f'已加入出图：{spec["title"]} · {self.name_of(entry)}')
        return spec

    def figure_state(self, spec: dict) -> str:
        """'new', 'ok', 'stale' or 'failed'."""
        if spec.get('status') in ('new', 'failed'):
            return spec['status']
        if not (0 <= spec.get('entry', -1) < len(self.entries)):
            return 'failed'
        if spec.get('what') == 'peaks' and self.peaks_used_svd(self.entries[spec['entry']], spec.get('params')):
            return 'stale'
        return 'ok' if spec.get('generated_key') == self.figure_key(spec) else 'stale'

    def figure_key(self, spec: dict) -> str:
        return self.data_key(self.entries[spec['entry']], dict(params=spec.get('params'), options=spec.get('options')))

    def preset_for(self, spec: dict) -> str:
        entry = self.entries[spec['entry']] if 0 <= spec.get('entry', -1) < len(self.entries) else None
        kind = 'TA'
        if entry is not None:
            try:
                kind = self.raw(entry).kind
            except Exception:
                pass
        what = spec['what']
        if what == 'kinetics':
            return spec['params'].get('preset') or 'linlog_kinetics'
        return export.recommended_preset({'map': 'map', 'spectra': 'spectra', 'fit': 'fit',
                                          'components': 'components', 'peaks': 'peaks'}[what], kind)

    def build_figure(self, spec: dict, csv_dir: Path):
        """Write the CSV for one figure spec from the current data; returns the FigureJob."""
        entry = self.entries[spec['entry']]
        p, o = spec['params'], spec['options']
        tu = o.get('time_unit') or None
        name = _safe(f'{self.name_of(entry)}_{spec["what"]}_{spec["id"]}')
        notes = []
        legacy = not p.get('wl_unit') and (spec['what'] in ('fit', 'kinetics') or
                  (spec['what'] == 'spectra' and p.get('normalize') == 'point'))
        if spec['what'] in ('fit', 'kinetics', 'spectra'):
            skip = ('svd_denoise',) if spec['what'] == 'fit' and p.get('skip_svd', True) else ()
            ds = self.processed(entry=entry, skip=skip)
        if legacy:
            # Hash the unmodified task. Keep the candidate unit local until all CSV writes succeed.
            p, notice = self.legacy_spectral_params(entry, ds, p, spec=spec)
            if notice:
                notes.append(notice)
        if spec['what'] == 'map':
            ds = self.processed(entry=entry)
            job, stats = export.ta_map(ds, csv_dir, name, zlim=o.get('zlim'), time_unit=tu,
                                       time_axis=o.get('time_axis'), palette=o.get('palette'))
            export.full_map(ds, Path(csv_dir) / f'{name}_全部数据.csv', time_unit=tu)
        elif spec['what'] == 'kinetics':
            windows = [self.spectral_window(ds, w, p.get('half_width', 2.), p.get('wl_unit'))
                       for w in p['wavelengths']]
            centers, widths = zip(*windows)
            job, stats = export.kinetics_table(ds, centers, csv_dir, name,
                                               half_widths=widths, preset=p.get('preset'), time_unit=tu,
                                               normalize=p.get('normalize', 'none'), norm_at=p.get('norm_at'),
                                               time_axis=o.get('time_axis'))
        elif spec['what'] == 'spectra':
            if p.get('normalize') == 'point':
                at, _ = self.spectral_window(ds, p['norm_at'], 0., p.get('wl_unit'))
                p = dict(p, norm_at=at)
            job, stats = export.spectra(ds, p['delays'], csv_dir, name,
                                        rel_width=p.get('rel_width', 0.05), normalize=p.get('normalize', 'none'),
                                        norm_at=p.get('norm_at'))
        elif spec['what'] == 'fit':
            p = self.fit_settings_for(ds, p)
            if not notes:
                notes.append('窗口 ' + self.window_description(ds, p['center'], p['half_width']))
            result = self.run_fit(ds, p)
            f, tu_ = export.time_unit_for(ds, tu)
            export.fit_data(result, Path(csv_dir) / f'{name}_拟合数据.csv', f, tu_)
            irf = read_irf(p['irf_file'], p.get('irf_unit', 'auto')) if p.get('irf_file') else None
            job = export.supplied_fit(result, ds, Path(csv_dir) / f'{name}.csv', p['center'], p['half_width'],
                                      irf=irf, time_unit=tu)
            if o.get('time_axis'):
                job.options['time_axis'] = o['time_axis']
            model = {'exp': '指数', 'stretched': '拉伸指数', 'bimolecular': '双分子'}[result.model]
            params = '，'.join(f'{k}={v:.5g}' for k, v in result.values.items())
            notes.append(f'{model}拟合（时间单位 {ds.t_unit}） · {params}')
            stats = {}
        elif spec['what'] == 'peaks':
            p.setdefault('skip_svd', True)   # a pre-1.0.2 task is rebuilt the 1.0.2 way and records that
            self.dirty = True
            ds = self.processed(entry=entry, skip=('svd_denoise',) if p['skip_svd'] else ())
            result = self.run_peaks(ds, p)
            job = export.peak_job(result, ds, csv_dir, name)
            export.peak_table(result, ds, Path(csv_dir) / f'{name}_峰参数.csv')
            notes.append(f"延时 {result.delay:g} ps · {result.rows} 行 · {p['n']} 个峰")
            notes.extend(result.warnings)
            stats = {}
        elif spec['what'] == 'components':
            ds = self.processed(skip=('svd_denoise',) if p.get('skip_svd', True) else (), entry=entry)
            settings = {k: v for k, v in p.items() if k != 'which'}
            g = self.run_global(ds, settings)
            job, stats = export.component_spectra(g, ds, csv_dir, name, which=p.get('which', 'das'))
        else:
            raise ValueError(f'unknown figure type {spec["what"]}')
        line = export.describe_stats(stats)
        spec['note'] = '；'.join(([line] if line else []) + notes)
        job.options.update(width_mm=o.get('width_mm', 60), height_mm=o.get('height_mm', 50))
        if legacy:
            spec['params']['wl_unit'] = p['wl_unit']
            if not notice:
                # A metadata-only upgrade should not invalidate an up-to-date plot.
                spec['generated_key'] = self.figure_key(spec)
            self.dirty = True
        return job

    def figures_out_dir(self) -> Path:
        if self.project.figures_dir:
            return Path(self.project.figures_dir)
        if self.project.path is not None:
            return self.project.path.parent / f'{self.project.path.stem} 出图'
        return Path.home() / 'Documents' / 'UltraSpecFlow 出图'

    def set_figures_dir(self, folder):
        """Figures go to `folder` (None or '': back to the default next to the project file)."""
        folder = str(Path(folder).resolve()) if folder else ''
        if folder != self.project.figures_dir:
            self.project.figures_dir = folder
            self.dirty = True
            self.figuresChanged.emit()

    # ---- project files ----------------------------------------------------------------------------------------
    def new_project(self):
        self._clear_history()
        self.project = Project(templates={k: recipe_dict(v) for k, v in DEFAULT_TEMPLATES.items()})
        self.index, self.dirty = -1, False
        self._reset_cursor()
        self._raw.clear(); self._proc.clear(); self.fits.clear(); self.globals.clear()
        self.empty_groups.clear()
        self.entriesChanged.emit(); self.currentChanged.emit(); self.figuresChanged.emit()

    def open_project(self, path):
        project = Project.open(path)
        for name, recipe in DEFAULT_TEMPLATES.items():
            project.templates.setdefault(name, recipe_dict(recipe))
        self.project = project
        self._clear_history()
        self.index = 0 if project.entries else -1
        self.dirty = False
        self._reset_cursor()
        self._raw.clear(); self._proc.clear(); self.fits.clear(); self.globals.clear()
        self.empty_groups.clear()
        self.entriesChanged.emit(); self.currentChanged.emit(); self.figuresChanged.emit()
        return project.check()

    def save_project(self, path=None):
        self.project.save(path)
        self.dirty = False

    # ---- background work ------------------------------------------------------------------------------------
    def run_async(self, label: str, fn, done=None, failed=None, *, report_failure=True):
        task = _Task(fn)
        self._tasks.add(task)
        self._busy += 1
        self.busyChanged.emit(label)

        def finish():
            self._tasks.discard(task)
            self._busy -= 1
            self.busyChanged.emit('' if self._busy == 0 else label)

        def ok(result):
            finish()
            if done:
                done(result)

        def bad(detail):
            finish()
            if report_failure:
                self.message.emit(f'{label}失败：{detail}')
            if failed:
                failed(detail)

        task.signals.done.connect(ok)
        task.signals.failed.connect(bad)
        self._pool.start(task)


def _safe(name: str) -> str:
    out = ''.join('_' if c in '<>:"/\\|?*' else c for c in name).strip().rstrip('.')
    return out or 'figure'
