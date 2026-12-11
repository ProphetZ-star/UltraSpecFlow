"""The state behind the window: the project, the dataset in view, and cached results.

Everything the pages show is derived here from the project (raw files + import options + recipes), so a page never
holds data of its own that could go stale. Edits to a recipe go through set_params / set_enabled / add_step with a
scope: 'template' changes the template every dataset following it uses, 'one' stores an override on the current
dataset only (its own recipe when it follows no template).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
from pathlib import Path
import time
import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from trcore import export
from trcore.fit import fit_rounds
from trcore.globalfit import global_fit
from trcore.io import load
from trcore.io.matrix import read_columns
from trcore.project import Project, Entry
from trcore.steps import Recipe, STEPS

DEFAULT_TEMPLATES = {
    'TA-默认': Recipe(name='TA-默认').add('select_rounds', min_correlation=0.9).add('subtract_pre_t0', t_max=-0.5),
    'Kerr-默认': (Recipe(name='Kerr-默认').add('subtract_recorded_background', source='auto').add('apply_response')
                .add('select_rounds', min_correlation=0.95)),
    'TRPL-默认': Recipe(name='TRPL-默认').add('select_rounds', min_correlation=0.95).add('subtract_baseline', percentile=5.0),
}
WHAT_TITLES = {'map': '二维图', 'kinetics': '动力学', 'spectra': '多延时光谱', 'fit': '拟合', 'components': '成分谱'}


def _plain(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))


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


class Session(QObject):
    entriesChanged = Signal()          # datasets added, removed or renamed
    currentChanged = Signal()          # another dataset is in view
    recipeChanged = Signal()           # the recipe of the dataset in view changed (or its import options)
    pinsChanged = Signal()
    figuresChanged = Signal()
    busyChanged = Signal(str)          # '' when idle
    message = Signal(str)              # one line for the status bar
    scopeChanged = Signal()

    def __init__(self):
        super().__init__()
        self.project = Project(templates={k: recipe_dict(v) for k, v in DEFAULT_TEMPLATES.items()})
        self.index = -1
        self.scope = 'template'
        self.dirty = False
        self._raw: OrderedDict = OrderedDict()
        self._proc: OrderedDict = OrderedDict()
        self.fits: dict = {}           # id(entry) -> (settings, FitResult)
        self.globals: dict = {}        # id(entry) -> (settings, GlobalResult)
        self.pins_wl: list = []        # [[value, hidden]]
        self.pins_t: list = []
        self.cursor = (None, None)     # (λ, t)
        self.fit_center = None         # λ handed from Explore to Fit
        self._pool = QThreadPool.globalInstance()
        self._tasks = set()
        self._busy = 0

    # ---- datasets -------------------------------------------------------------------------------------------
    @property
    def entries(self) -> list[Entry]:
        return self.project.entries

    @property
    def entry(self) -> Entry | None:
        return self.entries[self.index] if 0 <= self.index < len(self.entries) else None

    def name_of(self, entry: Entry) -> str:
        return entry.meta.get('name') or Path(entry.source).stem

    def set_current(self, index: int):
        if index != self.index:
            self.index = index
            self.currentChanged.emit()

    def raw(self, entry: Entry | None = None):
        entry = entry or self.entry
        if entry is None:
            return None
        key = (entry.source, entry.importer, json.dumps(entry.import_options, sort_keys=True, ensure_ascii=False))
        if key not in self._raw:
            path = Path(entry.source)
            if not path.is_absolute() and self.project.path is not None:
                path = self.project.path.parent / path
            self._raw[key] = load(path, entry.importer, **entry.import_options)
            while len(self._raw) > 8:
                self._raw.popitem(last=False)
        ds = self._raw[key]
        meta = {k: v for k, v in entry.meta.items() if v not in (None, '')}
        return ds.with_(meta={**ds.meta, **meta}, name=self.name_of(entry))

    def recipe(self, entry: Entry | None = None) -> Recipe:
        entry = entry or self.entry
        return entry.effective_recipe(self.project.templates)

    def processed(self, upto: int | None = None, skip=(), entry: Entry | None = None):
        entry = entry or self.entry
        if entry is None:
            return None
        recipe = self.recipe(entry)
        key = (id(entry), entry.importer, json.dumps(entry.import_options, sort_keys=True), recipe.to_json(),
               json.dumps(entry.meta, sort_keys=True, ensure_ascii=False, default=str), upto, tuple(skip))
        if key not in self._proc:
            self._proc[key] = recipe.apply(self.raw(entry), upto=upto, skip=skip)
            while len(self._proc) > 24:
                self._proc.popitem(last=False)
        return self._proc[key]

    def data_key(self, entry: Entry) -> str:
        """Changes when anything that feeds the entry's data changes (for 'needs regenerating')."""
        text = json.dumps([entry.source, entry.importer, entry.import_options, self.recipe(entry).to_json(),
                           entry.meta], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]

    def add_entry(self, source, importer, import_options, template, meta, series='', series_value=None) -> Entry:
        entry = self.project.add(source, importer=importer, **import_options)
        entry.template = template or ''
        entry.meta = {k: v for k, v in meta.items() if v not in (None, '')}
        entry.series, entry.series_value = series, series_value
        self.dirty = True
        return entry

    def remove_entry(self, index: int):
        entry = self.entries.pop(index)
        self.fits.pop(id(entry), None); self.globals.pop(id(entry), None)
        self.project.figures = [f for f in self.project.figures if f.get('entry') != index]
        for f in self.project.figures:
            if f.get('entry', -1) > index:
                f['entry'] -= 1
        self.index = min(self.index, len(self.entries) - 1)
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

    def set_scope(self, scope: str):
        if scope != self.scope:
            self.scope = scope
            self.scopeChanged.emit()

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

    def add_step(self, step: str, scope: str | None = None, **params):
        params = params or {k: v for k, v in STEPS[step].defaults.items()}
        if self._scope_is_one(scope):
            self.entry.overrides[step] = _plain({**params, 'enabled': True})
            self._changed()
            return
        recipe = self._base()
        recipe.add(step, **_plain(params))
        self._store_base(recipe)

    def remove_step(self, step: str):
        """Out of the template (or own recipe); an override for it on this dataset goes too."""
        if self.entry.template:
            self.entry.overrides.pop(step, None)
        recipe = self._base()
        recipe.entries = [e for e in recipe.entries if e['step'] != step]
        self._store_base(recipe)

    def clear_override(self, step: str):
        if self.entry and self.entry.overrides.pop(step, None) is not None:
            self._changed()

    def detach(self):
        """Stop following the template: its effective recipe becomes the dataset's own."""
        e = self.entry
        e.recipe = recipe_dict(self.recipe())
        e.template, e.overrides = '', {}
        self._changed(); self.entriesChanged.emit()

    def ordered_steps(self) -> list[dict]:
        return self.recipe().ordered() if self.entry else []

    # ---- pins -------------------------------------------------------------------------------------------------
    def pin(self, axis: str, value: float):
        pins = self.pins_wl if axis == 'wl' else self.pins_t
        if not any(abs(p[0] - value) < 1e-9 for p in pins):
            pins.append([float(value), False])
            pins.sort(key=lambda p: p[0])
            self.pinsChanged.emit()

    def unpin(self, axis: str, value: float):
        pins = self.pins_wl if axis == 'wl' else self.pins_t
        pins[:] = [p for p in pins if p[0] != value]
        self.pinsChanged.emit()

    def toggle_pin(self, axis: str, value: float):
        for p in (self.pins_wl if axis == 'wl' else self.pins_t):
            if p[0] == value:
                p[1] = not p[1]
        self.pinsChanged.emit()

    # ---- fits -------------------------------------------------------------------------------------------------
    def fit_dataset(self, skip_svd: bool = True):
        return self.processed(skip=('svd_denoise',) if skip_svd else ())

    @staticmethod
    def run_fit(ds, settings: dict):
        s = dict(settings)
        center, half = s.pop('center'), s.pop('half_width')
        irf_file = s.pop('irf_file', None)
        s.pop('skip_svd', None)
        if irf_file:
            s['irf'] = read_columns(irf_file)
        return fit_rounds(ds, center, half_width=half, **s)

    @staticmethod
    def run_global(ds, settings: dict):
        s = dict(settings)
        s.pop('skip_svd', None)
        return global_fit(ds, **s)

    # ---- figures ----------------------------------------------------------------------------------------------
    def add_figure(self, what: str, params: dict, title: str = '', options: dict | None = None):
        entry = self.entry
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
        return 'ok' if spec.get('generated_key') == self.data_key(self.entries[spec['entry']]) else 'stale'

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
                                          'components': 'components'}[what], kind)

    def build_figure(self, spec: dict, csv_dir: Path):
        """Write the CSV for one figure spec from the current data; returns the FigureJob."""
        entry = self.entries[spec['entry']]
        p, o = spec['params'], spec['options']
        tu = o.get('time_unit') or None
        name = _safe(f'{self.name_of(entry)}_{spec["what"]}_{spec["id"]}')
        if spec['what'] == 'map':
            job, _ = export.ta_map(self.processed(entry=entry), csv_dir, name, zlim=o.get('zlim'), time_unit=tu)
        elif spec['what'] == 'kinetics':
            job, _ = export.kinetics_table(self.processed(entry=entry), p['wavelengths'], csv_dir, name,
                                           half_width=p.get('half_width', 2.0), preset=p.get('preset'), time_unit=tu)
        elif spec['what'] == 'spectra':
            job, _ = export.spectra(self.processed(entry=entry), p['delays'], csv_dir, name,
                                    rel_width=p.get('rel_width', 0.05), normalize=bool(p.get('normalize')))
        elif spec['what'] == 'fit':
            ds = self.processed(skip=('svd_denoise',) if p.get('skip_svd', True) else (), entry=entry)
            if ds.kind == 'TRPL':
                result = self.run_fit(ds, p)
                irf = read_columns(p['irf_file']) if p.get('irf_file') else None
                job, _ = export.decay_trace(result, ds, csv_dir, name, irf=irf, time_unit=tu)
            else:
                job, _ = export.kinetics_table(ds, [p['center']], csv_dir, name, half_width=p['half_width'],
                                               preset='kinetics_fit', time_unit=tu)
        elif spec['what'] == 'components':
            ds = self.processed(skip=('svd_denoise',) if p.get('skip_svd', True) else (), entry=entry)
            settings = {k: v for k, v in p.items() if k != 'which'}
            g = self.run_global(ds, settings)
            job, _ = export.component_spectra(g, ds, csv_dir, name, which=p.get('which', 'das'))
        else:
            raise ValueError(f'unknown figure type {spec["what"]}')
        job.options.update(width_mm=o.get('width_mm', 60), height_mm=o.get('height_mm', 50))
        return job

    def figures_out_dir(self) -> Path:
        if self.project.path is not None:
            return self.project.path.parent / f'{self.project.path.stem} 出图'
        return Path.home() / 'Documents' / 'TR Studio 出图'

    # ---- project files ----------------------------------------------------------------------------------------
    def new_project(self):
        self.project = Project(templates={k: recipe_dict(v) for k, v in DEFAULT_TEMPLATES.items()})
        self.index, self.dirty = -1, False
        self._raw.clear(); self._proc.clear(); self.fits.clear(); self.globals.clear()
        self.pins_wl, self.pins_t = [], []
        self.entriesChanged.emit(); self.currentChanged.emit(); self.figuresChanged.emit()

    def open_project(self, path):
        project = Project.open(path)
        for name, recipe in DEFAULT_TEMPLATES.items():
            project.templates.setdefault(name, recipe_dict(recipe))
        self.project = project
        self.index = 0 if project.entries else -1
        self.dirty = False
        self._raw.clear(); self._proc.clear(); self.fits.clear(); self.globals.clear()
        self.entriesChanged.emit(); self.currentChanged.emit(); self.figuresChanged.emit()
        return project.check()

    def save_project(self, path=None):
        self.project.save(path)
        self.dirty = False

    # ---- background work ------------------------------------------------------------------------------------
    def run_async(self, label: str, fn, done=None, failed=None):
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
            self.message.emit(f'{label}失败：{detail}')
            if failed:
                failed(detail)

        task.signals.done.connect(ok)
        task.signals.failed.connect(bad)
        self._pool.start(task)


def _safe(name: str) -> str:
    out = ''.join('_' if c in '<>:"/\\|?*' else c for c in name).strip().rstrip('.')
    return out or 'figure'
