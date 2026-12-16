"""Project files (.usf and legacy .trsproj, JSON): which raw files, how they were imported and processed, and the figure jobs.

Raw data is never copied: each entry keeps the source path and its SHA-256, and opening a project re-imports
the file and re-applies the recipe. A relative source path is relative to the project file, for loading and for
check() alike; check() reports sources that moved or changed since they were added, and relink() points an entry
at a moved file. Each entry also keeps the settings and a summary of its last single-trace and global fit
(`analysis`), so a reopened project shows what was fitted and can redo it.
The file is plain JSON, written to a temporary file and then renamed over the old one, so an interrupted save
leaves the previous version intact.

Templates and overrides. A dataset either has its own recipe or follows a named template (one per series or
data kind, e.g. 'TA-默认', 'Kerr-默认'). Settings that are true for one dataset only — dropping scan #3, a
hand-placed t0 point — are overrides on that dataset: {step: {param: value, …, 'enabled': bool}}. Editing the
template changes every dataset that follows it; an override stays with its dataset and wins over the template.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re

from .io import load, importer_for
from .io.kerr_h5 import sha256
from .steps import Recipe

VERSION = 1

# series variables recognised in file names, for prefilling the import queue: (key, pattern, unit)
_SERIES_PATTERNS = [
    ('fluence_uJcm2', r'(\d+(?:[.p]\d+)?)\s*(?:u|µ|μ)J', 'µJ cm⁻²'),
    ('power_mW', r'(\d+(?:[.p]\d+)?)\s*mW', 'mW'),
    ('power_uW', r'(\d+(?:[.p]\d+)?)\s*(?:u|µ|μ)W', 'µW'),
    ('temperature_K', r'(\d+(?:[.p]\d+)?)\s*K(?![a-zA-Z])', 'K'),
    ('excitation_nm', r'(?:ex|exc|pump)[_\- ]?(\d{3,4})\s*(?:nm)?', 'nm'),
    ('polarization', r'(?<![a-zA-Z])(par|perp|para|magic|MA)(?![a-zA-Z])', ''),
]


def guess_series(filename: str) -> dict:
    """Series variables in a file name, e.g. 'MAPbI3_25uJ_295K.csv' → {'fluence_uJcm2': 25.0, 'temperature_K':
    295.0}. Only a prefill: the import queue shows them in an editable table."""
    stem = Path(filename).stem
    out = {}
    for key, pattern, _ in _SERIES_PATTERNS:
        m = re.search(pattern, stem, flags=re.IGNORECASE if key in ('excitation_nm', 'polarization') else 0)
        if not m:
            continue
        v = m.group(1)
        if key == 'polarization':
            out[key] = {'par': '∥', 'para': '∥', 'perp': '⊥', 'magic': 'magic', 'ma': 'magic'}[v.lower()]
        else:
            out[key] = float(v.replace('p', '.'))
    return out


@dataclass
class Entry:
    source: str
    importer: str
    import_options: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=lambda: dict(name='', entries=[]))
    sha256: str = ''
    series: str = ''            # e.g. 'fluence'
    series_value: float | None = None
    meta: dict = field(default_factory=dict)    # user metadata: sample, excitation_nm, fluence, temperature_K, …
    template: str = ''          # follow this project template instead of `recipe`
    overrides: dict = field(default_factory=dict)   # {step: {param: value, 'enabled': bool}} for this dataset only
    analysis: dict = field(default_factory=dict)    # {'fit': {...}, 'global': {...}}: settings + result summary

    pins: dict = field(default_factory=dict)

    def path(self, base: Path | None = None) -> Path:
        p = Path(self.source)
        return base / p if not p.is_absolute() and base is not None else p

    def effective_recipe(self, templates: dict | None = None) -> Recipe:
        """The recipe that runs: the template (or own recipe) with this dataset's overrides applied. An override
        for a step the template lacks adds that step."""
        if self.template:
            if not templates or self.template not in templates:
                raise ValueError(f'Template {self.template!r} is not in the project')
            base = templates[self.template]
        else:
            base = self.recipe
        recipe = Recipe(entries=[dict(e, params=dict(e.get('params', {}))) for e in base.get('entries', [])],
                        name=base.get('name', ''))
        for name, change in self.overrides.items():
            change = dict(change); enabled = change.pop('enabled', None)
            hit = [e for e in recipe.entries if e['step'] == name]
            if hit:
                hit[0]['params'].update(change)
                if enabled is not None:
                    hit[0]['enabled'] = enabled
            else:
                recipe.add(name, enabled=True if enabled is None else enabled, **change)
        return recipe

    def load(self, base: Path | None = None, templates: dict | None = None):
        ds = load(self.path(base), self.importer, **self.import_options)
        ds = ds.with_(meta={**ds.meta, **self.meta})
        return self.effective_recipe(templates).apply(ds)


@dataclass
class Project:
    entries: list = field(default_factory=list)
    figures: list = field(default_factory=list)   # FigureJob dicts
    templates: dict = field(default_factory=dict) # name → recipe dict
    path: Path | None = None
    figures_dir: str = ''       # figure output folder chosen by the user ('' = next to the project file)
    colormaps: dict = field(default_factory=dict)   # data kind -> map colours picked from a colour bar ('#rrggbb')

    def add(self, source, recipe: Recipe | None = None, importer: str | None = None, **import_options) -> Entry:
        source = Path(source).resolve()
        entry = Entry(source=str(source), importer=importer or importer_for(source), import_options=import_options,
                      recipe=json.loads((recipe or Recipe()).to_json()), sha256=sha256(source))
        self.entries.append(entry)
        return entry

    @property
    def base(self) -> Path | None:
        return self.path.parent if self.path else None

    def check(self) -> list[str]:
        problems = []
        for e in self.entries:
            p = e.path(self.base)
            if not p.is_file():
                problems.append(f'Missing: {p}')
            elif e.sha256 and sha256(p) != e.sha256:
                problems.append(f'Changed since it was added: {p.name}')
        return problems

    def save(self, path=None):
        target = Path(path or self.path)
        if path and not target.suffix:
            target = target.with_suffix('.usf')
        data = dict(version=VERSION, entries=[e.__dict__ for e in self.entries], figures=self.figures,
                    templates=self.templates)
        if self.figures_dir:
            data['figures_dir'] = self.figures_dir
        if self.colormaps:
            data['colormaps'] = self.colormaps
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(tmp, target)
        self.path = target
        return self.path

    def load(self, entry: Entry):
        return entry.load(self.base, self.templates)

    def relink(self, entry: Entry, new_source) -> bool:
        """Point an entry at a moved file. Returns True when its content is the one recorded (same SHA-256)."""
        new_source = Path(new_source).resolve()
        same = not entry.sha256 or sha256(new_source) == entry.sha256
        entry.source = str(new_source)
        if not same:
            entry.sha256 = sha256(new_source)
        return same

    @classmethod
    def open(cls, path) -> 'Project':
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        if raw.get('version') != VERSION:
            raise ValueError(f'Unsupported project version {raw.get("version")}')
        return cls(entries=[Entry(**e) for e in raw.get('entries', [])], figures=raw.get('figures', []),
                   templates=raw.get('templates', {}), path=Path(path), figures_dir=raw.get('figures_dir', ''),
                   colormaps=raw.get('colormaps', {}))
