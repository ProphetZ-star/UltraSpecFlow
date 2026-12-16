"""Filename hints and conservative grouping. This module never opens an input file."""
from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

# axis id -> project metadata key, label, canonical unit
AXES = {
    'power': ('power_mW', '功率', 'mW'),
    'temperature': ('temperature_K', '温度', 'K'),
    'excitation': ('excitation_nm', '激发波长', 'nm'),
    'polarization': ('polarization', '偏振', ''),
    'fluence': ('fluence_uJcm2', '通量', 'µJ cm⁻²'),
    'energy': ('energy_uJ', '脉冲能量', 'µJ'),
    'rate': ('rate_kHz', '重复频率', 'kHz'),
    'spot': ('spot_um', '光斑直径', 'µm'),
    'environment': ('environment', '环境', ''),
    'sample': ('sample', '样品', ''),
    'tags': ('tags', '标签', ''),
    'rep': ('rep', '重复编号', ''),
}
FIELDS = {'sample': '样品', **{k: title for k, title, _ in AXES.values()},
          'date': '日期', 'run': '测试编号', 'group': '系列名'}
UNITS = {k: unit for k, _, unit in AXES.values()}
CONDITIONS = tuple(k for k in FIELDS if k not in ('date', 'run', 'rep'))
NUMBER = r'[+-]?\d+(?:[.p]\d+)?(?:[eE][+-]?\d+)?'
POL = {'hh':'HH', 'hv':'HV', 'vh':'VH', 'vv':'VV', 'par':'∥', 'para':'∥', 'parallel':'∥',
       'perp':'⊥', 'perpendicular':'⊥', 'lcp':'LCP', 'rcp':'RCP', 'ma':'魔角', 'magic':'魔角', '魔角':'魔角', '∥':'∥', '⊥':'⊥'}
ENV = {'air':'Air', 'n2':'N2', 'vac':'Vacuum', 'vacuum':'Vacuum', '空气':'Air', '真空':'Vacuum'}
PREFIX = r'(?:exc?|pump|激发|power|功率|temp|温度|spot|光斑|fluence|通量|rate|频率|pol|偏振)'
UNIT = r'(?:[uµμm]?J(?:cm(?:\^?-?2|⁻²|²))?|[uµμm]?W|nm|[kM]?Hz|[uµμ]m|K|°C|℃)'
DEFAULT_PATTERN = '{样品}_{激发波长}nm_{功率}mW_{温度}K_{偏振}_{重复编号}'


def display(value):
    return '' if value is None else format(value, '.12g') if isinstance(value, float) else str(value)


def normal(text):
    return text.replace('μ', 'u').replace('µ', 'u')


def convert(key, text, unit=''):
    text = str(text).strip()
    if not text:
        return None
    if unit.startswith('M') and unit[1:2].lower() in ('w', 'j'):
        raise ValueError('请核对大写 M，毫瓦和毫焦用小写 m')
    if UNITS.get(key):
        try:
            number = float(text.lower().replace('p', '.'))
        except ValueError:
            raise ValueError(f'{FIELDS[key]}需要数字') from None
        u = normal(unit).lower()
        if u in ('°c', '℃'):
            number = round(number + 273.15, 10)
        elif u in ('uw', 'hz'):
            number /= 1000
        elif u in ('w', 'mhz') or u.startswith('mj'):
            number *= 1000
        elif u.startswith('j'):
            number *= 1e6
        if not math.isfinite(number) or number < 0 or (key in ('excitation_nm','rate_kHz','spot_um') and not number):
            raise ValueError(f'{FIELDS[key]}超出范围')
        return float(f'{number:.15g}')
    if key == 'date':
        try:
            return datetime.strptime(text.replace('-', ''), '%Y%m%d').date().isoformat()
        except ValueError:
            raise ValueError('日期示例 20261212') from None
    if key in ('rep', 'run'):
        return re.sub(r'^(?:run|rep)(?=\d)', '', text, flags=re.I)
    if key == 'environment':
        return ENV.get(text.lower(), text)
    if key == 'polarization':
        return POL.get(text.lower(), text)
    return text


def quantity(unit):
    u = normal(unit).lower()
    if u.endswith('w'):
        return 'power_mW'
    if u.endswith('hz'):
        return 'rate_kHz'
    if 'j' in u:
        return 'fluence_uJcm2' if 'cm' in u else 'energy_uJ'
    return {'um':'spot_um', 'nm':'excitation_nm'}.get(u, 'temperature_K')


def template_fields(stem, pattern):
    aliases = {title: k for k, title in FIELDS.items()}
    aliases.update({a:k for a, (k, _, _) in AXES.items()})
    aliases.update({'激发':'excitation_nm', '能量':'energy_uJ', '重复':'rep', '光斑':'spot_um'})
    parts = re.split(r'\{([^{}]*)\}', normal(pattern.strip()))
    if len(parts) < 3 or len(pattern) > 250 or any('{' in p or '}' in p for p in parts[::2]):
        raise ValueError('模板需要用 {样品} 等字段，最多 250 字')
    units, expr = {}, re.escape(parts[0])
    for pos, (name, suffix) in enumerate(zip(parts[1::2], parts[2::2])):
        if not suffix and pos < len(parts[1::2])-1:
            raise ValueError('模板字段之间需要分隔符')
        key = aliases.get(name, name)
        if key not in FIELDS or key in units:
            raise ValueError(f'未知或重复字段 {{{name}}}')
        m = re.match(UNIT + r'(?![a-z])', suffix, re.I) if UNITS.get(key) else None
        unit = m[0] if m else ''
        if unit and quantity(unit) != key and not (key == 'fluence_uJcm2' and quantity(unit) == 'energy_uJ'):
            raise ValueError(f'{name} 的单位不匹配')
        units[key] = unit
        part = NUMBER if UNITS.get(key) else r'.+?' if key == 'sample' else r'[^_]+?'
        expr += f'(?P<{key}>{part})' + re.escape(suffix)
    match = re.fullmatch(expr, normal(stem), re.I)
    if not match:
        raise ValueError('模板与文件名不匹配')
    return {k: convert(k, stem[match.start(k):match.end(k)], units[k]) for k in units}


def parse_name(path, pattern='', *, bare_uj='energy', candidates=None):
    if bare_uj not in ('energy', 'fluence'):
        raise ValueError('请选择脉冲能量或通量')
    path = Path(path)
    if pattern.strip():
        return template_fields(path.stem, pattern), []
    stem = re.sub(r'(?<!\d)((?:19|20)\d{2})-(\d\d)-(\d\d)(?!\d)', r'\1\2\3', path.stem)
    # Keep a dimensional unit together before splitting on word separators.
    stem = re.sub(r'(?<=J)\s+(?=cm(?:\^?-?2|⁻²|²))', '', stem, flags=re.I)
    stem = re.sub(r'(?<=\d)\s+(?=' + UNIT + r'(?![a-z]))', '', stem, flags=re.I)
    stem = re.sub(r'(?<![a-z0-9])(' + PREFIX + r')[_ =-]+(?=\d)', r'\1', stem, flags=re.I)
    tokens = re.split(r'[_\s,，;]+|(?<=[^\s_])-(?=(?:\d+(?:[.p]\d+)?[a-zA-Zµμ°℃]|(?:exc?|pump|spot|rep|run)\d|(?:TA|TRPL|HH|HV|VH|VV|par|perp)(?:[_\s-]|$)))', stem, flags=re.I)
    meta, notes, conflicts, sample, tags = {}, [], set(), [], []
    def add(key, raw, unit=''):
        try:
            value = convert(key, raw, unit)
        except ValueError as exc:
            notes.append(str(exc))
            return
        if key in conflicts:
            return
        if key in meta and meta[key] != value:
            conflicts.add(key)
            meta.pop(key)
            notes.append(FIELDS[key] + '有多个值，请确认')
        else:
            meta[key] = value

    started = False
    for part in filter(None, tokens):
        word = part.lower()
        m = re.fullmatch(f'({PREFIX})?({NUMBER})({UNIT})', normal(part), re.I)
        if m:
            prefix, val, unit = m.groups()
            key = quantity(unit)
            if key == 'energy_uJ' and (prefix or '').lower() in ('fluence', '通量'):
                key = 'fluence_uJcm2'
            elif key == 'energy_uJ' and unit.lower() == 'uj':
                if bare_uj == 'fluence':
                    key = 'fluence_uJcm2'
                    notes.append('未标面积，按通量读取（可在导入设置中改为脉冲能量）')
                else:
                    notes.append('未标面积，按脉冲能量读取（可在导入设置中改为通量）')
            if key == 'excitation_nm' and (prefix or '').lower() not in ('ex', 'exc', 'pump', '激发'):
                try:
                    value = convert(key, val, unit)
                except ValueError as exc:
                    notes.append(str(exc))
                else:
                    if candidates is not None and value not in candidates:
                        candidates.append(value)
                    notes.append(f'候选 {display(value)} nm，未指定用途')
                    started = True
                continue
            if key == 'spot_um' and not prefix:
                notes.append('未注明光斑，忽略 ' + part)
            else:
                add(key, val, unit)
        elif (m := re.fullmatch(r'(?:exc?|pump|激发)(\d{3,4})', word)):
            add('excitation_nm', m[1])
        elif word in POL:
            add('polarization', word)
        elif word in ENV:
            add('environment', word)
        elif re.fullmatch(r'(?:19|20)\d{6}', part):
            add('date', part)
            continue
        elif (m := re.fullmatch(r'(rep|run)(\d+)', word)):
            add(m[1], m[2])
        elif word in ('ta','trpl','kerr','pl','tr','data','scan'):
            continue
        elif word in ('fresh', 'annealed') or started:
            tags.append(part)
        elif part.isdigit() and not sample:
            add('run', part)
        else:
            sample.append(part)
            continue
        started = True
    if sample:
        meta['sample'] = '_'.join(sample)
    if tags:
        meta['tags'] = '_'.join(tags)
    if 'power_mW' in meta and 'energy_uJ' in meta:
        notes.append('功率与脉冲能量均已记录')
    return meta, notes


def suggested(rows):
    """Infer a sweep only where a single varying condition is identifiable."""
    buckets = {}
    for i, (kind, meta) in enumerate(rows):
        known = tuple(k for k in CONDITIONS if meta.get(k) not in ('', None))
        buckets.setdefault((kind, meta.get('sample'), meta.get('group'), known), []).append(i)
    result = [''] * len(rows)
    for indices in buckets.values():
        changes = [a for a, (key, _, _) in AXES.items() if a not in ('sample', 'rep')
                   and len({rows[i][1].get(key) for i in indices} - {None, ''}) > 1]
        if len(changes) == 1:
            axis = changes[0]
            for i in indices:
                if rows[i][1].get(AXES[axis][0]) not in (None, ''):
                    result[i] = axis
    return result


def point(meta, axis):
    return meta.get(AXES[axis][0]) if axis in AXES else None


def axis_text(axis):
    if axis not in AXES:
        return '未分组'
    _, title, unit = AXES[axis]
    return f'{title} ({unit})' if unit else title


def kind_key(entry):
    opts = entry.import_options
    signal = opts.get('signal', {})
    return (entry.importer, opts.get('kind', 'TRPL' if entry.importer == 'kerr_h5' else 'TA'),
            signal.get('name', 'ΔA'), signal.get('unit', 'mOD'))


UNGROUPED = '未分组'


def group_name(meta):
    """The 系列名 of a dataset ('' for none; the name 未分组 is the plain ungrouped group)."""
    name = display(meta.get('group'))
    return '' if name == UNGROUPED else name


def group_key(e, override=None):
    """((axis, kind, constants), point value) of the group an entry falls in. Data without a series axis (or
    without a value on it) are ungrouped; ungrouped data with a 系列名 form a group of that name."""
    axis = e.series if override is None else override
    value = point(e.meta, axis)
    if value is None and axis == e.series:
        value = e.series_value
    if axis not in AXES or value in ('', None):
        name = group_name(e.meta)
        return ('', (), (('group', name),) if name else ()), None
    constants = tuple((k, display(e.meta[k])) for k in CONDITIONS
                      if k != AXES[axis][0] and e.meta.get(k) not in ('', None))
    return (axis, kind_key(e), constants), value


def group_title(key):
    axis, kind, constants = key
    if not axis:
        return dict(constants).get('group') or UNGROUPED
    fields = [v + UNITS.get(k, '') for k, v in constants]
    if kind[0] == 'matrix' and (kind[2], kind[3]) != ('ΔA', 'mOD'):
        fields.insert(0, f'{kind[2]} {kind[3]}'.strip())
    return ' · '.join([AXES[axis][1] + '系列', kind[1], *fields])


def group_names(entries):
    return {dict(group_key(e)[0][2]).get('group', '') for e in entries} - {''}


def batch_group(entries, taken=()):
    """The 系列名 for the ungrouped data of a new import batch: none while no data are in the plain 未分组 group,
    else the first free '未分组 N' (N ≥ 2), so each batch starts as its own group."""
    if not any(group_key(e)[0] == ('', (), ()) for e in entries):
        return ''
    used = group_names(entries) | set(taken)
    n = 2
    while f'{UNGROUPED} {n}' in used:
        n += 1
    return f'{UNGROUPED} {n}'


def group_entries(entries, override=None):
    """Each point retains its original index. A view never copies an Entry or its data."""
    groups = {}
    for i, e in enumerate(entries):
        key, value = group_key(e, override)
        groups.setdefault(key, []).append((i, value))
    for key, items in groups.items():
        axis = key[0]
        title = group_title(key)
        def order(pair):
            v = pair[1]
            return (0, float(v)) if isinstance(v, (int,float)) or str(v).isdigit() else (1, str(v))
        yield axis, title, sorted(items, key=order)
