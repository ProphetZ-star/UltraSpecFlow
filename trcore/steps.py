"""Processing steps and the recipe that chains them.

A step is a pure function Dataset → Dataset with keyword parameters; it never changes its input and adds one
log line saying what it did and what it found. A recipe is an ordered list of {step, params, enabled}; it is
saved as JSON, can be re-applied to any number of datasets, and is the only way processing happens, so what a
view shows, what a fit uses and what a figure exports are the same data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, rank_filter

from .model import Dataset, _quiet, AUX_ROUND_T, AUX_ROUND_T_WL

HC_EV_NM = 1239.841984


# Physical stages, run in this order. The order inside a stage is fixed too (the order the steps are defined
# below), so a recipe is a set of switched-on steps with parameters, never an ordering the user can get wrong:
# no pre-t0 background before time zero is known, no denoising before masking, no binning after nm → eV.
#   calibration instrument corrections of the raw counts: recorded background, then intensity response R(λ)
#   quality     which rounds and points count
#   time        time zero and chirp (these set the time axis per column; they never resample the data)
#   background  offsets, measured relative to each column's time zero
#   region      masks and crops
#   grid        binning, denoising, units and axis conversions
STAGES = ('calibration', 'quality', 'time', 'background', 'region', 'grid')
STAGE_TITLES = {'calibration': '仪器校正', 'quality': '质量筛选', 'time': '时间零点与啁啾', 'background': '背景',
                'region': '区域', 'grid': '网格与单位'}


@dataclass(frozen=True)
class Step:
    name: str
    func: object
    title: str                  # 界面上显示的中文名
    stage: str
    defaults: dict
    kinds: tuple = ('TA', 'TRPL')
    once: bool = True           # at most one entry of this step per recipe
    order: int = 0              # position in the fixed run order


STEPS: dict[str, Step] = {}


def step(name, title, stage, kinds=('TA', 'TRPL'), once=True, **defaults):
    if stage not in STAGES:
        raise ValueError(stage)
    def register(func):
        STEPS[name] = Step(name, func, title, stage, defaults, kinds, once)
        return func
    return register


def _take_aux(ds, ti=None, wi=None) -> dict:
    """aux cut or reordered with the data: ti selects delays, wi selects or reorders columns."""
    out = {}
    for k, v in ds.aux.items():
        a = np.asarray(v)
        if k in AUX_ROUND_T:
            out[k] = a[:, ti] if ti is not None else a
        elif k in AUX_ROUND_T_WL:
            b = a[:, ti] if ti is not None else a
            out[k] = b[:, :, wi] if wi is not None else b
        elif k != 'irf' and a.ndim == 1 and len(a) == len(ds.wl) and wi is not None:
            out[k] = a[wi]
        else:
            out[k] = v
    return out


def run_rank(name: str) -> tuple:
    """Where a step runs: by stage, then by its place in the stage's fixed order."""
    return STAGES.index(STEPS[name].stage), STEP_ORDER.index(name)


# ---- calibration (Kerr-gated TRPL: the importer leaves these to the recipe so they stay changeable) ----------

def _bad_columns(spectrum, threshold, size=5):
    """Columns of one spectrum that stand out from their neighbours on both sides by more than `threshold` times
    the local scale, and are at most two pixels wide (a nearest neighbour must look normal: a feature three or
    more pixels wide is a spectral feature, not a pixel)."""
    m = np.asarray(spectrum, float)[None, None, :]
    resid, peak, around = _narrow(m, size)
    scale = np.maximum(_local_scale(resid, 8 * size + 1), _step_floor(m, size))[0, 0]
    peak, around, m = peak[0, 0], around[0, 0], m[0, 0]
    with np.errstate(invalid='ignore'):
        hit = np.abs(peak) > float(threshold) * scale
    out = []
    for j in np.flatnonzero(hit):
        dev = abs(m[j] - around[j])
        normal = [abs(m[k] - around[j]) < 0.5 * dev for k in (j - 1, j + 1) if 0 <= k < len(m) and np.isfinite(m[k])]
        if any(normal):
            out.append(int(j))
    return out


@step('fix_bad_pixels', '坏像素修补', 'calibration', threshold=8.0)
def fix_bad_pixels(ds, threshold=8.0):
    """Repair detector pixels that read wrong in every frame (a dead or weak pixel, a hot pixel). They stand out
    from their neighbours by about the same amount at every delay, in every round and in the recorded
    background, so neither the background subtraction nor despike (which compares rounds) removes them.
    Found as one- or two-pixel outliers, on both sides, of the mean spectrum over the rounds in use and all
    delays, and of the recorded background when the file has one, at more than `threshold` times the local
    scale (the larger of the local noise and the local point-to-point variation: smooth peaks are kept).
    Each bad column is replaced, in the data and in the recorded background alike, by linear interpolation in
    wavelength between the nearest good columns on either side (the nearest good one at an end)."""
    use = np.asarray(ds.round_used, bool)
    with _quiet():
        values = ds.data if use.all() else ds.data[use]
        mean = np.nanmean(values.reshape(-1, len(ds.wl)), axis=0)
    bad = set(_bad_columns(mean, threshold))
    if 'background' in ds.aux:
        bad |= set(_bad_columns(np.asarray(ds.aux['background'], float), threshold))
    bad = sorted(bad)
    if not bad:
        return ds.with_(f'Bad pixels: none found ({threshold:g} × local scale)')
    good = np.setdiff1d(np.arange(len(ds.wl)), bad)
    order = np.argsort(ds.wl[good])
    gw = ds.wl[good][order]

    def repair(a):                      # last axis = columns
        a = np.array(a, float, copy=True, order='C')
        flat = a.reshape(-1, a.shape[-1])
        cols = good[order]
        if not len(gw) or not np.isfinite(ds.wl).all() or np.any(np.diff(gw) <= 0):
            for row in flat:
                row[bad] = np.interp(ds.wl[bad], gw, row[cols])
            return a
        # The bracketing detectors are identical for every frame.
        for j in bad:
            x = ds.wl[j]
            i = np.searchsorted(gw, x)
            if i == 0 or i == len(gw):
                flat[:, j] = flat[:, cols[0 if i == 0 else -1]]
                continue
            lo, hi = flat[:, cols[i-1]], flat[:, cols[i]]
            with np.errstate(invalid='ignore', over='ignore'):
                y = lo + (hi - lo) / (gw[i] - gw[i-1]) * (x - gw[i-1])
            for r in np.flatnonzero(~np.isfinite(y)):
                y[r] = np.interp(x, gw[i-1:i+1], flat[r, cols[i-1:i+1]])
            flat[:, j] = y
        return a

    aux = dict(ds.aux)
    if 'background' in aux:
        aux['background'] = repair(aux['background'])
    where = ', '.join(f'{ds.wl[j]:.2f}' for j in bad[:12]) + (' …' if len(bad) > 12 else '')
    return ds.with_(f'Bad pixels: {len(bad)} column(s) repaired by interpolation from their neighbours '
                    f'(at {where} {ds.wl_unit}; {threshold:g} × local scale)', data=repair(ds.data), aux=aux)


@step('subtract_recorded_background', '扣除记录背景', 'calibration', kinds=('TRPL',), source='auto')
def subtract_recorded_background(ds, source='auto'):
    """Subtract the background the instrument recorded: 'recorded' (the background spectrum, raw counts per
    exposure), 'frame_baseline' (each frame's lowest-5 % baseline, averaged like the data) or 'auto' (recorded if
    the file has one, else the frame baseline). Values stay in counts per second."""
    exposure = float(ds.meta.get('exposure_s') or 1.0)
    if source == 'auto':
        source = 'recorded' if 'background' in ds.aux else 'frame_baseline'
    if source == 'recorded':
        if 'background' not in ds.aux:
            raise ValueError('The file has no recorded background')
        base = np.asarray(ds.aux['background'], float)[None, None, :] / exposure
        note = 'Subtracted the recorded background spectrum'
    elif source == 'frame_baseline':
        if 'frame_baseline' not in ds.aux:
            raise ValueError('No frame baselines (import the raw frames again)')
        base = np.asarray(ds.aux['frame_baseline'], float)[:, :, None] / exposure
        note = 'Subtracted each frame\'s lowest-5 % baseline (mean over the frames of each point)'
    else:
        raise ValueError("source must be 'auto', 'recorded' or 'frame_baseline'")
    return ds.with_(note, data=ds.data - base, meta={**ds.meta, 'background_subtracted': source})


def response_ranges(wl, response, fraction):
    finite = np.isfinite(response)
    if not finite.any():
        return []
    valid = finite & (response > max(0., float(fraction or 0) * np.max(response[finite])))
    edges = np.diff(np.r_[False, valid, False].astype(int))
    return [[float(wl[a]), float(wl[b-1])] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


@step('apply_response', '强度响应校正 R(λ)', 'calibration', kinds=('TRPL',), file=None, min_fraction=0.05)
def apply_response(ds, file=None, min_fraction=0.05):
    """Divide by the intensity response R(λ): the one stored in the file, or a two-column file (wavelength in
    nm, response) given here, interpolated onto the wavelengths. Pixels where R is undefined or below
    min_fraction of its maximum become NaN (Kerr Studio's rule for the responses it builds: dividing by a tiny R
    only amplifies noise).
    The signal unit becomes a.u. Without either, nothing changes (the log says so), so the Kerr template works
    on files without a response too."""
    if file:
        from .io.matrix import read_columns
        rw, rv = read_columns(file)
        order = np.argsort(rw)
        r = np.interp(ds.wl, rw[order], rv[order], left=np.nan, right=np.nan)
        note = f'Divided by the intensity response from {Path(file).name}'
    else:
        if 'response' not in ds.aux:      # a template step on a file without one: say so, change nothing
            return ds.with_('Intensity response: none stored with the data and no file given; not applied')
        r = np.asarray(ds.aux['response'], float)
        note = 'Divided by the intensity response stored with the data'
    peak = np.nanmax(r) if np.isfinite(r).any() else np.nan
    if not peak > 0:
        raise ValueError('The intensity response is not positive anywhere')
    good = np.isfinite(r) & (r > float(min_fraction or 0) * peak) & (r > 0)
    data = np.full_like(ds.data, np.nan)
    data[:, :, good] = ds.data[:, :, good] / r[good]
    from .model import Signal
    return ds.with_(note + f' ({int((~good).sum())} pixel(s) without a response or below {min_fraction:g} of its '
                           f'peak set to NaN)', data=data,
                    meta={**ds.meta, 'import_quality': {**ds.meta.get('import_quality', {}),
                          'response_ranges': response_ranges(ds.wl, r, min_fraction)}},
                    signal=Signal(ds.signal.name, 'a.u.'), aux={**ds.aux, 'response_used': r})


# ---- quality -------------------------------------------------------------------------------------------------

def round_correlation(ds: Dataset) -> np.ndarray:
    """Pearson correlation of each round with the median of all rounds, over points finite in both."""
    return ds.round_correlations.copy()


def _round_reference(data):
    # Use contiguous sample vectors for median selection. Only columns
    # containing NaN require the more expensive missing-value reduction.
    flat = data.reshape(len(data), -1)
    ref = np.empty(flat.shape[1])
    for start in range(0, len(ref), 8192):
        chunk = flat[:, start:start+8192].T.copy()
        missing = np.isnan(chunk).any(axis=1)
        with _quiet():
            part = ref[start:start+len(chunk)]
            if missing.any():
                part[missing] = np.nanmedian(chunk[missing], axis=1)
            part[~missing] = np.median(chunk[~missing], axis=1, overwrite_input=True)
    return ref


def _correlations(data):
    flat = data.reshape(len(data), -1)
    ref = _round_reference(data)
    out = np.full(len(data), np.nan)
    valid = np.isfinite(ref)
    for r, row in enumerate(flat):
        ok = valid & np.isfinite(row)
        if ok.sum() <= 2:
            continue
        a, b = (row, ref) if ok.all() else (row[ok], ref[ok])
        a, b = a - a.mean(), b - b.mean()
        # Avoid starting a threaded BLAS matrix product for each two-row covariance.
        aa, ab, bb = (np.einsum('i,i->', x, y) for x, y in ((a, a), (a, b), (b, b)))
        if aa > 0 and bb > 0:
            out[r] = np.clip(ab / np.sqrt(aa) / np.sqrt(bb), -1, 1)
    return out


@step('select_rounds', '轮次 / 扫描选择', 'quality', rounds=None, min_correlation=None)
def select_rounds(ds, rounds=None, min_correlation=None):
    used = np.ones(ds.n_rounds, bool)
    if rounds is not None:
        used = np.isin(np.arange(ds.n_rounds), list(rounds))
    if not used.any():
        raise ValueError('No round left: relax the selection')
    corr = round_correlation(ds)
    unmet = None
    unknown = 0
    if min_correlation is not None and ds.n_rounds > 1:
        # Different dot-product reductions can differ at the last bits.
        # At a selection boundary retain the previous np.corrcoef decision.
        close = np.flatnonzero(np.isclose(corr, float(min_correlation), atol=1e-12, rtol=0))
        if close.size:
            ref = _round_reference(ds.data)
            for i in close:
                row = ds.data[i].ravel()
                ok = np.isfinite(row) & np.isfinite(ref)
                corr[i] = np.corrcoef(row[ok], ref[ok])[0, 1]
        finite = np.isfinite(corr)
        keep = used & finite & (corr >= float(min_correlation))
        unknown = int((used & ~finite).sum())
        measurable = int((used & finite).sum())
        if keep.any():
            used = keep
        else:
            # No measurable pass. Preserve the selection, including any manual exclusions.
            best = np.max(corr[used & finite]) if (used & finite).any() else None
            unmet = (float(min_correlation), best)
    dropped = [r for r in range(ds.n_rounds) if not used[r]]
    corr_txt = ', '.join(f'#{r + 1}: {c:.3f}' for r, c in enumerate(corr) if np.isfinite(c))
    out = ds.with_(f'Rounds used {len(ds.data) - len(dropped)}/{ds.n_rounds}'
                   + (f', dropped {", ".join("#" + str(r + 1) for r in dropped)}' if dropped else '')
                   + (f'; correlation with median {corr_txt}' if ds.n_rounds > 1 else ''), round_used=used)
    if unknown:
        note = (f'轮次筛选：{measurable} 轮可计算相关系数，{unknown} 轮无法计算，{int(keep.sum())} 轮达标。'
                + ('无法评估轮次质量，未按阈值剔除，请检查信号和缺失值。' if not measurable else ''))
        out = out.with_(f'Round correlations: {measurable} measurable, {unknown} undefined, {int(keep.sum())} passed',
                        meta={**out.meta, 'warnings': [*out.meta.get('warnings', []), note]})
    if unmet:
        limit, best = unmet
        if best is None:
            return out.with_(f'Correlation threshold {limit:g} not applied: no measurable correlations')
        out = out.with_(f'Correlation threshold {limit:g} not applied: no round reaches it (best {best:.3f}); '
                        f'the signal may be too weak',
                        meta={**out.meta, 'warnings': list(out.meta.get('warnings', [])) +
                              [f'轮次筛选：没有轮次的相关系数达到 {limit:g}（最高 {best:.3f}），可能信号太弱；'
                               f'本次未按相关系数剔除轮次']})
    return out


WEIGHTINGS = ('frames', 'rounds')
SATURATIONS = ('window', 'pixel')


@step('round_average', '轮次合并与饱和规则', 'quality', weighting='frames', saturation='window')
def round_average(ds, weighting='frames', saturation='window'):
    """How rounds are pooled and how saturation removes points (both matter only with several rounds or with
    saturated pixels; the data are not changed here, the rule is recorded and used by every mean and cut):
      weighting  'frames'  every kept frame counts once (Kerr Studio): a round with 3 frames at a delay weighs
                           3× one with 1 frame;  'rounds'  each round's mean counts once.
      saturation 'window'  a kinetics window drops the whole point of a round when any pixel inside it was
                           saturated (Kerr Studio);  'pixel'  only the saturated pixels are dropped.
    Spectra and maps always drop saturated pixels only."""
    if weighting not in WEIGHTINGS or saturation not in SATURATIONS:
        raise ValueError(f'weighting must be one of {WEIGHTINGS}, saturation one of {SATURATIONS}')
    notes = []
    if 'frame_counts' in ds.aux:
        fc = np.asarray(ds.aux['frame_counts'])
        notes.append(f'rounds pooled by {"frame" if weighting == "frames" else "round (equal weight)"}; '
                     f'frames per point {int(fc.min())}–{int(fc.max())}')
    else:
        notes.append('no frame counts with this data: rounds weighted equally')
    if 'saturated' in ds.aux:
        n = int(np.asarray(ds.aux['saturated']).any(axis=2).sum())
        notes.append(f'{n} saturated point(s); kinetics drop ' + ('the whole point of the round in a window with a '
                     'saturated pixel' if saturation == 'window' else 'saturated pixels only'))
    return ds.with_('Round average: ' + '; '.join(notes),
                    meta={**ds.meta, 'round_weighting': weighting, 'saturation': saturation})


def _local_scale(dev, window, pool_rounds=False):
    """Robust noise scale at every point of `dev` (rounds, delays, spectral): 1.4826 × the median |dev| in
    blocks of `window` pixels along the spectrum (and over all rounds when `pool_rounds`), linearly
    interpolated between block centres. Noise follows the signal (shot noise is larger on a PL peak), so one
    number per spectrum would flag ordinary noise where the signal is strong. Floored by the spectrum's
    typical non-zero |dev|, so data stored in coarse steps (many exact zeros) do not get a scale of zero."""
    a = np.abs(np.asarray(dev, float))
    nr, nt, n = a.shape
    nb = max(1, int(np.ceil(n / window)))
    blocks = np.pad(a, [(0, 0), (0, 0), (0, nb * window - n)], constant_values=np.nan).reshape(nr, nt, nb, window)
    with _quiet():
        if pool_rounds:
            med = np.nanmedian(blocks.transpose(1, 2, 0, 3).reshape(nt, nb, nr * window), axis=-1)[None]
        else:
            med = np.nanmedian(blocks, axis=-1)                                     # (nr, nt, nb)
        floor = np.nanmedian(np.where(a > 0, a, np.nan), axis=-1, keepdims=True)
    # block centres -> every pixel (the last block may be short: its centre is the middle of what it holds)
    centres = np.arange(nb) * window + (window - 1) / 2
    centres[-1] = ((nb - 1) * window + n - 1) / 2
    pos = np.interp(np.arange(n), centres, np.arange(nb)) if nb > 1 else np.zeros(n)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, nb - 1); f = pos - lo
    med = np.where(np.isfinite(med), med, 0.0)
    local = med[..., lo] * (1 - f) + med[..., hi] * f
    return 1.4826 * np.maximum(local, np.nan_to_num(floor, nan=np.inf))


def _round_medians(x):
    # Sort once per detector point. Removing x moves rank k to k+1 exactly
    # when x is at or below rank k (ties have identical values).
    ordered = np.sort(x, axis=0)
    count = np.sum(~np.isnan(x), axis=0)

    def at(k):
        return np.take_along_axis(ordered, np.maximum(k, 0)[None], axis=0)[0]

    def without(k):
        v = at(k)
        return np.where(x <= v, at(k+1), v)

    ref = (at((count-1)//2) + at(count//2)) / 2
    mid = without((count-1)//2)
    others = np.where(count % 2, (without((count-2)//2) + mid) / 2, mid)
    return ref, np.where(np.isnan(x), ref, others)


def _median_four(b, c, d, e):
    low = np.maximum(np.minimum(b, c), np.minimum(d, e))
    high = np.minimum(np.maximum(b, c), np.maximum(d, e))
    return (low + high) / 2


def _narrow(a, size, *, padded=False, need='both'):
    """The narrow part of `a` along the spectrum (last axis), for spike tests. Returns (resid, peak, around):
      around  the median of the `size - 1` nearest neighbours, the point itself left out (a point that is its
              own median would give a residual of exactly 0, about 1 time in `size`, and drag the noise scale down)
      resid   a - around: what the noise scale is measured on
      peak    how far the point stands out from BOTH sides, signed (each side: the median of the `size - 1`
              points next to it, so a second spike close by does not hide the first), and 0 when the sides
              disagree in sign: a step edge stands out from one side only and is not a spike.
    At the ends a side may be short or missing; a missing side is skipped. NaN points are left out and stay NaN."""
    h, w = size // 2, size - 1
    a = np.asarray(a, float)
    finite = np.isfinite(a)
    # Keep the original edge convention across all blocks of an acquisition.
    # With missing data use shorter windows at the ends, otherwise mirror.
    sparse = padded or not finite.all()
    if sparse or size == 5:
        mode = dict(constant_values=np.nan) if sparse else dict(mode='reflect')
        pad = np.pad(a, [(0, 0)] * (a.ndim-1) + [(w, w)], **mode)

        def med(offsets):
            cols = [pad[..., m:m+a.shape[-1]] for m in offsets]
            if len(cols) == 4:
                result = _median_four(*cols)
                if not sparse:
                    return result
                missing = np.isnan(result)
            else:
                missing = np.isnan(cols[0])
                for col in cols[1:]:
                    missing |= np.isnan(col)
                result = np.empty_like(a)
                if not missing.all():
                    values = np.stack([col[~missing] for col in cols], axis=-1)
                    result[~missing] = np.median(values, axis=-1, overwrite_input=True)
            if missing.any():
                with _quiet():
                    values = np.stack([col[missing] for col in cols], axis=-1)
                    result[missing] = np.nanmedian(values, axis=-1, overwrite_input=True)
            return result
    else:
        def med(cols):
            fp = np.zeros((1,) * (a.ndim - 1) + (2 * w + 1,), bool)
            fp[..., cols] = True
            k = len(cols)
            upper = rank_filter(a, k // 2, footprint=fp, mode='mirror')
            return upper if k % 2 else (upper + rank_filter(a, k // 2 - 1, footprint=fp, mode='mirror')) / 2

    around = None
    if need != 'height':
        around = med(list(range(w - h, w)) + list(range(w + 1, w + 1 + h)))
        if need == 'noise':
            return np.where(finite, a - around, np.nan), None, around
    left, right = med(list(range(w))), med(list(range(w + 1, 2 * w + 1)))
    return _peak_parts(a, finite, around, left, right)


def _peak_parts(a, finite, around, left, right):
    dl, dr = a - left, a - right
    dl = np.where(np.isnan(dl), dr, dl); dr = np.where(np.isnan(dr), dl, dr)        # a missing side: the other
    peak = np.where(np.sign(dl) == np.sign(dr), np.sign(dl) * np.minimum(np.abs(dl), np.abs(dr)), 0.0)
    return None if around is None else np.where(finite, a - around, np.nan), np.where(finite, peak, np.nan), around


def _step_floor(a, size):
    """A lower bound of the noise scale: 1.4826 × the median |point-to-point difference| / √2 over the 4·size+1
    pixels around each point. About the noise for noisy data; for smooth data with little or no noise
    (simulated, smoothed elsewhere, or a round that differs from the others by a scale factor) it follows the
    slope of the nearby flanks, so the curvature of a peak top is not taken for a spike. Centred and short, so
    a peak top a few pixels wide is not judged by the flat tails far away."""
    step = np.abs(np.diff(a, axis=-1, append=a[..., -1:])) / np.sqrt(2)
    # A 1-D sliding median reuses the previous window. Reflect each spectrum
    # separately before flattening so windows never include an adjacent trace.
    radius = 2 * size
    step = np.nan_to_num(step)
    if radius >= step.shape[-1]:
        return 1.4826 * median_filter(step, size=(1,) * (a.ndim-1) + (2*radius+1,), mode='mirror')
    padded = np.pad(step, [(0, 0)] * (step.ndim-1) + [(radius, radius)], mode='reflect')
    med = median_filter(padded.ravel(), size=2*radius+1).reshape(padded.shape)
    return 1.4826 * med[..., radius:-radius]


@step('despike', '去尖峰', 'quality', size=5, threshold=6.0)
def despike(ds, size=5, threshold=6.0, *, cancel=None):
    """Replace isolated spikes (cosmic rays, hot pixels) and nothing else. A spike is narrow (one or two pixels
    along the spectrum) and more than `threshold` local robust standard deviations high.
    With three or more rounds in use, height is measured on a point's difference from the median of all rounds
    in use, against the same difference at its neighbours along the spectrum: a round that differs over a broad
    band is left alone (dropping rounds is the round selection's job). A spike is replaced by the median of the
    other rounds. With fewer rounds the rounds cannot vote: height is measured on the spectrum itself against
    its neighbours, and the median of the `size - 1` neighbours replaces a spike. The noise scale is at least
    the local point-to-point variation, so the top of a smooth peak in data with little noise is kept. In both cases the point must
    stand out from the neighbours on both sides, in the same direction, so a step edge is not a spike.
    The noise scale is local (blocks of 8·size+1 pixels), so the larger noise on a strong signal is not taken
    for spikes. Rounds not in use are left as they are."""
    size = max(3, int(size) | 1)
    thr = float(threshold)
    data = ds.data.copy()
    finite = np.isfinite(data)
    window = 8 * size + 1
    use = np.flatnonzero(ds.round_used)
    if len(use) >= 3:
        # Only the spectral axis and the round axis interact. Bound scratch
        # storage by processing complete spectra in independent delay blocks.
        block = max(1, 600_000 // (len(use)*data.shape[-1]))
        padded = not all(finite[i].all() for i in use)
        replaced = 0
        for start in range(0, data.shape[1], block):
            if cancel is not None and cancel.is_set():
                raise InterruptedError('已取消处理')
            sl = slice(start, start+block)
            x = data[use, sl]
            ref, others = _round_medians(x)
            height = _narrow(x - ref, size, padded=padded, need='height')[1]
            dev = x - others
            noise = _narrow(dev, size, padded=padded, need='noise')[0]
            scale = np.maximum(_local_scale(noise, window, pool_rounds=True), _step_floor(dev, size))
            spikes = np.isfinite(x) & (np.abs(height) > thr * scale)
            x[spikes] = others[spikes]
            data[use, sl] = x
            replaced += int(spikes.sum())
        how = f'rounds compared ({len(use)} in use)'
    else:
        resid, height, around = _narrow(data, size)
        scale = np.maximum(_local_scale(resid, window), _step_floor(data, size))
        spikes = finite & (np.abs(height) > thr * scale)
        data[spikes] = around[spikes]
        replaced, how = int(spikes.sum()), 'along each spectrum'
    share = replaced / max(int(finite.sum()), 1)
    return ds.with_(f'Despike ({how}): {replaced} point(s) replaced ({100 * share:.2g} %; window {size}, {thr:g} σ local)',
                    data=data)


@step('mask_wavelengths', '光谱区域掩膜', 'region', ranges=[[395.0, 405.0]])
def mask_wavelengths(ds, ranges=((395.0, 405.0),)):
    data = ds.data.copy(); hit = np.zeros(len(ds.wl), bool)
    for lo, hi in ranges:
        hit |= (ds.wl >= min(lo, hi)) & (ds.wl <= max(lo, hi))
    data[:, :, hit] = np.nan
    spans = ', '.join(f'{min(a, b):g}–{max(a, b):g}' for a, b in ranges)
    return ds.with_(f'Masked {int(hit.sum())} column(s) in {spans} {ds.wl_unit}', data=data)


@step('crop', '裁剪', 'region', t_min=None, t_max=None, wl_min=None, wl_max=None)
def crop(ds, t_min=None, t_max=None, wl_min=None, wl_max=None):
    """Keep the delays and columns inside the ranges. The time range is in physical time (each column's own
    t0(λ) taken off), so with a chirp the kept rectangle has points outside the range: those become NaN."""
    wi = np.ones(len(ds.wl), bool)
    phys = ds.t[:, None] - ds.t_shift[None, :]          # physical time of every point
    inside = np.ones(phys.shape, bool)
    if t_min is not None: inside &= phys >= t_min
    if t_max is not None: inside &= phys <= t_max
    if wl_min is not None: wi &= ds.wl >= wl_min
    if wl_max is not None: wi &= ds.wl <= wl_max
    ti = inside[:, wi].any(axis=1) if wi.any() else inside.any(axis=1)
    if ti.sum() < 2 or wi.sum() < 1:
        raise ValueError('Crop leaves no data')
    data = np.where(inside[None], ds.data, np.nan)[:, ti][:, :, wi]
    outside = int((~inside[ti][:, wi]).sum())
    return ds.with_(f'Cropped to {ti.sum()} delays × {wi.sum()} columns'
                    + (f'; {outside} point(s) per round outside the physical time range set to NaN' if outside else ''),
                    t=ds.t[ti], wl=ds.wl[wi], data=data, aux=_take_aux(ds, ti, wi))


# ---- background and time zero -----------------------------------------------------------------------------

@step('subtract_pre_t0', '扣除零点前背景', 'background', t_min=None, t_max=-0.5)
def subtract_pre_t0(ds, t_min=None, t_max=-0.5):
    """Per round and column, subtract the mean of the delays before time zero. The window is in physical time,
    i.e. relative to each column's own t0(λ) when a chirp is set, so a chirped coherent artefact stays out."""
    phys = ds.t[:, None] - ds.t_shift[None, :]
    sel = phys <= t_max
    if t_min is not None:
        sel &= phys >= t_min
    counts = sel.sum(axis=0)
    if not counts.any():     # a template step on data without negative delays: say so, change nothing
        return ds.with_(f'Pre-t0 background: no delays at or before {t_max} {ds.t_unit}; NOT subtracted '
                        f'(set the window or switch the step off for this dataset)',
                        meta={**ds.meta, 'warnings': list(ds.meta.get('warnings', [])) +
                              [f'扣除零点前背景未执行：没有 ≤ {t_max:g} {ds.t_unit} 的延时']})
    with _quiet():
        base = np.nanmean(np.where(sel[None], ds.data, np.nan), axis=1, keepdims=True)
    base = np.nan_to_num(base, nan=0.0)
    empty = int((counts == 0).sum())
    return ds.with_(f'Subtracted the mean of the delays up to {t_max} {ds.t_unit} before each column\'s t0 '
                    f'({int(counts.min())}–{int(counts.max())} delays per column, per round)'
                    + (f'; {empty} column(s) had none and were left as they were' if empty else ''),
                    data=ds.data - base)


@step('subtract_baseline', '扣除常数基线', 'background', percentile=5.0)
def subtract_baseline(ds, percentile=5.0):
    """A constant per spectrum: its `percentile` value (TRPL without a recorded background)."""
    with _quiet():
        base = np.nanpercentile(ds.data, percentile, axis=2, keepdims=True)
    return ds.with_(f'Subtracted each spectrum\'s {percentile:g}th percentile as a constant offset',
                    data=ds.data - np.nan_to_num(base))


@step('shift_time', '时间零点平移', 'time', t0=0.0)
def shift_time(ds, t0=0.0):
    return ds.with_(f'Time zero moved to {t0:g} {ds.t_unit}', t=ds.t - float(t0))


def chirp_curve(wl, coefficients, reference):
    """t0(λ) = Σ c_k (λ − reference)^k, coefficients from the constant upward."""
    x = np.asarray(wl, float) - float(reference)
    return np.polynomial.polynomial.polyval(x, np.asarray(coefficients, float))


@step('chirp', '啁啾校正', 'time', coefficients=[0.0], reference=550.0)
def chirp(ds, coefficients=(0.0,), reference=550.0):
    """Record t0(λ) as the per-column time shift (added to any shift already set). The data are not resampled:
    single and global fits use t − t0(λ) analytically; maps, spectra and exports resample through aligned()."""
    shift = chirp_curve(ds.wl, coefficients, reference)
    aux = dict(ds.aux); aux['t_shift'] = ds.t_shift + shift
    return ds.with_(f'Chirp set: t0(λ) spans {np.ptp(shift):.3g} {ds.t_unit} '
                    f'(order {len(coefficients) - 1}, reference {reference:g} {ds.wl_unit}); data not resampled', aux=aux)


def estimate_chirp(ds, t_window=(-1.0, 2.0), wl_step=10.0, smooth=3):
    """Candidate t0 points: in wavelength bins of `wl_step`, the delay of the steepest change of |Z| (the
    coherent artefact or the signal onset) inside `t_window`. Returns (wavelengths, t0, strength). With a chirp
    already set, the points measure what remains after it."""
    ds = ds.aligned()
    z = ds.z
    sel = (ds.t >= t_window[0]) & (ds.t <= t_window[1])
    t = ds.t[sel]
    if len(t) < 4:
        raise ValueError('Too few delays inside the chirp window')
    edges = np.arange(ds.wl.min(), ds.wl.max() + wl_step, wl_step)
    out_w, out_t, out_s = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        cols = (ds.wl >= lo) & (ds.wl < hi)
        if not cols.any():
            continue
        with _quiet():
            trace = np.nanmean(np.abs(z[sel][:, cols]), axis=1)
        if not np.isfinite(trace).sum() > 3:
            continue
        trace = np.nan_to_num(trace)
        if smooth > 1:
            trace = np.convolve(trace, np.ones(smooth) / smooth, mode='same')
        slope = np.gradient(trace, t)
        k = int(np.argmax(slope))
        out_w.append(float(ds.wl[cols].mean())); out_t.append(float(t[k])); out_s.append(float(slope[k]))
    return np.asarray(out_w), np.asarray(out_t), np.asarray(out_s)


def fit_chirp(wl, t0, order=3, reference=None, clip=3.0, iterations=5):
    """Polynomial t0(λ) through the points with iterative sigma clipping. Returns coefficients, reference, rms,
    and the inlier mask."""
    wl = np.asarray(wl, float); t0 = np.asarray(t0, float)
    reference = float(np.mean(wl)) if reference is None else float(reference)
    keep = np.isfinite(wl) & np.isfinite(t0)
    order = int(min(order, max(0, keep.sum() - 1)))
    coef = np.zeros(order + 1)
    for _ in range(iterations):
        coef = np.polynomial.polynomial.polyfit(wl[keep] - reference, t0[keep], order)
        resid = t0 - chirp_curve(wl, coef, reference)
        sd = np.std(resid[keep]) if keep.sum() > order + 1 else 0
        new = keep & (np.abs(resid) <= clip * sd) if sd > 0 else keep
        if new.sum() <= order or (new == keep).all():
            break
        keep = new
    resid = t0 - chirp_curve(wl, coef, reference)
    rms = float(np.sqrt(np.mean(resid[keep] ** 2))) if keep.any() else float('nan')
    return [float(c) for c in coef], reference, rms, keep


# ---- grid -----------------------------------------------------------------------------------------------------

@step('bin_wavelength', '波长分箱', 'grid', factor=2)
def bin_wavelength(ds, factor=2):
    f = int(factor)
    if f < 2:
        return ds.with_('Wavelength binning: factor 1, nothing changed')
    n = len(ds.wl) // f
    if n < 1:
        raise ValueError('Binning factor exceeds the number of columns')
    nr, nt = ds.n_rounds, len(ds.t)
    with _quiet():
        data = np.nanmean(ds.data[:, :, :n * f].reshape(nr, nt, n, f), axis=3)
        wl = ds.wl[:n * f].reshape(n, f).mean(axis=1)
        aux = {}
        for k, v in ds.aux.items():
            a = np.asarray(v)
            if k in AUX_ROUND_T_WL:
                aux[k] = a[:, :, :n * f].reshape(nr, nt, n, f).any(axis=3)
            elif k not in AUX_ROUND_T and k != 'irf' and a.ndim == 1 and len(a) == len(ds.wl):
                aux[k] = np.nanmean(a[:n * f].reshape(n, f), axis=1)
            else:
                aux[k] = v
    spread = float(np.ptp(ds.t_shift[:n * f].reshape(n, f), axis=1).max()) if ds.has_shift else 0.0
    meta = {**ds.meta, 'bin_t0_spread': max(spread, float(ds.meta.get('bin_t0_spread', 0.0)))}
    return ds.with_(f'Binned {f} columns → {n} columns'
                    + (f'; t0(λ) varies by up to {spread:.3g} {ds.t_unit} inside a bin (averaged: the onset is '
                       'broadened by that much)' if spread else ''), wl=wl, data=data, aux=aux, meta=meta)


@step('svd_denoise', 'SVD 降噪', 'grid', k=5)
def svd_denoise(ds, k=5):
    """Keep the first k singular components of each round. Columns that are NaN everywhere (masks) are left out
    of the decomposition; isolated NaN points are filled for it by linear interpolation along time and are
    NaN again afterwards, so the mask is unchanged."""
    k = int(k); data = ds.data.copy(); filled_total = 0
    for r in range(ds.n_rounds):
        m = data[r]; ok = np.isfinite(m)
        cols = ok.any(axis=0)
        sub = m[:, cols].copy()
        for j in range(sub.shape[1]):
            good = np.isfinite(sub[:, j])
            if not good.all():
                filled_total += int((~good).sum())
                sub[~good, j] = np.interp(ds.t[~good], ds.t[good], sub[good, j])
        u, s, vt = np.linalg.svd(sub, full_matrices=False)
        kk = min(k, len(s))
        out = np.full_like(m, np.nan)
        out[:, cols] = (u[:, :kk] * s[:kk]) @ vt[:kk]
        data[r] = np.where(ok, out, np.nan)
    return ds.with_(f'SVD denoise: kept {k} component(s); {filled_total} isolated NaN point(s) interpolated for the '
                    f'decomposition only', data=data, meta={**ds.meta, 'denoised': f'SVD k = {k}'})


@step('scale', '数值缩放', 'grid', factor=1000.0, unit='mOD')
def scale(ds, factor=1000.0, unit='mOD'):
    from .model import Signal
    return ds.with_(f'Scaled by {factor:g} → {unit}', data=ds.data * float(factor), signal=Signal(ds.signal.name, unit))


@step('to_energy', '波长 → 能量', 'grid', jacobian=False)
def to_energy(ds, jacobian=False):
    """Change the spectral axis from nm to eV. Values are unchanged unless jacobian is on: only a spectral
    density per nm (e.g. a radiometrically corrected PL spectrum) becomes a density per eV by
    I(E) = I(λ) λ² / hc, and its unit says so. Counts per pixel, ΔA and other per-channel values are not
    densities and keep their values."""
    if ds.wl_unit != 'nm':
        raise ValueError('Energy conversion needs a wavelength axis in nm')
    energy = HC_EV_NM / ds.wl
    order = np.argsort(energy)
    data = ds.data[:, :, order]
    note = 'Axis converted to photon energy (eV)'
    signal = ds.signal
    if jacobian:
        data = data * (ds.wl[order] ** 2 / HC_EV_NM)[None, None, :]
        from .model import Signal
        unit = signal.unit.replace(' nm⁻¹', '').replace('/nm', '')
        signal = Signal(signal.name, (unit + ' eV⁻¹').strip() if unit not in ('', 'a.u.') else 'a.u.')
        note += ' with the λ²/hc Jacobian (values are a density per eV)'
    else:
        note += '; values unchanged (per channel, not a spectral density)'
    return ds.with_(note, wl=energy[order], wl_unit='eV', data=data, signal=signal, aux=_take_aux(ds, None, order))


# ---- recipe ---------------------------------------------------------------------------------------------------

STEP_ORDER = list(STEPS)       # definition order = run order inside a stage


@dataclass
class Recipe:
    entries: list = field(default_factory=list)     # [{'step': name, 'params': {...}, 'enabled': True}]
    name: str = ''

    def add(self, name, enabled=True, **params):
        """Add a step at its place in the fixed order (or replace the existing entry of a once-only step)."""
        if name not in STEPS:
            raise ValueError(f'unknown step {name!r}')
        entry = dict(step=name, params=params, enabled=enabled)
        if STEPS[name].once:
            for i, e in enumerate(self.entries):
                if e['step'] == name:
                    self.entries[i] = entry
                    return self
        rank = run_rank(name)
        pos = len(self.entries)
        for i, e in enumerate(self.entries):
            if run_rank(e['step']) > rank:
                pos = i
                break
        self.entries.insert(pos, entry)
        return self

    def ordered(self) -> list:
        """The entries in run order."""
        return sorted(self.entries, key=lambda e: run_rank(e['step']))

    def check(self, kind: str | None = None) -> list[str]:
        """Problems that apply() would otherwise meet or silently work around."""
        out = []
        names = [e['step'] for e in self.entries]
        for n in set(names):
            if STEPS[n].once and names.count(n) > 1:
                out.append(f'{STEPS[n].title} appears {names.count(n)} times')
        if self.ordered() != self.entries:
            out.append('Steps are out of order; they run in the fixed stage order')
        if kind:
            out += [f'{STEPS[n].title} does not apply to {kind}' for n in names if kind not in STEPS[n].kinds]
        return out

    def apply(self, ds: Dataset, upto: int | None = None, skip=(), *, cancel=None) -> Dataset:
        """Run the enabled entries in run order (only the first `upto` of them, when given). `skip`: step names
        to leave out, e.g. skip=('svd_denoise',) so fits see the undenoised data."""
        for entry in self.ordered()[:upto]:
            if not entry.get('enabled', True) or entry['step'] in skip:
                continue
            s = STEPS[entry['step']]
            if ds.kind not in s.kinds:
                ds = ds.with_(f'{entry["step"]}: skipped (not for {ds.kind})')
                continue
            params = {**s.defaults, **entry.get('params', {})}
            if cancel is not None:
                if cancel.is_set():
                    raise InterruptedError('已取消处理')
                if s.name == 'despike':
                    params['cancel'] = cancel
            ds = s.func(ds, **params)
        return ds

    def to_json(self) -> str:
        return json.dumps(dict(name=self.name, entries=self.entries), ensure_ascii=False, indent=1, default=_plain)

    @classmethod
    def from_json(cls, text: str) -> 'Recipe':
        raw = json.loads(text)
        unknown = [e['step'] for e in raw.get('entries', []) if e['step'] not in STEPS]
        if unknown:
            raise ValueError(f'unknown step(s) in recipe: {", ".join(unknown)}')
        return cls(entries=raw.get('entries', []), name=raw.get('name', ''))

    def save(self, path):
        Path(path).write_text(self.to_json(), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text(encoding='utf-8'))


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'not JSON serializable: {type(value).__name__}')
