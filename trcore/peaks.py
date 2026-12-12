"""Signed, height-parameterized spectral peaks. Area is the integral over the full line."""
from dataclasses import dataclass
import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

from .slices import spectrum


@dataclass
class Peaks:
    x: np.ndarray
    y: np.ndarray
    total: np.ndarray
    components: np.ndarray
    base: np.ndarray
    values: dict
    errors: dict
    fixed: list
    chi: float
    weighted: bool
    warnings: list
    delay: float
    rows: int


def _seeds(x, y, n):
    """Propose peaks in both directions, including peaks near the edges."""
    v = gaussian_filter1d(y, min(len(x)/60, 3.))
    span = np.ptp(x)
    candidates = []
    for sign in (1, -1):
        ids, props = find_peaks(sign*v, prominence=0)
        candidates += list(zip(props['prominences'], ids))
    indices = []
    for _, i in sorted(candidates, reverse=True):
        if all(abs(x[i]-x[j]) > span*.04 for j in indices):
            indices.append(i)
        if len(indices) == n:
            break
    if not indices:
        indices.append(int(np.argmax(abs(v))))
    while len(indices) < n:
        indices.append(int(np.argmax(np.min(abs(x[:, None] - x[indices]), axis=1))))
    return sorted(indices)


def fit_peaks(ds, delay, rel_width=.05, bounds=(None, None), n=1, shape='gaussian',
              baseline='constant', initial=None, fixed=(), weights='none', wl_unit=None):
    if wl_unit and wl_unit != ds.wl_unit:
        raise ValueError('光谱单位已改变，请在当前单位下重新设定峰参数并拟合')
    if n not in (1, 2, 3, 4) or shape not in ('gaussian', 'lorentzian'):
        raise ValueError('请选用 1–4 个高斯或洛伦兹峰')
    if baseline not in ('none', 'constant', 'linear') or weights not in ('sigma', 'none'):
        raise ValueError('基线或权重设置无效')
    if not ds.t.min() <= delay <= ds.t.max() or not np.isfinite(rel_width) or rel_width < 0:
        raise ValueError('延时须在数据范围内，切片相对半宽不能为负')
    spec = spectrum(ds, delay, rel_width)
    lo, hi = [default if v is None else float(v) for v, default in zip(bounds, (ds.wl.min(), ds.wl.max()))]
    valid = (ds.wl >= lo) & (ds.wl <= hi) & np.isfinite(spec['y'])
    x, y = ds.wl[valid], spec['y'][valid]
    if not np.isfinite([lo, hi]).all() or len(x) < max(n+2, 4) or not np.ptp(x):
        raise ValueError('光谱范围内有效点不足，请检查上下限')
    span, mid = np.ptp(x), .5*(x.min()+x.max())
    note, weight = [], np.ones(len(x))
    weighted = False
    if weights == 'sigma':
        sigma = spec['sigma'][valid] if spec['sigma'] is not None else np.zeros(len(x))
        ok = (sigma > 0) & np.isfinite(sigma)
        if ok.any():
            weighted = True
            weight[ok] = 1/sigma[ok]
            weight[~ok] = np.median(weight[ok])
            if not ok.all():
                note.append('部分标准误缺失或为零，采用有效权重的中位数')
        else:
            note.append('无可用轮间标准误，已采用未加权拟合')
    guess, limits = {}, {}
    tail = max(1, len(x)//12)
    start, stop = np.median(y[:tail]), np.median(y[-tail:])
    if baseline != 'none':
        guess['offset'] = (start + stop)/2
    if baseline == 'linear':
        guess['slope'] = (stop - start)/span

    def background(p):
        return p.get('offset', 0.) + (x-mid)*p.get('slope', 0.)

    pure = y - background(guess)
    initial = initial or {}
    smallest = max(float(np.median(np.diff(x)))*.25, span*1e-7)
    for i, index in enumerate(_seeds(x, pure, n), 1):
        c = initial.get(f'center{i}', x[index])
        guess.update({f'center{i}': c, f'fwhm{i}': span/(4*n),
                      f'amp{i}': pure[np.argmin(abs(x-c))]})
        limits[f'center{i}'] = (x.min(), x.max())
        limits[f'fwhm{i}'] = (smallest, 3*span)
    if set(initial)-set(guess) or set(fixed)-set(initial):
        raise ValueError('每个固定参数都需要初值')
    guess.update(initial)
    for key, v in guess.items():
        low, high = limits.get(key, (-np.inf, np.inf))
        if not np.isfinite(v) or not low <= v <= high:
            raise ValueError(f'参数 {key} 的初值不在有效范围 {low:g} 至 {high:g} 内')
    free = [k for k in guess if k not in fixed]
    if len(x) <= len(free):
        raise ValueError('有效点数必须多于自由参数个数')
    lower, upper = zip(*(limits.get(k, (-np.inf, np.inf)) for k in free)) if free else ([], [])

    def components(p):
        arr = []
        for i in range(1, n+1):
            u = 2*(x-p[f'center{i}'])/p[f'fwhm{i}']
            arr.append(p[f'amp{i}']*(np.exp(-np.log(2)*u*u) if shape == 'gaussian' else 1/(1+u*u)))
        return np.array(arr)

    def loss(a):
        p = dict(guess, **dict(zip(free, a)))
        return weight * (background(p) + components(p).sum(axis=0) - y)

    cov = None
    if free:
        solutions = []
        for factor in (1., .4, 2.):
            a = [guess[k]*factor if k.startswith('fwhm') and k not in initial else guess[k] for k in free]
            result = least_squares(loss, np.clip(a, lower, upper), bounds=(lower, upper),
                                   x_scale='jac', max_nfev=2500)
            solutions.append(result)
            if all(f'fwhm{i}' in initial for i in range(1, n+1)):
                break
        res = min(solutions, key=lambda a: (not a.success, a.cost))
        if not res.success:
            note.append('优化未收敛，请调整拟合范围或初值')
        if any(res.active_mask):
            note.append('参数达到边界，请检查峰中心和宽度')
        guess.update(zip(free, res.x))
        chi = 2*res.cost/(len(x)-len(free))
        _, sv, vt = np.linalg.svd(res.jac, full_matrices=False)
        if sv[-1] > np.finfo(float).eps*max(res.jac.shape)*sv[0]:
            cov = (vt.T / sv**2) @ vt * (1 if weighted else chi)
        else:
            note.append('参数相关性过强，无法估计可靠标准误')
    else:
        chi = float(np.mean(loss([])**2))
    names = {k:float(v) for k,v in guess.items()}
    errors = {k: float(np.sqrt(max(cov[j,j], 0))) for j,k in enumerate(free)} if cov is not None else {}
    area = np.sqrt(np.pi/(4*np.log(2))) if shape == 'gaussian' else np.pi/2
    for i in range(1, n+1):
        a, b = f'amp{i}', f'fwhm{i}'
        names[f'area{i}'] = area*names[a]*names[b]
        if cov is not None and (a in free or b in free):
            grad = np.array([area*names[b] if k == a else area*names[a] if k == b else 0. for k in free])
            errors[f'area{i}'] = float(np.sqrt(max(0., grad @ cov @ grad)))
    for i,j in itertools.combinations(range(1, n+1), 2):
        if abs(names[f'center{i}']-names[f'center{j}']) < .2*min(names[f'fwhm{i}'], names[f'fwhm{j}']):
            note.append(f'峰 {i} 与峰 {j} 的中心几乎重合，请核对分峰数')
    parts, base = components(names), background(names)
    return Peaks(x, y, base+parts.sum(axis=0), parts, base, names, errors, list(fixed),
                 float(chi), weighted, note, spec['delay'], spec['rows'])
