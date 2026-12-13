"""Residual spectra on measured times. No implicit interpolation or gap filling."""
from dataclasses import dataclass
import numpy as np
from scipy import constants, fft, signal

NATIVE = {'fs': 'PHz', 'ps': 'THz', 'ns': 'GHz', 'us': 'MHz', 'µs': 'MHz', 'μs': 'MHz', 'ms': 'kHz', 's': 'Hz'}
HZ = {'PHz': 1e15, 'THz': 1e12, 'GHz': 1e9, 'MHz': 1e6, 'kHz': 1e3, 'Hz': 1.,
      'cm⁻¹': constants.c * 100, 'meV': constants.e / (1000 * constants.h)}
MIN_POINTS = 8


def factor(t_unit, unit):
    """Multiply frequencies in cycles per dataset time unit by this factor."""
    return HZ[NATIVE[t_unit]] / HZ[unit]


def _uniform(d, t):
    dt = np.median(d)
    return np.allclose(d, dt, rtol=1e-5, atol=8*np.spacing(np.max(np.abs(t))))


def segments(times):
    """Maximal runs of matching steps. Adjacent runs can share an endpoint."""
    t = np.sort(np.asarray(times, float))
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        return []
    d = np.diff(t)
    runs = []
    i = 0
    atol = 8*np.spacing(np.max(np.abs(t))) if len(t) else 0
    for j in range(1, len(d)+1):
        if j == len(d) or abs(d[j]-d[i]) > 1e-5*d[i] + atol:
            if j-i+1 >= MIN_POINTS and _uniform(d[i:j], t[i:j+1]):
                runs.append((float(t[i]), float(t[j]), j-i+1))
            i = j
    return runs


@dataclass
class Sampling:
    times: np.ndarray
    indices: np.ndarray
    uniform: bool
    dt: float
    span: float

    @property
    def nyquist(self):
        return .5/self.dt if self.uniform else None


def sampling(times, lo=None, hi=None):
    t = np.asarray(times, float)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError('时间轴必须为有限的一维数组')
    if any(v is not None and not np.isfinite(v) for v in (lo, hi)):
        raise ValueError('时间窗边界必须是有限数值')
    idx = np.argsort(t)
    if lo is not None:
        idx = idx[t[idx] >= lo]
    if hi is not None:
        idx = idx[t[idx] <= hi]
    t = t[idx]
    if len(t) < MIN_POINTS:
        raise ValueError(f'请调整时间窗，至少需要 {MIN_POINTS} 个采样点')
    d = np.diff(t)
    if np.any(d <= 0):
        raise ValueError('时间窗内有重复延时，请先合并重复测量')
    return Sampling(t, idx, bool(_uniform(d, t)), float(np.median(d)), float(t[-1]-t[0]))


def artifact_warning(sample, zeros, fwhm):
    zeros = np.atleast_1d(zeros)
    if not fwhm or not np.isfinite(fwhm) or fwhm <= 0 or not np.isfinite(zeros).all():
        return 'IRF 宽度或零点未知，请自行核对相干伪影'
    n = np.count_nonzero((sample.times[0] <= zeros+fwhm) & (sample.times[-1] >= zeros-fwhm))
    return f'{n} 列时间窗与局部 t₀ ± 1 倍 IRF 半高宽重叠，注意相干伪影' if n else ''


@dataclass
class Spectrum:
    sampling: Sampling
    frequency: np.ndarray
    values: np.ndarray           # frequency × spectral channel, NaN for unusable columns
    excluded: int


def analyze(times, residual, *, lo=None, hi=None, method='fft', window='hann',
            demean=True, metric='amplitude', low=None, high=None, cancel=None):
    """Frequencies are in inverse input units. LS uses a floating offset and no taper."""
    sample = sampling(times, lo, hi)
    t = sample.times
    y = np.asarray(residual, float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != len(times):
        raise ValueError('残差与时间轴不匹配')
    y = y[sample.indices]
    if metric not in ('amplitude', 'power') or method not in ('fft', 'ls'):
        raise ValueError('未知频谱类型')
    if low is not None and (not np.isfinite(low) or low < 0):
        raise ValueError('频率下限必须非负')
    if high is not None and (not np.isfinite(high) or high <= (low or 0)):
        raise ValueError('频率上限必须大于下限')
    if method == 'fft':
        if not sample.uniform:
            raise ValueError('时间点不等间距，请选等间距区段或 Lomb–Scargle')
        if metric != 'amplitude' or window not in ('hann', 'boxcar'):
            raise ValueError('FFT 仅支持矩形窗或 Hann 窗振幅')
        taper = signal.get_window(window, len(t), fftbins=True)
        freq = fft.rfftfreq(len(t), sample.dt)
        keep = (freq >= (low or 0)) & (freq <= (high if high is not None else np.inf))
        freq = freq[keep]
    else:
        # Avoid sub-cycle fits and, on regular data, the singular Nyquist sine term.
        start = max(low or 0, 1/sample.span)
        end = high if high is not None else .5/sample.dt
        if sample.uniform:
            # Keep half a resolution element away from the Nyquist endpoint.
            # Almost-collinear quadratures there amplify noise into a false peak.
            end = min(end, sample.nyquist - .5/sample.span)
        if end <= start:
            raise ValueError('请扩大搜索频段或时间窗，至少覆盖一个周期')
        count = (end-start)*sample.span*5
        if count > 30000:
            raise ValueError('搜索范围过大，请缩小频段或时间窗')
        freq = np.linspace(start, end, max(2, int(np.ceil(count))+1))
    if not len(freq):
        raise ValueError('当前频段没有 FFT 频点，请扩大范围')
    if len(freq)*y.shape[1] > 12000000:
        raise ValueError('频率矩阵过大，请缩小频段或光谱范围')
    out = np.full((len(freq), y.shape[1]), np.nan)
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError('已取消')
    check()
    if method == 'fft':
        valid = np.flatnonzero(np.isfinite(y).all(axis=0))
        for i in range(0, len(valid), 32):
            check()
            cols = valid[i:i+32]
            v = y[:, cols]
            if demean:
                v = v - v.mean(axis=0)
            a = abs(fft.rfft(v*taper[:, None], axis=0)) / taper.sum()
            a[1:-1 if len(t) % 2 == 0 else None] *= 2
            out[:, cols] = a[keep]
    else:
        for i, v in enumerate(y.T):
            check()
            mask = np.isfinite(v)
            if mask.sum() < MIN_POINTS:
                continue
            x, z = t[mask], v[mask]
            if np.ptp(z) == 0:
                if metric == 'amplitude':
                    out[:, i] = 0
                continue
            x = x - x[0]
            block = max(1, min(256, 200000 // len(x)))
            for j in range(0, len(freq), block):
                check()
                sl = slice(j, j+block)
                with np.errstate(divide='ignore', invalid='ignore'):
                    a = signal.lombscargle(x, z, 2*np.pi*freq[sl], floating_mean=True,
                                           normalize='amplitude' if metric == 'amplitude' else 'normalize')
                out[sl, i] = np.abs(a) if metric == 'amplitude' else a
            out[freq < 1/x[-1], i] = np.nan
            if len(x) != len(t) and _uniform(np.diff(x), x):
                out[freq > .5/np.median(np.diff(x)) - .5/x[-1], i] = np.nan
    out[~np.isfinite(out)] = np.nan
    excluded = int((~np.isfinite(out).any(axis=0)).sum())
    if excluded == out.shape[1]:
        raise ValueError('没有可用残差列。请检查缺失值、时间窗和输入信号')
    return Spectrum(sample, freq, out, excluded)
