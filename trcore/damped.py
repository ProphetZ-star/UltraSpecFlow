"""Variable projection on measured residuals. Times and phases use the input t=0."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .oscillation import analyze, sampling


@dataclass
class DampedResult:
    t: np.ndarray
    fitted: np.ndarray
    frequency: np.ndarray
    tau: np.ndarray
    frequency_se: np.ndarray
    tau_se: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    amplitude_se: np.ndarray
    phase_se: np.ndarray
    reliable: np.ndarray
    offset: np.ndarray
    points: int
    dof: int
    warnings: list


def seeds(t, y, n, cancel=None, low=None, high=None):
    """Use the highest separated peaks of the first-stage amplitude spectrum."""
    sample = sampling(t)
    method = 'fft' if sample.uniform and np.isfinite(y).all() else 'ls'
    if method == 'ls' and high is None:
        high = min(.5/sample.dt, 5900/sample.span)
    spec = analyze(t, y, method=method, low=low, high=high, cancel=cancel)
    f = spec.frequency
    power = np.nansum(spec.values**2, axis=1)
    ids = find_peaks(np.r_[-np.inf, power, -np.inf])[0]-1
    chosen = []
    for i in ids[np.argsort(-power[ids])]:
        if (power[i] > 0 and f[i] > 0 and (not sample.uniform or f[i] < sample.nyquist)
                and all(abs(f[i]-v) >= .9/sample.span for v in chosen)):
            chosen.append(f[i])
            if len(chosen) == n:
                return np.sort(chosen)
    raise ValueError('独立谱峰不足，请减少分量或手填频率初值')


def fit_damped(times, residual, *, n=1, frequencies=None, taus=None, lo=None, hi=None,
               low=None, high=None, cancel=None):
    if n not in (1, 2, 3):
        raise ValueError('分量数须为 1–3')
    s = sampling(times, lo, hi)
    t = s.times
    y = np.asarray(residual, float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or len(y) != len(times):
        raise ValueError('残差与时间轴不匹配')
    y = y[s.indices]
    m, p = y.shape[1], 2*n+1
    valid = np.isfinite(y)
    cols = np.flatnonzero(valid.sum(axis=0) > 4*n+1)
    if not len(cols):
        raise ValueError(f'每列至少需要 {4*n+2} 个有效时间点')
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError('已取消')
    check()
    points = int(valid[:, cols].sum())
    dof = points - p*len(cols) - 2*n
    f = (seeds(t, y[:, cols], n, cancel, low, high) if frequencies is None
         else np.asarray(frequencies, float))
    tau = np.full(n, s.span/2) if taus is None else np.asarray(taus, float)
    for a in (f, tau):
        if a.shape != (n,) or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError(f'频率和衰减时间初值各需 {n} 个正数，或留空自动估计')
    if len(np.unique(f)) < n:
        raise ValueError('频率初值不能重复')
    if s.uniform and np.any(f >= s.nyquist):
        raise ValueError('频率初值必须低于奈奎斯特频率')
    # One factorization per distinct missing-data mask, even for large maps.
    groups = {}
    for j in cols:
        groups.setdefault(valid[:, j].tobytes(), []).append(j)
    blocks = []
    for js in groups.values():
        idx = np.flatnonzero(valid[:, js[0]])
        blocks.append((idx, js, y[np.ix_(idx, js)]))
    start = t[0]
    u = t-start
    def basis(freq, decay):
        angle = 2*np.pi*u[:, None]*freq
        env = np.exp(-u[:, None]/decay)
        return np.column_stack((env*np.cos(angle), env*np.sin(angle), np.ones(len(t))))

    # Control absolute gradient tolerance even for signals expressed in OD.
    norm = max(float(np.max(np.ptp(z, axis=0))) for _, _, z in blocks)
    if not norm:
        raise ValueError('残差为常数，不能拟合振荡')

    def objective(x):
        check()
        design = basis(x[:n]/s.span, s.span*np.exp(x[n:]))
        errors = []
        for idx, js, z in blocks:
            b = design[idx]
            coef = np.linalg.lstsq(b, z, rcond=None)[0]
            errors.append((b@coef-z).ravel())
        return np.concatenate(errors)/norm

    # Work in cycles per window and log(tau / span) to avoid unit-dependent scaling.
    upper = s.nyquist*(1-1e-8) if s.uniform else max(.5/s.dt, 2*f.max())
    bounds = (np.r_[np.full(n, .01), np.full(n, -12.)],
              np.r_[np.full(n, upper*s.span), np.full(n, 12.)])
    x0 = np.r_[f*s.span, np.log(tau/s.span)]
    if np.any(x0 <= bounds[0]) or np.any(x0 >= bounds[1]):
        raise ValueError('初值超出可辨识范围，请检查时间窗和单位')
    fit = least_squares(objective, x0, bounds=bounds, max_nfev=300, x_scale='jac')
    if not fit.success:
        raise ValueError('拟合未收敛，请检查初值、分量数和时间窗')
    order = np.argsort(fit.x[:n])
    f = fit.x[:n][order]/s.span
    tau = s.span*np.exp(fit.x[n:][order])
    design = basis(f, tau)
    fitted = np.full_like(y, np.nan)
    coeff = np.full((p, m), np.nan)
    info = np.zeros((2*n, 2*n))
    local = []
    for idx, js, z in blocks:
        check()
        b = design[idx]
        if np.linalg.matrix_rank(b) != p:
            raise ValueError('分量无法区分，请减少分量或调整时间窗')
        pinv = np.linalg.pinv(b)
        c = pinv@z
        coeff[:, js] = c
        fitted[np.ix_(idx, js)] = b@c
        # Schur complement of the full residual Jacobian. Include nuisance
        # coefficients and offset in the dof and propagate shared uncertainty.
        a, d = b[:, :n], b[:, n:2*n]
        for j in js:
            v, w = coeff[:n,j], coeff[n:2*n,j]
            deriv = np.column_stack((2*np.pi*(a*w-d*v), (a*v+d*w)*s.span/tau))
            deriv *= u[idx,None]/s.span
            cross = pinv@deriv
            projected = deriv-b@cross
            info += projected.T@projected
            local.append((j, pinv@pinv.T, cross))
    if np.linalg.matrix_rank(info) < 2*n or np.any(abs(start)/tau > 300):
        raise ValueError('参数不可辨识或外推过远，请调整拟合窗口或减少分量')
    var = float(fit.fun@fit.fun)*norm**2/dof
    cov = np.linalg.inv(info)*var
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    c, d = coeff[:n], coeff[n:2*n]
    mag = np.hypot(c, d)
    scale = np.exp(start/tau)
    amp = mag*scale[:,None]
    phase = np.angle(np.exp(1j*(np.arctan2(-d,c)-2*np.pi*f[:,None]*start)))
    ase, pse = np.full_like(amp,np.nan), np.full_like(amp,np.nan)
    for j, cond, cross in local:
        for i in range(n):
            radius = mag[i,j]
            if radius <= np.finfo(float).tiny:
                continue
            for err, pair, k, direct in (
                (ase, scale[i]*np.array([c[i,j],d[i,j]])/radius, n+i, -amp[i,j]*start/tau[i]),
                (pse, np.array([d[i,j],-c[i,j]])/radius**2, i, -2*np.pi*start/s.span)):
                g = np.zeros(p)
                g[[i,n+i]] = pair
                h = -g@cross
                h[k] += direct
                err[i,j] = np.sqrt(max(0., var*(g@cond@g) + h@cov@h))
    reliable = (amp > 3*ase) & (amp > .01*np.nanmax(amp, axis=1, keepdims=True)) & (pse < 1)
    for row, mask in zip(phase, reliable):
        ids = np.flatnonzero(mask)
        for run in np.split(ids, np.where(np.diff(ids)>1)[0]+1):
            if run.size:
                row[run] = np.unwrap(row[run])
    phase[~reliable] = np.nan
    pse[~reliable] = np.nan
    warnings = []
    if len(cols) < m:
        warnings.append(f'{m-len(cols)} 列有效点不足')
    if np.any(np.diff(f)*s.span < 1) or np.any(f*s.span < 1) or np.linalg.cond(info) > 1e10:
        warnings.append('周期覆盖不足或分量难以区分，误差可能偏大')
    if np.any(fit.active_mask) or np.any(tau > 5*s.span) or np.any(abs(start)/tau > 2):
        warnings.append('参数接近边界或需要远距离外推，请核对时间窗')
    return DampedResult(t, fitted, f, tau, se[:n]/s.span, se[n:]*tau, amp, phase, ase,
                        pse, reliable, coeff[-1], points, dof, warnings)
