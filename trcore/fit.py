"""Single-trace kinetic fits with a Gaussian or a measured instrument response.

Models (t0 = time zero, σ = IRF FWHM / 2.3548; every term is zero before t0 and convolved with the IRF):
  exp          Σ A_i exp(−(t−t0)/τ_i), 1–4 components; the convolution is analytic (Kerr Studio's form)
  stretched    A exp(−((t−t0)/τ)^β)
  bimolecular  A / (1 + k |A| (t−t0))     second-order recombination; the sign of A is the sign of the signal
                                         (TA can be negative), |A| sets the decay scale; k in 1/(signal · time)
plus a constant offset: by default fixed at the mean of the trace before time zero (t < t0 − 2·FWHM, leaving out
the run of points next to that edge already on the rise: more than 5 robust σ from the median), or fitted freely, or none. A free offset in an unweighted fit is set by
the large signal near the peak and can sit far above the pre-t0 level (the Kerr sample: ~130 against ~1 counts/s),
lifting the tail of the fit. The non-exponential models are convolved numerically (trapezoid rule
over ±6σ). Without an IRF (fwhm 0) the terms start as a step at t0.

Measured IRF (irf=(t, y), e.g. the Kerr gate's response to scattered pump light): it is cleaned (edge baseline
off, negatives clipped), centred on its centroid so t0 keeps the meaning it has with a Gaussian, normalised and
resampled to 200 points. Exponentials are reconvolved analytically as a sum over those points, each smoothed by
half a sample (smooth in t0); the other models are reconvolved within 10 IRF widths of the onset and taken
unconvolved beyond (the error there is of order IRF variance × curvature).

t0 is relative to the trace's own time axis. Traces cut from a chirp-corrected dataset are already on
physical time (the window's t0(λ) taken off), so there t0 is the remaining common offset Δt0 on top of
t0(λ) — shown as Δt₀ in the interface — not an absolute time zero shared by all wavelengths.

Uncertainties: the local Jacobian standard error scaled by the reduced χ² (not a confidence interval). With
weights from the between-round σ the reduced χ² is a goodness of fit (≈1 is good); without weights it is only the
residual variance in signal units² (FitResult.weighted says which). With
two or more rounds, fit_rounds() repeats the fit on each round and gives the between-round standard error,
as Kerr Studio does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares
from scipy.special import log_ndtr

FWHM_TO_SIGMA = 1 / 2.354820045
MODELS = ('exp', 'stretched', 'bimolecular')
_U = np.linspace(-6, 6, 241)
_UW = np.exp(-_U ** 2 / 2); _UW /= _UW.sum()


def conv_exp(t, tau, sigma):
    """H(t)·exp(−t/τ) convolved with a unit-area Gaussian of width σ (σ = 0: no convolution)."""
    t = np.asarray(t, float)
    if sigma <= 0:
        return np.where(t >= 0, np.exp(-np.clip(t, 0, None) / tau), 0.0)
    with np.errstate(over='ignore', under='ignore'):
        return np.exp(np.clip(sigma ** 2 / (2 * tau ** 2) - t / tau + log_ndtr(t / sigma - sigma / tau), -745, 700))


def conv_numeric(fun, t, sigma):
    """∫ fun(t − u) g(u) du for a Gaussian g of width σ: trapezoid rule on 241 points over ±6σ. A fine uniform
    rule (rather than few Gauss–Hermite nodes) keeps the result smooth in t0 when fun has a sharp onset."""
    t = np.asarray(t, float)
    if sigma <= 0:
        return fun(t)
    return (fun(t[:, None] - _U[None, :] * sigma) * _UW[None, :]).sum(axis=1)


def irf_kernel(t_irf, y_irf, points: int = 200) -> dict:
    """A measured IRF as a convolution kernel: offsets u (centred on the centroid), weights w (sum 1), step du."""
    t_irf = np.asarray(t_irf, float); y = np.asarray(y_irf, float)
    ok = np.isfinite(t_irf) & np.isfinite(y)
    t_irf, y = t_irf[ok], y[ok]
    order = np.argsort(t_irf); t_irf, y = t_irf[order], y[order]
    if len(y) < 5:
        raise ValueError('The IRF needs at least 5 points')
    edge = min(np.median(y[:5]), np.median(y[-5:]))
    y = np.clip(y - edge, 0, None)
    if not y.max() > 0:
        raise ValueError('The IRF is flat')
    on = np.flatnonzero(y > 1e-3 * y.max())
    lo, hi = t_irf[on[0]], t_irf[on[-1]]
    if hi <= lo:
        raise ValueError('The IRF is a single point; use a Gaussian width instead')
    u = np.linspace(lo, hi, points)
    w = np.interp(u, t_irf, y)
    w /= w.sum()
    centroid = float((u * w).sum())
    width = float(np.sqrt(((u - centroid) ** 2 * w).sum()))
    return dict(u=u - centroid, w=w, du=float(u[1] - u[0]), fwhm_equiv=2.354820045 * width, span=float(hi - lo))


def _conv_measured(fun, t, kernel):
    """∫ fun(t − u) irf(u) du near the onset, fun(t) further out."""
    u, w = kernel['u'], kernel['w']
    out = fun(t)
    near = t <= u.max() + 10 * kernel['span']
    if near.any():
        out = out.copy()
        out[near] = (fun(t[near][:, None] - u[None, :]) * w[None, :]).sum(axis=1)
    return out


def _conv_exp_measured(t, tau, kernel):
    u, w = kernel['u'], kernel['w']
    return (conv_exp(t[:, None] - u[None, :], tau, kernel['du'] / 2) * w[None, :]).sum(axis=1)


def _stretched(t, tau, beta):
    x = np.clip(t, 0, None) / tau
    return np.where(t >= 0, np.exp(-x ** beta), 0.0)


def _bimolecular(t, a, k):
    return np.where(t >= 0, a / (1 + k * abs(a) * np.clip(t, 0, None)), 0.0)


@dataclass
class FitResult:
    model: str
    names: list
    values: dict
    stderr: dict
    fixed: list
    t: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | None
    predicted: np.ndarray
    residuals: np.ndarray
    chi2_red: float
    curve_t: np.ndarray
    curve_y: np.ndarray
    settings: dict
    warnings: list = field(default_factory=list)
    round_se: dict | None = None
    rounds_fitted: int = 0

    @property
    def weighted(self) -> bool:
        return bool(self.settings.get('weighted'))

    @property
    def chi2_label(self) -> str:
        """'χ²ᵣ' when the residuals were weighted by an error estimate, else 'residual variance'."""
        return 'χ²ᵣ' if self.weighted else '残差方差'

    def table(self) -> list[dict]:
        rows = []
        for n in self.names:
            rows.append(dict(name=n, value=self.values[n], stderr=self.stderr.get(n),
                             round_se=(self.round_se or {}).get(n), fixed=n in self.fixed))
        return rows

    def taus(self) -> list[float]:
        return [self.values[n] for n in self.names if n.startswith('tau')]


def _names(model, n):
    if model == 'exp':
        return [x for i in range(1, n + 1) for x in (f'A{i}', f'tau{i}')]
    if model == 'stretched':
        return ['A1', 'tau1', 'beta']
    if model == 'bimolecular':
        return ['A1', 'k']
    raise ValueError(f'unknown model {model!r}; models: {", ".join(MODELS)}')


def evaluate(model, values: dict, t, n=1, kernel: dict | None = None):
    """The model curve for parameter values (names as in FitResult.names plus t0, fwhm, offset). With a
    measured-IRF kernel (irf_kernel) the Gaussian width is not used."""
    t = np.asarray(t, float) - values.get('t0', 0.0)
    sigma = values.get('fwhm', 0.0) * FWHM_TO_SIGMA
    out = np.full(len(t), values.get('offset', 0.0))
    conv = (lambda f: _conv_measured(f, t, kernel)) if kernel else (lambda f: conv_numeric(f, t, sigma))
    if model == 'exp':
        for i in range(1, n + 1):
            tau = values[f'tau{i}']
            out = out + values[f'A{i}'] * (_conv_exp_measured(t, tau, kernel) if kernel else conv_exp(t, tau, sigma))
    elif model == 'stretched':
        out = out + values['A1'] * conv(lambda x: _stretched(x, values['tau1'], values['beta']))
    elif model == 'bimolecular':
        out = out + conv(lambda x: _bimolecular(x, values['A1'], values['k']))
    return out


OFFSETS = ('pre_t0', 'free', 'none')


def fit_trace(t, y, sigma=None, model='exp', n=2, fwhm=0.1, fit_fwhm=False, t0=0.0, fit_t0=True, offset='pre_t0',
              t_range=None, initial=None, fixed=None, weights='sigma', irf=None, baseline_range=None) -> FitResult:
    """Fit y(t). fixed: names held at their initial value. weights: 'sigma' (use sigma where finite), 'poisson'
    (1/√|y|, for raw counts) or 'none'. irf: a measured IRF as (t, y) on the same time axis (then fwhm is
    reported as the IRF's equivalent width and not fitted). offset: 'pre_t0' (fixed at the mean of the points
    before t0 − 2·FWHM, from the whole trace, not only t_range; a free offset with a warning when fewer than two
    points are there), 'free', or 'none'; True / False mean 'free' / 'none' (projects saved before 2026-12-11).
    baseline_range: optional inclusive (lo, hi) before the initial t0, averaged without trimming."""
    kernel = irf_kernel(*irf) if irf is not None else None
    initial = dict(initial or {})
    t0 = float(initial.get('t0', t0))
    fwhm = float(initial.get('fwhm', fwhm))
    if kernel:
        initial.pop('fwhm', None)
        fwhm, fit_fwhm = kernel['fwhm_equiv'], False
    t = np.asarray(t, float); y = np.asarray(y, float)
    sel = np.isfinite(t) & np.isfinite(y)
    offset = {True: 'free', False: 'none', None: 'none'}.get(offset, offset)
    if offset not in OFFSETS:
        raise ValueError(f'offset must be one of {", ".join(OFFSETS)}')
    requested_offset = offset
    notes, pre_t0 = [], None
    if offset == 'pre_t0':
        # Select once, before optimization. A manual window averages exactly the chosen samples.
        edge = t0 - 2 * max(fwhm, 0.0)
        if baseline_range is None:
            pick = sel & (t < edge)
        else:
            lo, hi = map(float, baseline_range)
            if not np.isfinite([lo, hi]).all() or not lo < hi < t0:
                raise ValueError('Baseline window must have two increasing finite bounds before initial t0')
            pick = sel & (t >= lo) & (t <= hi)
            edge = hi
        times = np.sort(t[pick], kind='stable')
        vals = y[pick][np.argsort(t[pick], kind='stable')]
        used = len(vals)
        if used >= 3 and baseline_range is None:
            med = np.median(vals)
            threshold = 5 * 1.4826 * np.median(np.abs(vals - med))
            delta = vals - med
            # A zero noise scale or excursions of both signs cannot identify a one-sided onset.
            if threshold > np.finfo(float).eps * np.max(np.abs(vals)) and not (
                    np.any(delta > threshold) and np.any(delta < -threshold)):
                while used and abs(delta[used - 1]) > threshold:
                    used -= 1
        pre_t0 = dict(points=used, dropped=len(vals) - used, edge=edge, range=baseline_range,
                      candidate_delays=times.tolist(), dropped_delays=times[used:].tolist())
        if used >= 2:
            pre_t0['value'] = float(vals[:used].mean())
        else:
            offset = 'free'
            notes.append(f'Baseline window contains fewer than two usable delays (upper edge {edge:.6g}): offset fitted freely')
    if t_range is not None:
        lo, hi = t_range
        if lo is not None: sel &= t >= lo
        if hi is not None: sel &= t <= hi
    ts, ys = t[sel], y[sel]
    names = _names(model, n)
    npar = len(names) + 1 + 1 + int(offset == 'free')
    if len(ts) < npar + 3:
        raise ValueError(f'Too few points ({len(ts)}) for this model ({npar} parameters)')

    span = float(ts.max() - max(t0, ts.min()))
    ipk = int(np.argmax(np.abs(ys)))
    extreme = float(ys[ipk])
    below = np.flatnonzero(np.abs(ys[ipk:]) < abs(extreme) / np.e)
    t_e = float(ts[ipk + below[0]] - t0) if len(below) and ts[ipk + below[0]] > t0 else span / 5
    guess = dict(t0=float(t0), fwhm=float(fwhm), offset=0.0)
    lowb = dict(t0=t0 - max(2.0, 5 * fwhm), fwhm=max(fwhm * 0.2, 1e-4), offset=-np.inf)
    highb = dict(t0=t0 + max(2.0, 5 * fwhm), fwhm=max(fwhm * 5, 1e-3), offset=np.inf)
    tmin = max(fwhm, np.min(np.diff(np.unique(ts)))) if len(ts) > 1 else 0.01
    if model == 'exp':
        taus = (np.geomspace(max(3 * tmin, t_e / 10), min(span / 3, t_e * 10), n) if n > 1 else [t_e])
        for i, tau in enumerate(taus, 1):
            guess[f'A{i}'] = extreme / n; guess[f'tau{i}'] = float(tau)
            lowb[f'A{i}'], highb[f'A{i}'] = -np.inf, np.inf
            lowb[f'tau{i}'], highb[f'tau{i}'] = tmin * 0.05, span * 100
    elif model == 'stretched':
        guess.update(A1=extreme, tau1=max(t_e, 3 * tmin), beta=0.7)
        lowb.update(A1=-np.inf, tau1=tmin * 0.05, beta=0.05); highb.update(A1=np.inf, tau1=span * 100, beta=1.5)
    elif model == 'bimolecular':
        guess.update(A1=extreme, k=(np.e - 1) / (abs(extreme) * max(t_e, tmin)) if extreme else 1.0)
        lowb.update(A1=-np.inf, k=0.0); highb.update(A1=np.inf, k=np.inf)
    if model == 'exp' and n > 1 and initial:
        # lifetimes the user gave: start the others away from them (two components starting at the same τ stay
        # together, e.g. τ₁ fixed at 4 ps and τ₂ starting near 4 ps never finds the 1 ps component)
        given = [float(initial[f'tau{i}']) for i in range(1, n + 1) if f'tau{i}' in initial]
        free_taus = [i for i in range(1, n + 1) if f'tau{i}' not in initial]
        if given and free_taus:
            lo_t, hi_t = max(3 * tmin, t_e / 10), max(min(span / 3, t_e * 10), max(3 * tmin, t_e / 10) * 1.01)
            cands = [c for c in np.geomspace(lo_t, hi_t, 4 * n) if all(max(c / g, g / c) > 2.5 for g in given)]
            cands = cands or [min(given) / 4]
            picks = [cands[int(round(k))] for k in np.linspace(0, len(cands) - 1, len(free_taus))]
            for i, c in zip(free_taus, picks):
                guess[f'tau{i}'] = float(c)
    guess.update(initial or {})
    fixed = set(fixed or [])
    if not fit_t0: fixed.add('t0')
    if not fit_fwhm: fixed.add('fwhm')
    if requested_offset == 'pre_t0':
        fixed.discard('offset')
    if offset == 'pre_t0':
        guess['offset'] = pre_t0['value']; fixed.add('offset')
    all_names = names + ['t0', 'fwhm'] + (['offset'] if offset != 'none' else [])
    free = [k for k in all_names if k not in fixed]
    if offset == 'none':
        guess['offset'] = 0.0

    if weights == 'sigma' and sigma is not None:
        s = np.asarray(sigma, float)[sel]
        w = np.where(np.isfinite(s) & (s > 0), 1 / np.where(s > 0, s, 1), np.nan)
        w = np.where(np.isfinite(w), w, np.nanmedian(w) if np.isfinite(w).any() else 1.0)
        weighted = bool(np.isfinite(s).any())
    elif weights == 'poisson':
        w = 1 / np.sqrt(np.maximum(np.abs(ys), 1)); weighted = True
    else:
        w = np.ones(len(ys)); weighted = False

    # Lifetimes and rate constants are fitted as logarithms: scale parameters spanning decades are much
    # better conditioned that way (a stretched exponent next to a linear τ fails to converge otherwise).
    logp = {k for k in free if k.startswith('tau') or k == 'k'}
    if 'k' in logp and lowb['k'] <= 0:
        lowb['k'] = guess['k'] * 1e-8
    to_x = lambda k, v: np.log(v) if k in logp else v
    from_x = lambda k, v: float(np.exp(v)) if k in logp else float(v)

    def unpack(p):
        values = dict(guess); values.update({k: from_x(k, v) for k, v in zip(free, p)}); return values

    def resid(p):
        return (evaluate(model, unpack(p), ts, n, kernel) - ys) * w

    lo_b = [to_x(k, lowb[k]) if np.isfinite(lowb[k]) else -np.inf for k in free]
    hi_b = [to_x(k, highb[k]) if np.isfinite(highb[k]) else np.inf for k in free]
    clip_lo = [b + 1e-12 if np.isfinite(b) else -np.inf for b in lo_b]
    clip_hi = [b - 1e-12 if np.isfinite(b) else np.inf for b in hi_b]
    # The stretched exponent is a poorly conditioned direction: start from a few values and keep the best.
    starts = [{}]
    if model == 'stretched' and 'beta' in free and not (initial or {}).get('beta'):
        starts = [dict(beta=b) for b in (0.4, 0.7, 1.0)]
    res = None
    for start in starts:
        x0 = np.clip([to_x(k, start.get(k, guess[k])) for k in free], clip_lo, clip_hi)
        trial = least_squares(resid, x0, bounds=(lo_b, hi_b), x_scale='jac', jac='3-point', max_nfev=5000)
        if res is None or trial.cost < res.cost:
            res = trial
    if model != 'exp':   # one restart from the best point: the numerically convolved onset can stall the first run
        again = least_squares(resid, res.x, bounds=(lo_b, hi_b), x_scale='jac', jac='3-point', max_nfev=5000)
        if again.cost < res.cost:
            res = again
    values = unpack(res.x)
    dof = max(1, len(ts) - len(free))
    chi2 = float(np.sum(res.fun ** 2) / dof)
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac) * chi2
        errs = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        errs = np.full(len(free), np.nan)
    stderr = {k: float(e * values[k]) if k in logp else float(e) for k, e in zip(free, errs)}
    warnings = list(notes)
    if not res.success:
        warnings.append('Fit did not converge: ' + res.message)
    if np.any(res.active_mask != 0):
        at = [free[i] for i in np.flatnonzero(res.active_mask)]
        warnings.append('Parameter(s) at a bound: ' + ', '.join(at) + '; their errors are unreliable')
    held = {f for f in fixed if f[:1] == 'A' or f.startswith('tau')}
    # Order components by lifetime, unless the user held one fixed: then each component keeps the number the user
    # gave it, so the fixed flag, the value and its error stay on the same row.
    if model == 'exp' and n > 1 and not held:
        order = sorted(range(1, n + 1), key=lambda i: values[f'tau{i}'])
        new_v, new_e = dict(values), dict(stderr)
        renamed = {f'{p}{old}': f'{p}{new}' for new, old in enumerate(order, 1) for p in ('A', 'tau')}
        fixed = {renamed.get(f, f) for f in fixed}     # a fixed parameter keeps its flag through the reordering
        for new, old in enumerate(order, 1):
            for p in ('A', 'tau'):
                new_v[f'{p}{new}'] = values[f'{p}{old}']
                if f'{p}{old}' in stderr: new_e[f'{p}{new}'] = stderr[f'{p}{old}']
                else: new_e.pop(f'{p}{new}', None)
        values, stderr = new_v, new_e
        taus = sorted(values[f'tau{i}'] for i in range(1, n + 1))
        if any(b / a < 1.5 for a, b in zip(taus, taus[1:])):
            warnings.append('Two lifetimes are within a factor 1.5: compare with a fit with fewer components')
    pred = evaluate(model, values, ts, n, kernel)
    t0v = values['t0']
    edge = t0v + 3 * max(values['fwhm'], tmin)
    pre = np.linspace(ts.min(), min(edge, ts.max()), 150)
    post = np.geomspace(edge - t0v, ts.max() - t0v, 400) + t0v if ts.max() > edge else np.array([])
    curve_t = np.unique(np.concatenate([pre, post]))
    out_names = all_names
    return FitResult(model=model, names=out_names, values={k: float(values[k]) for k in out_names},
                     stderr=stderr, fixed=sorted(fixed & set(out_names)), t=ts, y=ys,
                     sigma=None if sigma is None else np.asarray(sigma, float)[sel], predicted=pred,
                     residuals=ys - pred, chi2_red=chi2, curve_t=curve_t,
                     curve_y=evaluate(model, values, curve_t, n, kernel),
                     settings=dict(model=model, n=n, fwhm=fwhm, fit_fwhm=fit_fwhm, t0=t0, fit_t0=fit_t0, offset=offset,
                                   requested_offset=requested_offset, pre_t0=pre_t0, baseline_range=baseline_range,
                                   irf='measured' if kernel else ('gaussian' if fwhm > 0 else 'none'),
                                   t_range=t_range, fixed=sorted(fixed), weights=weights, weighted=weighted),
                     warnings=warnings)


def fit_rounds(ds, center, half_width=2.0, **options) -> FitResult:
    """Fit the kinetics of a dataset at a wavelength window, then each round in use on its own; the spread of
    the per-round values gives the between-round standard error."""
    from .slices import kinetics
    k = kinetics(ds, center, half_width)
    result = fit_trace(k['t'], k['y'], k['sigma'], **options)
    if ds.meta.get('denoised'):
        result.warnings.append(f'Fitted after {ds.meta["denoised"]} denoising: residuals, χ²ᵣ and the local errors are '
                               'too small; fit the recipe without the SVD step (Recipe.apply(skip=("svd_denoise",)))')
    if k.get('t0_spread', 0) > 0.2 * max(options.get('fwhm', 0.1), 1e-9):
        result.warnings.append(f'The chirp varies by {k["t0_spread"]:.3g} {ds.t_unit} inside the wavelength window '
                               '(averaged: the onset is broadened); narrow the window')
    if ds.meta.get('bin_t0_spread', 0) > 0.2 * max(options.get('fwhm', 0.1), 1e-9):
        result.warnings.append(f'Wavelength binning averaged columns whose t0 differs by up to '
                               f'{ds.meta["bin_t0_spread"]:.3g} {ds.t_unit}; fit without binning for the onset')
    if k.get('saturated_dropped'):
        result.warnings.append(f'{k["saturated_dropped"]} round point(s) dropped: a pixel in the window was saturated')
    used = np.flatnonzero(k['round_used'])
    if len(used) >= 2:
        per = []
        for r in used:
            try:
                initial_round = dict(result.values)
                if options.get('offset', 'pre_t0') == 'pre_t0':
                    initial_round.update(t0=result.settings['t0'], fwhm=result.settings['fwhm'])
                single = fit_trace(k['t'], k['rounds'][r], None,
                                   **{**options, 'initial': initial_round, 'weights': 'none',
                                      'fixed': [f for f in result.fixed if f not in ('t0', 'fwhm')]})
                per.append(single.values)
            except ValueError:
                pass
        if len(per) >= 2:
            result.round_se = {n: float(np.std([p[n] for p in per], ddof=1) / np.sqrt(len(per)))
                               for n in result.names if n not in result.fixed}
        else:
            result.warnings.append('Too few rounds could be fitted on their own for a between-round error')
        result.rounds_fitted = len(per)
    result.settings.update(center=k['center'], half_width=half_width, columns=k['columns'],
                           t0_spread=k['t0_spread'], weighting=k['weighting'])
    return result
