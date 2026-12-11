"""Global analysis of Z(t, λ): SVD, then a global lifetime fit giving DAS and EAS.

Model: Z(t, λ) ≈ Σ_i c_i(t) S_i(λ), with c_i the IRF-convolved exponentials of a common set of lifetimes, time
zero and IRF width shared by every wavelength. The spectra are linear parameters and are solved exactly for
each trial of the lifetimes (variable projection), so only k lifetimes (+ t0, IRF) are optimized.

  parallel (DAS)    c_i = exp(−t/τ_i) ⊗ IRF; the amplitudes are decay-associated spectra
  sequential (EAS)  A1 → A2 → … → Ak with rates 1/τ_i; the same lifetimes span the same space, so EAS follow
                    from the DAS by a fixed linear transform and need no second fit
A last component with τ = ∞ (a long-lived plateau) is allowed with infinite_last=True.

The data are read on the measured delays. A chirp set in the recipe enters the model as each column's own time
zero, c_i(t − t0 − t0(λ)), so nothing is interpolated; refine_chirp adds a polynomial correction to t0(λ) that is
fitted with the lifetimes. Each column's spectrum is solved on its own finite points, so NaN (masks, missing
points) need no dropping of whole delays; columns with too few points are left out and reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares

from .fit import conv_exp, FWHM_TO_SIGMA
from .model import Dataset


def svd(ds: Dataset, n: int = 10) -> dict:
    """Singular values and the first n left (time, u) and right (spectral, v) vectors of the finite part of the
    chirp-aligned Z."""
    ds = ds.aligned()
    z, rows, cols = _finite_block(ds.z)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    n = min(n, len(s))
    # sign convention: each spectral vector's largest excursion positive
    for i in range(n):
        if vt[i][np.argmax(np.abs(vt[i]))] < 0:
            u[:, i] *= -1; vt[i] *= -1
    return dict(s=s, t=ds.t[rows], wl=ds.wl[cols], u=u[:, :n], v=vt[:n], rows=rows, cols=cols, coverage=float(rows.sum()*cols.sum()/ds.z.size))


def _finite_block(z):
    cols = np.isfinite(z).any(axis=0)
    rows = np.isfinite(z[:, cols]).all(axis=1)
    if rows.sum() < 3 or cols.sum() < 1:
        raise ValueError('Too little finite data for global analysis (check masks and crop)')
    return z[np.ix_(rows, cols)], rows, cols


def _basis(t, taus, sigma):
    """exp(−t/τ) ⊗ IRF for every τ (τ = inf: the convolved step), stacked on a new last axis. t may be any shape."""
    from scipy.special import ndtr
    out = []
    for tau in taus:
        if np.isinf(tau):
            out.append(ndtr(t / sigma) if sigma > 0 else (t >= 0).astype(float))
        else:
            out.append(conv_exp(t, tau, sigma))
    return np.stack(out, axis=-1)


def sequential_matrix(taus) -> np.ndarray:
    """B with c_seq = c_par @ B for A1 → A2 → … (c_par the convolved exponentials, A1(0) = 1).
    b_ij = Π_{m<j} k_m / Π_{m≤j, m≠i} (k_m − k_i) for i ≤ j."""
    k = np.array([0.0 if np.isinf(t) else 1 / t for t in taus])
    n = len(k); b = np.zeros((n, n))
    for j in range(n):
        for i in range(j + 1):
            num = np.prod(k[:j])
            den = np.prod([k[m] - k[i] for m in range(j + 1) if m != i])
            b[i, j] = num / den
    return b


@dataclass
class GlobalResult:
    model: str
    taus: list
    tau_stderr: list
    t0: float
    fwhm: float
    t: np.ndarray
    wl: np.ndarray
    das: np.ndarray            # (k, nw)
    eas: np.ndarray | None     # (k, nw)
    concentrations: np.ndarray # (nt, k), sequential when model is 'sequential', else parallel
    fitted: np.ndarray         # (nt, nw) on the fitted rows/cols, NaN elsewhere
    residual: np.ndarray
    rms: float
    points_used: int          # finite points fitted
    cols_used: int
    settings: dict
    warnings: list = field(default_factory=list)

    @property
    def rows(self):
        return np.isfinite(self.fitted).any(axis=1)

    @property
    def cols(self):
        return np.isfinite(self.fitted).any(axis=0)

    @property
    def coverage(self):
        return self.points_used / self.fitted.size

    def spectra(self):
        return self.eas if self.model == 'sequential' and self.eas is not None else self.das


def global_fit(ds: Dataset, k: int = 2, model: str = 'parallel', taus=None, tau_bounds=None, fwhm: float = 0.1,
               fit_fwhm: bool = False, t0: float = 0.0, fit_t0: bool = True, infinite_last: bool = False,
               t_range=None, refine_chirp: int = 0, chirp_reference: float | None = None, starts: int = 1) -> GlobalResult:
    """taus: initial lifetimes (k, or k−1 with infinite_last); tau_bounds: [(lo, hi), …] per lifetime.
    t_range is in physical time. refine_chirp: order of the fitted correction to t0(λ) (0 = none, 1–3)."""
    if model not in ('parallel', 'sequential'):
        raise ValueError("model must be 'parallel' or 'sequential'")
    z_all = ds.z
    t = ds.t
    shift0 = ds.t_shift
    phys = t[:, None] - shift0[None, :]
    mask = np.isfinite(z_all)
    if t_range is not None:
        if t_range[0] is not None: mask &= phys >= t_range[0]
        if t_range[1] is not None: mask &= phys <= t_range[1]
    n_fit = k - int(infinite_last)
    if n_fit < 1:
        raise ValueError('At least one finite lifetime is needed')
    cols = mask.sum(axis=0) >= k + 3
    if cols.sum() < 1:
        raise ValueError('Too little finite data for global analysis (check masks, crop and time range)')
    Z = np.where(mask[:, cols], z_all[:, cols], 0.0)
    W = mask[:, cols].astype(float)
    sh = shift0[cols]
    wl_c = ds.wl[cols]
    ref = float(np.mean(wl_c)) if chirp_reference is None else float(chirp_reference)
    xw = (wl_c - ref) / 100.0
    tt = phys[mask]
    span = float(tt.max() - max(t0, tt.min()))
    dt = float(np.min(np.diff(t))) if len(t) > 1 else 0.01
    if taus is None:
        taus = list(np.geomspace(max(3 * max(fwhm, dt), span / 3e3), span / 3, n_fit)) if n_fit > 1 else [span / 10]
    taus = [float(x) for x in taus][:n_fit]
    tb = tau_bounds or [(max(dt * 0.02, 1e-6), span * 1e3)] * n_fit
    m = int(refine_chirp)
    names = [f'tau{i + 1}' for i in range(n_fit)] + (['t0'] if fit_t0 else []) + (['fwhm'] if fit_fwhm else []) \
        + [f'chirp{q}' for q in range(1, m + 1)]
    x0 = [np.log(x) for x in taus] + ([t0] if fit_t0 else []) + ([fwhm] if fit_fwhm else []) + [0.0] * m
    lo = [np.log(b[0]) for b in tb] + ([t0 - max(2.0, 5 * fwhm)] if fit_t0 else []) + ([fwhm * 0.2] if fit_fwhm else []) + [-np.inf] * m
    hi = [np.log(b[1]) for b in tb] + ([t0 + max(2.0, 5 * fwhm)] if fit_t0 else []) + ([fwhm * 5] if fit_fwhm else []) + [np.inf] * m
    x0 = np.clip(x0, np.asarray(lo) + 1e-9, np.asarray(hi) - 1e-9)

    def unpack(p):
        ts = list(np.exp(p[:n_fit])) + ([np.inf] if infinite_last else [])
        i = n_fit
        tz = p[i] if fit_t0 else t0; i += int(fit_t0)
        fw = p[i] if fit_fwhm else fwhm; i += int(fit_fwhm)
        extra = np.polynomial.polynomial.polyval(xw, np.concatenate([[0.0], p[i:i + m]])) if m else 0.0
        return ts, tz, fw, sh + extra

    def solve(p):
        ts, tz, fw, shift = unpack(p)
        C = _basis(t[:, None] - tz - shift[None, :], ts, fw * FWHM_TO_SIGMA)     # (nt, nc, k)
        Cw = C * W[:, :, None]
        G = np.einsum('tji,tjl->jil', Cw, Cw) + 1e-12 * np.eye(len(ts))[None]
        b = np.einsum('tji,tj->ji', Cw, Z)
        A = np.linalg.solve(G, b[:, :, None])[:, :, 0]                          # (nc, k)
        fit = np.einsum('tji,ji->tj', C, A)
        return ts, tz, fw, shift, A, fit

    def resid(p):
        *_, fit = solve(p)
        return ((fit - Z) * W)[W > 0]

    if not isinstance(starts, int) or not 1 <= starts <= 5:
        raise ValueError('starts must be 1 to 5')
    candidates = [x0]
    if starts > 1:
        rng = np.random.default_rng(20261211)
        for _ in range(starts-1):
            seed = x0.copy()
            seed[:n_fit] = np.clip(seed[:n_fit] + rng.uniform(-np.log(10), np.log(10), n_fit),
                                   np.asarray(lo[:n_fit])+1e-9, np.asarray(hi[:n_fit])-1e-9)
            candidates.append(seed)
    trials = [least_squares(resid, seed, bounds=(lo, hi), x_scale='jac', max_nfev=2000) for seed in candidates]
    res = min(trials, key=lambda trial: (not trial.success, trial.cost))
    stability = [dict(initial=np.exp(seed[:n_fit]).tolist(), taus=sorted(np.exp(trial.x[:n_fit]).tolist()),
                      rss=float(2*trial.cost), converged=bool(trial.success)) for seed, trial in zip(candidates, trials)]

    ts, tz, fw, shift, A, fit = solve(res.x)
    order = np.argsort(ts)
    ts = [ts[i] for i in order]; A = A[:, order]
    das = A.T                                                                    # (k, nc)
    npts = int(W.sum())
    dof = max(1, npts - len(res.x) - das.size)
    s2 = float(np.sum(res.fun ** 2) / dof)
    errs = np.full(len(res.x), np.nan)
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac) * s2
        errs = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        pass
    tau_se_unsorted = [float(np.exp(res.x[i]) * errs[i]) for i in range(n_fit)] + ([0.0] if infinite_last else [])
    tau_se = [tau_se_unsorted[i] for i in order]
    warnings = []
    if not res.success:
        warnings.append('Global fit did not converge: ' + res.message)
    if np.any(res.active_mask != 0):
        warnings.append('A parameter is at its bound: ' + ', '.join(names[i] for i in np.flatnonzero(res.active_mask)))
    finite = [x for x in ts if np.isfinite(x)]
    condition = float(np.linalg.cond(res.jac)) if k > 1 else None
    if condition is not None and condition > 1e8:
        warnings.append(f'Jacobian condition number {condition:.2g}: the lifetime errors may be unreliable')
    if any(b_ / a_ < 1.5 for a_, b_ in zip(finite, finite[1:])):
        warnings.append('Two adjacent lifetimes are within a factor 1.5: compare with a fit with one component fewer')
    if ds.meta.get('denoised'):
        warnings.append(f'Fitted after {ds.meta["denoised"]} denoising: the residual map and errors are not those of '
                        'the measurement; fit the recipe without the SVD step')
    if (~cols).any() and np.isfinite(z_all).any(axis=0)[~cols].any():
        warnings.append(f'{int((np.isfinite(z_all).any(axis=0) & ~cols).sum())} column(s) left out: too few points')
    eas = None
    c_ref = _basis(t - tz, ts, fw * FWHM_TO_SIGMA)                                # (nt, k) at zero chirp
    conc = c_ref
    try:
        bm = sequential_matrix(ts)
        eas = np.linalg.solve(bm, das)                 # Z = c das = (c b) eas
        if model == 'sequential':
            conc = c_ref @ bm
    except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
        warnings.append('Sequential (EAS) transform is singular for these lifetimes')
    nw = len(ds.wl)
    full_fit = np.full(z_all.shape, np.nan); full_fit[:, cols] = np.where(W > 0, fit, np.nan)
    das_full = np.full((len(ts), nw), np.nan); das_full[:, cols] = das
    eas_full = None
    if eas is not None:
        eas_full = np.full((len(ts), nw), np.nan); eas_full[:, cols] = eas
    shift_full = shift0.copy(); shift_full[cols] = shift
    chirp_coef = [float(c) for c in res.x[len(res.x) - m:]] if m else []
    return GlobalResult(model=model, taus=[float(x) for x in ts], tau_stderr=tau_se, t0=float(tz), fwhm=float(fw),
                        t=ds.t, wl=ds.wl, das=das_full, eas=eas_full, concentrations=conc, fitted=full_fit,
                        residual=z_all - full_fit, rms=float(np.sqrt(np.mean(res.fun ** 2))),
                        points_used=npts, cols_used=int(cols.sum()),
                        settings=dict(k=k, model=model, fwhm=fwhm, fit_fwhm=fit_fwhm, t0=t0, fit_t0=fit_t0,
                                      infinite_last=infinite_last, t_range=t_range, refine_chirp=m,
                                      starts=starts, trials=stability, jacobian_condition=condition,
                                      chirp_reference=ref, chirp_correction=chirp_coef, t_shift=shift_full),
                        warnings=warnings)
