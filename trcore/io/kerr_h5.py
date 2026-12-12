"""Kerr Studio experiment files (HDF5 schema version 2) → Dataset.

Frames are reduced to one spectrum per (round, delay) with the same rules Kerr Studio's Analysis page uses
(backend/processing.py), applied to every pixel instead of one wavelength window. Only what needs the
individual frames happens here; the rest are recipe steps (template 'Kerr-默认'), so a new response file or
a check without the background is a change of the recipe, not a new import:

  value        raw / exposure, counts per second (mean of the frames kept)
  aux          background (recorded spectrum, raw counts), response R(λ) on the pixel wavelengths, and
               frame_baseline[r, t] (mean over the kept frames of each frame's lowest-5 % baseline, raw counts)
               for the steps subtract_recorded_background and apply_response. Both are linear, so doing them
               after averaging gives exactly (raw − B) / R / exposure as before.
  saturation   a pixel at full scale in any frame of a (round, delay) point removes that pixel of that point
               of that round, and aux['saturated'][r, t, px] records it. Kerr Studio removes the whole point of
               that round from any wavelength window that contains a saturated pixel: the recipe step
               round_average (saturation='window') does the same for kinetics.
  frames       aux['frame_counts'][r, t] is the number of frames kept for each point. Kerr Studio pools the
               rounds by frame; round_average (weighting='frames') does the same, 'rounds' weights them equally.
  unstable     frames taken while the CCD temperature was not stabilized (states 1, 2, 4) are dropped when
               exclude_unstable is on; they are always counted.
  position     frames whose reported stage position is further than position_tolerance_um from the plan are
               dropped when a tolerance is given; always counted when the plan is known.

The file is read in blocks of frames, so memory scales with the result (rounds × delays × pixels), not with
the number of frames. The file is opened read-only and never changed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import h5py
import numpy as np

from ..model import Dataset, Signal

SCHEMA_VERSION = 2
UNSTABLE_STATES = (1, 2, 4)
BASELINE_PERCENTILE = 5
BLOCK = 256


def _attr(node, name, default=None):
    value = node.attrs.get(name, default)
    if value is None or isinstance(value, h5py.Empty):
        return default
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return default
    return value


def sha256(path, chunk=1 << 20, cancel=None) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Import cancelled")
            h.update(block)
    return h.hexdigest()


def _wavelengths(f, pixels):
    wl = np.asarray(f['calibration/wavelengths_nm'][:], float) if 'calibration/wavelengths_nm' in f else np.array([])
    wl_unit = 'nm'
    if len(wl) != pixels or not np.isfinite(wl).all():
        wl, wl_unit = np.arange(pixels, dtype=float), 'px'
    return wl, wl_unit


def kerr_units(path):
    with h5py.File(path, 'r') as f:
        return 'ps', _wavelengths(f, f['frame/spectra'].shape[1])[1]


def read_kerr(path, subtract_background: bool = False, apply_response: bool = False, exclude_saturated: bool = True,
              exclude_unstable: bool = False, position_tolerance_um: float | None = None, cancel=None) -> Dataset:
    """subtract_background / apply_response run the matching recipe steps right away (for scripts); in a
    project leave them off and use the steps."""
    path = Path(path)
    with h5py.File(path, 'r') as f:
        version = _attr(f, 'schema_version')
        if version != SCHEMA_VERSION:
            raise ValueError(f'{path.name}: not a Kerr Studio experiment file of schema version {SCHEMA_VERSION} '
                             f'(found {version!r})')
        frame = f['frame']
        count = int(_attr(frame, 'committed_frames', 0))
        if count <= 0:
            raise ValueError(f'{path.name}: the experiment holds no frames')
        acquisition = f['acquisition']
        exposure = _attr(acquisition, 'exposure_s')
        if not exposure or exposure <= 0:
            raise ValueError(f'{path.name}: invalid exposure time')
        pixels = frame['spectra'].shape[1]
        wl, wl_unit = _wavelengths(f, pixels)
        full_scale = _attr(f['instrument/camera'], 'full_scale') if 'instrument/camera' in f else None

        background = None
        if 'background' in f and _attr(f['background'], 'present', False) and 'spectrum' in f['background']:
            background = np.asarray(f['background/spectrum'][:], float)
        response = None
        if 'calibration/response' in f and 'calibration/response_wavelengths_nm' in f:
            rw = np.asarray(f['calibration/response_wavelengths_nm'][:], float)
            rv = np.asarray(f['calibration/response'][:], float)
            if len(rw) >= 2 and wl_unit == 'nm':
                order = np.argsort(rw)
                response = np.interp(wl, rw[order], rv[order], left=np.nan, right=np.nan)

        delays = np.asarray(frame['delay_ps'][:count], float)
        index = np.asarray(frame['index'][:count]).reshape(-1, 3)
        state = np.asarray(frame['temperature_state'][:count]) if 'temperature_state' in frame else np.full(count, -1)
        reported = np.asarray(frame['stage_reported_mm'][:count], float) if 'stage_reported_mm' in frame else None
        targets = np.asarray(acquisition['targets_mm'][:], float) if 'targets_mm' in acquisition else None

        t = np.unique(np.round(delays, 9))
        rounds = np.unique(index[:, 0])
        ti = np.searchsorted(t, np.round(delays, 9))
        ri = np.searchsorted(rounds, index[:, 0])

        unstable = np.isin(state, UNSTABLE_STATES)
        error_um = np.full(count, np.nan)
        if targets is not None and reported is not None:
            points = index[:, 1]
            valid = (points >= 0) & (points < len(targets))
            error_um[valid] = np.abs(reported[valid] - targets[points[valid]]) * 1000
        off = (np.nan_to_num(error_um, nan=0.0) > position_tolerance_um) if position_tolerance_um is not None \
            else np.zeros(count, bool)
        keep = np.ones(count, bool)
        if exclude_unstable:
            keep &= ~unstable
        keep &= ~off

        shape = (len(rounds), len(t), pixels)
        sums = np.zeros(shape); counts = np.zeros(shape[:2]); saturated = np.zeros(shape, bool)
        whole = np.zeros(count, bool)      # frames with every pixel at full scale (import quality)
        base_sums = np.zeros(shape[:2])
        spectra = frame['spectra']
        for a in range(0, count, BLOCK):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Import cancelled")
            b = min(count, a + BLOCK)
            raw = np.asarray(spectra[a:b], float)
            if full_scale is not None:
                hit = raw >= full_scale
                whole[a:b] = hit.all(axis=1)
                if hit.any():
                    rows = np.flatnonzero(hit.any(axis=1) & keep[a:b])   # as Kerr Studio: kept frames only
                    for k in rows:
                        saturated[ri[a + k], ti[a + k]] |= hit[k]
            values = raw / exposure
            k = keep[a:b]
            np.add.at(sums, (ri[a:b][k], ti[a:b][k]), values[k])
            np.add.at(counts, (ri[a:b][k], ti[a:b][k]), 1)
            np.add.at(base_sums, (ri[a:b][k], ti[a:b][k]), np.percentile(raw[k], BASELINE_PERCENTILE, axis=1))

        with np.errstate(invalid='ignore', divide='ignore'):
            data = sums / counts[..., None]
            frame_baseline = base_sums / counts
        data[counts == 0] = np.nan
        saturated_points = int(saturated.any(axis=2).sum())
        if exclude_saturated:
            data[saturated] = np.nan

        plan = acquisition['delays_ps'][:] if 'delays_ps' in acquisition else None
        frames_per_point = _attr(f['request'], 'frames_per_point') if 'request' in f else None
        nplan = _attr(acquisition, 'rounds', 0) or 0
        quality = {'rounds': [], 'response_ranges': None}
        for rid in sorted(set(rounds.tolist()).union(range(int(nplan)))):
            group = index[:, 0] == rid
            recorded = set(index[group, 1].tolist())
            kept = group & keep
            # Saturation normally masks individual pixels; a frame counts as lost to saturation only when
            # every one of its own pixels is at full scale (per frame, not the per-point mask).
            lost = kept & whole if exclude_saturated else np.zeros(count, bool)
            missing = None if plan is None else [float(x) for i, x in enumerate(plan) if i not in recorded]
            quality['rounds'].append(dict(round=int(rid), planned=None if plan is None or frames_per_point is None
                else int(len(plan) * frames_per_point), recorded=int(group.sum()), valid=int(kept.sum()-lost.sum()),
                temperature=int((group & unstable).sum()) if exclude_unstable else 0,
                position=int((group & off & ~(unstable if exclude_unstable else np.zeros(count,bool))).sum()),
                fully_saturated=int(lost.sum()), missing_delays_ps=missing,
                empty_reason=('not acquired' if not group.any() else 'no valid frames after filtering') if not (kept & ~lost).any() else ''))
        root = {k: _attr(f, k) for k in ('run_id', 'source_mode', 'created_utc', 'ended_utc', 'terminal_status',
                                          'software_version', 'completed_rounds')}
        settings = {k: _attr(acquisition, k) for k in ('center_nm', 'grating', 'slit_um', 'readout_mode', 'hbin', 'vbin')}
        camera = _attr(f['instrument/camera'], 'model') if 'instrument/camera' in f else None

    notes = [f'Imported Kerr Studio HDF5 {path.name}: {count} frames → {len(rounds)} round(s) × {len(t)} delays × {pixels} px '
             f'(raw counts per second; background and response are recipe steps)',
             'background recorded' if background is not None else 'no background recorded',
             'intensity response stored' if response is not None else 'no intensity response in the file',
             f'saturated points: {saturated_points}' + (' (saturated pixels excluded)' if exclude_saturated and saturated_points else ''),
             f'unstable-temperature frames: {int(unstable.sum())}' + (' (excluded)' if exclude_unstable and unstable.any() else ''),
             f'off-position frames: {int(off.sum())}' if position_tolerance_um is not None else 'position tolerance: off']
    meta = dict(import_quality=quality, source=str(path), source_sha256=sha256(path, cancel=cancel), importer='kerr_h5', exposure_s=exposure, camera=camera,
                frames=count, saturated_points=saturated_points, unstable_frames=int(unstable.sum()),
                off_position_frames=int(off.sum()), position_error_max_um=(float(np.nanmax(error_um)) if np.isfinite(error_um).any() else None),
                round_ids=[int(r) for r in rounds], **{k: v for k, v in root.items() if v is not None},
                **{k: v for k, v in settings.items() if v is not None})
    aux = {'frame_baseline': frame_baseline, 'frame_counts': counts, 'saturated': saturated}
    if background is not None:
        aux['background'] = background
    if response is not None:
        from ..steps import response_ranges
        quality['response_ranges'] = response_ranges(wl, response, 0.05)
        aux['response'] = response
    ds = Dataset(t=t, wl=wl, data=data, kind='TRPL', signal=Signal('PL intensity', 'counts s⁻¹'), t_unit='ps',
                 wl_unit=wl_unit, name=path.stem, meta=meta, aux=aux, log=('; '.join(notes),))
    from ..steps import STEPS
    if subtract_background:
        ds = STEPS['subtract_recorded_background'].func(ds, source='recorded' if background is not None else 'frame_baseline')
    if apply_response and response is not None:
        ds = STEPS['apply_response'].func(ds)
    return ds
