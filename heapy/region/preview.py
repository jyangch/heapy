"""Event loading, viewport binning, WT 1-D strip, and quick-look diagnostics."""

import base64
from dataclasses import dataclass
import gzip
import math
import os
import warnings

from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
import numpy as np

from ..util.data import intersection, union
from ..util.psf import (
    FXT_PSF_PARAMS,
    XRT_PSF_PARAMS,
    evaluate_king_gaussian,
    validate_psf_params,
)
from ..util.significance import ppsig
from ..util.tools import validate_scalar
from .geometry import (
    RegionSet,
    _compute_padded_shape_bbox,
    estimate_region_area,
    evaluate_region_mask,
    evaluate_shape_mask,
)
from .wcs import build_event_wcs

MAX_VIEWPORT_GRID = 1024
_DEFAULT_MAX_GRID = 512
_WT_ANGLE_DRIFT_DEG = 2.0
_WT_PERP_SHIFT_PX = 2.0
_WT_SCALE_TOL = 0.15
_WT_PERP_RMS_WARN_PX = 3.0
_WT_RADIAL_ANGLE_WARN_DEG = 5.0
_WT_PA_WARN_DEG = 15.0
_WT_BACKSCAL_MISMATCH_RTOL = 0.05
_DEFAULT_RADIAL_NBINS = 24
_DEFAULT_CENTROID_MAX_ITER = 10
_DEFAULT_CENTROID_TOL_PX = 0.05
_OVERLAP_GRID_N = 64
_MAX_AREA_CACHE_ENTRIES = 64
_SIGNIFICANCE_NOTE = 'Local quick-look significance (not a blind-search detection significance)'


def _validate_range_pair(name, pair, *, allow_none=False):
    """Validate a finite two-element increasing interval ``(low, high)``."""

    if pair is None:
        if allow_none:
            return None
        raise ValueError(f'{name} must be a (low, high) pair, got None')

    if isinstance(pair, np.ndarray):
        if pair.ndim != 1 or pair.size != 2:
            raise ValueError(f'{name} must have length 2, got shape {pair.shape}')
        raw = pair.tolist()
    elif isinstance(pair, (tuple, list)) and len(pair) == 2:
        raw = pair
    else:
        raise ValueError(f'{name} must be a 2-element sequence, got {pair!r}')

    low = validate_scalar(f'{name}[0]', raw[0], float)
    high = validate_scalar(f'{name}[1]', raw[1], float)
    if high <= low:
        raise ValueError(f'{name} must satisfy low < high, got ({low}, {high})')

    return (low, high)


def _validate_bin_factor(bin_factor):
    """Validate viewport ``bin_factor`` as ``'auto'`` or a positive integer."""

    if isinstance(bin_factor, str):
        if bin_factor.strip().lower() == 'auto':
            return 'auto'
        raise ValueError(f"bin_factor must be 'auto' or positive int, got {bin_factor!r}")

    return validate_scalar('bin_factor', bin_factor, int, ge=1)


def _find_column_index(table_hdu, col_name):
    """Return 1-based FITS column number matching ``col_name`` case-insensitively."""

    target = col_name.upper()
    for idx, name in enumerate(table_hdu.columns.names, start=1):
        if name.upper() == target:
            return idx

    return None


def _read_header_float(evt_header, prim_header, key):
    """Return finite float keyword from EVENTS or PRIMARY header, or ``None``."""

    for header in (evt_header, prim_header):
        raw = header.get(key)
        if raw is None or isinstance(raw, (bool, np.bool_)):
            continue
        if isinstance(raw, (int, float, np.integer, np.floating)):
            value = float(raw)
            if math.isfinite(value):
                return value

    return None


@dataclass(frozen=True)
class WTStripSegment:
    """Represent Swift-XRT WT intervals sharing a common strip geometry.

    Attributes:
        t_start: Segment start time in absolute MET seconds.
        t_stop: Segment stop time in absolute MET seconds.
        exposure: Summed GTI exposure represented by this segment in seconds.
        origin_xy: Reference point ``(x, y)`` along the strip in physical pixels.
        unit_vec: Normalized 2-D direction vector ``(ux, uy)`` along the strip.
        s_min: Signed start offset along ``unit_vec`` from ``origin_xy``.
        s_max: Signed stop offset along ``unit_vec`` from ``origin_xy``.
        gti: Optional tuple of member ``(start, stop)`` GTI intervals in MET
            seconds. When empty, ``((t_start, t_stop),)`` is used.
    """

    t_start: float
    t_stop: float
    exposure: float
    origin_xy: tuple[float, float]
    unit_vec: tuple[float, float]
    s_min: float
    s_max: float
    gti: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):

        t_start = validate_scalar('t_start', self.t_start, float)
        t_stop = validate_scalar('t_stop', self.t_stop, float, ge=t_start)
        exposure = validate_scalar('exposure', self.exposure, float, ge=0.0)
        origin_xy = self._validate_xy_pair('origin_xy', self.origin_xy)
        raw_vec = self._validate_xy_pair('unit_vec', self.unit_vec)
        vec_norm = math.hypot(raw_vec[0], raw_vec[1])
        if vec_norm <= 0.0:
            raise ValueError('unit_vec must have non-zero length')
        unit_vec = (raw_vec[0] / vec_norm, raw_vec[1] / vec_norm)
        s_min = validate_scalar('s_min', self.s_min, float)
        s_max = validate_scalar('s_max', self.s_max, float, ge=s_min)
        if not isinstance(self.gti, (tuple, list)):
            raise ValueError(f'gti must be a tuple or list, got {type(self.gti).__name__}')
        norm_gti = tuple(
            _validate_range_pair(f'gti[{idx}]', item) for idx, item in enumerate(self.gti)
        )

        object.__setattr__(self, 't_start', t_start)
        object.__setattr__(self, 't_stop', t_stop)
        object.__setattr__(self, 'exposure', exposure)
        object.__setattr__(self, 'origin_xy', origin_xy)
        object.__setattr__(self, 'unit_vec', unit_vec)
        object.__setattr__(self, 's_min', s_min)
        object.__setattr__(self, 's_max', s_max)
        object.__setattr__(self, 'gti', norm_gti)

    @staticmethod
    def _validate_xy_pair(name, pair):
        """Validate a finite two-element numeric pair ``(x, y)``."""

        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f'{name} must be a 2-element sequence, got {pair!r}')

        return (
            validate_scalar(f'{name}[0]', pair[0], float),
            validate_scalar(f'{name}[1]', pair[1], float),
        )

    def to_dict(self):
        """Return a JSON-serializable dictionary for this strip segment."""

        return {
            't_start': self.t_start,
            't_stop': self.t_stop,
            'exposure': self.exposure,
            'origin_xy': list(self.origin_xy),
            'unit_vec': list(self.unit_vec),
            's_min': self.s_min,
            's_max': self.s_max,
            'gti': [list(pair) for pair in self.gti],
        }


@dataclass(frozen=True)
class WTStripModel:
    """Collection of 1-D strip segments describing a WT-mode observation.

    Attributes:
        segments: Tuple of ``WTStripSegment`` instances in chronological order.
        source: Estimation method (``'detx_window'``, ``'rawx_window'``, or
            ``'pca_fallback'``).
        warnings: Tuple of diagnostic warnings emitted during estimation.
    """

    segments: tuple[WTStripSegment, ...]
    source: str
    warnings: tuple[str, ...] = ()

    def __post_init__(self):

        if not isinstance(self.segments, (tuple, list)):
            raise ValueError(
                f'segments must be a tuple or list, got {type(self.segments).__name__}'
            )
        norm_segments = tuple(self.segments)
        if not norm_segments:
            raise ValueError('segments must be non-empty')
        for idx, seg in enumerate(norm_segments):
            if not isinstance(seg, WTStripSegment):
                raise ValueError(
                    f'segments[{idx}] must be WTStripSegment, got {type(seg).__name__}'
                )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(f'source must be a non-empty str, got {self.source!r}')
        if not isinstance(self.warnings, (tuple, list)):
            raise ValueError(
                f'warnings must be a tuple or list, got {type(self.warnings).__name__}'
            )
        norm_warnings = tuple(self.warnings)
        for idx, msg in enumerate(norm_warnings):
            if not isinstance(msg, str):
                raise ValueError(f'warnings[{idx}] must be str, got {type(msg).__name__}')

        object.__setattr__(self, 'segments', norm_segments)
        object.__setattr__(self, 'source', self.source.strip())
        object.__setattr__(self, 'warnings', norm_warnings)

    @property
    def total_exposure(self):
        """Return total exposure across all segments in seconds."""

        return float(sum(seg.exposure for seg in self.segments))

    def to_dict(self):
        """Return a JSON-serializable dictionary for this strip model."""

        return {
            'segments': [seg.to_dict() for seg in self.segments],
            'source': self.source,
            'warnings': list(self.warnings),
            'total_exposure': self.total_exposure,
        }


def _fit_det_strip(x_vals, y_vals, det_vals, det_window, col_name='DETX'):
    """Fit a linear strip mapping ``det_vals -> (x, y)`` with quality checks."""

    valid = np.isfinite(det_vals)
    if np.count_nonzero(valid) < 2:
        return None, ()

    x_use = x_vals[valid].astype(np.float64, copy=False)
    y_use = y_vals[valid].astype(np.float64, copy=False)
    d_use = det_vals[valid].astype(np.float64, copy=False)

    d_mean = float(np.mean(d_use))
    col_offset = d_use - d_mean
    col_ss = float(np.dot(col_offset, col_offset))
    if col_ss <= 0.0:
        return None, ()

    x_mean = float(np.mean(x_use))
    y_mean = float(np.mean(y_use))
    dx_dcol = float(np.dot(col_offset, x_use - x_mean) / col_ss)
    dy_dcol = float(np.dot(col_offset, y_use - y_mean) / col_ss)
    pix_per_col = math.hypot(dx_dcol, dy_dcol)
    if pix_per_col <= 0.0 or not math.isfinite(pix_per_col):
        return None, ()

    ux = dx_dcol / pix_per_col
    uy = dy_dcol / pix_per_col
    d_lo, d_hi = det_window
    d_mid = 0.5 * (d_lo + d_hi)
    origin_x = x_mean + dx_dcol * (d_mid - d_mean)
    origin_y = y_mean + dy_dcol * (d_mid - d_mean)
    half_len = 0.5 * pix_per_col * (d_hi - d_lo)

    fit_warns = []
    if abs(pix_per_col - 1.0) > _WT_SCALE_TOL:
        fit_warns.append(
            f'WT {col_name} strip fit scale ({pix_per_col:.3f} px/col) deviates from 1.0 px/col; '
            'strip geometry may be degraded by settling/slewing or varying DETY'
        )
    perp_resid = (x_use - origin_x) * (-uy) + (y_use - origin_y) * ux
    perp_rms = float(np.sqrt(np.mean(perp_resid * perp_resid)))
    if perp_rms > _WT_PERP_RMS_WARN_PX:
        fit_warns.append(
            f'WT {col_name} strip fit perpendicular RMS scatter ({perp_rms:.2f} px) exceeds '
            f'{_WT_PERP_RMS_WARN_PX:.1f} px; 1-D strip estimate may be degraded'
        )

    return ((origin_x, origin_y), (ux, uy), -half_len, half_len), tuple(fit_warns)


def _fit_pca_strip(x_vals, y_vals):
    """Fit a WT 1-D strip axis via PCA on ``(x_vals, y_vals)``."""

    if x_vals.size < 2:
        return None

    x_use = x_vals.astype(np.float64, copy=False)
    y_use = y_vals.astype(np.float64, copy=False)
    x_mean = float(np.mean(x_use))
    y_mean = float(np.mean(y_use))
    dx = x_use - x_mean
    dy = y_use - y_mean
    cov = np.array(
        [
            [float(np.dot(dx, dx)), float(np.dot(dx, dy))],
            [float(np.dot(dx, dy)), float(np.dot(dy, dy))],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    if not np.all(np.isfinite(eigvals)) or eigvals[1] <= 0.0:
        return None

    ux = float(eigvecs[0, 1])
    uy = float(eigvecs[1, 1])
    proj = dx * ux + dy * uy
    s_min = float(np.min(proj))
    s_max = float(np.max(proj))
    if s_max <= s_min:
        return None

    return ((x_mean, y_mean), (ux, uy), s_min, s_max)


def _is_strip_pair_compatible(fit_a, fit_b):
    """Return ``True`` when two strip fits agree within angle and shift tolerances."""

    (ox_a, oy_a), (ux_a, uy_a), _, _ = fit_a
    (ox_b, oy_b), (ux_b, uy_b), _, _ = fit_b
    dot = min(1.0, max(0.0, abs(ux_a * ux_b + uy_a * uy_b)))
    ang_diff_deg = math.degrees(math.acos(dot))
    perp_shift = abs((ox_b - ox_a) * uy_a - (oy_b - oy_a) * ux_a)

    return ang_diff_deg <= _WT_ANGLE_DRIFT_DEG and perp_shift <= _WT_PERP_SHIFT_PX


def _cross_check_pa_pnt(unit_vec, origin_xy, event_wcs, pa_pnt):
    """Return a warning message when strip sky PA strongly disagrees with ``PA_PNT``."""

    if pa_pnt is None or event_wcs is None or not event_wcs.is_celestial:
        return None

    try:
        jac = event_wcs.local_jacobian(origin_xy[0], origin_xy[1])
    except ValueError:
        return None

    east_north = jac @ np.array(unit_vec, dtype=np.float64)
    if math.hypot(east_north[0], east_north[1]) <= 0.0:
        return None

    strip_pa = math.degrees(math.atan2(east_north[0], east_north[1])) % 180.0
    ref_pa = pa_pnt % 180.0
    diff_0 = abs((strip_pa - ref_pa + 90.0) % 180.0 - 90.0)
    diff_90 = abs((strip_pa - (ref_pa + 90.0) + 90.0) % 180.0 - 90.0)
    if min(diff_0, diff_90) > _WT_PA_WARN_DEG:
        return (
            f'WT strip sky PA ({strip_pa:.1f} deg) differs from PA_PNT ({pa_pnt:.1f} deg) '
            f'by {min(diff_0, diff_90):.1f} deg modulo 90 deg'
        )

    return None


def _build_wt_strip_model(x, y, time, gti, evt_hdu, prim_header, event_wcs):
    """Estimate single- or multi-GTI ``WTStripModel`` from full WT events."""

    evt_hdr = evt_hdu.header
    warn_list = []

    wm1stcol = _read_header_float(evt_hdr, prim_header, 'WM1STCOL')
    wmcolnum = _read_header_float(evt_hdr, prim_header, 'WMCOLNUM')
    pa_pnt = _read_header_float(evt_hdr, prim_header, 'PA_PNT')

    det_vals = None
    det_window = None
    det_col_name = None
    source = 'pca_fallback'

    has_window = wm1stcol is not None and wmcolnum is not None and wmcolnum > 0.0
    if has_window:
        win_lo = wm1stcol - 0.5
        win_hi = wm1stcol + wmcolnum - 0.5
        for col_name, src_name in (('DETX', 'detx_window'), ('RAWX', 'rawx_window')):
            col_idx = _find_column_index(evt_hdu, col_name)
            if col_idx is None:
                continue
            raw_det = np.asarray(evt_hdu.data[evt_hdu.columns.names[col_idx - 1]], dtype=np.float64)
            finite_det = raw_det[np.isfinite(raw_det)]
            if finite_det.size < 2:
                continue
            if float(finite_det.max()) >= win_lo - 2.0 and float(finite_det.min()) <= win_hi + 2.0:
                det_vals = raw_det
                det_window = (win_lo, win_hi)
                det_col_name = col_name
                source = src_name
                break
            if det_vals is None:
                det_vals = raw_det
                det_window = (float(finite_det.min()) - 0.5, float(finite_det.max()) + 0.5)
                det_col_name = col_name
                source = src_name
                warn_list.append(
                    f'{col_name} values fall outside WM1STCOL/WMCOLNUM window; '
                    'using observed detector column span for WT strip'
                )

    if det_vals is None:
        warn_list.append(
            'Missing DETX/RAWX or WM1STCOL/WMCOLNUM keywords; '
            'using full-event PCA fallback for approximate WT strip geometry'
        )

    def fit_subset(mask):

        if det_vals is not None:
            return _fit_det_strip(
                x[mask], y[mask], det_vals[mask], det_window, col_name=det_col_name
            )

        return _fit_pca_strip(x[mask], y[mask]), ()

    groups = []
    if gti.shape[0] > 0:
        for row in gti:
            t_start = float(row[0])
            t_stop = float(row[1])
            exp_val = max(0.0, t_stop - t_start)
            mask = (time >= t_start) & (time <= t_stop)
            fit, fit_warns = fit_subset(mask)
            if fit is None:
                continue
            if groups and _is_strip_pair_compatible(groups[-1]['ref_fit'], fit):
                groups[-1]['t_stop'] = t_stop
                groups[-1]['exposure'] += exp_val
                groups[-1]['mask'] |= mask
                groups[-1]['gti'].append((t_start, t_stop))
            else:
                groups.append(
                    {
                        't_start': t_start,
                        't_stop': t_stop,
                        'exposure': exp_val,
                        'mask': mask.copy(),
                        'ref_fit': fit,
                        'ref_warns': fit_warns,
                        'gti': [(t_start, t_stop)],
                    }
                )

    segments = []
    for seg_idx, group in enumerate(groups):
        merged_fit, merged_warns = fit_subset(group['mask'])
        if merged_fit is None:
            merged_fit = group['ref_fit']
            merged_warns = group['ref_warns']
        origin_xy, unit_vec, s_min, s_max = merged_fit
        for msg in merged_warns:
            full_msg = msg if len(groups) == 1 else f'WT segment {seg_idx}: {msg}'
            if full_msg not in warn_list:
                warn_list.append(full_msg)
        segments.append(
            WTStripSegment(
                t_start=group['t_start'],
                t_stop=group['t_stop'],
                exposure=group['exposure'],
                origin_xy=origin_xy,
                unit_vec=unit_vec,
                s_min=s_min,
                s_max=s_max,
                gti=tuple(group['gti']),
            )
        )

    if not segments:
        all_mask = np.ones(x.size, dtype=bool)
        fallback_fit, fallback_warns = fit_subset(all_mask)
        if fallback_fit is None:
            return None
        for msg in fallback_warns:
            if msg not in warn_list:
                warn_list.append(msg)
        t_start = float(gti[0, 0]) if gti.shape[0] > 0 else float(time.min())
        t_stop = float(gti[-1, 1]) if gti.shape[0] > 0 else float(time.max())
        total_exp = (
            float(np.sum(gti[:, 1] - gti[:, 0])) if gti.shape[0] > 0 else max(0.0, t_stop - t_start)
        )
        member_gti = (
            tuple((float(row[0]), float(row[1])) for row in gti)
            if gti.shape[0] > 0
            else (((t_start, t_stop),) if t_stop > t_start else ())
        )
        origin_xy, unit_vec, s_min, s_max = fallback_fit
        segments.append(
            WTStripSegment(
                t_start=t_start,
                t_stop=t_stop,
                exposure=total_exp,
                origin_xy=origin_xy,
                unit_vec=unit_vec,
                s_min=s_min,
                s_max=s_max,
                gti=member_gti,
            )
        )

    for seg_idx, seg in enumerate(segments):
        pa_warn = _cross_check_pa_pnt(seg.unit_vec, seg.origin_xy, event_wcs, pa_pnt)
        if pa_warn is not None:
            full_msg = pa_warn if len(segments) == 1 else f'WT segment {seg_idx}: {pa_warn}'
            if full_msg not in warn_list:
                warn_list.append(full_msg)

    return WTStripModel(segments=tuple(segments), source=source, warnings=tuple(warn_list))


class _DetectorColumnView:
    """Minimal header/columns/data adapter holding finite-filtered DETX/RAWX rows."""

    def __init__(self, evt_hdu, row_mask):

        self.header = evt_hdu.header
        self.columns = evt_hdu.columns
        self.data = {}
        for col_name in ('DETX', 'RAWX'):
            idx = _find_column_index(evt_hdu, col_name)
            if idx is not None:
                real_name = evt_hdu.columns.names[idx - 1]
                self.data[real_name] = np.asarray(evt_hdu.data[real_name])[row_mask]


@dataclass
class EventDataset:
    """Compact in-memory X-ray ``EVENTS`` dataset for quick-look selection."""

    _WT_DATAMODES = frozenset({'WINDOWED', 'WT'})

    path: str
    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    pi: np.ndarray
    gti: np.ndarray
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    time_bounds: tuple[float, float]
    pi_bounds: tuple[int, int]
    tstart: float
    instrument: str
    telescope: str
    datamode: str
    is_wt: bool
    event_wcs: object
    wt_strip: WTStripModel | None
    default_psf_params: tuple[float, float, float, float] | None

    @property
    def n_events(self):
        """Return total number of finite events loaded into memory."""

        return int(self.x.size)

    @staticmethod
    def _read_header_str(evt_header, prim_header, key):
        """Return stripped uppercase string keyword from EVENTS or PRIMARY header."""

        for header in (evt_header, prim_header):
            raw = header.get(key)

            if isinstance(raw, str) and raw.strip():
                return raw.strip().upper()

        return ''

    @staticmethod
    def _is_half_integer(value):
        """Return ``True`` when ``value`` lies on a half-integer pixel edge."""

        return math.isclose(abs(value - math.floor(value)), 0.5, abs_tol=1e-6)

    @staticmethod
    def _resolve_axis_edges(evt_header, col_idx, coord_vals):
        """Determine physical pixel-edge bounds ``(low_edge, high_edge)`` for an axis."""

        raw_min = evt_header.get(f'TLMIN{col_idx}')
        raw_max = evt_header.get(f'TLMAX{col_idx}')
        if (
            raw_min is not None
            and raw_max is not None
            and not isinstance(raw_min, (bool, np.bool_))
            and not isinstance(raw_max, (bool, np.bool_))
            and isinstance(raw_min, (int, float, np.integer, np.floating))
            and isinstance(raw_max, (int, float, np.integer, np.floating))
        ):
            tlmin = float(raw_min)
            tlmax = float(raw_max)
            if math.isfinite(tlmin) and math.isfinite(tlmax) and tlmax > tlmin:
                # preserve half-integer edge headers such as FXT [0.5, 600.5]
                if EventDataset._is_half_integer(tlmin) and EventDataset._is_half_integer(tlmax):
                    return (tlmin, tlmax)

                return (tlmin - 0.5, tlmax + 0.5)

        if coord_vals.size > 0:
            return (
                math.floor(float(coord_vals.min())) - 0.5,
                math.ceil(float(coord_vals.max())) + 0.5,
            )

        return (0.5, 1000.5)

    @staticmethod
    def _infer_default_psf_params(instrument, is_wt):
        """Infer nominal King+Gaussian PSF parameters for supported 2-D imaging modes."""

        if is_wt:
            return None

        inst_upper = instrument.upper()

        if 'FXT' in inst_upper:
            return FXT_PSF_PARAMS
        if 'XRT' in inst_upper:
            return XRT_PSF_PARAMS

        return None

    @classmethod
    def from_fits(cls, path):
        """Load an ``EVENTS`` binary-table FITS file (``.evt``/``.evt.gz``/``.fits``).

        Reads columns directly from the ``EVENTS`` HDU while suppressing
        ``VerifyWarning`` caused by non-standard keywords such as FXT
        ``TNULLn=-1.0``, keeps only finite ``(X, Y, TIME)`` rows, merges GTIs,
        and estimates ``WTStripModel`` when ``DATAMODE`` indicates WT mode.

        Args:
            path: Filesystem path to the FITS event file.

        Returns:
            Populated ``EventDataset`` instance.

        Raises:
            ValueError: If ``EVENTS`` HDU or required ``X``, ``Y``, or ``TIME``
                columns are missing.
        """

        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f'path should be str or PathLike, got {type(path).__name__}')
        abs_path = os.path.abspath(os.fspath(path))

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', VerifyWarning)
            with fits.open(abs_path) as hdul:
                if 'EVENTS' not in hdul:
                    raise ValueError(f'FITS file has no EVENTS HDU: {abs_path}')

                prim_hdr = hdul[0].header
                evt_hdu = hdul['EVENTS']
                evt_hdr = evt_hdu.header

                x_col = _find_column_index(evt_hdu, 'X')
                y_col = _find_column_index(evt_hdu, 'Y')
                t_col = _find_column_index(evt_hdu, 'TIME')
                pi_col = _find_column_index(evt_hdu, 'PI')

                missing = [
                    name
                    for name, idx in (('X', x_col), ('Y', y_col), ('TIME', t_col))
                    if idx is None
                ]
                if missing:
                    raise ValueError(f'EVENTS HDU missing required columns {missing}: {abs_path}')

                col_names = evt_hdu.columns.names
                raw_x = np.asarray(evt_hdu.data[col_names[x_col - 1]], dtype=np.float64)
                raw_y = np.asarray(evt_hdu.data[col_names[y_col - 1]], dtype=np.float64)
                raw_time = np.asarray(evt_hdu.data[col_names[t_col - 1]], dtype=np.float64)

                finite_mask = np.isfinite(raw_x) & np.isfinite(raw_y) & np.isfinite(raw_time)
                x_vals = np.ascontiguousarray(raw_x[finite_mask], dtype=np.float32)
                y_vals = np.ascontiguousarray(raw_y[finite_mask], dtype=np.float32)
                time_vals = np.ascontiguousarray(raw_time[finite_mask], dtype=np.float64)

                if pi_col is not None:
                    raw_pi = np.asarray(evt_hdu.data[col_names[pi_col - 1]])[finite_mask]
                    if np.issubdtype(raw_pi.dtype, np.floating):
                        clean_pi = np.where(np.isfinite(raw_pi), raw_pi, 0.0)
                        pi_vals = np.ascontiguousarray(clean_pi, dtype=np.int32)
                    else:
                        pi_vals = np.ascontiguousarray(raw_pi, dtype=np.int32)
                else:
                    pi_vals = np.zeros(x_vals.size, dtype=np.int32)

                gti_intervals = []
                gti_name = next((name for name in ('GTI', 'STDGTI') if name in hdul), None)
                if gti_name is not None:
                    gti_hdu = hdul[gti_name]
                    start_col = _find_column_index(gti_hdu, 'START')
                    stop_col = _find_column_index(gti_hdu, 'STOP')
                    if start_col is not None and stop_col is not None:
                        g_starts = np.asarray(
                            gti_hdu.data[gti_hdu.columns.names[start_col - 1]], dtype=np.float64
                        )
                        g_stops = np.asarray(
                            gti_hdu.data[gti_hdu.columns.names[stop_col - 1]], dtype=np.float64
                        )
                        good_gti = (
                            np.isfinite(g_starts) & np.isfinite(g_stops) & (g_stops > g_starts)
                        )
                        if np.any(good_gti):
                            pairs = np.column_stack((g_starts[good_gti], g_stops[good_gti]))
                            gti_intervals = union(pairs.tolist())

                if gti_intervals:
                    gti_arr = np.asarray(gti_intervals, dtype=np.float64)
                elif time_vals.size > 0 and float(time_vals.max()) > float(time_vals.min()):
                    gti_arr = np.array(
                        [[float(time_vals.min()), float(time_vals.max())]], dtype=np.float64
                    )
                else:
                    gti_arr = np.empty((0, 2), dtype=np.float64)

                x_bounds = cls._resolve_axis_edges(evt_hdr, x_col, x_vals)
                y_bounds = cls._resolve_axis_edges(evt_hdr, y_col, y_vals)

                if time_vals.size > 0:
                    time_bounds = (float(time_vals.min()), float(time_vals.max()))
                elif gti_arr.shape[0] > 0:
                    time_bounds = (float(gti_arr[0, 0]), float(gti_arr[-1, 1]))
                else:
                    time_bounds = (0.0, 0.0)

                pi_bounds = (int(pi_vals.min()), int(pi_vals.max())) if pi_vals.size > 0 else (0, 0)

                tstart_hdr = _read_header_float(evt_hdr, prim_hdr, 'TSTART')
                if tstart_hdr is not None:
                    tstart = tstart_hdr
                elif gti_arr.shape[0] > 0:
                    tstart = float(gti_arr[0, 0])
                else:
                    tstart = time_bounds[0]

                instrument = cls._read_header_str(evt_hdr, prim_hdr, 'INSTRUME')
                telescope = cls._read_header_str(evt_hdr, prim_hdr, 'TELESCOP')
                datamode = cls._read_header_str(evt_hdr, prim_hdr, 'DATAMODE')
                is_wt = datamode in cls._WT_DATAMODES or datamode.startswith('WINDOWED')
                event_wcs = build_event_wcs(evt_hdr, x_col, y_col)
                default_psf_params = cls._infer_default_psf_params(instrument, is_wt)

                wt_strip = None
                if is_wt and x_vals.size >= 2:
                    det_hdu = _DetectorColumnView(evt_hdu, finite_mask)
                    wt_strip = _build_wt_strip_model(
                        x_vals, y_vals, time_vals, gti_arr, det_hdu, prim_hdr, event_wcs
                    )

        return cls(
            path=abs_path,
            x=x_vals,
            y=y_vals,
            time=time_vals,
            pi=pi_vals,
            gti=gti_arr,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            time_bounds=time_bounds,
            pi_bounds=pi_bounds,
            tstart=tstart,
            instrument=instrument,
            telescope=telescope,
            datamode=datamode,
            is_wt=is_wt,
            event_wcs=event_wcs,
            wt_strip=wt_strip,
            default_psf_params=default_psf_params,
        )


def _validate_canvas_args(width_px, height_px, x_edges, y_edges):
    """Validate canvas pixel dimensions and physical viewport edge pairs."""

    w_val = validate_scalar('width_px', width_px, float, gt=0.0)
    h_val = validate_scalar('height_px', height_px, float, gt=0.0)
    x0, x1 = _validate_range_pair('x_edges', x_edges)
    y0, y1 = _validate_range_pair('y_edges', y_edges)

    return w_val, h_val, x0, x1, y0, y1


def canvas_to_physical(cx, cy, width_px, height_px, x_edges, y_edges):
    """Map HTML5 canvas pixel coordinates ``(cx, cy)`` to physical ``(x, y)``.

    Flips the vertical axis to match ``origin='lower'`` rendering, so
    ``cy = 0`` maps to ``y_edges[1]`` and ``cy = height_px`` maps to
    ``y_edges[0]``.

    Args:
        cx: Canvas X coordinate in pixels from left edge.
        cy: Canvas Y coordinate in pixels from top edge.
        width_px: Positive canvas width in pixels.
        height_px: Positive canvas height in pixels.
        x_edges: Viewport horizontal physical edge pair ``(x0, x1)``.
        y_edges: Viewport vertical physical edge pair ``(y0, y1)``.

    Returns:
        Tuple ``(phys_x, phys_y)`` in 1-based physical pixel coordinates.
    """

    cx_val = validate_scalar('cx', cx, float)
    cy_val = validate_scalar('cy', cy, float)
    w_val, h_val, x0, x1, y0, y1 = _validate_canvas_args(width_px, height_px, x_edges, y_edges)

    phys_x = x0 + (cx_val / w_val) * (x1 - x0)
    phys_y = y1 - (cy_val / h_val) * (y1 - y0)

    return (phys_x, phys_y)


def physical_to_canvas(phys_x, phys_y, width_px, height_px, x_edges, y_edges):
    """Map physical ``(x, y)`` coordinates to HTML5 canvas ``(cx, cy)`` pixels.

    Exact inverse of :func:`canvas_to_physical`.

    Args:
        phys_x: Physical X coordinate.
        phys_y: Physical Y coordinate.
        width_px: Positive canvas width in pixels.
        height_px: Positive canvas height in pixels.
        x_edges: Viewport horizontal physical edge pair ``(x0, x1)``.
        y_edges: Viewport vertical physical edge pair ``(y0, y1)``.

    Returns:
        Tuple ``(cx, cy)`` in canvas pixel coordinates.
    """

    px_val = validate_scalar('phys_x', phys_x, float)
    py_val = validate_scalar('phys_y', phys_y, float)
    w_val, h_val, x0, x1, y0, y1 = _validate_canvas_args(width_px, height_px, x_edges, y_edges)

    cx_val = ((px_val - x0) / (x1 - x0)) * w_val
    cy_val = ((y1 - py_val) / (y1 - y0)) * h_val

    return (cx_val, cy_val)


def _filter_event_indices(dataset, time_range=None, pi_range=None, gti_intervals=None):
    """Return integer indices of events passing time, PI, and optional GTI filters."""

    mask = np.ones(dataset.n_events, dtype=bool)
    if time_range is not None:
        t_lo, t_hi = _validate_range_pair('time_range', time_range)
        mask &= (dataset.time >= t_lo) & (dataset.time <= t_hi)
    if pi_range is not None:
        pi_lo, pi_hi = _validate_range_pair('pi_range', pi_range)
        mask &= (dataset.pi >= pi_lo) & (dataset.pi <= pi_hi)

    if gti_intervals is not None:
        if len(gti_intervals) == 0:
            return np.empty(0, dtype=np.intp)
        in_gti = np.zeros(dataset.n_events, dtype=bool)
        for g_start, g_stop in gti_intervals:
            in_gti |= (dataset.time >= g_start) & (dataset.time <= g_stop)
        mask &= in_gti

    return np.flatnonzero(mask)


def compute_viewport_image(
    dataset,
    x_range=None,
    y_range=None,
    *,
    time_range=None,
    pi_range=None,
    max_grid=_DEFAULT_MAX_GRID,
    bin_factor='auto',
):
    """Bin events into a hard-capped ``origin='lower'`` 2-D viewport array.

    ``time_range`` is specified in absolute MET seconds matching
    ``dataset.time`` and ``dataset.gti``. Grid dimensions are strictly capped
    at ``min(max_grid, MAX_VIEWPORT_GRID)`` per axis so full-field views of
    large detectors (such as EP-WXT 10000x10000) never over-allocate.

    Args:
        dataset: Loaded ``EventDataset`` instance.
        x_range: Optional ``(x0, x1)`` viewport range; defaults to
            ``dataset.x_bounds``.
        y_range: Optional ``(y0, y1)`` viewport range; defaults to
            ``dataset.y_bounds``.
        time_range: Optional ``(t0, t1)`` filter in absolute MET seconds.
        pi_range: Optional ``(pi0, pi1)`` filter in PI channels.
        max_grid: Positive requested max grid size per axis (hard-capped at
            ``MAX_VIEWPORT_GRID``).
        bin_factor: ``'auto'`` or positive integer pixel bin factor.

    Returns:
        Dictionary containing ``counts`` (``float32`` array of shape
        ``(ny, nx)`` with ``row=0`` at ``y0``), ``x_edges``, ``y_edges``,
        ``nx``, ``ny``, ``bin_size``, ``clamped``, ``n_in_view``, and
        ``n_filtered``.
    """

    if not isinstance(dataset, EventDataset):
        raise TypeError(f'dataset should be EventDataset, got {type(dataset).__name__}')
    req_max = validate_scalar('max_grid', max_grid, int, ge=1)
    eff_max = min(req_max, MAX_VIEWPORT_GRID)
    factor = _validate_bin_factor(bin_factor)

    x0, x1 = dataset.x_bounds if x_range is None else _validate_range_pair('x_range', x_range)
    y0, y1 = dataset.y_bounds if y_range is None else _validate_range_pair('y_range', y_range)
    t_range = _validate_range_pair('time_range', time_range, allow_none=True)
    span_x = x1 - x0
    span_y = y1 - y0
    max_span = max(span_x, span_y)
    min_bin_for_cap = max_span / eff_max

    if factor == 'auto':
        bin_size = max(1.0, min_bin_for_cap)
        clamped = req_max > MAX_VIEWPORT_GRID and max_span > eff_max
    else:
        req_bin = float(factor)
        if min_bin_for_cap > req_bin:
            bin_size = min_bin_for_cap
            clamped = True
        else:
            bin_size = req_bin
            clamped = False

    is_integer_bin = abs(bin_size - round(bin_size)) < 1e-12
    if is_integer_bin:
        x_origin = float(dataset.x_bounds[0])
        y_origin = float(dataset.y_bounds[0])
        snap_x0 = x_origin + math.floor((x0 - x_origin) / bin_size + 1e-12) * bin_size
        snap_x1 = x_origin + math.ceil((x1 - x_origin) / bin_size - 1e-12) * bin_size
        snap_y0 = y_origin + math.floor((y0 - y_origin) / bin_size + 1e-12) * bin_size
        snap_y1 = y_origin + math.ceil((y1 - y_origin) / bin_size - 1e-12) * bin_size
        snap_nx = max(1, round((snap_x1 - snap_x0) / bin_size))
        snap_ny = max(1, round((snap_y1 - snap_y0) / bin_size))
        if snap_nx <= eff_max and snap_ny <= eff_max:
            x0 = snap_x0
            y0 = snap_y0
            nx = snap_nx
            ny = snap_ny
        else:
            x0 = snap_x0
            y0 = snap_y0
            bin_size = max(snap_x1 - x0, snap_y1 - y0) / eff_max
            clamped = factor != 'auto' or (req_max > MAX_VIEWPORT_GRID and max_span > eff_max)
            nx = max(1, min(eff_max, math.ceil((snap_x1 - x0) / bin_size)))
            ny = max(1, min(eff_max, math.ceil((snap_y1 - y0) / bin_size)))
    else:
        nx = max(1, min(eff_max, math.ceil(span_x / bin_size)))
        ny = max(1, min(eff_max, math.ceil(span_y / bin_size)))

    x1_eff = x0 + nx * bin_size
    y1_eff = y0 + ny * bin_size

    active_gti, _ = _resolve_active_gti_and_span(dataset, t_range)
    filt_idx = _filter_event_indices(
        dataset, time_range=t_range, pi_range=pi_range, gti_intervals=active_gti
    )
    fx = dataset.x[filt_idx]
    fy = dataset.y[filt_idx]
    in_view = (fx >= x0) & (fx <= x1_eff) & (fy >= y0) & (fy <= y1_eff)
    vx = fx[in_view]
    vy = fy[in_view]

    hist, _, _ = np.histogram2d(vx, vy, bins=[nx, ny], range=[[x0, x1_eff], [y0, y1_eff]])
    counts = np.ascontiguousarray(hist.T, dtype=np.float32)

    return {
        'counts': counts,
        'x_edges': (float(x0), float(x1_eff)),
        'y_edges': (float(y0), float(y1_eff)),
        'nx': int(nx),
        'ny': int(ny),
        'bin_size': float(bin_size),
        'clamped': bool(clamped),
        'n_in_view': int(vx.size),
        'n_filtered': int(filt_idx.size),
    }


def encode_viewport_counts(counts):
    """Compress a 2-D float32 viewport array to a gzipped base64 ASCII string."""

    arr = np.asarray(counts, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f'counts must be a 2-D array, got shape {arr.shape}')
    payload = np.ascontiguousarray(arr, dtype=np.float32).tobytes(order='C')

    return base64.b64encode(gzip.compress(payload)).decode('ascii')


def _calc_segment_active_weight(seg, time_range):
    """Return exposure weight of ``seg`` intersected with ``time_range``."""

    if time_range is None:
        return seg.exposure

    t_lo, t_hi = time_range
    member_gti = seg.gti if seg.gti else ((seg.t_start, seg.t_stop),)
    overlaps = intersection([[t_lo, t_hi]], [list(pair) for pair in member_gti])

    return float(sum(stop - start for start, stop in overlaps))


def _evaluate_wt_segments(
    wt_strip, src_set, bkg_set, *, time_range=None, extra_excludes=None, n_samples=1024
):
    """Return global WT lengths, ratio, overlap flag, and per-segment lengths."""

    if not isinstance(wt_strip, WTStripModel):
        raise TypeError(f'wt_strip should be WTStripModel, got {type(wt_strip).__name__}')
    if not isinstance(src_set, RegionSet):
        raise TypeError(f'src_set should be RegionSet, got {type(src_set).__name__}')
    if not isinstance(bkg_set, RegionSet):
        raise TypeError(f'bkg_set should be RegionSet, got {type(bkg_set).__name__}')
    if extra_excludes is not None:
        if not isinstance(extra_excludes, RegionSet):
            raise TypeError(
                f'extra_excludes should be RegionSet or None, got {type(extra_excludes).__name__}'
            )
        if extra_excludes.includes:
            raise ValueError('extra_excludes must contain only exclusion shapes')

    t_range = _validate_range_pair('time_range', time_range, allow_none=True)
    n_samp = validate_scalar('n_samples', n_samples, int, ge=2)

    weighted_src = 0.0
    weighted_bkg = 0.0
    total_weight = 0.0
    geom_overlap = False
    seg_lengths = []

    for seg in wt_strip.segments:
        weight = _calc_segment_active_weight(seg, t_range)
        if weight <= 0.0:
            continue

        seg_len = seg.s_max - seg.s_min
        if seg_len <= 0.0:
            continue

        ds = seg_len / n_samp
        s_vals = seg.s_min + (np.arange(n_samp, dtype=np.float64) + 0.5) * ds
        xs = seg.origin_xy[0] + s_vals * seg.unit_vec[0]
        ys = seg.origin_xy[1] + s_vals * seg.unit_vec[1]

        src_mask = evaluate_region_mask(src_set, xs, ys)
        bkg_mask = evaluate_region_mask(bkg_set, xs, ys, extra_excludes=extra_excludes)
        if np.any(src_mask & bkg_mask):
            geom_overlap = True

        src_len_i = float(np.count_nonzero(src_mask)) * ds
        bkg_len_i = float(np.count_nonzero(bkg_mask)) * ds
        member_gti = [list(pair) for pair in (seg.gti if seg.gti else ((seg.t_start, seg.t_stop),))]
        seg_lengths.append((member_gti, src_len_i, bkg_len_i))

        weighted_src += weight * src_len_i
        weighted_bkg += weight * bkg_len_i
        total_weight += weight

    if total_weight <= 0.0:
        return (0.0, 0.0, None, geom_overlap, seg_lengths)

    eff_src_len = weighted_src / total_weight
    eff_bkg_len = weighted_bkg / total_weight
    alpha_wt = weighted_src / weighted_bkg if weighted_bkg > 0.0 else None

    return (eff_src_len, eff_bkg_len, alpha_wt, geom_overlap, seg_lengths)


def _evaluate_wt_geometry(
    wt_strip, src_set, bkg_set, *, time_range=None, extra_excludes=None, n_samples=1024
):
    """Return ``(eff_src_len, eff_bkg_len, alpha_wt, geom_overlap)`` on WT strips."""

    eff_src_len, eff_bkg_len, alpha_wt, geom_overlap, _ = _evaluate_wt_segments(
        wt_strip,
        src_set,
        bkg_set,
        time_range=time_range,
        extra_excludes=extra_excludes,
        n_samples=n_samples,
    )

    return (eff_src_len, eff_bkg_len, alpha_wt, geom_overlap)


def estimate_wt_length_ratio(
    wt_strip,
    src_set,
    bkg_set,
    *,
    time_range=None,
    extra_excludes=None,
    n_samples=1024,
):
    """Estimate exposure-weighted WT 1-D intersection lengths and ratio.

    ``time_range`` is in absolute MET seconds matching ``WTStripSegment``
    bounds. Returns ``alpha_wt = None`` when effective background length is
    zero or no segment overlaps ``time_range``.

    Args:
        wt_strip: ``WTStripModel`` describing the WT strip segment(s).
        src_set: Source ``RegionSet``.
        bkg_set: Background ``RegionSet``.
        time_range: Optional ``(t0, t1)`` interval in absolute MET seconds.
        extra_excludes: Optional pure-exclusion ``RegionSet`` applied to
            background only.
        n_samples: Number of 1-D cell-center samples per segment.

    Returns:
        Tuple ``(eff_src_len, eff_bkg_len, alpha_wt)``.
    """

    eff_src_len, eff_bkg_len, alpha_wt, _ = _evaluate_wt_geometry(
        wt_strip,
        src_set,
        bkg_set,
        time_range=time_range,
        extra_excludes=extra_excludes,
        n_samples=n_samples,
    )

    return (eff_src_len, eff_bkg_len, alpha_wt)


def _evaluate_arm_excluded_mask(dataset, arm_set, cand_global, arm_cache):
    """Return boolean exclusion mask aligned with ``cand_global`` event indices."""

    if cand_global.size == 0:
        return np.zeros(0, dtype=bool)

    excludes = arm_set.excludes
    if not excludes:
        return np.zeros(cand_global.size, dtype=bool)

    def eval_subset(global_idx):

        hit_out = np.zeros(global_idx.size, dtype=bool)
        rem_local = np.arange(global_idx.size, dtype=np.intp)
        for shape in excludes:
            if rem_local.size == 0:
                break
            rem_global = global_idx[rem_local]
            hit = evaluate_shape_mask(shape, dataset.x[rem_global], dataset.y[rem_global])
            if np.any(hit):
                hit_out[rem_local[hit]] = True
                rem_local = rem_local[~hit]

        return hit_out

    if arm_cache is None:
        return eval_subset(cand_global)

    key = (id(dataset), id(arm_set))
    entry = arm_cache.get(key)
    if (
        entry is None
        or entry['dataset'] is not dataset
        or entry['arm_set'] != arm_set
        or entry['evaluated'].size != dataset.n_events
    ):
        entry = {
            'dataset': dataset,
            'arm_set': arm_set,
            'evaluated': np.zeros(dataset.n_events, dtype=bool),
            'excluded': np.zeros(dataset.n_events, dtype=bool),
        }
        arm_cache[key] = entry

    evaluated = entry['evaluated']
    excluded = entry['excluded']
    unseen_global = cand_global[~evaluated[cand_global]]
    if unseen_global.size > 0:
        excluded[unseen_global] = eval_subset(unseen_global)
        evaluated[unseen_global] = True

    return excluded[cand_global]


def _get_shape_anchor_points(shape):
    """Return representative interior/boundary sample points for a shape."""

    if shape.kind == 'polygon':
        verts = np.asarray(shape.params, dtype=np.float64).reshape(-1, 2)
        centroid = np.mean(verts, axis=0, keepdims=True)
        pts = np.vstack((verts, centroid))

        return pts[:, 0], pts[:, 1]

    cx, cy = shape.params[0], shape.params[1]

    return np.array([cx], dtype=np.float64), np.array([cy], dtype=np.float64)


def _check_2d_geometric_overlap(src_set, bkg_set, extra_excludes=None):
    """Detect geometric overlap between 2-D source and background region sets."""

    src_includes = src_set.includes
    bkg_includes = bkg_set.includes
    if not src_includes or not bkg_includes:
        return False

    src_boxes = [_compute_padded_shape_bbox(shape, 1e-9) for shape in src_includes]
    bkg_boxes = [_compute_padded_shape_bbox(shape, 1e-9) for shape in bkg_includes]

    for s_shape, s_box in zip(src_includes, src_boxes, strict=True):
        for b_shape, b_box in zip(bkg_includes, bkg_boxes, strict=True):
            ix0 = max(s_box[0], b_box[0])
            ix1 = min(s_box[1], b_box[1])
            iy0 = max(s_box[2], b_box[2])
            iy1 = min(s_box[3], b_box[3])
            if ix1 < ix0 or iy1 < iy0:
                continue

            xs_parts = []
            ys_parts = []
            if ix1 > ix0 and iy1 > iy0:
                gx = ix0 + (np.arange(_OVERLAP_GRID_N, dtype=np.float64) + 0.5) * (
                    (ix1 - ix0) / _OVERLAP_GRID_N
                )
                gy = iy0 + (np.arange(_OVERLAP_GRID_N, dtype=np.float64) + 0.5) * (
                    (iy1 - iy0) / _OVERLAP_GRID_N
                )
                xx, yy = np.meshgrid(gx, gy)
                xs_parts.append(xx.ravel())
                ys_parts.append(yy.ravel())
            else:
                xs_parts.append(np.array([0.5 * (ix0 + ix1)], dtype=np.float64))
                ys_parts.append(np.array([0.5 * (iy0 + iy1)], dtype=np.float64))

            for shape in (s_shape, b_shape):
                ax, ay = _get_shape_anchor_points(shape)
                xs_parts.append(ax)
                ys_parts.append(ay)

            test_x = np.concatenate(xs_parts)
            test_y = np.concatenate(ys_parts)
            s_hit = evaluate_region_mask(src_set, test_x, test_y)
            b_hit = evaluate_region_mask(bkg_set, test_x, test_y, extra_excludes=extra_excludes)
            if np.any(s_hit & b_hit):
                return True

    return False


def _resolve_active_gti_and_span(dataset, time_range):
    """Intersect ``dataset.gti`` with ``time_range`` and return ``(active_gti, span)``."""

    if time_range is not None:
        t_lo, t_hi = _validate_range_pair('time_range', time_range)
        active_gti = intersection([[t_lo, t_hi]], dataset.gti.tolist())

        return active_gti, (t_lo, t_hi)

    if dataset.gti.shape[0] > 0:
        active_gti = dataset.gti.tolist()

        return active_gti, (float(dataset.gti[0, 0]), float(dataset.gti[-1, 1]))

    return [], dataset.time_bounds


def _build_lc_edges(t_lo, t_hi, binsize):
    """Build light-curve bin edges spanning ``[t_lo, t_hi]`` without dropping tail."""

    span = t_hi - t_lo
    if span <= 0.0:
        return np.array([t_lo, t_lo + binsize], dtype=np.float64)

    n_full = math.floor(span / binsize)
    edges = [t_lo + idx * binsize for idx in range(n_full + 1)]
    if not edges:
        edges = [t_lo]
    if t_hi - edges[-1] > 1e-9 * binsize:
        edges.append(t_hi)
    else:
        edges[-1] = t_hi

    return np.asarray(edges, dtype=np.float64)


def _compute_light_curve(
    src_times, bkg_times, active_gti, span, eff_t0, alpha, lc_binsize, *, wt_seg_lengths=None
):
    """Compute GTI-overlap-corrected quick-look light curve dictionary."""

    t_lo = span[0] - eff_t0
    t_hi = span[1] - eff_t0
    gti_rel = [[start - eff_t0, stop - eff_t0] for start, stop in active_gti]

    wt_rel_segments = None
    if wt_seg_lengths:
        wt_rel_segments = []
        for member_gti, src_len_i, bkg_len_i in wt_seg_lengths:
            active_seg = intersection(member_gti, active_gti)
            if not active_seg:
                continue
            seg_rel = [[start - eff_t0, stop - eff_t0] for start, stop in active_seg]
            wt_rel_segments.append((seg_rel, src_len_i, bkg_len_i))

    if lc_binsize is None:
        binsize = max((t_hi - t_lo) / 60.0, 1.0)
    else:
        binsize = validate_scalar('lc_binsize', lc_binsize, float, gt=0.0)

    t_edges = _build_lc_edges(t_lo, t_hi, binsize)
    t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
    t_half_widths = 0.5 * (t_edges[1:] - t_edges[:-1])

    src_counts = np.histogram(src_times - eff_t0, bins=t_edges)[0]
    bkg_counts = np.histogram(bkg_times - eff_t0, bins=t_edges)[0]

    exposures = []
    src_rate = []
    src_rate_err = []
    bkg_rate = []
    bkg_rate_err = []
    net_rate = []
    net_rate_err = []

    for idx in range(t_centers.size):
        bin_interval = [[float(t_edges[idx]), float(t_edges[idx + 1])]]
        ov_intervals = intersection(bin_interval, gti_rel)
        exp_val = float(sum(stop - start for start, stop in ov_intervals))
        exposures.append(exp_val)

        if exp_val <= 0.0:
            src_rate.append(None)
            src_rate_err.append(None)
            bkg_rate.append(None)
            bkg_rate_err.append(None)
            net_rate.append(None)
            net_rate_err.append(None)
            continue

        src_cts = float(src_counts[idx])
        bkg_cts = float(bkg_counts[idx])
        src_bin_rate = src_cts / exp_val
        src_bin_err = math.sqrt(src_cts) / exp_val
        src_rate.append(src_bin_rate)
        src_rate_err.append(src_bin_err)

        if wt_rel_segments is not None:
            bin_w_src = 0.0
            bin_w_bkg = 0.0
            for seg_rel, src_len_i, bkg_len_i in wt_rel_segments:
                seg_ov = intersection(bin_interval, seg_rel)
                if not seg_ov:
                    continue
                seg_exp = float(sum(stop - start for start, stop in seg_ov))
                bin_w_src += seg_exp * src_len_i
                bin_w_bkg += seg_exp * bkg_len_i
            bin_alpha = bin_w_src / bin_w_bkg if bin_w_bkg > 0.0 else None
        else:
            bin_alpha = alpha

        if bin_alpha is None:
            bkg_rate.append(None)
            bkg_rate_err.append(None)
            net_rate.append(None)
            net_rate_err.append(None)
        else:
            bkg_bin_rate = (bkg_cts * bin_alpha) / exp_val
            bkg_bin_err = (math.sqrt(bkg_cts) * bin_alpha) / exp_val
            bkg_rate.append(bkg_bin_rate)
            bkg_rate_err.append(bkg_bin_err)
            net_rate.append(src_bin_rate - bkg_bin_rate)
            net_rate_err.append(math.hypot(src_bin_err, bkg_bin_err))

    return {
        't_edges': t_edges.tolist(),
        't_centers': t_centers.tolist(),
        't_half_widths': t_half_widths.tolist(),
        'exposure': exposures,
        'src_counts': [int(count) for count in src_counts],
        'bkg_counts': [int(count) for count in bkg_counts],
        'src_rate': src_rate,
        'src_rate_err': src_rate_err,
        'bkg_rate': bkg_rate,
        'bkg_rate_err': bkg_rate_err,
        'net_rate': net_rate,
        'net_rate_err': net_rate_err,
        'binsize': float(binsize),
        'timezero': float(eff_t0),
    }


def _compute_pi_spectrum(src_pi, bkg_pi, dataset, pi_range, pi_nbins, alpha):
    """Compute binned source and scaled-background quick-look PI spectrum."""

    n_bins = validate_scalar('pi_nbins', pi_nbins, int, ge=1)
    if pi_range is not None:
        pi_lo, pi_hi = _validate_range_pair('pi_range', pi_range)
    else:
        pi_lo, pi_hi = float(dataset.pi_bounds[0]), float(dataset.pi_bounds[1])
        if pi_hi <= pi_lo:
            pi_hi = pi_lo + 1.0

    src_counts, pi_edges = np.histogram(src_pi, bins=n_bins, range=(pi_lo, pi_hi))
    bkg_counts, _ = np.histogram(bkg_pi, bins=pi_edges)
    pi_centers = 0.5 * (pi_edges[:-1] + pi_edges[1:])

    if alpha is None:
        bkg_scaled = [None] * n_bins
        net_counts = [None] * n_bins
    else:
        bkg_scaled = [float(count * alpha) for count in bkg_counts]
        net_counts = [
            float(src_count - bkg_count * alpha)
            for src_count, bkg_count in zip(src_counts, bkg_counts, strict=True)
        ]

    return {
        'pi_edges': pi_edges.tolist(),
        'pi_centers': pi_centers.tolist(),
        'src_counts': [int(count) for count in src_counts],
        'bkg_counts': [int(count) for count in bkg_counts],
        'bkg_scaled': bkg_scaled,
        'net_counts': net_counts,
    }


def _extract_source_center_and_radii(src_set, dataset):
    """Extract radial-profile origin ``(cx, cy)`` and optional ``(r_in, r_out)`` in px."""

    if src_set.includes:
        first = src_set.includes[0]
        if first.kind == 'circle':
            return (first.params[0], first.params[1]), None, first.params[2]
        if first.kind == 'annulus':
            return (first.params[0], first.params[1]), first.params[2], first.params[3]
        if first.kind == 'ellipse':
            return (first.params[0], first.params[1]), None, max(first.params[2], first.params[3])
        if first.kind == 'box':
            return (
                (first.params[0], first.params[1]),
                None,
                0.5 * max(first.params[2], first.params[3]),
            )
        verts = np.asarray(first.params, dtype=np.float64).reshape(-1, 2)
        cx, cy = float(np.mean(verts[:, 0])), float(np.mean(verts[:, 1]))
        r_out = float(np.max(np.hypot(verts[:, 0] - cx, verts[:, 1] - cy)))

        return (cx, cy), None, r_out

    return (
        (
            0.5 * (dataset.x_bounds[0] + dataset.x_bounds[1]),
            0.5 * (dataset.y_bounds[0] + dataset.y_bounds[1]),
        ),
        None,
        None,
    )


def _compute_radial_profile(
    dataset,
    src_set,
    raw_x,
    raw_y,
    *,
    raw_t=None,
    time_range=None,
    psf_params=None,
    show_psf=True,
    warnings_out=None,
):
    """Compute raw-event radial profile (2-D surface brightness or WT 1-D density)."""

    (cx, cy), r_in_px, r_out_px = _extract_source_center_and_radii(src_set, dataset)
    scale = None
    if dataset.event_wcs is not None and dataset.event_wcs.is_celestial:
        scale = dataset.event_wcs.pixel_scale_arcsec

    unit_factor = 1.0 if scale is None else float(scale)
    r_unit = 'px' if scale is None else 'arcsec'
    src_r_in = None if r_in_px is None else float(r_in_px * unit_factor)
    src_r_out = None if r_out_px is None else float(r_out_px * unit_factor)

    outer_px = r_out_px if r_out_px is not None else 20.0
    r_max = max(3.0 * outer_px, 40.0) * unit_factor
    r_edges = np.linspace(0.0, r_max, _DEFAULT_RADIAL_NBINS + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    if dataset.is_wt:
        unit = f'counts/{r_unit}'
        mode = '1d_strip_density'
        if dataset.wt_strip is None:
            if warnings_out is not None:
                warnings_out.append(
                    'WT 1-D strip model unavailable; radial strip profile set to empty'
                )
            counts = np.zeros(_DEFAULT_RADIAL_NBINS, dtype=int)
            density = [None] * _DEFAULT_RADIAL_NBINS
            density_err = [None] * _DEFAULT_RADIAL_NBINS
        else:
            active_segs = [
                seg
                for seg in dataset.wt_strip.segments
                if _calc_segment_active_weight(seg, time_range) > 0.0
            ]
            if not active_segs:
                active_segs = list(dataset.wt_strip.segments)

            if len(active_segs) > 1 and warnings_out is not None:
                ref_u = active_segs[0].unit_vec
                max_ang = max(
                    math.degrees(
                        math.acos(
                            min(
                                1.0,
                                max(
                                    0.0,
                                    abs(ref_u[0] * seg.unit_vec[0] + ref_u[1] * seg.unit_vec[1]),
                                ),
                            )
                        )
                    )
                    for seg in active_segs[1:]
                )
                if max_ang > _WT_RADIAL_ANGLE_WARN_DEG:
                    warnings_out.append(
                        f'Multiple active WT segments differ in strip orientation by up to '
                        f'{max_ang:.1f} deg; radial profile projects each event onto its owning '
                        'segment axis'
                    )

            if raw_t is None or len(active_segs) == 1:
                ux, uy = active_segs[0].unit_vec
                r_vals = np.abs((raw_x - cx) * ux + (raw_y - cy) * uy) * unit_factor
            else:
                r_vals = np.empty(raw_x.size, dtype=np.float64)
                assigned = np.zeros(raw_x.size, dtype=bool)
                for seg in active_segs:
                    member_gti = seg.gti if seg.gti else ((seg.t_start, seg.t_stop),)
                    in_seg = ~assigned
                    seg_time_mask = np.zeros(raw_x.size, dtype=bool)
                    for g_start, g_stop in member_gti:
                        seg_time_mask |= (raw_t >= g_start) & (raw_t <= g_stop)
                    in_seg &= seg_time_mask
                    if np.any(in_seg):
                        ux, uy = seg.unit_vec
                        r_vals[in_seg] = (
                            np.abs((raw_x[in_seg] - cx) * ux + (raw_y[in_seg] - cy) * uy)
                            * unit_factor
                        )
                        assigned[in_seg] = True

                rem_idx = np.flatnonzero(~assigned)
                if rem_idx.size > 0:
                    seg_mids = np.array(
                        [0.5 * (seg.t_start + seg.t_stop) for seg in active_segs], dtype=np.float64
                    )
                    for idx in rem_idx:
                        nearest = int(np.argmin(np.abs(seg_mids - raw_t[idx])))
                        ux, uy = active_segs[nearest].unit_vec
                        r_vals[idx] = (
                            abs((float(raw_x[idx]) - cx) * ux + (float(raw_y[idx]) - cy) * uy)
                            * unit_factor
                        )

            counts = np.histogram(r_vals, bins=r_edges)[0]
            bin_len = 2.0 * (r_edges[1:] - r_edges[:-1])
            density = (counts / bin_len).tolist()
            density_err = (np.sqrt(counts) / bin_len).tolist()

        return {
            'mode': mode,
            'unit': unit,
            'r_unit': r_unit,
            'r_edges': r_edges.tolist(),
            'r_centers': r_centers.tolist(),
            'counts': [int(count) for count in counts],
            'density': density,
            'density_err': density_err,
            'src_r_in': src_r_in,
            'src_r_out': src_r_out,
            'psf_model': None,
            'psf_params': None,
            'psf_r_norm': None,
        }

    unit = f'counts/{r_unit}^2'
    mode = '2d_surface_brightness'
    r_vals = np.hypot(raw_x - cx, raw_y - cy) * unit_factor
    counts = np.histogram(r_vals, bins=r_edges)[0]
    areas = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    density = (counts / areas).tolist()
    density_err = (np.sqrt(counts) / areas).tolist()

    psf_model = None
    eff_psf_list = None
    psf_r_norm = None

    eff_psf = dataset.default_psf_params if psf_params is None else validate_psf_params(psf_params)
    if show_psf and eff_psf is not None:
        if scale is None:
            if warnings_out is not None:
                warnings_out.append(
                    'PSF overlay disabled because dataset has no celestial pixel scale in arcsec/px'
                )
        else:
            r_norm = (
                src_r_out if (src_r_out is not None and src_r_out < 0.8 * r_max) else 0.5 * r_max
            )
            model_unit = evaluate_king_gaussian(r_centers, 1.0, eff_psf)
            # include zero-count outer bins so faint-source wing scaling stays unbiased
            wing_mask = (r_centers >= r_norm) & (model_unit > 0.0)
            wing_counts = float(np.sum(counts[wing_mask])) if np.any(wing_mask) else 0.0
            denom = (
                float(np.sum(areas[wing_mask] * model_unit[wing_mask]))
                if np.any(wing_mask)
                else 0.0
            )
            if wing_counts > 0.0 and denom > 0.0:
                norm = wing_counts / denom
                psf_model = (norm * model_unit).tolist()
                eff_psf_list = [float(psf_value) for psf_value in eff_psf]
                psf_r_norm = float(r_norm)
            elif warnings_out is not None:
                warnings_out.append(
                    f'PSF outer wing (r >= {r_norm:.1f} arcsec) has zero counts; '
                    'nominal PSF overlay disabled to avoid fitting the core'
                )

    return {
        'mode': mode,
        'unit': unit,
        'r_unit': r_unit,
        'r_edges': r_edges.tolist(),
        'r_centers': r_centers.tolist(),
        'counts': [int(count) for count in counts],
        'density': density,
        'density_err': density_err,
        'src_r_in': src_r_in,
        'src_r_out': src_r_out,
        'psf_model': psf_model,
        'psf_params': eff_psf_list,
        'psf_r_norm': psf_r_norm,
    }


def _get_cached_region_area(region_set, *, extra_excludes=None, area_cache=None):
    """Return ``(area, converged)`` reusing a bounded caller-owned cache."""

    if area_cache is None:
        return estimate_region_area(region_set, extra_excludes=extra_excludes)

    key = (region_set, extra_excludes)
    cached = area_cache.get(key)
    if cached is not None:
        return cached

    result = estimate_region_area(region_set, extra_excludes=extra_excludes)
    if len(area_cache) >= _MAX_AREA_CACHE_ENTRIES:
        area_cache.pop(next(iter(area_cache)))
    area_cache[key] = result

    return result


def compute_preview_diagnostics(
    dataset,
    src_set,
    bkg_set,
    *,
    time_range=None,
    pi_range=None,
    arm_set=None,
    apply_arm=False,
    arm_cache=None,
    area_cache=None,
    lc_binsize=None,
    pi_nbins=48,
    timezero=None,
    psf_params=None,
    show_psf=True,
):
    """Compute quick-look summary, significance, LC, PI spectrum, and radial profile.

    ``time_range`` is specified in absolute MET seconds matching
    ``dataset.time`` and ``dataset.gti``. ``timezero`` shifts only the
    returned light-curve time axis.

    Args:
        dataset: Loaded ``EventDataset`` instance.
        src_set: Source ``RegionSet``.
        bkg_set: Background ``RegionSet``.
        time_range: Optional ``(t0, t1)`` filter in absolute MET seconds.
        pi_range: Optional ``(pi0, pi1)`` filter in PI channels.
        arm_set: Optional pure-exclusion ``RegionSet`` (e.g. WXT ``arm.reg``).
        apply_arm: When ``True``, apply ``arm_set`` to background only.
        arm_cache: Optional mutable dictionary caching candidate ARM checks.
        area_cache: Optional mutable dictionary caching
            ``(region_set, extra_excludes) -> (area, converged)`` results.
        lc_binsize: Optional light-curve bin width in seconds.
        pi_nbins: Number of bins in the quick-look PI spectrum.
        timezero: Optional display reference time in MET seconds (defaults to
            ``dataset.tstart``).
        psf_params: Optional ``(rc, beta, sigma, weight)`` PSF tuple; defaults
            to ``dataset.default_psf_params`` (``None`` for WT/WXT/unknown).
        show_psf: When ``False``, suppress nominal PSF overlay on 2-D profiles.

    Returns:
        JSON-serializable diagnostics dictionary with keys ``mode``,
        ``summary``, ``light_curve``, ``pi_spectrum``, ``radial``, and
        ``warnings``.
    """

    if not isinstance(dataset, EventDataset):
        raise TypeError(f'dataset should be EventDataset, got {type(dataset).__name__}')
    if not isinstance(src_set, RegionSet):
        raise TypeError(f'src_set should be RegionSet, got {type(src_set).__name__}')
    if not isinstance(bkg_set, RegionSet):
        raise TypeError(f'bkg_set should be RegionSet, got {type(bkg_set).__name__}')
    apply_arm_flag = validate_scalar('apply_arm', apply_arm, bool)
    show_psf_flag = validate_scalar('show_psf', show_psf, bool)
    if arm_cache is not None and not isinstance(arm_cache, dict):
        raise TypeError(f'arm_cache should be dict or None, got {type(arm_cache).__name__}')
    if area_cache is not None and not isinstance(area_cache, dict):
        raise TypeError(f'area_cache should be dict or None, got {type(area_cache).__name__}')

    eff_arm = None
    if apply_arm_flag and arm_set is not None:
        if not isinstance(arm_set, RegionSet):
            raise TypeError(f'arm_set should be RegionSet, got {type(arm_set).__name__}')
        if arm_set.includes:
            raise ValueError('arm_set must contain only exclusion shapes')
        eff_arm = arm_set

    eff_t0 = dataset.tstart if timezero is None else validate_scalar('timezero', timezero, float)
    t_range = _validate_range_pair('time_range', time_range, allow_none=True)
    active_gti, active_span = _resolve_active_gti_and_span(dataset, t_range)
    total_exposure = float(sum(stop - start for start, stop in active_gti))

    active_idx = _filter_event_indices(
        dataset, time_range=t_range, pi_range=pi_range, gti_intervals=active_gti
    )
    raw_x = dataset.x[active_idx]
    raw_y = dataset.y[active_idx]
    raw_t = dataset.time[active_idx]
    raw_pi = dataset.pi[active_idx]

    src_mask = evaluate_region_mask(src_set, raw_x, raw_y)
    bkg_mask = evaluate_region_mask(bkg_set, raw_x, raw_y)
    if eff_arm is not None and np.any(bkg_mask):
        bkg_cand_local = np.flatnonzero(bkg_mask)
        bkg_cand_global = active_idx[bkg_cand_local]
        arm_excluded = _evaluate_arm_excluded_mask(dataset, eff_arm, bkg_cand_global, arm_cache)
        bkg_mask[bkg_cand_local[arm_excluded]] = False

    n_src = int(np.count_nonzero(src_mask))
    n_bkg = int(np.count_nonzero(bkg_mask))
    event_overlap = bool(np.any(src_mask & bkg_mask))

    warn_list = []
    alpha_2d_backscal = None
    wt_strip_source = None
    wt_seg_lengths = None
    src_complement = src_set.has_interleaved_order and src_set.has_leading_exclude
    bkg_complement = bkg_set.has_interleaved_order and bkg_set.has_leading_exclude
    has_complement_region = src_complement or bkg_complement
    has_pure_excl_region = src_set.is_pure_exclusion or bkg_set.is_pure_exclusion

    if has_pure_excl_region:
        warn_list.append(
            'Region contains only exclusion shapes (CFITSIO complement semantics in XSELECT); '
            'add an inclusion shape for accurate scaling, significance, and formal export'
        )
    if bkg_complement and eff_arm is not None:
        warn_list.append(
            'Leading-exclusion background combined with external ARM may differ from '
            'XSELECT multi-file component evaluation; convert to canonical order for '
            'exact background counts'
        )

    if dataset.is_wt:
        mode = 'wt_1d'
        src_unit = 'px'
        if dataset.wt_strip is None:
            src_area = 0.0
            bkg_area = 0.0
            alpha = None
            area_converged = False
            geom_overlap = False
            warn_list.append(
                'WT 1-D strip geometry could not be estimated; scaled net counts and '
                'significance are disabled'
            )
        else:
            wt_strip_source = dataset.wt_strip.source
            warn_list.extend(dataset.wt_strip.warnings)
            src_area, bkg_area, alpha, geom_overlap, wt_seg_lengths = _evaluate_wt_segments(
                dataset.wt_strip,
                src_set,
                bkg_set,
                time_range=t_range,
                extra_excludes=eff_arm,
            )
            area_converged = True

            if not has_complement_region:
                area_2d_src, _ = _get_cached_region_area(src_set, area_cache=area_cache)
                area_2d_bkg, _ = _get_cached_region_area(
                    bkg_set, extra_excludes=eff_arm, area_cache=area_cache
                )
                if area_2d_bkg > 0.0:
                    alpha_2d_backscal = float(area_2d_src / area_2d_bkg)
                    if alpha is not None and alpha > 0.0:
                        rel_diff = abs(alpha - alpha_2d_backscal) / alpha
                        if rel_diff > _WT_BACKSCAL_MISMATCH_RTOL:
                            warn_list.append(
                                f'WT 1-D mode: 1-D strip ratio ({alpha:.4f}) differs from 2-D '
                                f'xselect BACKSCAL ratio ({alpha_2d_backscal:.4f}) by '
                                f'{rel_diff * 100.0:.1f}%; formal WT extraction requires correction'
                            )
    else:
        mode = 'imaging_2d'
        src_unit = 'px^2'
        src_area, src_conv = _get_cached_region_area(src_set, area_cache=area_cache)
        bkg_area, bkg_conv = _get_cached_region_area(
            bkg_set, extra_excludes=eff_arm, area_cache=area_cache
        )
        area_converged = bool(src_conv and bkg_conv)
        if has_complement_region:
            alpha = None
            geom_overlap = False
            warn_list.append(
                'Region starts with a leading exclusion (CFITSIO complement semantics); '
                '2-D area scaling and significance are disabled until converted to canonical order'
            )
        else:
            alpha = float(src_area / bkg_area) if bkg_area > 0.0 else None
            geom_overlap = _check_2d_geometric_overlap(src_set, bkg_set, extra_excludes=eff_arm)
            if not area_converged:
                warn_list.append('Adaptive 2-D area sampling did not fully converge at max_grid_n')

    overlap = event_overlap or geom_overlap
    if overlap:
        warn_list.append(
            'Source and background regions overlap; local quick-look significance is disabled'
        )

    if total_exposure <= 0.0:
        alpha = None
        wt_seg_lengths = None
        n_net = None
        n_net_err = None
        significance = None
        warn_list.append(
            'No active GTI exposure in the selected time range; scaled net counts and '
            'significance are disabled'
        )
    elif has_pure_excl_region or (not dataset.is_wt and has_complement_region):
        alpha = None
        wt_seg_lengths = None
        n_net = None
        n_net_err = None
        significance = None
    elif bkg_area <= 0.0 or alpha is None:
        n_net = None
        n_net_err = None
        significance = None
        if not (dataset.is_wt and dataset.wt_strip is None):
            warn_list.append(
                'Background effective area/length is zero; scaling and significance are disabled'
            )
    elif alpha <= 0.0:
        n_net = float(n_src)
        n_net_err = float(math.sqrt(n_src))
        significance = None
        warn_list.append(
            'Source effective area/length is zero; local quick-look significance is disabled'
        )
    else:
        n_net = float(n_src - alpha * n_bkg)
        n_net_err = float(math.sqrt(n_src + alpha * alpha * n_bkg))
        significance = None if overlap else float(ppsig(n_src, n_bkg, alpha))

    light_curve = _compute_light_curve(
        raw_t[src_mask],
        raw_t[bkg_mask],
        active_gti,
        active_span,
        eff_t0,
        alpha,
        lc_binsize,
        wt_seg_lengths=wt_seg_lengths,
    )
    pi_spectrum = _compute_pi_spectrum(
        raw_pi[src_mask],
        raw_pi[bkg_mask],
        dataset,
        pi_range,
        pi_nbins,
        alpha,
    )
    radial = _compute_radial_profile(
        dataset,
        src_set,
        raw_x,
        raw_y,
        raw_t=raw_t,
        time_range=t_range,
        psf_params=psf_params,
        show_psf=show_psf_flag,
        warnings_out=warn_list,
    )

    return {
        'mode': mode,
        'summary': {
            'n_src': n_src,
            'n_bkg': n_bkg,
            'alpha': None if alpha is None else float(alpha),
            'n_net': n_net,
            'n_net_err': n_net_err,
            'exposure': total_exposure,
            'significance': significance,
            'significance_note': _SIGNIFICANCE_NOTE,
            'src_area': float(src_area),
            'bkg_area': float(bkg_area),
            'area_converged': area_converged,
            'src_unit': src_unit,
            'overlap': overlap,
            'arm_applied': eff_arm is not None,
            'alpha_2d_backscal': alpha_2d_backscal,
            'wt_strip_source': wt_strip_source,
        },
        'light_curve': light_curve,
        'pi_spectrum': pi_spectrum,
        'radial': radial,
        'warnings': warn_list,
    }


def compute_centroid(dataset, x, y, radius, *, time_range=None, pi_range=None):
    """Iteratively compute the event centroid inside a circular aperture.

    ``time_range`` is specified in absolute MET seconds matching
    ``dataset.time`` and ``dataset.gti``.

    Args:
        dataset: Loaded ``EventDataset`` instance.
        x: Initial center X coordinate in 1-based physical pixels.
        y: Initial center Y coordinate in 1-based physical pixels.
        radius: Positive aperture radius in pixels.
        time_range: Optional ``(t0, t1)`` filter in absolute MET seconds.
        pi_range: Optional ``(pi0, pi1)`` filter in PI channels.

    Returns:
        Dictionary with ``x``, ``y``, ``n_events``, ``converged``, and
        ``shift_px``.
    """

    if not isinstance(dataset, EventDataset):
        raise TypeError(f'dataset should be EventDataset, got {type(dataset).__name__}')
    init_x = validate_scalar('x', x, float)
    init_y = validate_scalar('y', y, float)
    rad = validate_scalar('radius', radius, float, gt=0.0)
    t_range = _validate_range_pair('time_range', time_range, allow_none=True)
    active_gti, _ = _resolve_active_gti_and_span(dataset, t_range)

    idx = _filter_event_indices(
        dataset, time_range=t_range, pi_range=pi_range, gti_intervals=active_gti
    )
    ev_x = dataset.x[idx].astype(np.float64, copy=False)
    ev_y = dataset.y[idx].astype(np.float64, copy=False)

    cx = init_x
    cy = init_y
    n_in = 0
    converged = False
    rad_sq = rad * rad

    for _ in range(_DEFAULT_CENTROID_MAX_ITER):
        dx = ev_x - cx
        dy = ev_y - cy
        in_ap = dx * dx + dy * dy <= rad_sq
        n_in = int(np.count_nonzero(in_ap))
        if n_in == 0:
            break
        new_cx = float(np.mean(ev_x[in_ap]))
        new_cy = float(np.mean(ev_y[in_ap]))
        step = math.hypot(new_cx - cx, new_cy - cy)
        cx = new_cx
        cy = new_cy
        if step <= _DEFAULT_CENTROID_TOL_PX:
            converged = True
            break

    return {
        'x': float(cx),
        'y': float(cy),
        'n_events': n_in,
        'converged': converged,
        'shift_px': float(math.hypot(cx - init_x, cy - init_y)),
    }
