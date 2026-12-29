"""Shared helpers and diagnostic plotters for temporal analysis.

Bundles shared utilities consumed by :mod:`heapy.temp.txx`,
:mod:`heapy.temp.lag`, :mod:`heapy.temp.mvt`, and :mod:`heapy.temp.cwt`:

- Shared input validation, Monte Carlo sampling, background-fit dispatch,
  and uniform time-grid / analysis-window resolution
  (:func:`validate_input`, :func:`generate_mc_sample`,
  :func:`ensure_pg_background`, :func:`resolve_time_grid`,
  :func:`resolve_analysis_window`).
- Cumulative-count-fraction math (:func:`find_txx`, :func:`calculate_txx`,
  :func:`get_mc_errors`) for Txx duration estimation.
- Batched box smoothing and FFT cross-correlation helpers
  (:func:`box_smooth_batch`, :func:`calculate_ccf_batch`) for lag analysis.
- The Haar minimum-variability-timescale core (:func:`haar_denoise`,
  :func:`calculate_haar_power_spectrum`, :func:`calculate_haar_mvt`),
  consumed by :mod:`heapy.temp.mvt`. This is a faithful Python-3 port of
  the public code at https://github.com/nrbutler/mvt, shared by Nat
  Butler for reproducing Golkhou & Butler (2014) and Golkhou, Butler &
  Littlejohns (2015); do not edit these three functions' numerics
  without re-diffing against the upstream source.
- The continuous-wavelet spectrum core (:class:`DogWavelet`,
  :class:`MorletWavelet`, :class:`PaulWavelet`, :func:`build_cwt_mother`,
  :func:`calculate_lag1_autocorr`, :func:`prepare_cwt_grid`,
  :func:`calculate_observed_cwt_spectrum`, :func:`calculate_cwt_spectrum`,
  :func:`calculate_cwt_spectrum_batch`, :func:`estimate_cwt_tmv`),
  consumed by :mod:`heapy.temp.cwt`.
- Diagnostic plotting helpers and composable two-panel plotters
  (:func:`plot_haar_scaleogram`, :class:`BaseTempPlotter`,
  :class:`TxxPlotter`, :class:`LagPlotter`, :class:`MvtPlotter`,
  :class:`CwtPlotter`).
"""

import math

from astropy.stats import mad_std, sigma_clip
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq, ifft, irfft, next_fast_len, rfft
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from scipy.special import gamma as gamma_fn

from ..util.data import generate_asymmetric_gaussian, indices_in_intervals
from ..util.plot import (
    DARK_COLORS,
    LIGHT_COLORS,
    apply_axes_ticks,
    apply_plt_legend,
    use_plt_rc,
)
from ..util.tools import validate_scalar


def validate_input(dtype, cts, cts_err, bcts, bcts_err, label=''):
    """Validate input arrays for temporal analysis.

    Args:
        dtype: Noise model: ``'pg'`` (Poisson source + Gaussian
            background), ``'pp'`` (Poisson source + Poisson
            background), or ``'gg'`` (Gaussian net counts, no separate
            background).
        cts: Primary count array.
        cts_err: Primary count error array.
        bcts: Background count array.
        bcts_err: Background count error array.
        label: Label for error messages. Defaults to empty string.
    Returns:
        Tuple of (cts_err, bcts, bcts_err) after validation.
    """

    cts = np.asarray(cts, dtype=float)

    if dtype == 'pg':
        cts_err = np.sqrt(cts) if cts_err is None else cts_err
        if bcts is None:
            raise ValueError(f'unknown {label}bcts')
        if bcts_err is None:
            raise ValueError(f'unknown {label}bcts_err')

    elif dtype == 'pp':
        cts_err = np.sqrt(cts) if cts_err is None else cts_err
        if bcts is None:
            raise ValueError(f'unknown {label}bcts')
        bcts_err = np.sqrt(bcts) if bcts_err is None else bcts_err

    elif dtype == 'gg':
        if cts_err is None:
            raise ValueError(f'unknown {label}cts_err')
        bcts = np.zeros_like(cts, dtype=float) if bcts is None else bcts
        bcts_err = np.zeros_like(cts, dtype=float) if bcts_err is None else bcts_err

    else:
        raise ValueError(f'unknown {label}type')

    return (
        np.array(cts_err, dtype=float, copy=True),
        np.array(bcts, dtype=float, copy=True),
        np.array(bcts_err, dtype=float, copy=True),
    )


def generate_mc_sample(dtype, cts, cts_err, bcts, bcts_err, nmc, rng, backscale=1):
    """Generate Monte Carlo realisations of background-subtracted counts.

    Args:
        dtype: Noise model: ``'pg'`` (Poisson source + Gaussian
            background), ``'pp'`` (Poisson source + Poisson background),
            or ``'gg'`` (Gaussian source + Gaussian background).
        cts: Source or net-count expectation per bin.
        cts_err: Source/net-count errors for Gaussian sampling.
        bcts: Background expectation per bin.
        bcts_err: Background errors for Gaussian sampling.
        nmc: Number of Monte Carlo realisations to generate.
        rng: ``numpy.random.Generator`` used for all random draws.
        backscale: Multiplicative scale applied to sampled background.
            Defaults to 1.

    Returns:
        A ``(nmc, nsample)`` array of net-count realisations.

    Raises:
        ValueError: If ``dtype`` is not supported.
    """

    cts = np.asarray(cts, dtype=float)
    cts_err = np.asarray(cts_err, dtype=float)
    bcts = np.asarray(bcts, dtype=float)
    bcts_err = np.asarray(bcts_err, dtype=float)
    size = (int(nmc), cts.size)

    if dtype == 'pg':
        src = rng.poisson(lam=np.clip(np.nan_to_num(cts, nan=0.0), 0.0, None), size=size)
        bkg = rng.normal(
            loc=np.nan_to_num(bcts, nan=0.0),
            scale=np.clip(np.nan_to_num(bcts_err, nan=0.0), 0.0, None),
            size=size,
        )

    elif dtype == 'pp':
        src = rng.poisson(lam=np.clip(np.nan_to_num(cts, nan=0.0), 0.0, None), size=size)
        bkg = rng.poisson(lam=np.clip(np.nan_to_num(bcts, nan=0.0), 0.0, None), size=size)

    elif dtype == 'gg':
        src = rng.normal(
            loc=np.nan_to_num(cts, nan=0.0),
            scale=np.clip(np.nan_to_num(cts_err, nan=0.0), 0.0, None),
            size=size,
        )
        bkg = rng.normal(
            loc=np.nan_to_num(bcts, nan=0.0),
            scale=np.clip(np.nan_to_num(bcts_err, nan=0.0), 0.0, None),
            size=size,
        )

    else:
        raise ValueError(f'unknown dtype {dtype!r}, expected pg, pp, or gg')

    return src - bkg * backscale


def ensure_pg_background(sig, cached_params, p0=0.05, sigma=3, deg=None):
    """Run ``pgSignal.loop`` when background fit is missing or parameters changed.

    Args:
        sig: Wrapped :class:`~heapy.auto.signal.pgSignal` instance.
        cached_params: Previously fitted ``(p0, sigma, deg)`` tuple, or ``None``.
        p0: Bayesian-blocks prior probability for a new change point.
        sigma: Minimum SNR threshold for pulse classification.
        deg: Polynomial degree for the background fit, or ``None`` for automatic.

    Returns:
        Updated ``(p0, sigma, deg)`` parameter tuple to cache on the caller.
    """

    params = (p0, sigma, deg)
    bkg_fixed = getattr(sig, 'bkg_fixed', False)

    if sig.poly_res is None or (not bkg_fixed and params != cached_params):
        if not bkg_fixed:
            sig.poly_res = None
            sig.sort_res = None
        sig.loop(p0=p0, sigma=sigma, deg=deg)

        return params

    return cached_params


def find_txx(time, ccts, csf1, csf2):
    """Locate the start and stop times corresponding to CSF thresholds.

    Linearly interpolates the cumulative count curve onto a 1000-point grid
    (or uses ``time`` directly when already at least 1000 points), finds the
    first crossing above ``csf2`` and the last upward crossing of ``csf1``
    preceding it, and returns ``(txx2 - txx1, txx1, txx2)``. Handles single-step
    jumps across both thresholds via sub-step linear interpolation and anchors
    ``txx1`` at ``time[0]`` when the curve starts already at or above ``csf1``.

    Args:
        time: 1-D time array for the pulse interval.
        ccts: Cumulative net count array aligned with ``time``.
        csf1: Lower cumulative-count-fraction level (start threshold).
        csf2: Upper cumulative-count-fraction level (stop threshold).

    Returns:
        A tuple ``(txx, txx1, txx2)`` where ``txx`` is the duration and
        ``txx1``, ``txx2`` are the start and stop times, respectively.
        All three values are ``0.0`` if no valid crossing is found.
    """

    time = np.asarray(time, dtype=float)
    ccts = np.asarray(ccts, dtype=float)
    if time.size < 2 or not (np.isfinite(csf1) and np.isfinite(csf2)) or csf2 < csf1:
        return 0.0, 0.0, 0.0

    if time.size < 1000:
        interp_time = np.linspace(time[0], time[-1], 1000)
        interp_ccts = np.interp(interp_time, time, ccts)
    else:
        interp_time = time
        interp_ccts = ccts

    above_csf2 = np.flatnonzero(interp_ccts > csf2)
    if above_csf2.size == 0:
        above_csf2 = np.flatnonzero(interp_ccts >= csf2)

        if above_csf2.size == 0:
            return 0.0, 0.0, 0.0

    i2 = int(above_csf2[0])
    if i2 == 0:
        t0 = float(interp_time[0])

        return 0.0, t0, t0

    # linearly interpolate the csf2 crossing on [i2 - 1, i2]
    y2_lo, y2_hi = interp_ccts[i2 - 1], interp_ccts[i2]
    t2_lo, t2_hi = interp_time[i2 - 1], interp_time[i2]
    dy2 = y2_hi - y2_lo
    txx2 = float(t2_lo + ((csf2 - y2_lo) / dy2) * (t2_hi - t2_lo)) if dy2 > 0 else float(t2_lo)

    # linearly interpolate the last upward csf1 crossing preceding i2
    below_csf1 = np.flatnonzero(interp_ccts[:i2] < csf1)
    if below_csf1.size == 0:
        txx1 = float(interp_time[0])
    else:
        k1 = int(below_csf1[-1])
        y1_lo, y1_hi = interp_ccts[k1], interp_ccts[k1 + 1]
        t1_lo, t1_hi = interp_time[k1], interp_time[k1 + 1]
        dy1 = y1_hi - y1_lo
        txx1 = float(t1_lo + ((csf1 - y1_lo) / dy1) * (t1_hi - t1_lo)) if dy1 > 0 else float(t1_hi)

    return txx2 - txx1, txx1, txx2


def calculate_txx(time, ccts, pstart, pstop, xx, simple_err=False, random_seed=450001):
    """Calculate Txx and its uncertainties from a cumulative count curve.

    Interpolates the cumulative count curve to 1000-point resolution when
    the native sampling is too coarse, calculates the background CSF levels
    between pulses, derives the :math:`(1-xx)/2` and :math:`1-(1-xx)/2`
    fraction levels (``csf1``, ``csf2``) for each pulse interval, and
    locates the corresponding times via :func:`find_txx`.

    Args:
        time: 1-D time array covering the analysis window.
        ccts: Cumulative net count array aligned with ``time``.
        pstart: Array of pulse start times; one entry per pulse.
        pstop: Array of pulse stop times; one entry per pulse.
        xx: Cumulative count fraction, e.g. ``0.9`` for T90.
        simple_err: When ``True``, also compute and return analytic
            uncertainty estimates on all CSF and Txx values.
        random_seed: Seed for the local RNG used by the asymmetric
            Gaussian sampler in the ``simple_err`` branch. Default
            ensures reproducibility; ignored when ``simple_err=False``.

    Returns:
        When ``simple_err`` is ``False``: a tuple
        ``(txx, txx1, txx2, csf, csf1, csf2)`` where each element is a list
        with one entry per pulse.

        When ``simple_err`` is ``True``: a tuple
        ``(txx, txx1, txx2, txx_err, txx1_err, txx2_err,
        csf, csf1, csf2, csf_err, csf1_err, csf2_err)``.
    """

    rng = np.random.default_rng(random_seed)

    time = np.asarray(time, dtype=float)
    ccts = np.asarray(ccts, dtype=float)
    pstart = np.asarray(pstart, dtype=float)
    pstop = np.asarray(pstop, dtype=float)

    t_lo = float(time[0])
    t_hi = float(time[-1])
    # quadratic splines need >= 3 nodes; fall back to linear on 2-bin windows
    interp_kind = 'quadratic' if len(time) >= 3 else 'linear'
    interp = interp1d(
        time, ccts, kind=interp_kind, bounds_error=False, fill_value=(ccts[0], ccts[-1])
    )

    def sample_segment(seg_lo, seg_hi, n_min=1000, focus=None):

        lo = max(float(seg_lo), t_lo)
        hi = min(float(seg_hi), t_hi)
        if hi <= lo:
            seg_time = np.array([np.clip(lo, t_lo, t_hi)], dtype=float)

            return seg_time, np.asarray(interp(seg_time), dtype=float)

        native_idx = np.where((time >= lo) & (time <= hi))[0]
        if focus is None:
            if native_idx.size >= n_min:
                return time[native_idx], ccts[native_idx]

            seg_time = np.linspace(lo, hi, n_min)

            return seg_time, np.asarray(interp(seg_time), dtype=float)

        # keep >= n_min points inside the pulse [focus_lo, focus_hi] while retaining
        # all native samples in [lo, hi] so memory stays O(len(time) + n_min)
        focus_lo = np.clip(float(focus[0]), lo, hi)
        focus_hi = np.clip(float(focus[1]), focus_lo, hi)
        pulse_native = np.count_nonzero((time >= focus_lo) & (time <= focus_hi))
        if pulse_native >= n_min:
            return time[native_idx], ccts[native_idx]

        parts = [np.array([lo, hi], dtype=float)]
        if native_idx.size > 0:
            parts.append(time[native_idx])
        if focus_hi > focus_lo:
            parts.append(np.linspace(focus_lo, focus_hi, n_min))
        seg_time = np.unique(np.concatenate(parts))

        return seg_time, np.asarray(interp(seg_time), dtype=float)

    csf, csf1, csf2 = [], [], []
    txx, txx1, txx2 = [], [], []

    if simple_err:
        csf_err, csf1_err, csf2_err = [], [], []
        txx_err, txx1_err, txx2_err = [], [], []

    for left, right in zip(np.append(t_lo, pstop), np.append(pstart, t_hi), strict=False):
        _, seg_ccts = sample_segment(left, right)
        csf.append(float(np.mean(seg_ccts)))

        if simple_err:
            csf_err.append(float(np.std(seg_ccts)) if seg_ccts.size >= 1 else 0.0)

    dcsf = np.array(csf[1:]) - np.array(csf[:-1])

    for pi, (left, right) in enumerate(
        zip(np.append(t_lo, pstop[:-1]), np.append(pstart[1:], t_hi), strict=False)
    ):
        tail_frac = (1 - xx) / 2
        csf_offset = dcsf[pi] * tail_frac

        csf1_i = csf[pi] + csf_offset
        csf2_i = csf[pi + 1] - csf_offset

        csf1.append(csf1_i)
        csf2.append(csf2_i)

        if simple_err:
            csf1_err_i = np.sqrt(
                (1 - tail_frac) ** 2 * csf_err[pi] ** 2 + tail_frac**2 * csf_err[pi + 1] ** 2
            )
            csf2_err_i = np.sqrt(
                tail_frac**2 * csf_err[pi] ** 2 + (1 - tail_frac) ** 2 * csf_err[pi + 1] ** 2
            )

            csf1_err.append(csf1_err_i)
            csf2_err.append(csf2_err_i)

        seg_time, seg_ccts = sample_segment(left, right, focus=(pstart[pi], pstop[pi]))

        txx_i, txx1_i, txx2_i = find_txx(seg_time, seg_ccts, csf1_i, csf2_i)

        txx.append(txx_i)
        txx1.append(txx1_i)
        txx2.append(txx2_i)

        if simple_err:
            _, txx1_lo_i, txx2_lo_i = find_txx(
                seg_time, seg_ccts, csf1_i - csf1_err_i, csf2_i - csf2_err_i
            )
            _, txx1_hi_i, txx2_hi_i = find_txx(
                seg_time, seg_ccts, csf1_i + csf1_err_i, csf2_i + csf2_err_i
            )
            txx1_le_i, txx1_he_i = txx1_i - txx1_lo_i, txx1_hi_i - txx1_i
            txx2_le_i, txx2_he_i = txx2_i - txx2_lo_i, txx2_hi_i - txx2_i

            txx1_i_sam = generate_asymmetric_gaussian(
                txx1_i, max(txx1_le_i, 0.0), max(txx1_he_i, 0.0), 1000, rng=rng
            )
            txx2_i_sam = generate_asymmetric_gaussian(
                txx2_i, max(txx2_le_i, 0.0), max(txx2_he_i, 0.0), 1000, rng=rng
            )
            txx_lo_i, txx_hi_i = np.percentile(txx2_i_sam - txx1_i_sam, [16, 84])
            txx_le_i, txx_he_i = txx_i - txx_lo_i, txx_hi_i - txx_i

            txx_err.append([txx_le_i, txx_he_i])
            txx1_err.append([txx1_le_i, txx1_he_i])
            txx2_err.append([txx2_le_i, txx2_he_i])

    if simple_err:
        return (
            txx,
            txx1,
            txx2,
            txx_err,
            txx1_err,
            txx2_err,
            csf,
            csf1,
            csf2,
            csf_err,
            csf1_err,
            csf2_err,
        )
    else:
        return txx, txx1, txx2, csf, csf1, csf2


def get_mc_errors(mc_values):
    """Get per-pulse 1-sigma error bars from Monte Carlo realisations.

    Args:
        mc_values: Monte Carlo realisations with observed values in row 0.
    Returns:
        List of [lower error, upper error] for each pulse.
    """

    errors = []
    for pi in range(mc_values.shape[1]):
        samples = np.asarray(mc_values[1:, pi], dtype=float)
        samples = samples[np.isfinite(samples)]
        if samples.size == 0:
            errors.append([0.0, 0.0])
            continue

        # only sigma-clip when mad_std > 0; on coarse discrete grids where >50% of
        # draws share the median, mad_std == 0 would mask every distinct draw
        if float(mad_std(samples)) > 0.0:
            mask = np.asarray(sigma_clip(samples, sigma=5, maxiters=5, stdfunc=mad_std).mask)
            filtered = samples[~mask]
            if filtered.size == 0:
                filtered = samples
        else:
            filtered = samples

        lo, hi = np.percentile(filtered, [16, 84])
        err = np.diff([lo, mc_values[0, pi], hi])
        errors.append([float(err[0]), float(err[1])])

    return errors


def box_smooth_batch(arr2d, M):
    """Box-smooth a 2D array.

    Args:
        arr2d: 2D array to smooth.
        M: Box width.
    Returns:
        Smoothed 2D array.
    """

    if M == 1:
        return np.asarray(arr2d, dtype=float).copy()

    arr2d = np.asarray(arr2d, dtype=float)

    cumsum = np.concatenate(
        [np.zeros((arr2d.shape[0], 1), dtype=arr2d.dtype), np.cumsum(arr2d, axis=1)], axis=1
    )

    return cumsum[:, M:] - cumsum[:, :-M]


def calculate_ccf_batch(mc_xncts, mc_yncts):
    """Calculate the cross-correlation function for a batch of Monte Carlo realisations.

    Args:
        mc_xncts: Monte Carlo realisations of the x-axis data.
        mc_yncts: Monte Carlo realisations of the y-axis data.
    Returns:
        Cross-correlation function for the batch.
    """

    nbin = mc_xncts.shape[1]
    nfft = next_fast_len(2 * nbin - 1)

    X_rev = rfft(mc_xncts[:, ::-1].copy(), n=nfft, axis=1)
    Y = rfft(mc_yncts, n=nfft, axis=1)
    all_ccfs = irfft(Y * X_rev, n=nfft, axis=1)[:, : 2 * nbin - 1]

    norms = np.sqrt(np.sum(mc_xncts**2, axis=1) * np.sum(mc_yncts**2, axis=1))
    zero_mask = norms == 0
    norms[zero_mask] = 1.0
    all_ccfs /= norms[:, np.newaxis]
    all_ccfs[zero_mask] = 0.0

    return all_ccfs


def is_uniform_spacing(widths, dt):
    """Return whether ``widths`` match ``dt`` to within a fraction of a bin."""

    dt = float(dt)
    atol = max(1e-12, abs(dt) * 1e-2)

    return np.allclose(np.asarray(widths, dtype=float), dt, rtol=1e-4, atol=atol)


def is_same_dt(dt_a, dt_b, time_scale=1.0):
    """Return whether two bin widths agree within floating-point epoch quantization."""

    dt_a = float(dt_a)
    dt_b = float(dt_b)
    ref_dt = max(abs(dt_a), abs(dt_b))
    scale = max(float(time_scale), 1.0)
    # np.diff on high-MET edges introduces +/- 1 ULP quantization per bin edge
    atol = min(max(1e-4 * ref_dt, 4.0 * float(np.spacing(scale))), 0.01 * ref_dt)

    return bool(np.isclose(dt_a, dt_b, rtol=0.0, atol=atol))


def is_same_time_grid(time_a, time_b, dt):
    """Return whether two time-center grids align within bin-scale floating-point precision."""

    arr_a = np.asarray(time_a, dtype=float)
    arr_b = np.asarray(time_b, dtype=float)
    if arr_a.shape != arr_b.shape:
        return False
    if arr_a.size == 0:
        return True

    # scale tolerance by ULP at the MET epoch and cap below a fraction of one bin
    scale = max(float(np.max(np.abs(arr_a))), float(np.max(np.abs(arr_b))), 1.0)
    tol = min(max(1e-6 * float(dt), 16.0 * float(np.spacing(scale))), 0.1 * float(dt))

    return bool(np.allclose(arr_a, arr_b, rtol=0.0, atol=tol))


def derive_uniform_dt(bins):
    """Derive a scalar bin width from bin edges, requiring uniform spacing.

    Args:
        bins: 1-D array of bin edges (length >= 2).

    Returns:
        The median bin width as a float.

    Raises:
        ValueError: If ``bins`` is not a one-dimensional array of at
            least two edges, or if the bin widths are not uniform to
            within 1% of the median width.
    """

    bins = np.asarray(bins, dtype=float)
    if bins.ndim != 1 or bins.size < 2:
        raise ValueError('bins must be a one-dimensional edge array')

    widths = np.diff(bins)
    dt = float(np.median(widths))
    if not np.isfinite(dt) or dt <= 0 or not np.all(widths > 0):
        raise ValueError('bins must be finite and strictly increasing')
    if not is_uniform_spacing(widths, dt):
        raise ValueError('temporal analysis requires uniform bins')

    return dt


def resolve_time_grid(ngrid, bins=None, dt=None, time=None):
    """Resolve compatible ``bins``/``dt``/``time`` inputs into one time grid.

    Args:
        ngrid: Number of time samples.
        bins: Optional bin edges of length ``ngrid + 1``. A scalar is
            treated as a legacy positional ``dt`` value.
        dt: Optional uniform bin width.
        time: Optional bin-center grid of length ``ngrid``.

    Returns:
        Tuple ``(dt, time, bins)``.

    Raises:
        ValueError: If inputs are missing, inconsistent, or non-uniform.
    """

    ngrid = validate_scalar('ngrid', ngrid, int, ge=1)

    if bins is not None and np.ndim(bins) == 0:
        if dt is not None:
            raise ValueError('provide either scalar bins legacy dt or dt, not both')
        dt = validate_scalar('dt', bins, float, gt=0.0)
        bins = None

    if bins is not None:
        bins = np.array(bins, dtype=float, copy=True)
        if bins.ndim != 1 or bins.size != ngrid + 1:
            raise ValueError('expected size(bins) = ngrid + 1')
        if not np.isfinite(bins).all():
            raise ValueError('bins must be finite')
        grid_dt = derive_uniform_dt(bins)
        grid_time = (bins[:-1] + bins[1:]) / 2
        grid_scale = max(float(np.max(np.abs(bins))), 1.0)
        if dt is not None and not is_same_dt(dt, grid_dt, time_scale=grid_scale):
            raise ValueError('dt is inconsistent with bins')
        if time is not None:
            time = np.array(time, dtype=float, copy=True)
            if time.ndim != 1 or time.size != ngrid:
                raise ValueError('expected size(time) = ngrid')
            if not is_same_time_grid(time, grid_time, grid_dt):
                raise ValueError('time is inconsistent with bins')

        return grid_dt, grid_time, bins

    if time is not None:
        time = np.array(time, dtype=float, copy=True)
        if time.ndim != 1 or time.size != ngrid:
            raise ValueError('expected size(time) = ngrid')
        if not np.isfinite(time).all():
            raise ValueError('time must be finite')
        if dt is None:
            if ngrid < 2:
                raise ValueError('dt is required when deriving a one-bin time grid')
            grid_dt = validate_scalar('dt', np.median(np.diff(time)), float, gt=0.0)
        else:
            grid_dt = validate_scalar('dt', dt, float, gt=0.0)
        if ngrid > 1 and not is_uniform_spacing(np.diff(time), grid_dt):
            raise ValueError('time grid must be uniform')
        bins = np.concatenate([[time[0] - grid_dt / 2], time + grid_dt / 2])

        return grid_dt, time, bins

    if dt is None:
        raise ValueError('one of bins, dt, or time must be provided')
    grid_dt = validate_scalar('dt', dt, float, gt=0.0)
    bins = np.arange(ngrid + 1, dtype=float) * grid_dt
    time = grid_dt * (np.arange(ngrid, dtype=float) + 0.5)

    return grid_dt, time, bins


def resolve_analysis_window(time, twin=None):
    """Resolve an optional analysis time window against a per-bin time grid.

    Args:
        time: Per-bin time grid.
        twin: Optional ``[t1, t2]`` analysis window. ``None`` selects the
            full grid.

    Returns:
        Tuple ``(index, window)`` where ``index`` is an integer index
        array selecting bins whose centers fall within ``twin`` and
        ``window`` records the requested window, realised bounds, and
        number of selected bins.

    Raises:
        ValueError: If ``time`` is invalid, ``twin`` is malformed, or the
            requested window selects no bins.
    """

    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or time.size == 0:
        raise ValueError('time must be a non-empty one-dimensional array')
    if not np.isfinite(time).all():
        raise ValueError('time must be finite')

    if twin is None:
        index = np.arange(time.size)
        requested = None
    else:
        if len(twin) != 2:
            raise ValueError('twin must be a [t1, t2] pair')
        t1, t2 = [float(bound) for bound in twin]
        if not np.isfinite(t1) or not np.isfinite(t2):
            raise ValueError('twin bounds must be finite')
        if t1 >= t2:
            raise ValueError('twin must satisfy t1 < t2')
        index = np.where((time >= t1) & (time <= t2))[0]
        requested = [t1, t2]

    if index.size == 0:
        raise ValueError('twin selects no bins')

    window = {
        'twin': requested,
        't1': float(time[index[0]]),
        't2': float(time[index[-1]]),
        'nbin': int(index.size),
    }

    return index, window


def haar_denoise(data, err=None, thresh_fac=1.0, estimate_noise=False, soft=False):
    """Denoise a 1-D series via non-decimated Haar wavelet hard-thresholding.

    Port of ``nrbutler/mvt`` ``haar_denoise.py``: extends the series by
    mirror reflection to the next power-of-two length, computes the
    non-decimated (a-trous style) Haar wavelet coefficients at every
    dyadic scale via cumulative sums, hard-thresholds each coefficient
    against a noise level ``thresh_fac * noise`` (scaled per-coefficient
    by the propagated variance when ``err`` is given), and reconstructs
    by inverting the transform. :func:`calculate_haar_mvt` calls this
    twice to build a smoothed, non-negative weight curve that downweights
    low-signal bins in :func:`calculate_haar_power_spectrum`.

    Args:
        data: 1-D series to denoise.
        err: Optional 1-sigma error per point. When given, thresholding
            uses the propagated coefficient variance instead of a flat
            noise level, and ``estimate_noise`` normalizes by it too.
        thresh_fac: Threshold multiplier; larger values denoise more
            aggressively.
        estimate_noise: When ``True``, estimate the noise level from the
            median absolute first difference of ``data`` (Donoho-Johnstone
            style) instead of treating ``thresh_fac`` as an absolute
            level.
        soft: When ``True``, soft-threshold (shrink toward zero) surviving
            coefficients instead of leaving them untouched.

    Returns:
        Denoised series, same length as ``data``.

    Raises:
        ValueError: If ``data`` is not one-dimensional, or ``err`` does
            not match ``data``'s shape.
    """

    data = np.asarray(data, dtype='float64')
    if data.ndim != 1:
        raise ValueError('data must be one-dimensional')

    cx = 1.0 * data
    ln0 = len(data)
    if ln0 == 0:
        return cx

    use_err = err is not None and len(err) != 0
    if use_err:
        err = np.asarray(err, dtype='float64')
        if err.shape != data.shape:
            raise ValueError('err must match data shape')
        vx = err**2

    n = int(np.ceil(np.log2(ln0)))
    ln = 2**n

    l1 = 0
    if ln > ln0:
        l1 = int(0.5 * (ln - ln0))
        l2 = ln - ln0 - l1
        cx = np.hstack((cx[:l1][::-1], cx, cx[-l2:][::-1]))
        if use_err:
            vx = np.hstack((vx[:l1][::-1], vx, vx[-l2:][::-1]))

    noise = 1.0
    if estimate_noise:
        if use_err:
            err2 = (1.0 / np.sqrt(2.0)) * np.sqrt(err[1:] ** 2 + err[:-1] ** 2)
            noise = 1.05 * np.median(np.abs(data[1:] - data[:-1]) / err2)
        else:
            noise = 1.05 * np.median(np.abs(data[1:] - data[:-1]))

    x0 = cx.mean()
    cx -= x0
    xm = np.empty(ln, dtype='float64')
    x_recon = np.zeros(ln, dtype='float64') + x0
    cx[:] = cx.cumsum()
    if use_err:
        vx[:] = vx.cumsum()
        vxm = np.empty(ln, dtype='float64')

    tlt = 1.386 * (thresh_fac * noise) ** 2
    for m in range(n):
        scl = 2 ** (n - m - 1)

        xm[: -2 * scl] = 2 * cx[scl:-scl] - cx[: -2 * scl] - cx[2 * scl :]
        xm[-2 * scl : -scl] = 2 * cx[-scl:] - cx[-2 * scl : -scl] - cx[:scl] - cx[-1]
        xm[-scl:] = 2 * cx[:scl] - cx[-scl:] - cx[scl : 2 * scl] + cx[-1]

        if use_err:
            vxm[: -2 * scl] = vx[2 * scl :] - vx[: -2 * scl]
            vxm[-2 * scl :] = vx[: 2 * scl] + vx[-1] - vx[-2 * scl :]
        else:
            vxm = 2 * scl

        h = xm * xm <= tlt * m * vxm
        xm[h] = 0
        if soft:
            mh = ~h
            if use_err:
                xm[mh] *= np.sqrt(1.0 - tlt * m * vxm[mh] / xm[mh] ** 2)
            else:
                xm[mh] *= np.sqrt(1.0 - tlt * m * vxm / xm[mh] ** 2)

        xm[:] = xm[::-1].cumsum()
        x_recon[2 * scl :] += (2 * xm[scl:-scl] - xm[: -2 * scl] - xm[2 * scl :])[::-1] / (
            2 * scl
        ) ** 2
        x_recon[scl : 2 * scl] += (2 * xm[-scl:] - xm[-2 * scl : -scl] - xm[:scl] - xm[-1])[
            ::-1
        ] / (2 * scl) ** 2
        x_recon[:scl] += (2 * xm[:scl] - xm[-scl:] - xm[scl : 2 * scl] + xm[-1])[::-1] / (
            2 * scl
        ) ** 2

    return x_recon[l1 : l1 + ln0]


def calculate_haar_power_spectrum(data, error, weight, dt=1.0, osamp=32.0, nrepl=1, bfac=4.0):
    """Compute the weighted, noise-corrected Haar wavelet power spectrum.

    Port of ``nrbutler/mvt`` ``haar_nondec_regular_err_wt.py``. For a
    regularly-sampled series, evaluates the non-decimated (sliding)
    Haar wavelet coefficient at each of a set of dyadic-plus-oversampled
    timescales via cumulative sums, weights each coefficient by
    ``weight``, and separately propagates the coefficient's noise
    variance from ``error``. Adjacent scales are then averaged down onto
    a coarser, ``bfac``-controlled output grid. This per-scale structure
    function is what :func:`calculate_haar_mvt` searches for the
    signal-to-noise-power crossing that defines the MVT.

    Args:
        data: 1-D regularly-sampled series (e.g. background-subtracted
            count rate).
        error: 1-sigma error per point; same shape as ``data``.
        weight: Non-negative per-point weight (typically a denoised copy
            of ``data`` from :func:`haar_denoise`) used to downweight
            low-signal bins in the per-scale average.
        dt: Bin width in seconds; scales the returned timescale bounds.
        osamp: Oversampling factor for the internal (pre-averaging) scale
            grid; must be ``>= bfac``.
        nrepl: Number of times to replicate the series end-to-end before
            transforming (variance-reduction trick for short series).
        bfac: Bin factor controlling the density of the output timescale
            grid relative to the dyadic scales.

    Returns:
        A 5-tuple ``(dt_lo, dt_hi, power, noise_power, power_err)``, each
        a 1-D array over output timescale bins: the bin's lower and
        upper edge in seconds, the weighted wavelet power, its
        noise-only counterpart (the zero-signal expectation from
        ``error``), and the propagated 1-sigma error on ``power``.

    Raises:
        ValueError: If ``data``, ``error``, and ``weight`` do not share
            a matching one-dimensional shape.
    """

    data = np.asarray(data, dtype='float64')
    error = np.asarray(error, dtype='float64')
    weight = np.asarray(weight, dtype='float64')
    if data.shape != error.shape or data.shape != weight.shape:
        raise ValueError('data, error, and weight must have matching shapes')
    if data.ndim != 1:
        raise ValueError('data must be one-dimensional')

    cx = np.hstack((0, np.cumsum(data)))
    wt = np.hstack((0, np.cumsum(weight)))
    vx = np.hstack((0, np.cumsum(error**2)))

    for _ in range(nrepl - 1):
        cx = np.hstack((cx, cx[1:-1] + cx[-1]))
        wt = np.hstack((wt, wt[1:-1] + wt[-1]))
        vx = np.hstack((vx, vx[1:-1] + vx[-1]))

    nmax = len(cx) - 1
    lscl_max = int(np.ceil(np.log2(nmax)))

    if bfac <= 0:
        bfac = 1.0
    if osamp < bfac:
        osamp = bfac

    if bfac < osamp:
        scl_out = 2 ** (np.arange(lscl_max, dtype='int32'))
        scl2 = 2.0 * np.round(2 ** (np.arange(lscl_max * bfac, dtype='float64') / bfac) / 2.0)
        scl_out = np.hstack((scl_out, scl2)).astype('int32')
        scl_out.sort()
        scl_out = np.unique(scl_out)
        scl_out = scl_out[(scl_out > 0) * (2 * scl_out <= nmax)]

    scales = 2 ** (np.arange(lscl_max, dtype='int32'))
    scl2 = 2.0 * np.round(2 ** (np.arange(lscl_max * osamp, dtype='float64') / osamp) / 2.0)
    scales = np.hstack((scales, scl2)).astype('int32')
    scales.sort()
    scales = np.unique(scales)
    scales = scales[(scales > 0) * (2 * scales <= nmax)]
    if bfac >= osamp:
        scl_out = 1 * scales

    nscales = len(scales)
    pspec = np.zeros(nscales, dtype='float64')
    pspec0 = np.zeros(nscales, dtype='float64')
    vpspec = np.zeros(nscales, dtype='float64')

    with np.errstate(divide='ignore', invalid='ignore'):
        for k in range(nscales):
            scl = int(scales[k])
            scl2 = float(scl) ** 2
            cfac = nmax / (nmax - 2.0 * scl + 1)

            wav2 = (
                cx[2 * scl : nmax + 1] - 2 * cx[scl : nmax - scl + 1] + cx[: nmax - 2 * scl + 1]
            ) ** 2
            vwav = vx[2 * scl : nmax + 1] - vx[: nmax - 2 * scl + 1]

            wt0 = (wt[2 * scl : nmax + 1] - wt[: nmax - 2 * scl + 1]) / (2.0 * scl)
            wts = wt0.mean()

            pspec[k] = (wav2 * wt0).sum() * cfac / scl2 / wts
            pspec0[k] = (vwav * wt0).sum() * cfac / scl2 / wts
            vpspec[k] = (
                (((vwav * wt0) ** 2).sum() / scl2 / wts**2 + 0.5 * pspec0[k]) * cfac**2 / scl
            )

    scl1, scl2 = scl_out[:-1], scl_out[1:]
    nscales1 = len(scl1)
    psp = np.zeros(nscales1, dtype='float64')
    psp0 = np.zeros(nscales1, dtype='float64')
    dpsp = np.zeros(nscales1, dtype='float64')

    with np.errstate(invalid='ignore'):
        for i in range(nscales1):
            h = (scales >= scl1[i]) * (scales < scl2[i])
            nh = h.sum()
            if nh > 0:
                scl1[i], scl2[i] = scales[h].min(), scales[h].max()
                psp[i] = pspec[h].sum() / nh
                psp0[i] = pspec0[h].sum() / nh
                dpsp[i] = np.sqrt(vpspec[h].sum() * (nrepl + 1.0) / nh)

    return dt * scl1, dt * scl2, psp, psp0, dpsp


def calculate_haar_mvt(
    rate,
    rate_err,
    dt,
    *,
    tau_bg_max=0.01,
    nrepl=2,
    bin_fac=4,
    afactor=1.0,
    snr=3.0,
    verbose=False,
    weight=True,
    file='mvt',
):
    """Compute the Haar minimum variability timescale (MVT) of a light curve.

    Port of ``nrbutler/mvt`` ``haar_power_mod.py``: builds the
    signal-weighted Haar power spectrum via
    :func:`calculate_haar_power_spectrum`, estimates and subtracts the
    Poisson/Gaussian noise floor (``pspec0``, rescaled by ``afactor`` or,
    when ``afactor < 0``, by a data-driven factor measured below
    ``tau_bg_max``), locates the shortest significant timescale (``snr``
    sigma above the noise floor), then fits a broken power law (flat
    noise branch + rising signal branch, slope free) to the log-log
    structure function to locate the break timescale ``tmin`` -- the
    MVT. When too few scales are significant, returns a ``snr``-sigma
    upper limit instead of a measurement.

    Args:
        rate, rate_err: Uniformly sampled, background-subtracted light
            curve and its 1-sigma errors.
        dt: Bin width in seconds.
        tau_bg_max: Largest timescale used to estimate the zero level
            when ``afactor < 0``.
        nrepl, bin_fac, afactor, snr, weight: Parameters preserved from
            ``nrbutler/mvt``; see the upstream ``haar_power_mod``
            docstring for their exact roles.
        verbose: Print a one-line summary (``a factor``, or
            ``T_snr``/``T_beta``/``T_min``) as the original code does.
        file: Label used in the ``verbose`` print statements.

    Returns:
        A 5-tuple ``(mvt, mvt_err_lo, mvt_err_hi, is_upper_limit, diag)``:
        the MVT in seconds, its lower/upper 1-sigma errors (both ``0``
        when ``is_upper_limit`` is ``True``), whether the result is a
        ``snr``-sigma upper limit rather than a measurement, and a dict
        of diagnostic arrays/scalars (the full scaleogram, the fitted
        break parameters, and the input settings) suitable for plotting
        or JSON serialisation.

    Raises:
        ValueError: If ``rate``/``rate_err`` are not one-dimensional,
            differ in shape, have fewer than four bins, or if ``dt`` is
            not a positive finite scalar.
    """

    rate = np.asarray(rate, dtype='float64')
    rate_err = np.asarray(rate_err, dtype='float64')
    if rate.ndim != 1 or rate_err.ndim != 1:
        raise ValueError('rate and rate_err must be one-dimensional')
    if rate.shape != rate_err.shape:
        raise ValueError('rate and rate_err must have matching shapes')
    if rate.size < 4:
        raise ValueError('at least four bins are required')
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be a positive finite scalar')

    if weight:
        wt = haar_denoise(rate, rate_err)
        wt = haar_denoise(wt, rate_err).clip(0.0)
    else:
        wt = np.ones(len(rate), dtype='float64')

    dta, dta1, pspec, pspec0, dpspec = calculate_haar_power_spectrum(
        rate,
        rate_err,
        wt,
        dt=dt,
        nrepl=nrepl,
        bfac=bin_fac,
        osamp=bin_fac * 8,
    )

    g = pspec0 > 0
    dta = dta[g]
    dta1 = dta1[g]
    pspec = pspec[g]
    pspec0 = pspec0[g]
    dpspec = dpspec[g]
    tau = 0.5 * (dta + dta1)
    if tau.size == 0:
        return (
            dt,
            0.0,
            0.0,
            True,
            {'mode': 'nrbutler2025', 'reason': 'no-positive-noise-power'},
        )

    with np.errstate(divide='ignore', invalid='ignore'):
        tmax = tau[(pspec / pspec0).argmax()]

    tsnr, tbeta, tmin, dtmin, slope, sigma_tsnr, sigma_tmin = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    tmin_fit, mu0, ib1 = 0.0, 0.0, 0
    otype = 'limit'

    g = tau < tau_bg_max
    if g.sum() < 2 or afactor > 0:
        afactor = abs(afactor)
        pspec0 *= afactor
        dpspec *= afactor
    else:
        a = np.median(pspec[g] / pspec0[g])
        pspec0 *= a
        dpspec *= a
        if verbose:
            print(f' {file} a factor: {a:f}')

    pspec_raw = pspec.copy()
    pspec0_raw = pspec0.copy()
    dpspec_raw = dpspec.copy()
    with np.errstate(invalid='ignore'):
        pspec = pspec - pspec0

    g = pspec < snr * dpspec
    g2 = ~g
    g *= tau < tmax
    wi1 = np.where(g)[0]
    i1 = wi1[-1] if len(wi1) > 0 else 0
    g[:i1] = True
    g2[:i1] = False
    k = 0
    while i1 > 0 and pspec[i1] > dpspec[i1] and k < bin_fac:
        g[i1] = False
        g2[i1] = True
        i1 -= 1
        k += 1

    reason = None
    if g2.sum() < 2:
        reason = 'not-enough-significant-data'
        if verbose:
            print(f'{file} Not enough significant data!')
    else:
        pspm = pspec[g2].max()
        pspec /= pspm
        pspec0 /= pspm
        dpspec /= pspm

        tsnr = tau[i1 + 1].max()

        y = pspec[g2] - pspec0[g2]
        h = np.where(y > 0)[0]
        fix_beta = False
        if len(h) > 2:
            ib1 = h[0]
            ib0 = ib1 - 1
            if ib0 >= 0:
                tbeta = tau[g2][ib0]
                if y[ib1] != y[ib0]:
                    tbeta -= y[ib0] * (tau[g2][ib1] - tau[g2][ib0]) / (y[ib1] - y[ib0])
            else:
                fix_beta = True
        else:
            tbeta = tau.max()

        xx = np.log(tau[g2])
        yy = np.log(pspec[g2]) - 2.0 * xx
        dyy = dpspec[g2] / pspec[g2]
        vmu = 1.0 / (1.0 / dyy**2).cumsum()
        mu = (yy / dyy**2).cumsum() * vmu

        thresh = (0.5 * np.sqrt(dyy[1:] ** 2 + bin_fac * vmu[:-1])).clip(0.1 * np.log(2.0))
        wib1 = np.where(mu[:-1] - yy[1:] > thresh)[0]
        ib1 = len(mu) - 2
        if len(wib1) > 0:
            ib1 = wib1[0]
        ib0 = ib1 - 1
        if ib0 < 0:
            ib0 = 0
        mu0 = (mu[ib0] + mu[ib1]) / 2.0

        x = xx[: ib1 + bin_fac + 1]
        y = yy[: ib1 + bin_fac + 1]
        dy = dyy[: ib1 + bin_fac + 1]
        dy2 = dy * dy

        b1 = (y / dy2).sum()
        m11 = (1.0 / dy2).sum()
        par = np.array([mu0, 0.5, 0.0])

        def break_fun(xb):
            if np.isnan(xb):
                xb = x.min()
            xl = x < xb
            xu = ~xl
            m12 = ((x[xu] - xb) / dy2[xu]).sum()
            m22 = (((x[xu] - xb) ** 2) / dy2[xu]).sum()
            det2 = m11 * m22 - m12**2
            b2 = (y[xu] * (x[xu] - xb) / dy2[xu]).sum()

            if det2 > 0:
                par[0] = (m22 * b1 - m12 * b2) / det2
                par[1] = (m11 * b2 - m12 * b1) / det2

            if xl.sum() > 0:
                chi0 = ((y[xl] - par[0]) ** 2 / dy2[xl]).sum()
                m01 = -par[1] * (1.0 / dy2[xu]).sum()
                m00 = -par[1] * m01
                m02 = ((y[xu] - par[0]) / dy2[xu]).sum() - 2.0 * par[1] * m12
                par[2] = 1.0 / np.sqrt(
                    m00 + (m01 * (m02 * m12 - m01 * m22) + m02 * (m01 * m12 - m02 * m11)) / det2
                )
            else:
                chi0 = 0.0

            return chi0 + ((y[xu] - par[1] * (x[xu] - xb) - par[0]) ** 2 / dy2[xu]).sum()

        res = minimize_scalar(break_fun, bounds=(x.min(), x.max() - 1.0e-5), method='bounded')
        c0, xmin = res['fun'], res['x']
        dxmin = 1.0 * par[2]
        if np.isnan(dxmin):
            dxmin = xmin

        mu0, slope = par[0], 1.0 + 0.5 * par[1]
        sigma_tsnr, sigma_tmin = np.exp(0.5 * mu0 + x[0]), np.exp(0.5 * mu0 + xmin)

        if xmin >= x[1] and xmin - dxmin > x[0]:
            otype = 'measurement'
        else:
            for _ in range(3):
                c1 = break_fun(xmin + np.log(1.0 + dxmin))
                dxmin = max(0.5 * dxmin, min(dxmin / (1.0e-5 + abs(c1 - c0)), 1.5 * dxmin))
            sigma_tmin *= np.exp(slope * np.log(1.0 + snr * dxmin * np.sqrt(bin_fac)))

        tmin = np.exp(xmin)
        dtmin = tmin * dxmin * np.sqrt(bin_fac)
        tmin_fit = float(tmin)

        if fix_beta:
            y = 2 * np.log(tau) + mu0 - np.log(pspec0)
            h = np.where(y > 0)[0]
            if len(h) > 2:
                ib1a = h[0]
                ib0a = ib1a - 1
                tbeta = tau[ib0a]
                if y[ib1a] != y[ib0a]:
                    tbeta -= y[ib0a] * (tau[ib1a] - tau[ib0a]) / (y[ib1a] - y[ib0a])

        if verbose:
            print(f' {file} T_snr={tsnr:f} T_beta={tbeta:f} T_min={tmin:f} +/- {dtmin:f}')

        if otype == 'limit':
            tmin += snr * dtmin
            dtmin = 0.0

    diag = {
        'mode': 'nrbutler2025',
        'tau': tau.tolist(),
        'dta': dta.tolist(),
        'dta1': dta1.tolist(),
        'pspec_raw': pspec_raw.tolist(),
        'pspec0_raw': pspec0_raw.tolist(),
        'dpspec_raw': dpspec_raw.tolist(),
        'pspec': pspec.tolist(),
        'pspec0': pspec0.tolist(),
        'dpspec': dpspec.tolist(),
        'noise_mask': g.tolist(),
        'signal_mask': g2.tolist(),
        'tsnr': float(tsnr),
        'tbeta': float(tbeta),
        'tmin': float(tmin),
        'dtmin': float(dtmin),
        'tmin_fit': tmin_fit,
        'mu0': float(mu0),
        'ib1': int(ib1),
        'slope': float(slope),
        'sigma_tsnr': float(sigma_tsnr),
        'sigma_tmin': float(sigma_tmin),
        'otype': otype,
        'tau_bg_max': float(tau_bg_max),
        'nrepl': int(nrepl),
        'bin_fac': int(bin_fac),
        'afactor': float(afactor),
        'snr': float(snr),
        'weight': bool(weight),
    }
    if reason is not None:
        diag['reason'] = reason

    return float(tmin), float(dtmin), float(dtmin), (otype == 'limit'), diag


class DogWavelet:
    """Derivative-of-Gaussian mother wavelet (Torrence & Compo 1998)."""

    def __init__(self, m=2):
        """Initialize the DOG mother wavelet with derivative order ``m``."""

        m_int = int(m)
        if m_int < 1 or m_int != m:
            raise ValueError('DOG wavelet order m must be a positive integer')
        self.m = m_int
        self.name = 'DOG'

    def psi_ft(self, omega):
        """Evaluate the Fourier-domain mother wavelet at angular frequencies ``omega``."""

        return (
            -(1j**self.m)
            / np.sqrt(gamma_fn(self.m + 0.5))
            * (omega**self.m)
            * np.exp(-0.5 * (omega**2))
        )

    @property
    def flambda(self):
        """Fourier-equivalent wavelength conversion factor ``period / scale``."""

        return 2.0 * np.pi / np.sqrt(self.m + 0.5)

    @property
    def coi(self):
        """Cone-of-influence e-folding factor."""

        return 1.0 / np.sqrt(2.0)


class MorletWavelet:
    """Morlet mother wavelet (Torrence & Compo 1998)."""

    def __init__(self, f0=6.0):
        """Initialize the Morlet mother wavelet with central frequency ``f0``."""

        f0_float = float(f0)
        if not np.isfinite(f0_float) or f0_float <= 0:
            raise ValueError('Morlet central frequency f0 must be positive')
        self.f0 = f0_float
        self.name = 'Morlet'

    def psi_ft(self, omega):
        """Evaluate the Fourier-domain mother wavelet at angular frequencies ``omega``."""

        return (np.pi**-0.25) * np.exp(-0.5 * ((omega - self.f0) ** 2))

    @property
    def flambda(self):
        """Fourier-equivalent wavelength conversion factor ``period / scale``."""

        return (4.0 * np.pi) / (self.f0 + np.sqrt(2.0 + self.f0**2))

    @property
    def coi(self):
        """Cone-of-influence e-folding factor."""

        return 1.0 / np.sqrt(2.0)


class PaulWavelet:
    """Paul mother wavelet (Torrence & Compo 1998)."""

    def __init__(self, m=4):
        """Initialize the Paul mother wavelet with order ``m``."""

        m_int = int(m)
        if m_int < 1 or m_int != m:
            raise ValueError('Paul wavelet order m must be a positive integer')
        self.m = m_int
        self.name = 'Paul'

    def psi_ft(self, omega):
        """Evaluate the Fourier-domain mother wavelet at angular frequencies ``omega``."""

        result = np.zeros_like(omega, dtype=float)
        pos_mask = omega > 0.0
        if np.any(pos_mask):
            norm = (2.0**self.m) / np.sqrt(self.m * float(math.factorial(2 * self.m - 1)))
            pos_omega = omega[pos_mask]
            result[pos_mask] = norm * (pos_omega**self.m) * np.exp(-pos_omega)

        return result

    @property
    def flambda(self):
        """Fourier-equivalent wavelength conversion factor ``period / scale``."""

        return 4.0 * np.pi / (2 * self.m + 1)

    @property
    def coi(self):
        """Cone-of-influence e-folding factor."""

        return np.sqrt(2.0)


def build_cwt_mother(mother, param=None):
    """Build a Torrence & Compo (1998) mother wavelet from a compact name.

    Args:
        mother: Mother wavelet name. Supported values are
            ``'mexican_hat'``, ``'dog'``, ``'morlet'``, and ``'paul'``.
        param: Optional mother-wavelet parameter for ``dog`` (default ``2``),
            ``morlet`` (default ``6.0``), or ``paul`` (default ``4``).
            Ignored for ``'mexican_hat'`` (fixed to ``DOG(2)``).

    Returns:
        Tuple ``(mother_name, mother_object)``.
    """

    mother_key = mother.lower().replace('-', '_').replace(' ', '_')

    if mother_key in ('mexican_hat', 'mexicanhat', 'ricker'):
        return 'mexican_hat', DogWavelet(2)
    if mother_key == 'dog':
        return 'dog', DogWavelet(2 if param is None else param)
    if mother_key == 'morlet':
        return 'morlet', MorletWavelet(6.0 if param is None else param)
    if mother_key == 'paul':
        return 'paul', PaulWavelet(4 if param is None else param)

    raise ValueError('unknown mother wavelet; expected mexican_hat, dog, morlet, or paul')


def calculate_lag1_autocorr(series):
    """Compute lag-1 Pearson autocorrelation, returning ``0.0`` if degenerate.

    Args:
        series: 1D float array (length >= 2).

    Returns:
        Finite lag-1 autocorrelation coefficient, or ``0.0`` when either
        shifted slice has zero variance (e.g. a single-bin spike).
    """

    x0 = series[:-1]
    x1 = series[1:]
    if np.ptp(x0) == 0.0 or np.ptp(x1) == 0.0:
        return 0.0
    corr = float(np.corrcoef(x0, x1)[0, 1])

    return corr if np.isfinite(corr) else 0.0


def prepare_cwt_grid(
    n0,
    dt,
    *,
    mother='mexican_hat',
    param=None,
    s0=None,
    dj=0.25,
    max_time_scale=None,
    require_power_of_two=True,
):
    """Validate CWT grid parameters and precompute the Fourier wavelet kernel.

    Args:
        n0: Number of time bins in the input light curve.
        dt: Uniform bin width in seconds.
        mother: Mother wavelet name.
        param: Optional mother-wavelet parameter (dispatched per mother when ``None``).
        s0: Smallest wavelet scale; defaults to ``2 * dt``.
        dj: Scale spacing in powers of two.
        max_time_scale: Optional maximum wavelet scale ``s``.
        require_power_of_two: Require ``n0`` to be a power of two.

    Returns:
        Dict with validated grid metadata and precomputed ``psi_ft_bar``.
    """

    if n0 < 4:
        raise ValueError('at least four samples are required')
    if require_power_of_two and (n0 <= 0 or (n0 & (n0 - 1)) != 0):
        raise ValueError(f'sample size for CWT is {n0}, which is not a power of 2')

    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be a positive finite scalar')

    dj = float(dj)
    if not np.isfinite(dj) or dj <= 0:
        raise ValueError('dj must be a positive finite scalar')

    mother_name, mother_obj = build_cwt_mother(mother, param)
    resolved_param = mother_obj.f0 if mother_name == 'morlet' else mother_obj.m
    s0 = 2.0 * dt if s0 is None else float(s0)
    if not np.isfinite(s0) or s0 <= 0:
        raise ValueError('s0 must be positive')

    if max_time_scale is None:
        J = int(np.floor(np.log2(n0 * dt / s0) / dj))
    else:
        max_time_scale = float(max_time_scale)
        if not np.isfinite(max_time_scale) or max_time_scale <= s0:
            raise ValueError('max_time_scale must be larger than s0')
        J = int(np.floor(np.log2(max_time_scale / s0) / dj))
    if J < 0:
        raise ValueError('CWT scale grid is empty; check s0, dt, and max_time_scale')

    nfft = int(2 ** np.ceil(np.log2(n0)))
    scales = s0 * (2.0 ** (np.arange(0, J + 1) * dj))
    ftfreqs = 2.0 * np.pi * fftfreq(nfft, dt)
    psi_ft_bar = np.sqrt(scales[:, np.newaxis] * ftfreqs[1] * nfft) * np.conjugate(
        mother_obj.psi_ft(scales[:, np.newaxis] * ftfreqs[np.newaxis, :])
    )
    flambda = float(mother_obj.flambda)
    period = scales * flambda
    freqs = 1.0 / period
    coi = (
        flambda
        * float(mother_obj.coi)
        * dt
        * (n0 / 2.0 - np.abs(np.arange(0, n0) - (n0 - 1) / 2.0))
    )

    return {
        'mother_name': mother_name,
        'param': resolved_param,
        'dt': dt,
        's0': s0,
        'dj': dj,
        'J': J,
        'nfft': nfft,
        'scales': scales,
        'period': period,
        'freqs': freqs,
        'coi': coi,
        'ftfreqs': ftfreqs,
        'psi_ft_bar': psi_ft_bar,
    }


def calculate_observed_cwt_spectrum(obs, grid, correct_scale):
    """Evaluate the full CWT spectrum dictionary for one observed light curve.

    Args:
        obs: 1-D finite observed light-curve array matching ``grid``.
        grid: Precomputed CWT grid dict returned by :func:`prepare_cwt_grid`.
        correct_scale: When ``True``, divide ``global_ws`` by ``scales``.

    Returns:
        Dict containing the CWT arrays and global spectrum diagnostics.

    Raises:
        ValueError: If ``obs`` has zero or non-finite variance.
    """

    variance = float(np.var(obs))
    if np.ptp(obs) == 0.0 or variance <= 0 or not np.isfinite(variance):
        raise ValueError('data variance must be positive')

    nfft = grid['nfft']
    scales = grid['scales']

    obs_norm = (obs - obs.mean()) / np.sqrt(variance)
    autocorrelation = calculate_lag1_autocorr(obs_norm)
    sig_ft = fft(obs_norm, n=nfft)
    wave = ifft(sig_ft[np.newaxis, :] * grid['psi_ft_bar'], n=nfft, axis=1)[:, : obs.size]
    power = wave.real**2 + wave.imag**2

    global_ws = variance * np.mean(power, axis=1)
    spectrum_power = global_ws / scales if correct_scale else global_ws

    return {
        'mode': 'cwt',
        'mother': grid['mother_name'],
        'param': grid['param'],
        'dt': grid['dt'],
        's0': grid['s0'],
        'dj': grid['dj'],
        'J': grid['J'],
        'correct_scale': bool(correct_scale),
        'autocorrelation': autocorrelation,
        'period': grid['period'],
        'scale': scales,
        'global_ws': global_ws,
        'spectrum_power': np.asarray(spectrum_power, dtype=float),
        'power': power,
        'wave': wave,
        'freqs': grid['freqs'],
        'coi': grid['coi'],
        'fft': sig_ft[1 : nfft // 2] / np.sqrt(nfft),
        'fftfreqs': grid['ftfreqs'][1 : nfft // 2] / (2.0 * np.pi),
    }


def calculate_cwt_spectrum(
    data,
    dt,
    *,
    mother='mexican_hat',
    param=None,
    s0=None,
    dj=0.25,
    max_time_scale=None,
    correct_scale=True,
    require_power_of_two=True,
):
    """Compute a continuous-wavelet global power spectrum for a light curve.

    Implements the Torrence & Compo (1998) FFT continuous wavelet transform
    directly in NumPy/SciPy (Mexican Hat / DOG(2) by default), averages the
    wavelet power over time, and applies the Liu et al. (2007) scale
    rectification ``global_ws / scales`` when ``correct_scale=True``.

    Note:
        ``max_time_scale`` truncates the wavelet ``scale`` grid ``s``
        (preserving compatibility with ``giacomov/mvts``). The corresponding
        Fourier-equivalent period is ``period = scale * flambda`` (e.g.
        ``flambda = 2 * pi / sqrt(2.5) ~ 3.974`` for ``'mexican_hat'``).

    Args:
        data: One-dimensional light curve values.
        dt: Uniform bin width in seconds.
        mother: Mother wavelet name (``'mexican_hat'``, ``'dog'``,
            ``'morlet'``, or ``'paul'``). Defaults to ``'mexican_hat'``.
        param: Optional mother-wavelet parameter for ``dog`` (default ``2``),
            ``morlet`` (default ``6.0``), or ``paul`` (default ``4``).
            Ignored for ``'mexican_hat'``, which is ``DOG(2)``.
        s0: Smallest CWT wavelet scale. Defaults to ``2 * dt``.
        dj: Scale spacing in powers of two. Defaults to ``0.25``.
        max_time_scale: Optional maximum wavelet scale ``s`` used to
            truncate the CWT scale grid (corresponding period is
            ``scale * flambda``).
        correct_scale: When ``True``, expose ``spectrum_power`` as the
            Liu et al. (2007) scale-rectified global spectrum
            ``global_ws / scales``; otherwise ``global_ws``.
        require_power_of_two: Preserve the upstream ``mvts`` requirement
            that the sample count is a power of two.

    Returns:
        Dict containing the CWT arrays and global spectrum diagnostics.

    Raises:
        ValueError: If the input is not finite one-dimensional data, has
            zero variance, non-positive ``dt``, or violates the power-of-two
            requirement.
    """

    data = np.asarray(data, dtype=float)
    if data.ndim != 1:
        raise ValueError('data must be one-dimensional')
    if not np.isfinite(data).all():
        raise ValueError('data must be finite')

    grid = prepare_cwt_grid(
        data.size,
        dt,
        mother=mother,
        param=param,
        s0=s0,
        dj=dj,
        max_time_scale=max_time_scale,
        require_power_of_two=require_power_of_two,
    )

    return calculate_observed_cwt_spectrum(data, grid, correct_scale)


def calculate_cwt_spectrum_batch(
    data_2d,
    dt,
    *,
    mother='mexican_hat',
    param=None,
    s0=None,
    dj=0.25,
    max_time_scale=None,
    correct_scale=True,
    require_power_of_two=True,
    chunk_size=64,
):
    """Compute observed CWT spectrum (row 0) and batched MC spectra (rows 1:).

    Precomputes the Fourier-domain wavelet kernel matrix once and reuses it
    across all Monte Carlo realisations. Zero-variance MC draws (possible in
    very low-count null simulations) receive zero spectrum power rather than
    raising.

    Args:
        data_2d: 2-D array of shape ``(1 + nmc, nbin)`` with the observed
            series in row 0 and null realisations in rows ``1:``.
        dt, mother, param, s0, dj, max_time_scale, correct_scale,
            require_power_of_two: Same as :func:`calculate_cwt_spectrum`.
        chunk_size: Number of MC rows transformed per FFT batch to bound peak
            memory.

    Returns:
        Tuple ``(observed_spectrum_dict, null_spectrum_power)`` where
        ``null_spectrum_power`` has shape ``(nmc, n_scales)``.
    """

    series_2d = np.asarray(data_2d, dtype=float)
    if series_2d.ndim != 2 or series_2d.shape[0] < 1:
        raise ValueError('data_2d must be a non-empty 2-D array')
    if not np.isfinite(series_2d).all():
        raise ValueError('data_2d must be finite')

    n_rows, n0 = series_2d.shape
    grid = prepare_cwt_grid(
        n0,
        dt,
        mother=mother,
        param=param,
        s0=s0,
        dj=dj,
        max_time_scale=max_time_scale,
        require_power_of_two=require_power_of_two,
    )

    obs_spectrum = calculate_observed_cwt_spectrum(series_2d[0], grid, correct_scale)

    nfft = grid['nfft']
    scales = grid['scales']
    psi_ft_bar = grid['psi_ft_bar']

    nmc = n_rows - 1
    null_power = np.zeros((nmc, scales.size), dtype=float)
    if nmc == 0:
        return obs_spectrum, null_power

    mc = series_2d[1:]
    mc_var = np.var(mc, axis=1)
    mc_ptp = np.ptp(mc, axis=1)
    pos_idx = np.flatnonzero((mc_ptp > 0.0) & (mc_var > 0.0))
    if pos_idx.size == 0:
        return obs_spectrum, null_power

    mc_pos = mc[pos_idx]
    var_pos = mc_var[pos_idx]
    mc_norm = (mc_pos - np.mean(mc_pos, axis=1, keepdims=True)) / np.sqrt(var_pos)[:, np.newaxis]

    step = max(int(chunk_size), 1)
    for start in range(0, pos_idx.size, step):
        stop = min(start + step, pos_idx.size)
        sig_ft = fft(mc_norm[start:stop], n=nfft, axis=1)
        wave_chunk = ifft(sig_ft[:, np.newaxis, :] * psi_ft_bar[np.newaxis, :, :], n=nfft, axis=2)[
            :, :, :n0
        ]
        gws = var_pos[start:stop, np.newaxis] * np.mean(
            wave_chunk.real**2 + wave_chunk.imag**2, axis=2
        )
        null_power[pos_idx[start:stop]] = gws / scales[np.newaxis, :] if correct_scale else gws

    return obs_spectrum, null_power


def estimate_cwt_tmv(period, spectrum_power, bg_hi, *, min_consecutive=2):
    """Pick the first significant CWT timescale above a null-spectrum envelope.

    Args:
        period: CWT timescale grid.
        spectrum_power: Observed global spectrum on ``period``.
        bg_hi: Upper null-spectrum envelope on ``period``.
        min_consecutive: Number of adjacent timescale bins required above
            ``bg_hi`` to accept the rightmost significant excess run.

    Returns:
        A dict with ``tmv``, ``is_upper_limit``, quality label, and masks.
    """

    period = np.asarray(period, dtype=float)
    spectrum_power = np.asarray(spectrum_power, dtype=float)
    bg_hi = np.asarray(bg_hi, dtype=float)
    if period.shape != spectrum_power.shape or period.shape != bg_hi.shape:
        raise ValueError('period, spectrum_power, and bg_hi must have matching shapes')

    min_consecutive = int(min_consecutive)
    if min_consecutive < 1:
        raise ValueError('min_consecutive must be a positive integer')

    finite = np.isfinite(period) & np.isfinite(spectrum_power) & np.isfinite(bg_hi)
    excess = finite & (spectrum_power > bg_hi)

    first_idx = None
    for idx in range(len(excess) - min_consecutive, -1, -1):
        if excess[idx : idx + min_consecutive].all():
            first_idx = idx
            while first_idx > 0 and excess[first_idx - 1]:
                first_idx -= 1
            break

    if first_idx is None:
        return {
            'tmv': np.nan,
            'is_upper_limit': False,
            'quality': 'not_detected',
            'first_index': None,
            'excess_mask': excess,
        }

    if first_idx == 0:
        tmv = float(period[0])
        is_upper_limit = True
        quality = 'upper_limit'
    else:
        p0, p1 = period[first_idx - 1], period[first_idx]
        s0, s1 = spectrum_power[first_idx - 1], spectrum_power[first_idx]
        b0, b1 = bg_hi[first_idx - 1], bg_hi[first_idx]
        if s0 > 0.0 and s1 > 0.0 and b0 > 0.0 and b1 > 0.0 and p0 > 0.0 and p1 > 0.0:
            y0 = np.log(s0) - np.log(b0)
            y1 = np.log(s1) - np.log(b1)
            if np.isfinite(y0) and np.isfinite(y1) and y1 != y0:
                frac = np.clip(-y0 / (y1 - y0), 0.0, 1.0)
                tmv = float(np.exp(np.log(p0) + frac * (np.log(p1) - np.log(p0))))
            else:
                tmv = float(p1)
        else:
            tmv = float(p1)
        is_upper_limit = False
        quality = 'robust' if min_consecutive > 1 else 'marginal'

    return {
        'tmv': tmv,
        'is_upper_limit': is_upper_limit,
        'quality': quality,
        'first_index': int(first_idx),
        'excess_mask': excess,
    }


def plot_haar_scaleogram(ax, dt, mvt_res, max_dt=100.0):
    """Reproduce ``nrbutler/mvt``'s ``haar_power_mod`` scaleogram plot on ``ax``.

    Ports the ``doplot`` block of the upstream ``haar_power_mod`` function
    (see the reference ``test_haar_mod.png``) onto a caller-supplied Axes:
    the sqrt-transformed flux-variation points with error bars, the fitted
    noise-floor branch (flat) and signal branch (broken power law), the
    break-point marker, a family of dotted power-law guide lines through
    the peak point, and the below-threshold points drawn as their
    ``snr``-sigma upper limits. Operates on copies of the diagnostic
    arrays, so ``mvt_res`` is left untouched (safe to call more than
    once, e.g. before JSON serialisation).

    Args:
        ax: Matplotlib Axes to draw on.
        dt: Bin width in seconds (upstream's ``min_dt``).
        mvt_res: A result dict as returned by
            :meth:`~heapy.temp.mvt.MVT.calculate`.
        max_dt: Optional scaleogram plotting limit. The default
            ``100.0`` matches upstream's demonstration extent.
    """

    diag = mvt_res['diag']
    is_upper_limit = mvt_res['is_upper_limit']
    mvt_sec = mvt_res['mvt']
    mvt_err_sec = mvt_res['mvt_err_lo']

    ax.set_xlabel(r'$\Delta t$ (s)')
    ax.set_ylabel(r'Flux variation $\sigma_{X,\Delta t}$')

    legend_label = (
        r'$\Delta t_{\rm min}<$' + rf'{mvt_sec:.4g} s'
        if is_upper_limit
        else r'$\Delta t_{\rm min}=$' + rf'{mvt_sec:.4g} $\pm$ {mvt_err_sec:.4g} s'
    )

    if 'tau' not in diag or len(diag['tau']) == 0:
        ax.set_xlim(dt * 0.5, max(float(max_dt), dt * 2.0))
        ax.set_xscale('log')
        ax.legend(
            [Line2D([], [], linestyle='None')],
            [legend_label],
            loc='upper left',
            frameon=False,
            handlelength=0,
            handletextpad=0,
        )

        return

    tau = np.asarray(diag['tau'], dtype=float)
    dta = np.asarray(diag['dta'], dtype=float)
    dta1 = np.asarray(diag['dta1'], dtype=float)
    pspec = np.asarray(diag['pspec'], dtype=float).copy()
    dpspec = np.asarray(diag['dpspec'], dtype=float).copy()
    noise_mask = np.asarray(diag['noise_mask'], dtype=bool)
    signal_mask = np.asarray(diag['signal_mask'], dtype=bool)
    snr = diag['snr']

    min_dt = dt
    max_dt = float(max_dt)

    in_window = tau <= max_dt
    noise_plot = noise_mask & in_window
    signal_plot = signal_mask & in_window

    has_positive_y = False
    if 'ib1' in diag and signal_plot.sum() >= 2:
        mu0 = diag['mu0']
        slope = diag['slope']
        tmin_fit = diag['tmin_fit']

        pspec[signal_plot] = np.sqrt(np.clip(pspec[signal_plot], 0, None))
        dpspec[signal_plot] /= 2.0 * np.where(pspec[signal_plot] > 0, pspec[signal_plot], np.nan)

        noise_grid = np.array([min_dt / 2, tmin_fit])
        signal_grid = np.array([tmin_fit, max_dt * 2])
        ax.plot(noise_grid, noise_grid * np.exp(mu0 / 2.0), c=DARK_COLORS[1], alpha=0.8, lw=0.85)
        ax.plot(
            signal_grid,
            np.exp(0.5 * mu0 - (slope - 1) * np.log(tmin_fit) + slope * np.log(signal_grid)),
            c=DARK_COLORS[1],
            alpha=0.8,
            lw=0.85,
        )
        ax.errorbar(
            tau[signal_plot],
            pspec[signal_plot],
            yerr=dpspec[signal_plot],
            xerr=0.5 * (dta1 - dta)[signal_plot],
            fmt='o',
            color=DARK_COLORS[0],
            ecolor=DARK_COLORS[0],
            capsize=0,
            linestyle='None',
            markersize=1.8,
            mew=0,
            elinewidth=0.55,
        )
        if not is_upper_limit and tmin_fit <= max_dt:
            ax.plot(
                tmin_fit,
                tmin_fit * np.exp(mu0 / 2.0),
                marker='o',
                ms=3.8,
                mfc='none',
                mec=DARK_COLORS[6],
                mew=1.0,
                linestyle='None',
            )

        pspec_sig = pspec[signal_plot]
        finite_sig = np.isfinite(pspec_sig) & (pspec_sig > 0)
        if finite_sig.any():
            has_positive_y = True
            peak_idx = np.flatnonzero(finite_sig)[np.argmax(pspec_sig[finite_sig])]
            peak_tau, peak_sigma = tau[signal_plot][peak_idx], pspec_sig[peak_idx]
            guide_grid = np.array([min_dt / 2, max_dt * 2])
            for i in range(-10, 11):
                ax.plot(
                    guide_grid,
                    peak_sigma * guide_grid / peak_tau * 2.0**i,
                    c='0.55',
                    ls='--',
                    alpha=0.4,
                    lw=0.45,
                )

            ax.set_xlim(
                tau[signal_plot][finite_sig].min() / 4.0,
                tau[signal_plot][finite_sig].max() * 1.5,
            )
            ax.set_ylim(pspec_sig[finite_sig].min() / 2.0, pspec_sig[finite_sig].max() * 1.5)

        if noise_plot.sum() > 0:
            y_ul = np.sqrt(np.clip(pspec[noise_plot], 0, None) + snr * dpspec[noise_plot])
            if np.any(np.isfinite(y_ul) & (y_ul > 0)):
                has_positive_y = True
            ax.plot(
                tau[noise_plot],
                y_ul,
                marker='v',
                linestyle='None',
                color=DARK_COLORS[0],
                markersize=2.4,
                mew=0,
            )
    else:
        valid_mask = np.isfinite(pspec) & (pspec > 0) & in_window
        if valid_mask.any():
            has_positive_y = True
            ax.errorbar(
                tau[valid_mask],
                np.sqrt(pspec[valid_mask]),
                yerr=0.5 * dpspec[valid_mask] / np.sqrt(pspec[valid_mask]),
                fmt='o',
                color=DARK_COLORS[0],
                ecolor=DARK_COLORS[0],
                capsize=0,
                linestyle='None',
                markersize=1.8,
                mew=0,
                elinewidth=0.55,
            )

    ax.set_xscale('log')
    if has_positive_y:
        ax.set_yscale('log')
    ax.legend(
        [Line2D([], [], linestyle='None')],
        [legend_label],
        loc='upper left',
        frameon=False,
        handlelength=0,
        handletextpad=0,
    )


class BaseTempPlotter:
    """Shared base for two-panel temporal diagnostic plotters.

    Provides the common stacked-panel initialization helper, analysis-window
    shading, interactive display, and PDF saving/cleanup methods.

    Attributes:
        fig: Underlying matplotlib Figure.
        ax_top: Top-panel Axes (light curve).
        ax_bot: Bottom-panel Axes (analysis diagnostic).
    """

    @use_plt_rc
    def _init_stacked_panels(self, figsize):
        """Initialize the standard 2:3 stacked figure layout."""

        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(5, 1, hspace=0.95)
        self.ax_top = self.fig.add_subplot(gs[0:2, 0])
        self.ax_bot = self.fig.add_subplot(gs[2:5, 0])
        apply_axes_ticks(self.ax_top)
        apply_axes_ticks(self.ax_bot)

    @use_plt_rc
    def plot_analysis_window(self, analysis_window):
        """Mark the light-curve interval used for the temporal calculation.

        Args:
            analysis_window: Window dictionary returned by
                :func:`~heapy.temp.temp_util.resolve_analysis_window`.
        """

        if analysis_window['twin'] is not None:
            self.ax_top.axvspan(
                analysis_window['t1'],
                analysis_window['t2'],
                color=LIGHT_COLORS[2],
                alpha=0.22,
                lw=0,
            )

    @use_plt_rc
    def show(self):
        """Display the figure interactively."""

        plt.show()

    @use_plt_rc
    def save(self, filename, dpi=500):
        """Save the figure to ``filename`` and close it.

        Args:
            filename: Output file path; format inferred from extension.
            dpi: Resolution in dots per inch.
        """

        self.fig.savefig(filename, bbox_inches='tight', pad_inches=0.1, dpi=dpi)
        plt.close(self.fig)


class TxxPlotter(BaseTempPlotter):
    """Composable two-panel diagnostic figure for Txx duration analysis.

    Top panel (:attr:`ax_top`): primary light-curve trace with optional
    background overlay and vertical Txx start/stop markers. Bottom
    panel (:attr:`ax_bot`): cumulative net counts -- the full series in
    gray and the analysis-window slice in charcoal -- with horizontal CSF
    level lines and the same Txx vertical markers overlaid. Compose by
    calling :meth:`plot_curve`, :meth:`plot_ccts`, and :meth:`plot_txx`
    in any order, then :meth:`save` or :meth:`show`. Mirrors the
    :class:`~heapy.auto.signal_util.SignalPlotter` API style.

    Attributes:
        fig: Underlying matplotlib Figure.
        ax_top: Top-panel Axes (light curve + background).
        ax_bot: Bottom-panel Axes (cumulative counts).
    """

    @use_plt_rc
    def __init__(self, figsize=(3.5, 4.0)):
        """Create an empty two-panel figure with shared x-axis.

        Args:
            figsize: Width and height of the figure in inches.
        """

        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(2, 1, wspace=0, hspace=0)
        self.ax_top = self.fig.add_subplot(gs[:1, 0])
        self.ax_bot = self.fig.add_subplot(gs[1:, 0], sharex=self.ax_top)
        apply_axes_ticks(self.ax_top, labelbottom=False)
        apply_axes_ticks(self.ax_bot, labelbottom=True)
        self.ax_top.set_ylabel('Rate (cts/s)')
        self.ax_bot.set_xlabel('Time (s)')
        self.ax_bot.set_ylabel('Accumulated counts')

        self._gaps = None
        self._bin_lbins = None
        self._bin_rbins = None

    def set_gaps(self, gap_int, lbins, rbins):
        """Register missing-data intervals to mask in :meth:`plot_ccts`.

        Cumulative counts at gap-bin positions are replaced with
        ``NaN`` so the curve renders as a break rather than a spurious
        plateau (gap-bin ``ncts`` is treated as zero contribution by
        ``np.nancumsum`` in the caller, leaving the running total
        finite at those positions until this mask is applied).

        Args:
            gap_int: List of ``[low, high]`` intervals; empty or
                falsy disables masking.
            lbins: Per-bin left edges aligned with the ``ccts`` array
                later passed to :meth:`plot_ccts`.
            rbins: Per-bin right edges (same length as ``lbins``).
        """

        self._gaps = gap_int
        self._bin_lbins = lbins
        self._bin_rbins = rbins

    @use_plt_rc
    def plot_curve(self, time, primary, bak=None):
        """Draw the primary light curve and optional background on the top panel.

        Args:
            time: Per-bin time grid.
            primary: Primary rate (or net rate) array plotted as the light
                curve.
            bak: Optional background rate overlay. ``None`` skips the
                background line (used by gg-flavoured Txx where the input
                is already net).
        """

        self.ax_top.plot(time, primary, color='0.15', lw=0.7, label='Light curve')
        if bak is not None:
            self.ax_top.plot(time, bak, color=DARK_COLORS[1], lw=0.75, label='Background')
        self.ax_top.set_xlim([time[0], time[-1]])
        apply_plt_legend(self.ax_top)

    @use_plt_rc
    def plot_ccts(self, time, ccts, tindex):
        """Draw cumulative counts on the bottom panel.

        Full ``ccts`` is rendered in gray; the analysis-window slice
        ``ccts[tindex]`` is overlaid in charcoal. When :meth:`set_gaps`
        has been called, gap-bin positions are masked to ``NaN`` so
        matplotlib breaks the line there.

        Args:
            time: Per-bin time grid aligned with ``ccts``.
            ccts: Cumulative net count array.
            tindex: Integer index array selecting the analysis window.
        """

        ccts = np.asarray(ccts, dtype=float).copy()
        if self._gaps:
            idx = indices_in_intervals(self._bin_lbins, self._bin_rbins, self._gaps)
            ccts[idx] = np.nan
        self.ax_bot.plot(time, ccts, color='0.65', lw=0.7)
        self.ax_bot.plot(time[tindex], ccts[tindex], color='0.15', lw=0.75)

    @use_plt_rc
    def plot_txx(self, txx1, txx2, csf, csf1, csf2):
        """Overlay Txx vertical markers and CSF horizontal lines.

        Args:
            txx1: Pulse start times (one per pulse); drawn as dashed
                teal vertical lines on both panels.
            txx2: Pulse stop times (one per pulse); drawn the same way.
            csf: Background CSF levels (one per quiescent segment);
                drawn as solid orange horizontal lines on the bottom
                panel.
            csf1: Lower CSF thresholds (one per pulse); drawn as dashed
                orange horizontal lines on the bottom panel.
            csf2: Upper CSF thresholds; drawn the same way as ``csf1``.
        """

        for t1, t2 in zip(txx1, txx2, strict=False):
            self.ax_top.axvline(t1, color=DARK_COLORS[2], lw=0.7, ls='--')
            self.ax_top.axvline(t2, color=DARK_COLORS[2], lw=0.7, ls='--')
            self.ax_bot.axvline(t1, color=DARK_COLORS[2], lw=0.7, ls='--')
            self.ax_bot.axvline(t2, color=DARK_COLORS[2], lw=0.7, ls='--')
        for csf_level in csf:
            self.ax_bot.axhline(csf_level, color=DARK_COLORS[3], lw=0.7)
        for c1, c2 in zip(csf1, csf2, strict=False):
            self.ax_bot.axhline(c1, color=DARK_COLORS[3], lw=0.7, ls='--')
            self.ax_bot.axhline(c2, color=DARK_COLORS[3], lw=0.7, ls='--')


class LagPlotter(BaseTempPlotter):
    """Composable two-panel diagnostic figure for Lag cross-correlation analysis.

    Top panel (:attr:`ax_top`): the ``x`` and ``y`` net-count light
    curves overlaid. Bottom panel (:attr:`ax_bot`): the CCF as a
    function of time delay, restricted to the fit/search window, with
    the fitted (interpolated) peak profile overlaid when available.
    Compose by calling :meth:`plot_curves` and :meth:`plot_ccf` in any
    order, then :meth:`save` or :meth:`show`. Mirrors the
    :class:`TxxPlotter` API style.

    Attributes:
        fig: Underlying matplotlib Figure.
        ax_top: Top-panel Axes (x/y light curves).
        ax_bot: Bottom-panel Axes (CCF vs. time delay).
    """

    @use_plt_rc
    def __init__(self, figsize=(3.5, 4.4)):
        """Create an empty two-panel figure.

        Args:
            figsize: Width and height of the figure in inches.
        """

        self._init_stacked_panels(figsize)
        self.ax_top.set_xlabel('Time (s)')
        self.ax_top.set_ylabel('Counts')
        self.ax_bot.set_xlabel('Time delay (s)')
        self.ax_bot.set_ylabel('CCF value')

    @use_plt_rc
    def plot_curves(self, time, xncts, yncts):
        """Draw the ``x`` and ``y`` light curves on the top panel.

        Args:
            time: Per-bin time grid, shared by ``xncts`` and ``yncts``.
            xncts: Reference (high-energy) channel net counts.
            yncts: Comparison (low-energy) channel net counts.
        """

        self.ax_top.plot(time, xncts, color=DARK_COLORS[0], lw=0.7, label='x')
        self.ax_top.plot(time, yncts, color=DARK_COLORS[1], lw=0.7, label='y')
        self.ax_top.set_xlim([time[0], time[-1]])
        apply_plt_legend(self.ax_top)

    @use_plt_rc
    def plot_ccf(self, taus, ccf, nidx, itp_taus=None, itp_ccfs=None, lag=None):
        """Draw the CCF and its fitted peak profile on the bottom panel.

        Args:
            taus: Full time-delay grid.
            ccf: CCF values aligned with ``taus`` (the observed, i.e.
                unperturbed, realisation).
            nidx: Integer index array selecting the fit/search window
                plotted as ``+`` markers.
            itp_taus: Interpolated time-delay grid for the fitted peak
                profile overlay, or ``None`` to skip it (e.g. the
                ``'argmax'`` method has no continuous fit).
            itp_ccfs: Fitted CCF values aligned with ``itp_taus``.
            lag: Optional ``[lag_value, lag_lower_error, lag_upper_error]``
                used to mark the measured lag and shade its 1-sigma interval.
        """

        if lag is not None:
            lag_value, lag_le, lag_he = lag
            self.ax_bot.axvspan(
                lag_value - lag_le,
                lag_value + lag_he,
                color=LIGHT_COLORS[0],
                alpha=0.22,
                lw=0,
            )
            self.ax_bot.axvline(lag_value, c=DARK_COLORS[0], lw=0.75)

        self.ax_bot.scatter(
            taus[nidx], ccf[nidx], marker='+', color='0.15', s=8, linewidths=0.45, alpha=1.0
        )
        if itp_taus is not None:
            self.ax_bot.plot(itp_taus, itp_ccfs, c=DARK_COLORS[1], lw=0.8, alpha=1.0)


class MvtPlotter(BaseTempPlotter):
    """Composable two-panel diagnostic figure for Haar MVT analysis.

    Top panel (:attr:`ax_top`): the light curve with the fitted MVT
    marked. Bottom panel (:attr:`ax_bot`): the Haar scaleogram,
    reproducing ``nrbutler/mvt``'s ``haar_power_mod`` ``doplot`` figure
    (see :func:`plot_haar_scaleogram`). Compose by calling
    :meth:`plot_curve` and :meth:`plot_scaleogram` in any order, then
    :meth:`save` or :meth:`show`. Mirrors the :class:`TxxPlotter` API
    style.

    Attributes:
        fig: Underlying matplotlib Figure.
        ax_top: Top-panel Axes (light curve).
        ax_bot: Bottom-panel Axes (Haar scaleogram).
    """

    @use_plt_rc
    def __init__(self, figsize=(3.5, 4.4)):
        """Create an empty two-panel figure.

        Args:
            figsize: Width and height of the figure in inches.
        """

        self._init_stacked_panels(figsize)
        self.ax_top.set_xlabel('Time (s)')
        self.ax_top.set_ylabel('Rate (cts/s)')

    @use_plt_rc
    def plot_curve(self, time, rate):
        """Draw the light curve on the top panel.

        Args:
            time: Per-bin time grid.
            rate: Background-subtracted count rate aligned with ``time``.
        """

        self.ax_top.plot(time, rate, color='0.15', lw=0.7)
        self.ax_top.set_xlim([time[0], time[-1]])

    @use_plt_rc
    def plot_scaleogram(self, dt, mvt_res, max_dt=100.0):
        """Draw the Haar scaleogram on the bottom panel; see :func:`plot_haar_scaleogram`.

        Args:
            dt: Bin width in seconds.
            mvt_res: A result dict as returned by
                :meth:`~heapy.temp.mvt.MVT.calculate`.
            max_dt: Optional scaleogram plotting limit; defaults to
                upstream's fixed demonstration extent.
        """

        plot_haar_scaleogram(self.ax_bot, dt, mvt_res, max_dt=max_dt)


class CwtPlotter(BaseTempPlotter):
    """Composable two-panel diagnostic figure for CWT spectrum analysis.

    Top panel (:attr:`ax_top`): the background-subtracted light curve.
    Bottom panel (:attr:`ax_bot`): the scale-corrected global CWT spectrum
    with an optional Monte Carlo null-spectrum envelope and selected
    ``t_mv`` marker. Compose by calling :meth:`plot_curve` and
    :meth:`plot_spectrum`, then :meth:`save` or :meth:`show`.

    Attributes:
        fig: Underlying matplotlib Figure.
        ax_top: Top-panel Axes (net-count light curve).
        ax_bot: Bottom-panel Axes (CWT global spectrum).
    """

    @use_plt_rc
    def __init__(self, figsize=(3.5, 4.4)):
        """Create an empty two-panel CWT diagnostic figure.

        Args:
            figsize: Width and height of the figure in inches.
        """

        self._init_stacked_panels(figsize)
        self.ax_top.set_xlabel('Time (s)')
        self.ax_top.set_ylabel('Net counts')

    @use_plt_rc
    def plot_curve(self, time, ncts):
        """Draw the background-subtracted count light curve.

        Args:
            time: Per-bin time grid.
            ncts: Background-subtracted net counts aligned with ``time``.
        """

        self.ax_top.plot(time, ncts, color='0.15', lw=0.7)
        self.ax_top.set_xlim([time[0], time[-1]])

    @use_plt_rc
    def plot_spectrum(self, tmv_res):
        """Draw the CWT global spectrum and null envelope.

        Args:
            tmv_res: Result dict from :meth:`~heapy.temp.cwt.CWT.calculate`.
        """

        spectrum = tmv_res['spectrum']
        period = np.asarray(spectrum['period'], dtype=float)
        power = np.asarray(spectrum['spectrum_power'], dtype=float)

        self.ax_bot.plot(period, power, 'o', color=DARK_COLORS[0], ms=2.0, mew=0, label='Observed')

        diag = tmv_res['diag']
        bg_median = np.asarray(diag['bg_median'], dtype=float)
        bg_lower = np.asarray(diag['bg_lower'], dtype=float)
        bg_upper = np.asarray(diag['bg_upper'], dtype=float)
        self.ax_bot.fill_between(
            period, bg_lower, bg_upper, facecolor=LIGHT_COLORS[0], edgecolor='none', alpha=0.25
        )
        self.ax_bot.plot(period, bg_median, color='0.25', ls='--', lw=0.7, label='Null median')

        tmv = tmv_res['tmv']
        if np.isfinite(tmv):
            self.ax_bot.axvline(tmv, color=DARK_COLORS[1], lw=0.8)
            label = (
                r'$t_{\rm mv}<$' + rf'{tmv:.4g} s'
                if tmv_res['is_upper_limit']
                else r'$t_{\rm mv}=$' + rf'{tmv:.4g} s'
            )
            self.ax_bot.legend(
                [Line2D([], [], color=DARK_COLORS[1], lw=0.8)],
                [label],
                loc='lower left',
                frameon=False,
            )
        else:
            apply_plt_legend(self.ax_bot)

        self.ax_bot.set_xlabel(r'$\delta t$ (s)')
        self.ax_bot.set_ylabel('Power')
        self.ax_bot.set_xscale('log')
        self.ax_bot.set_yscale('log')
