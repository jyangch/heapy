"""Shared internal helpers for the data-reduction pipelines in ``heapy.pipe``.

Centralises range validation, HEASOFT subprocess execution, MET-scaled ULP
tolerances, adaptive spectral-slice formatting and validation, rebinning
time-range parsing, temporary light-curve result records, and dual-backend
figure layout/output helpers consumed across :mod:`heapy.pipe.event`,
:mod:`heapy.pipe.image`, and :mod:`heapy.pipe.batpipe`.
"""

from dataclasses import dataclass, fields
import math
import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go

from ..util.plot import (
    DARK_COLORS,
    LIGHT_COLORS,
    apply_axes_ticks,
    apply_plotly_layout,
    apply_plt_legend,
    check_ploter,
    plt_rc_context,
)
from ..util.tools import json_dump, validate_scalar


def parse_range(name, bounds, *, allow_none=False, strict=True, preserve_int=False):
    """Validate and normalize a 2-element ``[low, high]`` numeric range.

    Args:
        name: Parameter name used in error messages.
        bounds: Two-element ``(low, high)`` list or tuple, or ``None`` when
            ``allow_none=True``.
        allow_none: Whether ``None`` is accepted and returned as-is.
        strict: When ``True``, requires ``low < high``; otherwise requires
            ``low <= high``.
        preserve_int: When ``True``, integer endpoints are returned as Python
            ``int`` rather than coerced to ``float``.

    Returns:
        ``[low, high]`` (``float`` or ``int``), or ``None`` when
        ``bounds is None`` and ``allow_none=True``.

    Raises:
        ValueError: If ``bounds`` is malformed, contains non-finite values,
            or violates the ordering constraint.
    """

    if allow_none and bounds is None:
        return None

    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        suffix = ', or None' if allow_none else ''
        raise ValueError(f'{name} is expected to be a 2-element list, tuple{suffix}')

    low = validate_scalar(f'{name}[0]', bounds[0], float)
    high = validate_scalar(f'{name}[1]', bounds[1], float)
    if strict and low >= high:
        raise ValueError(f'{name} must contain finite numbers satisfying low < high')
    if not strict and low > high:
        raise ValueError(f'{name} must contain finite numbers satisfying low <= high')

    if preserve_int:
        low = int(bounds[0]) if isinstance(bounds[0], (int, np.integer)) else low
        high = int(bounds[1]) if isinstance(bounds[1], (int, np.integer)) else high

    return [low, high]


def validate_required_paths(**paths):
    """Raise ``ValueError`` if any required file path argument is ``None``."""

    for name, path in paths.items():
        if path is None:
            raise ValueError(f'{name} is required and cannot be None')


def build_headas_env():
    """Return a subprocess environment copy with ``HEADASNOQUERY=1`` set."""

    env = os.environ.copy()
    env['HEADASNOQUERY'] = '1'

    return env


def run_headas_command(commands, *, input_text=None, cwd=None):
    """Run a HEASOFT executable or interactive session and verify exit status.

    Args:
        commands: Executable name string or argument sequence passed to
            ``subprocess.Popen``.
        input_text: Optional standard-input script passed to ``communicate``.
        cwd: Optional working directory for the subprocess.

    Returns:
        Tuple ``(stdout, stderr)`` decoded as text.

    Raises:
        RuntimeError: If the subprocess exits with a non-zero return code.
    """

    process = subprocess.Popen(
        commands,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=build_headas_env(),
        cwd=cwd,
    )

    stdout, stderr = process.communicate(input=input_text)
    if process.returncode != 0:
        cmd_name = commands[0] if isinstance(commands, (list, tuple)) and commands else commands
        detail = (stderr or stdout).strip()
        raise RuntimeError(f'{cmd_name} failed with exit code {process.returncode}: {detail}')

    return stdout, stderr


def calc_met_ulp_tol(timezero):
    """Return a MET-scaled floating-point boundary tolerance (16 ULPs)."""

    return float(16.0 * np.spacing(max(abs(float(timezero)), 1.0)))


def format_slice_names(lslices, rslices):
    """Format spectral slice bounds into unique ``m/p/d`` filename stems.

    Uses ``+.2f`` precision by default (matching historical filenames) and
    increases decimal precision automatically when sub-10 ms slices would
    otherwise collide.
    """

    names = []
    for prec in (2, 3, 4, 6, 9):
        names = [
            '_'.join(
                [
                    f'{left:+.{prec}f}'.replace('-', 'm').replace('.', 'd').replace('+', 'p'),
                    f'{right:+.{prec}f}'.replace('-', 'm').replace('.', 'd').replace('+', 'p'),
                ]
            )
            for left, right in zip(lslices, rslices, strict=False)
        ]

        if len(set(names)) == len(names):
            return names

    return names


def validate_spec_slices(spec_slices, *, window=None):
    """Validate spectral ``[left, right]`` slice pairs and return float arrays.

    Args:
        spec_slices: Non-empty sequence of finite ``[left, right]`` pairs
            satisfying ``left < right``.
        window: Optional ``[t_lo, t_hi]`` bounds that every slice must fall
            within (used to enforce ``spec_t1t2`` containment).

    Returns:
        Tuple ``(lslices, rslices)`` of 1-D float arrays.

    Raises:
        ValueError: If ``spec_slices`` is empty, malformed, non-finite,
            contains ``left >= right``, or falls outside ``window``.
    """

    if not isinstance(spec_slices, (list, tuple, np.ndarray)) or len(spec_slices) == 0:
        raise ValueError('spec_slices must be a non-empty list of [left, right] pairs')

    lslices = []
    rslices = []
    for pair in spec_slices:
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError('each spectral slice must be a 2-element [left, right] sequence')
        left_f = validate_scalar('spec_slices', pair[0], float)
        right_f = validate_scalar('spec_slices', pair[1], float)
        if left_f >= right_f:
            raise ValueError(f'every spectral slice must satisfy left < right, got {pair!r}')
        lslices.append(left_f)
        rslices.append(right_f)

    left_arr = np.asarray(lslices, dtype=float)
    right_arr = np.asarray(rslices, dtype=float)

    if window is not None:
        t_lo, t_hi = float(window[0]), float(window[1])
        if np.any(left_arr < t_lo) or np.any(right_arr > t_hi):
            raise ValueError(f'all spectral slices must fall inside spec_t1t2 [{t_lo}, {t_hi}]')

    return left_arr, right_arr


def normalize_rebin_tranges(tranges, *, default_span=None):
    """Parse ``None``, a single ``[t1, t2]``, or a list of ``[t1, t2]`` ranges.

    Args:
        tranges: Time-range specification or ``None``.
        default_span: Fallback ``[t1, t2]`` pair used when ``tranges`` is
            ``None``. When both are ``None``, returns ``None``.

    Returns:
        List of ``[float(t1), float(t2)]`` intervals, or ``None``.

    Raises:
        ValueError: If ``tranges`` is malformed or any interval violates
            ``t1 < t2``.
    """

    if tranges is None:
        if default_span is None:
            return None
        return [[float(default_span[0]), float(default_span[1])]]

    if not isinstance(tranges, (list, tuple)) or len(tranges) == 0:
        raise ValueError('tranges is expected to be a non-empty list of [t1, t2] ranges')

    raw_pairs = [tranges] if not isinstance(tranges[0], (list, tuple)) else tranges
    parsed = [parse_range('tranges', pair) for pair in raw_pairs]

    return parsed


def validate_bin_edges_2d(name, arr):
    """Validate a non-empty ``(N, 2)`` finite bin-edge array with ``right > left``.

    Args:
        name: Field name used in error messages.
        arr: Candidate ``np.ndarray`` of shape ``(N, 2)``.

    Returns:
        Number of bins ``N``.

    Raises:
        ValueError: If ``arr`` is not a non-empty finite ``(N, 2)`` array
            with strictly positive bin widths.
    """

    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 2:
        raise ValueError(f'{name} must be a non-empty (N, 2) ndarray')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must contain only finite bin edges')
    if not np.all(arr[:, 1] > arr[:, 0]):
        raise ValueError(f'{name} must satisfy right > left for every bin')

    return int(arr.shape[0])


def validate_curve_array(
    name,
    arr,
    expected_shape,
    *,
    allow_nan=False,
    non_negative=False,
    positive=False,
):
    """Validate shape, finiteness, and sign constraints on a curve result array.

    Args:
        name: Field name used in error messages.
        arr: Candidate ``np.ndarray``.
        expected_shape: Required array shape tuple.
        allow_nan: When ``True``, ``NaN`` entries are permitted (e.g. BAT gap
            bins) while ``+/-inf`` is still rejected.
        non_negative: When ``True``, every finite entry must be ``>= 0``.
        positive: When ``True``, every finite entry must be ``> 0``.

    Raises:
        ValueError: If ``arr`` violates any structural or numeric constraint.
    """

    if not isinstance(arr, np.ndarray) or arr.shape != expected_shape:
        raise ValueError(f'{name} must be an ndarray with shape {expected_shape}')

    if allow_nan:
        if np.any(np.isinf(arr)):
            raise ValueError(f'{name} must not contain infinite values')
        checked = arr[np.isfinite(arr)]
    else:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f'{name} must contain only finite values')
        checked = arr

    if positive and checked.size > 0 and not np.all(checked > 0.0):
        raise ValueError(f'{name} must be strictly positive')
    if non_negative and checked.size > 0 and not np.all(checked >= 0.0):
        raise ValueError(f'{name} must be non-negative')


def build_rebin_grid(rebin_list):
    """Derive rebinned bin centers, widths, half-widths, and flat step times.

    Args:
        rebin_list: Array of shape ``(N, 2)`` containing ``[left, right]``
            rebinned bin edges.

    Returns:
        Tuple ``(retime, rebinsize, retime_err, retime_step)``.
    """

    retime = np.mean(rebin_list, axis=1)
    rebinsize = rebin_list[:, 1] - rebin_list[:, 0]
    retime_err = rebinsize / 2
    retime_step = rebin_list.flatten()

    return retime, rebinsize, retime_err, retime_step


@dataclass(frozen=True, eq=False, kw_only=True)
class RebinCurveResult:
    """Validated temporary record for the 10 shared rebinned curve fields.

    Used by ``batPipe.extract_rebin_curve`` directly and subclassed by
    :class:`ExposureRebinCurveResult` for ``Event`` and ``Image``.
    """

    lc_rebin_list: np.ndarray
    lc_net_rects: np.ndarray
    lc_net_rects_err: np.ndarray
    lc_retime: np.ndarray
    lc_rebinsize: np.ndarray
    lc_retime_err: np.ndarray
    lc_net_rerate: np.ndarray
    lc_net_rerate_err: np.ndarray
    lc_retime_step: np.ndarray
    lc_net_rerate_step: np.ndarray

    def __post_init__(self):

        n_bins = validate_bin_edges_2d('lc_rebin_list', self.lc_rebin_list)
        shape_1d = (n_bins,)
        shape_step = (2 * n_bins,)

        validate_curve_array('lc_net_rects', self.lc_net_rects, shape_1d)
        validate_curve_array('lc_net_rects_err', self.lc_net_rects_err, shape_1d, non_negative=True)
        validate_curve_array('lc_retime', self.lc_retime, shape_1d)
        validate_curve_array('lc_rebinsize', self.lc_rebinsize, shape_1d, positive=True)
        validate_curve_array('lc_retime_err', self.lc_retime_err, shape_1d, positive=True)
        validate_curve_array('lc_net_rerate', self.lc_net_rerate, shape_1d)
        validate_curve_array(
            'lc_net_rerate_err', self.lc_net_rerate_err, shape_1d, non_negative=True
        )
        validate_curve_array('lc_retime_step', self.lc_retime_step, shape_step)
        validate_curve_array('lc_net_rerate_step', self.lc_net_rerate_step, shape_step)


@dataclass(frozen=True, eq=False, kw_only=True)
class ExposureRebinCurveResult(RebinCurveResult):
    """Validated temporary record for the 15 Event/Image rebinned curve fields."""

    lc_reexps: np.ndarray
    lc_src_rects: np.ndarray
    lc_src_rects_err: np.ndarray
    lc_bkg_rebcts: np.ndarray
    lc_bkg_rebcts_err: np.ndarray

    def __post_init__(self):

        super().__post_init__()
        shape_1d = (self.lc_rebin_list.shape[0],)

        validate_curve_array('lc_reexps', self.lc_reexps, shape_1d, positive=True)
        validate_curve_array('lc_src_rects', self.lc_src_rects, shape_1d)
        validate_curve_array('lc_src_rects_err', self.lc_src_rects_err, shape_1d, non_negative=True)
        validate_curve_array('lc_bkg_rebcts', self.lc_bkg_rebcts, shape_1d)
        validate_curve_array(
            'lc_bkg_rebcts_err', self.lc_bkg_rebcts_err, shape_1d, non_negative=True
        )


def clear_curve_result(obj, result_type):
    """Remove all instance attributes declared by a curve result dataclass.

    Args:
        obj: Pipeline instance whose result attributes should be removed.
        result_type: Dataclass type defining the result field names.
    """

    for field in fields(result_type):
        vars(obj).pop(field.name, None)


def _find_rebin_gap_mask(rebin_list):
    """Return a boolean mask marking bins preceded by an unobserved gap."""

    edges = np.asarray(rebin_list, dtype=float)
    n_bins = len(edges)

    if n_bins <= 1:
        return np.zeros(n_bins, dtype=bool)

    left = edges[1:, 0]
    prev_right = edges[:-1, 1]
    scale = np.maximum(np.maximum(np.abs(prev_right), np.abs(left)), 1.0)
    widths = np.maximum(edges[1:, 1] - edges[1:, 0], edges[:-1, 1] - edges[:-1, 0])
    tol = np.maximum(16.0 * np.spacing(scale), 1e-6 * np.maximum(widths, 0.0))

    has_gap = np.zeros(n_bins, dtype=bool)
    has_gap[1:] = (left - prev_right) > tol

    return has_gap


def build_rebin_step_xy(rebin_list, rates, *, log_x=False):
    """Build step-histogram ``(x, y)`` arrays with ``NaN`` breaks across gaps.

    Prevents Plotly and Matplotlib from drawing false diagonal connectors
    across unobserved intervals when rebinning spans multiple disjoint
    ``tranges``. When ``log_x`` is ``True``, any bin straddling ``x <= 0``
    with a positive right edge has only its plotted left edge clamped to a
    positive fraction of its center/right edge, matching log error-bar
    clamping without mutating the caller's bin edges.

    Args:
        rebin_list: Array of shape ``(N, 2)`` containing ``[left, right]``
            bin edges.
        rates: 1-D array of length ``N`` holding per-bin rates.
        log_x: When ``True``, clamp non-positive left edges on bins with
            positive right edges so the first positive step stays visible on
            a log x-axis.

    Returns:
        Tuple ``(x_step, y_step)`` of 1-D float arrays ready for plotting.
    """

    edges = np.asarray(rebin_list, dtype=float)
    rate_arr = np.asarray(rates, dtype=float)
    has_gap = _find_rebin_gap_mask(edges)

    xs = []
    ys = []
    for i in range(len(edges)):
        left, right = float(edges[i, 0]), float(edges[i, 1])
        if has_gap[i] and xs:
            xs.append(np.nan)
            ys.append(np.nan)
        if log_x:
            if right <= 0.0:
                if xs and not math.isnan(xs[-1]):
                    xs.append(np.nan)
                    ys.append(np.nan)
                continue
            if left <= 0.0:
                center = 0.5 * (left + right)
                left = min(0.5 * center, 0.5 * right) if center > 0.0 else 0.5 * right
        xs.extend((left, right))
        ys.extend((rate_arr[i], rate_arr[i]))

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def build_rebin_line_xy(rebin_list, times, rates, rates_err):
    """Build line-plot ``(x, y, y_err)`` arrays with ``NaN`` breaks across gaps.

    Args:
        rebin_list: Array of shape ``(N, 2)`` containing ``[left, right]``
            bin edges.
        times: 1-D array of length ``N`` holding bin centers.
        rates: 1-D array of length ``N`` holding per-bin rates.
        rates_err: 1-D array of length ``N`` holding per-bin rate errors.

    Returns:
        Tuple ``(x_line, y_line, y_err_line)`` of 1-D float arrays ready for
        Plotly ``lines+markers`` traces.
    """

    time_arr = np.asarray(times, dtype=float)
    rate_arr = np.asarray(rates, dtype=float)
    err_arr = np.asarray(rates_err, dtype=float)
    has_gap = _find_rebin_gap_mask(rebin_list)

    xs = []
    ys = []
    yerrs = []
    for i in range(len(time_arr)):
        if has_gap[i]:
            xs.append(np.nan)
            ys.append(np.nan)
            yerrs.append(np.nan)
        xs.append(time_arr[i])
        ys.append(rate_arr[i])
        yerrs.append(err_arr[i])

    return (
        np.asarray(xs, dtype=float),
        np.asarray(ys, dtype=float),
        np.asarray(yerrs, dtype=float),
    )


def _sanitize_json_data(obj):
    """Return a strict-JSON copy of ``obj`` with non-finite floats as ``None``."""

    if isinstance(obj, dict):
        return {key: _sanitize_json_data(item) for key, item in obj.items()}
    if isinstance(obj, np.ndarray):
        return _sanitize_json_data(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_data(item) for item in obj]
    if isinstance(obj, (float, np.floating)):
        float_val = float(obj)

        return None if not math.isfinite(float_val) else float_val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)

    return obj


def save_pipe_fig(fig, fig_data, ploter, *, save_stem=None, show=False):
    """Persist and/or display a pipeline figure alongside its raw JSON data.

    Mirrors ``bayspec.util.plot.Figure.save``: writes ``<save_stem>.json``
    (strict JSON with non-finite floats converted to ``null``) whenever
    ``fig_data`` is provided, plus ``<save_stem>.html`` for Plotly or
    ``<save_stem>.pdf`` for Matplotlib. Always persists files before
    calling ``show()``, and always closes Matplotlib figures before
    returning.

    Args:
        fig: Plotly or Matplotlib figure object.
        fig_data: Serializable dictionary of plotted arrays, or ``None``.
        ploter: Validated backend name (``'plotly'`` or ``'matplotlib'``).
        save_stem: Output path without extension, or ``None`` to skip saving.
        show: When ``True``, display the figure interactively.
    """

    check_ploter(ploter)

    if ploter == 'plotly':
        if save_stem is not None:
            os.makedirs(os.path.dirname(save_stem) or '.', exist_ok=True)
            if fig_data is not None:
                json_dump(_sanitize_json_data(fig_data), f'{save_stem}.json')
            fig.write_html(f'{save_stem}.html', include_plotlyjs='cdn')
        if show:
            fig.show()
    else:
        try:
            with plt_rc_context():
                if save_stem is not None:
                    os.makedirs(os.path.dirname(save_stem) or '.', exist_ok=True)
                    if fig_data is not None:
                        json_dump(_sanitize_json_data(fig_data), f'{save_stem}.json')
                    fig.savefig(f'{save_stem}.pdf', bbox_inches='tight', pad_inches=0.1, dpi=500)
                if show:
                    plt.show()
        finally:
            plt.close(fig)


def _clamp_log_x_err(x_arr, x_err_arr):
    """Return asymmetric ``(x_le, x_he)`` error bars safe for a log x-axis."""

    left = x_arr - x_err_arr
    safe_left = np.where((left <= 0.0) & (x_arr > 0.0), 0.5 * x_arr, left)

    return x_arr - safe_left, x_err_arr


def _prepare_series_xy(spec, loglog):
    """Prepare plotting arrays for one series across both backends.

    When ``loglog`` is ``True``, points with non-finite or non-positive
    coordinates are masked to ``NaN`` for line traces (preserving gap
    breaks identically in Plotly and Matplotlib) and filtered out for
    marker-only traces (with log-safe lower x error clamping).

    Args:
        spec: Series specification dictionary.
        loglog: Whether both axes use logarithmic scaling.

    Returns:
        Tuple ``(x_plot, y_plot, x_err_plot, y_err_plot, has_positive)``
        where ``x_err_plot`` is either ``None``, a 1-D symmetric array, or
        a ``(x_le, x_he)`` asymmetric pair.
    """

    mode = spec.get('mode', 'lines')
    x_arr = np.asarray(spec['x'], dtype=float)
    y_arr = np.asarray(spec['y'], dtype=float)
    x_err = spec.get('x_err')
    y_err = spec.get('y_err')
    xe_arr = None if x_err is None else np.asarray(x_err, dtype=float)
    ye_arr = None if y_err is None else np.asarray(y_err, dtype=float)

    if not loglog:
        has_pos = bool(
            np.any(np.isfinite(x_arr) & (x_arr > 0.0) & np.isfinite(y_arr) & (y_arr > 0.0))
        )

        return x_arr, y_arr, xe_arr, ye_arr, has_pos

    valid = np.isfinite(x_arr) & (x_arr > 0.0) & np.isfinite(y_arr) & (y_arr > 0.0)
    has_pos = bool(np.any(valid))

    if mode == 'markers':
        x_plot = x_arr[valid]
        y_plot = y_arr[valid]
        xe_plot = None if xe_arr is None else _clamp_log_x_err(x_plot, xe_arr[valid])
        ye_plot = None if ye_arr is None else ye_arr[valid]

        return x_plot, y_plot, xe_plot, ye_plot, has_pos

    x_plot = np.where(valid, x_arr, np.nan)
    y_plot = np.where(valid, y_arr, np.nan)
    xe_plot = None if xe_arr is None else np.where(valid, xe_arr, np.nan)
    ye_plot = None if ye_arr is None else np.where(valid, ye_arr, np.nan)

    return x_plot, y_plot, xe_plot, ye_plot, has_pos


def plot_pipe_curves(
    series,
    x_title,
    y_title,
    *,
    ploter='plotly',
    x_range=None,
    loglog=False,
    height=600,
    width=800,
    figsize=(3.5, 3.0),
    save_stem=None,
    show=False,
    fig_data=None,
):
    """Render one or more pipeline 1-D series via Plotly or Matplotlib.

    Each entry in ``series`` is a dictionary supporting ``'x'``, ``'y'``,
    ``'name'``, optional ``'x_err'``/``'y_err'``, ``'mode'``
    (``'lines'``, ``'markers'``, or ``'lines+markers'``), ``'color'``,
    ``'showlegend'``, ``'line_width'``, and ``'zorder'``.

    Args:
        series: Sequence of trace specification dictionaries.
        x_title: X-axis title string.
        y_title: Y-axis title string.
        ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
        x_range: Optional ``[xmin, xmax]`` range for the x-axis.
        loglog: When ``True``, set both axes to logarithmic scale.
        height: Plotly figure height in pixels.
        width: Plotly figure width in pixels.
        figsize: Matplotlib ``(width, height)`` in inches.
        save_stem: Output path without extension, or ``None`` to skip saving.
        show: When ``True``, display the figure interactively.
        fig_data: Optional raw data dictionary written to ``<save_stem>.json``.
    """

    check_ploter(ploter)
    prepared = [_prepare_series_xy(spec, loglog) for spec in series]
    has_positive_data = any(item[4] for item in prepared)

    if ploter == 'plotly':
        fig = go.Figure()
        for idx, (spec, (x_plot, y_plot, xe_plot, ye_plot, _)) in enumerate(
            zip(series, prepared, strict=True)
        ):
            mode = spec.get('mode', 'lines')
            color = spec.get('color', LIGHT_COLORS[idx % len(LIGHT_COLORS)])
            showlegend = spec.get('showlegend', True)
            name = spec.get('name', '')

            trace_kwargs = {
                'x': x_plot,
                'y': y_plot,
                'mode': mode,
                'name': name,
                'showlegend': showlegend,
            }
            if xe_plot is not None:
                if isinstance(xe_plot, tuple):
                    trace_kwargs['error_x'] = dict(
                        type='data',
                        symmetric=False,
                        array=xe_plot[1],
                        arrayminus=xe_plot[0],
                        color=color,
                        thickness=1.3,
                        width=0,
                    )
                else:
                    trace_kwargs['error_x'] = dict(
                        type='data',
                        array=xe_plot,
                        color=color,
                        thickness=1.3,
                        width=0,
                    )
            if ye_plot is not None:
                trace_kwargs['error_y'] = dict(
                    type='data',
                    array=ye_plot,
                    color=color,
                    thickness=1.3,
                    width=0,
                )
            if mode == 'lines':
                trace_kwargs['line'] = dict(color=color, width=spec.get('line_width', 1.8))
            elif mode == 'markers':
                trace_kwargs['marker'] = dict(color=color, symbol='circle', size=3.5)
            else:
                trace_kwargs['line'] = dict(color=color, width=spec.get('line_width', 1.5))
                trace_kwargs['marker'] = dict(color=color, symbol='cross-thin', size=0)

            fig.add_trace(go.Scatter(**trace_kwargs))

        x_kwargs = {'title_text': x_title}
        y_kwargs = {'title_text': y_title}
        if x_range is not None and (not loglog or (x_range[0] > 0.0 and x_range[1] > 0.0)):
            x_kwargs['range'] = list(np.log10(x_range)) if loglog else x_range
        if loglog:
            x_kwargs['type'] = 'log'
            y_kwargs['type'] = 'log'
            if not has_positive_data:
                x_kwargs.setdefault('range', [-1.0, 0.0])
                y_kwargs['range'] = [-1.0, 0.0]
                fig.add_annotation(
                    text='No positive data',
                    xref='paper',
                    yref='paper',
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(color='gray'),
                )
        fig.update_xaxes(**x_kwargs)
        fig.update_yaxes(**y_kwargs)
        apply_plotly_layout(fig, height=height, width=width)
    else:
        with plt_rc_context():
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(1, 1, 1)

            for idx, (spec, (x_plot, y_plot, xe_plot, ye_plot, _)) in enumerate(
                zip(series, prepared, strict=True)
            ):
                mode = spec.get('mode', 'lines')
                color = spec.get('color', DARK_COLORS[idx % len(DARK_COLORS)])
                label = spec.get('name') if spec.get('showlegend', True) else None
                zorder = spec.get('zorder', 2 + idx)

                if mode == 'lines':
                    ax.plot(
                        x_plot,
                        y_plot,
                        lw=spec.get('line_width', 0.75),
                        color=color,
                        zorder=zorder,
                        label=label,
                    )
                elif mode == 'markers':
                    ax.errorbar(
                        x_plot,
                        y_plot,
                        xerr=xe_plot,
                        yerr=ye_plot,
                        fmt='o',
                        ms=1.5,
                        mew=0,
                        color=color,
                        ecolor=color,
                        elinewidth=0.55,
                        alpha=0.85,
                        capsize=0,
                        zorder=zorder,
                        label=label,
                    )
                else:
                    ax.errorbar(
                        x_plot,
                        y_plot,
                        yerr=ye_plot,
                        fmt='-',
                        lw=spec.get('line_width', 0.75),
                        color=color,
                        ecolor=color,
                        elinewidth=0.55,
                        alpha=0.85,
                        capsize=0,
                        zorder=zorder,
                        label=label,
                    )

            if loglog:
                if not has_positive_data:
                    ax.set_xlim(0.1, 1.0)
                    ax.set_ylim(0.1, 1.0)
                    ax.text(
                        0.5,
                        0.5,
                        'No positive data',
                        transform=ax.transAxes,
                        ha='center',
                        va='center',
                        color='0.45',
                    )
                ax.set_xscale('log')
                ax.set_yscale('log')
            if x_range is not None and (not loglog or (x_range[0] > 0.0 and x_range[1] > 0.0)):
                ax.set_xlim(x_range)
            ax.set_xlabel(x_title)
            ax.set_ylabel(y_title)
            apply_axes_ticks(ax)
            apply_plt_legend(ax)

    save_pipe_fig(fig, fig_data, ploter, save_stem=save_stem, show=show)


def plot_pipe_rebin_curve(
    rebin_list,
    retime,
    retime_err,
    rerate,
    rerate_err,
    x_title,
    y_title,
    *,
    ploter='plotly',
    step=False,
    line_when_no_step=False,
    loglog=False,
    save_stem=None,
    show=False,
):
    """Render an adaptively rebinned net light curve via Plotly or Matplotlib.

    Preserves ``NaN`` gap breaks across disjoint ``tranges`` in both
    backends and exports companion ``<save_stem>.json`` data when saved.

    Args:
        rebin_list: Array of shape ``(N, 2)`` holding ``[left, right]`` edges.
        retime: 1-D array of bin centers.
        retime_err: 1-D array of bin half-widths.
        rerate: 1-D array of rebinned net count rates.
        rerate_err: 1-D array of rebinned net rate uncertainties.
        x_title: X-axis title string.
        y_title: Y-axis title string.
        ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
        step: When ``True``, overlay a gap-aware step trace in
            ``DARK_COLORS[0]`` over ``LIGHT_COLORS[0]`` data markers.
        line_when_no_step: When ``True`` and ``step`` is ``False``, draw a
            gap-aware ``lines+markers`` trace (used by ``batPipe``).
        loglog: When ``True``, use log-log axes.
        save_stem: Output path without extension, or ``None`` to skip saving.
        show: When ``True``, display the figure interactively.
    """

    check_ploter(ploter)

    fig_data = {
        'net': {
            'x': retime,
            'x_e': retime_err,
            'y': rerate,
            'y_e': rerate_err,
            'rebin_list': rebin_list,
        }
    }

    if step:
        step_x, step_y = build_rebin_step_xy(rebin_list, rerate, log_x=loglog)
        series = [
            {
                'x': retime,
                'y': rerate,
                'x_err': retime_err,
                'y_err': rerate_err,
                'mode': 'markers',
                'name': 'net lightcurve',
                'color': LIGHT_COLORS[0],
                'zorder': 2,
            },
            {
                'x': step_x,
                'y': step_y,
                'mode': 'lines',
                'showlegend': False,
                'color': DARK_COLORS[0],
                'line_width': 1.8 if ploter == 'plotly' else 0.8,
                'zorder': 4,
            },
        ]
    elif line_when_no_step:
        line_x, line_y, line_yerr = build_rebin_line_xy(rebin_list, retime, rerate, rerate_err)
        series = [
            {
                'x': line_x,
                'y': line_y,
                'y_err': line_yerr,
                'mode': 'lines+markers',
                'name': 'net lightcurve',
                'color': LIGHT_COLORS[0] if ploter == 'plotly' else DARK_COLORS[0],
            }
        ]
    else:
        series = [
            {
                'x': retime,
                'y': rerate,
                'x_err': retime_err,
                'y_err': rerate_err,
                'mode': 'markers',
                'name': 'net lightcurve',
                'color': LIGHT_COLORS[0] if ploter == 'plotly' else DARK_COLORS[0],
            }
        ]

    plot_pipe_curves(
        series,
        x_title,
        y_title,
        ploter=ploter,
        loglog=loglog,
        save_stem=save_stem,
        show=show,
        fig_data=fig_data,
    )


def finalize_plotly_fig(
    fig,
    x_title,
    y_title,
    *,
    x_range=None,
    loglog=False,
    height=600,
    width=800,
    save_path=None,
    show=False,
):
    """Apply standard HEAPY Plotly layout, optionally display, and save HTML.

    Args:
        fig: Plotly ``Figure`` instance.
        x_title: X-axis title string.
        y_title: Y-axis title string.
        x_range: Optional ``[xmin, xmax]`` range for the x-axis.
        loglog: When ``True``, set both axes to logarithmic scale.
        height: Figure height in pixels.
        width: Figure width in pixels.
        save_path: Optional output HTML file path.
        show: When ``True``, call ``fig.show()``.
    """

    x_kwargs = {'title_text': x_title}
    y_kwargs = {'title_text': y_title}
    if x_range is not None:
        x_kwargs['range'] = x_range
    if loglog:
        x_kwargs['type'] = 'log'
        y_kwargs['type'] = 'log'

    fig.update_xaxes(**x_kwargs)
    fig.update_yaxes(**y_kwargs)
    apply_plotly_layout(fig, height=height, width=width)

    if show:
        fig.show()
    if save_path is not None:
        fig.write_html(save_path, include_plotlyjs='cdn')
