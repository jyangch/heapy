"""Shared internal helpers for the data-reduction pipelines in ``heapy.pipe``.

Centralises range validation, HEASOFT subprocess execution, MET-scaled ULP
tolerances, adaptive spectral-slice formatting and validation, rebinning
time-range parsing, and Plotly figure layout/output helpers consumed across
:mod:`heapy.pipe.event`, :mod:`heapy.pipe.image`, and
:mod:`heapy.pipe.batpipe`.
"""

import os
import subprocess

import numpy as np

from ..util.plot import apply_plotly_layout
from ..util.tools import validate_scalar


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


def build_rebin_step_xy(rebin_list, rates):
    """Build step-histogram ``(x, y)`` arrays with ``NaN`` breaks across gaps.

    Prevents Plotly from drawing false diagonal connectors across unobserved
    intervals when rebinning spans multiple disjoint ``tranges``.

    Args:
        rebin_list: Array of shape ``(N, 2)`` containing ``[left, right]``
            bin edges.
        rates: 1-D array of length ``N`` holding per-bin rates.

    Returns:
        Tuple ``(x_step, y_step)`` of 1-D float arrays ready for Plotly.
    """

    edges = np.asarray(rebin_list, dtype=float)
    rate_arr = np.asarray(rates, dtype=float)
    has_gap = _find_rebin_gap_mask(edges)

    xs = []
    ys = []
    for k in range(len(edges)):
        if has_gap[k]:
            xs.append(np.nan)
            ys.append(np.nan)
        xs.extend((edges[k, 0], edges[k, 1]))
        ys.extend((rate_arr[k], rate_arr[k]))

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
    for k in range(len(time_arr)):
        if has_gap[k]:
            xs.append(np.nan)
            ys.append(np.nan)
            yerrs.append(np.nan)
        xs.append(time_arr[k])
        ys.append(rate_arr[k])
        yerrs.append(err_arr[k])

    return (
        np.asarray(xs, dtype=float),
        np.asarray(ys, dtype=float),
        np.asarray(yerrs, dtype=float),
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
