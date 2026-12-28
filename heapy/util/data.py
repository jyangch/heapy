"""General-purpose data manipulation utilities for heapy.

Provides helpers for 2D matrix operations (transpose, pad, pop),
interval and bin-grid operations (intersection, union,
``indices_in_intervals``, ``parse_bin_grid``), histogram rebinning with
statistical significance criteria (gstat / cstat / pgstat), array
utilities (scale, asymmetric Gaussian sampling), and LaTeX formatting
helpers.
"""

from itertools import zip_longest
import warnings

import numpy as np

from .significance import pgsig, ppsig
from .tools import validate_scalar

_ALLOWED_REBIN_STATS = ('gstat', 'cstat', 'pgstat', None)


def transpose_2d_matrix(data):
    """Transpose a 2D list (matrix).

    Args:
        data: A 2D list to be transposed.

    Returns:
        The transposed 2D list, or the original ``data`` unchanged if it
        is empty or its first row is empty.
    """

    if not data or not data[0]:
        return data

    return list(map(list, zip(*data, strict=False)))


def pad_2d_matrix(data, fillvalue='-'):
    """Pad a 2D list so that all rows share the same length.

    Shorter rows are extended on the right with ``fillvalue``.

    Args:
        data: A 2D list to be padded.
        fillvalue: The value used to extend shorter rows. Default is ``'-'``.

    Returns:
        The padded 2D list, or ``False`` if ``data`` is not a 2D list or
        padding fails.
    """

    if not data or not isinstance(data[0], (list, np.ndarray, tuple)):
        msg = 'Input "data" must be a 2-D list or array.'
        warnings.warn(msg, UserWarning, stacklevel=2)

        return False

    try:
        transposed = zip_longest(*data, fillvalue=fillvalue)
        padded_data = list(map(list, zip(*transposed, strict=False)))

        return padded_data
    except Exception as e:
        warnings.warn(f'Padding failed: {e}', UserWarning, stacklevel=2)

        return False


def pop_2d_matrix(data, popvalue='-'):
    """Remove all occurrences of a value from every row of a 2D list.

    Args:
        data: A 2D list from which to remove the specified value.
        popvalue: The value to be removed from each row. Default is ``'-'``.

    Returns:
        The 2D list with every occurrence of ``popvalue`` removed, or
        ``False`` if ``data`` is not a 2D list or the operation fails.
    """

    if not data or not isinstance(data[0], (list, np.ndarray, tuple)):
        msg = 'Input "data" must be a 2-D list or array-like structure.'
        warnings.warn(msg, UserWarning, stacklevel=2)

        return False

    try:
        return [[item for item in row if item != popvalue] for row in data]
    except Exception as e:
        warnings.warn(f'Popping failed: {e}', UserWarning, stacklevel=2)

        return False


def union(bins):
    """Compute the union of a list of intervals.

    Overlapping or adjacent intervals are merged into a single interval.

    Args:
        bins: List of intervals in the form
            ``[[start1, end1], [start2, end2], ...]``.

    Returns:
        A list of non-overlapping intervals representing the union of all
        input intervals, sorted by start value.  Returns an empty list if
        ``bins`` is ``None`` or empty.
    """

    if bins is None or len(bins) == 0:
        return []

    sorted_bins = sorted(bins, key=lambda x: x[0])

    merged = []
    for current in sorted_bins:
        if not merged or current[0] > merged[-1][1]:
            merged.append(list(current[:2]))
        else:
            merged[-1][1] = max(merged[-1][1], current[1])

    return merged


def intersection(A, B):
    """Compute the intersection of two lists of intervals.

    Args:
        A: List of intervals in the form
            ``[[a1_start, a1_end], [a2_start, a2_end], ...]``.
        B: List of intervals in the form
            ``[[b1_start, b1_end], [b2_start, b2_end], ...]``.

    Returns:
        A list of intervals representing the intersection of ``A`` and
        ``B``.  Returns an empty list if either input is empty.
    """

    if A is None or B is None or len(A) == 0 or len(B) == 0:
        return []

    merged_a = union(A)
    merged_b = union(B)

    i, j = 0, 0
    overlaps = []
    while i < len(merged_a) and j < len(merged_b):
        a_start, a_end = merged_a[i][0], merged_a[i][1]
        b_start, b_end = merged_b[j][0], merged_b[j][1]

        low = max(a_start, b_start)
        high = min(a_end, b_end)

        if low < high:
            overlaps.append([low, high])

        if a_end < b_end:
            i += 1
        else:
            j += 1

    return overlaps


def indices_in_intervals(lbins, rbins, intervals):
    """Return sorted unique bin indices that overlap any given interval.

    A bin ``[lbins[i], rbins[i])`` overlaps interval ``[low, upp)`` when
    neither ``rbins[i] <= low`` nor ``lbins[i] >= upp`` holds.

    Args:
        lbins: Left edges of each bin.
        rbins: Right edges of each bin (same length as ``lbins``).
        intervals: Iterable of ``(low, upp)`` pairs.

    Returns:
        Sorted unique integer indices; empty result is
        ``np.array([], dtype=int)`` with shape ``(0,)``.
    """

    lbins_arr = np.asarray(lbins, dtype=float)
    rbins_arr = np.asarray(rbins, dtype=float)
    if lbins_arr.size == 0 or intervals is None or len(intervals) == 0:
        return np.array([], dtype=int)

    interval_arr = np.atleast_2d(np.asarray(intervals, dtype=float))
    if interval_arr.size == 0:
        return np.array([], dtype=int)

    if lbins_arr.size * interval_arr.shape[0] <= 1_000_000:
        mask = np.any(
            (rbins_arr[:, np.newaxis] > interval_arr[:, 0])
            & (lbins_arr[:, np.newaxis] < interval_arr[:, 1]),
            axis=1,
        )
    else:
        mask = np.zeros(lbins_arr.shape[0], dtype=bool)
        for low, upp in interval_arr:
            mask |= (rbins_arr > low) & (lbins_arr < upp)

    return np.flatnonzero(mask)


def parse_bin_grid(bins, exp=None, n_counts=None):
    """Parse and validate 1D strictly increasing bin edges and exposures.

    Args:
        bins: 1D array-like of bin edges (length ``N + 1``).
        exp: Optional 1D array-like of per-bin exposures (length ``N``);
            defaults to bin widths.
        n_counts: Optional expected bin count ``N``; when provided,
            verifies ``len(bins) == n_counts + 1``.

    Returns:
        Tuple ``(bins, lbins, rbins, binsize, exp)`` of float64 arrays.

    Raises:
        TypeError: If ``bins`` has wrong dimensionality/length, ``exp``
            has mismatched size, or any exposure exceeds its bin width.
        ValueError: If ``bins`` is not finite/strictly increasing or any
            exposure is non-finite or ``<= 0``.
    """

    bins = np.array(bins, dtype=float, copy=True)
    if n_counts is not None:
        if bins.ndim != 1 or bins.size != (n_counts + 1):
            raise TypeError(f'expected size(bins) = {n_counts} + 1')
    elif bins.ndim != 1 or bins.size < 2:
        raise TypeError('expected bins to be one-dimensional bin edges')

    lbins = bins[:-1]
    rbins = bins[1:]
    binsize = rbins - lbins
    if not (np.all(np.isfinite(bins)) and np.all(binsize > 0)):
        raise ValueError('expected bins to be finite and strictly increasing')

    exp_arr = binsize.copy() if exp is None else np.array(exp, dtype=float, copy=True)
    if exp_arr.ndim != 1 or (exp_arr.size + 1) != bins.size:
        raise TypeError('expected size(exp) + 1 = size(bins)')
    if not (np.all(np.isfinite(exp_arr)) and np.all(exp_arr > 0)):
        raise ValueError('expected finite exp > 0')
    # allow floating-point edge-difference roundoff (e.g. np.diff(np.arange(6) * 0.1))
    # while still rejecting genuinely over-exposed bins, then clamp to binsize
    edge_scale = np.maximum(np.abs(lbins), np.abs(rbins))
    exp_tol = np.minimum(np.maximum(1e-12 * binsize, 8.0 * np.spacing(edge_scale)), 1e-2 * binsize)
    if not np.all(exp_arr <= binsize + exp_tol):
        raise TypeError('expected exp <= binsize')
    exp_arr = np.minimum(exp_arr, binsize)

    return bins, lbins, rbins, binsize, exp_arr


def _normalize_rebin_inputs(
    stat,
    cts,
    cts_err,
    bcts,
    bcts_err,
    min_sigma,
    min_evt,
    backscale,
    is_multi=False,
):
    """Validate and fill default arrays/thresholds for one rebinning dataset."""

    if stat not in _ALLOWED_REBIN_STATS:
        raise ValueError(f'unsupported stat: {stat}')

    if stat == 'gstat' and cts_err is None:
        raise ValueError(
            "stat='gstat' requires cts_err_list entry"
            if is_multi
            else "stat='gstat' requires cts_err"
        )
    if stat == 'cstat' and bcts is None:
        raise ValueError(
            "stat='cstat' requires bcts_list entry" if is_multi else "stat='cstat' requires bcts"
        )
    if stat == 'pgstat' and (bcts is None or bcts_err is None):
        raise ValueError(
            "stat='pgstat' requires bcts_list and bcts_err_list entries"
            if is_multi
            else "stat='pgstat' requires bcts and bcts_err"
        )

    cts_err = np.zeros_like(cts, dtype=float) if cts_err is None else cts_err
    bcts = np.zeros_like(cts, dtype=float) if bcts is None else bcts
    bcts_err = np.zeros_like(cts, dtype=float) if bcts_err is None else bcts_err
    min_sigma = -np.inf if min_sigma is None else min_sigma
    min_evt = 0 if min_evt is None else min_evt
    backscale = 1.0 if backscale is None else validate_scalar('backscale', backscale, float, gt=0.0)

    return cts_err, bcts, bcts_err, min_sigma, min_evt, backscale


def _calc_rebin_sigma(stat, sum_cts, sum_bcts, sum_cts_err, sum_bcts_err, backscale):
    """Compute significance for accumulated counts under ``stat``."""

    if stat == 'gstat':
        return sum_cts / sum_cts_err if sum_cts_err > 0 else -np.inf
    if stat == 'pgstat':
        return (
            pgsig(sum_cts, sum_bcts * backscale, sum_bcts_err * backscale)
            if sum_bcts_err > 0
            else -np.inf
        )
    if stat == 'cstat':
        return ppsig(sum_cts, sum_bcts, backscale)

    return 0.0


def rebin(
    bins,
    stat,
    cts,
    cts_err=None,
    bcts=None,
    bcts_err=None,
    min_sigma=None,
    min_evt=None,
    max_bin=None,
    backscale=None,
):
    """Greedily merge adjacent bins until SNR and event thresholds are met.

    Adjacent bins are accumulated until the combined signal-to-noise ratio
    reaches ``min_sigma`` **and** the net counts reach ``min_evt``, or until
    ``max_bin`` bins have been consumed.  Any remainder at the end of the
    array is folded into the last accepted bin.

    Args:
        bins: Input bin edges as a list of ``[start, end]`` intervals.
        stat: Statistical method used to compute significance.  Must be one
            of ``'gstat'``, ``'cstat'``, ``'pgstat'``, or ``None``.
        cts: Counts array, one entry per bin.
        cts_err: Count errors, required when ``stat='gstat'``.  Defaults to
            an all-zero array.
        bcts: Background counts, required when ``stat`` is ``'cstat'`` or
            ``'pgstat'``.  Defaults to an all-zero array.
        bcts_err: Background count errors, required when
            ``stat='pgstat'``.  Defaults to an all-zero array.
        min_sigma: Minimum SNR threshold.  Default is ``-inf`` (no lower
            bound).
        min_evt: Minimum net-count threshold.  Default is ``0``.
        max_bin: Maximum number of original bins to combine.  Default is
            ``inf`` (unlimited).
        backscale: Scale factor applied to background counts when computing
            net counts and significance.  Default is ``1``.

    Returns:
        A tuple ``(new_bins, new_cts, new_cts_err, new_bcts, new_bcts_err)``
        where each element is a ``np.ndarray``.  ``new_bins`` contains the
        merged ``[start, end]`` intervals; the remaining arrays hold the
        accumulated counts, count errors, background counts, and background
        count errors for each merged bin.
    """

    cts_err, bcts, bcts_err, min_sigma, min_evt, backscale = _normalize_rebin_inputs(
        stat, cts, cts_err, bcts, bcts_err, min_sigma, min_evt, backscale, is_multi=False
    )
    if max_bin is None:
        max_bin = np.inf

    new_bins, new_cts, new_cts_err, new_bcts, new_bcts_err = [], [], [], [], []
    sum_cts, sum_bcts, sum_cts_err, sum_bcts_err = 0.0, 0.0, 0.0, 0.0
    start_idx = 0

    for i in range(len(bins)):
        sum_cts += cts[i]
        sum_bcts += bcts[i]
        sum_cts_err = np.sqrt(sum_cts_err**2 + cts_err[i] ** 2)
        sum_bcts_err = np.sqrt(sum_bcts_err**2 + bcts_err[i] ** 2)

        sigma = _calc_rebin_sigma(stat, sum_cts, sum_bcts, sum_cts_err, sum_bcts_err, backscale)
        net_cts = sum_cts - sum_bcts * backscale

        if ((sigma >= min_sigma) and (net_cts >= min_evt)) or ((i - start_idx + 1) == max_bin):
            new_bins.append([bins[start_idx][0], bins[i][1]])
            new_cts.append(sum_cts)
            new_bcts.append(sum_bcts)
            new_cts_err.append(sum_cts_err)
            new_bcts_err.append(sum_bcts_err)
            sum_cts, sum_bcts, sum_cts_err, sum_bcts_err = 0.0, 0.0, 0.0, 0.0
            start_idx = i + 1

    if start_idx < len(bins):
        if new_bins:
            new_bins[-1][1] = bins[-1][1]
            new_cts[-1] += sum_cts
            new_bcts[-1] += sum_bcts
            new_cts_err[-1] = np.sqrt(new_cts_err[-1] ** 2 + sum_cts_err**2)
            new_bcts_err[-1] = np.sqrt(new_bcts_err[-1] ** 2 + sum_bcts_err**2)
        else:
            new_bins.append([bins[start_idx][0], bins[-1][1]])
            new_cts.append(sum_cts)
            new_bcts.append(sum_bcts)
            new_cts_err.append(sum_cts_err)
            new_bcts_err.append(sum_bcts_err)

    return (
        np.array(new_bins),
        np.array(new_cts),
        np.array(new_cts_err),
        np.array(new_bcts),
        np.array(new_bcts_err),
    )


def multi_rebin(
    bins,
    stat_list,
    cts_list,
    cts_err_list=None,
    bcts_list=None,
    bcts_err_list=None,
    min_sigma_list=None,
    min_evt_list=None,
    backscale_list=None,
):
    """Rebin bins by simultaneously satisfying criteria across multiple datasets.

    Operates like :func:`rebin` but requires every detector dataset to meet
    its individual SNR and event thresholds before a merged bin is accepted.
    A bin boundary is only emitted when **all** datasets pass their
    respective criteria.

    Args:
        bins: Input bin edges as a ``np.ndarray`` of ``[start, end]``
            intervals.
        stat_list: List of statistical methods, one per dataset.  Each entry
            must be one of ``'gstat'``, ``'cstat'``, ``'pgstat'``, or
            ``None``.
        cts_list: List of counts arrays, one array per dataset.
        cts_err_list: List of count-error arrays, one per dataset.  Required
            for datasets using ``'gstat'``.  Defaults to all-zero arrays.
        bcts_list: List of background-count arrays, one per dataset.
            Required for datasets using ``'cstat'`` or ``'pgstat'``.
            Defaults to all-zero arrays.
        bcts_err_list: List of background-count-error arrays, one per
            dataset.  Required for datasets using ``'pgstat'``.  Defaults to
            all-zero arrays.
        min_sigma_list: List of minimum SNR thresholds, one per dataset.
            Each ``None`` entry defaults to ``-inf``.
        min_evt_list: List of minimum net-count thresholds, one per dataset.
            Each ``None`` entry defaults to ``0``.
        backscale_list: List of background scale factors, one per dataset.
            Each ``None`` entry defaults to ``1``.

    Returns:
        A tuple
        ``(new_bins, new_cts_list, new_cts_err_list, new_bcts_list, new_bcts_err_list)``
        where ``new_bins`` is a ``np.ndarray`` of merged ``[start, end]``
        intervals and each remaining element is a list of ``np.ndarray``
        objects holding the accumulated counts, count errors, background
        counts, and background count errors for every dataset.
    """

    n_datasets = len(cts_list)
    if n_datasets == 0:
        raise ValueError('cts_list cannot be empty')

    stats = [None] * n_datasets if stat_list is None else list(stat_list)
    cts_errs = [None] * n_datasets if cts_err_list is None else list(cts_err_list)
    bcts_arrays = [None] * n_datasets if bcts_list is None else list(bcts_list)
    bcts_errs = [None] * n_datasets if bcts_err_list is None else list(bcts_err_list)
    min_sigmas = [None] * n_datasets if min_sigma_list is None else list(min_sigma_list)
    min_evts = [None] * n_datasets if min_evt_list is None else list(min_evt_list)
    backscales = [None] * n_datasets if backscale_list is None else list(backscale_list)

    for ds_idx in range(n_datasets):
        (
            cts_errs[ds_idx],
            bcts_arrays[ds_idx],
            bcts_errs[ds_idx],
            min_sigmas[ds_idx],
            min_evts[ds_idx],
            backscales[ds_idx],
        ) = _normalize_rebin_inputs(
            stats[ds_idx],
            cts_list[ds_idx],
            cts_errs[ds_idx],
            bcts_arrays[ds_idx],
            bcts_errs[ds_idx],
            min_sigmas[ds_idx],
            min_evts[ds_idx],
            backscales[ds_idx],
            is_multi=True,
        )

    new_bins = []
    new_cts_list = [[] for _ in range(n_datasets)]
    new_cts_err_list = [[] for _ in range(n_datasets)]
    new_bcts_list = [[] for _ in range(n_datasets)]
    new_bcts_err_list = [[] for _ in range(n_datasets)]

    start_idx = 0
    sum_cts_list = [0.0] * n_datasets
    sum_bcts_list = [0.0] * n_datasets
    sum_cts_err_list = [0.0] * n_datasets
    sum_bcts_err_list = [0.0] * n_datasets

    for i in range(len(bins)):
        all_pass = True
        for ds_idx in range(n_datasets):
            sum_cts_list[ds_idx] += cts_list[ds_idx][i]
            sum_bcts_list[ds_idx] += bcts_arrays[ds_idx][i]
            sum_cts_err_list[ds_idx] = np.sqrt(
                sum_cts_err_list[ds_idx] ** 2 + cts_errs[ds_idx][i] ** 2
            )
            sum_bcts_err_list[ds_idx] = np.sqrt(
                sum_bcts_err_list[ds_idx] ** 2 + bcts_errs[ds_idx][i] ** 2
            )

            sigma = _calc_rebin_sigma(
                stats[ds_idx],
                sum_cts_list[ds_idx],
                sum_bcts_list[ds_idx],
                sum_cts_err_list[ds_idx],
                sum_bcts_err_list[ds_idx],
                backscales[ds_idx],
            )
            net_cts = sum_cts_list[ds_idx] - sum_bcts_list[ds_idx] * backscales[ds_idx]
            if not ((sigma >= min_sigmas[ds_idx]) and (net_cts >= min_evts[ds_idx])):
                all_pass = False

        if all_pass:
            new_bins.append([bins[start_idx][0], bins[i][1]])
            for ds_idx in range(n_datasets):
                new_cts_list[ds_idx].append(sum_cts_list[ds_idx])
                new_bcts_list[ds_idx].append(sum_bcts_list[ds_idx])
                new_cts_err_list[ds_idx].append(sum_cts_err_list[ds_idx])
                new_bcts_err_list[ds_idx].append(sum_bcts_err_list[ds_idx])

            sum_cts_list = [0.0] * n_datasets
            sum_bcts_list = [0.0] * n_datasets
            sum_cts_err_list = [0.0] * n_datasets
            sum_bcts_err_list = [0.0] * n_datasets
            start_idx = i + 1

    if start_idx < len(bins):
        if new_bins:
            new_bins[-1][1] = bins[-1][1]
            for ds_idx in range(n_datasets):
                new_cts_list[ds_idx][-1] += sum_cts_list[ds_idx]
                new_bcts_list[ds_idx][-1] += sum_bcts_list[ds_idx]
                new_cts_err_list[ds_idx][-1] = np.sqrt(
                    new_cts_err_list[ds_idx][-1] ** 2 + sum_cts_err_list[ds_idx] ** 2
                )
                new_bcts_err_list[ds_idx][-1] = np.sqrt(
                    new_bcts_err_list[ds_idx][-1] ** 2 + sum_bcts_err_list[ds_idx] ** 2
                )
        else:
            new_bins.append([bins[start_idx][0], bins[-1][1]])
            for ds_idx in range(n_datasets):
                new_cts_list[ds_idx].append(sum_cts_list[ds_idx])
                new_bcts_list[ds_idx].append(sum_bcts_list[ds_idx])
                new_cts_err_list[ds_idx].append(sum_cts_err_list[ds_idx])
                new_bcts_err_list[ds_idx].append(sum_bcts_err_list[ds_idx])

    return (
        np.array(new_bins),
        [np.array(cts) for cts in new_cts_list],
        [np.array(cts_err) for cts_err in new_cts_err_list],
        [np.array(bcts) for bcts in new_bcts_list],
        [np.array(bcts_err) for bcts_err in new_bcts_err_list],
    )


def normalize_time_intervals(intervals):
    """Validate and normalize one or more ``(t_start, t_stop)`` intervals.

    Args:
        intervals: A single ``(t_start, t_stop)`` pair or a non-empty sequence
            of pairs defining allowed time intervals in seconds.

    Returns:
        List of validated ``(float, float)`` ``(t_start, t_stop)`` tuples.

    Raises:
        ValueError: If ``intervals`` has an invalid shape, is empty, or
            contains non-finite or non-increasing bounds.
    """

    interval_arr = np.asarray(intervals, dtype=float)
    if interval_arr.ndim == 1:
        if interval_arr.size != 2:
            raise ValueError(f'expected a (t_start, t_stop) pair, got length {interval_arr.size}')
        pairs = [(float(interval_arr[0]), float(interval_arr[1]))]
    elif interval_arr.ndim == 2 and interval_arr.shape[1] == 2 and interval_arr.shape[0] >= 1:
        pairs = [(float(row[0]), float(row[1])) for row in interval_arr]
    else:
        raise ValueError(
            'intervals must be a (t_start, t_stop) pair or a non-empty sequence of pairs'
        )

    for t1, t2 in pairs:
        if not (np.isfinite(t1) and np.isfinite(t2)) or t1 >= t2:
            raise ValueError(
                f'each interval must satisfy finite t_start < t_stop, got ({t1}, {t2})'
            )

    return pairs


def get_valid_window_mask(window_starts, window_stops, intervals, tol=0.0):
    """Return a boolean mask of candidate windows fully contained in any interval.

    Args:
        window_starts: 1-D array of candidate window start times.
        window_stops: 1-D array of candidate window stop times matching
            ``window_starts``.
        intervals: A ``(t_start, t_stop)`` pair or sequence of pairs.
        tol: Non-negative floating-point boundary tolerance in seconds.

    Returns:
        Boolean array with the same shape as ``window_starts`` marking windows
        fully contained inside at least one interval.

    Raises:
        ValueError: If ``intervals`` is invalid or no candidate window fits
            inside any interval.
    """

    pairs = normalize_time_intervals(intervals)
    valid = np.zeros(window_starts.shape, dtype=bool)
    for t1, t2 in pairs:
        valid |= (window_starts >= t1 - tol) & (window_stops <= t2 + tol)

    if not np.any(valid):
        raise ValueError(f'no candidate window fits within intervals {pairs}')

    return valid


def _validate_binned_peak_window(dt, edges, counts, float_counts=False):
    """Validate uniform binned light-curve inputs and compute ``bins_per_window``."""

    bin_edges = np.asarray(edges, dtype=float)
    bin_counts = np.array(counts, dtype=float) if float_counts else np.asarray(counts)
    if bin_counts.size == 0:
        raise ValueError('counts is empty')
    if bin_edges.size != bin_counts.size + 1:
        raise ValueError(
            f'edges (length {bin_edges.size}) must have one more element than '
            f'counts (length {bin_counts.size})'
        )

    bin_widths = np.diff(bin_edges)
    bin_width = float(bin_widths[0])
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('edges must be strictly increasing finite values')
    if not np.allclose(bin_widths, bin_width):
        raise ValueError('binned mode requires equal-width edges')

    bins_per_window = round(dt / bin_width)
    if bins_per_window < 1:
        raise ValueError(f'dt={dt}s is smaller than one bin ({bin_width}s)')
    if bins_per_window > bin_counts.size:
        raise ValueError(
            f'window of {bins_per_window} bins exceeds the {bin_counts.size} available bins'
        )
    if not np.isclose(bins_per_window * bin_width, dt):
        warnings.warn(
            f'dt={dt}s is not an integer multiple of bin width {bin_width}s; '
            f'using nearest {bins_per_window} bins '
            f'(actual window={bins_per_window * bin_width}s)',
            UserWarning,
            stacklevel=3,
        )

    return bin_edges, bin_counts, bin_width, bins_per_window


def find_peak(dt, mode='unbinned', ts=None, edges=None, counts=None, intervals=None):
    """Find the ``dt``-second window with the largest counts in a light curve.

    A fixed-width window of duration ``dt`` is slid along the time axis and the
    interval holding the most counts is returned.

    Two input modes are supported:

    - ``'unbinned'``: ``ts`` is a list of photon arrival times (TTE), generally
        still containing background.  The window can slide continuously, so the
        optimum always has its right edge on a photon; only ``N`` candidate
        windows are scanned.  The reported counts are **total** counts.
    - ``'binned'``: ``edges`` (length ``N+1``) and ``counts`` (length ``N``)
        describe an equal-width binned light curve.  A rolling sum over
        ``k = round(dt / binsize)`` bins is taken.  ``counts`` may be either
        total or net (background-subtracted) counts; the choice is the caller's.

    The reported rate uses the nominal ``dt`` as the denominator and is **not**
    deadtime/exposure corrected; apply any exposure correction in the caller.

    Args:
        dt: Window width in seconds (required).
        mode: Either ``'unbinned'`` or ``'binned'``.
        ts: Photon arrival times for ``mode='unbinned'``.  Sorted internally.
        edges: Bin edges (length ``N+1``) for ``mode='binned'``.
        counts: Counts per bin (length ``N``) for ``mode='binned'``.
        intervals: Optional ``(t_start, t_stop)`` pair or sequence of pairs
            restricting candidate windows so the entire ``dt`` window lies
            inside at least one interval.

    Returns:
        A tuple ``(t_start, t_stop, peak_counts, peak_rate)`` describing the
        winning window ``[t_start, t_stop]``, the counts inside it, and
        ``peak_counts / dt``.  In ``'binned'`` mode the bounds are aligned to
        bin edges.

    Raises:
        ValueError: If ``mode`` is unknown, required inputs are missing or
            empty, the binned ``edges``/``counts`` lengths are inconsistent,
            the binned edges are not equal width, or ``intervals`` is invalid
            or contains no candidate window.
    """

    dt = validate_scalar('dt', dt, float, gt=0.0)

    if mode == 'unbinned':
        if ts is None:
            raise ValueError("mode='unbinned' requires ts")
        photon_times = np.asarray(ts, dtype=float)
        if photon_times.size == 0:
            raise ValueError('ts is empty')
        if not np.all(np.isfinite(photon_times)):
            raise ValueError('ts must contain only finite values')
        photon_times = np.sort(photon_times)

        if intervals is not None:
            pairs = normalize_time_intervals(intervals)
            tol = 1e-9 * max(1.0, abs(float(dt)))
            # an optimal [a, b] inside [t1, t2] can always be shifted left until either b hits
            # a photon in [t1 + dt, t2] or a hits t1 (giving [t1, min(t1 + dt, t2)]); store
            # explicit (start, stop) pairs so float rounding on (t1 + dt) - dt never drops t1
            start_groups = []
            stop_groups = []
            for t1, t2 in pairs:
                if t2 - t1 < dt - tol:
                    continue
                start_groups.append(np.array([t1], dtype=float))
                stop_groups.append(np.array([min(t1 + dt, t2)], dtype=float))
                in_range = (photon_times >= t1 + dt - tol) & (photon_times <= t2)
                if np.any(in_range):
                    stops = photon_times[in_range]
                    start_groups.append(np.maximum(t1, stops - dt))
                    stop_groups.append(stops)
            if not start_groups:
                raise ValueError(f'no candidate window fits within intervals {pairs}')
            candidate_starts = np.concatenate(start_groups)
            candidate_stops = np.concatenate(stop_groups)
            right_index = np.searchsorted(photon_times, candidate_stops, side='right')
            left_index = np.searchsorted(photon_times, candidate_starts, side='left')
            counts_in_window = right_index - left_index
            peak_index = int(np.argmax(counts_in_window))
            window_start = float(candidate_starts[peak_index])
            window_stop = float(candidate_stops[peak_index])
            peak_counts = int(counts_in_window[peak_index])
        else:
            window_start_index = np.searchsorted(photon_times, photon_times - dt, side='left')
            counts_in_window = np.arange(photon_times.size) - window_start_index + 1
            peak_index = int(np.argmax(counts_in_window))
            window_stop = float(photon_times[peak_index])
            window_start = window_stop - dt
            peak_counts = int(counts_in_window[peak_index])

        return window_start, window_stop, peak_counts, peak_counts / dt

    if mode == 'binned':
        if edges is None or counts is None:
            raise ValueError("mode='binned' requires edges and counts")
        bin_edges, bin_counts, bin_width, bins_per_window = _validate_binned_peak_window(
            dt, edges, counts, float_counts=False
        )

        finite_mask = np.isfinite(bin_counts)
        if not np.any(finite_mask):
            raise ValueError('counts contains no finite values')
        clean_counts = (
            np.where(finite_mask, bin_counts, 0.0) if not np.all(finite_mask) else bin_counts
        )

        cumulative_counts = np.concatenate(([0], np.cumsum(clean_counts)))
        counts_in_window = (
            cumulative_counts[bins_per_window:] - cumulative_counts[:-bins_per_window]
        )
        cum_finite = np.concatenate(([0], np.cumsum(finite_mask.astype(int))))
        non_empty = (cum_finite[bins_per_window:] - cum_finite[:-bins_per_window]) > 0
        if intervals is not None:
            valid = get_valid_window_mask(
                bin_edges[:-bins_per_window],
                bin_edges[bins_per_window:],
                intervals,
                tol=1e-6 * bin_width,
            )
            valid = valid & non_empty
            valid_indices = np.flatnonzero(valid)
            if valid_indices.size == 0:
                raise ValueError('no candidate window with finite counts fits within intervals')
            peak_index = int(valid_indices[np.argmax(counts_in_window[valid_indices])])
        else:
            valid_indices = np.flatnonzero(non_empty)
            if valid_indices.size == 0:
                raise ValueError('no candidate window contains finite counts')
            peak_index = int(valid_indices[np.argmax(counts_in_window[valid_indices])])
        peak_counts = counts_in_window[peak_index].item()
        window_start = float(bin_edges[peak_index])
        window_stop = float(bin_edges[peak_index + bins_per_window])

        return window_start, window_stop, peak_counts, peak_counts / dt

    raise ValueError(f"unsupported mode: {mode!r}; expected 'unbinned' or 'binned'")


def simulate_peak_rate(dt, edges, counts, bkg_counts=None, counts_err=None, intervals=None):
    """Bootstrap the peak rate on a window width of a binned light curve.

    The peak rate is the largest rolling sum of net counts over
    ``round(dt / binsize)`` bins divided by ``dt``, as :func:`find_peak` in
    ``'binned'`` mode. Taking the largest window of a noisy light curve
    biases it upwards, more so for a short window with few counts. The light
    curve is resampled 1000 times (seed 450001) with the observed counts as
    the expectation: Poisson total counts minus the fixed background when
    ``bkg_counts`` is given, or Gaussian net counts with ``counts_err``
    (e.g. mask-weighted BAT light curves). Bins with NaN counts (data gaps)
    are taken as empty.

    Args:
        dt: Window width in seconds.
        edges: Equal-width bin edges (length ``N+1``).
        counts: Total counts per bin with ``bkg_counts``, or net counts per
            bin with ``counts_err``.
        bkg_counts: Background counts per bin (Poisson resampling).
        counts_err: 1-sigma errors of the net counts per bin (Gaussian
            resampling).
        intervals: Optional ``(t_start, t_stop)`` pair or sequence of pairs
            restricting candidate windows (both observed and resampled) so the
            entire ``dt`` window lies inside at least one interval.

    Returns:
        A tuple ``(peak_rate, bias, spread)``: the peak net rate of the
        observed light curve; the median log10 peak rate of the resampled
        curves minus log10 ``peak_rate``, in dex; and half the 16th-84th
        percentile range of the resampled log10 peak rates, in dex.
        ``peak_rate * 10 ** -bias`` is the bias-corrected peak rate.

    Raises:
        ValueError: If not exactly one of ``bkg_counts`` and ``counts_err``
            is given, the ``edges``/``counts`` lengths are inconsistent, the
            edges are not equal width, the window is shorter than one bin
            or longer than the light curve, or ``intervals`` is invalid or
            contains no candidate window.
    """

    dt = validate_scalar('dt', dt, float, gt=0.0)

    if (bkg_counts is None) == (counts_err is None):
        raise ValueError('expected exactly one of bkg_counts and counts_err')

    bin_edges, bin_counts, bin_width, bins_per_window = _validate_binned_peak_window(
        dt, edges, counts, float_counts=True
    )

    valid_mask = (
        get_valid_window_mask(
            bin_edges[:-bins_per_window],
            bin_edges[bins_per_window:],
            intervals,
            tol=1e-6 * bin_width,
        )
        if intervals is not None
        else None
    )

    # data gaps carry neither source nor background counts
    if bkg_counts is not None:
        bin_bkg = np.array(bkg_counts, dtype=float)
        if bin_bkg.shape != bin_counts.shape:
            raise ValueError('bkg_counts must have the same shape as counts')
        gap = ~np.isfinite(bin_counts) | ~np.isfinite(bin_bkg)
        if np.all(gap):
            raise ValueError('counts contains no finite values')
        bin_counts[gap] = 0.0
        bin_bkg[gap] = 0.0
        if np.any(bin_counts < 0):
            raise ValueError('counts must be non-negative for Poisson resampling')
        if np.any(bin_bkg < 0):
            raise ValueError('bkg_counts must be non-negative')
        net_counts = bin_counts - bin_bkg
    else:
        bin_err = np.array(counts_err, dtype=float)
        if bin_err.shape != bin_counts.shape:
            raise ValueError('counts_err must have the same shape as counts')
        gap = ~np.isfinite(bin_counts) | ~np.isfinite(bin_err)
        if np.all(gap):
            raise ValueError('counts contains no finite values')
        bin_counts[gap] = 0.0
        bin_err[gap] = 0.0
        if np.any(bin_err < 0):
            raise ValueError('counts_err must be non-negative')
        net_counts = bin_counts

    cum_valid = np.concatenate(([0], np.cumsum((~gap).astype(int))))
    non_empty = (cum_valid[bins_per_window:] - cum_valid[:-bins_per_window]) > 0
    if valid_mask is not None:
        valid_mask = valid_mask & non_empty
    elif not np.all(non_empty):
        valid_mask = non_empty
    if valid_mask is not None and not np.any(valid_mask):
        raise ValueError('no candidate window with finite counts fits within intervals')

    def calculate_peak_rate(net):
        """Peak net rate of each row of net counts per bin."""

        cumulative_net = np.cumsum(net, axis=-1)
        cumulative_net = np.concatenate(
            (np.zeros((*cumulative_net.shape[:-1], 1)), cumulative_net), axis=-1
        )
        counts_in_window = (
            cumulative_net[..., bins_per_window:] - cumulative_net[..., :-bins_per_window]
        )
        if valid_mask is not None:
            counts_in_window = counts_in_window[..., valid_mask]

        return counts_in_window.max(axis=-1) / dt

    peak_rate = float(calculate_peak_rate(net_counts))

    # resample in 10 chunks of 100 curves to bound the memory of long, finely binned light curves
    rng = np.random.default_rng(450001)
    log_rates = []
    for _ in range(10):
        size = (100, bin_counts.size)
        if bkg_counts is not None:
            sample = rng.poisson(lam=bin_counts, size=size) - bin_bkg
        else:
            sample = rng.normal(loc=bin_counts, scale=bin_err, size=size)
        sampled_rates = calculate_peak_rate(sample)
        # map non-positive resampled peaks to -inf so order-statistic quantiles
        # stay exact whenever < 16% of draws dip below zero without NaN poisoning
        chunk_log = np.full(sampled_rates.shape, -np.inf, dtype=float)
        pos = sampled_rates > 0
        chunk_log[pos] = np.log10(sampled_rates[pos])
        log_rates.append(chunk_log)

    sorted_log = np.sort(np.concatenate(log_rates))
    n_draws = sorted_log.size

    def calc_safe_quantile(pct):

        pos_q = (pct / 100.0) * (n_draws - 1)
        lo_idx = int(np.floor(pos_q))
        hi_idx = int(np.ceil(pos_q))
        q_lo, q_hi = sorted_log[lo_idx], sorted_log[hi_idx]

        if q_lo == q_hi:
            return float(q_lo)
        return float(q_lo + (pos_q - lo_idx) * (q_hi - q_lo))

    q16, q50, q84 = calc_safe_quantile(16.0), calc_safe_quantile(50.0), calc_safe_quantile(84.0)
    bias = (
        float(q50 - np.log10(peak_rate)) if (peak_rate > 0 and np.isfinite(q50)) else float('nan')
    )
    spread = float(0.5 * (q84 - q16)) if (np.isfinite(q16) and np.isfinite(q84)) else float('nan')

    return peak_rate, bias, spread


def split_bool_mask(mask, times, selection_value=False):
    """Convert a boolean mask into time intervals where the mask equals a value.

    Args:
        mask: Boolean array (``dtype=bool``) aligned with ``times``.
        times: Array of time values corresponding to each mask element.
        selection_value: The boolean value that defines the selected
            segments.  Default is ``False``.

    Returns:
        A list of ``(t_start, t_stop)`` tuples covering every contiguous
        run of elements in ``mask`` that equal ``selection_value``.
        Returns an empty list when no such elements exist or when ``mask``
        is empty.
    """

    mask = np.asarray(mask, dtype=bool)
    times = np.asarray(times)
    if mask.ndim != 1 or times.ndim != 1 or mask.size != times.size:
        raise ValueError('mask and times must be 1-D arrays of equal length')

    if len(mask) == 0:
        return []

    if np.all(mask == selection_value):
        return [(times[0], times[-1])]
    if np.all(mask != selection_value):
        return []

    changes = np.diff(mask.astype(int))
    idx = np.where(changes != 0)[0] + 1

    boundaries = np.concatenate(([0], idx, [len(mask)]))

    segs = []
    for i in range(len(boundaries) - 1):
        start_idx = boundaries[i]
        if mask[start_idx] == selection_value:
            t_start = times[start_idx]
            t_stop = times[boundaries[i + 1] - 1]
            segs.append((t_start, t_stop))

    return segs


def scale_of_one(*seqs, seq_min=0):
    """Min-max normalise one or more sequences to the range [0, 1].

    All sequences share a common scale: the global maximum across inputs,
    and either ``seq_min`` or the global minimum when ``seq_min`` is
    ``None``.  NaN values are ignored when computing extrema.

    Args:
        *seqs: One or more array-like sequences to normalise.
        seq_min: Lower bound of the normalisation range.  When ``None``,
            the minimum across all sequences is used.  Default is ``0``.

    Returns:
        If a single sequence is passed, a ``np.ndarray`` scaled to
        ``[0, 1]``.  If multiple sequences are passed, a list of such
        arrays.  Returns all-zero arrays of the same shapes when the
        effective range is zero.
    """

    arrays = [np.asanyarray(seq, dtype=float) for seq in seqs]
    finite_max = [np.nanmax(seq_arr) for seq_arr in arrays if not np.all(np.isnan(seq_arr))]
    if not finite_max:
        scaled = [np.full_like(seq_arr, np.nan, dtype=float) for seq_arr in arrays]

        return scaled[0] if len(scaled) == 1 else scaled

    global_max = float(np.max(finite_max))
    if seq_min is None:
        finite_min = [np.nanmin(seq_arr) for seq_arr in arrays if not np.all(np.isnan(seq_arr))]
        global_min = float(np.min(finite_min))
    else:
        global_min = float(seq_min)
    value_range = global_max - global_min

    if value_range < 0:
        raise ValueError(f'seq_min ({global_min}) exceeds maximum finite value ({global_max})')

    if value_range == 0:
        scaled = [np.zeros_like(seq_arr, dtype=float) for seq_arr in arrays]
    else:
        scaled = [(seq_arr - global_min) / value_range for seq_arr in arrays]

    return scaled[0] if len(scaled) == 1 else scaled


def format_err_latex(value, low, upp, precision=2):
    r"""Format a central value with asymmetric errors as a LaTeX string.

    Expresses the result in scientific notation as
    :math:`v \times 10^{n}` with lower and upper error bars.  When
    ``value`` is zero the exponent is omitted.

    Args:
        value: The central value.
        low: The lower error magnitude (i.e. ``value - lower_bound``).
        upp: The upper error magnitude (i.e. ``upper_bound - value``).
        precision: Number of decimal places in the formatted output.
            Default is ``2``.

    Returns:
        A LaTeX math string representing :math:`v_s^{+u_s}_{-l_s} \times 10^{n}`,
        suitable for use in matplotlib labels or LaTeX documents.
    """

    val_ld, low_ld, upp_ld = map(np.longdouble, [value, low, upp])
    if not (np.isfinite(val_ld) and np.isfinite(low_ld) and np.isfinite(upp_ld)):
        raise ValueError('value, low, and upp must be finite numbers')

    if val_ld == 0:
        return f'${0:.{precision}f}_{{-{low_ld:.{precision}f}}}^{{+{upp_ld:.{precision}f}}}$'

    exponent = int(np.floor(np.log10(np.abs(val_ld))))
    # split power-of-ten scaling in two halves so subnormal inputs (~5e-324)
    # never underflow 10**exponent to 0 on platforms where longdouble is float64
    half = exponent // 2
    scale_a = np.longdouble(10.0) ** half
    scale_b = np.longdouble(10.0) ** (exponent - half)

    scaled_val = (val_ld / scale_a) / scale_b
    scaled_low = (low_ld / scale_a) / scale_b
    scaled_upp = (upp_ld / scale_a) / scale_b

    fmt = f'.{precision}f'

    return f'${scaled_val:{fmt}}_{{-{scaled_low:{fmt}}}}^{{+{scaled_upp:{fmt}}}}\\times 10^{{{exponent}}}$'


def escape_latex_chars(text):
    """Escape special LaTeX characters in a string by prepending backslashes.

    Currently escapes ``_`` and ``^``.

    Args:
        text: The input string to escape.  Non-string values are returned
            unchanged.

    Returns:
        The escaped string, or ``text`` unmodified if it is not a
        ``str``.
    """

    if not isinstance(text, str):
        return text

    return text.replace('_', r'\_').replace('^', r'\^')


def get_items_by_idx(data, indices):
    """Retrieve items from a sequence by a list of indices.

    Args:
        data: The input sequence (list, tuple, or ``np.ndarray``) from
            which to retrieve items.
        indices: The indices of the items to retrieve (list, tuple, or
            ``np.ndarray``).

    Returns:
        A list of items from ``data`` at the positions given by
        ``indices``.

    Raises:
        TypeError: If ``data`` or ``indices`` is not a list, tuple, or
            ``np.ndarray``.
        IndexError: If any index in ``indices`` is out of range.
    """

    if not isinstance(data, (list, tuple, np.ndarray)):
        raise TypeError(f'Expected data to be a sequence, got {type(data)}')
    if not isinstance(indices, (list, tuple, np.ndarray)):
        raise TypeError(f'Expected indices to be a sequence, got {type(indices)}')

    return [data[i] for i in indices]


def generate_asymmetric_gaussian(mean, std_left, std_right, size, random_seed=450001, rng=None):
    """Generate samples from an asymmetric Gaussian distribution.

    Draws standard normal samples and rescales negative deviations by
    ``std_left`` and positive deviations by ``std_right``, then shifts
    the result to ``mean``.

    Args:
        mean: The mean (centre) of the distribution.
        std_left: Standard deviation applied to samples below the mean.
        std_right: Standard deviation applied to samples above the mean.
        size: Number of samples to generate.
        random_seed: Seed for a freshly-built local RNG when ``rng`` is
            ``None``. Default ensures reproducibility across runs; pass
            ``None`` for OS entropy.
        rng: Optional pre-built ``np.random.Generator`` to draw from. When
            supplied this is used directly and ``random_seed`` is ignored.
            Pass a shared ``rng`` across multiple calls to keep successive
            samples statistically independent while remaining reproducible.

    Returns:
        A ``np.ndarray`` of length ``size`` drawn from the asymmetric
        Gaussian distribution.
    """

    if std_left < 0 or std_right < 0:
        raise ValueError('std_left and std_right must be non-negative')

    if rng is None:
        rng = np.random.default_rng(random_seed)
    samples = rng.standard_normal(size)

    mask_left = samples <= 0
    mask_right = samples > 0

    samples[mask_left] *= std_left
    samples[mask_right] *= std_right

    return samples + mean
