"""Shared helpers and plotter for the ``signal`` module's pipeline classes.

Bundles five groups of utilities consumed by :mod:`heapy.auto.signal`:

- Block exposure and edge-filtering helpers (:func:`calc_block_exposure`,
  :func:`is_same_intervals`, :func:`filter_block_edges`).
- Bayesian-blocks utilities (:class:`BoundedEvents`,
  :func:`time_rescaling_bblock`) wrapping ``astropy.stats.bayesian_blocks``
  with optional non-stationary background correction via time rescaling.
- Classification and pulse detection (:func:`classify_bins`,
  :func:`detect_pulses_by_snr`).
- Scalar and vectorized SNR estimators (:func:`pg_snr`, :func:`calc_pg_snr`,
  :func:`pp_snr`, :func:`calc_pp_snr`, :func:`gauss_snr`,
  :func:`calc_gauss_snr`) wrapping :mod:`heapy.util.significance`.
- :class:`SignalPlotter`, the composable two-panel diagnostic figure used
  by every ``save()`` method in :mod:`heapy.auto.signal`, plus
  :func:`plot_tau_diagnostic`, an opt-in tau-space verification PDF.
"""

import os

from astropy.stats import Events, bayesian_blocks
import matplotlib.pyplot as plt
import numpy as np

from ..util.data import indices_in_intervals
from ..util.plot import (
    DARK_COLORS,
    LIGHT_COLORS,
    apply_axes_ticks,
    apply_plt_legend,
    plt_rc_context,
    use_plt_rc,
)
from ..util.significance import pgsig, ppsig

_BAD_SNR_SENTINEL = -5.0


def calc_block_exposure(edges, bins, exp):
    """Compute live-time exposure inside each Bayesian block via linear interpolation.

    Integrates the per-bin live-time density ``exp / binsize`` over each
    block ``[edges[k], edges[k + 1]]`` using the exact piecewise-linear
    cumulative exposure on ``bins``. Equals ``np.diff(edges)`` when
    ``exp == np.diff(bins)`` everywhere.

    Args:
        edges: Sorted block edges (length ``M + 1``).
        bins: Sorted raw bin edges (length ``N + 1``).
        exp: Per-bin live-time exposure (length ``N``).

    Returns:
        1D float64 array of per-block exposures (length ``M``).
    """

    cum_exp = np.concatenate(([0.0], np.cumsum(exp, dtype=float)))

    return np.diff(np.interp(edges, bins, cum_exp))


def is_same_intervals(intervals_a, intervals_b):
    """Test whether two interval lists describe the same set.

    Compares ``[low, high]`` pairs as sorted floats; differences in
    ordering between the two inputs are tolerated.

    Args:
        intervals_a: First list of ``[low, high]`` pairs, or ``None``.
        intervals_b: Second list of ``[low, high]`` pairs, or ``None``.

    Returns:
        ``True`` when both inputs are ``None`` or when the two lists
        contain the same intervals up to ordering.
    """

    if intervals_a is None or intervals_b is None:
        return intervals_a is None and intervals_b is None
    if len(intervals_a) != len(intervals_b):
        return False
    sorted_a = sorted((float(low), float(upp)) for low, upp in intervals_a)
    sorted_b = sorted((float(low), float(upp)) for low, upp in intervals_b)

    return sorted_a == sorted_b


def filter_block_edges(edges_raw, merge_threshold, protected=None, mode='full'):
    """Drop Bayesian-block edges that produce undersized blocks.

    Endpoints and any in-range ``protected`` points are always pinned in
    the output. The two modes differ in how interior edges are pruned:

    - ``mode='full'`` (binned grid): merges ``protected`` into the edge
      grid, then iteratively locates the narrowest block below
      ``merge_threshold`` that has at least one unpinned bounding edge
      and removes one unpinned edge (preferring the side with the
      smaller adjacent outer block when neither edge is pinned).
    - ``mode='edges'`` (unbinned event-time blocks): every interior block
      is already significant at the ``p0`` level -- narrow spikes included
      -- so interior edges are kept verbatim and only an undersized first
      or last block (adjacent to the inserted observation-window boundary)
      is merged into its neighbor, with ``protected`` points re-inserted.

    Args:
        edges_raw: Candidate block edges (1D, sorted, endpoints clamped).
        merge_threshold: Minimum block width; a block narrower than this is
            merged into a neighbor. Callers typically pass the smallest raw
            bin size relaxed by a safety factor (e.g. ``min(binsize) / 1.8``).
        protected: Optional 1D array-like of edges that must appear in
            the output. Points outside ``(edges_raw[0], edges_raw[-1])``
            are silently ignored.
        mode: ``'full'`` to filter every block (default), or ``'edges'`` to
            filter only the first and last block.

    Returns:
        Sorted unique edges with undersized neighbors removed.

    Raises:
        ValueError: If ``mode`` is neither ``'full'`` nor ``'edges'``.
    """

    if mode not in ('full', 'edges'):
        raise ValueError(f"mode must be 'full' or 'edges', got {mode!r}")

    edges = np.unique(np.asarray(edges_raw, dtype=float))
    if protected is None or len(protected) == 0:
        protected = np.empty(0, dtype=float)
    else:
        protected = np.unique(np.asarray(protected, dtype=float))
        protected = protected[(protected > edges[0]) & (protected < edges[-1])]

    if len(edges) <= 2:
        return np.unique(np.concatenate([edges, protected]))

    if mode == 'full':
        cur_edges = np.unique(np.concatenate([edges, protected]))
        pinned = np.zeros(len(cur_edges), dtype=bool)
        pinned[0] = True
        pinned[-1] = True
        if protected.size > 0:
            pinned |= np.isin(cur_edges, protected)

        # iteratively drop one unpinned edge from the narrowest undersized block
        # so a thin block never erases both bounding edges and edges crowding a
        # protected point are removed cleanly
        while len(cur_edges) > 2:
            widths = np.diff(cur_edges)
            removable = (widths < merge_threshold) & (~pinned[:-1] | ~pinned[1:])
            if not np.any(removable):
                break

            removable_idx = np.flatnonzero(removable)
            block_idx = int(removable_idx[np.argmin(widths[removable_idx])])
            left_pinned = pinned[block_idx]
            right_pinned = pinned[block_idx + 1]

            if left_pinned:
                drop_idx = block_idx + 1
            elif right_pinned:
                drop_idx = block_idx
            else:
                left_outer = cur_edges[block_idx] - cur_edges[block_idx - 1]
                right_outer = cur_edges[block_idx + 2] - cur_edges[block_idx + 1]
                drop_idx = block_idx if left_outer <= right_outer else block_idx + 1

            cur_edges = np.delete(cur_edges, drop_idx)
            pinned = np.delete(pinned, drop_idx)

        return cur_edges

    drop = np.zeros(len(edges), dtype=bool)
    if len(edges) >= 3:
        drop[1] |= (edges[1] - edges[0]) < merge_threshold
        drop[-2] |= (edges[-1] - edges[-2]) < merge_threshold

    return np.unique(np.concatenate([edges[~drop], protected]))


class BoundedEvents(Events):
    """Events-mode Bayesian blocks with explicit outer Voronoi cell boundaries.

    Astropy's :class:`astropy.stats.Events` places the outer cell edges at
    ``t[0]`` and ``t[-1]``, halving the width of the first and last cells
    when ``t`` contains bin centers with full bin counts ``x``. Supplying
    ``t_min`` and ``t_max`` gives the outer cells their true bin widths
    while preserving interior Voronoi midpoints identically to Astropy.
    """

    def __init__(self, p0=0.05, gamma=None, ncp_prior=None, t_min=None, t_max=None):
        """Initialize with optional outer cell boundaries ``t_min`` and ``t_max``."""

        super().__init__(p0=p0, gamma=gamma, ncp_prior=ncp_prior)
        self.t_min = t_min
        self.t_max = t_max

    def fit(self, t, x=None, sigma=None):
        """Fit Bayesian blocks using explicit outer boundaries when set.

        Args:
            t: 1D event times or bin centers.
            x: Optional integer counts per entry of ``t``.
            sigma: Unused for ``Events``; kept for Astropy API compatibility.

        Returns:
            1D float64 array of optimal block edges.
        """

        t_arr, x_arr, _ = self.validate_input(t, x, sigma)

        edge_lo = float(t_arr[0]) if self.t_min is None else min(float(self.t_min), float(t_arr[0]))
        edge_hi = (
            float(t_arr[-1]) if self.t_max is None else max(float(self.t_max), float(t_arr[-1]))
        )
        edges = np.concatenate(([edge_lo], 0.5 * (t_arr[1:] + t_arr[:-1]), [edge_hi]))
        block_length = edge_hi - edges

        n_cells = len(t_arr)
        best_fitness = np.zeros(n_cells, dtype=float)
        last = np.zeros(n_cells, dtype=int)
        ncp_prior = self.compute_ncp_prior(n_cells) if self.ncp_prior is None else self.ncp_prior

        for r_idx in range(n_cells):
            t_k = block_length[: (r_idx + 1)] - block_length[r_idx + 1]
            n_k = np.cumsum(x_arr[: (r_idx + 1)][::-1])[::-1]
            cand_fitness = self.fitness(N_k=n_k, T_k=t_k) - ncp_prior
            cand_fitness[1:] += best_fitness[:r_idx]
            i_max = int(np.argmax(cand_fitness))
            last[r_idx] = i_max
            best_fitness[r_idx] = cand_fitness[i_max]

        change_points = np.zeros(n_cells + 1, dtype=int)
        i_cp = n_cells + 1
        cp_idx = n_cells
        while True:
            i_cp -= 1
            change_points[i_cp] = cp_idx
            if cp_idx == 0:
                break
            cp_idx = int(last[cp_idx - 1])

        return edges[change_points[i_cp:]]


def time_rescaling_bblock(t, cts=None, bkg_integral=None, p0=0.05, t_bounds=None):
    """Run Bayesian blocks with optional non-stationary background correction.

    When ``bkg_integral`` is supplied, transforms the time axis via
    ``tau(t) = integral_0^t B(s) ds`` so the inhomogeneous Poisson
    process becomes a homogeneous one with rate 1, runs ``events``
    mode Bayesian blocks (Scargle et al. 2013) in ``tau``-space, then
    maps the resulting edges back to the original time axis by
    Voronoi-midpoint lookup. Without ``bkg_integral``, delegates to
    ``astropy.stats.bayesian_blocks`` (or :class:`BoundedEvents` when
    ``t_bounds`` is provided for binned inputs).

    Args:
        t: Photon arrival times (``cts=None``, unbinned branch) or
            sorted bin centers (``cts`` supplied, binned branch).
        cts: Per-bin counts; ``None`` selects the unbinned branch where
            each ``t`` entry counts as one event.
        bkg_integral: Callable ``t -> tau`` returning the cumulative
            background integral; must be strictly increasing on the
            input grid. ``None`` skips the time-rescaling transformation.
        p0: False-alarm probability passed to ``bayesian_blocks``.
        t_bounds: Optional ``(t_lo, t_hi)`` outer cell walls for binned
            inputs so the first and last Voronoi cells receive their full
            bin widths instead of half widths.

    Returns:
        Block edges in the original time axis (sorted, length >= 2).

    Raises:
        ValueError: If ``bkg_integral`` is not strictly increasing on
            the input grid.
    """

    t_arr = np.asarray(t, dtype=float)
    if cts is None:
        # preserve multiplicity of identical photon timestamps (matching astropy events mode)
        t_arr, cts_arr = np.unique(t_arr, return_counts=True)
    else:
        cts_arr = np.asarray(cts)

    t_lo = float(t_arr[0]) if t_bounds is None else min(float(t_bounds[0]), float(t_arr[0]))
    t_hi = float(t_arr[-1]) if t_bounds is None else max(float(t_bounds[1]), float(t_arr[-1]))

    if bkg_integral is None:
        if t_bounds is not None:
            return BoundedEvents(p0=p0, t_min=t_lo, t_max=t_hi).fit(t_arr, cts_arr)

        return bayesian_blocks(t_arr, cts_arr, fitness='events', p0=p0)

    if t_bounds is not None:
        tau_all = np.asarray(bkg_integral(np.concatenate(([t_lo], t_arr, [t_hi]))), dtype=float)
        tau_lo, tau, tau_hi = float(tau_all[0]), tau_all[1:-1], float(tau_all[-1])
        is_monotonic = (
            (len(tau) <= 1 or np.all(np.diff(tau) > 0))
            and (t_lo == t_arr[0] or tau_lo < tau[0])
            and (t_hi == t_arr[-1] or tau_hi > tau[-1])
        )
    else:
        tau = np.asarray(bkg_integral(t_arr), dtype=float)
        tau_lo, tau_hi = float(tau[0]), float(tau[-1])
        is_monotonic = len(tau) <= 1 or np.all(np.diff(tau) > 0)

    if not is_monotonic:
        raise ValueError('bkg_integral must be strictly increasing on the input grid')

    if t_bounds is not None:
        edges_tau = BoundedEvents(p0=p0, t_min=tau_lo, t_max=tau_hi).fit(tau, cts_arr)
    else:
        edges_tau = bayesian_blocks(tau, cts_arr, fitness='events', p0=p0)

    tau_voronoi = np.concatenate(([tau_lo], 0.5 * (tau[1:] + tau[:-1]), [tau_hi]))
    t_voronoi = np.concatenate(([t_lo], 0.5 * (t_arr[1:] + t_arr[:-1]), [t_hi]))

    # map tau-space block edges back to t-space via nearest Voronoi-midpoint
    # lookup (matching threeML/bbbd) so +1 ULP float noise cannot skip a vertex
    right = np.clip(np.searchsorted(tau_voronoi, edges_tau, side='left'), 0, len(t_voronoi) - 1)
    left = np.clip(right - 1, 0, len(t_voronoi) - 1)
    idx = np.where(
        np.abs(edges_tau - tau_voronoi[left]) <= np.abs(tau_voronoi[right] - edges_tau),
        left,
        right,
    )

    return np.asarray(t_voronoi[idx], dtype=float)


def classify_bins(snr, left, right, sigma, bad_sentinel=_BAD_SNR_SENTINEL):
    """Split bins by SNR into signal, background, and bad categories.

    Classification:

    - ``snr > sigma`` -- signal.
    - ``bad_sentinel < snr <= sigma`` -- background.
    - otherwise (typically ``snr <= bad_sentinel``) -- bad.

    Args:
        snr: Per-bin signal-to-noise values.
        left: Left edges of each bin.
        right: Right edges of each bin (same length as ``left``).
        sigma: Detection threshold above which a bin becomes signal.
        bad_sentinel: Threshold below which a bin is flagged bad.

    Returns:
        Dict with keys ``sig_idx``/``bkg_idx``/``bad_idx`` (``np.ndarray``
        of ``int``) and ``sig_int``/``bkg_int``/``bad_int`` (lists of
        ``[left[i], right[i]]`` pairs).
    """

    sig_idx, bkg_idx, bad_idx = [], [], []
    sig_int, bkg_int, bad_int = [], [], []
    for i, snr_val in enumerate(snr):
        pair = [float(left[i]), float(right[i])]
        if snr_val > sigma:
            sig_idx.append(i)
            sig_int.append(pair)
        elif bad_sentinel < snr_val <= sigma:
            bkg_idx.append(i)
            bkg_int.append(pair)
        else:
            bad_idx.append(i)
            bad_int.append(pair)

    return {
        'sig_idx': np.array(sig_idx, dtype=int),
        'bkg_idx': np.array(bkg_idx, dtype=int),
        'bad_idx': np.array(bad_idx, dtype=int),
        'sig_int': sig_int,
        'bkg_int': bkg_int,
        'bad_int': bad_int,
    }


def detect_pulses_by_snr(re_snr, edges, sigma, mp=True):
    """Identify pulse intervals from per-block SNR by left-to-right scan.

    Walks the Bayesian blocks once: opens an interval at the first
    block whose SNR exceeds ``sigma`` and closes it at the next block
    whose SNR falls back to or below ``sigma``. The threshold is
    asymmetric -- ``snr == sigma`` closes an open interval but does
    not open a new one.

    The signed-SNR convention of :func:`pg_snr` / :func:`pp_snr` /
    :func:`gauss_snr` makes the ``> sigma`` test self-sufficient: a
    statistically significant downward fluctuation has negative SNR and
    cannot open a pulse, so no separate ``re_net > 0`` check is needed.

    Edge handling:

    - A leading pulse that opens at ``edges[0]`` is dropped, since its
      true onset lies before the observation window.
    - A trailing pulse that never closes (``re_snr`` stays above
      ``sigma`` through the final block) is dropped.
    - A trailing pulse that does close inside the last block is kept.

    Args:
        re_snr: Per-block signal-to-noise values.
        edges: Block edges (length ``len(re_snr) + 1``).
        sigma: SNR threshold above which a block is considered part of
            a pulse.
        mp: When ``True``, keep every detected sub-pulse. When ``False``,
            collapse them into a single span from the first ``pstart``
            to the last ``pstop``; any quiescent gap between sub-pulses
            is absorbed into that span (which inflates the resulting
            duration).

    Returns:
        ``(pstart, pstop)`` -- two ``np.ndarray`` of equal length giving
        the start and stop times of each detected pulse.
    """

    pstart, pstop = [], []
    in_pulse = False
    for i in range(len(re_snr)):
        if re_snr[i] > sigma and not in_pulse:
            pstart.append(edges[i])
            in_pulse = True
        elif not (re_snr[i] > sigma) and in_pulse:
            pstop.append(edges[i])
            in_pulse = False

    if in_pulse and len(pstart) > 0:
        pstart.pop()
    if len(pstart) > 0 and pstart[0] == edges[0]:
        pstart = pstart[1:]
        pstop = pstop[1:]

    if not mp and len(pstart) > 0:
        pstart = [pstart[0]]
        pstop = [pstop[-1]]

    return np.array(pstart), np.array(pstop)


def pg_snr(cts_i, bcts_i, bcts_err_i=None):
    """Compute Poisson-with-Gaussian-background SNR for one bin.

    Falls back to the pure-Poisson estimator :func:`ppsig` when no
    background uncertainty is supplied. Evaluates true significance at
    ``cts_i == 0`` (so sparse zero-count bins stay background while deep
    gaps still fall below ``-5``), returns ``-5`` (bad-bin sentinel) for
    negative counts or non-positive background/uncertainty, and returns
    ``NaN`` when any input is non-finite.

    Args:
        cts_i: Observed source counts in the bin.
        bcts_i: Expected background counts in the bin.
        bcts_err_i: Background-count uncertainty; ``None`` selects the
            Poisson-only branch.

    Returns:
        SNR value, ``-5`` when the bin is unusable, or ``NaN`` when an
        input is not finite.
    """

    if not (np.isfinite(cts_i) and np.isfinite(bcts_i)):
        return np.nan

    if bcts_err_i is None:
        if bcts_i <= 0 or cts_i < 0:
            return int(_BAD_SNR_SENTINEL)
        return float(ppsig(cts_i, bcts_i, 1))

    if not np.isfinite(bcts_err_i):
        return np.nan

    if bcts_i <= 0 or cts_i < 0 or bcts_err_i <= 0:
        return int(_BAD_SNR_SENTINEL)

    return float(pgsig(cts_i, bcts_i, bcts_err_i))


def calc_pg_snr(cts, bcts, bcts_err=None):
    """Vectorized counterpart of :func:`pg_snr` over 1D arrays.

    Args:
        cts: 1D array of observed source counts.
        bcts: 1D array of expected background counts.
        bcts_err: Optional 1D array of background count uncertainties.

    Returns:
        1D float64 array of SNR values matching :func:`pg_snr` elementwise.
    """

    cts_arr = np.asarray(cts, dtype=float)
    bcts_arr = np.asarray(bcts, dtype=float)
    snr = np.full(cts_arr.shape, _BAD_SNR_SENTINEL, dtype=float)

    if bcts_err is None:
        finite = np.isfinite(cts_arr) & np.isfinite(bcts_arr)
        snr[~finite] = np.nan
        valid = finite & (cts_arr >= 0.0) & (bcts_arr > 0.0)
        if np.any(valid):
            snr[valid] = ppsig(cts_arr[valid], bcts_arr[valid], 1.0)
    else:
        err_arr = np.asarray(bcts_err, dtype=float)
        finite = np.isfinite(cts_arr) & np.isfinite(bcts_arr) & np.isfinite(err_arr)
        snr[~finite] = np.nan
        valid = finite & (cts_arr >= 0.0) & (bcts_arr > 0.0) & (err_arr > 0.0)
        if np.any(valid):
            snr[valid] = pgsig(cts_arr[valid], bcts_arr[valid], err_arr[valid])

    return snr


def pp_snr(cts_i, bcts_i, backscale):
    """Compute Poisson-with-Poisson-background SNR for one bin.

    Args:
        cts_i: Observed source counts in the bin.
        bcts_i: Observed background counts in the bin.
        backscale: Ratio scaling background counts into the source region.

    Returns:
        SNR value, ``-5`` when either count is negative, or ``NaN`` when
        either count is non-finite.
    """

    if not (np.isfinite(cts_i) and np.isfinite(bcts_i)):
        return np.nan

    if bcts_i < 0 or cts_i < 0:
        return int(_BAD_SNR_SENTINEL)

    return float(ppsig(cts_i, bcts_i, backscale))


def calc_pp_snr(cts, bcts, backscale):
    """Vectorized counterpart of :func:`pp_snr` over 1D arrays.

    Args:
        cts: 1D array of observed source counts.
        bcts: 1D array of observed background counts.
        backscale: Positive ratio scaling background into source region.

    Returns:
        1D float64 array of SNR values matching :func:`pp_snr` elementwise.
    """

    cts_arr = np.asarray(cts, dtype=float)
    bcts_arr = np.asarray(bcts, dtype=float)
    snr = np.full(cts_arr.shape, _BAD_SNR_SENTINEL, dtype=float)

    finite = np.isfinite(cts_arr) & np.isfinite(bcts_arr)
    snr[~finite] = np.nan
    valid = finite & (cts_arr >= 0.0) & (bcts_arr >= 0.0)
    if np.any(valid):
        snr[valid] = ppsig(cts_arr[valid], bcts_arr[valid], backscale)

    return snr


def gauss_snr(cts_i, cts_err_i):
    """Compute Gaussian SNR ``cts_i / cts_err_i`` for one bin.

    Args:
        cts_i: Observed counts (or signal) in the bin.
        cts_err_i: 1-sigma uncertainty on ``cts_i``.

    Returns:
        SNR value, ``-5`` when ``cts_err_i <= 0``, or ``NaN`` when either
        input is non-finite.
    """

    if not (np.isfinite(cts_i) and np.isfinite(cts_err_i)):
        return np.nan

    if cts_err_i <= 0:
        return int(_BAD_SNR_SENTINEL)

    return float(cts_i / cts_err_i)


def calc_gauss_snr(cts, cts_err):
    """Vectorized counterpart of :func:`gauss_snr` over 1D arrays.

    Args:
        cts: 1D array of observed counts (or signal).
        cts_err: 1D array of 1-sigma uncertainties.

    Returns:
        1D float64 array of SNR values matching :func:`gauss_snr` elementwise.
    """

    cts_arr = np.asarray(cts, dtype=float)
    err_arr = np.asarray(cts_err, dtype=float)
    snr = np.full(cts_arr.shape, _BAD_SNR_SENTINEL, dtype=float)

    finite = np.isfinite(cts_arr) & np.isfinite(err_arr)
    snr[~finite] = np.nan
    valid = finite & (err_arr > 0.0)
    if np.any(valid):
        snr[valid] = cts_arr[valid] / err_arr[valid]

    return snr


class SignalPlotter:
    """Composable two-panel diagnostic figure for signal classification.

    Top panel (``ax_top``) hosts total quantities (raw rate, total
    Bayesian-block step trace, optional background); bottom panel
    (``ax_bot``) hosts net quantities, with a twin right axis lazily
    created by :meth:`plot_snr` for the per-block SNR overlay.
    :meth:`plot_block` tracks the bottom net-block step trace so that
    :meth:`plot_snr` can remove it before drawing the SNR layer.
    Compose by calling :meth:`plot_curve`, :meth:`plot_block`, and
    :meth:`plot_snr` in any order, then :meth:`save` or :meth:`show`.

    Attributes:
        fig: The underlying ``matplotlib`` Figure.
        ax_top: Top-panel axes (total light-curve quantities).
        ax_bot: Bottom-panel left axes (net light-curve quantities).
        ax_bot_twinx: Twin right axes on the bottom panel, created
            lazily by :meth:`plot_snr`; ``None`` until then.
        ax_bot_block_line: Handle to the net Bayesian-block line drawn
            on the bottom panel by :meth:`plot_block`, retained so
            :meth:`plot_snr` can remove it; ``None`` otherwise.
    """

    @use_plt_rc
    def __init__(self, figsize=(3.5, 4.0)):
        """Create an empty two-panel figure with shared x-axis.

        Args:
            figsize: Width and height of the figure in inches.
        """

        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(2, 1, wspace=0, hspace=0)
        self.ax_top = self.fig.add_subplot(gs[0, 0])
        self.ax_bot = self.fig.add_subplot(gs[1, 0], sharex=self.ax_top)
        self.ax_bot_twinx = None
        self.ax_bot_block_line = None
        apply_axes_ticks(self.ax_top, labelbottom=False)
        apply_axes_ticks(self.ax_bot, labelbottom=True)

        self._gaps = None
        self._bin_lbins = None
        self._bin_rbins = None

    def set_gaps(self, gaps, bins):
        """Register missing-data intervals to mask in subsequent plot_* calls.

        Bins / blocks that overlap any of ``gaps`` are replaced with
        ``NaN`` in the plot arrays so the missing region renders as a
        break rather than a spurious zero-rate excursion. Only affects
        rendering; the caller's input arrays are not mutated and the
        JSON dumps in :meth:`~heapy.auto.signal.pgSignal.save` still
        carry the raw values.

        Args:
            gaps: List of ``[low, high]`` intervals; empty / falsy
                disables masking.
            bins: Per-bin edges (length ``N + 1``) used by
                :meth:`plot_curve` to derive bin lefts / rights for the
                overlap test. :meth:`plot_block` and :meth:`plot_snr`
                use their own ``edges`` argument and do not consult this.
        """

        self._gaps = gaps
        self._bin_lbins = bins[:-1]
        self._bin_rbins = bins[1:]

    @use_plt_rc
    def plot_curve(self, time, rate, net, bak=None, bak_err=None):
        """Draw raw light curves on both panels.

        Top panel: ``rate`` (blue) plus optional background (red, with a
        1-sigma shaded band when ``bak_err`` is given). Bottom panel:
        ``net`` (blue).

        Args:
            time: Abscissae of the per-bin series.
            rate: Total per-bin rate plotted on the top panel.
            net: Net per-bin rate plotted on the bottom panel; pass
                ``rate`` when no background subtraction applies.
            bak: Optional background rate plotted on the top panel.
            bak_err: Optional 1-sigma uncertainty on ``bak``.
        """

        rate = np.asarray(rate, dtype=float).copy()
        net = np.asarray(net, dtype=float).copy()
        if self._gaps:
            idx = indices_in_intervals(self._bin_lbins, self._bin_rbins, self._gaps)
            rate[idx] = np.nan
            net[idx] = np.nan

        self.ax_top.plot(time, rate, lw=0.7, c=DARK_COLORS[0], label='Light curve')
        if bak is not None:
            self.ax_top.plot(time, bak, lw=0.75, c=DARK_COLORS[1], label='Background')
            if bak_err is not None:
                self.ax_top.fill_between(
                    time,
                    bak - bak_err,
                    bak + bak_err,
                    facecolor=LIGHT_COLORS[1],
                    edgecolor='none',
                    alpha=0.35,
                )
        self.ax_top.set_xlim([min(time), max(time)])
        self.ax_top.set_ylabel('Rate (cts/s)')
        apply_plt_legend(self.ax_top)

        self.ax_bot.plot(time, net, lw=0.7, c=DARK_COLORS[0], label='Net light curve')
        self.ax_bot.set_xlim([min(time), max(time)])
        self.ax_bot.set_xlabel('Time (s)')
        self.ax_bot.set_ylabel('Rate (cts/s)')
        apply_plt_legend(self.ax_bot)

    @use_plt_rc
    def plot_block(self, edges, re_rate, re_net):
        """Overlay Bayesian-block step traces on both panels.

        Top panel: total block rate. Bottom panel: net block rate; the
        bottom line is tracked so that :meth:`plot_snr` can remove it
        when replacing it with the SNR overlay.

        Args:
            edges: Bayesian-block edges (length ``N + 1``).
            re_rate: Total block rate per block (top panel).
            re_net: Net block rate per block (bottom panel).
        """

        re_rate = np.asarray(re_rate, dtype=float).copy()
        re_net = np.asarray(re_net, dtype=float).copy()
        if self._gaps:
            idx = indices_in_intervals(edges[:-1], edges[1:], self._gaps)
            re_rate[idx] = np.nan
            re_net[idx] = np.nan

        self.ax_top.plot(
            edges,
            np.append(re_rate, [re_rate[-1]]),
            lw=0.75,
            c=DARK_COLORS[2],
            drawstyle='steps-post',
            label='Bayesian block',
        )
        apply_plt_legend(self.ax_top)

        (line,) = self.ax_bot.plot(
            edges,
            np.append(re_net, [re_net[-1]]),
            lw=0.75,
            c=DARK_COLORS[2],
            drawstyle='steps-post',
            label='Bayesian block',
        )
        self.ax_bot_block_line = line
        apply_plt_legend(self.ax_bot)

    @staticmethod
    def _align_zero(ax_left, ax_right):
        """Align ``y = 0`` on a pair of twinned axes.

        Extends each axis only downward (never crops live data) so the
        zero line lands at the same vertical position on both. Bails
        out without changes when either axis's data is fully
        non-positive (zero alignment is ill-defined in that case).

        Args:
            ax_left: Primary axes (e.g. the bottom-panel left axis).
            ax_right: Twin axes (e.g. the bottom-panel ``twinx`` axis).
        """

        lo_l, hi_l = ax_left.get_ylim()
        lo_r, hi_r = ax_right.get_ylim()

        lo_l, hi_l = min(lo_l, 0.0), max(hi_l, 0.0)
        lo_r, hi_r = min(lo_r, 0.0), max(hi_r, 0.0)

        if hi_l <= 0 or hi_r <= 0:
            return

        zero_frac = max(-lo_l / (hi_l - lo_l), -lo_r / (hi_r - lo_r))
        if zero_frac >= 1:
            return

        scale = -zero_frac / (1 - zero_frac) if zero_frac > 0 else 0.0
        ax_left.set_ylim(scale * hi_l, hi_l)
        ax_right.set_ylim(scale * hi_r, hi_r)

    @use_plt_rc
    def plot_snr(self, edges, re_snr, sigma):
        """Replace the bottom net-block trace with a twin-axis SNR overlay.

        Removes any net Bayesian-block line previously drawn by
        :meth:`plot_block` on the bottom panel, then creates a twin
        right axis carrying the per-block SNR as a teal ``steps-post``
        trace plus a dashed detection threshold at ``sigma``. The
        bottom-panel legend is rebuilt to merge handles from both axes,
        and ``y = 0`` on the left and twin-x axes is aligned via
        :meth:`_align_zero` (each axis is only extended downward,
        never cropped).

        Args:
            edges: Bayesian-block edges (length ``N + 1``).
            re_snr: Per-block SNR (length ``N``).
            sigma: Detection threshold drawn as a dashed horizontal line.
        """

        re_snr = np.asarray(re_snr, dtype=float).copy()
        if self._gaps:
            idx = indices_in_intervals(edges[:-1], edges[1:], self._gaps)
            re_snr[idx] = np.nan

        if self.ax_bot_block_line is not None:
            self.ax_bot_block_line.remove()
            self.ax_bot_block_line = None

        if self.ax_bot_twinx is None:
            self.ax_bot_twinx = self.ax_bot.twinx()
            self.ax_bot.yaxis.set_ticks_position('left')
            apply_axes_ticks(self.ax_bot_twinx, right_axis=True)

        ax = self.ax_bot_twinx
        ax.plot(
            edges,
            np.append(re_snr, [re_snr[-1]]),
            lw=0.75,
            c=DARK_COLORS[2],
            drawstyle='steps-post',
            label='Bayesian block SNR',
        )
        ax.axhline(0.0, lw=0.6, c='0.35', ls='--')
        ax.axhline(sigma, lw=0.6, c=DARK_COLORS[3], ls='--', label=rf'{sigma:.1f}$\sigma$')
        ax.set_ylabel(r'Significance ($\sigma$)')

        bot_legend = self.ax_bot.get_legend()
        if bot_legend is not None:
            bot_legend.remove()

        left_handles, left_labels = self.ax_bot.get_legend_handles_labels()
        right_handles, right_labels = ax.get_legend_handles_labels()
        ax.legend(left_handles + right_handles, left_labels + right_labels, frameon=False)

        self._align_zero(self.ax_bot, self.ax_bot_twinx)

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

        self.fig.savefig(filename, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        plt.close(self.fig)


def plot_tau_diagnostic(poly, ts, bins, edges, time, rate, savepath):
    """Save a 2-panel time-rescaling diagnostic PDF for debugging.

    Top panel: time-axis raw rate ``rate(t)``, polynomial background
    overlay (with a 1-sigma band), and Bayesian-block edges drawn as
    vertical dashed lines. Bottom panel: tau-axis photon density
    ``dN/dtau`` from a uniform-tau histogram of ``ts``, with the BB
    edges mapped through ``poly.integral`` and a horizontal line at
    ``dN/dtau = 1`` marking the level a correctly-modelled background
    would sit at after time rescaling. Signal segments rise above the
    unity line.

    Useful for verifying that the polynomial background is adequate --
    when ``dN/dtau`` deviates strongly from 1 over intervals known to
    be background-only, the polynomial is biased and the BB edges may
    be unreliable.

    The integral on the (small) ``bins`` grid is interpolated to photon
    times so the call stays cheap regardless of how many photons live
    in ``ts``.

    Args:
        poly: Background model exposing ``val(x) -> (mo, err)`` and
            ``integral(x) -> (mo, err)``; typically a fitted
            :class:`~.polynomial.Polynomial` or
            :class:`~.polynomial.CompositePolynomial`.
        ts: Source photon arrival times.
        bins: Histogram bin edges (length ``N + 1``).
        edges: Bayesian-block edges (length ``n + 1``).
        time: Per-bin centers used for the time-axis curve.
        rate: Per-bin source rate used for the time-axis curve.
        savepath: Destination directory; created if absent. The PDF is
            written to ``savepath/signal_tau.pdf``.
    """

    if not os.path.exists(savepath):
        os.makedirs(savepath)

    ts_sorted = np.sort(ts)
    tau_at_bins = poly.integral(bins)[0]
    tau_at_ts = np.interp(ts_sorted, bins, tau_at_bins)
    tau_edges = np.interp(edges, bins, tau_at_bins)

    n_tau_bins = len(bins) - 1
    if tau_at_ts.size > 0:
        tau_lo = float(np.min(tau_at_ts))
        tau_hi = float(np.max(tau_at_ts))
    else:
        tau_lo = float(np.min(tau_at_bins))
        tau_hi = float(np.max(tau_at_bins))
    if tau_hi <= tau_lo:
        tau_hi = tau_lo + 1.0
    tau_grid = np.linspace(tau_lo, tau_hi, n_tau_bins + 1)
    cts_tau, _ = np.histogram(tau_at_ts, bins=tau_grid)
    rate_tau = cts_tau / np.diff(tau_grid)
    tau_center = 0.5 * (tau_grid[:-1] + tau_grid[1:])

    bak, bak_err = poly.val(time)

    with plt_rc_context():
        fig = plt.figure(figsize=(3.5, 4.4))
        gs = fig.add_gridspec(2, 1, hspace=0.4)
        ax_t = fig.add_subplot(gs[0, 0])
        ax_tau = fig.add_subplot(gs[1, 0])

        ax_t.plot(time, rate, lw=0.7, c=DARK_COLORS[0], label='Light curve')
        ax_t.plot(time, bak, lw=0.75, c=DARK_COLORS[1], label='Background')
        ax_t.fill_between(
            time,
            bak - bak_err,
            bak + bak_err,
            facecolor=LIGHT_COLORS[1],
            edgecolor='none',
            alpha=0.3,
        )
        for edge in edges[1:-1]:
            ax_t.axvline(edge, ls='--', c='0.35', lw=0.5, alpha=0.7)
        ax_t.set_xlim([bins[0], bins[-1]])
        ax_t.set_xlabel('Time (s)')
        ax_t.set_ylabel('Rate (cts/s)')
        ax_t.set_title('Time axis')
        apply_axes_ticks(ax_t)
        apply_plt_legend(ax_t)

        ax_tau.plot(
            tau_center, rate_tau, lw=0.7, c=DARK_COLORS[0], label=r'$\mathrm{d}N/\mathrm{d}\tau$'
        )
        ax_tau.axhline(1.0, ls='--', c=DARK_COLORS[1], lw=0.7, label='Expected bkg = 1')
        for tau_edge in tau_edges[1:-1]:
            ax_tau.axvline(tau_edge, ls='--', c='0.35', lw=0.5, alpha=0.7)
        ax_tau.set_xlim([tau_lo, tau_hi])
        ax_tau.set_xlabel(r'$\tau$ (cumulative background counts)')
        ax_tau.set_ylabel(r'$\mathrm{d}N/\mathrm{d}\tau$')
        ax_tau.set_title('Time-rescaled axis')
        apply_axes_ticks(ax_tau)
        apply_plt_legend(ax_tau)

        fig.savefig(savepath + '/signal_tau.pdf', dpi=500, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
