"""Bayesian-block signal-classification pipelines for three data regimes.

Exposes three sibling classes that share the
``bblock`` -> ``calsnr`` -> ``sorting`` -> ``save`` lifecycle but differ in
their statistical assumptions:

- :class:`pgSignal` -- Poisson source with a polynomial-modelled Gaussian
  background; supports a :meth:`pgSignal.from_components` factory that
  stacks multiple already-polyfit'd instances into a composite pipeline.
- :class:`ppSignal` -- Poisson source with a Poisson background.
- :class:`ggSignal` -- Gaussian-measured net light curve (background
  already subtracted upstream).

All three reuse the helpers and the :class:`~.signal_util.SignalPlotter`
diagnostic figure from :mod:`heapy.auto.signal_util`.

Example:
    from heapy.auto.signal import pgSignal
    sig = pgSignal(ts, bins)
    sig.loop(p0=0.05, sigma=3)
    sig.save('./out')
"""

import os
import warnings

from astropy.stats import bayesian_blocks
import numpy as np

from ..util.data import indices_in_intervals, parse_bin_grid, union
from ..util.plot import plt_rc_context
from ..util.tools import json_dump, validate_scalar
from .baseline import Baseline
from .polynomial import CompositePolynomial, Polynomial
from .signal_util import (
    SignalPlotter,
    calc_block_exposure,
    calc_gauss_snr,
    calc_pg_snr,
    calc_pp_snr,
    classify_bins,
    detect_pulses_by_snr,
    filter_block_edges,
    is_same_intervals,
    plot_tau_diagnostic,
    time_rescaling_bblock,
)

_MAX_UNBINNED_EVENTS = 10_000
_EDGE_MERGE_DIVISOR = 1.8


def _extract_gap_intervals(bins, nan_mask):
    """Merge NaN-flagged bins into unioned ``[low, high]`` gap intervals, or ``None``."""

    if not nan_mask.any():
        return None
    raw_nan = [[float(bins[i]), float(bins[i + 1])] for i in np.where(nan_mask)[0]]

    return union(raw_nan)


def _synthesize_bin_events(lbins, rbins, cts, nan_mask, rng):
    """Draw uniform synthetic photon arrival times inside each non-gap bin."""

    chunks = []
    for t1, t2, bin_cts, is_gap in zip(lbins, rbins, cts, nan_mask, strict=False):
        if is_gap:
            continue
        chunks.append(rng.random(size=int(bin_cts)) * (t2 - t1) + t1)

    return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def _run_event_bblock(ts, time, cts, lbins, rbins, lowest, highest, p0, bkg_integral=None):
    """Run unbinned or binned event Bayesian blocks with safe non-monotonic fallback."""

    def invoke_bblock(t_grid, bin_cts, t_bounds):

        try:
            return time_rescaling_bblock(
                t_grid, cts=bin_cts, p0=p0, bkg_integral=bkg_integral, t_bounds=t_bounds
            )
        except ValueError:
            warnings.warn(
                'background integral is not strictly increasing; '
                'falling back to unrescaled Bayesian blocks',
                UserWarning,
                stacklevel=3,
            )

            return time_rescaling_bblock(
                t_grid, cts=bin_cts, p0=p0, bkg_integral=None, t_bounds=t_bounds
            )

    if len(ts) <= _MAX_UNBINNED_EVENTS:
        if np.unique(ts).size < 2:
            return np.array([lowest, highest], dtype=float), 'edges'
        return invoke_bblock(ts, None, None), 'edges'

    # frombin keeps cts as float when NaN gap bins are present; pos_idx > 0
    # excludes NaN so surviving counts are integer-valued and safe to cast
    pos_idx = np.where(cts > 0)[0]
    if pos_idx.size < 2:
        return np.array([lowest, highest], dtype=float), 'full'

    # use finite (non-gap) outer bounds so observed leading/trailing zero-count
    # bins stay inside the outer cell while NaN gaps remain excluded
    valid = np.flatnonzero(np.isfinite(cts))
    t_bounds = (float(lbins[valid[0]]), float(rbins[valid[-1]]))
    edges = invoke_bblock(time[pos_idx], cts[pos_idx].astype(int), t_bounds)

    return edges, 'full'


def _finalize_block_edges(edges, lowest, highest, binsize, gap_int, mode='full'):
    """Clamp, deduplicate, and merge undersized Bayesian-block edges."""

    clipped = np.clip(edges, lowest, highest)
    unique_edges = np.unique(np.concatenate([[lowest], clipped, [highest]]))
    gap_edges = np.unique([edge for pair in gap_int for edge in pair]) if gap_int else None
    filtered = filter_block_edges(
        unique_edges, np.min(binsize) / _EDGE_MERGE_DIVISOR, protected=gap_edges, mode=mode
    )

    return filtered, len(filtered) - 1, filtered[1:] - filtered[:-1]


def _mask_gap_block_snr(re_snr, edges, gap_int):
    """Set per-block SNR to ``NaN`` on blocks overlapping missing-data intervals."""

    if gap_int:
        gap_blocks = indices_in_intervals(edges[:-1], edges[1:], gap_int)
        re_snr[gap_blocks] = np.nan


def _apply_sorting(inst, sigma, mp, include_ignore=False):
    """Classify blocks and raw bins by SNR, detect pulses, and store ``sort_res``."""

    inst.sigma = sigma
    block_cls = classify_bins(inst.re_snr, inst.edges[:-1], inst.edges[1:], sigma)
    inst.re_sig_idx, inst.re_bkg_idx, inst.re_bad_idx = (
        block_cls['sig_idx'],
        block_cls['bkg_idx'],
        block_cls['bad_idx'],
    )
    inst.re_sig_int, inst.re_bkg_int, inst.re_bad_int = (
        block_cls['sig_int'],
        block_cls['bkg_int'],
        block_cls['bad_int'],
    )

    bin_cls = classify_bins(inst.snr, inst.lbins, inst.rbins, sigma)
    inst.sig_idx, inst.bkg_idx, inst.bad_idx = (
        bin_cls['sig_idx'],
        bin_cls['bkg_idx'],
        bin_cls['bad_idx'],
    )
    inst.sig_int, inst.bkg_int, inst.bad_int = (
        bin_cls['sig_int'],
        bin_cls['bkg_int'],
        bin_cls['bad_int'],
    )

    inst.re_bad_index = indices_in_intervals(inst.lbins, inst.rbins, inst.re_bad_int)
    inst.re_sig_index = indices_in_intervals(inst.lbins, inst.rbins, inst.re_sig_int)

    inst.pstart, inst.pstop = detect_pulses_by_snr(inst.re_snr, inst.edges, sigma, mp=mp)
    inst.pulse = [[p1, p2] for p1, p2 in zip(inst.pstart, inst.pstop, strict=False)]

    sort_res = {'sigma': inst.sigma}
    if include_ignore:
        inst.ignore_int = union(inst.re_bad_int + inst.re_sig_int)
        sort_res['ignore'] = inst.ignore_int
    sort_res.update(
        {
            're_bkg': (inst.re_bkg_int, inst.re_bkg_idx),
            're_sig': (inst.re_sig_int, inst.re_sig_idx, inst.re_sig_index),
            're_bad': (inst.re_bad_int, inst.re_bad_idx, inst.re_bad_index),
            'pulse': inst.pulse,
        }
    )
    inst.sort_res = sort_res


def _save_signal_plot(
    savepath,
    time,
    rate,
    net,
    edges,
    re_rate,
    re_net,
    re_snr,
    sigma,
    bins,
    gap_int=None,
    bak=None,
    bak_err=None,
):
    """Render and write ``signal.pdf`` via :class:`SignalPlotter`."""

    with plt_rc_context():
        plotter = SignalPlotter()
        if gap_int:
            plotter.set_gaps(gap_int, bins)
        plotter.plot_curve(time, rate, net, bak=bak, bak_err=bak_err)
        plotter.plot_block(edges, re_rate, re_net)
        plotter.plot_snr(edges, re_snr, sigma)
        plotter.save(savepath + '/signal.pdf')


class pgSignal:
    """Polynomial-background signal pipeline for Poisson event lists.

    Two construction paths are supported. The default :meth:`__init__`
    starts from raw event time-stamps and runs two passes of
    :meth:`bblock` -> :meth:`calsnr` -> :meth:`sorting` ->
    :meth:`polyfit` (wrapped in :meth:`loop`); pass 1 seeds the
    background from a drpls :meth:`basefit` so the first :meth:`bblock`
    already accounts for non-stationary background via time rescaling,
    pass 2 then refines using the polynomial obtained from pass 1.
    :meth:`from_components` instead stacks pre-polyfit'd component
    instances that share the same binning, producing a composite-poly
    pipeline that runs only the second pass --
    :meth:`bblock` -> :meth:`calsnr` -> :meth:`sorting` -- since the
    background is already fixed.

    Attributes:
        ts: Source event time-stamps (concatenated across components in
            the composite path).
        bins: Bin edges (length ``N + 1``).
        cts, exp, time, rate: Histogram, exposure, bin centers, and rate.
        ignore: User-supplied list of ``[low, high]`` intervals (or
            ``None``). When set, it serves as an escape hatch that
            bypasses the auto-detected ``sort_res['ignore']`` in
            :meth:`get_effective_ignore`. NaN-gap intervals from
            :meth:`frombin` live on :attr:`gap_int` and are always
            folded in regardless of this attribute.
        bl: :class:`~.baseline.Baseline` instance from :meth:`basefit`
            (raw-events path only).
        poly: :class:`~.polynomial.Polynomial` after :meth:`polyfit`, or
            :class:`~.polynomial.CompositePolynomial` after
            :meth:`from_components`.
        bak, bak_err, bcts, bcts_err: Background rate and counts with errors.
        net, net_err, ncts, ncts_err: Net rate and counts with errors.
            Populated by :meth:`polyfit` on the raw-events path and by
            :meth:`from_components` on the composite path.
        obj_list: Source components when constructed via
            :meth:`from_components`; ``None`` otherwise.
        ini_res, base_res, block_res, snr_res, sort_res, poly_res: Stage
            result dicts. ``ini_res`` and ``base_res`` are ``None`` on
            the composite path.

    Example:
        >>> sig = pgSignal(ts, bins)
        >>> sig.loop(p0=0.05, sigma=3)
        >>> sig.save('./out')

        >>> stack = pgSignal.from_components([pb1, pb2, pb3])
        >>> stack.loop()
        >>> stack.save('./out')

    Warning:
        Only apply to Poisson data with a smooth (Gaussian) background.
    """

    _MAX_LOOP_ITERS = 10

    def __init__(self, ts, bins, exp=None, ignore=None):
        """Histogram events, derive bin geometry, and reset stage caches.

        Args:
            ts: Source event time-stamps.
            bins: Bin edges (length ``N + 1``).
            exp: Per-bin exposure times; defaults to bin widths.
            ignore: Intervals excluded from :meth:`polyfit` weighting.
                Accepts either a single pair ``[low, high]`` or a list
                of pairs ``[[low, high], ...]``; the bare pair form is
                normalized to a single-element list.

        Raises:
            TypeError: If ``bins`` is not one-dimensional bin edges, or if
                ``exp`` and ``bins`` have mismatched sizes, or any exposure
                exceeds its bin width.
        """

        ts_arr = np.array(ts, dtype=float, copy=True)
        bins_arr, lbins, rbins, binsize, exp_arr = parse_bin_grid(bins, exp=exp)
        cts, _ = np.histogram(ts_arr, bins=bins_arr)
        self._init_grid_state(
            ts_arr,
            bins_arr,
            lbins,
            rbins,
            binsize,
            exp_arr,
            np.array(cts).astype(int),
            ignore=ignore,
            gap_int=None,
        )

    @staticmethod
    def _normalize_ignore(ignore):
        """Coerce a user-supplied ``ignore`` argument into the nested form.

        Accepts either a bare numeric pair ``[low, high]`` (wrapped to
        ``[[low, high]]``) or an iterable of such pairs. Each pair is
        cast to a list of Python floats so downstream code can iterate
        uniformly. ``None`` passes through.

        Args:
            ignore: ``None``, ``[low, high]``, or ``[[low, high], ...]``.

        Returns:
            ``None`` or a list ``[[low, high], ...]``.
        """

        if ignore is None:
            return None

        seq = list(ignore)

        if len(seq) == 2 and np.isscalar(seq[0]) and np.isscalar(seq[1]):
            return [[float(seq[0]), float(seq[1])]]
        return [[float(low), float(upp)] for low, upp in seq]

    def _init_grid_state(
        self, ts, bins, lbins, rbins, binsize, exp, cts, ignore=None, gap_int=None, bkg_fixed=False
    ):
        """Populate core bin geometry, initial rates, and empty stage caches."""

        self.ts = ts
        self.bins = bins
        self.lbins = lbins
        self.rbins = rbins
        self.binsize = binsize
        self.exp = exp
        self.cts = cts
        self.ignore = self._normalize_ignore(ignore)
        self.time = (self.lbins + self.rbins) / 2
        self.rate = self.cts / self.exp

        self.ini_res = {
            'time': self.time,
            'cts': self.cts,
            'rate': self.rate,
            'exp': self.exp,
            'bins': self.bins,
            'ignore': self.ignore,
        }

        self.base_res = None
        self.block_res = None
        self.snr_res = None
        self.sort_res = None
        self.poly_res = None

        self.obj_list = None
        self.gap_int = gap_int
        self.bkg_fixed = bkg_fixed

    @classmethod
    def frombin(cls, cts, bins, exp=None, ignore=None, random_seed=450001):
        """Build a :class:`pgSignal` from a pre-binned counts histogram.

        Synthesizes uniformly-distributed event time-stamps within each
        bin to feed :meth:`bblock`'s unbinned branch; the resulting
        timing is approximate. ``NaN`` entries in ``cts`` mark
        missing-data bins -- they are preserved verbatim on
        :attr:`cts` (so :attr:`rate`, :attr:`net`, and :attr:`ncts`
        carry ``NaN`` at those positions and propagate naturally
        through subtraction, multiplication, and plotting), no events
        are synthesized for them, and the merged gap intervals are
        recorded on :attr:`gap_int`. :meth:`get_effective_ignore` always
        folds the gap intervals into the exclusion set used by
        :meth:`basefit` and :meth:`polyfit` independently of
        user-supplied :attr:`ignore`. Gap-bin SNR comes out as ``NaN``
        and is classified as bad by :meth:`sorting`; gap boundaries
        are also fed to :meth:`bblock` so block edges pin there,
        preventing a single block from straddling a missing-data
        region.

        Args:
            cts: Source counts per bin. ``NaN`` entries mark bins with
                no valid observation; they are kept as ``NaN`` so
                downstream arithmetic propagates the missing-data
                signal without an intermediate ``0`` placeholder.
            bins: Bin edges (length ``N + 1``).
            exp: Per-bin exposure times; defaults to bin widths.
            ignore: Intervals excluded from :meth:`polyfit` weighting.
                Accepts either ``[low, high]`` or ``[[low, high], ...]``
                (see :meth:`__init__`). Stored verbatim on
                :attr:`ignore`; NaN-derived gap intervals live on
                :attr:`gap_int` instead and never enter :attr:`ignore`.
            random_seed: Seed for the local RNG that draws synthetic
                photon times within each bin. Default ensures
                reproducibility across runs; pass ``None`` for OS
                entropy (non-reproducible).

        Returns:
            A fully initialised :class:`pgSignal`.

        Raises:
            TypeError: If ``bins`` is not one element longer than ``cts``,
                or if ``exp`` and ``bins`` have mismatched sizes, or any
                exposure exceeds its bin width.
        """

        cts = np.array(cts, dtype=float, copy=True)
        bins, lbins, rbins, binsize, exp_arr = parse_bin_grid(bins, exp=exp, n_counts=cts.size)

        nan_mask = np.isnan(cts)
        gap_int = _extract_gap_intervals(bins, nan_mask)
        rng = np.random.default_rng(random_seed)
        ts = _synthesize_bin_events(lbins, rbins, cts, nan_mask, rng)

        # build directly so NaN placeholders survive without re-histogramming
        inst = cls.__new__(cls)
        inst._init_grid_state(
            ts.astype(float),
            bins,
            lbins,
            rbins,
            binsize,
            exp_arr,
            cts if nan_mask.any() else cts.astype(int),
            ignore=ignore,
            gap_int=gap_int,
        )

        return inst

    @classmethod
    def from_components(cls, obj_list):
        """Stack polyfit'd :class:`pgSignal` components into a composite pipeline.

        Each component must share the same :attr:`bins` and must have
        already completed :meth:`polyfit` (i.e. expose ``bcts``,
        ``bcts_err``, ``bak``, ``bak_err``, ``net``, ``net_err``,
        ``ncts``, ``ncts_err``). The returned instance carries summed
        per-bin arrays, a :class:`~.polynomial.CompositePolynomial`
        background model, and is ready for :meth:`bblock` ->
        :meth:`calsnr` -> :meth:`sorting` -- :meth:`polyfit` /
        :meth:`basefit` are not applicable.

        Args:
            obj_list: Non-empty list of polyfit'd :class:`pgSignal`
                instances with identical :attr:`bins`.

        Returns:
            A composite :class:`pgSignal`. Stage caches (``block_res``,
            ``snr_res``, ``sort_res``) start at ``None``; ``ini_res`` and
            ``base_res`` stay ``None`` for the lifetime of the instance.

        Raises:
            TypeError: If any entry is not a :class:`pgSignal`.
            RuntimeError: If any entry is missing the polyfit-derived
                attributes.
            ValueError: If bin edges differ across entries.
        """

        comp_list = list(obj_list)
        if len(comp_list) == 0:
            raise ValueError('obj_list cannot be empty')

        required = ('bcts', 'bcts_err', 'bak', 'bak_err', 'net', 'net_err', 'ncts', 'ncts_err')
        for comp in comp_list:
            if not isinstance(comp, pgSignal):
                raise TypeError('expected obj_list contains pgSignal objects')
            missing = [attr for attr in required if not hasattr(comp, attr)]
            if missing:
                raise RuntimeError(
                    'each pgSignal in obj_list must have run polyfit() first; '
                    f'missing attributes: {missing}'
                )

        base_bins = comp_list[0].bins
        base_exp = comp_list[0].exp
        for comp in comp_list[1:]:
            if not np.array_equal(comp.bins, base_bins):
                raise ValueError('all pgSignal objects in obj_list must share the same bins')
            if not np.allclose(comp.exp, base_exp):
                raise ValueError('all pgSignal objects in obj_list must share the same exp')

        inst = cls.__new__(cls)
        inst.obj_list = comp_list

        gap_pool = [pair for comp in comp_list if comp.gap_int for pair in comp.gap_int]
        inst.gap_int = union(gap_pool) if gap_pool else None

        ts_concat = np.concatenate([comp.ts for comp in comp_list])
        if inst.gap_int and ts_concat.size > 0:
            in_gap = np.zeros(ts_concat.size, dtype=bool)
            for low, upp in inst.gap_int:
                in_gap |= (ts_concat >= low) & (ts_concat < upp)
            ts_concat = ts_concat[~in_gap]
        inst.ts = ts_concat
        inst.bins = comp_list[0].bins
        inst.lbins = comp_list[0].lbins
        inst.rbins = comp_list[0].rbins
        inst.binsize = comp_list[0].binsize
        inst.exp = comp_list[0].exp
        inst.time = comp_list[0].time

        inst.cts = np.sum([comp.cts for comp in comp_list], axis=0)
        inst.rate = np.sum([comp.rate for comp in comp_list], axis=0)

        inst.bcts = np.sum([comp.bcts for comp in comp_list], axis=0)
        inst.bcts_err = np.sqrt(np.sum([comp.bcts_err**2 for comp in comp_list], axis=0))
        inst.bak = np.sum([comp.bak for comp in comp_list], axis=0)
        inst.bak_err = np.sqrt(np.sum([comp.bak_err**2 for comp in comp_list], axis=0))

        inst.net = np.sum([comp.net for comp in comp_list], axis=0)
        inst.net_err = np.sqrt(np.sum([comp.net_err**2 for comp in comp_list], axis=0))
        inst.ncts = np.sum([comp.ncts for comp in comp_list], axis=0)
        inst.ncts_err = np.sqrt(np.sum([comp.ncts_err**2 for comp in comp_list], axis=0))

        inst.ignore = None
        inst.ini_res = None
        inst.base_res = None
        inst.block_res = None
        inst.snr_res = None
        inst.sort_res = None

        inst.poly = CompositePolynomial([comp.poly for comp in comp_list])
        inst.poly_res = {
            'bcts': inst.bcts,
            'bcts_err': inst.bcts_err,
            'bak': inst.bak,
            'bak_err': inst.bak_err,
        }
        inst.bkg_fixed = True

        return inst

    def get_effective_ignore(self):
        """Resolve which intervals to drop from background fits at the current state.

        Resolution policy:

        - User-supplied :attr:`ignore` is an escape hatch: when set,
          returns ``union(self.ignore + gap_int)``. The auto-detected
          ``sort_res['ignore']`` is bypassed so the user retains full
          control over which regions feed the background model.
        - Otherwise, when :attr:`sort_res` is populated, returns
          ``union(sort_res['ignore'] + gap_int)`` -- auto-detected
          signal/bad blocks unioned with NaN gap intervals.
        - When neither :attr:`ignore` nor :attr:`sort_res` is set yet
          (e.g. inside :meth:`basefit` during pass 1), returns only the
          gap intervals (or ``[]`` if none).

        Returns:
            A list of ``[low, high]`` intervals; ``[]`` when nothing is
            excluded.
        """

        gap = list(self.gap_int) if self.gap_int else []

        if self.ignore is not None:
            return union(list(self.ignore) + gap)
        if self.sort_res is None:
            return gap
        return union(list(self.sort_res['ignore']) + gap)

    def bblock(self, p0=0.05):
        """Run time-rescaling Bayesian blocks under the current background estimate.

        The background cumulative integral is taken from :attr:`poly`
        when :meth:`polyfit` (or :meth:`from_components`) has run, and
        from the drpls :attr:`bl` set by :meth:`basefit` otherwise.
        With neither available the call degenerates to plain
        ``events``-mode Bayesian blocks. Inputs at most ``1e4`` events
        long use the unbinned branch; larger event lists fall back to
        the binned branch over :attr:`bins` (positive bins only).
        Composite instances always take the polynomial branch since
        :attr:`poly` is populated at construction.

        Args:
            p0: False-alarm probability passed to ``bayesian_blocks``.
        """

        lowest = self.time[0] - self.binsize[0] / 2
        highest = self.time[-1] + self.binsize[-1] / 2

        if self.poly_res is not None:

            def eval_bkg_integral(t_grid):

                return self.poly.integral(t_grid)[0]

        elif self.base_res is not None:
            eval_bkg_integral = self.bl.integral

        else:
            eval_bkg_integral = None

        edges, mode = _run_event_bblock(
            self.ts,
            self.time,
            self.cts,
            self.lbins,
            self.rbins,
            lowest,
            highest,
            p0,
            bkg_integral=eval_bkg_integral,
        )
        self.edges, self.nblock, self.re_binsize = _finalize_block_edges(
            edges, lowest, highest, self.binsize, self.gap_int, mode=mode
        )
        self.re_cts, _ = np.histogram(self.ts, bins=self.edges)

        self.block_res = {'edges': self.edges, 'nblock': self.nblock, 're_binsize': self.re_binsize}

    def basefit(self, weight=None):
        """Fit a smooth baseline via ``drpls`` to seed the first background.

        Zero weight is applied to bins inside :meth:`get_effective_ignore`
        (i.e. user-supplied :attr:`ignore` unioned with
        :attr:`gap_int`; :attr:`sort_res` is ``None`` at this stage so
        it does not contribute), and bins with zero counts are excluded
        before calling :meth:`~.baseline.Baseline.fit`. Populates
        :attr:`bl`, :attr:`bak`, :attr:`bcts`, and :attr:`base_res`. Not
        applicable on composite instances built via
        :meth:`from_components`.

        Args:
            weight: Optional per-bin weights; defaults to ones.

        Raises:
            RuntimeError: If called on a composite instance.
        """

        if getattr(self, 'bkg_fixed', False):
            raise RuntimeError(
                'basefit is not applicable when the background is fixed (from_components / rebin)'
            )

        weight = np.ones_like(self.time) if weight is None else np.array(weight, dtype=float)

        exclude = self.get_effective_ignore()
        if exclude:
            ignore_idx = indices_in_intervals(self.lbins, self.rbins, exclude)
            weight[ignore_idx] = 0

        pos_idx = np.where(self.cts > 0)[0]
        self.bl = Baseline.set_method('drpls')
        if pos_idx.size >= 2:
            self.bl.fit(
                self.time[pos_idx], self.rate[pos_idx], w=weight[pos_idx], lam=None, nk=None
            )
        else:
            warnings.warn(
                'fewer than 2 positive-count bins for basefit; using constant baseline',
                UserWarning,
                stacklevel=2,
            )
            fill_val = float(self.rate[pos_idx[0]]) if pos_idx.size == 1 else 0.0
            self.bl.fit(self.time, np.full_like(self.time, fill_val))
        self.bak = self.bl.val(self.time)
        self.bcts = self.bak * self.exp
        self.bcts_err = None

        self.base_res = {'bcts': self.bcts.copy(), 'bak': self.bak.copy()}

    def calsnr(self):
        """Integrate the background over each block and compute Poisson-Gauss SNR.

        Runs :meth:`basefit` first when baseline results are missing
        (raw-events path only). When :attr:`poly_res` is populated --
        either by :meth:`polyfit` or by :meth:`from_components` --
        ``self.poly.block_integral`` provides the background integral with
        error propagation; otherwise the cached baseline antiderivative is
        evaluated analytically. Block background counts and errors are
        scaled by the block live-time fraction ``re_exp / re_binsize``.
        Populates :attr:`re_exp`, :attr:`snr`, :attr:`re_snr`, and
        :attr:`snr_res`.
        """

        if self.block_res is None:
            self.bblock()

        if self.base_res is None and self.poly_res is None:
            self.basefit()

        self.re_exp = calc_block_exposure(self.edges, self.bins, self.exp)
        live_frac = self.re_exp / self.re_binsize

        if self.poly_res is not None:
            self.re_bcts = np.zeros(self.nblock, dtype=float)
            self.re_bcts_err = np.zeros(self.nblock, dtype=float)
            for i, (left, right) in enumerate(zip(self.edges[:-1], self.edges[1:], strict=False)):
                b_int, b_err = self.poly.block_integral(left, right)
                self.re_bcts[i] = b_int * live_frac[i]
                self.re_bcts_err[i] = b_err * live_frac[i]
            bcts_err = getattr(self, 'bcts_err', None)
            re_bcts_err = self.re_bcts_err
        else:
            raw_bcts = self.bl.integral(self.edges[1:]) - self.bl.integral(self.edges[:-1])
            self.re_bcts = np.asarray(raw_bcts, dtype=float) * live_frac
            self.bcts_err = None
            self.re_bcts_err = None
            bcts_err = None
            re_bcts_err = None

        self.snr = calc_pg_snr(self.cts, self.bcts, bcts_err)
        self.re_snr = calc_pg_snr(self.re_cts, self.re_bcts, re_bcts_err)
        _mask_gap_block_snr(self.re_snr, self.edges, self.gap_int)

        self.snr_res = {
            'snr': self.snr,
            're_snr': self.re_snr,
            'cts': self.cts,
            'bcts': self.bcts,
            're_cts': self.re_cts,
            're_bcts': self.re_bcts,
        }

    def sorting(self, sigma=3, mp=True):
        """Classify raw bins and blocks into signal/background/bad by SNR.

        Runs :meth:`calsnr` first when SNR results are missing. Unions the
        signal and bad block intervals into :attr:`ignore_int` so
        :meth:`polyfit` can exclude them from the background fit.
        Populates ``*_idx``/``*_int`` attributes plus :attr:`sort_res`.
        Also walks the per-block SNR to detect contiguous pulse intervals
        (see :func:`~.signal_util.detect_pulses_by_snr`), populating
        :attr:`pstart`, :attr:`pstop`, :attr:`pulse`, and
        ``sort_res['pulse']``.

        Args:
            sigma: Detection threshold in units of SNR.
            mp: When ``True``, keep multiple separate pulse intervals.
                When ``False``, collapse all intervals into one span.
        """

        if self.snr_res is None:
            self.calsnr()

        _apply_sorting(self, sigma, mp, include_ignore=True)

    def polyfit(self, deg=None):
        """Refit the background as a polynomial over non-signal bins.

        Drops bins inside :meth:`get_effective_ignore` and fits the
        remaining rates with :class:`~.polynomial.Polynomial`. The
        resolution policy (see :meth:`get_effective_ignore`) is:
        user-supplied :attr:`ignore` is honoured as an escape hatch and
        bypasses the auto-derived ``sort_res['ignore']``; otherwise the
        auto-derived intervals are used. NaN-gap intervals
        (:attr:`gap_int`) are always unioned in either branch since
        they mark "no observation", not "no signal". When neither
        :attr:`sort_res` nor :attr:`ignore` is set, :meth:`sorting` is
        triggered first to populate the auto branch; when only
        :attr:`ignore` is set (e.g. per-channel refits reusing a
        master's ignore), :meth:`sorting` is **not** triggered so the
        supplied intervals are used as-is. Updates :attr:`bak`,
        :attr:`bcts`, their errors, the net arrays, and
        :attr:`poly_res`. Not applicable on composite instances.

        Args:
            deg: Polynomial degree; ``None`` lets the two-pass fit pick
                the BIC-optimal degree from ``0..4``.

        Raises:
            RuntimeError: If called on a composite instance.
        """

        if getattr(self, 'bkg_fixed', False):
            raise RuntimeError(
                'polyfit is not applicable when the background is fixed (from_components / rebin)'
            )

        if self.sort_res is None and self.ignore is None:
            self.sorting()

        eff_ignore = self.get_effective_ignore()
        ignore_idx = indices_in_intervals(self.lbins, self.rbins, eff_ignore)

        notice_time = np.delete(self.time, ignore_idx)
        notice_rate = np.delete(self.rate, ignore_idx)
        notice_exp = np.delete(self.exp, ignore_idx)

        fit_deg = deg
        if notice_time.size == 0:
            finite_mask = np.isfinite(self.rate)
            if np.any(finite_mask):
                warnings.warn(
                    'no unignored bins available for polyfit; falling back to all finite bins',
                    UserWarning,
                    stacklevel=2,
                )
                notice_time = self.time[finite_mask]
                notice_rate = self.rate[finite_mask]
                notice_exp = self.exp[finite_mask]
            else:
                warnings.warn(
                    'no finite bins available for polyfit; falling back to zero background',
                    UserWarning,
                    stacklevel=2,
                )
                notice_time = self.time
                notice_rate = np.zeros_like(self.time)
                notice_exp = self.exp
                fit_deg = 0
        if notice_time.size == 1 and fit_deg is None:
            fit_deg = 0

        self.poly = Polynomial.set_method('2pass')
        self.poly.fit(notice_time, notice_rate, deg=fit_deg, dx=notice_exp)
        self.bak, self.bak_err = self.poly.val(self.time)

        self.bcts = self.bak * self.exp
        self.bcts_err = self.bak_err * self.exp

        self.net = self.rate - self.bak
        self.net_err = np.sqrt(self.rate / self.exp + self.bak_err**2)

        self.ncts = self.net * self.exp
        self.ncts_err = self.net_err * self.exp

        self.poly_res = {
            'deg': self.poly.best_deg,
            'fit': self.poly.ls_res,
            'bcts': self.bcts,
            'bcts_err': self.bcts_err,
            'bak': self.bak,
            'bak_err': self.bak_err,
        }

    def rebin(self, bins, exp=None):
        """Project the fixed background model onto a new bin grid.

        Reuses :attr:`ts` (re-histogrammed onto ``bins``) and the
        already-fitted :attr:`poly` (a :class:`~.polynomial.Polynomial`
        from :meth:`polyfit`, or a
        :class:`~.polynomial.CompositePolynomial` from
        :meth:`from_components`) to produce per-bin counts and background
        at a different resolution, without rerunning :meth:`bblock`,
        :meth:`basefit`, :meth:`calsnr`, or :meth:`polyfit`. Requires
        :attr:`poly_res` to be populated.

        The returned instance has its background fixed
        (:attr:`bkg_fixed` is ``True``), so :meth:`basefit` /
        :meth:`polyfit` raise on it and :meth:`loop` runs only
        ``bblock -> calsnr -> sorting``. To save a diagnostic or plot,
        run those three on the returned instance first; the bare product
        leaves ``block_res`` / ``snr_res`` / ``sort_res`` as ``None``.

        Args:
            bins: New bin edges (length ``N + 1``).
            exp: Per-bin exposure for the new grid; defaults to bin widths.

        Returns:
            A new :class:`pgSignal` at the new binning, sharing
            :attr:`poly`.

        Raises:
            RuntimeError: If :meth:`polyfit` / :meth:`from_components`
                has not run (``poly_res`` is ``None``).
            TypeError: If ``exp`` and ``bins`` have mismatched sizes or
                any exposure exceeds its bin width.
        """

        if self.poly_res is None:
            raise RuntimeError('rebin requires polyfit() (or from_components()) to have run')

        bins_arr, lbins, rbins, binsize, exp_arr = parse_bin_grid(bins, exp=exp)
        cts, _ = np.histogram(self.ts, bins=bins_arr)
        # re-flag fine bins inside gap intervals as NaN so missing-data
        # semantics survive re-histogramming
        if self.gap_int:
            cts = cts.astype(float)
            gap_idx = indices_in_intervals(lbins, rbins, self.gap_int)
            cts[gap_idx] = np.nan

        inst = type(self).__new__(type(self))
        inst._init_grid_state(
            self.ts,
            bins_arr,
            lbins,
            rbins,
            binsize,
            exp_arr,
            cts,
            ignore=self.ignore,
            gap_int=self.gap_int,
            bkg_fixed=True,
        )

        inst.poly = self.poly
        inst.bak, inst.bak_err = self.poly.val(inst.time)
        inst.bcts = inst.bak * inst.exp
        inst.bcts_err = inst.bak_err * inst.exp

        inst.net = inst.rate - inst.bak
        inst.net_err = np.sqrt(inst.rate / inst.exp + inst.bak_err**2)
        inst.ncts = inst.net * inst.exp
        inst.ncts_err = inst.net_err * inst.exp

        inst.poly_res = dict(self.poly_res)
        inst.poly_res.update(
            {
                'bcts': inst.bcts,
                'bcts_err': inst.bcts_err,
                'bak': inst.bak,
                'bak_err': inst.bak_err,
            }
        )

        return inst

    def loop(self, p0=0.05, sigma=3, deg=None, iter=False, mp=True):
        """Run the full two-pass pipeline.

        Raw-events instances reset prior auto-derived stage results on
        entry (preserving user ``ignore`` and ``gap_int``) and run two
        passes of ``bblock -> calsnr -> sorting -> polyfit``: pass 1 seeds
        the background from a drpls baseline (so the very first
        :meth:`bblock` already accounts for non-stationary background via
        time rescaling); pass 2 refines with the polynomial obtained in
        pass 1 and refreshes :meth:`calsnr` / :meth:`sorting` after the
        final :meth:`polyfit` so all stage dictionaries stay consistent. With ``iter=True``,
        the ``bblock -> calsnr -> sorting -> polyfit`` cycle repeats up to
        10 times until the auto-derived ignore intervals stabilize.
        Composite instances skip pass 1 entirely and never call
        :meth:`polyfit` since the background is fixed at
        :meth:`from_components` time.

        Args:
            p0: False-alarm probability for Bayesian blocks.
            sigma: Detection threshold for bin classification.
            deg: Polynomial degree for the background refit (``None``
                enables BIC selection); ignored on composite instances.
            iter: When ``True``, repeat the full ``bblock ->
                calsnr -> sorting -> polyfit`` pass after pass 2 until
                the ignore intervals stabilize. Each iteration re-runs
                :meth:`bblock` with the latest polynomial so the edges
                stay consistent with the background estimate. Ignored
                on composite instances.
            mp: Forwarded to :meth:`sorting`'s pulse-interval detection;
                see there for details.
        """

        bkg_is_fixed = getattr(self, 'bkg_fixed', False)

        if not bkg_is_fixed:
            # reset auto-derived state so repeated loop() calls match a fresh instance
            self.base_res = None
            self.block_res = None
            self.snr_res = None
            self.sort_res = None
            self.poly_res = None
            self.bl = None
            self.poly = None
            self.bcts_err = None
            self.re_bcts_err = None

            # pass 1: drpls baseline as background seed
            self.basefit()
            self.bblock(p0)
            self.calsnr()
            self.sorting(sigma, mp=mp)
            self.polyfit(deg)

        # pass 2: polynomial as background (composite instances enter here directly)
        self.bblock(p0)
        self.calsnr()
        self.sorting(sigma, mp=mp)

        if bkg_is_fixed:
            return

        self.polyfit(deg)

        if iter:
            for _ in range(self._MAX_LOOP_ITERS):
                prev_ignore = list(self.sort_res['ignore'])
                self.bblock(p0)
                self.calsnr()
                self.sorting(sigma, mp=mp)
                self.polyfit(deg)
                if is_same_intervals(prev_ignore, self.sort_res['ignore']):
                    break

        # refresh SNR and classification to match the final polyfit background
        self.calsnr()
        self.sorting(sigma, mp=mp)

    def save_tau_diagnostic(self, savepath):
        """Save a 2-panel time-rescaling diagnostic PDF for debugging.

        Thin wrapper that checks the precondition (polynomial background
        must exist) and delegates rendering to
        :func:`~.signal_util.plot_tau_diagnostic`. See that function
        for the panel layout and interpretation.

        Args:
            savepath: Destination directory; created if absent.

        Raises:
            RuntimeError: If :meth:`polyfit` (or :meth:`from_components`)
                has not run, leaving :attr:`poly` undefined.
        """

        if self.poly_res is None:
            raise RuntimeError(
                'save_tau_diagnostic requires polyfit() (or from_components()) to have run'
            )

        plot_tau_diagnostic(
            self.poly, self.ts, self.bins, self.edges, self.time, self.rate, savepath
        )

    def save(self, savepath):
        """Dump stage result dicts as JSON and write a diagnostic PDF.

        Creates ``savepath`` if missing. ``ini_res`` and ``base_res``
        are only written when populated (i.e. on the raw-events path);
        ``block_res`` / ``snr_res`` / ``sort_res`` / ``poly_res`` are
        always written. The PDF (``signal.pdf``) is a two-panel figure
        rendered through :class:`~.signal_util.SignalPlotter`: total
        rate + Bayesian blocks on top, net rate + class-colored block
        SNR on the bottom.

        For tau-space verification of the time-rescaling step, call
        :meth:`save_tau_diagnostic` separately.

        Args:
            savepath: Destination directory; created if absent.
        """

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        if self.ini_res is not None:
            json_dump(self.ini_res, savepath + '/ini_res.json')
        if self.base_res is not None:
            json_dump(self.base_res, savepath + '/base_res.json')
        json_dump(self.block_res, savepath + '/block_res.json')
        json_dump(self.snr_res, savepath + '/snr_res.json')
        json_dump(self.sort_res, savepath + '/sort_res.json')
        json_dump(self.poly_res, savepath + '/poly_res.json')

        re_exp = getattr(self, 're_exp', self.re_binsize)
        re_rate = self.re_cts / re_exp
        re_net = (self.re_cts - self.re_bcts) / re_exp

        _save_signal_plot(
            savepath,
            self.time,
            self.rate,
            self.net,
            self.edges,
            re_rate,
            re_net,
            self.re_snr,
            self.sigma,
            self.bins,
            gap_int=self.gap_int,
            bak=self.bak,
            bak_err=self.bak_err,
        )


class ppSignal:
    """Detect and sort signal bins for Poisson data with Poisson background.

    Histograms both source and background event time-stamps onto the same
    ``bins``, derives per-bin rates/errors, and delegates classification to
    :func:`pp_snr` and :func:`classify_bins`.

    Attributes:
        ts: Source event time-stamps.
        bts: Background event time-stamps.
        bins: Bin edges (length ``N + 1``).
        backscale: Ratio scaling ``bts`` counts into the source region.
        cts, cts_err: Source histogram and Poisson error.
        bcts, bcts_err: Background histogram and Poisson error.
        time, rate, rate_err: Bin centers and source rates.
        bak, bak_err, net, net_err: Background and net rates with errors.
        ini_res, block_res, snr_res, sort_res: Stage result dicts.

    Example:
        >>> sig = ppSignal(ts, bts, bins, backscale=0.25)
        >>> sig.loop(p0=0.05, sigma=3)
        >>> sig.save('./out')

    Warning:
        Only apply to Poisson data with a Poisson background.
    """

    def __init__(self, ts, bts, bins, backscale=1, exp=None):
        """Histogram source/background event lists and derive bin geometry.

        Args:
            ts: Source event time-stamps.
            bts: Background event time-stamps.
            bins: Bin edges (length ``N + 1``).
            backscale: Ratio scaling background counts into the source
                region; defaults to ``1`` (identical extraction regions).
            exp: Per-bin exposure times; defaults to bin widths.

        Raises:
            TypeError: If ``bins`` is not one-dimensional bin edges, or if
                ``exp`` and ``bins`` have mismatched sizes, or any exposure
                exceeds its bin width.
        """

        ts_arr = np.array(ts, dtype=float, copy=True)
        bts_arr = np.array(bts, dtype=float, copy=True)
        backscale = validate_scalar('backscale', backscale, float, gt=0.0)

        bins_arr, lbins, rbins, binsize, exp_arr = parse_bin_grid(bins, exp=exp)
        cts, _ = np.histogram(ts_arr, bins=bins_arr)
        bcts, _ = np.histogram(bts_arr, bins=bins_arr)
        self._init_grid_state(
            ts_arr,
            bts_arr,
            bins_arr,
            lbins,
            rbins,
            binsize,
            exp_arr,
            np.array(cts).astype(int),
            np.array(bcts).astype(int),
            float(backscale),
            gap_int=None,
        )

    def _init_grid_state(
        self, ts, bts, bins, lbins, rbins, binsize, exp, cts, bcts, backscale, gap_int=None
    ):
        """Populate core bin geometry, Poisson rates/errors, and empty stage caches."""

        self.ts = ts
        self.bts = bts
        self.bins = bins
        self.backscale = backscale
        self.lbins = lbins
        self.rbins = rbins
        self.binsize = binsize
        self.exp = exp

        self.cts = cts
        self.cts_err = np.sqrt(self.cts)
        self.bcts = bcts
        self.bcts_err = np.sqrt(self.bcts)

        self.time = (self.lbins + self.rbins) / 2
        self.rate = self.cts / self.exp
        self.rate_err = self.cts_err / self.exp

        self.bak = self.bcts * self.backscale / self.exp
        self.bak_err = self.bcts_err * self.backscale / self.exp

        self.net = self.rate - self.bak
        self.net_err = np.sqrt(self.rate_err**2 + self.bak_err**2)

        self.ncts = self.net * self.exp
        self.ncts_err = self.net_err * self.exp

        self.ini_res = {
            'cts': self.cts,
            'bcts': self.bcts,
            'time': self.time,
            'rate': self.rate,
            'bak': self.bak,
            'exp': self.exp,
            'backscale': self.backscale,
            'bins': self.bins,
        }

        self.block_res = None
        self.snr_res = None
        self.sort_res = None
        self.gap_int = gap_int

    @classmethod
    def frombin(cls, cts, bcts, bins, backscale=1, exp=None, random_seed=450001):
        """Build a :class:`ppSignal` from pre-binned source/background histograms.

        Synthesizes uniformly-distributed event time-stamps within each
        bin to satisfy the histogram-based ``__init__`` path; the
        resulting timing is approximate. ``NaN`` entries in ``cts`` or
        ``bcts`` mark missing-data bins -- they are preserved verbatim on
        :attr:`cts` / :attr:`bcts` (so :attr:`rate`, :attr:`bak`,
        :attr:`net`, and :attr:`ncts` carry ``NaN`` at those positions
        and propagate naturally), no events are synthesized for them,
        and the merged gap intervals are recorded on :attr:`gap_int`.

        Args:
            cts: Source counts per bin (length ``N``). ``NaN`` entries
                mark bins with no valid observation.
            bcts: Background counts per bin (length ``N``). ``NaN``
                entries mark bins with no valid observation.
            bins: Bin edges (length ``N + 1``).
            backscale: Ratio scaling background counts into the source
                region.
            exp: Per-bin exposure times; defaults to bin widths.
            random_seed: Seed for the local RNG that draws synthetic
                photon times within each bin. Default ensures
                reproducibility across runs; pass ``None`` for OS
                entropy (non-reproducible).

        Returns:
            A fully initialised :class:`ppSignal`.

        Raises:
            TypeError: If ``bins`` is not one element longer than ``cts``,
                or if ``exp`` and ``bins`` have mismatched sizes, or any
                exposure exceeds its bin width.
        """

        cts = np.array(cts, dtype=float, copy=True)
        bcts = np.array(bcts, dtype=float, copy=True)
        if bcts.shape != cts.shape:
            raise ValueError('expected bcts and cts to have the same shape')
        backscale = validate_scalar('backscale', backscale, float, gt=0.0)

        bins, lbins, rbins, binsize, exp_arr = parse_bin_grid(bins, exp=exp, n_counts=cts.size)

        nan_mask = np.isnan(cts) | np.isnan(bcts)
        gap_int = _extract_gap_intervals(bins, nan_mask)
        rng = np.random.default_rng(random_seed)
        ts = _synthesize_bin_events(lbins, rbins, cts, nan_mask, rng)
        bts = _synthesize_bin_events(lbins, rbins, bcts, nan_mask, rng)

        # build directly so NaN placeholders survive without re-histogramming
        inst = cls.__new__(cls)
        inst._init_grid_state(
            ts.astype(float),
            bts.astype(float),
            bins,
            lbins,
            rbins,
            binsize,
            exp_arr,
            cts if nan_mask.any() else cts.astype(int),
            bcts if nan_mask.any() else bcts.astype(int),
            float(backscale),
            gap_int=gap_int,
        )

        return inst

    def bblock(self, p0=0.05):
        """Run ``astropy.stats.bayesian_blocks`` and filter undersized gaps.

        Uses the event-time list directly when it has at most ``1e4``
        entries; otherwise falls back to the counts-per-bin array to keep
        the ``events`` fitness function tractable. Gap boundaries from
        :attr:`gap_int` (set by :meth:`frombin`) are fed in as protected
        edges so a single block never straddles a missing-data region.

        Args:
            p0: False-alarm probability passed to ``bayesian_blocks``.
        """

        lowest = self.time[0] - self.binsize[0] / 2
        highest = self.time[-1] + self.binsize[-1] / 2

        edges, mode = _run_event_bblock(
            self.ts, self.time, self.cts, self.lbins, self.rbins, lowest, highest, p0
        )
        self.edges, self.nblock, self.re_binsize = _finalize_block_edges(
            edges, lowest, highest, self.binsize, self.gap_int, mode=mode
        )
        self.block_res = {'edges': self.edges, 'nblock': self.nblock, 're_binsize': self.re_binsize}

    def calsnr(self):
        """Compute Poisson-Poisson SNR on raw bins and Bayesian blocks.

        Runs :meth:`bblock` first when block results are missing.
        Populates :attr:`re_exp`, :attr:`re_cts`, :attr:`re_bcts`,
        :attr:`snr`, :attr:`re_snr`, and :attr:`snr_res`.
        """

        if self.block_res is None:
            self.bblock()

        self.re_exp = calc_block_exposure(self.edges, self.bins, self.exp)
        self.re_cts, _ = np.histogram(self.ts, bins=self.edges)
        self.re_bcts, _ = np.histogram(self.bts, bins=self.edges)

        self.snr = calc_pp_snr(self.cts, self.bcts, self.backscale)
        self.re_snr = calc_pp_snr(self.re_cts, self.re_bcts, self.backscale)
        _mask_gap_block_snr(self.re_snr, self.edges, self.gap_int)

        self.snr_res = {
            'snr': self.snr,
            're_snr': self.re_snr,
            'cts': self.cts,
            'bcts': self.bcts,
            're_cts': self.re_cts,
            're_bcts': self.re_bcts,
        }

    def sorting(self, sigma=3, mp=True):
        """Classify raw bins and blocks into signal/background/bad by SNR.

        Runs :meth:`calsnr` first when SNR results are missing. Populates
        ``*_idx``/``*_int`` attributes plus :attr:`sort_res`. Also walks
        the per-block SNR to detect contiguous pulse intervals (see
        :func:`~.signal_util.detect_pulses_by_snr`), populating
        :attr:`pstart`, :attr:`pstop`, :attr:`pulse`, and
        ``sort_res['pulse']``.

        Args:
            sigma: Detection threshold in units of SNR.
            mp: When ``True``, keep multiple separate pulse intervals.
                When ``False``, collapse all intervals into one span.
        """

        if self.snr_res is None:
            self.calsnr()

        _apply_sorting(self, sigma, mp, include_ignore=False)

    def loop(self, p0=0.05, sigma=3, mp=True):
        """Run :meth:`bblock`, :meth:`calsnr`, and :meth:`sorting` in order.

        Args:
            p0: False-alarm probability for Bayesian blocks.
            sigma: Detection threshold for bin classification.
            mp: Forwarded to :meth:`sorting`'s pulse-interval detection;
                see there for details.
        """

        self.bblock(p0)
        self.calsnr()
        self.sorting(sigma, mp=mp)

    def save(self, savepath):
        """Dump stage results as JSON and write a two-panel diagnostic PDF.

        Creates ``savepath`` if missing. Writes ``ini_res``,
        ``block_res``, ``snr_res``, ``sort_res`` JSON files plus
        ``signal.pdf``, a two-panel figure rendered through
        :class:`~.signal_util.SignalPlotter` (total rate + Bayesian
        blocks on top, net rate + class-colored block SNR on the
        bottom).

        Args:
            savepath: Destination directory; created if absent.
        """

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.ini_res, savepath + '/ini_res.json')
        json_dump(self.block_res, savepath + '/block_res.json')
        json_dump(self.snr_res, savepath + '/snr_res.json')
        json_dump(self.sort_res, savepath + '/sort_res.json')

        re_exp = getattr(self, 're_exp', self.re_binsize)
        re_rate = self.re_cts / re_exp
        re_net = (self.re_cts - self.re_bcts * self.backscale) / re_exp
        _save_signal_plot(
            savepath,
            self.time,
            self.rate,
            self.net,
            self.edges,
            re_rate,
            re_net,
            self.re_snr,
            self.sigma,
            self.bins,
            gap_int=self.gap_int,
            bak=self.bak,
        )


class ggSignal:
    """Detect and sort signal bins in a Gaussian net light curve.

    Designed for data that has been background-subtracted upstream and
    whose per-bin uncertainties are already Gaussian. The class never
    performs background subtraction itself; the inputs are interpreted
    as net counts and net errors throughout. For raw-counts pipelines
    that handle background internally, see :class:`ppSignal` or
    :class:`pgSignal`.

    Attributes:
        ncts: Per-bin net counts.
        ncts_err: 1-sigma uncertainty on :attr:`ncts`.
        bins: Bin edges (length ``N + 1``).
        exp: Per-bin exposure times.
        time: Bin centers.
        net: :attr:`ncts` / :attr:`exp` (net rate).
        net_err: :attr:`ncts_err` / :attr:`exp`.
        ini_res, block_res, snr_res, sort_res: Stage result dicts populated
            by :meth:`bblock`, :meth:`calsnr`, and :meth:`sorting`.

    Example:
        >>> sig = ggSignal(ncts, ncts_err, bins)
        >>> sig.loop(p0=0.05, sigma=3)
        >>> sig.save('./out')

    Warning:
        Only apply to Gaussian-distributed net data.
    """

    def __init__(self, ncts, ncts_err, bins, exp=None):
        """Store arrays and derive net rates, errors, and bin geometry.

        ``NaN`` entries in ``ncts`` or ``ncts_err`` mark missing-data
        bins -- they are preserved verbatim (so :attr:`net` and
        :attr:`net_err` carry ``NaN`` at those positions and propagate
        naturally), and the merged gap intervals are recorded on
        :attr:`gap_int`.

        Args:
            ncts: Per-bin net counts matching bin count ``N``. ``NaN``
                entries mark bins with no valid observation.
            ncts_err: 1-sigma uncertainty on ``ncts``; same length as
                ``ncts``. ``NaN`` entries mark bins with no valid
                observation.
            bins: Bin edges (length ``N + 1``).
            exp: Per-bin exposure times; defaults to bin widths when
                ``None``.

        Raises:
            TypeError: If ``bins`` is not one element longer than ``ncts``,
                or if ``exp`` and ``bins`` have mismatched sizes, or any
                exposure exceeds its bin width.
        """

        self.ncts = np.array(ncts, dtype=float, copy=True)
        self.ncts_err = np.array(ncts_err, dtype=float, copy=True)
        if self.ncts_err.shape != self.ncts.shape:
            raise ValueError('expected ncts_err and ncts to have the same shape')
        if np.any(np.isinf(self.ncts)) or np.any(np.isinf(self.ncts_err)):
            raise ValueError('ncts and ncts_err must not contain inf')

        self.bins, self.lbins, self.rbins, self.binsize, self.exp = parse_bin_grid(
            bins, exp=exp, n_counts=self.ncts.size
        )

        self.time = (self.lbins + self.rbins) / 2
        # NaN at gap bins propagates from here
        self.net = self.ncts / self.exp
        self.net_err = self.ncts_err / self.exp

        nan_mask = np.isnan(self.ncts) | np.isnan(self.ncts_err)
        self.gap_int = _extract_gap_intervals(self.bins, nan_mask)

        self.ini_res = {
            'ncts': self.ncts,
            'ncts_err': self.ncts_err,
            'time': self.time,
            'net': self.net,
            'exp': self.exp,
            'bins': self.bins,
        }

        self.block_res = None
        self.snr_res = None
        self.sort_res = None

    def bblock(self, p0=0.05):
        """Run ``astropy.stats.bayesian_blocks`` and filter undersized gaps.

        Populates :attr:`edges`, :attr:`nblock`, :attr:`re_binsize`, and
        :attr:`block_res`. Gap bins (``NaN`` in :attr:`net`/:attr:`net_err`)
        are excluded before calling ``bayesian_blocks``, and their
        boundaries from :attr:`gap_int` are fed in as protected edges so
        a single block never straddles a missing-data region.

        Args:
            p0: False-alarm probability passed to ``bayesian_blocks``.
        """

        lowest = self.time[0] - self.binsize[0] / 2
        highest = self.time[-1] + self.binsize[-1] / 2

        valid_idx = np.where(
            np.isfinite(self.net) & np.isfinite(self.net_err) & (self.net_err > 0.0)
        )[0]
        if valid_idx.size < 2:
            edges = np.array([lowest, highest], dtype=float)
        else:
            edges = bayesian_blocks(
                self.time[valid_idx],
                self.net[valid_idx],
                self.net_err[valid_idx],
                fitness='measures',
                p0=p0,
            )

        self.edges, self.nblock, self.re_binsize = _finalize_block_edges(
            edges, lowest, highest, self.binsize, self.gap_int, mode='full'
        )
        self.block_res = {'edges': self.edges, 'nblock': self.nblock, 're_binsize': self.re_binsize}

    def calsnr(self):
        """Compute Gaussian SNR on both raw bins and Bayesian blocks.

        Runs :meth:`bblock` first when block results are missing. Bins
        with ``ncts_err <= 0`` are excluded from block counts, variance,
        and exposure; blocks overlapping ``NaN`` gaps propagate ``NaN``
        to counts, errors, and SNR with zero valid exposure. Populates
        :attr:`re_exp`, :attr:`re_ncts`, :attr:`re_ncts_err`,
        :attr:`snr`, :attr:`re_snr`, and :attr:`snr_res`.
        """

        if self.block_res is None:
            self.bblock()

        nan_bin = np.isnan(self.ncts) | np.isnan(self.ncts_err)
        valid_bin = np.isfinite(self.ncts) & np.isfinite(self.ncts_err) & (self.ncts_err > 0.0)
        eff_exp = np.where(valid_bin, self.exp, 0.0)
        self.re_exp = calc_block_exposure(self.edges, self.bins, eff_exp)

        # vectorized block aggregation excluding non-positive-error bins and propagating NaN gaps
        idx = np.searchsorted(self.time, self.edges, side='left')
        l_idx, r_idx = idx[:-1], idx[1:]

        cum_ncts = np.concatenate(([0.0], np.cumsum(np.where(valid_bin, self.ncts, 0.0))))
        cum_var = np.concatenate(([0.0], np.cumsum(np.where(valid_bin, self.ncts_err**2, 0.0))))
        cum_nan = np.concatenate(([0], np.cumsum(nan_bin)))

        has_nan = (cum_nan[r_idx] - cum_nan[l_idx]) > 0
        re_ncts = np.where(has_nan, np.nan, cum_ncts[r_idx] - cum_ncts[l_idx])
        re_ncts_err = np.where(
            has_nan,
            np.nan,
            np.sqrt(np.maximum(cum_var[r_idx] - cum_var[l_idx], 0.0)),
        )
        self.re_ncts = re_ncts
        self.re_ncts_err = re_ncts_err

        self.snr = calc_gauss_snr(self.ncts, self.ncts_err)
        self.re_snr = calc_gauss_snr(self.re_ncts, self.re_ncts_err)
        _mask_gap_block_snr(self.re_snr, self.edges, self.gap_int)

        self.snr_res = {
            'snr': self.snr,
            're_snr': self.re_snr,
            're_ncts': self.re_ncts,
            're_ncts_err': self.re_ncts_err,
        }

    def sorting(self, sigma=3, mp=True):
        """Classify raw bins and blocks into signal/background/bad by SNR.

        Runs :meth:`calsnr` first when SNR results are missing. Populates
        ``*_idx``/``*_int`` attributes plus :attr:`sort_res`. Also walks
        the per-block SNR to detect contiguous pulse intervals (see
        :func:`~.signal_util.detect_pulses_by_snr`), populating
        :attr:`pstart`, :attr:`pstop`, :attr:`pulse`, and
        ``sort_res['pulse']``.

        Args:
            sigma: Detection threshold in units of SNR.
            mp: When ``True``, keep multiple separate pulse intervals.
                When ``False``, collapse all intervals into one span.
        """

        if self.snr_res is None:
            self.calsnr()

        _apply_sorting(self, sigma, mp, include_ignore=False)

    def loop(self, p0=0.05, sigma=3, mp=True):
        """Run :meth:`bblock`, :meth:`calsnr`, and :meth:`sorting` in order.

        Args:
            p0: False-alarm probability for Bayesian blocks.
            sigma: Detection threshold for bin classification.
            mp: Forwarded to :meth:`sorting`'s pulse-interval detection;
                see there for details.
        """

        self.bblock(p0)
        self.calsnr()
        self.sorting(sigma, mp=mp)

    def save(self, savepath):
        """Dump stage results as JSON and write a two-panel diagnostic PDF.

        Creates ``savepath`` if missing. Writes ``ini_res``,
        ``block_res``, ``snr_res``, ``sort_res`` JSON files plus
        ``signal.pdf``, a two-panel figure rendered through
        :class:`~.signal_util.SignalPlotter` (net rate + Bayesian
        blocks on top, net rate + class-colored block SNR on the
        bottom; ggSignal passes ``net`` for both top and bottom curves
        since the input is already background-subtracted).

        Args:
            savepath: Destination directory; created if absent.
        """

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.ini_res, savepath + '/ini_res.json')
        json_dump(self.block_res, savepath + '/block_res.json')
        json_dump(self.snr_res, savepath + '/snr_res.json')
        json_dump(self.sort_res, savepath + '/sort_res.json')

        re_exp = getattr(self, 're_exp', self.re_binsize)
        re_net = np.divide(
            self.re_ncts,
            re_exp,
            out=np.full_like(self.re_ncts, np.nan, dtype=float),
            where=re_exp > 0,
        )
        _save_signal_plot(
            savepath,
            self.time,
            self.net,
            self.net,
            self.edges,
            re_net,
            re_net,
            self.re_snr,
            self.sigma,
            self.bins,
            gap_int=self.gap_int,
        )
