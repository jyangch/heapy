"""Read and process gamma-ray burst event FITS files from GBM, GECAM, and GRID.

Provides time-series extraction, spectral binning, light curve generation,
automatic background estimation, and OGIP-compliant PHA spectrum output.
The module exposes a generic ``Event`` base class and four instrument-specific
subclasses: ``gbmTTE``, ``gecamEVT``, ``gridTTE``, and ``gridgroundTTE``.

Example:
    from heapy.pipe.event import gbmTTE
    tte = gbmTTE(file='glg_tte_n0_bn210101_v00.fit')
    tte.lc_t1t2 = [-10, 60]
    tte.lc_binsize = 0.5
    tte.extract_curve(savepath='./curve')
"""

import copy
import os
from types import MappingProxyType
import warnings

from astropy import table, units
from astropy.io import fits
from astropy.time import Time
from astropy.units import UnitsWarning
from astropy.utils.metadata import MergeConflictWarning
import numpy as np
import plotly.graph_objs as go

from ..auto.signal import pgSignal
from ..data.retrieve import gbmRetrieve, gecamRetrieve, gridRetrieve
from ..temp.txx import pgTxx
from ..util.data import rebin, union
from ..util.plot import LIGHT_COLORS, check_ploter
from ..util.time import (
    fermi_met_to_utc,
    fermi_utc_to_met,
    gecam_met_to_utc,
    gecam_utc_to_met,
    grid_met_to_utc,
    grid_utc_to_met,
)
from ..util.tools import clear_memoized_property, memoized_property, validate_scalar
from .filter import Filter
from .pipe_util import (
    ExposureRebinCurveResult,
    build_rebin_grid,
    calc_met_ulp_tol,
    clear_curve_result,
    finalize_plotly_fig,
    format_slice_names,
    normalize_rebin_tranges,
    parse_range,
    plot_pipe_curves,
    plot_pipe_rebin_curve,
    validate_spec_slices,
)


class Event:
    """Base class for reading and processing photon event FITS files.

    Encapsulates event table I/O, time/energy filtering, light curve
    generation with automatic polynomial background estimation, and
    OGIP PHA spectrum extraction. Instrument-specific subclasses
    override ``_read``, ``chantype``, ``telescope``, ``instrument``, and
    ``timezero_utc`` to handle mission-dependent FITS layouts and
    time-system conversions.

    Attributes:
        colors: Ordered tuple of Plotly color strings used for multi-slice
            spectrum plots.
    """

    colors = LIGHT_COLORS
    _UNSET = object()
    _BS_DERIVED_PROPS = (
        'lc_bkg_rate',
        'lc_bkg_rate_err',
        'lc_bkg_cts',
        'lc_bkg_cts_err',
        'lc_net_rate',
        'lc_net_rate_err',
        'lc_net_cts',
        'lc_net_cts_err',
        'lc_net_ccts',
    )

    def __init__(self, file, random_seed=450001):
        """Initialize Event and read the FITS file.

        Args:
            file: Path to the event FITS file.
            random_seed: Seed for the per-instance ``np.random.Generator``
                used by :meth:`_sample_ch_energy` to assign continuous photon
                energies within their PI channels. The same seed makes
                two instances of the same input deterministically produce
                the same energy assignment regardless of intervening
                calls to the global ``np.random`` state. Pass ``None``
                to seed from OS entropy (non-reproducible).
        """

        self._file = file
        self._rng = np.random.default_rng(random_seed)

        self._read()

    @staticmethod
    def _read_fits_table(hdu_ext):
        """Read a FITS table extension while suppressing benign Astropy unit warnings."""

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UnitsWarning)
            warnings.simplefilter('ignore', MergeConflictWarning)

            return table.Table.read(hdu_ext)

    @staticmethod
    def _check_matching_ebounds(ebounds_list):
        """Verify that EBOUNDS tables in a multi-file load share identical channels."""

        if len(ebounds_list) <= 1:
            return
        ref = ebounds_list[0]
        ref_ch = np.asarray(ref['CHANNEL'], dtype=int)
        ref_emin = np.asarray(ref['E_MIN'], dtype=float)
        ref_emax = np.asarray(ref['E_MAX'], dtype=float)
        for ebound in ebounds_list[1:]:
            if not (
                np.array_equal(np.asarray(ebound['CHANNEL'], dtype=int), ref_ch)
                and np.allclose(np.asarray(ebound['E_MIN'], dtype=float), ref_emin)
                and np.allclose(np.asarray(ebound['E_MAX'], dtype=float), ref_emax)
            ):
                raise ValueError('EBOUNDS tables differ across input files')

    def _on_event_reload(self):

        clear_memoized_property(self)
        clear_curve_result(self, ExposureRebinCurveResult)

    def _read(self):

        if self._file is None:
            self._on_event_reload()

            return

        with fits.open(self._file) as hdu:
            cand_event = self._read_fits_table(hdu['EVENTS'])
            cand_ebound = self._read_fits_table(hdu['EBOUNDS'])
            cand_gti = self._read_fits_table(hdu['GTI'])
            hdr_ch = hdu['EBOUNDS'].header.get(
                'CHANTYPE', hdu['EVENTS'].header.get('CHANTYPE', None)
            )

        colnames = set(cand_event.colnames)
        if isinstance(hdr_ch, str) and hdr_ch.upper() in ('PHA', 'PI'):
            cand_ch = hdr_ch.upper()
            if cand_ch in colnames:
                cand_chantype = cand_ch
            elif 'PHA' in colnames:
                cand_chantype = 'PHA'
            elif 'PI' in colnames:
                cand_chantype = 'PI'
            else:
                cand_chantype = cand_ch
        elif 'PI' in colnames and 'PHA' not in colnames:
            cand_chantype = 'PI'
        else:
            cand_chantype = 'PHA'

        cand_filter = Filter(cand_event)

        self._event = cand_event
        self._ebound = cand_ebound
        self._gti = cand_gti
        self._chantype = cand_chantype
        self._filter = cand_filter
        self._filter_info = {'time': None, 'energy': None, 'tag': None}
        self._time_filter = None
        self._on_event_reload()

    def _clone_rng(self):

        cand_rng = np.random.Generator(type(self._rng.bit_generator)())
        cand_rng.bit_generator.state = copy.deepcopy(self._rng.bit_generator.state)

        return cand_rng

    def _sample_ch_energy(self, count, emin, emax, *, rng=None):

        active_rng = self._rng if rng is None else rng

        return emin + (emax - emin) * active_rng.random(count)

    def _ch_to_energy(self, pi, ch, e1, e2, *, rng=None):

        pi = np.asarray(pi, dtype=int)
        ch = np.asarray(ch, dtype=int)
        e1 = np.asarray(e1, dtype=float)
        e2 = np.asarray(e2, dtype=float)

        if ch.size == 0:
            raise ValueError('EBOUNDS channel table cannot be empty')
        if np.any(ch < 0):
            raise ValueError('EBOUNDS channel indices must be non-negative')

        max_ch = int(np.max(ch))
        ch_to_index = np.full(max_ch + 1, -1, dtype=int)
        ch_to_index[ch] = np.arange(len(ch))

        if pi.size == 0:
            return np.array([], dtype=float)

        if np.any((pi < 0) | (pi > max_ch)):
            raise ValueError('event channel index out of EBOUNDS range')

        indices = ch_to_index[pi]
        if np.any(indices < 0):
            raise ValueError('event channel index not present in EBOUNDS')

        e1_selected = e1[indices]
        e2_selected = e2[indices]

        return self._sample_ch_energy(len(pi), e1_selected, e2_selected, rng=rng)

    def _reload_with_attr(self, attr_name, new_value):

        old_value = getattr(self, attr_name)
        setattr(self, attr_name, new_value)
        try:
            self._read()
        except BaseException:
            setattr(self, attr_name, old_value)
            raise

    @property
    def file(self):

        return self._file

    @file.setter
    def file(self, new_file):

        self._reload_with_attr('_file', new_file)

    @property
    def event(self):

        return self._filter.evt

    @property
    def gti(self):
        """Return the merged good-time intervals as an (N, 2) array.

        Returns:
            Array of shape (N, 2) with columns ``[tstart, tstop]`` in
            mission elapsed time (MET) seconds, or an empty ``(0, 2)`` array
            when no GTI table is attached.
        """

        if self._gti is None or len(self._gti) == 0:
            return np.empty((0, 2), dtype=float)

        tstart = self._gti['START']
        tstop = self._gti['STOP']

        return union(np.vstack((tstart, tstop)).T)

    @property
    def ebound(self):

        return self._ebound

    @property
    def chantype(self):
        """Return the channel-type identifier string (``'PHA'`` or ``'PI'``)."""

        return getattr(self, '_chantype', 'PHA')

    @property
    def telescope(self):
        """Return the telescope (mission) name string."""

        return 'None'

    @property
    def instrument(self):
        """Return the instrument name string."""

        return 'None'

    @property
    def mintime(self):
        """Return the minimum event time in MET seconds."""

        return np.min(self._event['TIME'])

    @property
    def timezero(self):
        """Return the reference time in MET seconds.

        Falls back to :attr:`mintime` when no explicit value has been set
        through :meth:`filter_time` or when it was reset to ``None``.
        """

        try:
            _ = self._timezero
        except AttributeError:
            return self.mintime
        else:
            if self._timezero is not None:
                return self._timezero
            else:
                return self.mintime

    @property
    def timezero_utc(self):
        """Return the reference time as a UTC string, or ``None`` if unavailable."""

        return None

    def _update_filter(self, filter_info=None, *, time_filter=_UNSET, timezero=_UNSET):

        target_info = self._filter_info if filter_info is None else filter_info
        cand_filter = Filter(self._event)
        for expr in target_info.values():
            cand_filter.eval(expr)

        self._filter_info = dict(target_info)
        self._filter = cand_filter
        if time_filter is not self._UNSET:
            self._time_filter = time_filter
        if timezero is not self._UNSET:
            self._timezero = timezero
        clear_memoized_property(self)
        clear_curve_result(self, ExposureRebinCurveResult)

    def _utc_to_met(self, utc):
        """Convert a UTC string to mission elapsed time (MET) seconds.

        Subclasses override this hook to support ``timezero='YYYY-MM-...'``
        in :meth:`filter_time`. The base ``Event`` class has no associated
        mission, so it raises ``NotImplementedError``.

        Args:
            utc: UTC timestamp string in ISO-like format.

        Raises:
            NotImplementedError: Always, on the base class; subclasses
                must override this hook.
        """

        raise NotImplementedError(
            'UTC string timezero is not supported by the base Event class; '
            'use a mission-specific subclass.'
        )

    def slice_time(self, t1t2, timezero):
        """Trim the event table in-place to a time window relative to ``timezero``.

        Unlike :meth:`filter_time`, this permanently discards events outside
        ``[t1, t2]``, rebuilds the underlying :class:`Filter` view from the
        trimmed table, resets all active filters, and clears every cached
        property.

        Args:
            t1t2: Two-element sequence ``[t1, t2]`` in seconds relative to
                ``timezero``.
            timezero: Reference epoch in MET seconds used to convert
                ``t1t2`` into absolute event times.

        Raises:
            ValueError: If ``t1t2`` is neither a list nor a tuple, or if
                ``timezero`` is neither a ``float`` nor an ``int``.
        """

        t1, t2 = parse_range('t1t2', t1t2)
        timezero = validate_scalar('timezero', timezero, float)

        met_t1 = timezero + t1
        met_t2 = timezero + t2

        met_ts = self._event['TIME']
        flt = (met_ts >= met_t1) & (met_ts <= met_t2)
        self._event = self._event[flt]

        self._timezero = timezero
        self._time_filter = None
        for key in self._filter_info:
            self._filter_info[key] = None

        self._filter = Filter(self._event)

        clear_memoized_property(self)
        clear_curve_result(self, ExposureRebinCurveResult)

    def filter_time(self, t1t2=None, timezero=None):
        """Apply a reversible time filter to the event table.

        Passing ``None`` for ``t1t2`` removes the current time filter and
        restores all previously excluded events. ``timezero`` is stored
        and reused by every relative-time accessor; passing ``None`` resets
        it so :attr:`timezero` falls back to :attr:`mintime`.

        Args:
            t1t2: Two-element ``[t1, t2]`` in seconds relative to
                ``timezero``, or ``None`` to clear the filter.
            timezero: Reference epoch as MET seconds (``float`` / ``int``)
                or as a UTC string (converted via :meth:`_utc_to_met`).
                ``None`` falls back to :attr:`mintime`.

        Raises:
            ValueError: If ``t1t2`` is not a list, tuple, or ``None``, or
                if ``timezero`` is not a number, string, or ``None``.
            NotImplementedError: If ``timezero`` is a string and the
                concrete subclass does not implement :meth:`_utc_to_met`.
        """

        t1t2 = parse_range('t1t2', t1t2, allow_none=True)

        if isinstance(timezero, str):
            timezero = self._utc_to_met(timezero)
        else:
            timezero = validate_scalar('timezero', timezero, float, allow_none=True)

        eff_timezero = self.mintime if timezero is None else timezero
        if t1t2 is None:
            expr = None
        else:
            t1, t2 = t1t2
            met_t1 = eff_timezero + t1
            met_t2 = eff_timezero + t2
            expr = f'(TIME >= {met_t1}) & (TIME <= {met_t2})'

        cand_info = dict(self._filter_info)
        cand_info['time'] = expr
        self._update_filter(cand_info, time_filter=t1t2, timezero=timezero)

    def filter_energy(self, e1e2=None):
        """Apply a reversible energy filter to the event table.

        Passing ``None`` removes the current energy filter.

        Args:
            e1e2: Two-element list ``[e1, e2]`` in keV, or ``None`` to
                clear the filter.

        Raises:
            ValueError: If ``e1e2`` is neither a list nor ``None``.
        """

        if not isinstance(e1e2, (list, tuple, type(None))):
            raise ValueError('e1e2 is expected to be list, tuple, or None')

        if e1e2 is None:
            expr = None
        else:
            e1, e2 = e1e2
            expr = f'(ENERGY >= {e1}) & (ENERGY <= {e2})'

        cand_info = dict(self._filter_info)
        cand_info['energy'] = expr
        self._update_filter(cand_info)

    def _filter_channel_range(self, key, col_name, p1p2):

        if not isinstance(p1p2, (list, tuple, type(None))):
            raise ValueError('p1p2 is expected to be list or None')

        if p1p2 is None:
            expr = None
        else:
            p1, p2 = p1p2
            expr = f'({col_name} >= {p1}) & ({col_name} <= {p2})'

        cand_info = dict(self._filter_info)
        cand_info[key] = expr
        self._update_filter(cand_info)

    def filter(self, expr):
        """Apply an arbitrary boolean expression filter to the event table.

        The expression is evaluated against the event table column names,
        e.g. ``'(ENERGY > 10) & (ENERGY < 300)'``. Passing ``None``
        removes the tag filter.

        Args:
            expr: Boolean expression string compatible with
                ``astropy.table.Table`` evaluation, or ``None`` to clear.
        """

        cand_info = dict(self._filter_info)
        cand_info['tag'] = expr
        self._update_filter(cand_info)

    @property
    def filter_info(self):

        return self._filter_info

    @memoized_property()
    def _time_filter_bounds(self):

        if self._filter_info['time'] is None:
            return (
                float(np.min(self._event['TIME']) - self.timezero),
                float(np.max(self._event['TIME']) - self.timezero),
            )
        else:
            return tuple(self._time_filter)

    @property
    def time_filter(self):
        """Return a copy of the active time-filter window ``[t1, t2]`` in seconds.

        When no time filter has been set, returns the full span of the
        event table relative to ``timezero``. Mutating the returned list
        does not modify this instance; use :meth:`filter_time` to update it.
        """

        return list(self._time_filter_bounds)

    @memoized_property()
    def _ts(self):

        return np.array(self._event['TIME'], dtype=float) - self.timezero

    def _resolve_channel_column(self, evt_table):

        declared = str(self.chantype).upper()
        if declared in evt_table.colnames:
            return declared

        fallback = 'PI' if declared == 'PHA' else 'PHA'
        if fallback in evt_table.colnames:
            # base Event can fall back when header disagrees with table columns;
            # mission subclasses overriding chantype must fail loudly instead
            if type(self).chantype is Event.chantype:
                return fallback

            raise KeyError(
                f'{type(self).__name__} declares chantype={declared!r}, '
                f'but event table has no {declared!r} column'
            )

        raise KeyError(f'event table has neither {declared!r} nor {fallback!r} column')

    def _read_channel_column(self, evt_table):

        return np.array(evt_table[self._resolve_channel_column(evt_table)], dtype=int)

    @memoized_property()
    def _pha(self):

        return self._read_channel_column(self._event)

    @memoized_property()
    def _dtime(self):

        return np.array(self._event['DEAD_TIME'], dtype=float)

    @memoized_property()
    def ts(self):
        """Return filtered event times in seconds relative to ``timezero``."""

        return np.array(self.event['TIME'], dtype=float) - self.timezero

    @memoized_property()
    def pha(self):
        """Return filtered pulse-height channel indices as integers."""

        return self._read_channel_column(self.event)

    @memoized_property()
    def channel(self):
        """Return detector channel numbers from the EBOUNDS table."""

        return np.array(self.ebound['CHANNEL'], dtype=int)

    @memoized_property()
    def channel_emin(self):
        """Return lower energy boundary of each channel in keV."""

        return np.array(self.ebound['E_MIN'], dtype=float)

    @memoized_property()
    def channel_emax(self):
        """Return upper energy boundary of each channel in keV.

        Every ``channel_*`` property maps directly to the corresponding
        column of the EBOUNDS HDU: ``channel`` (integer indices),
        ``channel_emin``, and ``channel_emax`` (both in keV).
        """

        return np.array(self.ebound['E_MAX'], dtype=float)

    @property
    def lc_t1t2(self):
        """Return a copy of the light curve time window ``[t1, t2]`` in seconds.

        Falls back to ``time_filter`` when ``_lc_t1t2`` has not been set
        or is ``None``. Mutating the returned list does not modify this
        instance; assign via the ``lc_t1t2`` setter to update it.
        """

        if getattr(self, '_lc_t1t2', None) is not None:
            return list(self._lc_t1t2)
        else:
            return self.time_filter

    @lc_t1t2.setter
    def lc_t1t2(self, new_lc_t1t2):

        self._lc_t1t2 = parse_range('lc_t1t2', new_lc_t1t2, allow_none=True)
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def spec_t1t2(self):
        """Return a copy of the spectrum extraction window ``[t1, t2]`` in seconds.

        Falls back to ``time_filter`` when ``_spec_t1t2`` has not been set
        or is ``None``. Mutating the returned list does not modify this
        instance; assign via the ``spec_t1t2`` setter to update it.
        """

        if getattr(self, '_spec_t1t2', None) is not None:
            return list(self._spec_t1t2)
        else:
            return self.time_filter

    @spec_t1t2.setter
    def spec_t1t2(self, new_spec_t1t2):

        self._spec_t1t2 = parse_range('spec_t1t2', new_spec_t1t2, allow_none=True)

    @property
    def lc_interval(self):
        """Return the total duration of the light curve window in seconds."""

        return self.lc_t1t2[1] - self.lc_t1t2[0]

    @property
    def spec_interval(self):
        """Return the total duration of the spectrum extraction window in seconds."""

        return self.spec_t1t2[1] - self.spec_t1t2[0]

    @property
    def lc_binsize(self):
        """Return the light curve bin width in seconds.

        Defaults to ``lc_interval / 300`` (300 bins across the window)
        when not explicitly set.
        """

        try:
            _ = self._lc_binsize
        except AttributeError:
            return self.lc_interval / 300
        else:
            if self._lc_binsize is not None:
                return self._lc_binsize
            else:
                return self.lc_interval / 300

    @lc_binsize.setter
    def lc_binsize(self, new_lc_binsize):

        self._lc_binsize = validate_scalar(
            'lc_binsize', new_lc_binsize, float, allow_none=True, gt=0.0
        )
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def lc_params(self):
        """Return the light-curve cache key as ``(lc_t1t2, lc_binsize)``."""

        return (self.lc_t1t2, self.lc_binsize)

    @property
    def _lc_cache_params(self):

        return (*self.lc_params, self.timezero)

    @property
    def spec_binsize(self):
        """Return the per-channel background fitting bin width in seconds.

        Defaults to ``spec_interval / 200`` when not explicitly set.
        """

        try:
            _ = self._spec_binsize
        except AttributeError:
            return self.spec_interval / 200
        else:
            if self._spec_binsize is not None:
                return self._spec_binsize
            else:
                return self.spec_interval / 200

    @spec_binsize.setter
    def spec_binsize(self, new_spec_binsize):

        self._spec_binsize = validate_scalar(
            'spec_binsize', new_spec_binsize, float, allow_none=True, gt=0.0
        )

    @property
    def spec_params(self):
        """Return the spectrum cache key as ``(spec_t1t2, spec_binsize)``."""

        return (self.spec_t1t2, self.spec_binsize)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_ts(self):
        """Return event times within the light curve window in seconds."""

        idx = (self.ts >= self.lc_t1t2[0]) & (self.ts <= self.lc_t1t2[1])

        return self.ts[idx]

    @memoized_property(lambda self: self.spec_params)
    def spec_ts(self):
        """Return unfiltered event times within the spectrum window in seconds."""

        idx = (self._ts >= self.spec_t1t2[0]) & (self._ts <= self.spec_t1t2[1])

        return self._ts[idx]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_pha(self):
        """Return PHA channel indices for events within the light curve window."""

        idx = (self.ts >= self.lc_t1t2[0]) & (self.ts <= self.lc_t1t2[1])

        return self.pha[idx]

    @memoized_property(lambda self: self.spec_params)
    def spec_pha(self):
        """Return unfiltered PHA channel indices within the spectrum window."""

        idx = (self._ts >= self.spec_t1t2[0]) & (self._ts <= self.spec_t1t2[1])

        return self._pha[idx]

    def calc_exposure(self, bin_list, dead=True):
        """Compute net exposure times for a list of time bins.

        Sums dead-time corrections from the ``DEAD_TIME`` column of the
        unfiltered event table when present and ``dead=True``. Dead times
        are stored in microseconds and are converted to seconds before
        subtraction.

        Args:
            bin_list: Array-like of shape (N, 2) with ``[tstart, tstop]``
                pairs in seconds relative to ``timezero``.
            dead: If ``True``, subtract dead-time from each bin's duration
                when the event table contains a ``DEAD_TIME`` column.

        Returns:
            1-D array of net exposure times in seconds with length N.
        """

        bin_arr = np.asarray(bin_list, dtype=float)
        if bin_arr.size == 0:
            return np.array([], dtype=float)
        if bin_arr.ndim == 1:
            if bin_arr.size != 2:
                raise ValueError('bin_list must have shape (N, 2) or (2,)')
            bin_arr = bin_arr.reshape(1, 2)
        elif bin_arr.ndim != 2 or bin_arr.shape[1] != 2:
            raise ValueError(f'bin_list must have shape (N, 2), got {bin_arr.shape}')

        if not np.all(np.isfinite(bin_arr)):
            raise ValueError('bin_list must contain only finite bounds')

        lbins = bin_arr[:, 0]
        rbins = bin_arr[:, 1]
        binsize = rbins - lbins
        if np.any(binsize <= 0.0):
            raise ValueError('every bin in bin_list must satisfy left < right')

        if not dead or 'DEAD_TIME' not in self._event.colnames:
            return binsize.copy()

        ts = self._ts
        dtime = self._dtime
        if ts.size == 0:
            return binsize.copy()

        if ts.size > 1 and np.any(ts[1:] < ts[:-1]):
            order = np.argsort(ts)
            ts = ts[order]
            dtime = dtime[order]

        max_dt = 1e-6 * float(np.max(dtime)) if dtime.size > 0 else 0.0
        cum_dt = np.concatenate(([0.0], np.cumsum(dtime, dtype=float)))
        l_idx = np.searchsorted(ts, lbins, side='left')
        r_idx = np.searchsorted(ts, rbins, side='left')
        # events more than max_dt before rbins have their full deadtime inside [left, right];
        # only tail events near rbins and preceding events within max_dt of lbins need clipping
        m_idx = np.searchsorted(ts, np.maximum(lbins, rbins - max_dt), side='left')
        m_idx = np.clip(m_idx, l_idx, r_idx)
        pre_idx = np.searchsorted(ts, lbins - max_dt, side='left')

        dead_time = 1e-6 * (cum_dt[m_idx] - cum_dt[l_idx])
        tail_bins = np.flatnonzero(r_idx > m_idx)
        for bin_idx in tail_bins:
            start_idx, end_idx = int(m_idx[bin_idx]), int(r_idx[bin_idx])
            tail_dt = np.minimum(
                1e-6 * dtime[start_idx:end_idx], rbins[bin_idx] - ts[start_idx:end_idx]
            )
            dead_time[bin_idx] += float(np.sum(np.maximum(tail_dt, 0.0)))

        lead_bins = np.flatnonzero(l_idx > pre_idx)
        for bin_idx in lead_bins:
            pre_start, start_idx = int(pre_idx[bin_idx]), int(l_idx[bin_idx])
            lead_end = np.minimum(
                ts[pre_start:start_idx] + 1e-6 * dtime[pre_start:start_idx], rbins[bin_idx]
            )
            dead_time[bin_idx] += float(np.sum(np.maximum(lead_end - lbins[bin_idx], 0.0)))

        return np.clip(binsize - dead_time, 0.0, binsize)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bins(self):
        """Return the light curve bin edges array in seconds."""

        return np.arange(self.lc_t1t2[0], self.lc_t1t2[1] + 1e-9 * self.lc_binsize, self.lc_binsize)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bin_list(self):
        """Return light curve bin boundaries as an (N, 2) array in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return np.vstack((lbins, rbins)).T

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_exps(self):
        """Return light curve bin exposures in seconds (no dead-time correction)."""

        return self.calc_exposure(self.lc_bin_list, dead=False)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_time(self):
        """Return light curve bin center times in seconds."""

        return np.mean(self.lc_bin_list, axis=1)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_time_err(self):
        """Return half-widths of light curve bins in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return (rbins - lbins) / 2

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_cts(self):
        """Return source counts per light curve bin."""

        return np.histogram(self.lc_ts, bins=self.lc_bins)[0]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_cts_err(self):
        """Return Poisson 1-sigma uncertainties on source counts per bin."""

        return np.sqrt(self.lc_src_cts)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_rate(self):
        """Return source count rate per light curve bin in counts per second."""

        return self.lc_src_cts / self.lc_exps

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_rate_err(self):
        """Return 1-sigma uncertainties on source count rate in counts per second."""

        return self.lc_src_cts_err / self.lc_exps

    @staticmethod
    def _parse_bs_ignore(new_bs_ignore):
        """Validate and copy background-fit ignore intervals into nested float pairs."""

        if new_bs_ignore is None:
            return None

        if not isinstance(new_bs_ignore, (list, tuple)):
            raise ValueError('bs_ignore is expected to be list or None')

        if len(new_bs_ignore) == 0:
            return []

        if (
            len(new_bs_ignore) == 2
            and not isinstance(new_bs_ignore[0], (list, tuple))
            and not isinstance(new_bs_ignore[1], (list, tuple))
        ):
            return [parse_range('bs_ignore', new_bs_ignore)]

        return [parse_range('bs_ignore', pair) for pair in new_bs_ignore]

    @property
    def bs_ignore(self):
        """Return a copy of the background-fit ignore intervals, or ``None``.

        Each element of the list is a ``[t1, t2]`` interval (in seconds
        relative to ``timezero``) that will be excluded from the polynomial
        background fit. Mutating the returned list or its inner pairs does
        not modify this instance; assign via the ``bs_ignore`` setter to
        update it.
        """

        raw_ignore = getattr(self, '_bs_ignore', None)

        if raw_ignore is None:
            return None

        return [list(item) if isinstance(item, (list, tuple)) else item for item in raw_ignore]

    @bs_ignore.setter
    def bs_ignore(self, new_bs_ignore):

        self._bs_ignore = self._parse_bs_ignore(new_bs_ignore)
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def bs_p0(self):
        """Return the background-fit significance threshold p0 (default 0.05)."""

        try:
            _ = self._bs_p0
        except AttributeError:
            return 0.05
        else:
            return self._bs_p0

    @bs_p0.setter
    def bs_p0(self, new_bs_p0):

        self._bs_p0 = validate_scalar('bs_p0', new_bs_p0, float, gt=0.0, lt=1.0)
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def bs_sigma(self):
        """Return the background-fit outlier rejection threshold in sigma (default 3)."""

        try:
            _ = self._bs_sigma
        except AttributeError:
            return 3
        else:
            return self._bs_sigma

    @bs_sigma.setter
    def bs_sigma(self, new_bs_sigma):

        self._bs_sigma = validate_scalar('bs_sigma', new_bs_sigma, float, gt=0.0)
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def bs_deg(self):
        """Return the forced polynomial degree for background fitting, or ``None``.

        When ``None``, the degree is chosen automatically by ``pgSignal``.
        """

        try:
            _ = self._bs_deg
        except AttributeError:
            return None
        else:
            return self._bs_deg

    @bs_deg.setter
    def bs_deg(self, new_bs_deg):

        self._bs_deg = validate_scalar('bs_deg', new_bs_deg, int, allow_none=True, ge=0)
        clear_curve_result(self, ExposureRebinCurveResult)

    @property
    def lc_bs_params(self):
        """Return the background-fit cache key as a tuple of all bs inputs."""

        return (
            self.lc_t1t2,
            self.lc_binsize,
            self.bs_ignore,
            self.bs_p0,
            self.bs_sigma,
            self.bs_deg,
        )

    @property
    def _lc_bs_cache_params(self):

        return (*self.lc_bs_params, self.timezero)

    def _fit_lc_bs(self):

        bs = pgSignal(self.lc_ts, self.lc_bins, self.lc_exps, self.bs_ignore)
        bs.loop(p0=self.bs_p0, sigma=self.bs_sigma, deg=self.bs_deg)

        return bs

    def calc_autobs(self):
        """Run automatic polynomial background estimation for the light curve.

        Fits a polynomial background to the light curve using ``pgSignal``,
        whose ``loop()`` internally runs the drpls-seeded then
        polynomial-seeded two-pass sequence. On success, updates ``_lc_bs``
        and ``lc_bs``, invalidates all background- and net-derived light
        curve caches, and clears any stale rebinned light curve results.
        """

        bs = self._fit_lc_bs()
        self._lc_bs = bs
        clear_memoized_property(self, 'lc_bs', *self._BS_DERIVED_PROPS)
        clear_curve_result(self, ExposureRebinCurveResult)
        self._pending_lc_bs = bs
        try:
            _ = self.lc_bs
        finally:
            vars(self).pop('_pending_lc_bs', None)

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_bs(self):
        """Return the ``pgSignal`` background-fit result, computing it if needed."""

        pending = vars(self).pop('_pending_lc_bs', None)

        if pending is not None:
            return pending

        bs = self._fit_lc_bs()
        self._lc_bs = bs

        return bs

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_bkg_rate(self):
        """Return background count rate at light curve bin centers in counts per second."""

        return self.lc_bs.bak

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_bkg_rate_err(self):
        """Return 1-sigma uncertainty on background rate in counts per second."""

        return self.lc_bs.bak_err

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_bkg_cts(self):
        """Return background counts per light curve bin."""

        return self.lc_bkg_rate * self.lc_exps

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_bkg_cts_err(self):
        """Return 1-sigma uncertainty on background counts per light curve bin."""

        return self.lc_bkg_rate_err * self.lc_exps

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_net_rate(self):
        """Return background-subtracted net count rate in counts per second."""

        return self.lc_src_rate - self.lc_bkg_rate

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_net_rate_err(self):
        """Return 1-sigma uncertainty on net count rate in counts per second."""

        return np.sqrt(self.lc_src_rate_err**2 + self.lc_bkg_rate_err**2)

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_net_cts(self):
        """Return net (background-subtracted) counts per light curve bin."""

        return self.lc_net_rate * self.lc_exps

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_net_cts_err(self):
        """Return 1-sigma uncertainty on net counts per light curve bin."""

        return self.lc_net_rate_err * self.lc_exps

    @memoized_property(lambda self: self._lc_bs_cache_params)
    def lc_net_ccts(self):
        """Return cumulative net counts over the light curve bins."""

        return np.cumsum(self.lc_net_cts)

    def extract_curve(
        self, savepath='./curve', autobs=True, show=False, save=True, ploter='plotly'
    ):
        """Extract and save the light curve and its companion JSON data.

        Generates a source light curve plot and, when ``autobs`` is enabled,
        overlays the polynomial background model and writes a separate
        cumulative net-counts plot. Saves ``.html`` (``ploter='plotly'``) or
        ``.pdf`` (``ploter='matplotlib'``) together with matching ``.json``
        data files under ``savepath``.

        Args:
            savepath: Directory where output files are written.
            autobs: If ``True``, compute the automatic polynomial background
                and overlay it on the light curve.
            show: If ``True``, display plots interactively.
            save: If ``True``, save the plots and JSON data to disk.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is not ``'plotly'`` or ``'matplotlib'``.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if save and not os.path.exists(savepath):
            os.makedirs(savepath)

        if save and autobs:
            self.lc_bs.save(savepath=savepath + '/pgsignal')

        series = [
            {
                'x': self.lc_time,
                'y': self.lc_src_rate,
                'y_err': self.lc_src_rate_err,
                'mode': 'lines+markers',
                'name': 'source lightcurve',
            }
        ]
        lc_data = {
            'src': {
                'x': self.lc_time,
                'y': self.lc_src_rate,
                'y_e': self.lc_src_rate_err,
            }
        }

        if autobs:
            series.append(
                {
                    'x': self.lc_time,
                    'y': self.lc_bkg_rate,
                    'y_err': self.lc_bkg_rate_err,
                    'mode': 'lines+markers',
                    'name': 'background lightcurve',
                }
            )
            lc_data['bkg'] = {
                'x': self.lc_time,
                'y': self.lc_bkg_rate,
                'y_e': self.lc_bkg_rate_err,
            }

        plot_pipe_curves(
            series,
            f'Time since {self.timezero_utc} (s)',
            f'Counts per second (binsize={self.lc_binsize} s)',
            ploter=ploter,
            save_stem=savepath + '/lc' if save else None,
            show=show,
            fig_data=lc_data,
        )

        if autobs and save:
            plot_pipe_curves(
                [
                    {
                        'x': self.lc_time,
                        'y': self.lc_net_ccts,
                        'mode': 'lines',
                        'name': 'net cumulated counts',
                    }
                ],
                f'Time since {self.timezero_utc} (s)',
                f'Cumulated counts (binsize={self.lc_binsize} s)',
                ploter=ploter,
                save_stem=savepath + '/cum_lc',
                fig_data={'cum': {'x': self.lc_time, 'y': self.lc_net_ccts}},
            )

    def calculate_txx(
        self,
        mp=True,
        xx=0.9,
        pulse=None,
        lbkg=None,
        rbkg=None,
        savepath='./curve/duration',
    ):
        """Compute the Txx duration of a burst from the light curve.

        Runs ``pgTxx`` to detect the pulse, then computes the interval
        enclosing a fraction ``xx`` of the total counts. Results are
        saved to ``savepath``.

        Args:
            mp: If ``True``, use multi-peak pulse-finding mode.
            xx: Fraction of total counts to enclose; e.g. 0.9 for T90.
            pulse: Manual override for the pulse interval(s). Either a single
                ``[pstart, pstop]`` pair or a list of such pairs (``[]`` clears
                the pulse to "none detected"); ``None`` uses the pulse detected
                by ``find_pulse``.
            lbkg: Left background window ``[t1, t2]``, or ``None`` to use
                the automatically determined window.
            rbkg: Right background window ``[t1, t2]``, or ``None`` to use
                the automatically determined window.
            savepath: Directory where duration results are written.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        txx = pgTxx(self.lc_ts, self.lc_bins, self.lc_exps, self.bs_ignore)
        txx.find_pulse(p0=self.bs_p0, sigma=self.bs_sigma, deg=self.bs_deg, mp=mp)
        txx.calculate(xx=xx, pulse=pulse, lbkg=lbkg, rbkg=rbkg)
        txx.save(savepath=savepath)

    def extract_rebin_curve(
        self,
        tranges=None,
        stat='pgstat',
        min_sigma=None,
        min_evt=None,
        max_bin=None,
        savepath='./curve',
        loglog=False,
        step=False,
        show=False,
        ploter='plotly',
    ):
        """Rebin the net light curve and save the figure and JSON data.

        Bins are adaptively merged within each time range in ``tranges``
        until the significance criterion is met. The rebinned net count
        rate is plotted as ``rebin_lc.html`` (``ploter='plotly'``) or
        ``rebin_lc.pdf`` (``ploter='matplotlib'``) alongside
        ``rebin_lc.json`` under ``savepath``.

        Args:
            tranges: List of ``[t1, t2]`` windows in seconds within which
                rebinning is applied. A single ``[t1, t2]`` list is also
                accepted. Defaults to the full light curve range.
            stat: Rebinning statistic; passed to ``rebin()`` (e.g.
                ``'pgstat'``, ``'cstat'``).
            min_sigma: Minimum signal-to-noise ratio per merged bin, or
                ``None`` to skip this criterion.
            min_evt: Minimum net counts required to complete a merged bin, or
                ``None`` to skip this criterion.
            max_bin: Number of raw bins that forces a merge, or ``None`` for
                no limit. Any trailing remainder is folded into the last
                accepted bin.
            savepath: Directory where output files are written.
            loglog: If ``True``, use logarithmic axes on both the time and
                rate axes.
            step: If ``True``, overlay a step-function representation of
                the rebinned light curve.
            show: If ``True``, display the plot interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is unsupported or ``tranges`` is not a
                valid list of ``[t1, t2]`` ranges.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if len(self.lc_bin_list) == 0:
            raise ValueError('no light curve bins available to rebin')

        default_span = [
            float(np.min(self.lc_bin_list[:, 0])),
            float(np.max(self.lc_bin_list[:, 1])),
        ]
        tranges = normalize_rebin_tranges(tranges, default_span=default_span)
        tol = max(1e-6 * self.lc_binsize, calc_met_ulp_tol(self.timezero))

        rebin_lists, src_rects_list, src_rects_err_list = [], [], []
        bkg_rebcts_list, bkg_rebcts_err_list = [], []

        for trange in tranges:
            idx = (self.lc_bin_list[:, 0] >= trange[0] - tol) & (
                self.lc_bin_list[:, 1] <= trange[1] + tol
            )
            if not np.any(idx):
                continue

            new_bins, new_cts, new_cts_err, new_bcts, new_bcts_err = rebin(
                self.lc_bin_list[idx],
                stat,
                self.lc_src_cts[idx],
                cts_err=self.lc_src_cts_err[idx],
                bcts=self.lc_bkg_cts[idx],
                bcts_err=self.lc_bkg_cts_err[idx],
                min_sigma=min_sigma,
                min_evt=min_evt,
                max_bin=max_bin,
                backscale=1,
            )

            rebin_lists.append(new_bins)
            src_rects_list.append(new_cts)
            src_rects_err_list.append(new_cts_err)
            bkg_rebcts_list.append(new_bcts)
            bkg_rebcts_err_list.append(new_bcts_err)

        if not rebin_lists:
            raise ValueError('no light curve bins fall within the selected tranges')

        lc_rebin_list = np.vstack(rebin_lists)
        lc_src_rects = np.hstack(src_rects_list)
        lc_src_rects_err = np.hstack(src_rects_err_list)
        lc_bkg_rebcts = np.hstack(bkg_rebcts_list)
        lc_bkg_rebcts_err = np.hstack(bkg_rebcts_err_list)

        lc_retime, lc_rebinsize, lc_retime_err, lc_retime_step = build_rebin_grid(lc_rebin_list)
        lc_reexps = self.calc_exposure(lc_rebin_list, dead=False)
        lc_net_rects = lc_src_rects - lc_bkg_rebcts
        lc_net_rects_err = np.sqrt(lc_src_rects_err**2 + lc_bkg_rebcts_err**2)
        lc_net_rerate = lc_net_rects / lc_reexps
        lc_net_rerate_err = lc_net_rects_err / lc_reexps
        lc_net_rerate_step = np.repeat(lc_net_rerate, 2)

        result = ExposureRebinCurveResult(
            lc_rebin_list=lc_rebin_list,
            lc_reexps=lc_reexps,
            lc_src_rects=lc_src_rects,
            lc_src_rects_err=lc_src_rects_err,
            lc_bkg_rebcts=lc_bkg_rebcts,
            lc_bkg_rebcts_err=lc_bkg_rebcts_err,
            lc_retime=lc_retime,
            lc_rebinsize=lc_rebinsize,
            lc_retime_err=lc_retime_err,
            lc_net_rects=lc_net_rects,
            lc_net_rects_err=lc_net_rects_err,
            lc_net_rerate=lc_net_rerate,
            lc_net_rerate_err=lc_net_rerate_err,
            lc_retime_step=lc_retime_step,
            lc_net_rerate_step=lc_net_rerate_step,
        )
        self.__dict__.update(vars(result))

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        plot_pipe_rebin_curve(
            self.lc_rebin_list,
            self.lc_retime,
            self.lc_retime_err,
            self.lc_net_rerate,
            self.lc_net_rerate_err,
            f'Time since {self.timezero_utc} (s)',
            'Counts per second',
            ploter=ploter,
            step=step,
            loglog=loglog,
            save_stem=savepath + '/rebin_lc',
            show=show,
        )

    def _validate_spec_slices(self, spec_slices, require_in_window=False):

        window = self.spec_t1t2 if require_in_window else None

        return validate_spec_slices(spec_slices, window=window)

    @property
    def spec_slices(self):
        """Return the list of ``[t1, t2]`` spectral time slices in seconds.

        Defaults to ``[time_filter]`` when ``spec_slices`` has not been set.
        """

        try:
            return self._spec_slices
        except AttributeError:
            return [self.time_filter]

    @spec_slices.setter
    def spec_slices(self, new_spec_slices):

        if not isinstance(new_spec_slices, list) or len(new_spec_slices) == 0:
            raise ValueError('not expected spec_slices type')
        if not all(isinstance(pair, list) for pair in new_spec_slices):
            raise ValueError('not expected spec_slices type')
        self._validate_spec_slices(new_spec_slices, require_in_window=False)
        self._spec_slices = [list(pair) for pair in new_spec_slices]

    def _extract_src_phaii(self, spec_slices):

        lslices, rslices = self._validate_spec_slices(spec_slices, require_in_window=False)
        num_slices = len(lslices)
        num_channels = len(self.channel)

        phaii = np.zeros([num_slices, num_channels], dtype=float)

        # map arbitrary (possibly non-contiguous) EBOUNDS channel IDs to column indices;
        # count from full unfiltered self._ts/self._pha to match calc_exposure()
        ch = self.channel
        order = np.argsort(ch)
        ch_sorted = ch[order]
        ts_all = self._ts
        pha_all = self._pha

        for i, (left, right) in enumerate(zip(lslices, rslices, strict=False)):
            pii = pha_all[(ts_all >= left) & (ts_all < right)]
            if pii.size == 0:
                continue
            pos = np.searchsorted(ch_sorted, pii)
            valid = (pos < ch_sorted.size) & (ch_sorted[np.minimum(pos, ch_sorted.size - 1)] == pii)
            if np.any(valid):
                col_idx = order[pos[valid]]
                phaii[i, :] = np.bincount(col_idx, minlength=num_channels)

        return phaii

    def _build_pha_fits(self, pha, pha_err, exp, tstart, tstop, file_name, poisson=False):

        hdr = fits.Header()
        hdr['HDUCLASS'] = ('OGIP', 'Format conforms to OGIP/GSFC conventions')
        hdr['HDUVERS'] = ('1.2.1', 'Version of format (OGIP memo OGIP-92-007)')
        hdr['FILENAME'] = (f'{file_name}', 'name of this file')
        hdr['AUTHOR'] = ('Jun Yang', 'author of this file')
        hdr['EMAIL'] = ('jyang@smail.nju.edu.cn', 'email of author')
        hdr['DATE'] = (Time.now().isot, 'file generated date')
        primary_hdu = fits.PrimaryHDU(header=hdr)

        # source spectra carry integer Poisson counts ('J', POISSERR=True);
        # background spectra carry float fitted counts + STAT_ERR ('E', POISSERR=False)
        channel_field = fits.Column(name='CHANNEL', array=self.channel, format='I')
        if poisson:
            counts_arr = np.rint(pha).astype(np.int32)
            counts_field = fits.Column(name='COUNTS', array=counts_arr, format='J', unit='count')
            fields = [channel_field, counts_field]
        else:
            counts_field = fits.Column(name='COUNTS', array=pha, format='E', unit='count')
            stat_err_field = fits.Column(name='STAT_ERR', array=pha_err, format='E', unit='count')
            fields = [channel_field, counts_field, stat_err_field]
        spectrum_hdu = fits.BinTableHDU.from_columns(fields)

        spectrum_hdu.header['TTYPE1'] = ('CHANNEL', 'label for field 1')
        spectrum_hdu.header['TFORM1'] = ('I', 'data format of field: 2-byte INTEGER')
        spectrum_hdu.header['TTYPE2'] = ('COUNTS', 'label for field 2')
        if poisson:
            spectrum_hdu.header['TFORM2'] = ('J', 'data format of field: 4-byte INTEGER')
        else:
            spectrum_hdu.header['TFORM2'] = ('E', 'data format of field: 32-bit SINGLE FLOAT')
        spectrum_hdu.header['TUNIT2'] = ('count', 'physical unit of field')
        if not poisson:
            spectrum_hdu.header['TTYPE3'] = ('STAT_ERR', 'label for field 3')
            spectrum_hdu.header['TFORM3'] = ('E', 'data format of field: 32-bit SINGLE FLOAT')
            spectrum_hdu.header['TUNIT3'] = ('count', 'physical unit of field')
        spectrum_hdu.header['EXTNAME'] = ('SPECTRUM', 'name of this binary table extension')
        spectrum_hdu.header['TLMIN1'] = (int(np.min(self.channel)), 'Lowest legal channel number')
        spectrum_hdu.header['TLMAX1'] = (int(np.max(self.channel)), 'Highest legal channel number')
        spectrum_hdu.header['POISSERR'] = (bool(poisson), 'Poissonian errors to be assumed')
        spectrum_hdu.header['SYS_ERR'] = (0, 'no systematic error specified')
        spectrum_hdu.header['QUALITY'] = (0, 'no data quality information specified')
        spectrum_hdu.header['GROUPING'] = (0, 'no grouping data has been specified')
        spectrum_hdu.header['DETCHANS'] = (
            len(self.channel),
            'Total No. of Detector Channels available',
        )

        spectrum_hdu.header['EXPOSURE'] = (float(exp), 'exposure time in second')
        spectrum_hdu.header['AREASCAL'] = (1.0, 'nominal effective area')
        spectrum_hdu.header['CORRSCAL'] = (1.0, 'correlation scale factor')
        spectrum_hdu.header['BACKSCAL'] = (1.0, 'background scale factor')
        spectrum_hdu.header['BACKFILE'] = ('NONE', 'background FITS file for this object')
        spectrum_hdu.header['CORRFILE'] = ('NONE', 'correlation FITS file for this object')
        spectrum_hdu.header['RESPFILE'] = ('NONE', 'redistribution; RSP')
        spectrum_hdu.header['ANCRFILE'] = ('NONE', 'ancillary response; ARF')

        if getattr(self, '_event', None) is not None:
            chantype_upper = self._resolve_channel_column(self._event)
        else:
            chantype_upper = str(self.chantype).upper()
        if chantype_upper not in ('PHA', 'PI'):
            chantype_upper = 'PHA'
        chantype_card = (
            ('PHA', 'No corrections have been applied')
            if chantype_upper == 'PHA'
            else ('PI', 'Channels assigned by detector electronics')
        )
        spectrum_hdu.header['CHANTYPE'] = chantype_card

        spectrum_hdu.header['TSTART'] = (float(tstart), 'Observation start time')
        spectrum_hdu.header['TSTOP'] = (float(tstop), 'Observation stop time')
        spectrum_hdu.header['TIMEZERO'] = (float(self.timezero), 'zero time in MET format')

        spectrum_hdu.header['HDUCLASS'] = ('OGIP', 'format conforms to OGIP standard')
        spectrum_hdu.header['HDUCLAS1'] = ('SPECTRUM', 'PHA dataset (OGIP memo OGIP-92-007)')
        spectrum_hdu.header['HDUCLAS2'] = (
            ('TOTAL', 'Gross PHA Spectrum (source + bkgd)')
            if poisson
            else ('BKG', 'Background PHA Spectrum')
        )
        spectrum_hdu.header['HDUCLAS3'] = ('COUNT', 'PHA data stored as Counts (not count/s)')
        spectrum_hdu.header['HDUVERS'] = ('1.2.1', 'Version of format (OGIP memo OGIP-92-007)')
        spectrum_hdu.header['TELESCOP'] = (self.telescope, 'Telescope (mission) name')
        spectrum_hdu.header['INSTRUME'] = (self.instrument, 'Instrument name')
        spectrum_hdu.header['FILTER'] = ('NONE', 'Instrument filter in use')

        channel_field = fits.Column(name='CHANNEL', array=self.channel, format='I', unit='channel')
        e_min_field = fits.Column(name='E_MIN', array=self.channel_emin, format='E', unit='keV')
        e_max_field = fits.Column(name='E_MAX', array=self.channel_emax, format='E', unit='keV')
        ebound_hdu = fits.BinTableHDU.from_columns([channel_field, e_min_field, e_max_field])

        ebound_hdu.header['EXTNAME'] = ('EBOUNDS', 'name of this binary table extension')
        ebound_hdu.header['TLMIN1'] = (int(np.min(self.channel)), 'Lowest legal channel number')
        ebound_hdu.header['TLMAX1'] = (int(np.max(self.channel)), 'Highest legal channel number')
        ebound_hdu.header['DETCHANS'] = (
            len(self.channel),
            'Total No. of Detector Channels available',
        )
        ebound_hdu.header['CHANTYPE'] = chantype_card

        ebound_hdu.header['HDUCLASS'] = ('OGIP', 'format conforms to OGIP standard')
        ebound_hdu.header['HDUCLAS1'] = ('RESPONSE', 'These are typically found in RMF files')
        ebound_hdu.header['HDUCLAS2'] = ('EBOUNDS', 'From CAL/GEN/92-002')
        ebound_hdu.header['HDUVERS'] = ('1.2.1', 'Version of format (OGIP memo OGIP-92-007)')
        ebound_hdu.header['TELESCOP'] = (self.telescope, 'Telescope (mission) name')
        ebound_hdu.header['INSTRUME'] = (self.instrument, 'Instrument name')
        ebound_hdu.header['FILTER'] = ('NONE', 'Instrument filter in use')

        return fits.HDUList([primary_hdu, spectrum_hdu, ebound_hdu])

    def extract_src_phaii(self, savepath='./spectrum'):
        """Extract source PHA-II spectra and write OGIP-compliant ``.src`` files.

        One ``.src`` file is written per spectral time slice defined in
        ``spec_slices``. File names encode the slice boundaries in the
        format ``{t1}_{t2}.src``.

        Args:
            savepath: Directory where ``.src`` files are written.
        """

        phaii = self._extract_src_phaii(self.spec_slices)

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        exps = self.calc_exposure(self.spec_slices)

        lslices = np.array(self.spec_slices, dtype=float)[:, 0]
        rslices = np.array(self.spec_slices, dtype=float)[:, 1]
        stems = format_slice_names(lslices, rslices)

        for i, (left, right, stem) in enumerate(zip(lslices, rslices, stems, strict=False)):
            file_name = stem + '.src'

            pha_hdu = self._build_pha_fits(
                phaii[i],
                None,
                exps[i],
                self.timezero + left,
                self.timezero + right,
                file_name,
                poisson=True,
            )

            pha_hdu.writeto(savepath + f'/{file_name}', overwrite=True)

    @staticmethod
    def _calc_poisson_binsize(counts, interval, prob):
        """Estimate bin width for a target probability of at least one count.

        Solves ``1 - exp(-rate * dt) = prob`` with ``rate = counts / interval``,
        clamps to ``interval``, and rounds widths above 1 s up to whole seconds.
        """

        rate = float(counts) / interval

        if rate <= 0:
            return float(interval)

        binsize = float(np.log(1 - prob) / (-rate))

        if binsize > interval:
            return float(interval)

        if binsize > 1.0:
            return float(np.ceil(binsize))

        return binsize

    def _calc_channel_binsize(self, n_events, poisson_binsize):

        min_binsize = float(self.spec_binsize)
        if not poisson_binsize:
            return min_binsize

        max_binsize = max(min_binsize, float(self.spec_interval) / 10.0)
        binsize_i = Event._calc_poisson_binsize(n_events, self.spec_interval, 0.99)

        if binsize_i < min_binsize:
            return min_binsize

        if binsize_i < max_binsize:
            rounded = int(binsize_i * 10) / 10.0

            return rounded if rounded >= min_binsize else binsize_i

        return max_binsize

    def _plot_bkg_diagnostic(self, bs, interp_time, brate, brate_sum, lslices, rslices):

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=bs.time, y=bs.rate, mode='lines', name='total lightcurve', showlegend=True)
        )
        fig.add_trace(
            go.Scatter(
                x=interp_time, y=brate, mode='lines', name='total background', showlegend=True
            )
        )
        fig.add_trace(
            go.Scatter(
                x=interp_time,
                y=brate_sum,
                mode='lines',
                name='summing background',
                showlegend=True,
            )
        )

        for i, (left, right) in enumerate(zip(lslices, rslices, strict=False)):
            fig.add_vrect(
                x0=left,
                x1=right,
                fillcolor=Event.colors[i % len(Event.colors)],
                opacity=0.3,
                line_width=0,
            )

        finalize_plotly_fig(
            fig,
            f'Time since {self.timezero_utc} (s)',
            'Counts per second',
            show=True,
        )

    def _extract_bkg_phaii(self, spec_slices, poisson_binsize=True, show=False, showall=False):

        lslices, rslices = self._validate_spec_slices(spec_slices, require_in_window=True)
        num_slices = len(lslices)
        num_channels = len(self.channel)

        phaii = np.zeros([num_slices, num_channels], dtype=float)
        phaii_err = np.zeros([num_slices, num_channels], dtype=float)

        t_lo, t_hi = float(self.spec_t1t2[0]), float(self.spec_t1t2[1])
        bins = np.arange(t_lo, t_hi + 1e-9 * self.spec_binsize, self.spec_binsize)
        if bins.size < 2:
            bins = np.array([t_lo, t_hi], dtype=float)

        bin_list = np.column_stack((bins[:-1], bins[1:]))
        bin_exps = np.clip(self.calc_exposure(bin_list, dead=True), 1e-12, bins[1:] - bins[:-1])

        bs = pgSignal(self.spec_ts, bins, exp=bin_exps, ignore=self.bs_ignore)
        bs.loop(p0=self.bs_p0, sigma=self.bs_sigma, deg=self.bs_deg)

        ignore = bs.get_effective_ignore()

        need_plot = bool(show or showall)
        if need_plot:
            if poisson_binsize:
                interp_low = t_lo + self.spec_interval / 10.0
                interp_upp = t_hi - self.spec_interval / 10.0
                interp_range = [
                    max([interp_low, float(np.mean(bins[:2]))]),
                    min([interp_upp, float(np.mean(bins[-2:]))]),
                ]
                if interp_range[1] <= interp_range[0]:
                    interp_range = [t_lo, t_hi]
                interp_time = np.linspace(interp_range[0], interp_range[1], 100)
            else:
                interp_low = float(bins[1]) if bins.size > 2 else t_lo
                interp_upp = float(bins[-2]) if bins.size > 2 else t_hi
                if interp_upp <= interp_low:
                    interp_low, interp_upp = t_lo, t_hi
                interp_time = np.linspace(interp_low, interp_upp, 100)
            brate, _ = bs.poly.val(interp_time)
            brate_sum = np.zeros_like(brate)

        # slice live-time fractions E_src / dt align deadtime-corrected background
        # polynomial integrals with the live-time EXPOSURE written to .bkg headers
        slice_pairs = np.column_stack((lslices, rslices))
        slice_dt = rslices - lslices
        slice_exps = self.calc_exposure(slice_pairs, dead=True)
        slice_live_frac = np.clip(slice_exps / slice_dt, 0.0, 1.0)

        for i, ch in enumerate(self.channel):
            index = self.spec_pha == ch
            ts_i = self.spec_ts[index]

            binsize_i = self._calc_channel_binsize(len(ts_i), poisson_binsize)
            bins_i = np.arange(t_lo, t_hi + 1e-9 * binsize_i, binsize_i)
            if bins_i.size < 2:
                bins_i = np.array([t_lo, t_hi], dtype=float)

            bin_list_i = np.column_stack((bins_i[:-1], bins_i[1:]))
            exp_i = np.clip(
                self.calc_exposure(bin_list_i, dead=True), 1e-12, bins_i[1:] - bins_i[:-1]
            )

            bs_i = pgSignal(ts_i, bins_i, exp=exp_i, ignore=ignore)
            bs_i.polyfit(deg=bs.poly_res['deg'])

            if need_plot:
                brate_i, _ = bs_i.poly.val(interp_time)
                brate_sum = brate_sum + brate_i

                if showall:
                    ch_fig = go.Figure()
                    ch_fig.add_trace(
                        go.Scatter(
                            x=bs_i.time,
                            y=bs_i.rate,
                            mode='lines',
                            name='lightcurve',
                            showlegend=True,
                        )
                    )
                    ch_fig.add_trace(
                        go.Scatter(
                            x=interp_time,
                            y=brate_i,
                            mode='lines',
                            name='background',
                            showlegend=True,
                        )
                    )
                    finalize_plotly_fig(
                        ch_fig,
                        f'Time since {self.timezero_utc} (s)',
                        'Counts per second',
                        show=True,
                    )

            for j, (left, right) in enumerate(zip(lslices, rslices, strict=False)):
                b_int, b_err = bs_i.poly.block_integral(left, right)
                phaii[j, i] = b_int * slice_live_frac[j]
                phaii_err[j, i] = b_err * slice_live_frac[j]

        neg_mask = phaii < 0.0
        if np.any(neg_mask):
            warnings.warn(
                f'clamped {int(np.count_nonzero(neg_mask))} negative integrated background '
                'channel counts to 0.0',
                UserWarning,
                stacklevel=2,
            )
            phaii = np.where(neg_mask, 0.0, phaii)

        if show:
            self._plot_bkg_diagnostic(bs, interp_time, brate, brate_sum, lslices, rslices)

        return phaii, phaii_err

    def extract_bkg_phaii(self, savepath='./spectrum', poisson_binsize=True, show=False):
        """Extract background PHA-II spectra and write OGIP-compliant ``.bkg`` files.

        Fits a per-channel deadtime-corrected polynomial background to the
        spectrum-window time series, integrates over each spectral slice,
        and scales by the slice live-time fraction ``E_src / dt`` to match
        the live-time ``EXPOSURE`` written to the ``.bkg`` header.

        Args:
            savepath: Directory where ``.bkg`` files are written.
            poisson_binsize: If ``True``, choose the per-channel bin width
                so that the expected number of Poisson events per bin is
                approximately one, rather than using ``spec_binsize`` for
                all channels.
            show: If ``True``, display the background diagnostic plot
                interactively in the browser.
        """

        phaii, phaii_err = self._extract_bkg_phaii(
            self.spec_slices, poisson_binsize=poisson_binsize, show=show
        )

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        exps = self.calc_exposure(self.spec_slices)

        lslices = np.array(self.spec_slices, dtype=float)[:, 0]
        rslices = np.array(self.spec_slices, dtype=float)[:, 1]
        stems = format_slice_names(lslices, rslices)

        for i, (left, right, stem) in enumerate(zip(lslices, rslices, stems, strict=False)):
            file_name = stem + '.bkg'

            pha_hdu = self._build_pha_fits(
                phaii[i],
                phaii_err[i],
                exps[i],
                self.timezero + left,
                self.timezero + right,
                file_name,
            )

            pha_hdu.writeto(savepath + f'/{file_name}', overwrite=True)

    def extract_spectrum(self, savepath='./spectrum', poisson_binsize=True, show=False):
        """Extract both source and background spectra for all spectral slices.

        Convenience wrapper that calls ``extract_src_phaii`` and
        ``extract_bkg_phaii`` in sequence, writing ``.src`` and ``.bkg``
        files to ``savepath``.

        Args:
            savepath: Directory where spectrum files are written.
            poisson_binsize: Passed to ``extract_bkg_phaii``; enables
                per-channel Poisson-optimised bin widths.
            show: If ``True``, display the background diagnostic plot
                interactively in the browser.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        self.extract_src_phaii(savepath=savepath)
        self.extract_bkg_phaii(savepath=savepath, poisson_binsize=poisson_binsize, show=show)


class gbmTTE(Event):
    """Read and process Fermi/GBM Time-Tagged Event (TTE) FITS files.

    Supports single or multiple TTE files from the same detector,
    merging and deduplicating the event tables automatically. Provides
    PHA-channel filtering and on-the-fly DRM response generation via
    ``gbm_drm_gen`` when a position history (poshist) file is supplied.

    Attributes:
        det_name_lookup: Mapping from full detector-name strings (e.g.
            ``'NAI_00'``) to short identifiers (e.g. ``'n0'``).
    """

    det_name_lookup = MappingProxyType(
        {
            'NAI_00': 'n0',
            'NAI_01': 'n1',
            'NAI_02': 'n2',
            'NAI_03': 'n3',
            'NAI_04': 'n4',
            'NAI_05': 'n5',
            'NAI_06': 'n6',
            'NAI_07': 'n7',
            'NAI_08': 'n8',
            'NAI_09': 'n9',
            'NAI_10': 'na',
            'NAI_11': 'nb',
            'BGO_00': 'b0',
            'BGO_01': 'b1',
        }
    )

    def __init__(self, file, posfile=None, random_seed=450001):
        """Initialize gbmTTE and read the TTE FITS file(s).

        Args:
            file: Path (or list of paths) to GBM TTE FITS file(s).
            posfile: Path (or list of paths) to GBM position history
                (poshist) FITS file(s), or ``None`` if response generation
                is not needed.
            random_seed: Seed for the per-instance RNG used by
                :meth:`Event._sample_ch_energy`. See :class:`Event` for details.
        """

        self._file = file
        self._posfile = posfile
        self._rng = np.random.default_rng(random_seed)

        self._read()

    @staticmethod
    def _load_posfiles(posfile):
        """Read SCLK_UTC time spans for one or more GBM poshist FITS files."""

        if posfile is None:
            return None, None

        pos_list = [posfile] if isinstance(posfile, str) else list(posfile)
        pos_t1t2_list = []
        for pos_path in pos_list:
            with fits.open(pos_path) as hdu:
                pos = Event._read_fits_table(hdu[1])

            pos_time = pos['SCLK_UTC']
            pos_t1t2_list.append([float(np.min(pos_time)), float(np.max(pos_time))])

        return pos_list, pos_t1t2_list

    def _read(self):

        file_list = [self._file] if isinstance(self._file, str) else list(self._file)
        if not file_list:
            raise ValueError('file cannot be empty')

        cand_rng = self._clone_rng()
        det_list = []
        event_list = []
        ebound_list = []
        gti_list = []

        for file_path in file_list:
            with fits.open(file_path) as hdu:
                det = hdu['PRIMARY'].header['DETNAM']
                event = self._read_fits_table(hdu['EVENTS'])
                ebound = self._read_fits_table(hdu['EBOUNDS'])
                gti = self._read_fits_table(hdu['GTI'])

            pha = np.array(event['PHA']).astype(int)
            ch = np.array(ebound['CHANNEL']).astype(int)
            emin = np.array(ebound['E_MIN'], dtype=float)
            emax = np.array(ebound['E_MAX'], dtype=float)
            energy = self._ch_to_energy(pha, ch, emin, emax, rng=cand_rng)
            event['ENERGY'] = energy * units.keV
            event['DEAD_TIME'] = (pha == 127) * 10.0 + (pha < 127) * 2.6

            det_list.append(det)
            event_list.append(event)
            ebound_list.append(ebound)
            gti_list.append(gti)

        if len(set(det_list)) != 1:
            raise ValueError('currently unsupported for data from different detectors')
        self._check_matching_ebounds(ebound_list)
        cand_det = next(iter(set(det_list)))

        cand_event = table.vstack(event_list) if len(event_list) > 1 else event_list[0]
        cand_gti = table.vstack(gti_list) if len(gti_list) > 1 else gti_list[0]
        cand_ebound = ebound_list[0]

        # deduplicate globally across stacked multi-file tables; single-file
        # reads skip deduplication so real simultaneous photons are preserved
        if len(file_list) > 1:
            cand_event = table.unique(cand_event, keys=['TIME', 'PHA'])
            cand_gti = table.unique(cand_gti, keys=['START', 'STOP'])

        cand_event.sort('TIME')
        cand_gti.sort('START')

        cand_filter = Filter(cand_event)
        pos_list, pos_t1t2_list = self._load_posfiles(self._posfile)

        self._file = file_list
        self._det = cand_det
        self._event = cand_event
        self._gti = cand_gti
        self._ebound = cand_ebound
        self._filter = cand_filter
        self._filter_info = {'time': None, 'pha': None, 'energy': None, 'tag': None}
        self._time_filter = None
        self._posfile = pos_list
        self._pos_t1t2_list = pos_t1t2_list
        self._rng = cand_rng
        self._on_event_reload()

    @classmethod
    def from_utc(cls, utc, det, t1=-200, t2=500, datapath=None):
        """Retrieve a GBM TTE file from the FSSC archive and construct an instance.

        Downloads TTE and poshist files covering ``[utc + t1, utc + t2]``
        seconds for the specified detector.

        Args:
            utc: Trigger UTC time string (e.g. ``'2021-01-01T00:00:00'``).
            det: Short detector name (e.g. ``'n0'``, ``'b1'``); must be a
                value in ``gbmTTE.det_name_lookup``.
            t1: Start offset in seconds relative to ``utc``.
            t2: Stop offset in seconds relative to ``utc``.
            datapath: Optional local data cache root passed to ``gbmRetrieve``.

        Raises:
            ValueError: If ``det`` is not a recognised detector name.
            FileNotFoundError: If no TTE or poshist file is found.
        """

        dets = gbmTTE.det_name_lookup.values()
        if det not in dets:
            raise ValueError(f'invalid detector: {det}')

        rtv = gbmRetrieve.from_utc(utc=utc, t1=t1, t2=t2, datapath=datapath, dets=[det])

        file = [path for path in rtv.rtv_res['tte'][det] if path is not None]
        if not file:
            raise FileNotFoundError(f'no retrieved tte file for detector {det}')

        posfile = [path for path in rtv.rtv_res['poshist'] if path is not None]
        if not posfile:
            raise FileNotFoundError('no retrieved poshist file')

        return cls(file, posfile)

    @property
    def posfile(self):

        return self._posfile

    @posfile.setter
    def posfile(self, new_posfile):

        pos_list, pos_t1t2_list = self._load_posfiles(new_posfile)
        self._posfile = pos_list
        self._pos_t1t2_list = pos_t1t2_list

    @property
    def chantype(self):
        """Return ``'pha'`` to indicate uncorrected PHA channels."""

        return 'pha'

    @property
    def telescope(self):
        """Return ``'GLAST'`` as the telescope name."""

        return 'GLAST'

    @property
    def instrument(self):
        """Return ``'GBM'`` as the instrument name."""

        return 'GBM'

    @property
    def det(self):
        """Return the short detector identifier (e.g. ``'n0'``, ``'b1'``)."""

        return gbmTTE.det_name_lookup[self._det]

    @property
    def pos_t1t2_list(self):

        return self._pos_t1t2_list

    @property
    def timezero_utc(self):
        """Return the reference time as a Fermi UTC string."""

        return fermi_met_to_utc(self.timezero)

    def _utc_to_met(self, utc):
        """Convert a UTC string to Fermi MET seconds."""

        return fermi_utc_to_met(utc)

    def filter_pha(self, p1p2=None):
        """Apply a reversible PHA channel range filter to the event table.

        Args:
            p1p2: Two-element list ``[p1, p2]`` of integer channel bounds
                (inclusive), or ``None`` to clear the filter.

        Raises:
            ValueError: If ``p1p2`` is neither a list nor ``None``.
        """

        self._filter_channel_range('pha', 'PHA', p1p2)

    def extract_response(self, ra, dec, savepath='./spectrum'):
        """Generate DRM response files for each spectral slice.

        Uses ``gbm_drm_gen`` to compute a detector response matrix (DRM)
        at the mid-time of each slice and writes a ``.rsp`` file per slice.
        Requires ``posfile`` to be set.

        Args:
            ra: Source right ascension in degrees (J2000).
            dec: Source declination in degrees (J2000).
            savepath: Directory where ``.rsp`` files are written.

        Raises:
            ValueError: If ``posfile`` has not been set or does not cover
                a slice midpoint.
        """

        if self.posfile is None:
            raise ValueError('posfile is not set, cannot extract response')

        try:
            from gbm_drm_gen.drmgen_tte import DRMGenTTE
        except ModuleNotFoundError as exc:
            if exc.name != 'gbm_drm_gen':
                raise
            raise ImportError(
                'GBM response generation requires gbm_drm_gen; '
                'see the optional Fermi GBM response generator installation in README.md.'
            ) from exc

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        lslices, rslices = self._validate_spec_slices(self.spec_slices, require_in_window=False)
        stems = format_slice_names(lslices, rslices)
        abs_tte = os.path.abspath(self.file[0])
        abs_posfiles = [os.path.abspath(pos_path) for pos_path in self.posfile]

        cwd = os.getcwd()
        os.chdir(savepath)
        try:
            for left, right, file_name in zip(lslices, rslices, stems, strict=False):
                rsp_met = (left + right) / 2.0 + self.timezero
                poshist = None
                for i, (t1, t2) in enumerate(self.pos_t1t2_list):
                    if t1 <= rsp_met <= t2:
                        poshist = abs_posfiles[i]
                        break

                if poshist is None:
                    raise ValueError(f'no poshist file covers slice midpoint MET {rsp_met}')

                drm = DRMGenTTE(
                    tte_file=abs_tte,
                    time=(left + right) / 2.0,
                    poshist=poshist,
                    T0=self.timezero,
                    mat_type=2,
                    occult=False,
                )

                drm.to_fits(ra=ra, dec=dec, filename=file_name, overwrite=True)

                os.replace(f'{file_name}_{self.det}.rsp', f'{file_name}.rsp')
        finally:
            os.chdir(cwd)


class gecamEVT(Event):
    """Read and process GECAM detector event FITS files.

    Supports high-gain (HG) and low-gain (LG) readout modes and multiple
    input files from the same detector, with automatic event merging and
    deduplication. PI channels are used throughout instead of uncorrected
    PHA values.
    """

    _ALLOWED_DETS = tuple(f'{i:02d}' for i in range(1, 26))
    _ALLOWED_GAIN_TYPES = ('HG', 'LG')

    def __init__(self, file, det, gain_type, random_seed=450001):
        """Initialize gecamEVT and read the event FITS file(s).

        Args:
            file: Path (or list of paths) to GECAM event FITS file(s).
            det: Detector number string, zero-padded to two digits
                (e.g. ``'01'`` through ``'25'``).
            gain_type: Gain-type selector; either ``'HG'`` (high-gain) or
                ``'LG'`` (low-gain).
            random_seed: Seed for the per-instance RNG used by
                :meth:`Event._sample_ch_energy`. See :class:`Event` for details.

        Raises:
            ValueError: If ``det`` or ``gain_type`` is invalid.
        """

        if det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {det}')
        if gain_type not in self._ALLOWED_GAIN_TYPES:
            raise ValueError(f'invalid gain type: {gain_type}')

        self._file = file
        self._det = det
        self._gain_type = gain_type
        self._rng = np.random.default_rng(random_seed)

        self._read()

    def _read(self):

        file_list = [self._file] if isinstance(self._file, str) else list(self._file)
        if not file_list:
            raise ValueError('file cannot be empty')

        cand_rng = self._clone_rng()
        event_list = []
        ebound_list = []
        gti_list = []

        for file_path in file_list:
            with fits.open(file_path) as hdu:
                event = self._read_fits_table(hdu[f'EVENTS{self.det}'])
                ebound = self._read_fits_table(hdu['EBOUNDS'])
                gti = self._read_fits_table(hdu['GTI'])

            gain_types = event['GAIN_TYPE']
            event = event[gain_types == 0] if self.gain_type == 'HG' else event[gain_types == 1]

            pi = np.array(event['PI']).astype(int)
            ch = np.array(ebound['CHANNEL']).astype(int)
            emin = np.array(ebound['E_MIN'], dtype=float)
            emax = np.array(ebound['E_MAX'], dtype=float)
            energy = self._ch_to_energy(pi, ch, emin, emax, rng=cand_rng)
            event['ENERGY'] = energy * units.keV

            event_list.append(event)
            ebound_list.append(ebound)
            gti_list.append(gti)

        self._check_matching_ebounds(ebound_list)

        cand_event = table.vstack(event_list) if len(event_list) > 1 else event_list[0]
        cand_gti = table.vstack(gti_list) if len(gti_list) > 1 else gti_list[0]
        cand_ebound = ebound_list[0]

        if len(file_list) > 1:
            cand_event = table.unique(cand_event, keys=['TIME', 'PI', 'GAIN_TYPE'])
            cand_gti = table.unique(cand_gti, keys=['START', 'STOP'])

        cand_event.sort('TIME')
        cand_gti.sort('START')

        cand_filter = Filter(cand_event)

        self._file = file_list
        self._event = cand_event
        self._gti = cand_gti
        self._ebound = cand_ebound
        self._filter = cand_filter
        self._filter_info = {'time': None, 'pi': None, 'energy': None, 'tag': None}
        self._time_filter = None
        self._rng = cand_rng
        self._on_event_reload()

    @classmethod
    def from_utc(cls, utc, det, gain_type, t1=-200, t2=500, datapath=None):
        """Retrieve a GECAM event file from the archive and construct an instance.

        Downloads GRD event files covering ``[utc + t1, utc + t2]``
        seconds.

        Args:
            utc: Trigger UTC time string (e.g. ``'2021-01-01T00:00:00'``).
            det: Detector number string (e.g. ``'01'``).
            gain_type: Gain-type selector; ``'HG'`` or ``'LG'``.
            t1: Start offset in seconds relative to ``utc``.
            t2: Stop offset in seconds relative to ``utc``.
            datapath: Optional local data cache root passed to ``gecamRetrieve``.

        Raises:
            FileNotFoundError: If no event file is found in the retrieved results.
        """

        rtv = gecamRetrieve.from_utc(utc=utc, t1=t1, t2=t2, datapath=datapath)

        file = [path for path in rtv.rtv_res['grd_evt'] if path is not None]
        if not file:
            raise FileNotFoundError('no retrieved evt file')

        return cls(file, det, gain_type)

    @property
    def det(self):

        return self._det

    @det.setter
    def det(self, new_det):

        if new_det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {new_det}')

        self._reload_with_attr('_det', new_det)

    @property
    def gain_type(self):

        return self._gain_type

    @gain_type.setter
    def gain_type(self, new_gain_type):

        if new_gain_type not in self._ALLOWED_GAIN_TYPES:
            raise ValueError(f'invalid gain type: {new_gain_type}')

        self._reload_with_attr('_gain_type', new_gain_type)

    @property
    def chantype(self):
        """Return ``'pi'`` to indicate PI-corrected channels."""

        return 'pi'

    @property
    def telescope(self):
        """Return ``'GECAM'`` as the telescope name."""

        return 'GECAM'

    @property
    def instrument(self):
        """Return ``'GRD'`` as the instrument name."""

        return 'GRD'

    @property
    def timezero_utc(self):
        """Return the reference time as a GECAM UTC string."""

        return gecam_met_to_utc(self.timezero)

    def _utc_to_met(self, utc):
        """Convert a UTC string to GECAM MET seconds."""

        return gecam_utc_to_met(utc)

    def filter_pi(self, p1p2=None):
        """Apply a reversible PI channel range filter to the event table.

        Args:
            p1p2: Two-element list ``[p1, p2]`` of integer PI channel
                bounds (inclusive), or ``None`` to clear the filter.

        Raises:
            ValueError: If ``p1p2`` is neither a list nor ``None``.
        """

        self._filter_channel_range('pi', 'PI', p1p2)


class gridTTE(Event):
    """Read and process GRID Time-Tagged Event (TTE) FITS files.

    Reads TTE data and the associated response (RSP) FITS file to obtain
    energy bounds. Multiple file pairs are supported with automatic
    merging. PI channels are derived from energy via searchsorted on
    the RSP EBOUNDS.
    """

    _ALLOWED_DETS = tuple(f'{i}' for i in range(4))

    def __init__(self, file, rspfile, det, random_seed=450001):
        """Initialize gridTTE and read the TTE and RSP FITS file(s).

        Args:
            file: Path (or list of paths) to GRID TTE FITS file(s).
            rspfile: Path (or list of paths) to GRID RSP FITS file(s)
                providing the EBOUNDS extension.
            det: Detector index string (``'0'`` through ``'3'``).
            random_seed: Seed for the per-instance RNG used by
                :meth:`Event._sample_ch_energy`. See :class:`Event` for details.

        Raises:
            ValueError: If ``det`` is invalid or ``file`` and ``rspfile``
                lengths differ.
        """

        if det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {det}')

        self._file = file
        self._rspfile = rspfile
        self._det = det
        self._rng = np.random.default_rng(random_seed)

        self._read()

    def _read(self):

        file_list = [self._file] if isinstance(self._file, str) else list(self._file)
        rsp_list = [self._rspfile] if isinstance(self._rspfile, str) else list(self._rspfile)

        if not file_list:
            raise ValueError('file cannot be empty')
        if len(file_list) != len(rsp_list):
            raise ValueError(
                f'file (len {len(file_list)}) and rspfile (len {len(rsp_list)}) '
                'must have the same length'
            )

        event_list = []
        ebound_list = []

        for file_path, rsp_path in zip(file_list, rsp_list, strict=False):
            with fits.open(file_path) as tte_hdu, fits.open(rsp_path) as rsp_hdu:
                event = self._read_fits_table(tte_hdu[f'T_E{self.det}'])
                ebound = self._read_fits_table(rsp_hdu['EBOUNDS'])

            event[f't{self.det}'].name = 'TIME'
            event[f'E{self.det}'].name = 'ENERGY'
            event.remove_columns([f'adcv{self.det}', f'adcv_c{self.det}'])

            ch = np.array(ebound['CHANNEL']).astype(int)
            emin = np.array(ebound['E_MIN'], dtype=float)

            energy = np.array(event['ENERGY'], dtype=float)
            ch_idx = np.clip(np.searchsorted(emin, energy, side='right') - 1, 0, len(ch) - 1)
            event['PI'] = ch[ch_idx]

            event['DEAD_TIME'] = np.zeros_like(event['TIME'])

            event_list.append(event)
            ebound_list.append(ebound)

        self._check_matching_ebounds(ebound_list)

        cand_event = table.vstack(event_list) if len(event_list) > 1 else event_list[0]
        cand_ebound = ebound_list[0]

        if len(file_list) > 1:
            cand_event = table.unique(cand_event, keys=['TIME', 'PI'])
        cand_event.sort('TIME')

        cand_filter = Filter(cand_event)

        self._file = file_list
        self._rspfile = rsp_list
        self._event = cand_event
        self._gti = None
        self._ebound = cand_ebound
        self._filter = cand_filter
        self._filter_info = {'time': None, 'pi': None, 'energy': None, 'tag': None}
        self._time_filter = None
        self._on_event_reload()

    @classmethod
    def from_utc(cls, utc, det, t1=-200, t2=500, datapath=None):
        """Retrieve GRID TTE and RSP files from the archive and construct an instance.

        Downloads files covering ``[utc + t1, utc + t2]`` seconds for the
        specified detector.

        Args:
            utc: Trigger UTC time string (e.g. ``'2021-01-01T00:00:00'``).
            det: Detector index string (``'0'`` through ``'3'``).
            t1: Start offset in seconds relative to ``utc``.
            t2: Stop offset in seconds relative to ``utc``.
            datapath: Optional local data cache root passed to ``gridRetrieve``.

        Raises:
            FileNotFoundError: If no TTE or RSP file is found.
        """

        rtv = gridRetrieve.from_utc(utc=utc, t1=t1, t2=t2, det=det, datapath=datapath)

        pairs = [
            (tte_path, rsp_path)
            for tte_path, rsp_path in zip(rtv.rtv_res['tte'], rtv.rtv_res['rsp'], strict=False)
            if tte_path is not None and rsp_path is not None
        ]
        if not pairs:
            raise FileNotFoundError('no paired tte and rsp files retrieved')

        file = [pair[0] for pair in pairs]
        rspfile = [pair[1] for pair in pairs]

        return cls(file, rspfile, det)

    @property
    def rspfile(self):

        return self._rspfile

    @rspfile.setter
    def rspfile(self, new_rspfile):

        self._reload_with_attr('_rspfile', new_rspfile)

    @property
    def det(self):

        return self._det

    @det.setter
    def det(self, new_det):

        if new_det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {new_det}')

        self._reload_with_attr('_det', new_det)

    @property
    def chantype(self):
        """Return ``'pi'`` to indicate PI-corrected channels."""

        return 'pi'

    @property
    def telescope(self):
        """Return ``'GRID'`` as the telescope name."""

        return 'GRID'

    @property
    def instrument(self):
        """Return ``'GRID'`` as the instrument name."""

        return 'GRID'

    @property
    def timezero_utc(self):
        """Return the reference time as a GRID UTC string."""

        return grid_met_to_utc(self.timezero)

    def _utc_to_met(self, utc):
        """Convert a UTC string to GRID MET seconds."""

        return grid_utc_to_met(utc)

    def filter_pi(self, p1p2=None):
        """Apply a reversible PI channel range filter to the event table.

        Args:
            p1p2: Two-element list ``[p1, p2]`` of integer PI channel
                bounds (inclusive), or ``None`` to clear the filter.

        Raises:
            ValueError: If ``p1p2`` is neither a list nor ``None``.
        """

        self._filter_channel_range('pi', 'PI', p1p2)


class gridgroundTTE(Event):
    """Read and process GRID ground-calibration TTE FITS files.

    Handles on-ground GRID data where both the event table and EBOUNDS
    are stored in a single FITS file. PI channels are converted to
    energies using the same channel-to-energy mapping as ``gridTTE``.
    """

    _ALLOWED_DETS = tuple(f'{i}' for i in range(4))

    def __init__(self, file, det, random_seed=450001):
        """Initialize gridgroundTTE and read the ground-calibration FITS file(s).

        Args:
            file: Path (or list of paths) to GRID ground-calibration TTE
                FITS file(s).
            det: Detector index string (``'0'`` through ``'3'``).
            random_seed: Seed for the per-instance RNG used by
                :meth:`Event._sample_ch_energy`. See :class:`Event` for details.

        Raises:
            ValueError: If ``det`` is invalid.
        """

        if det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {det}')

        self._file = file
        self._det = det
        self._rng = np.random.default_rng(random_seed)

        self._read()

    def _read(self):

        file_list = [self._file] if isinstance(self._file, str) else list(self._file)
        if not file_list:
            raise ValueError('file cannot be empty')

        cand_rng = self._clone_rng()
        event_list = []
        ebound_list = []

        for file_path in file_list:
            with fits.open(file_path) as tte_hdu:
                event = self._read_fits_table(tte_hdu[f'EVENTS{self.det}'])
                ebound = self._read_fits_table(tte_hdu['EBOUNDS'])

            if 'Channel' in ebound.colnames:
                ebound['Channel'].name = 'CHANNEL'

            pi = np.array(event['PI']).astype(int)
            ch = np.array(ebound['CHANNEL']).astype(int)
            emin = np.array(ebound['E_MIN'], dtype=float)
            emax = np.array(ebound['E_MAX'], dtype=float)
            energy = self._ch_to_energy(pi, ch, emin, emax, rng=cand_rng)
            event['ENERGY'] = energy * units.keV

            event_list.append(event)
            ebound_list.append(ebound)

        self._check_matching_ebounds(ebound_list)

        cand_event = table.vstack(event_list) if len(event_list) > 1 else event_list[0]
        cand_ebound = ebound_list[0]

        if len(file_list) > 1:
            cand_event = table.unique(cand_event, keys=['TIME', 'PI'])
        cand_event.sort('TIME')

        cand_filter = Filter(cand_event)

        self._file = file_list
        self._event = cand_event
        self._gti = None
        self._ebound = cand_ebound
        self._filter = cand_filter
        self._filter_info = {'time': None, 'pi': None, 'energy': None, 'tag': None}
        self._time_filter = None
        self._rng = cand_rng
        self._on_event_reload()

    @property
    def det(self):

        return self._det

    @det.setter
    def det(self, new_det):

        if new_det not in self._ALLOWED_DETS:
            raise ValueError(f'invalid detector: {new_det}')

        self._reload_with_attr('_det', new_det)

    @property
    def chantype(self):
        """Return ``'pi'`` to indicate PI-corrected channels."""

        return 'pi'

    @property
    def telescope(self):
        """Return ``'GRID'`` as the telescope name."""

        return 'GRID'

    @property
    def instrument(self):
        """Return ``'GRID'`` as the instrument name."""

        return 'GRID'

    @property
    def timezero_utc(self):
        """Return the reference time as a GRID UTC string."""

        return grid_met_to_utc(self.timezero)

    def _utc_to_met(self, utc):
        """Convert a UTC string to GRID MET seconds."""

        return grid_utc_to_met(utc)

    def filter_pi(self, p1p2=None):
        """Apply a reversible PI channel range filter to the event table.

        Args:
            p1p2: Two-element list ``[p1, p2]`` of integer PI channel
                bounds (inclusive), or ``None`` to clear the filter.

        Raises:
            ValueError: If ``p1p2`` is neither a list nor ``None``.
        """

        self._filter_channel_range('pi', 'PI', p1p2)
