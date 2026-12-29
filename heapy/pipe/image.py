"""Read and process X-ray imaging event FITS files from EP and Swift/XRT.

Wraps HEASOFT tools (``xselect``, ``ximage``, ``xrtlccorr``, ``xrtmkarf``,
``xrtexpomap``, ``quzcif``) via subprocess to extract source and background
light curves, images, and spectra from detector-image event files. The
module exposes a generic ``Image`` base class and two instrument-specific
subclasses: ``epImage`` (Einstein Probe WXT/FXT) and ``swiftImage``
(Swift/XRT).

Example:
    from heapy.pipe.image import epImage
    img = epImage(file='ep_evt.fits', regfile='src.reg', bkregfile='bkg.reg')
    img.lc_t1t2 = [0, 1000]
    img.extract_curve(savepath='./curve')
"""

import os
import shutil
import tempfile

from astropy import table
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go
from plotly.subplots import make_subplots

from ..auto.signal import ppSignal
from ..data.retrieve import epRetrieve, swiftRetrieve
from ..temp.txx import ppTxx
from ..util.data import intersection, rebin, union
from ..util.file import copy_file
from ..util.plot import (
    DARK_COLORS,
    LIGHT_COLORS,
    apply_axes_ticks,
    apply_plotly_layout,
    apply_plt_legend,
    check_ploter,
    plt_rc_context,
)
from ..util.time import ep_met_to_utc, ep_utc_to_met, swift_met_to_utc, swift_utc_to_met
from ..util.tools import clear_memoized_property, json_dump, memoized_property, validate_scalar
from .filter import Filter
from .pipe_util import (
    calc_met_ulp_tol,
    format_slice_names,
    normalize_rebin_tranges,
    parse_range,
    plot_pipe_curves,
    plot_pipe_rebin_curve,
    run_headas_command,
    save_pipe_fig,
    validate_required_paths,
    validate_spec_slices,
)


class Image:
    """Base class for processing X-ray imaging-mode event FITS files.

    Orchestrates HEASOFT command-line tool execution to separate source
    and background event lists using spatial region files, then provides
    light curve extraction, PSF pile-up diagnostics, and spectrum
    extraction. Dead-time and vignetting corrections are delegated to
    instrument-specific subclasses.

    Attributes:
        prefix: File-prefix string prepended to output directories;
            defaults to ``''``.
        src_curvefile: Absolute path to the extracted source light curve.
        bkg_curvefile: Absolute path to the extracted background light curve.
        src_specfile: Absolute path to the extracted source spectrum.
        bkg_specfile: Absolute path to the extracted background spectrum.
        src_evtfile: Absolute path to the extracted source event file.
        bkg_evtfile: Absolute path to the extracted background event file.
        src_backscale: BACKSCAL keyword from the source spectrum header.
        bkg_backscale: BACKSCAL keyword from the background spectrum header.
        backscale: Ratio ``src_backscale / bkg_backscale`` for background
            scaling.
    """

    _PSF_MODEL_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'refs',
        'psf_model',
    )
    _PSF_PARAMS = None
    _DEFAULT_PSF_FITRADIUS = None

    def __init__(self, file, regfile, bkregfile):
        """Initialize Image, run xselect to separate source and background events.

        Args:
            file: Path to the input event FITS file.
            regfile: Path to the source spatial region file (DS9 format).
            bkregfile: Path to the background spatial region file (DS9 format).

        Raises:
            ValueError: If any required file path is ``None``.
        """

        validate_required_paths(file=file, regfile=regfile, bkregfile=bkregfile)

        self._file = file
        self._regfile = regfile
        self._bkregfile = bkregfile

        self.prefix = ''

        self._init_xselect()

    @staticmethod
    def _run_xselect(commands, cwd=None):

        return run_headas_command(
            'xselect', input_text='\n'.join(commands) + '\nexit\nno\n', cwd=cwd
        )

    def _run_commands(self, commands, cwd=None):

        return run_headas_command(commands, cwd=cwd)

    def _init_xselect(self):

        clear_memoized_property(self)

        base_dir = os.path.dirname(self.file)
        curve_savepath = base_dir + f'/{self.prefix}curve'
        self.src_curvefile = curve_savepath + '/src.lc'
        self.bkg_curvefile = curve_savepath + '/bkg.lc'

        spectra_savepath = base_dir + f'/{self.prefix}spectra'
        self.src_specfile = spectra_savepath + '/src.pi'
        self.bkg_specfile = spectra_savepath + '/bkg.pi'

        events_savepath = base_dir + f'/{self.prefix}events'
        self.src_evtfile = events_savepath + '/src.evt'
        self.bkg_evtfile = events_savepath + '/bkg.evt'

        for out_dir in (curve_savepath, spectra_savepath, events_savepath):
            os.makedirs(out_dir, exist_ok=True)

        expected_outputs = (
            self.src_curvefile,
            self.bkg_curvefile,
            self.src_specfile,
            self.bkg_specfile,
            self.src_evtfile,
            self.bkg_evtfile,
        )
        for out_file in expected_outputs:
            if os.path.exists(out_file):
                os.remove(out_file)

        commands = [
            'xsel',
            'read events',
            base_dir,
            os.path.basename(self.file),
            'yes',
            f'filter region {self.regfile}',
            'extract curve',
            f'save curve {self.src_curvefile}',
            'extract spectrum',
            f'save spectrum {self.src_specfile}',
            'extract events',
            f'save events {self.src_evtfile}',
            'no',
            'clear events',
            'clear region',
            f'filter region {self.bkregfile}',
            'extract curve',
            f'save curve {self.bkg_curvefile}',
            'extract spectrum',
            f'save spectrum {self.bkg_specfile}',
            'extract events',
            f'save events {self.bkg_evtfile}',
            'no',
        ]

        stdout, stderr = self._run_xselect(commands)

        missing = [path for path in expected_outputs if not os.path.exists(path)]
        if missing:
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'xselect did not create expected outputs {missing}: {detail}')

        with fits.open(self.src_specfile) as src_hdu:
            self.src_backscale = float(src_hdu['SPECTRUM'].header['BACKSCAL'])

        with fits.open(self.bkg_specfile) as bkg_hdu:
            self.bkg_backscale = float(bkg_hdu['SPECTRUM'].header['BACKSCAL'])

        if self.bkg_backscale <= 0:
            raise ValueError(f'bkg_backscale must be positive, got {self.bkg_backscale}')

        self.backscale = self.src_backscale / self.bkg_backscale

        with fits.open(self.file) as hdu:
            self._event = table.Table.read(hdu['EVENTS'])
            self._gti = table.Table.read(hdu['GTI'])
            self._mintime = float(hdu['EVENTS'].header['TSTART'])
            self._filter = Filter(self._event)

        with fits.open(self.src_evtfile) as src_hdu:
            self._src_event = table.Table.read(src_hdu['EVENTS'])
            self._src_filter = Filter(self._src_event)

        with fits.open(self.bkg_evtfile) as bkg_hdu:
            self._bkg_event = table.Table.read(bkg_hdu['EVENTS'])
            self._bkg_filter = Filter(self._bkg_event)

        self._filter_info = {'time': None, 'pi': None, 'tag': None}
        self._time_filter = None
        self._pi_filter = None

    @property
    def file(self):
        """Return the absolute path to the event FITS file."""

        return os.path.abspath(self._file)

    @file.setter
    def file(self, new_file):

        validate_required_paths(file=new_file)
        old_file = self._file
        self._file = new_file
        try:
            self._init_xselect()
        except Exception:
            self._file = old_file
            raise

    def _update_filter(self, filter_info=None):

        target_info = self._filter_info if filter_info is None else filter_info
        cand_filters = (Filter(self._event), Filter(self._src_event), Filter(self._bkg_event))
        for evt_filter in cand_filters:
            for expr in target_info.values():
                evt_filter.eval(expr)

        self._filter_info = dict(target_info)
        self._filter, self._src_filter, self._bkg_filter = cand_filters
        clear_memoized_property(self)

    def _reapply_saved_filters(self, saved_info, saved_time, saved_pi):
        """Restore active time, PI, and expression filters after region re-extraction."""

        cand_info = dict(saved_info)
        if any(expr is not None for expr in cand_info.values()):
            self._update_filter(cand_info)
        else:
            self._filter_info = cand_info
        self._time_filter = list(saved_time) if saved_time is not None else None
        self._pi_filter = list(saved_pi) if saved_pi is not None else None

    def _update_region_attr(self, attr_name, new_value):
        """Update a region attribute, re-run xselect, preserve filters, and rollback on failure."""

        old_value = getattr(self, attr_name)
        saved_info = dict(getattr(self, '_filter_info', {'time': None, 'pi': None, 'tag': None}))
        saved_time = getattr(self, '_time_filter', None)
        saved_pi = getattr(self, '_pi_filter', None)
        setattr(self, attr_name, new_value)
        try:
            self._init_xselect()
            self._reapply_saved_filters(saved_info, saved_time, saved_pi)
        except Exception:
            setattr(self, attr_name, old_value)
            raise

    @property
    def regfile(self):
        """Return the absolute path to the source region file."""

        return os.path.abspath(self._regfile)

    @regfile.setter
    def regfile(self, new_regfile):

        validate_required_paths(regfile=new_regfile)
        self._update_region_attr('_regfile', new_regfile)

    @property
    def bkregfile(self):
        """Return the absolute path to the background region file."""

        return os.path.abspath(self._bkregfile)

    @bkregfile.setter
    def bkregfile(self, new_bkregfile):

        validate_required_paths(bkregfile=new_bkregfile)
        self._update_region_attr('_bkregfile', new_bkregfile)

    @property
    def event(self):

        return self._filter.evt

    @property
    def src_event(self):

        return self._src_filter.evt

    @property
    def bkg_event(self):

        return self._bkg_filter.evt

    @property
    def gti(self):
        """Return merged good-time intervals as an (N, 2) array in seconds.

        Values are expressed relative to ``timezero``.
        """

        if self._gti is None or len(self._gti) == 0:
            return np.empty((0, 2), dtype=float)

        tstart = np.asarray(self._gti['START'], dtype=float) - self.timezero
        tstop = np.asarray(self._gti['STOP'], dtype=float) - self.timezero
        merged = union(np.vstack((tstart, tstop)).T)

        if len(merged) == 0:
            return np.empty((0, 2), dtype=float)

        return np.asarray(merged, dtype=float)

    @property
    def mintime(self):
        """Return the minimum time (TSTART from the EVENTS header) in seconds."""

        return self._mintime

    @property
    def timezero(self):
        """Return the reference time in MET seconds.

        Falls back to :attr:`mintime` (TSTART from the EVENTS header) when
        no explicit value has been set through :meth:`filter_time` or when
        it was reset to ``None``.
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

    @property
    def psf_modelfile(self):
        """Return the ximage PSF model filename, or ``None`` if not defined."""

        return None

    @property
    def psf_fitradius(self):
        """Return the PSF fit outer radius in arcseconds, or ``None`` if not defined."""

        fitradius = getattr(self, '_psf_fitradius', None)

        return self._DEFAULT_PSF_FITRADIUS if fitradius is None else fitradius

    @psf_fitradius.setter
    def psf_fitradius(self, new_psf_fitradius):

        self._psf_fitradius = validate_scalar(
            'psf_fitradius', new_psf_fitradius, float, allow_none=True, gt=0.0
        )

    def slice_time(self, t1t2, timezero):
        """Trim all event tables in-place to a relative time window.

        Permanently discards events outside ``[t1, t2]`` from the full,
        source, and background event tables, rebuilds each underlying
        :class:`Filter` view from the trimmed tables, resets all active
        filters, and clears every cached property.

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

        src_met_ts = self._src_event['TIME']
        flt = (src_met_ts >= met_t1) & (src_met_ts <= met_t2)
        self._src_event = self._src_event[flt]

        bkg_met_ts = self._bkg_event['TIME']
        flt = (bkg_met_ts >= met_t1) & (bkg_met_ts <= met_t2)
        self._bkg_event = self._bkg_event[flt]

        self._filter = Filter(self._event)
        self._src_filter = Filter(self._src_event)
        self._bkg_filter = Filter(self._bkg_event)

        self._filter_info = {'time': None, 'pi': None, 'tag': None}
        self._time_filter = None
        self._pi_filter = None
        self._timezero = timezero

        clear_memoized_property(self)

    def _utc_to_met(self, utc):
        """Convert a UTC string to mission elapsed time (MET) seconds.

        Subclasses override this hook to support ``timezero='YYYY-MM-...'``
        in :meth:`filter_time`. The base ``Image`` class has no associated
        mission, so it raises ``NotImplementedError``.

        Args:
            utc: UTC timestamp string in ISO-like format.

        Raises:
            NotImplementedError: Always, on the base class; subclasses
                must override this hook.
        """

        raise NotImplementedError(
            'UTC string timezero is not supported by the base Image class; '
            'use a mission-specific subclass.'
        )

    def filter_time(self, t1t2=None, timezero=None):
        """Apply a reversible time filter to all event tables.

        Passing ``None`` for ``t1t2`` removes the current time filter.
        ``timezero`` is stored and reused by every relative-time accessor;
        passing ``None`` resets it so :attr:`timezero` falls back to
        :attr:`mintime`.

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
        self._update_filter(cand_info)

        self._time_filter = t1t2
        self._timezero = timezero

    def filter_pi(self, p1p2=None):
        """Apply a reversible PI channel range filter to all event tables.

        Args:
            p1p2: Two-element list ``[p1, p2]`` of integer PI channel
                bounds (inclusive), or ``None`` to clear the filter.

        Raises:
            ValueError: If ``p1p2`` is neither a list nor ``None``.
        """

        p1p2 = parse_range('p1p2', p1p2, allow_none=True, strict=False, preserve_int=True)

        if p1p2 is None:
            expr = None
        else:
            p1, p2 = p1p2
            expr = f'(PI >= {p1}) & (PI <= {p2})'

        cand_info = dict(self._filter_info)
        cand_info['pi'] = expr
        self._update_filter(cand_info)

        self._pi_filter = p1p2

    def filter(self, expr):
        """Apply an arbitrary boolean expression filter to all event tables.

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
    def time_filter(self):
        """Return the active time-filter window ``[t1, t2]`` in seconds.

        When no time filter is set, returns the floored/ceiled span of the
        full event table relative to ``timezero``.
        """

        if self._filter_info['time'] is None:
            if len(self._event) == 0:
                raise ValueError('event table is empty')

            return [
                np.floor(np.min(self._event['TIME'])) - self.timezero,
                np.ceil(np.max(self._event['TIME'])) - self.timezero,
            ]
        else:
            return self._time_filter

    @memoized_property()
    def pi_filter(self):
        """Return the active PI filter window ``[p1, p2]``.

        When no PI filter is set, returns the full PI range of the event table.
        """

        if self._filter_info['pi'] is None:
            if len(self._event) == 0:
                raise ValueError('event table is empty')

            return [np.min(self._event['PI']), np.max(self._event['PI'])]
        else:
            return self._pi_filter

    def extract_image(self, savepath='./image', show=False, std=False, ploter='plotly'):
        """Extract a detector image and write its figure, JSON data, and FITS file.

        Calls xselect to produce the image FITS file within the active
        time and PI filters, then generates a log-scaled 2-D histogram
        from the filtered event table and saves ``image.html``
        (``ploter='plotly'``) or ``image.pdf`` (``ploter='matplotlib'``)
        alongside ``image.json``.

        Args:
            savepath: Directory where image files are written.
            show: If ``True``, display the plot interactively.
            std: If ``True``, print xselect stdout and stderr for debugging.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is not ``'plotly'`` or ``'matplotlib'``.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        self.imagefile = savepath + '/image.img'

        if os.path.exists(self.imagefile):
            os.remove(self.imagefile)

        scc_start = self.timezero + self.time_filter[0]
        scc_stop = self.timezero + self.time_filter[1]

        pi_start = self.pi_filter[0]
        pi_stop = self.pi_filter[1]

        commands = [
            'xsel',
            'read events',
            os.path.dirname(self.file),
            os.path.basename(self.file),
            'yes',
            'filter time scc',
            f'{scc_start}, {scc_stop}',
            'x',
            f'filter pha_cutoff {pi_start} {pi_stop}',
            'extract image',
            f'save image {self.imagefile}',
        ]

        stdout, stderr = self._run_xselect(commands)

        if std:
            print(stdout)
            print(stderr)

        if not os.path.exists(self.imagefile):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'xselect did not create image file {self.imagefile}: {detail}')

        hist2d, xedges, yedges = np.histogram2d(self.event['X'], self.event['Y'], bins=128)
        hist2d[hist2d == 0] = 1
        log_hist = np.log10(hist2d.T)
        fig_data = {'image': {'x': xedges, 'y': yedges, 'z': log_hist}}

        if ploter == 'plotly':
            fig = go.Figure()
            fig.add_trace(go.Heatmap(x=xedges, y=yedges, z=log_hist, colorscale='Jet'))
            apply_plotly_layout(fig, height=700, width=700)
        else:
            with plt_rc_context():
                fig = plt.figure(figsize=(3.5, 3.0))
                ax = fig.add_subplot(1, 1, 1)
                mesh = ax.pcolormesh(
                    xedges, yedges, log_hist, cmap='jet', shading='auto', rasterized=True
                )
                ax.set_xlabel('X (pixel)')
                ax.set_ylabel('Y (pixel)')
                ax.set_aspect('equal', adjustable='box')
                fig.colorbar(mesh, ax=ax, label=r'$\log_{10}(\mathrm{Counts})$')
                apply_axes_ticks(ax)

        save_pipe_fig(fig, fig_data, ploter, save_stem=savepath + '/image', show=show)

    @memoized_property()
    def src_ts(self):
        """Return filtered source-region event times in seconds relative to ``timezero``."""

        return np.array(self.src_event['TIME'], dtype=float) - self.timezero

    @memoized_property()
    def bkg_ts(self):
        """Return filtered background-region event times in seconds relative to ``timezero``."""

        return np.array(self.bkg_event['TIME'], dtype=float) - self.timezero

    @property
    def lc_t1t2(self):
        """Return the light curve time window ``[t1, t2]`` in seconds.

        Falls back to ``time_filter`` when ``_lc_t1t2`` has not been set
        or is ``None``.
        """

        try:
            _ = self._lc_t1t2
        except AttributeError:
            return self.time_filter
        else:
            if self._lc_t1t2 is not None:
                return self._lc_t1t2
            else:
                return self.time_filter

    @lc_t1t2.setter
    def lc_t1t2(self, new_lc_t1t2):

        self._lc_t1t2 = parse_range('lc_t1t2', new_lc_t1t2, allow_none=True)

    @property
    def lc_interval(self):
        """Return the total duration of the light curve window in seconds."""

        return self.lc_t1t2[1] - self.lc_t1t2[0]

    @property
    def lc_binsize(self):
        """Return the light curve bin width in seconds.

        Defaults to ``lc_interval / 300`` when not explicitly set.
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

    @property
    def lc_params(self):
        """Return the light-curve cache key as ``(lc_t1t2, lc_binsize)``."""

        return (self.lc_t1t2, self.lc_binsize)

    @memoized_property(lambda self: self.lc_params)
    def lc_src_ts(self):
        """Return source-region event times within the light curve window in seconds."""

        idx = (self.src_ts >= self.lc_t1t2[0]) & (self.src_ts <= self.lc_t1t2[1])

        return self.src_ts[idx]

    @memoized_property(lambda self: self.lc_params)
    def lc_bkg_ts(self):
        """Return background-region event times within the light curve window in seconds."""

        idx = (self.bkg_ts >= self.lc_t1t2[0]) & (self.bkg_ts <= self.lc_t1t2[1])

        return self.bkg_ts[idx]

    @memoized_property(lambda self: self.lc_params)
    def lc_bins(self):
        """Return the light curve bin edges array in seconds."""

        if self.lc_binsize <= 0:
            raise ValueError('lc_binsize must be positive')
        if self.lc_t1t2[1] <= self.lc_t1t2[0]:
            raise ValueError('lc_t1t2 must satisfy t1 < t2')

        tol = 1e-9 * self.lc_binsize

        return np.arange(self.lc_t1t2[0], self.lc_t1t2[1] + tol, self.lc_binsize)

    @memoized_property(lambda self: self.lc_params)
    def lc_bin_list(self):
        """Return light curve bin boundaries as an (N, 2) array in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return np.vstack((lbins, rbins)).T

    @memoized_property(lambda self: self.lc_params)
    def lc_mask(self):
        """Return a boolean mask selecting bins that fall entirely within a GTI."""

        if len(self.lc_bin_list) == 0:
            return np.zeros(0, dtype=bool)
        if len(self.gti) == 0:
            return np.zeros(len(self.lc_bin_list), dtype=bool)

        tol = max(1e-6 * self.lc_binsize, calc_met_ulp_tol(self.timezero))

        return np.any(
            (self.lc_bin_list[:, None, 0] >= self.gti[:, 0] - tol)
            & (self.lc_bin_list[:, None, 1] <= self.gti[:, 1] + tol),
            axis=1,
        )

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_bin_list(self):
        """Return light curve bins restricted to GTI-covered intervals."""

        return self.lc_bin_list[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_exps(self):
        """Return the exposure per light curve bin in seconds.

        Subclasses may override this to apply vignetting or dead-time
        corrections. The base implementation returns each bin's geometric
        width as a 1-D array matching :attr:`lc_bin_list`.
        """

        return np.asarray(self.lc_bin_list[:, 1] - self.lc_bin_list[:, 0], dtype=float)

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_exps(self):
        """Return GTI-masked light curve exposures in seconds."""

        return self.lc_exps[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_time(self):
        """Return light curve bin center times in seconds."""

        return np.mean(self.lc_bin_list, axis=1)

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_time(self):
        """Return GTI-masked light curve bin center times in seconds."""

        return self.lc_time[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_time_err(self):
        """Return half-widths of light curve bins in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return (rbins - lbins) / 2

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_time_err(self):
        """Return GTI-masked light curve bin half-widths in seconds."""

        return self.lc_time_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_src_cts(self):
        """Return source counts per light curve bin."""

        return np.histogram(self.lc_src_ts, bins=self.lc_bins)[0]

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_src_cts(self):
        """Return GTI-masked source counts per light curve bin."""

        return self.lc_src_cts[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_src_cts_err(self):
        """Return Poisson 1-sigma uncertainties on source counts per bin."""

        return np.sqrt(self.lc_src_cts)

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_src_cts_err(self):
        """Return GTI-masked Poisson 1-sigma uncertainties on source counts."""

        return self.lc_src_cts_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_src_rate(self):
        """Return source count rate per bin in counts per second."""

        return self.lc_src_cts / self.lc_exps

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_src_rate(self):
        """Return GTI-masked source count rate in counts per second."""

        return self.lc_src_rate[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_src_rate_err(self):
        """Return 1-sigma uncertainty on source count rate in counts per second."""

        return self.lc_src_cts_err / self.lc_exps

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_src_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on source count rate."""

        return self.lc_src_rate_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_bkg_cts(self):
        """Return background counts per light curve bin."""

        return np.histogram(self.lc_bkg_ts, bins=self.lc_bins)[0]

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_bkg_cts(self):
        """Return GTI-masked background counts per light curve bin."""

        return self.lc_bkg_cts[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_bkg_cts_err(self):
        """Return Poisson 1-sigma uncertainties on background counts per bin."""

        return np.sqrt(self.lc_bkg_cts)

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_bkg_cts_err(self):
        """Return GTI-masked Poisson 1-sigma uncertainties on background counts."""

        return self.lc_bkg_cts_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_bkg_rate(self):
        """Return background count rate scaled to the source region in counts per second."""

        return self.lc_bkg_cts / self.lc_exps * self.backscale

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_bkg_rate(self):
        """Return GTI-masked scaled background rate in counts per second."""

        return self.lc_bkg_rate[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_bkg_rate_err(self):
        """Return 1-sigma uncertainty on the scaled background rate in counts per second."""

        return self.lc_bkg_cts_err / self.lc_exps * self.backscale

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_bkg_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on scaled background rate."""

        return self.lc_bkg_rate_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_net_rate(self):
        """Return background-subtracted net count rate in counts per second."""

        return self.lc_src_rate - self.lc_bkg_rate

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_net_rate(self):
        """Return GTI-masked net count rate in counts per second."""

        return self.lc_net_rate[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_net_rate_err(self):
        """Return 1-sigma uncertainty on net count rate in counts per second."""

        return np.sqrt(self.lc_src_rate_err**2 + self.lc_bkg_rate_err**2)

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_net_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on net count rate."""

        return self.lc_net_rate_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_net_cts(self):
        """Return net (background-subtracted) counts per light curve bin."""

        return self.lc_net_rate * self.lc_exps

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_net_cts(self):
        """Return GTI-masked net counts per light curve bin."""

        return self.lc_net_cts[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_net_cts_err(self):
        """Return 1-sigma uncertainty on net counts per light curve bin."""

        return self.lc_net_rate_err * self.lc_exps

    @memoized_property(lambda self: self.lc_params)
    def lc_mask_net_cts_err(self):
        """Return GTI-masked 1-sigma uncertainty on net counts per bin."""

        return self.lc_net_cts_err[self.lc_mask]

    @memoized_property(lambda self: self.lc_params)
    def lc_net_ccts(self):
        """Return cumulative net counts over all light curve bins."""

        return np.cumsum(self.lc_net_cts)

    @property
    def ps_p0(self):
        """Return the signal-detection significance threshold p0 (default 0.05)."""

        try:
            _ = self._ps_p0
        except AttributeError:
            return 0.05
        else:
            return self._ps_p0

    @ps_p0.setter
    def ps_p0(self, new_ps_p0):

        self._ps_p0 = validate_scalar('ps_p0', new_ps_p0, float, gt=0.0, lt=1.0)

    @property
    def ps_sigma(self):
        """Return the signal-detection outlier threshold in sigma (default 3)."""

        try:
            _ = self._ps_sigma
        except AttributeError:
            return 3
        else:
            return self._ps_sigma

    @ps_sigma.setter
    def ps_sigma(self, new_ps_sigma):

        self._ps_sigma = validate_scalar('ps_sigma', new_ps_sigma, float, gt=0.0)

    @property
    def lc_ps_params(self):
        """Return the ``ppSignal`` cache key as a tuple of all ps inputs."""

        return (
            self.lc_t1t2,
            self.lc_binsize,
            self.ps_p0,
            self.ps_sigma,
            self.backscale,
            self.timezero,
        )

    def _calc_signal_exps(self):

        bin_widths = np.asarray(self.lc_bin_list[:, 1] - self.lc_bin_list[:, 0], dtype=float)

        return np.minimum(np.asarray(self.lc_exps, dtype=float), bin_widths)

    @memoized_property(lambda self: self.lc_ps_params)
    def lc_ps(self):
        """Compute and return a ``ppSignal`` object for the light curve.

        Fits a source+background model to the in-window event timestamps
        using ``ppSignal.loop`` and caches the result.
        """

        lc_ps = ppSignal(
            self.lc_src_ts,
            self.lc_bkg_ts,
            self.lc_bins,
            backscale=self.backscale,
            exp=self._calc_signal_exps(),
        )
        lc_ps.loop(p0=self.ps_p0, sigma=self.ps_sigma)

        return lc_ps

    def extract_curve(self, savepath='./curve', sig=True, show=False, ploter='plotly'):
        """Extract source, background, and net light curves and save plots + JSON.

        When ``sig`` is enabled, runs ``ppSignal`` signal detection and
        saves results under ``savepath/ppsignal``. Produces a rate light
        curve and a cumulative net-counts plot as ``.html``
        (``ploter='plotly'``) or ``.pdf`` (``ploter='matplotlib'``) along
        with matching ``.json`` data files.

        Args:
            savepath: Directory where output files are written.
            sig: If ``True``, run signal detection and save the
                ``ppSignal`` output.
            show: If ``True``, display plots interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is not ``'plotly'`` or ``'matplotlib'``.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        if sig:
            self.lc_ps.save(savepath=savepath + '/ppsignal')

        parts = (
            ('src', self.lc_mask_src_rate, self.lc_mask_src_rate_err, 'src counts rate'),
            ('bkg', self.lc_mask_bkg_rate, self.lc_mask_bkg_rate_err, 'bkg counts rate'),
            ('net', self.lc_mask_net_rate, self.lc_mask_net_rate_err, 'net counts rate'),
        )
        series = [
            {
                'x': self.lc_mask_time,
                'y': rate,
                'x_err': self.lc_mask_time_err,
                'y_err': rate_err,
                'mode': 'markers',
                'name': label,
            }
            for _, rate, rate_err, label in parts
        ]
        lc_data = {
            key: {
                'x': self.lc_mask_time,
                'x_e': self.lc_mask_time_err,
                'y': rate,
                'y_e': rate_err,
            }
            for key, rate, rate_err, _ in parts
        }

        plot_pipe_curves(
            series,
            f'Time since {self.timezero_utc} (s)',
            f'Counts per second (binsize={self.lc_binsize} s)',
            ploter=ploter,
            x_range=self.lc_t1t2,
            save_stem=savepath + '/lc',
            show=show,
            fig_data=lc_data,
        )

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
            x_range=self.lc_t1t2,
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
        """Compute the Txx duration of a transient from the light curve.

        Uses ``ppTxx`` to detect the pulse via ``ppSignal`` and then
        calculates the interval enclosing fraction ``xx`` of the total
        net counts.

        Args:
            mp: If ``True``, use multi-peak pulse-finding mode.
            xx: Fraction of total counts to enclose; e.g. 0.9 for T90.
            pulse: Manual override for the pulse interval(s). Either a single
                ``[pstart, pstop]`` pair or a list of such pairs (``[]`` clears
                the pulse to "none detected"); ``None`` uses the pulse detected
                by ``find_pulse``.
            lbkg: Left background window ``[t1, t2]``, or ``None``.
            rbkg: Right background window ``[t1, t2]``, or ``None``.
            savepath: Directory where duration results are written.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        txx = ppTxx(
            self.lc_src_ts,
            self.lc_bkg_ts,
            self.lc_bins,
            backscale=self.backscale,
            exp=self._calc_signal_exps(),
        )
        txx.find_pulse(p0=self.ps_p0, sigma=self.ps_sigma, mp=mp)
        txx.calculate(xx=xx, pulse=pulse, lbkg=lbkg, rbkg=rbkg)
        txx.save(savepath=savepath)

    def extract_rebin_curve(
        self,
        tranges=None,
        min_sigma=None,
        min_evt=None,
        max_bin=None,
        savepath='./curve',
        loglog=False,
        step=False,
        show=False,
        ploter='plotly',
    ):
        """Rebin the net light curve using cstat and save the figure and JSON data.

        Merges bins within each GTI-intersected range in ``tranges`` until
        the significance criterion is met, accumulating per-bin exposures
        from :attr:`lc_exps` so orbital gaps and vignetting corrections are
        respected. Background scaling is applied via ``backscale``. Saves
        ``rebin_lc.html`` (``ploter='plotly'``) or ``rebin_lc.pdf``
        (``ploter='matplotlib'``) alongside ``rebin_lc.json``.

        Args:
            tranges: List of ``[t1, t2]`` windows in seconds; a single
                ``[t1, t2]`` list is also accepted. Defaults to the full
                light curve range.
            min_sigma: Minimum signal-to-noise ratio per merged bin, or
                ``None`` to skip.
            min_evt: Minimum source counts per merged bin, or ``None``.
            max_bin: Maximum number of raw bins to merge, or ``None``.
            savepath: Directory where output files are written.
            loglog: If ``True``, use logarithmic axes on both axes.
            step: If ``True``, overlay a step-function representation.
            show: If ``True``, display the plot interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is unsupported, ``tranges`` is invalid,
                or no light curve bins fall within the selected ranges and GTIs.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        if len(self.lc_bin_list) == 0:
            raise ValueError('no light curve bins available to rebin')

        default_span = [
            float(np.min(self.lc_bin_list[:, 0])),
            float(np.max(self.lc_bin_list[:, 1])),
        ]
        tranges = normalize_rebin_tranges(tranges, default_span=default_span)
        tranges = [] if len(self.gti) == 0 else intersection(tranges, self.gti)

        lc_rebin_list = []
        lc_reexps = []
        lc_src_rects = []
        lc_src_rects_err = []
        lc_bkg_rebcts = []
        lc_bkg_rebcts_err = []
        tol = max(1e-6 * self.lc_binsize, calc_met_ulp_tol(self.timezero))

        for trange in tranges:
            idx = (self.lc_bin_list[:, 0] >= trange[0] - tol) & (
                self.lc_bin_list[:, 1] <= trange[1] + tol
            )
            if not np.any(idx):
                continue

            seg_bins = self.lc_bin_list[idx]
            seg_exps = self.lc_exps[idx]

            new_bins, new_cts, new_cts_err, new_bcts, new_bcts_err = rebin(
                seg_bins,
                'cstat',
                self.lc_src_cts[idx],
                cts_err=self.lc_src_cts_err[idx],
                bcts=self.lc_bkg_cts[idx],
                bcts_err=self.lc_bkg_cts_err[idx],
                min_sigma=min_sigma,
                min_evt=min_evt,
                max_bin=max_bin,
                backscale=self.backscale,
            )

            i0 = np.searchsorted(seg_bins[:, 0], new_bins[:, 0] - tol, side='left')
            i1 = np.searchsorted(seg_bins[:, 1], new_bins[:, 1] + tol, side='right')
            cum_exp = np.concatenate(([0.0], np.cumsum(seg_exps, dtype=float)))
            new_exps = cum_exp[i1] - cum_exp[i0]

            lc_rebin_list.append(new_bins)
            lc_reexps.append(new_exps)
            lc_src_rects.append(new_cts)
            lc_src_rects_err.append(new_cts_err)
            lc_bkg_rebcts.append(new_bcts)
            lc_bkg_rebcts_err.append(new_bcts_err)

        if not lc_rebin_list:
            raise ValueError('no light curve bins fall within the selected tranges/GTI')

        self.lc_rebin_list = np.vstack(lc_rebin_list)
        self.lc_reexps = np.hstack(lc_reexps)
        self.lc_src_rects = np.hstack(lc_src_rects)
        self.lc_src_rects_err = np.hstack(lc_src_rects_err)
        self.lc_bkg_rebcts = np.hstack(lc_bkg_rebcts)
        self.lc_bkg_rebcts_err = np.hstack(lc_bkg_rebcts_err)

        self.lc_retime = np.mean(self.lc_rebin_list, axis=1)
        self.lc_rebinsize = self.lc_rebin_list[:, 1] - self.lc_rebin_list[:, 0]
        self.lc_retime_err = self.lc_rebinsize / 2
        self.lc_net_rects = self.lc_src_rects - self.lc_bkg_rebcts * self.backscale
        self.lc_net_rects_err = np.sqrt(
            self.lc_src_rects_err**2 + (self.lc_bkg_rebcts_err * self.backscale) ** 2
        )
        self.lc_net_rerate = self.lc_net_rects / self.lc_reexps
        self.lc_net_rerate_err = self.lc_net_rects_err / self.lc_reexps

        self.lc_retime_step = self.lc_rebin_list.flatten()
        self.lc_net_rerate_step = np.repeat(self.lc_net_rerate, 2)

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

    @staticmethod
    def _run_ximage(commands, cwd=None):

        return run_headas_command('ximage', input_text='\n'.join(commands), cwd=cwd)

    @classmethod
    def _eval_psf_model(cls, radius, norm):
        """Evaluate the instrument King+Gaussian radial PSF profile."""

        if cls._PSF_PARAMS is None:
            raise NotImplementedError(
                'PSF model parameters are only defined on instrument-specific subclasses'
            )

        rc, beta, sigma, weight = cls._PSF_PARAMS
        king_part = (1 + (radius / rc) ** 2) ** (-beta)
        gauss_part = np.exp(-(radius**2) / (2 * sigma**2))

        return norm * (king_part + weight * gauss_part)

    @staticmethod
    def _parse_qdp_data(qdp_lines):
        """Parse numeric rows from an ximage QDP file, mapping ``NO`` to ``NaN``."""

        rows = []
        for raw_line in qdp_lines:
            stripped = raw_line.split('!', 1)[0].strip()
            if not stripped or stripped.startswith('@'):
                continue
            tokens = stripped.split()
            parsed = []
            has_number = False
            valid_row = True
            for tok in tokens:
                if tok.upper() == 'NO':
                    parsed.append(np.nan)
                else:
                    try:
                        parsed.append(float(tok))
                        has_number = True
                    except ValueError:
                        valid_row = False
                        break
            if valid_row and has_number:
                rows.append(parsed)

        if not rows:
            raise ValueError('no numeric data rows found in ximage QDP output')

        return np.asarray(rows, dtype=float)

    @staticmethod
    def _plot_psf_pileup(qdp_data, radius_arr, psf_arr, psf_savepath, show, ploter='plotly'):
        """Render the two-panel EEF and radial PSF diagnostic plot and JSON data."""

        check_ploter(ploter)
        nom_x = np.append(qdp_data[:, 0] - qdp_data[:, 1], qdp_data[-1, 0] + qdp_data[-1, 1])
        eef_nom_y = np.append(qdp_data[:, 6], qdp_data[-1, 6])
        psf_nom_y = np.append(qdp_data[:, 9], qdp_data[-1, 9])

        fig_data = {
            'eef': {
                'x': qdp_data[:, 0],
                'x_e': qdp_data[:, 1],
                'y': qdp_data[:, 4],
                'y_e': qdp_data[:, 5],
                'nominal_x': nom_x,
                'nominal_y': eef_nom_y,
            },
            'psf': {
                'x': qdp_data[:, 0],
                'x_e': qdp_data[:, 1],
                'y': qdp_data[:, 7],
                'y_e': qdp_data[:, 8],
                'nominal_x': nom_x,
                'nominal_y': psf_nom_y,
                'model_x': radius_arr,
                'model_y': psf_arr,
            },
        }

        if ploter == 'plotly':
            fig = make_subplots(
                rows=2,
                cols=1,
                row_heights=[0.5, 0.5],
                shared_xaxes=True,
                horizontal_spacing=0,
                vertical_spacing=0.02,
            )

            fig.add_trace(
                go.Scatter(
                    x=qdp_data[:, 0],
                    y=qdp_data[:, 4],
                    mode='markers',
                    name='Encircled energy fraction',
                    showlegend=True,
                    error_x=dict(
                        type='data',
                        array=qdp_data[:, 1],
                        color=LIGHT_COLORS[0],
                        thickness=1.3,
                        width=0,
                    ),
                    error_y=dict(
                        type='data',
                        array=qdp_data[:, 5],
                        color=LIGHT_COLORS[0],
                        thickness=1.3,
                        width=0,
                    ),
                    marker=dict(color=LIGHT_COLORS[0], symbol='circle', size=3.5),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=nom_x,
                    y=eef_nom_y,
                    mode='lines',
                    name='EEF nominal model',
                    line=dict(color=DARK_COLORS[0], width=1.8),
                    line_shape='hv',
                    showlegend=True,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=qdp_data[:, 0],
                    y=qdp_data[:, 7],
                    mode='markers',
                    name='Point spread function',
                    showlegend=True,
                    error_x=dict(
                        type='data',
                        array=qdp_data[:, 1],
                        color=LIGHT_COLORS[0],
                        thickness=1.3,
                        width=0,
                    ),
                    error_y=dict(
                        type='data',
                        array=qdp_data[:, 8],
                        color=LIGHT_COLORS[0],
                        thickness=1.3,
                        width=0,
                    ),
                    marker=dict(color=LIGHT_COLORS[0], symbol='circle', size=3.5),
                ),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=nom_x,
                    y=psf_nom_y,
                    mode='lines',
                    name='PSF nominal model',
                    line=dict(color=DARK_COLORS[0], width=1.8),
                    line_shape='hv',
                    showlegend=True,
                ),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=radius_arr,
                    y=psf_arr,
                    name='PSF best model',
                    showlegend=True,
                    mode='lines',
                    line=dict(color=DARK_COLORS[1], width=2.0),
                ),
                row=2,
                col=1,
            )

            fig.update_xaxes(title_text='', row=1, col=1, type='log')
            fig.update_xaxes(title_text='Radius (arcsec)', row=2, col=1, type='log')
            fig.update_yaxes(title_text='Encircled energy fraction', row=1, col=1, type='log')
            fig.update_yaxes(title_text='PSF (ct/sq.arcsec/s)', row=2, col=1, type='log')
            apply_plotly_layout(fig, height=700, width=700)
        else:
            with plt_rc_context():
                fig = plt.figure(figsize=(3.5, 4.0))
                gs = fig.add_gridspec(2, 1, wspace=0, hspace=0)
                ax1 = fig.add_subplot(gs[0, 0])
                ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)

                r_x = qdp_data[:, 0]
                r_err = qdp_data[:, 1]
                r_le = r_x - np.where((r_x - r_err <= 0.0) & (r_x > 0.0), 0.5 * r_x, r_x - r_err)
                nom_x_safe = nom_x.copy()
                if len(nom_x_safe) >= 2 and nom_x_safe[0] <= 0.0:
                    fallback = 0.5 * r_x[0] if r_x[0] > 0.0 else 0.5 * nom_x_safe[1]
                    nom_x_safe[0] = (
                        min(fallback, 0.5 * nom_x_safe[1]) if nom_x_safe[1] > 0.0 else np.nan
                    )
                nom_x_safe = np.where(nom_x_safe > 0.0, nom_x_safe, np.nan)

                ax1.errorbar(
                    r_x,
                    qdp_data[:, 4],
                    xerr=[r_le, r_err],
                    yerr=qdp_data[:, 5],
                    fmt='o',
                    ms=1.5,
                    mew=0,
                    color=LIGHT_COLORS[0],
                    ecolor=LIGHT_COLORS[0],
                    elinewidth=0.55,
                    alpha=0.85,
                    capsize=0,
                    zorder=2,
                    label='Encircled energy fraction',
                )
                ax1.plot(
                    nom_x_safe,
                    eef_nom_y,
                    drawstyle='steps-post',
                    color=DARK_COLORS[0],
                    lw=0.8,
                    zorder=4,
                    label='EEF nominal model',
                )
                ax1.set_xscale('log')
                ax1.set_yscale('log')
                ax1.set_ylabel('Encircled energy fraction')
                apply_axes_ticks(ax1, labelbottom=False)
                apply_plt_legend(ax1)

                ax2.errorbar(
                    r_x,
                    qdp_data[:, 7],
                    xerr=[r_le, r_err],
                    yerr=qdp_data[:, 8],
                    fmt='o',
                    ms=1.5,
                    mew=0,
                    color=LIGHT_COLORS[0],
                    ecolor=LIGHT_COLORS[0],
                    elinewidth=0.55,
                    alpha=0.85,
                    capsize=0,
                    zorder=2,
                    label='Point spread function',
                )
                ax2.plot(
                    nom_x_safe,
                    psf_nom_y,
                    drawstyle='steps-post',
                    color=DARK_COLORS[0],
                    lw=0.8,
                    zorder=4,
                    label='PSF nominal model',
                )
                ax2.plot(
                    radius_arr,
                    psf_arr,
                    color=DARK_COLORS[1],
                    lw=0.85,
                    zorder=5,
                    label='PSF best model',
                )
                ax2.set_xscale('log')
                ax2.set_yscale('log')
                ax2.set_xlabel('Radius (arcsec)')
                ax2.set_ylabel('PSF (ct/sq.arcsec/s)')
                apply_axes_ticks(ax2, labelbottom=True)
                apply_plt_legend(ax2)

        save_pipe_fig(fig, fig_data, ploter, save_stem=psf_savepath + '/psf', show=show)

    def check_pileup(self, std=False, show=False, ploter='plotly'):
        """Diagnose pile-up by fitting a PSF model to the radial profile.

        Runs ximage in an isolated temporary directory containing the
        instrument PSF model files to extract the encircled energy fraction
        (EEF) and PSF radial profile, fits the model, and saves a two-panel
        diagnostic plot (``psf.html`` or ``psf.pdf``) alongside ``psf.json``.

        Args:
            std: If ``True``, print ximage stdout and stderr for debugging.
            show: If ``True``, display the plot interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is not ``'plotly'`` or ``'matplotlib'``.
            NotImplementedError: If the subclass does not define
                ``psf_modelfile`` and ``psf_fitradius``.
            RuntimeError: If ximage fails to produce ``psf.qdp`` or
                ``psf.mod``.
        """

        check_ploter(ploter)

        if self.psf_modelfile is None or self.psf_fitradius is None:
            raise NotImplementedError(
                'PSF pile-up check requires psf_modelfile and psf_fitradius; '
                'use an instrument-specific subclass.'
            )

        psf_savepath = os.path.abspath(os.path.dirname(self.file) + '/psf')
        os.makedirs(psf_savepath, exist_ok=True)

        imagefile = getattr(self, 'imagefile', self.file)
        qdpfile = psf_savepath + '/psf.qdp'
        modfile = psf_savepath + '/psf.mod'
        for path in (qdpfile, modfile):
            if os.path.exists(path):
                os.remove(path)

        commands = [
            f'read {imagefile}',
            'cpd /xtk',
            'disp',
            'back',
            'psf/cur',
            'col off 1 2 3 4 6',
            f'rescale x {self.psf_fitradius}',
            f'model {self.psf_modelfile}',
            '\n',
            'fit',
            'rescale',
            'plot',
            f'wdata {qdpfile[:-4]}',
            f'wmodel {modfile[:-4]}',
            'exit',
            'exit',
        ]

        model_src = os.path.join(self._PSF_MODEL_DIR, self.psf_modelfile)
        if not os.path.isfile(model_src):
            raise FileNotFoundError(f'PSF model file not found: {model_src}')

        with tempfile.TemporaryDirectory(prefix='heapy_psf_') as tmpdir:
            shutil.copy2(model_src, os.path.join(tmpdir, self.psf_modelfile))
            stem = os.path.splitext(self.psf_modelfile)[0]
            dat_src = os.path.join(self._PSF_MODEL_DIR, f'{stem}.dat')
            if os.path.isfile(dat_src):
                shutil.copy2(dat_src, os.path.join(tmpdir, f'{stem}.dat'))
            stdout, stderr = self._run_ximage(commands, cwd=tmpdir)

        if std:
            print(stdout)
            print(stderr)

        if not (os.path.exists(qdpfile) and os.path.exists(modfile)):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'ximage did not produce PSF output files: {detail}')

        with open(qdpfile) as fh:
            qdp_data = self._parse_qdp_data(fh.readlines())

        with open(modfile) as fh:
            mod_param = float(fh.readlines()[1].split()[0])

        finite_radii = qdp_data[:, 0][np.isfinite(qdp_data[:, 0]) & (qdp_data[:, 0] > 0)]
        radius_arr = np.logspace(np.log10(finite_radii[0]), np.log10(finite_radii[-1]), 100)
        psf_arr = self._eval_psf_model(radius_arr, mod_param)

        self._plot_psf_pileup(qdp_data, radius_arr, psf_arr, psf_savepath, show, ploter=ploter)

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

        lslices, rslices = validate_spec_slices(new_spec_slices)
        self._spec_slices = [
            [float(left), float(right)] for left, right in zip(lslices, rslices, strict=True)
        ]

    def extract_spectrum(self, savepath='./spectrum', std=False):
        """Extract source and background spectra for each spectral slice.

        Calls xselect for each slice in ``spec_slices`` to produce
        time-filtered ``.src`` and ``.bkg`` spectrum files. Also writes
        ``timezero.json`` and ``spec_slices.json`` for downstream
        reference.

        Args:
            savepath: Directory where spectrum files are written.
            std: If ``True``, print xselect stdout and stderr for debugging.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        lslices, rslices = validate_spec_slices(self.spec_slices)
        slices = [[float(left), float(right)] for left, right in zip(lslices, rslices, strict=True)]
        stems = format_slice_names(lslices, rslices)

        json_dump(self.timezero, savepath + '/timezero.json')
        json_dump(slices, savepath + '/spec_slices.json')

        for left, right, file_name in zip(lslices, rslices, stems, strict=True):
            scc_start = self.timezero + left
            scc_stop = self.timezero + right

            src_specfile = savepath + f'/{file_name}.src'
            bkg_specfile = savepath + f'/{file_name}.bkg'

            for spec_path in (src_specfile, bkg_specfile):
                if os.path.exists(spec_path):
                    os.remove(spec_path)

            commands = [
                'xsel',
                'read events',
                os.path.dirname(self.file),
                os.path.basename(self.file),
                'yes',
                'filter time scc',
                f'{scc_start}, {scc_stop}',
                'x',
                f'filter region {self.regfile}',
                'extract spectrum',
                f'save spectrum {src_specfile}',
                'clear region',
                f'filter region {self.bkregfile}',
                'extract spectrum',
                f'save spectrum {bkg_specfile}',
            ]

            stdout, stderr = self._run_xselect(commands)

            if std:
                print(stdout)
                print(stderr)

            if not (os.path.exists(src_specfile) and os.path.exists(bkg_specfile)):
                detail = (stderr or stdout).strip()
                raise RuntimeError(
                    f'xselect did not create spectra for slice [{left}, {right}]: {detail}'
                )


class epImage(Image):
    """Read and process Einstein Probe (EP) WXT or FXT event FITS files.

    Extends ``Image`` with EP-specific time-system conversions, an ARM
    region for background exclusion in WXT data, and PSF pile-up
    diagnostics using the FXT King+Gaussian PSF model. RMF/ARF response
    files are copied directly from the calibration database.
    """

    # King+Gaussian PSF parameters (rc [arcsec], beta, sigma [arcsec], weight)
    _PSF_PARAMS = (5.1964, 1.5792, 8.7997, 0.0844)
    _DEFAULT_PSF_FITRADIUS = 30

    def __init__(
        self, file, regfile, bkregfile, armregfile=None, arm=False, rmffile=None, arffile=None
    ):
        """Initialize epImage and run xselect to separate source and background events.

        Args:
            file: Path to the EP event FITS file.
            regfile: Path to the source region file (DS9 format).
            bkregfile: Path to the background region file (DS9 format).
            armregfile: Path to an optional ARM exclusion region file, or
                ``None``.
            arm: If ``True``, combine ``bkregfile`` and ``armregfile``
                into a composite background region.
            rmffile: Path to the redistribution matrix file (RMF), or
                ``None``.
            arffile: Path to the ancillary response file (ARF), or
                ``None``.
        """

        validate_required_paths(file=file, regfile=regfile, bkregfile=bkregfile)

        self._file = file
        self._regfile = regfile
        self._bkregfile = bkregfile
        self._armregfile = armregfile
        self._arm = arm
        self._rmffile = rmffile
        self._arffile = arffile

        self.prefix = ''

        self._init_xselect()

    @classmethod
    def from_wxtobs(cls, obsid, srcid, datapath=None):
        """Retrieve EP WXT observation data and construct an epImage instance.

        Fetches event, region, ARM region, RMF, and ARF files for the
        specified WXT observation and source.

        Args:
            obsid: EP observation ID string.
            srcid: Source ID within the observation.
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
        """

        rtv = epRetrieve.from_wxtobs(obsid, srcid, datapath)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        armregfile = rtv.rtv_res['armreg']
        rmffile = rtv.rtv_res['rmf']
        arffile = rtv.rtv_res['arf']

        return cls(file, regfile, bkregfile, armregfile, False, rmffile, arffile)

    @classmethod
    def from_fxtobs(cls, obsid, module, datapath=None):
        """Retrieve EP FXT observation data and construct an epImage instance.

        Fetches event, region, RMF, and ARF files for the specified FXT
        observation and detector module.

        Args:
            obsid: EP observation ID string.
            module: FXT detector module identifier (e.g. ``'FXT-A'``).
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
        """

        rtv = epRetrieve.from_fxtobs(obsid, module, datapath)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        rmffile = rtv.rtv_res['rmf']
        arffile = rtv.rtv_res['arf']

        return cls(file, regfile, bkregfile, rmffile=rmffile, arffile=arffile)

    @property
    def armregfile(self):
        """Return the absolute path to the ARM exclusion region file, or ``None``."""

        return None if self._armregfile is None else os.path.abspath(self._armregfile)

    @armregfile.setter
    def armregfile(self, new_armregfile):

        self._update_region_attr('_armregfile', new_armregfile)

    @property
    def arm(self):

        return self._arm

    @arm.setter
    def arm(self, new_arm):

        self._update_region_attr('_arm', new_arm)

    @property
    def bkregfile(self):
        """Return the background region file path, including the ARM region if active."""

        if self.arm and self.armregfile:
            return f'"{os.path.abspath(self._bkregfile)} {self.armregfile}"'
        return f'{os.path.abspath(self._bkregfile)}'

    @bkregfile.setter
    def bkregfile(self, new_bkregfile):

        validate_required_paths(bkregfile=new_bkregfile)
        self._update_region_attr('_bkregfile', new_bkregfile)

    @property
    def rmffile(self):
        """Return the absolute path to the RMF file, or ``None`` if not set."""

        return None if self._rmffile is None else os.path.abspath(self._rmffile)

    @rmffile.setter
    def rmffile(self, new_rmffile):

        self._rmffile = new_rmffile

    @property
    def arffile(self):
        """Return the absolute path to the ARF file, or ``None`` if not set."""

        return None if self._arffile is None else os.path.abspath(self._arffile)

    @arffile.setter
    def arffile(self, new_arffile):

        self._arffile = new_arffile

    @property
    def timezero_utc(self):
        """Return the reference time as an EP UTC string."""

        return ep_met_to_utc(self.timezero)

    def _utc_to_met(self, utc):
        """Convert a UTC string to EP MET seconds."""

        return ep_utc_to_met(utc)

    @property
    def psf_modelfile(self):
        """Return the ximage PSF model filename for EP FXT (``'fxt_psf.cod'``)."""

        return 'fxt_psf.cod'

    def extract_response(self, savepath='./spectrum'):
        """Copy the RMF and ARF files to the spectrum output directory.

        Args:
            savepath: Directory where ``ep.rmf`` and ``ep.arf`` are written.

        Raises:
            ValueError: If ``rmffile`` or ``arffile`` has not been set.
        """

        if self.rmffile is None:
            raise ValueError('rmffile is not set, cannot extract response')
        if self.arffile is None:
            raise ValueError('arffile is not set, cannot extract response')

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        copy_file(self.rmffile, savepath + '/ep.rmf')
        copy_file(self.arffile, savepath + '/ep.arf')


class swiftImage(Image):
    """Read and process Swift/XRT event FITS files in PC or WT mode.

    Extends ``Image`` with Swift-specific time-system conversions (using
    the UTCFINIT keyword), vignetting-corrected exposure computation via
    ``xrtlccorr``, per-slice ARF generation via ``xrtmkarf``, and RMF
    look-up via ``quzcif``.
    """

    _ALLOWED_MODES = ('pc', 'wt')
    _XRTVSUB_SWITCH_UTC = '2007-08-30T14:23:00'
    # King+Gaussian PSF parameters (rc [arcsec], beta, sigma [arcsec], weight)
    _PSF_PARAMS = (3.726, 1.305, 7.422, 0.0807)
    _DEFAULT_PSF_FITRADIUS = 15

    def __init__(self, file, regfile, bkregfile, attfile, xhdfile, mode):
        """Initialize swiftImage and run xselect to separate source and background events.

        Args:
            file: Path to the Swift/XRT event FITS file.
            regfile: Path to the source region file (DS9 format).
            bkregfile: Path to the background region file (DS9 format).
            attfile: Path to the Swift attitude file.
            xhdfile: Path to the Swift XRT housekeeping header file.
            mode: Observation mode string (``'pc'`` or ``'wt'``);
                used as a file-name prefix.

        Raises:
            ValueError: If any required file path is ``None`` or ``mode``
                is not ``'pc'`` or ``'wt'``.
        """

        validate_required_paths(
            file=file,
            regfile=regfile,
            bkregfile=bkregfile,
            attfile=attfile,
            xhdfile=xhdfile,
        )
        if not isinstance(mode, str) or mode.lower() not in self._ALLOWED_MODES:
            raise ValueError(f'mode must be one of {self._ALLOWED_MODES}, got {mode!r}')

        self._file = file
        self._regfile = regfile
        self._bkregfile = bkregfile
        self._attfile = attfile
        self._xhdfile = xhdfile
        self._mode = mode.lower()

        self.prefix = f'{self._mode}_'

        self._init_xselect()

    def _clear_corr_products(self):

        curve_savepath = os.path.dirname(self.file) + f'/{self.prefix}curve'
        for name in ('src.corr', 'src_corr.lc', 'src_srawinstr.img'):
            path = os.path.join(curve_savepath, name)
            if os.path.exists(path):
                os.remove(path)
        clear_memoized_property(self)

    def _init_xselect(self):

        self._clear_corr_products()
        super()._init_xselect()

    @classmethod
    def from_xrtobs(cls, obsid, mode, datapath=None):
        """Retrieve Swift/XRT observation data and construct a swiftImage instance.

        Fetches event, region, attitude, housekeeping header, and mode
        files for the specified XRT observation.

        Args:
            obsid: Swift observation ID string.
            mode: XRT observation mode (``'pc'`` or ``'wt'``).
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
        """

        rtv = swiftRetrieve.from_xrtobs(obsid, mode, datapath)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        attfile = rtv.rtv_res['att']
        xhdfile = rtv.rtv_res['xhd']
        mode = rtv.rtv_res['mode']

        return cls(file, regfile, bkregfile, attfile, xhdfile, mode)

    @property
    def attfile(self):
        """Return the absolute path to the Swift attitude file."""

        return os.path.abspath(self._attfile)

    @attfile.setter
    def attfile(self, new_attfile):

        validate_required_paths(attfile=new_attfile)
        self._attfile = new_attfile
        self._clear_corr_products()

    @property
    def xhdfile(self):
        """Return the absolute path to the XRT housekeeping header file."""

        return os.path.abspath(self._xhdfile)

    @xhdfile.setter
    def xhdfile(self, new_xhdfile):

        validate_required_paths(xhdfile=new_xhdfile)
        self._xhdfile = new_xhdfile
        self._clear_corr_products()

    @property
    def mode(self):

        return self._mode

    @property
    def utcf(self):
        """Return the UTCFINIT correction factor from the event file header."""

        with fits.open(self.file) as hdu:
            return float(hdu['EVENTS'].header['UTCFINIT'])

    @property
    def timezero_utc(self):
        """Return the reference time as a Swift UTC string."""

        return swift_met_to_utc(self.timezero, self.utcf)

    def _utc_to_met(self, utc):
        """Convert a UTC string to Swift MET seconds using the file's UTCFINIT."""

        return swift_utc_to_met(utc, self.utcf)

    @property
    def psf_modelfile(self):
        """Return the ximage PSF model filename for Swift/XRT (``'xrt_psf.cod'``)."""

        return 'xrt_psf.cod'

    @memoized_property(lambda self: self.lc_params)
    def lc_exps(self):
        """Return vignetting-corrected exposure per light curve bin in seconds.

        Runs ``xrtlccorr`` on first access to produce a correction factor
        file and aligns the 10-second cadence ``LCCORRFACT`` table onto the
        light curve bin centres in absolute Swift MET using the forward-fill
        interval convention ``[TIME[N], TIME[N+1])``.
        """

        curve_savepath = os.path.dirname(self.file) + f'/{self.prefix}curve'

        src_corrfile = curve_savepath + '/src.corr'

        if not os.path.exists(src_corrfile):
            src_corr_curvefile = curve_savepath + '/src_corr.lc'
            src_instrfile = curve_savepath + '/src_srawinstr.img'

            commands = [
                'xrtlccorr',
                'clobber=yes',
                'regionfile=None',
                f'lcfile={self.src_curvefile}',
                f'outfile={src_corr_curvefile}',
                f'corrfile={src_corrfile}',
                f'attfile={self.attfile}',
                f'outinstrfile={src_instrfile}',
                f'infile={self.file}',
                f'hdfile={self.xhdfile}',
            ]

            stdout, stderr = self._run_commands(commands)

            if not os.path.exists(src_corrfile):
                detail = (stderr or stdout).strip()
                raise RuntimeError(f'xrtlccorr did not create {src_corrfile}: {detail}')

        with fits.open(src_corrfile) as hdu:
            corr_hdu = hdu['LCCORRFACT']
            corr_tzero = float(corr_hdu.header.get('TIMEZERO', 0.0))
            time_10s = np.asarray(corr_hdu.data['TIME'], dtype=float) + corr_tzero
            factor_10s = np.asarray(corr_hdu.data['CORRFACT'], dtype=float)

        if time_10s.size == 0:
            raise ValueError(f'empty LCCORRFACT table in {src_corrfile}')

        order = np.argsort(time_10s)
        time_10s = time_10s[order]
        factor_10s = factor_10s[order]

        lc_met = self.lc_time + self.timezero
        idx = np.searchsorted(time_10s, lc_met, side='right') - 1
        idx = np.clip(idx, 0, len(factor_10s) - 1)
        self.lc_factor = factor_10s[idx]

        if not (np.all(np.isfinite(self.lc_factor)) and np.all(self.lc_factor > 0)):
            raise ValueError('non-positive or non-finite CORRFACT values in LCCORRFACT')

        bin_widths = np.asarray(self.lc_bin_list[:, 1] - self.lc_bin_list[:, 0], dtype=float)

        return bin_widths / self.lc_factor

    def _resolve_xrtvsub(self, date_time):
        """Resolve Swift/XRT substrate voltage (0 or 6) from FITS header or epoch."""

        with fits.open(self.file) as hdu:
            vsub = hdu['EVENTS'].header.get('XRTVSUB', hdu[0].header.get('XRTVSUB', None))

        if vsub is not None:
            return int(vsub)

        return 0 if date_time < self._XRTVSUB_SWITCH_UTC else 6

    def _extract_slice_events(self, scc_start, scc_stop, evtfile, std):
        """Extract a time-filtered event file for one spectral slice via xselect."""

        if os.path.exists(evtfile):
            os.remove(evtfile)

        commands = [
            'xsel',
            'read event',
            os.path.dirname(self.file),
            os.path.basename(self.file),
            'yes',
            'filter time scc',
            f'{scc_start}, {scc_stop}',
            'x',
            'extract event copyall=yes',
            f'save event {evtfile}',
            'no',
        ]
        stdout, stderr = self._run_xselect(commands)
        if std:
            print(stdout)
            print(stderr)
        if not os.path.exists(evtfile):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'xselect did not create {evtfile}: {detail}')

    def _build_slice_arf(self, evtfile, exposure_savepath, file_name, savepath, std):
        """Build an exposure map via ``xrtexpomap`` and ARF via ``xrtmkarf``."""

        expfile = exposure_savepath + f'/{file_name}_ex.img'
        exp_commands = [
            'xrtexpomap',
            'clobber=yes',
            f'infile={evtfile}',
            f'attfile={self.attfile}',
            f'hdfile={self.xhdfile}',
            f'outdir={exposure_savepath}/',
            f'stemout={file_name}',
        ]
        stdout, stderr = self._run_commands(exp_commands)
        if std:
            print(stdout)
            print(stderr)
        if not os.path.exists(expfile):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'xrtexpomap did not create {expfile}: {detail}')

        src_specfile = savepath + f'/{file_name}.src'
        rsp_arffile = savepath + f'/{file_name}.arf'
        arf_commands = [
            'xrtmkarf',
            'clobber=yes',
            f'expofile={expfile}',
            f'phafile={src_specfile}',
            'psfflag=yes',
            f'outfile={rsp_arffile}',
            'srcx=-1',
            'srcy=-1',
        ]
        stdout, stderr = self._run_commands(arf_commands)
        if std:
            print(stdout)
            print(stderr)
        if not os.path.exists(rsp_arffile):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'xrtmkarf did not create {rsp_arffile}: {detail}')

    def _fetch_slice_rmf(self, mid_met, rsp_rmffile, std):
        """Look up the matching XRT RMF via ``quzcif`` and copy it to ``rsp_rmffile``."""

        date_time = swift_met_to_utc(mid_met, self.utcf)
        date, time = date_time.split('T')
        xrtvsub = self._resolve_xrtvsub(date_time)

        if self.mode == 'pc':
            expr = f'datamode.eq.photon.and.grade.eq.G0:12.and.XRTVSUB.eq.{xrtvsub}'
        else:
            expr = f'datamode.eq.windowed.and.grade.eq.G0:2.and.XRTVSUB.eq.{xrtvsub}'

        commands = [
            'quzcif',
            'mission=SWIFT',
            'instrument=XRT',
            'detector=-',
            'filter=-',
            'codename=matrix',
            f'date={date}',
            f'time={time}',
            f'expr={expr}',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

        tokens = stdout.split()
        rmf_src = tokens[0] if tokens else ''
        if not rmf_src or not os.path.isfile(rmf_src):
            detail = (stderr or stdout).strip()
            raise RuntimeError(f'quzcif did not return a valid RMF file path: {detail}')

        copy_file(rmf_src, rsp_rmffile)

    def extract_response(self, savepath='./spectrum', std=False):
        """Generate per-slice ARF and RMF response files for Swift/XRT.

        For each spectral slice, extracts a time-filtered event file,
        computes an exposure map, generates an ARF with ``xrtmkarf``, and
        queries the calibration database (``quzcif``) for the appropriate
        PC- or WT-mode RMF.

        Args:
            savepath: Directory where response files are written.
            std: If ``True``, print command-line stdout and stderr for
                debugging.

        Raises:
            RuntimeError: If any HEASOFT tool fails to produce its expected
                output file or ``quzcif`` does not return a valid RMF path.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        lslices, rslices = validate_spec_slices(self.spec_slices)
        slice_names = format_slice_names(lslices, rslices)

        if any(not os.path.exists(savepath + f'/{name}.src') for name in slice_names):
            self.extract_spectrum(savepath=savepath, std=std)

        exposure_savepath = savepath + '/exposure'
        os.makedirs(exposure_savepath, exist_ok=True)

        for left, right, file_name in zip(lslices, rslices, slice_names, strict=True):
            scc_start = self.timezero + left
            scc_stop = self.timezero + right
            evtfile = exposure_savepath + f'/{file_name}.evt'

            self._extract_slice_events(scc_start, scc_stop, evtfile, std)
            self._build_slice_arf(evtfile, exposure_savepath, file_name, savepath, std)
            self._fetch_slice_rmf((scc_start + scc_stop) / 2.0, savepath + f'/{file_name}.rmf', std)
