"""Swift/BAT data reduction pipeline wrapping HEASOFT command-line tools.

Provides the ``batPipe`` class, which automates event energy conversion,
detector-plane image generation, mask weighting, light curve extraction,
and spectral product generation for Swift BAT gamma-ray burst observations.

Example:
    pipe = batPipe.from_batobs('00012345678', datapath='/data/swift')
    pipe.filter_time([-50, 200], timezero='2024-01-01T12:00:00')
    pipe.filter_energy([15, 150])
    pipe.extract_curve(savepath='./output/curve')
    pipe.extract_spectrum(savepath='./output/spectrum')
"""

from dataclasses import dataclass
import os
import tempfile

from astropy.io import fits
import numpy as np

from ..auto.signal import ggSignal
from ..data.retrieve import swiftRetrieve
from ..temp.txx import ggTxx
from ..util.data import rebin
from ..util.plot import check_ploter
from ..util.time import swift_met_to_utc, swift_utc_to_met
from ..util.tools import clear_memoized_property, memoized_property, validate_scalar
from .pipe_util import (
    RebinCurveResult,
    build_rebin_grid,
    calc_met_ulp_tol,
    clear_curve_result,
    format_slice_names,
    normalize_rebin_tranges,
    parse_range,
    plot_pipe_curves,
    plot_pipe_rebin_curve,
    run_headas_command,
    validate_bin_edges_2d,
    validate_curve_array,
    validate_required_paths,
    validate_spec_slices,
)


@dataclass(frozen=True, eq=False, kw_only=True)
class BatCurveResult:
    """Validated temporary record for the 11 BAT base light-curve fields.

    Permits ``NaN`` entries at unobserved time-gap bins and negative net
    count rates while rejecting non-monotonic bin edges, shape mismatches,
    negative finite uncertainties, and ``+/-inf`` values.
    """

    lcfile: str
    ngoodpix: int | float
    _extracted_lc_params: tuple
    lc_time: np.ndarray
    lc_bins: np.ndarray
    lc_bin_list: np.ndarray
    lc_net_rate: np.ndarray
    lc_net_rate_err: np.ndarray
    lc_net_cts: np.ndarray
    lc_net_cts_err: np.ndarray
    lc_net_crate: np.ndarray

    def __post_init__(self):

        if not isinstance(self.lcfile, str) or not self.lcfile:
            raise ValueError('lcfile must be a non-empty string')
        validate_scalar('ngoodpix', self.ngoodpix, float, ge=0.0)
        if not isinstance(self._extracted_lc_params, tuple) or len(self._extracted_lc_params) != 4:
            raise ValueError('_extracted_lc_params must be a 4-tuple')

        n_bins = validate_bin_edges_2d('lc_bin_list', self.lc_bin_list)
        shape_1d = (n_bins,)

        validate_curve_array('lc_bins', self.lc_bins, (n_bins + 1,))
        if not np.all(np.diff(self.lc_bins) > 0.0):
            raise ValueError('lc_bins must be strictly increasing')
        validate_curve_array('lc_time', self.lc_time, shape_1d)
        validate_curve_array('lc_net_rate', self.lc_net_rate, shape_1d, allow_nan=True)
        validate_curve_array(
            'lc_net_rate_err',
            self.lc_net_rate_err,
            shape_1d,
            allow_nan=True,
            non_negative=True,
        )
        validate_curve_array('lc_net_cts', self.lc_net_cts, shape_1d, allow_nan=True)
        validate_curve_array(
            'lc_net_cts_err',
            self.lc_net_cts_err,
            shape_1d,
            allow_nan=True,
            non_negative=True,
        )
        validate_curve_array('lc_net_crate', self.lc_net_crate, shape_1d)


class batPipe:
    """Orchestrate the Swift/BAT event-file reduction pipeline.

    Wraps a sequence of HEASOFT tools (``bateconvert``, ``batbinevt``,
    ``bathotpix``, ``batmaskwtevt``, ``batfftimage``, ``batdrmgen``, etc.)
    to produce calibrated light curves, sky images, and spectra from raw
    unfiltered event files. General pre-processing (energy conversion, DPI
    creation, hot-pixel masking, and mask weighting) is executed automatically
    on construction and whenever a core file path is changed.

    Attributes:
        general_savepath: Directory used for intermediate pipeline products.
        dpifile: Path to the detector-plane image FITS file.
        maskfile: Path to the hot-pixel-corrected mask FITS file.
        lcfile: Path to the most recently extracted light curve FITS file.
        specfile: Path to the most recently extracted spectrum PHA file.
        respfile: Path to the most recently generated response matrix file.
        lc_time: Time bin centres relative to ``timezero`` (seconds).
        lc_net_rate: Net count rate per detector per bin (cts/s/det).
        lc_net_rate_err: Uncertainty on ``lc_net_rate``.
        lc_net_cts: Net counts per bin.
        lc_net_cts_err: Uncertainty on ``lc_net_cts``.
        lc_net_crate: Cumulative sum of ``lc_net_rate``.
        lc_bins: Bin edges array (length = number of bins + 1).
        lc_bin_list: Array of shape ``(N, 2)`` with ``[t_left, t_right]`` per bin.
        ngoodpix: Number of good detector pixels reported by ``batbinevt``.

    Example:
        >>> pipe = batPipe.from_batobs('00012345678')
        >>> pipe.extract_curve(savepath='./lc')
    """

    def __init__(
        self, ufevtfile=None, caldbfile=None, detmaskfile=None, attfile=None, auxfile=None
    ):
        """Initialize the pipeline and run general pre-processing.

        Triggers energy conversion, DPI generation, hot-pixel masking, and
        mask weighting unless the intermediate products already exist on disk.

        Args:
            ufevtfile: Path to the unfiltered event FITS file.
            caldbfile: Path to the CALDB gain/offset calibration file.
            detmaskfile: Path to the detector quality mask file.
            attfile: Path to the attitude (star-tracker) file.
            auxfile: Path to the auxiliary data file required by
                ``batupdatephakw``.

        Raises:
            ValueError: If any of ``ufevtfile``, ``caldbfile``,
                ``detmaskfile``, or ``attfile`` is ``None``.
        """

        validate_required_paths(
            ufevtfile=ufevtfile,
            caldbfile=caldbfile,
            detmaskfile=detmaskfile,
            attfile=attfile,
        )

        self._ufevtfile = ufevtfile
        self._caldbfile = caldbfile
        self._detmaskfile = detmaskfile
        self._attfile = attfile
        self._auxfile = auxfile

        self._run_general_processing(force=False)

    def _clear_lc_state(self):

        clear_curve_result(self, BatCurveResult)
        clear_curve_result(self, RebinCurveResult)
        clear_memoized_property(self, 'lc_gs')

    def _run_commands(self, commands):

        return run_headas_command(commands)

    def _run_bateconvert(self, std=False):

        commands = [
            'bateconvert',
            f'infile={self.ufevtfile}',
            f'calfile={self.caldbfile}',
            'residfile=CALDB',
            'pulserfile=CALDB',
            'fltpulserfile=CALDB',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def _run_batbinevt_dpi(self, std=False):

        commands = [
            'batbinevt',
            'weighted=no',
            'outunits=counts',
            f'infile={self.ufevtfile}',
            f'outfile={self.dpifile}',
            'outtype=dpi',
            'timedel=0',
            'timebinalg=uniform',
            'energybins=-',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def _run_bathotpix(self, std=False):

        commands = [
            'bathotpix',
            f'detmask={self.detmaskfile}',
            f'infile={self.dpifile}',
            f'outfile={self.maskfile}',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def _run_batmaskwtevt(self, std=False):

        commands = [
            'batmaskwtevt',
            f'detmask={self.maskfile}',
            f'infile={self.ufevtfile}',
            f'attitude={self.attfile}',
            f'ra={self.ra}',
            f'dec={self.dec}',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def _run_general_processing(self, force=False):

        old_paths = {
            attr: self.__dict__[attr]
            for attr in ('general_savepath', 'dpifile', 'maskfile')
            if attr in self.__dict__
        }
        new_savepath = os.path.dirname(os.path.dirname(self.ufevtfile)) + '/batpipe'
        new_dpifile = new_savepath + '/grb.dpi'
        new_maskfile = new_savepath + '/grb.mask'

        need_run = force or not (os.path.exists(new_dpifile) and os.path.exists(new_maskfile))
        backups = {}

        if need_run:
            os.makedirs(new_savepath, exist_ok=True)
            for path in (new_dpifile, new_maskfile):
                if os.path.exists(path):
                    backup_path = f'{path}.bak.{os.getpid()}'
                    os.replace(path, backup_path)
                    backups[path] = backup_path

        self.general_savepath = new_savepath
        self.dpifile = new_dpifile
        self.maskfile = new_maskfile

        if need_run:
            try:
                self._run_bateconvert()
                self._run_batbinevt_dpi()
                self._run_bathotpix()
                self._run_batmaskwtevt()
            except Exception:
                # restore prior outputs if any, else drop partial files so retries do not skip
                for path in (new_dpifile, new_maskfile):
                    if path in backups and os.path.exists(backups[path]):
                        os.replace(backups[path], path)
                    elif os.path.exists(path):
                        os.remove(path)
                for attr in ('general_savepath', 'dpifile', 'maskfile'):
                    if attr in old_paths:
                        self.__dict__[attr] = old_paths[attr]
                    elif attr in self.__dict__:
                        del self.__dict__[attr]
                raise
            else:
                for backup_path in backups.values():
                    if os.path.exists(backup_path):
                        os.remove(backup_path)

        clear_memoized_property(self)
        self._clear_lc_state()

    @classmethod
    def from_batobs(cls, obsid, datapath=None, *, download=True):
        """Construct a pipeline instance from a Swift BAT observation ID.

        Retrieves the required files for the observation via
        ``swiftRetrieve.from_batobs`` and passes them to ``__init__``.

        Args:
            obsid: Swift observation identifier string (e.g. ``'00012345678'``
                or ``'GRB241025A/01262165000'``).
            datapath: Local root directory to search for observation data.
                Passed directly to ``swiftRetrieve.from_batobs``; uses the
                default search path when ``None``.
            download: When ``True``, allow ``swiftRetrieve.from_batobs`` to
                download missing archive files from UKSSDC ``reproc``. Set to
                ``False`` for strictly offline lookup.

        Returns:
            A fully initialised ``batPipe`` instance ready for data reduction.
        """

        rtv = swiftRetrieve.from_batobs(obsid, datapath, download=download)

        ufevtfile = rtv.rtv_res['ufevt']
        caldbfile = rtv.rtv_res['caldb']
        detmaskfile = rtv.rtv_res['detmask']
        attfile = rtv.rtv_res['att']
        auxfile = rtv.rtv_res['aux']

        return cls(ufevtfile, caldbfile, detmaskfile, attfile, auxfile)

    def _update_input_file(self, attr_name, key, new_value):

        validate_required_paths(**{key: new_value})
        old_value = getattr(self, attr_name)
        setattr(self, attr_name, new_value)
        try:
            self._run_general_processing(force=True)
        except Exception:
            setattr(self, attr_name, old_value)
            raise

    @property
    def ufevtfile(self):
        """Return the absolute path to the unfiltered event file."""

        return os.path.abspath(self._ufevtfile)

    @ufevtfile.setter
    def ufevtfile(self, new_ufevtfile):

        self._update_input_file('_ufevtfile', 'ufevtfile', new_ufevtfile)

    @property
    def caldbfile(self):
        """Return the absolute path to the CALDB calibration file."""

        return os.path.abspath(self._caldbfile)

    @caldbfile.setter
    def caldbfile(self, new_caldbfile):

        self._update_input_file('_caldbfile', 'caldbfile', new_caldbfile)

    @property
    def detmaskfile(self):
        """Return the absolute path to the detector quality mask file."""

        return os.path.abspath(self._detmaskfile)

    @detmaskfile.setter
    def detmaskfile(self, new_detmaskfile):

        self._update_input_file('_detmaskfile', 'detmaskfile', new_detmaskfile)

    @property
    def attfile(self):
        """Return the absolute path to the attitude file."""

        return os.path.abspath(self._attfile)

    @attfile.setter
    def attfile(self, new_attfile):

        self._update_input_file('_attfile', 'attfile', new_attfile)

    @property
    def auxfile(self):
        """Return the absolute path to the auxiliary data file, or ``None``."""

        return None if self._auxfile is None else os.path.abspath(self._auxfile)

    @auxfile.setter
    def auxfile(self, new_auxfile):

        self._auxfile = new_auxfile

    def _read_event_header_float(self, keyword):

        with fits.open(self.ufevtfile) as hdu:
            return float(hdu['EVENTS'].header[keyword])

    @property
    def ra(self):
        """Return the target right ascension (``RA_OBJ``) in degrees (J2000)."""

        return self._read_event_header_float('RA_OBJ')

    @property
    def dec(self):
        """Return the target declination (``DEC_OBJ``) in degrees (J2000)."""

        return self._read_event_header_float('DEC_OBJ')

    @memoized_property()
    def utcf(self):
        """Return the ``UTCFINIT`` clock correction factor in seconds."""

        return self._read_event_header_float('UTCFINIT')

    @memoized_property()
    def trigtime(self):
        """Return the trigger time (``TRIGTIME``) in Swift MET seconds."""

        return self._read_event_header_float('TRIGTIME')

    @memoized_property()
    def tstart(self):
        """Return the observation start time (``TSTART``) in Swift MET seconds."""

        return self._read_event_header_float('TSTART')

    @memoized_property()
    def tstop(self):
        """Return the observation stop time (``TSTOP``) in Swift MET seconds."""

        return self._read_event_header_float('TSTOP')

    @property
    def timezero(self):
        """Return the reference time used as t=0 for all relative time axes.

        Falls back to :attr:`trigtime` when no explicit value has been set
        through :meth:`filter_time` or when it was reset to ``None``.

        Returns:
            Reference time in seconds (MET).
        """

        try:
            _ = self._timezero
        except AttributeError:
            return self.trigtime
        else:
            if self._timezero is not None:
                return self._timezero
            else:
                return self.trigtime

    @property
    def timezero_utc(self):
        """Return ``timezero`` converted to an ISO-format UTC string."""

        return swift_met_to_utc(self.timezero, self.utcf)

    def _run_batbinevt_image(self, std=False):

        commands = [
            'batbinevt',
            f'detmask={self.maskfile}',
            'ecol=energy',
            'weighted=no',
            'outunits=counts',
            f'infile={self.ufevtfile}',
            f'outfile={self.dpi4file}',
            'outtype=dpi',
            'timedel=0',
            'timebinalg=uniform',
            'energybins=15-25, 25-50, 50-100, 100-350',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def _run_batfftimage(self, std=False):

        commands = [
            'batfftimage',
            f'detmask={self.maskfile}',
            f'infile={self.dpi4file}',
            f'outfile={self.img4file}',
            f'attitude={self.attfile}',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    def extract_image(self, std=False):
        """Generate a four-band sky image via coded-aperture deconvolution.

        Runs ``batbinevt`` in DPI mode with the standard four BAT energy bands
        (15-25, 25-50, 50-100, 100-350 keV) and then deconvolves the result
        with ``batfftimage``. Any pre-existing intermediate files are removed
        before the run. Outputs ``grb_4.dpi`` and ``grb_4.img`` under
        ``general_savepath``.

        Args:
            std: When ``True``, print the stdout and stderr of each
                HEASOFT subprocess to the console.
        """

        self.dpi4file = self.general_savepath + '/grb_4.dpi'
        self.img4file = self.general_savepath + '/grb_4.img'

        for path in (self.dpi4file, self.img4file):
            if os.path.exists(path):
                os.remove(path)

        self._run_batbinevt_image(std=std)
        self._run_batfftimage(std=std)

    def filter_time(self, t1t2=None, timezero=None):
        """Set the time interval used for light curve and spectral extraction.

        Both arguments are stored as instance state and every cached
        property is invalidated. Passing ``None`` for ``t1t2`` reverts to
        the full observation span; passing ``None`` for ``timezero`` makes
        :attr:`timezero` fall back to :attr:`trigtime`.

        Args:
            t1t2: Two-element list ``[t1, t2]`` giving the start and stop
                time in seconds relative to ``timezero``, or ``None`` to
                reset to the full observation span.
            timezero: Reference epoch as Swift MET seconds
                (``float`` / ``int``) or as a UTC string (converted via
                :func:`swift_utc_to_met` using :attr:`utcf`). ``None``
                falls back to :attr:`trigtime`.

        Raises:
            ValueError: If ``t1t2`` is not a list, tuple, or ``None``, or
                if ``timezero`` is not a number, string, or ``None``.
        """

        t1t2 = parse_range('t1t2', t1t2, allow_none=True)

        if isinstance(timezero, str):
            timezero = swift_utc_to_met(timezero, self.utcf)
        else:
            timezero = validate_scalar('timezero', timezero, float, allow_none=True)

        self._time_filter = t1t2
        self._timezero = timezero

        clear_memoized_property(self)
        self._clear_lc_state()

    def filter_energy(self, e1e2=None):
        """Set the energy band used for light curve and spectral extraction.

        Args:
            e1e2: Two-element list ``[e1, e2]`` giving the lower and upper
                energy bound in keV, or ``None`` to reset to the default
                full-band range (15-350 keV).

        Raises:
            ValueError: If ``e1e2`` is neither a list nor ``None``.
        """

        e1e2 = parse_range('e1e2', e1e2, allow_none=True)

        self._energy_filter = e1e2

        clear_memoized_property(self)
        self._clear_lc_state()

    @property
    def time_filter(self):
        """Return a copy of the active time filter ``[t1, t2]`` relative to ``timezero``.

        Falls back to the full observation span ``[tstart, tstop]`` (shifted by
        ``timezero``) when no filter has been set or when it was explicitly
        cleared to ``None``. Mutating the returned list does not modify this
        instance; use :meth:`filter_time` to update it.
        """

        if getattr(self, '_time_filter', None) is not None:
            return list(self._time_filter)
        else:
            return [self.tstart - self.timezero, self.tstop - self.timezero]

    @property
    def energy_filter(self):
        """Return a copy of the active energy filter ``[e1, e2]`` in keV.

        Defaults to ``[15, 350]`` when unset or cleared to ``None``. Mutating
        the returned list does not modify this instance; use
        :meth:`filter_energy` to update it.
        """

        if getattr(self, '_energy_filter', None) is not None:
            return list(self._energy_filter)
        else:
            return [15, 350]

    @property
    def lc_t1t2(self):
        """Return a copy of the time range used for light curve extraction.

        Falls back to ``time_filter`` when no explicit light curve interval
        has been set or when it was cleared to ``None``. Mutating the returned
        list does not modify this instance; assign via the ``lc_t1t2`` setter
        to update it.
        """

        if getattr(self, '_lc_t1t2', None) is not None:
            return list(self._lc_t1t2)
        else:
            return self.time_filter

    @lc_t1t2.setter
    def lc_t1t2(self, new_lc_t1t2):

        self._lc_t1t2 = parse_range('lc_t1t2', new_lc_t1t2, allow_none=True)
        self._clear_lc_state()

    @property
    def lc_interval(self):
        """Return the total duration of the light curve time range in seconds."""

        return self.lc_t1t2[1] - self.lc_t1t2[0]

    @property
    def lc_binsize(self):
        """Return the light curve bin size in seconds (default ``lc_interval / 300``)."""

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
        self._clear_lc_state()

    @property
    def lc_tstart(self):
        """Return the light curve extraction start time in Swift MET seconds."""

        return self.lc_t1t2[0] + self.timezero

    @property
    def lc_tstop(self):
        """Return the light curve extraction stop time in Swift MET seconds."""

        return self.lc_t1t2[1] + self.timezero

    @property
    def lc_ebin(self):
        """Return the energy band string passed to ``batbinevt`` (``'e1-e2'`` keV)."""

        return f'{self.energy_filter[0]}-{self.energy_filter[1]}'

    @property
    def gs_p0(self):
        """Return the Bayesian-block prior probability (default 0.05)."""

        return getattr(self, '_gs_p0', 0.05)

    @gs_p0.setter
    def gs_p0(self, new_gs_p0):

        self._gs_p0 = validate_scalar('gs_p0', new_gs_p0, float, gt=0.0, lt=1.0)

    @property
    def gs_sigma(self):
        """Return the pulse-detection significance threshold in sigma (default 3)."""

        return getattr(self, '_gs_sigma', 3)

    @gs_sigma.setter
    def gs_sigma(self, new_gs_sigma):

        self._gs_sigma = validate_scalar('gs_sigma', new_gs_sigma, float, gt=0.0)

    def _run_batbinevt_curve(self, std=False, outfile=None):

        target_lcfile = self.lcfile if outfile is None else outfile
        commands = [
            'batbinevt',
            f'detmask={self.maskfile}',
            f'tstart={self.lc_tstart}',
            f'tstop={self.lc_tstop}',
            f'infile={self.ufevtfile}',
            f'outfile={target_lcfile}',
            'outtype=lc',
            f'timedel={self.lc_binsize}',
            'timebinalg=uniform',
            f'energybins={self.lc_ebin}',
        ]
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

    @property
    def _lc_params(self):

        return (
            tuple(float(bound) for bound in self.lc_t1t2),
            float(self.lc_binsize),
            tuple(float(bound) for bound in self.energy_filter),
            float(self.timezero),
        )

    def _extract_curve(self, std=False):

        live_lcfile = self.general_savepath + '/grb.lc'
        os.makedirs(self.general_savepath, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=self.general_savepath, prefix='.heapy_lc_') as tmpdir:
            cand_lcfile = os.path.join(tmpdir, 'grb.lc')
            self._run_batbinevt_curve(std=std, outfile=cand_lcfile)

            if not os.path.exists(cand_lcfile):
                raise RuntimeError(f'batbinevt did not create light curve file {cand_lcfile}')

            with fits.open(cand_lcfile) as lc_hdu:
                rate_hdu = lc_hdu['RATE']
                raw_time = np.array(rate_hdu.data['TIME'], dtype=float) - self.timezero
                raw_rate = np.array(rate_hdu.data['RATE'], dtype=float)
                raw_err = np.array(rate_hdu.data['ERROR'], dtype=float)
                ngoodpix = rate_hdu.header['NGOODPIX']
                timepixr = validate_scalar('TIMEPIXR', rate_hdu.header.get('TIMEPIXR', 0.0), float)
                timedel = validate_scalar(
                    'TIMEDEL', rate_hdu.header.get('TIMEDEL', self.lc_binsize), float, gt=0.0
                )

            if raw_time.size == 0:
                raise ValueError('extracted BAT light curve is empty')

            # reconstruct true bin edges from FITS TIMEPIXR (0 = left edge, 0.5 = center)
            # while scaling edge tolerance with MET ULP so sub-ms curves at ~7.5e8 s do not drift
            lbins = raw_time - timepixr * timedel
            rbins = lbins + timedel
            edge_tol = max(1e-3 * timedel, calc_met_ulp_tol(self.timezero))
            if lbins.size > 1 and np.any(lbins[1:] < rbins[:-1] - edge_tol):
                raise ValueError('overlapping or unsorted BAT light curve bins')

            gap_mask = (lbins[1:] - rbins[:-1]) > edge_tol if lbins.size > 1 else np.zeros(0, bool)
            if lbins.size > 1:
                # snap sub-edge_tol float jitter on contiguous joins so lc_bins stays monotonic
                rbins[:-1] = np.where(~gap_mask, lbins[1:], rbins[:-1])
            if np.any(rbins <= lbins):
                raise ValueError('duplicate or non-positive-width bins in BAT light curve')

            gap_idx = np.where(gap_mask)[0]
            if gap_idx.size > 0:
                # insert one NaN gap bin per time break so lc_bins remains contiguous
                new_lbins = []
                new_rbins = []
                new_rate = []
                new_err = []
                prev = 0
                for idx in gap_idx:
                    end = idx + 1
                    new_lbins.append(lbins[prev:end])
                    new_rbins.append(rbins[prev:end])
                    new_rate.append(raw_rate[prev:end])
                    new_err.append(raw_err[prev:end])
                    new_lbins.append(np.array([rbins[idx]]))
                    new_rbins.append(np.array([lbins[end]]))
                    new_rate.append(np.array([np.nan]))
                    new_err.append(np.array([np.nan]))
                    prev = end
                new_lbins.append(lbins[prev:])
                new_rbins.append(rbins[prev:])
                new_rate.append(raw_rate[prev:])
                new_err.append(raw_err[prev:])
                lbins = np.concatenate(new_lbins)
                rbins = np.concatenate(new_rbins)
                raw_rate = np.concatenate(new_rate)
                raw_err = np.concatenate(new_err)

            lc_time = 0.5 * (lbins + rbins)
            lc_bin_list = np.vstack((lbins, rbins)).T
            lc_bins = np.append(lbins, rbins[-1])
            lc_net_crate = np.nancumsum(raw_rate)
            lc_net_cts = raw_rate * timedel
            lc_net_cts_err = raw_err * timedel

            result = BatCurveResult(
                lcfile=live_lcfile,
                ngoodpix=ngoodpix,
                _extracted_lc_params=self._lc_params,
                lc_time=lc_time,
                lc_bins=lc_bins,
                lc_bin_list=lc_bin_list,
                lc_net_rate=raw_rate,
                lc_net_rate_err=raw_err,
                lc_net_cts=lc_net_cts,
                lc_net_cts_err=lc_net_cts_err,
                lc_net_crate=lc_net_crate,
            )

            os.replace(cand_lcfile, live_lcfile)

        self.__dict__.update(vars(result))
        clear_memoized_property(self, 'lc_gs')
        clear_curve_result(self, RebinCurveResult)

    def _ensure_curve(self, std=False):

        if std or getattr(self, '_extracted_lc_params', None) != self._lc_params:
            self._extract_curve(std=std)

    @property
    def lc_gs_params(self):
        """Return the ``ggSignal`` cache key covering all light-curve and gs inputs."""

        return (*self._lc_params, self.gs_p0, self.gs_sigma)

    @memoized_property(lambda self: self.lc_gs_params)
    def lc_gs(self):
        """Extract the light curve if needed and return a cached ``ggSignal`` object.

        Runs ``_extract_curve`` when the current light-curve parameters have
        not been extracted yet, then applies Bayesian block signal
        classification with ``gs_p0`` and ``gs_sigma``.

        Returns:
            A ``ggSignal`` instance with the ``loop`` analysis already executed.
        """

        self._ensure_curve()

        lc_gs = ggSignal(self.lc_net_cts, self.lc_net_cts_err, self.lc_bins)
        lc_gs.loop(p0=self.gs_p0, sigma=self.gs_sigma)

        return lc_gs

    def extract_curve(self, savepath='./curve', sig=True, std=False, show=False, ploter='plotly'):
        """Extract the light curve and save plots and JSON data files to disk.

        Runs signal classification (``ggSignal``) when ``sig`` is ``True``,
        otherwise performs a plain extraction. Produces a light curve and
        cumulative count-rate plot as ``.html`` (``ploter='plotly'``) or
        ``.pdf`` (``ploter='matplotlib'``) along with matching ``.json``
        data files in ``savepath``.

        Args:
            savepath: Directory where output files are written. Created if it
                does not already exist.
            sig: When ``True``, run Bayesian block signal classification via
                ``lc_gs`` and save its results under ``savepath/ggsignal``.
            std: When ``True``, force light curve re-extraction and print
                HEASOFT subprocess output. Successful re-extraction
                invalidates cached signal and rebinning results.
            show: When ``True``, display the figure interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is not ``'plotly'`` or ``'matplotlib'``.
        """

        check_ploter(ploter)
        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        self._ensure_curve(std=std)

        if sig:
            self.lc_gs.save(savepath=savepath + '/ggsignal')

        plot_pipe_curves(
            [
                {
                    'x': self.lc_time,
                    'y': self.lc_net_rate,
                    'y_err': self.lc_net_rate_err,
                    'mode': 'lines+markers',
                    'name': 'net counts rate',
                }
            ],
            f'Time since {self.timezero_utc} (s)',
            f'Counts per second per detector (binsize={self.lc_binsize} s)',
            ploter=ploter,
            save_stem=savepath + '/lc',
            show=show,
            fig_data={
                'net': {
                    'x': self.lc_time,
                    'y': self.lc_net_rate,
                    'y_e': self.lc_net_rate_err,
                }
            },
        )

        plot_pipe_curves(
            [
                {
                    'x': self.lc_time,
                    'y': self.lc_net_crate,
                    'mode': 'lines',
                    'name': 'net cumulated rate',
                }
            ],
            f'Time since {self.timezero_utc} (s)',
            f'Cumulated count rate (binsize={self.lc_binsize} s)',
            ploter=ploter,
            save_stem=savepath + '/cum_lc',
            fig_data={'cum': {'x': self.lc_time, 'y': self.lc_net_crate}},
        )

    def calculate_txx(
        self,
        mp=True,
        xx=0.9,
        pulse=None,
        lbkg=None,
        rbkg=None,
        savepath='./curve/duration',
        std=False,
    ):
        """Compute the Txx burst duration and save results.

        Uses ``ggTxx`` to locate the pulse interval via Bayesian block signal
        detection and then integrates the specified fraction ``xx`` of the
        total counts. Results are serialised to ``savepath``.

        Args:
            mp: When ``True``, use multi-pulse mode in ``ggTxx.find_pulse``.
            xx: Fraction of total burst counts to integrate for the duration
                estimate (e.g. ``0.9`` gives T90).
            pulse: Manual override for the pulse interval(s). Either a single
                ``[pstart, pstop]`` pair or a list of such pairs (``[]`` clears
                the pulse to "none detected"); ``None`` uses the pulse detected
                by ``find_pulse``.
            lbkg: Left background interval as ``[t1, t2]`` in seconds relative
                to ``timezero``. Auto-selected when ``None``.
            rbkg: Right background interval as ``[t1, t2]`` in seconds relative
                to ``timezero``. Auto-selected when ``None``.
            savepath: Directory where duration products are written. Created
                if it does not already exist.
            std: When ``True``, force light curve re-extraction and print
                HEASOFT subprocess output. Successful re-extraction
                invalidates cached signal and rebinning results.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        self._ensure_curve(std=std)

        txx = ggTxx(self.lc_net_cts, self.lc_net_cts_err, self.lc_bins)
        txx.find_pulse(p0=self.gs_p0, sigma=self.gs_sigma, mp=mp)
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
        std=False,
        show=False,
        ploter='plotly',
    ):
        """Extract a rebinned light curve with adaptive bin sizes and save plots.

        Applies the ``rebin`` utility (``gstat`` statistic) to merge bins in
        each range of ``tranges`` (splitting at data gaps so gaps are never
        bridged) until each merged bin meets the supplied significance or count
        thresholds. Saves ``rebin_lc.html`` (``ploter='plotly'``) or
        ``rebin_lc.pdf`` (``ploter='matplotlib'``) alongside ``rebin_lc.json``.

        Args:
            tranges: List of ``[t1, t2]`` windows in seconds relative to
                ``timezero``; a single ``[t1, t2]`` sequence is also accepted.
                All valid bins are used when ``None``.
            min_sigma: Minimum signal-to-noise ratio per rebinned bin. Ignored
                when ``None``.
            min_evt: Minimum net counts required to complete a rebinned bin.
                Ignored when ``None``.
            max_bin: Number of original bins that forces a merge. Any trailing
                remainder is folded into the last accepted bin. Ignored when
                ``None``.
            savepath: Directory where output files are written. Created if it
                does not already exist.
            loglog: When ``True``, render both axes of the output plot on a
                logarithmic scale.
            step: When ``True``, overlay a step-function representation of
                the rebinned light curve.
            std: When ``True``, force light curve re-extraction and print
                HEASOFT subprocess output. Successful re-extraction
                invalidates cached signal and rebinning results.
            show: When ``True``, display the figure interactively.
            ploter: Plotting backend -- ``'plotly'`` or ``'matplotlib'``.

        Raises:
            ValueError: If ``ploter`` is unsupported or ``tranges`` is invalid.
        """

        check_ploter(ploter)
        parsed_tranges = normalize_rebin_tranges(tranges)
        savepath = os.path.abspath(savepath)

        self._ensure_curve(std=std)

        valid = np.isfinite(self.lc_net_cts) & np.isfinite(self.lc_net_cts_err)
        tol = max(1e-6 * self.lc_binsize, calc_met_ulp_tol(self.timezero))

        range_masks = (
            [valid]
            if parsed_tranges is None
            else [
                valid
                & (self.lc_bin_list[:, 0] >= trange[0] - tol)
                & (self.lc_bin_list[:, 1] <= trange[1] + tol)
                for trange in parsed_tranges
            ]
        )

        rebin_lists, rects_list, rects_err_list = [], [], []
        for idx in range_masks:
            if not np.any(idx):
                continue
            # rebin each contiguous valid run separately so gaps are never bridged
            edges_run = np.diff(np.concatenate(([0], idx.astype(int), [0])))
            run_starts = np.where(edges_run == 1)[0]
            run_stops = np.where(edges_run == -1)[0]

            for start, stop in zip(run_starts, run_stops, strict=True):
                rb_bins, rb_cts, rb_err, _, _ = rebin(
                    self.lc_bin_list[start:stop],
                    'gstat',
                    self.lc_net_cts[start:stop],
                    cts_err=self.lc_net_cts_err[start:stop],
                    bcts=None,
                    bcts_err=None,
                    min_sigma=min_sigma,
                    min_evt=min_evt,
                    max_bin=max_bin,
                    backscale=1,
                )
                rebin_lists.append(rb_bins)
                rects_list.append(rb_cts)
                rects_err_list.append(rb_err)

        if not rebin_lists:
            raise ValueError('no valid BAT light curve bins fall within selected tranges')

        lc_rebin_list = np.vstack(rebin_lists)
        lc_net_rects = np.hstack(rects_list)
        lc_net_rects_err = np.hstack(rects_err_list)

        lc_retime, lc_rebinsize, lc_retime_err, lc_retime_step = build_rebin_grid(lc_rebin_list)
        lc_net_rerate = lc_net_rects / lc_rebinsize
        lc_net_rerate_err = lc_net_rects_err / lc_rebinsize
        lc_net_rerate_step = np.repeat(lc_net_rerate, 2)

        result = RebinCurveResult(
            lc_rebin_list=lc_rebin_list,
            lc_net_rects=lc_net_rects,
            lc_net_rects_err=lc_net_rects_err,
            lc_retime=lc_retime,
            lc_rebinsize=lc_rebinsize,
            lc_retime_err=lc_retime_err,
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
            line_when_no_step=True,
            loglog=loglog,
            save_stem=savepath + '/rebin_lc',
            show=show,
        )

    @property
    def spec_slices(self):
        """Return the list of time intervals used for spectral extraction.

        Each element is a two-element list ``[t1, t2]`` in seconds relative to
        ``timezero``. Defaults to ``[time_filter]`` (a single interval
        spanning the full active time range) when no slices have been set.

        Returns:
            List of ``[t1, t2]`` pairs in seconds relative to ``timezero``.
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

    def _run_batbinevt_spectrum(self, std=False):
        """Extract and calibrate ``self.specfile`` with BAT HEASOFT tools.

        Runs ``batbinevt``, ``batphasyserr``, and ``batupdatephakw`` in sequence.
        """

        if self.auxfile is None:
            raise ValueError('auxfile is required to extract BAT spectra')

        commands_seq = (
            [
                'batbinevt',
                f'detmask={self.maskfile}',
                f'tstart={self.spec_tstart}',
                f'tstop={self.spec_tstop}',
                f'infile={self.ufevtfile}',
                f'outfile={self.specfile}',
                'outtype=pha',
                'timedel=0',
                'timebinalg=uniform',
                'energybins=CALDB:80',
            ],
            ['batphasyserr', f'infile={self.specfile}', 'syserrfile=CALDB'],
            ['batupdatephakw', f'infile={self.specfile}', f'auxfile={self.auxfile}'],
        )

        for commands in commands_seq:
            stdout, stderr = self._run_commands(commands)
            if std:
                print(stdout)
                print(stderr)

        if not os.path.exists(self.specfile):
            raise RuntimeError(f'batbinevt_spectrum did not create {self.specfile}')

    def extract_spectrum(self, savepath='./spectrum', std=False):
        """Extract PHA spectra for all time slices in ``spec_slices``.

        Iterates over every ``[t1, t2]`` pair in ``spec_slices``, sets
        ``specfile`` to a filename derived from the slice boundaries, and runs
        the BAT spectrum-extraction sequence. Any pre-existing PHA file for a
        given slice is removed before extraction.

        Args:
            savepath: Directory where PHA files are written. Created if it
                does not already exist.
            std: When ``True``, print the stdout and stderr of each HEASOFT
                subprocess to the console.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        lslices, rslices = validate_spec_slices(self.spec_slices)
        stems = format_slice_names(lslices, rslices)

        for left_slice, right_slice, file_name in zip(lslices, rslices, stems, strict=True):
            self.spec_tstart = self.timezero + left_slice
            self.spec_tstop = self.timezero + right_slice
            self.specfile = savepath + f'/{file_name}.pha'

            if os.path.exists(self.specfile):
                os.remove(self.specfile)

            self._run_batbinevt_spectrum(std=std)

    def _run_batdrmgen(self, std=False):
        """Run ``batdrmgen`` for ``self.specfile`` and write ``self.respfile``."""

        commands = ['batdrmgen', f'infile={self.specfile}', f'outfile={self.respfile}']
        stdout, stderr = self._run_commands(commands)
        if std:
            print(stdout)
            print(stderr)

        if not os.path.exists(self.respfile):
            raise RuntimeError(f'batdrmgen did not create {self.respfile}')

    def extract_response(self, savepath='./spectrum', std=False):
        """Generate detector response matrices for all time slices.

        Iterates over every ``[t1, t2]`` pair in ``spec_slices``. If the
        corresponding PHA file does not already exist it is created first via
        the BAT spectrum-extraction sequence. Any pre-existing response file is
        removed before ``batdrmgen`` is called.

        Args:
            savepath: Directory where RSP files are written. Created if it
                does not already exist.
            std: When ``True``, print the stdout and stderr of each HEASOFT
                subprocess to the console.
        """

        savepath = os.path.abspath(savepath)

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        lslices, rslices = validate_spec_slices(self.spec_slices)
        stems = format_slice_names(lslices, rslices)

        for left_slice, right_slice, file_name in zip(lslices, rslices, stems, strict=True):
            self.spec_tstart = self.timezero + left_slice
            self.spec_tstop = self.timezero + right_slice
            self.specfile = savepath + f'/{file_name}.pha'

            if not os.path.exists(self.specfile):
                self._run_batbinevt_spectrum(std=std)

            self.respfile = savepath + f'/{file_name}.rsp'

            if os.path.exists(self.respfile):
                os.remove(self.respfile)

            self._run_batdrmgen(std=std)
