"""Retrieve data files from high-energy astrophysics mission archives.

Provides mission-specific retrieval classes -- ``gbmRetrieve``,
``gecamRetrieve``, ``gridRetrieve``, ``epRetrieve``, and
``swiftRetrieve`` -- all inheriting from the base ``Retrieve`` class.
Each class exposes one or more ``from_*`` classmethods that locate or
download the required data files and return a populated instance.

Example:
    from heapy.data.retrieve import gbmRetrieve
    rtv = gbmRetrieve.from_burst('bn180703949')
    tte_file = rtv.rtv_res['tte']['n0']
"""

from datetime import datetime, timedelta
import functools
import gzip
import json
import os
import re
import shutil
import tempfile
import warnings

from astropy.time import Time, TimeDelta
import numpy as np

from ..util.tools import validate_scalar
from .filefinder import FileFinder


class Retrieve:
    """Base container for mission data retrieval results.

    Stores the dictionary returned by a ``from_*`` factory method and
    provides a common superclass for all mission-specific retrieval classes.

    Attributes:
        rtv_res: Dictionary containing paths to retrieved data files and
            the query parameters used to find them.
    """

    def __init__(self, rtv_res):
        """Initialize Retrieve with a retrieval result dictionary.

        Args:
            rtv_res: Dictionary of retrieved file paths and metadata,
                as produced by the ``from_*`` classmethods of subclasses.
        """

        self.rtv_res = rtv_res

    @staticmethod
    def _resolve_default_datapath(*subparts):
        """Resolve default data directory under ``HEAPY_DATA_DIR`` or ``~/Data``."""

        root = os.environ.get('HEAPY_DATA_DIR')
        base = os.path.expanduser(root) if root else os.path.expanduser('~/Data')

        return os.path.join(base, *subparts)

    @staticmethod
    def _extract_burst_year_month(burstid):
        """Extract ``(year, month)`` strings from a burst identifier."""

        if not isinstance(burstid, str):
            raise TypeError(f'burstid must be str, got {type(burstid).__name__}')

        match_yyyy = re.search(
            r'(?<!\d)((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)', burstid
        )

        if match_yyyy is not None:
            return match_yyyy.group(1), match_yyyy.group(2)

        match_yy = re.search(r'(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])', burstid)

        if match_yy is not None:
            return '20' + match_yy.group(1), match_yy.group(2)

        raise ValueError(f'cannot extract YYMMDD date from burstid: {burstid!r}')

    @staticmethod
    def _resolve_utc_window(utc, t1, t2):
        """Validate ``t1 <= t2`` offsets and compute UTC window bounds."""

        t1_sec = validate_scalar('t1', t1, float)
        t2_sec = validate_scalar('t2', t2, float)
        if t2_sec < t1_sec:
            raise ValueError('t1 must be less than or equal to t2')

        utc_time = utc if isinstance(utc, Time) else Time(utc, format='isot', scale='utc')
        dt1 = TimeDelta(t1_sec, format='sec')
        dt2 = TimeDelta(t2_sec, format='sec')

        return utc_time, dt1, dt2, utc_time + dt1, utc_time + dt2

    @staticmethod
    def _build_utc_range(tstart, tstop, freq):
        """Return inclusive hourly or daily UTC datetimes over ``[tstart, tstop]``."""

        if not (np.isfinite(tstart.jd) and np.isfinite(tstop.jd)):
            raise ValueError('t1 and t2 must produce finite UTC times')
        if tstop < tstart:
            raise ValueError('t1 must be less than or equal to t2')

        start_ymdh = tuple(int(part) for part in list(tstart.ymdhms)[:4])
        stop_ymdh = tuple(int(part) for part in list(tstop.ymdhms)[:4])

        if freq == 'h':
            cur = datetime(*start_ymdh)
            end = datetime(*stop_ymdh)
            delta = timedelta(hours=1)
        elif freq == 'D':
            cur = datetime(*start_ymdh[:3])
            end = datetime(*stop_ymdh[:3])
            delta = timedelta(days=1)
        else:
            raise ValueError(f"unsupported freq {freq!r}; expected 'h' or 'D'")

        dates = []
        while cur <= end:
            dates.append(cur)
            cur += delta

        return dates

    @staticmethod
    def _find_latest(finder, feature):
        """Return the last sorted match from ``finder.find(feature)``, or ``None``."""

        matches = finder.find(feature)

        return matches[-1] if matches else None


class gbmRetrieve(Retrieve):
    """Retrieve Fermi GBM data files for a burst or a UTC time window.

    Wraps ``FileFinder`` to locate TTE, HEALPix, and position-history
    files from a local cache or the HEASARC archive. Both HTTPS and FTP
    URLs are configured; ``FileFinder`` tries HTTPS before falling back to FTP.
    """

    _ALL_DETS = (
        'n0',
        'n1',
        'n2',
        'n3',
        'n4',
        'n5',
        'n6',
        'n7',
        'n8',
        'n9',
        'na',
        'nb',
        'b0',
        'b1',
    )
    _BURSTS_FTP_URL = 'ftp://129.164.179.23/fermi/data/gbm/bursts'
    _BURSTS_HTTPS_URL = 'https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/bursts'
    _DAILY_FTP_URL = 'ftp://129.164.179.23/fermi/data/gbm/daily'
    _DAILY_HTTPS_URL = 'https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily'

    @classmethod
    def from_burst(cls, burstid, datapath=None, skip_tte=False, skip_healpix=False):
        """Retrieve GBM burst data files for all 14 detectors.

        Locates TTE event files and the all-sky HEALPix localisation file
        for the given burst ID. Files are downloaded from HEASARC over HTTPS,
        with FTP fallback, when not already present in the local cache.

        Args:
            burstid: GBM burst identifier string (e.g. ``'bn180703949'``).
            datapath: Root directory of the local GBM burst data cache.
                Defaults to ``$HEAPY_DATA_DIR/fermi/data/gbm/bursts`` or
                ``~/Data/fermi/data/gbm/bursts``.
            skip_tte: When ``True``, skip retrieval of TTE files.
            skip_healpix: When ``True``, skip retrieval of the HEALPix
                localisation file.

        Returns:
            A ``gbmRetrieve`` instance whose ``rtv_res`` dictionary contains
            ``'burstid'``, ``'datapath'``, ``'tte'`` (dict keyed by detector
            name), and ``'healpix'`` (path or ``None``).
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('fermi', 'data', 'gbm', 'bursts')

        year, _ = cls._extract_burst_year_month(burstid)

        local_dir = datapath + '/' + year + '/' + burstid + '/current'
        if not os.path.isdir(local_dir):
            os.makedirs(local_dir)

        ftp_url = cls._BURSTS_FTP_URL + '/' + year + '/' + burstid + '/current'
        https_url = cls._BURSTS_HTTPS_URL + '/' + year + '/' + burstid + '/current'

        ff = FileFinder(local_dir=local_dir, ftp_url=ftp_url, https_url=https_url)

        tte_dict = {}
        if not skip_tte:
            for det in cls._ALL_DETS:
                tte_dict[det] = cls._find_latest(ff, f'glg_tte_{det}_{burstid}_v*fit')

        healpix = None if skip_healpix else cls._find_latest(ff, f'glg_healpix_all_{burstid}_v*fit')

        rtv_res = {'burstid': burstid, 'datapath': datapath, 'tte': tte_dict, 'healpix': healpix}

        return cls(rtv_res)

    @classmethod
    def from_utc(cls, utc, t1, t2, datapath=None, skip_tte=False, skip_poshist=False, dets=None):
        """Retrieve GBM daily data files covering a UTC time window.

        Determines the hourly and daily date ranges spanned by
        ``[utc + t1, utc + t2]``, then locates TTE and position-history
        files for each relevant hour and day. HTTPS is preferred, with FTP
        fallback handled by ``FileFinder``.

        Args:
            utc: Reference UTC time as an ISO-T string or an
                ``astropy.time.Time`` object.
            t1: Start offset relative to ``utc`` in seconds.
            t2: Stop offset relative to ``utc`` in seconds.
            datapath: Root directory of the local GBM daily data cache.
                Defaults to ``$HEAPY_DATA_DIR/fermi/data/gbm/daily`` or
                ``~/Data/fermi/data/gbm/daily``.
            skip_tte: When ``True``, skip retrieval of TTE files.
            skip_poshist: When ``True``, skip retrieval of position-history
                files.
            dets: Optional detector name (e.g. ``'n0'``) or sequence of
                detector names to retrieve; defaults to all 14 GBM detectors.
                Names are normalized to lowercase and validated.

        Returns:
            A ``gbmRetrieve`` instance whose ``rtv_res`` dictionary contains
            ``'utc'``, ``'t1'``, ``'t2'``, ``'datapath'``, ``'tte'`` (dict
            keyed by detector name, each value a list of hourly paths), and
            ``'poshist'`` (list of daily paths).

        Note:
            A ``UserWarning`` is emitted when the requested time range spans
            more than two hours.
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('fermi', 'data', 'gbm', 'daily')

        ff = FileFinder(
            local_dir=datapath, ftp_url=cls._DAILY_FTP_URL, https_url=cls._DAILY_HTTPS_URL
        )

        utc_time, dt1, dt2, tstart, tstop = cls._resolve_utc_window(utc, t1, t2)

        hourly_dates = cls._build_utc_range(tstart, tstop, freq='h')
        daily_dates = cls._build_utc_range(tstart, tstop, freq='D')

        if len(hourly_dates) > 2:
            warnings.warn('the time range is too long', UserWarning, stacklevel=2)

        if dets is None:
            selected_dets = list(cls._ALL_DETS)
        else:
            raw_dets = [dets] if isinstance(dets, str) else list(dets)
            selected_dets = []
            for det_name in raw_dets:
                if not isinstance(det_name, str) or det_name.lower() not in cls._ALL_DETS:
                    raise ValueError(f'invalid GBM detector: {det_name!r}')
                selected_dets.append(det_name.lower())

        tte_dict = {det: [] for det in selected_dets}
        poshist_list = []

        if not skip_tte:
            for date in hourly_dates:
                year, month, day, hour = (
                    f'{date.year:d}',
                    f'{date.month:02d}',
                    f'{date.day:02d}',
                    f'{date.hour:02d}',
                )
                rel_dir = f'/{year}/{month}/{day}/current'
                local_dir = datapath + rel_dir
                os.makedirs(local_dir, exist_ok=True)
                ff.local_dir = local_dir
                ff.ftp_url = cls._DAILY_FTP_URL + rel_dir
                ff.https_url = cls._DAILY_HTTPS_URL + rel_dir

                for det in selected_dets:
                    feature = f'glg_tte_{det}_{year[-2:]}{month}{day}_{hour}z_v*fit.gz'
                    tte_dict[det].append(cls._find_latest(ff, feature))

        if not skip_poshist:
            for date in daily_dates:
                year, month, day = f'{date.year:d}', f'{date.month:02d}', f'{date.day:02d}'
                rel_dir = f'/{year}/{month}/{day}/current'
                local_dir = datapath + rel_dir
                os.makedirs(local_dir, exist_ok=True)
                ff.local_dir = local_dir
                ff.ftp_url = cls._DAILY_FTP_URL + rel_dir
                ff.https_url = cls._DAILY_HTTPS_URL + rel_dir

                feature = f'glg_poshist_all_{year[-2:]}{month}{day}_v*fit'
                poshist_list.append(cls._find_latest(ff, feature))

        rtv_res = {
            'utc': utc_time.value,
            't1': dt1.value,
            't2': dt2.value,
            'datapath': datapath,
            'tte': tte_dict,
            'poshist': poshist_list,
        }

        return cls(rtv_res)


class gecamRetrieve(Retrieve):
    """Retrieve GECAM data files for a burst or a UTC time window.

    Wraps ``FileFinder`` to locate GECAM GRD event, background spectrum,
    background time, and position/attitude files from the local data cache.
    """

    @classmethod
    def from_burst(cls, burstid, datapath=None):
        """Retrieve GECAM burst data files from the local cache.

        Searches for GRD event, background spectrum, background time, and
        position/attitude files associated with the given burst ID.

        Args:
            burstid: GECAM burst identifier string
                (e.g. ``'GRB240101A'``).
            datapath: Root directory of the local GECAM burst data cache.
                Defaults to ``$HEAPY_DATA_DIR/gecam/bursts`` or
                ``~/Data/gecam/bursts``.

        Returns:
            A ``gecamRetrieve`` instance whose ``rtv_res`` dictionary
            contains ``'burstid'``, ``'datapath'``, ``'grd_evt'``,
            ``'grd_bspec'``, ``'grd_btime'``, and ``'posatt'``
            (each a file path or ``None``).
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('gecam', 'bursts')

        year, month = cls._extract_burst_year_month(burstid)
        ff = FileFinder(local_dir=f'{datapath}/{year}/{month}/{burstid}')

        rtv_res = {
            'burstid': burstid,
            'datapath': datapath,
            'grd_evt': cls._find_latest(ff, f'*g_evt_{burstid}*'),
            'grd_bspec': cls._find_latest(ff, f'*g_bspec_{burstid}*'),
            'grd_btime': cls._find_latest(ff, f'*g_btime_{burstid}*'),
            'posatt': cls._find_latest(ff, f'*_posatt_{burstid}*'),
        }

        return cls(rtv_res)

    @classmethod
    def from_utc(cls, utc, t1, t2, datapath=None):
        """Retrieve GECAM daily data files covering a UTC time window.

        Determines the hourly date range spanned by ``[utc + t1, utc + t2]``
        and locates GRD event, background spectrum, background time, and
        position/attitude files for each relevant hour.

        Args:
            utc: Reference UTC time as an ISO-T string or an
                ``astropy.time.Time`` object.
            t1: Start offset relative to ``utc`` in seconds.
            t2: Stop offset relative to ``utc`` in seconds.
            datapath: Root directory of the local GECAM daily data cache.
                Defaults to ``$HEAPY_DATA_DIR/gecam/daily`` or
                ``~/Data/gecam/daily``.

        Returns:
            A ``gecamRetrieve`` instance whose ``rtv_res`` dictionary
            contains ``'utc'``, ``'t1'``, ``'t2'``, ``'datapath'``,
            ``'grd_evt'``, ``'grd_bspec'``, ``'grd_btime'``, and
            ``'posatt'`` (each a list of hourly paths).

        Note:
            A ``UserWarning`` is emitted when the requested time range spans
            more than two hours.
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('gecam', 'daily')

        ff = FileFinder(local_dir=datapath)
        utc_time, dt1, dt2, tstart, tstop = cls._resolve_utc_window(utc, t1, t2)
        hourly_dates = cls._build_utc_range(tstart, tstop, freq='h')

        if len(hourly_dates) > 2:
            warnings.warn('the time range is too long', UserWarning, stacklevel=2)

        grd_evt_list = []
        grd_bspec_list = []
        grd_btime_list = []
        posatt_list = []

        for date in hourly_dates:
            year, month, day, hour = (
                f'{date.year:d}',
                f'{date.month:02d}',
                f'{date.day:02d}',
                f'{date.hour:02d}',
            )
            day_base = f'{datapath}/{year}/{month}/{day}/GECAM_B'
            stamp = f'{year[-2:]}{month}{day}_{hour}'

            ff.local_dir = f'{day_base}/GRD_evt'
            grd_evt_list.append(cls._find_latest(ff, f'*g_evt_{stamp}*'))

            ff.local_dir = f'{day_base}/GRD_bspec'
            grd_bspec_list.append(cls._find_latest(ff, f'*g_bspec_{stamp}*'))

            ff.local_dir = f'{day_base}/GRD_btime'
            grd_btime_list.append(cls._find_latest(ff, f'*g_btime_{stamp}*'))

            ff.local_dir = f'{day_base}/posatt'
            posatt_list.append(cls._find_latest(ff, f'*_posatt_{stamp}*'))

        rtv_res = {
            'utc': utc_time.value,
            't1': dt1.value,
            't2': dt2.value,
            'datapath': datapath,
            'grd_evt': grd_evt_list,
            'grd_bspec': grd_bspec_list,
            'grd_btime': grd_btime_list,
            'posatt': posatt_list,
        }

        return cls(rtv_res)


class gridRetrieve(Retrieve):
    """Retrieve GRID data files for a UTC time window.

    Wraps ``FileFinder`` to locate GRID TTE event and detector response
    files from the local data cache.
    """

    _VALID_DETS = ('0', '1', '2', '3')

    @classmethod
    def from_utc(cls, utc, t1, t2, det, datapath=None):
        """Retrieve GRID daily data files for one detector over a UTC window.

        Determines the daily date range spanned by ``[utc + t1, utc + t2]``
        and locates TTE event and response files for the specified detector.

        Args:
            utc: Reference UTC time as an ISO-T string or an
                ``astropy.time.Time`` object.
            t1: Start offset relative to ``utc`` in seconds.
            t2: Stop offset relative to ``utc`` in seconds.
            det: Detector index as a string; must be one of
                ``'0'``, ``'1'``, ``'2'``, or ``'3'``.
            datapath: Root directory of the local GRID data cache.
                Defaults to ``$HEAPY_DATA_DIR/grid/G05`` or
                ``~/Data/grid/G05``.

        Returns:
            A ``gridRetrieve`` instance whose ``rtv_res`` dictionary contains
            ``'utc'``, ``'t1'``, ``'t2'``, ``'det'``, ``'datapath'``,
            ``'tte'``, and ``'rsp'`` (each a list of daily paths).

        Raises:
            ValueError: If ``det`` is not in ``['0', '1', '2', '3']`` or
                ``t1 > t2``.

        Note:
            A ``UserWarning`` is emitted when the requested time range spans
            more than two days.
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('grid', 'G05')

        ff = FileFinder(local_dir=datapath)
        utc_time, dt1, dt2, tstart, tstop = cls._resolve_utc_window(utc, t1, t2)
        daily_dates = cls._build_utc_range(tstart, tstop, freq='D')

        if len(daily_dates) > 2:
            warnings.warn('the time range is too long', UserWarning, stacklevel=2)

        if det not in cls._VALID_DETS:
            raise ValueError(f'invalid detector: {det}')

        tte_list = []
        rsp_list = []

        for date in daily_dates:
            year, month, day = f'{date.year:d}', f'{date.month:02d}', f'{date.day:02d}'
            ff.local_dir = f'{datapath}/{year}/{month}/{day}'
            tte_list.append(cls._find_latest(ff, f'*_tte_{year[-2:]}{month}{day}*'))
            rsp_list.append(cls._find_latest(ff, f'*_det{det}_*.rsp'))

        rtv_res = {
            'utc': utc_time.value,
            't1': dt1.value,
            't2': dt2.value,
            'det': det,
            'datapath': datapath,
            'tte': tte_list,
            'rsp': rsp_list,
        }

        return cls(rtv_res)


class epRetrieve(Retrieve):
    """Retrieve Einstein Probe WXT and FXT data files for an observation.

    Wraps ``FileFinder`` to locate calibrated event files, spectral response
    matrices, auxiliary response files, and region files from the local data
    cache for both WXT and FXT instruments.
    """

    _DS9_PIXEL_SYSTEMS = frozenset({'image', 'physical', 'detector'})
    _DS9_CENTER_SHAPES = frozenset({'circle', 'annulus', 'panda', 'ellipse', 'box'})
    _DS9_COORD_SYSTEMS = frozenset(
        {
            'image',
            'physical',
            'fk5',
            'fk4',
            'icrs',
            'galactic',
            'wcs',
            'linear',
            'detector',
            'amplifier',
        }
    )
    _WXT_SRC_RADIUS_PX = 67

    @classmethod
    def _write_wxt_src_region(cls, bkreg_path, reg_path):
        """Synthesize a 67-pixel circular WXT source region from ``bkreg_path``.

        Strips inline ``#`` comments, splits semicolon-separated clauses, skips
        exclusion clauses (leading ``-`` or ``exclude``), extracts the center of the
        first positive center-based shape (``circle``, ``annulus``, ``panda``,
        ``ellipse``, ``box``), and rejects non-pixel coordinate systems so a
        dimensionless 67-pixel radius is never written in celestial degrees.
        """

        coord_sys = None
        center = None
        with open(bkreg_path) as reg_file:
            for raw_line in reg_file:
                line = raw_line.split('#', 1)[0].strip()
                if not line or line.lower().startswith('global'):
                    continue
                for raw_clause in line.split(';'):
                    clause = raw_clause.strip()
                    if not clause or clause.lower().startswith('global'):
                        continue
                    clause_lower = clause.lower()
                    if clause_lower in cls._DS9_COORD_SYSTEMS:
                        coord_sys = clause
                        continue
                    if clause.startswith('-') or clause_lower.startswith('exclude'):
                        continue
                    match = re.match(
                        r'^(?:\+|include\s+)?([a-zA-Z]+)\s*\(\s*([^,\s]+)\s*,\s*([^,\s)]+)',
                        clause,
                        flags=re.IGNORECASE,
                    )
                    if match is not None and match.group(1).lower() in cls._DS9_CENTER_SHAPES:
                        center = (match.group(2), match.group(3))
                        break
                if center is not None:
                    break

        if center is None:
            raise ValueError(f'could not parse region center coordinates from {bkreg_path}')
        if coord_sys is not None and coord_sys.lower() not in cls._DS9_PIXEL_SYSTEMS:
            raise ValueError(
                f'WXT source region synthesis requires pixel coordinates, got {coord_sys!r} '
                f'in {bkreg_path}'
            )

        prefix = f'{coord_sys}\n' if coord_sys else ''
        with open(reg_path, 'w') as reg_file:
            reg_file.write(f'{prefix}circle({center[0]},{center[1]},{cls._WXT_SRC_RADIUS_PX})\n')

    @classmethod
    def from_wxtobs(cls, obsid, srcid, datapath=None, *, synthesize_reg=True):
        """Retrieve EP/WXT observation data files for a given source.

        Locates the calibrated event file, RMF, ARF, source region, and
        background region files for the specified observation and source.
        If the source region file is absent, it is synthesized from the
        background region file when ``synthesize_reg`` is ``True``.

        Args:
            obsid: WXT observation ID string.
            srcid: Source identifier string used in file name patterns.
            datapath: Root directory of the local EP WXT data cache.
                Defaults to ``$HEAPY_DATA_DIR/ep/WXT`` or ``~/Data/ep/WXT``.
            synthesize_reg: When ``True`` (default), synthesize a 67-pixel
                circular source region from ``bkreg`` if ``reg`` is missing.
                Set to ``False`` to skip synthesis and return ``reg=None``.

        Returns:
            An ``epRetrieve`` instance whose ``rtv_res`` dictionary contains
            metadata (``'obsid'``, ``'srcid'``) and retrieved file paths or
            ``None`` (``'evt'``, ``'rmf'``, ``'arf'``, ``'armreg'``, ``'reg'``,
            and ``'bkreg'``).
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('ep', 'WXT')

        ff = FileFinder(local_dir=f'{datapath}/{obsid}')

        evt = cls._find_latest(ff, 'ep*_cl.evt')
        rmf = cls._find_latest(ff, 'ep*.rmf')
        arf = cls._find_latest(ff, f'ep*{srcid}.arf')
        armreg = cls._find_latest(ff, 'ep*arm.reg')
        bkreg = cls._find_latest(ff, f'ep*{srcid}bk.reg')
        reg = cls._find_latest(ff, f'ep*{srcid}.reg')

        if synthesize_reg and reg is None and bkreg is not None:
            reg = bkreg[:-6] + '.reg'
            cls._write_wxt_src_region(bkreg, reg)

        rtv_res = {
            'obsid': obsid,
            'srcid': srcid,
            'evt': evt,
            'rmf': rmf,
            'arf': arf,
            'armreg': armreg,
            'reg': reg,
            'bkreg': bkreg,
        }

        return cls(rtv_res)

    @classmethod
    def from_fxtobs(cls, obsid, module, datapath=None):
        """Retrieve EP/FXT observation data files for a given module.

        Locates the calibrated event file, source-specific (or fallback
        generic) RMF and ARF, and source and background region files.

        Args:
            obsid: FXT observation ID string.
            module: FXT module identifier (e.g. ``'A'`` or ``'B'``).
            datapath: Root directory of the local EP FXT data cache.
                Defaults to ``$HEAPY_DATA_DIR/ep/FXT`` or ``~/Data/ep/FXT``.

        Returns:
            An ``epRetrieve`` instance whose ``rtv_res`` dictionary contains
            metadata (``'obsid'``, ``'module'``) and retrieved file paths or
            ``None`` (``'evt'``, ``'rmf'``, ``'arf'``, ``'reg'``, and
            ``'bkreg'``).
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('ep', 'FXT')

        ff = FileFinder(local_dir=f'{datapath}/{obsid}')

        evt = cls._find_latest(ff, f'fxt_{module}_*_cl*.fits')
        rmf = cls._find_latest(ff, f'fxt_{module}_*_src*.rmf') or cls._find_latest(
            ff, f'fxt_{module}_*.rmf'
        )
        arf = cls._find_latest(ff, f'fxt_{module}_*_src*.arf') or cls._find_latest(
            ff, f'fxt_{module}_*.arf'
        )
        reg = cls._find_latest(ff, f'fxt_{module}_*_src*.reg')
        bkreg = cls._find_latest(ff, f'fxt_{module}_*_bkg*.reg')

        rtv_res = {
            'obsid': obsid,
            'module': module,
            'evt': evt,
            'rmf': rmf,
            'arf': arf,
            'reg': reg,
            'bkreg': bkreg,
        }

        return cls(rtv_res)

    @classmethod
    def from_fxtsrc(cls, obsid, module, datapath=None):
        """Retrieve EP/FXT pre-extracted source and background products.

        Locates pre-extracted source and background event files, PHA spectra,
        RMF, and ARF for the specified observation and module.

        Args:
            obsid: FXT observation ID string.
            module: FXT module identifier (e.g. ``'A'`` or ``'B'``).
            datapath: Root directory of the local EP FXT data cache.
                Defaults to ``$HEAPY_DATA_DIR/ep/FXT`` or ``~/Data/ep/FXT``.

        Returns:
            An ``epRetrieve`` instance whose ``rtv_res`` dictionary contains
            metadata (``'obsid'``, ``'module'``) and retrieved file paths or
            ``None`` (``'src_evt'``, ``'bkg_evt'``, ``'src_spec'``,
            ``'bkg_spec'``, ``'rmf'``, and ``'arf'``).
        """

        if datapath is None:
            datapath = cls._resolve_default_datapath('ep', 'FXT')

        ff = FileFinder(local_dir=f'{datapath}/{obsid}')

        rtv_res = {
            'obsid': obsid,
            'module': module,
            'src_evt': cls._find_latest(ff, f'fxt_{module}_*_cl_src_*.fits'),
            'bkg_evt': cls._find_latest(ff, f'fxt_{module}_*_cl_bkg_*.fits'),
            'src_spec': cls._find_latest(ff, f'fxt_{module}_*_src_*.pha'),
            'bkg_spec': cls._find_latest(ff, f'fxt_{module}_*_bkg_*.pha'),
            'rmf': cls._find_latest(ff, f'fxt_{module}_*_src_*.rmf'),
            'arf': cls._find_latest(ff, f'fxt_{module}_*_src_*.arf'),
        }

        return cls(rtv_res)


class swiftRetrieve(Retrieve):
    """Retrieve Swift XRT and BAT data files for an observation.

    Wraps ``FileFinder`` to locate calibrated event files, housekeeping
    files, and attitude files for Swift XRT (WT or PC mode) and BAT
    observations from the local data cache, downloading missing archive
    files on demand from the UKSSDC ``reproc`` mirror when enabled.
    Also provides offline GRB-to-ObsID lookup against the bundled
    historical Swift GRB index under ``heapy/refs/swift/grb_obsids.json``.
    """

    _XRT_MODES = ('wt', 'pc')
    _UKSSDC_REPROC_URL = 'https://www.swift.ac.uk/archive/reproc'
    _GRB_INDEX_FILE = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'refs',
        'swift',
        'grb_obsids.json',
    )
    _STANDARD_OBSID_RE = re.compile(r'^\d{11}$')
    _TARGET_ID_RE = re.compile(r'^\d{8}$')
    _GRB_QUERY_RE = re.compile(r'^(?:GRB\s*[_-]?\s*)?(\d{6}[A-Za-z]?)$', re.IGNORECASE)

    @staticmethod
    @functools.lru_cache(maxsize=4)
    def _load_grb_index_file(index_file):
        """Load and cache immutable GRB and Target-ID lookup maps from disk."""

        with open(index_file, encoding='utf-8') as handle:
            payload = json.load(handle)

        raw_grbs = payload.get('grbs', {})
        raw_aliases = payload.get('aliases', {})
        grb_map = {}
        alias_map = {
            str(alias_name): str(canonical_name)
            for alias_name, canonical_name in raw_aliases.items()
        }
        target_map = {}
        for grb_name, obsids in raw_grbs.items():
            obs_tuple = tuple(obsids)
            grb_map[grb_name] = obs_tuple
            for obsid in obs_tuple:
                target_id = obsid[:8]
                target_map.setdefault(target_id, []).append(obsid)

        frozen_target_map = {tid: tuple(obsids) for tid, obsids in target_map.items()}

        return grb_map, alias_map, frozen_target_map

    @classmethod
    def query_obsids(cls, query):
        """Query archived Swift ObsIDs from the local historical GRB index.

        Performs a fully offline lookup against ``heapy/refs/swift/grb_obsids.json``,
        built from UKSSDC and NASA HEASARC public Swift GRB catalogs. Returns
        chronologically ordered 11-digit ObsIDs associated with the matched
        GRB; specific instrument modes (BAT event vs XRT PC/WT) and sky
        coverage must be verified separately.

        Args:
            query: GRB name (e.g. ``'GRB241025A'``, ``'GRB 241025A'``,
                ``'241025A'``, or ``'050126'``) or an 8-digit Swift Target ID
                (e.g. ``'01262165'``). Eight-digit Target ID queries are
                restricted to GRB targets in the bundled index and return only
                segments belonging to that Target ID.

        Returns:
            List of 11-digit ObsID strings (preserving leading zeros) ordered
            by observation start time, or an empty list when no entry matches.

        Raises:
            TypeError: If ``query`` is not a ``str``.
        """

        if not isinstance(query, str):
            raise TypeError(f'query must be str, got {type(query).__name__}')

        cleaned = query.strip()

        if not cleaned:
            return []

        grb_map, alias_map, target_map = cls._load_grb_index_file(cls._GRB_INDEX_FILE)

        if cls._TARGET_ID_RE.match(cleaned):
            return list(target_map.get(cleaned, ()))

        grb_match = cls._GRB_QUERY_RE.match(cleaned)

        if grb_match is not None:
            grb_key = 'GRB' + grb_match.group(1).upper()
            obsids = grb_map.get(grb_key)
            if obsids is None:
                canonical = alias_map.get(grb_key)
                obsids = grb_map.get(canonical, ()) if canonical is not None else ()

            return list(obsids)

        return []

    @classmethod
    def _extract_obs_id(cls, obsid):
        """Validate ``obsid`` and extract the trailing observation identifier."""

        if not isinstance(obsid, str):
            raise TypeError(f'obsid must be str, got {type(obsid).__name__}')

        cleaned = obsid.strip().strip('/\\')
        if not cleaned:
            raise ValueError('obsid must be a non-empty string')

        obs_id = os.path.basename(cleaned.replace('\\', '/'))
        if obs_id in ('', '.', '..'):
            raise ValueError(f'invalid obsid: {obsid!r}')

        return cleaned, obs_id

    @classmethod
    def _resolve_obs_location(cls, obsid, datapath, download):
        """Resolve local cache directory, parsed ObsID, and optional archive URL."""

        if not isinstance(download, bool):
            raise TypeError(f'download must be bool, got {type(download).__name__}')

        cleaned_obsid, obs_id = cls._extract_obs_id(obsid)

        if datapath is None:
            base_dir = cls._resolve_default_datapath('swift')
        else:
            if not isinstance(datapath, str):
                raise TypeError(f'datapath must be str or None, got {type(datapath).__name__}')
            base_dir = os.path.expanduser(datapath)

        local_dir = os.path.join(base_dir, cleaned_obsid)
        is_standard = bool(cls._STANDARD_OBSID_RE.match(obs_id))
        remote_base = f'{cls._UKSSDC_REPROC_URL}/{obs_id}' if (download and is_standard) else None

        return local_dir, obs_id, is_standard, remote_base

    @staticmethod
    def _decompress_gz_atomic(gz_path, out_path):
        """Decompress ``gz_path`` to ``out_path`` atomically if absent."""

        if os.path.exists(out_path):
            return

        out_dir = os.path.dirname(os.path.abspath(out_path))
        temp_path = None
        try:
            with (
                gzip.open(gz_path, 'rb') as src_file,
                tempfile.NamedTemporaryFile(dir=out_dir, suffix='.tmp', delete=False) as dst_file,
            ):
                temp_path = dst_file.name
                shutil.copyfileobj(src_file, dst_file)
            os.replace(temp_path, out_path)
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.remove(temp_path)

    @staticmethod
    def _find_local_match(local_dir, feature):
        """Return the last sorted local file matching ``feature``, or ``None``."""

        if not os.path.isdir(local_dir):
            return None

        local_files = [
            os.path.join(local_dir, name)
            for name in os.listdir(local_dir)
            if os.path.isfile(os.path.join(local_dir, name))
        ]
        matches = FileFinder._match_files(local_files, feature)

        return sorted(matches)[-1] if matches else None

    @classmethod
    def _retrieve_event_file(cls, finder, evt_feature, gz_feature):
        """Reuse an existing ``.evt`` file, or fetch and decompress ``.evt.gz``."""

        # Existing .evt files (such as in-place calibrated BAT events) must never be overwritten.
        local_evt = cls._find_local_match(finder.local_dir, evt_feature)

        if local_evt is not None:
            return local_evt

        evt_gz = cls._find_latest(finder, gz_feature)

        if evt_gz is None:
            return None

        evt = evt_gz[:-3]
        cls._decompress_gz_atomic(evt_gz, evt)

        return evt

    @classmethod
    def from_xrtobs(cls, obsid, mode, datapath=None, *, download=True):
        """Retrieve Swift XRT observation data files.

        Locates the calibrated event file (reusing an existing ``.evt`` or
        decompressing ``.evt.gz`` when absent), local source and background
        region files, the XRT housekeeping file, and the attitude file.
        When ``download=True`` and ``obsid`` resolves to a standard 11-digit
        ObsID, missing archive files are downloaded on demand from the UKSSDC
        ``reproc`` mirror; region files are always searched locally only.

        Args:
            obsid: Swift observation ID string (e.g. ``'01262165003'`` or
                ``'GRB241025A/01262165003'``).
            mode: XRT readout mode; must be ``'wt'`` (Windowed Timing) or
                ``'pc'`` (Photon Counting).
            datapath: Root directory of the local Swift data cache.
                Defaults to ``$HEAPY_DATA_DIR/swift`` or ``~/Data/swift``.
            download: When ``True``, download missing archive files from
                UKSSDC ``reproc`` if not already cached locally. Set to
                ``False`` for strictly offline lookup.

        Returns:
            A ``swiftRetrieve`` instance whose ``rtv_res`` dictionary contains
            metadata (``'obsid'``, ``'mode'``) and retrieved file paths or
            ``None`` (``'evt'``, ``'reg'``, ``'bkreg'``, ``'xhd'``, and
            ``'att'``).

        Raises:
            TypeError: If ``obsid``, ``datapath``, or ``download`` has an
                invalid type.
            ValueError: If ``obsid`` is empty or ``mode`` is not ``'wt'`` or
                ``'pc'``.
        """

        if mode not in cls._XRT_MODES:
            raise ValueError("xrt mode only allowed to be 'wt' or 'pc'")

        local_dir, obs_id, is_standard, remote_base = cls._resolve_obs_location(
            obsid, datapath, download
        )

        event_dir = os.path.join(local_dir, 'xrt', 'event')
        event_url = f'{remote_base}/xrt/event' if remote_base is not None else None
        event_finder = FileFinder(local_dir=event_dir, https_url=event_url)
        evt = cls._retrieve_event_file(
            event_finder,
            f'sw{obs_id}x{mode}*po_cl.evt',
            f'sw{obs_id}x{mode}*po_cl.evt.gz',
        )

        reg_finder = FileFinder(local_dir=event_dir)
        bkreg = cls._find_latest(reg_finder, f'sw{obs_id}x{mode}*pobk.reg')
        reg = cls._find_latest(reg_finder, f'sw{obs_id}x{mode}*po.reg')

        hk_dir = os.path.join(local_dir, 'xrt', 'hk')
        hk_url = f'{remote_base}/xrt/hk' if remote_base is not None else None
        hk_finder = FileFinder(local_dir=hk_dir, https_url=hk_url)
        xhd_feature = f'sw{obs_id}xhd.hk.gz' if is_standard else 'sw*xhd.hk.gz'
        xhd = cls._find_latest(hk_finder, xhd_feature)

        auxil_dir = os.path.join(local_dir, 'auxil')
        auxil_url = f'{remote_base}/auxil' if remote_base is not None else None
        auxil_finder = FileFinder(local_dir=auxil_dir, https_url=auxil_url)
        att_feature = f'sw{obs_id}pat.fits.gz' if is_standard else 'sw*pat.fits.gz'
        att = cls._find_latest(auxil_finder, att_feature)

        rtv_res = {
            'obsid': obsid,
            'mode': mode,
            'evt': evt,
            'reg': reg,
            'bkreg': bkreg,
            'xhd': xhd,
            'att': att,
        }

        return cls(rtv_res)

    @classmethod
    def from_batobs(cls, obsid, datapath=None, *, download=True):
        """Retrieve Swift BAT observation data files.

        Locates the unfiltered BAT event file (reusing an existing ``.evt`` or
        decompressing ``.evt.gz`` when absent), calibration database file,
        detector mask, satellite attitude file, and auxiliary event file.
        When ``download=True`` and ``obsid`` resolves to a standard 11-digit
        ObsID, missing archive files are downloaded on demand from the UKSSDC
        ``reproc`` mirror.

        Args:
            obsid: Swift observation ID string (e.g. ``'01262165000'`` or
                ``'GRB241025A/01262165000'``).
            datapath: Root directory of the local Swift data cache.
                Defaults to ``$HEAPY_DATA_DIR/swift`` or ``~/Data/swift``.
            download: When ``True``, download missing archive files from
                UKSSDC ``reproc`` if not already cached locally. Set to
                ``False`` for strictly offline lookup.

        Returns:
            A ``swiftRetrieve`` instance whose ``rtv_res`` dictionary contains
            ``'obsid'`` metadata and retrieved file paths or ``None``
            (``'ufevt'``, ``'caldb'``, ``'detmask'``, ``'att'``, and
            ``'aux'``).

        Raises:
            TypeError: If ``obsid``, ``datapath``, or ``download`` has an
                invalid type.
            ValueError: If ``obsid`` is empty.
        """

        local_dir, obs_id, is_standard, remote_base = cls._resolve_obs_location(
            obsid, datapath, download
        )

        event_dir = os.path.join(local_dir, 'bat', 'event')
        event_url = f'{remote_base}/bat/event' if remote_base is not None else None
        event_finder = FileFinder(local_dir=event_dir, https_url=event_url)
        ufevt_feature = f'sw{obs_id}bevshsp_uf.evt' if is_standard else 'sw*bevshsp_uf.evt'
        ufevt_gz_feature = f'sw{obs_id}bevshsp_uf.evt.gz' if is_standard else 'sw*bevshsp_uf.evt.gz'
        ufevt = cls._retrieve_event_file(event_finder, ufevt_feature, ufevt_gz_feature)
        aux_feature = f'sw{obs_id}bevtr.fits.gz' if is_standard else 'sw*bevtr.fits.gz'
        aux = cls._find_latest(event_finder, aux_feature)

        hk_dir = os.path.join(local_dir, 'bat', 'hk')
        hk_url = f'{remote_base}/bat/hk' if remote_base is not None else None
        hk_finder = FileFinder(local_dir=hk_dir, https_url=hk_url)
        caldb_feature = f'sw{obs_id}bgocb.hk.gz' if is_standard else 'sw*bgocb.hk.gz'
        detmask_feature = f'sw{obs_id}bdecb.hk.gz' if is_standard else 'sw*bdecb.hk.gz'
        caldb = cls._find_latest(hk_finder, caldb_feature)
        detmask = cls._find_latest(hk_finder, detmask_feature)

        auxil_dir = os.path.join(local_dir, 'auxil')
        auxil_url = f'{remote_base}/auxil' if remote_base is not None else None
        auxil_finder = FileFinder(local_dir=auxil_dir, https_url=auxil_url)
        att_feature = f'sw{obs_id}sat.fits.gz' if is_standard else 'sw*sat.fits.gz'
        att = cls._find_latest(auxil_finder, att_feature)

        rtv_res = {
            'obsid': obsid,
            'ufevt': ufevt,
            'caldb': caldb,
            'detmask': detmask,
            'att': att,
            'aux': aux,
        }

        return cls(rtv_res)
