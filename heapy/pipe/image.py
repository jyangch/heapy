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
import warnings

from astropy import table
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go
from plotly.subplots import make_subplots

from ..auto.signal import ppSignal
from ..data.retrieve import epRetrieve, swiftRetrieve
from ..region import app as region_app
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
from ..util.psf import FXT_PSF_PARAMS, XRT_PSF_PARAMS, evaluate_king_gaussian
from ..util.time import ep_met_to_utc, ep_utc_to_met, swift_met_to_utc, swift_utc_to_met
from ..util.tools import clear_memoized_property, json_dump, memoized_property, validate_scalar
from .filter import Filter
from .pipe_util import (
    ExposureRebinCurveResult,
    build_rebin_grid,
    calc_met_ulp_tol,
    clear_curve_result,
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
    _RESERVED_SELECTOR_KWARGS = ('file', 'regfile', 'bkregfile')
    _UNSET = object()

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
        self._slice_met_range = None
        self._rollback_snapshot_paths = set()

        self.prefix = ''

        self._init_xselect()

    @staticmethod
    def _run_xselect(commands, cwd=None):
        """Run an ``xselect`` session with ``commands`` followed by ``exit/no``."""

        return run_headas_command(
            'xselect', input_text='\n'.join(commands) + '\nexit\nno\n', cwd=cwd
        )

    def _run_commands(self, commands, cwd=None):

        return run_headas_command(commands, cwd=cwd)

    def _get_raw_bkregfile(self):
        """Return the unquoted absolute path to the raw background region file."""

        return os.path.abspath(self._bkregfile)

    def _get_effective_bkregfile(self, bkregfile, arm=None, armregfile=_UNSET):
        """Return the xselect background region argument for the given inputs."""

        return os.path.abspath(bkregfile)

    @staticmethod
    def _build_xselect_commands(base_dir, evt_name, regfile, bkreg_arg, outputs):
        """Build xselect commands extracting source and background products."""

        src_lc, bkg_lc, src_pi, bkg_pi, src_evt, bkg_evt = outputs

        return [
            'xsel',
            'read events',
            base_dir,
            evt_name,
            'yes',
            f'filter region {regfile}',
            'extract curve',
            f'save curve {src_lc}',
            'extract spectrum',
            f'save spectrum {src_pi}',
            'extract events',
            f'save events {src_evt}',
            'no',
            'clear events',
            'clear region',
            f'filter region {bkreg_arg}',
            'extract curve',
            f'save curve {bkg_lc}',
            'extract spectrum',
            f'save spectrum {bkg_pi}',
            'extract events',
            f'save events {bkg_evt}',
            'no',
        ]

    def _get_live_product_paths(self, file_path=None):
        """Return the 6 live output file paths ordered as lc, pi, evt pairs."""

        base_dir = os.path.dirname(self.file if file_path is None else os.path.abspath(file_path))
        curve_savepath = base_dir + f'/{self.prefix}curve'
        spectra_savepath = base_dir + f'/{self.prefix}spectra'
        events_savepath = base_dir + f'/{self.prefix}events'

        return (
            curve_savepath + '/src.lc',
            curve_savepath + '/bkg.lc',
            spectra_savepath + '/src.pi',
            spectra_savepath + '/bkg.pi',
            events_savepath + '/src.evt',
            events_savepath + '/bkg.evt',
        )

    def _get_commit_removal_paths(self, file_path=None):
        """Return auxiliary stale product paths removed atomically on commit."""

        return ()

    def _clear_lc_grid_state(self):
        """Clear grid-bound explicit light-curve results without dropping base caches."""

        clear_curve_result(self, ExposureRebinCurveResult)

    def _on_region_commit(self):
        """Clear memoized properties and grid-bound explicit light-curve state."""

        clear_memoized_property(self)
        self._clear_lc_grid_state()

    @staticmethod
    def _stage_and_replace_files(cand_outputs, live_targets, remove_targets=()):
        """Stage candidate files, atomically swap live targets, and drop stale files.

        Moves any existing ``remove_targets`` into managed temporary backups during
        the same atomic swap phase and derives rollback targets directly from
        on-disk staged/source file existence so an interruption (including
        ``KeyboardInterrupt``) before or after ``os.replace`` restores every
        replaced or moved file cleanly.
        """

        staged_triples = []
        staged_removals = []
        swap_started = False
        restore_failed = False
        try:
            for cand_path, target_path in zip(cand_outputs, live_targets, strict=True):
                target_dir = os.path.dirname(target_path)
                os.makedirs(target_dir, exist_ok=True)
                base_name = os.path.basename(target_path)

                with tempfile.NamedTemporaryFile(
                    dir=target_dir, prefix=f'.{base_name}.staged_', delete=False
                ) as staged_fh:
                    staged_path = staged_fh.name
                staged_triples.append((staged_path, target_path, None))
                shutil.copy2(cand_path, staged_path)

                if os.path.exists(target_path):
                    with tempfile.NamedTemporaryFile(
                        dir=target_dir, prefix=f'.{base_name}.bak_', delete=False
                    ) as backup_fh:
                        backup_path = backup_fh.name
                    staged_triples[-1] = (staged_path, target_path, backup_path)
                    shutil.copy2(target_path, backup_path)

            for rem_path in remove_targets:
                if not os.path.exists(rem_path):
                    continue
                rem_dir = os.path.dirname(rem_path)
                rem_base = os.path.basename(rem_path)
                with tempfile.NamedTemporaryFile(
                    dir=rem_dir, prefix=f'.{rem_base}.bak_', delete=False
                ) as rem_bak_fh:
                    rem_bak_path = rem_bak_fh.name
                staged_removals.append((rem_path, rem_bak_path))

            swap_started = True
            for staged_path, target_path, _ in staged_triples:
                os.replace(staged_path, target_path)

            for rem_path, rem_bak_path in staged_removals:
                os.replace(rem_path, rem_bak_path)
        except BaseException:
            if swap_started:
                try:
                    for rem_path, rem_bak_path in reversed(staged_removals):
                        if not os.path.exists(rem_path) and os.path.exists(rem_bak_path):
                            os.replace(rem_bak_path, rem_path)
                    for staged_path, target_path, backup_path in reversed(staged_triples):
                        if not os.path.exists(staged_path):
                            if backup_path is not None and os.path.exists(backup_path):
                                os.replace(backup_path, target_path)
                            elif backup_path is None and os.path.exists(target_path):
                                os.remove(target_path)
                except BaseException:
                    restore_failed = True
                    raise
            raise
        finally:
            cleanup_errors = []
            for staged_path, _, backup_path in staged_triples:
                if os.path.exists(staged_path):
                    try:
                        os.remove(staged_path)
                    except OSError as exc:
                        cleanup_errors.append(f'{staged_path}: {exc}')
                if not restore_failed and backup_path is not None and os.path.exists(backup_path):
                    try:
                        os.remove(backup_path)
                    except OSError as exc:
                        cleanup_errors.append(f'{backup_path}: {exc}')
            for _, rem_bak_path in staged_removals:
                if not restore_failed and os.path.exists(rem_bak_path):
                    try:
                        os.remove(rem_bak_path)
                    except OSError as exc:
                        cleanup_errors.append(f'{rem_bak_path}: {exc}')
            if cleanup_errors:
                warnings.warn(
                    'failed to clean up temporary commit files: ' + '; '.join(cleanup_errors),
                    UserWarning,
                    stacklevel=2,
                )

    def _init_xselect(self, file_path=None):

        target_file = self._file if file_path is None else file_path
        target_abs = os.path.abspath(target_file)
        base_dir = os.path.dirname(target_abs)
        live_outputs = self._get_live_product_paths(target_abs)

        with tempfile.TemporaryDirectory(prefix='heapy_xsel_') as tmpdir:
            cand_outputs = (
                os.path.join(tmpdir, 'src.lc'),
                os.path.join(tmpdir, 'bkg.lc'),
                os.path.join(tmpdir, 'src.pi'),
                os.path.join(tmpdir, 'bkg.pi'),
                os.path.join(tmpdir, 'src.evt'),
                os.path.join(tmpdir, 'bkg.evt'),
            )
            commands = self._build_xselect_commands(
                base_dir, os.path.basename(target_abs), self.regfile, self.bkregfile, cand_outputs
            )
            stdout, stderr = self._run_xselect(commands)

            missing = [path for path in cand_outputs if not os.path.exists(path)]
            if missing:
                detail = (stderr or stdout).strip()
                raise RuntimeError(f'xselect did not create expected outputs {missing}: {detail}')

            for lc_path in (cand_outputs[0], cand_outputs[1]):
                with fits.open(lc_path) as lc_hdu:
                    _ = len(lc_hdu)

            with fits.open(cand_outputs[2]) as src_hdu:
                cand_src_backscale = float(src_hdu['SPECTRUM'].header['BACKSCAL'])

            with fits.open(cand_outputs[3]) as bkg_hdu:
                cand_bkg_backscale = float(bkg_hdu['SPECTRUM'].header['BACKSCAL'])

            if not (np.isfinite(cand_src_backscale) and np.isfinite(cand_bkg_backscale)):
                raise ValueError(
                    f'BACKSCAL must be finite, got src={cand_src_backscale}, '
                    f'bkg={cand_bkg_backscale}'
                )
            if cand_src_backscale <= 0:
                raise ValueError(f'src_backscale must be positive, got {cand_src_backscale}')
            if cand_bkg_backscale <= 0:
                raise ValueError(f'bkg_backscale must be positive, got {cand_bkg_backscale}')

            cand_backscale = cand_src_backscale / cand_bkg_backscale

            with fits.open(target_abs) as hdu:
                cand_event = table.Table.read(hdu['EVENTS'])
                cand_gti = table.Table.read(hdu['GTI'])
                cand_mintime = float(hdu['EVENTS'].header['TSTART'])

            with fits.open(cand_outputs[4]) as src_hdu:
                cand_src_event = table.Table.read(src_hdu['EVENTS'])

            with fits.open(cand_outputs[5]) as bkg_hdu:
                cand_bkg_event = table.Table.read(bkg_hdu['EVENTS'])

            cand_filter = Filter(cand_event)
            cand_src_filter = Filter(cand_src_event)
            cand_bkg_filter = Filter(cand_bkg_event)

            self._stage_and_replace_files(
                cand_outputs,
                live_outputs,
                remove_targets=self._get_commit_removal_paths(target_abs),
            )

        self._file = target_file
        (
            self.src_curvefile,
            self.bkg_curvefile,
            self.src_specfile,
            self.bkg_specfile,
            self.src_evtfile,
            self.bkg_evtfile,
        ) = live_outputs
        self.src_backscale = cand_src_backscale
        self.bkg_backscale = cand_bkg_backscale
        self.backscale = cand_backscale

        self._event = cand_event
        self._gti = cand_gti
        self._mintime = cand_mintime
        self._src_event = cand_src_event
        self._bkg_event = cand_bkg_event
        self._filter = cand_filter
        self._src_filter = cand_src_filter
        self._bkg_filter = cand_bkg_filter
        self._filter_info = {'time': None, 'pi': None, 'tag': None}
        self._time_filter = None
        self._pi_filter = None
        self._slice_met_range = None

        self._on_region_commit()

    def _cleanup_unused_rollback_snapshots(self):
        """Delete managed rollback snapshots no longer referenced by live paths."""

        snapshots = getattr(self, '_rollback_snapshot_paths', None)
        if not snapshots:
            return

        active_realpaths = {
            os.path.realpath(self._regfile),
            os.path.realpath(self._bkregfile),
        }
        for snap_path in list(snapshots):
            if os.path.realpath(snap_path) in active_realpaths:
                continue
            if os.path.exists(snap_path):
                try:
                    os.remove(snap_path)
                except OSError as exc:
                    warnings.warn(
                        f'failed to remove obsolete rollback snapshot {snap_path}: {exc}',
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
            snapshots.discard(snap_path)

    def _extract_region_candidate(self, regfile, bkregfile, *, arm=None, armregfile=_UNSET):
        """Extract candidates in isolation, replay state, and commit atomically."""

        saved_info = dict(getattr(self, '_filter_info', {'time': None, 'pi': None, 'tag': None}))
        raw_time = getattr(self, '_time_filter', None)
        raw_pi = getattr(self, '_pi_filter', None)
        saved_time = list(raw_time) if raw_time is not None else None
        saved_pi = list(raw_pi) if raw_pi is not None else None
        has_timezero = hasattr(self, '_timezero')
        saved_timezero = getattr(self, '_timezero', None)
        saved_slice_range = getattr(self, '_slice_met_range', None)

        base_dir = os.path.dirname(self.file)
        cand_reg_abs = os.path.abspath(regfile)
        cand_bkg_abs = os.path.abspath(bkregfile)
        cand_bkreg_arg = self._get_effective_bkregfile(cand_bkg_abs, arm=arm, armregfile=armregfile)
        live_targets = self._get_live_product_paths()

        with tempfile.TemporaryDirectory(prefix='heapy_xsel_') as tmpdir:
            cand_outputs = (
                os.path.join(tmpdir, 'src.lc'),
                os.path.join(tmpdir, 'bkg.lc'),
                os.path.join(tmpdir, 'src.pi'),
                os.path.join(tmpdir, 'bkg.pi'),
                os.path.join(tmpdir, 'src.evt'),
                os.path.join(tmpdir, 'bkg.evt'),
            )
            commands = self._build_xselect_commands(
                base_dir, os.path.basename(self.file), cand_reg_abs, cand_bkreg_arg, cand_outputs
            )
            stdout, stderr = self._run_xselect(commands, cwd=tmpdir)

            missing = [path for path in cand_outputs if not os.path.exists(path)]
            if missing:
                detail = (stderr or stdout).strip()
                raise RuntimeError(f'xselect did not create expected outputs {missing}: {detail}')

            for lc_path in (cand_outputs[0], cand_outputs[1]):
                with fits.open(lc_path) as lc_hdu:
                    _ = len(lc_hdu)

            with fits.open(cand_outputs[2]) as src_hdu:
                cand_src_backscale = float(src_hdu['SPECTRUM'].header['BACKSCAL'])

            with fits.open(cand_outputs[3]) as bkg_hdu:
                cand_bkg_backscale = float(bkg_hdu['SPECTRUM'].header['BACKSCAL'])

            if not (np.isfinite(cand_src_backscale) and np.isfinite(cand_bkg_backscale)):
                raise ValueError(
                    f'BACKSCAL must be finite, got src={cand_src_backscale}, '
                    f'bkg={cand_bkg_backscale}'
                )
            if cand_src_backscale <= 0:
                raise ValueError(f'src_backscale must be positive, got {cand_src_backscale}')
            if cand_bkg_backscale <= 0:
                raise ValueError(f'bkg_backscale must be positive, got {cand_bkg_backscale}')

            cand_backscale = cand_src_backscale / cand_bkg_backscale

            with fits.open(self.file) as hdu:
                cand_event = table.Table.read(hdu['EVENTS'])
                cand_gti = table.Table.read(hdu['GTI'])
                cand_mintime = float(hdu['EVENTS'].header['TSTART'])

            with fits.open(cand_outputs[4]) as src_hdu:
                cand_src_event = table.Table.read(src_hdu['EVENTS'])

            with fits.open(cand_outputs[5]) as bkg_hdu:
                cand_bkg_event = table.Table.read(bkg_hdu['EVENTS'])

            if saved_slice_range is not None:
                met_t1, met_t2 = saved_slice_range
                cand_event = cand_event[
                    (cand_event['TIME'] >= met_t1) & (cand_event['TIME'] <= met_t2)
                ]
                cand_src_event = cand_src_event[
                    (cand_src_event['TIME'] >= met_t1) & (cand_src_event['TIME'] <= met_t2)
                ]
                cand_bkg_event = cand_bkg_event[
                    (cand_bkg_event['TIME'] >= met_t1) & (cand_bkg_event['TIME'] <= met_t2)
                ]

            cand_filter = Filter(cand_event)
            cand_src_filter = Filter(cand_src_event)
            cand_bkg_filter = Filter(cand_bkg_event)
            for evt_filter in (cand_filter, cand_src_filter, cand_bkg_filter):
                for expr in saved_info.values():
                    evt_filter.eval(expr)

            self._stage_and_replace_files(
                cand_outputs,
                live_targets,
                remove_targets=self._get_commit_removal_paths(),
            )

        self._regfile = cand_reg_abs
        self._bkregfile = cand_bkg_abs
        if arm is not None and hasattr(self, '_arm'):
            self._arm = arm
        if armregfile is not self._UNSET and hasattr(self, '_armregfile'):
            self._armregfile = armregfile

        (
            self.src_curvefile,
            self.bkg_curvefile,
            self.src_specfile,
            self.bkg_specfile,
            self.src_evtfile,
            self.bkg_evtfile,
        ) = live_targets
        self.src_backscale = cand_src_backscale
        self.bkg_backscale = cand_bkg_backscale
        self.backscale = cand_backscale

        self._event = cand_event
        self._gti = cand_gti
        self._mintime = cand_mintime
        self._src_event = cand_src_event
        self._bkg_event = cand_bkg_event
        self._filter = cand_filter
        self._src_filter = cand_src_filter
        self._bkg_filter = cand_bkg_filter
        self._filter_info = dict(saved_info)
        self._time_filter = saved_time
        self._pi_filter = saved_pi
        if has_timezero:
            self._timezero = saved_timezero
        self._slice_met_range = saved_slice_range

        self._on_region_commit()
        self._cleanup_unused_rollback_snapshots()

    @staticmethod
    def _merge_selector_kwargs(
        defaults, selector_kwargs, *, reserved=('file', 'regfile', 'bkregfile')
    ):
        """Copy caller selector kwargs, reject reserved keys, and apply defaults."""

        if selector_kwargs is None:
            merged = {}
        elif isinstance(selector_kwargs, dict):
            merged = dict(selector_kwargs)
        else:
            raise TypeError(
                f'selector_kwargs must be dict or None, got {type(selector_kwargs).__name__}'
            )

        conflicts = [key for key in reserved if key in merged]
        if conflicts:
            raise ValueError(f'selector_kwargs must not override reserved keys: {conflicts}')

        for key, value in defaults.items():
            merged.setdefault(key, value)

        return merged

    @classmethod
    def _get_init_selector_defaults(cls, init_kwargs):
        """Return default select_region kwargs inferred from class init kwargs."""

        return {'psf_params': cls._PSF_PARAMS}

    @classmethod
    def _merge_selector_result_into_init(cls, selection, init_kwargs):
        """Merge selector output state into subclass constructor kwargs."""

        return dict(init_kwargs)

    @classmethod
    def from_region_selector(
        cls,
        file,
        *,
        regfile=None,
        bkregfile=None,
        overlays=None,
        selector_kwargs=None,
        **init_kwargs,
    ):
        """Launch the interactive region selector and construct an Image instance.

        Args:
            file: Path to the input event FITS file.
            regfile: Optional initial source region file and save target.
            bkregfile: Optional initial background region file and save target.
            overlays: Optional sequence of read-only reference region files.
            selector_kwargs: Optional extra keyword arguments forwarded to
                ``select_region``.
            **init_kwargs: Additional keyword arguments passed to ``cls(...)``.

        Returns:
            Initialized instance of ``cls`` bound to the saved region files.

        Raises:
            RuntimeError: If the selector exits without saving region files.
        """

        kwargs = cls._merge_selector_kwargs(
            cls._get_init_selector_defaults(init_kwargs),
            selector_kwargs,
            reserved=cls._RESERVED_SELECTOR_KWARGS,
        )
        if overlays is not None:
            kwargs['overlays'] = overlays

        selection = region_app.select_region(file, regfile=regfile, bkregfile=bkregfile, **kwargs)
        if not selection.get('saved'):
            raise RuntimeError('region selection was cancelled before saving')

        merged_init = cls._merge_selector_result_into_init(selection, init_kwargs)

        return cls(file, selection['regfile'], selection['bkregfile'], **merged_init)

    def _get_selector_defaults(self):
        """Return default select_region kwargs for editing this instance."""

        return {'psf_params': self._PSF_PARAMS, 'timezero': self.timezero}

    def _validate_selector_result(self, selection):
        """Validate selector output before re-extracting edited regions."""

        return None

    def _get_post_edit_warning(self):
        """Return an optional warning message after a committed region edit."""

        return None

    @staticmethod
    def _read_file_bytes_if_exists(path):
        """Return raw file bytes when ``path`` is an existing file, else ``None``."""

        if not os.path.isfile(path):
            return None

        with open(path, 'rb') as handle:
            data = handle.read()

        return data

    @staticmethod
    def _write_bytes_atomic(path, data):
        """Atomically write raw bytes to ``path`` using a same-directory temp file."""

        target_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(target_dir, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target_dir, prefix='.tmp_', delete=False
            ) as handle:
                temp_path = handle.name
                handle.write(data)
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.remove(temp_path)

    @staticmethod
    def _allocate_rollback_snapshot_path(events_dir, base_name, avoid_realpaths):
        """Choose a rollback snapshot path avoiding active target paths."""

        candidate = os.path.join(events_dir, base_name)

        if os.path.realpath(candidate) not in avoid_realpaths:
            return candidate

        stem, ext = os.path.splitext(base_name)
        index = 1
        while True:
            candidate = os.path.join(events_dir, f'{stem}_{index}{ext}')

            if os.path.realpath(candidate) not in avoid_realpaths:
                return candidate
            index += 1

    def _bind_rollback_snapshots(
        self,
        old_reg_abs,
        new_reg_abs,
        old_reg_bytes,
        old_bkg_abs,
        new_bkg_abs,
        old_bkg_bytes,
    ):
        """Persist old region bytes on overwrite failure and rebind atomically."""

        events_dir = os.path.dirname(self.file) + f'/{self.prefix}events'
        saved_realpaths = {os.path.realpath(new_reg_abs), os.path.realpath(new_bkg_abs)}
        avoid_realpaths = saved_realpaths | {
            os.path.realpath(old_reg_abs),
            os.path.realpath(old_bkg_abs),
        }
        pending_writes = []
        new_reg_binding = None
        new_bkg_binding = None
        preserved_notes = []

        old_reg_changed = old_reg_bytes is not None and (
            os.path.realpath(old_reg_abs) in saved_realpaths
            or self._read_file_bytes_if_exists(old_reg_abs) != old_reg_bytes
        )
        if old_reg_changed:
            snap_src = self._allocate_rollback_snapshot_path(
                events_dir, '.prev_src.reg', avoid_realpaths
            )
            avoid_realpaths.add(os.path.realpath(snap_src))
            pending_writes.append((snap_src, old_reg_bytes))
            new_reg_binding = snap_src
            preserved_notes.append(f'source snapshot={snap_src}')

        old_bkg_changed = old_bkg_bytes is not None and (
            os.path.realpath(old_bkg_abs) in saved_realpaths
            or self._read_file_bytes_if_exists(old_bkg_abs) != old_bkg_bytes
        )
        if old_bkg_changed:
            snap_bkg = self._allocate_rollback_snapshot_path(
                events_dir, '.prev_bkg.reg', avoid_realpaths
            )
            pending_writes.append((snap_bkg, old_bkg_bytes))
            new_bkg_binding = snap_bkg
            preserved_notes.append(f'background snapshot={snap_bkg}')

        for snap_path, data in pending_writes:
            self._write_bytes_atomic(snap_path, data)

        if pending_writes:
            snapshots = getattr(self, '_rollback_snapshot_paths', None)
            if snapshots is None:
                snapshots = set()
                self._rollback_snapshot_paths = snapshots
            for snap_path, _ in pending_writes:
                snapshots.add(snap_path)
            if new_reg_binding is not None:
                self._regfile = new_reg_binding
            if new_bkg_binding is not None:
                self._bkregfile = new_bkg_binding

        return preserved_notes

    def edit_region(self, overlays=None, selector_kwargs=None):
        """Interactively edit regions and commit updated products atomically.

        Args:
            overlays: Optional sequence of read-only reference region files.
            selector_kwargs: Optional extra keyword arguments forwarded to
                ``select_region``.

        Returns:
            ``True`` if new regions were saved and committed, ``False`` if the
            selector exited without saving.

        Raises:
            RuntimeError: If candidate extraction or commit fails after saving.
                Previously extracted products and object state remain intact,
                and any overwritten original region file is rebound to a
                persisted old-region snapshot.
        """

        old_reg_abs = os.path.abspath(self._regfile)
        old_bkg_abs = self._get_raw_bkregfile()
        old_reg_bytes = self._read_file_bytes_if_exists(old_reg_abs)
        old_bkg_bytes = self._read_file_bytes_if_exists(old_bkg_abs)

        kwargs = self._merge_selector_kwargs(
            self._get_selector_defaults(),
            selector_kwargs,
            reserved=self._RESERVED_SELECTOR_KWARGS,
        )
        if overlays is not None:
            kwargs['overlays'] = overlays

        selection = region_app.select_region(
            self.file, regfile=old_reg_abs, bkregfile=old_bkg_abs, **kwargs
        )
        if not selection.get('saved'):
            return False

        new_reg_abs = os.path.abspath(selection['regfile'])
        new_bkg_abs = os.path.abspath(selection['bkregfile'])
        new_arm = (
            bool(selection['arm'])
            if (hasattr(self, '_arm') and selection.get('arm') is not None)
            else None
        )

        try:
            self._validate_selector_result(selection)
            self._extract_region_candidate(new_reg_abs, new_bkg_abs, arm=new_arm)
        except Exception as exc:
            preserved = self._bind_rollback_snapshots(
                old_reg_abs,
                new_reg_abs,
                old_reg_bytes,
                old_bkg_abs,
                new_bkg_abs,
                old_bkg_bytes,
            )
            snapshot_note = f'; preserved old {", ".join(preserved)}' if preserved else ''
            raise RuntimeError(
                f'region files were saved (regfile={new_reg_abs}, bkregfile={new_bkg_abs}), '
                f'but re-extraction failed{snapshot_note}: {exc}'
            ) from exc
        except BaseException:
            self._bind_rollback_snapshots(
                old_reg_abs,
                new_reg_abs,
                old_reg_bytes,
                old_bkg_abs,
                new_bkg_abs,
                old_bkg_bytes,
            )
            raise

        warning_msg = self._get_post_edit_warning()
        if warning_msg:
            warnings.warn(warning_msg, UserWarning, stacklevel=2)

        return True

    @property
    def file(self):
        """Return the absolute path to the event FITS file."""

        return os.path.abspath(self._file)

    @file.setter
    def file(self, new_file):

        validate_required_paths(file=new_file)
        self._init_xselect(file_path=new_file)

    def _update_filter(
        self, filter_info=None, *, time_filter=_UNSET, timezero=_UNSET, pi_filter=_UNSET
    ):

        target_info = self._filter_info if filter_info is None else filter_info
        cand_filters = (Filter(self._event), Filter(self._src_event), Filter(self._bkg_event))
        for evt_filter in cand_filters:
            for expr in target_info.values():
                evt_filter.eval(expr)

        self._filter_info = dict(target_info)
        self._filter, self._src_filter, self._bkg_filter = cand_filters
        if time_filter is not self._UNSET:
            self._time_filter = time_filter
        if timezero is not self._UNSET:
            self._timezero = timezero
        if pi_filter is not self._UNSET:
            self._pi_filter = pi_filter
        clear_memoized_property(self)
        self._clear_lc_grid_state()

    def _update_region_attr(self, attr_name, new_value):
        """Atomically update a region attribute via candidate extraction and rollback."""

        regfile = self._regfile
        bkregfile = self._bkregfile
        arm = None
        armregfile = self._UNSET

        if attr_name == '_regfile':
            regfile = new_value
        elif attr_name == '_bkregfile':
            bkregfile = new_value
        elif attr_name == '_arm':
            arm = new_value
        elif attr_name == '_armregfile':
            armregfile = new_value
        else:
            raise ValueError(f'unsupported region attribute: {attr_name!r}')

        self._extract_region_candidate(regfile, bkregfile, arm=arm, armregfile=armregfile)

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
        prev_slice = getattr(self, '_slice_met_range', None)
        if prev_slice is None:
            self._slice_met_range = (met_t1, met_t2)
        else:
            self._slice_met_range = (max(prev_slice[0], met_t1), min(prev_slice[1], met_t2))

        clear_memoized_property(self)
        self._clear_lc_grid_state()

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
        self._update_filter(cand_info, time_filter=t1t2, timezero=timezero)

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
        self._update_filter(cand_info, pi_filter=p1p2)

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
    def _time_filter_bounds(self):

        if self._filter_info['time'] is None:
            if len(self._event) == 0:
                raise ValueError('event table is empty')

            return (
                float(np.floor(np.min(self._event['TIME'])) - self.timezero),
                float(np.ceil(np.max(self._event['TIME'])) - self.timezero),
            )
        else:
            return tuple(self._time_filter)

    @property
    def time_filter(self):
        """Return a copy of the active time-filter window ``[t1, t2]`` in seconds.

        When no time filter is set, returns the floored/ceiled span of the
        full event table relative to ``timezero``. Mutating the returned list
        does not modify this instance; use :meth:`filter_time` to update it.
        """

        return list(self._time_filter_bounds)

    @memoized_property()
    def _pi_filter_bounds(self):

        if self._filter_info['pi'] is None:
            if len(self._event) == 0:
                raise ValueError('event table is empty')

            return (np.min(self._event['PI']), np.max(self._event['PI']))
        else:
            return tuple(self._pi_filter)

    @property
    def pi_filter(self):
        """Return a copy of the active PI filter window ``[p1, p2]``.

        When no PI filter is set, returns the full PI range of the event
        table. Mutating the returned list does not modify this instance;
        use :meth:`filter_pi` to update it.
        """

        return list(self._pi_filter_bounds)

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
        """Return filtered background event times in seconds relative to ``timezero``."""

        return np.array(self.bkg_event['TIME'], dtype=float) - self.timezero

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
        self._clear_lc_grid_state()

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
        self._clear_lc_grid_state()

    @property
    def lc_params(self):
        """Return the light-curve cache key as ``(lc_t1t2, lc_binsize)``."""

        return (self.lc_t1t2, self.lc_binsize)

    @property
    def _lc_cache_params(self):

        return (*self.lc_params, self.timezero)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_ts(self):
        """Return source-region event times within the light curve window in seconds."""

        idx = (self.src_ts >= self.lc_t1t2[0]) & (self.src_ts <= self.lc_t1t2[1])

        return self.src_ts[idx]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bkg_ts(self):
        """Return background-region event times within the light curve window in seconds."""

        idx = (self.bkg_ts >= self.lc_t1t2[0]) & (self.bkg_ts <= self.lc_t1t2[1])

        return self.bkg_ts[idx]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bins(self):
        """Return the light curve bin edges array in seconds."""

        if self.lc_binsize <= 0:
            raise ValueError('lc_binsize must be positive')
        if self.lc_t1t2[1] <= self.lc_t1t2[0]:
            raise ValueError('lc_t1t2 must satisfy t1 < t2')

        tol = 1e-9 * self.lc_binsize

        return np.arange(self.lc_t1t2[0], self.lc_t1t2[1] + tol, self.lc_binsize)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bin_list(self):
        """Return light curve bin boundaries as an (N, 2) array in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return np.vstack((lbins, rbins)).T

    @memoized_property(lambda self: self._lc_cache_params)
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

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_bin_list(self):
        """Return light curve bins restricted to GTI-covered intervals."""

        return self.lc_bin_list[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_exps(self):
        """Return the exposure per light curve bin in seconds.

        Subclasses may override this to apply vignetting or dead-time
        corrections. The base implementation returns each bin's geometric
        width as a 1-D array matching :attr:`lc_bin_list`.
        """

        return np.asarray(self.lc_bin_list[:, 1] - self.lc_bin_list[:, 0], dtype=float)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_exps(self):
        """Return GTI-masked light curve exposures in seconds."""

        return self.lc_exps[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_time(self):
        """Return light curve bin center times in seconds."""

        return np.mean(self.lc_bin_list, axis=1)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_time(self):
        """Return GTI-masked light curve bin center times in seconds."""

        return self.lc_time[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_time_err(self):
        """Return half-widths of light curve bins in seconds."""

        lbins, rbins = self.lc_bins[:-1], self.lc_bins[1:]

        return (rbins - lbins) / 2

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_time_err(self):
        """Return GTI-masked light curve bin half-widths in seconds."""

        return self.lc_time_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_cts(self):
        """Return source counts per light curve bin."""

        return np.histogram(self.lc_src_ts, bins=self.lc_bins)[0]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_src_cts(self):
        """Return GTI-masked source counts per light curve bin."""

        return self.lc_src_cts[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_cts_err(self):
        """Return Poisson 1-sigma uncertainties on source counts per bin."""

        return np.sqrt(self.lc_src_cts)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_src_cts_err(self):
        """Return GTI-masked Poisson 1-sigma uncertainties on source counts."""

        return self.lc_src_cts_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_rate(self):
        """Return source count rate per bin in counts per second."""

        return self.lc_src_cts / self.lc_exps

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_src_rate(self):
        """Return GTI-masked source count rate in counts per second."""

        return self.lc_src_rate[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_src_rate_err(self):
        """Return 1-sigma uncertainty on source count rate in counts per second."""

        return self.lc_src_cts_err / self.lc_exps

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_src_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on source count rate."""

        return self.lc_src_rate_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bkg_cts(self):
        """Return background counts per light curve bin."""

        return np.histogram(self.lc_bkg_ts, bins=self.lc_bins)[0]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_bkg_cts(self):
        """Return GTI-masked background counts per light curve bin."""

        return self.lc_bkg_cts[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bkg_cts_err(self):
        """Return Poisson 1-sigma uncertainties on background counts per bin."""

        return np.sqrt(self.lc_bkg_cts)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_bkg_cts_err(self):
        """Return GTI-masked Poisson 1-sigma uncertainties on background counts."""

        return self.lc_bkg_cts_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bkg_rate(self):
        """Return background count rate scaled to the source region in counts per second."""

        return self.lc_bkg_cts / self.lc_exps * self.backscale

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_bkg_rate(self):
        """Return GTI-masked scaled background rate in counts per second."""

        return self.lc_bkg_rate[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_bkg_rate_err(self):
        """Return 1-sigma uncertainty on the scaled background rate in counts per second."""

        return self.lc_bkg_cts_err / self.lc_exps * self.backscale

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_bkg_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on scaled background rate."""

        return self.lc_bkg_rate_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_net_rate(self):
        """Return background-subtracted net count rate in counts per second."""

        return self.lc_src_rate - self.lc_bkg_rate

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_net_rate(self):
        """Return GTI-masked net count rate in counts per second."""

        return self.lc_net_rate[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_net_rate_err(self):
        """Return 1-sigma uncertainty on net count rate in counts per second."""

        return np.sqrt(self.lc_src_rate_err**2 + self.lc_bkg_rate_err**2)

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_net_rate_err(self):
        """Return GTI-masked 1-sigma uncertainty on net count rate."""

        return self.lc_net_rate_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_net_cts(self):
        """Return net (background-subtracted) counts per light curve bin."""

        return self.lc_net_rate * self.lc_exps

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_net_cts(self):
        """Return GTI-masked net counts per light curve bin."""

        return self.lc_net_cts[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_net_cts_err(self):
        """Return 1-sigma uncertainty on net counts per light curve bin."""

        return self.lc_net_rate_err * self.lc_exps

    @memoized_property(lambda self: self._lc_cache_params)
    def lc_mask_net_cts_err(self):
        """Return GTI-masked 1-sigma uncertainty on net counts per bin."""

        return self.lc_net_cts_err[self.lc_mask]

    @memoized_property(lambda self: self._lc_cache_params)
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
            min_evt: Minimum net counts required to complete a merged bin, or
                ``None`` to skip.
            max_bin: Number of raw bins that forces a merge, or ``None``. Any
                trailing remainder is folded into the last accepted bin.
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

        if len(self.lc_bin_list) == 0:
            raise ValueError('no light curve bins available to rebin')

        default_span = [
            float(np.min(self.lc_bin_list[:, 0])),
            float(np.max(self.lc_bin_list[:, 1])),
        ]
        tranges = normalize_rebin_tranges(tranges, default_span=default_span)
        tranges = [] if len(self.gti) == 0 else intersection(tranges, self.gti)

        rebin_lists = []
        reexps_list = []
        src_rects_list = []
        src_rects_err_list = []
        bkg_rebcts_list = []
        bkg_rebcts_err_list = []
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

            rebin_lists.append(new_bins)
            reexps_list.append(new_exps)
            src_rects_list.append(new_cts)
            src_rects_err_list.append(new_cts_err)
            bkg_rebcts_list.append(new_bcts)
            bkg_rebcts_err_list.append(new_bcts_err)

        if not rebin_lists:
            raise ValueError('no light curve bins fall within the selected tranges/GTI')

        lc_rebin_list = np.vstack(rebin_lists)
        lc_reexps = np.hstack(reexps_list)
        lc_src_rects = np.hstack(src_rects_list)
        lc_src_rects_err = np.hstack(src_rects_err_list)
        lc_bkg_rebcts = np.hstack(bkg_rebcts_list)
        lc_bkg_rebcts_err = np.hstack(bkg_rebcts_err_list)

        lc_retime, lc_rebinsize, lc_retime_err, lc_retime_step = build_rebin_grid(lc_rebin_list)
        lc_net_rects = lc_src_rects - lc_bkg_rebcts * self.backscale
        lc_net_rects_err = np.sqrt(lc_src_rects_err**2 + (lc_bkg_rebcts_err * self.backscale) ** 2)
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

    @staticmethod
    def _run_ximage(commands, cwd=None):
        """Run an ``ximage`` session piped with newline-joined ``commands``."""

        return run_headas_command('ximage', input_text='\n'.join(commands), cwd=cwd)

    @classmethod
    def _eval_psf_model(cls, radius, norm):
        """Evaluate the instrument King+Gaussian radial PSF profile."""

        if cls._PSF_PARAMS is None:
            raise NotImplementedError(
                'PSF model parameters are only defined on instrument-specific subclasses'
            )

        return evaluate_king_gaussian(radius, norm, cls._PSF_PARAMS)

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
    _PSF_PARAMS = FXT_PSF_PARAMS
    _DEFAULT_PSF_FITRADIUS = 30
    _RESERVED_SELECTOR_KWARGS = ('file', 'regfile', 'bkregfile', 'armregfile')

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
        self._slice_met_range = None
        self._rollback_snapshot_paths = set()

        self.prefix = ''

        self._init_xselect()

    def _get_effective_bkregfile(self, bkregfile, arm=None, armregfile=Image._UNSET):
        """Return the xselect background region argument including ARM when enabled."""

        use_arm = self._arm if arm is None else bool(arm)
        eff_armreg = self._armregfile if armregfile is self._UNSET else armregfile

        if use_arm and eff_armreg:
            return f'"{os.path.abspath(bkregfile)} {os.path.abspath(eff_armreg)}"'

        return os.path.abspath(bkregfile)

    @classmethod
    def _get_init_selector_defaults(cls, init_kwargs):
        """Return default select_region kwargs inferred from epImage init kwargs."""

        return {
            'armregfile': init_kwargs.get('armregfile'),
            'arm': init_kwargs.get('arm', False),
        }

    @staticmethod
    def _validate_selector_arm_result(selection, armregfile):
        """Reject saved ARM toggles backed by uploaded or missing server files."""

        if not selection.get('arm'):
            return

        eff_armreg = selection.get('armregfile', armregfile)
        if selection.get('arm_uploaded') or eff_armreg is None:
            raise RuntimeError(
                'cannot apply browser-uploaded or missing arm.reg to xselect; '
                'supply a server-side armregfile path or uncheck ARM'
            )

    @classmethod
    def _merge_selector_result_into_init(cls, selection, init_kwargs):
        """Propagate saved ARM toggle state into epImage constructor kwargs."""

        cls._validate_selector_arm_result(selection, init_kwargs.get('armregfile'))
        merged = dict(init_kwargs)
        merged['arm'] = bool(selection.get('arm', merged.get('arm', False)))

        return merged

    def _validate_selector_result(self, selection):
        """Validate ARM backing file before re-extracting edited epImage regions."""

        self._validate_selector_arm_result(selection, self._armregfile)

    def _get_selector_defaults(self):
        """Return default select_region kwargs including ARM state for epImage."""

        return {
            'timezero': self.timezero,
            'armregfile': self.armregfile,
            'arm': self.arm,
        }

    def _get_post_edit_warning(self):
        """Warn when an existing ARF may no longer match the updated region."""

        if self._arffile is not None:
            return (
                f'region updated; existing arffile ({self.arffile}) may no longer match '
                'the new region'
            )

        return None

    @staticmethod
    def _build_wxt_default_region_paths(evt_file, srcid, regfile, bkregfile):
        """Compute default WXT region paths matching retrieval naming."""

        evt_dir = os.path.dirname(os.path.abspath(evt_file))
        evt_base = os.path.basename(evt_file)
        evt_stem = evt_base[:-7] if evt_base.endswith('_cl.evt') else os.path.splitext(evt_base)[0]

        if regfile is None:
            if bkregfile is not None and bkregfile.endswith('bk.reg'):
                regfile = bkregfile[:-6] + '.reg'
            else:
                regfile = os.path.join(evt_dir, f'{evt_stem}_{srcid}.reg')
        if bkregfile is None:
            if regfile.endswith('.reg'):
                bkregfile = regfile[:-4] + 'bk.reg'
            else:
                bkregfile = os.path.join(evt_dir, f'{evt_stem}_{srcid}bk.reg')

        return regfile, bkregfile

    @classmethod
    def from_wxtobs(cls, obsid, srcid, datapath=None, interactive=False, selector_kwargs=None):
        """Retrieve EP WXT observation data and construct an epImage instance.

        Fetches event, region, ARM region, RMF, and ARF files for the
        specified WXT observation and source.

        Args:
            obsid: EP observation ID string.
            srcid: Source ID within the observation.
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
            interactive: When ``True``, skip automatic source-region synthesis
                and launch ``select_region`` if ``reg`` or ``bkreg`` is missing.
            selector_kwargs: Optional extra keyword arguments forwarded to
                ``select_region`` when launched interactively.

        Raises:
            RuntimeError: If interactive region selection is cancelled before
                saving.
        """

        if interactive:
            rtv = epRetrieve.from_wxtobs(obsid, srcid, datapath, synthesize_reg=False)
        else:
            rtv = epRetrieve.from_wxtobs(obsid, srcid, datapath)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        armregfile = rtv.rtv_res['armreg']
        rmffile = rtv.rtv_res['rmf']
        arffile = rtv.rtv_res['arf']
        arm = False

        if interactive and (regfile is None or bkregfile is None):
            if file is None:
                raise ValueError('event file not found for WXT observation')
            target_reg, target_bkg = cls._build_wxt_default_region_paths(
                file, srcid, regfile, bkregfile
            )
            kwargs = cls._merge_selector_kwargs(
                {'armregfile': armregfile, 'arm': False},
                selector_kwargs,
                reserved=cls._RESERVED_SELECTOR_KWARGS,
            )
            selection = region_app.select_region(
                file, regfile=target_reg, bkregfile=target_bkg, **kwargs
            )
            if not selection.get('saved'):
                raise RuntimeError('region selection was cancelled before saving')
            cls._validate_selector_arm_result(selection, armregfile)
            regfile = selection['regfile']
            bkregfile = selection['bkregfile']
            arm = bool(selection.get('arm', False))

        return cls(file, regfile, bkregfile, armregfile, arm, rmffile, arffile)

    @staticmethod
    def _build_fxt_default_region_paths(evt_file, obsid, module, regfile, bkregfile):
        """Compute default FXT region paths matching epRetrieve.from_fxtobs globs."""

        evt_dir = os.path.dirname(os.path.abspath(evt_file))
        evt_base = os.path.basename(evt_file)
        if evt_base.endswith('.gz'):
            evt_base = evt_base[:-3]
        evt_stem = os.path.splitext(evt_base)[0]
        if evt_stem.endswith('_cl'):
            evt_stem = evt_stem[:-3]
        elif '_cl_' in evt_stem:
            evt_stem = evt_stem.split('_cl_', 1)[0]

        mod_prefix = f'fxt_{module}_'
        if evt_stem.startswith(mod_prefix) and len(evt_stem) > len(mod_prefix):
            prefix = evt_stem
        else:
            prefix = f'{mod_prefix}{obsid}'

        target_reg = regfile or os.path.join(evt_dir, f'{prefix}_src.reg')
        target_bkg = bkregfile or os.path.join(evt_dir, f'{prefix}_bkg.reg')

        return target_reg, target_bkg

    @classmethod
    def from_fxtobs(cls, obsid, module, datapath=None, interactive=False, selector_kwargs=None):
        """Retrieve EP FXT observation data and construct an epImage instance.

        Fetches event, region, RMF, and ARF files for the specified FXT
        observation and detector module.

        Args:
            obsid: EP observation ID string.
            module: FXT detector module identifier (e.g. ``'FXT-A'``).
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
            interactive: When ``True``, launch ``select_region`` if ``reg`` or
                ``bkreg`` is missing.
            selector_kwargs: Optional extra keyword arguments forwarded to
                ``select_region`` when launched interactively.

        Raises:
            RuntimeError: If interactive region selection is cancelled before
                saving.
        """

        rtv = epRetrieve.from_fxtobs(obsid, module, datapath)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        rmffile = rtv.rtv_res['rmf']
        arffile = rtv.rtv_res['arf']

        if interactive and (regfile is None or bkregfile is None):
            if file is None:
                raise ValueError('event file not found for FXT observation')
            target_reg, target_bkg = cls._build_fxt_default_region_paths(
                file, obsid, module, regfile, bkregfile
            )
            kwargs = cls._merge_selector_kwargs(
                {'psf_params': cls._PSF_PARAMS},
                selector_kwargs,
                reserved=('file', 'regfile', 'bkregfile'),
            )
            selection = region_app.select_region(
                file, regfile=target_reg, bkregfile=target_bkg, **kwargs
            )
            if not selection.get('saved'):
                raise RuntimeError('region selection was cancelled before saving')
            regfile = selection['regfile']
            bkregfile = selection['bkregfile']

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
    _PSF_PARAMS = XRT_PSF_PARAMS
    _DEFAULT_PSF_FITRADIUS = 15
    _CORR_PRODUCT_NAMES = ('src.corr', 'src_corr.lc', 'src_srawinstr.img')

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
        self._slice_met_range = None
        self._rollback_snapshot_paths = set()

        self.prefix = f'{self._mode}_'

        self._init_xselect()

    def _get_commit_removal_paths(self, file_path=None):
        """Return Swift correction product paths cleared atomically on commit."""

        base_dir = os.path.dirname(self.file if file_path is None else os.path.abspath(file_path))
        curve_savepath = base_dir + f'/{self.prefix}curve'

        return tuple(os.path.join(curve_savepath, name) for name in self._CORR_PRODUCT_NAMES)

    def _clear_lc_grid_state(self):
        """Clear rebinned results, grid-matched correction factors, and exposure cache."""

        super()._clear_lc_grid_state()
        vars(self).pop('lc_factor', None)
        clear_memoized_property(self, 'lc_exps')

    @classmethod
    def _get_init_selector_defaults(cls, init_kwargs):
        """Disable 2-D PC PSF overlay when Swift/XRT init mode is WT."""

        mode = init_kwargs.get('mode')
        is_wt = isinstance(mode, str) and mode.lower() == 'wt'

        return {'psf_params': None if is_wt else cls._PSF_PARAMS}

    def _get_selector_defaults(self):
        """Return default select_region kwargs, disabling PSF overlay in WT mode."""

        psf_params = None if self._mode == 'wt' else self._PSF_PARAMS

        return {'psf_params': psf_params, 'timezero': self.timezero}

    @classmethod
    def from_xrtobs(
        cls, obsid, mode, datapath=None, interactive=False, selector_kwargs=None, *, download=True
    ):
        """Retrieve Swift/XRT observation data and construct a swiftImage instance.

        Fetches event, region, attitude, housekeeping header, and mode
        files for the specified XRT observation.

        Args:
            obsid: Swift observation ID string (e.g. ``'01262165003'`` or
                ``'GRB241025A/01262165003'``).
            mode: XRT observation mode (``'pc'`` or ``'wt'``).
            datapath: Local directory containing the observation data, or
                ``None`` to use the default retrieval path.
            interactive: When ``True``, launch ``select_region`` if ``reg`` or
                ``bkreg`` is missing.
            selector_kwargs: Optional extra keyword arguments forwarded to
                ``select_region`` when launched interactively.
            download: When ``True``, allow ``swiftRetrieve.from_xrtobs`` to
                download missing archive files from UKSSDC ``reproc``. Set to
                ``False`` for strictly offline lookup.

        Raises:
            RuntimeError: If interactive region selection is cancelled before
                saving.
        """

        rtv = swiftRetrieve.from_xrtobs(obsid, mode, datapath, download=download)

        file = rtv.rtv_res['evt']
        regfile = rtv.rtv_res['reg']
        bkregfile = rtv.rtv_res['bkreg']
        attfile = rtv.rtv_res['att']
        xhdfile = rtv.rtv_res['xhd']
        mode = rtv.rtv_res['mode']

        if interactive and (regfile is None or bkregfile is None):
            if file is None:
                raise ValueError('event file not found for XRT observation')
            evt_dir = os.path.dirname(os.path.abspath(file))
            _, obs_id = swiftRetrieve._extract_obs_id(obsid)
            target_reg = regfile or os.path.join(evt_dir, f'sw{obs_id}x{mode}po.reg')
            target_bkg = bkregfile or os.path.join(evt_dir, f'sw{obs_id}x{mode}pobk.reg')
            psf_params = None if str(mode).lower() == 'wt' else cls._PSF_PARAMS
            kwargs = cls._merge_selector_kwargs(
                {'psf_params': psf_params},
                selector_kwargs,
                reserved=('file', 'regfile', 'bkregfile'),
            )
            selection = region_app.select_region(
                file, regfile=target_reg, bkregfile=target_bkg, **kwargs
            )
            if not selection.get('saved'):
                raise RuntimeError('region selection was cancelled before saving')
            regfile = selection['regfile']
            bkregfile = selection['bkregfile']

        return cls(file, regfile, bkregfile, attfile, xhdfile, mode)

    def _update_corr_input(self, attr_name, key, new_value):

        validate_required_paths(**{key: new_value})
        self._stage_and_replace_files((), (), remove_targets=self._get_commit_removal_paths())
        setattr(self, attr_name, new_value)
        clear_memoized_property(self)
        self._clear_lc_grid_state()

    @property
    def attfile(self):
        """Return the absolute path to the Swift attitude file."""

        return os.path.abspath(self._attfile)

    @attfile.setter
    def attfile(self, new_attfile):

        self._update_corr_input('_attfile', 'attfile', new_attfile)

    @property
    def xhdfile(self):
        """Return the absolute path to the XRT housekeeping header file."""

        return os.path.abspath(self._xhdfile)

    @xhdfile.setter
    def xhdfile(self, new_xhdfile):

        self._update_corr_input('_xhdfile', 'xhdfile', new_xhdfile)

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

    @memoized_property(lambda self: self._lc_cache_params)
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
        cand_factor = factor_10s[idx]

        if not (np.all(np.isfinite(cand_factor)) and np.all(cand_factor > 0)):
            raise ValueError('non-positive or non-finite CORRFACT values in LCCORRFACT')

        bin_widths = np.asarray(self.lc_bin_list[:, 1] - self.lc_bin_list[:, 0], dtype=float)
        exps = bin_widths / cand_factor
        self.lc_factor = cand_factor

        return exps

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
