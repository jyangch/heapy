"""Loopback HTTP server, security sandbox, and ``select_region()`` API."""

import copy
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import secrets
import socket
import sys
import threading
import time
from types import MappingProxyType
import urllib.parse
import webbrowser

import numpy as np

from ..util.psf import validate_psf_params
from ..util.tools import validate_scalar
from .ds9 import (
    _parse_sky_coord_token,
    parse_ds9_regions,
    read_ds9_region_file,
    write_region_pair,
)
from .geometry import (
    SUPPORTED_SHAPES,
    RegionSet,
    RegionShape,
    _is_interleaved_order,
)
from .preview import (
    MAX_VIEWPORT_GRID,
    EventDataset,
    compute_centroid,
    compute_preview_diagnostics,
    compute_viewport_image,
    encode_viewport_counts,
)
from .wcs import (
    shape_physical_to_sky_params,
    shape_sky_to_physical,
)

_LOOPBACK_HOSTS = frozenset({'127.0.0.1', '::1', 'localhost'})
_EXPORT_COORD_SYSTEMS = ('physical', 'icrs', 'fk5')
_MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class _AppHTTPError(Exception):
    """Structured HTTP error carrying status code and message."""

    def __init__(self, status, message):

        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


def _is_path_within(path, root_dir):
    """Return ``True`` when ``path`` resolves inside ``root_dir``."""

    real_path = os.path.realpath(path)
    real_root = os.path.realpath(root_dir)
    try:
        return os.path.commonpath([real_path, real_root]) == real_root
    except ValueError:
        return False


class RegionSession:
    """Thread-safe state container for one interactive region-selector session.

    Holds the loaded ``EventDataset``, editable source and background regions,
    read-only overlays, optional pure-exclusion ``arm.reg``, per-session ARM
    mask cache, split read/write sandbox directories, explicit path whitelists,
    authentication token, serialization lock, and last saved snapshot.
    """

    _MAX_UPLOAD_SHAPES = 2000
    _MAX_UPLOAD_VERTICES = 100000

    def __init__(
        self,
        file,
        regfile=None,
        bkregfile=None,
        overlays=None,
        armregfile=None,
        arm=False,
        coord_sys='physical',
        timezero=None,
        psf_params=None,
        allow_browse_dir=None,
        output_dir=None,
        idle_timeout=None,
    ):

        self.dataset = EventDataset.from_fits(file)
        self.coord_sys = self._validate_coord_sys(coord_sys)
        self.arm = validate_scalar('arm', arm, bool)
        self.timezero = (
            self.dataset.tstart
            if timezero is None
            else validate_scalar('timezero', timezero, float)
        )
        self.psf_params = None if psf_params is None else validate_psf_params(psf_params)
        self.idle_timeout = (
            None
            if idle_timeout is None
            else validate_scalar('idle_timeout', idle_timeout, float, gt=0.0)
        )

        evt_dir = os.path.dirname(self.dataset.path)
        if allow_browse_dir is None:
            self.allow_browse_dir = os.path.realpath(evt_dir)
        else:
            browse_abs = os.path.realpath(os.fspath(allow_browse_dir))
            if not os.path.isdir(browse_abs):
                raise ValueError(f'allow_browse_dir does not exist: {allow_browse_dir!r}')
            self.allow_browse_dir = browse_abs

        if output_dir is None:
            self.output_dir = os.path.realpath(evt_dir)
        else:
            self.output_dir = os.path.realpath(os.fspath(output_dir))

        explicit_read = set()
        explicit_write = set()
        protected_write = set()

        stem = self._strip_event_stem(self.dataset.path)
        if regfile is None:
            self.regfile = os.path.abspath(os.path.join(self.output_dir, f'{stem}_src.reg'))
        else:
            self.regfile = os.path.abspath(os.fspath(regfile))
            real_reg = os.path.realpath(self.regfile)
            explicit_read.add(real_reg)
            explicit_write.add(real_reg)

        if bkregfile is None:
            self.bkregfile = os.path.abspath(os.path.join(self.output_dir, f'{stem}_bkg.reg'))
        else:
            self.bkregfile = os.path.abspath(os.fspath(bkregfile))
            real_bkg = os.path.realpath(self.bkregfile)
            explicit_read.add(real_bkg)
            explicit_write.add(real_bkg)

        if os.path.realpath(self.regfile) == os.path.realpath(self.bkregfile):
            raise ValueError('regfile and bkregfile must resolve to different paths')

        self.warnings = []
        self.src_regions = self._load_editable_region(self.regfile, 'regfile')
        self.bkg_regions = self._load_editable_region(self.bkregfile, 'bkregfile')
        self.src_interleaved_locked = self.src_regions.has_interleaved_order
        self.bkg_interleaved_locked = self.bkg_regions.has_interleaved_order

        self.armregfile = None
        self.arm_set = None
        self.arm_uploaded = False
        if armregfile is not None:
            arm_abs = os.path.abspath(os.fspath(armregfile))
            arm_set = read_ds9_region_file(
                arm_abs, event_wcs=self.dataset.event_wcs, allow_unsupported=False
            )
            if not arm_set.is_pure_exclusion:
                raise ValueError(f'armregfile must contain only exclusion shapes: {arm_abs!r}')
            real_arm = os.path.realpath(arm_abs)
            self.armregfile = arm_abs
            self.arm_set = arm_set
            explicit_read.add(real_arm)
            protected_write.add(real_arm)
        elif self.arm:
            raise ValueError('arm=True requires armregfile')

        self.overlays = []
        self._overlay_seq = 0
        if overlays is not None:
            if isinstance(overlays, (str, bytes, os.PathLike)) or not isinstance(
                overlays, (list, tuple)
            ):
                raise ValueError('overlays must be a list or tuple of region file paths')
            for ov_path in overlays:
                ov_abs = os.path.abspath(os.fspath(ov_path))
                ov_real = os.path.realpath(ov_abs)
                ov_set = read_ds9_region_file(
                    ov_abs, event_wcs=self.dataset.event_wcs, allow_unsupported=True
                )
                explicit_read.add(ov_real)
                protected_write.add(ov_real)
                self._append_overlay_locked(
                    name=os.path.basename(ov_abs),
                    path=ov_abs,
                    real_path=ov_real,
                    source='file',
                    color='',
                    region_set=ov_set,
                )

        self.explicit_read_whitelist = frozenset(explicit_read)
        self.explicit_write_whitelist = frozenset(explicit_write)
        self.protected_write_paths = set(protected_write)
        self.arm_cache = {}
        self.area_cache = {}
        self.preview_lock = threading.Lock()
        self.save_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.done_event = threading.Event()
        self.token = secrets.token_urlsafe(24)
        self.last_activity = time.monotonic()
        self.last_saved_snapshot = None
        self.completed = False

    @staticmethod
    def _validate_coord_sys(coord_sys):
        """Validate an export coordinate system against supported selector frames."""

        if not isinstance(coord_sys, str) or not coord_sys.strip():
            raise ValueError(f'coord_sys must be one of {_EXPORT_COORD_SYSTEMS}, got {coord_sys!r}')
        norm = coord_sys.strip().lower()
        if norm not in _EXPORT_COORD_SYSTEMS:
            raise ValueError(f'coord_sys must be one of {_EXPORT_COORD_SYSTEMS}, got {coord_sys!r}')

        return norm

    @staticmethod
    def _strip_event_stem(file_path):
        """Strip common FITS event suffixes from a filename stem."""

        name = os.path.basename(file_path)
        for suffix in ('.evt.gz', '.fits.gz', '.evt', '.fits', '.fit.gz', '.fit'):
            if name.lower().endswith(suffix):
                return name[: -len(suffix)]

        return os.path.splitext(name)[0]

    @staticmethod
    def _make_empty_region_set():
        """Return an empty physical ``RegionSet``."""

        return RegionSet(shapes=(), coord_sys='physical')

    def _load_editable_region(self, path, label):
        """Load an editable region file strictly rejecting unsupported shapes."""

        if path is None:
            return self._make_empty_region_set()
        abs_path = os.path.abspath(os.fspath(path))

        if not os.path.exists(abs_path):
            return self._make_empty_region_set()

        region_set = read_ds9_region_file(
            abs_path, event_wcs=self.dataset.event_wcs, allow_unsupported=False
        )
        if region_set.has_interleaved_order:
            self.warnings.append(
                f'{label} ({os.path.basename(abs_path)}) uses interleaved include/exclude order; '
                'confirm conversion before saving'
            )
        elif region_set.is_pure_exclusion:
            self.warnings.append(
                f'{label} ({os.path.basename(abs_path)}) contains only exclusion shapes '
                '(CFITSIO complement semantics); add an inclusion shape for formal export'
            )

        return region_set

    @staticmethod
    def _build_public_overlay(entry):
        """Return a deep-copied public overlay dict excluding internal keys."""

        return {
            'id': entry['id'],
            'name': entry['name'],
            'path': entry['path'],
            'source': entry['source'],
            'color': entry['color'],
            'regions': copy.deepcopy(entry['regions']),
            'warnings': list(entry['warnings']),
        }

    def _append_overlay_locked(self, *, name, path, real_path, source, color, region_set):
        """Append or replace a read-only overlay entry (caller holds state_lock or init)."""

        if real_path is not None:
            for existing in self.overlays:
                if existing.get('_real_path') == real_path:
                    existing['name'] = name
                    existing['path'] = path
                    existing['color'] = color or existing['color']
                    existing['regions'] = region_set.to_dict()
                    existing['warnings'] = list(region_set.warnings)

                    return self._build_public_overlay(existing)

        self._overlay_seq += 1
        entry = {
            'id': f'ov-{self._overlay_seq}',
            'name': name,
            'path': path,
            '_real_path': real_path,
            'source': source,
            'color': color,
            'regions': region_set.to_dict(),
            'warnings': list(region_set.warnings),
        }
        self.overlays.append(entry)

        return self._build_public_overlay(entry)

    def touch(self):
        """Record activity timestamp for idle-timeout tracking."""

        with self.state_lock:
            self.last_activity = time.monotonic()

    def get_last_activity(self):
        """Return the monotonic timestamp of the latest authenticated API request."""

        with self.state_lock:
            return self.last_activity

    @staticmethod
    def _serialize_wcs_meta(event_wcs):
        """Extract compact JSON-serializable WCS metadata for the status bar."""

        if event_wcs is None:
            return None

        crpix = list(event_wcs.crpix_xy)
        crval = list(event_wcs.crval_lonlat)
        cdelt = None
        try:
            cdelt = list(event_wcs.cdelt_lonlat)
        except (IndexError, TypeError, ValueError):
            cdelt = None

        jacobian = None
        if event_wcs.is_celestial:
            try:
                jacobian = event_wcs.local_jacobian(crpix[0], crpix[1]).tolist()
            except ValueError:
                jacobian = None

        return {
            'radesys': event_wcs.radesys,
            'equinox': event_wcs.equinox,
            'pixel_scale_arcsec': event_wcs.pixel_scale_arcsec,
            'is_celestial': event_wcs.is_celestial,
            'crpix': crpix,
            'crval': crval,
            'cdelt': cdelt,
            'jacobian': jacobian,
        }

    def build_meta(self):
        """Return JSON-serializable initialization metadata for the frontend."""

        with self.save_lock, self.state_lock:
            overlays_pub = [self._build_public_overlay(item) for item in self.overlays]
            arm_regions = None if self.arm_set is None else self.arm_set.to_dict()
            last_saved = copy.deepcopy(self.last_saved_snapshot)
            meta = {
                'file': self.dataset.path,
                'filename': os.path.basename(self.dataset.path),
                'instrument': self.dataset.instrument,
                'telescope': self.dataset.telescope,
                'datamode': self.dataset.datamode,
                'is_wt': self.dataset.is_wt,
                'n_events': self.dataset.n_events,
                'x_bounds': list(self.dataset.x_bounds),
                'y_bounds': list(self.dataset.y_bounds),
                'time_bounds': list(self.dataset.time_bounds),
                'pi_bounds': list(self.dataset.pi_bounds),
                'tstart': self.dataset.tstart,
                'timezero': self.timezero,
                'has_wcs': self.dataset.event_wcs is not None,
                'wcs': self._serialize_wcs_meta(self.dataset.event_wcs),
                'wt_strip': (
                    None if self.dataset.wt_strip is None else self.dataset.wt_strip.to_dict()
                ),
                'has_default_psf': bool(
                    (not self.dataset.is_wt)
                    and (self.psf_params is not None or self.dataset.default_psf_params is not None)
                ),
                'default_psf_params': (
                    None
                    if self.psf_params is None and self.dataset.default_psf_params is None
                    else list(
                        self.psf_params
                        if self.psf_params is not None
                        else self.dataset.default_psf_params
                    )
                ),
                'coord_sys': self.coord_sys,
                'supported_coord_sys': list(_EXPORT_COORD_SYSTEMS),
                'max_viewport_grid': MAX_VIEWPORT_GRID,
                'regfile': self.regfile,
                'bkregfile': self.bkregfile,
                'src_regions': self.src_regions.to_dict(),
                'bkg_regions': self.bkg_regions.to_dict(),
                'src_interleaved_locked': self.src_interleaved_locked,
                'bkg_interleaved_locked': self.bkg_interleaved_locked,
                'armregfile': self.armregfile,
                'arm_available': self.arm_set is not None,
                'arm_uploaded': bool(self.arm_uploaded),
                'arm': self.arm,
                'arm_regions': arm_regions,
                'idle_timeout': self.idle_timeout,
                'overlays': overlays_pub,
                'allow_browse_dir': self.allow_browse_dir,
                'output_dir': self.output_dir,
                'last_saved': last_saved,
                'upload_limits': {
                    'max_bytes': _MAX_UPLOAD_BYTES,
                    'max_shapes': self._MAX_UPLOAD_SHAPES,
                    'max_vertices': self._MAX_UPLOAD_VERTICES,
                },
                'warnings': list(self.warnings),
            }

        return meta

    @staticmethod
    def _validate_path_string(raw_path, label):
        """Validate that a path string is non-empty and has no null bytes."""

        if not isinstance(raw_path, str) or not raw_path.strip():
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'{label} must be a non-empty string')
        if '\x00' in raw_path:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'{label} contains invalid null byte')

        return raw_path

    def browse_dir(self, requested_dir=None):
        """List subdirectories and ``.reg`` files strictly inside ``allow_browse_dir``."""

        if requested_dir is None or requested_dir == '':
            target = self.allow_browse_dir
        else:
            clean = self._validate_path_string(requested_dir, 'dir')
            candidate = (
                clean if os.path.isabs(clean) else os.path.join(self.allow_browse_dir, clean)
            )
            target = os.path.realpath(candidate)

        if not _is_path_within(target, self.allow_browse_dir):
            raise _AppHTTPError(
                HTTPStatus.FORBIDDEN,
                'requested directory is outside allow_browse_dir',
            )
        if not os.path.isdir(target):
            raise _AppHTTPError(HTTPStatus.NOT_FOUND, f'directory not found: {requested_dir!r}')

        dirs = []
        files = []
        try:
            with os.scandir(target) as entries:
                for entry in sorted(entries, key=lambda item: item.name.lower()):
                    try:
                        real_entry = os.path.realpath(entry.path)
                        if not _is_path_within(real_entry, self.allow_browse_dir):
                            continue
                        if entry.is_dir():
                            dirs.append({'name': entry.name, 'path': real_entry})
                        elif entry.is_file() and entry.name.lower().endswith('.reg'):
                            files.append(
                                {
                                    'name': entry.name,
                                    'path': real_entry,
                                    'size': int(entry.stat().st_size),
                                }
                            )
                    except OSError:
                        continue
        except OSError as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'cannot list directory: {exc}') from exc

        parent = None
        if target != self.allow_browse_dir:
            cand_parent = os.path.dirname(target)
            if _is_path_within(cand_parent, self.allow_browse_dir):
                parent = cand_parent

        return {
            'dir': target,
            'root_dir': self.allow_browse_dir,
            'parent': parent,
            'dirs': dirs,
            'files': files,
        }

    def load_overlay_file(self, path, *, name=None, color=''):
        """Load a read-only overlay ``.reg`` from the read sandbox or startup whitelist."""

        raw_path = self._validate_path_string(path, 'path')
        candidate = (
            raw_path if os.path.isabs(raw_path) else os.path.join(self.allow_browse_dir, raw_path)
        )
        real_path = os.path.realpath(candidate)

        allowed = (
            _is_path_within(real_path, self.allow_browse_dir)
            or real_path in self.explicit_read_whitelist
        )
        if not allowed:
            raise _AppHTTPError(
                HTTPStatus.FORBIDDEN,
                'overlay path is outside allow_browse_dir and read whitelist',
            )
        if not real_path.lower().endswith('.reg'):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'overlay path must end with .reg')
        if not os.path.isfile(real_path):
            raise _AppHTTPError(HTTPStatus.NOT_FOUND, f'overlay file not found: {raw_path!r}')

        try:
            region_set = read_ds9_region_file(
                real_path, event_wcs=self.dataset.event_wcs, allow_unsupported=True
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        ov_name = os.path.basename(real_path) if not name else str(name)
        ov_color = '' if not color else str(color)

        with self.state_lock:
            self.protected_write_paths.add(real_path)
            overlay = self._append_overlay_locked(
                name=ov_name,
                path=os.path.abspath(candidate),
                real_path=real_path,
                source='file',
                color=ov_color,
                region_set=region_set,
            )

        return overlay

    def upload_overlay_text(self, text, *, name='uploaded.reg', color='', role='overlay'):
        """Parse an in-memory overlay (or ARM) region payload without touching disk."""

        if not isinstance(text, str):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'upload text must be a string')
        encoded_size = len(text.encode('utf-8'))
        if encoded_size > _MAX_UPLOAD_BYTES:
            raise _AppHTTPError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f'upload exceeds {_MAX_UPLOAD_BYTES} bytes limit',
            )

        role_norm = 'overlay' if role is None else str(role).strip().lower()
        if role_norm not in ('overlay', 'arm'):
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f"upload role must be 'overlay' or 'arm', got {role!r}",
            )

        allow_skip = role_norm == 'overlay'
        try:
            region_set = parse_ds9_regions(
                text,
                event_wcs=self.dataset.event_wcs,
                allow_unsupported=allow_skip,
                max_shapes=self._MAX_UPLOAD_SHAPES,
                max_vertices=self._MAX_UPLOAD_VERTICES,
            )
        except ValueError as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        if role_norm == 'arm':
            if not region_set.is_pure_exclusion:
                raise _AppHTTPError(
                    HTTPStatus.BAD_REQUEST,
                    'uploaded arm.reg must contain only exclusion shapes',
                )
            with self.preview_lock, self.state_lock:
                self.arm_set = region_set
                self.arm_uploaded = True
                self.arm_cache.clear()
                self.area_cache.clear()

            return {
                'role': 'arm',
                'name': str(name or 'arm.reg'),
                'regions': region_set.to_dict(),
                'warnings': list(region_set.warnings),
            }

        ov_name = str(name or 'uploaded.reg')
        ov_color = '' if not color else str(color)
        with self.state_lock:
            overlay = self._append_overlay_locked(
                name=ov_name,
                path=None,
                real_path=None,
                source='upload',
                color=ov_color,
                region_set=region_set,
            )

        return overlay

    @staticmethod
    def _parse_region_dict_arg(payload, key):
        """Parse and validate a required ``RegionSet`` dictionary field."""

        if key not in payload:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'missing required field {key!r}')
        try:
            region_set = RegionSet.from_dict(payload[key])
        except ValueError as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
        if region_set.has_unsupported:
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f'{key} contains unsupported shapes and cannot be saved',
            )
        if region_set.coord_sys != 'physical':
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f"{key}.coord_sys must be 'physical', got {region_set.coord_sys!r}",
            )

        return region_set

    @staticmethod
    def _make_canonical_region_set(region_set):
        """Return a physical ``RegionSet`` ordered with includes before excludes."""

        return RegionSet(
            shapes=region_set.canonical_shapes,
            coord_sys='physical',
            warnings=(),
            has_interleaved_order=False,
            has_unsupported=False,
        )

    def _resolve_save_path(self, raw_path, default_path, label):
        """Validate a save target against write sandbox, suffix, and protected paths."""

        if raw_path is None:
            candidate = default_path
        else:
            clean = self._validate_path_string(raw_path, label)
            candidate = clean if os.path.isabs(clean) else os.path.join(self.output_dir, clean)

        abs_target = os.path.abspath(candidate)
        real_target = os.path.realpath(abs_target)

        allowed = (
            _is_path_within(real_target, self.output_dir)
            or real_target in self.explicit_write_whitelist
        )
        if not allowed:
            raise _AppHTTPError(
                HTTPStatus.FORBIDDEN,
                f'{label} is outside output_dir and write whitelist',
            )
        if not real_target.lower().endswith('.reg'):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'{label} must end with .reg')
        if os.path.isdir(real_target):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'{label} points to a directory')

        with self.state_lock:
            is_protected = real_target in self.protected_write_paths
        if is_protected:
            raise _AppHTTPError(
                HTTPStatus.FORBIDDEN,
                f'{label} cannot overwrite armregfile or a loaded overlay file',
            )

        return abs_target, real_target

    def save_regions(self, payload, *, complete=False):
        """Validate and atomically write source and background region files."""

        if not isinstance(payload, dict):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'JSON body must be an object')

        with self.save_lock:
            if self.completed:
                raise _AppHTTPError(HTTPStatus.CONFLICT, 'session already completed')
            src_raw = self._parse_region_dict_arg(payload, 'src_regions')
            bkg_raw = self._parse_region_dict_arg(payload, 'bkg_regions')

            confirm_raw = payload.get('confirm_canonicalize', False)
            try:
                confirm_canon = validate_scalar('confirm_canonicalize', confirm_raw, bool)
            except ValueError as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

            src_interleaved = (
                self.src_interleaved_locked
                or src_raw.has_interleaved_order
                or _is_interleaved_order(src_raw.shapes)
            )
            bkg_interleaved = (
                self.bkg_interleaved_locked
                or bkg_raw.has_interleaved_order
                or _is_interleaved_order(bkg_raw.shapes)
            )
            if (src_interleaved or bkg_interleaved) and not confirm_canon:
                raise _AppHTTPError(
                    HTTPStatus.CONFLICT,
                    'region uses interleaved include/exclude order; pass '
                    'confirm_canonicalize=True to convert to includes-first order',
                )

            raw_coord_sys = payload.get('coord_sys', self.coord_sys)
            try:
                target_coord_sys = self._validate_coord_sys(raw_coord_sys)
            except ValueError as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

            raw_arm = payload.get('arm', self.arm)
            try:
                arm_enabled = validate_scalar('arm', raw_arm, bool)
            except ValueError as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

            with self.state_lock:
                has_arm = self.arm_set is not None
                arm_uploaded = self.arm_uploaded
            if arm_enabled and not has_arm:
                raise _AppHTTPError(
                    HTTPStatus.BAD_REQUEST,
                    'arm=True requires a loaded armregfile',
                )

            src_abs, src_real = self._resolve_save_path(
                payload.get('regfile'), self.regfile, 'regfile'
            )
            bkg_abs, bkg_real = self._resolve_save_path(
                payload.get('bkregfile'), self.bkregfile, 'bkregfile'
            )
            if src_real == bkg_real:
                raise _AppHTTPError(
                    HTTPStatus.BAD_REQUEST,
                    'regfile and bkregfile must resolve to different paths',
                )

            src_canon = self._make_canonical_region_set(src_raw)
            bkg_canon = self._make_canonical_region_set(bkg_raw)

            try:
                save_warnings = write_region_pair(
                    src_abs,
                    src_canon,
                    bkg_abs,
                    bkg_canon,
                    coord_sys=target_coord_sys,
                    event_wcs=self.dataset.event_wcs,
                )
            except (OSError, ValueError) as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

            warn_list = list(save_warnings)
            if arm_enabled and arm_uploaded:
                warn_list.append(
                    'Browser-uploaded arm.reg was used for preview only and is not backed by a '
                    'server file path for xselect'
                )

            self.regfile = src_abs
            self.bkregfile = bkg_abs
            self.coord_sys = target_coord_sys
            self.arm = arm_enabled
            self.src_regions = src_canon
            self.bkg_regions = bkg_canon
            self.src_interleaved_locked = False
            self.bkg_interleaved_locked = False

            snapshot = {
                'saved': True,
                'completed': bool(complete),
                'regfile': src_abs,
                'bkregfile': bkg_abs,
                'arm': arm_enabled,
                'armregfile': self.armregfile,
                'arm_uploaded': bool(arm_uploaded),
                'coord_sys': target_coord_sys,
                'src_regions': src_canon.to_dict(),
                'bkg_regions': bkg_canon.to_dict(),
                'warnings': warn_list,
            }
            self.last_saved_snapshot = copy.deepcopy(snapshot)
            if complete:
                self.completed = True

            return copy.deepcopy(snapshot)

    @staticmethod
    def _parse_sky_input_deg(raw_val, coord_sys, axis_index, label):
        """Parse a numeric or sexagesimal sky coordinate input into finite degrees."""

        if isinstance(raw_val, bool):
            raise ValueError(f'{label} must be a coordinate number or string, got bool')
        if isinstance(raw_val, (int, float, np.integer, np.floating)):
            coord_deg = float(raw_val)
        elif isinstance(raw_val, str) and raw_val.strip():
            coord_deg = float(_parse_sky_coord_token(raw_val.strip(), coord_sys, axis_index))
        else:
            raise ValueError(f'{label} must be a non-empty coordinate number or string')

        if not math.isfinite(coord_deg):
            raise ValueError(f'{label} must be finite, got {coord_deg}')
        if axis_index == 1 and (coord_deg < -90.0 or coord_deg > 90.0):
            raise ValueError(f'{label} must lie in [-90, 90] deg, got {coord_deg}')

        return coord_deg

    @staticmethod
    def _parse_arcsec_input(raw_val, label):
        """Parse an angular size input in arcsec (or suffixed ', \", d) into arcsec."""

        if isinstance(raw_val, bool):
            raise ValueError(f'{label} must be a positive number, got bool')
        if isinstance(raw_val, (int, float, np.integer, np.floating)):
            size_arcsec = float(raw_val)
        elif isinstance(raw_val, str) and raw_val.strip():
            size_token = raw_val.strip()
            if size_token.endswith('"'):
                size_arcsec = float(size_token[:-1])
            elif size_token.endswith("'"):
                size_arcsec = float(size_token[:-1]) * 60.0
            elif size_token[-1].lower() == 'd':
                size_arcsec = float(size_token[:-1]) * 3600.0
            else:
                size_arcsec = float(size_token)
        else:
            raise ValueError(f'{label} must be a positive number in arcsec')

        if not math.isfinite(size_arcsec) or size_arcsec <= 0.0:
            raise ValueError(f'{label} must be positive and finite, got {size_arcsec}')

        return size_arcsec

    @staticmethod
    def _format_sky_shape_dict(kind, sky_params_deg):
        """Format sky coordinates in degrees and angular sizes in arcseconds."""

        if kind == 'circle':
            return {
                'ra_deg': float(sky_params_deg[0]),
                'dec_deg': float(sky_params_deg[1]),
                'r_arcsec': float(sky_params_deg[2] * 3600.0),
            }
        if kind == 'annulus':
            return {
                'ra_deg': float(sky_params_deg[0]),
                'dec_deg': float(sky_params_deg[1]),
                'r_in_arcsec': float(sky_params_deg[2] * 3600.0),
                'r_out_arcsec': float(sky_params_deg[3] * 3600.0),
            }
        if kind == 'ellipse':
            return {
                'ra_deg': float(sky_params_deg[0]),
                'dec_deg': float(sky_params_deg[1]),
                'rx_arcsec': float(sky_params_deg[2] * 3600.0),
                'ry_arcsec': float(sky_params_deg[3] * 3600.0),
                'angle_deg': float(sky_params_deg[4]),
            }
        if kind == 'box':
            return {
                'ra_deg': float(sky_params_deg[0]),
                'dec_deg': float(sky_params_deg[1]),
                'w_arcsec': float(sky_params_deg[2] * 3600.0),
                'h_arcsec': float(sky_params_deg[3] * 3600.0),
                'angle_deg': float(sky_params_deg[4]),
            }

        verts = [
            [float(sky_params_deg[idx]), float(sky_params_deg[idx + 1])]
            for idx in range(0, len(sky_params_deg), 2)
        ]

        return {'vertices': verts}

    def convert_shape(self, payload):
        """Convert one region shape between physical pixels and sky coordinates."""

        if not isinstance(payload, dict):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'JSON body must be an object')

        event_wcs = self.dataset.event_wcs
        if event_wcs is None or not event_wcs.is_celestial:
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                'celestial WCS is required for sky coordinate conversion',
            )

        mode = payload.get('mode')
        if mode not in ('to_sky', 'to_physical'):
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f"mode must be 'to_sky' or 'to_physical', got {mode!r}",
            )

        raw_coord = payload.get('coord_sys', 'icrs')
        if not isinstance(raw_coord, str) or raw_coord.strip().lower() not in ('icrs', 'fk5'):
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f"coord_sys must be 'icrs' or 'fk5', got {raw_coord!r}",
            )
        coord_sys = raw_coord.strip().lower()

        if mode == 'to_sky':
            if 'shape' not in payload:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, "missing required field 'shape'")
            try:
                shape = RegionShape.from_dict(payload['shape'])
                sky_params_deg, diag = shape_physical_to_sky_params(shape, coord_sys, event_wcs)
            except (TypeError, ValueError) as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

            return {
                'mode': 'to_sky',
                'coord_sys': coord_sys,
                'shape': shape.to_dict(),
                'sky': self._format_sky_shape_dict(shape.kind, sky_params_deg),
                'warnings': list(diag['warnings']),
                'max_pix_err': diag['max_pix_err'],
                'rel_area_err': diag['rel_area_err'],
            }

        raw_kind = payload.get('kind')
        if not isinstance(raw_kind, str) or raw_kind.lower() not in SUPPORTED_SHAPES:
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST,
                f'kind must be one of {SUPPORTED_SHAPES}, got {raw_kind!r}',
            )
        kind = raw_kind.lower()
        sky_dict = payload.get('sky')
        if not isinstance(sky_dict, dict):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, "'sky' must be an object")

        try:
            if kind == 'polygon':
                raw_verts = sky_dict.get('vertices')
                if not isinstance(raw_verts, list) or len(raw_verts) < 3:
                    raise ValueError('polygon requires at least 3 [ra, dec] vertices')
                sky_vals = []
                for v_idx, pair in enumerate(raw_verts):
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError(f'vertex {v_idx + 1} must be a [ra, dec] pair')
                    lon_deg = self._parse_sky_input_deg(
                        pair[0], coord_sys, 0, f'vertex {v_idx + 1} RA'
                    )
                    lat_deg = self._parse_sky_input_deg(
                        pair[1], coord_sys, 1, f'vertex {v_idx + 1} Dec'
                    )
                    sky_vals.extend((lon_deg, lat_deg))
            else:
                lon_deg = self._parse_sky_input_deg(sky_dict.get('ra'), coord_sys, 0, 'RA')
                lat_deg = self._parse_sky_input_deg(sky_dict.get('dec'), coord_sys, 1, 'Dec')
                if kind == 'circle':
                    r_arcsec = self._parse_arcsec_input(sky_dict.get('r_arcsec'), 'r_arcsec')
                    sky_vals = (lon_deg, lat_deg, r_arcsec / 3600.0)
                elif kind == 'annulus':
                    r_in = self._parse_arcsec_input(sky_dict.get('r_in_arcsec'), 'r_in_arcsec')
                    r_out = self._parse_arcsec_input(sky_dict.get('r_out_arcsec'), 'r_out_arcsec')
                    if r_in >= r_out:
                        raise ValueError(f'r_in_arcsec ({r_in}) must be < r_out_arcsec ({r_out})')
                    sky_vals = (lon_deg, lat_deg, r_in / 3600.0, r_out / 3600.0)
                elif kind == 'ellipse':
                    rx = self._parse_arcsec_input(sky_dict.get('rx_arcsec'), 'rx_arcsec')
                    ry = self._parse_arcsec_input(sky_dict.get('ry_arcsec'), 'ry_arcsec')
                    ang = validate_scalar('angle_deg', sky_dict.get('angle_deg', 0.0), float)
                    sky_vals = (lon_deg, lat_deg, rx / 3600.0, ry / 3600.0, ang)
                else:
                    w_val = self._parse_arcsec_input(sky_dict.get('w_arcsec'), 'w_arcsec')
                    h_val = self._parse_arcsec_input(sky_dict.get('h_arcsec'), 'h_arcsec')
                    ang = validate_scalar('angle_deg', sky_dict.get('angle_deg', 0.0), float)
                    sky_vals = (lon_deg, lat_deg, w_val / 3600.0, h_val / 3600.0, ang)

            phys_shape, diag = shape_sky_to_physical(kind, sky_vals, coord_sys, event_wcs)
            include = validate_scalar('include', payload.get('include', True), bool)
            label = payload.get('label', '')
            color = payload.get('color', '')
            result_shape = RegionShape(
                phys_shape.kind,
                phys_shape.params,
                include=include,
                label=label if isinstance(label, str) else '',
                color=color if isinstance(color, str) else '',
            )
            norm_sky_params, _ = shape_physical_to_sky_params(result_shape, coord_sys, event_wcs)
        except (TypeError, ValueError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        return {
            'mode': 'to_physical',
            'coord_sys': coord_sys,
            'shape': result_shape.to_dict(),
            'sky': self._format_sky_shape_dict(result_shape.kind, norm_sky_params),
            'warnings': list(diag['warnings']),
            'max_pix_err': diag['max_pix_err'],
            'rel_area_err': diag['rel_area_err'],
        }

    def build_result_snapshot(self):
        """Return a deep copy of the last saved snapshot, or an unsaved result dict."""

        with self.save_lock:
            if self.last_saved_snapshot is not None:
                return copy.deepcopy(self.last_saved_snapshot)

            return {
                'saved': False,
                'completed': False,
                'regfile': None,
                'bkregfile': None,
                'arm': False,
                'armregfile': self.armregfile,
                'arm_uploaded': bool(self.arm_uploaded),
                'coord_sys': self.coord_sys,
                'src_regions': None,
                'bkg_regions': None,
                'warnings': [],
            }


class _RegionRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler enforcing loopback auth, sandboxes, and API routes."""

    protocol_version = 'HTTP/1.1'
    _TOKEN_HEADER = 'X-Heapy-Token'
    _MAX_UPLOAD_WRAPPER_BYTES = _MAX_UPLOAD_BYTES + 1024 * 1024
    _MAX_JSON_BODY_BYTES = 8 * 1024 * 1024
    _STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ui')
    _STATIC_MIME_TYPES = MappingProxyType(
        {
            '.html': 'text/html; charset=utf-8',
            '.css': 'text/css; charset=utf-8',
            '.js': 'application/javascript; charset=utf-8',
            '.json': 'application/json; charset=utf-8',
            '.svg': 'image/svg+xml',
            '.png': 'image/png',
        }
    )
    _HTML_CSP = (
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; "
        "connect-src 'self'"
    )

    def log_message(self, format, *args):

        return

    def _send_bytes(self, status, data, content_type, *, extra_headers=None):
        """Write an HTTP response with security headers and flush immediately."""

        self.send_response(int(status))
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        if extra_headers:
            for key, header_val in extra_headers.items():
                self.send_header(key, header_val)
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()
        self.close_connection = True

    @staticmethod
    def _sanitize_json_value(value):
        """Convert non-finite floats and NumPy scalars into strict RFC 8259 values."""

        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            float_value = float(value)

            return float_value if math.isfinite(float_value) else None
        if isinstance(value, dict):
            return {
                str(key): _RegionRequestHandler._sanitize_json_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_RegionRequestHandler._sanitize_json_value(item) for item in value]
        if isinstance(value, np.ndarray):
            return _RegionRequestHandler._sanitize_json_value(value.tolist())

        return value

    def _send_json(self, status, payload, *, use_gzip=False):
        """Serialize strict RFC 8259 JSON and optionally compress with gzip."""

        clean = self._sanitize_json_value(payload)
        raw = json.dumps(clean, allow_nan=False, separators=(',', ':')).encode('utf-8')
        extra = {}
        if use_gzip:
            raw = gzip.compress(raw)
            extra['Content-Encoding'] = 'gzip'
            extra['Vary'] = 'Accept-Encoding'

        self._send_bytes(status, raw, 'application/json; charset=utf-8', extra_headers=extra)

    @staticmethod
    def _parse_host_header(host_header):
        """Parse an HTTP Host header into ``(hostname_lower, port_or_none)``."""

        if not isinstance(host_header, str):
            return (None, None)
        raw = host_header.strip()

        if not raw or any(ch in raw for ch in ('/', '\\', '@', ' ', '\t', '\r', '\n')):
            return (None, None)

        if raw.startswith('['):
            end = raw.find(']')

            if end < 0:
                return (None, None)
            hostname = raw[1:end].lower()
            rest = raw[end + 1 :]

            if not rest:
                return (hostname, None)
            if not rest.startswith(':'):
                return (None, None)
            port_str = rest[1:]
        elif raw.count(':') == 1:
            hostname, port_str = raw.rsplit(':', 1)
            hostname = hostname.lower()
        elif ':' in raw:
            return (None, None)
        else:
            return (raw.lower(), None)

        if not (port_str.isascii() and port_str.isdigit()):
            return (None, None)
        port_num = int(port_str)

        if port_num < 1 or port_num > 65535:
            return (None, None)

        return (hostname, port_num)

    def _validate_loopback_host_header(self):
        """Validate the request Host header refers to a loopback host."""

        req_host, req_port = self._parse_host_header(self.headers.get('Host'))
        if req_host not in _LOOPBACK_HOSTS:
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'invalid or non-loopback Host header')

        return req_host, req_port

    @staticmethod
    def _is_loopback_origin_matching_host(origin, req_hostname, req_port):
        """Return ``True`` when an Origin header matches the loopback Host."""

        if not isinstance(origin, str):
            return False
        raw = origin.strip()
        if not raw or raw.lower() == 'null':
            return False

        parsed = urllib.parse.urlsplit(raw)
        if parsed.scheme != 'http':
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.path not in ('', '/') or parsed.query or parsed.fragment:
            return False
        if not parsed.hostname:
            return False

        origin_host = parsed.hostname.lower()
        if origin_host not in _LOOPBACK_HOSTS:
            return False

        try:
            origin_port = parsed.port
        except ValueError:
            return False

        return origin_host == req_hostname and origin_port == req_port

    def _authorize_api(self):
        """Enforce loopback Host, Origin (if present), Sec-Fetch-Site, and token."""

        req_host, req_port = self._validate_loopback_host_header()

        origin = self.headers.get('Origin')
        if origin is not None and not self._is_loopback_origin_matching_host(
            origin, req_host, req_port
        ):
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'cross-origin request rejected')

        sec_fetch_site = self.headers.get('Sec-Fetch-Site')
        if sec_fetch_site is not None and sec_fetch_site.strip().lower() == 'cross-site':
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'cross-site request rejected')

        provided = self.headers.get(self._TOKEN_HEADER)
        if not provided or not secrets.compare_digest(
            provided.encode('utf-8'),
            self.server.session.token.encode('utf-8'),
        ):
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'missing or invalid session token')

        self.server.session.touch()

    def _serve_static(self, raw_path):
        """Serve static UI assets strictly from ``heapy/region/ui/``."""

        self._validate_loopback_host_header()
        if raw_path == '/favicon.ico':
            self._send_bytes(HTTPStatus.NO_CONTENT, b'', 'image/x-icon')

            return
        if raw_path in ('/', '/index.html'):
            rel_path = 'index.html'
        elif raw_path.startswith('/static/'):
            rel_path = urllib.parse.unquote(raw_path[len('/static/') :])
        else:
            raise _AppHTTPError(HTTPStatus.NOT_FOUND, 'not found')

        if (
            not rel_path
            or '\x00' in rel_path
            or '\\' in rel_path
            or rel_path.startswith('/')
            or '..' in rel_path.split('/')
        ):
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'invalid static asset path')

        target = os.path.realpath(os.path.join(self._STATIC_DIR, rel_path))
        if not _is_path_within(target, self._STATIC_DIR):
            raise _AppHTTPError(HTTPStatus.FORBIDDEN, 'static path escapes asset root')
        if not os.path.isfile(target):
            raise _AppHTTPError(HTTPStatus.NOT_FOUND, f'static asset not found: {rel_path}')

        ext = os.path.splitext(target)[1].lower()
        content_type = self._STATIC_MIME_TYPES.get(ext, 'application/octet-stream')
        extra = {'Content-Security-Policy': self._HTML_CSP} if ext == '.html' else None
        with open(target, 'rb') as handle:
            data = handle.read()

        self._send_bytes(HTTPStatus.OK, data, content_type, extra_headers=extra)

    def _read_request_bytes(self, max_bytes):
        """Read request body up to ``max_bytes`` or raise ``_AppHTTPError(413)``."""

        raw_len = self.headers.get('Content-Length')

        if raw_len is None or raw_len == '':
            return b''
        try:
            content_len = int(raw_len)
        except ValueError as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'invalid Content-Length header') from exc
        if content_len < 0:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'negative Content-Length header')
        if content_len > max_bytes:
            raise _AppHTTPError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f'payload exceeds {max_bytes} bytes limit',
            )

        return self.rfile.read(content_len) if content_len > 0 else b''

    def _read_json_body(self, *, max_bytes=None, allow_empty=False):
        """Read and decode a JSON object body from the current request."""

        limit = self._MAX_JSON_BODY_BYTES if max_bytes is None else max_bytes
        raw = self._read_request_bytes(limit)
        if not raw:
            if allow_empty:
                return {}
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'request body must not be empty')
        try:
            decoded = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'invalid JSON body: {exc}') from exc
        if not isinstance(decoded, dict):
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, 'JSON body must be an object')

        return decoded

    def _is_gzip_accepted(self):
        """Return ``True`` when the client advertises gzip response encoding."""

        header = self.headers.get('Accept-Encoding', '')
        for item in header.split(','):
            token = item.strip().lower()
            if not token:
                continue
            parts = token.split(';')
            if parts[0].strip() != 'gzip':
                continue
            q_val = 1.0
            for param in parts[1:]:
                kv = param.strip().split('=', 1)
                if len(kv) == 2 and kv[0].strip() == 'q':
                    try:
                        q_val = float(kv[1].strip())
                    except ValueError:
                        q_val = 0.0
            if q_val > 0.0:
                return True

        return False

    @staticmethod
    def _parse_optional_pair(value, label):
        """Convert an optional 2-element list/tuple to a tuple or return ``None``."""

        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise _AppHTTPError(
                HTTPStatus.BAD_REQUEST, f'{label} must be a 2-element array or null'
            )

        return (value[0], value[1])

    def _handle_image(self):
        """Serve a hard-capped viewport image histogram with optional gzip."""

        payload = self._read_json_body(allow_empty=True)
        request_id = payload.get('request_id')
        try:
            result = compute_viewport_image(
                self.server.session.dataset,
                x_range=self._parse_optional_pair(payload.get('x_range'), 'x_range'),
                y_range=self._parse_optional_pair(payload.get('y_range'), 'y_range'),
                time_range=self._parse_optional_pair(payload.get('time_range'), 'time_range'),
                pi_range=self._parse_optional_pair(payload.get('pi_range'), 'pi_range'),
                max_grid=payload.get('max_grid', 512),
                bin_factor=payload.get('bin_factor', 'auto'),
            )
        except (TypeError, ValueError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        counts = result['counts']
        body = {
            'request_id': request_id,
            'counts_b64': encode_viewport_counts(counts),
            'encoding': 'gzip_f32_le_b64',
            'dtype': 'float32',
            'shape': [result['ny'], result['nx']],
            'nx': result['nx'],
            'ny': result['ny'],
            'x_edges': list(result['x_edges']),
            'y_edges': list(result['y_edges']),
            'bin_size': result['bin_size'],
            'clamped': result['clamped'],
            'n_in_view': result['n_in_view'],
            'n_filtered': result['n_filtered'],
            'vmin': float(counts.min()) if counts.size > 0 else 0.0,
            'vmax': float(counts.max()) if counts.size > 0 else 0.0,
        }

        self._send_json(HTTPStatus.OK, body, use_gzip=self._is_gzip_accepted())

    def _handle_preview(self):
        """Compute quick-look diagnostics without mutating last saved snapshot."""

        payload = self._read_json_body()
        request_id = payload.get('request_id')
        session = self.server.session
        with session.save_lock, session.state_lock:
            default_src = session.src_regions
            default_bkg = session.bkg_regions
            arm_set = session.arm_set
            default_arm = session.arm
            psf_params = session.psf_params
            timezero = session.timezero
            arm_cache = session.arm_cache
            area_cache = session.area_cache

        try:
            src_set = (
                RegionSet.from_dict(payload['src_regions'])
                if 'src_regions' in payload
                else default_src
            )
            bkg_set = (
                RegionSet.from_dict(payload['bkg_regions'])
                if 'bkg_regions' in payload
                else default_bkg
            )
        except ValueError as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
        for key, region_set in (('src_regions', src_set), ('bkg_regions', bkg_set)):
            if region_set.coord_sys != 'physical':
                raise _AppHTTPError(
                    HTTPStatus.BAD_REQUEST,
                    f"{key}.coord_sys must be 'physical', got {region_set.coord_sys!r}",
                )

        try:
            with session.preview_lock:
                diag = compute_preview_diagnostics(
                    session.dataset,
                    src_set,
                    bkg_set,
                    time_range=self._parse_optional_pair(payload.get('time_range'), 'time_range'),
                    pi_range=self._parse_optional_pair(payload.get('pi_range'), 'pi_range'),
                    arm_set=arm_set,
                    apply_arm=payload.get('apply_arm', default_arm),
                    arm_cache=arm_cache,
                    area_cache=area_cache,
                    lc_binsize=payload.get('lc_binsize'),
                    pi_nbins=payload.get('pi_nbins', 48),
                    timezero=timezero,
                    psf_params=psf_params,
                    show_psf=payload.get('show_psf', True),
                )
        except (TypeError, ValueError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        diag['request_id'] = request_id
        self._send_json(HTTPStatus.OK, diag)

    def _handle_centroid(self):
        """Compute an iterative event centroid around the requested position."""

        payload = self._read_json_body()
        for req_key in ('x', 'y', 'radius'):
            if req_key not in payload:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'missing required field {req_key!r}')
        try:
            result = compute_centroid(
                self.server.session.dataset,
                payload['x'],
                payload['y'],
                payload['radius'],
                time_range=self._parse_optional_pair(payload.get('time_range'), 'time_range'),
                pi_range=self._parse_optional_pair(payload.get('pi_range'), 'pi_range'),
            )
        except (TypeError, ValueError) as exc:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc

        result['request_id'] = payload.get('request_id')
        self._send_json(HTTPStatus.OK, result)

    def _handle_convert_shape(self):
        """Convert one region shape between physical pixels and sky coordinates."""

        payload = self._read_json_body()
        request_id = payload.get('request_id')
        result = self.server.session.convert_shape(payload)
        result['request_id'] = request_id
        self._send_json(HTTPStatus.OK, result)

    def _handle_overlay_load(self):
        """Load a read-only overlay file inside the read sandbox."""

        payload = self._read_json_body()
        if 'path' not in payload:
            raise _AppHTTPError(HTTPStatus.BAD_REQUEST, "missing required field 'path'")
        overlay = self.server.session.load_overlay_file(
            payload['path'],
            name=payload.get('name'),
            color=payload.get('color', ''),
        )
        self._send_json(HTTPStatus.OK, {'overlay': overlay})

    def _handle_overlay_upload(self):
        """Parse an uploaded overlay or ARM region payload purely in memory."""

        content_type = self.headers.get('Content-Type', '').lower()
        if 'application/json' in content_type:
            payload = self._read_json_body(max_bytes=self._MAX_UPLOAD_WRAPPER_BYTES)
            if 'text' not in payload:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, "missing required field 'text'")
            result = self.server.session.upload_overlay_text(
                payload['text'],
                name=payload.get('name', 'uploaded.reg'),
                color=payload.get('color', ''),
                role=payload.get('role', 'overlay'),
            )
        else:
            raw = self._read_request_bytes(_MAX_UPLOAD_BYTES)
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError as exc:
                raise _AppHTTPError(HTTPStatus.BAD_REQUEST, f'invalid UTF-8 upload: {exc}') from exc
            result = self.server.session.upload_overlay_text(
                text,
                name=self.headers.get('X-Overlay-Name', 'uploaded.reg'),
                color='',
                role=self.headers.get('X-Overlay-Role', 'overlay'),
            )

        if result.get('role') == 'arm':
            self._send_json(HTTPStatus.OK, result)
        else:
            self._send_json(HTTPStatus.OK, {'overlay': result})

    def _handle_save(self, *, complete=False):
        """Persist source/background regions and optionally end the session."""

        payload = self._read_json_body()
        snapshot = self.server.session.save_regions(payload, complete=complete)
        try:
            self._send_json(
                HTTPStatus.OK,
                {
                    'saved': snapshot['saved'],
                    'completed': snapshot['completed'],
                    'snapshot': snapshot,
                },
            )
        finally:
            if complete:
                self.server.session.done_event.set()

    def _handle_heartbeat(self):
        """Refresh idle-timeout activity timestamp for an active browser tab."""

        self._read_request_bytes(self._MAX_JSON_BODY_BYTES)
        self._send_json(HTTPStatus.OK, {'ok': True})

    def _handle_cancel(self):
        """End the session without altering disk state or last saved snapshot."""

        self._read_request_bytes(self._MAX_JSON_BODY_BYTES)
        snapshot = self.server.session.build_result_snapshot()
        try:
            self._send_json(
                HTTPStatus.OK,
                {
                    'saved': bool(snapshot['saved']),
                    'completed': False,
                    'snapshot': snapshot,
                },
            )
        finally:
            self.server.session.done_event.set()

    def _dispatch(self, method):
        """Route one HTTP request with unified error serialization."""

        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path

        try:
            if not route.startswith('/api/'):
                if method != 'GET':
                    raise _AppHTTPError(HTTPStatus.METHOD_NOT_ALLOWED, 'method not allowed')
                self._serve_static(route)

                return

            self._authorize_api()
            if method == 'GET' and route == '/api/meta':
                self._send_json(HTTPStatus.OK, self.server.session.build_meta())
            elif method == 'GET' and route == '/api/browse':
                params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                req_dir = params.get('dir', [None])[0] or None
                self._send_json(HTTPStatus.OK, self.server.session.browse_dir(req_dir))
            elif method == 'POST' and route == '/api/image':
                self._handle_image()
            elif method == 'POST' and route == '/api/preview':
                self._handle_preview()
            elif method == 'POST' and route == '/api/centroid':
                self._handle_centroid()
            elif method == 'POST' and route == '/api/convert_shape':
                self._handle_convert_shape()
            elif method == 'POST' and route == '/api/overlay/load':
                self._handle_overlay_load()
            elif method == 'POST' and route == '/api/overlay/upload':
                self._handle_overlay_upload()
            elif method == 'POST' and route == '/api/save':
                self._handle_save(complete=False)
            elif method == 'POST' and route == '/api/complete':
                self._handle_save(complete=True)
            elif method == 'POST' and route == '/api/heartbeat':
                self._handle_heartbeat()
            elif method == 'POST' and route == '/api/cancel':
                self._handle_cancel()
            elif route in (
                '/api/meta',
                '/api/browse',
                '/api/image',
                '/api/preview',
                '/api/centroid',
                '/api/convert_shape',
                '/api/overlay/load',
                '/api/overlay/upload',
                '/api/save',
                '/api/complete',
                '/api/heartbeat',
                '/api/cancel',
            ):
                raise _AppHTTPError(HTTPStatus.METHOD_NOT_ALLOWED, 'method not allowed')
            else:
                raise _AppHTTPError(HTTPStatus.NOT_FOUND, f'unknown endpoint: {route}')
        except _AppHTTPError as exc:
            self._send_json(exc.status, {'error': exc.message})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

            return
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {'error': f'internal server error: {type(exc).__name__}: {exc}'},
            )

    def do_GET(self):

        self._dispatch('GET')

    def do_POST(self):

        self._dispatch('POST')


def _validate_loopback_host(host):
    """Validate and normalize a loopback-only bind host string."""

    if not isinstance(host, str) or not host.strip():
        raise ValueError(f'host must be a loopback host string, got {host!r}')
    norm = host.strip().lower()
    if norm not in _LOOPBACK_HOSTS:
        raise ValueError(f'host must be loopback (127.0.0.1, ::1, or localhost), got {host!r}')

    return norm


class RegionHTTPServer(ThreadingHTTPServer):
    """Loopback-only threaded HTTP server hosting the region-selector API and UI."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, session):

        host, port = server_address
        norm_host = _validate_loopback_host(host)
        port_val = validate_scalar('port', port, int, ge=0, le=65535)
        if not isinstance(session, RegionSession):
            raise TypeError(f'session should be RegionSession, got {type(session).__name__}')

        self.address_family = socket.AF_INET6 if norm_host == '::1' else socket.AF_INET
        self.bind_host = norm_host
        self.session = session
        super().__init__((norm_host, port_val), _RegionRequestHandler)

    def handle_error(self, request, client_address):

        exc_type, _, _ = sys.exc_info()
        if exc_type is not None and issubclass(exc_type, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _should_open_browser(open_browser):
    """Decide whether to open a local browser tab for ``open_browser``."""

    if isinstance(open_browser, bool):
        return open_browser
    if isinstance(open_browser, str) and open_browser.strip().lower() == 'auto':
        if os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'):
            return False
        if sys.platform.startswith('linux') and not (
            os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
        ):
            return False

        return True

    raise ValueError(f"open_browser must be 'auto', True, or False, got {open_browser!r}")


def _format_display_host(host):
    """Format a loopback host literal for use inside an HTTP URL."""

    if host == '::1':
        return '[::1]'

    return host


def _print_session_banner(url, host, port):
    """Print the loopback fragment-token URL and remote SSH forwarding hints."""

    display_host = _format_display_host(host)
    print(f'HEAPY region selector listening at: {url}')
    print(
        f'Remote SSH hint: forward port with `ssh -L {port}:{display_host}:{port} <user>@<host>` '
        '(VS Code Remote-SSH may remap the local port).'
    )
    print('Click Save & Finish or Cancel in the browser, or press Ctrl+C to stop.')


def select_region(
    file,
    regfile=None,
    bkregfile=None,
    overlays=None,
    armregfile=None,
    arm=False,
    coord_sys='physical',
    timezero=None,
    psf_params=None,
    host='127.0.0.1',
    port=0,
    open_browser='auto',
    allow_browse_dir=None,
    output_dir=None,
    idle_timeout=None,
):
    """Launch the interactive loopback region selector and return the saved snapshot.

    Runs ``ThreadingHTTPServer.serve_forever()`` on a daemon thread while the
    calling thread waits on ``session.done_event`` so ``KeyboardInterrupt`` and
    optional ``idle_timeout`` shut down cleanly without deadlocking.

    Args:
        file: Path to the X-ray ``EVENTS`` FITS file.
        regfile: Optional initial source ``.reg`` path and default save target.
        bkregfile: Optional initial background ``.reg`` path and default save
            target.
        overlays: Optional sequence of read-only reference ``.reg`` file paths.
        armregfile: Optional pure-exclusion WXT ``arm.reg`` path (never written
            into ``bkregfile``).
        arm: Whether to enable ``armregfile`` exclusion initially.
        coord_sys: Default export coordinate system (``'physical'``, ``'icrs'``,
            or ``'fk5'``).
        timezero: Optional display reference time in MET seconds.
        psf_params: Optional King+Gaussian PSF tuple ``(rc, beta, sigma, w)``.
        host: Loopback bind host (``'127.0.0.1'``, ``'::1'``, or
            ``'localhost'``).
        port: TCP port (``0`` picks an ephemeral free port).
        open_browser: ``'auto'``, ``True``, or ``False``.
        allow_browse_dir: Read-only browse sandbox directory (defaults to the
            directory containing ``file``).
        output_dir: Write sandbox directory (defaults to the directory
            containing ``file``).
        idle_timeout: Optional positive idle timeout in seconds before exiting
            with the last saved snapshot (or unsaved cancel result).

    Returns:
        Dictionary containing ``saved``, ``completed``, ``regfile``,
        ``bkregfile``, ``arm``, ``armregfile``, ``arm_uploaded``,
        ``coord_sys``, ``src_regions``, ``bkg_regions``, and ``warnings``.

    Raises:
        ValueError: If ``host`` is not loopback, ``port``/``idle_timeout``/
            ``open_browser``/``coord_sys`` are invalid, or initial files fail
            validation.
    """

    norm_host = _validate_loopback_host(host)
    port_val = validate_scalar('port', port, int, ge=0, le=65535)
    should_open = _should_open_browser(open_browser)
    timeout_val = (
        None
        if idle_timeout is None
        else validate_scalar('idle_timeout', idle_timeout, float, gt=0.0)
    )

    session = RegionSession(
        file,
        regfile=regfile,
        bkregfile=bkregfile,
        overlays=overlays,
        armregfile=armregfile,
        arm=arm,
        coord_sys=coord_sys,
        timezero=timezero,
        psf_params=psf_params,
        allow_browse_dir=allow_browse_dir,
        output_dir=output_dir,
        idle_timeout=timeout_val,
    )
    server = RegionHTTPServer((norm_host, port_val), session)
    bound_port = server.server_port
    display_host = _format_display_host(norm_host)
    url = f'http://{display_host}:{bound_port}/#token={session.token}'

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={'poll_interval': 0.2},
        daemon=True,
        name='heapy-region-http',
    )
    thread.start()
    _print_session_banner(url, norm_host, bound_port)

    try:
        if should_open:
            webbrowser.open(url)
        while not session.done_event.wait(timeout=0.2):
            if (
                timeout_val is not None
                and (time.monotonic() - session.get_last_activity()) >= timeout_val
            ):
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    return session.build_result_snapshot()
