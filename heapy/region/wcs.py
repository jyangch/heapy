"""EVENTS pixel-list WCS, sky-physical Jacobian transforms, and distortion."""

import math
import warnings

from astropy import units as u
from astropy.coordinates import FK4, FK5, ICRS, FK4NoETerms, Galactic, SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, NoWcsKeywordsFoundError
from astropy.wcs.wcs import FITSFixedWarning
import numpy as np

from ..util.tools import validate_scalar
from .geometry import SUPPORTED_SHAPES, RegionShape, _to_float_array_pair, _validate_shape_params

_DISTORTION_PIX_WARN = 0.5
_DISTORTION_REL_AREA_WARN = 0.01
_BOUNDARY_SAMPLES = 64
_RAD_TO_ARCSEC = 206264.80624709636
_RADESYS_VALUES = frozenset({'ICRS', 'FK5', 'FK4', 'FK4-NO-E'})


def _resolve_sky_frame_spec(frame):
    """Normalize a celestial frame name into ``(frame_name, equinox_float_or_none)``."""

    if not isinstance(frame, str) or not frame.strip():
        raise ValueError(f'frame must be a non-empty str, got {frame!r}')
    norm = frame.strip().lower()
    if norm == 'j2000':
        return ('fk5', 2000.0)
    if norm == 'b1950':
        return ('fk4', 1950.0)
    if norm == 'fk5':
        return ('fk5', 2000.0)
    if norm in ('fk4', 'fk4-no-e'):
        return (norm, 1950.0)
    if norm in ('icrs', 'galactic'):
        return (norm, None)

    raise ValueError(f'unsupported sky coordinate frame {frame!r}')


def _tangent_offset_arcsec(lon0_deg, lat0_deg, lon_deg, lat_deg):
    """Project sky coordinates onto the orthographic tangent plane in arcsec.

    Returns ``(east_arcsec, north_arcsec)`` relative to ``(lon0_deg, lat0_deg)``,
    avoiding longitude-wrap discontinuities at RA = 0/360 and polar singularities.
    """

    lat0_r = math.radians(float(lat0_deg))
    sin_lat0 = math.sin(lat0_r)
    cos_lat0 = math.cos(lat0_r)

    lon_arr = np.asarray(lon_deg, dtype=float)
    lat_arr = np.asarray(lat_deg, dtype=float)
    dlon_r = np.radians(((lon_arr - float(lon0_deg) + 180.0) % 360.0) - 180.0)
    lat_r = np.radians(lat_arr)
    sin_lat = np.sin(lat_r)
    cos_lat = np.cos(lat_r)

    east = cos_lat * np.sin(dlon_r) * _RAD_TO_ARCSEC
    north = (sin_lat * cos_lat0 - cos_lat * sin_lat0 * np.cos(dlon_r)) * _RAD_TO_ARCSEC

    return (east, north)


def _offset_sky_point(lon0_deg, lat0_deg, east_arcsec, north_arcsec):
    """Offset a sky point by tangent ``(east, north)`` arcsec on the unit sphere."""

    east_r = np.asarray(east_arcsec, dtype=float) / _RAD_TO_ARCSEC
    north_r = np.asarray(north_arcsec, dtype=float) / _RAD_TO_ARCSEC
    rho = np.hypot(east_r, north_r)
    pa = np.arctan2(east_r, north_r)

    lat0_r = math.radians(float(lat0_deg))
    sin_lat0 = math.sin(lat0_r)
    cos_lat0 = math.cos(lat0_r)
    sin_rho = np.sin(rho)
    cos_rho = np.cos(rho)

    sin_lat = np.clip(sin_lat0 * cos_rho + cos_lat0 * sin_rho * np.cos(pa), -1.0, 1.0)
    lat_out = np.degrees(np.arcsin(sin_lat))
    dlon = np.arctan2(np.sin(pa) * sin_rho * cos_lat0, cos_rho - sin_lat0 * sin_lat)
    lon_out = (float(lon0_deg) + np.degrees(dlon)) % 360.0

    return (lon_out, lat_out)


def _compute_local_jacobian(event_wcs, x, y, *, frame=None, delta=0.5):
    """Compute finite-difference 2x2 Jacobian ``d(east, north)_arcsec / d(x, y)_px``."""

    if not event_wcs.is_celestial:
        raise ValueError('event_wcs must be celestial to compute local sky Jacobian')
    x0 = validate_scalar('x', x, float)
    y0 = validate_scalar('y', y, float)
    step = validate_scalar('delta', delta, float, gt=0.0)

    xs = np.array([x0, x0 + step, x0 - step, x0, x0], dtype=float)
    ys = np.array([y0, y0, y0, y0 + step, y0 - step], dtype=float)
    lons, lats = event_wcs.pix_to_world(xs, ys, frame=frame)
    east, north = _tangent_offset_arcsec(lons[0], lats[0], lons[1:], lats[1:])

    inv_span = 1.0 / (2.0 * step)
    jac = np.array(
        [
            [(east[0] - east[1]) * inv_span, (east[2] - east[3]) * inv_span],
            [(north[0] - north[1]) * inv_span, (north[2] - north[3]) * inv_span],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(jac)):
        raise ValueError(f'non-finite local WCS Jacobian at ({x0}, {y0})')

    return jac


class EventWCS:
    """Pixel-list ``EVENTS`` WCS wrapper preserving native frame and ``origin=1``.

    Attributes:
        wcs: Underlying 2-D ``astropy.wcs.WCS`` instance.
        radesys: Celestial reference system string (e.g. ``'FK5'``, ``'ICRS'``),
            or ``''`` for galactic or non-celestial WCS.
        equinox: Finite numeric equinox (e.g. ``2000.0``) or ``None``.
        pixel_scale_arcsec: Geometric-mean pixel scale in arcsec/pixel at the
            reference pixel when celestial, else ``None``.
        is_celestial: ``True`` when the wrapped WCS represents celestial axes.
    """

    def __init__(
        self,
        wcs,
        *,
        radesys='',
        equinox=None,
        native_frame=None,
        pixel_scale_arcsec=None,
        x_axis=0,
        y_axis=1,
    ):

        if (x_axis, y_axis) not in ((0, 1), (1, 0)):
            raise ValueError(f'(x_axis, y_axis) must be (0, 1) or (1, 0), got {(x_axis, y_axis)!r}')

        self.wcs = wcs
        self.radesys = radesys
        self.equinox = equinox
        self.is_celestial = bool(wcs.is_celestial)
        self.pixel_scale_arcsec = pixel_scale_arcsec
        self._native_frame = native_frame
        self._x_axis = int(x_axis)
        self._y_axis = int(y_axis)
        self._lng_idx = int(wcs.wcs.lng) if self.is_celestial else self._x_axis
        self._lat_idx = int(wcs.wcs.lat) if self.is_celestial else self._y_axis

    @property
    def crpix_xy(self):
        """Return reference pixel coordinates ordered as ``(crpix_x, crpix_y)``."""

        return (
            float(self.wcs.wcs.crpix[self._x_axis]),
            float(self.wcs.wcs.crpix[self._y_axis]),
        )

    @property
    def crval_lonlat(self):
        """Return reference world coordinates ordered as ``(lon_or_x, lat_or_y)``."""

        return (
            float(self.wcs.wcs.crval[self._lng_idx]),
            float(self.wcs.wcs.crval[self._lat_idx]),
        )

    @property
    def cdelt_lonlat(self):
        """Return world axis increments ordered as ``(cdelt_lon, cdelt_lat)``."""

        return (
            float(self.wcs.wcs.cdelt[self._lng_idx]),
            float(self.wcs.wcs.cdelt[self._lat_idx]),
        )

    @staticmethod
    def _make_astropy_frame(frame_name, equinox):
        """Build an Astropy frame instance for ``frame_name`` and ``equinox``."""

        if frame_name == 'icrs':
            return ICRS()
        if frame_name == 'galactic':
            return Galactic()
        if frame_name == 'fk5':
            eq_val = 2000.0 if equinox is None else equinox

            return FK5(equinox=f'J{eq_val}')
        if frame_name == 'fk4':
            eq_val = 1950.0 if equinox is None else equinox

            return FK4(equinox=f'B{eq_val}')
        if frame_name == 'fk4-no-e':
            eq_val = 1950.0 if equinox is None else equinox

            return FK4NoETerms(equinox=f'B{eq_val}')

        raise ValueError(f'unsupported sky coordinate frame {frame_name!r}')

    def _transform_coords(self, lon_arr, lat_arr, src_frame, src_eq, dst_frame, dst_eq):
        """Transform spherical coordinate arrays between Astropy sky frames."""

        if src_frame == dst_frame and src_eq == dst_eq:
            return (lon_arr, lat_arr)

        lon_out = np.full(lon_arr.shape, np.nan, dtype=float)
        lat_out = np.full(lat_arr.shape, np.nan, dtype=float)
        finite = np.isfinite(lon_arr) & np.isfinite(lat_arr)
        if not np.any(finite):
            return (lon_out, lat_out)

        src_obj = self._make_astropy_frame(src_frame, src_eq)
        dst_obj = self._make_astropy_frame(dst_frame, dst_eq)
        coord = SkyCoord(
            lon_arr[finite] * u.deg,
            lat_arr[finite] * u.deg,
            frame=src_obj,
        )
        converted = coord.transform_to(dst_obj)
        lon_out[finite] = np.asarray(converted.spherical.lon.deg, dtype=float)
        lat_out[finite] = np.asarray(converted.spherical.lat.deg, dtype=float)

        return (lon_out, lat_out)

    def pix_to_world(self, x, y, *, frame=None):
        """Convert 1-based physical ``(x, y)`` pixels to world ``(lon, lat)`` deg.

        Args:
            x: Array-like 1-based pixel X coordinates.
            y: Array-like 1-based pixel Y coordinates matching ``x`` in shape.
            frame: Optional target sky frame (``'icrs'``, ``'fk5'``, ``'fk4'``,
                ``'fk4-no-e'``, ``'galactic'``, ``'j2000'``, ``'b1950'``). When
                ``None``, returns coordinates in the native WCS frame.

        Returns:
            Tuple ``(lon, lat)`` of ``float64`` NumPy arrays in degrees matching
            the shape of ``x``.

        Raises:
            ValueError: If array shapes mismatch or ``frame`` is requested for a
                non-celestial or unsupported WCS.
        """

        x_arr, y_arr = _to_float_array_pair(x, y)
        if x_arr.size == 0:
            return (np.empty(x_arr.shape, dtype=float), np.empty(y_arr.shape, dtype=float))

        if (self._x_axis, self._y_axis) == (1, 0):
            world = self.wcs.all_pix2world(y_arr, x_arr, 1)
        else:
            world = self.wcs.all_pix2world(x_arr, y_arr, 1)
        lon_arr = np.asarray(world[self._lng_idx], dtype=float).reshape(x_arr.shape)
        lat_arr = np.asarray(world[self._lat_idx], dtype=float).reshape(x_arr.shape)

        if frame is None:
            return (lon_arr, lat_arr)
        if not self.is_celestial or self._native_frame is None:
            raise ValueError('cannot transform non-celestial WCS coordinates to a sky frame')

        dst_frame, dst_eq = _resolve_sky_frame_spec(frame)

        return self._transform_coords(
            lon_arr, lat_arr, self._native_frame, self.equinox, dst_frame, dst_eq
        )

    def world_to_pix(self, lon, lat, *, frame=None):
        """Convert world ``(lon, lat)`` deg to 1-based physical ``(x, y)`` pixels.

        Args:
            lon: Array-like world longitude coordinates in degrees.
            lat: Array-like world latitude coordinates in degrees matching ``lon``.
            frame: Optional input sky frame. When ``None``, assumes coordinates
                are already in the native WCS frame.

        Returns:
            Tuple ``(x, y)`` of ``float64`` NumPy arrays in 1-based pixels
            matching the shape of ``lon``.

        Raises:
            ValueError: If array shapes mismatch or ``frame`` is requested for a
                non-celestial or unsupported WCS.
        """

        lon_arr, lat_arr = _to_float_array_pair(lon, lat)
        if lon_arr.size == 0:
            return (np.empty(lon_arr.shape, dtype=float), np.empty(lat_arr.shape, dtype=float))

        lon_native = lon_arr
        lat_native = lat_arr
        if frame is not None:
            if not self.is_celestial or self._native_frame is None:
                raise ValueError('cannot transform sky frame coordinates with non-celestial WCS')
            src_frame, src_eq = _resolve_sky_frame_spec(frame)
            lon_native, lat_native = self._transform_coords(
                lon_arr, lat_arr, src_frame, src_eq, self._native_frame, self.equinox
            )

        if self.is_celestial and (self._lng_idx, self._lat_idx) == (1, 0):
            pix = self.wcs.all_world2pix(lat_native, lon_native, 1)
        else:
            pix = self.wcs.all_world2pix(lon_native, lat_native, 1)

        x_out = pix[self._x_axis]
        y_out = pix[self._y_axis]

        return (
            np.asarray(x_out, dtype=float).reshape(lon_arr.shape),
            np.asarray(y_out, dtype=float).reshape(lon_arr.shape),
        )

    def local_jacobian(self, x, y):
        """Compute local 2x2 Jacobian ``d(east, north)_arcsec / d(x, y)_px``.

        Args:
            x: 1-based pixel X coordinate.
            y: 1-based pixel Y coordinate.

        Returns:
            ``float64`` array of shape ``(2, 2)`` whose rows correspond to
            ``(east, north)`` in arcsec and columns correspond to ``(x, y)`` in
            pixels, evaluated in the native WCS celestial frame.

        Raises:
            ValueError: If the WCS is non-celestial or the Jacobian is invalid.
        """

        return _compute_local_jacobian(self, x, y, frame=None, delta=0.5)


def _read_header_radesys(header):
    """Extract normalized ``RADESYS``/``RADESYSA``/``RADECSYS`` from a header."""

    for key in ('RADESYS', 'RADESYSA', 'RADECSYS'):
        raw = header.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().upper()

    return ''


def _read_header_equinox(header):
    """Extract finite numeric ``EQUINOX``/``EQUINOXA`` from a header, or ``None``."""

    for key in ('EQUINOX', 'EQUINOXA'):
        raw = header.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            val = float(raw)
            if math.isfinite(val):
                return val

    return None


def _default_equinox(radesys):
    """Return standard default equinox for a celestial reference system."""

    if radesys == 'FK5':
        return 2000.0
    if radesys in ('FK4', 'FK4-NO-E'):
        return 1950.0

    return None


def _resolve_header_radesys_and_equinox(header, wcs):
    """Determine normalized ``(radesys, equinox)`` preferring explicit header keys."""

    radesys_hdr = _read_header_radesys(header)
    eq_hdr = _read_header_equinox(header)

    if radesys_hdr in _RADESYS_VALUES:
        radesys_out = radesys_hdr
        fallback_eq = _default_equinox(radesys_out)
        equinox_out = eq_hdr if (eq_hdr is not None and fallback_eq is not None) else fallback_eq
    elif eq_hdr is not None:
        radesys_out = 'FK4' if eq_hdr < 1984.0 else 'FK5'
        equinox_out = eq_hdr
    else:
        radesys_wcs = str(wcs.wcs.radesys).strip().upper()
        if radesys_wcs in _RADESYS_VALUES:
            radesys_out = radesys_wcs
            default_eq = _default_equinox(radesys_out)
            if default_eq is None:
                equinox_out = None
            elif math.isfinite(wcs.wcs.equinox):
                equinox_out = float(wcs.wcs.equinox)
            else:
                equinox_out = default_eq
        else:
            radesys_out = 'ICRS'
            equinox_out = None

    wcs.wcs.radesys = radesys_out
    if equinox_out is not None:
        wcs.wcs.equinox = equinox_out

    return (radesys_out, equinox_out)


def build_event_wcs(header, x_col, y_col):
    """Build an ``EventWCS`` from an ``EVENTS`` FITS binary-table header.

    Explicitly propagates legacy ``RADECSYS``/``RADESYS``/``RADESYSA`` and
    ``EQUINOX``/``EQUINOXA`` keywords onto ``wcs.wcs`` because Astropy 7+
    defaults pixel-list WCS ``radesys`` to ``'ICRS'`` even when the header
    declares ``'FK5'`` or ``'FK4'``.

    Args:
        header: ``astropy.io.fits.Header`` of an ``EVENTS`` table HDU.
        x_col: 1-based FITS column number of the X coordinate column.
        y_col: 1-based FITS column number of the Y coordinate column.

    Returns:
        ``EventWCS`` instance, or ``None`` when no pixel-list WCS keywords exist
        for ``(x_col, y_col)``.

    Raises:
        TypeError: If ``header`` is not an ``astropy.io.fits.Header``.
        ValueError: If column numbers are invalid or equal.
    """

    if not isinstance(header, fits.Header):
        raise TypeError(f'header should be fits.Header, got {type(header).__name__}')
    x_idx = validate_scalar('x_col', x_col, int, ge=1)
    y_idx = validate_scalar('y_col', y_col, int, ge=1)
    if x_idx == y_idx:
        raise ValueError(f'x_col and y_col must differ, got {x_idx}')

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FITSFixedWarning)
            wcs = WCS(header, keysel=['pixel'], colsel=[x_idx, y_idx])
    except NoWcsKeywordsFoundError:
        return None

    ctypes = [str(item).strip().upper() for item in wcs.wcs.ctype]
    if wcs.naxis != 2 or all(not item for item in ctypes):
        return None

    radesys_out = ''
    equinox_out = None
    native_frame = None

    if wcs.is_celestial:
        is_galactic = any(item.startswith(('GLON', 'GLAT')) for item in ctypes)
        is_ecliptic = any(item.startswith(('ELON', 'ELAT')) for item in ctypes)
        if is_galactic:
            native_frame = 'galactic'
        elif not is_ecliptic:
            radesys_out, equinox_out = _resolve_header_radesys_and_equinox(header, wcs)
            native_frame = radesys_out.lower()

    colax = [int(val) for val in wcs.wcs.colax]
    if x_idx in colax and y_idx in colax:
        x_axis = colax.index(x_idx)
        y_axis = colax.index(y_idx)
    else:
        x_axis, y_axis = 0, 1

    ewcs = EventWCS(
        wcs,
        radesys=radesys_out,
        equinox=equinox_out,
        native_frame=native_frame,
        pixel_scale_arcsec=None,
        x_axis=x_axis,
        y_axis=y_axis,
    )

    if ewcs.is_celestial:
        crpix_x, crpix_y = ewcs.crpix_xy
        if math.isfinite(crpix_x) and math.isfinite(crpix_y):
            try:
                jac = _compute_local_jacobian(ewcs, crpix_x, crpix_y, frame=None, delta=0.5)
                det_abs = abs(float(np.linalg.det(jac)))
                if det_abs > 0.0 and math.isfinite(det_abs):
                    ewcs.pixel_scale_arcsec = math.sqrt(det_abs)
            except ValueError:
                ewcs.pixel_scale_arcsec = None

    return ewcs


def _wn_jacobian(jac_en):
    """Convert an ``(east, north)`` Jacobian to DS9 ``(west, north)`` axes."""

    return np.array(
        [[-jac_en[0, 0], -jac_en[0, 1]], [jac_en[1, 0], jac_en[1, 1]]],
        dtype=float,
    )


def _rotation_matrix(angle_deg):
    """Return 2x2 CCW rotation matrix for ``angle_deg`` in degrees."""

    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    return np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=float)


def _transform_ellipse_cov(rx, ry, angle_deg, mat):
    """Transform an ellipse covariance matrix by linear map ``mat``."""

    rot = _rotation_matrix(angle_deg)
    cov_in = rot @ np.diag([rx * rx, ry * ry]) @ rot.T
    cov_out = mat @ cov_in @ mat.T
    cov_sym = 0.5 * (cov_out + cov_out.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    if eigvals[0] <= 0.0 or not np.all(np.isfinite(eigvals)):
        raise ValueError('degenerate ellipse transform under local WCS Jacobian')

    major = math.sqrt(float(eigvals[1]))
    minor = math.sqrt(float(eigvals[0]))
    angle_out = math.degrees(math.atan2(float(eigvecs[1, 1]), float(eigvecs[0, 1]))) % 180.0

    return (major, minor, angle_out)


def _shoelace_area(xs, ys):
    """Compute polygon area with origin shift to avoid cancellation."""

    dx = xs - xs[0]
    dy = ys - ys[0]

    return 0.5 * abs(float(np.sum(dx * np.roll(dy, -1) - np.roll(dx, -1) * dy)))


def _box_corners(cx, cy, width, height, angle_deg):
    """Return the four corners of a rotated box in cyclic order."""

    rot = _rotation_matrix(angle_deg)
    hw = 0.5 * width
    hh = 0.5 * height
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=float)

    return local @ rot.T + np.array([cx, cy], dtype=float)


def _min_box_corner_error(ref_corners, test_corners):
    """Return smallest max corner separation across dihedral box symmetries."""

    best_err = math.inf
    for oriented in (test_corners, test_corners[::-1]):
        for shift in range(4):
            rolled = np.roll(oriented, shift, axis=0)
            err = float(
                np.max(np.hypot(rolled[:, 0] - ref_corners[:, 0], rolled[:, 1] - ref_corners[:, 1]))
            )
            if err < best_err:
                best_err = err

    return best_err


def _point_to_segment_dists(px, py, ax, ay, bx, by):
    """Return Euclidean distances from point arrays to segment ``(a, b)``."""

    ab_x = bx - ax
    ab_y = by - ay
    ab_len2 = ab_x * ab_x + ab_y * ab_y
    if ab_len2 == 0.0:
        return np.hypot(px - ax, py - ay)

    t = np.clip(((px - ax) * ab_x + (py - ay) * ab_y) / ab_len2, 0.0, 1.0)

    return np.hypot(px - (ax + t * ab_x), py - (ay + t * ab_y))


def _point_to_ellipse_dists(px, py, cx, cy, rx, ry, angle_deg):
    """Compute Euclidean distance from points to an ellipse boundary."""

    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    dx = px - cx
    dy = py - cy
    local_x = np.abs(dx * cos_t + dy * sin_t)
    local_y = np.abs(-dx * sin_t + dy * cos_t)

    # initialize parameter t from a dense first-quadrant sweep to avoid cusp divergence
    grid_t = np.linspace(0.0, 0.5 * math.pi, 65)
    gx = rx * np.cos(grid_t)
    gy = ry * np.sin(grid_t)
    dist2_grid = (local_x[:, None] - gx[None, :]) ** 2 + (local_y[:, None] - gy[None, :]) ** 2
    t = grid_t[np.argmin(dist2_grid, axis=1)].copy()

    diff_sq = ry * ry - rx * rx
    for _ in range(4):
        cos_v = np.cos(t)
        sin_v = np.sin(t)
        ex = rx * cos_v
        ey = ry * sin_v
        func = (ex - local_x) * (-rx * sin_v) + (ey - local_y) * (ry * cos_v)
        deriv = (
            diff_sq * (cos_v * cos_v - sin_v * sin_v) + local_x * rx * cos_v + local_y * ry * sin_v
        )
        safe_deriv = np.where(np.abs(deriv) > 1e-12, deriv, 1.0)
        step = np.where(np.abs(deriv) > 1e-12, func / safe_deriv, 0.0)
        t = np.clip(t - step, 0.0, 0.5 * math.pi)

    return np.hypot(local_x - rx * np.cos(t), local_y - ry * np.sin(t))


def _sample_sky_ellipse_to_pix(lon0, lat0, rx_arcsec, ry_arcsec, angle_deg, frame, event_wcs):
    """Sample a DS9 sky ellipse boundary and project points to physical pixels."""

    t = np.linspace(0.0, 2.0 * math.pi, _BOUNDARY_SAMPLES, endpoint=False)
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    west = rx_arcsec * np.cos(t) * cos_t - ry_arcsec * np.sin(t) * sin_t
    north = rx_arcsec * np.cos(t) * sin_t + ry_arcsec * np.sin(t) * cos_t
    lons, lats = _offset_sky_point(lon0, lat0, -west, north)

    return event_wcs.world_to_pix(lons, lats, frame=frame)


def _sample_sky_box_corners_to_pix(lon0, lat0, w_arcsec, h_arcsec, angle_deg, frame, event_wcs):
    """Project the four corners of a DS9 sky box to physical pixels."""

    corners_wn = _box_corners(0.0, 0.0, w_arcsec, h_arcsec, angle_deg)
    lons, lats = _offset_sky_point(lon0, lat0, -corners_wn[:, 0], corners_wn[:, 1])
    px, py = event_wcs.world_to_pix(lons, lats, frame=frame)

    return np.column_stack((px, py))


def _make_distortion_diag(max_pix_err, rel_area_err, kind, frame):
    """Assemble distortion diagnostics dict and warning messages."""

    max_err_val = float(max_pix_err)
    rel_area_val = float(rel_area_err)
    warn_list = []
    if not (math.isfinite(max_err_val) and math.isfinite(rel_area_val)):
        max_err_val = math.inf if not math.isfinite(max_err_val) else max_err_val
        rel_area_val = math.inf if not math.isfinite(rel_area_val) else rel_area_val
        warn_list.append(
            f'{kind} ({frame}) WCS projection produced non-finite distortion diagnostics; '
            'consider using physical coordinates or a polygon approximation'
        )
    elif max_err_val > _DISTORTION_PIX_WARN or rel_area_val > _DISTORTION_REL_AREA_WARN:
        warn_list.append(
            f'{kind} ({frame}) WCS distortion exceeds threshold: '
            f'max_pix_err={max_err_val:.3f} px, rel_area_err={rel_area_val * 100.0:.2f}%; '
            'consider using physical coordinates or a polygon approximation'
        )

    return {
        'max_pix_err': max_err_val,
        'rel_area_err': rel_area_val,
        'warnings': warn_list,
    }


def _evaluate_polygon_curvature(lon_arr, lat_arr, px_arr, py_arr, frame, event_wcs):
    """Compute edge-midpoint curvature error and relative area shift for a polygon."""

    n_verts = lon_arr.size
    lon_r = np.radians(lon_arr)
    lat_r = np.radians(lat_arr)
    vec = np.column_stack(
        (np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r))
    )
    mid_vec = vec + np.roll(vec, -1, axis=0)
    mid_norm = np.linalg.norm(mid_vec, axis=1)
    if not np.all(np.isfinite(mid_norm)) or np.any(mid_norm == 0.0):
        return (math.inf, math.inf)

    mid_unit = mid_vec / mid_norm[:, None]
    mid_lon = np.degrees(np.arctan2(mid_unit[:, 1], mid_unit[:, 0])) % 360.0
    mid_lat = np.degrees(np.arcsin(np.clip(mid_unit[:, 2], -1.0, 1.0)))
    mx, my = event_wcs.world_to_pix(mid_lon, mid_lat, frame=frame)
    if not (np.all(np.isfinite(mx)) and np.all(np.isfinite(my))):
        return (math.inf, math.inf)

    max_err = 0.0
    for idx in range(n_verts):
        nxt = (idx + 1) % n_verts
        edge_err = float(
            _point_to_segment_dists(
                mx[idx], my[idx], px_arr[idx], py_arr[idx], px_arr[nxt], py_arr[nxt]
            )
        )
        if not math.isfinite(edge_err):
            return (math.inf, math.inf)
        if edge_err > max_err:
            max_err = edge_err

    base_area = _shoelace_area(px_arr, py_arr)
    dense_x = np.empty(2 * n_verts, dtype=float)
    dense_y = np.empty(2 * n_verts, dtype=float)
    dense_x[0::2] = px_arr
    dense_x[1::2] = mx
    dense_y[0::2] = py_arr
    dense_y[1::2] = my
    curved_area = _shoelace_area(dense_x, dense_y)
    if not (math.isfinite(base_area) and math.isfinite(curved_area)):
        return (math.inf, math.inf)
    rel_area = abs(curved_area - base_area) / base_area if base_area > 0.0 else 0.0

    return (max_err, rel_area)


def _require_celestial_wcs(event_wcs):
    """Validate that ``event_wcs`` is a celestial ``EventWCS`` instance."""

    if not isinstance(event_wcs, EventWCS):
        raise TypeError(f'event_wcs should be EventWCS, got {type(event_wcs).__name__}')
    if not event_wcs.is_celestial:
        raise ValueError('event_wcs must be celestial for sky coordinate conversion')


def _measure_shape_distortion(
    kind, phys_params, lon0, lat0, sky_sizes_arcsec, frame_norm, event_wcs
):
    """Evaluate pixel boundary error and relative area shift for a shape."""

    cx, cy = phys_params[0], phys_params[1]
    if kind == 'circle':
        r_px = phys_params[2]
        r_arcsec = sky_sizes_arcsec[0]
        bx, by = _sample_sky_ellipse_to_pix(
            lon0, lat0, r_arcsec, r_arcsec, 0.0, frame_norm, event_wcs
        )
        max_err = float(np.max(np.abs(np.hypot(bx - cx, by - cy) - r_px)))
        ref_area = math.pi * r_px * r_px
        rel_area = abs(_shoelace_area(bx, by) - ref_area) / ref_area
    elif kind == 'annulus':
        r_in_px, r_out_px = phys_params[2], phys_params[3]
        r_in_arcsec, r_out_arcsec = sky_sizes_arcsec
        ix, iy = _sample_sky_ellipse_to_pix(
            lon0, lat0, r_in_arcsec, r_in_arcsec, 0.0, frame_norm, event_wcs
        )
        ox, oy = _sample_sky_ellipse_to_pix(
            lon0, lat0, r_out_arcsec, r_out_arcsec, 0.0, frame_norm, event_wcs
        )
        err_in = float(np.max(np.abs(np.hypot(ix - cx, iy - cy) - r_in_px)))
        err_out = float(np.max(np.abs(np.hypot(ox - cx, oy - cy) - r_out_px)))
        max_err = max(err_in, err_out)
        ref_area = math.pi * (r_out_px * r_out_px - r_in_px * r_in_px)
        mapped_area = _shoelace_area(ox, oy) - _shoelace_area(ix, iy)
        rel_area = abs(mapped_area - ref_area) / ref_area
    elif kind == 'ellipse':
        rx_px, ry_px, angle_px = phys_params[2], phys_params[3], phys_params[4]
        rx_arcsec, ry_arcsec, angle_sky = sky_sizes_arcsec
        bx, by = _sample_sky_ellipse_to_pix(
            lon0, lat0, rx_arcsec, ry_arcsec, angle_sky, frame_norm, event_wcs
        )
        dists = _point_to_ellipse_dists(bx, by, cx, cy, rx_px, ry_px, angle_px)
        max_err = float(np.max(dists))
        ref_area = math.pi * rx_px * ry_px
        rel_area = abs(_shoelace_area(bx, by) - ref_area) / ref_area
    else:
        w_px, h_px, angle_px = phys_params[2], phys_params[3], phys_params[4]
        w_arcsec, h_arcsec, angle_sky = sky_sizes_arcsec
        ref_corners = _box_corners(cx, cy, w_px, h_px, angle_px)
        mapped_corners = _sample_sky_box_corners_to_pix(
            lon0, lat0, w_arcsec, h_arcsec, angle_sky, frame_norm, event_wcs
        )
        max_err = _min_box_corner_error(ref_corners, mapped_corners)
        ref_area = w_px * h_px
        mapped_area = _shoelace_area(mapped_corners[:, 0], mapped_corners[:, 1])
        rel_area = abs(mapped_area - ref_area) / ref_area

    return _make_distortion_diag(max_err, rel_area, kind, frame_norm)


def shape_sky_to_physical(kind, sky_params, frame, event_wcs):
    """Convert a DS9 sky-frame shape to a 1-based physical ``RegionShape``.

    All coordinates, radii, widths, heights, and angles in ``sky_params`` are
    in degrees. Rotation angles follow the DS9 sky convention measured
    counter-clockwise from West (``-east``) toward North (``+north``) in the
    specified sky frame, matching ``astropy/regions`` and CFITSIO for standard
    ``CDELT1 < 0`` projections.

    Args:
        kind: Shape name in ``SUPPORTED_SHAPES``.
        sky_params: Sequence of numeric sky parameters in degrees.
        frame: Celestial frame name (``'icrs'``, ``'fk5'``, ``'fk4'``,
            ``'fk4-no-e'``, ``'galactic'``, ``'j2000'``, ``'b1950'``).
        event_wcs: Celestial ``EventWCS`` defining the pixel mapping.

    Returns:
        Tuple ``(shape, diag)`` where ``shape`` is a ``RegionShape`` in
        1-based physical pixels and ``diag`` is a dict containing
        ``'max_pix_err'``, ``'rel_area_err'``, and ``'warnings'``.

    Raises:
        TypeError: If ``event_wcs`` is not an ``EventWCS``.
        ValueError: If ``kind``, ``sky_params``, ``frame``, or Jacobian is
            invalid or degenerate.
    """

    _require_celestial_wcs(event_wcs)
    if not isinstance(kind, str) or kind.lower() not in SUPPORTED_SHAPES:
        raise ValueError(f'unsupported shape kind {kind!r}; expected one of {SUPPORTED_SHAPES}')
    kind_norm = kind.lower()
    frame_norm, _ = _resolve_sky_frame_spec(frame)
    vals = _validate_shape_params(kind_norm, sky_params)

    if kind_norm == 'polygon':
        lons = np.asarray(vals[0::2], dtype=float)
        lats = np.asarray(vals[1::2], dtype=float)
        px, py = event_wcs.world_to_pix(lons, lats, frame=frame_norm)
        if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
            raise ValueError('non-finite pixel coordinates from polygon sky projection')
        flat_params = tuple(float(v) for pair in zip(px, py, strict=True) for v in pair)
        shape = RegionShape('polygon', flat_params)
        rt_lon, rt_lat = event_wcs.pix_to_world(px, py, frame=frame_norm)
        rt_x, rt_y = event_wcs.world_to_pix(rt_lon, rt_lat, frame=frame_norm)
        if np.all(np.isfinite(rt_x)) and np.all(np.isfinite(rt_y)):
            vert_err = float(np.max(np.hypot(rt_x - px, rt_y - py)))
        else:
            vert_err = math.inf
        curve_err, rel_area = _evaluate_polygon_curvature(lons, lats, px, py, frame_norm, event_wcs)
        diag = _make_distortion_diag(max(vert_err, curve_err), rel_area, 'polygon', frame_norm)

        return (shape, diag)

    lon0, lat0 = vals[0], vals[1]
    cx_arr, cy_arr = event_wcs.world_to_pix(lon0, lat0, frame=frame_norm)
    cx = float(cx_arr)
    cy = float(cy_arr)
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError(f'non-finite pixel center from sky coordinates ({lon0}, {lat0})')

    jac_wn = _wn_jacobian(_compute_local_jacobian(event_wcs, cx, cy, frame=frame_norm))
    det_wn = float(np.linalg.det(jac_wn))
    if abs(det_wn) == 0.0 or not math.isfinite(det_wn):
        raise ValueError(f'singular local WCS Jacobian at ({cx}, {cy})')
    jac_inv = np.linalg.inv(jac_wn)
    px_per_arcsec = math.sqrt(abs(float(np.linalg.det(jac_inv))))

    if kind_norm == 'circle':
        r_arcsec = vals[2] * 3600.0
        shape = RegionShape('circle', (cx, cy, r_arcsec * px_per_arcsec))
        sky_sizes = (r_arcsec,)
    elif kind_norm == 'annulus':
        r_in_arcsec = vals[2] * 3600.0
        r_out_arcsec = vals[3] * 3600.0
        shape = RegionShape(
            'annulus', (cx, cy, r_in_arcsec * px_per_arcsec, r_out_arcsec * px_per_arcsec)
        )
        sky_sizes = (r_in_arcsec, r_out_arcsec)
    elif kind_norm == 'ellipse':
        rx_arcsec = vals[2] * 3600.0
        ry_arcsec = vals[3] * 3600.0
        angle_sky = vals[4]
        rx_px, ry_px, angle_px = _transform_ellipse_cov(rx_arcsec, ry_arcsec, angle_sky, jac_inv)
        shape = RegionShape('ellipse', (cx, cy, rx_px, ry_px, angle_px))
        sky_sizes = (rx_arcsec, ry_arcsec, angle_sky)
    else:
        w_arcsec = vals[2] * 3600.0
        h_arcsec = vals[3] * 3600.0
        angle_sky = vals[4]
        th = math.radians(angle_sky)
        vec_w = jac_inv @ np.array([w_arcsec * math.cos(th), w_arcsec * math.sin(th)], dtype=float)
        vec_h = jac_inv @ np.array([-h_arcsec * math.sin(th), h_arcsec * math.cos(th)], dtype=float)
        w_px = float(np.hypot(vec_w[0], vec_w[1]))
        h_px = float(np.hypot(vec_h[0], vec_h[1]))
        angle_px = math.degrees(math.atan2(float(vec_w[1]), float(vec_w[0]))) % 360.0
        shape = RegionShape('box', (cx, cy, w_px, h_px, angle_px))
        sky_sizes = (w_arcsec, h_arcsec, angle_sky)

    diag = _measure_shape_distortion(
        kind_norm, shape.params, lon0, lat0, sky_sizes, frame_norm, event_wcs
    )

    return (shape, diag)


def shape_physical_to_sky_params(shape, coord_sys, event_wcs):
    """Convert a physical ``RegionShape`` to numeric DS9 sky parameters in deg.

    Returns ``(sky_params_deg, diag)`` where coordinates, radii, widths,
    heights, and angles are in degrees following DS9 sky conventions.

    Args:
        shape: ``RegionShape`` instance in 1-based physical pixels.
        coord_sys: Target sky coordinate frame (``'icrs'``, ``'fk5'``, ``'fk4'``,
            ``'fk4-no-e'``, ``'galactic'``, ``'j2000'``, ``'b1950'``).
        event_wcs: Celestial ``EventWCS`` defining the pixel mapping.

    Returns:
        Tuple ``(sky_params, diag)`` where ``sky_params`` is a tuple of floats
        in degrees and ``diag`` contains distortion diagnostics and warnings.
    """

    if not isinstance(shape, RegionShape):
        raise TypeError(f'shape should be RegionShape, got {type(shape).__name__}')
    _require_celestial_wcs(event_wcs)
    frame_norm, _ = _resolve_sky_frame_spec(coord_sys)

    kind = shape.kind
    params = shape.params

    if kind == 'polygon':
        px = np.asarray(params[0::2], dtype=float)
        py = np.asarray(params[1::2], dtype=float)
        lons, lats = event_wcs.pix_to_world(px, py, frame=frame_norm)
        if not (np.all(np.isfinite(lons)) and np.all(np.isfinite(lats))):
            raise ValueError('non-finite sky coordinates from polygon projection')
        flat_sky = tuple(float(v) for pair in zip(lons, lats, strict=True) for v in pair)
        rt_x, rt_y = event_wcs.world_to_pix(lons, lats, frame=frame_norm)
        if np.all(np.isfinite(rt_x)) and np.all(np.isfinite(rt_y)):
            vert_err = float(np.max(np.hypot(rt_x - px, rt_y - py)))
        else:
            vert_err = math.inf
        curve_err, rel_area = _evaluate_polygon_curvature(lons, lats, px, py, frame_norm, event_wcs)
        diag = _make_distortion_diag(max(vert_err, curve_err), rel_area, 'polygon', frame_norm)

        return (flat_sky, diag)

    cx, cy = params[0], params[1]
    lon0_arr, lat0_arr = event_wcs.pix_to_world(cx, cy, frame=frame_norm)
    lon0 = float(lon0_arr)
    lat0 = float(lat0_arr)
    if not (math.isfinite(lon0) and math.isfinite(lat0)):
        raise ValueError(f'non-finite sky center from physical coordinates ({cx}, {cy})')

    jac_wn = _wn_jacobian(_compute_local_jacobian(event_wcs, cx, cy, frame=frame_norm))
    det_wn = float(np.linalg.det(jac_wn))
    if abs(det_wn) == 0.0 or not math.isfinite(det_wn):
        raise ValueError(f'singular local WCS Jacobian at ({cx}, {cy})')
    arcsec_per_px = math.sqrt(abs(det_wn))

    if kind == 'circle':
        r_arcsec = params[2] * arcsec_per_px
        sky_params = (lon0, lat0, r_arcsec / 3600.0)
        sky_sizes = (r_arcsec,)
    elif kind == 'annulus':
        r_in_arcsec = params[2] * arcsec_per_px
        r_out_arcsec = params[3] * arcsec_per_px
        sky_params = (lon0, lat0, r_in_arcsec / 3600.0, r_out_arcsec / 3600.0)
        sky_sizes = (r_in_arcsec, r_out_arcsec)
    elif kind == 'ellipse':
        rx_px, ry_px, angle_px = params[2], params[3], params[4]
        rx_arcsec, ry_arcsec, angle_sky = _transform_ellipse_cov(rx_px, ry_px, angle_px, jac_wn)
        sky_params = (lon0, lat0, rx_arcsec / 3600.0, ry_arcsec / 3600.0, angle_sky)
        sky_sizes = (rx_arcsec, ry_arcsec, angle_sky)
    else:
        w_px, h_px, angle_px = params[2], params[3], params[4]
        th = math.radians(angle_px)
        vec_w = jac_wn @ np.array([w_px * math.cos(th), w_px * math.sin(th)], dtype=float)
        vec_h = jac_wn @ np.array([-h_px * math.sin(th), h_px * math.cos(th)], dtype=float)
        w_arcsec = float(np.hypot(vec_w[0], vec_w[1]))
        h_arcsec = float(np.hypot(vec_h[0], vec_h[1]))
        angle_sky = math.degrees(math.atan2(float(vec_w[1]), float(vec_w[0]))) % 360.0
        sky_params = (lon0, lat0, w_arcsec / 3600.0, h_arcsec / 3600.0, angle_sky)
        sky_sizes = (w_arcsec, h_arcsec, angle_sky)

    diag = _measure_shape_distortion(kind, params, lon0, lat0, sky_sizes, frame_norm, event_wcs)

    return (sky_params, diag)
