"""DS9 region file parsing, formatting, and atomic paired file I/O."""

import contextlib
import math
import os
import re
import tempfile

from astropy import units as u
from astropy.coordinates import Angle

from ..util.tools import validate_scalar
from .geometry import SUPPORTED_SHAPES, RegionSet, RegionShape, _is_interleaved_order
from .wcs import (
    EventWCS,
    _require_celestial_wcs,
    shape_physical_to_sky_params,
    shape_sky_to_physical,
)

_PIXEL_FRAMES = frozenset({'physical', 'image'})
_UNSUPPORTED_FRAMES = frozenset({'ecliptic', 'detector', 'linear'})
_SKY_FRAMES = frozenset({'icrs', 'fk5', 'fk4', 'fk4-no-e', 'galactic', 'j2000', 'b1950'})
_ALL_FRAMES = _PIXEL_FRAMES | _SKY_FRAMES | _UNSUPPORTED_FRAMES
_EXPORT_SKY_FRAMES = frozenset({'icrs', 'fk5', 'fk4', 'fk4-no-e', 'galactic'})
_EXPORT_FRAMES = _EXPORT_SKY_FRAMES | frozenset({'physical'})
_DS9_HEADER_LINE = (
    '# Region file format: DS9 version 4.1\n'
    'global color=green dashlist=8 3 width=1 font="helvetica 10 normal roman" '
    'select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1'
)
_CLAUSE_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)$')
_METADATA_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\{[^}]*\}|"[^"]*"|\'[^\']*\'|[^\s]+)')
_SIGN_PREFIX_RE = re.compile(r'^(include|exclude)\s+', re.IGNORECASE)


def _split_ds9_comment(line):
    """Split a DS9 line into ``(code_part, comment_part)`` ignoring quoted ``#``."""

    brace_depth = 0
    paren_depth = 0
    quote_char = None
    for idx, ch in enumerate(line):
        if quote_char is not None:
            if ch == quote_char:
                quote_char = None
            continue
        if ch in ('"', "'") and brace_depth == 0 and paren_depth == 0:
            quote_char = ch
        elif ch == '{':
            brace_depth += 1
        elif ch == '}' and brace_depth > 0:
            brace_depth -= 1
        elif ch == '(' and brace_depth == 0:
            paren_depth += 1
        elif ch == ')' and brace_depth == 0:
            paren_depth = max(0, paren_depth - 1)
        elif ch == '#' and brace_depth == 0:
            return (line[:idx], line[idx + 1 :])

    return (line, '')


def _parse_ds9_metadata(comment):
    """Extract ``(label, color)`` from a DS9 inline comment string."""

    label = ''
    color = ''
    for match in _METADATA_RE.finditer(comment):
        key = match.group(1).lower()
        attr_val = match.group(2).strip()
        if len(attr_val) >= 2 and (
            (attr_val[0] == '{' and attr_val[-1] == '}')
            or (attr_val[0] == '"' and attr_val[-1] == '"')
            or (attr_val[0] == "'" and attr_val[-1] == "'")
        ):
            attr_val = attr_val[1:-1]
        if key == 'text':
            label = attr_val
        elif key == 'color':
            color = attr_val

    return (label, color)


def _parse_pixel_token(token, *, is_angle=False):
    """Parse a DS9 pixel-frame numeric token."""

    tok = token.strip()
    if not tok:
        raise ValueError('empty DS9 numeric parameter')
    if ':' in tok:
        raise ValueError(f'sexagesimal token {tok!r} is not valid in pixel coordinates')

    suffix = tok[-1].lower()
    if is_angle:
        if suffix == 'd':
            return float(tok[:-1])
        if suffix == 'r':
            return math.degrees(float(tok[:-1]))
        if suffix in ('p', 'i', '"', "'"):
            raise ValueError(f'invalid unit suffix in pixel angle token {tok!r}')

        return float(tok)

    if suffix in ('p', 'i'):
        return float(tok[:-1])
    if suffix in ('"', "'", 'd', 'r'):
        raise ValueError(f'angular unit token {tok!r} is not valid in pixel coordinates')

    return float(tok)


def _parse_sky_coord_token(token, frame, index):
    """Parse a DS9 sky coordinate token into degrees."""

    tok = token.strip()
    if not tok:
        raise ValueError('empty DS9 sky coordinate parameter')
    if tok[-1].lower() in ('p', 'i', '"', "'"):
        raise ValueError(f'invalid sky coordinate token {tok!r}')
    if tok[-1].lower() == 'r':
        return math.degrees(float(tok[:-1]))
    if tok[-1].lower() == 'd':
        return float(tok[:-1])
    if ':' in tok:
        unit = u.hourangle if (index % 2 == 0 and frame not in ('galactic', 'ecliptic')) else u.deg

        return float(Angle(tok, unit=unit).deg)
    if 'h' in tok.lower() or 'm' in tok.lower() or 's' in tok.lower():
        return float(Angle(tok).deg)

    return float(tok)


def _parse_sky_size_token(token):
    """Parse a DS9 sky size token into degrees."""

    tok = token.strip()
    if not tok:
        raise ValueError('empty DS9 sky size parameter')
    suffix = tok[-1]
    lower = suffix.lower()
    if lower in ('p', 'i'):
        raise ValueError(f'pixel unit token {tok!r} is not valid in sky coordinates')
    if suffix == '"':
        return float(tok[:-1]) / 3600.0
    if suffix == "'":
        return float(tok[:-1]) / 60.0
    if lower == 'd':
        return float(tok[:-1])
    if lower == 'r':
        return math.degrees(float(tok[:-1]))

    return float(tok)


def _parse_sky_angle_token(token):
    """Parse a DS9 sky rotation angle token into degrees."""

    tok = token.strip()
    if not tok:
        raise ValueError('empty DS9 sky angle parameter')
    suffix = tok[-1]
    lower = suffix.lower()
    if lower in ('p', 'i') or suffix in ('"', "'"):
        raise ValueError(f'invalid angle unit token {tok!r}')
    if lower == 'r':
        return math.degrees(float(tok[:-1]))
    if lower == 'd':
        return float(tok[:-1])

    return float(tok)


def _normalize_parsed_frame(raw_frame):
    """Normalize a DS9 coordinate system token."""

    norm = raw_frame.strip().lower()
    if norm == 'j2000':
        return 'fk5'
    if norm == 'b1950':
        return 'fk4'

    return norm


def _is_unsupported_shape_variant(shape_name, n_tok):
    """Return ``True`` for unsupported multi-ring shape variants."""

    if shape_name in ('ellipse', 'box') and n_tok >= 6:
        return True

    return shape_name == 'annulus' and n_tok > 4


def _parse_shape_params(shape_name, tokens, frame):
    """Parse raw DS9 parameter tokens into numeric values for ``shape_name``.

    Returns ``(is_supported_variant, values)``. Unsupported arity variants such
    as multi-annulus or ``elliptannulus`` return ``(False, ())``.
    """

    n_tok = len(tokens)
    if _is_unsupported_shape_variant(shape_name, n_tok):
        return (False, ())

    is_sky = frame in _SKY_FRAMES
    if shape_name in ('circle', 'annulus'):
        n_coords = 2
        has_angle = False
    elif shape_name in ('ellipse', 'box'):
        n_coords = 2
        has_angle = n_tok == 5
        if n_tok not in (4, 5):
            raise ValueError(f'{shape_name} expects 4 or 5 parameters, got {n_tok}')
    else:
        n_coords = n_tok
        has_angle = False

    values = []
    for idx, raw_tok in enumerate(tokens):
        if is_sky:
            if idx < n_coords:
                values.append(_parse_sky_coord_token(raw_tok, frame, idx))
            elif has_angle and idx == n_tok - 1:
                values.append(_parse_sky_angle_token(raw_tok))
            else:
                values.append(_parse_sky_size_token(raw_tok))
        else:
            is_ang = has_angle and idx == n_tok - 1
            values.append(_parse_pixel_token(raw_tok, is_angle=is_ang))

    if shape_name in ('ellipse', 'box') and n_tok == 4:
        values.append(0.0)

    return (True, tuple(values))


def parse_ds9_regions(
    text,
    *,
    event_wcs=None,
    allow_unsupported=False,
    max_shapes=None,
    max_vertices=None,
):
    """Parse DS9 region text into a ``RegionSet`` in 1-based physical pixels.

    Preserves the original parsed shape order in ``RegionSet.shapes`` without
    silently reordering interleaved include/exclude sequences.

    Args:
        text: Raw DS9 region file text.
        event_wcs: Celestial ``EventWCS`` required when parsing sky-frame shapes.
        allow_unsupported: When ``True``, skip unsupported shapes with warnings
            and set ``has_unsupported=True``; otherwise raise ``ValueError``.
        max_shapes: Optional positive cap on parsed shapes (raises if exceeded).
        max_vertices: Optional positive cap on total polygon vertices across the
            file (raises if exceeded).

    Returns:
        ``RegionSet`` containing parsed shapes in physical pixel coordinates.

    Raises:
        TypeError: If ``text`` is not ``str`` or ``event_wcs`` has wrong type.
        ValueError: On syntax errors, missing celestial WCS for sky shapes,
            unsupported shapes when ``allow_unsupported=False``, or exceeded caps.
    """

    if not isinstance(text, str):
        raise TypeError(f'text should be str, got {type(text).__name__}')
    if event_wcs is not None and not isinstance(event_wcs, EventWCS):
        raise TypeError(f'event_wcs should be EventWCS or None, got {type(event_wcs).__name__}')
    allow_skip = validate_scalar('allow_unsupported', allow_unsupported, bool)
    shape_cap = None if max_shapes is None else validate_scalar('max_shapes', max_shapes, int, ge=1)
    vertex_cap = (
        None if max_vertices is None else validate_scalar('max_vertices', max_vertices, int, ge=1)
    )

    shapes = []
    warn_list = []
    has_unsupported = False
    image_warned = False
    current_frame = 'physical'
    total_vertices = 0

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        code_part, comment_part = _split_ds9_comment(raw_line)
        stripped_code = code_part.strip()
        if not stripped_code:
            comment_clean = comment_part.strip()
            if comment_clean.lower().startswith('format:'):
                fmt_val = comment_clean[7:].strip().lower()
                if fmt_val == 'pixel':
                    current_frame = 'physical'
                elif fmt_val in ('degree', 'hhmmss', 'hms'):
                    current_frame = 'fk5'
            continue

        if re.match(r'^global(?:\s|$)', stripped_code, re.IGNORECASE):
            continue

        label, color = _parse_ds9_metadata(comment_part)

        for raw_clause in stripped_code.split(';'):
            clause = raw_clause.strip()
            if not clause:
                continue

            lower_clause = clause.lower()
            if lower_clause in _ALL_FRAMES:
                current_frame = _normalize_parsed_frame(lower_clause)
                if current_frame == 'image' and not image_warned:
                    warn_list.append(
                        'region uses image coordinates without verified LTM/LTV transform; '
                        'binning or origin offset may cause mismatch with physical EVENTS (X, Y)'
                    )
                    image_warned = True
                continue

            include = True
            if clause[0] == '+':
                clause = clause[1:].strip()
            elif clause[0] == '-':
                include = False
                clause = clause[1:].strip()
            else:
                prefix_match = _SIGN_PREFIX_RE.match(clause)
                if prefix_match:
                    include = prefix_match.group(1).lower() == 'include'
                    clause = clause[prefix_match.end() :].strip()

            match = _CLAUSE_RE.match(clause)
            if not match:
                raise ValueError(f'invalid DS9 region clause at line {lineno}: {raw_clause!r}')

            shape_name = match.group(1).lower()
            raw_params = match.group(2).strip()
            tokens = [] if not raw_params else [tok.strip() for tok in raw_params.split(',')]

            if shape_name not in SUPPORTED_SHAPES:
                if not allow_skip:
                    raise ValueError(f'unsupported DS9 shape {shape_name!r} at line {lineno}')
                has_unsupported = True
                warn_list.append(f'skipped unsupported shape {shape_name!r} at line {lineno}')
                continue

            if current_frame in _UNSUPPORTED_FRAMES:
                if not allow_skip:
                    raise ValueError(
                        f'unsupported {current_frame} coordinate frame at line {lineno}'
                    )
                has_unsupported = True
                warn_list.append(
                    f'skipped shape in unsupported {current_frame} frame at line {lineno}'
                )
                continue

            if _is_unsupported_shape_variant(shape_name, len(tokens)):
                if not allow_skip:
                    raise ValueError(f'unsupported {shape_name} parameter variant at line {lineno}')
                has_unsupported = True
                warn_list.append(f'skipped unsupported {shape_name} variant at line {lineno}')
                continue

            if shape_cap is not None and len(shapes) + 1 > shape_cap:
                raise ValueError(f'region shape count exceeds max_shapes={shape_cap}')

            if shape_name == 'polygon' and vertex_cap is not None:
                n_verts = len(tokens) // 2
                if len(tokens) % 2 != 0:
                    raise ValueError(f'polygon requires even parameter count at line {lineno}')
                total_vertices += n_verts
                if total_vertices > vertex_cap:
                    raise ValueError(f'polygon vertex count exceeds max_vertices={vertex_cap}')

            _, parsed_vals = _parse_shape_params(shape_name, tokens, current_frame)

            if current_frame in _SKY_FRAMES:
                if event_wcs is None or not event_wcs.is_celestial:
                    raise ValueError(
                        f'celestial event_wcs is required to parse {current_frame} region '
                        f'at line {lineno}'
                    )
                phys_shape, diag = shape_sky_to_physical(
                    shape_name, parsed_vals, current_frame, event_wcs
                )
                for msg in diag['warnings']:
                    warn_list.append(f'line {lineno}: {msg}')
                shape = RegionShape(
                    phys_shape.kind,
                    phys_shape.params,
                    include=include,
                    label=label,
                    color=color,
                )
            else:
                shape = RegionShape(
                    shape_name,
                    parsed_vals,
                    include=include,
                    label=label,
                    color=color,
                )

            shapes.append(shape)

    shape_tuple = tuple(shapes)

    return RegionSet(
        shapes=shape_tuple,
        coord_sys='physical',
        warnings=tuple(warn_list),
        has_interleaved_order=_is_interleaved_order(shape_tuple),
        has_unsupported=has_unsupported,
    )


def read_ds9_region_file(path, *, event_wcs=None, allow_unsupported=False):
    """Read and parse a DS9 ``.reg`` file into a physical ``RegionSet``.

    Args:
        path: Path to the DS9 region file.
        event_wcs: Celestial ``EventWCS`` required for sky-frame regions.
        allow_unsupported: When ``True``, skip unsupported shapes with warnings.

    Returns:
        Parsed ``RegionSet`` in 1-based physical pixel coordinates.
    """

    with open(path, encoding='utf-8') as handle:
        text = handle.read()

    return parse_ds9_regions(text, event_wcs=event_wcs, allow_unsupported=allow_unsupported)


def _format_metadata_suffix(label, color):
    """Format DS9 inline comment metadata for optional ``label`` and ``color``."""

    parts = []
    if label:
        clean = label.replace('\r', ' ').replace('\n', ' ')
        if '{' not in clean and '}' not in clean:
            parts.append(f'text={{{clean}}}')
        else:
            escaped = clean.replace('"', "'")
            parts.append(f'text="{escaped}"')
    if color:
        clean_color = color.replace('\r', ' ').replace('\n', ' ').strip()
        if clean_color:
            parts.append(f'color={clean_color}')

    if not parts:
        return ''

    return ' # ' + ' '.join(parts)


def _format_sky_clause(kind, sky_params_deg, *, include=True, label='', color=''):
    """Format a DS9 sky-coordinate clause using degrees and arcsecond sizes."""

    prefix = '' if include else '-'
    if kind == 'circle':
        lon, lat, r_deg = sky_params_deg
        body = f'circle({lon:.8f},{lat:.8f},{r_deg * 3600.0:.6f}")'
    elif kind == 'annulus':
        lon, lat, r_in_deg, r_out_deg = sky_params_deg
        body = f'annulus({lon:.8f},{lat:.8f},{r_in_deg * 3600.0:.6f}",{r_out_deg * 3600.0:.6f}")'
    elif kind == 'ellipse':
        lon, lat, rx_deg, ry_deg, angle_deg = sky_params_deg
        body = (
            f'ellipse({lon:.8f},{lat:.8f},{rx_deg * 3600.0:.6f}",'
            f'{ry_deg * 3600.0:.6f}",{angle_deg:.6f})'
        )
    elif kind == 'box':
        lon, lat, w_deg, h_deg, angle_deg = sky_params_deg
        body = (
            f'box({lon:.8f},{lat:.8f},{w_deg * 3600.0:.6f}",{h_deg * 3600.0:.6f}",{angle_deg:.6f})'
        )
    else:
        coords = ','.join(f'{param:.8f}' for param in sky_params_deg)
        body = f'polygon({coords})'

    return f'{prefix}{body}{_format_metadata_suffix(label, color)}'


def _format_physical_clause(shape):
    """Format a DS9 physical-pixel clause for a ``RegionShape``."""

    prefix = '' if shape.include else '-'
    coords = ','.join(f'{param:.6f}' for param in shape.params)

    return f'{prefix}{shape.kind}({coords}){_format_metadata_suffix(shape.label, shape.color)}'


def shape_physical_to_sky(shape, coord_sys, event_wcs):
    """Convert a physical ``RegionShape`` to a DS9 sky clause and diagnostics.

    Rotation angles in the emitted DS9 clause are measured counter-clockwise
    from West (``-east``) toward North (``+north``) in ``coord_sys``, matching
    ``shape_sky_to_physical``.

    Args:
        shape: ``RegionShape`` instance in 1-based physical pixels.
        coord_sys: Target sky coordinate frame (``'icrs'``, ``'fk5'``, ``'fk4'``,
            ``'fk4-no-e'``, ``'galactic'``, ``'j2000'``, ``'b1950'``).
        event_wcs: Celestial ``EventWCS`` defining the pixel mapping.

    Returns:
        Tuple ``(clause, diag)`` where ``clause`` is the DS9 shape text and
        ``diag`` contains ``'max_pix_err'``, ``'rel_area_err'``, and
        ``'warnings'``.

    Raises:
        TypeError: If ``shape`` is not a ``RegionShape`` or ``event_wcs`` is not
            an ``EventWCS``.
        ValueError: If ``coord_sys`` or the local WCS Jacobian is invalid.
    """

    sky_params, diag = shape_physical_to_sky_params(shape, coord_sys, event_wcs)
    clause = _format_sky_clause(
        shape.kind, sky_params, include=shape.include, label=shape.label, color=shape.color
    )

    return (clause, diag)


def format_ds9_regions(
    region_set, *, coord_sys='physical', event_wcs=None, allow_canonicalize=False
):
    """Serialize a ``RegionSet`` to DS9 version 4.1 text in canonical order.

    Writes inclusion shapes before exclusion shapes. Rejects empty sets,
    pure-exclusion sets, sets with skipped unsupported shapes, and unconfirmed
    interleaved include/exclude sets unless ``allow_canonicalize=True``.

    Args:
        region_set: ``RegionSet`` to serialize.
        coord_sys: Output frame (``'physical'``, ``'icrs'``, ``'fk5'``,
            ``'fk4'``, ``'fk4-no-e'``, ``'galactic'``, ``'j2000'``, ``'b1950'``).
        event_wcs: Celestial ``EventWCS`` required for non-physical output.
        allow_canonicalize: When ``True``, allow reordering an interleaved
            ``RegionSet`` into includes-first canonical order on export.

    Returns:
        Tuple ``(text, warnings)`` where ``text`` ends with a newline and
        ``warnings`` lists any WCS distortion warnings emitted during export.

    Raises:
        TypeError: If ``region_set`` is not a ``RegionSet``.
        ValueError: If ``region_set`` has no inclusion shapes, has unsupported
            or unconfirmed interleaved shapes, ``coord_sys`` is unsupported, or
            a celestial ``event_wcs`` is missing for sky export.
    """

    if not isinstance(region_set, RegionSet):
        raise TypeError(f'region_set should be RegionSet, got {type(region_set).__name__}')
    allow_canon = validate_scalar('allow_canonicalize', allow_canonicalize, bool)
    if region_set.has_unsupported:
        raise ValueError(
            'cannot export region set with skipped unsupported shapes (has_unsupported=True)'
        )
    if (
        region_set.has_interleaved_order or _is_interleaved_order(region_set.shapes)
    ) and not allow_canon:
        raise ValueError(
            'region set uses interleaved include/exclude order; pass '
            'allow_canonicalize=True or canonicalize before exporting'
        )
    if not region_set.includes:
        raise ValueError('cannot export region set with no inclusion shapes')
    if not isinstance(coord_sys, str) or not coord_sys.strip():
        raise ValueError(f'coord_sys must be a non-empty str, got {coord_sys!r}')

    target_sys = _normalize_parsed_frame(coord_sys)
    if target_sys not in _EXPORT_FRAMES:
        raise ValueError(f'unsupported export coord_sys {coord_sys!r}')

    if target_sys != 'physical':
        _require_celestial_wcs(event_wcs)

    lines = [_DS9_HEADER_LINE, target_sys]
    export_warnings = []

    for shape in region_set.canonical_shapes:
        if target_sys == 'physical':
            lines.append(_format_physical_clause(shape))
        else:
            clause, diag = shape_physical_to_sky(shape, target_sys, event_wcs)
            lines.append(clause)
            export_warnings.extend(diag['warnings'])

    return ('\n'.join(lines) + '\n', export_warnings)


def _stage_temp_text(target_path, content):
    """Write UTF-8 text to a flushed, synced temp file in ``target_path``'s dir."""

    parent = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.heapy_reg_', suffix='.tmp', dir=parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise

    return tmp_path


def _stage_backup_file(target_path):
    """Copy existing bytes of ``target_path`` to a synced temp backup, or ``None``."""

    if not os.path.exists(target_path):
        return None

    parent = os.path.dirname(os.path.abspath(target_path))
    with open(target_path, 'rb') as src_handle:
        raw_bytes = src_handle.read()
    fd, bak_path = tempfile.mkstemp(prefix='.heapy_bak_', suffix='.tmp', dir=parent)
    try:
        with os.fdopen(fd, 'wb') as bak_handle:
            bak_handle.write(raw_bytes)
            bak_handle.flush()
            os.fsync(bak_handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(bak_path)
        raise

    return bak_path


def _remove_if_exists(path):
    """Delete ``path`` when non-``None`` and present, ignoring missing files."""

    if path is None:
        return
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def write_ds9_region_file(
    path, region_set, *, coord_sys='physical', event_wcs=None, allow_canonicalize=False
):
    """Atomically write a ``RegionSet`` to a DS9 ``.reg`` file.

    Args:
        path: Destination file path.
        region_set: ``RegionSet`` to export.
        coord_sys: Output DS9 coordinate system.
        event_wcs: Celestial ``EventWCS`` required for sky-coordinate export.
        allow_canonicalize: When ``True``, allow reordering an interleaved
            ``RegionSet`` into includes-first canonical order on export.

    Returns:
        List of any WCS distortion warning strings emitted during export.
    """

    text, export_warnings = format_ds9_regions(
        region_set,
        coord_sys=coord_sys,
        event_wcs=event_wcs,
        allow_canonicalize=allow_canonicalize,
    )
    tmp_path = _stage_temp_text(path, text)
    try:
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        _remove_if_exists(tmp_path)

    return export_warnings


def write_region_pair(
    src_path,
    src_set,
    bkg_path,
    bkg_set,
    *,
    coord_sys='physical',
    event_wcs=None,
    allow_canonicalize=False,
):
    """Atomically write paired source and background DS9 ``.reg`` files.

    Formats and stages both candidate files before replacing either target. If
    replacing ``bkg_path`` fails after ``src_path`` has been replaced, restores
    ``src_path`` from its backup (or removes it if it did not previously exist)
    before re-raising.

    Args:
        src_path: Destination path for the source region file.
        src_set: Source ``RegionSet`` to export.
        bkg_path: Destination path for the background region file.
        bkg_set: Background ``RegionSet`` to export.
        coord_sys: Output DS9 coordinate system.
        event_wcs: Celestial ``EventWCS`` required for sky-coordinate export.
        allow_canonicalize: When ``True``, allow reordering interleaved
            ``RegionSet`` inputs into includes-first canonical order on export.

    Returns:
        Combined list of export distortion warning strings.

    Raises:
        ValueError: If ``src_path`` and ``bkg_path`` resolve to the same path
            or either region set fails export validation.
    """

    if os.path.realpath(src_path) == os.path.realpath(bkg_path):
        raise ValueError(f'src_path and bkg_path must differ: {src_path!r}')

    src_text, src_warnings = format_ds9_regions(
        src_set,
        coord_sys=coord_sys,
        event_wcs=event_wcs,
        allow_canonicalize=allow_canonicalize,
    )
    bkg_text, bkg_warnings = format_ds9_regions(
        bkg_set,
        coord_sys=coord_sys,
        event_wcs=event_wcs,
        allow_canonicalize=allow_canonicalize,
    )

    src_tmp = None
    bkg_tmp = None
    src_bak = None
    src_replaced = False
    try:
        src_tmp = _stage_temp_text(src_path, src_text)
        bkg_tmp = _stage_temp_text(bkg_path, bkg_text)
        src_bak = _stage_backup_file(src_path)

        os.replace(src_tmp, src_path)
        src_tmp = None
        src_replaced = True

        os.replace(bkg_tmp, bkg_path)
        bkg_tmp = None
    except BaseException:
        if src_replaced:
            if src_bak is not None:
                os.replace(src_bak, src_path)
                src_bak = None
            else:
                _remove_if_exists(src_path)
        raise
    finally:
        _remove_if_exists(src_tmp)
        _remove_if_exists(bkg_tmp)
        _remove_if_exists(src_bak)

    return src_warnings + bkg_warnings
