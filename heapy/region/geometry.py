"""Region shape models, CFITSIO-exact boundary masking, and area estimation."""

from dataclasses import dataclass
import math

from matplotlib.path import Path
import numpy as np

from ..util.tools import validate_scalar

SUPPORTED_SHAPES = ('circle', 'annulus', 'ellipse', 'box', 'polygon')
_DEFAULT_TOL = 1e-9
_AREA_ROW_CHUNK = 128


def _validate_shape_params(kind, params):
    """Validate and normalize numeric parameters for a supported region shape."""

    if isinstance(params, np.ndarray):
        if params.ndim != 1:
            raise ValueError(f'params must be a 1-D sequence, got shape {params.shape}')
        raw_items = params.tolist()
    elif isinstance(params, (tuple, list)):
        raw_items = params
    else:
        raise ValueError(f'params must be a tuple, list, or 1-D array, got {type(params).__name__}')

    values = tuple(
        validate_scalar(f'params[{idx}]', item, float) for idx, item in enumerate(raw_items)
    )

    if kind == 'circle':
        if len(values) != 3:
            raise ValueError(f'circle requires 3 params (x, y, r), got {len(values)}')
        if values[2] <= 0.0:
            raise ValueError(f'circle radius must be > 0, got {values[2]}')
    elif kind == 'annulus':
        if len(values) != 4:
            raise ValueError(f'annulus requires 4 params (x, y, r_in, r_out), got {len(values)}')
        if values[2] <= 0.0 or values[2] >= values[3]:
            raise ValueError(f'annulus requires 0 < r_in < r_out, got {values[2]}, {values[3]}')
    elif kind == 'ellipse':
        if len(values) != 5:
            raise ValueError(f'ellipse requires 5 params (x, y, rx, ry, angle), got {len(values)}')
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f'ellipse semi-axes must be > 0, got {values[2]}, {values[3]}')
    elif kind == 'box':
        if len(values) != 5:
            raise ValueError(f'box requires 5 params (x, y, w, h, angle), got {len(values)}')
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f'box width and height must be > 0, got {values[2]}, {values[3]}')
    elif kind == 'polygon' and (len(values) < 6 or len(values) % 2 != 0):
        raise ValueError(f'polygon requires an even number of params >= 6, got {len(values)}')

    return values


@dataclass(frozen=True)
class RegionShape:
    """Validated immutable representation of one DS9 region shape.

    Coordinates and radii are stored in 1-based DS9 ``physical`` pixels, and
    rotation angles for ``ellipse`` and ``box`` are counter-clockwise in
    degrees from the ``+X`` axis.
    """

    _ALLOWED_KEYS = frozenset({'kind', 'params', 'include', 'label', 'color'})

    kind: str
    params: tuple[float, ...]
    include: bool = True
    label: str = ''
    color: str = ''

    def __post_init__(self):

        if not isinstance(self.kind, str):
            raise ValueError(f'shape kind must be str, got {type(self.kind).__name__}')
        kind_norm = self.kind.lower()
        if kind_norm not in SUPPORTED_SHAPES:
            raise ValueError(
                f'unsupported shape kind {self.kind!r}; expected one of {SUPPORTED_SHAPES}'
            )

        norm_params = _validate_shape_params(kind_norm, self.params)
        norm_include = validate_scalar('include', self.include, bool)
        if not isinstance(self.label, str):
            raise ValueError(f'label must be str, got {type(self.label).__name__}')
        if not isinstance(self.color, str):
            raise ValueError(f'color must be str, got {type(self.color).__name__}')

        object.__setattr__(self, 'kind', kind_norm)
        object.__setattr__(self, 'params', norm_params)
        object.__setattr__(self, 'include', norm_include)

    def to_dict(self):
        """Return a JSON-serializable copy of this shape."""

        return {
            'kind': self.kind,
            'params': list(self.params),
            'include': self.include,
            'label': self.label,
            'color': self.color,
        }

    @classmethod
    def from_dict(cls, data):
        """Construct a ``RegionShape`` from a dictionary payload.

        Args:
            data: Dictionary containing ``kind``, ``params``, and optional
                ``include``, ``label``, and ``color`` keys.

        Returns:
            Validated ``RegionShape`` instance.

        Raises:
            ValueError: If ``data`` is not a dict, misses required keys, has
                unknown keys, or fails shape validation.
        """

        if not isinstance(data, dict):
            raise ValueError(f'shape dict must be dict, got {type(data).__name__}')
        unknown = set(data) - cls._ALLOWED_KEYS
        if unknown:
            raise ValueError(f'unknown shape keys: {sorted(unknown)}')
        if 'kind' not in data or 'params' not in data:
            raise ValueError("shape dict must contain 'kind' and 'params'")

        return cls(
            kind=data['kind'],
            params=data['params'],
            include=data.get('include', True),
            label=data.get('label', ''),
            color=data.get('color', ''),
        )


@dataclass(frozen=True)
class RegionSet:
    """Validated immutable collection of DS9 region shapes and metadata."""

    _ALLOWED_KEYS = frozenset(
        {'shapes', 'coord_sys', 'warnings', 'has_interleaved_order', 'has_unsupported'}
    )

    shapes: tuple[RegionShape, ...]
    coord_sys: str = 'physical'
    warnings: tuple[str, ...] = ()
    has_interleaved_order: bool = False
    has_unsupported: bool = False

    def __post_init__(self):

        if not isinstance(self.shapes, (tuple, list)):
            raise ValueError(f'shapes must be a tuple or list, got {type(self.shapes).__name__}')
        norm_shapes = tuple(self.shapes)
        for idx, shape in enumerate(norm_shapes):
            if not isinstance(shape, RegionShape):
                raise ValueError(f'shapes[{idx}] must be RegionShape, got {type(shape).__name__}')

        if not isinstance(self.coord_sys, str) or not self.coord_sys.strip():
            raise ValueError(f'coord_sys must be a non-empty str, got {self.coord_sys!r}')
        norm_coord_sys = self.coord_sys.strip().lower()

        if not isinstance(self.warnings, (tuple, list)):
            raise ValueError(
                f'warnings must be a tuple or list, got {type(self.warnings).__name__}'
            )
        norm_warnings = tuple(self.warnings)
        for idx, msg in enumerate(norm_warnings):
            if not isinstance(msg, str):
                raise ValueError(f'warnings[{idx}] must be str, got {type(msg).__name__}')

        norm_interleaved = validate_scalar(
            'has_interleaved_order', self.has_interleaved_order, bool
        )
        norm_unsupported = validate_scalar('has_unsupported', self.has_unsupported, bool)

        object.__setattr__(self, 'shapes', norm_shapes)
        object.__setattr__(self, 'coord_sys', norm_coord_sys)
        object.__setattr__(self, 'warnings', norm_warnings)
        object.__setattr__(self, 'has_interleaved_order', norm_interleaved)
        object.__setattr__(self, 'has_unsupported', norm_unsupported)

    @property
    def includes(self):
        """Return inclusion shapes in their original order."""

        return tuple(shape for shape in self.shapes if shape.include)

    @property
    def excludes(self):
        """Return exclusion shapes in their original order."""

        return tuple(shape for shape in self.shapes if not shape.include)

    @property
    def is_pure_exclusion(self):
        """Return ``True`` when the set is non-empty and has only exclusions."""

        return bool(self.shapes) and not any(shape.include for shape in self.shapes)

    @property
    def has_leading_exclude(self):
        """Return ``True`` when the first shape is an exclusion."""

        return bool(self.shapes) and not self.shapes[0].include

    @property
    def canonical_shapes(self):
        """Return all inclusion shapes followed by all exclusion shapes."""

        return self.includes + self.excludes

    def to_dict(self):
        """Return a JSON-serializable copy of this region set."""

        return {
            'shapes': [shape.to_dict() for shape in self.shapes],
            'coord_sys': self.coord_sys,
            'warnings': list(self.warnings),
            'has_interleaved_order': self.has_interleaved_order,
            'has_unsupported': self.has_unsupported,
        }

    @classmethod
    def from_dict(cls, data):
        """Construct a ``RegionSet`` from a dictionary payload.

        Args:
            data: Dictionary containing ``shapes`` and optional region-set
                metadata keys.

        Returns:
            Validated ``RegionSet`` instance.

        Raises:
            ValueError: If ``data`` is not a dict, misses ``shapes``, has
                unknown keys, or fails validation.
        """

        if not isinstance(data, dict):
            raise ValueError(f'region set dict must be dict, got {type(data).__name__}')
        unknown = set(data) - cls._ALLOWED_KEYS
        if unknown:
            raise ValueError(f'unknown region set keys: {sorted(unknown)}')
        if 'shapes' not in data:
            raise ValueError("region set dict must contain 'shapes'")
        raw_shapes = data['shapes']
        if not isinstance(raw_shapes, (list, tuple)):
            raise ValueError(f'shapes must be a list or tuple, got {type(raw_shapes).__name__}')
        raw_warnings = data.get('warnings', ())
        if not isinstance(raw_warnings, (list, tuple)):
            raise ValueError(f'warnings must be a list or tuple, got {type(raw_warnings).__name__}')

        return cls(
            shapes=tuple(RegionShape.from_dict(item) for item in raw_shapes),
            coord_sys=data.get('coord_sys', 'physical'),
            warnings=tuple(raw_warnings),
            has_interleaved_order=data.get('has_interleaved_order', False),
            has_unsupported=data.get('has_unsupported', False),
        )


def _to_float_array_pair(x, y):
    """Convert coordinate arrays to float64 ndarrays and verify matching shapes."""

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f'x and y shapes must match, got {x_arr.shape} and {y_arr.shape}')

    return x_arr, y_arr


def _compute_shape_bbox(shape):
    """Return tight axis-aligned ``(xmin, xmax, ymin, ymax)`` bounds for a shape."""

    kind = shape.kind
    params = shape.params

    if kind == 'circle':
        cx, cy, radius = params
        return (cx - radius, cx + radius, cy - radius, cy + radius)
    if kind == 'annulus':
        cx, cy, _, r_out = params
        return (cx - r_out, cx + r_out, cy - r_out, cy + r_out)
    if kind == 'ellipse':
        cx, cy, rx, ry, angle_deg = params
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        hx = math.hypot(rx * cos_t, ry * sin_t)
        hy = math.hypot(rx * sin_t, ry * cos_t)
        return (cx - hx, cx + hx, cy - hy, cy + hy)
    if kind == 'box':
        cx, cy, width, height, angle_deg = params
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        hx = 0.5 * (abs(width * cos_t) + abs(height * sin_t))
        hy = 0.5 * (abs(width * sin_t) + abs(height * cos_t))
        return (cx - hx, cx + hx, cy - hy, cy + hy)

    xs = params[0::2]
    ys = params[1::2]

    return (min(xs), max(xs), min(ys), max(ys))


def _compute_padded_shape_bbox(shape, tol_val):
    """Return shape AABB expanded for boundary tolerance and float rounding."""

    xmin, xmax, ymin, ymax = _compute_shape_bbox(shape)
    kind = shape.kind
    params = shape.params

    if kind == 'ellipse':
        pad = tol_val * max(params[2], params[3])
    elif kind == 'box':
        theta = math.radians(params[4])
        pad = tol_val * (abs(math.cos(theta)) + abs(math.sin(theta)))
    elif kind == 'polygon':
        pad = math.sqrt(2.0) * tol_val
    else:
        pad = tol_val

    coord_scale = max(1.0, abs(xmin), abs(xmax), abs(ymin), abs(ymax), xmax - xmin, ymax - ymin)
    ulp_pad = 1e-12 * coord_scale
    total_pad = pad + ulp_pad

    return (xmin - total_pad, xmax + total_pad, ymin - total_pad, ymax + total_pad)


def _evaluate_polygon_on_edge(verts, x, y, tol):
    """Return boolean mask of points lying on any polygon edge or vertex."""

    on_edge = np.zeros(x.shape, dtype=bool)
    n_verts = verts.shape[0]

    for idx in range(n_verts):
        rem = np.flatnonzero(~on_edge)
        if rem.size == 0:
            break

        ax, ay = verts[idx]
        bx, by = verts[(idx + 1) % n_verts]
        ab_x = bx - ax
        ab_y = by - ay
        ab_len = math.hypot(ab_x, ab_y)
        ap_x = x[rem] - ax
        ap_y = y[rem] - ay

        if ab_len == 0.0:
            hit = np.hypot(ap_x, ap_y) <= tol
        else:
            cross = np.abs(ap_x * ab_y - ap_y * ab_x)
            dot = ap_x * ab_x + ap_y * ab_y
            ab_len2 = ab_x * ab_x + ab_y * ab_y
            margin = tol * ab_len
            hit = (cross <= margin) & (dot >= -margin) & (dot <= ab_len2 + margin)

        if np.any(hit):
            on_edge[rem[hit]] = True

    return on_edge


def evaluate_shape_mask(shape, x, y, *, tol=_DEFAULT_TOL):
    """Evaluate a single ``RegionShape`` mask with explicit boundary inclusion.

    Args:
        shape: ``RegionShape`` instance to evaluate.
        x: Array-like X coordinates in the shape's coordinate frame.
        y: Array-like Y coordinates matching ``x`` in shape.
        tol: Non-negative boundary inclusion tolerance (pixel units for
            ``circle``, ``annulus``, ``box``, and ``polygon``; normalized
            radius units for ``ellipse``).

    Returns:
        Boolean ``numpy.ndarray`` matching the shape of ``x``. Points with
        non-finite coordinates always evaluate to ``False``.

    Raises:
        TypeError: If ``shape`` is not a ``RegionShape``.
        ValueError: If coordinate shapes mismatch or ``tol`` is invalid.
    """

    if not isinstance(shape, RegionShape):
        raise TypeError(f'shape should be RegionShape, got {type(shape).__name__}')
    tol_val = validate_scalar('tol', tol, float, ge=0.0)
    x_arr, y_arr = _to_float_array_pair(x, y)

    out = np.zeros(x_arr.shape, dtype=bool)
    if x_arr.size == 0:
        return out

    x_flat = x_arr.ravel()
    y_flat = y_arr.ravel()
    out_flat = out.ravel()

    xmin, xmax, ymin, ymax = _compute_padded_shape_bbox(shape, tol_val)

    cand_mask = (
        np.isfinite(x_flat)
        & np.isfinite(y_flat)
        & (x_flat >= xmin)
        & (x_flat <= xmax)
        & (y_flat >= ymin)
        & (y_flat <= ymax)
    )
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return out

    cx_pts = x_flat[cand_idx]
    cy_pts = y_flat[cand_idx]
    kind = shape.kind
    params = shape.params

    if kind == 'circle':
        x0, y0, radius = params
        dx = cx_pts - x0
        dy = cy_pts - y0
        if tol_val == 0.0:
            inside = dx * dx + dy * dy <= radius * radius
        else:
            inside = np.hypot(dx, dy) <= radius + tol_val
        out_flat[cand_idx[inside]] = True
    elif kind == 'annulus':
        x0, y0, r_in, r_out = params
        dx = cx_pts - x0
        dy = cy_pts - y0
        if tol_val == 0.0:
            dist2 = dx * dx + dy * dy
            inside = (dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)
        else:
            dist = np.hypot(dx, dy)
            r_low = max(0.0, r_in - tol_val)
            inside = (dist >= r_low) & (dist <= r_out + tol_val)
        out_flat[cand_idx[inside]] = True
    elif kind == 'ellipse':
        x0, y0, rx, ry, angle_deg = params
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        dx = cx_pts - x0
        dy = cy_pts - y0
        local_x = dx * cos_t + dy * sin_t
        local_y = -dx * sin_t + dy * cos_t
        if tol_val == 0.0:
            inside = (local_x / rx) ** 2 + (local_y / ry) ** 2 <= 1.0
        else:
            inside = np.hypot(local_x / rx, local_y / ry) <= 1.0 + tol_val
        out_flat[cand_idx[inside]] = True
    elif kind == 'box':
        x0, y0, width, height, angle_deg = params
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        dx = cx_pts - x0
        dy = cy_pts - y0
        local_x = dx * cos_t + dy * sin_t
        local_y = -dx * sin_t + dy * cos_t
        inside = (np.abs(local_x) <= 0.5 * width + tol_val) & (
            np.abs(local_y) <= 0.5 * height + tol_val
        )
        out_flat[cand_idx[inside]] = True
    else:
        verts = np.asarray(params, dtype=float).reshape(-1, 2)
        # check explicit edge/vertex inclusion before matplotlib Path to match CFITSIO Pt_in_Poly
        on_edge = _evaluate_polygon_on_edge(verts, cx_pts, cy_pts, tol_val)
        if np.any(on_edge):
            out_flat[cand_idx[on_edge]] = True
        rem_idx = cand_idx[~on_edge]
        if rem_idx.size > 0:
            pts = np.column_stack((x_flat[rem_idx], y_flat[rem_idx]))
            inside = Path(verts).contains_points(pts)
            out_flat[rem_idx[inside]] = True

    return out


def _validate_extra_excludes(extra_excludes):
    """Ensure ``extra_excludes`` is ``None`` or contains only exclusion shapes."""

    if extra_excludes is None:
        return
    if not isinstance(extra_excludes, RegionSet):
        raise TypeError(
            f'extra_excludes should be RegionSet or None, got {type(extra_excludes).__name__}'
        )
    if extra_excludes.includes:
        raise ValueError('extra_excludes must contain only exclusion shapes')


def evaluate_region_mask(
    region_set,
    x,
    y,
    *,
    extra_excludes=None,
    extra_exclude_mask=None,
):
    """Evaluate canonical ``(union includes) \\ (union excludes)`` mask.

    Pure-exclusion and empty region sets return all-``False``. Exclusion shapes
    and ``extra_excludes`` are evaluated only on candidate points accepted by
    at least one inclusion shape.

    Args:
        region_set: Primary ``RegionSet`` to evaluate.
        x: Array-like X coordinates.
        y: Array-like Y coordinates matching ``x`` in shape.
        extra_excludes: Optional pure-exclusion ``RegionSet`` (for example,
            WXT ``arm.reg``) applied on top of ``region_set.excludes``.
        extra_exclude_mask: Optional precomputed boolean mask matching ``x``;
            ``True`` entries are excluded.

    Returns:
        Boolean ``numpy.ndarray`` matching the shape of ``x``.

    Raises:
        TypeError: If ``region_set`` or ``extra_excludes`` has an invalid type.
        ValueError: If coordinate shapes mismatch, ``extra_excludes`` contains
            inclusion shapes, or ``extra_exclude_mask`` has invalid dtype/shape.
    """

    if not isinstance(region_set, RegionSet):
        raise TypeError(f'region_set should be RegionSet, got {type(region_set).__name__}')
    _validate_extra_excludes(extra_excludes)
    x_arr, y_arr = _to_float_array_pair(x, y)

    mask_arr = None
    if extra_exclude_mask is not None:
        mask_arr = np.asarray(extra_exclude_mask)
        if mask_arr.dtype != np.bool_:
            raise ValueError(f'extra_exclude_mask must have bool dtype, got {mask_arr.dtype}')
        if mask_arr.shape != x_arr.shape:
            raise ValueError(
                f'extra_exclude_mask shape must match x, got {mask_arr.shape} and {x_arr.shape}'
            )

    out = np.zeros(x_arr.shape, dtype=bool)
    includes = region_set.includes
    if x_arr.size == 0 or not includes:
        return out

    x_flat = x_arr.ravel()
    y_flat = y_arr.ravel()
    use_sequential = region_set.has_interleaved_order

    if use_sequential:
        # CFITSIO starts a leading-exclusion region from the full plane (complement)
        if region_set.has_leading_exclude:
            included = np.ones(x_flat.size, dtype=bool)
        else:
            included = np.zeros(x_flat.size, dtype=bool)

        for shape in region_set.shapes:
            if shape.include:
                rem_idx = np.flatnonzero(~included)
                if rem_idx.size == 0:
                    continue
                hit = evaluate_shape_mask(shape, x_flat[rem_idx], y_flat[rem_idx])
                if np.any(hit):
                    included[rem_idx[hit]] = True
            else:
                active_idx = np.flatnonzero(included)
                if active_idx.size == 0:
                    continue
                exc = evaluate_shape_mask(shape, x_flat[active_idx], y_flat[active_idx])
                if np.any(exc):
                    included[active_idx[exc]] = False

        cand_idx = np.flatnonzero(included)
        if cand_idx.size == 0:
            return out

        if mask_arr is not None:
            cand_idx = cand_idx[~mask_arr.ravel()[cand_idx]]
            if cand_idx.size == 0:
                return out

        if extra_excludes is not None:
            for shape in extra_excludes.excludes:
                exc = evaluate_shape_mask(shape, x_flat[cand_idx], y_flat[cand_idx])
                cand_idx = cand_idx[~exc]
                if cand_idx.size == 0:
                    return out

        out.ravel()[cand_idx] = True

        return out

    included = np.zeros(x_flat.size, dtype=bool)
    for shape in includes:
        rem_idx = np.flatnonzero(~included)
        if rem_idx.size == 0:
            break
        hit = evaluate_shape_mask(shape, x_flat[rem_idx], y_flat[rem_idx])
        if np.any(hit):
            included[rem_idx[hit]] = True

    cand_idx = np.flatnonzero(included)
    if cand_idx.size == 0:
        return out

    if mask_arr is not None:
        cand_idx = cand_idx[~mask_arr.ravel()[cand_idx]]
        if cand_idx.size == 0:
            return out

    all_excludes = region_set.excludes
    if extra_excludes is not None:
        all_excludes = all_excludes + extra_excludes.excludes

    for shape in all_excludes:
        exc = evaluate_shape_mask(shape, x_flat[cand_idx], y_flat[cand_idx])
        cand_idx = cand_idx[~exc]
        if cand_idx.size == 0:
            return out

    out.ravel()[cand_idx] = True

    return out


def _calc_polygon_area(xs, ys):
    """Compute polygon area via origin-shifted shoelace formula."""

    # shift origin to first vertex to reduce cancellation at large pixel coordinates
    dx = xs - xs[0]
    dy = ys - ys[0]

    return 0.5 * abs(float(np.sum(dx * np.roll(dy, -1) - np.roll(dx, -1) * dy)))


def _compute_shape_area(shape):
    """Return exact analytic area of a single ``RegionShape`` in square pixels."""

    kind = shape.kind
    params = shape.params

    if kind == 'circle':
        return math.pi * params[2] * params[2]
    if kind == 'annulus':
        return math.pi * (params[3] * params[3] - params[2] * params[2])
    if kind == 'ellipse':
        return math.pi * params[2] * params[3]
    if kind == 'box':
        return params[2] * params[3]

    verts = np.asarray(params, dtype=float).reshape(-1, 2)

    return _calc_polygon_area(verts[:, 0], verts[:, 1])


def _sample_region_area(region_set, extra_excludes, bbox, grid_n):
    """Estimate region area on ``grid_n`` by ``grid_n`` cell centers of ``bbox``."""

    xmin, xmax, ymin, ymax = bbox
    dx = (xmax - xmin) / grid_n
    dy = (ymax - ymin) / grid_n
    cell_area = dx * dy

    xs = xmin + (np.arange(grid_n, dtype=float) + 0.5) * dx
    ys = ymin + (np.arange(grid_n, dtype=float) + 0.5) * dy

    hit_count = 0
    for row_start in range(0, grid_n, _AREA_ROW_CHUNK):
        row_stop = min(row_start + _AREA_ROW_CHUNK, grid_n)
        xx, yy = np.meshgrid(xs, ys[row_start:row_stop])
        hit_count += int(
            np.count_nonzero(
                evaluate_region_mask(region_set, xx, yy, extra_excludes=extra_excludes)
            )
        )

    return hit_count * cell_area


def _has_bbox_overlap(box_a, box_b):
    """Return ``True`` when two ``(xmin, xmax, ymin, ymax)`` boxes intersect."""

    return (
        box_a[1] >= box_b[0]
        and box_b[1] >= box_a[0]
        and box_a[3] >= box_b[2]
        and box_b[3] >= box_a[2]
    )


def _group_overlapping_indices(bboxes):
    """Partition shape indices into connected components by bbox overlap."""

    visited = [False] * len(bboxes)
    components = []

    for start in range(len(bboxes)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        group = []
        while stack:
            idx = stack.pop()
            group.append(idx)
            cur_box = bboxes[idx]
            for other in range(len(bboxes)):
                if not visited[other] and _has_bbox_overlap(cur_box, bboxes[other]):
                    visited[other] = True
                    stack.append(other)
        group.sort()
        components.append(group)

    return components


def _estimate_component_area(
    comp_set, comp_bbox, n_coarse, n_limit, rtol_val, *, extra_excludes=None
):
    """Adaptively sample one connected include component until convergence."""

    area_coarse = _sample_region_area(comp_set, extra_excludes, comp_bbox, n_coarse)
    if n_coarse == n_limit:
        return (float(area_coarse), False)

    while True:
        n_fine = min(n_coarse * 2, n_limit)
        area_fine = _sample_region_area(comp_set, extra_excludes, comp_bbox, n_fine)

        if area_fine > 0.0 and abs(area_fine - area_coarse) / area_fine <= rtol_val:
            return (float(area_fine), True)
        if n_fine >= n_limit:
            if area_coarse == 0.0 and area_fine == 0.0:
                return (0.0, True)

            return (float(area_fine), False)

        n_coarse = n_fine
        area_coarse = area_fine


def _is_interleaved_order(shapes):
    """Return ``True`` when mixed include/exclude shapes are not includes-first."""

    seen_exclude = False
    for shape in shapes:
        if not shape.include:
            seen_exclude = True
        elif seen_exclude:
            return True

    return False


def estimate_region_area(
    region_set,
    *,
    extra_excludes=None,
    grid_n=256,
    max_grid_n=1024,
    rtol=0.01,
):
    """Estimate effective 2-D region area analytically or by adaptive sampling.

    Inclusion shapes are partitioned into connected components by bounding-box
    overlap so disjoint regions are integrated in their own tight bounding
    boxes. Single-shape components with no overlapping exclusions use exact
    analytic areas with ``converged=True``. Other components double cell-center
    resolution from ``grid_n`` up to ``max_grid_n`` until consecutive estimates
    agree within ``rtol`` (or both reach ``0.0`` at ``max_grid_n``).

    Args:
        region_set: ``RegionSet`` whose effective area is estimated.
        extra_excludes: Optional pure-exclusion ``RegionSet`` applied during
            area evaluation.
        grid_n: Initial grid resolution per axis.
        max_grid_n: Maximum grid resolution per axis (must be ``>= grid_n``).
        rtol: Positive relative convergence tolerance between successive grids.

    Returns:
        Tuple ``(area_px2, converged)`` where ``area_px2`` is in square pixels
        and ``converged`` is a boolean indicating verified convergence.

    Raises:
        TypeError: If ``region_set`` or ``extra_excludes`` has an invalid type.
        ValueError: If grid parameters, ``rtol``, or ``extra_excludes`` are
            invalid.
    """

    if not isinstance(region_set, RegionSet):
        raise TypeError(f'region_set should be RegionSet, got {type(region_set).__name__}')
    _validate_extra_excludes(extra_excludes)
    n_coarse = validate_scalar('grid_n', grid_n, int, ge=1)
    n_limit = validate_scalar('max_grid_n', max_grid_n, int, ge=n_coarse)
    rtol_val = validate_scalar('rtol', rtol, float, gt=0.0)

    includes = region_set.includes
    if not includes:
        return (0.0, True)

    use_sequential = region_set.has_interleaved_order
    if use_sequential and region_set.has_leading_exclude:
        # leading-exclusion complement regions are unbounded without an exposure map
        return (0.0, False)
    own_excludes = region_set.excludes
    ext_excludes = extra_excludes.excludes if extra_excludes is not None else ()
    all_excludes = own_excludes + ext_excludes

    include_bboxes = [_compute_shape_bbox(shape) for shape in includes]
    include_padded = [_compute_padded_shape_bbox(shape, _DEFAULT_TOL) for shape in includes]
    own_exclude_padded = [_compute_padded_shape_bbox(shape, _DEFAULT_TOL) for shape in own_excludes]
    ext_exclude_padded = [_compute_padded_shape_bbox(shape, _DEFAULT_TOL) for shape in ext_excludes]
    all_exclude_padded = own_exclude_padded + ext_exclude_padded
    components = _group_overlapping_indices(include_padded)

    include_shape_indices = [idx for idx, shape in enumerate(region_set.shapes) if shape.include]
    own_exclude_shape_indices = [
        idx for idx, shape in enumerate(region_set.shapes) if not shape.include
    ]

    total_area = 0.0
    all_converged = True

    for group in components:
        comp_shapes = tuple(includes[idx] for idx in group)
        comp_bbox = (
            min(include_bboxes[idx][0] for idx in group),
            max(include_bboxes[idx][1] for idx in group),
            min(include_bboxes[idx][2] for idx in group),
            max(include_bboxes[idx][3] for idx in group),
        )
        if comp_bbox[1] <= comp_bbox[0] or comp_bbox[3] <= comp_bbox[2]:
            continue

        comp_padded = (
            min(include_padded[idx][0] for idx in group),
            max(include_padded[idx][1] for idx in group),
            min(include_padded[idx][2] for idx in group),
            max(include_padded[idx][3] for idx in group),
        )
        comp_excludes = tuple(
            exc_shape
            for exc_shape, exc_box in zip(all_excludes, all_exclude_padded, strict=True)
            if _has_bbox_overlap(comp_padded, exc_box)
        )

        if len(comp_shapes) == 1 and not comp_excludes:
            total_area += _compute_shape_area(comp_shapes[0])
            continue

        if use_sequential:
            keep_indices = {include_shape_indices[idx] for idx in group}
            for exc_pos, exc_box in zip(own_exclude_shape_indices, own_exclude_padded, strict=True):
                if _has_bbox_overlap(comp_padded, exc_box):
                    keep_indices.add(exc_pos)
            ordered_own = tuple(
                shape for pos, shape in enumerate(region_set.shapes) if pos in keep_indices
            )
            comp_ext = tuple(
                exc_shape
                for exc_shape, exc_box in zip(ext_excludes, ext_exclude_padded, strict=True)
                if _has_bbox_overlap(comp_padded, exc_box)
            )
            comp_set = RegionSet(
                shapes=ordered_own,
                coord_sys=region_set.coord_sys,
                has_interleaved_order=_is_interleaved_order(ordered_own),
            )
            comp_ext_set = (
                RegionSet(shapes=comp_ext, coord_sys=region_set.coord_sys) if comp_ext else None
            )
            comp_area, comp_conv = _estimate_component_area(
                comp_set, comp_bbox, n_coarse, n_limit, rtol_val, extra_excludes=comp_ext_set
            )
        else:
            comp_set = RegionSet(shapes=comp_shapes + comp_excludes, coord_sys=region_set.coord_sys)
            comp_area, comp_conv = _estimate_component_area(
                comp_set, comp_bbox, n_coarse, n_limit, rtol_val
            )

        total_area += comp_area
        all_converged = all_converged and comp_conv

    return (float(total_area), all_converged)
