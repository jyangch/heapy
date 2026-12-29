"""Unit tests for region models, boundary-exact masking, and adaptive area."""

import math

import numpy as np
import pytest

from heapy.region.ds9 import parse_ds9_regions
from heapy.region.geometry import (
    SUPPORTED_SHAPES,
    RegionSet,
    RegionShape,
    estimate_region_area,
    evaluate_region_mask,
    evaluate_shape_mask,
)


def _circle_overlap_area(r1, r2, dist):
    """Return exact intersection area of two circles of radii r1, r2 at distance dist."""

    if dist >= r1 + r2:
        return 0.0
    if dist <= abs(r1 - r2):
        r_min = min(r1, r2)

        return math.pi * r_min * r_min

    term1 = r1 * r1 * math.acos((dist * dist + r1 * r1 - r2 * r2) / (2.0 * dist * r1))
    term2 = r2 * r2 * math.acos((dist * dist + r2 * r2 - r1 * r1) / (2.0 * dist * r2))
    term3 = 0.5 * math.sqrt(
        (-dist + r1 + r2) * (dist + r1 - r2) * (dist - r1 + r2) * (dist + r1 + r2)
    )

    return term1 + term2 - term3


def test_supported_shapes_and_region_shape_round_trip():
    """Verify supported shape names, immutability, and dict round-trip."""

    assert SUPPORTED_SHAPES == ('circle', 'annulus', 'ellipse', 'box', 'polygon')

    raw_params = [10, 20.5, 5]
    shape = RegionShape('circle', raw_params, include=False, label='src1', color='green')
    raw_params[0] = 999.0

    assert shape.params == (10.0, 20.5, 5.0)
    assert isinstance(shape.params, tuple)
    assert all(type(value) is float for value in shape.params)
    assert shape.include is False
    assert shape.label == 'src1'
    assert shape.color == 'green'

    payload = shape.to_dict()
    payload['params'][0] = -100.0
    assert shape.params[0] == 10.0
    assert RegionShape.from_dict(shape.to_dict()) == shape

    defaults = RegionShape.from_dict({'kind': 'box', 'params': [1, 2, 3, 4, 15]})
    assert defaults.include is True
    assert defaults.label == ''
    assert defaults.color == ''


@pytest.mark.parametrize(
    ('kind', 'params'),
    [
        ('panda', (0.0, 0.0, 1.0)),
        ('circle', (0.0, 0.0)),
        ('circle', (0.0, 0.0, 0.0)),
        ('circle', (0.0, 0.0, -5.0)),
        ('circle', (0.0, 0.0, float('nan'))),
        ('circle', (0.0, float('inf'), 5.0)),
        ('circle', (True, 0.0, 5.0)),
        ('annulus', (0.0, 0.0, 5.0)),
        ('annulus', (0.0, 0.0, 0.0, 5.0)),
        ('annulus', (0.0, 0.0, 5.0, 5.0)),
        ('annulus', (0.0, 0.0, 6.0, 5.0)),
        ('ellipse', (0.0, 0.0, 5.0, 3.0)),
        ('ellipse', (0.0, 0.0, 0.0, 3.0, 10.0)),
        ('ellipse', (0.0, 0.0, 5.0, -1.0, 10.0)),
        ('ellipse', (0.0, 0.0, 5.0, 3.0, float('inf'))),
        ('box', (0.0, 0.0, 5.0, 3.0)),
        ('box', (0.0, 0.0, 0.0, 3.0, 0.0)),
        ('box', (0.0, 0.0, 5.0, -3.0, 0.0)),
        ('polygon', (0.0, 0.0, 1.0, 1.0)),
        ('polygon', (0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0)),
        ('polygon', (0.0, 0.0, 1.0, 0.0, float('nan'), 1.0)),
    ],
)
def test_region_shape_rejects_invalid_geometry(kind, params):
    """Ensure invalid kinds, arities, signs, booleans, and non-finite params fail."""

    with pytest.raises(ValueError):
        RegionShape(kind, params)


def test_region_shape_rejects_invalid_metadata_and_dict():
    """Ensure non-bool include, non-str labels, and unknown dict keys fail."""

    with pytest.raises(ValueError):
        RegionShape('circle', (0.0, 0.0, 1.0), include=1)
    with pytest.raises(ValueError):
        RegionShape('circle', (0.0, 0.0, 1.0), label=123)
    with pytest.raises(ValueError):
        RegionShape('circle', (0.0, 0.0, 1.0), color=None)
    with pytest.raises(ValueError):
        RegionShape.from_dict({'kind': 'circle', 'params': [0, 0, 1], 'extra': 42})
    with pytest.raises(ValueError):
        RegionShape.from_dict({'kind': 'circle'})


def test_region_set_properties_and_round_trip():
    """Verify include/exclude partitioning, canonical order, and serialization."""

    inc_a = RegionShape('circle', (0.0, 0.0, 5.0), include=True, label='A')
    exc_b = RegionShape('circle', (1.0, 0.0, 1.0), include=False, label='B')
    inc_c = RegionShape('box', (10.0, 0.0, 4.0, 4.0, 0.0), include=True, label='C')

    region_set = RegionSet(
        shapes=[inc_a, exc_b, inc_c],
        coord_sys='PHYSICAL',
        warnings=['note'],
        has_interleaved_order=True,
        has_unsupported=False,
    )

    assert region_set.coord_sys == 'physical'
    assert region_set.includes == (inc_a, inc_c)
    assert region_set.excludes == (exc_b,)
    assert region_set.canonical_shapes == (inc_a, inc_c, exc_b)
    assert region_set.is_pure_exclusion is False
    assert RegionSet.from_dict(region_set.to_dict()) == region_set

    empty_set = RegionSet(())
    assert empty_set.is_pure_exclusion is False

    pure_excl = RegionSet((exc_b,))
    assert pure_excl.is_pure_exclusion is True

    with pytest.raises(ValueError):
        RegionSet.from_dict({'shapes': [], 'warnings': 'not-a-list'})


def test_shape_mask_includes_boundaries_for_all_five_shapes():
    """Verify explicit boundary inclusion and CCW rotation for all five shapes."""

    circle = RegionShape('circle', (10.0, 20.0, 5.0))
    cx = np.array([15.0, 10.0, 15.001, np.nan])
    cy = np.array([20.0, 25.0, 20.0, 20.0])
    assert evaluate_shape_mask(circle, cx, cy).tolist() == [True, True, False, False]

    annulus = RegionShape('annulus', (10.0, 20.0, 3.0, 5.0))
    ax = np.array([13.0, 15.0, 12.999, 15.001, 10.0])
    ay = np.array([20.0, 20.0, 20.0, 20.0, 20.0])
    assert evaluate_shape_mask(annulus, ax, ay).tolist() == [True, True, False, False, False]

    angle_e = math.radians(30.0)
    cos_e, sin_e = math.cos(angle_e), math.sin(angle_e)
    ellipse = RegionShape('ellipse', (0.0, 0.0, 10.0, 4.0, 30.0))
    ex = np.array(
        [
            10.0 * cos_e,
            -10.0 * cos_e,
            -4.0 * sin_e,
            4.0 * sin_e,
            10.001 * cos_e,
            -4.001 * sin_e,
            10.0 * cos_e,
        ]
    )
    ey = np.array(
        [
            10.0 * sin_e,
            -10.0 * sin_e,
            4.0 * cos_e,
            -4.0 * cos_e,
            10.001 * sin_e,
            4.001 * cos_e,
            -10.0 * sin_e,
        ]
    )
    assert evaluate_shape_mask(ellipse, ex, ey).tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ]

    angle_b = math.radians(45.0)
    cos_b, sin_b = math.cos(angle_b), math.sin(angle_b)
    box = RegionShape('box', (0.0, 0.0, 10.0, 6.0, 45.0))
    local_pts = [
        (5.0, 3.0),
        (5.0, -3.0),
        (-5.0, 3.0),
        (-5.0, -3.0),
        (5.0, 0.0),
        (-5.0, 0.0),
        (0.0, 3.0),
        (0.0, -3.0),
        (5.001, 0.0),
        (0.0, 3.001),
    ]
    bx = np.array([u * cos_b - v * sin_b for u, v in local_pts])
    by = np.array([u * sin_b + v * cos_b for u, v in local_pts])
    assert evaluate_shape_mask(box, bx, by).tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
    ]

    poly = RegionShape('polygon', (0.5, 0.5, 4.5, 4.5, 4.5, 0.5))
    px = np.array([1.0, 2.0, 3.0, 4.0, 0.5, 4.5, 4.5, 3.0, 1.0, 0.499, 4.501])
    py = np.array([1.0, 2.0, 3.0, 4.0, 0.5, 4.5, 0.5, 2.0, 1.001, 0.499, 0.5])
    assert evaluate_shape_mask(poly, px, py).tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ]


def test_shape_mask_preserves_2d_shape_and_handles_concave_and_degenerate_edges():
    """Ensure 2-D arrays keep shape and polygons handle concavity and zero edges."""

    circle = RegionShape('circle', (0.0, 0.0, 1.0))
    xx, yy = np.meshgrid(np.array([-1.0, 0.0, 2.0]), np.array([0.0, 1.0]))
    mask_2d = evaluate_shape_mask(circle, xx, yy)
    assert mask_2d.shape == (2, 3)
    assert mask_2d.dtype == np.bool_
    assert mask_2d.tolist() == [[True, True, False], [False, True, False]]

    concave = RegionShape(
        'polygon',
        (0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 2.0, 2.0, 0.0, 4.0),
    )
    qx = np.array([2.0, 2.0, 1.0, 3.0, 0.0])
    qy = np.array([3.0, 2.0, 2.0, 2.0, 0.0])
    assert evaluate_shape_mask(concave, qx, qy).tolist() == [False, True, True, True, True]

    exact_mask = evaluate_shape_mask(
        RegionShape('polygon', (0.5, 0.5, 4.5, 4.5, 4.5, 0.5)),
        np.array([2.0, 2.0]),
        np.array([2.0, 2.0 + 1e-12]),
        tol=0.0,
    )
    assert exact_mask.tolist() == [True, False]


def test_shape_mask_corner_tolerance_not_clipped_by_aabb():
    """Ensure rotated box and polygon corner tolerance points pass AABB prefilter."""

    angle_b = math.radians(45.0)
    cos_b, sin_b = math.cos(angle_b), math.sin(angle_b)
    box = RegionShape('box', (0.0, 0.0, 10.0, 6.0, 45.0))
    corner_u, corner_v = 5.1, -3.1
    bx = np.array([corner_u * cos_b - corner_v * sin_b])
    by = np.array([corner_u * sin_b + corner_v * cos_b])
    assert evaluate_shape_mask(box, bx, by, tol=0.1).tolist() == [True]

    poly = RegionShape('polygon', (0.5, 0.5, 4.5, 4.5, 4.5, 0.5))
    # strictly outside unpadded y_min - tol = 0.4 while within the sqrt(2) * tol corner cap
    px = np.array([0.5, 0.5])
    py = np.array([0.5 - 0.14, 0.5 - math.sqrt(2.0) * 0.1 + 1e-12])
    assert evaluate_shape_mask(poly, px, py, tol=0.1).tolist() == [True, True]


def test_region_mask_global_exclude_and_extra_arm_excludes():
    """Verify global include/exclude difference, extra excludes, and edge cases."""

    region_set = RegionSet(
        shapes=(
            RegionShape('circle', (5.0, 0.0, 2.0), include=False),
            RegionShape('circle', (0.0, 0.0, 5.0), include=True),
            RegionShape('circle', (5.0, 0.0, 5.0), include=True),
        )
    )
    arm_excludes = RegionSet(
        shapes=(
            RegionShape('polygon', (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0), include=False),
        )
    )
    x = np.array([0.0, -3.0, 5.0, 8.0, 20.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    base_mask = evaluate_region_mask(region_set, x, y)
    assert base_mask.tolist() == [True, True, False, True, False]

    arm_mask = evaluate_region_mask(region_set, x, y, extra_excludes=arm_excludes)
    assert arm_mask.tolist() == [False, True, False, True, False]

    precomputed = np.array([False, True, False, False, False])
    combo_mask = evaluate_region_mask(
        region_set,
        x,
        y,
        extra_excludes=arm_excludes,
        extra_exclude_mask=precomputed,
    )
    assert combo_mask.tolist() == [False, False, False, True, False]

    empty_mask = evaluate_region_mask(region_set, np.array([]), np.array([]))
    assert empty_mask.shape == (0,)
    assert empty_mask.dtype == np.bool_

    assert evaluate_region_mask(arm_excludes, x, y).tolist() == [False] * len(x)
    assert evaluate_region_mask(RegionSet(()), x, y).tolist() == [False] * len(x)

    with pytest.raises(ValueError):
        evaluate_region_mask(
            region_set,
            x,
            y,
            extra_excludes=RegionSet((RegionShape('circle', (0.0, 0.0, 1.0), include=True),)),
        )
    with pytest.raises(ValueError):
        evaluate_region_mask(region_set, x, y, extra_exclude_mask=np.zeros(2, dtype=bool))
    with pytest.raises(ValueError):
        evaluate_region_mask(region_set, x, y, extra_exclude_mask=np.zeros(len(x), dtype=int))
    with pytest.raises(ValueError):
        evaluate_region_mask(region_set, x, y[:-1])


def test_estimate_region_area_analytic_and_adaptive_convergence():
    """Verify exact analytic fast paths and adaptive convergence on complex sets."""

    area_c, conv_c = estimate_region_area(RegionSet((RegionShape('circle', (0.0, 0.0, 10.0)),)))
    assert area_c == np.pi * 100.0
    assert conv_c is True

    area_a, conv_a = estimate_region_area(
        RegionSet((RegionShape('annulus', (0.0, 0.0, 5.0, 10.0)),))
    )
    assert area_a == np.pi * 75.0
    assert conv_a is True

    area_e, conv_e = estimate_region_area(
        RegionSet((RegionShape('ellipse', (2.0, -3.0, 10.0, 4.0, 30.0)),))
    )
    assert area_e == np.pi * 40.0
    assert conv_e is True

    area_b, conv_b = estimate_region_area(
        RegionSet((RegionShape('box', (5000.0, 5000.0, 12.0, 8.0, 25.0)),))
    )
    assert area_b == 96.0
    assert conv_b is True

    area_p, conv_p = estimate_region_area(
        RegionSet(
            (
                RegionShape(
                    'polygon',
                    (5000.0, 5000.0, 5010.0, 5000.0, 5010.0, 5006.0, 5000.0, 5006.0),
                ),
            )
        )
    )
    assert area_p == 60.0
    assert conv_p is True

    overlap_set = RegionSet(
        shapes=(
            RegionShape('circle', (0.0, 0.0, 10.0), include=True),
            RegionShape('circle', (10.0, 0.0, 10.0), include=True),
            RegionShape('circle', (5.0, 0.0, 3.0), include=False),
        )
    )
    exact_overlap = 2.0 * math.pi * 100.0 - _circle_overlap_area(10.0, 10.0, 10.0) - math.pi * 9.0
    area_ov, conv_ov = estimate_region_area(overlap_set)
    assert conv_ov is True
    assert math.isclose(area_ov, exact_overlap, rel_tol=0.01)

    narrow_annulus = RegionSet(
        shapes=(RegionShape('annulus', (0.0, 0.0, 9.0, 10.0), include=True),)
    )
    half_plane_cut = RegionSet(
        shapes=(
            RegionShape('polygon', (0.0, -12.0, 12.0, -12.0, 12.0, 12.0, 0.0, 12.0), include=False),
        )
    )
    exact_half_annulus = 0.5 * math.pi * (100.0 - 81.0)
    area_na, conv_na = estimate_region_area(
        narrow_annulus, extra_excludes=half_plane_cut, rtol=0.01
    )
    assert conv_na is True
    assert math.isclose(area_na, exact_half_annulus, rel_tol=0.01)

    fully_excluded = RegionSet(
        shapes=(
            RegionShape('circle', (0.0, 0.0, 5.0), include=True),
            RegionShape('circle', (0.0, 0.0, 10.0), include=False),
        )
    )
    assert estimate_region_area(fully_excluded) == (0.0, True)
    assert estimate_region_area(RegionSet(())) == (0.0, True)
    assert estimate_region_area(half_plane_cut) == (0.0, True)

    _, unconv = estimate_region_area(overlap_set, grid_n=2, max_grid_n=2)
    assert unconv is False

    sharp_annulus = RegionSet(shapes=(RegionShape('annulus', (0.0, 0.0, 9.0, 10.0), include=True),))
    _, unconv_refine = estimate_region_area(
        sharp_annulus,
        extra_excludes=half_plane_cut,
        grid_n=4,
        max_grid_n=8,
        rtol=0.001,
    )
    assert unconv_refine is False

    thin_strip = RegionSet(
        shapes=(
            RegionShape('box', (0.0, 0.0, 100.0, 100.0, 0.0), include=True),
            RegionShape('box', (0.0, 0.0, 96.0, 100.0, 0.0), include=False),
        )
    )
    strip_area, strip_conv = estimate_region_area(thin_strip, grid_n=2, max_grid_n=32, rtol=0.01)
    assert strip_area > 0.0
    assert strip_conv is False

    far_circles = RegionSet(
        shapes=(
            RegionShape('circle', (100.0, 100.0, 3.0), include=True),
            RegionShape('circle', (4000.0, 4000.0, 3.0), include=True),
        )
    )
    area_far, conv_far = estimate_region_area(far_circles)
    assert conv_far is True
    assert math.isclose(area_far, 2.0 * math.pi * 9.0, rel_tol=1e-12)

    far_circles_cut = RegionSet(
        shapes=(
            RegionShape('circle', (100.0, 100.0, 3.0), include=True),
            RegionShape('circle', (4000.0, 4000.0, 3.0), include=True),
            RegionShape(
                'polygon', (100.0, 95.0, 105.0, 95.0, 105.0, 105.0, 100.0, 105.0), include=False
            ),
        )
    )
    area_far_cut, conv_far_cut = estimate_region_area(far_circles_cut, rtol=0.01)
    assert conv_far_cut is True
    assert math.isclose(area_far_cut, 1.5 * math.pi * 9.0, rel_tol=0.01)

    with pytest.raises(ValueError):
        estimate_region_area(overlap_set, grid_n=0)
    with pytest.raises(ValueError):
        estimate_region_area(overlap_set, grid_n=64, max_grid_n=32)
    with pytest.raises(ValueError):
        estimate_region_area(overlap_set, rtol=0.0)


def test_interleaved_region_set_preserves_sequential_mask_and_area():
    """Evaluate unconfirmed interleaved DS9 files sequentially matching CFITSIO."""

    interleaved = parse_ds9_regions(
        'physical\ncircle(100,100,50)\n-circle(100,100,20)\ncircle(100,100,10)\n'
    )
    assert interleaved.has_interleaved_order is True

    # Center (r=0) is re-included by +circle(10), r=15 is excluded, r=30 is included, r=60 out.
    x = np.array([100.0, 115.0, 130.0, 160.0])
    y = np.array([100.0, 100.0, 100.0, 100.0])
    assert evaluate_region_mask(interleaved, x, y).tolist() == [True, False, True, False]

    # Sequential area = pi * (50^2 - 20^2 + 10^2) = 2200 * pi (canonical would be 2100 * pi).
    area, converged = estimate_region_area(interleaved, grid_n=256, max_grid_n=1024, rtol=0.005)
    assert converged is True
    assert area == pytest.approx(math.pi * (50.0**2 - 20.0**2 + 10.0**2), rel=0.005)

    # Extra external exclusions (such as ARM) still apply after sequential evaluation.
    arm = RegionSet((RegionShape('circle', (100.0, 100.0, 5.0), include=False),))
    assert evaluate_region_mask(interleaved, x, y, extra_excludes=arm).tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_leading_exclude_interleaved_follows_cfitsio_complement_semantics():
    """Evaluate leading-exclusion legacy files from the full plane like CFITSIO."""

    leading_excl = parse_ds9_regions('physical\n-circle(100,100,40)\ncircle(100,100,15)\n')
    assert leading_excl.has_interleaved_order is True
    assert leading_excl.has_leading_exclude is True

    # (500,500) outside r=40 -> True; (125,100) in (15,40] -> False; (100,100) <=15 -> True.
    x = np.array([500.0, 125.0, 100.0, 140.0])
    y = np.array([500.0, 100.0, 100.0, 100.0])
    assert evaluate_region_mask(leading_excl, x, y).tolist() == [True, False, True, False]

    # External ARM exclusions still subtract from the complement result.
    arm = RegionSet((RegionShape('circle', (500.0, 500.0, 5.0), include=False),))
    assert evaluate_region_mask(leading_excl, x, y, extra_excludes=arm).tolist() == [
        False,
        False,
        True,
        False,
    ]

    # Complement region has unbounded 2-D area and must not report converged finite area.
    area, converged = estimate_region_area(leading_excl)
    assert area == 0.0
    assert converged is False

    # Pure-exclusion ARM sets keep non-complement semantics when evaluated directly.
    assert arm.is_pure_exclusion is True
    assert arm.has_interleaved_order is False
    assert evaluate_region_mask(arm, x, y).tolist() == [False, False, False, False]
