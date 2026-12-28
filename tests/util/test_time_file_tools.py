"""Regression tests for time, file, and general tool utilities."""

from io import BytesIO
import json
import warnings

from astropy.io import fits
import numpy as np
import pytest

from heapy.util.file import find_file, loadtxt, savetxt
from heapy.util.time import (
    fermi_utc_goback,
    gecam_met_to_utc,
    gecam_utc_to_met,
    grid_met_to_utc,
    grid_utc_to_met,
    hxmt_met_to_utc,
    hxmt_utc_to_met,
)
from heapy.util.tools import (
    JsonEncoder,
    SuperDict,
    clear_memoized,
    clear_memoized_property,
    get_fingerprint,
    memoized,
    memoized_property,
    validate_scalar,
)


def test_hxmt_and_gecam_met_utc_handle_leap_seconds_via_utc_scale():
    """Verify HXMT and GECAM conversions use UTC epoch and handle leap seconds properly."""

    assert hxmt_met_to_utc(0.0) == '2012-01-01T00:00:00.000'
    assert hxmt_utc_to_met('2012-01-01T00:00:00') == pytest.approx(0.0)

    # Between 2012-01-01 and 2017-01-01 there are 1827 calendar days + 3 leap seconds
    expected_2017 = 1827 * 86400.0 + 3.0
    assert hxmt_utc_to_met('2017-01-01T00:00:00') == pytest.approx(expected_2017)
    assert hxmt_met_to_utc(expected_2017) == '2017-01-01T00:00:00.000'

    assert gecam_met_to_utc(0.0) == '2019-01-01T00:00:00.000'
    assert gecam_utc_to_met('2019-01-01T00:00:00') == pytest.approx(0.0)
    # Crossing the 2016-12-31 leap second must account for the extra 1 second
    expected_pre_leap = -(2 * 365 * 86400.0 + 1.0)
    assert gecam_utc_to_met('2016-12-31T23:59:59') == pytest.approx(expected_pre_leap - 1.0)

    # grid_utc_to_met accepts canonical utc= keyword and round-trips cleanly
    grid_met = grid_utc_to_met(utc='2019-01-01T00:00:00')
    assert grid_met_to_utc(grid_met) == '2019-01-01T00:00:00.000'


def test_fermi_utc_goback_closes_fits_handle(tmp_path):
    """Verify fermi_utc_goback computes ~30 orbits back without leaking FITS handles."""

    pos_path = tmp_path / 'poshist.fit'
    cols = [
        fits.Column(name='POS_X', format='D', array=np.full(5, 6.9e6)),
        fits.Column(name='POS_Y', format='D', array=np.zeros(5)),
        fits.Column(name='POS_Z', format='D', array=np.zeros(5)),
    ]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(pos_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ResourceWarning)
        prev = fermi_utc_goback('2025-01-03T00:00:00', str(pos_path))

    assert prev.startswith('2025-01-01T')
    assert not any(issubclass(w.category, ResourceWarning) for w in caught)


def test_savetxt_loadtxt_and_find_file_edge_cases(tmp_path):
    """Verify ragged savetxt padding, empty/invalid loadtxt, and glob order in find_file."""

    out = tmp_path / 'ragged.txt'
    assert savetxt(str(out), [[1.0, 2.0], [3.0]], fmt='.2f') is True
    loaded = loadtxt(str(out))
    assert loaded[0] == [1.0, 2.0]
    assert loaded[1] == [3.0, '--']

    empty = tmp_path / 'empty.txt'
    empty.write_text('')
    assert loadtxt(str(empty)) == []

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert loadtxt(str(out), fmt=123) is False

    (tmp_path / 'foo_1_bar.txt').write_text('x')
    (tmp_path / 'bar_foo.txt').write_text('x')
    matches = find_file(str(tmp_path), 'foo*bar*')
    assert matches == [str((tmp_path / 'foo_1_bar.txt').resolve())]


def test_tools_fingerprint_superdict_and_json_encoder():
    """Verify object-array fingerprinting, SuperDict bool key safety, and BytesIO JSON."""

    arr1 = np.array(['hello_12345', 'world_67890'], dtype=object)
    arr2 = np.array([''.join(['hello_', '12345']), ''.join(['world_', '67890'])], dtype=object)
    assert get_fingerprint(arr1) == get_fingerprint(arr2)

    # Set and mixed-key dict must both produce hashable fingerprints
    fp_set = get_fingerprint({3, 1, 2})
    fp_dict = get_fingerprint({1: 'a', 'b': 2})
    hash(fp_set)
    hash(fp_dict)
    assert fp_set == get_fingerprint({1, 2, 3})

    sd = SuperDict([('a', 10), ('b', 20), (True, 99)])
    assert sd[True] == 99
    assert sd[1] == 10
    assert sd[np.int64(2)] == 20
    with pytest.raises(IndexError):
        _ = sd[np.uint8(0)]

    assert get_fingerprint(True) != get_fingerprint(1)
    assert get_fingerprint((np.bool_(False),)) != get_fingerprint((0,))
    assert get_fingerprint(True) == get_fingerprint(np.bool_(True))

    encoded = json.dumps({'buf': BytesIO(b'abc')}, cls=JsonEncoder)
    assert json.loads(encoded)['buf'] is None

    class Demo:
        def __init__(self):

            self.calls = 0
            self.scale = 1

        @memoized
        def calc(self, x, factor=2):

            self.calls += 1

            return x * factor

        @memoized_property(lambda self: self.scale)
        def scaled(self):

            self.calls += 1

            return self.scale * 10

    demo = Demo()
    assert demo.calc(3) == 6
    assert demo.calc(3, 2) == 6
    assert demo.calc(x=3, factor=2) == 6
    assert demo.calls == 1
    clear_memoized(demo, 'calc')
    assert demo.calc(3) == 6
    assert demo.calls == 2

    assert demo.scaled == 10
    assert demo.scaled == 10
    assert demo.calls == 3
    demo.scale = 2
    assert demo.scaled == 20
    assert demo.calls == 4
    clear_memoized_property(demo)
    assert demo.scaled == 20
    assert demo.calls == 5


def test_find_file_substring_savetxt_ndarray_empty_and_fingerprint_structured_nan(tmp_path):
    """Verify find_file substring compat, savetxt empty/2D ndarray, and structured/NaN fingerprints."""

    (tmp_path / 'glg_poshist_all_240101_v00.fit').write_text('x')
    # Plain string without wildcards matches substring (backward compatible)
    assert find_file(str(tmp_path), 'poshist') == [str(tmp_path / 'glg_poshist_all_240101_v00.fit')]
    # Glob string with '*' uses fnmatch
    assert find_file(str(tmp_path), '*poshist*.fit') == [
        str(tmp_path / 'glg_poshist_all_240101_v00.fit')
    ]

    # savetxt handles [] and 2D ndarray cleanly
    empty_txt = tmp_path / 'empty.txt'
    assert savetxt(str(empty_txt), []) is True
    arr_txt = tmp_path / 'arr.txt'
    assert savetxt(str(arr_txt), np.array([[1, 2], [3, 4]])) is True
    assert loadtxt(str(arr_txt)) == [[1, 2], [3, 4]]

    # get_fingerprint handles structured array containing object field and scalar NaN equality
    dt = np.dtype([('a', int), ('b', object)])
    sarr = np.array([(1, [1, 2]), (2, {'k': 3})], dtype=dt)
    fp = get_fingerprint(sarr)
    assert hash(fp) is not None
    assert get_fingerprint(float('nan')) == get_fingerprint(np.nan)


def test_validate_scalar_types_bounds_and_errors():
    """Verify validate_scalar normalizes valid scalars and rejects booleans, NaN, and bad bounds."""

    assert validate_scalar('dt', 2, float, gt=0.0) == 2.0
    assert type(validate_scalar('dt', 2, float, gt=0.0)) is float
    assert validate_scalar('n', np.int64(4), int, ge=1, le=10) == 4
    assert type(validate_scalar('n', np.int64(4), int, ge=1, le=10)) is int
    assert validate_scalar('flag', np.bool_(True), bool) is True
    assert validate_scalar('opt', None, float, allow_none=True, gt=0.0) is None

    with pytest.raises(ValueError, match='finite real number'):
        validate_scalar('dt', True, float, gt=0.0)
    with pytest.raises(ValueError, match='finite real number'):
        validate_scalar('dt', np.nan, float)
    with pytest.raises(ValueError, match='finite real number'):
        validate_scalar('dt', np.inf, float)
    with pytest.raises(ValueError, match=r'> 0\.0'):
        validate_scalar('dt', 0.0, float, gt=0.0)
    with pytest.raises(ValueError, match='integer'):
        validate_scalar('n', 1.5, int)
    with pytest.raises(ValueError, match='integer'):
        validate_scalar('n', False, int)
    with pytest.raises(ValueError, match='bool'):
        validate_scalar('flag', 1, bool)
    with pytest.raises(ValueError, match='numeric bounds'):
        validate_scalar('flag', True, bool, ge=0)
    with pytest.raises(ValueError, match='unsupported scalar dtype'):
        validate_scalar('x', 'a', str)


def test_fingerprint_distinguishes_structured_dtypes_with_same_itemsize():
    """Verify get_fingerprint separates structured arrays and void scalars by full dtype."""

    s1 = np.array([(1, 2.0)], dtype=[('a', '<i8'), ('b', '<f8')])
    s2 = np.array([(1, 2.0)], dtype=[('x', '<i8'), ('y', '<f8')])
    s3 = np.array([(1, 0x4000000000000000)], dtype=[('a', '<i8'), ('b', '<i8')])

    assert s1.dtype.str == s2.dtype.str == s3.dtype.str
    assert get_fingerprint(s1) != get_fingerprint(s2)
    assert get_fingerprint(s1) != get_fingerprint(s3)
    assert get_fingerprint(s1[0]) != get_fingerprint(s2[0])
    assert get_fingerprint(s1[0]) != get_fingerprint(s3[0])
    assert hash(get_fingerprint(s1)) is not None
    assert hash(get_fingerprint(s1[0])) is not None
