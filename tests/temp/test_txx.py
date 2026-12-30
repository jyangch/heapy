"""Regression tests for Txx pulse bookkeeping across repeated calculate() calls."""

import json

import numpy as np
import pytest

from heapy.temp.temp_util import calculate_txx, find_txx, get_mc_errors
from heapy.temp.txx import Txx, pgTxx


def _flat_txx(pulse):
    """Txx on a flat background with a box pulse at [10, 20] s."""

    bins = np.arange(0, 40 + 1e-10, 1.0)
    time = (bins[1:] + bins[:-1]) * 0.5
    bcts = np.full(time.size, 100.0)
    cts = bcts + np.where((time > 10) & (time < 20), 50.0, 0.0)

    return Txx(cts, bins, pulse, bcts=bcts, bcts_err=np.full(time.size, 1.0), type='pg')


def test_user_pulse_does_not_leak_into_detected_pulse():
    """Keep manual pulse intervals separate from detected pulses."""

    txx = _flat_txx([])

    for xx in [0.9, 0.5, 0.3]:
        txx.calculate(xx=xx, pulse=[10, 20], lbkg=3, rbkg=3)
        assert txx.txx_res['detected_pulse'] == []
        assert txx.txx_res['user_pulse'] == [[10, 20]]


def test_user_pulse_applies_to_single_call_only():
    """Apply a manual pulse interval to a single calculation."""

    txx = _flat_txx([[10, 20]])

    txx.calculate(xx=0.9, pulse=[5, 25])
    assert txx.txx_res['detected_pulse'] == [[10, 20]]
    assert txx.pulse == [[5, 25]]

    txx.calculate(xx=0.5)
    assert txx.txx_res['detected_pulse'] == [[10, 20]]
    assert txx.txx_res['user_pulse'] is None
    assert txx.pulse == [[10, 20]]


def test_no_pulse_without_user_pulse_returns_false():
    """Return false when no manual or detected pulse is available."""

    txx = _flat_txx([])

    txx.calculate(xx=0.9, pulse=[10, 20])

    assert txx.calculate(xx=0.5) is False


def test_find_txx_single_step_jump_and_boundary_cases():
    """Verify find_txx handles 1-step jump, ccts[0] >= csf1, and exact equality."""

    # Single-step jump crossing both csf1=5 and csf2=95 in one interval
    time = np.array([10.0, 11.0, 12.0, 13.0])
    ccts = np.array([0.0, 0.0, 100.0, 100.0])
    txx, txx1, txx2 = find_txx(time, ccts, 5.0, 95.0)
    assert txx > 0.0
    assert 11.0 <= txx1 < txx2 <= 12.0

    # Curve starting already above csf1 should anchor txx1 at time[0], not 0.0
    time2 = np.array([50.0, 55.0, 60.0])
    ccts2 = np.array([10.0, 50.0, 100.0])
    txx_b, txx1_b, txx2_b = find_txx(time2, ccts2, 5.0, 90.0)
    assert txx1_b == pytest.approx(50.0)
    assert txx2_b > 55.0
    assert txx_b == pytest.approx(txx2_b - txx1_b)


def test_calculate_txx_narrow_pulse_in_long_curve_no_oom():
    """Interpolate a narrow pulse locally in a long observation."""

    time = np.linspace(0.0, 5000.0, 5001)
    ncts = np.zeros_like(time)
    ncts[2500] = 100.0
    ccts = np.cumsum(ncts)

    txx, txx1, txx2, _csf, _csf1, _csf2 = calculate_txx(
        time, ccts, np.array([2499.995]), np.array([2500.005]), 0.9
    )
    assert txx[0] >= 0.0
    assert np.isfinite(txx1[0]) and np.isfinite(txx2[0])


def test_get_mc_errors_zero_mad_does_not_collapse_to_zero():
    """Verify zero mad_std on coarse discrete samples does not zero out error bars."""

    # 70% identical at 5.0, 15% at 4.0, 15% at 6.0 -> mad_std == 0, but 16-84 spread != 0
    mc = np.concatenate([[5.0], np.full(60, 5.0), np.full(20, 4.0), np.full(20, 6.0)])[:, None]
    errs = get_mc_errors(mc)
    assert errs[0][0] > 0.0
    assert errs[0][1] > 0.0


def test_txx_validation_save_guard_json_lbkg_and_repeated_find_pulse(tmp_path):
    """Validate pulse ordering, background serialization and repeated searches."""

    txx = _flat_txx([[10, 20]])
    with pytest.raises(RuntimeError, match='calculate'):
        txx.save(str(tmp_path / 'premature'))

    with pytest.raises(ValueError, match='pstart'):
        txx.calculate(xx=0.9, pulse=[[20.0, 10.0]])

    txx.calculate(xx=0.9)
    assert txx.txx_res['lbkg'] is None
    assert txx.txx_res['rbkg'] is None
    txx.save(str(tmp_path / 'ok'))
    loaded = json.loads((tmp_path / 'ok' / 'txx_res.json').read_text())
    assert loaded['lbkg'] is None
    assert loaded['rbkg'] is None

    # gg mode with NaN cts_err must record gap_int
    bins = np.arange(0.0, 11.0, 1.0)
    ncts = np.ones(10)
    ncts_err = np.ones(10)
    ncts_err[4] = np.nan
    txx_gg = Txx(ncts, bins, [[1.0, 3.0]], cts_err=ncts_err, type='gg')
    assert txx_gg.gap_int == [[4.0, 5.0]]

    # Repeated pgTxx.find_pulse with a new deg must refit rather than silently ignore deg
    bins_pg = np.arange(0.0, 40.0 + 1e-10, 1.0)
    rng = np.random.default_rng(42)
    cts_pg = rng.poisson(20.0 + np.where((bins_pg[:-1] >= 15) & (bins_pg[:-1] < 25), 80.0, 0.0))
    pt = pgTxx.frombin(cts_pg, bins_pg, random_seed=42)
    pt.find_pulse(deg=0)
    assert pt._signal.poly.best_deg == 0
    pt.find_pulse(deg=2)
    assert pt._signal.poly.best_deg == 2


def test_txx_no_pulse_save_returns_false_and_validates_xx_and_overlap(tmp_path):
    """Handle missing pulses and reject invalid fractions and overlapping ranges."""

    txx = _flat_txx([])
    assert txx.calculate(xx=0.9) is False
    assert txx.save(str(tmp_path / 'no_pulse')) is False

    # Calling calculate() with no pulse after a successful run clears stale txx_res
    txx.calculate(xx=0.9, pulse=[10, 20])
    assert txx.txx_res is not None
    assert txx.calculate(xx=0.5, pulse=[]) is False
    assert txx.txx_res is None
    assert txx.save(str(tmp_path / 'no_pulse_2')) is False

    with pytest.raises(ValueError, match='xx'):
        txx.calculate(xx=1.5, pulse=[10, 20])

    with pytest.raises(ValueError, match='overlap'):
        txx.calculate(xx=0.9, pulse=[[10.0, 25.0], [15.0, 30.0]])


def test_find_txx_two_step_jump_on_dense_grid_and_out_of_pulse_tail():
    """Resolve both steps and the late tail on a dense time grid."""

    # >= 1000-point grid with two-step jump 0 -> 10 -> 100 crossing csf1=5 and csf2=95
    time = np.arange(1005, dtype=float)
    ccts = np.zeros_like(time)
    ccts[500] = 10.0
    ccts[501:] = 100.0
    txx, txx1, txx2 = find_txx(time, ccts, 5.0, 95.0)
    assert txx1 == pytest.approx(499.5, abs=1e-9)
    assert txx2 == pytest.approx(500.0 + 85.0 / 90.0, abs=1e-9)
    assert txx == pytest.approx(txx2 - txx1, abs=1e-9)
    assert txx > 1.0

    # Narrow pulse [0, 0.5] in [-10, 400] with 20% tail peak at 0.70 s
    t_long = np.arange(-10.0, 400.0 + 1e-9, 0.05)
    ncts_long = 80.0 * np.exp(-0.5 * ((t_long - 0.25) / 0.06) ** 2) + 20.0 * np.exp(
        -0.5 * ((t_long - 0.70) / 0.04) ** 2
    )
    ccts_long = np.cumsum(ncts_long)
    t90_narrow, _t1_n, t2_n, *_ = calculate_txx(
        t_long, ccts_long, np.array([0.0]), np.array([0.5]), 0.9
    )
    # Compare against reference on the full native grid containing the tail
    t90_ref, _t1_r, _t2_r, *_ = calculate_txx(
        t_long, ccts_long, np.array([0.0]), np.array([1.0]), 0.9
    )
    assert t2_n[0] > 0.60
    assert t90_narrow[0] == pytest.approx(t90_ref[0], rel=0.05)


def test_txx_ccts_matches_gap_masked_mc_observation_and_copies_input():
    """Accumulate gap-masked counts and isolate the input arrays."""

    from heapy.temp.cwt import CWT
    from heapy.temp.mvt import MVT

    cts = np.array([0, 0, 0, 4, 10, 6, 0, 0, 0, 0], dtype=float)
    cts_err = np.array([1, 1, 1, 1, np.nan, 1, 1, 1, 1, 1], dtype=float)
    bins = np.arange(11, dtype=float)

    obj = Txx(cts, bins, [2, 7], type='gg', cts_err=cts_err)
    obj.calculate()

    assert np.isnan(obj.ncts[4])
    assert obj.ccts[-1] == pytest.approx(10.0)
    assert np.allclose(obj.ccts, np.nancumsum(obj.mc_ncts[0]))

    # mutating caller buffers must not corrupt stored Txx/CWT/MVT state
    cts_copy = np.ones(10, dtype=float)
    err_copy = np.ones(10, dtype=float)
    txx_iso = Txx(cts_copy, bins, [2, 7], type='gg', cts_err=err_copy)
    cwt_iso = CWT(cts_copy, bins=bins, cts_err=err_copy, type='gg')
    mvt_iso = MVT(cts_copy, err_copy, bins=bins)
    cts_copy[:] = -50.0
    err_copy[:] = 99.0
    assert np.allclose(txx_iso.cts, 1.0)
    assert np.allclose(txx_iso.cts_err, 1.0)
    assert np.allclose(cwt_iso.cts, 1.0)
    assert np.allclose(mvt_iso.rate, 1.0)
    assert np.allclose(mvt_iso.rate_err, 1.0)
