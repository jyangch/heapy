"""Regression tests for pgSignal, ppSignal, ggSignal, and signal_util."""

import warnings

import matplotlib
import numpy as np
import pytest

from heapy.auto.signal import ggSignal, pgSignal, ppSignal
from heapy.auto.signal_util import (
    BoundedEvents,
    SignalPlotter,
    detect_pulses_by_snr,
    filter_block_edges,
    pg_snr,
    pp_snr,
    time_rescaling_bblock,
)
from heapy.util.data import indices_in_intervals
from heapy.util.significance import pgsig

matplotlib.use('Agg')


def test_pg_snr_decision_2a_zero_counts_and_gaps():
    """Verify cts == 0 computes true significance while negative/gap stay bad/NaN."""

    # Sparse normal zero bin should evaluate true pgsig (~ -1.0, bkg), not -5
    snr_sparse = pg_snr(0.0, 0.5, 0.1)
    assert snr_sparse == pytest.approx(float(pgsig(0.0, 0.5, 0.1)))
    assert -5.0 < snr_sparse < 0.0

    # Deep zero-count gap still falls below bad sentinel -5
    snr_gap = pg_snr(0.0, 25.0, 1.0)
    assert snr_gap <= -5.0

    assert pg_snr(-1.0, 5.0, 1.0) == -5
    assert pg_snr(5.0, 0.0, 1.0) == -5
    assert pg_snr(5.0, 5.0, 0.0) == -5
    assert np.isnan(pg_snr(np.nan, 5.0, 1.0))
    assert np.isnan(pp_snr(np.nan, 5.0, 1.0))


def test_pgsignal_exposure_weighted_block_background(tmp_path):
    """Verify deadtime exp < binsize scales block background integral so pure bkg stays bkg."""

    rng = np.random.default_rng(42)
    bins = np.arange(0.0, 100.0 + 1e-9, 1.0)
    # 10% deadtime
    exp = np.full(100, 0.90)
    true_rate = 1000.0
    cts = rng.poisson(true_rate * exp)

    sig = pgSignal.frombin(cts, bins, exp=exp, random_seed=42)
    sig.loop(p0=0.05, sigma=3, deg=0)

    # Expected block background must be scaled by live-time fraction (0.90), not full clock span
    expected_re_bcts = sig.poly.block_integral(sig.edges[0], sig.edges[1])[0] * 0.90
    assert sig.re_bcts[0] == pytest.approx(expected_re_bcts, rel=1e-6)
    assert len(sig.re_bad_idx) == 0
    assert len(sig.re_sig_idx) == 0

    sig.save(str(tmp_path / 'pg_out'))
    assert (tmp_path / 'pg_out' / 'signal.pdf').exists()


def test_pgsignal_loop_refreshes_snr_and_sorting_after_pass2_polyfit():
    """Verify pass-2 polyfit updates snr_res/sort_res to stay consistent with poly_res."""

    rng = np.random.default_rng(7)
    bins = np.arange(0.0, 200.0 + 1e-9, 1.0)
    time = 0.5 * (bins[:-1] + bins[1:])
    # curved background + broad weak pulse so pass-1 and pass-2 ignore intervals differ
    rate = 20.0 + 0.15 * time + 0.001 * time**2 + 25.0 * np.exp(-0.5 * ((time - 100.0) / 15.0) ** 2)
    cts = rng.poisson(rate)

    sig = pgSignal.frombin(cts, bins, random_seed=7)
    sig.loop(p0=0.05, sigma=3, iter=False)

    recomputed = np.array(
        [
            pg_snr(src_c, bkg_c, bkg_e)
            for src_c, bkg_c, bkg_e in zip(sig.cts, sig.bcts, sig.bcts_err, strict=False)
        ]
    )
    assert np.allclose(sig.snr, recomputed, equal_nan=True)
    assert sig.snr_res['bcts'] is sig.bcts


def test_pgsignal_frombin_all_ignored_fallback_and_gap_classification():
    """Verify gap blocks classify as bad (NaN) and empty notice set falls back safely."""

    bins = np.arange(0.0, 20.0 + 1e-9, 1.0)
    cts = np.full(20, 2.0)
    cts[8:12] = np.nan

    # Case 1: gap block must have NaN re_snr even with low background rate
    sig = pgSignal.frombin(cts, bins, random_seed=42)
    sig.loop(p0=0.05, sigma=3, deg=0)
    gap_blocks = indices_in_intervals(sig.edges[:-1], sig.edges[1:], sig.gap_int)
    assert len(gap_blocks) >= 1
    assert np.all(np.isnan(sig.re_snr[gap_blocks]))
    assert set(gap_blocks).issubset(set(sig.re_bad_idx))

    # Case 2: user ignore covers entire window -> polyfit warns and falls back instead of crashing
    sig_all_ign = pgSignal.frombin(cts, bins, ignore=[0.0, 20.0], random_seed=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sig_all_ign.polyfit(deg=0)
    assert sig_all_ign.poly_res is not None
    assert np.all(np.isfinite(sig_all_ign.bak))
    assert any(issubclass(w.category, UserWarning) for w in caught)

    # Case 3: completely empty light curve (all zero counts) does not crash basefit/loop
    sig_empty = pgSignal([], bins)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        sig_empty.loop(p0=0.05, sigma=3, deg=0)
    assert sig_empty.poly_res is not None


def test_pgsignal_from_components_validation_and_local_gap():
    """Verify from_components validates empty/exp and masks local gaps in ts and re_snr."""

    with pytest.raises(ValueError, match='empty'):
        pgSignal.from_components([])

    bins = np.arange(0.0, 20.0 + 1e-9, 1.0)
    s1 = pgSignal.frombin(np.full(20, 10.0), bins, exp=np.full(20, 0.9), random_seed=1)
    s1.loop(deg=0)
    s2 = pgSignal.frombin(np.full(20, 10.0), bins, exp=np.full(20, 0.8), random_seed=2)
    s2.loop(deg=0)
    with pytest.raises(ValueError, match='exp'):
        pgSignal.from_components([s1, s2])

    # Local gap in component 1 must exclude gap photons from composite ts and flag gap block NaN
    cts_gap = np.full(20, 10.0)
    cts_gap[8:12] = np.nan
    c1 = pgSignal.frombin(cts_gap, bins, random_seed=1)
    c1.loop(deg=0)
    c2 = pgSignal.frombin(np.full(20, 10.0), bins, random_seed=2)
    c2.loop(deg=0)
    comp = pgSignal.from_components([c1, c2])
    assert not np.any((comp.ts >= 8.0) & (comp.ts < 12.0))
    comp.loop(p0=0.05, sigma=3)
    gap_blocks = indices_in_intervals(comp.edges[:-1], comp.edges[1:], comp.gap_int)
    assert np.all(np.isnan(comp.re_snr[gap_blocks]))


def test_ppsignal_frombin_gap_block_and_save_backscale(tmp_path, monkeypatch):
    """Verify ppSignal gap blocks are NaN (bad) and save() applies backscale to re_net."""

    bins = np.arange(0.0, 20.0 + 1e-9, 1.0)
    cts = np.full(20, 5.0)
    bcts = np.full(20, 100.0)
    cts[8:12] = np.nan

    sig = ppSignal.frombin(cts, bcts, bins, backscale=0.05, random_seed=42)
    sig.loop(p0=0.05, sigma=3)

    gap_blocks = indices_in_intervals(sig.edges[:-1], sig.edges[1:], sig.gap_int)
    assert len(gap_blocks) >= 1
    assert np.all(np.isnan(sig.re_snr[gap_blocks]))
    assert set(gap_blocks).issubset(set(sig.re_bad_idx))

    captured = {}
    orig_plot_block = SignalPlotter.plot_block

    def spy_plot_block(self, edges, re_rate, re_net):

        captured['re_net'] = np.array(re_net, copy=True)
        return orig_plot_block(self, edges, re_rate, re_net)

    monkeypatch.setattr(SignalPlotter, 'plot_block', spy_plot_block)
    sig.save(str(tmp_path / 'pp_out'))

    # With cts ~ 5 and bcts ~ 100 * 0.05 = 5, re_net must be near 0 (not ~ -95!)
    valid_mask = np.ones(len(sig.re_snr), dtype=bool)
    valid_mask[gap_blocks] = False
    assert np.all(np.abs(captured['re_net'][valid_mask]) < 5.0)


def test_signal_classes_reject_nonpositive_exposure():
    """Verify pgSignal, ppSignal, and ggSignal reject exp <= 0."""

    bins = np.array([0.0, 1.0, 2.0, 3.0])
    bad_exp = np.array([1.0, 0.0, 1.0])

    with pytest.raises(ValueError, match='exp'):
        pgSignal([0.5, 1.5], bins, exp=bad_exp)

    with pytest.raises(ValueError, match='exp'):
        ppSignal([0.5], [0.5], bins, exp=bad_exp)

    with pytest.raises(ValueError, match='exp'):
        ggSignal([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], bins, exp=bad_exp)


def test_signal_util_edge_cases():
    """Verify filter_block_edges, detect_pulses_by_snr NaN gaps, and Voronoi lookup."""

    # Single narrow block [10.0, 10.2] should drop only one edge, preserving the step near 10
    kept = filter_block_edges([0.0, 10.0, 10.2, 20.0], merge_threshold=0.5, mode='full')
    assert len(kept) == 3
    assert kept[0] == 0.0 and kept[-1] == 20.0
    assert kept[1] in (10.0, 10.2)

    # Unpinned edge crowding a protected point must be dropped in full mode
    kept_prot = filter_block_edges(
        [0.0, 9.9, 20.0], merge_threshold=0.5, protected=[10.0], mode='full'
    )
    assert np.allclose(kept_prot, [0.0, 10.0, 20.0])

    # NaN gap block must close an open pulse rather than swallowing or dropping it
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    re_snr = np.array([0.0, 6.0, np.nan, 0.0])
    pstart, pstop = detect_pulses_by_snr(re_snr, edges, sigma=3.0)
    assert np.allclose(pstart, [1.0])
    assert np.allclose(pstop, [2.0])

    # Trailing pulse followed by NaN gap at end is preserved (closed by gap)
    re_snr_end = np.array([0.0, 6.0, np.nan])
    pstart2, pstop2 = detect_pulses_by_snr(re_snr_end, edges[:4], sigma=3.0)
    assert np.allclose(pstart2, [1.0])
    assert np.allclose(pstop2, [2.0])

    # Non-monotonic bkg_integral still raises ValueError on direct call
    with pytest.raises(ValueError, match='strictly increasing'):
        time_rescaling_bblock([1.0, 2.0, 3.0], bkg_integral=lambda t: -(t**2))


def test_binned_bblock_avoids_outer_half_cell_false_blocks_and_keeps_real_edge_pulse():
    """Verify binned (>1e4 counts) flat noise does not trigger spurious outer blocks."""

    rng = np.random.default_rng(12345)
    bins = np.linspace(0.0, 200.0, 401)
    multi_block_count = 0
    for seed in range(25):
        cts = rng.poisson(50.0, size=400)
        sig = pgSignal.frombin(cts, bins, random_seed=seed)
        sig.bblock(p0=0.05)
        if sig.nblock > 1:
            multi_block_count += 1
    # Before BoundedEvents fix this was ~25/25 (99%); expected rate is ~p0 (~1-3 / 25)
    assert multi_block_count <= 6

    # Real narrow pulse in the very first bin must still be detected cleanly
    cts_pulse = np.full(400, 50)
    cts_pulse[0] = 200
    sig_p = pgSignal.frombin(cts_pulse, bins, random_seed=42)
    sig_p.bblock(p0=0.05)
    assert sig_p.nblock >= 2
    assert sig_p.edges[1] == pytest.approx(0.5, abs=1e-9)

    # Observed leading/trailing zero-count bin in a low-count-per-bin curve (mean 2/bin,
    # total > 1e4 so binned branch runs) must not bypass ncp_prior to force an edge block
    cts_zero_edge = np.full(5500, 2)
    cts_zero_edge[0] = 0
    cts_zero_edge[-1] = 0
    bins_sparse = np.linspace(0.0, 550.0, 5501)
    sig_z = pgSignal.frombin(cts_zero_edge, bins_sparse, random_seed=42)
    sig_z.bblock(p0=0.05)
    assert sig_z.nblock == 1
    pp_z = ppSignal.frombin(cts_zero_edge, np.full(5500, 2), bins_sparse, random_seed=42)
    pp_z.bblock(p0=0.05)
    assert pp_z.nblock == 1


def test_indices_in_intervals_accepts_ndarray():
    """Verify indices_in_intervals accepts a 2-D NumPy interval array."""

    idx = indices_in_intervals([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], np.array([[0.5, 2.5]]))
    assert np.array_equal(idx, [0, 1, 2])


def test_pgsignal_two_point_basefit_and_caller_array_isolation():
    """Verify 2-point basefit succeeds cleanly and pgSignal copies caller arrays."""

    bins20 = np.linspace(0.0, 20.0, 21)
    cts_2pt = np.zeros(20)
    cts_2pt[0] = 1.0
    cts_2pt[1] = 2.0
    sig_2pt = pgSignal.frombin(cts_2pt, bins20, random_seed=42)
    sig_2pt.basefit()
    assert np.all(np.isfinite(sig_2pt.bak))
    assert sig_2pt.bcts_err is None

    bins_mut = np.array([0.0, 1.0, 2.0, 3.0])
    exp_mut = np.array([0.9, 0.9, 0.9])
    ts_mut = np.array([0.5, 1.5])
    sig_copy = pgSignal(ts_mut, bins_mut, exp=exp_mut)
    bins_mut[:] = 999.0
    exp_mut[:] = 0.01
    ts_mut[:] = -100.0
    assert sig_copy.bins[0] == 0.0
    assert sig_copy.exp[0] == 0.9
    assert sig_copy.ts[0] == 0.5


def test_ggsignal_rejects_inf_masks_gap_snr_and_empty_tau_diagnostic(tmp_path):
    """Verify ggSignal rejects non-finite inf, masks gap re_snr, and handles empty tau plots."""

    bins5 = np.arange(6, dtype=float)
    with pytest.raises(ValueError, match='inf'):
        ggSignal([1.0, np.inf, 1.0, 1.0, 1.0], np.ones(5), bins5)

    ncts_gap = np.array([1.0, 1.0, np.nan, 1.0, 1.0])
    gsig = ggSignal(ncts_gap, np.ones(5), bins5)
    gsig.loop(p0=0.05, sigma=3)
    gap_blocks = indices_in_intervals(gsig.edges[:-1], gsig.edges[1:], gsig.gap_int)
    assert np.all(np.isnan(gsig.re_snr[gap_blocks]))

    bins20 = np.linspace(0.0, 20.0, 21)
    sig_empty = pgSignal([], bins20)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        sig_empty.loop(p0=0.05, sigma=3, deg=0)
    sig_empty.save_tau_diagnostic(str(tmp_path / 'tau_empty'))
    assert (tmp_path / 'tau_empty' / 'signal_tau.pdf').exists()


def test_ppsignal_duplicate_timestamps_and_bounded_events_all_cells():
    """Verify repeated photon timestamps retain counts and BoundedEvents keeps all boundaries."""

    t_grid = np.arange(0.5, 60.0)
    ts_dup = np.repeat(t_grid, [1] * 25 + [12] * 10 + [1] * 25)
    sig_dup = ppSignal(ts_dup, t_grid, np.arange(61, dtype=float))
    sig_dup.loop()
    assert sig_dup.pulse == [[25.0, 35.0]]

    # time-rescaled unbinned branch must also preserve event multiplicity
    edges_rescaled = time_rescaling_bblock(ts_dup, cts=None, bkg_integral=lambda x: 2.0 * x)
    assert len(edges_rescaled) >= 4

    # BoundedEvents with every cell as its own block must keep the first interior boundary
    edges_2 = BoundedEvents(t_min=0.0, t_max=2.0).fit([0.5, 1.5], [20, 12000])
    assert np.allclose(edges_2, [0.0, 1.0, 2.0])

    sig_spike = ppSignal.frombin([20, 12000, 20], [20, 20, 20], np.arange(4, dtype=float))
    sig_spike.loop()
    assert np.allclose(sig_spike.edges, [0.0, 1.0, 2.0, 3.0])
    assert sig_spike.pulse == [[1.0, 2.0]]


def test_ggsignal_zero_error_bins_and_pgsignal_repeated_loop_isolation(tmp_path):
    """Verify ggSignal excludes zero-error/NaN bins consistently and pgSignal.loop resets state."""

    sig_gg = ggSignal([1, 1, 100, 1, 1], [1, 1, 0, 1, 1], np.arange(6, dtype=float))
    sig_gg.loop()
    assert np.allclose(sig_gg.re_ncts, [4.0])
    assert np.allclose(sig_gg.re_ncts_err, [2.0])
    assert np.allclose(sig_gg.re_exp, [4.0])
    assert np.allclose(sig_gg.re_snr, [2.0])

    # single-sided NaN gap must yield NaN for both re_ncts and re_ncts_err with zero valid exposure
    sig_nan_err = ggSignal([1.0, 2.0, 3.0], [1.0, np.nan, 1.0], np.arange(4, dtype=float))
    sig_nan_err.loop()
    gap_blk = np.isnan(sig_nan_err.re_snr)
    assert np.any(gap_blk)
    assert np.all(np.isnan(sig_nan_err.re_ncts[gap_blk]))
    assert np.all(np.isnan(sig_nan_err.re_ncts_err[gap_blk]))
    assert np.allclose(sig_nan_err.re_exp[gap_blk], 0.0)

    sig_nan_cts = ggSignal([1.0, np.nan, 3.0], [1.0, 1.0, 1.0], np.arange(4, dtype=float))
    sig_nan_cts.loop()
    gap_blk2 = np.isnan(sig_nan_cts.re_snr)
    assert np.any(gap_blk2)
    assert np.all(np.isnan(sig_nan_cts.re_ncts[gap_blk2]))
    assert np.all(np.isnan(sig_nan_cts.re_ncts_err[gap_blk2]))
    assert np.allclose(sig_nan_cts.re_exp[gap_blk2], 0.0)

    # all-zero-error ggSignal.save() must not emit RuntimeWarning on division by zero exposure
    sig_all_zero = ggSignal([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], np.arange(4, dtype=float))
    sig_all_zero.loop()
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        sig_all_zero.save(str(tmp_path / 'gg_all_zero'))
    assert (tmp_path / 'gg_all_zero' / 'signal.pdf').exists()

    cts = np.random.default_rng(37).poisson(110, 100)
    cts[44:50] += 28
    bins = np.arange(101, dtype=float)

    sig_reused = pgSignal.frombin(cts, bins, random_seed=42)
    sig_reused.loop(sigma=3, deg=0)
    sig_reused.loop(sigma=8, deg=0)

    sig_fresh = pgSignal.frombin(cts, bins, random_seed=42)
    sig_fresh.loop(sigma=8, deg=0)

    assert np.allclose(sig_reused.bcts, sig_fresh.bcts)
    assert np.allclose(sig_reused.edges, sig_fresh.edges)
    assert sig_reused.pulse == sig_fresh.pulse
