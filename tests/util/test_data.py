"""Regression tests for data manipulation, rebinning, interval, and peak utilities."""

import warnings

import numpy as np
import pytest

from heapy.util.data import (
    find_peak,
    format_err_latex,
    generate_asymmetric_gaussian,
    get_items_by_idx,
    indices_in_intervals,
    intersection,
    multi_rebin,
    parse_bin_grid,
    rebin,
    scale_of_one,
    simulate_peak_rate,
    split_bool_mask,
)


def test_rebin_cstat_uses_unscaled_bcts_and_backscale():
    """Verify cstat rebin passes raw bcts and backscale to Li & Ma significance."""

    bins = np.column_stack([np.arange(0.0, 4.0), np.arange(1.0, 5.0)])
    cts = np.array([5.0, 5.0, 5.0, 5.0])
    bcts = np.array([100.0, 100.0, 100.0, 100.0])

    # True ppsig(5, 100, 0.01) = 2.817 >= 2.5, whereas buggy ppsig(5, 1, 1) = 1.706 < 2.5
    new_bins, new_cts, _, _, _ = rebin(
        bins, 'cstat', cts, bcts=bcts, min_sigma=2.5, min_evt=1.0, backscale=0.01
    )

    assert len(new_bins) == 4
    assert np.allclose(new_cts, cts)


def test_rebin_gstat_zero_error_preserves_tail_bins():
    """Verify zero-error gstat bins do not drop the entire tail via NaN comparisons."""

    bins = np.column_stack([np.arange(0.0, 3.0), np.arange(1.0, 4.0)])
    cts = np.zeros(3)
    cts_err = np.zeros(3)

    new_bins, new_cts, _, _, _ = rebin(
        bins, 'gstat', cts, cts_err=cts_err, min_sigma=1.0, min_evt=0
    )

    assert len(new_bins) == 1
    assert np.allclose(new_bins[0], [0.0, 3.0])
    assert np.allclose(new_cts, [0.0])

    kept_bins, kept_cts, _, _, _ = rebin(
        bins, 'gstat', cts, cts_err=cts_err, min_sigma=-np.inf, min_evt=0
    )
    assert len(kept_bins) == 3
    assert np.allclose(kept_cts, [0.0, 0.0, 0.0])


def test_multi_rebin_resets_criteria_preserves_inputs_and_uses_backscale():
    """Verify multi_rebin re-evaluates all datasets each step and does not mutate caller lists."""

    bins = np.column_stack([np.arange(0.0, 4.0), np.arange(1.0, 5.0)])
    # Dataset 0 passes at bin 0 (net=+5), then drops negative at bin 1 (net=-10), recovers at bin 2
    cts0 = np.array([5.0, -15.0, 20.0, 10.0])
    err0 = np.array([1.0, 1.0, 1.0, 1.0])
    # Dataset 1 fails at bin 0, passes at bin 1, passes at bin 2
    cts1 = np.array([0.0, 10.0, 10.0, 10.0])
    err1 = np.array([1.0, 1.0, 1.0, 1.0])

    min_sigma_list = [2.0, 2.0]
    min_evt_list = [None, 1.0]
    backscale_list = [None, None]
    new_bins, _, _, _, _ = multi_rebin(
        bins,
        ['gstat', 'gstat'],
        [cts0, cts1],
        cts_err_list=[err0, err1],
        min_sigma_list=min_sigma_list,
        min_evt_list=min_evt_list,
        backscale_list=backscale_list,
    )

    # Caller lists must remain unmodified
    assert min_evt_list == [None, 1.0]
    assert backscale_list == [None, None]
    # Must not emit [0, 2] where dataset 0 has negative net counts (-10)
    assert np.allclose(new_bins[0], [0.0, 3.0])

    # Verify cstat backscale in multi_rebin as well
    new_bins_cs, _, _, _, _ = multi_rebin(
        bins,
        ['cstat'],
        [np.full(4, 5.0)],
        bcts_list=[np.full(4, 100.0)],
        min_sigma_list=[2.5],
        min_evt_list=[1.0],
        backscale_list=[0.01],
    )
    assert len(new_bins_cs) == 4

    with pytest.raises(ValueError, match='empty'):
        multi_rebin(bins, [], [])

    with pytest.raises(ValueError, match='unsupported stat'):
        rebin(bins, 'bad_stat', np.ones(4))


def test_intersection_handles_overlapping_intervals_and_ndarrays():
    """Verify intersection merges overlapping intervals before intersecting."""

    assert intersection([[0, 10], [1, 3]], [[0, 2], [4, 6]]) == [[0, 2], [4, 6]]
    assert intersection([[0, 10], [2, 5]], [[3, 8]]) == [[3, 8]]
    assert intersection(np.array([[0, 5]]), np.array([[2, 8]])) == [[2, 5]]


def test_find_peak_binned_handles_nan_gaps_and_validates_inputs():
    """Verify binned find_peak ignores NaN gap bins and validates dt/ts/counts."""

    edges = np.arange(0.0, 6.0)
    counts = np.array([1.0, np.nan, 100.0, 1.0, 1.0])
    t1, t2, peak_cts, peak_rate = find_peak(1.0, mode='binned', edges=edges, counts=counts)

    assert (t1, t2) == (2.0, 3.0)
    assert np.isclose(peak_cts, 100.0)
    assert np.isclose(peak_rate, 100.0)

    with pytest.raises(ValueError, match='dt'):
        find_peak(-1.0, mode='unbinned', ts=[1.0, 2.0])

    with pytest.raises(ValueError, match='finite'):
        find_peak(1.0, mode='unbinned', ts=[np.nan, 1.0])

    with pytest.raises(ValueError, match=r'empty|at least'):
        find_peak(1.0, mode='binned', edges=[0.0], counts=[])


def test_simulate_peak_rate_handles_nonpositive_resamples_and_bkg_nans():
    """Verify weak-signal non-positive resamples and NaN background gaps do not poison output."""

    edges = np.arange(0.0, 6.0)
    counts = np.array([5.0, 5.0, 8.0, 5.0, 5.0])
    bkg = np.full(5, 5.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        peak_rate, bias, spread = simulate_peak_rate(
            1.0, edges=edges, counts=counts, bkg_counts=bkg
        )

    assert peak_rate == pytest.approx(3.0)
    assert np.isfinite(bias)
    assert np.isfinite(spread)
    assert spread > 0.0
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    # Gap marked only in bkg_counts should also be treated as empty
    bkg_gap = bkg.copy()
    bkg_gap[0] = np.nan
    peak_gap, bias_gap, spread_gap = simulate_peak_rate(
        1.0, edges=edges, counts=counts, bkg_counts=bkg_gap
    )
    assert peak_gap == pytest.approx(3.0)
    assert np.isfinite(bias_gap) and np.isfinite(spread_gap)


def test_misc_util_data_edge_cases():
    """Verify get_items_by_idx, scale_of_one, split_bool_mask, format_err_latex, and gaussian."""

    assert get_items_by_idx([1, 2, 3], []) == []
    assert get_items_by_idx([[1, 2], [3]], [0]) == [[1, 2]]
    picked = get_items_by_idx([1, 'a'], [0])
    assert picked == [1] and isinstance(picked[0], int)

    scaled_a = scale_of_one([np.nan], [1.0, 2.0])
    scaled_b = scale_of_one([1.0, 2.0], [np.nan])
    assert np.allclose(scaled_a[1], scaled_b[0])

    with pytest.raises(ValueError, match='seq_min'):
        scale_of_one([-5.0, -1.0], seq_min=0)

    assert split_bool_mask([False, True, False], [0, 1, 2], selection_value=True) == [(1, 1)]

    with pytest.raises(ValueError, match='finite'):
        format_err_latex(np.nan, 0.1, 0.1)

    with pytest.raises(ValueError, match='non-negative'):
        generate_asymmetric_gaussian(0.0, -1.0, 1.0, 10)


def test_rebin_pgstat_zero_bkg_err_find_peak_neg_gap_and_subnormal_latex():
    """Verify pgstat zero bkg_err merges safely, find_peak skips pure-NaN gaps, subnormal latex ok."""

    # pgstat with zero bkg_err on bin 0 must merge forward rather than crash in pgsig
    bins = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    rb, rc, _, _, _ = rebin(
        bins,
        'pgstat',
        [0.0, 10.0, 10.0],
        bcts=[0.0, 2.0, 2.0],
        bcts_err=[0.0, 0.5, 0.5],
        min_sigma=2.0,
    )
    assert rb.tolist() == [[0.0, 2.0], [2.0, 3.0]]
    assert np.allclose(rc, [10.0, 10.0])

    # multi_rebin pgstat with zero bkg_err
    m_bins, _, _, _, _ = multi_rebin(
        bins,
        ['pgstat'],
        [np.array([0.0, 10.0, 10.0])],
        bcts_list=[np.array([0.0, 2.0, 2.0])],
        bcts_err_list=[np.array([0.0, 0.5, 0.5])],
        min_sigma_list=[2.0],
    )
    assert m_bins.tolist() == [[0.0, 2.0], [2.0, 3.0]]

    # find_peak(mode='binned') must NOT pick a pure-NaN gap window over negative net counts
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    counts = np.array([-5.0, np.nan, np.nan, -3.0])
    t1, t2, peak_cts, _ = find_peak(2.0, mode='binned', edges=edges, counts=counts)
    assert (t1, t2) == (2.0, 4.0)
    assert peak_cts == pytest.approx(-3.0)

    # simulate_peak_rate with >16% non-positive draws must emit no -inf - (-inf) warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rate, bias, spread = simulate_peak_rate(
            1.0, np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0]), bkg_counts=np.array([10.0, 10.0])
        )
    assert rate < 0 and np.isnan(bias) and np.isnan(spread)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    # format_err_latex on float64 subnormal 5e-324 must not produce inf/nan
    latex_str = format_err_latex(5e-324, 0.0, 0.0)
    assert 'inf' not in latex_str.lower() and 'nan' not in latex_str.lower()

    # split_bool_mask rejects mismatched lengths or non-1D inputs
    with pytest.raises(ValueError, match='equal length'):
        split_bool_mask([True, False], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match='1-D'):
        split_bool_mask([[True, False]], [[1.0, 2.0]])


def test_find_peak_binned_respects_single_and_multiple_intervals():
    """Verify binned find_peak ignores out-of-window background spikes."""

    edges = np.arange(-10.0, 20.5, 0.5)
    counts = np.zeros(edges.size - 1, dtype=float)
    # large noise spike outside burst intervals [-8.0, -7.0]
    counts[(edges[:-1] >= -8.0) & (edges[1:] <= -7.0)] = 100.0
    # true burst peak inside [5.0, 10.0]
    counts[(edges[:-1] >= 6.0) & (edges[1:] <= 7.0)] = 40.0
    # secondary precursor peak inside [0.0, 2.0]
    counts[(edges[:-1] >= 0.5) & (edges[1:] <= 1.5)] = 25.0

    # without intervals, the background spike wins
    assert find_peak(1.0, mode='binned', edges=edges, counts=counts)[:2] == (-8.0, -7.0)

    # single interval picks the true burst peak
    t1, t2, cts, rate = find_peak(
        1.0, mode='binned', edges=edges, counts=counts, intervals=(5.0, 10.0)
    )
    assert (t1, t2) == (6.0, 7.0)
    assert np.isclose(cts, 80.0)
    assert np.isclose(rate, 80.0)

    # disjoint precursor + main intervals ignore both the spike and inter-episode gap
    t1, t2, cts, _ = find_peak(
        1.0, mode='binned', edges=edges, counts=counts, intervals=[(0.0, 2.0), (5.0, 10.0)]
    )
    assert (t1, t2) == (6.0, 7.0)
    assert np.isclose(cts, 80.0)


def test_simulate_peak_rate_respects_intervals_in_resamples():
    """Verify simulated peak bias drops when noisy out-of-burst background is excluded."""

    edges = np.arange(-50.0, 50.1, 0.1)
    bkg = np.full(edges.size - 1, 20.0, dtype=float)
    cts = bkg.copy()
    in_burst = (edges[:-1] >= 2.0) & (edges[1:] <= 2.5)
    cts[in_burst] += 8.0

    rate_all, bias_all, _ = simulate_peak_rate(0.5, edges=edges, counts=cts, bkg_counts=bkg)
    rate_win, bias_win, _ = simulate_peak_rate(
        0.5, edges=edges, counts=cts, bkg_counts=bkg, intervals=(0.0, 5.0)
    )

    assert rate_win > 0
    assert bias_win < bias_all
    assert np.isclose(rate_win, rate_all)


def test_find_peak_intervals_validation():
    """Verify invalid or empty-fit intervals raise ValueError loudly."""

    edges = np.arange(0.0, 10.5, 0.5)
    counts = np.ones(edges.size - 1, dtype=float)

    with pytest.raises(ValueError, match='t_start < t_stop'):
        find_peak(1.0, mode='binned', edges=edges, counts=counts, intervals=(5.0, 2.0))

    with pytest.raises(ValueError, match='no candidate window'):
        find_peak(2.0, mode='binned', edges=edges, counts=counts, intervals=(1.0, 2.0))

    with pytest.raises(ValueError, match='no candidate window'):
        find_peak(2.0, mode='unbinned', ts=[1.1, 1.2, 1.3], intervals=(1.0, 2.0))


def test_find_peak_unbinned_intervals_left_clamped():
    """Verify unbinned find_peak handles photons near interval start and excludes outside spikes."""

    ts = np.array([0.1, 0.11, 0.12, 0.13, 0.14, 1.1, 1.2, 1.3])
    t1, t2, cts, rate = find_peak(1.0, mode='unbinned', ts=ts, intervals=(1.0, 3.0))
    assert np.isclose(t1, 1.0)
    assert np.isclose(t2, 2.0)
    assert cts == 3
    assert np.isclose(rate, 3.0)

    ts_mid = np.array([0.5, 1.2, 1.8, 2.5, 2.6, 2.7])
    t1, t2, cts, _ = find_peak(1.0, mode='unbinned', ts=ts_mid, intervals=(1.0, 3.0))
    assert np.isclose(t1, 1.7)
    assert np.isclose(t2, 2.7)
    assert cts == 4

    # exact boundary photons must not be lost to float rounding
    t1, t2, cts, rate = find_peak(1.0, mode='unbinned', ts=[0.1], intervals=(0.1, 1.1))
    assert t1 == 0.1
    assert t2 == 1.1
    assert cts == 1
    assert np.isclose(rate, 1.0)

    t1, t2, cts, _ = find_peak(0.2, mode='unbinned', ts=[0.05, 0.1, 0.3], intervals=(0.1, 0.3))
    assert t1 == 0.1
    assert t2 == 0.3
    assert cts == 2

    t1, t2, cts, _ = find_peak(1.0, mode='unbinned', ts=[0.1, 0.2, 0.3, 1.8], intervals=(0.0, 2.0))
    assert (t1, t2, cts) == (0.0, 1.0, 3)


def test_parse_bin_grid_and_indices_in_intervals():
    """Verify parse_bin_grid derives 5-tuple grid and rejects invalid bins/exp."""

    bins, lbins, rbins, binsize, exp = parse_bin_grid([0, 1, 3, 6], n_counts=3)
    assert np.array_equal(bins, [0.0, 1.0, 3.0, 6.0])
    assert np.array_equal(lbins, [0.0, 1.0, 3.0])
    assert np.array_equal(rbins, [1.0, 3.0, 6.0])
    assert np.array_equal(binsize, [1.0, 2.0, 3.0])
    assert np.array_equal(exp, [1.0, 2.0, 3.0])

    _, _, _, _, exp_custom = parse_bin_grid([0, 2, 5], exp=[1.5, 2.5], n_counts=2)
    assert np.array_equal(exp_custom, [1.5, 2.5])

    with pytest.raises(TypeError, match=r'size\(bins\)'):
        parse_bin_grid([0, 1, 2], n_counts=3)
    with pytest.raises(ValueError, match='strictly increasing'):
        parse_bin_grid([0, 2, 2, 3])
    with pytest.raises(ValueError, match='exp'):
        parse_bin_grid([0, 1, 2], exp=[0.0, 0.5])
    with pytest.raises(TypeError, match='exp <= binsize'):
        parse_bin_grid([0, 1, 2], exp=[1.5, 0.5])

    idx = indices_in_intervals(lbins, rbins, [[0.5, 1.5], [5.5, 7.0]])
    assert np.array_equal(idx, [0, 1, 2])
    assert indices_in_intervals(lbins, rbins, []).size == 0


def test_parse_bin_grid_allows_float_roundoff_exposure_and_clamps():
    """Verify full-exposure float roundoff passes and clamps while real over-exposure fails."""

    bins_01 = np.arange(6, dtype=float) * 0.1
    exp_01 = np.full(5, 0.1, dtype=float)
    _, _, _, binsize, exp = parse_bin_grid(bins_01, exp=exp_01, n_counts=5)
    assert np.all(exp <= binsize)
    assert np.allclose(exp, 0.1, rtol=1e-12)

    with pytest.raises(TypeError, match='exp <= binsize'):
        parse_bin_grid(bins_01, exp=np.full(5, 0.105), n_counts=5)
