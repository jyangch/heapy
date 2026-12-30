"""Check shared light-curve records and legacy instance compatibility."""

from dataclasses import fields
import pickle

import numpy as np
import pytest

from heapy.pipe.batpipe import BatCurveResult, batPipe
from heapy.pipe.event import Event
from heapy.pipe.image import Image, swiftImage
from heapy.pipe.pipe_util import (
    ExposureRebinCurveResult,
    RebinCurveResult,
    clear_curve_result,
)


def _make_sample_rebin_kwargs(n_bins=3, *, net_rates=None):
    """Build valid keyword arguments for RebinCurveResult."""

    edges = np.column_stack((np.arange(n_bins, dtype=float), np.arange(1, n_bins + 1, dtype=float)))
    rebinsize = edges[:, 1] - edges[:, 0]
    rates = (
        np.asarray(net_rates, dtype=float)
        if net_rates is not None
        else np.linspace(-1.0, 2.0, n_bins)
    )
    errs = np.full(n_bins, 0.5, dtype=float)

    return {
        'lc_rebin_list': edges,
        'lc_net_rects': rates * rebinsize,
        'lc_net_rects_err': errs * rebinsize,
        'lc_retime': np.mean(edges, axis=1),
        'lc_rebinsize': rebinsize,
        'lc_retime_err': 0.5 * rebinsize,
        'lc_net_rerate': rates,
        'lc_net_rerate_err': errs,
        'lc_retime_step': edges.flatten(),
        'lc_net_rerate_step': np.repeat(rates, 2),
    }


def _make_sample_exposure_rebin_kwargs(n_bins=3):
    """Build valid keyword arguments for ExposureRebinCurveResult."""

    kwargs = _make_sample_rebin_kwargs(n_bins=n_bins)
    kwargs.update(
        {
            'lc_reexps': np.ones(n_bins, dtype=float),
            'lc_src_rects': np.full(n_bins, 5.0, dtype=float),
            'lc_src_rects_err': np.full(n_bins, np.sqrt(5.0), dtype=float),
            'lc_bkg_rebcts': np.full(n_bins, 2.0, dtype=float),
            'lc_bkg_rebcts_err': np.full(n_bins, 0.4, dtype=float),
        }
    )

    return kwargs


def _make_sample_bat_kwargs():
    """Build valid BatCurveResult kwargs with a NaN gap bin and negative net rate."""

    edges = np.array([0.0, 1.0, 2.0, 5.0, 6.0], dtype=float)
    bin_list = np.column_stack((edges[:-1], edges[1:]))
    rates = np.array([-0.5, 2.0, np.nan, 0.0], dtype=float)
    errs = np.array([0.2, 0.3, np.nan, 0.0], dtype=float)

    return {
        'lcfile': '/tmp/grb.lc',
        'ngoodpix': 1000,
        '_extracted_lc_params': ((0.0, 6.0), 1.0, (15.0, 350.0), 1000.0),
        'lc_time': np.mean(bin_list, axis=1),
        'lc_bins': edges,
        'lc_bin_list': bin_list,
        'lc_net_rate': rates,
        'lc_net_rate_err': errs,
        'lc_net_cts': rates * 1.0,
        'lc_net_cts_err': errs * 1.0,
        'lc_net_crate': np.nancumsum(rates),
    }


def test_curve_result_dataclasses_schema_validation_and_clear():
    """Verify curve result field schemas, validation boundaries, and cleanup."""

    assert len(fields(RebinCurveResult)) == 10
    assert len(fields(ExposureRebinCurveResult)) == 15
    assert len(fields(BatCurveResult)) == 11
    assert not hasattr(Image, '_DERIVED_LC_ATTRS')
    assert not hasattr(batPipe, '_LC_ATTRS')

    rebin_kw = _make_sample_rebin_kwargs(net_rates=[-2.0, 0.0, 3.0])
    res_rebin = RebinCurveResult(**rebin_kw)
    assert res_rebin.lc_rebin_list is rebin_kw['lc_rebin_list']
    assert vars(res_rebin)['lc_net_rerate'] is rebin_kw['lc_net_rerate']

    # kw_only=True rejects positional construction, frozen=True blocks rebinding, eq=False avoids array truthiness
    with pytest.raises(TypeError):
        RebinCurveResult(*rebin_kw.values())
    with pytest.raises(AttributeError):
        res_rebin.lc_retime = np.array([0.0])
    res_rebin_2 = RebinCurveResult(**rebin_kw)
    assert (res_rebin == res_rebin_2) is False

    # Missing required field fails loudly
    missing_kw = dict(rebin_kw)
    missing_kw.pop('lc_net_rerate_step')
    with pytest.raises(TypeError):
        RebinCurveResult(**missing_kw)

    # Bad rebin shapes/values fail validation
    bad_empty = _make_sample_rebin_kwargs(n_bins=0)
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_empty)

    bad_neg_err = dict(rebin_kw)
    bad_neg_err['lc_net_rerate_err'] = np.array([0.5, -0.1, 0.5])
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_neg_err)

    bad_nonfinite = dict(rebin_kw)
    bad_nonfinite['lc_net_rerate'] = np.array([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        RebinCurveResult(**bad_nonfinite)

    exp_kw = _make_sample_exposure_rebin_kwargs()
    res_exp = ExposureRebinCurveResult(**exp_kw)
    assert len(vars(res_exp)) == 15

    bad_exp = dict(exp_kw)
    bad_exp['lc_reexps'] = np.array([1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        ExposureRebinCurveResult(**bad_exp)

    # BatCurveResult allows NaN gaps and negative rates but rejects +/-inf
    bat_kw = _make_sample_bat_kwargs()
    res_bat = BatCurveResult(**bat_kw)
    assert np.isnan(res_bat.lc_net_rate[2])
    assert res_bat.lc_net_rate[0] == -0.5

    bad_inf = dict(bat_kw)
    bad_inf['lc_net_rate'] = np.array([1.0, np.inf, np.nan, 0.0])
    with pytest.raises(ValueError):
        BatCurveResult(**bad_inf)

    bad_neg_bat_err = dict(bat_kw)
    bad_neg_bat_err['lc_net_rate_err'] = np.array([0.1, -0.2, np.nan, 0.1])
    with pytest.raises(ValueError):
        BatCurveResult(**bad_neg_bat_err)

    # clear_curve_result clears all 15 inherited fields while preserving unrelated lc_factor
    class Dummy:
        pass

    holder = Dummy()
    holder.lc_factor = np.array([1.2, 1.3])
    holder.__dict__.update(vars(res_exp))
    for field in fields(ExposureRebinCurveResult):
        assert hasattr(holder, field.name)
    clear_curve_result(holder, ExposureRebinCurveResult)
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(holder, field.name)
    assert hasattr(holder, 'lc_factor')


def test_legacy_plain_instance_and_pickle_roundtrip():
    """Verify legacy plain-attribute instances read, clear, and pickle cleanly."""

    # Simulate legacy unpickled Image / Event / batPipe objects without any key registry
    legacy_img = object.__new__(swiftImage)
    exp_kw = _make_sample_exposure_rebin_kwargs()
    legacy_img.__dict__.update(exp_kw)
    legacy_img.lc_factor = np.array([1.2, 1.3, 1.4])
    assert np.array_equal(legacy_img.lc_rebin_list, exp_kw['lc_rebin_list'])

    restored_img = pickle.loads(pickle.dumps(legacy_img))
    assert np.array_equal(restored_img.lc_net_rerate, exp_kw['lc_net_rerate'])
    assert np.array_equal(restored_img.lc_factor, legacy_img.lc_factor)

    restored_img.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(restored_img, field.name)
    assert not hasattr(restored_img, 'lc_factor')

    legacy_ev = object.__new__(Event)
    legacy_ev._bs_ignore = [1.0, 2.0]
    legacy_ev.__dict__.update(exp_kw)
    assert legacy_ev.bs_ignore == [1.0, 2.0]
    restored_ev = pickle.loads(pickle.dumps(legacy_ev))
    restored_ev.lc_binsize = 2.0
    for field in fields(ExposureRebinCurveResult):
        assert not hasattr(restored_ev, field.name)

    legacy_bat = object.__new__(batPipe)
    bat_kw = _make_sample_bat_kwargs()
    rebin_kw = _make_sample_rebin_kwargs()
    legacy_bat.__dict__.update(bat_kw)
    legacy_bat.__dict__.update(rebin_kw)
    restored_bat = pickle.loads(pickle.dumps(legacy_bat))
    assert np.array_equal(restored_bat.lc_time, bat_kw['lc_time'])
    assert np.array_equal(restored_bat.lc_rebin_list, rebin_kw['lc_rebin_list'])

    restored_bat.lc_binsize = 2.0
    for field in fields(BatCurveResult):
        assert not hasattr(restored_bat, field.name)
    for field in fields(RebinCurveResult):
        assert not hasattr(restored_bat, field.name)
