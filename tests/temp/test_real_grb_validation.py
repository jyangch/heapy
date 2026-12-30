"""End-to-end Haar MVT validation tests on bundled and local real-GRB datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from heapy.auto.signal import pgSignal
from heapy.temp.mvt import MVT, pgMVT

INPUT_ROOT = Path(__file__).resolve().parent / 'input'
OUT_ROOT = Path(__file__).resolve().parent / 'output'
REAL_GRBS = [
    '080730B',
    '110213A',
    '120119A',
    '211211A',
    '230307A',
]


def test_real_grb_benchmark_runs_end_to_end_via_mvt_class():
    """Run live heapy.temp.mvt.MVT on the bundled nrbutler/mvt real GRB light curve."""

    data_path = INPUT_ROOT / 'grb_lc.txt.gz'
    time, rate, rate_err = np.loadtxt(data_path, unpack=True, usecols=(0, 2, 3))

    mvt = MVT(rate, rate_err, dt=1.0e-4, time=time)
    res = mvt.calculate()

    assert res['method'] == 'haar'
    assert res['is_upper_limit'] is False
    assert res['mvt'] == pytest.approx(2.205705540343821)
    assert res['mvt_err_lo'] == pytest.approx(0.21935702713108172)
    assert res['mvt_err_hi'] == pytest.approx(0.21935702713108172)
    assert res['diag']['mode'] == 'nrbutler2025'
    assert res['diag']['tbeta'] == pytest.approx(0.8705088152093676)
    assert 'drop_nonfinite' not in res['diag']


def test_pgsignal_to_pgmvt_end_to_end_high_met_synthetic_grb():
    """Run live pgSignal -> pgMVT on a high-MET synthetic GRB light curve."""

    rng = np.random.default_rng(42)
    met0 = 2.4e8
    dt = 0.008
    n = 2048
    bins = met0 + np.arange(n + 1, dtype=float) * dt
    t_rel = 0.5 * (bins[:-1] + bins[1:]) - met0

    bkg_rate = 1200.0 + 5.0 * t_rel
    pulse_rate = 4500.0 * np.exp(-0.5 * ((t_rel - 8.0) / 0.08) ** 2) + 2500.0 * np.exp(
        -0.5 * ((t_rel - 8.35) / 0.04) ** 2
    )
    cts = rng.poisson((bkg_rate + pulse_rate) * dt)

    sig = pgSignal.frombin(cts, bins)
    sig.loop(p0=0.05, sigma=3, deg=1)

    mvt = pgMVT.from_pgsignal(sig)
    res = mvt.calculate()

    assert res['method'] == 'haar'
    assert np.isfinite(res['mvt'])
    assert res['mvt'] > 0.0
    assert res['diag']['mode'] == 'nrbutler2025'


_LOCAL_GRBS = [
    grb
    for grb in REAL_GRBS
    if (OUT_ROOT / grb / 'pgsignal_current' / 'pgsignal_background_arrays.npz').exists()
]


@pytest.mark.local_data
@pytest.mark.parametrize(
    'grb_name',
    _LOCAL_GRBS
    or [
        pytest.param(
            None,
            marks=pytest.mark.skip(reason='Optional GRB arrays missing from tests/temp/output'),
            id='no-local-data',
        )
    ],
)
def test_saved_real_grb_arrays_recompute_haar_mvt_consistently(grb_name):
    """Recompute local Haar estimates and compare them with saved diagnostics."""

    out_dir = OUT_ROOT / grb_name / 'pgsignal_current'
    summary = json.loads((out_dir / 'pgsignal_mvt_summary.json').read_text())
    saved_mvt = json.loads((out_dir / 'mvt' / 'mvt_res.json').read_text())
    arrays = np.load(out_dir / 'pgsignal_background_arrays.npz')

    twin = saved_mvt['analysis_window']['twin']
    mvt = MVT(arrays['net'], arrays['net_err'], bins=arrays['bins'])
    res = mvt.calculate(twin=twin)

    assert res['method'] == 'haar'
    assert res['diag']['mode'] == 'nrbutler2025'
    assert res['is_upper_limit'] is summary['is_upper_limit']
    assert res['mvt'] == pytest.approx(summary['mvt'], rel=1e-9)
    assert res['mvt_err_lo'] == pytest.approx(summary['mvt_err_lo'], rel=1e-9)
    assert res['mvt_err_hi'] == pytest.approx(summary['mvt_err_hi'], rel=1e-9)
    assert 'drop_nonfinite' not in res['diag']
    assert 'first_dropped_tau' not in res['diag']
    assert 'first_noise_spike_tau' not in res['diag']
