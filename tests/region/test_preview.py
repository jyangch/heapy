"""Unit tests for event loading, viewport binning, WT strip, and diagnostics."""

import base64
import gzip
import math
import warnings

from astropy.io import fits
import numpy as np
import pytest

from heapy.region import preview as rp
from heapy.region.geometry import RegionSet, RegionShape
from heapy.region.preview import (
    MAX_VIEWPORT_GRID,
    EventDataset,
    WTStripModel,
    WTStripSegment,
    canvas_to_physical,
    compute_centroid,
    compute_preview_diagnostics,
    compute_viewport_image,
    encode_viewport_counts,
    estimate_wt_length_ratio,
    physical_to_canvas,
)
from heapy.util.psf import FXT_PSF_PARAMS, XRT_PSF_PARAMS
from heapy.util.significance import ppsig


def _make_tan_wcs_cols(crpix_x, crpix_y, cdelt_arcsec, ra0=120.0, dec0=25.0):
    """Build pixel-list TAN WCS header cards for X (col 1) and Y (col 2)."""

    cdelt_deg = cdelt_arcsec / 3600.0

    return [
        ('TCTYP1', 'RA---TAN'),
        ('TCRPX1', crpix_x),
        ('TCRVL1', ra0),
        ('TCDLT1', -cdelt_deg),
        ('TCUNI1', 'deg'),
        ('TCTYP2', 'DEC--TAN'),
        ('TCRPX2', crpix_y),
        ('TCRVL2', dec0),
        ('TCDLT2', cdelt_deg),
        ('TCUNI2', 'deg'),
        ('RADESYS', 'ICRS'),
    ]


def _write_evt_fits(
    path,
    *,
    x,
    y,
    time,
    pi,
    tlmin_x=1,
    tlmax_x=1000,
    tlmin_y=1,
    tlmax_y=1000,
    gti=None,
    instrument='XRT',
    telescope='SWIFT',
    datamode='PHOTON',
    tstart=0.0,
    wcs_cards=None,
    detx=None,
    rawx=None,
    extra_cards=None,
    x_tnull=None,
    include_pi=True,
):
    """Write a synthetic EVENTS binary-table FITS file (.fits/.evt/.evt.gz)."""

    cols = [
        fits.Column(name='X', format='E', array=np.asarray(x, dtype=np.float32)),
        fits.Column(name='Y', format='E', array=np.asarray(y, dtype=np.float32)),
        fits.Column(name='TIME', format='D', array=np.asarray(time, dtype=np.float64)),
    ]
    if include_pi:
        cols.append(fits.Column(name='PI', format='J', array=np.asarray(pi, dtype=np.int32)))
    if detx is not None:
        cols.append(fits.Column(name='DETX', format='E', array=np.asarray(detx, dtype=np.float32)))
    if rawx is not None:
        cols.append(fits.Column(name='RAWX', format='E', array=np.asarray(rawx, dtype=np.float32)))

    evt_hdu = fits.BinTableHDU.from_columns(cols, name='EVENTS')
    evt_hdr = evt_hdu.header
    evt_hdr['INSTRUME'] = instrument
    evt_hdr['TELESCOP'] = telescope
    evt_hdr['DATAMODE'] = datamode
    evt_hdr['TSTART'] = float(tstart)
    if tlmin_x is not None:
        evt_hdr['TLMIN1'] = tlmin_x
    if tlmax_x is not None:
        evt_hdr['TLMAX1'] = tlmax_x
    if tlmin_y is not None:
        evt_hdr['TLMIN2'] = tlmin_y
    if tlmax_y is not None:
        evt_hdr['TLMAX2'] = tlmax_y
    if x_tnull is not None:
        evt_hdr.set('TNULL1', x_tnull)
    if wcs_cards is not None:
        for key, value in wcs_cards:
            evt_hdr[key] = value
    if extra_cards is not None:
        for key, value in extra_cards:
            evt_hdr[key] = value

    hdus = [fits.PrimaryHDU(), evt_hdu]
    if gti is not None:
        gti_arr = np.asarray(gti, dtype=np.float64).reshape(-1, 2)
        gti_hdu = fits.BinTableHDU.from_columns(
            [
                fits.Column(name='START', format='D', array=gti_arr[:, 0]),
                fits.Column(name='STOP', format='D', array=gti_arr[:, 1]),
            ],
            name='GTI',
        )
        hdus.append(gti_hdu)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fits.HDUList(hdus).writeto(str(path), overwrite=True)

    return str(path)


def test_viewport_image_hard_cap_clamps_wxt_10000_bin_factor_one(tmp_path):
    """Verify 10000x10000 WXT viewport clamping and exact pixel-canvas alignment."""

    rng = np.random.default_rng(42)
    n_rand = 4999
    xs = np.concatenate(([5000.0], rng.uniform(1.0, 10000.0, size=n_rand)))
    ys = np.concatenate(([5010.0], rng.uniform(1.0, 10000.0, size=n_rand)))
    ts = np.linspace(0.0, 100.0, n_rand + 1)
    pis = rng.integers(50, 400, size=n_rand + 1)

    evt_path = _write_evt_fits(
        tmp_path / 'wxt_syn.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        tlmin_x=1,
        tlmax_x=10000,
        tlmin_y=1,
        tlmax_y=10000,
        gti=[[0.0, 100.0]],
        instrument='WXT',
        telescope='EP',
        datamode='IMAGING',
        wcs_cards=_make_tan_wcs_cols(5000.5, 5000.5, 8.19),
    )

    dataset = EventDataset.from_fits(evt_path)
    assert dataset.x_bounds == (0.5, 10000.5)
    assert dataset.y_bounds == (0.5, 10000.5)
    assert dataset.default_psf_params is None
    assert dataset.is_wt is False

    full_view = compute_viewport_image(dataset, max_grid=2048, bin_factor=1)
    assert full_view['clamped'] is True
    assert full_view['nx'] <= MAX_VIEWPORT_GRID
    assert full_view['ny'] <= MAX_VIEWPORT_GRID
    assert full_view['counts'].shape == (full_view['ny'], full_view['nx'])
    assert full_view['counts'].dtype == np.float32
    assert full_view['n_in_view'] == 5000
    assert full_view['n_filtered'] == 5000

    default_view = compute_viewport_image(dataset, bin_factor=1)
    assert default_view['clamped'] is True
    assert default_view['nx'] <= 512
    assert default_view['ny'] <= 512

    zoom = compute_viewport_image(
        dataset,
        x_range=(4900.5, 5100.5),
        y_range=(4900.5, 5100.5),
        bin_factor=1,
    )
    assert zoom['clamped'] is False
    assert zoom['nx'] == 200
    assert zoom['ny'] == 200
    assert zoom['bin_size'] == 1.0
    assert zoom['x_edges'] == (4900.5, 5100.5)
    assert zoom['y_edges'] == (4900.5, 5100.5)
    assert zoom['counts'].shape == (200, 200)

    col_target = 99
    row_target = 109
    assert zoom['counts'][row_target, col_target] >= 1.0

    width_px = 400.0
    height_px = 400.0
    cx = (col_target + 0.5) * (width_px / zoom['nx'])
    cy = height_px - (row_target + 0.5) * (height_px / zoom['ny'])
    phys_x, phys_y = canvas_to_physical(
        cx, cy, width_px, height_px, zoom['x_edges'], zoom['y_edges']
    )
    assert math.isclose(phys_x, 5000.0, abs_tol=1e-12)
    assert math.isclose(phys_y, 5010.0, abs_tol=1e-12)

    cx_back, cy_back = physical_to_canvas(
        phys_x, phys_y, width_px, height_px, zoom['x_edges'], zoom['y_edges']
    )
    assert math.isclose(cx_back, cx, abs_tol=1e-12)
    assert math.isclose(cy_back, cy, abs_tol=1e-12)

    top_x, top_y = canvas_to_physical(
        0.0, 0.0, width_px, height_px, zoom['x_edges'], zoom['y_edges']
    )
    bot_x, bot_y = canvas_to_physical(
        width_px, height_px, width_px, height_px, zoom['x_edges'], zoom['y_edges']
    )
    assert (top_x, top_y) == (4900.5, 5100.5)
    assert (bot_x, bot_y) == (5100.5, 4900.5)


def test_wt_strip_prefers_detx_window_over_pca_and_flags_backscal_mismatch(tmp_path):
    """Verify WT DETX strip, BACKSCAL warning, PCA fallback, and multi-GTI drift."""

    rng = np.random.default_rng(7)
    n_evt = 1200
    detx = rng.uniform(199.0, 398.0, size=n_evt)
    theta_deg = 305.7
    theta = math.radians(theta_deg)
    ux, uy = math.cos(theta), math.sin(theta)
    s_offset = detx - 298.5
    xs = 500.5 + s_offset * ux
    ys = 500.5 + s_offset * uy
    ts = np.linspace(0.0, 200.0, n_evt)
    pis = rng.integers(30, 1000, size=n_evt)

    wt_path = _write_evt_fits(
        tmp_path / 'sw_wt.evt.gz',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        tlmin_x=1,
        tlmax_x=1000,
        tlmin_y=1,
        tlmax_y=1000,
        gti=[[0.0, 200.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
        detx=detx,
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200), ('PA_PNT', 305.7)],
    )

    dataset = EventDataset.from_fits(wt_path)
    assert dataset.is_wt is True
    assert dataset.default_psf_params is None
    assert dataset.wt_strip is not None
    assert dataset.wt_strip.source == 'detx_window'
    assert len(dataset.wt_strip.segments) == 1

    src_set = RegionSet((RegionShape('circle', (500.5, 500.5, 20.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.5, 500.5, 40.0, 80.0)),))

    eff_src, eff_bkg, alpha_wt = estimate_wt_length_ratio(dataset.wt_strip, src_set, bkg_set)
    assert abs(eff_src - 40.0) < 0.8
    assert abs(eff_bkg - 80.0) < 1.6
    assert abs(alpha_wt - 0.50) / 0.50 < 0.02

    diag_full = compute_preview_diagnostics(dataset, src_set, bkg_set, show_psf=True)
    assert diag_full['mode'] == 'wt_1d'
    assert abs(diag_full['summary']['alpha'] - 0.50) / 0.50 < 0.02
    assert diag_full['radial']['psf_model'] is None
    assert diag_full['radial']['mode'] == '1d_strip_density'
    assert any('BACKSCAL' in msg for msg in diag_full['warnings'])

    diag_pi = compute_preview_diagnostics(
        dataset, src_set, bkg_set, pi_range=(100, 120), show_psf=True
    )
    assert diag_pi['summary']['alpha'] == diag_full['summary']['alpha']
    assert diag_pi['summary']['wt_strip_source'] == 'detx_window'

    # PCA fallback when DETX and WM1STCOL/WMCOLNUM are omitted
    pca_path = _write_evt_fits(
        tmp_path / 'sw_wt_pca.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        gti=[[0.0, 200.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
    )
    pca_ds = EventDataset.from_fits(pca_path)
    assert pca_ds.wt_strip is not None
    assert pca_ds.wt_strip.source == 'pca_fallback'
    assert len(pca_ds.wt_strip.warnings) >= 1
    seg_detx = dataset.wt_strip.segments[0]
    seg_pca = pca_ds.wt_strip.segments[0]
    dot = abs(
        seg_detx.unit_vec[0] * seg_pca.unit_vec[0] + seg_detx.unit_vec[1] * seg_pca.unit_vec[1]
    )
    assert dot > 0.999

    # Multi-GTI attitude drift test: two distinct strips with exposures 100 s and 300 s
    n_g1, n_g2 = 300, 500
    d1 = rng.uniform(199.0, 398.0, size=n_g1)
    d2 = rng.uniform(199.0, 398.0, size=n_g2)
    x1 = 500.5 + (d1 - 298.5)
    y1 = np.full(n_g1, 500.5)
    x2 = np.full(n_g2, 500.5)
    y2 = 520.5 + (d2 - 298.5)
    t_multi = np.concatenate((np.linspace(1.0, 99.0, n_g1), np.linspace(201.0, 499.0, n_g2)))

    drift_path = _write_evt_fits(
        tmp_path / 'sw_wt_drift.evt',
        x=np.concatenate((x1, x2)),
        y=np.concatenate((y1, y2)),
        time=t_multi,
        pi=rng.integers(50, 500, size=n_g1 + n_g2),
        gti=[[0.0, 100.0], [200.0, 500.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
        detx=np.concatenate((d1, d2)),
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200)],
    )

    drift_ds = EventDataset.from_fits(drift_path)
    assert drift_ds.wt_strip is not None
    assert len(drift_ds.wt_strip.segments) == 2

    box_src = RegionSet((RegionShape('box', (500.5, 500.5, 40.0, 20.0, 0.0)),))
    box_bkg = RegionSet((RegionShape('box', (500.5, 500.5, 100.0, 120.0, 0.0)),))
    _, _, alpha_all = estimate_wt_length_ratio(drift_ds.wt_strip, box_src, box_bkg)
    _, _, alpha_gti1 = estimate_wt_length_ratio(
        drift_ds.wt_strip, box_src, box_bkg, time_range=(0.0, 100.0)
    )
    _, _, alpha_gti2 = estimate_wt_length_ratio(
        drift_ds.wt_strip, box_src, box_bkg, time_range=(200.0, 500.0)
    )

    seg1, seg2 = drift_ds.wt_strip.segments
    single1 = WTStripModel(segments=(seg1,), source='detx_window', warnings=())
    single2 = WTStripModel(segments=(seg2,), source='detx_window', warnings=())
    l_src_1, l_bkg_1, _ = estimate_wt_length_ratio(single1, box_src, box_bkg)
    l_src_2, l_bkg_2, _ = estimate_wt_length_ratio(single2, box_src, box_bkg)
    expected_weighted = (100.0 * l_src_1 + 300.0 * l_src_2) / (100.0 * l_bkg_1 + 300.0 * l_bkg_2)

    assert math.isclose(alpha_gti1, l_src_1 / l_bkg_1, rel_tol=1e-12)
    assert math.isclose(alpha_gti2, l_src_2 / l_bkg_2, rel_tol=1e-12)
    assert math.isclose(alpha_all, expected_weighted, rel_tol=1e-12)
    assert abs(alpha_gti1 - alpha_gti2) > 0.1


def test_preview_diagnostics_gti_exposure_raw_radial_profile_and_guards(tmp_path):
    """Verify GTI overlap LC exposure, raw radial profile, guards, ppsig, and centroid."""

    # 30 source photons near (500, 500), 10 photons in [40, 50], plus background photons
    n_core = 30
    x_core = np.full(n_core, 500.0)
    y_core = np.full(n_core, 500.0)
    t_core = np.linspace(5.0, 35.0, n_core)

    n_src_edge = 10
    x_edge = np.full(n_src_edge, 515.0)
    y_edge = np.full(n_src_edge, 500.0)
    t_edge = np.linspace(41.0, 49.0, n_src_edge)

    n_src_gti2 = 6
    x_gti2 = np.full(n_src_gti2, 520.0)
    y_gti2 = np.full(n_src_gti2, 500.0)
    t_gti2 = np.linspace(110.0, 140.0, n_src_gti2)

    # Off-GTI photon inside [60, 80] must not create rate in zero-exposure bin
    x_gap = np.array([515.0])
    y_gap = np.array([500.0])
    t_gap = np.array([70.0])

    n_bkg = 20
    angles = np.linspace(0.0, 2.0 * math.pi, n_bkg, endpoint=False)
    x_bkg = 500.0 + 70.0 * np.cos(angles)
    y_bkg = 500.0 + 70.0 * np.sin(angles)
    t_bkg = np.concatenate((np.linspace(2.0, 48.0, 10), np.linspace(102.0, 148.0, 10)))

    all_x = np.concatenate((x_core, x_edge, x_gti2, x_gap, x_bkg))
    all_y = np.concatenate((y_core, y_edge, y_gti2, y_gap, y_bkg))
    all_t = np.concatenate((t_core, t_edge, t_gti2, t_gap, t_bkg))
    all_pi = np.full(all_x.size, 150, dtype=np.int32)

    evt_path = _write_evt_fits(
        tmp_path / 'xrt_pc.evt',
        x=all_x,
        y=all_y,
        time=all_t,
        pi=all_pi,
        gti=[[0.0, 50.0], [100.0, 150.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='PHOTON',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
    )

    dataset = EventDataset.from_fits(evt_path)
    assert dataset.default_psf_params == XRT_PSF_PARAMS

    src_ann = RegionSet((RegionShape('annulus', (500.0, 500.0, 10.0, 30.0)),))
    bkg_ann = RegionSet((RegionShape('annulus', (500.0, 500.0, 50.0, 90.0)),))

    diag = compute_preview_diagnostics(
        dataset,
        src_ann,
        bkg_ann,
        lc_binsize=20.0,
        show_psf=True,
    )
    assert diag['mode'] == 'imaging_2d'
    assert diag['summary']['overlap'] is False
    assert diag['summary']['exposure'] == 100.0
    assert diag['summary']['n_src'] == 16
    assert diag['summary']['n_bkg'] == 20
    expected_alpha = (30.0**2 - 10.0**2) / (90.0**2 - 50.0**2)
    assert math.isclose(diag['summary']['alpha'], expected_alpha, rel_tol=1e-12)
    expected_sig = float(ppsig(16, 20, expected_alpha))
    assert math.isclose(diag['summary']['significance'], expected_sig, abs_tol=1e-12)

    lc = diag['light_curve']
    # Bin [40, 60] is index 2; bin [60, 80] is index 3
    idx_40_60 = 2
    idx_60_80 = 3
    assert lc['t_edges'][idx_40_60] == 40.0
    assert lc['t_edges'][idx_40_60 + 1] == 60.0
    assert math.isclose(lc['exposure'][idx_40_60], 10.0, abs_tol=1e-12)
    assert lc['src_counts'][idx_40_60] == 10
    assert math.isclose(lc['src_rate'][idx_40_60], 1.0, abs_tol=1e-12)

    assert lc['t_edges'][idx_60_80] == 60.0
    assert lc['t_edges'][idx_60_80 + 1] == 80.0
    assert lc['exposure'][idx_60_80] == 0.0
    assert lc['src_rate'][idx_60_80] is None
    assert lc['src_rate_err'][idx_60_80] is None
    assert lc['bkg_rate'][idx_60_80] is None
    assert lc['net_rate'][idx_60_80] is None

    # Radial profile must still show the bright peak at r < 10 px (~23.6 arcsec)
    radial = diag['radial']
    assert radial['counts'][0] == 30
    assert radial['density'][0] > radial['density'][5]
    assert radial['src_r_in'] is not None
    assert radial['src_r_out'] is not None
    assert math.isclose(radial['src_r_in'], 10.0 * 2.36, rel_tol=1e-3)
    assert math.isclose(radial['src_r_out'], 30.0 * 2.36, rel_tol=1e-3)

    # Overlapping source and background disables ppsig (even on empty overlap zone)
    bkg_overlap = RegionSet((RegionShape('circle', (515.0, 500.0, 12.0)),))
    diag_ov = compute_preview_diagnostics(dataset, src_ann, bkg_overlap)
    assert diag_ov['summary']['overlap'] is True
    assert diag_ov['summary']['significance'] is None
    assert any('overlap' in msg.lower() for msg in diag_ov['warnings'])

    empty_src = RegionSet((RegionShape('circle', (200.0, 200.0, 20.0)),))
    empty_bkg = RegionSet((RegionShape('circle', (215.0, 200.0, 10.0)),))
    diag_geom_ov = compute_preview_diagnostics(dataset, empty_src, empty_bkg)
    assert diag_geom_ov['summary']['overlap'] is True
    assert diag_geom_ov['summary']['significance'] is None

    # Background completely excluded by arm_set disables ppsig cleanly
    full_arm = RegionSet((RegionShape('circle', (500.0, 500.0, 150.0), include=False),))
    diag_empty_bkg = compute_preview_diagnostics(
        dataset, src_ann, bkg_ann, arm_set=full_arm, apply_arm=True
    )
    assert diag_empty_bkg['summary']['alpha'] is None
    assert diag_empty_bkg['summary']['significance'] is None
    assert diag_empty_bkg['summary']['n_net'] is None
    assert diag_empty_bkg['summary']['arm_applied'] is True
    assert len(diag_empty_bkg['warnings']) >= 1

    # Centroid converges within 0.5 px of injected peak at (500, 500)
    cent = compute_centroid(dataset, 504.0, 496.5, radius=10.0)
    assert cent['converged'] is True
    assert cent['n_events'] == 30
    assert math.hypot(cent['x'] - 500.0, cent['y'] - 500.0) < 0.5


def test_event_dataset_filters_nonfinite_handles_missing_gti_and_fxt_tnull(tmp_path):
    """Verify FXT TNULL suppression, finite filtering, and missing GTI fallback."""

    xs = np.array([300.5, np.nan, 310.5, 320.5])
    ys = np.array([300.5, 300.5, np.inf, 320.5])
    ts = np.array([10.0, 20.0, 30.0, 40.0])
    pis = np.array([100, 120, 140, 160])

    fxt_path = _write_evt_fits(
        tmp_path / 'fxt_syn.fits',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        tlmin_x=0.5,
        tlmax_x=600.5,
        tlmin_y=0.5,
        tlmax_y=600.5,
        gti=None,
        instrument='FXT-A',
        telescope='EP',
        datamode='FF',
        tstart=100.0,
        wcs_cards=_make_tan_wcs_cols(300.5, 300.5, 9.67),
        x_tnull=-1.0,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        dataset = EventDataset.from_fits(fxt_path)

    verify_warns = [w for w in caught if 'VerifyWarning' in w.category.__name__]
    assert verify_warns == []
    assert dataset.n_events == 2
    assert dataset.x_bounds == (0.5, 600.5)
    assert dataset.y_bounds == (0.5, 600.5)
    assert dataset.default_psf_params == FXT_PSF_PARAMS
    assert dataset.gti.shape == (1, 2)
    assert dataset.gti[0].tolist() == [10.0, 40.0]


def test_psf_overlay_wing_normalization_and_suppression(tmp_path):
    """Verify outer-wing PSF normalization and show_psf suppression on FXT."""

    rng = np.random.default_rng(123)
    rc, beta, sigma, weight = FXT_PSF_PARAMS
    r_grid = np.linspace(0.5, 180.0, 2000)
    profile = (1.0 + (r_grid / rc) ** 2) ** (-beta) + weight * np.exp(
        -(r_grid**2) / (2.0 * sigma**2)
    )
    probs = profile * r_grid
    probs /= probs.sum()
    radii_arcsec = rng.choice(r_grid, size=4000, p=probs)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=4000)
    scale = 9.67
    xs = 300.5 + (radii_arcsec / scale) * np.cos(angles)
    ys = 300.5 + (radii_arcsec / scale) * np.sin(angles)
    ts = np.linspace(0.0, 100.0, 4000)
    pis = np.full(4000, 120, dtype=np.int32)

    fxt_path = _write_evt_fits(
        tmp_path / 'fxt_psf.fits',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        tlmin_x=0.5,
        tlmax_x=600.5,
        tlmin_y=0.5,
        tlmax_y=600.5,
        gti=[[0.0, 100.0]],
        instrument='FXT',
        telescope='EP',
        datamode='FF',
        wcs_cards=_make_tan_wcs_cols(300.5, 300.5, scale),
    )

    dataset = EventDataset.from_fits(fxt_path)
    src_set = RegionSet((RegionShape('circle', (300.5, 300.5, 5.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (300.5, 300.5, 20.0, 30.0)),))

    diag_on = compute_preview_diagnostics(dataset, src_set, bkg_set, show_psf=True)
    psf_model = diag_on['radial']['psf_model']
    assert psf_model is not None
    assert len(psf_model) == len(diag_on['radial']['r_centers'])
    wing_idx = [
        i
        for i, r in enumerate(diag_on['radial']['r_centers'])
        if r >= diag_on['radial']['psf_r_norm'] and diag_on['radial']['counts'][i] > 5
    ]
    assert wing_idx
    rel_wing_errs = [
        abs(psf_model[i] - diag_on['radial']['density'][i]) / diag_on['radial']['density'][i]
        for i in wing_idx
    ]
    assert np.median(rel_wing_errs) < 0.25

    diag_off = compute_preview_diagnostics(dataset, src_set, bkg_set, show_psf=False)
    assert diag_off['radial']['psf_model'] is None


def test_arm_cache_reuses_mask_without_recomputing(tmp_path, monkeypatch):
    """Verify candidate-subset ARM cache avoids redundant shape mask evaluations."""

    rng = np.random.default_rng(99)
    n_evt = 500
    xs = rng.uniform(400.0, 600.0, size=n_evt)
    ys = rng.uniform(400.0, 600.0, size=n_evt)
    ts = np.linspace(0.0, 100.0, n_evt)
    pis = rng.integers(50, 300, size=n_evt)

    evt_path = _write_evt_fits(
        tmp_path / 'wxt_arm.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        gti=[[0.0, 100.0]],
        instrument='WXT',
        telescope='EP',
        datamode='IMAGING',
    )
    dataset = EventDataset.from_fits(evt_path)
    src_set = RegionSet((RegionShape('circle', (500.0, 500.0, 15.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.0, 500.0, 40.0, 80.0)),))
    arm_set = RegionSet(
        (
            RegionShape('box', (550.0, 500.0, 10.0, 120.0, 0.0), include=False),
            RegionShape('box', (450.0, 500.0, 10.0, 120.0, 0.0), include=False),
        )
    )

    real_eval = rp.evaluate_shape_mask
    arm_eval_calls = 0

    def counting_eval(shape, x, y, **kwargs):

        nonlocal arm_eval_calls
        if not shape.include:
            arm_eval_calls += 1

        return real_eval(shape, x, y, **kwargs)

    monkeypatch.setattr(rp, 'evaluate_shape_mask', counting_eval)

    arm_cache = {}
    res1 = compute_preview_diagnostics(
        dataset, src_set, bkg_set, arm_set=arm_set, apply_arm=True, arm_cache=arm_cache
    )
    calls_first = arm_eval_calls
    assert calls_first > 0
    assert len(arm_cache) == 1

    res2 = compute_preview_diagnostics(
        dataset, src_set, bkg_set, arm_set=arm_set, apply_arm=True, arm_cache=arm_cache
    )
    assert arm_eval_calls == calls_first
    assert res1['summary']['n_bkg'] == res2['summary']['n_bkg']
    assert res1['summary']['significance'] == res2['summary']['significance']


def test_encode_viewport_counts_and_timezero_and_validation(tmp_path):
    """Verify gzipped viewport serialization, timezero display shift, and guards."""

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    encoded = encode_viewport_counts(arr)
    assert isinstance(encoded, str)
    raw = gzip.decompress(base64.b64decode(encoded))
    decoded = np.frombuffer(raw, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(decoded, arr)

    evt_path = _write_evt_fits(
        tmp_path / 'shift.evt',
        x=[500.0, 501.0, 560.0],
        y=[500.0, 501.0, 500.0],
        time=[1010.0, 1020.0, 1030.0],
        pi=[100, 110, 120],
        gti=[[1000.0, 1050.0]],
        tstart=1000.0,
    )
    dataset = EventDataset.from_fits(evt_path)
    src_set = RegionSet((RegionShape('circle', (500.0, 500.0, 10.0)),))
    bkg_set = RegionSet((RegionShape('circle', (560.0, 500.0, 10.0)),))

    diag = compute_preview_diagnostics(dataset, src_set, bkg_set, timezero=1000.0)
    assert diag['light_curve']['timezero'] == 1000.0
    assert diag['light_curve']['t_edges'][0] >= 0.0
    assert diag['light_curve']['t_edges'][-1] <= 50.0

    with pytest.raises(ValueError):
        compute_viewport_image(dataset, bin_factor=0)
    with pytest.raises(ValueError):
        compute_viewport_image(dataset, bin_factor='fast')
    with pytest.raises(ValueError):
        compute_viewport_image(dataset, max_grid=0)
    with pytest.raises(ValueError):
        compute_viewport_image(dataset, x_range=(500.0, 500.0))
    with pytest.raises(ValueError):
        compute_preview_diagnostics(dataset, src_set, bkg_set, arm_set=src_set, apply_arm=True)
    with pytest.raises(ValueError):
        canvas_to_physical(0.0, 0.0, 0.0, 100.0, (0.5, 10.5), (0.5, 10.5))
    with pytest.raises(ValueError):
        encode_viewport_counts(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        WTStripSegment(10.0, 5.0, 1.0, (0.0, 0.0), (1.0, 0.0), -1.0, 1.0)


def test_wt_merged_noncontiguous_gti_gap_and_partial_overlap(tmp_path):
    """Verify merged WT segments intersect member GTIs accurately across gaps."""

    rng = np.random.default_rng(11)
    n_per_gti = 200
    d1 = rng.uniform(199.0, 398.0, size=n_per_gti)
    d2 = rng.uniform(199.0, 398.0, size=n_per_gti)
    xs = 500.5 + np.concatenate((d1 - 298.5, d2 - 298.5))
    ys = np.full(2 * n_per_gti, 500.5)
    ts = np.concatenate((np.linspace(1.0, 99.0, n_per_gti), np.linspace(501.0, 599.0, n_per_gti)))

    evt_path = _write_evt_fits(
        tmp_path / 'wt_gap.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=rng.integers(50, 300, size=2 * n_per_gti),
        gti=[[0.0, 100.0], [500.0, 600.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        detx=np.concatenate((d1, d2)),
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200)],
    )
    dataset = EventDataset.from_fits(evt_path)
    assert dataset.wt_strip is not None
    assert len(dataset.wt_strip.segments) == 1
    seg = dataset.wt_strip.segments[0]
    assert seg.gti == ((0.0, 100.0), (500.0, 600.0))

    # Build a 2-segment model to verify exact partial weight (150 s vs 100 s)
    seg_alt = WTStripSegment(
        t_start=0.0,
        t_stop=600.0,
        exposure=100.0,
        origin_xy=(500.5, 500.5),
        unit_vec=(0.0, 1.0),
        s_min=-100.0,
        s_max=100.0,
        gti=((50.0, 150.0),),
    )
    model_gap = WTStripModel(segments=(seg,), source='detx_window')
    box_src = RegionSet((RegionShape('box', (500.5, 500.5, 40.0, 20.0, 0.0)),))
    box_bkg = RegionSet((RegionShape('box', (500.5, 500.5, 100.0, 120.0, 0.0)),))

    assert estimate_wt_length_ratio(model_gap, box_src, box_bkg, time_range=(200.0, 400.0)) == (
        0.0,
        0.0,
        None,
    )

    model_two = WTStripModel(segments=(seg, seg_alt), source='detx_window')
    l_s1, l_b1, _ = estimate_wt_length_ratio(
        WTStripModel(segments=(seg,), source='detx_window'), box_src, box_bkg
    )
    l_s2, l_b2, _ = estimate_wt_length_ratio(
        WTStripModel(segments=(seg_alt,), source='detx_window'), box_src, box_bkg
    )
    # time_range=(50, 800): seg overlaps [50, 100] + [500, 600] = 150 s; seg_alt overlaps 100 s
    eff_s, eff_b, alpha_partial = estimate_wt_length_ratio(
        model_two, box_src, box_bkg, time_range=(50.0, 800.0)
    )
    assert math.isclose(eff_s, (150.0 * l_s1 + 100.0 * l_s2) / 250.0, rel_tol=1e-12)
    assert math.isclose(eff_b, (150.0 * l_b1 + 100.0 * l_b2) / 250.0, rel_tol=1e-12)
    assert math.isclose(
        alpha_partial,
        (150.0 * l_s1 + 100.0 * l_s2) / (150.0 * l_b1 + 100.0 * l_b2),
        rel_tol=1e-12,
    )


def test_psf_outer_wing_normalization_includes_zero_count_bins(tmp_path):
    """Verify PSF wing normalization includes zero-count bins to prevent high bias."""

    scale = 9.67
    # Put 5 events in one outer-wing bin and 0 events in all other outer-wing bins
    r_target_arcsec = 32.0
    xs = np.array([300.5, 300.5, 300.5, 300.5, 300.5]) + r_target_arcsec / scale
    ys = np.full(5, 300.5)
    ts = np.linspace(1.0, 50.0, 5)
    fxt_path = _write_evt_fits(
        tmp_path / 'fxt_faint.fits',
        x=xs,
        y=ys,
        time=ts,
        pi=np.full(5, 120, dtype=np.int32),
        tlmin_x=0.5,
        tlmax_x=600.5,
        tlmin_y=0.5,
        tlmax_y=600.5,
        gti=[[0.0, 50.0]],
        instrument='FXT',
        telescope='EP',
        datamode='FF',
        wcs_cards=_make_tan_wcs_cols(300.5, 300.5, scale),
    )

    dataset = EventDataset.from_fits(fxt_path)
    src_set = RegionSet((RegionShape('circle', (300.5, 300.5, 2.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (300.5, 300.5, 10.0, 20.0)),))
    diag = compute_preview_diagnostics(dataset, src_set, bkg_set, show_psf=True)
    radial = diag['radial']

    r_edges = np.asarray(radial['r_edges'], dtype=float)
    r_centers = np.asarray(radial['r_centers'], dtype=float)
    counts = np.asarray(radial['counts'], dtype=float)
    psf_model = np.asarray(radial['psf_model'], dtype=float)
    areas = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    wing = r_centers >= radial['psf_r_norm']

    assert np.any(wing & (counts == 0))
    # Predicted total counts across all wing bins (including empty ones) must equal observed 5
    predicted_wing_counts = float(np.sum(areas[wing] * psf_model[wing]))
    assert math.isclose(predicted_wing_counts, float(np.sum(counts[wing])), rel_tol=1e-12)


def test_wt_detx_quality_warning_and_pa_pnt_all_segments_and_multigti_radial(tmp_path):
    """Verify degraded WT warnings, all-segment PA_PNT check, and WT radial."""

    rng = np.random.default_rng(21)
    n_evt = 200
    detx = rng.uniform(199.0, 398.0, size=n_evt)
    # Attenuated slope (0.2 px/col) and large perpendicular scatter (rms > 3 px)
    xs = 500.5 + 0.2 * (detx - 298.5)
    ys = 500.5 + rng.normal(0.0, 6.0, size=n_evt)
    ts = np.linspace(1.0, 99.0, n_evt)

    bad_path = _write_evt_fits(
        tmp_path / 'wt_slewing.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=np.full(n_evt, 150, dtype=np.int32),
        gti=[[0.0, 100.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
        detx=detx,
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200), ('PA_PNT', 45.0)],
    )
    bad_ds = EventDataset.from_fits(bad_path)
    assert bad_ds.wt_strip is not None
    joined = ' '.join(bad_ds.wt_strip.warnings)
    assert 'detx' in joined.lower()
    assert 'scale' in joined.lower()
    assert 'rms' in joined.lower()

    rawx_bad_path = _write_evt_fits(
        tmp_path / 'wt_slewing_rawx.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=np.full(n_evt, 150, dtype=np.int32),
        gti=[[0.0, 100.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
        rawx=detx,
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200), ('PA_PNT', 45.0)],
    )
    rawx_bad_ds = EventDataset.from_fits(rawx_bad_path)
    assert rawx_bad_ds.wt_strip is not None
    rawx_joined = ' '.join(rawx_bad_ds.wt_strip.warnings)
    assert 'rawx' in rawx_joined.lower()
    assert 'detx' not in rawx_joined.lower()
    assert 'scale' in rawx_joined.lower()

    # PA_PNT check must catch mismatch on segment 1 even when segment 0 aligns with PA_PNT=0
    n_g = 120
    d_seg = np.linspace(200.0, 397.0, n_g)
    # Segment 0 along +Y (PA=0 deg, aligned with PA_PNT=0)
    x_s0 = np.full(n_g, 500.5)
    y_s0 = 500.5 + (d_seg - 298.5)
    # Segment 1 rotated 45 deg (mismatches PA_PNT=0 modulo 90)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    x_s1 = 500.5 + (d_seg - 298.5) * inv_sqrt2
    y_s1 = 500.5 + (d_seg - 298.5) * inv_sqrt2
    t_s = np.concatenate((np.linspace(1.0, 99.0, n_g), np.linspace(201.0, 299.0, n_g)))

    multi_path = _write_evt_fits(
        tmp_path / 'wt_pa_seg1.evt',
        x=np.concatenate((x_s0, x_s1)),
        y=np.concatenate((y_s0, y_s1)),
        time=t_s,
        pi=np.full(2 * n_g, 150, dtype=np.int32),
        gti=[[0.0, 100.0], [200.0, 300.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 2.36),
        detx=np.concatenate((d_seg, d_seg)),
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200), ('PA_PNT', 0.0)],
    )
    multi_ds = EventDataset.from_fits(multi_path)
    assert len(multi_ds.wt_strip.segments) == 2
    assert any('WT segment 1' in msg and 'PA_PNT' in msg for msg in multi_ds.wt_strip.warnings)

    # Multi-GTI WT radial profile: put 10 events in seg0 at r=25 px along Y and 10 in seg1 at r=25 px along X
    # First build clean orthogonal 2-segment dataset
    x_r0 = np.full(10, 500.5)
    y_r0 = np.full(10, 525.5)
    x_r1 = np.full(10, 525.5)
    y_r1 = np.full(10, 500.5)
    rad_path = _write_evt_fits(
        tmp_path / 'wt_radial_2seg.evt',
        x=np.concatenate((np.array([500.5, 500.5]), x_r0, np.array([401.0, 600.0]), x_r1)),
        y=np.concatenate((np.array([401.0, 600.0]), y_r0, np.array([500.5, 500.5]), y_r1)),
        time=np.concatenate((np.linspace(1.0, 90.0, 12), np.linspace(201.0, 290.0, 12))),
        pi=np.full(24, 150, dtype=np.int32),
        gti=[[0.0, 100.0], [200.0, 300.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, 1.0),
        detx=np.concatenate(
            (
                np.array([199.0, 398.0]),
                np.full(10, 323.5),
                np.array([199.0, 398.0]),
                np.full(10, 323.5),
            )
        ),
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200)],
    )
    rad_ds = EventDataset.from_fits(rad_path)
    assert len(rad_ds.wt_strip.segments) == 2
    src_set = RegionSet((RegionShape('circle', (500.5, 500.5, 15.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.5, 500.5, 40.0, 80.0)),))
    diag_rad = compute_preview_diagnostics(rad_ds, src_set, bkg_set)
    # Without per-segment projection, 10 events from seg1 would create a fake spike at r=0
    assert diag_rad['radial']['counts'][0] == 0
    assert any('strip orientation' in msg.lower() for msg in diag_rad['warnings'])
    # All 20 cluster photons land near r=25 arcsec
    r_edges = np.asarray(diag_rad['radial']['r_edges'], dtype=float)
    bin_25 = int(np.searchsorted(r_edges, 25.0, side='right') - 1)
    assert diag_rad['radial']['counts'][bin_25] == 20


def test_area_cache_reuses_bkg_and_arm_area_on_source_move(tmp_path, monkeypatch):
    """Verify area_cache avoids recomputing unchanged bkg+ARM area when moving src."""

    rng = np.random.default_rng(77)
    n_evt = 200
    xs = rng.uniform(400.0, 600.0, size=n_evt)
    ys = rng.uniform(400.0, 600.0, size=n_evt)
    ts = np.linspace(0.0, 100.0, n_evt)
    pis = rng.integers(50, 300, size=n_evt)

    evt_path = _write_evt_fits(
        tmp_path / 'wxt_area_cache.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=pis,
        gti=[[0.0, 100.0]],
        instrument='WXT',
        telescope='EP',
        datamode='IMAGING',
    )
    dataset = EventDataset.from_fits(evt_path)
    src_a = RegionSet((RegionShape('circle', (480.0, 500.0, 15.0)),))
    src_b = RegionSet((RegionShape('circle', (510.0, 500.0, 15.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.0, 500.0, 40.0, 80.0)),))
    arm_set = RegionSet((RegionShape('box', (550.0, 500.0, 10.0, 120.0, 0.0), include=False),))

    real_area = rp.estimate_region_area
    call_keys = []

    def counting_area(region_set, **kwargs):

        call_keys.append((region_set, kwargs.get('extra_excludes')))

        return real_area(region_set, **kwargs)

    monkeypatch.setattr(rp, 'estimate_region_area', counting_area)

    area_cache = {}
    res_a = compute_preview_diagnostics(
        dataset,
        src_a,
        bkg_set,
        arm_set=arm_set,
        apply_arm=True,
        area_cache=area_cache,
    )
    assert len(call_keys) == 2

    res_b = compute_preview_diagnostics(
        dataset,
        src_b,
        bkg_set,
        arm_set=arm_set,
        apply_arm=True,
        area_cache=area_cache,
    )
    # Only the moved source region should miss area_cache; bkg+arm hits cache.
    assert len(call_keys) == 3
    assert call_keys[-1] == (src_b, None)
    assert res_b['summary']['bkg_area'] == pytest.approx(res_a['summary']['bkg_area'])


def test_wt_strip_fallback_single_timestamp_degenerate_table(tmp_path):
    """Handle single-timestamp degenerate WT tables without failing WTStripSegment."""

    evt_path = _write_evt_fits(
        tmp_path / 'wt_single_ts.evt',
        x=np.array([480.0, 520.0, 560.0]),
        y=np.array([500.0, 500.0, 500.0]),
        time=np.array([100.0, 100.0, 100.0]),
        pi=np.array([100, 120, 140], dtype=np.int32),
        gti=None,
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
    )
    dataset = EventDataset.from_fits(evt_path)
    assert dataset.is_wt is True
    assert dataset.gti.shape == (0, 2)
    assert dataset.wt_strip is not None
    assert len(dataset.wt_strip.segments) == 1
    assert dataset.wt_strip.segments[0].gti == ()


def test_multigti_wt_light_curve_uses_per_bin_alpha(tmp_path):
    """Use per-bin exposure-weighted WT alpha so flat bkg gives zero net rate."""

    # Two 10 s GTIs with 10 s gap; strip shifts by 15 px in Y between GTI 1 and GTI 2.
    # Source circle(500, 500, 20) vs bkg annulus(500, 500, 30, 70):
    # - Seg 0 (y=500): src chord = 40 px, bkg chords = 80 px -> alpha_0 = 0.50
    # - Seg 1 (y=515): src chord = 2*sqrt(400-225) ~ 26.46 px, bkg ~ 83.24 px -> alpha_1 ~ 0.318
    x_strip = np.linspace(400.0, 600.0, 201)
    y_seg0 = np.full(x_strip.size, 500.0)
    y_seg1 = np.full(x_strip.size, 515.0)
    t_seg0 = np.linspace(0.5, 9.5, x_strip.size)
    t_seg1 = np.linspace(20.5, 29.5, x_strip.size)
    detx = np.linspace(199.0, 398.0, x_strip.size)

    evt_path = _write_evt_fits(
        tmp_path / 'wt_2gti_flat_bkg.evt',
        x=np.concatenate((x_strip, x_strip)),
        y=np.concatenate((y_seg0, y_seg1)),
        time=np.concatenate((t_seg0, t_seg1)),
        pi=np.full(2 * x_strip.size, 150, dtype=np.int32),
        gti=[[0.0, 10.0], [20.0, 30.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='WINDOWED',
        wcs_cards=_make_tan_wcs_cols(500.0, 500.0, 2.36),
        detx=np.concatenate((detx, detx)),
        extra_cards=[('WM1STCOL', 199), ('WMCOLNUM', 200)],
    )
    ds = EventDataset.from_fits(evt_path)
    assert ds.wt_strip is not None
    assert len(ds.wt_strip.segments) == 2

    src_set = RegionSet((RegionShape('circle', (500.0, 500.0, 20.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.0, 500.0, 30.0, 70.0)),))

    diag = compute_preview_diagnostics(ds, src_set, bkg_set, lc_binsize=10.0, timezero=0.0)
    lc = diag['light_curve']
    assert lc['net_rate'][1] is None
    assert abs(lc['net_rate'][0]) < 0.25
    assert abs(lc['net_rate'][2]) < 0.25

    # Also verify a bin spanning both segments uses exposure-weighted alpha.
    diag_wide = compute_preview_diagnostics(ds, src_set, bkg_set, lc_binsize=30.0, timezero=0.0)
    assert abs(diag_wide['light_curve']['net_rate'][0]) < 0.25


def test_viewport_native_binning_snaps_to_half_integer_pixel_edges(tmp_path):
    """Snap integer-binned viewport edges to detector half-integer pixel boundaries."""

    evt_path = _write_evt_fits(
        tmp_path / 'snap_pixel.evt',
        x=np.array([100.0, 100.0, 100.0]),
        y=np.array([200.0, 200.0, 200.0]),
        time=np.array([1.0, 2.0, 3.0]),
        pi=np.array([100, 100, 100], dtype=np.int32),
        tlmin_x=1,
        tlmax_x=600,
        tlmin_y=1,
        tlmax_y=600,
        gti=[[0.0, 10.0]],
        instrument='FXT',
        telescope='EP',
        datamode='FF',
    )
    ds = EventDataset.from_fits(evt_path)
    assert ds.x_bounds == (0.5, 600.5)

    for x_start in (90.50, 90.00, 89.99, 90.01):
        img = compute_viewport_image(
            ds,
            x_range=(x_start, x_start + 20.0),
            y_range=(190.13, 210.13),
            bin_factor=1,
            max_grid=512,
        )
        assert img['bin_size'] == pytest.approx(1.0)
        assert (img['x_edges'][0] - 0.5) == pytest.approx(round(img['x_edges'][0] - 0.5))
        assert (img['y_edges'][0] - 0.5) == pytest.approx(round(img['y_edges'][0] - 0.5))
        row_idx, col_idx = np.unravel_index(int(np.argmax(img['counts'])), img['counts'].shape)
        x_center = img['x_edges'][0] + (col_idx + 0.5) * img['bin_size']
        y_center = img['y_edges'][0] + (row_idx + 0.5) * img['bin_size']
        assert x_center == pytest.approx(100.0)
        assert y_center == pytest.approx(200.0)

    # Cap must still be respected when outward snapping would exceed eff_max.
    img_cap = compute_viewport_image(
        ds, x_range=(0.2, 10.2), y_range=(0.2, 10.2), bin_factor=1, max_grid=10
    )
    assert img_cap['nx'] <= 10
    assert img_cap['ny'] <= 10
    assert img_cap['clamped'] is True


def test_viewport_and_diagnostics_share_gti_filter_and_zero_exposure_na(tmp_path):
    """Apply GTI filter consistently and disable significance at zero exposure."""

    evt_path = _write_evt_fits(
        tmp_path / 'gti_gap_evt.evt',
        x=np.array([100.0, 101.0, 102.0, 200.0]),
        y=np.array([100.0, 101.0, 102.0, 200.0]),
        time=np.array([5.0, 15.0, 25.0, 26.0]),
        pi=np.array([100, 100, 100, 100], dtype=np.int32),
        gti=[[0.0, 10.0], [20.0, 30.0]],
        instrument='FXT',
        telescope='EP',
        datamode='FF',
    )
    ds = EventDataset.from_fits(evt_path)
    src_set = RegionSet((RegionShape('circle', (100.0, 100.0, 20.0)),))
    bkg_set = RegionSet((RegionShape('circle', (200.0, 200.0, 20.0)),))

    full_img = compute_viewport_image(ds)
    assert full_img['n_filtered'] == 3
    assert int(np.sum(full_img['counts'])) == 3

    gap_img = compute_viewport_image(ds, time_range=(11.0, 19.0))
    assert gap_img['n_filtered'] == 0
    assert gap_img['n_in_view'] == 0

    gap_diag = compute_preview_diagnostics(ds, src_set, bkg_set, time_range=(11.0, 19.0))
    assert gap_diag['summary']['exposure'] == pytest.approx(0.0)
    assert gap_diag['summary']['n_src'] == 0
    assert gap_diag['summary']['n_bkg'] == 0
    assert gap_diag['summary']['alpha'] is None
    assert gap_diag['summary']['n_net'] is None
    assert gap_diag['summary']['significance'] is None
    assert any('exposure' in msg.lower() for msg in gap_diag['warnings'])


def test_psf_outer_wing_zero_counts_disables_psf_instead_of_fitting_core(tmp_path):
    """Disable PSF overlay on empty outer wing instead of fitting core counts."""

    scale = 2.36
    # Put 20 photons strictly inside r < 5 arcsec (core only) and 0 photons in the outer wing.
    rng = np.random.default_rng(123)
    xs = 500.5 + rng.uniform(-1.5, 1.5, size=20)
    ys = 500.5 + rng.uniform(-1.5, 1.5, size=20)
    ts = np.linspace(1.0, 50.0, 20)

    evt_path = _write_evt_fits(
        tmp_path / 'xrt_core_only.evt',
        x=xs,
        y=ys,
        time=ts,
        pi=np.full(20, 150, dtype=np.int32),
        gti=[[0.0, 50.0]],
        instrument='XRT',
        telescope='SWIFT',
        datamode='PHOTON',
        wcs_cards=_make_tan_wcs_cols(500.5, 500.5, scale),
    )
    ds = EventDataset.from_fits(evt_path)
    src_set = RegionSet((RegionShape('circle', (500.5, 500.5, 20.0)),))
    bkg_set = RegionSet((RegionShape('annulus', (500.5, 500.5, 40.0, 80.0)),))

    diag = compute_preview_diagnostics(ds, src_set, bkg_set, show_psf=True)
    assert diag['radial']['psf_model'] is None
    assert diag['radial']['psf_r_norm'] is None
    assert sum(diag['radial']['counts']) == 20
    assert any('outer wing' in msg.lower() for msg in diag['warnings'])


def test_leading_exclude_and_pure_exclusion_preview_disables_2d_scaling(tmp_path):
    """Match CFITSIO counts on leading-exclude files and disable unbounded 2-D scaling."""

    evt_path = _write_evt_fits(
        tmp_path / 'leading_excl.evt',
        x=np.array([100.0, 125.0, 300.0, 350.0, 400.0]),
        y=np.array([100.0, 100.0, 300.0, 350.0, 400.0]),
        time=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        pi=np.full(5, 100, dtype=np.int32),
        gti=[[0.0, 10.0]],
        instrument='WXT',
        telescope='EP',
        datamode='IMAGING',
    )
    ds = EventDataset.from_fits(evt_path)
    bkg_set = RegionSet((RegionShape('circle', (400.0, 400.0, 20.0)),))

    # Leading exclude -circle(100,100,40) + circle(100,100,15): keeps 4 of 5 events (drops 125,100).
    leading = RegionSet(
        shapes=(
            RegionShape('circle', (100.0, 100.0, 40.0), include=False),
            RegionShape('circle', (100.0, 100.0, 15.0), include=True),
        ),
        has_interleaved_order=True,
    )
    diag = compute_preview_diagnostics(ds, leading, bkg_set)
    assert diag['summary']['n_src'] == 4
    assert diag['summary']['alpha'] is None
    assert diag['summary']['n_net'] is None
    assert diag['summary']['significance'] is None
    assert diag['summary']['area_converged'] is False
    assert any('leading exclusion' in msg.lower() for msg in diag['warnings'])

    # Pure-exclusion file loaded as editable source must disable scaled stats and warn clearly.
    pure_excl = RegionSet((RegionShape('circle', (100.0, 100.0, 40.0), include=False),))
    diag_pure = compute_preview_diagnostics(ds, pure_excl, bkg_set)
    assert diag_pure['summary']['alpha'] is None
    assert diag_pure['summary']['n_net'] is None
    assert diag_pure['summary']['significance'] is None
    assert any('only exclusion shapes' in msg.lower() for msg in diag_pure['warnings'])

    # Leading-exclusion background combined with external ARM warns about XSELECT component semantics.
    arm_set = RegionSet((RegionShape('circle', (300.0, 300.0, 10.0), include=False),))
    diag_bkg_arm = compute_preview_diagnostics(
        ds, bkg_set, leading, arm_set=arm_set, apply_arm=True
    )
    assert diag_bkg_arm['summary']['alpha'] is None
    assert any('external arm' in msg.lower() for msg in diag_bkg_arm['warnings'])
