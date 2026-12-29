"""Unit tests for shared X-ray PSF parameters and King+Gaussian profile helpers."""

import subprocess
import sys

from astropy.io import fits
import numpy as np
import pytest

from heapy.pipe.image import epImage, swiftImage
from heapy.util.psf import (
    FXT_PSF_PARAMS,
    XRT_PSF_PARAMS,
    evaluate_king_gaussian,
    validate_psf_params,
)


def test_king_gaussian_matches_analytic_formula_and_instrument_constants():
    """Verify King+Gaussian evaluation matches analytic formula and Image subclasses."""

    assert epImage._PSF_PARAMS == FXT_PSF_PARAMS
    assert swiftImage._PSF_PARAMS == XRT_PSF_PARAMS

    radii = np.linspace(0.0, 120.0, 5000)
    for cls, params in ((epImage, FXT_PSF_PARAMS), (swiftImage, XRT_PSF_PARAMS)):
        rc, beta, sigma, weight = params
        expected = 2.5 * (
            (1.0 + (radii / rc) ** 2) ** (-beta) + weight * np.exp(-(radii**2) / (2.0 * sigma**2))
        )
        got = evaluate_king_gaussian(radii, 2.5, params)
        assert np.array_equal(got, expected)
        assert np.array_equal(cls._eval_psf_model(radii, 2.5), expected)

    scalar_val = evaluate_king_gaussian(0.0, 3.0, FXT_PSF_PARAMS)
    assert np.isscalar(scalar_val)
    assert np.isclose(scalar_val, 3.0 * (1.0 + FXT_PSF_PARAMS[3]))


@pytest.mark.parametrize(
    'bad_params',
    [
        (5.0, 1.5, 8.0),
        (5.0, 1.5, 8.0, 0.1, 0.0),
        'invalid',
        (0.0, 1.5, 8.0, 0.1),
        (-1.0, 1.5, 8.0, 0.1),
        (5.0, 0.0, 8.0, 0.1),
        (5.0, 1.5, 0.0, 0.1),
        (5.0, 1.5, 8.0, -0.01),
        (5.0, float('nan'), 8.0, 0.1),
        (True, 1.5, 8.0, 0.1),
    ],
)
def test_validate_psf_params_rejects_invalid_inputs(bad_params):
    """Reject malformed, non-positive, or non-finite PSF parameter tuples."""

    with pytest.raises((TypeError, ValueError)):
        validate_psf_params(bad_params)


def test_region_preview_loads_instrument_psf_without_importing_pipe_image(tmp_path):
    """Loading FXT/XRT EventDataset must not pull heapy.pipe.image into sys.modules."""

    evt_path = tmp_path / 'fxt_stub.evt'
    evt_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='X', format='E', array=np.array([300.0, 301.0], dtype=np.float32)),
            fits.Column(name='Y', format='E', array=np.array([300.0, 301.0], dtype=np.float32)),
            fits.Column(name='TIME', format='D', array=np.array([10.0, 20.0], dtype=np.float64)),
            fits.Column(name='PI', format='J', array=np.array([100, 150], dtype=np.int32)),
        ],
        name='EVENTS',
    )
    evt_hdu.header['INSTRUME'] = 'FXT'
    evt_hdu.header['DATAMODE'] = 'PHOTON'
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([0.0])),
            fits.Column(name='STOP', format='D', array=np.array([30.0])),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), evt_hdu, gti_hdu]).writeto(evt_path, overwrite=True)

    code = (
        'import sys\n'
        'from heapy.region.preview import EventDataset\n'
        'from heapy.util.psf import FXT_PSF_PARAMS\n'
        f'ds = EventDataset.from_fits({str(evt_path)!r})\n'
        'assert ds.default_psf_params == FXT_PSF_PARAMS\n'
        "assert 'heapy.pipe.image' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
