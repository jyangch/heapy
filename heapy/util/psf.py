"""Nominal X-ray instrument PSF parameters and King+Gaussian profile helpers."""

import numpy as np

from .tools import validate_scalar

FXT_PSF_PARAMS = (5.1964, 1.5792, 8.7997, 0.0844)
XRT_PSF_PARAMS = (3.726, 1.305, 7.422, 0.0807)


def validate_psf_params(psf_params):
    """Validate King+Gaussian PSF tuple ``(rc, beta, sigma, weight)``.

    Args:
        psf_params: Four-element sequence ``(rc, beta, sigma, weight)`` where
            ``rc`` (core radius, arcsec), ``beta`` (King slope), and ``sigma``
            (Gaussian core width, arcsec) are strictly positive, and ``weight``
            is non-negative.

    Returns:
        Normalized 4-tuple of finite Python floats ``(rc, beta, sigma, weight)``.

    Raises:
        ValueError: If ``psf_params`` does not contain 4 valid parameters.
    """

    if not isinstance(psf_params, (tuple, list)) or len(psf_params) != 4:
        raise ValueError(f'psf_params must have 4 elements, got {psf_params!r}')

    rc = validate_scalar('psf_params[0]', psf_params[0], float, gt=0.0)
    beta = validate_scalar('psf_params[1]', psf_params[1], float, gt=0.0)
    sigma = validate_scalar('psf_params[2]', psf_params[2], float, gt=0.0)
    weight = validate_scalar('psf_params[3]', psf_params[3], float, ge=0.0)

    return (rc, beta, sigma, weight)


def evaluate_king_gaussian(radius, norm, psf_params):
    """Evaluate a King+Gaussian radial PSF profile at radii in arcsec.

    Computes ``norm * ((1 + (r / rc)**2)**(-beta) + weight * exp(-r**2 / (2 * sigma**2)))``.

    Args:
        radius: Off-axis radial distance(s) in arcsec (scalar or array-like).
        norm: Overall profile normalization (finite float).
        psf_params: Four-element sequence ``(rc, beta, sigma, weight)``.

    Returns:
        Evaluated PSF surface brightness matching the scalar/array shape of ``radius``.

    Raises:
        ValueError: If ``norm`` or ``psf_params`` are invalid.
    """

    norm_val = validate_scalar('norm', norm, float)
    rc, beta, sigma, weight = validate_psf_params(psf_params)
    radius_vals = radius if np.isscalar(radius) else np.asarray(radius, dtype=float)
    king_part = (1.0 + (radius_vals / rc) ** 2) ** (-beta)
    gauss_part = np.exp(-(radius_vals**2) / (2.0 * sigma**2))

    return norm_val * (king_part + weight * gauss_part)
