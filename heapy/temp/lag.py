"""Estimate cross-correlation time lags between two gamma-ray burst light curves.

Implements the ``Lag`` class, which computes the normalised cross-correlation
function (CCF) between a high-energy and a low-energy light curve, fits the
peak to locate the lag, and propagates uncertainties via Monte Carlo
simulation.  The Modified CCF (MCCF) variant is supported through the ``M``
box-smoothing parameter.

Example:
    from heapy.temp.lag import Lag
    lag = Lag(xcts, ycts, dt=0.064, xbcts=xbkg, ybcts=ybkg,
              xbcts_err=xbkg_err, ybcts_err=ybkg_err)
    lag.calculate(method='gp')
    lag.save('/output/dir')

    # Or built from two already-processed Signal instances (xtype/ytype,
    # backscale, and the count arrays are inferred from each signal):
    lag = Lag.from_signals(x_signal, y_signal)
    lag.calculate(method='gp')
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.linalg import cho_solve
from scipy.optimize import curve_fit, minimize_scalar
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from ..auto.signal import ggSignal, pgSignal, ppSignal
from ..util.plot import DARK_COLORS, apply_axes_ticks, plt_rc_context
from ..util.tools import format_message, json_dump, validate_scalar
from .temp_util import (
    LagPlotter,
    box_smooth_batch,
    calculate_ccf_batch,
    derive_uniform_dt,
    generate_mc_sample,
    is_same_dt,
    is_same_time_grid,
    resolve_analysis_window,
    resolve_time_grid,
    validate_input,
)


class Lag:
    """Estimate the cross-correlation lag between two light curves.

    Computes the normalised CCF via FFT for the observed data and for
    1000 Monte Carlo realisations, then locates the lag by fitting or
    searching for the CCF peak. Supports Poisson/Gaussian noise models and
    the MCCF box-smoothing variant.

    Attributes:
        lag: List ``[lag_value, lag_lower_error, lag_upper_error]`` populated
            after ``calculate`` is called.
        lag_res: Dictionary with full results, populated after ``calculate``.
        dt_analysis: Effective time resolution used for the CCF
            (:math:`M \\times dt`).
    """

    _PARAMETRIC_MODELS = (
        'gaussian',
        'asymmetric_gaussian',
        'double_gaussian',
        'lorentzian',
        'pseudo_voigt',
    )
    _ALLOWED_METHODS = frozenset({'argmax', 'polyfit', 'spline', 'gp'} | set(_PARAMETRIC_MODELS))
    _UNIMODAL_MODELS = frozenset({'gaussian', 'asymmetric_gaussian', 'lorentzian', 'pseudo_voigt'})
    _POINT_ESTIMATES = ('observed', 'mean', 'median')
    _DEFAULT_NMC = 1000
    _DEFAULT_SPLINE_S = 0.05
    _INTERP_POINTS = 1000

    def __init__(
        self,
        xcts,
        ycts,
        bins=None,
        xcts_err=None,
        ycts_err=None,
        xbcts=None,
        ybcts=None,
        xbcts_err=None,
        ybcts_err=None,
        xbackscale=1,
        ybackscale=1,
        xtype='pg',
        ytype='pg',
        M=1,
        dt=None,
        time=None,
    ):
        """Initialize the Lag estimator with two light curves.

        Args:
            xcts: 1-D array of fine-bin source counts for the reference
                (high-energy) light curve.
            ycts: 1-D array of fine-bin source counts for the comparison
                (low-energy) light curve; must have the same length as
                ``xcts``.
            bins: Optional bin edges. A scalar is treated as legacy
                positional ``dt`` for compatibility.
            xcts_err: Count errors for ``xcts``; required when ``xtype``
                contains ``'g'``.
            ycts_err: Count errors for ``ycts``; required when ``ytype``
                contains ``'g'``.
            xbcts: Background counts for ``xcts``; required when ``xtype``
                is ``'pg'`` or ``'pp'``.
            ybcts: Background counts for ``ycts``; required when ``ytype``
                is ``'pg'`` or ``'pp'``.
            xbcts_err: Background count errors for ``xcts``; required when
                ``xtype`` is ``'pg'``.
            ybcts_err: Background count errors for ``ycts``; required when
                ``ytype`` is ``'pg'``.
            xbackscale: Ratio scaling ``xbcts`` into the source region;
                only meaningful when ``xtype`` is ``'pp'``. Defaults to 1.
            ybackscale: Ratio scaling ``ybcts`` into the source region;
                only meaningful when ``ytype`` is ``'pp'``. Defaults to 1.
            xtype: Noise model for the ``x`` channel: ``'pg'`` (Poisson
                source + Gaussian background), ``'pp'`` (Poisson source +
                Poisson background), or ``'gg'`` (Gaussian source +
                Gaussian background).
            ytype: Noise model for the ``y`` channel; same options as
                ``xtype``.
            M: Box-smoothing factor; the effective analysis bin width is
                :math:`M \\times dt`.  ``M = 1`` gives the classic CCF;
                ``M > 1`` enables MCCF.
            dt: Optional fine-bin width in seconds.
            time: Optional per-bin time grid. ``None`` uses
                bin centers derived from ``bins`` or ``dt``.

        Raises:
            ValueError: If ``xcts`` or ``ycts`` is not one-dimensional,
                they differ in shape, or either is empty.
            ValueError: If ``dt`` is not positive or ``M`` is less than 1.
            ValueError: If required background or error arrays are missing
                given the specified noise model.
        """

        self.xcts = np.array(xcts, dtype=float, copy=True)
        self.ycts = np.array(ycts, dtype=float, copy=True)

        if self.xcts.ndim != 1 or self.ycts.ndim != 1:
            raise ValueError('xcts and ycts must be one-dimensional arrays')
        if self.xcts.shape != self.ycts.shape:
            raise ValueError('xcts and ycts must have the same shape')
        if self.xcts.size == 0:
            raise ValueError('xcts and ycts cannot be empty')

        self.M = validate_scalar('M', M, int, ge=1)

        self.dt, self.time, self.bins = resolve_time_grid(
            self.xcts.size, bins=bins, dt=dt, time=time
        )

        self.xtype = xtype
        self.ytype = ytype
        self.xbackscale = xbackscale
        self.ybackscale = ybackscale

        self.xcts_err, self.xbcts, self.xbcts_err = validate_input(
            xtype, xcts, xcts_err, xbcts, xbcts_err, 'x'
        )
        self.ycts_err, self.ybcts, self.ybcts_err = validate_input(
            ytype, ycts, ycts_err, ybcts, ybcts_err, 'y'
        )

        for name, values in (
            ('xcts', self.xcts),
            ('ycts', self.ycts),
            ('xcts_err', self.xcts_err),
            ('ycts_err', self.ycts_err),
            ('xbcts', self.xbcts),
            ('ybcts', self.ybcts),
            ('xbcts_err', self.xbcts_err),
            ('ybcts_err', self.ybcts_err),
        ):
            if not np.isfinite(values).all():
                raise ValueError(f'{name} must contain only finite values for Lag')

        self.xncts = self.xcts - self.xbcts * self.xbackscale
        self.yncts = self.ycts - self.ybcts * self.ybackscale
        self.nsample = len(self.xcts)
        self.lag_res = None

        self.model_funcs = {
            'gaussian': Lag.gaussian,
            'asymmetric_gaussian': Lag.asymmetric_gaussian,
            'double_gaussian': Lag.double_gaussian,
            'lorentzian': Lag.lorentzian,
            'pseudo_voigt': Lag.pseudo_voigt,
        }

    @staticmethod
    def get_signal_data(signal):
        """Extract arrays and metadata from a Signal instance.

        Args:
            signal: A ``pgSignal``, ``ppSignal``, or ``ggSignal`` instance.
                For ``pgSignal``, its polynomial background fit must have
                already run (``bcts``/``bcts_err`` populated).

        Returns:
            An 8-tuple ``(type, cts, cts_err, bcts, bcts_err, backscale,
            dt, time)`` ready to feed into ``Lag.__init__`` (prefixed
            with ``x``/``y``).

        Raises:
            TypeError: If ``signal`` is not a recognised Signal instance.
            RuntimeError: If ``signal`` is a ``pgSignal`` whose background
                fit has not run yet.
            ValueError: If ``signal``'s bins are not uniform in width.
        """

        if isinstance(signal, pgSignal):
            if signal.poly_res is None:
                raise RuntimeError('pgSignal has no background fit yet; run polyfit()/loop() first')
            dtype, cts, cts_err, bcts, bcts_err, backscale = (
                'pg',
                signal.cts,
                None,
                signal.bcts,
                signal.bcts_err,
                1,
            )
        elif isinstance(signal, ppSignal):
            dtype, cts, cts_err, bcts, bcts_err, backscale = (
                'pp',
                signal.cts,
                None,
                signal.bcts,
                None,
                signal.backscale,
            )
        elif isinstance(signal, ggSignal):
            dtype, cts, cts_err, bcts, bcts_err, backscale = (
                'gg',
                signal.ncts,
                signal.ncts_err,
                None,
                None,
                1,
            )
        else:
            raise TypeError('expected signal to be a pgSignal, ppSignal, or ggSignal instance')

        dt = derive_uniform_dt(signal.bins)

        return dtype, cts, cts_err, bcts, bcts_err, backscale, dt, signal.time

    @classmethod
    def from_signals(cls, x_signal, y_signal, M=1):
        """Build a Lag from two already-built Signal instances.

        Infers ``xtype``/``ytype`` from the concrete class of ``x_signal``/
        ``y_signal`` (``pgSignal`` -> ``'pg'``, ``ppSignal`` -> ``'pp'``,
        ``ggSignal`` -> ``'gg'``) and extracts the plain arrays
        ``Lag.__init__`` needs -- including ``backscale`` for a ``ppSignal``
        channel, which a manually-constructed ``Lag`` is easy to forget.
        Avoids a per-(xtype, ytype)-combination subclass hierarchy (9
        combinations) by resolving each channel independently.

        Args:
            x_signal: A pgSignal/ppSignal/ggSignal instance for the
                reference (high-energy) channel.
            y_signal: A pgSignal/ppSignal/ggSignal instance for the
                comparison (low-energy) channel.
            M: Box-smoothing factor forwarded to ``__init__``.

        Returns:
            A new instance of ``cls``.

        Raises:
            TypeError: If either signal is not a recognised Signal instance.
            RuntimeError: If a ``pgSignal`` channel's background fit has
                not run yet.
            ValueError: If either signal's bins are non-uniform, or the two
                signals do not share the same bin width or time grid.
        """

        xtype, xcts, xcts_err, xbcts, xbcts_err, xbackscale, x_dt, x_time = cls.get_signal_data(
            x_signal
        )
        ytype, ycts, ycts_err, ybcts, ybcts_err, ybackscale, y_dt, y_time = cls.get_signal_data(
            y_signal
        )

        time_scale = max(
            float(np.max(np.abs(x_time))) if len(x_time) else 1.0,
            float(np.max(np.abs(y_time))) if len(y_time) else 1.0,
            1.0,
        )
        if not is_same_dt(x_dt, y_dt, time_scale=time_scale):
            raise ValueError('x_signal and y_signal must share the same bin width (dt)')
        if not is_same_time_grid(x_time, y_time, x_dt):
            raise ValueError('x_signal and y_signal must share the same time grid')

        return cls(
            xcts,
            ycts,
            xcts_err=xcts_err,
            ycts_err=ycts_err,
            xbcts=xbcts,
            ybcts=ybcts,
            xbcts_err=xbcts_err,
            ybcts_err=ybcts_err,
            xbackscale=xbackscale,
            ybackscale=ybackscale,
            xtype=xtype,
            ytype=ytype,
            M=M,
            dt=x_dt,
            time=x_time,
        )

    @property
    def dt_analysis(self):
        """Effective time resolution used for the CCF in seconds.

        Returns the product :math:`M \\times dt`, which equals the width of
        each box-smoothed bin.
        """

        return self.M * self.dt

    @staticmethod
    def gaussian(x, cons, amp, mu, sigma):
        """Evaluate a Gaussian profile with a constant baseline.

        Args:
            x: Evaluation points.
            cons: Additive constant (baseline level).
            amp: Peak amplitude above the baseline.
            mu: Peak centre.
            sigma: Standard deviation.

        Returns:
            Array of profile values at each point in ``x``.
        """

        return cons + amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2))

    @staticmethod
    def asymmetric_gaussian(x, cons, amp, mu, sigma_l, sigma_r):
        r"""Evaluate an asymmetric Gaussian profile with a constant baseline.

        Uses ``sigma_l`` for the left wing (:math:`x \\leq \\mu`) and
        ``sigma_r`` for the right wing (:math:`x > \\mu`).

        Args:
            x: Evaluation points.
            cons: Additive constant (baseline level).
            amp: Peak amplitude above the baseline.
            mu: Peak centre.
            sigma_l: Standard deviation of the left-side wing.
            sigma_r: Standard deviation of the right-side wing.

        Returns:
            Array of profile values at each point in ``x``.
        """

        gaussian_l = cons + amp * np.exp(-((x - mu) ** 2) / (2 * sigma_l**2))
        gaussian_r = cons + amp * np.exp(-((x - mu) ** 2) / (2 * sigma_r**2))

        return gaussian_l * (x <= mu) + gaussian_r * (x > mu)

    @staticmethod
    def double_gaussian(x, cons, amp1, mu1, sigma1, amp2, mu2, sigma2):
        """Evaluate a superposition of two Gaussians with a shared baseline.

        Args:
            x: Evaluation points.
            cons: Additive constant shared by both components.
            amp1: Amplitude of the first Gaussian.
            mu1: Centre of the first Gaussian.
            sigma1: Standard deviation of the first Gaussian.
            amp2: Amplitude of the second Gaussian.
            mu2: Centre of the second Gaussian.
            sigma2: Standard deviation of the second Gaussian.

        Returns:
            Array of profile values at each point in ``x``.
        """

        gaussian1 = amp1 * np.exp(-((x - mu1) ** 2) / (2 * sigma1**2))
        gaussian2 = amp2 * np.exp(-((x - mu2) ** 2) / (2 * sigma2**2))

        return cons + gaussian1 + gaussian2

    @staticmethod
    def lorentzian(x, cons, amp, mu, gamma):
        """Evaluate a Lorentzian profile with a constant baseline.

        Args:
            x: Evaluation points.
            cons: Additive constant (baseline level).
            amp: Peak amplitude above the baseline.
            mu: Peak centre.
            gamma: Half-width at half-maximum.

        Returns:
            Array of profile values at each point in ``x``.
        """

        return cons + amp * (gamma**2 / ((x - mu) ** 2 + gamma**2))

    @staticmethod
    def pseudo_voigt(x, cons, amp, mu, sigma, eta):
        r"""Evaluate a pseudo-Voigt profile with a constant baseline.

        Mixes a Lorentzian and a Gaussian component with mixing fraction
        ``eta``.  The Lorentzian HWHM is derived from ``sigma`` via
        :math:`\\gamma = \\sigma \\sqrt{2 \\ln 2}`.

        Args:
            x: Evaluation points.
            cons: Additive constant (baseline level).
            amp: Peak amplitude above the baseline.
            mu: Peak centre.
            sigma: Gaussian standard deviation.
            eta: Lorentzian mixing fraction in ``[0, 1]``; ``eta = 1`` gives
                a pure Lorentzian, ``eta = 0`` gives a pure Gaussian.

        Returns:
            Array of profile values at each point in ``x``.
        """

        gamma = sigma * np.sqrt(2 * np.log(2))
        gaussian_part = np.exp(-((x - mu) ** 2) / (2 * sigma**2))
        lorentzian_part = (gamma**2) / ((x - mu) ** 2 + gamma**2)

        return cons + amp * (eta * lorentzian_part + (1 - eta) * gaussian_part)

    def generate_mc_simulation(self, nmc, random_seed=450001):
        """Generate Monte Carlo realisations of the net count light curve.

        The sampling model is selected by ``self.xtype`` and ``self.ytype``:

        - ``'pg'``: Poisson source counts (``xcts``) + Gaussian background
          (``xbcts``, ``xbcts_err``).
        - ``'pp'``: independent Poisson source (``xcts``) and background
          (``xbcts``) counts.
        - ``'gg'``: Gaussian source and background counts.

        Populates ``self.mc_xncts`` and ``self.mc_yncts`` with the observed
        net-count data in row 0.

        Args:
            nmc: Number of Monte Carlo realisations to generate.
            random_seed: Seed for the local RNG used to draw samples.
                Default ensures reproducibility across runs; pass
                ``None`` for OS entropy.
        """

        self.nmc = int(nmc)
        rng = np.random.default_rng(random_seed)

        xncts_sample = generate_mc_sample(
            self.xtype,
            self.xcts,
            self.xcts_err,
            self.xbcts,
            self.xbcts_err,
            self.nmc,
            rng,
            backscale=self.xbackscale,
        )
        self.mc_xncts = np.vstack([self.xncts, xncts_sample])

        yncts_sample = generate_mc_sample(
            self.ytype,
            self.ycts,
            self.ycts_err,
            self.ybcts,
            self.ybcts_err,
            self.nmc,
            rng,
            backscale=self.ybackscale,
        )
        self.mc_yncts = np.vstack([self.yncts, yncts_sample])

    @staticmethod
    def _estimate_ccf_p0_bounds(method, fit_taus, fit_ccfs, dt):
        """Estimate data-driven initial parameters and physical bounds for CCF fits.

        Args:
            method: Parametric CCF model name.
            fit_taus: 1D delay grid within the fit window.
            fit_ccfs: Observed CCF values on ``fit_taus``.
            dt: Light-curve bin width in seconds.

        Returns:
            Tuple ``(p0, (lower, upper))`` suitable for ``scipy.optimize.curve_fit``.
        """

        tau_lo = float(fit_taus[0])
        tau_hi = float(fit_taus[-1])
        span = max(tau_hi - tau_lo, dt)
        c_min = float(np.min(fit_ccfs))
        c_max = float(np.max(fit_ccfs))
        amp0 = max(c_max - c_min, 1e-3)
        mu0 = float(fit_taus[int(np.argmax(fit_ccfs))])

        above = np.flatnonzero(fit_ccfs >= c_min + 0.5 * amp0)
        fwhm = float(fit_taus[above[-1]] - fit_taus[above[0]]) if above.size >= 2 else 2.0 * dt
        sigma_lo = dt * 0.1
        sigma_hi = span * 5.0
        sigma0 = float(np.clip(fwhm / 2.355, sigma_lo * 2.0, sigma_hi * 0.5))

        if method in ('gaussian', 'lorentzian'):
            p0 = np.array([c_min, amp0, mu0, sigma0], dtype=float)
            lo = np.array([-np.inf, 0.0, tau_lo, sigma_lo], dtype=float)
            hi = np.array([np.inf, np.inf, tau_hi, sigma_hi], dtype=float)
        elif method == 'asymmetric_gaussian':
            p0 = np.array([c_min, amp0, mu0, sigma0, sigma0], dtype=float)
            lo = np.array([-np.inf, 0.0, tau_lo, sigma_lo, sigma_lo], dtype=float)
            hi = np.array([np.inf, np.inf, tau_hi, sigma_hi, sigma_hi], dtype=float)
        elif method == 'double_gaussian':
            sigma2 = float(np.clip(sigma0 * 2.0, sigma_lo * 2.0, sigma_hi * 0.8))
            p0 = np.array([c_min, 0.7 * amp0, mu0, sigma0, 0.3 * amp0, mu0, sigma2], dtype=float)
            lo = np.array([-np.inf, 0.0, tau_lo, sigma_lo, 0.0, tau_lo, sigma_lo], dtype=float)
            hi = np.array([np.inf, np.inf, tau_hi, sigma_hi, np.inf, tau_hi, sigma_hi], dtype=float)
        else:
            # pseudo_voigt parameter order: [const, amp, mu, sigma, eta]
            p0 = np.array([c_min, amp0, mu0, sigma0, 0.5], dtype=float)
            lo = np.array([-np.inf, 0.0, tau_lo, sigma_lo, 0.0], dtype=float)
            hi = np.array([np.inf, np.inf, tau_hi, sigma_hi, 1.0], dtype=float)

        eps = 1e-12
        p0 = np.clip(p0, lo + eps, hi - eps)

        return p0, (lo, hi)

    @staticmethod
    def _refine_peak_1d(grid, values, step):
        """Locate the discrete maximum on ``grid`` with 3-point parabolic refinement.

        Args:
            grid: Uniformly spaced 1D abscissa array.
            values: Function values aligned with ``grid``.
            step: Grid spacing ``grid[1] - grid[0]``.

        Returns:
            Refined peak position as a Python float.
        """

        peak_pos = int(np.argmax(values))
        lag_peak = float(grid[peak_pos])
        if 0 < peak_pos < len(values) - 1:
            y0, y1, y2 = values[peak_pos - 1], values[peak_pos], values[peak_pos + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom != 0.0:
                offset = 0.5 * (y0 - y2) / denom
                if abs(offset) < 1.0:
                    lag_peak = float(grid[peak_pos] + offset * step)

        return lag_peak

    @staticmethod
    def _find_func_peak_1d(func, grid, extra_points=None):
        """Find the global maximum of ``func`` over ``grid`` via local refinement.

        Evaluates ``func`` on the dense union of ``grid`` and any
        ``extra_points`` (such as fitted component centers), identifies the
        global discrete argmax, and refines only inside the tight local
        bracket around it so wide-window golden-section searches never
        underflow into flat Gaussian tails.

        Args:
            func: Vectorized callable ``x -> y``.
            grid: Sorted 1D search grid spanning the allowed delay bounds.
            extra_points: Optional sequence of extra candidate abscissae.

        Returns:
            Abscissa of the maximum as a Python float.
        """

        lo_t = float(grid[0])
        hi_t = float(grid[-1])
        if extra_points is not None:
            extras = np.asarray(extra_points, dtype=float)
            extras = extras[np.isfinite(extras) & (extras >= lo_t) & (extras <= hi_t)]
            sample_grid = np.unique(np.concatenate([grid, extras])) if extras.size > 0 else grid
        else:
            sample_grid = grid

        sample_vals = np.asarray(func(sample_grid), dtype=float)
        peak_idx = int(np.argmax(sample_vals))
        peak_x = float(sample_grid[peak_idx])
        peak_y = float(sample_vals[peak_idx])

        b_lo = float(sample_grid[max(0, peak_idx - 1)])
        b_hi = float(sample_grid[min(len(sample_grid) - 1, peak_idx + 1)])
        if b_hi > b_lo:
            opt_res = minimize_scalar(
                lambda x: -float(func(x)), bounds=(b_lo, b_hi), method='bounded'
            )
            refined_x = float(opt_res.x)
            refined_y = float(func(refined_x))
            if np.isfinite(refined_y) and refined_y >= peak_y:
                peak_x = refined_x

        return peak_x

    def _select_ccf_window(self, width_bins, threshold):
        """Select CCF delay-index window around the observed CCF peak."""

        pidx = int(np.argmax(self.ccfs))
        pval = float(self.ccfs[pidx])
        nccf = len(self.ccfs)

        if width_bins is None and threshold is None:
            return np.arange(nccf)
        if width_bins is not None:
            lo = max(0, pidx - width_bins)
            hi = min(nccf, pidx + width_bins + 1)

            return np.arange(lo, hi)

        if pval <= 0.0:
            warnings.warn(
                'observed CCF peak is non-positive; ignoring threshold and using full CCF',
                UserWarning,
                stacklevel=3,
            )

            return np.arange(nccf)

        lidx = pidx
        while lidx > 0 and self.ccfs[lidx - 1] >= threshold * pval:
            lidx -= 1
        ridx = pidx
        while ridx < nccf - 1 and self.ccfs[ridx + 1] >= threshold * pval:
            ridx += 1

        return np.arange(lidx, ridx + 1)

    def _fit_ccf_gp(self, fit_taus, all_fit_ccfs):
        """Fit a shared GP kernel to the observed CCF and locate all MC peaks."""

        try:
            kernel = 1.0 * RBF(length_scale=0.1) + WhiteKernel(noise_level=0.01)
            gpr = GaussianProcessRegressor(
                kernel=kernel, n_restarts_optimizer=5, random_state=450001
            )
            gpr.fit(fit_taus.reshape(-1, 1), all_fit_ccfs[0])
            gp_k_star = gpr.kernel_(self.itp_taus.reshape(-1, 1), fit_taus.reshape(-1, 1))
            alphas = cho_solve((gpr.L_, True), all_fit_ccfs.T)
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                all_mu = (gp_k_star @ alphas).T
            if not np.all(np.isfinite(all_mu)):
                raise ValueError('GP prediction produced non-finite values')
        except Exception as err:
            raise RuntimeError('failed to fit the CCF for the original light curves') from err

        step = float(self.itp_taus[1] - self.itp_taus[0])
        mc_fit_lags = [self._refine_peak_1d(self.itp_taus, mu, step) for mu in all_mu]

        return all_mu[0], mc_fit_lags

    def _fit_ccf_polyfit(self, fit_taus, all_fit_ccfs, poly_deg):
        """Fit a polynomial to all MC CCF curves and locate each peak analytically."""

        try:
            all_coeffs = np.polyfit(fit_taus, all_fit_ccfs.T, deg=poly_deg)
        except Exception as err:
            raise RuntimeError('failed to fit the CCF for the original light curves') from err

        itp_ccfs = np.polyval(all_coeffs[:, 0], self.itp_taus)
        lo_t, hi_t = self.nrange
        mc_fit_lags = []
        for i in range(all_coeffs.shape[1]):
            coeffs = all_coeffs[:, i]
            candidates = [lo_t, hi_t]
            deriv = np.polyder(coeffs)
            if deriv.size > 0 and np.any(deriv != 0.0):
                roots = np.roots(deriv)
                real_roots = roots[np.abs(roots.imag) < 1e-9].real
                in_bounds = real_roots[(real_roots > lo_t) & (real_roots < hi_t)]
                candidates.extend(float(root) for root in in_bounds)
            lag_i = float(candidates[int(np.argmax(np.polyval(coeffs, candidates)))])
            mc_fit_lags.append(lag_i)

        return itp_ccfs, mc_fit_lags

    def _fit_ccf_per_sample(self, method, fit_taus, all_fit_ccfs, spline_s):
        """Locate CCF peaks per realisation for argmax, spline, and parametric models."""

        search_grid = (
            np.unique(np.concatenate([fit_taus, self.itp_taus]))
            if method in ('spline', 'double_gaussian')
            else None
        )
        spline_k = min(3, len(fit_taus) - 1)
        itp_ccfs = self.itp_ccfs
        mc_fit_lags = []
        n_failed = 0
        obs_popt = None
        obs_bounds = None

        for i, fit_ccfs in enumerate(all_fit_ccfs):
            try:
                if method == 'argmax':
                    lag_i = self._refine_peak_1d(fit_taus, fit_ccfs, self.dt)
                elif method == 'spline':
                    spline = UnivariateSpline(fit_taus, fit_ccfs, k=spline_k, s=spline_s)
                    lag_i = self._find_func_peak_1d(spline, search_grid)
                    if i == 0:
                        itp_ccfs = spline(self.itp_taus)
                else:
                    func = self.model_funcs[method]
                    if i == 0 or obs_popt is None:
                        p0, bounds = self._estimate_ccf_p0_bounds(
                            method, fit_taus, fit_ccfs, self.dt
                        )
                        obs_bounds = bounds
                    else:
                        p0 = np.clip(obs_popt, obs_bounds[0] + 1e-12, obs_bounds[1] - 1e-12)
                        bounds = obs_bounds
                    popt, _ = curve_fit(func, fit_taus, fit_ccfs, p0=p0, bounds=bounds, maxfev=5000)
                    if i == 0:
                        obs_popt = popt
                        itp_ccfs = func(self.itp_taus, *popt)
                    if method in self._UNIMODAL_MODELS:
                        lag_i = float(popt[2])
                    else:
                        lag_i = self._find_func_peak_1d(
                            lambda x, model_fn=func, params=popt: model_fn(x, *params),
                            search_grid,
                            extra_points=(popt[2], popt[5]),
                        )

                mc_fit_lags.append(lag_i)

            except Exception as err:
                if i == 0:
                    raise RuntimeError(
                        'failed to fit the CCF for the original light curves'
                    ) from err
                n_failed += 1
                continue

        return itp_ccfs, mc_fit_lags, n_failed

    def calculate(
        self,
        twin=None,
        method=None,
        width=None,
        threshold=None,
        poly_deg=None,
        spline_s=None,
        point_estimate='observed',
    ):
        """Compute the CCF lag and its Monte Carlo uncertainties.

        Performs background subtraction, applies MCCF box-smoothing when
        ``M > 1``, computes the normalised CCF for the observed data and
        all MC realisations via FFT, then fits or searches the CCF peak
        using the chosen method. Prints a summary table and stores results
        in ``self.lag`` and ``self.lag_res``.

        Args:
            twin: Optional ``[t1, t2]`` analysis window. ``None`` uses the
                full light curve.
            method: Peak-location method. One of ``'argmax'``,
                ``'polyfit'``, ``'spline'``, ``'gp'``, ``'gaussian'``,
                ``'asymmetric_gaussian'``, ``'double_gaussian'``,
                ``'lorentzian'``, or ``'pseudo_voigt'``. Defaults to
                ``'argmax'`` when ``M > 1``, otherwise ``'gp'``.
            width: Restrict the fit/search to +/-``width`` bins around the
                CCF peak (integer >= 1); ``None`` uses the full CCF.
            threshold: Restrict to the region where CCF >= ``threshold``
                times the peak value; ignored when ``width`` is also set.
            poly_deg: Polynomial degree for the ``'polyfit'`` method;
                defaults to ``min(2, len(window) - 1)``.
            spline_s: Smoothing factor for the ``'spline'`` method;
                defaults to ``0.05``.
            point_estimate: Central value reported for the lag. One of:

                - ``'observed'`` (default): lag from the unperturbed data.
                - ``'mean'``: mean of MC realisations.
                - ``'median'``: median of MC realisations.

                The 16th/84th-percentile interval from MC is reported
                regardless of this choice.

        Raises:
            ValueError: If ``point_estimate`` is not one of the allowed
                values, ``method`` is unknown, or ``M`` exceeds the number
                of selected bins.
            RuntimeError: If the CCF peak fit fails for the observed data
                or for all Monte Carlo realisations.
        """

        if method is None:
            method = 'argmax' if self.M > 1 else 'gp'

        if method not in self._ALLOWED_METHODS:
            raise ValueError(f'unknown method: {method}')

        if point_estimate not in self._POINT_ESTIMATES:
            raise ValueError(
                f"point_estimate must be 'observed'|'mean'|'median', got {point_estimate!r}"
            )

        width_bins = validate_scalar('width', width, int, allow_none=True, ge=1)

        analysis_index, analysis_window = resolve_analysis_window(self.time, twin)
        if analysis_index.size < self.M:
            raise ValueError(
                f'smoothing width M={self.M} exceeds selected window size ({analysis_index.size})'
            )

        self.generate_mc_simulation(self._DEFAULT_NMC)
        mc_xncts = self.mc_xncts[:, analysis_index]
        mc_yncts = self.mc_yncts[:, analysis_index]

        if self.M > 1:
            mc_xncts = box_smooth_batch(mc_xncts, self.M)
            mc_yncts = box_smooth_batch(mc_yncts, self.M)

        self.nsample = mc_xncts.shape[1]
        self.taus = self.dt * np.arange(-self.nsample + 1, self.nsample, 1)

        self.mc_ccfs = calculate_ccf_batch(mc_xncts, mc_yncts)
        self.ccfs = self.mc_ccfs[0]

        self.nidx = self._select_ccf_window(width_bins, threshold)

        if method != 'argmax' and self.nidx.size < 3:
            raise ValueError(
                'fit window must contain at least 3 CCF bins; relax width or threshold'
            )

        if method == 'polyfit' and poly_deg is None:
            poly_deg = min(2, len(self.nidx) - 1)

        if method == 'spline' and spline_s is None:
            spline_s = self._DEFAULT_SPLINE_S

        self.nrange = (float(self.taus[self.nidx[0]]), float(self.taus[self.nidx[-1]]))

        if method == 'argmax':
            self.itp_taus = None
            self.itp_ccfs = None
        else:
            self.itp_taus = np.linspace(self.nrange[0], self.nrange[1], self._INTERP_POINTS)
            self.itp_ccfs = np.zeros_like(self.itp_taus, dtype=float)

        fit_taus = self.taus[self.nidx]
        all_fit_ccfs = self.mc_ccfs[:, self.nidx]
        n_failed = 0

        if method == 'gp':
            self.itp_ccfs, self.mc_fit_lags = self._fit_ccf_gp(fit_taus, all_fit_ccfs)
        elif method == 'polyfit':
            self.itp_ccfs, self.mc_fit_lags = self._fit_ccf_polyfit(
                fit_taus, all_fit_ccfs, poly_deg
            )
        else:
            self.itp_ccfs, self.mc_fit_lags, n_failed = self._fit_ccf_per_sample(
                method, fit_taus, all_fit_ccfs, spline_s
            )

        if len(self.mc_fit_lags) <= 1:
            raise RuntimeError('all Monte Carlo CCF fits failed')
        if n_failed > 0:
            warnings.warn(
                f'{n_failed} of {self.nmc} Monte Carlo CCF fits failed',
                UserWarning,
                stacklevel=2,
            )

        mc_fit_lags_filter = np.asarray(self.mc_fit_lags[1:])

        if point_estimate == 'observed':
            lag_bv = self.mc_fit_lags[0]
        elif point_estimate == 'mean':
            lag_bv = float(np.mean(mc_fit_lags_filter))
        else:
            lag_bv = float(np.median(mc_fit_lags_filter))

        lag_lo, lag_hi = np.percentile(mc_fit_lags_filter, [16, 84])
        lag_err = np.diff([lag_lo, lag_bv, lag_hi])
        self.lag = [lag_bv, lag_err[0], lag_err[1]]

        self.lag_res = {
            'lag': self.lag,
            'mc_fit_lags': self.mc_fit_lags,
            'width': width,
            'threshold': threshold,
            'method': method,
            'point_estimate': point_estimate,
            'M': self.M,
            'dt': self.dt,
            'analysis_window': analysis_window,
            'taus': self.taus,
            'ccfs': self.ccfs,
            'itp_taus': self.itp_taus,
            'itp_ccfs': self.itp_ccfs,
        }

        msg = [
            f'{"lag (s)":<15}{"lag_le (s)":<15}{"lag_he (s)":<15}',
            f'{self.lag[0]:<15.6g}{self.lag[1]:<15.6g}{self.lag[2]:<15.6g}',
            f'method={method}, M={self.M:d}, dt={self.dt:.3g} s, point_estimate={point_estimate}',
        ]
        print(format_message(msg))

    def save(self, savepath):
        """Save lag results and diagnostic plots to disk.

        Serialises ``lag_res`` as a JSON file and writes two PDF figures:
        a two-panel figure via
        :class:`~heapy.temp.temp_util.LagPlotter` (the ``x``/``y`` light
        curves on top, the CCF with the fitted profile overlay on the
        bottom), and a histogram of the MC lag distribution with the
        central value and 1-sigma interval marked.

        Args:
            savepath: Directory path where output files are written; created
                if it does not exist.

        Raises:
            RuntimeError: If :meth:`calculate` has not been called yet.
        """

        if self.lag_res is None:
            raise RuntimeError('call .calculate() before .save(...)')

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.lag_res, savepath + '/lag_res.json')

        with plt_rc_context():
            plotter = LagPlotter()
            plotter.plot_curves(self.time, self.xncts, self.yncts)
            plotter.plot_analysis_window(self.lag_res['analysis_window'])
            plotter.plot_ccf(
                self.taus,
                self.mc_ccfs[0],
                self.nidx,
                itp_taus=self.itp_taus,
                itp_ccfs=self.itp_ccfs,
                lag=self.lag,
            )
            plotter.save(savepath + '/lag.pdf')

            hist_fig = plt.figure(figsize=(3.5, 3.0))
            hist_ax = hist_fig.add_subplot(1, 1, 1)
            mc_only = self.mc_fit_lags[1:]
            lo_lag, hi_lag = float(min(mc_only)), float(max(mc_only))
            if hi_lag <= lo_lag:
                half = 0.5 * self.dt
                lag_bins = np.linspace(lo_lag - half, hi_lag + half, 30)
            else:
                lag_bins = np.linspace(lo_lag, hi_lag, 30)
            hist_ax.hist(
                mc_only, lag_bins, density=False, histtype='step', color=DARK_COLORS[0], lw=0.8
            )
            hist_ax.axvline(self.lag[0], c='0.25', lw=0.75)
            hist_ax.axvline(self.lag[0] - self.lag[1], c='0.45', ls='--', lw=0.65)
            hist_ax.axvline(self.lag[0] + self.lag[2], c='0.45', ls='--', lw=0.65)
            hist_ax.set_xlabel('Lag (s)')
            hist_ax.set_ylabel('Counts')
            hist_ax.set_title(
                rf'$\tau={self.lag[0]:.4g}_{{{-self.lag[1]:+.4g}}}^{{{self.lag[2]:+.4g}}}~{{\rm s}}$'
            )
            apply_axes_ticks(hist_ax)
            hist_fig.savefig(
                savepath + '/lag_pdf.pdf', bbox_inches='tight', pad_inches=0.1, dpi=500
            )
            plt.close(hist_fig)
