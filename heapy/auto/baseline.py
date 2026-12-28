"""Baseline estimators for 1D signals.

Exposes a unified :class:`Baseline` facade over several algorithms
(``drpls``, ``snip``, ``isnip``, ``fabc``, ``goldindec``, ``mixture``).
The fitted baseline is stored on the instance and can be evaluated at
arbitrary abscissae via shape-preserving PCHIP interpolation.
"""

from astropy.stats import mad_std, sigma_clip
import numpy as np
import pybaselines
from scipy.interpolate import PchipInterpolator
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve


class Baseline:
    """Fit and evaluate a smooth baseline under a 1D signal.

    Wraps multiple baseline algorithms behind a single ``fit``/``val``
    interface. The SNIP family uses a Whittaker pre-smoothing step followed
    by symmetric shrinking-window sweeps.

    Attributes:
        method: Selected baseline algorithm identifier.
        x: Abscissae used for fitting (set by :meth:`fit`).
        y: Ordinates used for fitting (set by :meth:`fit`).
        mo: Baseline values sampled at :attr:`x` (set by :meth:`fit`).

    Example:
        >>> bl = Baseline.set_method('drpls')
        >>> bl.fit(x, y)
        >>> baseline = bl.val(x_new)
    """

    _ALLOWED_METHODS = ('drpls', 'snip', 'isnip', 'fabc', 'goldindec', 'mixture')
    _MAX_AUTO_GRID = 2000
    _COARSE_GRID_SIZE = 1000
    _MAX_SMOOTH_LAMBDA = 1e9

    def __init__(self, method='drpls'):
        """Store the baseline algorithm identifier.

        Args:
            method: Algorithm name; one of ``'drpls'``, ``'snip'``,
                ``'isnip'``, ``'fabc'``, ``'goldindec'``, ``'mixture'``.
        """

        self.method = method
        self.mo = None
        self._spline = None
        self._antider = None

    @classmethod
    def set_method(cls, method='drpls'):
        """Validate ``method`` and return a configured :class:`Baseline`.

        Args:
            method: Algorithm name; one of ``'drpls'``, ``'snip'``,
                ``'isnip'``, ``'fabc'``, ``'goldindec'``, ``'mixture'``.

        Returns:
            A new :class:`Baseline` bound to ``method``.

        Raises:
            ValueError: If ``method`` is not a recognized baseline algorithm.
        """

        if method not in cls._ALLOWED_METHODS:
            raise ValueError('invalid method')

        return cls(method=method)

    @staticmethod
    def speyediff(N, d, format='csc'):
        """Build the sparse ``d``-th order finite-difference matrix of size ``N``.

        Used as the penalty operator in Whittaker smoothing.

        Args:
            N: Number of samples (rows of the identity before differencing).
            d: Difference order; must be non-negative.
            format: Sparse storage format passed to ``scipy.sparse.diags``.

        Returns:
            A ``(N - d) x N`` sparse difference matrix.

        Raises:
            ValueError: If ``d < 0``.
        """

        if d < 0:
            raise ValueError('d must be non-negative')

        shape = (N - d, N)
        diagonals = np.zeros(2 * d + 1)
        diagonals[d] = 1.0
        for _ in range(d):
            diagonals = diagonals[:-1] - diagonals[1:]
        offsets = np.arange(d + 1)

        return sparse.diags(diagonals, offsets, shape, format=format)

    def whittaker_smooth(self, y, lam, d, w):
        """Solve the weighted Whittaker smoothing normal equations.

        Minimizes ``||W^{1/2} (y - smooth_y)||^2 + lam * ||D^d smooth_y||^2``.

        Args:
            y: Signal to smooth (1D).
            lam: Penalty strength; larger values yield smoother output.
            d: Difference order of the penalty.
            w: Per-point weights matching ``y``.

        Returns:
            Tuple ``(coefmat, smooth_y)`` -- the coefficient matrix and the
            smoothed signal.
        """

        y_vec = np.asarray(y).ravel()
        n_pts = len(y_vec)
        diff_mat = self.speyediff(n_pts, d, format='csc')
        weight_mat = sparse.diags(w, 0, shape=(n_pts, n_pts))
        # diff_mat is real, so plain transpose equals conjugate transpose
        coefmat = weight_mat + lam * diff_mat.T.dot(diff_mat)
        smooth_y = spsolve(coefmat, weight_mat @ y_vec)

        return coefmat, smooth_y

    def get_smooth(self, y, w=None, d=None, lam=None):
        """Iteratively sigma-clip large residuals while Whittaker-smoothing.

        Runs three passes at ``sigma = 3, 2, 1``. Points flagged as
        outliers have their weights zeroed, which effectively excludes
        peaks from the smooth estimate.

        Args:
            y: Signal to smooth (1D).
            w: Initial weights; defaults to ones.
            d: Penalty difference order; defaults to ``3``.
            lam: Penalty strength; defaults to a length-dependent heuristic.

        Returns:
            The smoothed signal after outlier rejection.
        """

        y_arr = np.asarray(y, dtype=float)
        n_pts = len(y_arr)
        weights = np.ones(n_pts, dtype=float) if w is None else np.array(w, dtype=float, copy=True)
        diff_order = 3 if d is None else d
        if lam is None:
            lam = min(10 ** (4 * (np.log10(max(n_pts, 2)) - 1)), self._MAX_SMOOTH_LAMBDA)
        _, smooth_y = self.whittaker_smooth(y_arr, lam, diff_order, weights)

        resid = y_arr - smooth_y
        for sigma in (3, 2, 1):
            mask = sigma_clip(resid, sigma=sigma, maxiters=5, stdfunc=mad_std).mask
            weights[mask] = 0
            _, smooth_y = self.whittaker_smooth(y_arr, lam, diff_order, weights)
            resid = y_arr - smooth_y

        return smooth_y

    def _run_snip_core(self, x, y, w=None, d=None, lam=None, inte=None, pr=None, hwi=None, it=None):
        """Run the SNIP iteration core shared by :meth:`snip` and :meth:`isnip`.

        Pre-smooths ``y`` with Whittaker smoothing, downsamples into
        ``inte`` bins, runs ``it`` symmetric SNIP sweeps with shrinking
        windows, then fits a cubic polynomial through the envelope.

        Args:
            x: Abscissae (1D); used for median spacing.
            y: Signal matching ``x`` (1D).
            w: Per-point weights; defaults to ones.
            d: Difference order for the Whittaker pre-smooth.
            lam: Penalty strength for the Whittaker pre-smooth.
            inte: Number of SNIP sampling intervals.
            pr: Peak ratio controlling the half window width.
            hwi: Half window width; derived from ``inte`` and ``pr`` if omitted.
            it: Number of SNIP iterations.

        Returns:
            Tuple ``(y_arr, idx, poly_env)`` -- the input ``y``, the full integer
            index array, and the cubic-fit baseline on the SNIP envelope.
        """

        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n_pts = len(y_arr)
        weights = np.ones(n_pts, dtype=float) if w is None else np.array(w, dtype=float, copy=True)
        smooth_y = self.get_smooth(y_arr, weights, d, lam)

        # robust to non-uniform sampling: use median spacing as representative dt
        dt = float(np.median(np.diff(x_arr))) if x_arr.size > 1 else 1.0
        n_iters = 5 if it is None else it
        if inte is None:
            n_intervals = min(max(round(smooth_y.size * dt / 5), 3), smooth_y.size)
        else:
            n_intervals = min(max(int(inte), 1), smooth_y.size)
        peak_ratio = 0.4 if pr is None else pr
        half_win_init = max(round(n_intervals / 2 * peak_ratio), 1) if hwi is None else hwi

        if n_iters != 1:
            win_schedule = np.ceil(np.logspace(np.log10(half_win_init), 0.0, n_iters)).astype(int)
        else:
            win_schedule = np.array([half_win_init], dtype=int)

        lims = np.linspace(0, smooth_y.size - 1, n_intervals + 1)
        lefts = np.ceil(lims[:-1]).astype(int)
        rights = np.maximum(np.floor(lims[1:]).astype(int), lefts)
        samp_x = np.round((lefts + rights) * 0.5)

        bsl_env = np.zeros(n_intervals)
        for i in range(n_intervals):
            bsl_env[i] = smooth_y[lefts[i] : rights[i] + 1].mean()

        # SNIP iteration: symmetric forward + reverse sweeps at shrinking windows
        for i in range(n_iters):
            cur_win = win_schedule[i]
            for j in range(1, n_intervals - 1):
                half_win = min(j, cur_win, n_intervals - j - 1)
                win_mean = bsl_env[j - half_win : j + half_win + 1].mean()
                bsl_env[j] = min(win_mean, bsl_env[j])
            for j in range(1, n_intervals - 1):
                rev_idx = n_intervals - j - 1
                half_win = min(j, cur_win, n_intervals - j - 1)
                win_mean = bsl_env[rev_idx - half_win : rev_idx + half_win + 1].mean()
                bsl_env[rev_idx] = min(win_mean, bsl_env[rev_idx])

        samp_x = np.concatenate(([0], samp_x, [smooth_y.size - 1]))
        bsl_env = np.concatenate((bsl_env[:1], bsl_env, bsl_env[-1:]))
        idx = np.arange(smooth_y.size)

        deg = min(3, max(len(np.unique(samp_x)) - 1, 0))
        poly_fit = np.polyfit(samp_x, bsl_env, deg=deg)
        poly_env = np.polyval(poly_fit, idx)

        return y_arr, idx, poly_env

    def snip(self, x, y, w=None, d=None, lam=None, inte=None, pr=None, hwi=None, it=None):
        """Estimate the baseline via the SNIP algorithm.

        Args:
            x: Abscissae (1D).
            y: Signal matching ``x`` (1D).
            w, d, lam, inte, pr, hwi, it: See :meth:`_run_snip_core`.

        Returns:
            Baseline sampled on ``arange(len(y))``.
        """

        _, _, poly_env = self._run_snip_core(x, y, w, d, lam, inte, pr, hwi, it)

        return poly_env

    def isnip(self, x, y, w=None, d=None, lam=None, inte=None, pr=None, hwi=None, it=None):
        """Estimate the baseline via iteratively refined SNIP.

        Runs :meth:`_run_snip_core`, then sigma-clips residuals and re-fits a
        cubic polynomial at ``sigma = 3, 2, 1`` to sharpen the envelope.

        Args:
            x: Abscissae (1D).
            y: Signal matching ``x`` (1D).
            w, d, lam, inte, pr, hwi, it: See :meth:`_run_snip_core`.

        Returns:
            Refined baseline sampled on ``arange(len(y))``.
        """

        y_arr, idx, poly_env = self._run_snip_core(x, y, w, d, lam, inte, pr, hwi, it)

        # iterative refinement: sigma-clip residuals, re-fit cubic polynomial
        poly_resid = y_arr - poly_env
        for sigma in (3, 2, 1):
            mask = sigma_clip(poly_resid, sigma=sigma, maxiters=5, stdfunc=mad_std).mask
            keep = ~np.asarray(mask)
            n_keep = int(np.count_nonzero(keep))
            if n_keep == 0:
                break
            deg = min(3, n_keep - 1)
            poly_fit = np.polyfit(idx[keep], y_arr[keep], deg=deg)
            poly_env = np.polyval(poly_fit, idx)
            poly_resid = y_arr - poly_env

        return poly_env

    def _get_min_active_points(self):
        """Return minimum active sample count required by the configured solver."""

        return 10 if self.method == 'fabc' else 4

    def _fit_whittaker_family(self, y_vals, weights, lam, nk):
        """Dispatch ``drpls``, ``fabc``, or ``mixture`` with shared default heuristics."""

        n_pts = len(y_vals)
        lam_eff = 10 ** (4 * (np.log10(n_pts) - 1)) if lam is None else lam
        nk_eff = max(2 * n_pts - 200, 4) if nk is None else nk

        if self.method == 'drpls':
            return pybaselines.whittaker.drpls(y_vals, lam=lam_eff, eta=0.5, weights=weights)[0]
        if self.method == 'fabc':
            return pybaselines.classification.fabc(y_vals, lam=lam_eff, weights=weights)[0]
        return pybaselines.spline.mixture_model(
            y_vals, p=0.001, lam=lam_eff, diff_order=2, num_knots=nk_eff, weights=weights
        )[0]

    def _fit_coarse_whittaker(self, x, y, w, nk):
        """Fit a Whittaker-family baseline on a weighted coarse grid.

        Binning long active light curves onto a coarse grid keeps the automatic
        smoothing parameter ``lam = 10**(4 * (log10(N) - 1))`` well-conditioned
        in float64 without shrinking its physical smoothing scale.

        Args:
            x: Strictly increasing active abscissae (all weights > 0).
            y: Active ordinates matching ``x``.
            w: Strictly positive per-point weights matching ``x``.
            nk: Optional spline knot count for ``'mixture'``.

        Returns:
            1D float64 baseline evaluated on ``x``.
        """

        n_coarse = self._COARSE_GRID_SIZE
        edges = np.linspace(x[0], x[-1], n_coarse + 1)
        idx = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, n_coarse - 1)

        counts = np.bincount(idx, minlength=n_coarse)
        wsum = np.bincount(idx, weights=w, minlength=n_coarse)
        nonempty = (counts > 0) & (wsum > 0)

        wx_sum = np.bincount(idx, weights=w * x, minlength=n_coarse)
        wy_sum = np.bincount(idx, weights=w * y, minlength=n_coarse)

        x_coarse = wx_sum[nonempty] / wsum[nonempty]
        y_coarse = wy_sum[nonempty] / wsum[nonempty]
        w_coarse = wsum[nonempty] / counts[nonempty]

        if x_coarse.size < self._get_min_active_points():
            return np.full(x.shape, float(np.average(y, weights=w)), dtype=float)

        mo_coarse = self._fit_whittaker_family(y_coarse, w_coarse, lam=None, nk=nk)

        return PchipInterpolator(x_coarse, mo_coarse, extrapolate=True)(x)

    def fit(self, x, y, w=None, lam=None, nk=None, dx=None):
        """Estimate the baseline of ``(x, y)`` using the configured method.

        Populates :attr:`x`, :attr:`y`, and :attr:`mo`, and caches the
        shape-preserving cubic Hermite spline interpolator and its
        antiderivative. Fitting runs strictly on active points (``w > 0``
        and finite ``y``) so iterative solvers cannot overwrite zero-weight
        exclusion masks; inactive intervals are bridged via monotone
        interpolation with clamped endpoints. Very small active samples fall
        back to a weighted linear or constant baseline.

        Args:
            x: Monotonic 1D abscissae.
            y: Ordinates matching ``x``.
            w: Non-negative per-point weights; defaults to ones.
            lam: Smoothing strength for Whittaker-based methods.
            nk: Number of spline knots for the mixture model.
            dx: Per-point width converting rate variance to count variance;
                scalar or 1D matching ``x``. Defaults to ``x[1] - x[0]``.

        Raises:
            ValueError: If :attr:`method` is not a recognized algorithm,
                ``x`` is empty, or ``w`` contains negative/non-finite entries.
            TypeError: If ``y``, ``w``, or ``dx`` shapes do not match ``x``.
        """

        x_arr = np.asarray(x, dtype=float).copy()
        y_arr = np.asarray(y, dtype=float).copy()

        if x_arr.ndim != 1 or x_arr.size == 0:
            raise ValueError('expected non-empty 1D array for x')
        if y_arr.shape != x_arr.shape:
            raise TypeError('expected x and y to have same length')

        if w is None:
            weights = np.ones(len(y_arr), dtype=float)
        else:
            weights = np.array(w, dtype=float, copy=True)
            if weights.shape != x_arr.shape:
                raise TypeError('expected w and x to have same length')
            if not (np.all(np.isfinite(weights)) and np.all(weights >= 0.0)):
                raise ValueError('weights must be finite and non-negative')

        if dx is None:
            dx_val = float(x_arr[1] - x_arr[0]) if x_arr.size > 1 else 1.0
        else:
            dx_val = np.asarray(dx, dtype=float)
            if dx_val.ndim != 0 and dx_val.shape != x_arr.shape:
                raise TypeError('if dx is array, expected dx and x to have same length')

        if self.method not in self._ALLOWED_METHODS:
            raise ValueError('invalid method')

        self.x = x_arr
        self.y = y_arr
        self.dx = dx_val

        if self.x.size == 1:
            self.mo = self.y.copy()
            self._spline = None
            self._antider = None

            return

        active = (weights > 0.0) & np.isfinite(self.y)
        n_active = int(np.count_nonzero(active))

        if n_active == 0:
            finite_y = self.y[np.isfinite(self.y)]
            fill = float(np.median(finite_y)) if finite_y.size > 0 else 0.0
            self.mo = np.full(self.x.shape, fill, dtype=float)
            self._spline = PchipInterpolator(self.x, self.mo, extrapolate=True)
            self._antider = self._spline.antiderivative()

            return

        x_act = self.x[active]
        y_act = self.y[active]
        w_act = weights[active]

        if np.ptp(y_act) == 0.0 or n_active == 1:
            self.mo = np.full(self.x.shape, float(y_act[0]), dtype=float)
            self._spline = PchipInterpolator(self.x, self.mo, extrapolate=True)
            self._antider = self._spline.antiderivative()

            return

        if n_active < self._get_min_active_points():
            span = float(x_act[-1] - x_act[0])
            if span > 0.0:
                x_mid = 0.5 * float(x_act[0] + x_act[-1])
                u_act = (x_act - x_mid) / (0.5 * span)
                coeff = np.polyfit(u_act, y_act, deg=1, w=np.sqrt(w_act))
                x_clamped = np.clip(self.x, x_act[0], x_act[-1])
                mo = np.polyval(coeff, (x_clamped - x_mid) / (0.5 * span))
            else:
                mo = np.full(self.x.shape, float(np.average(y_act, weights=w_act)), dtype=float)
        else:
            if (
                lam is None
                and n_active > self._MAX_AUTO_GRID
                and self.method in ('drpls', 'fabc', 'mixture')
                and x_act[-1] > x_act[0]
            ):
                mo_act = self._fit_coarse_whittaker(x_act, y_act, w_act, nk)
            elif self.method == 'snip':
                mo_act = self.snip(x_act, y_act, w=w_act)
            elif self.method == 'isnip':
                mo_act = self.isnip(x_act, y_act, w=w_act)
            elif self.method == 'goldindec':
                mo_act = pybaselines.polynomial.goldindec(
                    y_act, x_act, poly_order=3, peak_ratio=0.1, weights=w_act
                )[0]
            else:
                mo_act = self._fit_whittaker_family(y_act, w_act, lam=lam, nk=nk)

            mo_act = np.asarray(mo_act, dtype=float)
            if n_active == self.x.size:
                mo = mo_act
            else:
                # bridge interior gaps with shape-preserving PCHIP and clamp
                # outer ignored spans so boundary noise never causes cubic blowup
                x_clamped = np.clip(self.x, x_act[0], x_act[-1])
                mo = PchipInterpolator(x_act, mo_act)(x_clamped)

        self.mo = np.asarray(mo, dtype=float)
        self._spline = PchipInterpolator(self.x, self.mo, extrapolate=True)
        self._antider = self._spline.antiderivative()

    def val(self, x):
        """Evaluate the fitted baseline at ``x`` via shape-preserving PCHIP interpolation.

        Args:
            x: Query abscissae.

        Returns:
            Interpolated baseline values at ``x``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """

        if self.mo is None:
            raise RuntimeError('you should first perform fitting')

        x = np.asarray(x, dtype=float)

        if self._spline is None:
            return np.full(x.shape, float(self.mo[0]), dtype=float)

        return self._spline(x)

    def integral(self, x):
        """Evaluate the cumulative integral of the fitted baseline at ``x``.

        Uses the cached PCHIP antiderivative whose value at the leftmost
        fitting abscissa ``self.x[0]`` is 0; integration is analytical
        within the piecewise cubic representation.

        Args:
            x: Query abscissae.

        Returns:
            Antiderivative values at ``x``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """

        if self.mo is None:
            raise RuntimeError('you should first perform fitting')

        x = np.asarray(x, dtype=float)

        if self._antider is None:
            return float(self.mo[0]) * (x - float(self.x[0]))

        return self._antider(x)
