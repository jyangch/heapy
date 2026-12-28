"""Weighted-least-squares polynomial fitting with BIC model selection.

Provides :class:`Polynomial`, a thin wrapper around :mod:`numpy.linalg`
that exposes a ``fit``/``val`` interface and implements the GBM/GECAM
two-pass fitting recipe used for Poisson-rate backgrounds.
"""

import math
import warnings

import numpy as np


class Polynomial:
    """Fit a polynomial background via BIC-selected weighted least squares.

    The default ``'2pass'`` method iterates a uniform-weight pass followed
    by a model-variance-weighted pass across degrees ``0..4`` and selects
    the lowest-BIC degree among constrained full-sample candidates (full
    rank and positive degrees of freedom, falling back only if none
    qualify). Coefficient covariance is propagated so :meth:`val` can
    return per-point 1-sigma errors.

    Attributes:
        method: Selected fitting strategy.
        x, y: Inputs to the last :meth:`fit` call.
        deg: User-supplied degree (``None`` enables BIC search).
        dx: Per-point width used to convert rate to counts for the variance.
        ls_res: Fit dict returned by the winning call to :meth:`ls_polyfit`.
        best_deg, best_bic, bic_list, deg_list: BIC selection bookkeeping.

    Example:
        >>> poly = Polynomial.set_method('2pass')
        >>> poly.fit(time, rate, dx=exp)
        >>> mo, err = poly.val(time_new)
    """

    _ALLOWED_METHODS = ('2pass',)
    _DEFAULT_DEGREES = (0, 1, 2, 3, 4)

    def __init__(self, method='2pass'):
        """Store the fitting strategy identifier.

        Args:
            method: Strategy name; currently only ``'2pass'`` is supported.
        """

        self.method = method
        self.ls_res = None
        self._u_coeff = None
        self._u_covar = None
        self._x_shift = 0.0
        self._x_scale = 1.0

    @classmethod
    def set_method(cls, method='2pass'):
        """Validate ``method`` and return a configured :class:`Polynomial`.

        Args:
            method: Strategy name; must be ``'2pass'``.

        Returns:
            A new :class:`Polynomial` bound to ``method``.

        Raises:
            ValueError: If ``method`` is not ``'2pass'``.
        """

        if method not in cls._ALLOWED_METHODS:
            raise ValueError('invalid method')

        return cls(method=method)

    @staticmethod
    def ls_polyval(x, coeff, covar=None, x_shift=0.0, x_scale=1.0):
        """Evaluate a polynomial and optionally its propagated 1-sigma error.

        With ``covar`` supplied, the returned error is the diagonal of
        ``X @ covar @ X^T``, clipped at zero before the square root. When
        evaluating fits obtained on large coordinates (e.g. mission elapsed
        time ``~1e8 s``), pass the centered ``u_coeff`` / ``u_covar`` along
        with ``x_shift`` and ``x_scale`` from :meth:`ls_polyfit` to avoid
        raw-coordinate power-basis cancellation.

        Args:
            x: 1D query abscissae (non-empty).
            coeff: Polynomial coefficients in descending power order.
            covar: Optional coefficient covariance matrix
                (``order x order``).
            x_shift: Coordinate center subtracted before evaluation;
                defaults to ``0.0``.
            x_scale: Positive coordinate half-span dividing ``x - x_shift``;
                defaults to ``1.0``.

        Returns:
            ``mo`` (1D model values) when ``covar`` is ``None``; otherwise
            ``(mo, err)``.

        Raises:
            TypeError: If array shapes violate the documented contracts.
            ValueError: If ``x_shift`` is non-finite or ``x_scale <= 0``.
        """

        x_arr = np.asarray(x, dtype=float)
        coeff = np.asarray(coeff, dtype=float)
        if x_arr.ndim != 1:
            raise TypeError('expected 1D vector for x')
        if x_arr.size == 0:
            raise TypeError('expected non-empty vector for x')
        if coeff.ndim != 1:
            raise TypeError('expected 1D vector for coeff')
        if coeff.size == 0:
            raise TypeError('expected non-empty vector for coeff')

        x_shift = float(x_shift)
        x_scale = float(x_scale)
        if not np.isfinite(x_shift):
            raise ValueError('x_shift must be finite')
        if not np.isfinite(x_scale) or x_scale <= 0.0:
            raise ValueError('x_scale must be a positive finite scalar')

        x_centered = (x_arr - x_shift) / x_scale if (x_shift != 0.0 or x_scale != 1.0) else x_arr
        order = coeff.shape[0]
        lhs = np.vander(x_centered, order)
        mo = np.polyval(coeff, x_centered)

        if covar is not None:
            covar = np.asarray(covar, dtype=float)
            if covar.ndim != 2:
                raise TypeError('expected 2D vector for covar')
            if covar.shape[0] != covar.shape[1]:
                raise TypeError('expected m*m matrix for covar')
            if covar.shape[0] != order:
                raise TypeError('expected each dim of covar and coeff have same length')

            # einsum contracts directly to diag(X M_beta X^T) in O(N * order^2) memory
            diag_var = np.einsum('ij,jk,ik->i', lhs, covar, lhs)
            err = np.sqrt(np.clip(diag_var, 0.0, None))

            return mo, err

        return mo

    @staticmethod
    def _build_unscale_matrix(order, x_shift, x_scale):
        """Build the binomial transform matrix mapping centered to raw-x coefficients.

        Args:
            order: Number of polynomial coefficients (``deg + 1``).
            x_shift: Center of the coordinate transform ``u = (x - x_shift) / x_scale``.
            x_scale: Positive half-span of the coordinate transform.

        Returns:
            Lower-triangular ``(order, order)`` float64 matrix.
        """

        deg = order - 1
        mat = np.zeros((order, order), dtype=float)
        for j in range(order):
            col_power = deg - j
            inv_scale = x_scale ** (-col_power)
            for i in range(j, order):
                row_power = deg - i
                mat[i, j] = math.comb(col_power, row_power) * ((-x_shift) ** (i - j)) * inv_scale

        return mat

    @classmethod
    def _unscale_ls_res(cls, u_res):
        """Transform a centered-coordinate fit dict back to raw ``x`` coordinates.

        Retains the conditioned centered representation under ``'u_coeff'``,
        ``'u_covar'`` (when present), ``'x_shift'``, and ``'x_scale'`` alongside
        the raw-``x`` ``'coeff'`` and ``'covar'`` entries.

        Args:
            u_res: Fit result dict returned by :meth:`_solve_ls_u`.

        Returns:
            Result dict combining raw-``x`` and centered-``u`` fit parameters.
        """

        order = u_res['order']
        mat = cls._build_unscale_matrix(order, u_res['x_shift'], u_res['x_scale'])
        coeff_u = u_res['coeff']
        coeff_x = mat @ coeff_u

        ls_res = {
            'coeff': coeff_x,
            'u_coeff': coeff_u.copy(),
            'x_shift': u_res['x_shift'],
            'x_scale': u_res['x_scale'],
            'chi2': u_res['chi2'],
            'rank': u_res['rank'],
            'svs': u_res['svs'],
            'rcond': u_res['rcond'],
            'order': order,
            'dof': u_res['dof'],
            'aic': u_res['aic'],
            'bic': u_res['bic'],
        }

        if 'covar' in u_res:
            covar_u = u_res['covar']
            ls_res['u_covar'] = covar_u.copy()
            if covar_u.ndim == 2:
                ls_res['covar'] = mat @ covar_u @ mat.T
            else:
                ls_res['covar'] = np.einsum('ia,abm,jb->ijm', mat, covar_u, mat)

        return ls_res

    @staticmethod
    def _solve_ls_u(x, y, deg, rcond=None, w=None, cov=True):
        """Solve weighted least-squares polynomial regression in centered coordinates.

        Centers and scales active abscissae (``w != 0``) onto ``[-1, 1]`` and
        solves the column-normalized Vandermonde system via SVD so
        rank-deficient problems yield finite positive semi-definite covariance.

        Args:
            x: 1D abscissae (non-empty).
            y: 1D or 2D ordinates with ``y.shape[0] == x.shape[0]``.
            deg: Non-negative polynomial degree.
            rcond: Singular-value cutoff relative to the largest singular value.
            w: Optional 1D weights matching ``x``; defaults to ones.
            cov: ``True`` for ``chi2/dof``-scaled covariance, ``'unscaled'`` for
                unscaled covariance, or ``False`` to omit covariance.

        Returns:
            Dict containing centered coefficients, statistics, and transform
            parameters ``x_shift`` and ``x_scale``.
        """

        order = int(deg) + 1
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        if deg < 0:
            raise ValueError('expected deg >= 0')
        if x_arr.ndim != 1:
            raise TypeError('expected 1D vector for x')
        if x_arr.size == 0:
            raise TypeError('expected non-empty vector for x')
        if y_arr.ndim < 1 or y_arr.ndim > 2:
            raise TypeError('expected 1D or 2D array for y')
        if x_arr.shape[0] != y_arr.shape[0]:
            raise TypeError('expected x and y to have same length')

        if rcond is None:
            rcond = len(x_arr) * np.finfo(x_arr.dtype).eps

        if w is not None:
            weights = np.asarray(w, dtype=float)
            if weights.ndim != 1:
                raise TypeError('expected a 1-d array for weights')
            if weights.shape[0] != y_arr.shape[0]:
                raise TypeError('expected w and y to have the same length')
        else:
            weights = np.ones(x_arr.shape[0], dtype=float)

        active = weights != 0.0
        n_eff = int(np.count_nonzero(active))
        dof = n_eff - order

        x_ref = x_arr[active] if n_eff > 0 else x_arr
        x_min = float(np.min(x_ref))
        x_max = float(np.max(x_ref))
        x_shift = 0.5 * (x_min + x_max)
        half_span = 0.5 * (x_max - x_min)
        x_scale = half_span if half_span > 0.0 else 1.0

        if dof <= 0:
            warnings.warn(
                'The degree of freedom should be greater than zero', UserWarning, stacklevel=2
            )

        x_centered = (x_arr - x_shift) / x_scale
        lhs = np.zeros((x_arr.shape[0], order), dtype=float)
        rhs = np.zeros_like(y_arr, dtype=float)
        if n_eff > 0:
            lhs[active] = np.vander(x_centered[active], order) * weights[active, np.newaxis]
            rhs[active] = (
                y_arr[active] * weights[active, np.newaxis]
                if y_arr.ndim == 2
                else y_arr[active] * weights[active]
            )

        col_norm = np.sqrt(np.sum(lhs * lhs, axis=0))
        col_nz = col_norm > 0.0
        inv_col = np.zeros_like(col_norm)
        inv_col[col_nz] = 1.0 / col_norm[col_nz]
        lhs_scaled = lhs * inv_col[np.newaxis, :]

        # solve via SVD so rank-deficient systems yield finite PSD pseudoinverse covariance
        u_mat, svs, vt_mat = np.linalg.svd(lhs_scaled, full_matrices=False)
        cutoff = rcond * svs[0] if svs.size > 0 and svs[0] > 0.0 else 0.0
        valid_s = svs > cutoff
        rank = int(np.sum(valid_s))
        inv_s = np.zeros_like(svs)
        inv_s[valid_s] = 1.0 / svs[valid_s]

        v_inv_s = vt_mat.T * inv_s[np.newaxis, :]
        # guard benign Apple Accelerate BLAS matmul FPE flags while checking finiteness
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            coeff_scaled = v_inv_s @ (u_mat.T @ rhs)
            fit = lhs_scaled @ coeff_scaled
        if not (np.all(np.isfinite(coeff_scaled)) and np.all(np.isfinite(fit))):
            raise ValueError('polynomial least-squares fit produced non-finite values')

        coeff = (coeff_scaled.T * inv_col).T

        if rank != order:
            warnings.warn('Polyfit may be poorly conditioned', UserWarning, stacklevel=2)

        resids = (
            float(np.sum((rhs - fit) ** 2)) if y_arr.ndim == 1 else np.sum((rhs - fit) ** 2, axis=0)
        )

        aic = resids + 2 * order
        bic = resids + order * np.log(max(n_eff, 1))

        u_res = {
            'coeff': coeff,
            'chi2': resids,
            'rank': rank,
            'svs': svs,
            'rcond': rcond,
            'order': order,
            'dof': dof,
            'aic': aic,
            'bic': bic,
            'x_shift': x_shift,
            'x_scale': x_scale,
        }

        if cov:
            pinv_gram = v_inv_s @ v_inv_s.T
            covar = pinv_gram * np.outer(inv_col, inv_col)
            cov_scale = 1.0 if cov == 'unscaled' else (resids / dof if dof > 0 else 1.0)
            covar = covar * cov_scale if y_arr.ndim == 1 else covar[:, :, np.newaxis] * cov_scale
            u_res['covar'] = covar

        return u_res

    @classmethod
    def ls_polyfit(cls, x, y, deg, rcond=None, w=None, cov=True):
        """Fit a weighted least-squares polynomial and return diagnostic stats.

        Centers and scales ``x`` internally onto ``[-1, 1]`` for numerical
        conditioning, solves via SVD, and rescales the resulting coefficients
        and pseudoinverse covariance back to the original ``x`` basis. AIC
        and BIC use the weighted sum of squared residuals and the effective
        sample count ``sum(w != 0)``.

        Args:
            x: 1D abscissae (non-empty).
            y: 1D or 2D ordinates with ``y.shape[0] == x.shape[0]``.
            deg: Non-negative polynomial degree.
            rcond: Cutoff for small singular values; defaults to
                ``len(x) * eps``.
            w: Per-point weights; defaults to ones.
            cov: ``True`` returns scaled covariance, ``"unscaled"`` skips
                the ``chi2/dof`` rescaling, ``False`` omits covariance.

        Returns:
            Dict with keys ``coeff``, ``u_coeff``, ``x_shift``, ``x_scale``,
            ``chi2``, ``rank``, ``svs``, ``rcond``, ``order``, ``dof``,
            ``aic``, ``bic`` (plus ``covar`` and ``u_covar`` when ``cov`` is
            truthy).

        Raises:
            ValueError: If ``deg < 0``.
            TypeError: If array shapes violate the documented contracts.

        Warning:
            Emits ``UserWarning`` on rank deficiency or non-positive dof.
        """

        u_res = cls._solve_ls_u(x, y, deg, rcond=rcond, w=w, cov=cov)

        return cls._unscale_ls_res(u_res)

    def two_pass(self):
        """Run the GBM/GECAM-style two-pass polynomial fit with BIC selection.

        For each candidate degree, runs a uniform-weight pass followed by
        a model-variance-weighted pass and records the BIC. For automatic
        degree selection, compares BIC across full-rank, positive-dof
        candidates evaluated on all data points first (falling back to
        partially weighted constrained models or the lowest degree only if
        none qualify).

        Populates :attr:`deg_list`, :attr:`bic_list`, :attr:`best_bic`,
        :attr:`best_deg`, and :attr:`ls_res`.

        Weighting scheme follows the GBM / GECAM background-fitting recipe:
        first pass is unweighted, second pass re-weights by model-rate
        variance so poorly-fit bins don't anchor the solution.
        Derivation: rate * livetime = counts; var(counts) = counts (Poisson);
        var(rate) = var(counts) / livetime^2 = rate / livetime.
        """

        time = self.x
        rate = self.y
        dt = self.dx

        self.deg_list = list(self._DEFAULT_DEGREES) if self.deg is None else [self.deg]

        n_total = len(time)
        self.bic_list = []
        self.best_bic = np.inf
        self.best_deg = None
        best_u_res = None
        partial_bic = np.inf
        partial_deg = None
        partial_u_res = None
        fallback_bic = np.inf
        fallback_deg = None
        fallback_u_res = None

        for deg in self.deg_list:
            # reset to uniform weights at the start of every candidate degree
            weight = np.ones_like(rate)
            for ipass in range(2):
                u_res = self._solve_ls_u(time, rate, deg, w=weight, cov=True)
                x_centered = (time - u_res['x_shift']) / u_res['x_scale']
                mo = self.ls_polyval(x_centered, coeff=u_res['coeff'])

                if ipass == 0:
                    variance = mo / dt
                    valid = np.isfinite(variance) & (variance > 0)
                    if np.any(valid):
                        weight = np.zeros_like(variance)
                        weight[valid] = np.sqrt(1.0 / variance[valid])
                    else:
                        weight = np.ones_like(variance)

            self.bic_list.append(u_res['bic'])

            # keep lowest-degree candidate as fallback only if no candidate is constrained
            if fallback_u_res is None:
                fallback_bic = u_res['bic']
                fallback_deg = deg
                fallback_u_res = u_res

            # auto-selection compares BIC only across full-rank, positive-dof models on the full
            # dataset so degrees that drop bins after predicting negative rates cannot win via lower N
            n_eff = int(np.count_nonzero(weight != 0))
            is_constrained = u_res['rank'] >= (deg + 1) and u_res['dof'] > 0
            if (len(self.deg_list) == 1 or (is_constrained and n_eff == n_total)) and (
                best_u_res is None or u_res['bic'] < self.best_bic
            ):
                self.best_bic = u_res['bic']
                self.best_deg = deg
                best_u_res = u_res
            elif is_constrained and (partial_u_res is None or u_res['bic'] < partial_bic):
                partial_bic = u_res['bic']
                partial_deg = deg
                partial_u_res = u_res

        if best_u_res is None and partial_u_res is not None:
            self.best_bic = partial_bic
            self.best_deg = partial_deg
            best_u_res = partial_u_res
        elif best_u_res is None:
            self.best_bic = fallback_bic
            self.best_deg = fallback_deg
            best_u_res = fallback_u_res

        self._x_shift = best_u_res['x_shift']
        self._x_scale = best_u_res['x_scale']
        self._u_coeff = best_u_res['coeff']
        self._u_covar = best_u_res.get('covar')
        self.ls_res = self._unscale_ls_res(best_u_res)

    def fit(self, x, y, deg=None, dx=None):
        """Fit a polynomial background to ``(x, y)`` using the configured method.

        Stores inputs on the instance and delegates to :meth:`two_pass`
        (the only method currently supported).

        Args:
            x: Abscissae (1D).
            y: Rate values matching ``x``.
            deg: Polynomial degree; ``None`` searches ``0..4`` by BIC.
            dx: Per-point width converting rate variance to count variance;
                scalar or 1D matching ``x``. Defaults to ``x[1] - x[0]``.

        Raises:
            ValueError: If :attr:`method` is not ``'2pass'``, ``x`` is empty,
                ``dx`` is non-positive, or ``dx`` is omitted for a 1-point fit.
            TypeError: If ``dx`` is an array whose shape does not match ``x``.
        """

        x_arr = np.asarray(x, dtype=float).copy()
        y_arr = np.asarray(y, dtype=float).copy()

        if x_arr.ndim != 1 or x_arr.size == 0:
            raise ValueError('expected non-empty 1D array for x')
        if y_arr.shape[0] != x_arr.shape[0]:
            raise TypeError('expected x and y to have same length')

        if dx is None:
            if x_arr.size < 2:
                raise ValueError('dx is required when x has fewer than 2 points')
            dx_val = float(x_arr[1] - x_arr[0])
        else:
            dx_val = np.asarray(dx, dtype=float)
            if dx_val.ndim != 0 and dx_val.shape != x_arr.shape:
                raise TypeError('if dx is array, expected dx and x to have same length')
        if np.any(dx_val <= 0):
            raise ValueError('dx must be strictly positive')

        if self.method not in self._ALLOWED_METHODS:
            raise ValueError('invalid method')

        self.x = x_arr
        self.y = y_arr
        self.deg = deg
        self.dx = dx_val
        self.ls_res = None
        self._u_coeff = None
        self._u_covar = None

        self.two_pass()

    def val(self, x):
        """Evaluate the fitted polynomial and its 1-sigma uncertainty at ``x``.

        Requires a prior :meth:`fit` call.

        Args:
            x: Query abscissae.

        Returns:
            Tuple ``(mo, err)`` -- model values and their 1-sigma errors
            propagated from the coefficient covariance.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """

        x_arr = np.asarray(x, dtype=float)

        if self.ls_res is None or self._u_coeff is None:
            raise RuntimeError('you should first perform fitting')

        x_centered = (x_arr - self._x_shift) / self._x_scale
        mo, err = self.ls_polyval(x_centered, coeff=self._u_coeff, covar=self._u_covar)

        return mo, err

    def integral(self, x):
        """Evaluate the antiderivative (anchored at the fit midpoint) and 1-sigma error.

        Returns the analytical antiderivative whose value at the fit
        midpoint ``self._x_shift`` is zero, with errors propagated from the
        centered coefficient covariance via
        ``c_int[k] = x_scale * c_u[k] / (deg + 1 - k)``. Anchoring at the
        midpoint avoids catastrophic cancellation on large MET coordinates.
        Intended as a ``bkg_integral`` callable for time-rescaling Bayesian
        blocks where only differences ``F(t1) - F(t0)`` enter.

        Args:
            x: Query abscissae.

        Returns:
            Tuple ``(mo, err)`` -- antiderivative values and 1-sigma errors.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """

        x_arr = np.asarray(x, dtype=float)

        if self.ls_res is None or self._u_coeff is None:
            raise RuntimeError('you should first perform fitting')

        coeff = self._u_coeff
        covar = self._u_covar
        x_centered = (x_arr - self._x_shift) / self._x_scale

        # antiderivative in centered coordinates: d/dx [s * Q_int(u)] = Q(u)
        powers = np.arange(len(coeff), 0, -1).astype(float)
        int_coeff = np.zeros(len(coeff) + 1)
        int_coeff[:-1] = self._x_scale * (coeff / powers)

        int_covar = np.zeros((len(coeff) + 1, len(coeff) + 1))
        if covar is not None:
            scale = np.diag(self._x_scale / powers)
            int_covar[:-1, :-1] = scale @ covar @ scale.T

        mo, err = self.ls_polyval(x_centered, coeff=int_coeff, covar=int_covar)

        return mo, err

    def block_integral(self, a, b):
        """Evaluate the definite integral over ``[a, b]`` with full coefficient covariance.

        Uses the centered integrated Vandermonde basis factored by
        ``(u_b - u_a)`` so the definite integral and its covariance
        ``J^T Cov(c_u) J`` avoid catastrophic cancellation even for narrow
        intervals on large MET coordinates.

        Args:
            a: Lower integration bound (scalar).
            b: Upper integration bound (scalar).

        Returns:
            Tuple ``(integral_val, err)`` -- definite integral value and 1-sigma
            error.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """

        if self.ls_res is None or self._u_coeff is None:
            raise RuntimeError('you should first perform fitting')

        coeff = self._u_coeff
        covar = self._u_covar

        t_low = float(a)
        t_upp = float(b)
        u_low = (t_low - self._x_shift) / self._x_scale
        u_upp = (t_upp - self._x_shift) / self._x_scale
        du = (t_upp - t_low) / self._x_scale

        order = len(coeff)
        deg = order - 1
        # factor (u_upp^(p+1) - u_low^(p+1)) / (p+1) = du / (p+1) * sum_{j=0}^p u_upp^(p-j) * u_low^j
        basis_int = np.empty(order, dtype=float)
        for idx in range(order):
            power = deg - idx
            acc = 0.0
            for j in range(power + 1):
                acc += (u_upp ** (power - j)) * (u_low**j)
            basis_int[idx] = self._x_scale * du * acc / (power + 1)

        integral_val = float(coeff @ basis_int)
        var = float(basis_int @ covar @ basis_int) if covar is not None else 0.0
        err = float(np.sqrt(max(var, 0.0)))

        return integral_val, err


class CompositePolynomial:
    """Sum of independent :class:`Polynomial` fits with the same ``val(x)`` API.

    Used to integrate a stacked Poisson-source background when each
    component carries its own polynomial fit: per-point means add
    linearly while per-point variances add in quadrature.

    Attributes:
        polys: List of constituent fitted :class:`Polynomial` instances.
    """

    def __init__(self, polys):
        """Store the constituent polynomial fits.

        Args:
            polys: Non-empty iterable of fitted :class:`Polynomial` instances;
                each must already have a non-``None`` ``ls_res``.

        Raises:
            ValueError: If ``polys`` is empty or any entry is unfitted.
            TypeError: If any entry is not a :class:`Polynomial`.
        """

        polys = list(polys)
        if len(polys) == 0:
            raise ValueError('polys must not be empty')

        for poly in polys:
            if not isinstance(poly, Polynomial):
                raise TypeError('expected a list of Polynomial instances')
            if getattr(poly, 'ls_res', None) is None:
                raise ValueError('each constituent Polynomial must already be fitted')

        self.polys = polys

    def val(self, x):
        """Evaluate the summed polynomial and propagated 1-sigma error at ``x``.

        Args:
            x: Query abscissae.

        Returns:
            Tuple ``(mo, err)`` -- sum of constituent means and the
            quadrature sum of constituent 1-sigma errors.
        """

        means, variances = [], []
        for poly in self.polys:
            mean, y_err = poly.val(x)
            means.append(mean)
            variances.append(np.asarray(y_err) ** 2)

        return np.sum(means, axis=0), np.sqrt(np.sum(variances, axis=0))

    def integral(self, x):
        """Evaluate the summed antiderivative and propagated 1-sigma error at ``x``.

        Component antiderivatives add linearly (each anchored at its own fit
        midpoint); per-point errors add in quadrature. Mirrors
        :meth:`Polynomial.integral` for use as a ``bkg_integral``
        callable in time-rescaling Bayesian blocks.

        Args:
            x: Query abscissae.

        Returns:
            Tuple ``(mo, err)`` -- sum of constituent antiderivative
            values and quadrature sum of constituent 1-sigma errors.
        """

        means, variances = [], []
        for poly in self.polys:
            mean, y_err = poly.integral(x)
            means.append(mean)
            variances.append(np.asarray(y_err) ** 2)

        return np.sum(means, axis=0), np.sqrt(np.sum(variances, axis=0))

    def block_integral(self, a, b):
        """Sum component definite integrals over ``[a, b]``; variances add in quadrature.

        Components are independent (separate coefficient covariances),
        so per-component variances sum directly. See
        :meth:`Polynomial.block_integral` for the per-component
        propagation.

        Args:
            a: Lower integration bound (scalar).
            b: Upper integration bound (scalar).

        Returns:
            Tuple ``(integral_val, err)`` -- summed definite integral and
            quadrature-summed 1-sigma error.
        """

        integrals, variances = [], []
        for poly in self.polys:
            integral_val, err = poly.block_integral(a, b)
            integrals.append(integral_val)
            variances.append(err**2)

        return float(np.sum(integrals)), float(np.sqrt(np.sum(variances)))
