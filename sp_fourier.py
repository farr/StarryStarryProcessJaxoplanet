"""Spectral (Fourier-space) likelihood for the JAX starry process.

Why this is fast
----------------
For a rigidly rotating star with no occultor, the flux is a trigonometric
polynomial of degree ``lmax`` in the rotation phase ``theta``:

    f(theta) = Phi(theta) @ a,     Phi = [1, cos(m theta), sin(m theta)], m = 1..lmax

with ``a = W(inc) @ y`` for a Ylm vector ``y``.  So whatever the number of
epochs, the light-curve GP has rank ``2*lmax + 1`` (31 at lmax = 15), and the
data enter only through three sufficient statistics per star,

    Phi^T Phi / s^2,   Phi^T f / s^2,   f^T f / s^2,

which are computed once (:func:`precompute_data`).

Moreover the starry process has a uniform longitude distribution, so the flux
GP is stationary in phase: the covariance of ``a`` is *diagonal*, with the same
variance ``k_m`` for the cos and sin coefficient of each order ``m`` (a power
spectrum), and only the m = 0 coefficient has a non-zero mean.  As a function
of inclination, ``k_m`` is a polynomial of degree ``lmax`` in ``cos(2 inc)``
whose coefficients are a fixed linear map of the hypergeometric sequences
``qlphi_all(alpha, beta)``.  The (lmax+1)^2 x (lmax+1)^2 Ylm covariance, the
(ntimes, N, N) rotation tensors and the N x N solves are never formed.

Per likelihood evaluation the cost is
    * once:      ~0.15 M flops (spectrum coefficients; independent of the number of stars)
    * per star:  one (2 lmax+1) x (2 lmax+1) Cholesky.

Everything here is built numerically from the reference implementation in this
repository (``design_matrix_jaxoplanet.design_matrix`` and the constants in
``SabinasStarryProcess_fast``), so conventions (phases, normalisation, limb
darkening) are inherited rather than re-derived.  The constructor asserts the
reductions it relies on (band limits, +/-mu symmetry, even-cosine inclination
dependence) to ~1e-10.

Mode ordering of every length-(2K+1) "trig" vector: [1, cos(1x)..cos(Kx), sin(1x)..sin(Kx)].
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

import SabinasStarryProcess_fast as ssp

__all__ = [
    "trig_basis",
    "cheb_basis",
    "fourier_constants",
    "FourierStarryProcess",
    "precompute_data",
    "sufficient_stats",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _trig_basis_np(x, K):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k = np.arange(1, K + 1)
    xk = x[:, None] * k[None, :]
    return np.concatenate([np.ones((len(x), 1)), np.cos(xk), np.sin(xk)], axis=1)


def trig_basis(x, K):
    """[1, cos(k x), sin(k x)] for k = 1..K; shape x.shape + (2K+1,)."""
    x = jnp.asarray(x)
    k = jnp.arange(1, K + 1)
    xk = x[..., None] * k
    return jnp.concatenate([jnp.ones_like(x)[..., None], jnp.cos(xk), jnp.sin(xk)], axis=-1)


def cheb_basis(y, K):
    """Chebyshev T_0(y)..T_K(y); shape y.shape + (K+1,).  T_j(cos(2 inc)) = cos(2 j inc)."""
    y = jnp.asarray(y)
    Ts = [jnp.ones_like(y), y]
    for _ in range(1, K):
        Ts.append(2.0 * y * Ts[-1] - Ts[-2])
    return jnp.stack(Ts[: K + 1], axis=-1)


def _reference_design(lmax, th, u=()):
    """jit-compiled reference design matrix M(inc) on the phase grid `th` (ntheta, N)."""
    from design_matrix_jaxoplanet import design_matrix
    from jaxoplanet.starry.surface import Surface
    from jaxoplanet.starry.ylm import Ylm

    th = jnp.asarray(th)

    def dm(inc):
        y0 = jnp.zeros((lmax + 1) ** 2).at[0].set(1.0)    # built inside the trace (as sp.py does)
        surface = Surface(y=Ylm.from_dense(y0), inc=inc, obl=0.0, period=1.0, u=u)
        return design_matrix(surface, theta=th)

    return jax.jit(dm)


# ---------------------------------------------------------------------------
# constants (per lmax and limb-darkening vector u)
# ---------------------------------------------------------------------------
_const_cache = {}
_ARRAY_KEYS = ("Wc", "U0", "Tre", "Tim", "Gre", "Gim", "m_pair", "L_pair", "lp_pair", "lq_pair", "R1C")


def fourier_constants(lmax, u=(), cache_dir=None, verbose=False):
    """Build (once) every array that does not depend on the hyperparameters or the data.

    cache_dir: optional directory; the arrays are stored there as an .npz and reloaded
    in later sessions (building takes ~30 s at lmax = 15 because it compiles and
    evaluates the reference design matrix).
    """
    key = (int(lmax), tuple(float(x) for x in u))
    if key in _const_cache:
        return _const_cache[key]
    lmax = int(lmax)
    N = (lmax + 1) ** 2
    Kf = 2 * lmax + 1                     # number of Fourier modes in phase

    path = None
    if cache_dir is not None:
        import jaxoplanet
        tag = hashlib.sha1(repr((key, jaxoplanet.__version__, "v2")).encode()).hexdigest()[:12]
        path = os.path.join(cache_dir, f"sp_fourier_lmax{lmax}_{tag}.npz")
        if os.path.exists(path):
            with np.load(path) as z:
                const = {k: z[k] for k in _ARRAY_KEYS}
            const.update(lmax=lmax, N=N, Kf=Kf, u=key[1], report={"loaded_from": path})
            _const_cache[key] = const
            return const

    report = {}

    # -- 1. W(inc): flux Fourier coefficients a = W(inc) y, as a trig polynomial in inc.
    #       Sample the reference design matrix on a (inc, theta) grid and project.
    nth = 4 * (lmax + 1)
    th = 2 * np.pi * np.arange(nth) / nth
    ninc = 4 * (lmax + 1)
    incs = 2 * np.pi * (np.arange(ninc) + 0.5) / ninc    # Rx(inc) is analytic on the full circle
    dm = _reference_design(lmax, th, u)
    M = np.stack([np.asarray(dm(float(i))) for i in incs])           # (ninc, nth, N)
    Pth = _trig_basis_np(th, lmax)
    Wn = np.einsum("jt,itn->ijn", np.linalg.pinv(Pth), M)             # (ninc, Kf, N)
    scale = np.abs(M).max()
    report["phase_fit_resid"] = float(np.abs(M - np.einsum("tj,ijn->itn", Pth, Wn)).max() / scale)
    Pin = _trig_basis_np(incs, lmax)
    Wc = np.einsum("ki,ijn->kjn", np.linalg.pinv(Pin), Wn)            # (Kf [inc harmonic], Kf [mode], N)
    report["inc_fit_resid"] = float(np.abs(Wn - np.einsum("ik,kjn->ijn", Pin, Wc)).max() / scale)
    assert report["phase_fit_resid"] < 1e-9 and report["inc_fit_resid"] < 1e-9, report

    # -- 2. constants of the Ylm moments (validated against starry_process upstream)
    k2 = ssp._second_moment_constants(lmax)
    M1, C0, ell_row, _U0 = ssp._first_moment_constants(lmax)
    _V, mu_row = ssp._wigner_eigenbasis(lmax)
    A, B, Gl, Gr, mask = k2["A"], k2["B"], k2["Gl"], k2["Gr"], k2["mask"]
    U0 = k2["U0"]
    K = 2 * lmax + 1
    Cl = Gl @ C0                           # (N, K) complex
    Cr = Gr.T @ C0

    # second moment in the eigenbasis of the spin rotation:  Z[p, q] != 0 only if mu_p == mu_q
    #   Z[p, q] = beta_norm * e_lp * e_lq * sum_k T[pq, k] * Qphi_{lp+lq}[k]
    pp, qq = np.nonzero(mask)
    m_pair = np.abs(mu_row[pp]).astype(int)
    order = np.argsort(m_pair, kind="stable")
    pp, qq, m_pair = pp[order], qq[order], m_pair[order]
    mu_pair = mu_row[pp]
    npair = len(pp)
    T = np.zeros((npair, 4 * lmax + 1), dtype=np.complex128)
    for i in range(K):
        T[:, i:i + K] += Cl[pp, i][:, None] * Cr[qq, :]
    Te = T[:, 0::2]                        # Qphi vanishes at odd k
    lp_pair = ell_row[pp].astype(np.int32)
    lq_pair = ell_row[qq].astype(np.int32)
    L_pair = lp_pair + lq_pair

    # -- 3. inclination dependence of k_m: the product (W A)[m, p] (B W^T)[q, m] is a trig
    #       polynomial of degree 2 lmax in inc; get its coefficients by projection.
    J = 8 * (lmax + 1)
    incj = 2 * np.pi * (np.arange(J) + 0.5) / J
    Wj = np.einsum("ik,kjn->ijn", _trig_basis_np(incj, lmax), Wc)     # (J, Kf, N)
    XA = Wj @ A                                                       # (J, Kf, N)
    XB = np.einsum("pn,jan->jpa", B, Wj)                              # (J, N, Kf)
    Pp = XA[:, m_pair, pp] * XB[:, qq, m_pair]                        # (J, npair): cos mode of order m
    Pin2 = _trig_basis_np(incj, 2 * lmax)
    Pc = np.linalg.pinv(Pin2) @ Pp                                    # (4 lmax + 1, npair)
    pscale = np.abs(Pp).max()
    report["pair_inc_fit_resid"] = float(np.abs(Pp - Pin2 @ Pc).max() / pscale)
    assert report["pair_inc_fit_resid"] < 1e-9, report

    # -- 4. first moment: mean of the m = 0 Fourier coefficient
    #       m1(inc) = beta_norm * trig(inc) @ R1 @ g,  g_p = e_lp * sum_i C0[p, i] Qphi_lp[i]
    R1 = Wc[:, 0, :] @ M1                                             # (Kf, N)
    R1C_full = np.zeros((Kf, lmax + 1, lmax + 1))
    for l in range(lmax + 1):
        s, e = l * l, (l + 1) ** 2
        R1C_full[:, l, :] = R1[:, s:e] @ C0[s:e, 0::2]

    # -- 5. reductions.  Physically k_m(inc) and the mean are even about inc = 0 and about
    #       inc = pi/2 (stationarity in longitude; latitude distribution symmetric about the
    #       equator), so only cos(2 j inc), j = 0..lmax, survive; and the mu = -m pairs
    #       contribute exactly what the mu = +m pairs do.  Keep mu >= 0 pairs and even cosines
    #       and verify against the unreduced expression.
    keep = mu_pair >= 0
    wgt = np.where(mu_pair > 0, 2.0, 1.0)[keep]
    even = 2 * np.arange(lmax + 1)                                    # index of cos(2 j inc) in the 2 lmax basis
    Gre_full, Gim_full = Pc.real.T, Pc.imag.T                         # (npair, 4 lmax + 1)
    Gre = wgt[:, None] * Gre_full[keep][:, even]
    Gim = wgt[:, None] * Gim_full[keep][:, even]
    R1C = np.zeros((lmax + 1, lmax + 1, lmax + 1))                    # [j, l, i]: coefficient of cos(2 j inc)
    nj = lmax // 2 + 1
    R1C[:nj] = R1C_full[2 * np.arange(nj)]

    def _k2c(Tre_, Tim_, Gre_, Gim_, mp_, lp_, lq_, Qe, ee_l):
        ee = ee_l[lp_] * ee_l[lq_]
        qp = Qe[lp_ + lq_]
        zr = ee * (Tre_ * qp).sum(1)
        zi = ee * (Tim_ * qp).sum(1)
        out = np.zeros((lmax + 1, Gre_.shape[1]))
        np.add.at(out, mp_, zr[:, None] * Gre_ - zi[:, None] * Gim_)
        return out

    inc_test = np.linspace(0.05, np.pi / 2, 7)
    cheb =np.stack([np.cos(2 * j * inc_test) for j in range(lmax + 1)], axis=1)
    worst = 0.0
    for (al_, be_, r_) in [(9.3, 6.8, 0.35), (60.0, 2.0, 0.2), (1.5, 40.0, 0.5)]:
        Qe = np.asarray(ssp.qlphi_all(al_, be_, 2 * lmax))[:, 0::2]
        e_l = np.asarray(U0 @ np.asarray(ssp.compute_radius_moment(lmax, r_, 1.0)))
        full = _k2c(Te.real, Te.imag, Gre_full, Gim_full, m_pair, lp_pair, lq_pair, Qe, e_l) @ Pin2_at(inc_test, lmax).T
        red = _k2c(Te.real[keep], Te.imag[keep], Gre, Gim, m_pair[keep], lp_pair[keep], lq_pair[keep], Qe, e_l) @ cheb.T
        worst = max(worst, float(np.abs(full - red).max() / np.abs(full).max()))
        m_full = np.einsum("kli,l,li->k", R1C_full, e_l, Qe[: lmax + 1, : lmax + 1]) @ _trig_basis_np(inc_test, lmax).T
        m_red = np.einsum("jli,l,li->j", R1C, e_l, Qe[: lmax + 1, : lmax + 1]) @ cheb.T
        worst = max(worst, float(np.abs(m_full - m_red).max() / np.abs(m_full).max()))
    report["reduction_resid"] = worst
    assert worst < 1e-9, report

    const = dict(
        lmax=lmax, N=N, Kf=Kf, u=key[1], report=report,
        Wc=Wc, U0=U0,
        Tre=np.ascontiguousarray(Te.real[keep]), Tim=np.ascontiguousarray(Te.imag[keep]),
        Gre=np.ascontiguousarray(Gre), Gim=np.ascontiguousarray(Gim),              # (npair, lmax + 1)
        m_pair=m_pair[keep].astype(np.int32), L_pair=L_pair[keep].astype(np.int32),
        lp_pair=lp_pair[keep], lq_pair=lq_pair[keep],
        R1C=R1C,
    )
    if verbose:
        print("fourier_constants(lmax=%d): %d pairs (of %d); residuals %s" % (lmax, int(keep.sum()), npair, report))
    if path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **{k: const[k] for k in _ARRAY_KEYS})
    _const_cache[key] = const
    return const


def Pin2_at(inc, lmax):
    """Trig basis of degree 2 lmax at the given inclinations (numpy)."""
    return _trig_basis_np(inc, 2 * lmax)


# ---------------------------------------------------------------------------
# data: sufficient statistics
# ---------------------------------------------------------------------------
def precompute_data(theta, f, ferr, lmax):
    """Sufficient statistics of light curves for the rank-(2 lmax + 1) GP (numpy, done once).

    theta : (S, n) or (n,) rotation phase in radians, 2 pi t / P (need not be wrapped)
    f     : (S, n) fluxes
    ferr  : scalar, (S,), or (S, n) flux uncertainties; use np.inf (or nan fluxes) to mask
            padded epochs, so stars with different numbers of epochs can share one array

    Returns a dict of jax arrays
        L     (S, K, K)  Cholesky factor of Phi^T S^-1 Phi
        z     (S, K)     L^-1 Phi^T S^-1 f      ~ N(L^T mu_a, I + L^T K_a L)
        const (S,)       parameter-independent part of the log-likelihood
    """
    f = np.atleast_2d(np.asarray(f, dtype=float))
    S, n = f.shape
    theta = np.broadcast_to(np.asarray(theta, dtype=float), (S, n))
    ferr = np.asarray(ferr, dtype=float)
    if ferr.ndim == 1:
        ferr = ferr[:, None]
    ferr = np.broadcast_to(ferr, (S, n))
    good = np.isfinite(ferr) & np.isfinite(f)
    w = np.where(good, 1.0 / np.where(good, ferr, 1.0) ** 2, 0.0)
    f0 = np.where(good, f, 0.0)
    K = 2 * lmax + 1
    L = np.empty((S, K, K))
    z = np.empty((S, K))
    const = np.empty(S)
    for s in range(S):
        Phi = _trig_basis_np(theta[s], lmax)
        A = Phi.T @ (w[s][:, None] * Phi)
        b = Phi.T @ (w[s] * f0[s])
        try:
            L[s] = np.linalg.cholesky(A)
        except np.linalg.LinAlgError as err:
            raise ValueError(
                f"star {s}: Phi^T S^-1 Phi is not positive definite. The light curve needs at least "
                f"2*lmax+1 = {K} valid epochs at distinct rotation phases (it has {int(good[s].sum())})."
            ) from err
        z[s] = np.linalg.solve(L[s], b)
        rss = np.sum(w[s] * f0[s] ** 2) - z[s] @ z[s]
        const[s] = -0.5 * rss - 0.5 * np.sum(np.log(2 * np.pi * ferr[s][good[s]] ** 2))
    return dict(L=jnp.asarray(L), z=jnp.asarray(z), const=jnp.asarray(const))


def sufficient_stats(theta, f, ferr, lmax):
    """jax twin of :func:`precompute_data` for ONE star (theta, f, ferr of shape (n,)).

    Differentiable in theta, so it can sit inside the model when the rotation period is a
    free parameter (theta = 2 pi t / P); cost O(n K^2) per star per evaluation.
    """
    w = 1.0 / ferr ** 2
    Phi = trig_basis(theta, lmax)
    A = Phi.T @ (w[:, None] * Phi)
    b = Phi.T @ (w * f)
    L = jnp.linalg.cholesky(A)
    z = solve_triangular(L, b, lower=True)
    const = -0.5 * (jnp.sum(w * f ** 2) - z @ z) - 0.5 * jnp.sum(jnp.log(2 * jnp.pi * ferr ** 2))
    return dict(L=L, z=z, const=const)


# ---------------------------------------------------------------------------
# Gaussian log-density of the whitened statistic z ~ N(L^T mu, I + L^T diag(k) L)
# ---------------------------------------------------------------------------
def _gauss_ll(kmode, mean0, L, z):
    """Per-star log-density (without the constant); leading batch dimensions allowed."""
    Bm = jnp.einsum("...ai,...a,...aj->...ij", L, kmode, L) + jnp.eye(z.shape[-1])
    resid = z.at[..., 0].add(-L[..., 0, 0] * mean0)
    cB = jnp.linalg.cholesky(Bm)
    v = solve_triangular(cB, resid[..., None], lower=True)[..., 0]
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(cB, axis1=-2, axis2=-1)), axis=-1)
    return -0.5 * jnp.sum(v * v, axis=-1) - 0.5 * logdet


@jax.custom_vjp
def _gauss_ll_fixed_data(kmode, mean0, L, z):
    """Same value as :func:`_gauss_ll`, with a hand-written gradient w.r.t. (kmode, mean0):

        d/dk_a   = -1/2 [ (L B^-1 L^T)_aa - (L B^-1 rho)_a^2 ],     d/dmean0 = L_00 (B^-1 rho)_0

    which costs one extra triangular solve instead of differentiating through the Cholesky
    factorisation.  The data statistics (L, z) are treated as constants: their cotangents are
    returned as NaN so that differentiating through them fails loudly rather than silently.
    """
    return _gauss_ll(kmode, mean0, L, z)


def _gauss_ll_fixed_data_fwd(kmode, mean0, L, z):
    Bm = jnp.einsum("...ai,...a,...aj->...ij", L, kmode, L) + jnp.eye(z.shape[-1])
    resid = z.at[..., 0].add(-L[..., 0, 0] * mean0)
    cB = jnp.linalg.cholesky(Bm)
    v = solve_triangular(cB, resid[..., None], lower=True)[..., 0]
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(cB, axis1=-2, axis2=-1)), axis=-1)
    ll = -0.5 * jnp.sum(v * v, axis=-1) - 0.5 * logdet
    Y = solve_triangular(cB, jnp.swapaxes(L, -1, -2), lower=True)          # cB^-1 L^T, [..., i, a]
    Yv = jnp.einsum("...ia,...i->...a", Y, v)                               # L B^-1 rho
    gk = -0.5 * (jnp.sum(Y * Y, axis=-2) - Yv ** 2)
    u = solve_triangular(jnp.swapaxes(cB, -1, -2), v[..., None], lower=False)[..., 0]   # B^-1 rho
    gm = L[..., 0, 0] * u[..., 0]
    return ll, (gk, gm, L, z)


def _gauss_ll_fixed_data_bwd(res, ct):
    gk, gm, L, z = res
    return (ct[..., None] * gk, ct * gm, jnp.full_like(L, jnp.nan), jnp.full_like(z, jnp.nan))


_gauss_ll_fixed_data.defvjp(_gauss_ll_fixed_data_fwd, _gauss_ll_fixed_data_bwd)


# ---------------------------------------------------------------------------
# the process
# ---------------------------------------------------------------------------
class FourierStarryProcess:
    """Starry-process light-curve GP evaluated in the Fourier domain of the rotation phase.

    Inclinations are passed as cos(inc) (isotropic prior = Uniform(0, 1), and the spectrum
    is a polynomial in cos^2(inc), so no arccos and no 1/sin(inc) in the gradients).

    analytic_grad : use the hand-written gradient of the per-star Gaussian (about 2x cheaper
        per star in reverse mode).  It treats the data statistics as constants, which they are
        when they come from :func:`precompute_data`.  Set False when the statistics depend on
        sampled parameters (e.g. a free rotation period via :func:`sufficient_stats`), or if you
        need forward-mode / higher-order derivatives.
    """

    def __init__(self, lmax=15, u=(), cache_dir=None, analytic_grad=True, verbose=False):
        k = fourier_constants(lmax, u, cache_dir=cache_dir, verbose=verbose)
        self.analytic_grad = bool(analytic_grad)
        self.lmax = k["lmax"]
        self.Kf = k["Kf"]
        self.report = k["report"]
        self._np = k
        self._Wc = jnp.asarray(k["Wc"])
        self._U0 = jnp.asarray(k["U0"])
        self._Tre, self._Tim = jnp.asarray(k["Tre"]), jnp.asarray(k["Tim"])
        self._Gre, self._Gim = jnp.asarray(k["Gre"]), jnp.asarray(k["Gim"])
        self._m_pair, self._L_pair = jnp.asarray(k["m_pair"]), jnp.asarray(k["L_pair"])
        self._lp, self._lq = jnp.asarray(k["lp_pair"]), jnp.asarray(k["lq_pair"])
        self._R1C = jnp.asarray(k["R1C"])
        # index that expands (lmax+1,) orders to the (2 lmax + 1,) mode layout
        lm = self.lmax
        self._mode_m = jnp.asarray(np.concatenate([np.arange(lm + 1), np.arange(1, lm + 1)]))

    # -- star-independent part ------------------------------------------------
    def spectrum_coeffs(self, alpha, beta, r):
        """Hyperparameter-dependent, star-independent coefficients (single spot, unit contrast).

        Returns
            k2c (lmax+1, lmax+1): E[a_m^2] = sum_j k2c[m, j] cos(2 j inc)
            m1c (lmax+1,):        E[a_0]   = sum_j m1c[j]    cos(2 j inc)
        """
        lmax = self.lmax
        e = self._U0 @ ssp.compute_radius_moment(lmax, r, 1.0)            # (lmax+1,)
        Qe = ssp.qlphi_all(alpha, beta, 2 * lmax)[:, 0::2]                # (2 lmax+1, 2 lmax+1)
        bn = ssp.beta_norm(alpha, beta)
        ee = e[self._lp] * e[self._lq]
        qp = Qe[self._L_pair]                                             # (npair, 2 lmax+1)
        zr = ee * jnp.sum(self._Tre * qp, axis=1)
        zi = ee * jnp.sum(self._Tim * qp, axis=1)
        contrib = zr[:, None] * self._Gre - zi[:, None] * self._Gim       # (npair, lmax+1)
        k2c = bn * jax.ops.segment_sum(contrib, self._m_pair, num_segments=lmax + 1,
                                       indices_are_sorted=True)
        m1c = bn * jnp.einsum("jli,l,li->j", self._R1C, e, Qe[: lmax + 1, : lmax + 1])
        return k2c, m1c

    def power_spectrum(self, coeffs, cos_inc, c, n):
        """Variance k_m (m = 0..lmax) of the flux Fourier coefficients and the mean of a_0.

        cos_inc may have any shape; returns (var[..., lmax+1], mean0[...]).
        """
        k2c, m1c = coeffs
        x = jnp.asarray(cos_inc)
        Tb = cheb_basis(2.0 * x * x - 1.0, self.lmax)                     # cos(2 j inc)
        m1 = Tb @ m1c
        k2 = Tb @ k2c.T
        k2 = k2.at[..., 0].add(-m1 ** 2)
        return n * (jnp.pi * c) ** 2 * k2, n * jnp.pi * c * m1

    # -- likelihood -------------------------------------------------------------
    def _loglike_modes(self, var, mean0, data):
        """Gaussian log-likelihood given per-star spectra var (S, lmax+1), mean0 (S,)."""
        L, z, const = data["L"], data["z"], data["const"]
        kmode = var[..., self._mode_m]                                    # (S, K)
        fn = _gauss_ll_fixed_data if self.analytic_grad else _gauss_ll
        return fn(kmode, mean0, L, z) + const

    def log_likelihood_per_star(self, alpha, beta, r, c, n, cos_inc, data):
        """log p(f_s | alpha, beta, r, c, n, inc_s) for each star; cos_inc has shape (S,)."""
        coeffs = self.spectrum_coeffs(alpha, beta, r)
        var, mean0 = self.power_spectrum(coeffs, cos_inc, c, n)
        return self._loglike_modes(var, mean0, data)

    def log_likelihood(self, alpha, beta, r, c, n, cos_inc, data):
        return jnp.sum(self.log_likelihood_per_star(alpha, beta, r, c, n, cos_inc, data))

    def log_likelihood_inc_grid(self, alpha, beta, r, c, n, cos_inc_nodes, data):
        """log p(f_s | hyper, cos_inc = node_q) on a grid: shape (Q, S).

        Use with quadrature weights and logsumexp to marginalise each star's inclination
        (then only the population hyperparameters are sampled)."""
        coeffs = self.spectrum_coeffs(alpha, beta, r)
        var, mean0 = self.power_spectrum(coeffs, cos_inc_nodes, c, n)      # (Q, lmax+1), (Q,)
        S = data["z"].shape[0]

        def one(vm):
            v, m0 = vm
            return self._loglike_modes(jnp.broadcast_to(v, (S,) + v.shape),
                                       jnp.broadcast_to(m0, (S,)), data)

        return jax.lax.map(one, (var, mean0))

    def log_likelihood_marginal_inc(self, alpha, beta, r, c, n, data, n_nodes=64):
        """sum_s log int_0^1 p(f_s | hyper, cos_inc) d cos_inc  (isotropic inclinations),
        by Gauss-Legendre quadrature with `n_nodes` nodes in cos_inc.

        Each star's inclination is integrated out exactly (up to quadrature error), so only the
        population parameters remain to be sampled or optimised, and multimodal inclination
        likelihoods (common for single stars) cannot trap the sampler.  Cost: n_nodes times
        that of :meth:`log_likelihood`.
        """
        xg, wg = np.polynomial.legendre.leggauss(int(n_nodes))
        nodes = jnp.asarray(0.5 * (xg + 1.0))
        log_w = jnp.log(jnp.asarray(0.5 * wg))
        ll = self.log_likelihood_inc_grid(alpha, beta, r, c, n, nodes, data)
        return jnp.sum(jax.scipy.special.logsumexp(ll + log_w[:, None], axis=0))

    # -- sampling / conditioning in Fourier space -------------------------------
    def sample_flux(self, key, alpha, beta, r, c, n, cos_inc, theta, nsamples=1):
        """Prior light-curve draws for one star: (nsamples, ntimes)."""
        coeffs = self.spectrum_coeffs(alpha, beta, r)
        var, mean0 = self.power_spectrum(coeffs, cos_inc, c, n)
        kmode = jnp.clip(var[self._mode_m], 0.0)
        a = jnp.sqrt(kmode) * jax.random.normal(key, (nsamples, self.Kf))
        a = a.at[:, 0].add(mean0)
        return a @ trig_basis(theta, self.lmax).T

    def _conditional(self, alpha, beta, r, c, n, cos_inc, data_s):
        """Posterior of one star's Fourier coefficients a | f, in the stable form
        cov = D C^-1 D,  C = I + D A D,  D = diag(sqrt(k)),  A = L L^T = Phi^T S^-1 Phi."""
        coeffs = self.spectrum_coeffs(alpha, beta, r)
        var, mean0 = self.power_spectrum(coeffs, cos_inc, c, n)
        d = jnp.sqrt(jnp.clip(var[self._mode_m], 0.0))
        L, z = data_s["L"], data_s["z"]
        DL = d[:, None] * L
        cC = jnp.linalg.cholesky(jnp.eye(self.Kf) + DL @ DL.T)
        resid = z.at[0].add(-L[0, 0] * mean0)                      # z - L^T mu
        mean = d * jax.scipy.linalg.cho_solve((cC, True), DL @ resid)
        return mean.at[0].add(mean0), d, cC

    def conditional_coeffs(self, alpha, beta, r, c, n, cos_inc, data_s):
        """Posterior mean and covariance of one star's Fourier coefficients given its data
        (data_s = dict(L=(K,K), z=(K,))).  Flux prediction: trig_basis(theta, lmax) @ a."""
        mean, d, cC = self._conditional(alpha, beta, r, c, n, cos_inc, data_s)
        cov = d[:, None] * jax.scipy.linalg.cho_solve((cC, True), jnp.diag(d))
        return mean, 0.5 * (cov + cov.T)

    def sample_conditional_flux(self, key, alpha, beta, r, c, n, cos_inc, data_s, theta, nsamples=1):
        """Posterior light-curve draws for one star given its data: (nsamples, len(theta))."""
        mean, d, cC = self._conditional(alpha, beta, r, c, n, cos_inc, data_s)
        xi = jax.random.normal(key, (self.Kf, nsamples))
        a = mean[:, None] + d[:, None] * solve_triangular(cC.T, xi, lower=False)
        return (trig_basis(theta, self.lmax) @ a).T

    # -- dense cross-checks ------------------------------------------------------
    def W(self, inc):
        """(2 lmax + 1, N) map from a Ylm vector to flux Fourier coefficients (inc in radians)."""
        return jnp.einsum("k,kjn->jn", trig_basis(inc, self.lmax), self._Wc)

    def dense_fourier_moments(self, mean_ylm, cov_ylm, inc):
        """Mean and full covariance of the Fourier coefficients from Ylm moments (slow path)."""
        W = self.W(inc)
        return W @ mean_ylm, W @ cov_ylm @ W.T
