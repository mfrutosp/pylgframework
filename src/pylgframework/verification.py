"""Statistical verification of the barycentre pipeline.

Three checks on the Monte Carlo uncertainty, all reproducible from the public
contract of the package:

1. :func:`coverage` -- empirical coverage of the ``median +- k sigma`` region of
   the barycentre cloud (marginal per axis, joint in 3D/6D). The cloud is
   generated from the observational density, so the fraction of realizations
   inside any region is a Monte Carlo estimate of the probability area, with
   binomial uncertainty ``sqrt(P(1-P)/N)``.

2. :func:`linearised_sigmas` -- first-order (Gauss) propagation of the declared
   observable uncertainties through the full observable -> barycentre chain,
   with no sampling, and the per-observable variance shares.

3. :func:`truncation_test` -- Monte Carlo with Gaussians truncated at +-k sigma
   versus untruncated Gaussians, with common random numbers, compared with the
   linearised value. It quantifies the effect of the truncation convention on
   the output dispersion and the excess due to the nonlinearity of the
   mass-weighted map (the barycentre is a ratio of random variables).

Observables are treated as statistically independent in all three checks: the
pipeline does not propagate correlations between declared errors.

Reference: Frutos Plaza (2026), "Statistical verification of the Local Group
barycentre pipeline: empirical coverage, truncation effects, and linearized
error propagation" (supplementary note of the barycentre manuscript).
"""
from math import erf, exp, pi, sqrt

import numpy as np
import pandas as pd

from pylgframework.barycentre import Result, _bc, _resolve
from pylgframework.constants import MEMBERSHIPS, NAMES, TRUNC
from pylgframework.frames import helio_to_galactocentric
from pylgframework.sampling import DEFAULT_SIGMAS

__all__ = ["coverage", "linearised_sigmas", "truncation_test", "verify",
           "truncation_factor"]

_BC_COLS = ["bc0_x", "bc0_y", "bc0_z", "bc0_vx", "bc0_vy", "bc0_vz"]
_AXES = ["x", "y", "z", "vx", "vy", "vz"]
# observables that enter the barycentre; anything else in ``sigmas`` (e.g. the
# NFW concentration ``c``) is sampled by the package but does not affect it
_OBSERVABLES = ("m", "mu", "pmra", "pmdec", "vlos")


def truncation_factor(k=TRUNC):
    """sigma_eff / sigma of a Gaussian truncated at +-k sigma (two-sided)."""
    phi = exp(-0.5 * k * k) / sqrt(2.0 * pi)
    Phi = 0.5 * (1.0 + erf(k / sqrt(2.0)))
    return sqrt(max(0.0, 1.0 - 2.0 * k * phi / (2.0 * Phi - 1.0)))


def _cloud(result):
    if isinstance(result, Result):
        return result.cloud
    if isinstance(result, pd.DataFrame):
        return result
    raise TypeError("coverage() expects a Result or its .cloud DataFrame")


def _keys(sig):
    """(galaxy, observable) pairs that enter the barycentre, in a fixed order."""
    return [(g, k) for g in NAMES for k in sig.get(g, ()) if k in _OBSERVABLES]


def _bary_batch(base, zero, idx, keys, q):
    """Barycentre (pos, vel) for K realizations of the sampled observables.

    ``q`` has shape (K, len(keys)) and follows the order of ``keys``; every
    observable not in ``keys`` stays at its fiducial value. Returns (K, 6).
    """
    K = q.shape[0]
    cols = {key: q[:, i] for i, key in enumerate(keys)}

    def get(gal, name):
        return cols[(gal, name)] if (gal, name) in cols else np.full(K, base[gal][name], float)

    m = np.empty((K, 4))
    r, v = np.zeros((K, 4, 3)), np.zeros((K, 4, 3))
    for j, gal in enumerate(NAMES):
        m[:, j] = get(gal, "m")
        if gal == "MilkyWay":
            continue                       # MW at rest at the origin
        r[:, j], v[:, j] = helio_to_galactocentric(
            np.full(K, base[gal]["ra"], float), np.full(K, base[gal]["dec"], float),
            get(gal, "mu"), get(gal, "pmra"), get(gal, "pmdec"), get(gal, "vlos"))
    for gal in zero:                       # bodies removed AFTER sampling
        m[:, NAMES.index(gal)] = 0.0
    p, w = _bc(m, r, v, idx)
    return np.hstack([p, w])


def coverage(result, k=2.0, center="median"):
    """Empirical coverage of the ``center +- k sigma`` region of the cloud.

    ``sigma`` is the sample standard deviation (ddof=1) of the ensemble along
    each coordinate, not the input uncertainty of the observables.

    Parameters
    ----------
    result : :class:`~pylgframework.barycentre.Result` or DataFrame
        A barycentre result (``barycentre(...)``) or its ``.cloud``.
    k : half-width of the region in sigmas.
    center : ``"median"`` or ``"mean"``.

    Returns
    -------
    DataFrame with one row per axis (``x, y, z, vx, vy, vz``) and two joint rows
    (``joint_3d_pos`` and ``joint_6d``). Columns: ``center, sd, lo, hi, coverage,
    coverage_err, left_tail, right_tail, skewness``. The joint rows only fill
    ``coverage`` and ``coverage_err``.
    """
    df = _cloud(result)
    X = df[_BC_COLS].to_numpy(float)
    c = np.median(X, axis=0) if center == "median" else X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    lo, hi = c - k * sd, c + k * sd
    inside = (X >= lo) & (X <= hi)
    cov = inside.mean(axis=0)
    err = np.sqrt(np.maximum(cov * (1 - cov), 0.0) / len(df))
    mu = X.mean(axis=0)
    skew = ((X - mu) ** 3).mean(axis=0) / sd ** 3
    out = pd.DataFrame({
        "center": c, "sd": sd, "lo": lo, "hi": hi,
        "coverage": cov, "coverage_err": err,
        "left_tail": (X < lo).mean(axis=0),
        "right_tail": (X > hi).mean(axis=0), "skewness": skew}, index=_AXES)
    for tag, mask in (("joint_3d_pos", inside[:, :3].all(axis=1)),
                      ("joint_6d", inside.all(axis=1))):
        p = mask.mean()
        out.loc[tag] = {"center": np.nan, "sd": np.nan, "lo": np.nan, "hi": np.nan,
                        "coverage": p, "coverage_err": sqrt(p * (1 - p) / len(df)),
                        "left_tail": np.nan, "right_tail": np.nan, "skewness": np.nan}
    return out


def linearised_sigmas(source, sigmas=None, membership="4", step=0.01):
    """First-order Gauss propagation of the observable sigmas to the barycentre.

    The observable -> barycentre map is differentiated by central finite
    differences at the nominal fiducial, with a step of ``step`` times the
    declared 1-sigma of each observable, and the linearized covariance is
    ``J diag(sigma_q^2) J^T``. No sampling is involved. The default step
    (0.01 sigma) is converged: 0.1 sigma agrees to 0.02 per cent, whereas
    1 sigma overestimates the position dispersions by 1.1--1.6 per cent because
    the secant slope already contains part of the nonlinearity of the map.

    Returns a dict with keys:
    ``nominal`` (6,), ``gauss_sd`` (per axis), ``gauss_sd_trunc`` (times the
    input-level truncation factor; a partial compensation, not an exact
    identity for the output), ``truncation_factor``, ``jacobian`` (6 x n_obs),
    ``shares`` (per-axis fractional variance contribution of each observable,
    descending) and ``keys``.
    """
    name, base, zero = _resolve(source)
    sig = DEFAULT_SIGMAS if sigmas is None else sigmas
    idx = MEMBERSHIPS[membership]
    keys = _keys(sig)
    s = np.array([sig[g][k] for g, k in keys], float)
    q0 = np.array([base[g][k] for g, k in keys], float)
    n = len(keys)
    # one batch: rows 0..n-1 are +step, rows n..2n-1 are -step
    h = step * s
    Q = np.vstack([q0 + np.diag(h), q0 - np.diag(h)])
    B = _bary_batch(base, zero, idx, keys, Q)
    J = ((B[:n] - B[n:]) / (2.0 * h)[:, None]).T            # (6, n)
    nominal = _bary_batch(base, zero, idx, keys, q0[None])[0]
    var = (J ** 2) * s[None, :] ** 2
    gauss = np.sqrt(var.sum(axis=1))          # = sqrt(diag(J C J^T)) for diagonal C
    ft = truncation_factor()
    shares = {ax: pd.Series(var[i] / var[i].sum(), index=[f"{g}:{k}" for g, k in keys])
              .sort_values(ascending=False) for i, ax in enumerate(_AXES)}
    return dict(nominal=nominal, gauss_sd=gauss, gauss_sd_trunc=gauss * ft,
                truncation_factor=ft, jacobian=J, shares=shares, keys=keys)


def truncation_test(source, n=200_000, seed=12345, sigmas=None, membership="4", k=TRUNC):
    """Truncated (+-k sigma) versus untruncated Monte Carlo, common random numbers.

    Both ensembles use the same uniforms ``u``: ``z = Phi^-1(u)`` (untruncated)
    and ``z = Phi^-1(Phi(-k) + u (Phi(k) - Phi(-k)))`` (truncated), so the
    difference between them is attributable to the truncation alone. This is a
    vectorized, stand-alone draw: it does NOT use the per-realization scheme of
    :mod:`pylgframework.sampling` (a public contract), and its numbers are not
    those of ``barycentre()`` for the same seed.

    Requires scipy (``pip install "pylgframework[analysis]"``).

    Returns a dict with ``table`` (DataFrame: gauss_sd, mc_trunc_sd, mc_untr_sd,
    trunc/untr, untr/gauss, trunc/(gauss*f)), the ensembles ``trunc`` and
    ``untr`` (n x 6), ``nominal``, and per-axis ``mean_*``, ``median_*`` and
    ``skew_*`` for both conventions.
    """
    try:
        from scipy.special import ndtr, ndtri
    except ImportError as exc:                                  # pragma: no cover
        raise ImportError("truncation_test needs scipy: pip install "
                          "\"pylgframework[analysis]\"") from exc
    name, base, zero = _resolve(source)
    sig = DEFAULT_SIGMAS if sigmas is None else sigmas
    idx = MEMBERSHIPS[membership]
    keys = _keys(sig)
    s = np.array([sig[g][kk] for g, kk in keys], float)
    q0 = np.array([base[g][kk] for g, kk in keys], float)
    eps = 1e-16
    u = np.clip(np.random.default_rng(seed).random((n, len(keys))), eps, 1.0 - eps)
    lo, hi = ndtr(-k), ndtr(k)
    ens = {"trunc": _bary_batch(base, zero, idx, keys, q0 + s * ndtri(lo + u * (hi - lo))),
           "untr": _bary_batch(base, zero, idx, keys, q0 + s * ndtri(u))}
    lin = linearised_sigmas(source, sigmas=sigmas, membership=membership)
    f = truncation_factor(k)
    sT, sU = ens["trunc"].std(axis=0, ddof=1), ens["untr"].std(axis=0, ddof=1)
    g = lin["gauss_sd"]
    table = pd.DataFrame({"gauss_sd": g, "mc_trunc_sd": sT, "mc_untr_sd": sU,
                          "trunc/untr": sT / sU, "untr/gauss": sU / g,
                          "trunc/(gauss*f)": sT / (g * f)}, index=_AXES)
    out = dict(table=table, nominal=lin["nominal"], trunc=ens["trunc"], untr=ens["untr"],
               n=n, seed=seed, truncation_factor=f)
    for tag, X in ens.items():
        sd = X.std(axis=0, ddof=1)
        out[f"mean_{tag}"] = X.mean(axis=0)
        out[f"median_{tag}"] = np.median(X, axis=0)
        out[f"skew_{tag}"] = ((X - X.mean(axis=0)) ** 3).mean(axis=0) / sd ** 3
    return out


def verify(source, n=1000, seed=2000, membership="4", k=2.0, sigmas=None, step=0.01):
    """Run the coverage and linearisation checks on one ensemble.

    Returns a dict with the ``result`` (the ``Result``), the ``coverage`` table,
    the ``linearised`` output and ``mc_vs_gauss`` (MC and Gauss sigmas per axis,
    their ratio, raw and with the input-level truncation factor). The truncation
    test is heavier (N ~ 2e5) and is run separately with :func:`truncation_test`.
    """
    from .barycentre import barycentre
    res = barycentre(source, n=n, seed=seed, sigmas=sigmas, membership=membership)
    cov_tab = coverage(res, k=k)
    lin = linearised_sigmas(source, sigmas=sigmas, membership=membership, step=step)
    mc_sd = res.cloud[_BC_COLS].to_numpy(float).std(axis=0, ddof=1)
    ratios = pd.DataFrame({
        "mc_sd": mc_sd, "gauss_sd": lin["gauss_sd"],
        "mc/gauss": mc_sd / lin["gauss_sd"],
        "gauss_trunc": lin["gauss_sd_trunc"],
        "mc/gauss_trunc": mc_sd / lin["gauss_sd_trunc"]}, index=_AXES)
    return dict(result=res, coverage=cov_tab, linearised=lin, mc_vs_gauss=ratios)
