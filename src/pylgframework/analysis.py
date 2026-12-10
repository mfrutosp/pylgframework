"""
Analysis, reporting and figure generation for the barycentre pipeline.

This module extends :mod:`pylgframework.verification` with the layer that turns
its checks into a complete, self-contained instrument:

* :func:`linearized_covariance` -- full 6x6 output covariance C = J S J^T
  from the Jacobian of the pipeline (no sampling).
* :func:`minor_axis_experiment` -- which observable feeds the 0.2 kpc minor
  axis of the uncertainty region: eigenvalues of the position covariance with
  each observable (or category) masked out. Deterministic, no Monte Carlo.
* :func:`correlated_shares` -- the MW--M31 input mass correlation experiment:
  shares under a full input covariance with a declared rho. Tests the
  robustness statement of the paper (shares redistribute within the mass
  tier, the category ranking survives).
* :func:`audit_offset_in_sigma` -- the literature-era systematic expressed in
  units of the linearized (and truncated Monte Carlo) dispersion along the
  major axis of the uncertainty region.
* :func:`report` -- one call that regenerates every table of the manuscript
  (coverage, Monte Carlo vs Gauss, truncation test, ratio table) from the
  public seeds and writes CSV + LaTeX fragments + a summary with provenance.
* :func:`fig_kde_components`, :func:`fig_cloud`, :func:`fig_shares_combined`,
  :func:`fig_cmb_growth`, :func:`fig_audit_plane` -- the figures of the paper,
  regenerable from the same public seeds.

Design rules
------------
* The public sampling contract is never bypassed: every Monte Carlo number
  comes from :func:`pylgframework.barycentre.barycentre` with public seeds.
* Every table and figure records its provenance (fiducial, N, seed) in the
  output itself, so a regenerated number is never silently detached from the
  model that produced it.
* Figures need matplotlib (``pip install "pylgframework[viz]"``) and are
  optional: ``report(..., figures=False)`` works without it.

Reference: Frutos Plaza & Garcia Mateos (2026), "pylgframework: an
astrostatistical methodology and software tool to quantify the uncertainty of
the Local Group rest frame" (in preparation).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pylgframework.barycentre import Result, barycentre
from pylgframework.constants import MEMBERSHIPS, NAMES, TRUNC
from pylgframework.fiducials import get as _get_fiducial
from pylgframework.sampling import DEFAULT_SIGMAS
try:
    from pylgframework.verification import (_AXES, _BC_COLS, coverage,
                                            linearised_sigmas, truncation_test,
                                            verify)
except ImportError:
    # ``verification`` ships with the package from 0.3.0 on; until then,
    # load the local verification.py and register it under its canonical
    # name so that every import (also inside verification itself) resolves.
    import importlib.util
    import sys
    _here = os.path.dirname(os.path.abspath(__file__))
    _found = None
    for _p in (os.path.join(_here, "verification.py"), "verification.py"):
        if os.path.exists(_p):
            _found = _p
            break
    if _found is None:
        raise ImportError("pylgframework.verification not found: install the "
                          "0.3.0 release or place verification.py next to "
                          "analysis.py")
    _spec = importlib.util.spec_from_file_location("pylgframework.verification", _found)
    _vm = importlib.util.module_from_spec(_spec)
    sys.modules["pylgframework.verification"] = _vm
    _spec.loader.exec_module(_vm)
    from pylgframework.verification import (_AXES, _BC_COLS, coverage,
                                            linearised_sigmas, truncation_test,
                                            verify)

__all__ = ["linearized_covariance", "minor_axis_experiment",
           "correlated_shares", "audit_offset_in_sigma", "report",
           "fig_kde_components", "fig_cloud", "fig_shares_combined",
           "fig_cmb_growth", "fig_audit_plane"]

_CATEGORIES = {"m": "masses", "mu": "distance moduli", "pmra": "proper motions",
               "pmdec": "proper motions", "vlos": "line-of-sight velocities"}
_POS_AXES = ["x", "y", "z"]

# pretty display names for figure titles and axis labels
_PRETTY = {"wu2026": "Wu", "sawala2025": "Sawala", "vdm2019": "vdM+19",
           "vdm2012": "vdM+12", "vdm2012_3b": "vdM+12 (3)"}


# --------------------------------------------------------------------- helpers
def _sig_and_keys(source, sigmas):
    sig = DEFAULT_SIGMAS if sigmas is None else sigmas
    keys = [(g, k) for g in NAMES for k in sig.get(g, ()) if k in ("m", "mu", "pmra", "pmdec", "vlos")]
    s = np.array([sig[g][k] for g, k in keys], float)
    return sig, keys, s


def _pos_cov(C):
    """Positional 3x3 block and its eigenvalue decomposition (descending).

    C = J S J^T is positive semi-definite by construction, so any negative
    eigenvalue returned by ``eigh`` is floating-point round-off on a
    (near-)degenerate axis: it is clipped to zero before the square root.
    """
    C3 = np.asarray(C)[:3, :3]
    w, U = np.linalg.eigh(C3)
    o = np.argsort(w)[::-1]
    return np.clip(w, 0.0, None)[o], U[:, o]


# ----------------------------------------------------- 1. full covariance
def linearized_covariance(source, sigmas=None, membership="4", step=0.01):
    """Full 6x6 linearized covariance C = J diag(sigma^2) J^T and per-axis shares.

    Returns a dict with ``C`` (6x6), ``lam`` (position eigenvalues, descending,
    kpc^2), ``axes_kpc`` (position semiaxes = sqrt(lam)), ``gauss_sd``,
    ``shares`` (per-axis Series, descending), ``keys`` and the underlying
    ``linearised`` output of :func:`pylgframework.verification`.
    """
    lin = linearised_sigmas(source, sigmas=sigmas, membership=membership, step=step)
    _, keys, s = _sig_and_keys(source, sigmas)
    J = lin["jacobian"]
    C = (J * s[None, :] ** 2) @ J.T
    lam, U = _pos_cov(C)
    return dict(C=C, lam=lam, axes_kpc=np.sqrt(lam), gauss_sd=lin["gauss_sd"],
                shares=lin["shares"], keys=keys, linearised=lin)


# ------------------------------------------------- 2. minor-axis experiment
def minor_axis_experiment(source, sigmas=None, membership="4", step=0.01,
                           by_category=True):
    """Which observable feeds the minor axis of the uncertainty region?

    Eigenvalues of the position covariance with each observable (and, if
    ``by_category``, each observable category) masked out, sorted by the
    induced change in the minor semiaxis. The masking is exact at first order:
    a masked observable has sigma = 0 in S, so its rows/cols vanish from
    C = J S J^T. No Monte Carlo is involved.

    Returns a DataFrame: one row per variant with ``a1, a2, a3`` (kpc),
    ``da3_kpc`` and ``da3_pct`` relative to the nominal run.
    """
    sig, keys, s = _sig_and_keys(source, sigmas)
    lin = linearised_sigmas(source, sigmas=sigmas, membership=membership, step=step)
    J = lin["jacobian"]
    base_lam, _ = _pos_cov((J * s[None, :] ** 2) @ J.T)
    rows = [{"variant": "nominal", "a1_kpc": np.sqrt(base_lam[0]),
             "a2_kpc": np.sqrt(base_lam[1]), "a3_kpc": np.sqrt(base_lam[2])}]

    def masked_lam(mask):
        sm = np.where(mask, 0.0, s)
        lam, _ = _pos_cov((J * sm[None, :] ** 2) @ J.T)
        return np.sqrt(lam)

    # mask[j] = True means observable j is REMOVED; a "no X" variant keeps every
    # observable except X, so only X itself is masked.
    variants = [("no %s:%s" % (g, k), np.array([gg == g and kk == k for gg, kk in keys]))
                for g, k in keys]
    if by_category:
        for cat in sorted(set(_CATEGORIES.values())):
            variants.append(("no " + cat, np.array([_CATEGORIES[kk] == cat for _, kk in keys])))
    for name, mask in variants:
        a = masked_lam(mask)
        rows.append({"variant": name, "a1_kpc": a[0], "a2_kpc": a[1], "a3_kpc": a[2]})
    df = pd.DataFrame(rows)
    nom = df.loc[df.variant == "nominal"].iloc[0]
    df["da3_kpc"] = df.a3_kpc - nom.a3_kpc
    df["da3_pct"] = 100.0 * df.da3_kpc / nom.a3_kpc
    return df.sort_values("da3_kpc").reset_index(drop=True)


# ---------------------------------------------- 3. correlated-input shares
def correlated_shares(source, rho=0.5, sigmas=None, membership="4", step=0.01):
    """Variance and shares under a MW--M31 input mass correlation.

    The input covariance becomes ``S = diag(s^2)`` with the off-diagonal
    ``S[MW:m, M31:m] = rho * s_MW * s_M31``; the output covariance is
    ``C = J S J^T``. Because the cross term breaks per-observable additivity,
    the result reports, per axis: the uncorrelated and correlated dispersions,
    the cross-term variance, and the category shares computed WITHOUT the
    cross term (the cross term belongs to the mass tier by construction:
    both of its observables are masses).

    Returns a dict with ``per_axis`` (DataFrame), ``category_shares``
    (DataFrame, uncorrelated, per axis) and ``rho``.
    """
    sig, keys, s = _sig_and_keys(source, sigmas)
    lin = linearised_sigmas(source, sigmas=sigmas, membership=membership, step=step)
    J = lin["jacobian"]
    try:
        i = keys.index(("MilkyWay", "m"))
        j = keys.index(("M31", "m"))
    except ValueError as exc:
        raise ValueError("correlated_shares needs the MW and M31 masses among the sampled observables") from exc
    S = np.diag(s ** 2)
    S[i, j] = S[j, i] = rho * s[i] * s[j]
    C = J @ S @ J.T
    var_u = (J ** 2 * s[None, :] ** 2).sum(axis=1)
    cross = 2.0 * J[:, i] * J[:, j] * rho * s[i] * s[j]
    var_c = np.diag(C).copy()
    per = pd.DataFrame({"gauss_sd_uncorr": np.sqrt(var_u), "gauss_sd_corr": np.sqrt(var_c),
                        "cross_var": cross, "cross_share_pct": 100.0 * np.where(var_c > 0, cross / var_c, 0.0)},
                       index=_AXES)
    cat = {}
    for ax in _AXES:
        shares = lin["shares"][ax]
        cat[ax] = {c: float(shares[[f"{g}:{k}" for g, k in keys if _CATEGORIES[k] == c]].sum())
                   for c in sorted(set(_CATEGORIES.values()))}
    return dict(per_axis=per, category_shares=pd.DataFrame(cat).T, rho=rho)


# ------------------------------------------- 4. audit offset in sigma units
def audit_offset_in_sigma(source_a="wu2026", source_b="vdm2012",
                          sigmas=None, membership="4", n=1000, seed=3000,
                          step=0.01):
    """Literature-era systematic in units of the dispersion (linearized + MC).

    The offset between the nominal barycentres of two fiducials is projected
    onto the major axis of the uncertainty region and divided by (i) the
    truncated Monte Carlo semimajor axis (``axes[0]`` of the ensemble) and
    (ii) the linearized semimajor axis (sqrt of the largest eigenvalue of the
    position covariance). The paired-seed ensemble is NOT used: the nominal
    offset carries no Monte Carlo noise.
    """
    sig, keys, s = _sig_and_keys(source_a, sigmas)
    cov = linearized_covariance(source_a, sigmas=sigmas, membership=membership, step=step)
    lin_a, lin_b = cov["linearised"], linearised_sigmas(source_b, sigmas=sigmas, membership=membership, step=step)
    d = lin_b["nominal"][:3] - lin_a["nominal"][:3]
    lam, U = _pos_cov(cov["C"])
    u_major = U[:, 0]
    along = abs(float(d @ u_major))
    # truncated Monte Carlo semimajor axis of the audit ensemble (public seed)
    res = barycentre(source_a, n=n, seed=seed, sigmas=sigmas, membership=membership)
    a_mc = float(res.axes[0])
    return dict(offset_kpc=float(np.linalg.norm(d)), offset_along_major_kpc=along,
                sigma_mc_major_kpc=a_mc, offset_in_sigma_mc=along / a_mc,
                sigma_lin_major_kpc=float(np.sqrt(lam[0])),
                offset_in_sigma_lin=along / float(np.sqrt(lam[0])),
                fiducial_a=str(source_a), fiducial_b=str(source_b),
                n=n, seed=seed)


# ------------------------------------------------------- 5. full report
def _latex_table(df, caption, label, col_fmt=None):
    cols = list(df.columns)
    fmt = col_fmt or ("l" + "r" * (len(cols) - 1))
    lines = [r"\begin{tabular}{%s}" % fmt, r"\toprule",
             " & ".join([df.index.name or ""] + [str(c) for c in cols]) + r" \\",
             r"\midrule"]
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append("%.3f" % v if isinstance(v, (int, float, np.floating)) else str(v))
        lines.append(" & ".join([str(idx)] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    body = "\n".join(lines)
    return "%% %s\n%s\n\\caption{%s}\n\\label{%s}\n" % (caption, body, caption, label)


def report(outdir="report", fiducials=("wu2026", "sawala2025"), n=1000,
           seeds=(2000, 3000), membership="4", truncation_n=200_000,
           truncation_seed=12345, figures=True, step=0.01, audit_seed=3000):
    """Regenerate every table (and optionally figure) of the manuscript.

    One call, one directory: ``report("report")`` produces, with the public
    seeds of the paper,

    * ``coverage.csv`` / ``coverage.tex`` -- Table 1 (empirical coverage),
    * ``mc_vs_gauss_<fiducial>.csv`` / ``.tex`` -- Table 2 per fiducial
      (Monte Carlo vs first-order propagation, incl. the reference fiducial),
    * ``truncation.csv`` -- large-sample truncation test (N = 2e5),
    * ``minor_axis.csv``, ``correlated_shares.csv``, ``audit_offset.txt`` --
      the three supplementary analyses,
    * ``summary.md`` -- provenance of every number (fiducial, N, seed, code
      version), and
    * the figures of the paper, if matplotlib is available.

    Returns a dict with every table in memory for interactive use.
    """
    os.makedirs(outdir, exist_ok=True)
    out = {"fiducials": {}, "provenance": []}

    def prov(what, **kw):
        out["provenance"].append(dict(what=what, **kw))

    # --- verify() per fiducial: coverage + MC-vs-Gauss (public seeds)
    for name, seed in zip(fiducials, seeds):
        v = verify(name, n=n, seed=seed, membership=membership, step=step)
        out["fiducials"][name] = v
        v["coverage"].to_csv(os.path.join(outdir, "coverage_%s.csv" % name))
        v["mc_vs_gauss"].to_csv(os.path.join(outdir, "mc_vs_gauss_%s.csv" % name))
        prov("coverage + mc_vs_gauss", fiducial=name, n=n, seed=seed, membership=membership)
    cov_tab = pd.concat({name: out["fiducials"][name]["coverage"] for name in fiducials})
    cov_tab.index = cov_tab.index.set_names(["fiducial", "axis"])
    cov_tab.to_csv(os.path.join(outdir, "coverage.csv"))

    # --- truncation test (standalone vectorized draw, seed 12345)
    try:
        tt = truncation_test(fiducials[0], n=truncation_n, seed=truncation_seed, membership=membership)
        tt["table"].to_csv(os.path.join(outdir, "truncation.csv"))
        out["truncation"] = tt
        prov("truncation_test", fiducial=str(fiducials[0]), n=truncation_n, seed=truncation_seed,
             note="standalone vectorized draw; not the per-realization sampling contract")
    except ImportError:
        out["truncation"] = None
        print('scipy not available: truncation test skipped '
              '(pip install "pylgframework[analysis]")')
        prov("truncation_test", status="skipped: scipy not available")

    # --- supplementary analyses
    ma = minor_axis_experiment(fiducials[0], membership=membership, step=step)
    ma.to_csv(os.path.join(outdir, "minor_axis.csv"), index=False)
    cs = correlated_shares(fiducials[0], rho=0.5, membership=membership, step=step)
    cs["per_axis"].to_csv(os.path.join(outdir, "correlated_shares.csv"))
    ao = audit_offset_in_sigma(fiducials[0], "vdm2012", membership=membership,
                               n=n, seed=seeds[-1], step=step)
    with open(os.path.join(outdir, "audit_offset.txt"), "w") as fh:
        for k, val in ao.items():
            fh.write("%s: %s\n" % (k, val))
    out.update(minor_axis=ma, correlated=cs, audit_offset=ao)

    # --- summary with provenance
    with open(os.path.join(outdir, "summary.md"), "w") as fh:
        fh.write("# pylgframework verification report\n\n")
        fh.write("Every number below is regenerated from the public seeds.\n\n")
        for p in out["provenance"]:
            fh.write("- %s: %s\n" % (p.pop("what"), ", ".join("%s=%s" % kv for kv in p.items())))
        fh.write("\n## Audit offset (wu2026 -> vdm2012)\n\n")
        fh.write("68 kpc-scale offset in sigma units: MC %.2f, linearized %.2f\n"
                 % (ao["offset_in_sigma_mc"], ao["offset_in_sigma_lin"]))

    if figures:
        try:
            fig_kde_components({nm: out["fiducials"][nm]["result"] for nm in fiducials},
                               os.path.join(outdir, "fig_kde_components.pdf"))
            fig_shares_combined({nm: out["fiducials"][nm]["linearised"] for nm in fiducials},
                                os.path.join(outdir, "fig_shares_combined.pdf"))
            fig_cmb_growth(out["fiducials"][fiducials[0]]["result"],
                           os.path.join(outdir, "fig_cmb_growth.pdf"))
            fig_cloud(out["fiducials"][fiducials[0]]["result"],
                      os.path.join(outdir, "fig_cloud.pdf"))
            fig_audit_plane({nm: out["fiducials"][nm]["result"] for nm in fiducials},
                            os.path.join(outdir, "fig_audit_plane.pdf"),
                            extra=("vdm2012", "vdm2012_3b"),
                            audit_ref=barycentre(_get_fiducial(fiducials[0]),
                                                 n=n, seed=audit_seed,
                                                 membership=membership))
        except ImportError:
            print("matplotlib not available: tables written, figures skipped "
                  '(pip install "pylgframework[viz]")')
    return out


# ------------------------------------------------------------------ 6. figures
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError('figures need matplotlib: pip install "pylgframework[viz]"')


def fig_kde_components(results, path, k=2.0):
    """Marginal KDE of the barycentre cloud per coordinate, median +/- k
    sigma region shaded, Gaussian of equal mean and sigma overlaid, coverage
    and sample skewness in each panel title (fig_clouds_6d.py style)."""
    plt = _plt()
    from scipy.stats import gaussian_kde, norm, skew
    lab = ["x (kpc)", "y (kpc)", "z (kpc)",
           "$v_x$ (km s$^{-1}$)", "$v_y$ (km s$^{-1}$)", "$v_z$ (km s$^{-1}$)"]
    names = list(results)
    fig, axes = plt.subplots(2 * len(names), 3, figsize=(7.5, 4.9 * len(names)))
    for r, name in enumerate(names):
        res = results[name]
        X = res.cloud[_BC_COLS].to_numpy(float)
        med, sd = np.median(X, axis=0), X.std(axis=0, ddof=1)
        pretty = _PRETTY.get(name, name)
        for a in range(6):
            panel = axes[2 * r + a // 3, a % 3]
            x = X[:, a]
            lo, hi = med[a] - k * sd[a], med[a] + k * sd[a]
            cov = float((np.abs(x - med[a]) <= k * sd[a]).mean() * 100)
            grid = np.linspace(x.min() - 0.3 * sd[a], x.max() + 0.3 * sd[a], 400)
            kde = gaussian_kde(x)(grid)
            panel.plot(grid, kde, color="#20324c", lw=2, label="KDE of the cloud")
            m = (grid >= lo) & (grid <= hi)
            panel.fill_between(grid[m], 0, kde[m], color="#5a8fc7", alpha=0.55,
                               label="inside median$\\pm2\\sigma$")
            panel.plot(grid, norm.pdf(grid, x.mean(), sd[a]), color="#d98a1f",
                       lw=1.6, ls=(0, (5, 2)), label="Gaussian, same mean and $\\sigma$")
            panel.axvline(med[a], color="#b3402e", lw=1.8, label="median")
            panel.axvline(lo, color="gray", ls="--", lw=1)
            panel.axvline(hi, color="gray", ls="--", lw=1)
            g1 = skew(x)
            panel.set_title("%s: %s\ncoverage %.1f%%  |  $\\gamma_1=%+.2f$"
                            % (pretty, lab[a], cov, g1), fontsize=10)
            panel.set_yticks([])
            if a % 3 == 0:
                panel.set_ylabel("density (KDE)")
            if r == 0 and a == 0:
                panel.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(h_pad=1.6)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cloud(result, path):
    """Barycentre cloud: Galactocentric XY/XZ projections with the 1/2 sigma
    covariance ellipses, and the sky position in RA/Dec."""
    plt = _plt()
    X = result.cloud[["bc0_x", "bc0_y", "bc0_z"]].to_numpy(float)
    a, U = result.principal_axes
    fig, panels = plt.subplots(1, 3, figsize=(13, 4))
    C_world = U @ np.diag(np.asarray(a, float) ** 2) @ U.T
    t = np.linspace(0, 2 * np.pi, 240)
    for panel, (i, j) in zip(panels[:2], [(0, 1), (0, 2)]):
        panel.scatter(X[:, i], X[:, j], s=4, alpha=0.35, color="#5a8fc7", lw=0)
        w2, V2 = np.linalg.eigh(C_world[np.ix_((i, j), (i, j))])
        for kk, style in ((1, "-"), (2, "--")):
            circ = np.vstack([kk * np.sqrt(w2[0]) * np.cos(t),
                              kk * np.sqrt(w2[1]) * np.sin(t)])
            pts = V2 @ circ
            panel.plot(result.median_position[i] + pts[0], result.median_position[j] + pts[1],
                       color="#b3402e", lw=1.2, ls=style)
        panel.scatter([result.median_position[i]], [result.median_position[j]],
                      marker="*", s=200, color="#e6b800", zorder=6, label="nominal")
        panel.set_xlabel("x (kpc)")
        panel.set_ylabel("y (kpc)" if j == 1 else "z (kpc)")
    panels[0].legend(fontsize=8, loc="upper left")
    panels[2].scatter(result.cloud.bc0_ra, result.cloud.bc0_dec, s=4, alpha=0.35,
                      color="#5a8fc7", lw=0)
    panels[2].scatter([result.cloud.bc0_ra.median()], [result.cloud.bc0_dec.median()],
                      marker="*", s=200, color="#e6b800", zorder=6)
    panels[2].set_xlabel("RA (deg)")
    panels[2].set_ylabel("Dec (deg)")
    fig.suptitle("Barycentre cloud | %s | N=%d, seed=%d" % (result.fiducial, result.n, result.seed))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_shares_combined(lins, path):
    """Stacked category shares per fiducial: position (mean of x,y,z) and
    velocity (mean of vx,vy,vz)."""
    plt = _plt()
    names = list(lins)
    pretty = [_PRETTY.get(nm, nm) for nm in names]
    fig, panels = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"masses": "#20324c", "distance moduli": "#5a8fc7",
              "proper motions": "#b3402e", "line-of-sight velocities": "#777777"}
    for panel, tier, axes in zip(panels, ("position", "velocity"),
                                 (_POS_AXES, ["vx", "vy", "vz"])):
        bottom = np.zeros(len(names))
        x = np.arange(len(names))
        for cat, col in colors.items():
            vals = []
            for nm in names:
                sh = lins[nm]["shares"]
                tot = 0.0
                for ax in axes:
                    keys = [k for k in sh[ax].index if _CATEGORIES[k.split(":", 1)[1]] == cat]
                    tot += float(sh[ax][keys].sum())
                vals.append(100.0 * tot / len(axes))
            panel.bar(x, vals, 0.7, bottom=bottom, color=col, label=cat)
            bottom += np.array(vals)
        panel.set_xticks(x)
        panel.set_xticklabels(pretty, rotation=20, ha="right")
        panel.set_ylim(0, 100)
        panel.set_ylabel("fractional variance contribution (%)")
        panel.set_title("%s uncertainty budget" % tier)
        panel.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cmb_growth(result, path, vcmb_ref=(627.0, 22.0)):
    """(a) CMB-frame speed per membership vs the COBE dipole value;
    (b) growth of the cloud when each barycentre advances with its own
    velocity (0, 5, 10 Gyr), each epoch recentred on its own median."""
    plt = _plt()
    from pylgframework.constants import KMS
    fig, panels = plt.subplots(1, 2, figsize=(11, 4))
    style = {"2": ("#20324c", "MW+M31"), "3M": ("#d98a1f", "+M33"),
             "3L": ("#1e7d46", "+LMC"), "4": ("#b3402e", "4-body")}
    for tag in MEMBERSHIPS:
        col, lab = style[tag]
        panels[0].hist(result.cloud["vcmb_%s_kms" % tag], bins=35, lw=1.6,
                       histtype="step", density=True, color=col, label=lab)
    panels[0].axvspan(vcmb_ref[0] - vcmb_ref[1], vcmb_ref[0] + vcmb_ref[1],
                     color="gray", alpha=0.25)
    panels[0].axvline(vcmb_ref[0], color="k", lw=1.2)
    panels[0].set_xlabel("$v_{\\rm BC,\\,CMB}$ (km s$^{-1}$)")
    panels[0].set_ylabel("density")
    panels[0].set_title("(a) membership dependence vs CMB", fontsize=10)
    panels[0].legend(fontsize=8)
    x0 = result.cloud[["bc0_x", "bc0_y"]].to_numpy(float)
    v0 = result.cloud[["bc0_vx", "bc0_vy"]].to_numpy(float)
    for T, col in ((0.0, "#a8c4dd"), (5.0, "#d98a1f"), (10.0, "#e8a0b8")):
        d = x0 + v0 * KMS * T
        d = d - np.median(d, axis=0)
        panels[1].scatter(d[:, 0], d[:, 1], s=4, alpha=0.35, color=col, lw=0,
                          label="t = %g Gyr" % T)
    panels[1].set_aspect("equal")
    panels[1].set_xlabel("$\\Delta$X (kpc)")
    panels[1].set_ylabel("$\\Delta$Y (kpc)")
    panels[1].set_title("(b) uncertainty growth", fontsize=10)
    panels[1].legend(fontsize=8)
    fig.suptitle("%s | N=%d, seed=%d" % (result.fiducial, result.n, result.seed))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_audit_plane(results, path, extra=("vdm2012", "vdm2012_3b"),
                    audit_ref=None):
    """Nominal barycentres of the fiducials in the principal-axis frame of
    the audit ensemble (audit_ref, seed 3000 of the paper; falls back to the
    first result), with its 1/2 sigma covariance ellipses."""
    plt = _plt()
    ref_name = list(results)[0]
    ref = audit_ref if audit_ref is not None else results[ref_name]
    a, U = ref.principal_axes
    m = linearised_sigmas(ref_name)["nominal"][:3]
    fig, panel = plt.subplots(figsize=(6.5, 5.5))
    t = np.linspace(0, 2 * np.pi, 240)
    for kk, style in ((1, "-"), (2, "--")):
        panel.plot(kk * a[0] * np.cos(t), kk * a[1] * np.sin(t),
                   color="crimson", lw=1.5, ls=style,
                   label="%d$\\sigma$ covariance" % kk)
    X = ref.cloud[["bc0_x", "bc0_y", "bc0_z"]].to_numpy(float) - m
    P = (U.T @ X.T).T
    panel.scatter(P[:, 0], P[:, 1], s=2, alpha=0.3, color="royalblue", lw=0,
                  label="MC realizations")
    b_pts = {}
    for name in list(results)[1:] + list(extra):
        lin = linearised_sigmas(name)
        b = lin["nominal"][:3] - m
        p = U.T @ b
        b_pts[name] = p
        if name == "vdm2012":
            panel.scatter([p[0]], [p[1]], marker="o", s=60, color="red", zorder=6,
                          label="Historical fiducial (vdm2012)")
        elif name == "vdm2012_3b":
            panel.scatter([p[0]], [p[1]], marker="^", s=70, facecolors="none",
                          edgecolors="red", zorder=6, label="vdM2012, 3-body variant")
        else:
            panel.scatter([p[0]], [p[1]], marker="^", s=60, zorder=5,
                          label=_PRETTY.get(name, name))
    panel.scatter([0], [0], marker="o", s=60, color="green", zorder=7,
                  label="Modern nominal (%s)" % _PRETTY.get(ref_name, ref_name))
    if "vdm2012" in b_pts:
        p = b_pts["vdm2012"]
        off = float(np.linalg.norm(p))
        ratio = abs(float(p[0])) / float(a[0])
        panel.annotate("Hidden systematic offset of %.0f kpc (%.1f$\\sigma$)"
                       % (off, ratio),
                       xy=(p[0], p[1]), xytext=(p[0] * 0.45, p[1] * 0.45 + 12),
                       arrowprops=dict(arrowstyle="->", lw=1), fontsize=9)
    panel.grid(True, linestyle=":", alpha=0.6)
    panel.set_aspect("equal")
    panel.set_xlabel("Major axis (aligned with MW--M31, kpc)")
    panel.set_ylabel("Intermediate axis (kpc)")
    panel.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.01),
                 ncol=3, frameon=False, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
