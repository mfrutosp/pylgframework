"""Targeted checks raised during the final review of the merged paper.

Run from the repository root:

    python scripts/paper_checks.py

All numbers are deterministic (public seeds only where Monte Carlo is used).
The script prints four blocks, one per open review point:

1. Additive variance shares along each principal axis of the position
   covariance (in particular the minor axis), from the eigenvector
   decomposition: share_j = ((u . J e_j)^2 sigma_j^2) / (u^T C u). These are
   additive by construction and sum to 1 per axis, unlike the masking
   experiment, whose single-observable removals overlap.
2. Minor semiaxis a3 under the memberships without the LMC ("3M" for wu2026
   and the faithful three-body vdm2012_3b), to check the ~0.1 kpc residual
   suggested by the masking experiment against the ensemble axes.
3. Step-size test: linearized dispersions at h = sigma and h = 0.1 sigma
   relative to the adopted h = 0.01 sigma, per axis.
4. Rho sweep of the MW-M31 mass correlation: positional and velocity
   dispersions for rho in {0, 0.5, 0.8, 0.95}, wu2026.
"""
import numpy as np

from pylgframework.analysis import _pos_cov, _sig_and_keys, correlated_shares, linearized_covariance
from pylgframework.barycentre import barycentre
from pylgframework.verification import linearised_sigmas

AXES = ["x", "y", "z", "vx", "vy", "vz"]


def principal_shares(source="wu2026", membership="4"):
    cov = linearized_covariance(source, membership=membership)
    _, keys, s = _sig_and_keys(source, None)
    J = cov["linearised"]["jacobian"]
    lam, U = _pos_cov(cov["C"])
    print("== 1. additive shares along the principal axes (wu2026, membership 4) ==")
    for k, name in enumerate(["major", "intermediate", "minor"]):
        u = U[:, k]
        var = u @ (np.asarray(cov["C"])[:3, :3]) @ u
        contrib = (u @ J[:3, :]) ** 2 * s ** 2
        order = np.argsort(contrib)[::-1]
        print(f"-- {name} axis: semiaxis {np.sqrt(lam[k]):.4f} kpc --")
        for j in order[:8]:
            print(f"   {keys[j][0]}:{keys[j][1]:6s} {100 * contrib[j] / var:6.2f} per cent")
        print(f"   (top 8 sum: {100 * contrib[order[:8]].sum() / var:.2f} per cent)")


def minor_axis_memberships():
    print("\n== 2. minor semiaxis a3 without the LMC (MC ensembles, n=1000) ==")
    for src, mem, seed in (("wu2026", "3M", 2000), ("wu2026", "4", 2000),
                           ("vdm2012_3b", "3M", 2000), ("vdm2012_3b", "3M", 3000)):
        res = barycentre(src, n=1000, seed=seed, membership=mem)
        a1, a2, a3 = res.axes
        print(f"   {src:12s} membership {mem} seed {seed}: a1={a1:6.2f}  a2={a2:5.2f}  a3={a3:6.4f} kpc")


def step_size():
    print("\n== 3. step-size test (per-cent difference vs adopted h=0.01 sigma) ==")
    base = np.array(linearised_sigmas("wu2026", step=0.01)["gauss_sd"])
    for step in (0.1, 1.0):
        alt = np.array(linearised_sigmas("wu2026", step=step)["gauss_sd"])
        pct = 100 * (alt - base) / base
        print(f"   h={step:4} sigma: " + "  ".join(f"{a}={p:+.2f}%" for a, p in zip(AXES, pct)))


def rho_sweep():
    print("\n== 4. MW-M31 mass correlation sweep (wu2026, linearized) ==")
    print("   rho      x      y      z     vx     vy     vz   (dispersions)")
    for rho in (-0.95, -0.5, 0.0, 0.5, 0.8, 0.95):
        cs = correlated_shares("wu2026", rho=rho)
        sd = cs["per_axis"]["gauss_sd_corr"]
        print("   %.2f  " % rho + "  ".join(f"{sd[a]:6.2f}" for a in AXES))


if __name__ == "__main__":
    principal_shares()
    minor_axis_memberships()
    step_size()
    rho_sweep()
