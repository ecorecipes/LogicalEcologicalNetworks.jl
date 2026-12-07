#!/usr/bin/env python3
"""Live Python (NumPy/SciPy) reference parity validation for LogicalEcologicalNetworks.jl.

Independently implements every core Boolean-to-ODE and ecological-network equation from
the literature reviews and asserts agreement with Julia JSON outputs to < 1e-11 (and
< 1e-15 for the BoolODE / unnormalized-HillCube algebraic identity, Eq. 28).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


def check(name: str, val_jl, val_py, tol: float = 1e-11) -> float:
    a = np.asarray(val_jl, dtype=float)
    b = np.asarray(val_py, dtype=float)
    err = float(np.max(np.abs(a - b)))
    status = "PASS" if err < tol else "FAIL"
    print(f"[{status}] {name:52s} max_abs_err = {err:.3e} (tol = {tol:.0e})")
    if err >= tol:
        raise AssertionError(
            f"Parity check failed for {name}: max_abs_err={err:.3e} >= {tol:.1e}\n"
            f"  Julia : {a}\n  Python: {b}"
        )
    return err


def logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))


def phi_squad(w: float, h: float) -> float:
    l0 = logistic(-0.5 * h)
    l1 = logistic(0.5 * h)
    lw = logistic(h * (w - 0.5))
    return (lw - l0) / (l1 - l0)


def hill_raw(z: float, n: float, k: float) -> float:
    return 0.0 if z <= 0.0 else (z**n) / (z**n + k**n)


def hill_norm(z: float, n: float, k: float) -> float:
    return 0.0 if z <= 0.0 else ((1.0 + k**n) * (z**n)) / (z**n + k**n)


def netflux_H(x: float, n: float, c: float) -> float:
    cn = c**n
    assert cn < 0.5
    beta = (cn - 1.0) / (2.0 * cn - 1.0)
    kn = beta - 1.0
    if x <= 0.0:
        return 0.0
    return min(1.0, (beta * (x**n)) / (kn + (x**n)))


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: parity_boolean_ode.py <julia_outputs.json>", file=sys.stderr)
        return 2

    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    max_err_all = 0.0

    # 1. Exact BooleCube Eq. 15 on running rule B_Z = (A & !B) | C
    a, b, c = 0.37, 0.29, 0.61
    bc_py = a * (1.0 - b) + c - a * (1.0 - b) * c
    max_err_all = max(max_err_all, check("1. BooleCube Eq. 15 (running rule)", data["boole_cube_running"], [bc_py]))

    # 2. Ordinary HillCube Eq. 17 on dryland VSW (transform_inputs = True)
    v, w, s = 0.42, 0.68, 0.31
    p_in, r_in, a_in = 0.25, 0.80, 0.15
    n_hc, k_hc = 3.2, 0.45
    hv, hw, hs = hill_raw(v, n_hc, k_hc), hill_raw(w, n_hc, k_hc), hill_raw(s, n_hc, k_hc)
    hp, hr, ha = hill_raw(p_in, n_hc, k_hc), hill_raw(r_in, n_hc, k_hc), hill_raw(a_in, n_hc, k_hc)
    uhc_py = [
        hw * (1.0 - (1.0 - hv) * (1.0 - hp)),
        hr * hs,
        1.0 - (1.0 - hv) * (1.0 - ha),
    ]
    max_err_all = max(max_err_all, check("2. Ordinary HillCube Eq. 17 (dryland)", data["hill_cube_unnorm"], uhc_py))

    # 3. Endpoint-normalized HillCube Eq. 18 (dryland Eq. 53 linear inputs)
    n_dry, k_dry = 4.0, 0.4
    qv, qw, qs = hill_norm(v, n_dry, k_dry), hill_norm(w, n_dry, k_dry), hill_norm(s, n_dry, k_dry)
    nhc_py = [
        qw * (1.0 - (1.0 - qv) * (1.0 - p_in)),
        r_in * qs,
        1.0 - (1.0 - qv) * (1.0 - a_in),
    ]
    max_err_all = max(max_err_all, check("3. Normalized HillCube Eq. 18 / Eq. 53", data["hill_cube_norm"], nhc_py))

    # 4. BoolODE Eq. 28 algebraic identity: |BoolODE_target - unnormalized_HillCube| < 1e-15
    # Direct promoter occupancy sum_S alpha_S prod a_j / sum_T prod a_j
    def boolode_direct_V(pv, pw, pp):
        av, aw, ap = (pv / k_hc) ** n_hc, (pw / k_hc) ** n_hc, (pp / k_hc) ** n_hc
        num = 0.0
        den = 0.0
        for bv in (0, 1):
            for bw in (0, 1):
                for bp in (0, 1):
                    wt = (av if bv else 1.0) * (aw if bw else 1.0) * (ap if bp else 1.0)
                    den += wt
                    if bw and (bv or bp):
                        num += wt
        return num / den

    def boolode_direct_W(pr, ps):
        ar, as_ = (pr / k_hc) ** n_hc, (ps / k_hc) ** n_hc
        return (ar * as_) / ((1.0 + ar) * (1.0 + as_))

    def boolode_direct_S(pv, pa):
        av, aa = (pv / k_hc) ** n_hc, (pa / k_hc) ** n_hc
        return (av + aa + av * aa) / ((1.0 + av) * (1.0 + aa))

    bo_py = [boolode_direct_V(v, w, p_in), boolode_direct_W(r_in, s), boolode_direct_S(v, a_in)]
    check("4a. BoolODE Eq. 27 direct vs Julia", data["boolode_target"], bo_py, tol=1e-15)
    check("4b. BoolODE == unnorm HillCube (Eq. 28 identity)", data["boolode_target"], data["hill_cube_unnorm"], tol=1e-15)

    # 5. Netflux Eqs. 23-26 on running rule (A & !B) | C with clause weights [0.8, 0.6]
    nf_n, nf_c = 1.4, 0.5
    w1, w2 = 0.8, 0.6
    r1 = w1 * netflux_H(a, nf_n, nf_c) * (1.0 - netflux_H(b, nf_n, nf_c))
    r2 = w2 * netflux_H(c, nf_n, nf_c)
    nf_F_py = r1 + r2 - r1 * r2
    nf_dx_py = (1.2 * nf_F_py - 0.4) / 2.0
    max_err_all = max(max_err_all, check("5a. Netflux target Eqs. 23-26", data["netflux_target"], [nf_F_py]))
    max_err_all = max(max_err_all, check("5b. Netflux RHS Eq. 22", data["netflux_rhs"], [nf_dx_py]))

    # 6. Mendoza-Xenarios 2006 Eq. 13 on running rule (A, C activators with alpha=[1.2, 0.8]; B inhibitor beta=1.5)
    alpha_A, alpha_C, beta_B = 1.2, 0.8, 1.5
    ai = alpha_A * a + alpha_C * c
    Ai = alpha_A + alpha_C
    Qp = ((1.0 + Ai) / Ai) * (ai / (1.0 + ai))
    ri = beta_B * b
    Ri = beta_B
    Qm = ((1.0 + Ri) / Ri) * (ri / (1.0 + ri))
    omega = Qp * (1.0 - Qm)
    ms_F_py = phi_squad(omega, 10.0)
    ms_dx_py = ms_F_py - 1.25 * 0.4
    max_err_all = max(max_err_all, check("6a. Mendoza-Xenarios 2006 target Eq. 13", data["mendoza_target"], [ms_F_py]))
    max_err_all = max(max_err_all, check("6b. Mendoza-Xenarios 2006 RHS Eq. 13", data["mendoza_rhs"], [ms_dx_py]))

    # 7. Belgacem Eqs. 32-33 syntax divergence: A & (B | C) vs (A & B) | (A & C)
    lam, th = 6.0, 0.5
    sA = logistic(lam * (a - th))
    sB = logistic(lam * (b - th))
    sC = logistic(lam * (c - th))
    t_factored = sA * (sB + sC - sB * sC)
    t_expanded = sA * sB + sA * sC - (sA**2) * sB * sC
    max_err_all = max(max_err_all, check("7a. Belgacem Eq. 32 factored A&(B|C)", data["belgacem_factored"], [t_factored]))
    max_err_all = max(max_err_all, check("7b. Belgacem Eq. 33 expanded (A&B)|(A&C)", data["belgacem_expanded"], [t_expanded]))
    assert abs(t_factored - t_expanded) > 1e-3, "Syntax divergence must be strictly positive"

    # 8. Multilevel piecewise-multilinear Eq. 58 (2-node, non-uniform representatives)
    # reps_X = [0.0, 0.3, 1.0], reps_Y = [-1.0, 0.2, 2.0]
    # table_X(y) = [0, 2, 1], table_Y(x, y) = [[0,1,2],[1,2,2],[2,2,2]]
    reps_x = [0.0, 0.3, 1.0]
    reps_y = [-1.0, 0.2, 2.0]
    xm, ym = 0.51, 0.74
    ax = (xm - 0.3) / (1.0 - 0.3)
    ay = (ym - 0.2) / (2.0 - 0.2)
    # X depends on Y in interval [0.2, 2.0] (levels 1 and 2): targets 2 -> 1.0, 1 -> 0.3
    Tx_py = (1.0 - ay) * reps_x[2] + ay * reps_x[1]
    # Y depends on (X in [0.3, 1.0] lvls 1..2, Y in [0.2, 2.0] lvls 1..2)
    # Corners: (1,1)->2 (2.0), (2,1)->2 (2.0), (1,2)->2 (2.0), (2,2)->1 (0.2)
    # Wait: let's match exact table defined in run_parity.jl:
    # tbl_Y = [0 1 2; 1 2 1; 2 1 0] (rows = X level 0..2, cols = Y level 0..2)
    tbl_Y = [[0, 1, 2], [1, 2, 1], [2, 1, 0]]
    Ty_py = (
        (1.0 - ax) * (1.0 - ay) * reps_y[tbl_Y[1][1]]
        + ax * (1.0 - ay) * reps_y[tbl_Y[2][1]]
        + (1.0 - ax) * ay * reps_y[tbl_Y[1][2]]
        + ax * ay * reps_y[tbl_Y[2][2]]
    )
    max_err_all = max(max_err_all, check("8. Multilevel piecewise-multilinear Eq. 58", data["multilevel_target"], [Tx_py, Ty_py]))

    # 9. Glass focal point & analytical crossing time Eq. 9
    # low=[0.1, 0.2], high=[1.6, 1.8], decay=[2.0, 1.5], threshold=[0.5, 0.6]
    # domain = [False, False] on 2-node positive loop X+=Y, Y+=!X => B(0,0) = (0, 1)
    # focal = [0.1/2.0, 1.8/1.5] = [0.05, 1.2]
    # x0 = [0.3, 0.2]: Y crosses theta_Y=0.6 at T_Y = (1/1.5) * log((0.2 - 1.2) / (0.6 - 1.2))
    phi_py = [0.1 / 2.0, 1.8 / 1.5]
    T_py = (1.0 / 1.5) * math.log((0.2 - phi_py[1]) / (0.6 - phi_py[1]))
    x_cross_py = [
        phi_py[0] + (0.3 - phi_py[0]) * math.exp(-2.0 * T_py),
        0.6,
    ]
    max_err_all = max(max_err_all, check("9a. Glass focal point Eq. 8/11", data["glass_focal"], phi_py))
    max_err_all = max(max_err_all, check("9b. Glass crossing time Eq. 9", data["glass_crossing_time"], T_py))
    max_err_all = max(max_err_all, check("9c. Glass crossing state Eq. 8", data["glass_crossing_state"], x_cross_py))

    # 10. Dryland VSW ODE trajectory Eq. 53 via scipy.integrate.solve_ivp (DOP853)
    tau_V, tau_W, tau_S = 1.0, 0.5, 4.0
    p_d, r_d, a_d = 0.15, 0.85, 0.10

    def dryland_ode(_t, y):
        vv, ww, ss = y
        return [
            (hill_norm(ww, 4.0, 0.4) * (1.0 - (1.0 - hill_norm(vv, 4.0, 0.4)) * (1.0 - p_d)) - vv) / tau_V,
            (r_d * hill_norm(ss, 4.0, 0.4) - ww) / tau_W,
            (1.0 - (1.0 - hill_norm(vv, 4.0, 0.4)) * (1.0 - a_d) - ss) / tau_S,
        ]

    t_eval = np.asarray(data["dryland_t"], dtype=float)
    sol = solve_ivp(
        dryland_ode,
        (float(t_eval[0]), float(t_eval[-1])),
        [0.35, 0.40, 0.55],
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-13,
        atol=1e-15,
    )
    assert sol.success
    max_err_all = max(max_err_all, check("10. Dryland VSW ODE trajectory Eq. 53 (DOP853)", data["dryland_u"], sol.y.T, tol=1e-11))

    # 11. Discrete-vs-continuous FCM eigenvalue shift mu -> (mu - 1) / tau
    # 2x2 negative-feedback FCM with common tau = 2.5 at x* = [0.5, 0.5]
    W_ts = np.array([[-3.0, -4.0], [4.0, -3.0]])
    tau_fcm = 2.5
    # sigmoid'(0) = 0.25 => DT = 0.25 * W_ts
    DT_py = 0.25 * W_ts
    J_py = (DT_py - np.eye(2)) / tau_fcm
    mu_py = np.sort_complex(np.linalg.eigvals(DT_py))
    lam_py = np.sort_complex(np.linalg.eigvals(J_py))
    mu_jl = np.sort_complex(np.array([complex(r, im) for r, im in data["fcm_mu"]]))
    lam_jl = np.sort_complex(np.array([complex(r, im) for r, im in data["fcm_lam"]]))
    max_err_all = max(max_err_all, check("11a. FCM discrete eigenvalues mu", np.column_stack([mu_jl.real, mu_jl.imag]), np.column_stack([mu_py.real, mu_py.imag])))
    max_err_all = max(max_err_all, check("11b. FCM continuous eigenvalues (mu - 1)/tau", np.column_stack([lam_jl.real, lam_jl.imag]), np.column_stack([lam_py.real, lam_py.imag])))
    check("11c. Exact shift identity lambda == (mu - 1)/tau", np.column_stack([lam_jl.real, lam_jl.imag]), np.column_stack([((mu_jl - 1.0) / tau_fcm).real, ((mu_jl - 1.0) / tau_fcm).imag]), tol=1e-14)

    print(f"\nALL 11 PYTHON PARITY CHECKS PASSED (worst max_abs_err = {max_err_all:.3e} < 1e-11)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
