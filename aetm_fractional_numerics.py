#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
aetm_fractional_numerics.py
===========================

Reproducible numerical experiments for the manuscript

    A. T. Zaidi (Qassim University), "Two-sided auto event-triggered impulsive
    control for exponential stabilization of reset-memory fractional-order
    systems" (submitted to AIMS Mathematics).

Running this file regenerates every table and every data figure of Section 4
("Numerical validation") of the manuscript:

    python aetm_fractional_numerics.py            # full run (a few minutes)
    python aetm_fractional_numerics.py --quick    # 30 Monte Carlo samples instead of 300
    python aetm_fractional_numerics.py --only certified comparison   # selected experiments

Outputs
-------
  figures/fig1a.pdf ... fig6b.pdf   the PDF figures included by the manuscript
  figures/fig_sharp_*.pdf, fig_robust_*.pdf   figures added in the revision
  tables/*.tex                      LaTeX rows of every table of Section 4, in the
                                    same order and format as in the manuscript
  results.json                      all raw numbers, for checking and further use

Correspondence with the manuscript (the code is described in Appendix C)
-----------------------------------------------------------------------
Numbers refer to the compiled revised manuscript (first revision); LaTeX labels are given
in brackets so that the correspondence survives renumbering.

  function                 reproduces                                    option name
  exp_constants            Table 4.1  [tab:consts]                       constants
  exp_free_motion          Figure 1   [fig:free], sensitivity (Sec. 4.1) free
  exp_certified            Tables 4.2 [tab:cert], 4.3 [tab:obs];
                           Figure 2   [fig:aetm]                         certified
  exp_step_size            step-size check of Section 4.3 [sec43]        stepsize
  exp_monte_carlo          Table 4.4  [tab:mc]                           montecarlo
  exp_alarm_factor         Table 4.5  [tab:sharp], Remark 3.4 [rem:sharp];
                           Figure 3   [fig:sharp] (panels a-d)           alarm
  exp_comparison           Table 4.6  [tab:compare]; Figure 4 [fig:compare] comparison
  exp_robustness           Table 4.7  [tab:robust]; Figure 5 [fig:robustfail]
                           and failure mode of the fixed schedule
                           (Section 4.5)                                 robustness
  exp_delay_order          Table 4.8  [tab:sweep];   Figure 6 [fig:delay] delay
  exp_critical_delay       Table 4.9  [tab:taucrit], Corollary 3.3       critical
  exp_second_equilibrium   Table 4.10 [tab:eplus];   Figure 7 [fig:eplus] eplus

Equations of the manuscript quoted below: (2.6) reset-memory impulsive system
[eq:imp]; (2.10) increment bound [eq:incr]; (3.1)-(3.2) AETM and update rule
[eq:aetm], [eq:update]; (3.3) constants mu, gamma, sigma_0, h_* [eq:consts];
(3.10) sampled mechanism AETM_h [eq:aetmh]; (3.11) sampled dwell time [eq:dwellh];
(3.13) delayed mechanism [eq:aetmtau]; (3.17) tau_max [eq:taumax];
(3.18)-(3.19) sampled-and-delayed constants and bound [eq:sampleddelayconst],
[eq:taumaxh]; (4.1) financial model [eq:fin]; (4.2) L(r) [eq:Lr].
Figure B.1 [fig:flow] (Appendix B) is the flowchart of the mechanism implemented in
simulate_aetm; Remark 3.7 [rem:monitoring] explains the index j_0.

Numerical method
----------------
The closed loop is the reset-memory impulsive system (2.6) of the manuscript:
on each inter-event interval (t_k, t_{k+1}] the state solves the Caputo problem
^C D^alpha_{t_k} x = f(t, x), x(t_k^+) = x_k^+, i.e. the lower limit of the
Caputo operator is restarted at every event (Remark [rem:memory]).  Each such
problem is integrated with the fractional Adams-Bashforth-Moulton
predictor-corrector scheme of Diethelm, Ford and Freed [Diethelm02], restarted
at every event.  The triggering condition is tested at every step, so the step
size h is also the monitoring step: every run below is an instance of the
sampled mechanism AETM_h (3.10) of Corollary [cor:sampled], and, when tau > 0,
of the sampled-and-delayed mechanism of Corollary [cor:sampleddelay].

Requirements: Python >= 3.8, numpy, matplotlib.
"""

import argparse
import json
import os
import time
from math import gamma, lgamma, exp, log, ceil, sqrt, pi

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # write files, never open windows
import matplotlib.pyplot as plt
import matplotlib.ticker


# =============================================================================
# 0. Global settings shared by all experiments (Section 4 of the manuscript)
# =============================================================================

A_PAR, B_PAR, C_PAR = 0.9, 0.2, 1.2         # model parameters a, b, c of (4.1)
X0 = np.array([1.0, 2.0, 0.9])              # initial state x_0 (Section 4.1)
BETA, LAM, T_WD, ETA = 2.0, 0.5, 1.0, 0.25  # beta, lambda, T, eta (nominal design)
H = 0.001                                   # step size = monitoring step h (Sec. 4.3)
ORDERS = (0.8, 0.9, 0.95)                   # fractional orders alpha
RADIUS = {0.8: 8.2, 0.9: 7.2, 0.95: 7.0}    # radii r of Table [tab:cert]
R_CONT = 6.58                               # radius r of Table [tab:consts]
EPS_TOL = 1e-3                              # tolerance defining t_eps (Table [tab:compare])

# Colour-blind-safe palette (Okabe-Ito) and one colour per event branch.
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
         "#0072B2", "#D55E00", "#CC79A7"]
BRANCH_COLOR = {"A": "#D55E00", "D": "#009E73", "W": "#0072B2"}
BRANCH_NAME = {"A": "alarm (A)", "D": "renewal (D)", "W": "watchdog (W)"}
BRANCH_MARK = {"A": "o", "D": "s", "W": "D"}


# =============================================================================
# 1. The model: fractional Ma-Chen financial system (4.1)
# =============================================================================

def equilibria(a=A_PAR, b=B_PAR, c=C_PAR):
    """Equilibria of (4.1): x_e* = (0, 1/b, 0) and, when c - b - abc > 0,
    E_pm = (pm xbar1, a + 1/c, -+ xbar1/c) with xbar1 = sqrt(1 - b(a + 1/c))."""
    xe = np.array([0.0, 1.0 / b, 0.0])
    xbar1 = sqrt(1.0 - b * (a + 1.0 / c))
    e_plus = np.array([xbar1, a + 1.0 / c, -xbar1 / c])
    return xe, e_plus


def jacobian_origin(a=A_PAR, b=B_PAR, c=C_PAR):
    """Matrix A = J(0) of Section 4.1: Jacobian of f at the deviation y = 0."""
    return np.array([[1.0 / b - a, 0.0, 1.0],
                     [0.0, -b, 0.0],
                     [-1.0, 0.0, -c]])


def rhs_saddle(a=A_PAR, b=B_PAR, c=C_PAR):
    """Right-hand side f(y) of the deviation system y = x - x_e* (Section 4.1):
       f(y) = (y3 + y1 y2 + (1/b - a) y1,  -b y2 - y1^2,  -c y3 - y1).
    It is written directly in deviation coordinates, so that f(y) is computed
    without cancellation when ||y|| is tiny (no round-off floor)."""
    k = 1.0 / b - a

    def f(y):
        return np.array([y[2] + y[0] * y[1] + k * y[0],
                         -b * y[1] - y[0] ** 2,
                         -c * y[2] - y[0]])
    return f


def rhs_eplus(a=A_PAR, b=B_PAR, c=C_PAR):
    """Deviation system z = x - E_+ of Section 4.7 ([sec46]):
       f(z) = J_+ z + (z1 z2, -z1^2, 0), returned together with J_+."""
    xbar1 = sqrt(1.0 - b * (a + 1.0 / c))
    J = np.array([[1.0 / c, xbar1, 1.0],
                  [-2.0 * xbar1, -b, 0.0],
                  [-1.0, 0.0, -c]])

    def f(z):
        return J @ z + np.array([z[0] * z[1], -z[0] ** 2, 0.0])
    return f, J


def lipschitz_bound(r, norm_jac):
    """Lipschitz constant (4.2) on the ball of radius r:
       L(r) = ||J(0)|| + sqrt(5) r, since ||B(y)|| <= ||B(y)||_F <= sqrt(5)||y||."""
    return norm_jac + sqrt(5.0) * r


NORM_A = float(np.linalg.norm(jacobian_origin(), 2))     # ||A|| = 4.411


# =============================================================================
# 2. Mittag-Leffler function and its inverse (Definition [def:ML])
# =============================================================================

def mittag_leffler(z, alpha, terms=400):
    """E_alpha(z) = sum_j z^j / Gamma(alpha j + 1) for z >= 0.
    The terms are summed in log scale to avoid overflow for large z."""
    if z == 0.0:
        return 1.0
    j = np.arange(terms)
    logt = j * log(z) - np.array([lgamma(alpha * jj + 1.0) for jj in j])
    m = logt.max()
    return exp(m) * np.exp(logt - m).sum()


def mittag_leffler_inv(v, alpha):
    """E_alpha^{-1}(v) for v >= 1: the unique z >= 0 with E_alpha(z) = v,
    computed by bisection (E_alpha is increasing on [0, infinity))."""
    lo, hi = 0.0, 1.0
    while mittag_leffler(hi, alpha) < v:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mittag_leffler(mid, alpha) < v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# 3. Certified constants of Section 3
# =============================================================================

def kappa(s, alpha, L):
    """Increment factor (2.10): kappa(s) = 2 L s^alpha / Gamma(alpha + 1)."""
    return 2.0 * L * s ** alpha / gamma(alpha + 1.0)


def sigma0(alpha, L, beta=BETA, lam=LAM):
    """sigma_0 of (3.3): E_alpha(L sigma_0^alpha) = min{beta, 2 - lambda}."""
    return (mittag_leffler_inv(min(beta, 2.0 - lam), alpha) / L) ** (1.0 / alpha)


def continuous_constants(alpha, r=R_CONT, beta=BETA, lam=LAM, T=T_WD, eta=ETA,
                         norm_jac=NORM_A, theta_bar=0.9):
    """Constants of the continuous-monitoring results (Table [tab:consts]):
    mu, gamma and h_* of (3.3) (Theorem [thm:main]), tau_max of (3.17)
    (Corollary [cor:taumax]) and, for comparison, the gain bound
    1/E_alpha(L theta_bar^alpha) of the fixed-offset design [dlala25]."""
    L = lipschitz_bound(r, norm_jac)
    mu = max(lam, eta * beta)
    s0 = sigma0(alpha, L, beta, lam)
    tau_max = (gamma(alpha + 1) * (1 - eta * beta)
               / (2 * L * (1 + beta - eta * beta))) ** (1 / alpha)
    return dict(alpha=alpha, r=r, L=L,
                Einv=mittag_leffler_inv(min(beta, 2 - lam), alpha),
                mu=mu, gamma=log(1 / mu) / T, sigma0=s0, hstar=min(T, s0),
                tau_max=tau_max,
                dlala_gain=1.0 / mittag_leffler(L * theta_bar ** alpha, alpha))


def sampled_certificate(alpha, r, h=H, beta=BETA, lam=LAM, T=T_WD, eta=ETA,
                        norm_jac=NORM_A):
    """Certified constants of Corollary [cor:sampled] (Table [tab:cert]):
    beta_h = beta/(1 - kappa(h)), mu_h = max{lambda, eta beta_h},
    gamma_h = ln(1/mu_h)/T, certified radius r/beta_h, and the sampled dwell
    time h_*^{(h)} = min{T, h ceil(sigma_0/h)} of (3.11).
    The field 'ok' tells whether kappa(h) < 1 and eta beta_h < 1."""
    L = lipschitz_bound(r, norm_jac)
    k = kappa(h, alpha, L)
    ok = k < 1.0
    beta_h = beta / (1.0 - k) if ok else np.inf
    mu_h = max(lam, eta * beta_h)
    s0 = sigma0(alpha, L, beta, lam)
    return dict(alpha=alpha, r=r, L=L, kappa=k, beta_h=beta_h, mu_h=mu_h,
                gamma_h=log(1 / mu_h) / T if mu_h < 1 else np.nan,
                radius=r / beta_h, sigma0=s0, hstar=min(T, s0),
                dwell_h=min(T, h * ceil(s0 / h)), j0=min(int(round(T / h)), ceil(s0 / h)),
                ok=bool(ok and eta * beta_h < 1.0))


def smallest_certifying_radius(alpha, x0_norm, r_grid, **kw):
    """Smallest r on r_grid for which Corollary [cor:sampled] applies to an
    initial deviation of norm x0_norm (hypotheses hold and ||x0|| < r/beta_h)."""
    for r in r_grid:
        C = sampled_certificate(alpha, r, **kw)
        if C["ok"] and x0_norm < C["radius"]:
            return C
    return None


def sampled_delay_certificate(alpha, r, h=H, beta=BETA, eta=ETA, norm_jac=NORM_A):
    """Supremum of the certified delays of Corollary [cor:sampleddelay] for a
    given radius r.  With beta_h = beta/(1 - kappa(h)), the condition
    rho_{h,tau} < 1 of (3.18) is equivalent to (3.19):
        tau < tau_max^{(h)} = (Gamma(alpha+1)(1 - eta beta_h)
                               / (2L(1 + beta_h - eta beta_h)))^{1/alpha}.
    As tau increases to tau_max^{(h)}, kappa(tau) increases to
    q = (1 - eta beta_h)/(1 + beta_h - eta beta_h); the returned 'radius'
    r(1 - q)/beta_h is the limit of the certified radius r/beta_{h,tau}."""
    L = lipschitz_bound(r, norm_jac)
    kh = kappa(h, alpha, L)
    if kh >= 1:
        return None
    beta_h = beta / (1 - kh)
    if eta * beta_h >= 1:
        return None
    q = (1 - eta * beta_h) / (1 + beta_h - eta * beta_h)
    tau = (gamma(alpha + 1) * q / (2 * L)) ** (1 / alpha)
    return dict(alpha=alpha, r=r, L=L, beta_h=beta_h, tau_max_h=tau,
                radius=r * (1 - q) / beta_h)


def best_delay_certificate(alpha, x0_norm, r_grid=np.arange(6.6, 20.0, 0.01), **kw):
    """Radius r maximizing tau_max^{(h)} subject to ||x0|| < r/beta_{h,tau}
    (Table [tab:taucrit]).  Since L(r) grows with r, the maximizer is the
    smallest admissible r on the grid."""
    best = None
    for r in r_grid:
        C = sampled_delay_certificate(alpha, r, **kw)
        if C is not None and x0_norm < C["radius"] and (best is None or C["tau_max_h"] > best["tau_max_h"]):
            best = C
    return best


# =============================================================================
# 4. Fractional ABM predictor-corrector with restart (Diethelm-Ford-Freed)
# =============================================================================

class ABMSolver:
    r"""Adams-Bashforth-Moulton scheme for ^C D^alpha_{t_k} y = f(y), y(t_k) = y_k,
    on the uniform grid t_k + n h.  Predictor weights b_{j,n+1} and corrector
    weights a_{j,n+1} are those of [Diethelm02]:
        y^P_{n+1} = y_k + h^a/Gamma(a+1) sum_j b_{j,n+1} f(y_j),
        y_{n+1}   = y_k + h^a/Gamma(a+2) [ f(y^P_{n+1}) + sum_j a_{j,n+1} f(y_j) ].
    Calling start(y) restarts the Caputo memory, which is exactly the
    reset-memory model (2.6) of the manuscript.  The past values f(y_j) are kept
    in a preallocated buffer of length nmax (at most one inter-event interval)."""

    def __init__(self, f, alpha, h, nmax):
        self.f, self.alpha, self.h, self.nmax = f, alpha, h, nmax
        k = np.arange(nmax + 3, dtype=float)
        self.ka = k ** alpha            # k^alpha, used by the predictor weights
        self.ka1 = k ** (alpha + 1)     # k^(alpha+1), used by the corrector weights
        self.cP = h ** alpha / gamma(alpha + 1)
        self.cC = h ** alpha / gamma(alpha + 2)
        self.F = np.zeros((nmax + 2, 3))

    def start(self, y0):
        """Restart the memory: new initial value y0 at the current time."""
        self.y0 = np.array(y0, dtype=float)
        self.n = 0
        self.F[0] = self.f(self.y0)
        self.y = self.y0.copy()

    def step(self):
        """Advance one step h and return the new state."""
        n, a = self.n, self.alpha
        if n + 1 >= self.nmax:
            raise RuntimeError("ABMSolver buffer too small; increase nmax")
        m = n - np.arange(n + 1)                         # m = n - j
        F = self.F[:n + 1]
        b = self.ka[m + 1] - self.ka[m]                  # b_{j,n+1}
        yP = self.y0 + self.cP * (b @ F)                 # predictor
        w = self.ka1[m + 2] + self.ka1[m] - 2 * self.ka1[m + 1]   # a_{j,n+1}, j >= 1
        w[0] = n ** (a + 1) - (n - a) * (n + 1) ** a              # a_{0,n+1}
        y = self.y0 + self.cC * (self.f(yP) + w @ F)     # corrector
        self.n = n + 1
        self.F[n + 1] = self.f(y)
        self.y = y
        return y


# =============================================================================
# 5. Closed-loop mechanisms
# =============================================================================

def simulate_aetm(alpha, y0, beta=BETA, lam=LAM, T=T_WD, eta=ETA, tau=0.0,
                  h=H, t_end=10.0, rhs=None, record=True):
    r"""Simulate the sampled auto event-triggered mechanism AETM_h (3.10),
    with the update rule (3.2) and radial impulses u(y) = -(1 - eta) y (Sec. 4.1).

    At every sampling instant t_k + j h the tests of Figure B.1 [fig:flow] are made
    in the order of the flowchart:
        renewal  (D) if ||y|| <= lambda ||y_k^+||   (no jump, memory restarted),
        alarm    (A) if ||y|| >= beta   ||y_k^+||   (impulse),
        watchdog (W) if j = N = T/h                 (impulse).
    With tau > 0 the impulse u(y(s_{k+1})) computed at the detection instant is
    applied at s_{k+1} + tau and monitoring is suspended in between
    (mechanism (3.13), sampled version of Corollary [cor:sampleddelay]).

    Returns a dict with
        t, norm, Y  : time grid, ||y(t)|| and y(t) (post-event values duplicated),
        ref         : ||y_k^+|| valid at each recorded time (used to draw the band),
        events      : list of dicts, one per event, with keys
                      t (event time), det (detection time), typ ('A','D','W'),
                      pre (||y(t_{k+1})||), post (||y_{k+1}^+||), ref (||y_k^+||),
                      over (max ||y|| / ||y_k^+|| on the interval),
                      contr (||y_{k+1}^+|| / ||y_k^+||), effort (||Delta_k||),
                      dwell (t_{k+1} - t_k).
    """
    f = rhs or rhs_saddle()
    N = int(round(T / h))
    nd = int(round(tau / h))
    nsteps = int(round(t_end / h))
    solver = ABMSolver(f, alpha, h, N + nd + 10)
    xi = np.array(y0, dtype=float)
    solver.start(xi)
    xn = float(np.linalg.norm(xi))
    t_i, j, mx = 0, 0, xn
    T_, NRM, Y, REF, ev = [0.0], [xn], [xi.copy()], [xn], []

    def rec(y, ny):
        if record:
            T_.append(t_i * h); NRM.append(ny); Y.append(y.copy()); REF.append(xn)

    while t_i < nsteps:
        y = solver.step(); j += 1; t_i += 1
        ny = float(np.linalg.norm(y)); mx = max(mx, ny)
        rec(y, ny)
        # --- triggering tests, in the order of Figure B.1 [fig:flow] -------------
        if xn > 0 and ny <= lam * xn:
            typ = "D"
        elif xn > 0 and ny >= beta * xn:
            typ = "A"
        elif j >= N:
            typ = "W"
        else:
            continue
        det = t_i * h
        if typ == "D":                     # renewal: no jump, reference update
            xp = y.copy()
        else:                              # impulse, possibly delayed by tau
            ys = y.copy()
            for _ in range(nd):
                if t_i >= nsteps:
                    break
                y = solver.step(); t_i += 1
                ny = float(np.linalg.norm(y)); mx = max(mx, ny)
                rec(y, ny)
            xp = y - (1.0 - eta) * ys      # y(s+tau) + u(y(s)), u(y) = -(1-eta) y
        post = float(np.linalg.norm(xp))
        ev.append(dict(t=t_i * h, det=det, typ=typ, pre=float(np.linalg.norm(y)),
                       post=post, ref=xn,
                       over=mx / xn if xn > 0 else np.nan,
                       contr=post / xn if xn > 0 else np.nan,
                       effort=float(np.linalg.norm(xp - y))))
        # --- new interval: restart the Caputo memory at t_{k+1} --------------
        xi = xp; xn = post; solver.start(xi); j = 0; mx = xn
        if record:
            T_.append(t_i * h); NRM.append(xn); Y.append(xi.copy()); REF.append(xn)
    prev = 0.0
    for e in ev:
        e["dwell"] = e["t"] - prev
        prev = e["t"]
    return dict(t=np.array(T_), norm=np.array(NRM), Y=np.array(Y),
                ref=np.array(REF), events=ev)


def simulate_fixed_offsets(alpha, y0, offsets, lam=0.6, eta=ETA, h=H,
                           t_end=10.0, rhs=None):
    """Fixed-offset mechanism of [dlala25] used in Section 4.5.  After each event
    the norm is inspected at t_k + delta_i, i = 1..p; an impulse is applied at
    the first offset where ||y|| >= lambda ||y_k^+||.  If no offset triggers, the
    memory is restarted at t_k + delta_p without a jump."""
    f = rhs or rhs_saddle()
    idx = [int(round(d / h)) for d in offsets]
    nsteps = int(round(t_end / h))
    solver = ABMSolver(f, alpha, h, idx[-1] + 10)
    xi = np.array(y0, dtype=float); solver.start(xi)
    xn = float(np.linalg.norm(xi))
    t_i, j, T_, NRM, ev = 0, 0, [0.0], [xn], []
    while t_i < nsteps:
        y = solver.step(); j += 1; t_i += 1
        ny = float(np.linalg.norm(y)); T_.append(t_i * h); NRM.append(ny)
        if j in idx:
            if ny >= lam * xn:
                u = -(1 - eta) * y
                xi = y + u
                ev.append(dict(t=t_i * h, typ="I", effort=float(np.linalg.norm(u))))
            elif j == idx[-1]:
                xi = y.copy()
                ev.append(dict(t=t_i * h, typ="R", effort=0.0))
            else:
                continue
            xn = float(np.linalg.norm(xi)); solver.start(xi); j = 0
            T_.append(t_i * h); NRM.append(xn)
    return dict(t=np.array(T_), norm=np.array(NRM), events=ev)


def simulate_free(alpha, x0, h, t_end, a=A_PAR, b=B_PAR, c=C_PAR):
    """Free motion of (4.1) with full memory (lower limit 0), Figure [fig:free]."""
    xe, _ = equilibria(a, b, c)
    n = int(round(t_end / h))
    solver = ABMSolver(rhs_saddle(a, b, c), alpha, h, n + 5)
    solver.start(np.asarray(x0) - xe)
    Y = np.empty((n + 1, 3)); Y[0] = solver.y0
    for i in range(n):
        Y[i + 1] = solver.step()
    return np.arange(n + 1) * h, Y + xe


# =============================================================================
# 6. Scalar indicators used in the tables
# =============================================================================

def time_to_tolerance(t, norm, eps=EPS_TOL):
    """t_eps of Table [tab:compare]: time after which ||y(t)|| < eps holds for
    the rest of the horizon; None if the tolerance is not reached permanently."""
    bad = np.where(norm >= eps)[0]
    if len(bad) == 0:
        return 0.0
    i = bad[-1]
    return None if i >= len(t) - 1 else float(t[i])


def fitted_rate(t, norm, t_min=1.0, floor=1e-14):
    """Least-squares decay rate of ln||y(t)|| on [t_min, t_end] (Table [tab:obs])."""
    m = (t >= t_min) & (norm > floor)
    return float(-np.polyfit(t[m], np.log(norm[m]), 1)[0])


def count_branches(events):
    """Numbers of alarm, renewal and watchdog events."""
    return {k: sum(e["typ"] == k for e in events) for k in "ADW"}


def n_impulses(events):
    """Number of impulses (alarms and watchdog events)."""
    return sum(e["typ"] != "D" for e in events)


def fmt(x, digits=2):
    """Fixed-point formatting with round-half-up (e.g. 2.625 -> 2.63), as in the
    tables of the manuscript; Python's default formatting rounds half to even."""
    q = 10 ** digits
    return f"{np.floor(x * q + 0.5 + 1e-9) / q:.{digits}f}"


def sci(x, digits=1):
    """LaTeX scientific notation used in the tables, e.g. 2.6\\times10^{-16};
    numbers between 1 and 10 are written without exponent (e.g. 3.7)."""
    if x is None:
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if float(fmt(m, digits)) >= 10:
        m /= 10
        e += 1
    return fmt(m, digits) if e == 0 else f"{fmt(m, digits)}\\times10^{{{e}}}"


# =============================================================================
# 7. Plotting helpers (uniform style for all figures)
# =============================================================================

def setup_style():
    """Serif fonts matching the Times text of the AIMS template, embedded
    TrueType fonts, light grid, sizes chosen for half-width subfigures."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 11,
        "axes.titlesize": 11, "legend.fontsize": 8.5, "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "lines.linewidth": 1.1, "axes.linewidth": 0.8,
        "legend.framealpha": 0.92, "legend.edgecolor": "0.7",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "figure.dpi": 110})


FIGSIZE = (4.3, 3.0)        # inches; rendered at about half the text width


def save(fig, name, outdir):
    """Save a figure as vector PDF (and a PNG preview) and close it."""
    fig.savefig(os.path.join(outdir, name + ".pdf"))
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=200)
    plt.close(fig)


def shade_band(ax, run, beta, lam, label=True):
    """Shade the triggering band [lambda ||y_k^+||, beta ||y_k^+||] of the
    current interval: the state is inside the band until the next event."""
    t, ref = run["t"], run["ref"]
    ax.fill_between(t, lam * ref, beta * ref, step="pre", color="0.85", lw=0,
                    label=r"band $[\lambda\|y_k^+\|,\beta\|y_k^+\|]$" if label else None,
                    zorder=0)


def mark_events(ax, events, key="pre", kinds="ADW", size=4.5):
    """Mark the norm just before each event, with colour/shape by branch."""
    for k in kinds:
        E = [e for e in events if e["typ"] == k]
        if E:
            ax.plot([e["t"] for e in E], [e[key] for e in E], BRANCH_MARK[k],
                    ms=size, mfc=BRANCH_COLOR[k], mec="k", mew=0.4,
                    ls="none", label=BRANCH_NAME[k], zorder=3)


# =============================================================================
# 8. Experiments (one function per table/figure of Section 4)
# =============================================================================

Y0 = X0 - equilibria()[0]            # initial deviation y_0 = (1, -3, 0.9)
Y0N = float(np.linalg.norm(Y0))      # ||y_0|| = 3.288


def exp_constants(res, tabdir, **_):
    """Table [tab:consts]: constants of the continuous-monitoring results for
    r = 6.58 (the smallest convenient r with ||y_0|| < r/beta)."""
    rows = []
    for a in ORDERS:
        C = continuous_constants(a)
        rows.append(C)
    res["constants"] = rows
    write_rows(tabdir, "tab_consts", [
        f"{C['alpha']:.2f} & {C['Einv']:.4f} & {C['hstar']:.4f} & {C['gamma']:.3f} & "
        f"{C['tau_max']:.4f} & ${sci(C['dlala_gain'])}$" for C in rows])


def exp_free_motion(res, figdir, quick=False, **_):
    """Figure [fig:free] and the sensitivity statement of Section 4.1:
    free motion for alpha = 0.95 from x_0 = (1, 2, 0.9) (step 0.01, full memory),
    and distance between two runs whose initial states differ by 1e-6."""
    h, tend = 0.01, 200.0
    t, X = simulate_free(0.95, X0, h, tend)
    t2, X2 = simulate_free(0.95, X0 + 1e-6, h, tend)
    d = np.linalg.norm(X - X2, axis=1)
    res["sensitivity"] = {str(T): float(d[int(T / h)]) for T in (50, 100, 150, 200)}
    xe, ep = equilibria()
    m = t <= 150
    # (a) phase portrait
    fig = plt.figure(figsize=(4.6, 4.0))
    ax = fig.add_subplot(projection="3d")
    ax.set_box_aspect(None, zoom=0.80)          # leave room for the axis labels
    ax.plot(X[m, 0], X[m, 1], X[m, 2], lw=0.35, color="0.15")
    ax.plot(*X0, "o", ms=5, mfc=OKABE[1], mec="k", label=r"$x_0=(1,2,0.9)$")
    ax.plot(*xe, "X", ms=7, mfc=OKABE[6], mec="k", label=r"$x_e^*=(0,5,0)$")
    ax.plot(*ep, "^", ms=6, mfc=OKABE[3], mec="k", label=r"$E_+$")
    ax.plot(-ep[0], ep[1], -ep[2], "v", ms=6, mfc=OKABE[2], mec="k", label=r"$E_-$")
    ax.set_xlabel(r"$x_1$ (interest rate)", labelpad=2)
    ax.set_ylabel(r"$x_2$ (investment)", labelpad=2)
    ax.set_zlabel(r"$x_3$ (price index)", labelpad=4)
    ax.zaxis.set_rotate_label(False); ax.zaxis.label.set_rotation(90)
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([0, 1, 2, 3, 4, 5]); ax.set_zticks([-1, 0, 1])
    ax.view_init(elev=22, azim=-58)
    fig.legend(loc="upper center", ncol=4, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.93), handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.0, right=0.90, bottom=0.0, top=1.02)
    fig.savefig(os.path.join(figdir, "fig1a.pdf"), bbox_inches=None)
    fig.savefig(os.path.join(figdir, "fig1a.png"), dpi=200, bbox_inches=None)
    plt.close(fig)
    # (b) time series
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, (col, name) in enumerate(zip([OKABE[5], OKABE[6], OKABE[3]],
                                        ["interest rate", "investment demand", "price index"])):
        ax.plot(t[m], X[m, i], lw=0.7, color=col, label=fr"$x_{i+1}$ ({name})")
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$x_i(t)$")
    ax.set_xlim(0, 150)
    ax.legend(ncol=1, loc="upper right", fontsize=7.5)
    save(fig, "fig1b", figdir)


def exp_certified(res, figdir, tabdir, **_):
    """Tables [tab:cert], [tab:obs] and Figure [fig:aetm] (Section 4.4):
    certified constants of Corollary [cor:sampled] for h = 0.001 and the radii
    of RADIUS, and the corresponding observed quantities for y_0 = (1,-3,0.9)."""
    out, runs = {}, {}
    for a in ORDERS:
        C = sampled_certificate(a, RADIUS[a])
        run = simulate_aetm(a, Y0, t_end=10.0)
        runs[a] = run
        ev = run["events"]
        env = C["beta_h"] / C["mu_h"] * Y0N * np.exp(-C["gamma_h"] * run["t"])
        alarms = [e for e in ev if e["typ"] == "A"]
        dbar = float(np.mean([e["dwell"] for e in alarms]))
        out[a] = dict(cert=C, over=max(e["over"] for e in ev),
                      contr=max(e["contr"] for e in ev),
                      mindwell=min(e["dwell"] for e in ev),
                      env_ratio=float((run["norm"] / env).max()),
                      rate=fitted_rate(run["t"], run["norm"]), dbar=dbar,
                      pred_rate=log(1 / (ETA * BETA)) / dbar,
                      branches=count_branches(ev), n_imp=n_impulses(ev),
                      t_eps=time_to_tolerance(run["t"], run["norm"]),
                      y_end=float(run["norm"][-1]),
                      effort=sum(e["effort"] for e in ev))
    res["certified"] = out
    res["_runs_tau0"] = runs          # reused by other experiments (not saved)
    write_rows(tabdir, "tab_cert", [
        f"{a:.2f} & {o['cert']['r']:.1f} & {o['cert']['L']:.2f} & {o['cert']['kappa']:.3f} & "
        f"{o['cert']['beta_h']:.3f} & {o['cert']['mu_h']:.3f} & {o['cert']['gamma_h']:.3f} & "
        f"{o['cert']['dwell_h']:.3f}" for a, o in out.items()])
    write_rows(tabdir, "tab_obs", [
        f"{a:.2f} & {o['over']:.3f} & {o['contr']:.3f} & {o['mindwell']:.3f} & "
        f"{o['env_ratio']:.2f} & {o['rate']:.2f} & {o['pred_rate']:.2f}" for a, o in out.items()])

    # ---------------- Figure [fig:aetm], alpha = 0.95 -------------------------
    a = 0.95; run = runs[a]; C = out[a]["cert"]; ev = run["events"]
    t, Y = run["t"], run["Y"]
    ev_t = [e["t"] for e in ev]
    # (a) components on [0, 5], with event instants
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for te in ev_t:
        if te <= 5:
            ax.axvline(te, color="0.85", lw=0.5, zorder=0)
    for i, col in enumerate([OKABE[5], OKABE[6], OKABE[3]]):
        ax.plot(t, Y[:, i], color=col, lw=1.0, label=fr"$y_{i+1}(t)$")
    ax.set_xlim(0, 5); ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$y_i(t)$")
    ax.legend(loc="lower right")
    ax.text(0.98, 0.97, "grey lines: event instants", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="0.35")
    save(fig, "fig2a", figdir)
    # (b) norm, triggering band, events, certified envelope, tolerance
    fig, ax = plt.subplots(figsize=FIGSIZE)
    shade_band(ax, run, BETA, LAM)
    ax.semilogy(t, run["norm"], color="k", lw=0.9, label=r"$\|y(t)\|$")
    ax.semilogy(t, C["beta_h"] / C["mu_h"] * Y0N * np.exp(-C["gamma_h"] * t), "--",
                color=OKABE[1], lw=1.3,
                label=r"envelope $\frac{\beta_h}{\mu_h}\|y_0\|e^{-\gamma_h t}$")
    mark_events(ax, ev, kinds="AW", size=3.5)
    ax.axhline(EPS_TOL, color=OKABE[7], ls=":", lw=1.0)
    te = out[a]["t_eps"]
    ax.axvline(te, color=OKABE[7], ls=":", lw=1.0)
    ax.text(te + 0.15, 1e-1, fr"$t_\varepsilon={te:.2f}$", color=OKABE[7], fontsize=8.5)
    ax.text(9.9, 2e-3, r"$\varepsilon=10^{-3}$", color=OKABE[7], fontsize=8, ha="right")
    ax.set_ylim(1e-17, 1e2); ax.set_xlim(0, 10)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig2b", figdir)
    # (c) inter-event times versus the guaranteed dwell time
    fig, ax = plt.subplots(figsize=FIGSIZE)
    k = np.arange(1, len(ev) + 1)
    for kind in "AW":
        idx = [i for i, e in enumerate(ev) if e["typ"] == kind]
        ax.plot(k[idx], [ev[i]["dwell"] for i in idx], BRANCH_MARK[kind], ms=4,
                mfc=BRANCH_COLOR[kind], mec="k", mew=0.4, ls="none", label=BRANCH_NAME[kind])
    ax.axhline(out[a]["dbar"], color="0.3", ls="-.", lw=1.0,
               label=fr"mean alarm interval $\bar d={out[a]['dbar']:.3f}$")
    ax.axhline(C["dwell_h"], color=OKABE[6], ls=(0, (3.5, 1.8)), lw=1.3,   # dashes short enough to show three in the legend
               label=fr"guaranteed $h_*^{{(h)}}={C['dwell_h']:.3f}$")
    ax.set_yscale("log"); ax.set_ylim(8e-3, 2)
    ax.set_xlabel(r"event index $k$"); ax.set_ylabel(r"$t_{k+1}-t_k$")
    ax.legend(loc="upper right", fontsize=7.5, handlelength=2.6)
    save(fig, "fig2c", figdir)
    # (d) per-event overshoot and contraction ratios versus certificates
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(k, [e["over"] for e in ev], "s", ms=3.2, mfc=OKABE[6], mec="k", mew=0.3,
            ls="none", label=r"overshoot $\max_{(t_k,t_{k+1}]}\|y\|/\|y_k^+\|$")
    ax.plot(k, [e["contr"] for e in ev], "o", ms=3.2, mfc=OKABE[5], mec="k", mew=0.3,
            ls="none", label=r"contraction $\|y_{k+1}^+\|/\|y_k^+\|$")
    for val, col, ls, txt in [(C["beta_h"], OKABE[6], "--", r"certified $\beta_h=%.3f$" % C["beta_h"]),
                              (BETA, OKABE[6], ":", r"nominal $\beta=2$"),
                              (C["mu_h"], OKABE[5], "--", r"certified $\mu_h=%.3f$" % C["mu_h"]),
                              (ETA * BETA, OKABE[5], ":", r"nominal $\eta\beta=0.5$")]:
        ax.axhline(val, color=col, ls=ls, lw=1.0, label=txt)
    ax.set_xlim(0, len(ev) + 1); ax.set_ylim(0, 2.6)
    ax.set_xlabel(r"event index $k$"); ax.set_ylabel("ratio")
    ax.legend(loc="center right", fontsize=7.2, ncol=1)
    save(fig, "fig2d", figdir)


def exp_step_size(res, **_):
    """Step-size check quoted in Section 4.3: alpha = 0.95, h in {0.002, 0.001,
    0.0005}; number of events, t_eps and the first five event instants."""
    out = []
    for h in (0.002, 0.001, 0.0005):
        run = simulate_aetm(0.95, Y0, h=h, t_end=10.0)
        out.append(dict(h=h, n_events=len(run["events"]),
                        t_eps=time_to_tolerance(run["t"], run["norm"]),
                        first_events=[e["t"] for e in run["events"][:5]]))
    res["step_size"] = out


def exp_monte_carlo(res, tabdir, quick=False, **_):
    """Table [tab:mc]: initial deviations drawn uniformly on the sphere
    ||y_0|| = 3.28, which lies inside the certified region of Table [tab:cert]
    for the three orders; the seed 2026 makes the sample reproducible."""
    n = 30 if quick else 300
    rng = np.random.default_rng(2026)
    out = {}
    for a in ORDERS:
        S = []
        for _ in range(n):
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            run = simulate_aetm(a, 3.28 * d, t_end=10.0)
            ev = run["events"]; br = count_branches(ev)
            S.append(dict(over=max(e["over"] for e in ev), contr=max(e["contr"] for e in ev),
                          dwell=min(e["dwell"] for e in ev), y_end=float(run["norm"][-1]),
                          rate=fitted_rate(run["t"], run["norm"]), **br))
        g = lambda key: np.array([s[key] for s in S])
        out[a] = dict(n=n, converged=int((g("y_end") < 1e-10).sum()),
                      over=float(g("over").max()), contr=float(g("contr").max()),
                      dwell=float(g("dwell").min()),
                      A=int(g("A").sum()), D=int(g("D").sum()), W=int(g("W").sum()),
                      imp_min=int((g("A") + g("W")).min()), imp_max=int((g("A") + g("W")).max()),
                      rate_min=float(g("rate").min()), rate_med=float(np.median(g("rate"))),
                      radius=sampled_certificate(a, RADIUS[a])["radius"])
    res["monte_carlo"] = out
    write_rows(tabdir, "tab_mc", [
        f"{a:.2f} & {o['converged']}/{o['n']} & {o['over']:.3f} & {o['contr']:.3f} & "
        f"{o['dwell']:.3f} & {o['A']} / {o['D']} / {o['W']} & {o['imp_min']}--{o['imp_max']} & "
        f"{o['rate_min']:.2f} / {o['rate_med']:.2f}" for a, o in out.items()])


def exp_alarm_factor(res, figdir, tabdir, **_):
    """Table [tab:sharp] (Remark [rem:sharp]) and Figure [fig:sharp]:
    alpha = 0.95, eta = 0.25 and increasing beta.  'contraction' is the
    geometric mean of ||y_{k+1}^+|| / ||y_k^+|| over the alarms after the first
    three.  Figure panels: (a) ||y(t)|| for every row of the table, (b) zoom on
    ||y|| >= 1e-4, (c) contraction ratio of each event against eta*beta,
    (d) final norm ||y(10)|| against eta*beta."""
    out, runs = [], {}
    for beta in (1.5, 2.0, 3.0, 3.5, 3.8, 4.2, 5.0):
        run = simulate_aetm(0.95, Y0, beta=beta, t_end=10.0)
        runs[beta] = run
        A = [e for e in run["events"] if e["typ"] == "A"]
        gm = float(np.exp(np.mean(np.log([e["contr"] for e in A[3:]])))) if len(A) > 5 else None
        out.append(dict(beta=beta, eta_beta=ETA * beta, n_imp=n_impulses(run["events"]),
                        contraction=gm, y_end=float(run["norm"][-1])))
    res["alarm_factor"] = out
    write_rows(tabdir, "tab_sharp", [
        f"{o['beta']:.1f} & {o['eta_beta']:.3f} & {o['n_imp']} & "
        f"{'--' if o['contraction'] is None else '%.3f' % o['contraction']} & ${sci(o['y_end'])}$"
        for o in out])
    # ---- Figure [fig:sharp]: the seven runs of Table [tab:sharp] --------------
    # One colour per value of beta (sequential ramp, light = small eta*beta,
    # dark = large eta*beta); solid lines when eta*beta < 1 (contraction at
    # every alarm), dashed lines when eta*beta > 1 (Remark [rem:sharp]).
    betas = list(runs)
    cols = plt.cm.viridis(np.linspace(0.0, 0.88, len(betas)))[::-1]
    ls_of = lambda b: "-" if ETA * b < 1 else (0, (4, 1.6))

    # (a) ||y(t)|| on [0, 10]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for b, col in zip(betas, cols):
        r_ = runs[b]
        ax.semilogy(r_["t"], r_["norm"], ls=ls_of(b), color=col, lw=1.1,
                    label=r"$\beta=%g$, $\eta\beta=%.3g$" % (b, ETA * b))
    ax.set_xlim(0, 10); ax.set_ylim(1e-44, 1e6)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-40, 1, 10)))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.legend(loc="lower left", fontsize=7.2, handlelength=2.2)
    ax.text(9.85, 1e-24, r"$\alpha=0.95$, $\eta=0.25$", ha="right", va="center", fontsize=9)
    ax.text(9.85, 3e2, r"dashed ($\eta\beta>1$): no decay", ha="right", va="bottom",
            fontsize=7.8, color="0.25")
    save(fig, "fig_sharp_a", figdir)

    # (b) zoom on the slowly decaying and non-decaying runs (||y|| >= 10^-4):
    # same curves as panel (a), with each value eta*beta written at the end of
    # its curve
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for b, col in zip(betas, cols):
        r_ = runs[b]
        ax.semilogy(r_["t"], r_["norm"], ls=ls_of(b), color=col, lw=1.25)
    ends = {b: float(runs[b]["norm"][-1]) for b in betas}
    for b, col in zip(betas, cols):
        if ends[b] >= 1e-4:
            ax.text(10.15, ends[b], f"{ETA * b:g}", color=col, fontsize=7.5,
                    va="center", ha="left", clip_on=False)
    ax.text(10.15, 2.6e1, r"$\eta\beta$", fontsize=9, va="center", ha="left", clip_on=False)
    ax.set_xlim(0, 10); ax.set_ylim(1e-4, 4e1)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.text(0.03, 0.97, r"zoom on $\|y(t)\|\geq10^{-4}$", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color="0.25")
    save(fig, "fig_sharp_b", figdir)

    # (c) contraction ratio ||y_k^+|| / ||y_{k-1}^+|| at every event
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhspan(1.0, 1.75, color="#D55E00", alpha=0.07, lw=0, zorder=0)
    ax.text(1.0, 1.63, "norm increases at the event", fontsize=7.5, color="#A04000",
            ha="left", va="center")
    ax.text(1.0, 0.12, "norm decreases at the event", fontsize=7.5, color="0.3",
            ha="left", va="center")
    for b, col in zip(betas, cols):
        ev = runs[b]["events"]
        k = np.arange(1, len(ev) + 1)
        A = np.array([e["typ"] == "A" for e in ev])
        cr = np.array([e["contr"] for e in ev])
        ax.axhline(ETA * b, color=col, ls=":", lw=0.9, zorder=1)
        ax.plot(k, cr, "-", color=col, lw=0.6, alpha=0.55, zorder=2)
        ax.plot(k[A], cr[A], "o", ms=3.1, mfc=col, mec="k", mew=0.3, ls="none", zorder=3)
        ax.plot(k[~A], cr[~A], "D", ms=3.3, mfc="w", mec=col, mew=1.0, ls="none", zorder=3)
    ax.axhline(1.0, color="0.25", ls="--", lw=0.9, zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.8, 130); ax.set_ylim(0, 1.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"event index $k$"); ax.set_ylabel(r"$\|y_{k}^+\|\,/\,\|y_{k-1}^+\|$")
    # the value eta*beta of each dotted line, written on the right axis in its colour
    axr = ax.twinx(); axr.set_ylim(ax.get_ylim()); axr.grid(False)
    vals = [ETA * b for b in betas]
    axr.set_yticks(vals); axr.set_yticklabels([f"{v:g}" for v in vals], fontsize=7)
    for lab, col in zip(axr.get_yticklabels(), cols):
        lab.set_color(col)
    axr.tick_params(axis="y", length=2.5, pad=1.5)
    axr.set_ylabel(r"$\eta\beta$", rotation=0, labelpad=8, fontsize=10)
    ax.plot([], [], "o", ms=3.1, mfc="0.55", mec="k", mew=0.3, ls="none", label="alarm (A)")
    ax.plot([], [], "D", ms=3.3, mfc="w", mec="0.35", mew=1.0, ls="none", label="watchdog (W)")
    ax.plot([], [], ":", color="0.35", lw=0.9, label=r"value $\eta\beta$")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.70), fontsize=7.5)
    save(fig, "fig_sharp_c", figdir)

    # (d) final norm ||y(10)|| against eta*beta (last column of Table [tab:sharp])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axvspan(1.0, 1.32, color="#D55E00", alpha=0.07, lw=0, zorder=0)
    ax.axvline(1.0, color="0.25", ls="--", lw=0.9, zorder=1)
    xs = [ETA * b for b in betas]; ys = [float(runs[b]["norm"][-1]) for b in betas]
    ax.semilogy(xs, ys, "-", color="0.6", lw=0.8, zorder=1)
    for x, y, col, b in zip(xs, ys, cols, betas):
        ax.plot(x, y, "o" if x < 1 else "s", ms=5.5, mfc=col, mec="k", mew=0.4, zorder=3)
        n = n_impulses(runs[b]["events"])
        ax.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(6, -1),
                    fontsize=7.5, color="0.25", va="center")
    ax.text(1.02, 1e-30, "no convergence\nobserved on\n$[0,10]$", fontsize=8, color="#A04000", ha="left")
    ax.text(0.36, 3e-3, "labels: number of\nimpulses on $[0,10]$", fontsize=7.5,
            color="0.3", ha="left", va="top")
    ax.set_xlim(0.3, 1.32); ax.set_ylim(1e-44, 1e4)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-40, 1, 10)))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"$\eta\beta$"); ax.set_ylabel(r"$\|y(10)\|$")
    save(fig, "fig_sharp_d", figdir)


def exp_comparison(res, figdir, tabdir, **_):
    """Table [tab:compare] and Figure [fig:compare] (Section 4.5): AETM versus
    the fixed-offset mechanism of [dlala25] (lambda = 0.6), alpha = 0.95."""
    runs_fixed, rows = {}, []
    names = {(0.3, 0.7, 0.9): r"Fixed offsets $(0.3,0.7,0.9)$ \cite{dlala25}",
             (0.1, 0.15, 0.2): r"Fixed offsets $(0.1,0.15,0.2)$",
             (0.05, 0.1, 0.15): r"Fixed offsets $(0.05,0.1,0.15)$"}
    for offs in names:
        run = simulate_fixed_offsets(0.95, Y0, offs)
        runs_fixed[offs] = run
        te = time_to_tolerance(run["t"], run["norm"])
        imp = [e for e in run["events"] if e["typ"] == "I"]
        rows.append(dict(mech=names[offs], n_imp=len(imp),
                         before=None if te is None else sum(e["t"] <= te for e in imp),
                         t_eps=te, y_end=float(run["norm"][-1]),
                         effort=sum(e["effort"] for e in run["events"])))
    run = res["_runs_tau0"][0.95] if "_runs_tau0" in res else simulate_aetm(0.95, Y0)
    te = time_to_tolerance(run["t"], run["norm"])
    rows.append(dict(mech=r"AETM ($\beta=2$, $\lambda=0.5$, $T=1$)", n_imp=n_impulses(run["events"]),
                     before=sum(e["t"] <= te for e in run["events"]), t_eps=te,
                     y_end=float(run["norm"][-1]),
                     effort=sum(e["effort"] for e in run["events"])))
    res["comparison"] = rows
    write_rows(tabdir, "tab_compare", [
        f"{r['mech']} & {r['n_imp']} & {'--' if r['before'] is None else r['before']} & "
        f"{'not reached' if r['t_eps'] is None else fmt(r['t_eps'])} & ${sci(r['y_end'])}$ & "
        f"{r['effort']:.2f}" for r in rows])
    # (a) norms of the four mechanisms
    fig, ax = plt.subplots(figsize=FIGSIZE)
    styles = [((0.3, 0.7, 0.9), OKABE[1], "-"), ((0.1, 0.15, 0.2), OKABE[2], "-"),
              ((0.05, 0.1, 0.15), OKABE[7], "-")]
    for offs, col, ls in styles:
        r_ = runs_fixed[offs]
        ax.semilogy(r_["t"], r_["norm"], ls, color=col, lw=0.9,
                    label=r"offsets $(%s)$" % ", ".join(f"{d:g}" for d in offs))
    ax.semilogy(run["t"], run["norm"], color="k", lw=1.4, label=r"AETM ($\beta=2$)")
    ax.axhline(EPS_TOL, color="0.4", ls=":", lw=0.9)
    ax.text(9.9, 2e-3, r"$\varepsilon=10^{-3}$", ha="right", fontsize=8, color="0.3")
    ax.set_ylim(1e-18, 1e2); ax.set_xlim(0, 10)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig3", figdir)
    # (b) trade-off: accuracy at t = 10 versus number of impulses
    P = {"F": [], "A": []}
    for d in (0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.28, 0.3):
        r_ = simulate_fixed_offsets(0.95, Y0, (d, d + 0.05, d + 0.1))
        P["F"].append((d, len(r_["events"]), float(r_["norm"][-1])))
    for b in (1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5):
        r_ = simulate_aetm(0.95, Y0, beta=b)
        P["A"].append((b, len(r_["events"]), float(r_["norm"][-1])))
    res["tradeoff"] = P
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogy([p[1] for p in P["F"]], [p[2] for p in P["F"]], "s--", color=OKABE[1],
                ms=4.5, mec="k", mew=0.4, label=r"fixed offsets, $\delta_1\in[0.06,0.3]$")
    ax.semilogy([p[1] for p in P["A"]], [p[2] for p in P["A"]], "o-", color="k",
                ms=4.5, mfc="w", label=r"AETM, $\beta\in[1.3,3.5]$")
    for b, n, y in P["A"]:
        if b in (3.5, 2.5, 2.0, 1.5, 1.3):      # every other label, to avoid overlaps
            ax.annotate(fr"$\beta={b:g}$", (n, y), textcoords="offset points",
                        xytext=(-6, -9), ha="right", fontsize=7.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-75, 1, 15)))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"number of impulses on $[0,10]$"); ax.set_ylabel(r"$\|y(10)\|$")
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "fig3b", figdir)


def exp_robustness(res, figdir, tabdir, **_):
    """Table [tab:robust] and Figure [fig:robustfail]: the cost per investment b
    is varied, which moves the unstable eigenvalue nu_1 of the Jacobian at x_e*;
    all controller settings and y_0 = (1,-3,0.9) are kept.

    For the schedule (0.3, 0.7, 0.9) the function also records the failure mode
    (Section [sec45]): the linear cycle factor eta*E_alpha(nu_1 delta_1^alpha),
    i.e. the factor by which one cycle 'free motion over delta_1, then impulse'
    multiplies the unstable mode of the linearization, and, on [0, 60], the
    limit of the post-event states and the range of ||y|| on [50, 60]."""
    out = []
    keep = {}
    for b in (0.25, 0.2, 0.17, 0.15):
        f = rhs_saddle(b=b)
        nu1 = float(max(np.linalg.eigvals(jacobian_origin(b=b)).real))
        row = dict(b=b, nu1=nu1)
        for key, offs in (("slow", (0.3, 0.7, 0.9)), ("fast", (0.1, 0.15, 0.2))):
            r_ = simulate_fixed_offsets(0.95, Y0, offs, rhs=f)
            row[key] = (len(r_["events"]), float(r_["norm"][-1]))
            if key == "slow":
                keep[("slow", b)] = r_
        r_ = simulate_aetm(0.95, Y0, rhs=f)
        keep[("aetm", b)] = r_
        dbar = float(np.mean([e["dwell"] for e in r_["events"] if e["typ"] == "A"]))
        row["aetm"] = (n_impulses(r_["events"]), float(r_["norm"][-1]))
        row["dbar"], row["nu1_dbar"] = dbar, nu1 * dbar
        # failure mode of the schedule (0.3, 0.7, 0.9)
        row["cycle_factor"] = ETA * mittag_leffler(nu1 * 0.3 ** 0.95, 0.95)
        long = simulate_fixed_offsets(0.95, Y0, (0.3, 0.7, 0.9), rhs=f, t_end=60.0)
        keep[("long", b)] = long
        tl, nl = long["t"], long["norm"]
        m = tl >= 50.0
        row["norm_range_50_60"] = (float(nl[m].min()), float(nl[m].max()))
        gaps = np.diff([e["t"] for e in long["events"]])
        row["event_spacing_50_60"] = sorted(set(np.round(gaps[-30:], 6).tolist()))
        row["impulses_only"] = all(e["typ"] == "I" for e in long["events"])
        out.append(row)
    res["robustness"] = out
    write_rows(tabdir, "tab_robust", [
        f"{r['b']:.2f} & {r['nu1']:.3f} & {r['slow'][0]} / ${sci(r['slow'][1])}$ & "
        f"{r['fast'][0]} / ${sci(r['fast'][1])}$ & {r['aetm'][0]} / ${sci(r['aetm'][1])}$ & "
        f"{r['dbar']:.3f}" for r in out])
    # ---- Figure [fig:robustfail]: failure mode of the schedule (0.3, 0.7, 0.9) --
    # Colour = value of b (orange: 0.17, blue: 0.15); line style = mechanism
    # (solid: fixed offsets, dashed: AETM with beta = 2, lambda = 0.5, T = 1).
    from matplotlib.lines import Line2D
    colb = {0.17: OKABE[1], 0.15: OKABE[5]}
    info = {r["b"]: r for r in out}

    # (a) ||y(t)|| on [0, 10]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for b in (0.17, 0.15):
        r_ = keep[("slow", b)]
        ax.semilogy(r_["t"], r_["norm"], "-", color=colb[b], lw=0.8)
        r_ = keep[("aetm", b)]
        ax.semilogy(r_["t"], r_["norm"], ls=(0, (4, 1.6)), color=colb[b], lw=1.3)
    ax.set_xlim(0, 10); ax.set_ylim(1e-28, 1e3)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-25, 1, 5)))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.text(9.85, 15, "fixed offsets: bounded, no decay", fontsize=7.8, color="0.2",
            ha="right", va="bottom")
    ax.text(6.9, 1e-8, "AETM (dashed)", fontsize=8.2, color="0.2", ha="left", va="bottom")
    handles = [Line2D([], [], color=colb[0.17], lw=1.6, label=r"$b=0.17$"),
               Line2D([], [], color=colb[0.15], lw=1.6, label=r"$b=0.15$"),
               Line2D([], [], color="k", lw=0.8, label=r"offsets $(0.3,0.7,0.9)$"),
               Line2D([], [], color="k", lw=1.3, ls=(0, (4, 1.6)), label=r"AETM ($\beta=2$)")]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5)
    ax.text(0.98, 0.80, r"$\alpha=0.95$", transform=ax.transAxes, ha="right",
            va="top", fontsize=9)
    save(fig, "fig_robust_a", figdir)

    # (b) late part of the runs continued to t = 60: zoom on [58.5, 60]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for b in (0.17, 0.15):
        r_ = keep[("long", b)]
        m = r_["t"] >= 58.5
        ax.plot(r_["t"][m], r_["norm"][m], "-", color=colb[b], lw=1.1, label=r"$b=%g$" % b)
        t_imp = [e["t"] for e in r_["events"] if 58.5 <= e["t"] < 60.0 - 1e-9]
        ax.plot(t_imp, [r_["norm"][np.searchsorted(r_["t"], t)] for t in t_imp], "o",
                ms=3.6, mfc=colb[b], mec="k", mew=0.4, ls="none", zorder=3)
        lo, hi = info[b]["norm_range_50_60"]
        for v in (lo, hi):
            ax.axhline(v, color=colb[b], ls=":", lw=0.8)
            ax.text(60.02, v, f"{v:.2f}", color=colb[b], fontsize=7.5, va="center",
                    ha="left", clip_on=False)
    # period of the orbit: two consecutive impulses, delta_1 = 0.3 apart
    t1, t2 = 59.4, 59.7
    ax.annotate("", xy=(t1, 5.75), xytext=(t2, 5.75),
                arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.8, shrinkA=0, shrinkB=0))
    ax.text((t1 + t2) / 2, 5.88, r"period $\delta_1=0.3$", fontsize=7.8, ha="center",
            va="bottom", color="0.2")
    ax.set_xlim(58.5, 60); ax.set_ylim(0, 7.9)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.plot([], [], "o", ms=3.6, mfc="0.6", mec="k", mew=0.4, ls="none",
            label="impulse (norm just before)")
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "fig_robust_b", figdir)


def exp_delay_order(res, figdir, tabdir, **_):
    """Table [tab:sweep] and Figure [fig:delay] (Section 4.6): delays
    tau in {0, 0.01, 0.03, 0.05} for the three orders on [0, 10]; panel (a)
    shows alpha = 0.95 on [0, 20] including tau = 0.055 > tau_c."""
    rows = []
    for a in ORDERS:
        for tau in (0.0, 0.01, 0.03, 0.05):
            run = simulate_aetm(a, Y0, tau=tau, t_end=10.0)
            rows.append(dict(alpha=a, tau=tau, n_imp=n_impulses(run["events"]),
                             mindwell=min(e["dwell"] for e in run["events"]),
                             t_eps=time_to_tolerance(run["t"], run["norm"]),
                             y_end=float(run["norm"][-1])))
    res["delay_sweep"] = rows
    write_rows(tabdir, "tab_sweep", [
        f"{r['alpha']:.2f} & {r['tau']:g} & {r['n_imp']} & {r['mindwell']:.3f} & "
        f"{'--' if r['t_eps'] is None else fmt(r['t_eps'])} & ${sci(r['y_end'])}$" for r in rows])
    # (a) effect of the delay, alpha = 0.95
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cols = ["k", OKABE[5], OKABE[3], OKABE[1], OKABE[6]]
    for tau, col in zip((0.0, 0.01, 0.03, 0.05, 0.055), cols):
        run = simulate_aetm(0.95, Y0, tau=tau, t_end=20.0)
        ax.semilogy(run["t"], run["norm"], color=col, lw=0.9, label=fr"$\tau={tau:g}$")
    ax.set_ylim(1e-18, 1e2); ax.set_xlim(0, 20)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.legend(loc="lower left", ncol=2, fontsize=7.5, title=r"$\alpha=0.95$", title_fontsize=8)
    save(fig, "fig4", figdir)
    # (b) effect of the order, tau = 0
    fig, ax = plt.subplots(figsize=FIGSIZE)
    runs = res.get("_runs_tau0") or {a: simulate_aetm(a, Y0) for a in ORDERS}
    for a, col in zip(ORDERS, [OKABE[6], OKABE[5], "k"]):
        r_ = runs[a]
        ax.semilogy(r_["t"], r_["norm"], color=col, lw=0.9,
                    label=fr"$\alpha={a:g}$ ({n_impulses(r_['events'])} impulses)")
    ax.set_ylim(1e-28, 1e2); ax.set_xlim(0, 10)
    ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|y(t)\|$")
    ax.legend(loc="lower left", fontsize=7.5, title=r"$\tau=0$", title_fontsize=8)
    save(fig, "fig5", figdir)


def exp_critical_delay(res, tabdir, **_):
    """Table [tab:taucrit]: sampled-and-delayed certificate of Corollary
    [cor:sampleddelay] versus the empirical critical delay tau_c.  tau_c is
    located by bisection on the grid tau in h N with the criterion
        max_{(50,60]} ||y|| < 1e-2  and  max_{(50,60]} ||y|| < max_{(40,50]} ||y||."""
    def converges(a, tau):
        run = simulate_aetm(a, Y0, tau=tau, t_end=60.0)
        t, n = run["t"], run["norm"]
        m1, m2 = n[(t > 40) & (t <= 50)].max(), n[t > 50].max()
        return bool(m2 < 1e-2 and m2 < m1)

    out = {}
    for a, (lo, hi) in zip(ORDERS, [(0.03, 0.045), (0.04, 0.055), (0.045, 0.06)]):
        assert converges(a, lo) and not converges(a, hi)
        while hi - lo > 1.5 * H:
            mid = round((lo + hi) / 2 / H) * H
            lo, hi = (mid, hi) if converges(a, mid) else (lo, mid)
        cert = best_delay_certificate(a, Y0N)
        out[a] = dict(tau_c=(lo, hi), cert=cert)
    res["critical_delay"] = out
    write_rows(tabdir, "tab_taucrit", [
        f"{a:.2f} & {o['cert']['r']:.2f} & {o['cert']['L']:.2f} & ${sci(o['cert']['tau_max_h'], 2)}$ & "
        f"$[{o['tau_c'][0]:.3f},\\,{o['tau_c'][1]:.3f})$" for a, o in out.items()])


def exp_second_equilibrium(res, figdir, tabdir, **_):
    """Table [tab:eplus] and Figure [fig:eplus] (Section 4.7): stabilization of
    E_+ with beta = 2, lambda = 0.8, eta = 0.25 and T in {1, 4}, on [0, 30]."""
    f, J = rhs_eplus()
    _, ep = equilibria()
    z0 = X0 - ep
    eig = np.linalg.eigvals(J)
    alpha_c = float(2 / pi * abs(np.angle(eig[np.argmax(eig.imag)])))
    info = dict(E_plus=ep.tolist(), eigenvalues=[complex(e) for e in eig],
                alpha_c=alpha_c, normJ=float(np.linalg.norm(J, 2)),
                z0_norm=float(np.linalg.norm(z0)), runs=[])
    rows = []
    for a in ORDERS:
        cert = smallest_certifying_radius(a, np.linalg.norm(z0), np.arange(2.0, 8.0, 0.05),
                                          lam=0.8, norm_jac=info["normJ"])
        for T in (1.0, 4.0):
            run = simulate_aetm(a, z0, lam=0.8, T=T, t_end=30.0, rhs=f)
            br = count_branches(run["events"])
            row = dict(alpha=a, T=T, **br, n_imp=br["A"] + br["W"],
                       effort=sum(e["effort"] for e in run["events"]),
                       z_end=float(run["norm"][-1]),
                       sequence="".join(e["typ"] for e in run["events"]),
                       cert=dict(r=cert["r"], radius=cert["radius"], mu_h=cert["mu_h"]))
            rows.append(row)
            if T == 4.0 and a in (0.95, 0.8):
                fig, ax = plt.subplots(figsize=FIGSIZE)
                shade_band(ax, run, BETA, 0.8)
                ax.semilogy(run["t"], run["norm"], color="k", lw=0.9, label=r"$\|z(t)\|$")
                mark_events(ax, run["events"])
                ax.set_xlim(0, 30)
                ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$\|z(t)\|$")
                ax.legend(loc="lower left", fontsize=7.5)
                ax.text(0.98, 0.97, fr"$\alpha={a:g}$, $T=4$", transform=ax.transAxes,
                        ha="right", va="top", fontsize=9)
                save(fig, "fig6a" if a == 0.95 else "fig6b", figdir)
    info["runs"] = rows
    res["second_equilibrium"] = info
    write_rows(tabdir, "tab_eplus", [
        f"{r['alpha']:.2f} & {r['T']:g} & {r['A']} & {r['D']} & {r['W']} & {r['n_imp']} & "
        f"{'0' if r['effort'] == 0 else '%.2f' % r['effort']} & ${sci(r['z_end'])}$" for r in rows])


# =============================================================================
# 9. Output helpers and driver
# =============================================================================

def write_rows(tabdir, name, rows):
    """Write the body rows of a manuscript table to tables/<name>.tex."""
    with open(os.path.join(tabdir, name + ".tex"), "w") as fh:
        fh.write("% generated by aetm_fractional_numerics.py\n")
        fh.write("\\\\\n".join(rows) + "\\\\\n")


EXPERIMENTS = {
    "constants": exp_constants,
    "free": exp_free_motion,
    "certified": exp_certified,
    "stepsize": exp_step_size,
    "montecarlo": exp_monte_carlo,
    "alarm": exp_alarm_factor,
    "comparison": exp_comparison,
    "robustness": exp_robustness,
    "delay": exp_delay_order,
    "critical": exp_critical_delay,
    "eplus": exp_second_equilibrium,
}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, complex):
        return [o.real, o.imag]
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--quick", action="store_true", help="30 Monte Carlo samples instead of 300")
    p.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="run selected experiments")
    p.add_argument("--out", default=".", help="output directory")
    args = p.parse_args()
    figdir = os.path.join(args.out, "figures"); tabdir = os.path.join(args.out, "tables")
    os.makedirs(figdir, exist_ok=True); os.makedirs(tabdir, exist_ok=True)
    setup_style()
    res = {}
    names = args.only or list(EXPERIMENTS)
    if any(n in names for n in ("comparison", "delay")) and "certified" not in names:
        names = ["certified"] + names          # provides the tau = 0 runs
    for name in names:
        t0 = time.time()
        EXPERIMENTS[name](res, figdir=figdir, tabdir=tabdir, quick=args.quick)
        print(f"{name:12s} done in {time.time() - t0:6.1f} s")
    res.pop("_runs_tau0", None)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=_jsonable)
    print("figures ->", figdir, "| tables ->", tabdir, "| results.json written")


if __name__ == "__main__":
    main()
