"""
pths_predict.py
===============
Quantitative prediction toolkit for the Pitt-Hopkins syndrome (PTHS)
treatment window, implementing the model framework in:

    Odibo, A. "Why The Pitt-Hopkins Treatment Window Is A Biomaterials
    Problem." (Review)

Modules
-------
1. autoregulation   : TCF4 dose control under microE5 negative feedback (Eq. 1-3)
2. transport        : enzyme diffusion, penetration depth, Thiele coverage (Eq. 4-7)
3. window           : PNN/myelin-gated plasticity and predicted rescue vs. age
4. overlap          : ordering constraint as a benefit functional (Eq. 8-9)
5. motif            : E-box information content and chance occurrence (Eq. 10-11)
6. power            : sample size for the gate-1 PNN staining experiment (Eq. 13)
7. pulse            : incoherent feedforward enzyme pulse (Eq. 12)

All parameter defaults are the order-of-magnitude values tabulated in the
review (Table 5) and are ILLUSTRATIVE. Every one is exposed as a keyword
argument so that a measured value can replace an assumption.

Usage
-----
    python pths_predict.py              # runs the full demonstration + figures
    from pths_predict import WindowModel, rescue_curve

Requires: numpy, scipy, matplotlib
Author:   generated for A. Odibo
License:  MIT
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field, asdict
from scipy.optimize import brentq, least_squares
from scipy.integrate import quad
from scipy.stats import norm

__all__ = [
    "AutoregulationModel", "TransportModel", "WindowModel",
    "rescue_curve", "overlap_benefit", "optimal_offset",
    "motif_expected_occurrences", "sample_size_per_group",
    "ifn_pulse",
]

# =====================================================================
# 1. DOSE CONTROL UNDER AUTOREGULATION  (Eq. 1-3)
# =====================================================================


@dataclass
class AutoregulationModel:
    """TCF4 steady state and dose-sensitivity under microE5 autorepression.

        dT/dt = alpha * K^n / (K^n + T^n) + v - delta * T          (Eq. 1)

    Parameters
    ----------
    alpha : maximum endogenous synthesis rate (a.u. / day)
    K     : feedback half-point (same units as T)
    n     : Hill coefficient of autorepression  [UNKNOWN - scan 0..4]
    delta : first-order clearance rate (1 / day)
    """

    alpha: float = 1.0
    K: float = 1.0
    n: float = 2.0
    delta: float = 1.0

    # ---- steady state -------------------------------------------------
    def _f(self, T: float, v: float) -> float:
        return self.alpha * self.K ** self.n / (self.K ** self.n + T ** self.n) \
            + v - self.delta * T

    def steady_state(self, v: float) -> float:
        """Positive root T* of Eq. 2. Monotone decreasing in T, so bracketed."""
        hi = (self.alpha + v) / self.delta * 1.000001 + 1e-12
        return brentq(self._f, 0.0, hi, args=(v,), xtol=1e-14, rtol=1e-12)

    # ---- sensitivity --------------------------------------------------
    def log_gain(self, v: float) -> float:
        """S = d ln T* / d ln v   (Eq. 3). Fraction of fractional dose
        variability transmitted to protein level."""
        T = self.steady_state(v)
        Kn, Tn = self.K ** self.n, T ** self.n
        dsyn_dT = self.alpha * self.n * Kn * T ** (self.n - 1) / (Kn + Tn) ** 2
        return v / (T * (self.delta + dsyn_dT))

    def symmetric_gain(self) -> float:
        """Analytic gain at the symmetric operating point T* = K and
        v = alpha/2:   S = 2 / (4 + n)."""
        return 2.0 / (4.0 + self.n)

    def symmetric_dose(self) -> float:
        """v that places the system at T* = K (construct supplies half)."""
        return self.delta * self.K - self.alpha / 2.0


# =====================================================================
# 2. ENZYME TRANSPORT AND DIGESTIBLE VOLUME  (Eq. 4-7)
# =====================================================================


@dataclass
class TransportModel:
    """Diffusion-reaction transport of a locally released matrix enzyme.

        dC/dt = D_eff * lap(C) - k*C + S(t)                        (Eq. 4)
        D_eff = D_free / lambda_t^2                                (Eq. 5)
        lambda_pen = sqrt(D_eff / k)                               (Eq. 6)
        C(0)/C(R) = phi / sinh(phi),  phi = R / lambda_pen         (Eq. 7)

    Defaults: 110 kDa globular protein in brain extracellular space.
    """

    D_free_cm2_s: float = 5e-7     # free diffusivity, cm^2/s
    lambda_t: float = 1.6          # tortuosity of brain ECS
    half_life_h: float = 72.0      # enzyme inactivation + uptake half-life

    @property
    def D_eff_cm2_s(self) -> float:
        return self.D_free_cm2_s / self.lambda_t ** 2

    @property
    def k_per_s(self) -> float:
        return np.log(2.0) / (self.half_life_h * 3600.0)

    @property
    def penetration_mm(self) -> float:
        """Characteristic penetration depth lambda_pen, in mm."""
        return np.sqrt(self.D_eff_cm2_s / self.k_per_s) * 10.0  # cm -> mm

    def thiele(self, radius_mm: float) -> float:
        return radius_mm / self.penetration_mm

    def centre_fraction(self, radius_mm: float) -> float:
        """Concentration at the centre of a spherical target relative to
        its surface (Eq. 7). Returns 1.0 in the phi -> 0 limit."""
        phi = self.thiele(radius_mm)
        if phi < 1e-8:
            return 1.0
        return float(phi / np.sinh(phi))

    def max_radius_for_coverage(self, frac: float = 0.8,
                                hi_mm: float = 500.0) -> float:
        """Largest spherical target radius whose centre retains `frac` of
        surface concentration."""
        g = lambda R: self.centre_fraction(R) - frac
        if g(hi_mm) > 0:
            return hi_mm
        return brentq(g, 1e-6, hi_mm)

    @staticmethod
    def depot_release(t_days: np.ndarray, M0: float = 1.0,
                      tau_r_days: float = 14.0) -> np.ndarray:
        """First-order release from a degrading depot:
        S(t) = (M0 / tau_r) * exp(-t / tau_r)."""
        t = np.asarray(t_days, dtype=float)
        return np.where(t >= 0, (M0 / tau_r_days) * np.exp(-t / tau_r_days), 0.0)


# =====================================================================
# 3. THE WINDOW MODEL: MATRIX-GATED PLASTICITY AND PREDICTED RESCUE
# =====================================================================


@dataclass
class WindowModel:
    """Predicts plastic capacity P(t) and TCF4-rescue efficacy R(a).

    Plastic capacity is the product of two brakes, following Hensch (2005):

        PNN(t)    = 1 / (1 + exp(-k_pnn * (t - t50)))      perineuronal nets
        myelin(t) = 1 / (1 + (t / t_myelin)^n_myelin)      myelination brake
        P(t)      = (1 - PNN(t)) * myelin(t)

    Predicted benefit of restoring TCF4 at postnatal age `a` depends on
    plastic capacity integrated over the treatment horizon H, not on its
    instantaneous value at the moment of dosing, because reorganisation
    takes weeks:

        P_eff(a) = (1/H) * int_a^{a+H} P(t) dt
        R(a)     = R_max * P_eff(a)^gamma

    gamma > 1 encodes that reorganisation needs margin, not merely a
    non-zero amount of residual plasticity.

    SCOPE: postnatal reversal only. Embryonic pan-cellular reinstatement
    *prevents* rather than reverses the phenotype and is not described by
    this expression; it is reported separately as `R_max`.

    Genotype shift
    --------------
    `delta_t50_days` shifts net closure in the Tcf4-haploinsufficient
    animal. This is the unmeasured quantity the review identifies as
    gate 1. Negative = premature consolidation (narrower window);
    positive = delayed consolidation (wider window).
    """

    t50: float = 18.0            # day of half-maximal PNN density (WT)
    k_pnn: float = 0.25          # steepness of net deposition, 1/day
    t_myelin: float = 45.0       # myelin brake half-point, days
    n_myelin: float = 3.0        # myelin brake Hill coefficient
    gamma: float = 1.0           # plasticity -> benefit exponent
    R_max: float = 0.95          # ceiling (embryonic prevention)
    delta_t50_days: float = 0.0  # genotype shift in net closure
    horizon_days: float = 28.0   # treatment horizon H for P_eff

    # ---- state variables ----------------------------------------------
    def pnn(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return 1.0 / (1.0 + np.exp(-self.k_pnn * (t - (self.t50 + self.delta_t50_days))))

    def myelin_brake(self, t: np.ndarray | float) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=float), 0.0, None)
        return 1.0 / (1.0 + (t / self.t_myelin) ** self.n_myelin)

    def plasticity(self, t: np.ndarray | float,
                   enzyme: "EnzymeSchedule | None" = None) -> np.ndarray:
        """Fraction of plastic capacity available at age t. If an enzyme
        schedule is supplied, nets are digested accordingly."""
        pnn = self.pnn(t)
        if enzyme is not None:
            pnn = pnn * (1.0 - enzyme.digestion(t))
        return (1.0 - pnn) * self.myelin_brake(t)

    # ---- prediction ----------------------------------------------------
    def effective_plasticity(self, age_days: np.ndarray | float,
                             enzyme: "EnzymeSchedule | None" = None,
                             n_quad: int = 129) -> np.ndarray:
        """Mean plastic capacity over the treatment horizon starting at
        `age_days`. This is what a therapy can actually use."""
        a = np.atleast_1d(np.asarray(age_days, dtype=float))
        u = np.linspace(0.0, self.horizon_days, n_quad)
        grid = a[:, None] + u[None, :]                 # (n_ages, n_quad)
        P = self.plasticity(grid, enzyme=enzyme)
        out = np.trapezoid(P, u, axis=1) / self.horizon_days
        return out if np.ndim(age_days) else out[0]

    def rescue(self, age_days: np.ndarray | float,
               enzyme: "EnzymeSchedule | None" = None) -> np.ndarray:
        """Predicted fraction of phenotype corrected by TCF4 restoration
        initiated at `age_days`."""
        P = self.effective_plasticity(age_days, enzyme=enzyme)
        return self.R_max * np.clip(P, 0.0, 1.0) ** self.gamma

    def treatable_window(self, threshold: float = 0.5,
                         enzyme: "EnzymeSchedule | None" = None,
                         t_max: float = 400.0) -> tuple[float, float]:
        """Age interval (days) over which predicted rescue >= threshold."""
        t = np.linspace(0.0, t_max, 20001)
        ok = self.rescue(t, enzyme=enzyme) >= threshold
        if not ok.any():
            return (np.nan, np.nan)
        return (float(t[ok][0]), float(t[ok][-1]))

    # ---- calibration ----------------------------------------------------
    def calibrate(self, anchors: dict[float, float],
                  fit: tuple[str, ...] = ("k_pnn", "gamma", "R_max"),
                  verbose: bool = True) -> "WindowModel":
        """Least-squares fit of selected parameters to {age_days: rescue}
        anchors taken from the reinstatement literature.

        Returns self (fitted in place) and reports residuals, so that a
        poor fit is visible rather than hidden.
        """
        ages = np.array(sorted(anchors), dtype=float)
        obs = np.array([anchors[a] for a in ages], dtype=float)
        bounds_lo = {"t50": 1.0, "k_pnn": 0.02, "gamma": 0.2,
                     "t_myelin": 5.0, "n_myelin": 0.5, "R_max": 0.1}
        bounds_hi = {"t50": 200.0, "k_pnn": 3.0, "gamma": 8.0,
                     "t_myelin": 400.0, "n_myelin": 8.0, "R_max": 1.0}
        x0 = [getattr(self, p) for p in fit]
        lo = [bounds_lo[p] for p in fit]
        hi = [bounds_hi[p] for p in fit]

        def resid(x):
            for p, v in zip(fit, x):
                setattr(self, p, float(v))
            return self.rescue(ages) - obs

        sol = least_squares(resid, x0, bounds=(lo, hi))
        for p, v in zip(fit, sol.x):
            setattr(self, p, float(v))
        if verbose:
            print("  calibrated:", {p: round(getattr(self, p), 4) for p in fit})
            for a, o, pr in zip(ages, obs, self.rescue(ages)):
                print(f"    age {a:6.1f} d  observed {o:5.2f}  predicted {pr:5.2f}"
                      f"  resid {pr - o:+5.2f}")
            print(f"    RMSE = {np.sqrt(np.mean(sol.fun ** 2)):.4f}")
        return self

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnzymeSchedule:
    """Transient PNN digestion from a locally released matrix enzyme.

    Digestion fraction rises with enzyme exposure and decays as nets are
    reconstituted with time constant tau_P (Table 5, illustrative 14 d).

        d(t) = E_max * coverage * (1 - exp(-(t - t0)/tau_on)) * exp(-(t - t0)/tau_P)
               normalised so that max_t d(t) = E_max * coverage
    """

    t_start_days: float = 14.0   # age at which enzyme is delivered
    E_max: float = 0.9           # maximum achievable digestion fraction
    tau_on_days: float = 2.0     # onset (release + digestion) time constant
    tau_P_days: float = 14.0     # decay of reopened state (net reconstitution)
    coverage: float = 1.0        # spatial coverage from TransportModel

    def digestion(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        dt = t - self.t_start_days
        raw = np.where(dt >= 0,
                       (1.0 - np.exp(-np.clip(dt, 0, None) / self.tau_on_days))
                       * np.exp(-np.clip(dt, 0, None) / self.tau_P_days),
                       0.0)
        # normalise peak to 1 so E_max is interpretable
        r = self.tau_P_days / self.tau_on_days
        t_pk = self.tau_on_days * np.log1p(r) if r > 0 else 0.0
        pk = (1.0 - np.exp(-t_pk / self.tau_on_days)) * np.exp(-t_pk / self.tau_P_days)
        return self.E_max * self.coverage * raw / max(pk, 1e-12)

    def link_transport(self, transport: TransportModel, radius_mm: float) -> "EnzymeSchedule":
        """Set spatial coverage from the Thiele-modulus solution."""
        self.coverage = transport.centre_fraction(radius_mm)
        return self


def rescue_curve(model: WindowModel, ages: np.ndarray,
                 enzyme: EnzymeSchedule | None = None) -> np.ndarray:
    return model.rescue(ages, enzyme=enzyme)


# =====================================================================
# 4. THE ORDERING CONSTRAINT AS AN OVERLAP INTEGRAL  (Eq. 8-9)
# =====================================================================


def overlap_benefit(delta_days: float, tau_P: float = 14.0,
                    tau_C: float = 7.0, horizon_days: float = 60.0) -> float:
    """Benefit functional B = int_0^T P(t) C(t) dt   (Eq. 8).

        P(t) = exp(-t / tau_P)                      plastic capacity
        C(t) = 1 - exp(-(t - delta) / tau_C), t>=delta   TCF4 correction

    `delta_days` is the offset of TCF4 restoration relative to enzyme
    action at t = 0. Negative delta = restoration BEFORE the enzyme.
    """
    def integrand(t):
        P = np.exp(-t / tau_P)
        C = 1.0 - np.exp(-(t - delta_days) / tau_C) if t >= delta_days else 0.0
        return P * C
    lo = max(0.0, delta_days)
    if lo >= horizon_days:
        return 0.0
    val, _ = quad(integrand, lo, horizon_days, limit=200)
    return float(val)


def optimal_offset(tau_P: float = 14.0, tau_C: float = 7.0,
                   horizon_days: float = 60.0,
                   search_days: tuple[float, float] = (-14.0, 14.0)
                   ) -> tuple[float, float]:
    """Offset maximising B over the scanned range, and its value.

    NOTE: B increases monotonically as restoration moves earlier (C -> 1
    before the enzyme acts), so the lower bound is a scanning convention,
    not an interior optimum. The default range reproduces the four-week
    spread tabulated in the review. Widen it only with a model of the
    cost of restoring TCF4 long before reopening.
    """
    grid = np.linspace(*search_days, 1801)
    vals = np.array([overlap_benefit(d, tau_P, tau_C, horizon_days) for d in grid])
    i = int(np.argmax(vals))
    return float(grid[i]), float(vals[i])


# =====================================================================
# 5. MOTIF INFORMATION CONTENT  (Eq. 10-11)
# =====================================================================

_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}


def motif_information_bits(consensus: str) -> float:
    """Information content I = sum_i (2 - H_i) for an IUPAC consensus,
    assuming uniform probability over the permitted bases (Eq. 10)."""
    bits = 0.0
    for ch in consensus.upper():
        allowed = _IUPAC[ch]
        H = np.log2(len(allowed))          # uniform over allowed bases
        bits += 2.0 - H
    return float(bits)


def motif_expected_occurrences(consensus: str, genome_bp: float = 3.1e9
                               ) -> tuple[float, float]:
    """Expected chance occurrences on both strands, E = 2L * 2^-I (Eq. 11).
    Returns (information_bits, expected_count)."""
    I = motif_information_bits(consensus)
    return I, float(2.0 * genome_bp * 2.0 ** (-I))


# =====================================================================
# 6. POWER FOR THE GATE-1 EXPERIMENT  (Eq. 13)
# =====================================================================


def sample_size_per_group(effect_fraction: float, cv: float = 0.20,
                          alpha: float = 0.05, power: float = 0.80) -> float:
    """N per group for a two-sided two-sample comparison of PNN density.

        N = 2 (z_{alpha/2} + z_beta)^2 sigma^2 / delta^2          (Eq. 13)

    `effect_fraction` and `cv` are both expressed relative to the control
    mean, so the mean cancels and only their ratio matters.
    """
    za = norm.ppf(1.0 - alpha / 2.0)
    zb = norm.ppf(power)
    return float(2.0 * (za + zb) ** 2 * cv ** 2 / effect_fraction ** 2)


# =====================================================================
# 7. INCOHERENT FEEDFORWARD ENZYME PULSE  (Eq. 12)
# =====================================================================


def ifn_pulse(t_days: np.ndarray, beta_E: float = 1.0, beta_R: float = 1.0,
              K_R: float = 0.2, m: float = 2.0,
              delta_E: float = 0.5, delta_R: float = 0.1
              ) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the two-species incoherent feedforward motif (Eq. 12):

        dE/dt = beta_E * K_R^m / (K_R^m + R^m) - delta_E * E
        dR/dt = beta_R - delta_R * R

    R has the closed form R(t) = (beta_R/delta_R)(1 - exp(-delta_R t)),
    so only E is integrated numerically. Returns (E, R).
    """
    from scipy.integrate import solve_ivp
    t = np.asarray(t_days, dtype=float)
    R_of = lambda tt: (beta_R / delta_R) * (1.0 - np.exp(-delta_R * tt))

    def rhs(tt, y):
        R = R_of(tt)
        return [beta_E * K_R ** m / (K_R ** m + R ** m) - delta_E * y[0]]

    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), [0.0],
                    t_eval=t, rtol=1e-8, atol=1e-10)
    return sol.y[0], R_of(t)


def pulse_width(t_days: np.ndarray, E: np.ndarray, frac: float = 0.5) -> float:
    """Full width of the enzyme pulse at `frac` of its peak, in days."""
    if E.max() <= 0:
        return 0.0
    above = E >= frac * E.max()
    if not above.any():
        return 0.0
    return float(t_days[above][-1] - t_days[above][0])


# =====================================================================
# DEMONSTRATION
# =====================================================================


def _demo() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("PITT-HOPKINS TREATMENT WINDOW - PREDICTION TOOLKIT")
    print("=" * 70)

    # ---- 1. dose control ------------------------------------------------
    print("\n[1] TCF4 dose control under autoregulation (Eq. 1-3)")
    print("    Hill n   S = dlnT*/dlnv   interpretation")
    for n in (0, 1, 2, 3, 4):
        m = AutoregulationModel(n=n)
        print(f"    {n:^6d}   {m.symmetric_gain():.3f}            "
              f"{m.symmetric_gain()*100:4.1f}% of dose variation transmitted")
    print("    -> compression saturates; more binding sites cannot rescue")
    print("       an irreversible dose. Argues for redosable delivery.")

    # ---- 2. transport ---------------------------------------------------
    print("\n[2] Enzyme transport and digestible volume (Eq. 4-7)")
    print("    half-life   lambda_pen   centre/surface at R = 1 / 3 / 5 mm")
    for hl in (6, 24, 72, 168):
        tm = TransportModel(half_life_h=hl)
        f = [tm.centre_fraction(R) for R in (1, 3, 5)]
        print(f"    {hl:5.0f} h     {tm.penetration_mm:5.2f} mm     "
              f"{f[0]:.2f} / {f[1]:.2f} / {f[2]:.2f}")
    tm72 = TransportModel(half_life_h=72)
    print(f"    -> at t1/2 = 72 h the 80%-coverage radius is "
          f"{tm72.max_radius_for_coverage(0.8):.2f} mm; human cortical")
    print("       targets exceed this, so multiple depots or an engineered")
    print("       half-life beyond one week are required.")

    # ---- 3. window ------------------------------------------------------
    print("\n[3] Window model: calibration to the reinstatement series")
    anchors = {1.0: 0.70, 21.0: 0.10, 30.0: 0.05}   # postnatal, juvenile
    wt = WindowModel().calibrate(anchors)
    print(f"    WT treatable window (rescue >= 0.5): "
          f"{wt.treatable_window(0.5)[0]:.1f} - {wt.treatable_window(0.5)[1]:.1f} d")

    print("\n    Genotype scenarios (gate 1 is the unmeasured quantity):")
    for label, shift in (("premature consolidation", -5.0),
                         ("unchanged", 0.0),
                         ("delayed consolidation", +5.0)):
        m = WindowModel(**{**wt.as_dict(), "delta_t50_days": shift})
        lo, hi = m.treatable_window(0.5)
        print(f"      {label:26s} dt50 = {shift:+5.1f} d  ->  window ends "
              f"{hi:5.1f} d   rescue at P21 = {float(m.rescue(21.0)):.3f}")

    print("\n    Matrix-directed reopening (enzyme co-delivered with TCF4):")
    enz = EnzymeSchedule(t_start_days=21.0, E_max=0.9).link_transport(tm72, 3.0)
    print(f"      spatial coverage (R = 3 mm)        = {enz.coverage:.2f}")
    print("      age    rescue TCF4 alone   rescue TCF4 + enzyme   fold gain")
    for age in (21.0, 30.0, 60.0, 120.0):
        e = EnzymeSchedule(t_start_days=age, E_max=0.9).link_transport(tm72, 3.0)
        r0, r1 = float(wt.rescue(age)), float(wt.rescue(age, e))
        gain = f"{r1/r0:5.1f}x" if r0 > 1e-3 else " >1000x"
        print(f"      {age:5.0f} d        {r0:6.3f}              {r1:6.3f}"
              f"            {gain}")

    # ---- 4. ordering ----------------------------------------------------
    print("\n[4] Ordering constraint as an overlap integral (Eq. 8-9)")
    d_opt, b_opt = optimal_offset()
    print(f"    optimal offset = {d_opt:+.1f} d (TCF4 relative to enzyme), B = {b_opt:.2f}")
    print("    offset   B      % of maximum")
    for d in (-14, -7, 0, 7, 14):
        b = overlap_benefit(float(d))
        print(f"    {d:+5d} d  {b:5.2f}   {100*b/b_opt:5.1f}%")
    print("    -> a four-week spread in ordering changes benefit ~4-fold,")
    print("       which exceeds most reported PTHS rescue effect sizes.")

    # ---- 5. motif -------------------------------------------------------
    print("\n[5] E-box information content (Eq. 10-11)")
    for motif in ("CAGCTG", "CAKCTG", "CANNTG"):
        I, E = motif_expected_occurrences(motif)
        print(f"    {motif}:  I = {I:5.2f} bits   expected occurrences = {E:,.0f}")
    print("    -> occupancy cannot be predicted from sequence; target sets")
    print("       require accessibility/occupancy data in the right cell type.")

    # ---- 6. power -------------------------------------------------------
    print("\n[6] Sample size for gate 1, PNN density (Eq. 13), CV = 20%")
    for eff in (0.15, 0.20, 0.25, 0.30):
        print(f"    detect {eff*100:4.0f}% difference  ->  "
              f"N = {np.ceil(sample_size_per_group(eff)):3.0f} per group")

    # ---- 7. pulse -------------------------------------------------------
    print("\n[7] Incoherent feedforward enzyme pulse (Eq. 12)")
    tp = np.linspace(0, 120, 2401)
    for beta_R in (0.5, 1.0, 2.0):
        E, _ = ifn_pulse(tp, beta_R=beta_R)
        print(f"    beta_R = {beta_R:4.1f}  ->  peak E = {E.max():.3f} at "
              f"t = {tp[int(np.argmax(E))]:5.1f} d, FWHM = "
              f"{pulse_width(tp, E):5.1f} d")

    # ---- figures ---------------------------------------------------------
    t = np.linspace(0, 70, 1400)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    a = ax[0, 0]
    a.plot(t, wt.pnn(t), label="PNN density")
    a.plot(t, wt.myelin_brake(t), label="myelin brake")
    a.plot(t, wt.plasticity(t), lw=2.5, color="k", label="plastic capacity P(t)")
    a.set_xlabel("postnatal day"); a.set_ylabel("fraction")
    a.set_title("Matrix-gated plasticity"); a.legend(frameon=False, fontsize=8)

    a = ax[0, 1]
    a.plot(t, wt.rescue(t), lw=2, label="TCF4 alone")
    a.plot(t, wt.rescue(t, enz), lw=2, ls="--", label="TCF4 + enzyme at P21")
    a.scatter(list(anchors), list(anchors.values()), zorder=5, color="crimson",
              label="reinstatement anchors")
    a.axhline(0.5, color="grey", lw=0.8, ls=":")
    a.set_xlabel("age at TCF4 restoration (postnatal day)")
    a.set_ylabel("predicted fraction corrected")
    a.set_title("Predicted rescue vs. age"); a.legend(frameon=False, fontsize=8)

    a = ax[1, 0]
    offs = np.linspace(-40, 25, 261)
    a.plot(offs, [overlap_benefit(float(d)) for d in offs], lw=2)
    a.axvline(d_opt, color="crimson", ls="--", lw=1,
              label=f"optimum {d_opt:+.0f} d")
    a.axvline(0, color="grey", lw=0.8, ls=":")
    a.set_xlabel("TCF4 restoration offset relative to enzyme (d)")
    a.set_ylabel("benefit B"); a.set_title("Ordering constraint (Eq. 8)")
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 1]
    radii = np.linspace(0.1, 12, 300)
    for hl in (6, 24, 72, 168):
        tmx = TransportModel(half_life_h=hl)
        a.plot(radii, [tmx.centre_fraction(R) for R in radii],
               label=f"t1/2 = {hl} h")
    a.axhline(0.8, color="grey", lw=0.8, ls=":")
    a.set_xlabel("target radius (mm)"); a.set_ylabel("centre / surface conc.")
    a.set_title("Digestible volume (Eq. 7)"); a.legend(frameon=False, fontsize=8)

    for row in ax:
        for a_ in row:
            a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("pths_window_prediction.png", dpi=200)
    print("\nFigure written: pths_window_prediction.png")
    print("=" * 70)


if __name__ == "__main__":
    _demo()
