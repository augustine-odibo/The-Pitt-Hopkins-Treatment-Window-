// =====================================================================
// pths_predict.sce
// Quantitative prediction toolkit for the Pitt-Hopkins syndrome (PTHS)
// treatment window.                                      SCILAB VERSION
//
// Implements the model framework in:
//   Odibo, A. "Why The Pitt-Hopkins Treatment Window Is A Biomaterials
//   Problem." (Review)
//
// Modules
//   1 autoregulation : TCF4 dose control under microE5 feedback (Eq. 1-3)
//   2 transport      : enzyme diffusion, penetration, coverage   (Eq. 4-7)
//   3 window         : PNN/myelin-gated plasticity, rescue vs age
//   4 overlap        : ordering constraint as benefit functional (Eq. 8-9)
//   5 motif          : E-box information content               (Eq. 10-11)
//   6 power          : sample size for the gate-1 experiment      (Eq. 13)
//   7 pulse          : incoherent feedforward enzyme pulse        (Eq. 12)
//
// All defaults are the ORDER-OF-MAGNITUDE values of review Table 5 and
// are ILLUSTRATIVE. Every one is a struct field so a measured value can
// replace an assumption.
//
// SELF-CONTAINED: uses no Scilab module beyond the core. Root finding,
// quadrature and ODE integration are written out here (bisection,
// composite Simpson, RK4 with substepping) rather than taken from a
// toolbox, so behaviour does not vary between Scilab installations.
//
// Usage (from the Scilab console or shell):
//   exec('pths_predict.sce', -1);
//   scilab-cli -f pths_predict.sce
//
// Author:  generated for A. Odibo
// License: MIT
// =====================================================================

// ---------------------------------------------------------------------
// 0. GENERIC NUMERICAL HELPERS (replace fzero / integral / ode45)
// ---------------------------------------------------------------------

function r = bisect(f, lo, hi, varargin)
    // Bisection on a sign-changing bracket. Deterministic, no toolbox.
    // Extra arguments are forwarded to f.
    flo = f(lo, varargin(:));
    for i = 1:200
        mid = 0.5 * (lo + hi);
        if (f(mid, varargin(:)) > 0) == (flo > 0) then
            lo = mid;
        else
            hi = mid;
        end
    end
    r = 0.5 * (lo + hi);
endfunction

function s = simpson(f, a, b, n, varargin)
    // Composite Simpson's rule. n is forced odd.
    if modulo(n, 2) == 0 then n = n + 1; end
    x = linspace(a, b, n);
    h = (b - a) / (n - 1);
    y = zeros(1, n);
    for i = 1:n
        y(i) = f(x(i), varargin(:));
    end
    s = h / 3 * (y(1) + y($) + 4 * sum(y(2:2:$-1)) + 2 * sum(y(3:2:$-2)));
endfunction

function y = rk4(f, t, y0, nsub, varargin)
    // Fixed-step RK4 with nsub substeps between successive output times.
    // Substepping keeps the error below ~1e-8 across the sharp initial
    // transient of the feedforward pulse.
    n = size(t, '*');
    y = zeros(1, n);
    y(1) = y0;
    for i = 1:n-1
        h = (t(i+1) - t(i)) / nsub;
        yi = y(i); ti = t(i);
        for s = 1:nsub
            k1 = f(ti,         yi,            varargin(:));
            k2 = f(ti + h/2,   yi + h/2 * k1, varargin(:));
            k3 = f(ti + h/2,   yi + h/2 * k2, varargin(:));
            k4 = f(ti + h,     yi + h   * k3, varargin(:));
            yi = yi + h/6 * (k1 + 2*k2 + 2*k3 + k4);
            ti = ti + h;
        end
        y(i+1) = yi;
    end
endfunction

function z = norminv_local(p)
    // Standard normal quantile by bisection on erf (core Scilab).
    lo = -40; hi = 40;
    for i = 1:300
        mid = 0.5 * (lo + hi);
        if 0.5 * (1 + erf(mid / sqrt(2))) < p then lo = mid; else hi = mid; end
    end
    z = 0.5 * (lo + hi);
endfunction

// =====================================================================
// 1. AUTOREGULATION  (Eq. 1-3)
// =====================================================================

function p = autoreg_params()
    p = struct('alpha', 1.0, ..  // max endogenous synthesis rate
               'K',     1.0, ..  // feedback half-point
               'n',     2.0, ..  // Hill coefficient [UNKNOWN - scan 0..4]
               'delta', 1.0);    // first-order clearance rate
endfunction

function r = autoreg_residual(T, p, v)
    r = p.alpha * p.K^p.n / (p.K^p.n + T^p.n) + v - p.delta * T;
endfunction

function T = autoreg_steady_state(v, p)
    // Positive root of Eq. 2. The residual decreases monotonically in T,
    // so [0, (alpha+v)/delta] is guaranteed to bracket the root.
    hi = (p.alpha + v) / p.delta * 1.000001 + 1e-12;
    T  = bisect(autoreg_residual, 0, hi, p, v);
endfunction

function S = autoreg_log_gain(v, p)
    // S = d ln T* / d ln v   (Eq. 3)
    T       = autoreg_steady_state(v, p);
    Kn      = p.K^p.n;  Tn = T^p.n;
    dsyn_dT = p.alpha * p.n * Kn * T^(p.n - 1) / (Kn + Tn)^2;
    S       = v / (T * (p.delta + dsyn_dT));
endfunction

// =====================================================================
// 2. TRANSPORT  (Eq. 4-7)
// =====================================================================

function p = transport_params()
    p = struct('D_free_cm2_s', 5e-7, ..  // 110 kDa globular protein
               'lambda_t',     1.6,  ..  // tortuosity of brain ECS
               'half_life_h',  72.0);    // inactivation + uptake half-life
endfunction

function D = transport_D_eff(p)                     // Eq. 5
    D = p.D_free_cm2_s / p.lambda_t^2;
endfunction

function k = transport_k(p)
    k = log(2) / (p.half_life_h * 3600);
endfunction

function lp = transport_penetration_mm(p)           // Eq. 6
    lp = sqrt(transport_D_eff(p) / transport_k(p)) * 10;   // cm -> mm
endfunction

function f = transport_centre_fraction(radius_mm, p) // Eq. 7
    phi = radius_mm / transport_penetration_mm(p);
    if phi < 1e-8 then f = 1.0; else f = phi / sinh(phi); end
endfunction

function g = transport_cov_residual(R, p, frac)
    g = transport_centre_fraction(R, p) - frac;
endfunction

function R = transport_max_radius(frac, p)
    if transport_cov_residual(500, p, frac) > 0 then
        R = 500;
    else
        R = bisect(transport_cov_residual, 1e-6, 500, p, frac);
    end
endfunction

function S = depot_release(t_days, M0, tau_r_days)
    // First-order release from a degrading depot:
    //   S(t) = (M0/tau_r) exp(-t/tau_r)
    S = (M0 / tau_r_days) * exp(-t_days / tau_r_days) .* bool2s(t_days >= 0);
endfunction

// =====================================================================
// 3. WINDOW MODEL
// =====================================================================

function p = window_params()
    p = struct('t50',            18.0, .. // day of half-maximal PNN density
               'k_pnn',          0.25, .. // steepness of net deposition, 1/d
               't_myelin',       45.0, .. // myelin brake half-point, d
               'n_myelin',       3.0,  .. // myelin brake Hill coefficient
               'gamma',          1.0,  .. // plasticity -> benefit exponent
               'R_max',          0.95, .. // ceiling (embryonic prevention)
               'delta_t50_days', 0.0,  .. // GENOTYPE SHIFT - gate 1 unknown
               'horizon_days',   28.0);   // treatment horizon H
endfunction

function y = window_pnn(t, p)
    y = 1 ./ (1 + exp(-p.k_pnn * (t - (p.t50 + p.delta_t50_days))));
endfunction

function y = window_myelin(t, p)
    tt = max(t, 0);
    y  = 1 ./ (1 + (tt / p.t_myelin).^p.n_myelin);
endfunction

function P = window_plasticity(t, p, enz, use_enz)
    pnn = window_pnn(t, p);
    if use_enz then
        pnn = pnn .* (1 - enzyme_digestion(t, enz));
    end
    P = (1 - pnn) .* window_myelin(t, p);
endfunction

function Pe = window_effective_plasticity(age_days, p, enz, use_enz)
    // Mean plastic capacity over the treatment horizon beginning at
    // age_days. Reorganisation takes weeks, so the instantaneous value at
    // the moment of dosing is the wrong quantity.
    u  = linspace(0, p.horizon_days, 129);
    na = size(age_days, '*');
    Pe = zeros(1, na);
    for i = 1:na
        Pe(i) = inttrap(u, window_plasticity(age_days(i) + u, p, enz, use_enz)) ..
                / p.horizon_days;
    end
    if na == 1 then Pe = Pe(1); end
endfunction

function R = window_rescue(age_days, p, enz, use_enz)
    P = min(max(window_effective_plasticity(age_days, p, enz, use_enz), 0), 1);
    R = p.R_max * P.^p.gamma;
endfunction

function [lo, hi] = window_treatable(threshold, p, enz, use_enz, t_max)
    t  = linspace(0, t_max, 4001);
    r  = window_rescue(t, p, enz, use_enz);
    ok = find(r >= threshold);
    if isempty(ok) then
        lo = %nan; hi = %nan;
    else
        lo = t(ok(1)); hi = t(ok($));
    end
endfunction

function e = window_sse(x, p, ages, obs)
    // Objective for calibration: x = [k_pnn, gamma, R_max]
    q = p;
    q.k_pnn = x(1); q.gamma = x(2); q.R_max = x(3);
    e = sum((window_rescue(ages, q, [], %f) - obs).^2);
endfunction

function q = window_calibrate(ages, obs, p0)
    // Least-squares fit of (k_pnn, gamma, R_max) to reinstatement anchors
    // by Nelder-Mead (optim_nelder is not core Scilab, so a compact
    // coordinate-descent search is used - deterministic and dependency
    // free). t50 is held at its literature value; the genotype shift is
    // what the review identifies as unmeasured, so it is NEVER fitted.
    lb = [0.02 0.2 0.1];
    ub = [3.00 8.0 1.0];
    x  = [p0.k_pnn p0.gamma p0.R_max];
    best = window_sse(x, p0, ages, obs);
    step = [0.20 0.80 0.20];
    for sweep = 1:400
        improved = %f;
        for j = 1:3
            for s = [-1 1]
                xt = x;
                xt(j) = min(max(x(j) + s * step(j), lb(j)), ub(j));
                et = window_sse(xt, p0, ages, obs);
                if et < best - 1e-14 then
                    x = xt; best = et; improved = %t;
                end
            end
        end
        if ~improved then
            step = step / 2;
            if max(step) < 1e-10 then break; end
        end
    end
    q = p0;
    q.k_pnn = x(1); q.gamma = x(2); q.R_max = x(3);
    mprintf("  calibrated: k_pnn = %.4f, gamma = %.4f, R_max = %.4f\n", ..
            x(1), x(2), x(3));
    pred = window_rescue(ages, q, [], %f);
    for i = 1:size(ages, '*')
        mprintf("    age %6.1f d  observed %5.2f  predicted %5.2f  resid %+5.2f\n", ..
                ages(i), obs(i), pred(i), pred(i) - obs(i));
    end
    mprintf("    RMSE = %.4f\n", sqrt(mean((pred - obs).^2)));
endfunction

// ---- enzyme schedule -------------------------------------------------

function p = enzyme_params()
    p = struct('t_start_days', 14.0, .. // age at which enzyme is delivered
               'E_max',        0.9,  .. // maximum achievable digestion
               'tau_on_days',  2.0,  .. // onset (release + digestion)
               'tau_P_days',   14.0, .. // decay of reopened state
               'coverage',     1.0);    // spatial coverage from transport
endfunction

function d = enzyme_digestion(t, p)
    dt  = max(t - p.t_start_days, 0);
    raw = (1 - exp(-dt / p.tau_on_days)) .* exp(-dt / p.tau_P_days);
    raw = raw .* bool2s(t >= p.t_start_days);
    // normalise the peak to 1 so that E_max is directly interpretable
    r    = p.tau_P_days / p.tau_on_days;
    t_pk = p.tau_on_days * log(1 + r);
    pk   = (1 - exp(-t_pk / p.tau_on_days)) * exp(-t_pk / p.tau_P_days);
    d    = p.E_max * p.coverage * raw / max(pk, 1e-12);
endfunction

// =====================================================================
// 4. ORDERING CONSTRAINT  (Eq. 8-9)
// =====================================================================

function v = overlap_integrand(t, delta_days, tauP, tauC)
    v = exp(-t / tauP) * (1 - exp(-(t - delta_days) / tauC));
endfunction

function B = overlap_benefit(delta_days, tauP, tauC, horizon_days)
    // B = int_0^T P(t) C(t) dt, with P = exp(-t/tauP) and
    // C = 1 - exp(-(t-delta)/tauC) for t >= delta. Negative delta means
    // TCF4 restoration BEFORE the enzyme acts.
    lo = max(0, delta_days);
    if lo >= horizon_days then
        B = 0;
    else
        B = simpson(overlap_integrand, lo, horizon_days, 2001, ..
                    delta_days, tauP, tauC);
    end
endfunction

function [dOpt, bOpt] = overlap_optimal(tauP, tauC, horizon_days, lo_d, hi_d)
    // B rises monotonically as restoration moves earlier, so the lower
    // bound is a scanning convention rather than an interior optimum. The
    // default range reproduces the four-week spread tabulated in the review.
    g = linspace(lo_d, hi_d, 201);
    b = zeros(1, 201);
    for i = 1:201
        b(i) = overlap_benefit(g(i), tauP, tauC, horizon_days);
    end
    [bOpt, i] = max(b);
    dOpt = g(i);
endfunction

// =====================================================================
// 5. MOTIF INFORMATION CONTENT  (Eq. 10-11)
// =====================================================================

function I = motif_information_bits(consensus)
    // I = sum_i (2 - H_i), uniform over the bases each IUPAC code permits.
    keys  = ["A" "C" "G" "T" "R" "Y" "S" "W" "K" "M" "B" "D" "H" "V" "N"];
    nbase = [ 1   1   1   1   2   2   2   2   2   2   3   3   3   3   4 ];
    s = convstr(consensus, "u");
    I = 0;
    for i = 1:length(s)
        ch = part(s, i);
        j  = find(keys == ch);
        if isempty(j) then
            error("motif_information_bits: unknown IUPAC code " + ch);
        end
        I = I + 2 - log2(nbase(j));
    end
endfunction

function [I, E] = motif_expected(consensus, genome_bp)
    // E = 2L * 2^-I  (Eq. 11), both strands.
    I = motif_information_bits(consensus);
    E = 2 * genome_bp * 2^(-I);
endfunction

// =====================================================================
// 6. POWER FOR GATE 1  (Eq. 13)
// =====================================================================

function N = sample_size_per_group(effect_fraction, cv, alpha, power)
    // N = 2 (z_{alpha/2} + z_beta)^2 sigma^2 / delta^2
    // effect_fraction and cv are both relative to the control mean, so the
    // mean cancels and only their ratio matters.
    za = norminv_local(1 - alpha / 2);
    zb = norminv_local(power);
    N  = 2 * (za + zb)^2 * cv^2 / effect_fraction^2;
endfunction

// =====================================================================
// 7. INCOHERENT FEEDFORWARD PULSE  (Eq. 12)
// =====================================================================

function p = pulse_params()
    p = struct('beta_E', 1.0, 'beta_R', 1.0, 'K_R', 0.2, 'm', 2.0, ..
               'delta_E', 0.5, 'delta_R', 0.1);
endfunction

function dy = pulse_rhs(t, y, p)
    R  = (p.beta_R / p.delta_R) * (1 - exp(-p.delta_R * t));
    dy = p.beta_E * p.K_R^p.m / (p.K_R^p.m + R^p.m) - p.delta_E * y;
endfunction

function [E, R] = ifn_pulse(t_days, p)
    // dE/dt = beta_E K_R^m/(K_R^m + R^m) - delta_E E
    // dR/dt = beta_R - delta_R R    (closed form, so only E is integrated)
    E = rk4(pulse_rhs, t_days, 0, 4, p);
    R = (p.beta_R / p.delta_R) * (1 - exp(-p.delta_R * t_days));
endfunction

function w = pulse_width(t_days, E, frac)
    if max(E) <= 0 then
        w = 0;
    else
        above = find(E >= frac * max(E));
        w = t_days(above($)) - t_days(above(1));
    end
endfunction

// =====================================================================
// DEMONSTRATION
// =====================================================================

bar70 = part("=", ones(1, 70));   // 70 "=" characters
mprintf("%s\n", bar70);
mprintf("PITT-HOPKINS TREATMENT WINDOW - PREDICTION TOOLKIT (Scilab)\n");
mprintf("%s\n", bar70);

// ---- 1. dose control --------------------------------------------------
mprintf("\n[1] TCF4 dose control under autoregulation (Eq. 1-3)\n");
mprintf("    Hill n   S = dlnT*/dlnv   interpretation\n");
for n = 0:4
    S = 2 / (4 + n);                       // symmetric operating point
    mprintf("    %6d   %.3f            %4.1f%% of dose variation transmitted\n", ..
            n, S, 100 * S);
end
mprintf("    -> compression saturates; more binding sites cannot rescue\n");
mprintf("       an irreversible dose. Argues for redosable delivery.\n");

ar = autoreg_params(); ar.n = 2;
v  = ar.delta * ar.K - ar.alpha / 2;
mprintf("    numerical check at n=2: S = %.4f (analytic %.4f)\n", ..
        autoreg_log_gain(v, ar), 2 / (4 + ar.n));

// ---- 2. transport -----------------------------------------------------
mprintf("\n[2] Enzyme transport and digestible volume (Eq. 4-7)\n");
mprintf("    half-life   lambda_pen   centre/surface at R = 1 / 3 / 5 mm\n");
for hl = [6 24 72 168]
    tr = transport_params(); tr.half_life_h = hl;
    lp = transport_penetration_mm(tr);
    f1 = transport_centre_fraction(1, tr);
    f3 = transport_centre_fraction(3, tr);
    f5 = transport_centre_fraction(5, tr);
    mprintf("    %5.0f h     %5.2f mm     %.2f / %.2f / %.2f\n", hl, lp, f1, f3, f5);
end
tr72 = transport_params(); tr72.half_life_h = 72;
mprintf("    -> at t1/2 = 72 h the 80%% coverage radius is %.2f mm; human\n", ..
        transport_max_radius(0.8, tr72));
mprintf("       cortical targets exceed this, so multiple depots or an\n");
mprintf("       engineered half-life beyond one week are required.\n");

// ---- 3. window --------------------------------------------------------
mprintf("\n[3] Window model: calibration to the reinstatement series\n");
anchor_ages = [1 21 30];            // postnatal day
anchor_resc = [0.70 0.10 0.05];     // fraction of phenotype corrected
wt = window_calibrate(anchor_ages, anchor_resc, window_params());

[lo, hi] = window_treatable(0.5, wt, [], %f, 400);
mprintf("    WT treatable window (rescue >= 0.5): %.1f - %.1f d\n", lo, hi);

mprintf("\n    Genotype scenarios (gate 1 is the unmeasured quantity):\n");
labels = ["premature consolidation" "unchanged" "delayed consolidation"];
shifts = [-5 0 5];
for i = 1:3
    m = wt; m.delta_t50_days = shifts(i);
    [l2, h2] = window_treatable(0.5, m, [], %f, 400);
    mprintf("      %-26s dt50 = %+5.1f d  ->  window ends %5.1f d   rescue at P21 = %.3f\n", ..
            labels(i), shifts(i), h2, window_rescue(21, m, [], %f));
end

mprintf("\n    Matrix-directed reopening (enzyme co-delivered with TCF4):\n");
enz = enzyme_params();
enz.coverage = transport_centre_fraction(3, tr72);
mprintf("      spatial coverage (R = 3 mm)        = %.2f\n", enz.coverage);
mprintf("      age    rescue TCF4 alone   rescue TCF4 + enzyme   fold gain\n");
for age = [21 30 60 120]
    e = enz; e.t_start_days = age;
    r0 = window_rescue(age, wt, [], %f);
    r1 = window_rescue(age, wt, e,  %t);
    if r0 > 1e-3 then
        g = msprintf("%5.1fx", r1 / r0);
    else
        g = " >1000x";
    end
    mprintf("      %5.0f d        %6.3f              %6.3f            %s\n", ..
            age, r0, r1, g);
end

// ---- 4. ordering ------------------------------------------------------
mprintf("\n[4] Ordering constraint as an overlap integral (Eq. 8-9)\n");
tauP = 14; tauC = 7; H = 60;
[dOpt, bOpt] = overlap_optimal(tauP, tauC, H, -14, 14);
mprintf("    optimal offset = %+.1f d (TCF4 relative to enzyme), B = %.2f\n", dOpt, bOpt);
mprintf("    offset   B      %% of maximum\n");
for d = [-14 -7 0 7 14]
    b = overlap_benefit(d, tauP, tauC, H);
    mprintf("    %+5d d  %5.2f   %5.1f%%\n", d, b, 100 * b / bOpt);
end
mprintf("    -> a four-week spread in ordering changes benefit ~4-fold,\n");
mprintf("       which exceeds most reported PTHS rescue effect sizes.\n");

// ---- 5. motif ---------------------------------------------------------
mprintf("\n[5] E-box information content (Eq. 10-11)\n");
motifs = ["CAGCTG" "CAKCTG" "CANNTG"];
for i = 1:3
    [I, E] = motif_expected(motifs(i), 3.1e9);
    mprintf("    %s:  I = %5.2f bits   expected occurrences = %12.0f\n", ..
            motifs(i), I, E);
end
mprintf("    -> occupancy cannot be predicted from sequence; target sets\n");
mprintf("       require accessibility/occupancy data in the right cell type.\n");

// ---- 6. power ---------------------------------------------------------
mprintf("\n[6] Sample size for gate 1, PNN density (Eq. 13), CV = 20%%\n");
for eff = [0.15 0.20 0.25 0.30]
    mprintf("    detect %4.0f%% difference  ->  N = %3.0f per group\n", ..
            100 * eff, ceil(sample_size_per_group(eff, 0.20, 0.05, 0.80)));
end

// ---- 7. pulse ---------------------------------------------------------
mprintf("\n[7] Incoherent feedforward enzyme pulse (Eq. 12)\n");
tp = linspace(0, 120, 2401);
for betaR = [0.5 1.0 2.0]
    pr = pulse_params(); pr.beta_R = betaR;
    [Epulse, Rpulse] = ifn_pulse(tp, pr);
    [pk, idx] = max(Epulse);
    mprintf("    beta_R = %4.1f  ->  peak E = %.3f at t = %5.1f d, FWHM = %5.1f d\n", ..
            betaR, pk, tp(idx), pulse_width(tp, Epulse, 0.5));
end

// ---- figures ----------------------------------------------------------
t = linspace(0, 70, 700);
fig = figure();
fig.figure_size = [1100 800];

subplot(2, 2, 1);
plot(t, window_pnn(t, wt), 'b-');
plot(t, window_myelin(t, wt), 'r-');
plot(t, window_plasticity(t, wt, [], %f), 'k-');
xtitle("Matrix-gated plasticity", "postnatal day", "fraction");
legend(["PNN density" "myelin brake" "plastic capacity P(t)"]);

subplot(2, 2, 2);
r_alone = window_rescue(t, wt, [], %f);
r_enz   = zeros(1, size(t, '*'));
for i = 1:size(t, '*')
    e = enz; e.t_start_days = t(i);
    r_enz(i) = window_rescue(t(i), wt, e, %t);
end
plot(t, r_alone, 'b-');
plot(t, r_enz, 'r--');
plot(anchor_ages, anchor_resc, 'ko');
plot([0 70], [0.5 0.5], 'k:');
xtitle("Predicted rescue vs. age", "age at TCF4 restoration (postnatal day)", ..
       "predicted fraction corrected");
legend(["TCF4 alone" "TCF4 + enzyme" "reinstatement anchors"]);

subplot(2, 2, 3);
offs = linspace(-40, 25, 131);
bvals = zeros(1, 131);
for i = 1:131
    bvals(i) = overlap_benefit(offs(i), tauP, tauC, H);
end
plot(offs, bvals, 'b-');
plot([dOpt dOpt], [min(bvals) max(bvals)], 'r--');
xtitle("Ordering constraint (Eq. 8)", ..
       "TCF4 offset relative to enzyme (d)", "benefit B");

subplot(2, 2, 4);
radii = linspace(0.1, 12, 200);
styles = ['b-' 'g-' 'r-' 'k-'];
hls = [6 24 72 168];
for j = 1:4
    trx = transport_params(); trx.half_life_h = hls(j);
    cf = zeros(1, 200);
    for i = 1:200
        cf(i) = transport_centre_fraction(radii(i), trx);
    end
    plot(radii, cf, styles(j));
end
plot([0 12], [0.8 0.8], 'k:');
xtitle("Digestible volume (Eq. 7)", "target radius (mm)", "centre / surface conc.");
legend(["t1/2 = 6 h" "t1/2 = 24 h" "t1/2 = 72 h" "t1/2 = 168 h"]);

xs2png(fig, "pths_window_prediction_scilab.png");
mprintf("\nFigure written: pths_window_prediction_scilab.png\n");
mprintf("%s\n", bar70);
