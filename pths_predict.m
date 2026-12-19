function pths_predict()
% PTHS_PREDICT  Quantitative prediction toolkit for the Pitt-Hopkins
%               syndrome (PTHS) treatment window.
%
% Implements the model framework in:
%   Odibo, A. "Why The Pitt-Hopkins Treatment Window Is A Biomaterials
%   Problem." (Review)
%
% Modules
%   1 autoregulation : TCF4 dose control under microE5 feedback   (Eq. 1-3)
%   2 transport      : enzyme diffusion, penetration, coverage    (Eq. 4-7)
%   3 window         : PNN/myelin-gated plasticity, rescue vs age
%   4 overlap        : ordering constraint as benefit functional  (Eq. 8-9)
%   5 motif          : E-box information content                  (Eq. 10-11)
%   6 power          : sample size for the gate-1 experiment      (Eq. 13)
%   7 pulse          : incoherent feedforward enzyme pulse        (Eq. 12)
%
% All defaults are the ORDER-OF-MAGNITUDE values of review Table 5 and are
% ILLUSTRATIVE. Every one is a field of the parameter structs so a measured
% value can replace an assumption.
%
% Usage
%   pths_predict                       % full demonstration + figures
%   p = window_params();  p.delta_t50_days = -5;
%   r = window_rescue(30, p);          % predicted rescue at P30
%
% Requires base MATLAB only (Optimization Toolbox optional for calibration;
% a Nelder-Mead fallback is used when fmincon is unavailable).
%
% Author:  generated for A. Odibo
% License: MIT

close all;
fprintf('%s\n', repmat('=', 1, 70));
fprintf('PITT-HOPKINS TREATMENT WINDOW - PREDICTION TOOLKIT\n');
fprintf('%s\n', repmat('=', 1, 70));

%% ---- 1. Dose control under autoregulation (Eq. 1-3) ----------------
fprintf('\n[1] TCF4 dose control under autoregulation (Eq. 1-3)\n');
fprintf('    Hill n   S = dlnT*/dlnv   interpretation\n');
for n = 0:4
    S = 2 / (4 + n);                       % symmetric operating point
    fprintf('    %6d   %.3f            %4.1f%% of dose variation transmitted\n', ...
        n, S, 100 * S);
end
fprintf('    -> compression saturates; more binding sites cannot rescue\n');
fprintf('       an irreversible dose. Argues for redosable delivery.\n');

% numerical check of the analytic gain
ar = autoreg_params(); ar.n = 2;
v  = ar.delta * ar.K - ar.alpha / 2;
fprintf('    numerical check at n=2: S = %.4f (analytic %.4f)\n', ...
    autoreg_log_gain(v, ar), 2 / (4 + ar.n));

%% ---- 2. Enzyme transport and digestible volume (Eq. 4-7) -----------
fprintf('\n[2] Enzyme transport and digestible volume (Eq. 4-7)\n');
fprintf('    half-life   lambda_pen   centre/surface at R = 1 / 3 / 5 mm\n');
for hl = [6 24 72 168]
    tr = transport_params(); tr.half_life_h = hl;
    lp = transport_penetration_mm(tr);
    f  = arrayfun(@(R) transport_centre_fraction(R, tr), [1 3 5]);
    fprintf('    %5.0f h     %5.2f mm     %.2f / %.2f / %.2f\n', hl, lp, f);
end
tr72 = transport_params(); tr72.half_life_h = 72;
fprintf('    -> at t1/2 = 72 h the 80%%-coverage radius is %.2f mm; human\n', ...
    transport_max_radius(0.8, tr72));
fprintf('       cortical targets exceed this, so multiple depots or an\n');
fprintf('       engineered half-life beyond one week are required.\n');

%% ---- 3. Window model ------------------------------------------------
fprintf('\n[3] Window model: calibration to the reinstatement series\n');
anchor_ages = [1 21 30];            % postnatal day
anchor_resc = [0.70 0.10 0.05];     % fraction of phenotype corrected
wt = window_calibrate(anchor_ages, anchor_resc, window_params());

[lo, hi] = window_treatable(0.5, wt, []);
fprintf('    WT treatable window (rescue >= 0.5): %.1f - %.1f d\n', lo, hi);

fprintf('\n    Genotype scenarios (gate 1 is the unmeasured quantity):\n');
labels = {'premature consolidation', 'unchanged', 'delayed consolidation'};
shifts = [-5 0 5];
for i = 1:3
    m = wt; m.delta_t50_days = shifts(i);
    [~, h2] = window_treatable(0.5, m, []);
    fprintf('      %-26s dt50 = %+5.1f d  ->  window ends %5.1f d   rescue at P21 = %.3f\n', ...
        labels{i}, shifts(i), h2, window_rescue(21, m, []));
end

fprintf('\n    Matrix-directed reopening (enzyme co-delivered with TCF4):\n');
enz = enzyme_params(); enz.t_start_days = 21;
enz.coverage = transport_centre_fraction(3, tr72);
fprintf('      spatial coverage (R = 3 mm)        = %.2f\n', enz.coverage);
fprintf('      age    rescue TCF4 alone   rescue TCF4 + enzyme   fold gain\n');
for age = [21 30 60 120]
    e = enz; e.t_start_days = age;
    r0 = window_rescue(age, wt, []);
    r1 = window_rescue(age, wt, e);
    if r0 > 1e-3, g = sprintf('%5.1fx', r1 / r0); else, g = ' >1000x'; end
    fprintf('      %5.0f d        %6.3f              %6.3f            %s\n', ...
        age, r0, r1, g);
end

%% ---- 4. Ordering constraint (Eq. 8-9) -------------------------------
fprintf('\n[4] Ordering constraint as an overlap integral (Eq. 8-9)\n');
tauP = 14; tauC = 7; H = 60;
[dOpt, bOpt] = overlap_optimal(tauP, tauC, H, [-14 14]);
fprintf('    optimal offset = %+.1f d (TCF4 relative to enzyme), B = %.2f\n', ...
    dOpt, bOpt);
fprintf('    offset   B      %% of maximum\n');
for d = [-14 -7 0 7 14]
    b = overlap_benefit(d, tauP, tauC, H);
    fprintf('    %+5d d  %5.2f   %5.1f%%\n', d, b, 100 * b / bOpt);
end
fprintf('    -> a four-week spread in ordering changes benefit ~4-fold,\n');
fprintf('       which exceeds most reported PTHS rescue effect sizes.\n');

%% ---- 5. Motif information content (Eq. 10-11) -----------------------
fprintf('\n[5] E-box information content (Eq. 10-11)\n');
motifs = {'CAGCTG', 'CAKCTG', 'CANNTG'};
for i = 1:numel(motifs)
    [I, E] = motif_expected(motifs{i}, 3.1e9);
    fprintf('    %s:  I = %5.2f bits   expected occurrences = %s\n', ...
        motifs{i}, I, addComma(E));
end
fprintf('    -> occupancy cannot be predicted from sequence; target sets\n');
fprintf('       require accessibility/occupancy data in the right cell type.\n');

%% ---- 6. Power for gate 1 (Eq. 13) -----------------------------------
fprintf('\n[6] Sample size for gate 1, PNN density (Eq. 13), CV = 20%%\n');
for eff = [0.15 0.20 0.25 0.30]
    fprintf('    detect %4.0f%% difference  ->  N = %3.0f per group\n', ...
        100 * eff, ceil(sample_size_per_group(eff, 0.20, 0.05, 0.80)));
end

%% ---- 7. Incoherent feedforward pulse (Eq. 12) -----------------------
fprintf('\n[7] Incoherent feedforward enzyme pulse (Eq. 12)\n');
tp = linspace(0, 120, 2401);
for betaR = [0.5 1.0 2.0]
    pr = pulse_params(); pr.beta_R = betaR;
    [E, ~] = ifn_pulse(tp, pr);
    [pk, idx] = max(E);
    fprintf('    beta_R = %4.1f  ->  peak E = %.3f at t = %5.1f d, FWHM = %5.1f d\n', ...
        betaR, pk, tp(idx), pulse_width(tp, E, 0.5));
end

%% ---- Figures ---------------------------------------------------------
t = linspace(0, 70, 1400);
figure('Position', [80 80 1100 800], 'Color', 'w');

subplot(2, 2, 1); hold on; box off;
plot(t, window_pnn(t, wt), 'LineWidth', 1.5);
plot(t, window_myelin(t, wt), 'LineWidth', 1.5);
plot(t, window_plasticity(t, wt, []), 'k', 'LineWidth', 2.5);
xlabel('postnatal day'); ylabel('fraction');
title('Matrix-gated plasticity');
legend({'PNN density', 'myelin brake', 'plastic capacity P(t)'}, ...
    'Box', 'off', 'Location', 'east', 'FontSize', 8);

subplot(2, 2, 2); hold on; box off;
plot(t, arrayfun(@(x) window_rescue(x, wt, []), t), 'LineWidth', 2);
plot(t, arrayfun(@(x) window_rescue(x, wt, setfield(enz, 't_start_days', x)), t), ...
    '--', 'LineWidth', 2);
scatter(anchor_ages, anchor_resc, 45, 'filled', 'MarkerFaceColor', [0.8 0.1 0.2]);
yline(0.5, ':', 'Color', [0.5 0.5 0.5]);
xlabel('age at TCF4 restoration (postnatal day)');
ylabel('predicted fraction corrected');
title('Predicted rescue vs. age');
legend({'TCF4 alone', 'TCF4 + enzyme', 'reinstatement anchors'}, ...
    'Box', 'off', 'FontSize', 8);

subplot(2, 2, 3); hold on; box off;
offs = linspace(-40, 25, 261);
plot(offs, arrayfun(@(d) overlap_benefit(d, tauP, tauC, H), offs), 'LineWidth', 2);
xline(dOpt, '--', 'Color', [0.8 0.1 0.2]);
xline(0, ':', 'Color', [0.5 0.5 0.5]);
xlabel('TCF4 offset relative to enzyme (d)'); ylabel('benefit B');
title('Ordering constraint (Eq. 8)');

subplot(2, 2, 4); hold on; box off;
radii = linspace(0.1, 12, 300); lg = {};
for hl = [6 24 72 168]
    trx = transport_params(); trx.half_life_h = hl;
    plot(radii, arrayfun(@(R) transport_centre_fraction(R, trx), radii), ...
        'LineWidth', 1.5);
    lg{end+1} = sprintf('t_{1/2} = %d h', hl); %#ok<AGROW>
end
yline(0.8, ':', 'Color', [0.5 0.5 0.5]);
xlabel('target radius (mm)'); ylabel('centre / surface conc.');
title('Digestible volume (Eq. 7)'); legend(lg, 'Box', 'off', 'FontSize', 8);

if exist('exportgraphics', 'file') == 2
    exportgraphics(gcf, 'pths_window_prediction_matlab.png', 'Resolution', 200);
else
    print(gcf, 'pths_window_prediction_matlab.png', '-dpng', '-r200');
end
fprintf('\nFigure written: pths_window_prediction_matlab.png\n');
fprintf('%s\n', repmat('=', 1, 70));
end

% =====================================================================
% 1. AUTOREGULATION  (Eq. 1-3)
% =====================================================================

function p = autoreg_params()
p = struct('alpha', 1.0, ...   % max endogenous synthesis rate
           'K',     1.0, ...   % feedback half-point
           'n',     2.0, ...   % Hill coefficient  [UNKNOWN - scan 0..4]
           'delta', 1.0);      % first-order clearance rate
end

function T = autoreg_steady_state(v, p)
% Positive root of Eq. 2. The residual is monotone decreasing in T, so the
% bracket [0, (alpha+v)/delta] is guaranteed to contain the root.
f  = @(T) p.alpha * p.K^p.n / (p.K^p.n + T^p.n) + v - p.delta * T;
hi = (p.alpha + v) / p.delta * 1.000001 + 1e-12;
T  = fzero(f, [0, hi]);
end

function S = autoreg_log_gain(v, p)
% S = d ln T* / d ln v  (Eq. 3)
T       = autoreg_steady_state(v, p);
Kn      = p.K^p.n;  Tn = T^p.n;
dsyn_dT = p.alpha * p.n * Kn * T^(p.n - 1) / (Kn + Tn)^2;
S       = v / (T * (p.delta + dsyn_dT));
end

% =====================================================================
% 2. TRANSPORT  (Eq. 4-7)
% =====================================================================

function p = transport_params()
p = struct('D_free_cm2_s', 5e-7, ...  % 110 kDa globular protein
           'lambda_t',     1.6,  ...  % tortuosity of brain ECS
           'half_life_h',  72.0);     % inactivation + uptake half-life
end

function D = transport_D_eff(p)        % Eq. 5
D = p.D_free_cm2_s / p.lambda_t^2;
end

function k = transport_k(p)
k = log(2) / (p.half_life_h * 3600);
end

function lp = transport_penetration_mm(p)   % Eq. 6
lp = sqrt(transport_D_eff(p) / transport_k(p)) * 10;   % cm -> mm
end

function f = transport_centre_fraction(radius_mm, p)   % Eq. 7
phi = radius_mm / transport_penetration_mm(p);
if phi < 1e-8, f = 1.0; else, f = phi / sinh(phi); end
end

function R = transport_max_radius(frac, p)
g = @(r) transport_centre_fraction(r, p) - frac;
if g(500) > 0, R = 500; else, R = fzero(g, [1e-6, 500]); end
end

function S = depot_release(t_days, M0, tau_r_days)
% First-order release from a degrading depot: S(t) = (M0/tau_r) exp(-t/tau_r)
S = (M0 / tau_r_days) * exp(-t_days / tau_r_days) .* (t_days >= 0);
end

% =====================================================================
% 3. WINDOW MODEL
% =====================================================================

function p = window_params()
p = struct('t50',            18.0, ... % day of half-maximal PNN density
           'k_pnn',          0.25, ... % steepness of net deposition, 1/d
           't_myelin',       45.0, ... % myelin brake half-point, d
           'n_myelin',       3.0,  ... % myelin brake Hill coefficient
           'gamma',          1.0,  ... % plasticity -> benefit exponent
           'R_max',          0.95, ... % ceiling (embryonic prevention)
           'delta_t50_days', 0.0,  ... % GENOTYPE SHIFT - gate 1 unknown
           'horizon_days',   28.0);    % treatment horizon H
end

function y = window_pnn(t, p)
y = 1 ./ (1 + exp(-p.k_pnn * (t - (p.t50 + p.delta_t50_days))));
end

function y = window_myelin(t, p)
t = max(t, 0);
y = 1 ./ (1 + (t / p.t_myelin).^p.n_myelin);
end

function P = window_plasticity(t, p, enz)
pnn = window_pnn(t, p);
if ~isempty(enz)
    pnn = pnn .* (1 - enzyme_digestion(t, enz));
end
P = (1 - pnn) .* window_myelin(t, p);
end

function Pe = window_effective_plasticity(age_days, p, enz)
% Mean plastic capacity over the treatment horizon beginning at age_days.
% Reorganisation takes weeks, so the instantaneous value at the moment of
% dosing is the wrong quantity.
u  = linspace(0, p.horizon_days, 129);
Pe = zeros(size(age_days));
for i = 1:numel(age_days)
    Pe(i) = trapz(u, window_plasticity(age_days(i) + u, p, enz)) / p.horizon_days;
end
end

function R = window_rescue(age_days, p, enz)
if nargin < 3, enz = []; end
P = min(max(window_effective_plasticity(age_days, p, enz), 0), 1);
R = p.R_max * P.^p.gamma;
end

function [lo, hi] = window_treatable(threshold, p, enz, t_max)
if nargin < 4, t_max = 400; end
t  = linspace(0, t_max, 20001);
ok = window_rescue(t, p, enz) >= threshold;
if ~any(ok), lo = NaN; hi = NaN; return; end
lo = t(find(ok, 1, 'first'));
hi = t(find(ok, 1, 'last'));
end

function p = window_calibrate(ages, obs, p0)
% Least-squares fit of (k_pnn, gamma, R_max) to reinstatement anchors.
% t50 is held at its literature value; the genotype shift is what the
% review identifies as unmeasured, so it is never fitted here.
% Residuals are printed so a poor fit is visible rather than hidden.
lb = [0.02 0.2 0.1];
ub = [3.00 8.0 1.0];
x0 = [p0.k_pnn p0.gamma p0.R_max];
obj = @(x) sum((window_rescue(ages, setParams(p0, x), []) - obs).^2);

if exist('fmincon', 'file') == 2
    opts = optimoptions('fmincon', 'Display', 'off');
    x = fmincon(obj, x0, [], [], [], [], lb, ub, [], opts);
else
    % bound-respecting fallback: penalise excursions outside [lb, ub]
    pen = @(x) obj(min(max(x, lb), ub)) + 1e6 * sum(max(0, lb - x).^2 + max(0, x - ub).^2);
    x = fminsearch(pen, x0, optimset('Display', 'off', 'TolX', 1e-8));
    x = min(max(x, lb), ub);
end

p = setParams(p0, x);
fprintf('  calibrated: k_pnn = %.4f, gamma = %.4f, R_max = %.4f\n', x);
pred = window_rescue(ages, p, []);
for i = 1:numel(ages)
    fprintf('    age %6.1f d  observed %5.2f  predicted %5.2f  resid %+5.2f\n', ...
        ages(i), obs(i), pred(i), pred(i) - obs(i));
end
fprintf('    RMSE = %.4f\n', sqrt(mean((pred - obs).^2)));
end

function p = setParams(p, x)
p.k_pnn = x(1); p.gamma = x(2); p.R_max = x(3);
end

% ---- enzyme schedule ---------------------------------------------------

function p = enzyme_params()
p = struct('t_start_days', 14.0, ... % age at which enzyme is delivered
           'E_max',        0.9,  ... % maximum achievable digestion fraction
           'tau_on_days',  2.0,  ... % onset (release + digestion)
           'tau_P_days',   14.0, ... % decay of reopened state
           'coverage',     1.0);     % spatial coverage from transport model
end

function d = enzyme_digestion(t, p)
dt  = max(t - p.t_start_days, 0);
raw = (1 - exp(-dt / p.tau_on_days)) .* exp(-dt / p.tau_P_days);
raw(t < p.t_start_days) = 0;
% normalise the peak to 1 so that E_max is directly interpretable
r    = p.tau_P_days / p.tau_on_days;
t_pk = p.tau_on_days * log1p(r);
pk   = (1 - exp(-t_pk / p.tau_on_days)) * exp(-t_pk / p.tau_P_days);
d    = p.E_max * p.coverage * raw / max(pk, 1e-12);
end

% =====================================================================
% 4. ORDERING CONSTRAINT  (Eq. 8-9)
% =====================================================================

function B = overlap_benefit(delta_days, tauP, tauC, horizon_days)
% B = int_0^T P(t) C(t) dt, with P = exp(-t/tauP) and
% C = 1 - exp(-(t-delta)/tauC) for t >= delta. Negative delta means TCF4
% restoration BEFORE the enzyme acts.
lo = max(0, delta_days);
if lo >= horizon_days, B = 0; return; end
f  = @(t) exp(-t / tauP) .* (1 - exp(-(t - delta_days) / tauC));
B  = integral(f, lo, horizon_days, 'AbsTol', 1e-10, 'RelTol', 1e-8);
end

function [dOpt, bOpt] = overlap_optimal(tauP, tauC, horizon_days, range)
% B rises monotonically as restoration moves earlier, so the lower bound is
% a scanning convention rather than an interior optimum. The default range
% reproduces the four-week spread tabulated in the review.
if nargin < 4, range = [-14 14]; end
g = linspace(range(1), range(2), 1801);
b = arrayfun(@(d) overlap_benefit(d, tauP, tauC, horizon_days), g);
[bOpt, i] = max(b);
dOpt = g(i);
end

% =====================================================================
% 5. MOTIF INFORMATION CONTENT  (Eq. 10-11)
% =====================================================================

function I = motif_information_bits(consensus)
% I = sum_i (2 - H_i), uniform over the bases each IUPAC code permits.
codes = containers.Map( ...
    {'A','C','G','T','R','Y','S','W','K','M','B','D','H','V','N'}, ...
    {'A','C','G','T','AG','CT','CG','AT','GT','AC','CGT','AGT','ACT','ACG','ACGT'});
I = 0;
for ch = upper(consensus)
    I = I + 2 - log2(numel(codes(ch)));
end
end

function [I, E] = motif_expected(consensus, genome_bp)
% E = 2L * 2^-I  (Eq. 11), both strands.
if nargin < 2, genome_bp = 3.1e9; end
I = motif_information_bits(consensus);
E = 2 * genome_bp * 2^(-I);
end

% =====================================================================
% 6. POWER FOR GATE 1  (Eq. 13)
% =====================================================================

function N = sample_size_per_group(effect_fraction, cv, alpha, power)
% N = 2 (z_{alpha/2} + z_beta)^2 sigma^2 / delta^2
% effect_fraction and cv are both relative to the control mean, so the mean
% cancels and only their ratio matters.
if nargin < 2, cv    = 0.20; end
if nargin < 3, alpha = 0.05; end
if nargin < 4, power = 0.80; end
za = norminv_local(1 - alpha / 2);
zb = norminv_local(power);
N  = 2 * (za + zb)^2 * cv^2 / effect_fraction^2;
end

function z = norminv_local(p)
% Standard normal quantile without the Statistics Toolbox.
z = -sqrt(2) * erfcinv(2 * p);
end

% =====================================================================
% 7. INCOHERENT FEEDFORWARD PULSE  (Eq. 12)
% =====================================================================

function p = pulse_params()
p = struct('beta_E', 1.0, 'beta_R', 1.0, 'K_R', 0.2, 'm', 2.0, ...
           'delta_E', 0.5, 'delta_R', 0.1);
end

function [E, R] = ifn_pulse(t_days, p)
% dE/dt = beta_E K_R^m/(K_R^m + R^m) - delta_E E
% dR/dt = beta_R - delta_R R        (closed form, so only E is integrated)
Rof = @(tt) (p.beta_R / p.delta_R) * (1 - exp(-p.delta_R * tt));
rhs = @(tt, y) p.beta_E * p.K_R^p.m / (p.K_R^p.m + Rof(tt)^p.m) - p.delta_E * y;
sol = ode45(rhs, [t_days(1) t_days(end)], 0, odeset('RelTol', 1e-8, 'AbsTol', 1e-10));
E   = deval(sol, t_days);
R   = Rof(t_days);
end

function w = pulse_width(t_days, E, frac)
if nargin < 3, frac = 0.5; end
if max(E) <= 0, w = 0; return; end
above = E >= frac * max(E);
w = t_days(find(above, 1, 'last')) - t_days(find(above, 1, 'first'));
end

% =====================================================================
% utility
% =====================================================================

function s = addComma(x)
s = regexprep(sprintf('%.0f', x), '(\d)(?=(\d{3})+$)', '$1,');
end
