function pths_classifier()
% PTHS_CLASSIFIER  Statistical prediction for Pitt-Hopkins syndrome.
%
% Two problems from the review that are statistical rather than mechanistic:
%
%   PART A  MODULE TEST - the review's "computational test of the central
%           hypothesis": score the perineuronal-net synthesis module
%           against its remodelling counter-module per cell, aggregate to
%           pseudobulk, and test between genotypes with the parent-child
%           pairing retained as a blocking factor. ONE hypothesis test,
%           not fifteen single-gene tests.
%
%   PART B  DIAGNOSTIC CLASSIFIER - predict PTHS against other causes of
%           global developmental delay from clinical features, with
%           cross-validation, calibration and an operating-point table.
%
% NO REAL PATIENT DATA IS INCLUDED. A synthetic cohort generator with
% explicitly stated effect sizes ships with the code so the pipeline can
% be validated end to end before a real cohort exists. Replace
% LOAD_COHORT with your own loader; nothing downstream changes.
%
% Logistic regression is implemented here by iteratively reweighted least
% squares, and AUC/ROC are computed directly, so NO TOOLBOX IS REQUIRED.
%
% Usage
%   pths_classifier
%
% Author:  generated for A. Odibo
% License: MIT

close all;
rng(20261219);

%% =====================================================================
%  PART A - PERINEURONAL-NET MODULE TEST
%  =====================================================================
fprintf('%s\n', repmat('=', 1, 70));
fprintf('PART A - PERINEURONAL-NET MODULE TEST (directed, one hypothesis)\n');
fprintf('%s\n', repmat('=', 1, 70));

cases = { 'simulated effect (+0.35 log2FC)', 0.35, -0.10; ...
          'null (no genotype effect)',       0.00,  0.00 };
for c = 1:size(cases, 1)
    S   = simulate_sc_expression(6, 300, cases{c, 2}, cases{c, 3});
    res = paired_module_test(S);
    fprintf('\n  %s\n', cases{c, 1});
    fprintf('    pairs = %d, mean module difference = %+.3f (95%% CI %+.3f to %+.3f)\n', ...
        res.n_pairs, res.mean_difference, res.ci95(1), res.ci95(2));
    fprintf('    paired t = %+.2f, p = %.4f, dz = %+.2f\n', ...
        res.t, res.p_value, res.cohens_dz);
    fprintf('    %s\n', interpret_module_test(res, 0.05));
end

%% =====================================================================
%  PART B - DIAGNOSTIC CLASSIFIER
%  =====================================================================
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('PART B - DIAGNOSTIC CLASSIFIER (synthetic cohort)\n');
fprintf('%s\n', repmat('=', 1, 70));

[X, y, featureNames] = load_cohort(900, 0.12);
fprintf('\n  n = %d, PTHS prevalence = %.3f, missing cells = %d\n', ...
    size(X, 1), mean(y), sum(isnan(X(:))));

% median imputation + standardisation, fitted inside each training fold
p = cross_val_logistic(X, y, 5);

fprintf('\n  Cross-validated performance (5-fold, out-of-fold predictions):\n');
fprintf('    ROC AUC = %.3f\n', auc_roc(y, p));
fprintf('    PR  AUC = %.3f   (baseline = prevalence = %.3f)\n', ...
    auc_pr(y, p), mean(y));
fprintf('    Brier   = %.3f\n', mean((p - y).^2));

fprintf('\n  Operating points:\n');
fprintf('    thresh  sens   spec    PPV    NPV   tests per case found\n');
for t = [0.10 0.20 0.30 0.50]
    m = operating_point(y, p, t);
    fprintf('    %5.2f   %.3f  %.3f  %.3f  %.3f        %5.2f\n', ...
        t, m.sens, m.spec, m.ppv, m.npv, m.tests_per_case);
end
fprintf('\n  The last column is the number of confirmatory TCF4 sequencing\n');
fprintf('  tests ordered per true case detected - the quantity that decides\n');
fprintf('  whether a threshold is clinically affordable.\n');
fprintf('\n  NOTE ON CALIBRATION: the model uses balanced class weights, which\n');
fprintf('  raise sensitivity at a 12%% prevalence but inflate the predicted\n');
fprintf('  probabilities away from the base rate - visible in the Brier score\n');
fprintf('  and the calibration panel. If the output must be read as a\n');
fprintf('  probability rather than as a ranking, drop the class weighting or\n');
fprintf('  recalibrate (isotonic/Platt) inside the cross-validation.\n');

% interpretable coefficients on the full cohort
[Xf, mu, sg, med] = fit_preprocess(X);
beta = irls_logistic(Xf, y);
coef = beta(2:end);
[~, ord] = sort(abs(coef), 'descend');
fprintf('\n  Logistic coefficients (standardised, descending |value|):\n');
for i = ord'
    fprintf('    %-28s %+7.3f\n', featureNames{i}, coef(i));
end

%% ---- figures --------------------------------------------------------
figure('Position', [80 80 1250 380], 'Color', 'w');

subplot(1, 3, 1); hold on; box off;
[fpr, tpr] = roc_points(y, p);
plot(fpr, tpr, 'LineWidth', 2);
plot([0 1], [0 1], 'k:', 'LineWidth', 0.8);
xlabel('1 - specificity'); ylabel('sensitivity');
title(sprintf('ROC (AUC %.3f)', auc_roc(y, p)));

subplot(1, 3, 2); hold on; box off;
[mp, fp] = calibration_points(y, p, 8);
plot(mp, fp, 'o-', 'LineWidth', 2, 'MarkerFaceColor', 'w');
plot([0 1], [0 1], 'k:', 'LineWidth', 0.8);
xlabel('predicted probability'); ylabel('observed frequency');
title('Calibration');

subplot(1, 3, 3); box off;
k = min(8, numel(coef));
top = ord(1:k);
barh(coef(flipud(top)));
set(gca, 'YTick', 1:k, 'YTickLabel', featureNames(flipud(top)), 'FontSize', 8);
xline(0, 'k-', 'LineWidth', 0.8);
title('Standardised logistic coefficients');

if exist('exportgraphics', 'file') == 2
    exportgraphics(gcf, 'pths_classifier_matlab.png', 'Resolution', 200);
else
    print(gcf, 'pths_classifier_matlab.png', '-dpng', '-r200');
end
fprintf('\n  Figure written: pths_classifier_matlab.png\n');
fprintf('%s\n', repmat('=', 1, 70));
end

% =====================================================================
% PART A helpers
% =====================================================================

function g = pnn_synthesis_genes()
g = {'ACAN','BCAN','NCAN','VCAN','HAPLN1','HAPLN4','TNR','HAS1','HAS2', ...
     'HAS3','CHST3','CHST7','CHST11','PTPRS','PTPRZ1'};
end

function g = pnn_remodelling_genes()
g = {'MMP9','ADAMTS4','ADAMTS5'};
end

function S = simulate_sc_expression(n_pairs, cells_per_sample, ...
                                    log2fc_synth, log2fc_remod)
% Simulate log-normalised single-cell expression for parent-child pairs,
% as in the deposited PTHS organoid datasets. Set log2fc_synth = 0 and
% log2fc_remod = 0 to confirm the test holds its type-I error rate.
if nargin < 1, n_pairs          = 6;     end
if nargin < 2, cells_per_sample = 300;   end
if nargin < 3, log2fc_synth     = 0.35;  end
if nargin < 4, log2fc_remod     = -0.10; end

synth = pnn_synthesis_genes();
remod = pnn_remodelling_genes();
genes = [synth, remod];
nG    = numel(genes);
isSyn = [true(1, numel(synth)), false(1, numel(remod))];

pair_sd = 0.25;   % between-pair variability (the blocking factor)
cell_sd = 0.60;   % within-sample cell-to-cell variability

expr = []; pairID = []; isProband = [];
for pr = 1:n_pairs
    pair_effect = pair_sd * randn(1, nG);          % shared within the pair
    for gtype = 0:1                                % 0 = parent, 1 = proband
        shift = zeros(1, nG);
        if gtype == 1
            shift(isSyn)  = log2fc_synth;
            shift(~isSyn) = log2fc_remod;
        end
        base = 2.0 + pair_effect + shift;
        E    = repmat(base, cells_per_sample, 1) + cell_sd * randn(cells_per_sample, nG);
        expr      = [expr; E];                                    %#ok<AGROW>
        pairID    = [pairID; repmat(pr, cells_per_sample, 1)];    %#ok<AGROW>
        isProband = [isProband; repmat(gtype, cells_per_sample, 1)]; %#ok<AGROW>
    end
end

S = struct('expr', expr, 'genes', {genes}, 'isSynthesis', isSyn, ...
           'pair', pairID, 'isProband', isProband);
end

function score = module_score(S)
% Per-cell module score: mean z-scored expression of the synthesis module
% minus that of the remodelling counter-module (Tirosh-style control pool).
Z  = (S.expr - mean(S.expr, 1)) ./ std(S.expr, 0, 1);
score = mean(Z(:,  S.isSynthesis), 2) - mean(Z(:, ~S.isSynthesis), 2);
end

function res = paired_module_test(S)
% One hypothesis test. Cells within a sample are not independent, so cells
% are aggregated to a per-sample mean before testing; the parent-child pair
% is the blocking factor, giving a paired test on n_pairs differences.
score  = module_score(S);
pairs  = unique(S.pair);
d      = zeros(numel(pairs), 1);
for i = 1:numel(pairs)
    sel     = S.pair == pairs(i);
    d(i)    = mean(score(sel & S.isProband == 1)) ...
            - mean(score(sel & S.isProband == 0));
end
n    = numel(d);
m    = mean(d);
sd   = std(d, 0, 1);
se   = sd / sqrt(n);
tval = m / se;
pval = 2 * (1 - tcdf_local(abs(tval), n - 1));
tcrit = tinv_local(0.975, n - 1);

res = struct('n_pairs', n, 'mean_difference', m, ...
             'ci95', [m - tcrit * se, m + tcrit * se], ...
             't', tval, 'p_value', pval, 'cohens_dz', m / sd);
end

function s = interpret_module_test(res, alpha)
if res.p_value >= alpha
    s = ['No coordinated change detected. UNINFORMATIVE rather than ' ...
         'negative: PNNs are a late postnatal structure and the profiled ' ...
         'ages may be too young to express the programme.'];
elseif res.mean_difference > 0
    s = ['Coordinated UPREGULATION of the synthesis module -> premature ' ...
         'matrix consolidation -> predicts a NARROWER therapeutic window ' ...
         'than the behavioural data suggest.'];
else
    s = ['Coordinated DOWNREGULATION of the synthesis module -> delayed ' ...
         'consolidation -> predicts a WIDER window; the more encouraging ' ...
         'result for patients currently being dosed.'];
end
end

% =====================================================================
% PART B helpers - synthetic cohort
% =====================================================================

function [X, y, names] = load_cohort(n, prevalence)
% SYNTHETIC cohort of children referred for global developmental delay.
% Replace this function with a real loader.
%
% Effect sizes are deliberate and documented: facial gestalt and
% hyperventilation carry specific signal, while milestone delays are
% shared with the comparison group and so discriminate only weakly.
if nargin < 1, n          = 900;  end
if nargin < 2, prevalence = 0.12; end

y = double(rand(n, 1) < prevalence);

age_assess   = min(max(34 + 14 * randn(n, 1), 6), 120);
age_concern  = min(max(11 +  4 * randn(n, 1), 1),  40);
sit_delay    = 3 + 2 * randn(n, 1) + 1.0 * y;
walk_delay   = 6 + 4 * randn(n, 1) + 3.0 * y;
words        = max(poissrnd_local(18, n) .* (1 - 0.45 * y), 0);
hypervent    = double(rand(n, 1) < (0.03 + 0.22 * y));
facies       = min(max(1.0 + 1.0 * randn(n, 1) + 1.0 * y, 0), 5);
ofc_z        = -0.4 + 1.0 * randn(n, 1) - 0.45 * y;
constipation = min(max(0.8 + 0.8 * randn(n, 1) + 0.5 * y, 0), 3);
seizures     = double(rand(n, 1) < (0.18 + 0.10 * y));
myopia       = double(rand(n, 1) < (0.10 + 0.14 * y));
hypotonia    = min(max(1.2 + 0.9 * randn(n, 1) + 0.4 * y, 0), 3);
ataxia       = double(rand(n, 1) < (0.12 + 0.18 * y));
happy        = double(rand(n, 1) < (0.25 + 0.16 * y));

X = [age_assess, age_concern, sit_delay, walk_delay, words, hypervent, ...
     facies, ofc_z, constipation, seizures, myopia, hypotonia, ataxia, happy];

names = {'age_months_at_assessment', 'age_months_first_concern', ...
         'sitting_delay_months', 'walking_delay_months', ...
         'expressive_words_count', 'hyperventilation_episodes', ...
         'distinctive_facies_score', 'microcephaly_z', ...
         'constipation_severity', 'seizures', 'myopia', ...
         'hypotonia_score', 'gait_ataxia', 'happy_demeanour'};

% realistic missingness in the two features that are often not recorded
for col = [5 8]
    X(rand(n, 1) < 0.08, col) = NaN;
end
end

% =====================================================================
% PART B helpers - model (no toolbox required)
% =====================================================================

function [Xs, mu, sg, med] = fit_preprocess(X)
% Median imputation then standardisation. Returns the fitted statistics so
% that the SAME transformation can be applied to a held-out fold.
med = nanmedian_local(X);
Xi  = X;
for j = 1:size(X, 2)
    Xi(isnan(Xi(:, j)), j) = med(j);
end
mu = mean(Xi, 1);
sg = std(Xi, 0, 1); sg(sg == 0) = 1;
Xs = (Xi - mu) ./ sg;
end

function Xs = apply_preprocess(X, mu, sg, med)
Xi = X;
for j = 1:size(X, 2)
    Xi(isnan(Xi(:, j)), j) = med(j);
end
Xs = (Xi - mu) ./ sg;
end

function beta = irls_logistic(X, y, lambda, maxit)
% L2-penalised logistic regression by iteratively reweighted least squares.
% The intercept is not penalised. Class weights balance the outcome, which
% matters at a 12% prevalence.
if nargin < 3, lambda = 1.0; end
if nargin < 4, maxit  = 100; end
[n, d] = size(X);
A      = [ones(n, 1), X];
beta   = zeros(d + 1, 1);

w1 = 0.5 / max(mean(y),     eps);     % balanced class weights
w0 = 0.5 / max(mean(1 - y), eps);
cw = y * w1 + (1 - y) * w0;

P = diag([0; lambda * ones(d, 1)]);   % no penalty on the intercept
for it = 1:maxit
    eta = A * beta;
    mu  = 1 ./ (1 + exp(-eta));
    W   = cw .* mu .* (1 - mu);
    W   = max(W, 1e-9);
    z   = eta + (y - mu) ./ max(mu .* (1 - mu), 1e-9);
    H   = A' * (W .* A) + P;
    g   = A' * (W .* z);
    newb = H \ g;
    if max(abs(newb - beta)) < 1e-10, beta = newb; break; end
    beta = newb;
end
end

function p = predict_logistic(X, beta)
p = 1 ./ (1 + exp(-([ones(size(X, 1), 1), X] * beta)));
end

function p = cross_val_logistic(X, y, k)
% Stratified k-fold out-of-fold predictions. Preprocessing is fitted on the
% training fold only, so no information leaks from the held-out fold.
n    = size(X, 1);
fold = stratified_folds(y, k);
p    = zeros(n, 1);
for f = 1:k
    te = fold == f;  tr = ~te;
    [Xtr, mu, sg, med] = fit_preprocess(X(tr, :));
    beta   = irls_logistic(Xtr, y(tr));
    p(te)  = predict_logistic(apply_preprocess(X(te, :), mu, sg, med), beta);
end
end

function fold = stratified_folds(y, k)
fold = zeros(size(y));
for cls = [0 1]
    idx = find(y == cls);
    idx = idx(randperm(numel(idx)));
    fold(idx) = mod(0:numel(idx) - 1, k) + 1;
end
end

% =====================================================================
% PART B helpers - metrics
% =====================================================================

function a = auc_roc(y, p)
% AUC via the Mann-Whitney U statistic, with ties handled by mid-ranks.
r   = tiedrank_local(p);
n1  = sum(y == 1); n0 = sum(y == 0);
a   = (sum(r(y == 1)) - n1 * (n1 + 1) / 2) / (n1 * n0);
end

function a = auc_pr(y, p)
% Average precision: precision weighted by the increase in recall. Only the
% LAST index of each group of tied scores is kept, because a threshold
% cannot separate equal scores; without this the estimate is optimistic.
[ps, ord] = sort(p, 'descend');
yy   = y(ord);
tp   = cumsum(yy);
nn   = (1:numel(yy))';
keep = [diff(ps) ~= 0; true];
prec = tp(keep) ./ nn(keep);
rec  = tp(keep) / max(sum(y), 1);
a    = sum(prec .* [rec(1); diff(rec)]);
end

function [fpr, tpr] = roc_points(y, p)
[~, ord] = sort(p, 'descend');
yy  = y(ord);
tp  = [0; cumsum(yy)];
fp  = [0; cumsum(1 - yy)];
tpr = tp / max(sum(y), 1);
fpr = fp / max(sum(1 - y), 1);
end

function m = operating_point(y, p, thresh)
pred = p >= thresh;
tp = sum(pred == 1 & y == 1);
fp = sum(pred == 1 & y == 0);
tn = sum(pred == 0 & y == 0);
fn = sum(pred == 0 & y == 1);
m = struct('sens', tp / max(tp + fn, 1), 'spec', tn / max(tn + fp, 1), ...
           'ppv',  tp / max(tp + fp, 1), 'npv',  tn / max(tn + fn, 1), ...
           'tests_per_case', (tp + fp) / max(tp, 1));
end

function [mean_pred, frac_pos] = calibration_points(y, p, nbins)
% Quantile-binned calibration curve.
edges = quantile_local(p, linspace(0, 1, nbins + 1));
edges = unique(edges);
mean_pred = []; frac_pos = [];
for i = 1:numel(edges) - 1
    if i == numel(edges) - 1
        sel = p >= edges(i) & p <= edges(i + 1);
    else
        sel = p >= edges(i) & p < edges(i + 1);
    end
    if any(sel)
        mean_pred(end + 1) = mean(p(sel));   %#ok<AGROW>
        frac_pos(end + 1)  = mean(y(sel));   %#ok<AGROW>
    end
end
end

% =====================================================================
% toolbox-free statistical utilities
% =====================================================================

function p = tcdf_local(t, v)
% Student t CDF via the regularised incomplete beta function.
x = v ./ (v + t.^2);
p = 1 - 0.5 * betainc(x, v / 2, 0.5);
p(t < 0) = 1 - p(t < 0);
end

function t = tinv_local(prob, v)
% Student t quantile by bisection on tcdf_local (robust, no toolbox).
lo = -1e3; hi = 1e3;
for i = 1:200
    mid = (lo + hi) / 2;
    if tcdf_local(mid, v) < prob, lo = mid; else, hi = mid; end
end
t = (lo + hi) / 2;
end

function r = tiedrank_local(x)
[~, ord] = sort(x);
r0(ord)  = 1:numel(x);
r        = r0(:);
ux       = unique(x);
for i = 1:numel(ux)
    sel = (x == ux(i));
    if sum(sel) > 1, r(sel) = mean(r(sel)); end
end
end

function m = nanmedian_local(X)
m = zeros(1, size(X, 2));
for j = 1:size(X, 2)
    col  = X(~isnan(X(:, j)), j);
    m(j) = median(col);
end
end

function q = quantile_local(x, probs)
x = sort(x(:));
n = numel(x);
h = (n - 1) * probs + 1;
lo = floor(h); hi = ceil(h);
lo = min(max(lo, 1), n); hi = min(max(hi, 1), n);
q = x(lo) + (h(:) - lo(:)) .* (x(hi) - x(lo));
q = q(:)';
end

function k = poissrnd_local(lambda, n)
% Knuth's algorithm; adequate for the small lambda used here and avoids a
% Statistics Toolbox dependency.
L = exp(-lambda);
k = zeros(n, 1);
for i = 1:n
    kk = 0; pp = 1;
    while true
        pp = pp * rand();
        if pp <= L, break; end
        kk = kk + 1;
    end
    k(i) = kk;
end
end
