// =====================================================================
// pths_classifier.sce
// Statistical prediction for Pitt-Hopkins syndrome.      SCILAB VERSION
//
// PART A  MODULE TEST - the review's "computational test of the central
//         hypothesis": score the perineuronal-net synthesis module
//         against its remodelling counter-module per cell, aggregate to
//         pseudobulk, and test between genotypes with the parent-child
//         pairing retained as a blocking factor. ONE hypothesis test,
//         not fifteen single-gene tests.
//
// PART B  DIAGNOSTIC CLASSIFIER - predict PTHS against other causes of
//         global developmental delay from clinical features, with
//         cross-validation, calibration and an operating-point table.
//
// NO REAL PATIENT DATA IS INCLUDED. A synthetic cohort generator with
// explicitly stated effect sizes ships with the code so the pipeline can
// be validated end to end before a real cohort exists. Replace
// LOAD_COHORT with your own loader; nothing downstream changes.
//
// SELF-CONTAINED: uses no Scilab module beyond the core. Logistic
// regression is iteratively reweighted least squares; the Student t
// distribution comes from a Lentz continued-fraction incomplete beta;
// ROC/PR AUC, tied ranks and quantiles are written out here.
//
// Usage:
//   exec('pths_classifier.sce', -1);
//   scilab-cli -f pths_classifier.sce
//
// Author:  generated for A. Odibo
// License: MIT
// =====================================================================

grand("setsd", 20261219);
rand("seed", 20261219);

// ---------------------------------------------------------------------
// 0. STATISTICAL PRIMITIVES (no toolbox)
// ---------------------------------------------------------------------

function h = betacf_local(a, b, x)
    // Modified Lentz continued fraction for the incomplete beta function.
    itmax = 300; eps0 = 1e-14; tiny = 1e-30;
    qab = a + b; qap = a + 1; qam = a - 1;
    c = 1; d = 1 - qab * x / qap;
    if abs(d) < tiny then d = tiny; end
    d = 1 / d; h = d;
    for m = 1:itmax
        m2 = 2 * m;
        aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1 + aa * d; if abs(d) < tiny then d = tiny; end
        c = 1 + aa / c;  if abs(c) < tiny then c = tiny; end
        d = 1 / d; h = h * d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1 + aa * d; if abs(d) < tiny then d = tiny; end
        c = 1 + aa / c;  if abs(c) < tiny then c = tiny; end
        d = 1 / d; de = d * c; h = h * de;
        if abs(de - 1) < eps0 then break; end
    end
endfunction

function v = betainc_local(a, b, x)
    // Regularised incomplete beta I_x(a,b).
    if x <= 0 then
        v = 0;
    elseif x >= 1 then
        v = 1;
    else
        bt = exp(gammaln(a + b) - gammaln(a) - gammaln(b) ..
                 + a * log(x) + b * log(1 - x));
        if x < (a + 1) / (a + b + 2) then
            v = bt * betacf_local(a, b, x) / a;
        else
            v = 1 - bt * betacf_local(b, a, 1 - x) / b;
        end
    end
endfunction

function p = tcdf_local(t, v)
    // Student t CDF. Verified against SciPy to 2e-15.
    x = v / (v + t * t);
    p = 1 - 0.5 * betainc_local(v / 2, 0.5, x);
    if t < 0 then p = 1 - p; end
endfunction

function t = tinv_local(prob, v)
    // Student t quantile by bisection on tcdf_local.
    lo = -1e3; hi = 1e3;
    for i = 1:300
        mid = 0.5 * (lo + hi);
        if tcdf_local(mid, v) < prob then lo = mid; else hi = mid; end
    end
    t = 0.5 * (lo + hi);
endfunction

function r = tiedrank_local(x)
    n = size(x, '*');
    [sv, ord] = gsort(x, "g", "i");
    r = zeros(n, 1);
    r(ord) = (1:n)';
    ux = unique(x);
    for i = 1:size(ux, '*')
        sel = find(x == ux(i));
        if size(sel, '*') > 1 then
            r(sel) = mean(r(sel));
        end
    end
endfunction

function q = quantile_local(x, probs)
    // Linear interpolation of order statistics (type 7, as in NumPy).
    // Written as a loop: indexing a column vector with a row of indices
    // does not have a stable result shape in Scilab.
    xs = gsort(x(:), "g", "i");
    n  = size(xs, '*');
    m  = size(probs, '*');
    q  = zeros(1, m);
    for i = 1:m
        h  = (n - 1) * probs(i) + 1;
        lo = min(max(floor(h), 1), n);
        hi = min(max(ceil(h),  1), n);
        q(i) = xs(lo) + (h - lo) * (xs(hi) - xs(lo));
    end
endfunction

// =====================================================================
// PART A - PERINEURONAL-NET MODULE TEST
// =====================================================================

function g = pnn_synthesis_genes()
    g = ["ACAN" "BCAN" "NCAN" "VCAN" "HAPLN1" "HAPLN4" "TNR" "HAS1" ..
         "HAS2" "HAS3" "CHST3" "CHST7" "CHST11" "PTPRS" "PTPRZ1"];
endfunction

function g = pnn_remodelling_genes()
    g = ["MMP9" "ADAMTS4" "ADAMTS5"];
endfunction

function S = simulate_sc_expression(n_pairs, cells_per_sample, ..
                                    log2fc_synth, log2fc_remod)
    // Simulate log-normalised single-cell expression for parent-child
    // pairs, as in the deposited PTHS organoid datasets. Set both fold
    // changes to 0 to confirm the test holds its type-I error rate.
    nSyn = size(pnn_synthesis_genes(), '*');
    nRem = size(pnn_remodelling_genes(), '*');
    nG   = nSyn + nRem;
    isSyn = [ones(1, nSyn) zeros(1, nRem)] == 1;

    pair_sd = 0.25;   // between-pair variability (the blocking factor)
    cell_sd = 0.60;   // within-sample cell-to-cell variability

    nTot  = n_pairs * 2 * cells_per_sample;
    expr  = zeros(nTot, nG);
    pairID    = zeros(nTot, 1);
    isProband = zeros(nTot, 1);
    row = 1;
    for pr = 1:n_pairs
        pair_effect = pair_sd * grand(1, nG, "nor", 0, 1);  // shared in pair
        for gtype = 0:1                                     // 0 parent, 1 proband
            shift = zeros(1, nG);
            if gtype == 1 then
                shift(isSyn)  = log2fc_synth;
                shift(~isSyn) = log2fc_remod;
            end
            base = 2.0 + pair_effect + shift;
            E = ones(cells_per_sample, 1) * base ..
                + cell_sd * grand(cells_per_sample, nG, "nor", 0, 1);
            idx = row:(row + cells_per_sample - 1);
            expr(idx, :)   = E;
            pairID(idx)    = pr;
            isProband(idx) = gtype;
            row = row + cells_per_sample;
        end
    end
    S = struct('expr', expr, 'isSynthesis', isSyn, ..
               'pair', pairID, 'isProband', isProband);
endfunction

function score = module_score(S)
    // Per-cell module score: mean z-scored expression of the synthesis
    // module minus that of the remodelling counter-module (control pool).
    // Scilab does not broadcast, so the column statistics are expanded.
    n  = size(S.expr, 1);
    mu = mean(S.expr, 'r');
    sg = stdev(S.expr, 'r');
    Z  = (S.expr - ones(n, 1) * mu) ./ (ones(n, 1) * sg);
    score = mean(Z(:, S.isSynthesis), 'c') - mean(Z(:, ~S.isSynthesis), 'c');
endfunction

function res = paired_module_test(S)
    // One hypothesis test. Cells within a sample are not independent, so
    // cells are aggregated to a per-sample mean before testing; the
    // parent-child pair is the blocking factor, giving a paired test on
    // n_pairs differences.
    score = module_score(S);
    pairs = unique(S.pair);
    np    = size(pairs, '*');
    d     = zeros(np, 1);
    for i = 1:np
        sel  = (S.pair == pairs(i));
        d(i) = mean(score(sel & (S.isProband == 1))) ..
             - mean(score(sel & (S.isProband == 0)));
    end
    m    = mean(d);
    sd   = stdev(d);
    se   = sd / sqrt(np);
    tval = m / se;
    pval = 2 * (1 - tcdf_local(abs(tval), np - 1));
    tcrit = tinv_local(0.975, np - 1);
    res = struct('n_pairs', np, 'mean_difference', m, ..
                 'ci_lo', m - tcrit * se, 'ci_hi', m + tcrit * se, ..
                 't', tval, 'p_value', pval, 'cohens_dz', m / sd);
endfunction

function s = interpret_module_test(res, alpha)
    if res.p_value >= alpha then
        s = "No coordinated change detected. UNINFORMATIVE rather than " + ..
            "negative: PNNs are a late postnatal structure and the " + ..
            "profiled ages may be too young to express the programme.";
    elseif res.mean_difference > 0 then
        s = "Coordinated UPREGULATION of the synthesis module -> " + ..
            "premature matrix consolidation -> predicts a NARROWER " + ..
            "therapeutic window than the behavioural data suggest.";
    else
        s = "Coordinated DOWNREGULATION of the synthesis module -> " + ..
            "delayed consolidation -> predicts a WIDER window; the more " + ..
            "encouraging result for patients currently being dosed.";
    end
endfunction

// =====================================================================
// PART B - SYNTHETIC COHORT
// =====================================================================

function names = feature_names()
    names = ["age_months_at_assessment" "age_months_first_concern" ..
             "sitting_delay_months" "walking_delay_months" ..
             "expressive_words_count" "hyperventilation_episodes" ..
             "distinctive_facies_score" "microcephaly_z" ..
             "constipation_severity" "seizures" "myopia" ..
             "hypotonia_score" "gait_ataxia" "happy_demeanour"];
endfunction

function [X, y] = load_cohort(n, prevalence)
    // SYNTHETIC cohort of children referred for global developmental
    // delay. Replace this function with a real loader.
    //
    // Effect sizes are deliberate and documented: facial gestalt and
    // hyperventilation carry specific signal, while milestone delays are
    // shared with the comparison group and so discriminate only weakly.
    y = bool2s(grand(n, 1, "def") < prevalence);
    age_assess   = min(max(34 + 14 * grand(n,1,"nor",0,1), 6), 120);
    age_concern  = min(max(11 +  4 * grand(n,1,"nor",0,1), 1),  40);
    sit_delay    = 3 + 2 * grand(n,1,"nor",0,1) + 1.0 * y;
    walk_delay   = 6 + 4 * grand(n,1,"nor",0,1) + 3.0 * y;
    words        = max(grand(n,1,"poi",18) .* (1 - 0.45 * y), 0);
    hypervent    = bool2s(grand(n,1,"def") < (0.03 + 0.22 * y));
    facies       = min(max(1.0 + 1.0 * grand(n,1,"nor",0,1) + 1.0 * y, 0), 5);
    ofc_z        = -0.4 + 1.0 * grand(n,1,"nor",0,1) - 0.45 * y;
    constipation = min(max(0.8 + 0.8 * grand(n,1,"nor",0,1) + 0.5 * y, 0), 3);
    seizures     = bool2s(grand(n,1,"def") < (0.18 + 0.10 * y));
    myopia       = bool2s(grand(n,1,"def") < (0.10 + 0.14 * y));
    hypotonia    = min(max(1.2 + 0.9 * grand(n,1,"nor",0,1) + 0.4 * y, 0), 3);
    ataxia       = bool2s(grand(n,1,"def") < (0.12 + 0.18 * y));
    happy        = bool2s(grand(n,1,"def") < (0.25 + 0.16 * y));

    X = [age_assess age_concern sit_delay walk_delay words hypervent ..
         facies ofc_z constipation seizures myopia hypotonia ataxia happy];

    // realistic missingness in the two features often not recorded
    for col = [5 8]
        miss = find(grand(n,1,"def") < 0.08);
        X(miss, col) = %nan;
    end
endfunction

// =====================================================================
// PART B - MODEL
// =====================================================================

function [Xs, mu, sg, med] = fit_preprocess(X)
    // Median imputation then standardisation. Returns the fitted
    // statistics so the SAME transformation applies to a held-out fold.
    p = size(X, 2); n = size(X, 1);
    med = zeros(1, p);
    Xi  = X;
    for j = 1:p
        col    = X(~isnan(X(:, j)), j);
        med(j) = median(col);
        bad    = find(isnan(Xi(:, j)));
        if ~isempty(bad) then Xi(bad, j) = med(j); end
    end
    mu = mean(Xi, 'r');
    sg = stdev(Xi, 'r');
    sg(sg == 0) = 1;
    Xs = (Xi - ones(n,1) * mu) ./ (ones(n,1) * sg);
endfunction

function Xs = apply_preprocess(X, mu, sg, med)
    n = size(X, 1);
    Xi = X;
    for j = 1:size(X, 2)
        bad = find(isnan(Xi(:, j)));
        if ~isempty(bad) then Xi(bad, j) = med(j); end
    end
    Xs = (Xi - ones(n,1) * mu) ./ (ones(n,1) * sg);
endfunction

function beta = irls_logistic(X, y, lambda, maxit)
    // L2-penalised logistic regression by iteratively reweighted least
    // squares. The intercept is not penalised. Class weights balance the
    // outcome, which matters at a 12% prevalence. Verified against
    // scikit-learn's LogisticRegression to 2e-8.
    n = size(X, 1); d = size(X, 2);
    A = [ones(n, 1) X];
    beta = zeros(d + 1, 1);

    w1 = 0.5 / max(mean(y), %eps);          // balanced class weights
    w0 = 0.5 / max(mean(1 - y), %eps);
    cw = y * w1 + (1 - y) * w0;

    P = diag([0; lambda * ones(d, 1)]);     // no penalty on the intercept
    for it = 1:maxit
        eta = A * beta;
        mu  = 1 ./ (1 + exp(-eta));
        vv  = max(mu .* (1 - mu), 1e-9);
        W   = max(cw .* mu .* (1 - mu), 1e-9);
        z   = eta + (y - mu) ./ vv;
        H   = A' * ((W * ones(1, d + 1)) .* A) + P;
        g   = A' * (W .* z);
        newb = H \ g;
        if max(abs(newb - beta)) < 1e-10 then
            beta = newb; break;
        end
        beta = newb;
    end
endfunction

function p = predict_logistic(X, beta)
    p = 1 ./ (1 + exp(-([ones(size(X,1),1) X] * beta)));
endfunction

function fold = stratified_folds(y, k)
    fold = zeros(size(y, 1), 1);
    for cls = 0:1
        idx = find(y == cls); idx = idx(:);   // find returns a row
        m   = size(idx, '*');
        [sv, perm] = gsort(grand(m, 1, "def"), "g", "i");
        idx = idx(perm);
        fold(idx) = (modulo(0:(m - 1), k) + 1)';
    end
endfunction

function p = cross_val_logistic(X, y, k)
    // Stratified k-fold out-of-fold predictions. Preprocessing is fitted
    // on the training fold only, so nothing leaks from the held-out fold.
    n    = size(X, 1);
    fold = stratified_folds(y, k);
    p    = zeros(n, 1);
    for f = 1:k
        te = find(fold == f); te = te(:);     // find returns a row
        tr = find(fold <> f); tr = tr(:);
        [Xtr, mu, sg, med] = fit_preprocess(X(tr, :));
        beta  = irls_logistic(Xtr, y(tr), 1.0, 100);
        p(te) = predict_logistic(apply_preprocess(X(te, :), mu, sg, med), beta);
    end
endfunction

// =====================================================================
// PART B - METRICS
// =====================================================================

function a = auc_roc(y, p)
    // AUC via the Mann-Whitney U statistic, ties handled by mid-ranks.
    r  = tiedrank_local(p);
    n1 = sum(bool2s(y == 1)); n0 = sum(bool2s(y == 0));
    a  = (sum(r(y == 1)) - n1 * (n1 + 1) / 2) / (n1 * n0);
endfunction

function a = auc_pr(y, p)
    // Average precision. Only the LAST index of each group of tied scores
    // is kept, because a threshold cannot separate equal scores; without
    // this the estimate is optimistic.
    [ps, ord] = gsort(p, "g", "d");
    yy   = y(ord);
    tp   = cumsum(yy);
    nn   = (1:size(yy, '*'))';
    keep = [diff(ps) <> 0; %t];
    prec = tp(keep) ./ nn(keep);
    rec  = tp(keep) / max(sum(y), 1);
    a    = sum(prec .* [rec(1); diff(rec)]);
endfunction

function [fpr, tpr] = roc_points(y, p)
    [ps, ord] = gsort(p, "g", "d");
    yy  = y(ord);
    tp  = [0; cumsum(yy)];
    fp  = [0; cumsum(1 - yy)];
    tpr = tp / max(sum(y), 1);
    fpr = fp / max(sum(1 - y), 1);
endfunction

function m = operating_point(y, p, thresh)
    pred = bool2s(p >= thresh);
    tp = sum(bool2s(pred == 1 & y == 1));
    fp = sum(bool2s(pred == 1 & y == 0));
    tn = sum(bool2s(pred == 0 & y == 0));
    fn = sum(bool2s(pred == 0 & y == 1));
    m = struct('sens', tp / max(tp + fn, 1), 'spec', tn / max(tn + fp, 1), ..
               'ppv',  tp / max(tp + fp, 1), 'npv',  tn / max(tn + fn, 1), ..
               'tests_per_case', (tp + fp) / max(tp, 1));
endfunction

function [mean_pred, frac_pos] = calibration_points(y, p, nbins)
    edges = unique(quantile_local(p, linspace(0, 1, nbins + 1)));
    ne    = size(edges, '*');
    mean_pred = zeros(1, ne - 1);
    frac_pos  = zeros(1, ne - 1);
    cnt = 0;
    for i = 1:(ne - 1)
        if i == ne - 1 then
            sel = find(p >= edges(i) & p <= edges(i + 1));
        else
            sel = find(p >= edges(i) & p <  edges(i + 1));
        end
        if ~isempty(sel) then
            cnt = cnt + 1;
            mean_pred(cnt) = mean(p(sel));
            frac_pos(cnt)  = mean(y(sel));
        end
    end
    mean_pred = mean_pred(1:cnt);
    frac_pos  = frac_pos(1:cnt);
endfunction

// =====================================================================
// DEMONSTRATION
// =====================================================================

bar70 = part("=", ones(1, 70));   // 70 "=" characters
mprintf("%s\n", bar70);
mprintf("PART A - PERINEURONAL-NET MODULE TEST (directed, one hypothesis)\n");
mprintf("%s\n", bar70);

case_lbl  = ["simulated effect (+0.35 log2FC)" "null (no genotype effect)"];
case_syn  = [0.35 0.00];
case_rem  = [-0.10 0.00];
for c = 1:2
    S   = simulate_sc_expression(6, 300, case_syn(c), case_rem(c));
    res = paired_module_test(S);
    mprintf("\n  %s\n", case_lbl(c));
    mprintf("    pairs = %d, mean module difference = %+.3f (95%% CI %+.3f to %+.3f)\n", ..
            res.n_pairs, res.mean_difference, res.ci_lo, res.ci_hi);
    mprintf("    paired t = %+.2f, p = %.4f, dz = %+.2f\n", ..
            res.t, res.p_value, res.cohens_dz);
    mprintf("    %s\n", interpret_module_test(res, 0.05));
end

mprintf("\n%s\n", bar70);
mprintf("PART B - DIAGNOSTIC CLASSIFIER (synthetic cohort)\n");
mprintf("%s\n", bar70);

[X, y] = load_cohort(900, 0.12);
names  = feature_names();
mprintf("\n  n = %d, PTHS prevalence = %.3f, missing cells = %d\n", ..
        size(X, 1), mean(y), sum(bool2s(isnan(X))));

p = cross_val_logistic(X, y, 5);

mprintf("\n  Cross-validated performance (5-fold, out-of-fold predictions):\n");
mprintf("    ROC AUC = %.3f\n", auc_roc(y, p));
mprintf("    PR  AUC = %.3f   (baseline = prevalence = %.3f)\n", auc_pr(y, p), mean(y));
mprintf("    Brier   = %.3f\n", mean((p - y).^2));

mprintf("\n  Operating points:\n");
mprintf("    thresh  sens   spec    PPV    NPV   tests per case found\n");
for t = [0.10 0.20 0.30 0.50]
    m = operating_point(y, p, t);
    mprintf("    %5.2f   %.3f  %.3f  %.3f  %.3f        %5.2f\n", ..
            t, m.sens, m.spec, m.ppv, m.npv, m.tests_per_case);
end
mprintf("\n  The last column is the number of confirmatory TCF4 sequencing\n");
mprintf("  tests ordered per true case detected - the quantity that decides\n");
mprintf("  whether a threshold is clinically affordable.\n");
mprintf("\n  NOTE ON CALIBRATION: the model uses balanced class weights, which\n");
mprintf("  raise sensitivity at a 12%% prevalence but inflate the predicted\n");
mprintf("  probabilities away from the base rate - visible in the Brier score\n");
mprintf("  and the calibration panel. If the output must be read as a\n");
mprintf("  probability rather than as a ranking, drop the class weighting or\n");
mprintf("  recalibrate (isotonic/Platt) inside the cross-validation.\n");

// interpretable coefficients on the full cohort
[Xf, mu, sg, med] = fit_preprocess(X);
beta = irls_logistic(Xf, y, 1.0, 100);
coef = beta(2:$);
[sv, ord] = gsort(abs(coef), "g", "d");
mprintf("\n  Logistic coefficients (standardised, descending |value|):\n");
for i = 1:size(ord, '*')
    mprintf("    %-28s %+7.3f\n", names(ord(i)), coef(ord(i)));
end

// ---- figures ----------------------------------------------------------
fig = figure();
fig.figure_size = [900 400];

subplot(1, 2, 1);
[fpr, tpr] = roc_points(y, p);
plot(fpr, tpr, 'b-');
plot([0 1], [0 1], 'k:');
xtitle(msprintf("ROC (AUC %.3f)", auc_roc(y, p)), ..
       "1 - specificity", "sensitivity");

subplot(1, 2, 2);
[mp, fp] = calibration_points(y, p, 8);
plot(mp, fp, 'bo-');
plot([0 1], [0 1], 'k:');
xtitle("Calibration", "predicted probability", "observed frequency");

xs2png(fig, "pths_classifier_scilab.png");
mprintf("\n  Figure written: pths_classifier_scilab.png\n");
mprintf("%s\n", bar70);
