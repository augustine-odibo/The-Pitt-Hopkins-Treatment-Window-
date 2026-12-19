"""
pths_classifier.py
==================
Two prediction problems from the Pitt-Hopkins review that are statistical
rather than mechanistic:

A. MODULE TEST  - the review's "computational test of the central
   hypothesis": score the perineuronal-net synthesis module against its
   remodelling counter-module per cell, and test between genotypes with
   the parent-child pairing retained as a blocking factor. One aggregate
   test, not fifteen single-gene tests.

B. DIAGNOSTIC CLASSIFIER - predict PTHS vs. other causes of global
   developmental delay from clinical features, with honest cross-
   validation, calibration and a decision-curve style threshold report.

NO REAL PATIENT DATA IS INCLUDED. The classifier ships with a synthetic
cohort generator whose effect sizes are stated explicitly, so the
pipeline can be validated end-to-end before a real cohort exists.
Replace `load_cohort()` with your own loader; nothing downstream changes.

Usage
-----
    python pths_classifier.py

Requires: numpy, pandas, scipy, scikit-learn, matplotlib
License:  MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             roc_curve, brier_score_loss, confusion_matrix)
from sklearn.calibration import calibration_curve

RNG = np.random.default_rng(20261219)

# ---------------------------------------------------------------------
# PART A. PERINEURONAL-NET MODULE TEST
# ---------------------------------------------------------------------

PNN_SYNTHESIS = ["ACAN", "BCAN", "NCAN", "VCAN", "HAPLN1", "HAPLN4", "TNR",
                 "HAS1", "HAS2", "HAS3", "CHST3", "CHST7", "CHST11",
                 "PTPRS", "PTPRZ1"]
PNN_REMODELLING = ["MMP9", "ADAMTS4", "ADAMTS5"]


def simulate_sc_expression(n_pairs: int = 6, cells_per_sample: int = 300,
                           log2fc_synthesis: float = 0.35,
                           log2fc_remodelling: float = -0.10,
                           pair_sd: float = 0.25,
                           cell_sd: float = 0.60) -> pd.DataFrame:
    """Simulate log-normalised single-cell expression for parent-child
    pairs, as in the deposited PTHS organoid datasets.

    `log2fc_synthesis` is the coordinated genotype effect on the PNN
    synthesis module. Set it to 0.0 to confirm the test holds its type-I
    error rate.
    """
    genes = PNN_SYNTHESIS + PNN_REMODELLING
    rows = []
    for pair in range(n_pairs):
        pair_effect = RNG.normal(0.0, pair_sd, size=len(genes))   # blocking
        for genotype in ("parent", "proband"):
            shift = np.array(
                [log2fc_synthesis if g in PNN_SYNTHESIS else log2fc_remodelling
                 for g in genes]) if genotype == "proband" else np.zeros(len(genes))
            base = 2.0 + pair_effect + shift
            expr = RNG.normal(base, cell_sd, size=(cells_per_sample, len(genes)))
            df = pd.DataFrame(expr, columns=genes)
            df["pair"] = pair
            df["genotype"] = genotype
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def module_score(df: pd.DataFrame, genes: list[str],
                 control_pool: list[str] | None = None) -> np.ndarray:
    """Per-cell module score: mean z-scored expression of the module
    genes, minus that of a control pool if supplied (Tirosh-style)."""
    present = [g for g in genes if g in df.columns]
    if not present:
        raise ValueError("none of the module genes are in the matrix")
    z = (df[present] - df[present].mean()) / df[present].std(ddof=0)
    score = z.mean(axis=1).to_numpy()
    if control_pool:
        cp = [g for g in control_pool if g in df.columns]
        if cp:
            zc = (df[cp] - df[cp].mean()) / df[cp].std(ddof=0)
            score = score - zc.mean(axis=1).to_numpy()
    return score


def paired_module_test(df: pd.DataFrame) -> dict:
    """One hypothesis test. Cells are aggregated to a per-sample mean
    (pseudobulk) before testing, because cells within a sample are not
    independent; the parent-child pair is the blocking factor, so the
    test is a paired t-test on 2 * n_pairs aggregated values."""
    df = df.copy()
    df["synth"] = module_score(df, PNN_SYNTHESIS, control_pool=PNN_REMODELLING)
    agg = df.groupby(["pair", "genotype"])["synth"].mean().unstack("genotype")
    diff = agg["proband"] - agg["parent"]
    t, p = stats.ttest_rel(agg["proband"], agg["parent"])
    d = diff.mean() / diff.std(ddof=1)
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(),
                          scale=stats.sem(diff))
    return {"n_pairs": int(len(diff)), "mean_difference": float(diff.mean()),
            "ci95": (float(ci[0]), float(ci[1])), "t": float(t),
            "p_value": float(p), "cohens_dz": float(d)}


def interpret_module_test(res: dict, alpha: float = 0.05) -> str:
    if res["p_value"] >= alpha:
        return ("No coordinated change detected. UNINFORMATIVE rather than "
                "negative: PNNs are a late postnatal structure and the "
                "profiled ages may be too young to express the programme.")
    if res["mean_difference"] > 0:
        return ("Coordinated UPREGULATION of the synthesis module -> "
                "premature matrix consolidation -> predicts a NARROWER "
                "therapeutic window than the behavioural data suggest.")
    return ("Coordinated DOWNREGULATION of the synthesis module -> delayed "
            "consolidation -> predicts a WIDER window; the more encouraging "
            "result for patients currently being dosed.")


# ---------------------------------------------------------------------
# PART B. DIAGNOSTIC CLASSIFIER
# ---------------------------------------------------------------------

FEATURES = [
    "age_months_at_assessment",
    "age_months_first_concern",
    "sitting_delay_months",       # months beyond the 97th centile
    "walking_delay_months",
    "expressive_words_count",     # at 24 months
    "hyperventilation_episodes",  # 0/1 - highly specific to PTHS
    "distinctive_facies_score",   # 0-5 clinician gestalt
    "microcephaly_z",             # OFC z-score
    "constipation_severity",      # 0-3
    "seizures",                   # 0/1
    "myopia",                     # 0/1
    "hypotonia_score",            # 0-3
    "gait_ataxia",                # 0/1
    "happy_demeanour",            # 0/1
]


def load_cohort(n: int = 900, prevalence: float = 0.12) -> pd.DataFrame:
    """SYNTHETIC cohort of children referred for global developmental
    delay. Replace this function with a real loader.

    Effect sizes are deliberate and documented: hyperventilation and
    facial gestalt carry most of the signal, consistent with the clinical
    literature; milestone delays are shared with the comparison group and
    therefore weakly discriminating.
    """
    y = RNG.random(n) < prevalence
    X = pd.DataFrame(index=range(n))
    X["age_months_at_assessment"] = RNG.normal(34, 14, n).clip(6, 120)
    X["age_months_first_concern"] = RNG.normal(11, 4, n).clip(1, 40)
    X["sitting_delay_months"] = RNG.normal(3, 2, n) + 1.0 * y
    X["walking_delay_months"] = RNG.normal(6, 4, n) + 3.0 * y
    X["expressive_words_count"] = (RNG.poisson(18, n) * (1 - 0.45 * y)).clip(0)
    X["hyperventilation_episodes"] = (RNG.random(n) < (0.03 + 0.22 * y)).astype(int)
    X["distinctive_facies_score"] = (RNG.normal(1.0, 1.0, n) + 1.0 * y).clip(0, 5)
    X["microcephaly_z"] = RNG.normal(-0.4, 1.0, n) - 0.45 * y
    X["constipation_severity"] = (RNG.normal(0.8, 0.8, n) + 0.5 * y).clip(0, 3)
    X["seizures"] = (RNG.random(n) < (0.18 + 0.10 * y)).astype(int)
    X["myopia"] = (RNG.random(n) < (0.10 + 0.14 * y)).astype(int)
    X["hypotonia_score"] = (RNG.normal(1.2, 0.9, n) + 0.4 * y).clip(0, 3)
    X["gait_ataxia"] = (RNG.random(n) < (0.12 + 0.18 * y)).astype(int)
    X["happy_demeanour"] = (RNG.random(n) < (0.25 + 0.16 * y)).astype(int)
    # realistic missingness
    for col in ("expressive_words_count", "microcephaly_z"):
        X.loc[RNG.random(n) < 0.08, col] = np.nan
    X["PTHS"] = y.astype(int)
    return X


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000,
                                       class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=600, min_samples_leaf=5,
                                           class_weight="balanced_subsample",
                                           random_state=0, n_jobs=-1)),
        ]),
    }


def evaluate(X: pd.DataFrame, y: np.ndarray, models: dict[str, Pipeline],
             n_splits: int = 5) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    out, preds = [], {}
    for name, pipe in models.items():
        p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        preds[name] = p
        out.append({
            "model": name,
            "ROC_AUC": roc_auc_score(y, p),
            "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p),
            "baseline_PR": y.mean(),
        })
    return pd.DataFrame(out).set_index("model"), preds


def threshold_table(y: np.ndarray, p: np.ndarray,
                    thresholds=(0.10, 0.20, 0.30, 0.50)) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
        rows.append({
            "threshold": t,
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "PPV": tp / max(tp + fp, 1),
            "NPV": tn / max(tn + fn, 1),
            "tests_per_case_found": (tp + fp) / max(tp, 1),
        })
    return pd.DataFrame(rows).set_index("threshold")


def _demo() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("PART A - PERINEURONAL-NET MODULE TEST (directed, one hypothesis)")
    print("=" * 70)
    for label, fc, fcr in (("simulated effect (+0.35 log2FC)", 0.35, -0.10),
                           ("null (no genotype effect)", 0.0, 0.0)):
        df = simulate_sc_expression(log2fc_synthesis=fc,
                                    log2fc_remodelling=fcr)
        res = paired_module_test(df)
        print(f"\n  {label}")
        print(f"    pairs = {res['n_pairs']}, mean module difference = "
              f"{res['mean_difference']:+.3f} "
              f"(95% CI {res['ci95'][0]:+.3f} to {res['ci95'][1]:+.3f})")
        print(f"    paired t = {res['t']:+.2f}, p = {res['p_value']:.4f}, "
              f"dz = {res['cohens_dz']:+.2f}")
        print("   ", interpret_module_test(res))

    print("\n" + "=" * 70)
    print("PART B - DIAGNOSTIC CLASSIFIER (synthetic cohort)")
    print("=" * 70)
    data = load_cohort()
    X, y = data[FEATURES], data["PTHS"].to_numpy()
    print(f"\n  n = {len(X)}, PTHS prevalence = {y.mean():.3f}, "
          f"missing cells = {int(X.isna().sum().sum())}")

    metrics, preds = evaluate(X, y, build_models())
    print("\n  Cross-validated performance (5-fold, out-of-fold predictions):")
    print(metrics.round(3).to_string())

    best = metrics["ROC_AUC"].idxmax()
    p = preds[best]
    print(f"\n  Operating points for '{best}':")
    print(threshold_table(y, p).round(3).to_string())
    print("\n  'tests_per_case_found' is the number of confirmatory TCF4")
    print("  sequencing tests ordered per true case detected - the quantity")
    print("  that decides whether a threshold is clinically affordable.")
    print("\n  NOTE ON CALIBRATION: both models use balanced class weights,")
    print("  which raises sensitivity at a 12% prevalence but inflates the")
    print("  predicted probabilities away from the base rate. The Brier score")
    print("  and the calibration curve show this. If you need the output read")
    print("  as a probability rather than as a ranking, either drop the class")
    print("  weighting or wrap the pipeline in CalibratedClassifierCV")
    print("  (method='isotonic', fitted inside the cross-validation).")

    # coefficients of the interpretable model
    lr = build_models()["logistic"].fit(X, y)
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=FEATURES)
    print("\n  Logistic coefficients (standardised, descending |value|):")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index)
          .round(3).to_string())

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for name, pp in preds.items():
        fpr, tpr, _ = roc_curve(y, pp)
        ax[0].plot(fpr, tpr, lw=2,
                   label=f"{name} (AUC {roc_auc_score(y, pp):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity")
    ax[0].set_title("ROC"); ax[0].legend(frameon=False, fontsize=8)

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[1].plot(mean_pred, frac_pos, "o-", lw=2)
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[1].set_xlabel("predicted probability"); ax[1].set_ylabel("observed frequency")
    ax[1].set_title(f"Calibration ({best})")

    top = coef.reindex(coef.abs().sort_values().index)[-8:]
    ax[2].barh(top.index, top.values, color="steelblue")
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].set_title("Standardised logistic coefficients")
    ax[2].tick_params(labelsize=8)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("pths_classifier.png", dpi=200)
    print("\n  Figure written: pths_classifier.png")
    print("=" * 70)


if __name__ == "__main__":
    _demo()
