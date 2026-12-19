# Pitt-Hopkins prediction toolkit

Code accompanying *"Why The Pitt-Hopkins Treatment Window Is A Biomaterials
Problem"* (A. Odibo). Two prediction problems, each implemented twice.

| File | Language | Contents |
|---|---|---|
| `pths_predict.py` | Python | Mechanistic window model, Eqs. 1–13 |
| `pths_predict.m` | MATLAB | Same, base MATLAB only |
| `pths_predict.sce` | Scilab | Same, core Scilab only |
| `pths_classifier.py` | Python | PNN module test + diagnostic classifier |
| `pths_classifier.m` | MATLAB | Same, **no toolboxes required** |
| `pths_classifier.sce` | Scilab | Same, **core Scilab only** |

Run:

```
python pths_predict.py                 # Python
pths_predict                           # MATLAB
exec('pths_predict.sce', -1);          # Scilab console
scilab-cli -f pths_predict.sce         # Scilab shell
```

Each prints a full demonstration and writes a figure.

---

## 1. Mechanistic window model (`pths_predict`)

| Module | Equations | What it predicts |
|---|---|---|
| `AutoregulationModel` | 1–3 | TCF4 steady state and the fraction of vector-dose variability transmitted to protein, `S = 2/(4+n)` |
| `TransportModel` | 4–7 | Enzyme penetration depth and the centre/surface concentration of a spherical target |
| `WindowModel` | — | PNN + myelin gated plastic capacity, and predicted rescue vs. age at restoration |
| `EnzymeSchedule` | — | Transient PNN digestion, coupled to the transport model's spatial coverage |
| `overlap_benefit` | 8–9 | The ordering constraint: benefit vs. the offset between TCF4 restoration and enzyme action |
| `motif_expected_occurrences` | 10–11 | E-box information content and chance genomic occurrences |
| `sample_size_per_group` | 13 | N per group for the gate-1 PNN staining experiment |
| `ifn_pulse` | 12 | Incoherent feedforward enzyme pulse width |

Reproduces the review's tabulated values exactly: penetration depths
0.78 / 1.56 / 2.70 / 4.13 mm at t½ = 6 h / 24 h / 72 h / 7 d; coverage
0.98 / 0.82 / 0.60 at R = 1 / 3 / 5 mm; ordering benefit 100 / 92 / 69 / 42 / 25 %
at offsets −14 / −7 / 0 / +7 / +14 d; 1.5 M and 3 M chance occurrences for
CAGCTG and CAKCTG; N = 28 / 16 / 11 / 7 per group at 15 / 20 / 25 / 30 % effect.

### Two modelling choices worth knowing about

**Rescue uses plasticity integrated over a treatment horizon, not its
instantaneous value.** Reorganisation takes weeks, so
`R(a) = R_max · [ (1/H)∫ₐ^{a+H} P(t)dt ]^γ` with `H = 28 d`. Scoring
plasticity at the single instant of dosing makes an enzyme delivered on the
day of dosing have zero effect, which is an artefact of the discretisation
rather than biology.

**Calibration fits `k_pnn`, `γ` and `R_max` to the postnatal reinstatement
anchors `{P1: 0.70, P21: 0.10, P30: 0.05}` with `t50` held at its literature
value.** `delta_t50_days` — the genotype shift in net closure — is *never*
fitted, because it is precisely the quantity the review identifies as
unmeasured (gate 1). Set it by hand to explore scenarios:

```python
wt = WindowModel().calibrate({1.0: 0.70, 21.0: 0.10, 30.0: 0.05})
premature = WindowModel(**{**wt.as_dict(), "delta_t50_days": -5.0})
```

Embryonic reinstatement is **out of scope**: it prevents rather than reverses
the phenotype, and is reported only as the ceiling `R_max`.

### What is fitted vs. assumed

Everything in review Table 5 is an order-of-magnitude assumption and is
exposed as a keyword argument / struct field. The parameters that would most
change the conclusions, in order: `delta_t50_days` (gate-1 staining), the
Hill coefficient `n` of TCF4 autorepression (microE5-box series), `tau_P`
(net reconstitution time course), and the enzyme half-life in tissue rather
than buffer.

---

## 2. Module test and diagnostic classifier (`pths_classifier`)

**Part A — the PNN module test.** Implements the review's directed test:
one aggregate score from the lectican/link-protein/sulfotransferase synthesis
module, minus a remodelling counter-module (MMP9, ADAMTS4/5), tested between
genotypes with the parent–child pair as a blocking factor. Cells are
aggregated to a per-sample mean before testing, because cells within a sample
are not independent — testing on individual cells inflates the type-I error
rate severely. The shipped simulator confirms the test holds its nominal
error rate under the null (p ≈ 0.28) and detects a +0.35 log2FC coordinated
shift. Interpretation follows the review: up = narrower window, down = wider
window, no change = **uninformative, not negative**, because organoids at the
profiled ages may be too young to express the programme.

**Part B — the diagnostic classifier.** PTHS vs. other global developmental
delay, with stratified 5-fold cross-validation, out-of-fold predictions,
median imputation and standardisation fitted *inside each training fold*, and
an operating-point table reporting `tests_per_case_found` — the number of
confirmatory TCF4 sequencing tests per true case detected.

> **The cohort is synthetic.** `load_cohort()` generates it with explicitly
> stated effect sizes so the pipeline can be validated end to end before real
> data exists. Replace that one function with your own loader; nothing
> downstream changes. The reported AUC (~0.97) is a property of the simulator,
> **not** evidence about real diagnostic performance.

Both models use balanced class weights, which raise sensitivity at 12 %
prevalence but inflate predicted probabilities away from the base rate — the
Brier score and calibration curve show this. For probabilities rather than
rankings, drop the weighting or recalibrate inside the cross-validation.

### MATLAB and Scilab implementation notes

`pths_classifier.m` requires **no toolboxes**. Logistic regression is
iteratively reweighted least squares, and the t-distribution, tied ranks,
ROC/PR AUC and quantiles are implemented directly. These were verified
against SciPy and scikit-learn: t-CDF to 6×10⁻¹⁷, AUC to 10⁻¹², PR-AUC exact
after tie correction, and the IRLS coefficients to 2×10⁻⁸ of
`sklearn.LogisticRegression`.

**Scilab is not a MATLAB dialect**, so the `.sce` files are a port rather than
a rename. The substantive differences handled:

| MATLAB | Scilab | Why it matters |
|---|---|---|
| implicit broadcasting | none | `X - mean(X,1)` is an error; column stats are expanded with `ones(n,1)*mu` |
| `end` in an index | `$` | silent wrong answers otherwise |
| `std`, `mean(X,1)` | `stdev`, `mean(X,'r')` | |
| `fzero` | — | replaced by bisection on a proven bracket |
| `integral` | — | replaced by composite Simpson |
| `ode45` | — | replaced by RK4 with 4 substeps per output step |
| `fmincon` | — | replaced by bounded coordinate descent |
| `containers.Map` | — | IUPAC codes held as parallel string/number arrays |
| `arrayfun`, `numel` | — | explicit loops, `size(x,'*')` |
| `betainc`, `erfcinv` | — | Lentz continued-fraction incomplete beta; normal quantile by bisection on `erf` |
| `sort(...,'descend')` | `gsort(...,"g","d")` | |
| `true/false`, `%` comments | `%t/%f`, `//` | |

Every replacement algorithm was verified against the validated Python before
being written into Scilab: bisection < 10⁻¹², Simpson 4×10⁻¹¹, RK4 3×10⁻⁸,
incomplete beta 7×10⁻¹⁶, t-CDF 2×10⁻¹⁵, and the coordinate-descent
calibration reproduces `scipy.least_squares` to six decimals.

> **The `.sce` files have not been executed.** No Scilab interpreter was
> available where they were written, so they are verified at the level of
> algorithms (above) and audited statically for MATLAB-isms, index-shape
> hazards and control-block balance — but not run. Expect to fix a typo or
> two on first execution; report anything that breaks and it can be
> corrected. The `.py` files were run end to end.

The Scilab classifier plots two panels (ROC and calibration) and prints the
coefficients to the console, rather than drawing the labelled coefficient bar
chart, because setting categorical tick labels is the least portable part of
Scilab's graphics API.

---

## Requirements

Python: `numpy`, `scipy`, `matplotlib`, and for the classifier `pandas`,
`scikit-learn`.

MATLAB: base only; `pths_predict.m` uses `fmincon` if the Optimization Toolbox
is present and falls back to `fminsearch` otherwise. `xline`/`yline` need
R2018b+, `exportgraphics` R2020a+ (with a `print` fallback).

Scilab: core only, no ATOMS modules. Developed against the Scilab 6 API
(`grand`, `gsort`, `bool2s`, `inttrap`, `xs2png`, `part`, `gammaln`).

MIT licensed.
