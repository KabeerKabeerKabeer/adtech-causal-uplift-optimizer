# Causal Methodology & Experimental Design

This document details the statistical identification, estimator design, zero-leakage evaluation protocol, and AdTech unit-economics math behind **AdTech Causal Uplift & Marketing Budget Optimizer**.

---

## 1. Experimental Setup & RCT Randomization Audit

The pipeline operates on a deterministic `1,000,000`-row stratified slice of the **Criteo Uplift Modeling v2.1** randomized controlled trial (`13,979,592` total records, `12` anonymized user covariates `f0`–`f11`, binary `treatment`, `conversion`, `visit`, and `exposure`).

- **Stratification:** Exact largest-remainder stratification jointly on `(treatment, conversion)` (`seed = 42`) preserves the `85.00%` treatment / `15.00%` control split (`850,000` treated, `150,000` control) and exact rare-event conversion rate (`0.292%`).
- **Covariate Balance (`|SMD| < 0.05`):** Austin (2009) equal-weight pooled Standardized Mean Difference across all `12` features confirms randomization integrity (`max |SMD| = 0.04507 < 0.05` on `f3`; all `12/12` covariates pass).
- **Baseline Treatment Effects (1M Slice):**
  - `conversion`: Treated `0.3089%` vs. Control `0.1940%` → **ITT ATE = `+0.1149 pp`** (`+59.25%` relative lift, `p = 3.91e-19`).
  - `visit`: Treated `4.8239%` vs. Control `3.8687%` → **ITT ATE = `+0.9552 pp`** (`+24.69%` relative lift, `p = 1.10e-67`).

---

## 2. Estimators & Fair Early-Stopping Parity

All models train on an identical stratified `600K / 200K / 200K` (`train / val / test`) split with **validation early stopping (`30` rounds)** across every estimator so no model benefits unfairly from regularization differences:

1. **T-Learner (`TLearner`):** Separate early-stopped `LGBMClassifier` response models $\hat{\mu}_1(x)$ and $\hat{\mu}_0(x)$, predicting $\hat{\tau}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$.
2. **X-Learner (`XLearner`, Künzel et al., 2019):** 3-fold out-of-fold Stage-1 response models impute counterfactual residuals $D_1 = Y_1 - \hat{\mu}_0(X_1)$ and $D_0 = \hat{\mu}_1(X_0) - Y_0$; early-stopped Stage-2 `LGBMRegressor` CATE estimators $\hat{\tau}_1(x)$ and $\hat{\tau}_0(x)$ are combined via clipped OOF propensity $\hat{e}(x) \in [0.01, 0.99]$:
   $$\hat{\tau}(x) = \hat{e}(x)\hat{\tau}_0(x) + (1 - \hat{e}(x))\hat{\tau}_1(x)$$
   Under Criteo's `85/15` imbalance, $\sim 85\%$ weight flows to $\hat{\tau}_0(x)$, leveraging the `5.67x` larger treated response model $\hat{\mu}_1$.
3. **LightGBM Uplift (`LightGBMUplift`):** Single-model direct CATE regression via Athey–Imbens Horvitz–Thompson **Transformed Outcome** ($Y^* = Y \frac{W - \hat{e}(X)}{\hat{e}(X)(1 - \hat{e}(X))}$, unbiased mean equal to ATE). Also supports IPW-weighted Class Transformation avoiding the `-0.70` bias of unweighted Jaskowski–Jaroszewicz transformation at $p = 0.85$.
4. **Conventional Propensity Baseline (`PropensityBaseline`):** Non-causal `LGBMClassifier` predicting $P(Y = 1 \mid X)$ ignoring treatment assignment—included as a rigorous benchmark for ranking vs. bid-calibration tradeoffs.

---

## 3. Why Propensity Ranks Strongly on Criteo—and Why Calibrated CATE Is Still Mandatory

An important empirical finding of this benchmark is that the non-causal **Propensity Baseline `P(Y=1|X)`** achieves high held-out Qini AUQC (`0.2036` on `conversion`, `0.0823` on `visit`) alongside **`X-Learner`** (`Val AUQC = 0.2113`, `Test AUQC = 0.1540`).

This reproduces a known property of Criteo Uplift v2.1 (Diemert et al., 2018; Fernández-Loría & Provost, 2022):
- Conversion is ultra-sparse (`0.292%`), leaving only `~174` control conversions in `90K` control training rows, so subtracting $\hat{\mu}_0(x)$ introduces estimation variance.
- Treatment lift in Criteo retargeting is largely **multiplicative** with baseline intent (`+59%` relative lift) with minimal negative-effect ("Sleeping Dog") mass, so baseline conversion probability correlates strongly with CATE rank order.

**However, ranking alone is insufficient for Real-Time Bidding (RTB):**
- Profit-maximizing RTB requires a **calibrated incremental probability $\hat{\tau}(x)$** to compute $\text{MaxBid}(x) = v_{\text{conv}} \cdot \hat{\tau}(x)$ and an optimal budget cutoff $b^*$.
- `X-Learner` delivers tightly calibrated CATE estimates (**Decile Calibration RMSE = `0.0531 pp`**, `MAE = 0.0332 pp`), whereas raw propensity outputs $P(Y=1 \mid X)$ (which overstates incremental lift by `2.5x–3x` due to organic Sure Thing conversions) and would systematically overbid if plugged directly into bid shading.

---

## 4. Zero-Leakage Policy Evaluation (`Val → Test`) & Bootstrap CIs

To eliminate selection bias ("winner's curse") when optimizing spend:
1. Both the **winning causal estimator** (`X-Learner`, `Val AUQC = 0.2113`) and the **optimal targeting fraction $b^* = 18\%$** (score threshold $\tau^* = 0.000369$) are selected strictly on the **`200K` validation split**.
2. That frozen policy $(m^*, b^*)$ is evaluated once on the untouched **`200K` held-out test split** using **1,000-resample multinomial bootstrap** across the 8 exact `(targeted × treatment × conversion)` contingency strata to produce exact `95%` confidence intervals for Net Profit, Net ROI, and Profit Lift vs. Blanket Targeting.

---

## 5. Intent-to-Treat (ITT) vs. Ad Exposure (Wald LATE & CPM Realism)

Criteo exhibits severe one-sided noncompliance: `85%` of users are assigned to `treatment = 1`, yet only **`3.59%`** of treated users in the test split actually receive an impression (`exposure = 1`; `0.00%` in control).

- **Wald Local Average Treatment Effect (LATE):**
  $$\text{LATE} = \frac{\mathbb{E}[Y \mid W=1] - \mathbb{E}[Y \mid W=0]}{\mathbb{E}[\text{exposure} \mid W=1] - \mathbb{E}[\text{exposure} \mid W=0]} = \frac{0.001155}{0.03587} = \mathbf{+3.22\text{ pp}}$$
- **Exposure Concentration in Top `b* = 18%`:** Users ranked in the top `18%` by `X-Learner` have a **`12.50%` actual exposure rate** (`3.5x` the `3.59%` overall treated average). Consequently:
  - Under **audience-level ITT pricing (`$0.08`/targeted user)**, top-`18%` targeting generates **`+$29,278.16`** net profit (`+203.3%` ROI) vs. **`-$22,254.90`** blanket (`+$51,533.06` lift).
  - Under **impression-realized CPM pricing (`$2.25`/exposed user)**, spend concentrates inside the high-exposure top `18%`, reducing campaign loss from `-$23,016.67` (`-28.5%` ROI) to `-$6,940.26` (`-13.7%` ROI)—quantifying the exact CPM ceiling (`< $1.81`/exposed user) required for positive impression-level margin.
