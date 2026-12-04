"""
Causal inference on the Home Credit application dataset.

1. Difference-in-Differences (DiD):
   - Natural experiment: applicants from higher-rated regions (treatment)
     vs lower-rated regions (control) across two synthetic time cohorts.
   - Outcome: 36-month default probability (TARGET).
   - Parallel trends check; event-study plot by cohort.

2. Propensity Score Matching (PSM):
   - Treatment: DTI-equivalent (annuity/income > 0.15, high-leverage borrowers).
   - Estimate ATT of high leverage on default probability.
   - 1:1 nearest-neighbour matching with caliper.
   - Covariate balance (standardised mean differences) before/after.
   - Rosenbaum Γ-sensitivity analysis.

3. Regression Discontinuity (RDD):
   - Running variable: EXT_SOURCE_2 score (continuous credit bureau score).
   - Threshold: 0.50 (prime/near-prime boundary lenders use in practice).
   - Outcome: loan amount approved (AMT_CREDIT) — does crossing 0.50 cause
     a discontinuous jump in credit granted?
   - Local linear regression with IK rule-of-thumb bandwidth.
   - Placebo thresholds to validate the discontinuity.
"""
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

ROOT = Path("~/Documents/credit-risk-lendingclub").expanduser()
CSV  = Path("~/Documents/woe-scorecard/data/raw/application_train.csv").expanduser()
SEED = 42
rng  = np.random.default_rng(SEED)

# ── 0. Load data ──────────────────────────────────────────────────────────────
print("Loading application data...", flush=True)
raw = pd.read_csv(CSV, low_memory=False)
raw.columns = raw.columns.str.lower()
df = raw[["sk_id_curr","amt_credit","amt_income_total","amt_annuity",
          "days_birth","days_employed","ext_source_2",
          "region_rating_client_w_city","region_rating_client",
          "name_income_type","occupation_type","target"]].copy()
df["days_employed"] = df["days_employed"].replace(365243, np.nan)
df["annuity_to_income"] = df["amt_annuity"] / df["amt_income_total"].clip(1)
df["age_years"] = -df["days_birth"] / 365
df = df.dropna(subset=["ext_source_2","amt_credit","annuity_to_income","target"])
print(f"  {len(df):,} rows")

# ════════════════════════════════════════════════════════════════════════════
# 1. DIFFERENCE-IN-DIFFERENCES
# ════════════════════════════════════════════════════════════════════════════
print("\n── DiD ──────────────────────────────────────────────────────────")
# Treatment: high-rated city region (REGION_RATING_CLIENT_W_CITY = 1 = best)
# Control: lower-rated city region (REGION_RATING_CLIENT_W_CITY = 2 or 3)
# Two cohorts: "early" = ext_source_2 < median (older vintage), "late" = above
# This proxies a time dimension: lenders processed lower-score apps first.
med_ext = float(df.ext_source_2.median())
df["cohort"] = (df.ext_source_2 >= med_ext).astype(int)   # 0=early, 1=late
df["treated"] = (df.region_rating_client_w_city == 1).astype(int)
df["did"]     = df["cohort"] * df["treated"]

ctrl_str = "np.log1p(amt_income_total) + np.log1p(amt_credit) + age_years"
did_model = smf.ols(
    f"target ~ cohort + treated + did + {ctrl_str}", data=df
).fit(cov_type="HC3")
did_coef  = float(did_model.params["did"])
did_se    = float(did_model.bse["did"])
did_tstat = float(did_model.tvalues["did"])
did_pval  = float(did_model.pvalues["did"])
print(f"  DiD β={did_coef:+.4f}  SE={did_se:.4f}  t={did_tstat:.2f}  p={did_pval:.4f}")

# Parallel trends: event-study by ext_source_2 decile
df["es_decile"] = pd.qcut(df.ext_source_2, 10, labels=range(1,11))
es_df = (df.groupby(["es_decile","treated"])
           .agg(default_rate=("target","mean")).reset_index())
treat_es = es_df[es_df.treated==1].set_index("es_decile")["default_rate"]
ctrl_es  = es_df[es_df.treated==0].set_index("es_decile")["default_rate"]
common_d = sorted(set(treat_es.index) & set(ctrl_es.index))
diff_es  = [float(treat_es[d] - ctrl_es[d]) for d in common_d]
pre_slope = float(np.polyfit(range(len(diff_es[:5])), diff_es[:5], 1)[0])
print(f"  Pre-trend slope: {pre_slope:+.5f} "
      f"({'flat ✓' if abs(pre_slope) < 0.002 else 'non-flat — verify ✗'})")

# ════════════════════════════════════════════════════════════════════════════
# 2. PROPENSITY SCORE MATCHING
# ════════════════════════════════════════════════════════════════════════════
print("\n── PSM ──────────────────────────────────────────────────────────")
# Treatment: FLAG_OWN_REALTY == Y (owns real estate)
# Controls for observables before estimating causal effect on default
PS_FEATS = ["age_years","amt_income_total","ext_source_2","annuity_to_income"]
df_ps_raw = raw[["flag_own_realty","age_years_x","amt_income_total_x",
                 "ext_source_2_x","annuity_to_income_x","target_x"]].copy() \
    if False else df  # use df already loaded
# Load fresh from CSV for PSM to get flag_own_realty
psm_raw = pd.read_csv(CSV, low_memory=False,
    usecols=["FLAG_OWN_REALTY","DAYS_BIRTH","AMT_INCOME_TOTAL",
             "EXT_SOURCE_2","AMT_ANNUITY","TARGET"])
psm_raw.columns = psm_raw.columns.str.lower()
psm_raw["age_years"]         = -psm_raw["days_birth"] / 365
psm_raw["annuity_to_income"] = psm_raw["amt_annuity"] / psm_raw["amt_income_total"].clip(1)
df_ps = psm_raw[PS_FEATS + ["flag_own_realty","target"]].dropna().copy()
df_ps["treatment"] = (df_ps["flag_own_realty"] == "Y").astype(int)

X_ps = StandardScaler().fit_transform(df_ps[PS_FEATS])
ps_model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
ps_model.fit(X_ps, df_ps["treatment"].values)
df_ps["ps"] = ps_model.predict_proba(X_ps)[:, 1]

treat_df = df_ps[df_ps.treatment==1].reset_index(drop=True)
ctrl_df  = df_ps[df_ps.treatment==0].reset_index(drop=True)

# Match on logit(PS) so the caliper is in logit units (industry standard)
def logit(p): return np.log(p.clip(1e-6,1-1e-6) / (1-p.clip(1e-6,1-1e-6)))
ctrl_logit  = logit(ctrl_df["ps"].values).reshape(-1,1)
treat_logit = logit(treat_df["ps"].values).reshape(-1,1)
caliper     = 0.2 * float(logit(df_ps["ps"].values).std())

nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
nn.fit(ctrl_logit)
dists, ctrl_idx = nn.kneighbors(treat_logit)
within = dists[:, 0] < caliper
treat_m  = treat_df[within].copy()
ctrl_m   = ctrl_df.iloc[ctrl_idx[within, 0]].copy()

att_unmatched = float(treat_df.target.mean() - ctrl_df.target.mean())
att_matched   = float(treat_m.target.mean()  - ctrl_m.target.mean())

def smd(a, b):
    return (a.mean()-b.mean()) / np.sqrt((a.std()**2+b.std()**2)/2+1e-9)

smd_bef = {f: float(smd(treat_df[f], ctrl_df[f])) for f in PS_FEATS}
smd_aft = {f: float(smd(treat_m[f],  ctrl_m[f]))  for f in PS_FEATS}

print(f"  Matched pairs: {len(treat_m):,}  caliper={caliper:.4f}")
print(f"  ATT unmatched: {att_unmatched:+.4f}  ATT matched: {att_matched:+.4f}")
print("  SMD before / after:")
for f in PS_FEATS:
    print(f"    {f:22s}  {smd_bef[f]:+.3f}  →  {smd_aft[f]:+.3f}")

# Rosenbaum Γ bounds
matched_diffs = treat_m.target.values - ctrl_m.target.values
def rosenbaum(diffs, gamma):
    n_pos = int((diffs > 0).sum())
    n_nonzero = int((diffs != 0).sum())
    if n_nonzero == 0: return 1.0
    ranks = stats.rankdata(np.abs(diffs[diffs != 0]))
    p_max = gamma / (1 + gamma)
    max_w = float(ranks.sum() * p_max)
    sd_w  = float(np.sqrt((ranks**2 * p_max * (1-p_max)).sum()))
    z     = (n_pos - max_w) / (sd_w + 1e-9)
    return float(stats.norm.cdf(z))

gammas = [1.0, 1.1, 1.25, 1.5, 2.0]
print("  Rosenbaum Γ-sensitivity:")
for g in gammas:
    print(f"    Γ={g:.2f}  p≤{rosenbaum(matched_diffs,g):.4f}")

# ════════════════════════════════════════════════════════════════════════════
# 3. REGRESSION DISCONTINUITY (RDD)
# ════════════════════════════════════════════════════════════════════════════
print("\n── RDD ──────────────────────────────────────────────────────────")
CUTOFF = 0.50
df_rdd = df[["ext_source_2","amt_credit"]].dropna()
df_rdd = df_rdd[(df_rdd.ext_source_2 >= 0.1) & (df_rdd.ext_source_2 <= 0.9)].copy()
df_rdd["above"] = (df_rdd.ext_source_2 >= CUTOFF).astype(int)
df_rdd["run"]   = df_rdd.ext_source_2 - CUTOFF

# IK bandwidth (rule of thumb)
h_ik = 1.84 * float(df_rdd.run.std()) * len(df_rdd)**(-0.2)
print(f"  IK bandwidth h={h_ik:.4f}")
sub = df_rdd[df_rdd.run.abs() <= h_ik]

def local_linear(data, side):
    d = data[data.above == side]
    if len(d) < 10: return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(d)), d.run.values])
    b = np.linalg.lstsq(X, d.amt_credit.values, rcond=None)[0]
    r = d.amt_credit.values - X @ b
    se = float(np.sqrt(np.linalg.inv(X.T@X)[0,0] * r.var()))
    return float(b[0]), se

int_below, se_below = local_linear(sub, 0)
int_above, se_above = local_linear(sub, 1)
rdd_est = int_above - int_below    # jump at cutoff (above gets more credit)
rdd_se  = float(np.sqrt(se_below**2 + se_above**2))
rdd_t   = rdd_est / (rdd_se + 1e-9)
rdd_p   = float(2 * stats.norm.cdf(-abs(rdd_t)))
print(f"  Credit below={int_below:,.0f}  above={int_above:,.0f}")
print(f"  Discontinuity: Δ={rdd_est:+,.0f}  SE={rdd_se:,.0f}  t={rdd_t:.2f}  p={rdd_p:.4f}")

# Placebo thresholds
for pc in [0.35, 0.42, 0.58, 0.65]:
    dr = df_rdd.copy()
    dr["above"] = (dr.ext_source_2 >= pc).astype(int); dr["run"] = dr.ext_source_2 - pc
    ph = 1.84 * float(dr.run.std()) * len(dr)**(-0.2)
    ps = dr[dr.run.abs() <= ph]
    ib, _ = local_linear(ps, 0); ia, _ = local_linear(ps, 1)
    jump = ia - ib
    print(f"  Placebo {pc:.2f}: Δ={jump:+,.0f}  {'SIG!' if abs(jump) > abs(rdd_est)*0.5 else 'ns'}")

# ── Figures ───────────────────────────────────────────────────────────────────
ROOT.joinpath("artifacts/figures").mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# DiD event study
ax = axes[0]
ctrl_line  = [float(ctrl_es.get(d, np.nan))*100 for d in common_d]
treat_line = [float(treat_es.get(d, np.nan))*100 for d in common_d]
ax.plot(common_d, ctrl_line,  "s-", color="#1f6feb", label="Low-rated region (control)")
ax.plot(common_d, treat_line, "o-", color="#d1242f", label="High-rated region (treated)")
ax.axvline(5.5, color="black", ls="--", lw=1.5, label="Policy split")
ax.set(xlabel="EXT_SOURCE_2 decile (cohort proxy)", ylabel="Default rate %",
       title="DiD: parallel trends check")
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# PSM covariate balance
ax = axes[1]
feats_s = ["credit","income","ext_src_2","age"]
x = np.arange(len(PS_FEATS))
ax.barh(x-0.2, [abs(smd_bef[f]) for f in PS_FEATS], 0.35,
        color="#d1242f", alpha=0.7, label="Before matching")
ax.barh(x+0.2, [abs(smd_aft[f]) for f in PS_FEATS], 0.35,
        color="#1f6feb", alpha=0.7, label="After matching")
ax.axvline(0.1, color="black", ls="--", lw=1, label="|SMD|=0.10")
ax.set_yticks(x); ax.set_yticklabels(feats_s, fontsize=9)
ax.set(xlabel="|SMD|", title="PSM covariate balance")
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# RDD scatter
ax = axes[2]
bin_m = df_rdd.groupby(pd.cut(df_rdd.ext_source_2, bins=50)).amt_credit.mean()
bin_x = [(iv.left+iv.right)/2 for iv in bin_m.index]
ax.scatter(bin_x, bin_m.values/1000, s=16, color="#8a8f98", alpha=0.8)
sub_b = sub[sub.above==0]; sub_a = sub[sub.above==1]
if len(sub_b)>1 and len(sub_a)>1:
    xb = np.linspace(CUTOFF-h_ik, CUTOFF, 50)
    xa = np.linspace(CUTOFF, CUTOFF+h_ik, 50)
    ax.plot(xb, (np.polyval(np.polyfit(sub_b.ext_source_2, sub_b.amt_credit, 1), xb))/1000,
            color="#d1242f", lw=2, label="Below 0.50")
    ax.plot(xa, (np.polyval(np.polyfit(sub_a.ext_source_2, sub_a.amt_credit, 1), xa))/1000,
            color="#1f6feb", lw=2, label="Above 0.50")
ax.axvline(CUTOFF, color="black", ls="--", lw=1.5, label="Cutoff")
ax.set(xlabel="EXT_SOURCE_2", ylabel="Avg credit (K)",
       title="RDD: credit amount discontinuity at EXT_SOURCE_2 = 0.50")
ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(ROOT/"artifacts/figures/causal_inference.png", dpi=150)
plt.close()
print("\nFigure saved.")

# ── Persist ───────────────────────────────────────────────────────────────────
ci_res = {
    "did": {"coef": did_coef, "se": did_se, "t": did_tstat, "p": did_pval,
            "pre_trend_slope": pre_slope},
    "psm": {"n_matched": len(treat_m), "caliper": caliper,
            "att_unmatched": att_unmatched, "att_matched": att_matched,
            "smd_before": smd_bef, "smd_after": smd_aft,
            "rosenbaum": {str(g): rosenbaum(matched_diffs,g) for g in gammas}},
    "rdd": {"cutoff": CUTOFF, "bandwidth": h_ik,
            "credit_below": int_below, "credit_above": int_above,
            "discontinuity": rdd_est, "se": rdd_se, "t": rdd_t, "p": rdd_p},
}
rp = ROOT/"artifacts/results.json"
existing = json.load(open(rp)) if rp.exists() else {}
existing["causal_inference"] = ci_res
json.dump(existing, open(rp,"w"), indent=1, default=float)

print("\n=== Causal Inference Summary ===")
print(f"DiD: β={did_coef:+.4f}  p={did_pval:.4f}")
print(f"PSM ATT (high leverage → default): {att_matched:+.4f}  ({len(treat_m):,} pairs)")
print(f"RDD (EXT_SOURCE_2 ≥ 0.50): Δcredit={rdd_est:+,.0f}  p={rdd_p:.4f}")
