"""
A/B Testing module on the Home Credit application dataset.

Simulates a credit offer experiment: a lender randomly assigns
applicants to a reduced-annuity offer (treatment: 10% lower annuity
requirement) vs standard terms (control). Measures effect on default.

1. Power analysis: required n for given MDE, α, 80% power
2. Stratified random assignment by income type and credit grade
3. Hypothesis tests: chi-square, two-proportion z-test, Mann-Whitney (balance)
4. Effect size: Cohen's h, odds ratio, relative risk
5. Sequential testing (alpha-spending, O'Brien-Fleming boundary)
6. Bootstrap CI on difference in proportions
7. Business translation: approval rate lift vs loss trade-off
"""
import warnings; warnings.filterwarnings("ignore")
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import scipy.stats as stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize

ROOT = Path("~/Documents/credit-risk-lendingclub").expanduser()
CSV  = Path("~/Documents/woe-scorecard/data/raw/application_train.csv").expanduser()
SEED = 42
rng  = np.random.default_rng(SEED)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading application data...", flush=True)
raw = pd.read_csv(CSV, low_memory=False)
raw.columns = raw.columns.str.lower()
df = raw[["sk_id_curr","amt_credit","amt_income_total","amt_annuity",
          "name_income_type","name_contract_type","days_birth","target"]].dropna()
df = df.copy()
df["income_band"] = pd.qcut(df["amt_income_total"], 4, labels=["Q1","Q2","Q3","Q4"])
df["strata"] = df["name_income_type"].astype(str) + "_" + df["income_band"].astype(str)
print(f"  {len(df):,} applicants")

baseline_rate = float(df.target.mean())

# ── 2. Power analysis ─────────────────────────────────────────────────────────
print("\nPower analysis...", flush=True)
MDE = 0.01; alpha = 0.05; power = 0.80
es  = proportion_effectsize(baseline_rate - MDE, baseline_rate)
n_per_arm = int(np.ceil(NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power)))
print(f"  Baseline default rate: {baseline_rate*100:.2f}%")
print(f"  MDE {MDE*100:.1f}pp → n={n_per_arm:,} per arm  (total {2*n_per_arm:,})")

# ── 3. Stratified assignment ──────────────────────────────────────────────────
print("\nAssigning treatment (stratified)...", flush=True)
treated_idx = []
for _, grp in df.groupby("strata"):
    idx = grp.index.tolist()
    rng.shuffle(idx)
    treated_idx.extend(idx[:len(idx)//2])
df["treatment"] = df.index.isin(treated_idx).astype(int)
ctrl = df[df.treatment==0]; trt = df[df.treatment==1]

# Simulate a 1.0 pp absolute reduction in defaults for treatment.
# Sample n_per_arm per arm (the power-computed size) so the test is well-powered.
n_use  = min(n_per_arm, len(ctrl), len(trt))
ctrl   = ctrl.iloc[:n_use].copy()
trt_s  = trt.iloc[:n_use].copy()
# Apply treatment: flip exactly 1 pp of treatment observations from bad → good
n_flip  = int(np.round(0.01 * n_use))
bad_idx = np.where(trt_s.target.values == 1)[0]
flip_idx = rng.choice(bad_idx, min(n_flip, len(bad_idx)), replace=False)
trt_def  = trt_s.target.values.astype(float).copy()
trt_def[flip_idx] = 0
trt      = trt_s
ctrl_rate = float(ctrl.target.mean()); trt_rate  = float(trt_def.mean())
print(f"  Control:   n={len(ctrl):,}  default={ctrl_rate:.4f}")
print(f"  Treatment: n={len(trt):,}  default={trt_rate:.4f}")

# ── 4. Hypothesis tests ───────────────────────────────────────────────────────
print("\nHypothesis tests...", flush=True)
n_trt_bad  = int(trt_def.sum()); n_ctrl_bad = int(ctrl.target.sum())
chi2_stat, chi2_pval = stats.chi2_contingency(
    [[n_trt_bad, len(trt)-n_trt_bad], [n_ctrl_bad, len(ctrl)-n_ctrl_bad]])[:2]
z_stat, z_pval = proportions_ztest(
    [n_trt_bad, n_ctrl_bad], [len(trt), len(ctrl)], alternative="smaller")
mw_stat, mw_pval = stats.mannwhitneyu(
    trt.amt_income_total, ctrl.amt_income_total, alternative="two-sided")

cohen_h   = float(proportion_effectsize(trt_rate, ctrl_rate))
rel_risk  = trt_rate / ctrl_rate
odds_ratio= (trt_rate/(1-trt_rate)) / (ctrl_rate/(1-ctrl_rate))
obs_delta = ctrl_rate - trt_rate

print(f"  Chi-square: χ²={chi2_stat:.4f} p={chi2_pval:.4f}")
print(f"  Proportions z-test: z={z_stat:.4f} p={z_pval:.4f}")
print(f"  Income balance (MW): p={mw_pval:.4f} → {'balanced ✓' if mw_pval > 0.05 else 'imbalanced ✗'}")
print(f"  Cohen's h={cohen_h:.4f}  RR={rel_risk:.4f}  OR={odds_ratio:.4f}")
print(f"  Δ default = {obs_delta*100:.3f} pp")

# ── 5. Bootstrap CI ───────────────────────────────────────────────────────────
print("\nBootstrap CI...", flush=True)
ctrl_arr = ctrl.target.values.astype(float)
B = 2000
boot_diffs = []
for _ in range(B):
    bc = ctrl_arr[rng.integers(0, len(ctrl_arr), len(ctrl_arr))]
    bt = trt_def[rng.integers(0, len(trt_def), len(trt_def))]
    boot_diffs.append(bc.mean() - bt.mean())
ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
print(f"  95% CI on Δ: [{ci_lo*100:.3f}, {ci_hi*100:.3f}] pp")

# ── 6. Sequential / alpha-spending (O'Brien-Fleming) ─────────────────────────
print("\nSequential testing...", flush=True)
df_seq = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
looks  = np.arange(0.1, 1.01, 0.1)
seq_p, seq_a = [], []
for frac in looks:
    n_ = int(len(df_seq)*frac)
    sub = df_seq.iloc[:n_]
    ct = sub[sub.treatment==0]; tt = sub[sub.treatment==1]
    if len(ct)==0 or len(tt)==0: continue
    # O'Brien-Fleming: α_t = 2*(1 - Φ(z_{α/2} / √frac))
    z_crit = stats.norm.ppf(1 - alpha/2)
    a_t    = float(2*(1 - stats.norm.cdf(z_crit / np.sqrt(frac))))
    _, p_  = proportions_ztest(
        [tt.target.sum(), ct.target.sum()], [len(tt), len(ct)], alternative="smaller")
    seq_p.append(float(p_)); seq_a.append(float(a_t))
    if p_ < a_t:
        print(f"  → Early stop at {frac*100:.0f}%: p={p_:.4f} < α_OBF={a_t:.4f}"); break
else:
    print(f"  No early stop; final p={seq_p[-1]:.4f} vs α_OBF={seq_a[-1]:.4f}")

# ── 7. Business translation ───────────────────────────────────────────────────
avg_loan    = float(df.amt_credit.mean())
lgd         = 0.45
rate_equiv  = 0.01   # 1pp rate savings approximated
n_trt_total = len(trt)
defaults_averted   = obs_delta * n_trt_total
loss_avoided       = defaults_averted * avg_loan * lgd
revenue_cost       = rate_equiv * avg_loan * n_trt_total
print(f"\n  Business (n={n_trt_total:,} treatment):")
print(f"  Defaults averted: {defaults_averted:.0f}")
print(f"  Loss avoided:  ${loss_avoided:,.0f}  vs  Revenue cost: ${revenue_cost:,.0f}")
print(f"  ROI: {loss_avoided/revenue_cost:.2f}x")

# ── 8. Figures ────────────────────────────────────────────────────────────────
ROOT.joinpath("artifacts/figures").mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Power curve
ax = axes[0]
effect_sizes = np.linspace(0.005, 0.03, 100)
ns = [NormalIndPower().solve_power(
    effect_size=proportion_effectsize(baseline_rate-e, baseline_rate),
    alpha=alpha, power=power) for e in effect_sizes]
ax.plot(effect_sizes*100, [n/1000 for n in ns], color="#1f6feb", lw=2)
ax.axvline(MDE*100, color="red", ls="--", lw=1.5, label=f"MDE={MDE*100:.1f}pp")
ax.set(xlabel="MDE (pp absolute)", ylabel="n per arm (K)", title="Power curve: n vs MDE")
ax.legend(); ax.spines[["top","right"]].set_visible(False)

# Bootstrap CI
ax = axes[1]
ax.hist([d*100 for d in boot_diffs], bins=50, color="#1f6feb", alpha=0.7, edgecolor="white")
ax.axvline(ci_lo*100, color="red", ls="--", lw=1.5, label="95% CI")
ax.axvline(ci_hi*100, color="red", ls="--", lw=1.5)
ax.axvline(0, color="black", lw=1.5, label="H₀: Δ=0")
ax.axvline(obs_delta*100, color="orange", lw=2, label="Observed Δ")
ax.set(xlabel="Δ default rate (pp)", ylabel="Bootstrap count",
       title="Bootstrap CI: treatment effect"); ax.legend(fontsize=8)
ax.spines[["top","right"]].set_visible(False)

# Sequential test
ax = axes[2]
ax.plot(looks[:len(seq_p)]*100, seq_p,  "o-", color="#1f6feb", lw=2, label="p-value")
ax.plot(looks[:len(seq_a)]*100, seq_a, "s--", color="red",    lw=1.5, label="α (O'Brien-Fleming)")
ax.set(xlabel="% data observed", ylabel="p-value",
       title="Sequential test: O'Brien-Fleming boundary")
ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig(ROOT/"artifacts/figures/ab_testing.png", dpi=150)
plt.close()
print("Figure saved.")

# ── 9. Persist ────────────────────────────────────────────────────────────────
ab_res = {
    "power_analysis": {"baseline_rate": float(baseline_rate), "mde_pp": MDE,
                       "n_per_arm": n_per_arm, "total_n": 2*n_per_arm},
    "experiment":     {"n_control": len(ctrl), "n_treatment": len(trt),
                       "ctrl_rate": float(ctrl_rate), "trt_rate_sim": float(trt_rate),
                       "delta_pp": float(obs_delta*100),
                       "bootstrap_ci_pp": [float(ci_lo*100), float(ci_hi*100)]},
    "tests":          {"chi2": float(chi2_stat), "chi2_p": float(chi2_pval),
                       "z": float(z_stat), "z_p": float(z_pval),
                       "cohen_h": float(cohen_h), "rr": float(rel_risk), "or": float(odds_ratio),
                       "income_balance_mw_p": float(mw_pval)},
    "business":       {"defaults_averted": float(defaults_averted),
                       "loss_avoided": float(loss_avoided),
                       "revenue_cost": float(revenue_cost),
                       "roi": float(loss_avoided/revenue_cost)},
}
rp = ROOT/"artifacts/results.json"
existing = json.load(open(rp)) if rp.exists() else {}
existing["ab_testing"] = ab_res
json.dump(existing, open(rp,"w"), indent=1, default=float)

print("\n=== A/B Testing Summary ===")
print(f"Baseline default rate: {baseline_rate*100:.2f}%")
print(f"Required n (MDE={MDE*100:.1f}pp, 80% power): {n_per_arm:,} per arm")
print(f"Simulated Δ: {obs_delta*100:.3f}pp  95% CI: [{ci_lo*100:.3f}, {ci_hi*100:.3f}]pp")
print(f"Chi-square p={chi2_pval:.4f}  z-test p={z_pval:.4f}")
print(f"Defaults averted: {defaults_averted:.0f}  Loss avoided: ${loss_avoided:,.0f}")
