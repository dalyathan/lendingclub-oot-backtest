"""Out-of-time train / validate / test on LendingClub; bank metrics, bootstrap CIs, DeLong, drift, profit."""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, psycopg2, lightgbm as lgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]; SEED = 42; B = 500
DSN = dict(host="localhost", port=5544, user="postgres", dbname="lendingclub")
with psycopg2.connect(**DSN) as con: df = pd.read_sql("SELECT * FROM feat.model_table", con)
df["issue_month"] = pd.to_datetime(df.issue_month); df = df.replace([np.inf, -np.inf], np.nan)
EVAL = [c for c in df.columns if c.startswith("eval_")]
feats = [c for c in df.columns if c not in ["id", "issue_month", "target"] + EVAL]
cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]; num = [c for c in feats if c not in cat]
print(f"{len(df):,} loans, {len(num)} numeric + {len(cat)} categorical features")

def span(a, b): return df[(df.issue_month >= a) & (df.issue_month <= b)]
train, val, test = span("2010-01-01", "2014-06-01"), span("2014-07-01", "2014-12-01"), span("2015-01-01", "2015-12-01")
for n, d in [("train", train), ("val", val), ("test", test)]:
    print(f"  {n:5s} {d.issue_month.min():%Y-%m}..{d.issue_month.max():%Y-%m}  n={len(d):,}  bad={d.target.mean():.4f}")

def fit_models(tr, va):
    pre = ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                        ("q", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED))]), num),
        ("c", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="MISSING")),
                        ("o", OneHotEncoder(handle_unknown="ignore", min_frequency=200))]), cat)])
    best = None
    for C in [0.003, 0.01, 0.03]:
        m = Pipeline([("p", pre), ("c", LogisticRegression(C=C, max_iter=2000))]).fit(tr[feats], tr.target)
        a = roc_auc_score(va.target, m.predict_proba(va[feats])[:, 1])
        if best is None or a > best[0]: best = (a, C, m)
    lr = best[2]
    g = lgb.LGBMClassifier(n_estimators=4000, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1)
    g.fit(lgbX(tr), tr.target, eval_set=[(lgbX(va), va.target)], eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)])
    return lr, g, best[1]
def lgbX(d):
    X = d[feats].copy()
    for c in cat: X[c] = pd.Categorical(X[c], categories=sorted(df[c].dropna().unique()))
    return X

lr, gbm, C = fit_models(train, val)
y = test.target.values
P = {"Logistic regression": lr.predict_proba(test[feats])[:, 1], "LightGBM": gbm.predict_proba(lgbX(test))[:, 1]}
bench = test.eval_int_rate.values                                   # LendingClub's own pricing, a risk-ordered benchmark
print(f"logreg C={C}; lgbm best_iter={gbm.best_iteration_}")

# ---------- metrics ----------
def ks(y, p): f, t, _ = roc_curve(y, p); return float(np.max(t - f))
def ece(y, p, bins=10):
    d = pd.DataFrame({"y": y, "p": p}); d["b"] = pd.qcut(d.p, bins, duplicates="drop")
    g = d.groupby("b", observed=True).agg(n=("y", "size"), py=("y", "mean"), pp=("p", "mean"))
    return float((g.n / g.n.sum() * (g.py - g.pp).abs()).sum())
def deciles(y, p):
    d = pd.DataFrame({"y": y, "p": p}); d["dec"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = d.groupby("dec", observed=True).agg(n=("y", "size"), bads=("y", "sum"), avg_pred=("p", "mean"), bad_rate=("y", "mean")).reset_index()
    t["lift"] = t.bad_rate / y.mean(); t["cum_capture"] = t.bads.cumsum() / t.bads.sum(); return t
def _mid(x):
    o = np.argsort(x); z = x[o]; out = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j < len(x) and z[j] == z[i]: j += 1
        out[o[i:j]] = 0.5 * (i + j - 1) + 1; i = j
    return out
def delong(y, p1, p2):
    pos = y == 1; m, n = pos.sum(), (~pos).sum(); V10, V01, A = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _mid(p[pos]), _mid(p[~pos]), _mid(p)
        A.append(tz[pos].sum() / (m * n) - (m + 1) / (2 * n)); V10.append((tz[pos] - tx) / n); V01.append(1 - (tz[~pos] - ty) / m)
    S = np.cov(np.array(V10)) / m + np.cov(np.array(V01)) / n
    d = A[1] - A[0]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]); return A, d, se, 2 * stats.norm.sf(abs(d / se))

res = {"n": {"train": len(train), "val": len(val), "test": len(test)},
       "bad_rate": {"train": train.target.mean(), "val": val.target.mean(), "test": test.target.mean()}, "models": {}}
for k, p in P.items():
    res["models"][k] = dict(auc=roc_auc_score(y, p), ks=ks(y, p), gini=2 * roc_auc_score(y, p) - 1, brier=brier_score_loss(y, p),
                            ece=ece(y, p), mean_pred=float(p.mean()), observed=float(y.mean()))
res["lendingclub_pricing_benchmark"] = dict(auc=roc_auc_score(y, bench), ks=ks(y, bench))

# bootstrap (paired) incl. profit
net = (test.eval_total_pymnt - test.eval_funded).values; fund = test.eval_funded.values
RATES = [0.5, 0.6, 0.7, 0.8, 0.9]
def ret(p, idx_b, r):
    k = int(r * len(idx_b)); o = idx_b[np.argsort(p[idx_b], kind="stable")[:k]]; return net[o].sum() / fund[o].sum()
rng = np.random.default_rng(SEED); bt = {k: {"auc": [], "ks": [], **{r: [] for r in RATES}} for k in P}
for _ in range(B):
    i = rng.integers(0, len(y), len(y))
    for k, p in P.items():
        bt[k]["auc"].append(roc_auc_score(y[i], p[i])); bt[k]["ks"].append(ks(y[i], p[i]))
        for r in RATES: bt[k][r].append(ret(p, i, r))
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
for k in P: res["models"][k]["auc_ci"] = ci(bt[k]["auc"]); res["models"][k]["ks_ci"] = ci(bt[k]["ks"])
A, d, se, pv = delong(y, P["Logistic regression"], P["LightGBM"])
res["delong"] = dict(diff=d, se=se, p_value=pv, boot_ci=ci(np.array(bt["LightGBM"]["auc"]) - np.array(bt["Logistic regression"]["auc"])))
allret = net.sum() / fund.sum(); res["approve_all_return"] = allret; res["profit"] = []
for r in RATES:
    row = {"approval_rate": r}
    for k, p in P.items():
        row[k] = float(ret(p, np.arange(len(y)), r)); row[k + "_ci"] = ci(bt[k][r])
    dd = np.array(bt["LightGBM"][r]) - np.array(bt["Logistic regression"][r]); row["diff"] = row["LightGBM"] - row["Logistic regression"]; row["diff_ci"] = ci(dd)
    k_ = int(r * len(y)); o = np.argsort(P["LightGBM"], kind="stable")[:k_]; o2 = np.argsort(P["Logistic regression"], kind="stable")[:k_]
    row["profit_lgbm_$"] = float(net[o].sum()); row["profit_lr_$"] = float(net[o2].sum()); row["funded_$"] = float(fund[o].sum())
    res["profit"].append(row)

# ---------- why out-of-time matters: random-split optimism ----------
pool = pd.concat([train, val, test]); a, b_ = train_test_split(pool, test_size=0.3, stratify=pool.target, random_state=SEED)
a1, a2 = train_test_split(a, test_size=0.15, stratify=a.target, random_state=SEED)
_, g_r, _ = fit_models(a1, a2)
res["random_split_lgbm_auc"] = roc_auc_score(b_.target, g_r.predict_proba(lgbX(b_))[:, 1])

# ---------- strict label-lag variant: train only on loans whose outcome was known on 2015-01-01 (issued <= 2011-12) ----------
tr_s = span("2010-01-01", "2011-12-01"); va_s = span("2012-01-01", "2012-06-01")
lr_s, g_s, _ = fit_models(tr_s, va_s)
res["strict_label_lag"] = {"n_train": len(tr_s), "logreg_auc": roc_auc_score(y, lr_s.predict_proba(test[feats])[:, 1]),
                           "lgbm_auc": roc_auc_score(y, g_s.predict_proba(lgbX(test))[:, 1])}

# ---------- drift, calibration shift, recalibration on validation ----------
test = test.assign(p=P["LightGBM"], q=test.issue_month.dt.to_period("Q").astype(str))
res["auc_by_quarter"] = {q: float(roc_auc_score(g.target, g.p)) for q, g in test.groupby("q")}
res["calib_by_quarter"] = {q: dict(pred=float(g.p.mean()), obs=float(g.target.mean())) for q, g in test.groupby("q")}
pv_ = gbm.predict_proba(lgbX(val))[:, 1]; lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
pl = LogisticRegression(C=1e6).fit(lg(pv_).reshape(-1, 1), val.target)       # Platt recalibration fitted on the validation period only
p_rc = pl.predict_proba(lg(P["LightGBM"]).reshape(-1, 1))[:, 1]
res["recalibrated_lgbm"] = dict(mean_pred=float(p_rc.mean()), ece=ece(y, p_rc), brier=brier_score_loss(y, p_rc), auc=roc_auc_score(y, p_rc))
def psi(a, b, bins=10):
    q = np.nanpercentile(a, np.linspace(0, 100, bins + 1)); q[0], q[-1] = -np.inf, np.inf
    pa, pb = np.histogram(a[~np.isnan(a)], q)[0] / (~np.isnan(a)).sum(), np.histogram(b[~np.isnan(b)], q)[0] / (~np.isnan(b)).sum()
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None); return float(((pb - pa) * np.log(pb / pa)).sum())
res["psi_train_vs_test"] = {c: psi(train[c].values.astype(float), test[c].values.astype(float)) for c in ["fico", "dti", "annual_inc", "loan_amnt", "revol_util", "payment_to_income"]}
res["psi_score"] = psi(gbm.predict_proba(lgbX(train))[:, 1], P["LightGBM"])
res["deciles"] = {k: deciles(y, p).to_dict("records") for k, p in P.items()}
imp = pd.Series(gbm.booster_.feature_importance("gain"), index=feats); res["lgbm_top_gain"] = (imp / imp.sum()).sort_values(ascending=False).head(10).to_dict()
json.dump(res, open(ROOT / "artifacts" / "results.json", "w"), indent=1, default=float)

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4)); C_ = {"Logistic regression": "#8a8f98", "LightGBM": "#1f6feb"}
for k, p in P.items():
    f, t, _ = roc_curve(y, p); ax[0].plot(f, t, color=C_[k], label=f"{k} (AUC {res['models'][k]['auc']:.3f})")
    dd = deciles(y, p); ax[1].plot(dd.dec, dd.bad_rate * 100, "o-", color=C_[k], label=k)
qs = list(res["calib_by_quarter"]); ax[2].plot(qs, [res["calib_by_quarter"][q]["pred"] * 100 for q in qs], "o-", color="#1f6feb", label="LightGBM mean predicted PD")
ax[2].plot(qs, [res["calib_by_quarter"][q]["obs"] * 100 for q in qs], "s-", color="#d1242f", label="Observed default rate")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, 2015 out-of-time test"); ax[0].legend(loc="lower right")
ax[1].axhline(y.mean() * 100, color="k", ls=":", lw=.8); ax[1].set(xlabel="Risk decile (1 = riskiest)", ylabel="Default rate %", title="Default rate by decile"); ax[1].legend()
ax[2].set(ylabel="Default rate %", title="Calibration drift by 2015 quarter"); ax[2].legend()
for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); (ROOT / "artifacts" / "figures").mkdir(parents=True, exist_ok=True); plt.savefig(ROOT / "artifacts" / "figures" / "oot_performance.png", dpi=150)

# ---------- console ----------
M = res["models"]
for k, v in M.items(): print(f"{k:20s} AUC {v['auc']:.4f} [{v['auc_ci'][0]:.4f},{v['auc_ci'][1]:.4f}]  KS {v['ks']:.4f} [{v['ks_ci'][0]:.4f},{v['ks_ci'][1]:.4f}]  Brier {v['brier']:.4f}  ECE {v['ece']:.4f}  meanPD {v['mean_pred']:.4f} vs obs {v['observed']:.4f}")
print(f"LendingClub int_rate benchmark AUC {res['lendingclub_pricing_benchmark']['auc']:.4f}  KS {res['lendingclub_pricing_benchmark']['ks']:.4f}")
print(f"DeLong dAUC {d:+.4f} se {se:.4f} p={pv:.2e}; boot CI {res['delong']['boot_ci']}")
print(f"Random-split LGBM AUC (optimistic) {res['random_split_lgbm_auc']:.4f}  vs out-of-time {M['LightGBM']['auc']:.4f}")
print("Strict label-lag variant:", res["strict_label_lag"])
print("AUC by quarter:", {q: round(v, 4) for q, v in res["auc_by_quarter"].items()})
print("Calib by quarter:", {q: (round(v['pred'], 3), round(v['obs'], 3)) for q, v in res["calib_by_quarter"].items()})
print("Recalibrated on val:", {k: round(v, 4) for k, v in res["recalibrated_lgbm"].items()})
print("PSI:", {k: round(v, 3) for k, v in res["psi_train_vs_test"].items()}, "score PSI", round(res["psi_score"], 3))
print(f"Approve-all net return on funded $: {allret*100:.2f}%")
for r in res["profit"]: print(f"  approve {r['approval_rate']:.0%}: LR {r['Logistic regression']*100:.2f}%  LGBM {r['LightGBM']*100:.2f}%  diff {r['diff']*100:+.2f}pp CI [{r['diff_ci'][0]*100:+.2f},{r['diff_ci'][1]*100:+.2f}]  profit LGBM ${r['profit_lgbm_$']/1e6:.1f}M vs LR ${r['profit_lr_$']/1e6:.1f}M")
print("top gain:", {k: round(v, 3) for k, v in res["lgbm_top_gain"].items()})
print(deciles(y, P["LightGBM"]).round(3).to_string(index=False))
