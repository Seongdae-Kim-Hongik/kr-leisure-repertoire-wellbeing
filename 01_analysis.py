#!/usr/bin/env python3
"""Korea National Leisure Activity Survey (2016-2025): trends, latent class analysis,
dose-response models, cross-fitted doubly robust estimates, Oaxaca-Blinder decompositions."""
import os, sys, re, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from causal_bulletproof_utils import cross_fitted_dml_aipw, cinelli_hazlett_and_oster

RDIR = os.environ.get("OUTPUT_DIR", "results")
os.makedirs(RDIR, exist_ok=True)

PARQ = os.environ["MDIS_LEISURE_PARQUET"]  # merged MDIS leisure survey file (not redistributed)
t = pq.read_table(PARQ)
cols = t.schema.names

def num_col(c):
    return pd.to_numeric(t[c].to_pandas(), errors="coerce") if c in cols else pd.Series(np.nan, index=range(t.num_rows))

def coalesce(cands):
    s = pd.Series(np.nan, index=range(t.num_rows), dtype="float64")
    for c in cands:
        if c in cols:
            s = s.fillna(num_col(c))
    return s

yr = num_col("연도").astype("Int64")

# ============================================================================
# PART A: 9-WAVE NATIONAL MACRO-SURVEILLANCE (2016–2025; N = 91,486)
# ============================================================================
wt = coalesce(["가중치", "[생성]_가중치", "최종가중값", "wt_최종가중값"]).fillna(1.0)
satis = coalesce(["전반적_여가생활_만족도", "q30_문30전반적_여가생활_만족도", "문30전반적_여가생활_만족도", "문30전반적인_여가생활_만족도", "문19_여가생활_만족도"])
hap_1_10 = coalesce(["현재_행복_수준_-_10점_척도", "현재_행복_수준", "q33_문33현재_행복_수준_-_10점_척도", "문33현재_행복_수준_-_10점_척도", "문33현재_행복수준(10점_척도)"])
hap_0_10 = num_col("현재_행복_수준(010점_11점_척도)")
# Harmonized 0-100 happiness + raw 10-point
hap_raw = hap_1_10.fillna(hap_0_10)
hap_100 = np.where(hap_1_10.notna(), (hap_1_10 - 1.0) / 9.0 * 100.0, np.where(hap_0_10.notna(), hap_0_10 / 10.0 * 100.0, np.nan))
hap_100 = pd.Series(hap_100, dtype="float64")

club_raw = coalesce(["지난_1년간_여가활동을_위한_동호회_참여_여부", "여가활동_위한_동호회_참여_여부", "q22_문22여가활동위한_동호회_참여_여부", "문22여가활동위한_동호회_참여_여부", "문22여가활동위한_동호회_참여", "문22동호회_참여_여부"])
club_bin = (club_raw == 1.0).astype("float64")
club_bin[club_raw.isna()] = np.nan

pubf_raw = coalesce(["생활권_내_공공문화여가시설_이용여부", "q19_문19생활권_내_공공문화여가시설_이용여부", "문19생활권_내_공공문화여가시설_이용여부", "문19생활권_내_공공문화여가시설_이용_여부"])
pubf_bin = (pubf_raw == 1.0).astype("float64")
pubf_bin[pubf_raw.isna()] = np.nan

comp1_raw = coalesce(["지난_1년간_가장_많이_참여한_여가활동_동반자(1순위)", "문2지난_1년간_가장_많이_참여한_1순위_여가활동_동반자", "q2_4_1_문2지난_1년간_가장_많이_참여한_1순위_여가활동_동반자", "가장_많이_참여한_1순위_여가활동_동반자", "문2지난_1년간_가장_많이_참여한_여가활동_동반자_-_1순위"])
# Check any missing 2019/2020 comp1 column names dynamically
for c in cols:
    if ("동반자" in c) and ("1순위" in c) and not any(b in c for b in ["2순위", "3순위", "4순위", "5순위"]):
        comp1_raw = comp1_raw.fillna(num_col(c))
solo_bin = (comp1_raw == 1.0).astype("float64")
solo_bin[comp1_raw.isna()] = np.nan

lt_wk = coalesce(["지난_1년_간_하루_평균_여가시간_-_평일", "하루_평균_여가시간_-_평일", "q13_1_1_문13지난_1년_간_하루_평균_여가시간_-_평일", "문13지난_1년_간_하루_평균_여가시간_-_평일", "문13-1지난_1년_간_하루_평균_여가시간_-_평일"])
lt_we = coalesce(["지난_1년_간_하루_평균_여가시간_-_휴일", "하루_평균_여가시간_-_휴일", "q13_1_2_문13지난_1년_간_하루_평균_여가시간_-_휴일", "문13지난_1년_간_하루_평균_여가시간_-_휴일", "문13-1지난_1년_간_하루_평균_여가시간_-_휴일"])
sm_wk = coalesce(["여가시간_중_스마트기기_이용_시간_-_평일", "q24_1_문24여가시간_중_스마트기기_이용_시간_-_평일", "문24일_평균_스마트기기_이용_시간-_평일", "문24-1하루_평균_여가시간_중_스마트기기_이용시간_-_평일"])
sm_we = coalesce(["여가시간_중_스마트기기_이용_시간_-_휴일", "q24_2_문24여가시간_중_스마트기기_이용_시간_-_휴일", "문24일_평균_스마트기기_이용_시간-_휴일", "문24-1하루_평균_여가시간_중_스마트기기_이용시간_-_휴일"])
# Check 2021 smart device column if named differently
for c in cols:
    if "스마트" in c and "평일" in c and "시간" in c:
        sm_wk = sm_wk.fillna(num_col(c))
    if "스마트" in c and "휴일" in c and "시간" in c:
        sm_we = sm_we.fillna(num_col(c))

# Weighted annual summary (2016–2025)
def wmean(v, w):
    m = v.notna() & w.notna()
    return float(np.average(v[m], weights=w[m])) if m.sum() > 0 else None

macro = pd.DataFrame({
    "yr": yr, "wt": wt, "satis": satis, "hap_raw": hap_raw, "hap_100": hap_100,
    "club": club_bin, "pubf": pubf_bin, "solo": solo_bin,
    "lt_wk": lt_wk, "lt_we": lt_we, "sm_wk": sm_wk, "sm_we": sm_we,
})
macro["lt_avg"] = (5.0 * macro["lt_wk"] + 2.0 * macro["lt_we"]) / 7.0
macro["sm_avg"] = (5.0 * macro["sm_wk"] + 2.0 * macro["sm_we"]) / 7.0
macro["sm_share"] = np.clip(macro["sm_avg"] / np.maximum(macro["lt_avg"], 0.25), 0.0, 1.0)

m9 = macro[macro["yr"].isin([2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025])].copy()
annual_macro = {}
print(f"=== PART A: 9-WAVE NATIONAL MACRO-SURVEILLANCE (2016–2025; N = {len(m9):,}) ===")
for y_val, g in m9.groupby("yr"):
    row = {
        "n": int(len(g)),
        "satis_mean": wmean(g["satis"], g["wt"]),
        "hap_raw_mean": wmean(g["hap_raw"], g["wt"]),
        "hap_100_mean": wmean(g["hap_100"], g["wt"]),
        "club_pct": wmean(g["club"], g["wt"]) * 100.0 if g["club"].notna().any() else None,
        "pubf_pct": wmean(g["pubf"], g["wt"]) * 100.0 if g["pubf"].notna().any() else None,
        "solo_pct": wmean(g["solo"], g["wt"]) * 100.0 if g["solo"].notna().any() else None,
        "lt_wk_hrs": wmean(g["lt_wk"], g["wt"]),
        "lt_we_hrs": wmean(g["lt_we"], g["wt"]),
        "sm_wk_hrs": wmean(g["sm_wk"], g["wt"]),
        "sm_we_hrs": wmean(g["sm_we"], g["wt"]),
        "sm_share_pct": wmean(g["sm_share"], g["wt"]) * 100.0 if g["sm_share"].notna().any() else None,
    }
    annual_macro[str(int(y_val))] = row
    sm_s = f"{row['sm_wk_hrs']:.2f}/{row['sm_we_hrs']:.2f}h ({row['sm_share_pct']:.1f}%)" if row["sm_wk_hrs"] is not None else "N/A"
    print(f"  {int(y_val)} (n={row['n']:5d}): Satis={row['satis_mean']:.2f} | Hap={row['hap_raw_mean']:.2f} | Solo={row['solo_pct']:.1f}% | PubFac={row['pubf_pct']:.1f}% | Club={row['club_pct']:.1f}% | Smart={sm_s}")

# ============================================================================
# PART B: 88-ACTIVITY REPERTOIRE PANEL (2022–2025; N = 40,189)
# ============================================================================
mask22 = yr.isin([2022, 2023, 2024, 2025]).values
idx22 = np.where(mask22)[0]
print(f"\n=== PART B: 2022–2025 HARMONIZED 88-ACTIVITY PANEL (N = {len(idx22):,}) ===")

# Coalesce all 88 binary activity columns (indices 1..88)
act_cols_by_num = {}
for c in cols:
    m = re.match(r"한_번_이상_참여한_여가활동_-_\((\d+)\)_(.*)", c)
    if m:
        act_cols_by_num.setdefault(int(m.group(1)), []).append(c)

act_mat = np.zeros((len(idx22), 88), dtype=np.float64)
for k in range(1, 89):
    if k in act_cols_by_num:
        s = pd.Series(np.nan, index=range(len(idx22)), dtype="float64")
        for c in act_cols_by_num[k]:
            vals = pd.to_numeric(t[c].to_pandas().iloc[idx22].reset_index(drop=True), errors="coerce")
            s = s.fillna(vals)
        act_mat[:, k - 1] = (s.fillna(0.0).values >= 1.0).astype(np.float64)

# Verify activity counts
act_count = act_mat.sum(axis=1)
print(f"  Mean distinct activities participated in past year: {act_count.mean():.2f} (SD={act_count.std():.2f}, median={np.median(act_count):.0f}, max={act_count.max():.0f})")

# Build 6 behavioral domain binary indicators (from 88 activities) + 2 infrastructure/social indicators
def dom_any(nums):
    cols_idx = [n - 1 for n in nums]
    return (act_mat[:, cols_idx].sum(axis=1) >= 1).astype(np.float64)

def dom_cnt(nums):
    cols_idx = [n - 1 for n in nums]
    return act_mat[:, cols_idx].sum(axis=1)

d = pd.DataFrame({
    "yr": yr.iloc[idx22].astype(int).values,
    "wt": wt.iloc[idx22].values,
    "sex": num_col("성별").iloc[idx22].values,
    "age": coalesce(["연령", "[생성]_연령"]).iloc[idx22].values,
    "edu": coalesce(["학력", "[생성]_학력"]).iloc[idx22].values,
    "inc": coalesce(["가구_소득", "[생성]_가구_소득"]).iloc[idx22].values,
    "reg": coalesce(["지역규모", "[생성]_지역규모"]).iloc[idx22].values,
    "satis": satis.iloc[idx22].values,
    "hap": hap_raw.iloc[idx22].values,
    "hap_100": hap_100.iloc[idx22].values,
    "bal": num_col("일(학업)과_여가의_균형").iloc[idx22].values,
    "club": club_bin.iloc[idx22].values,
    "pubf": pubf_bin.iloc[idx22].values,
    "solo": solo_bin.iloc[idx22].values,
    "lt_wk": lt_wk.iloc[idx22].values,
    "lt_we": lt_we.iloc[idx22].values,
    "sm_wk": sm_wk.iloc[idx22].values,
    "sm_we": sm_we.iloc[idx22].values,
    "cost": num_col("지난_1년간_여가활동을_위한_지출액(월_평균)").iloc[idx22].values,
    "act_count": act_count,
    # 6 Core Activity Domains from 88 items
    "dom_arts_view": dom_any(range(1, 9)),                # (1)-(8) Museums, concerts, theater, cinema
    "dom_creative":  dom_any(list(range(9, 16)) + [65, 68]), # (9)-(15), reading (65), lifelong learning (68)
    "dom_sport":     dom_any(list(range(20, 38)) + [55]), # (20)-(37) Active sports + hiking (55)
    "dom_nature":    dom_any(range(38, 49)),              # (38)-(48) Heritage, nature, forest, camping, travel
    "dom_digital":   dom_any([19, 57, 58, 59, 66, 75]),   # e-sports, SNS/media, gaming, webtoon, OTT/mobile video
    "dom_social":    dom_any([80, 81, 83, 85, 86, 87]),   # volunteer, religious, family, alumni, friends, clubs
    "dom_tv_rest":   dom_any([73, 74, 79]),               # nap, TV, doing nothing
})

# Impute smartphone hours as 0 when non-user (blank in survey = 0 smartphone leisure hours; verify!)
d["sm_wk"] = d["sm_wk"].fillna(0.0)
d["sm_we"] = d["sm_we"].fillna(0.0)
d["lt_avg"] = (5.0 * d["lt_wk"] + 2.0 * d["lt_we"]) / 7.0
d["sm_avg"] = (5.0 * d["sm_wk"] + 2.0 * d["sm_we"]) / 7.0
d["sm_share"] = np.clip(d["sm_avg"] / np.maximum(d["lt_avg"], 0.25), 0.0, 1.0)
d["high_smart_share"] = (d["sm_share"] >= 0.50).astype(float)
d["active_domains"] = d["dom_arts_view"] + d["dom_creative"] + d["dom_sport"] + d["dom_nature"] + d["dom_social"]
d["omnivore"] = (d["active_domains"] >= 4).astype(float)
d["work_balanced"] = (d["bal"] >= 4.0).astype(float)
d["log_cost"] = np.log1p(np.maximum(d["cost"].fillna(0.0), 0.0) / 10000.0) # log(1 + 만원)

# Drop tiny missingness if any
req = ["sex", "age", "edu", "inc", "reg", "satis", "hap", "bal", "club", "pubf", "solo", "lt_avg"]
d = d.dropna(subset=req).reset_index(drop=True)
N22 = len(d)
print(f"  Complete 2022–2025 analytic sample: N = {N22:,}")

# Normalize weights
d["w_norm"] = d["wt"] / d["wt"].mean()
d["female"] = (d["sex"] == 2.0).astype(float)
d["college"] = (d["edu"] == 4.0).astype(float)
d["edu_low"] = (d["edu"] <= 2.0).astype(float)
d["high_inc"] = (d["inc"] >= 6.0).astype(float) # >=5M KRW/mo
d["low_inc"] = (d["inc"] <= 2.0).astype(float)  # <2M KRW/mo
d["age60p"] = (d["age"] >= 6.0).astype(float)
d["age_15_29"] = (d["age"] <= 2.0).astype(float)
d["age_40_59"] = (d["age"].isin([4.0, 5.0])).astype(float)
d["metro"] = (d["reg"] == 1.0).astype(float)
d["rural"] = (d["reg"] == 3.0).astype(float)
for yv in [2023, 2024, 2025]:
    d[f"y_{yv}"] = (d["yr"] == yv).astype(float)

sample_22 = {
    "n_macro_2016_2025": int(len(m9)),
    "n_panel_2022_2025": int(N22),
    "female_pct": wmean(d["female"], d["wt"]) * 100.0,
    "college_pct": wmean(d["college"], d["wt"]) * 100.0,
    "high_inc_pct": wmean(d["high_inc"], d["wt"]) * 100.0,
    "age60p_pct": wmean(d["age60p"], d["wt"]) * 100.0,
    "metro_pct": wmean(d["metro"], d["wt"]) * 100.0,
    "satis_mean": wmean(d["satis"], d["wt"]),
    "hap_mean": wmean(d["hap"], d["wt"]),
    "act_count_mean": wmean(d["act_count"], d["wt"]),
    "sm_share_pct": wmean(d["sm_share"], d["wt"]) * 100.0,
    "high_smart_pct": wmean(d["high_smart_share"], d["wt"]) * 100.0,
    "solo_pct": wmean(d["solo"], d["wt"]) * 100.0,
    "club_pct": wmean(d["club"], d["wt"]) * 100.0,
    "pubf_pct": wmean(d["pubf"], d["wt"]) * 100.0,
    "omnivore_pct": wmean(d["omnivore"], d["wt"]) * 100.0,
}

# ============================================================================
# 1. MULTI-START BERNOULLI LCA (K = 2..5) ACROSS 8 LEISURE-REPERTOIRE INDICATORS
# ============================================================================
lca_cols = ["dom_arts_view", "dom_creative", "dom_sport", "dom_nature", "dom_digital", "dom_social", "pubf", "club"]
X_lca = d[lca_cols].values.astype(np.float64)

def fit_bernoulli_lca(X, K, n_starts=10, max_iter=150, tol=1e-5, seed=42):
    rng = np.random.default_rng(seed)
    N, J = X.shape
    best = None
    for s in range(n_starts):
        pi = rng.dirichlet(np.ones(K) * 2.0)
        theta = rng.uniform(0.15, 0.85, size=(K, J))
        prev_ll = -np.inf
        for _ in range(max_iter):
            th = np.clip(theta, 1e-5, 1 - 1e-5)
            log_p = X @ np.log(th).T + (1.0 - X) @ np.log(1.0 - th).T + np.log(np.clip(pi, 1e-8, 1.0))
            m = log_p.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(log_p - m).sum(axis=1, keepdims=True))
            ll = float(lse.sum())
            resp = np.exp(log_p - lse)
            Nk = resp.sum(axis=0) + 1e-8
            pi = Nk / N
            theta = (resp.T @ X) / Nk[:, None]
            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll
        n_par = (K - 1) + K * J
        bic = -2.0 * ll + n_par * np.log(N)
        aic = -2.0 * ll + 2.0 * n_par
        ent = 1.0 - float(-(resp * np.log(np.clip(resp, 1e-12, 1.0))).sum() / (N * np.log(K)))
        if best is None or ll > best["ll"]:
            best = {"K": K, "ll": ll, "bic": bic, "aic": aic, "entropy": ent, "n_par": n_par, "pi": pi, "theta": theta, "resp": resp}
    return best

lca_fit = []
best4 = None
print("\n=== 1. MULTI-START BERNOULLI LCA (K = 2..5) ===")
for K in [2, 3, 4, 5]:
    res = fit_bernoulli_lca(X_lca, K, n_starts=10, seed=100 + K)
    lca_fit.append({k: res[k] for k in ["K", "ll", "bic", "aic", "entropy", "n_par"]})
    print(f"  K={K}: LL={res['ll']:,.1f} | BIC={res['bic']:,.1f} | AIC={res['aic']:,.1f} | Entropy={res['entropy']:.3f}")
    if K == 4:
        best4 = res

# Order K=4 classes by mean active_domains (highest -> lowest)
cls_raw = best4["resp"].argmax(axis=1)
order = np.argsort([-d.loc[cls_raw == k, "active_domains"].mean() for k in range(4)])
cls_map = {old: new for new, old in enumerate(order)}
d["lca4"] = pd.Series(cls_raw).map(cls_map).values

lca4_profiles = []
for new_k, old_k in enumerate(order):
    w_k = best4["resp"][:, old_k] * d["wt"].values
    share = float(w_k.sum() / d["wt"].sum() * 100.0)
    probs = [float(best4["theta"][old_k, j]) for j in range(len(lca_cols))]
    prof = {
        "idx": new_k,
        "share_pct": share,
        "item_probs": probs,
        "mean_satis": float(np.average(d["satis"].values, weights=w_k)),
        "mean_hap": float(np.average(d["hap"].values, weights=w_k)),
        "mean_act_cnt": float(np.average(d["act_count"].values, weights=w_k)),
        "mean_sm_share_pct": float(np.average(d["sm_share"].values, weights=w_k) * 100.0),
        "solo_pct": float(np.average(d["solo"].values, weights=w_k) * 100.0),
        "mean_cost_krw": float(np.average(d["cost"].fillna(0.0).values, weights=w_k)),
        "high_inc_pct": float(np.average(d["high_inc"].values, weights=w_k) * 100.0),
        "age60p_pct": float(np.average(d["age60p"].values, weights=w_k) * 100.0),
    }
    lca4_profiles.append(prof)
    print(f"  Class {new_k+1} ({share:4.1f}%): Arts={probs[0]*100:4.1f} Creat={probs[1]*100:4.1f} Sport={probs[2]*100:4.1f} Nat={probs[3]*100:4.1f} Dig={probs[4]*100:4.1f} Soc={probs[5]*100:4.1f} PubF={probs[6]*100:4.1f} Club={probs[7]*100:4.1f} | Satis={prof['mean_satis']:.2f} Hap={prof['mean_hap']:.2f} Acts={prof['mean_act_cnt']:.1f} SmSh={prof['mean_sm_share_pct']:.1f}% Solo={prof['solo_pct']:.1f}%")

# ============================================================================
# 2. ACTIVE DOMAIN DIVERSITY DOSE-RESPONSE (0 TO 5 ACTIVE DOMAINS)
# ============================================================================
print("\n=== 2. ACTIVE LEISURE DOMAIN DIVERSITY DOSE-RESPONSE (0 TO 5 DOMAINS) ===")
cov_dr = ["female", "age_15_29", "age_40_59", "age60p", "college", "edu_low", "high_inc", "low_inc", "metro", "rural", "lt_avg", "log_cost", "y_2023", "y_2024", "y_2025"]
d["dom_int"] = d["active_domains"].astype(int)
X_dr = d[cov_dr].copy()
for k in range(1, 6):
    X_dr[f"dom_{k}"] = (d["dom_int"] == k).astype(float)
X_dr = sm.add_constant(X_dr)
m_dr_s = sm.WLS(d["satis"], X_dr, weights=d["w_norm"]).fit(cov_type="HC3")
m_dr_h = sm.WLS(d["hap"], X_dr, weights=d["w_norm"]).fit(cov_type="HC3")
dose_domains = {}
for k in range(6):
    sub = d[d["dom_int"] == k]
    dose_domains[str(k)] = {
        "n": int(len(sub)),
        "pct": float(sub["wt"].sum() / d["wt"].sum() * 100.0),
        "raw_satis": wmean(sub["satis"], sub["wt"]),
        "raw_hap": wmean(sub["hap"], sub["wt"]),
        "adj_satis_diff": 0.0 if k == 0 else float(m_dr_s.params[f"dom_{k}"]),
        "adj_satis_se":   0.0 if k == 0 else float(m_dr_s.bse[f"dom_{k}"]),
        "adj_hap_diff":   0.0 if k == 0 else float(m_dr_h.params[f"dom_{k}"]),
        "adj_hap_se":     0.0 if k == 0 else float(m_dr_h.bse[f"dom_{k}"]),
    }
    dd = dose_domains[str(k)]
    print(f"  {k} Active Domains (n={dd['n']:5d}, {dd['pct']:4.1f}%): Satis={dd['raw_satis']:.2f} (adj {dd['adj_satis_diff']:+.3f}) | Hap={dd['raw_hap']:.2f} (adj {dd['adj_hap_diff']:+.3f})")

# ============================================================================
# 3. 5-FOLD CROSS-FITTED DR-AIPW CAUSAL RETURNS + OSTER / RV / E-VALUE
# ============================================================================
print("\n=== 3. 5-FOLD CROSS-FITTED DR-AIPW CAUSAL MECHANISMS ===")
base_covs = ["female", "age_15_29", "age_40_59", "age60p", "college", "edu_low", "high_inc", "low_inc", "metro", "rural", "lt_avg", "log_cost", "y_2023", "y_2024", "y_2025"]
causal_specs = [
    ("smart_satis",  "high_smart_share", "satis", base_covs + ["active_domains", "solo", "work_balanced"], "High Smartphone Share (>=50%) -> Leisure Satisfaction"),
    ("smart_hap",    "high_smart_share", "hap",   base_covs + ["active_domains", "solo", "work_balanced"], "High Smartphone Share (>=50%) -> Happiness"),
    ("omni_satis",   "omnivore",         "satis", base_covs + ["high_smart_share", "solo", "work_balanced"], "Active Omnivore (>=4 Domains) -> Leisure Satisfaction"),
    ("omni_hap",     "omnivore",         "hap",   base_covs + ["high_smart_share", "solo", "work_balanced"], "Active Omnivore (>=4 Domains) -> Happiness"),
    ("club_satis",   "club",             "satis", base_covs + ["active_domains", "high_smart_share", "pubf", "work_balanced"], "Leisure Club (adj. diversity) -> Leisure Satisfaction"),
    ("club_hap",     "club",             "hap",   base_covs + ["active_domains", "high_smart_share", "pubf", "work_balanced"], "Leisure Club (adj. diversity) -> Happiness"),
    ("pubf_satis",   "pubf",             "satis", base_covs + ["active_domains", "high_smart_share", "club", "work_balanced"], "Public Cultural Facility -> Leisure Satisfaction"),
    ("pubf_hap",     "pubf",             "hap",   base_covs + ["active_domains", "high_smart_share", "club", "work_balanced"], "Public Cultural Facility -> Happiness"),
    ("solo_satis",   "solo",             "satis", base_covs + ["active_domains", "high_smart_share", "work_balanced"], "Solo Primary Leisure -> Leisure Satisfaction"),
    ("solo_hap",     "solo",             "hap",   base_covs + ["active_domains", "high_smart_share", "work_balanced"], "Solo Primary Leisure -> Happiness"),
    ("bal_satis",    "work_balanced",    "satis", base_covs + ["active_domains", "high_smart_share", "solo"], "Work-Leisure Balance -> Leisure Satisfaction"),
    ("bal_hap",      "work_balanced",    "hap",   base_covs + ["active_domains", "high_smart_share", "solo"], "Work-Leisure Balance -> Happiness"),
]

causal_aipw = {}
for cid, tr, oc, ccols, lbl in causal_specs:
    res = cross_fitted_dml_aipw(d[ccols], d[tr], d[oc], sample_weight=d["w_norm"], n_splits=5, seed=42)
    m_sh = sm.WLS(d[oc], sm.add_constant(d[[tr]]), weights=d["w_norm"]).fit()
    m_lg = sm.WLS(d[oc], sm.add_constant(d[[tr] + ccols]), weights=d["w_norm"]).fit(cov_type="HC3")
    y_sd = float(d[oc].std())
    sens = cinelli_hazlett_and_oster(
        float(m_sh.params[tr]), float(m_sh.rsquared),
        float(m_lg.params[tr]), float(m_lg.rsquared),
        float(m_lg.bse[tr]), int(m_lg.df_resid), sd_y=y_sd
    )
    smd = float(res["dml_ate"] / y_sd)
    causal_aipw[cid] = {
        "label": lbl, "n": int(len(d)), "y_sd": y_sd,
        "ate": float(res["dml_ate"]), "se": float(res["dml_se"]),
        "ci_lo": float(res["dml_ci_lo"]), "ci_hi": float(res["dml_ci_hi"]),
        "p": float(res["dml_p"]), "smd": smd,
        "ols_long": float(m_lg.params[tr]),
        "oster_delta": float(sens["oster_delta"]),
        "rv_q1_pct": float(sens["rv_q1_pct"]),
        "rv_q1_a05_pct": float(sens["rv_q1_a05_pct"]),
        "e_val": float(sens["e_value"]),
        "e_val_ci": float(sens["e_value_ci"]),
    }
    c = causal_aipw[cid]
    print(f"  {lbl:54s} | ATE={c['ate']:+.3f} (SMD={c['smd']:+.2f}) | Oster={c['oster_delta']:6.2f} | RV={c['rv_q1_pct']:4.1f}% | E={c['e_val']:.2f}")

# ============================================================================
# 4. OAXACA-BLINDER TWO-FOLD STRUCTURAL EQUITY DECOMPOSITIONS
# ============================================================================
print("\n=== 4. OAXACA-BLINDER TWO-FOLD DECOMPOSITIONS ===")
def oaxaca_pooled(df_in, group_col, y_col, x_cols, w_col="w_norm"):
    g1 = df_in[df_in[group_col] == 1]
    g0 = df_in[df_in[group_col] == 0]
    X_p = sm.add_constant(df_in[x_cols + [group_col]])
    m_p = sm.WLS(df_in[y_col], X_p, weights=df_in[w_col]).fit()
    b_p = m_p.params[x_cols]
    y1 = float(np.average(g1[y_col], weights=g1[w_col]))
    y0 = float(np.average(g0[y_col], weights=g0[w_col]))
    raw = y1 - y0
    by_var = {}
    for xc in x_cols:
        mx1 = float(np.average(g1[xc], weights=g1[w_col]))
        mx0 = float(np.average(g0[xc], weights=g0[w_col]))
        by_var[xc] = float((mx1 - mx0) * b_p[xc])
    expl = float(sum(by_var.values()))
    unexpl = float(raw - expl)
    return {
        "y1": y1, "y0": y0, "raw_gap": raw, "explained": expl, "unexplained": unexpl,
        "explained_pct": float(expl / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "unexplained_pct": float(unexpl / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "by_var": by_var,
    }

# (a) High-Income (>=5M) vs Low-Income (<2M) Happiness Gap
sub_inc = d[(d["high_inc"] == 1) | (d["low_inc"] == 1)].copy()
sub_inc["grp_hi"] = (sub_inc["high_inc"] == 1).astype(float)
ox_inc_hap = oaxaca_pooled(sub_inc, "grp_hi", "hap", ["female", "age60p", "college", "metro", "active_domains", "log_cost", "club", "pubf", "sm_share", "solo", "work_balanced"])

# (b) High-Income vs Low-Income Active Omnivore Leisure Gap
ox_inc_omni = oaxaca_pooled(sub_inc, "grp_hi", "omnivore", ["female", "age60p", "college", "metro", "lt_avg", "log_cost", "club", "pubf", "sm_share", "work_balanced"])

# (c) Older Adults (60+) vs Younger (<60) Happiness Gap
ox_age_hap = oaxaca_pooled(d, "age60p", "hap", ["female", "college", "high_inc", "low_inc", "metro", "active_domains", "log_cost", "club", "pubf", "sm_share", "solo", "work_balanced"])

# (d) Metro vs Rural Public Cultural/Leisure Facility Gap
sub_reg = d[(d["metro"] == 1) | (d["rural"] == 1)].copy()
sub_reg["grp_met"] = (sub_reg["metro"] == 1).astype(float)
ox_reg_pubf = oaxaca_pooled(sub_reg, "grp_met", "pubf", ["female", "age60p", "college", "high_inc", "low_inc", "active_domains", "log_cost", "club"])

oaxaca = {
    "inc_hap": ox_inc_hap,
    "inc_omni": ox_inc_omni,
    "age60_hap": ox_age_hap,
    "metro_pubf": ox_reg_pubf,
}
for k, v in oaxaca.items():
    print(f"  {k:12s}: y1={v['y1']:.3f} vs y0={v['y0']:.3f} | raw={v['raw_gap']:+.3f} | explained={v['explained']:+.3f} ({v['explained_pct']:.1f}%) | unexplained={v['unexplained']:+.3f}")

# Save master JSON
OUT = {
    "sample": sample_22,
    "annual_macro_2016_2025": annual_macro,
    "lca_fit": lca_fit,
    "lca4_profiles": lca4_profiles,
    "dose_domains": dose_domains,
    "causal_aipw": causal_aipw,
    "oaxaca": oaxaca,
}
out_p = os.path.join(RDIR, "w2_p5_03_master_results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
print("\n[SAVED]", out_p)
