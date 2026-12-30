#!/usr/bin/env python3
"""Figures 1-4, drawn from the output of 01_analysis.py."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RDIR = os.environ.get("OUTPUT_DIR", "results")
R = json.load(open(os.path.join(RDIR, "w2_p5_03_master_results.json"), encoding="utf-8"))
FIG_DIR = os.path.join(RDIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"
INDIGO = "#4F46E5"

# ============================================================================
# FIGURE 1: 9-Wave National Digital-Leisure & Solitude Surveillance (2016-2025)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
yrs = ["2016", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025"]
x = np.arange(len(yrs))
M = R["annual_macro_2016_2025"]

solo  = [M[y]["solo_pct"] for y in yrs]
smsh  = [M[y]["sm_share_pct"] for y in yrs]
pubf  = [M[y]["pubf_pct"] for y in yrs]
club  = [M[y]["club_pct"] for y in yrs]

ax1.axvspan(2.5, 4.5, color="#FEF3C7", alpha=0.60, zorder=0, label="COVID-19 Shock (2020–2021)")
ax1.plot(x, solo, "-o", color=NAVY, lw=2.3, ms=5.8, label="Solo Primary Leisure (%)")
ax1.plot(x, smsh, "--s", color=CRIMSON, lw=2.3, ms=5.6, label="Smart-Device Share of Leisure (%)")
ax1.plot(x, pubf, "-.^", color=TEAL, lw=2.1, ms=5.8, label="Public Cultural Facility Use (%)")
ax1.plot(x, club, ":D", color=AMBER, lw=2.1, ms=5.2, label="Organized Leisure Club (%)")
for i in [0, 2, 3, 4, 8]:
    ax1.text(x[i], solo[i] + 2.0, f"{solo[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax1.text(x[i], smsh[i] - 2.6 if i in [0, 2, 8] else smsh[i] + 1.8, f"{smsh[i]:.1f}",
             ha="center", va="top" if i in [0, 2, 8] else "bottom", fontsize=7.5, color=CRIMSON, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(yrs, fontsize=8.4)
ax1.set_ylim(0, 88)
ax1.set_ylabel("Survey-Weighted National Share (%)")
ax1.set_title("A. Leisure Indicators", pad=10, fontsize=9.8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)
ax1.grid(axis="y", alpha=0.22, ls=":")

sm_wk = [M[y]["sm_wk_hrs"] for y in yrs]
sm_we = [M[y]["sm_we_hrs"] for y in yrs]
satis = [M[y]["satis_mean"] for y in yrs]

ax2.axvspan(2.5, 4.5, color="#FEF3C7", alpha=0.60, zorder=0, label="COVID-19 Shock (2020–2021)")
ax2.plot(x, sm_we, "-o", color=CRIMSON, lw=2.2, ms=5.8, label="Weekend Device Use (hrs/day)")
ax2.plot(x, sm_wk, "--s", color=AMBER, lw=2.2, ms=5.6, label="Weekday Device Use (hrs/day)")
for i in [0, 3, 5, 8]:
    ax2.text(x[i], sm_we[i] + 0.09, f"{sm_we[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=CRIMSON, fontweight="bold")
for i in [0, 2, 5, 8]:
    ax2.text(x[i], sm_wk[i] - 0.11, f"{sm_wk[i]:.2f}", ha="center", va="top", fontsize=7.6, color="#B45309", fontweight="bold")
ax2.text(x[3] + 0.14, sm_wk[3] + 0.08, f"{sm_wk[3]:.2f}", ha="left", va="bottom", fontsize=7.6, color="#B45309", fontweight="bold")
ax2.set_xticks(x); ax2.set_xticklabels(yrs, fontsize=8.4)
ax2.set_ylim(0.8, 3.25)
ax2.set_ylabel("Daily Smart-Device Hours in Leisure (hrs/day)", color=CRIMSON)
ax2.tick_params(axis="y", labelcolor=CRIMSON)

ax2b = ax2.twinx()
ax2b.spines["top"].set_visible(False)
ax2b.spines["right"].set_visible(True)
ax2b.plot(x, satis, "-.^", color=TEAL, lw=2.2, ms=6.0, label="Leisure Satisfaction (1–7, right)")
ax2b.set_ylim(3.9, 5.25)
ax2b.set_ylabel("Overall Leisure Satisfaction (1–7 Scale)", color=TEAL)
ax2b.tick_params(axis="y", labelcolor=TEAL)
ax2b.text(8, satis[8] + 0.04, f"{satis[8]:.2f}", ha="center", va="bottom", fontsize=7.8, color=TEAL, fontweight="bold")
ax2b.text(4, satis[4] - 0.06, f"{satis[4]:.2f}", ha="center", va="top", fontsize=7.8, color=TEAL, fontweight="bold")

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)
ax2.set_title("B. Device Hours and Leisure Satisfaction", pad=10, fontsize=9.8)
ax2.grid(axis="y", alpha=0.20, ls=":")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig1_9Wave_Digital_Solitude_Surveillance.png"))
plt.close()

# ============================================================================
# FIGURE 2: Four-Class 88-Activity Leisure Repertoire LCA Profile Plot (N=40,189)
# ============================================================================
fig, ax = plt.subplots(figsize=(12.6, 5.7))
item_lbls = ["Cultural Arts\nViewing", "Creative Arts &\nLearning", "Active Sport &\nFitness",
             "Outdoor Nature\n& Tourism", "Digital Screen\n& Gaming", "Social & Civic\nEngagement",
             "Public Cultural\nFacility Use", "Organized\nLeisure Club"]
xl = np.arange(8)
ax.axvspan(-0.45, 5.45, color="#EFF6FF", alpha=0.52, zorder=0)
ax.axvspan(5.55, 7.45, color="#F0FDF4", alpha=0.55, zorder=0)
ax.axvline(5.5, color="#94A3B8", ls="--", lw=1.1)

LP = R["lca4_profiles"]
styles = [
    (NAVY,    "-o",  f"Class 1: Cultural–Active Omnivores ({LP[0]['share_pct']:.1f}% | Satis {LP[0]['mean_satis']:.2f}, Hap {LP[0]['mean_hap']:.2f}, 22.9 acts)"),
    (AMBER,   "--D", f"Class 2: Digitally Tethered Casuals ({LP[1]['share_pct']:.1f}% | Satis {LP[1]['mean_satis']:.2f}, Hap {LP[1]['mean_hap']:.2f}, 16.5 acts)"),
    (TEAL,    "-s",  f"Class 3: Civic–Sport Club Joiners ({LP[2]['share_pct']:.1f}% | Satis {LP[2]['mean_satis']:.2f}, Hap {LP[2]['mean_hap']:.2f}, 13.6 acts)"),
    (CRIMSON, ":^",  f"Class 4: Leisure-Deprived Homebound ({LP[3]['share_pct']:.1f}% | Satis {LP[3]['mean_satis']:.2f}, Hap {LP[3]['mean_hap']:.2f}, 8.0 acts)"),
]
for prof, (col, fmt, lbl) in zip(LP, styles):
    ax.plot(xl, np.array(prof["item_probs"]) * 100.0, fmt, color=col, lw=2.4, ms=6.8, label=lbl, zorder=3)

ax.text(2.5, 105.5, "88-Activity Behavioral Repertoire Domains", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=NAVY)
ax.text(6.5, 105.5, "Civic & Club Infrastructure", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color="#065F46")
ax.set_xticks(xl); ax.set_xticklabels(item_lbls, fontsize=8.6)
ax.set_xlim(-0.45, 7.45)
ax.set_ylim(-3, 117)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Domain Participation Probability (%)")
ax.set_title("Four-Class Post-Pandemic Leisure Repertoire Typology Among 40,189 Korean Citizens (2022–2025)", pad=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
ax.grid(axis="y", alpha=0.22, ls=":")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "Fig2_LCA_4Class_Leisure_Repertoires.png"))
plt.close()

# ============================================================================
# FIGURE 3: (A) Active Domain Dose-Response & (B) 5-Fold DR-AIPW Mechanisms
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.18]})

doms = [str(i) for i in range(6)]
xd = np.arange(6)
DD = R["dose_domains"]
hb = [DD[k]["adj_hap_diff"] for k in doms]
hs = [DD[k]["adj_hap_se"] for k in doms]
sb = [DD[k]["adj_satis_diff"] for k in doms]
ss = [DD[k]["adj_satis_se"] for k in doms]

ax1.errorbar(xd, hb, yerr=[1.96*s for s in hs], fmt="-o", color=NAVY, lw=2.3, ms=6.2, capsize=3.2, label="Subjective Happiness Difference (0–10 Scale)")
ax1.errorbar(xd, sb, yerr=[1.96*s for s in ss], fmt="--s", color=TEAL, lw=2.2, ms=6.0, capsize=3.2, label="Leisure Satisfaction Difference (1–7 Scale)")
for i in range(1, 6):
    ax1.text(xd[i], hb[i] + 1.96*hs[i] + 0.025, f"+{hb[i]:.2f}", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
    ax1.text(xd[i], sb[i] - 1.96*ss[i] - 0.028, f"{sb[i]:+.2f}", ha="center", va="top", fontsize=7.8, color=TEAL, fontweight="bold")
ax1.axhline(0.0, color="#64748B", ls=":", lw=1.0)
ax1.set_xticks(xd); ax1.set_xticklabels([str(i) for i in range(6)], fontsize=9.0)
ax1.set_xlabel("Number of Active Leisure Domains (0–5)")
ax1.set_ylim(-0.22, 1.12)
ax1.set_ylabel("Adjusted Difference vs. 0 Active Domains (95% CI)")
ax1.set_title("A. Active Leisure Domain Diversity Dose–Response", pad=10, fontsize=9.8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
ax1.grid(alpha=0.22, ls=":")

# Panel B: 5-Fold DR-AIPW Standardized Differences (SMD)
CA = R["causal_aipw"]
c_specs = [
    ("bal_satis",   "Work–Leisure Balance → Satisfaction",   NAVY),
    ("bal_hap",     "Work–Leisure Balance → Happiness",      NAVY),
    ("club_satis",  "Leisure Club (adj. div.) → Satisfaction", TEAL),
    ("club_hap",    "Leisure Club (adj. div.) → Happiness",  TEAL),
    ("omni_satis",  "Active Omnivore (>=4 Dom.) → Satis.",   INDIGO),
    ("omni_hap",    "Active Omnivore (>=4 Dom.) → Happiness", INDIGO),
    ("pubf_satis",  "Public Cultural Facility → Satisfaction", AMBER),
    ("smart_satis", "Device Share >=50% → Satisfaction", SLATE),
    ("smart_hap",   "Device Share >=50% → Happiness",   SLATE),
    ("solo_hap",    "Solo Primary Leisure → Happiness",      CRIMSON),
]
yb = np.arange(len(c_specs))[::-1]
for yi, (cid, lbl, col) in zip(yb, c_specs):
    c = CA[cid]
    smd = c["smd"]; se_s = c["se"] / c["y_sd"]
    ax2.errorbar(smd, yi, xerr=1.96*se_s, fmt="o", color=col, capsize=3.0, ms=6.0, lw=1.9)
    ax2.text(1.02, yi, f"SMD {smd:+.2f} | RV {c['rv_q1_pct']:.1f}% | E={c['e_val']:.2f}",
             transform=ax2.get_yaxis_transform(), va="center", ha="left", fontsize=7.9, color="#1E293B")
ax2.axvline(0.0, color="#64748B", ls="--", lw=1.0)
ax2.set_yticks(yb); ax2.set_yticklabels([s[1] for s in c_specs], fontsize=8.3)
ax2.set_xlim(-0.16, 0.90)
ax2.set_xlabel("Cross-Fitted DR-AIPW Standardized Difference (SMD, 95% CI)")
ax2.set_title("B. Doubly Robust Estimates", pad=10, fontsize=9.8)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.4)
fig.subplots_adjust(right=0.79)
plt.savefig(os.path.join(FIG_DIR, "Fig3_Diversity_DoseResponse_and_DRAIPW.png"))
plt.close()

# ============================================================================
# FIGURE 4: Oaxaca-Blinder Decompositions (Rich-Poor & Aging Happiness Gaps)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

ox_ih = R["oaxaca"]["inc_hap"]
bv_ih = ox_ih["by_var"]
comps1 = [
    ("Total Income Gap", ox_ih["raw_gap"], NAVY),
    ("Total Explained (33.1%)", ox_ih["explained"], TEAL),
    ("  Active Leisure Diversity", bv_ih["active_domains"], "#0D9488"),
    ("  Leisure Expenditure", bv_ih["log_cost"], "#0D9488"),
    ("  College Education", bv_ih["college"], "#0D9488"),
    ("  Club & Public Facility", bv_ih["club"] + bv_ih["pubf"], "#0D9488"),
    ("  Work–Leisure Balance", bv_ih["work_balanced"], AMBER),
    ("Unexplained Residual", ox_ih["unexplained"], CRIMSON),
]
y1 = np.arange(len(comps1))[::-1]
for yi, (lbl, val, col) in zip(y1, comps1):
    ax1.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.022 if val >= 0 else -0.022
    ha = "left" if val >= 0 else "right"
    ax1.text(val + dx, yi, f"{val:+.3f}", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax1.axvline(0.0, color="#334155", lw=1.0)
ax1.set_yticks(y1); ax1.set_yticklabels([c[0] for c in comps1], fontsize=8.5)
ax1.set_xlim(-0.22, 0.85)
ax1.set_xlabel("Contribution to High- vs. Low-Income Happiness Gap (0–10 pts)")
ax1.set_title("A. High (>=5M) vs. Low (<2M KRW) Income Gap (+0.673)", pad=10, fontsize=9.7)
ax1.grid(axis="x", alpha=0.22, ls=":")

ox_ah = R["oaxaca"]["age60_hap"]
bv_ah = ox_ah["by_var"]
comps2 = [
    ("Total Age 60+ Gap", ox_ah["raw_gap"], NAVY),
    ("Total Explained (116.1%)", ox_ah["explained"], TEAL),
    ("  Active Leisure Diversity", bv_ah["active_domains"], "#0D9488"),
    ("  Household Income", bv_ah["high_inc"] + bv_ah["low_inc"], "#0D9488"),
    ("  Spending & Education", bv_ah["log_cost"] + bv_ah["college"], "#0D9488"),
    ("  Work–Leisure Balance", bv_ah["work_balanced"], AMBER),
    ("Unexplained", ox_ah["unexplained"], CRIMSON),
]
y2 = np.arange(len(comps2))[::-1]
for yi, (lbl, val, col) in zip(y2, comps2):
    ax2.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.015 if val >= 0 else -0.015
    ha = "left" if val >= 0 else "right"
    ax2.text(val + dx, yi, f"{val:+.3f}", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax2.axvline(0.0, color="#334155", lw=1.0)
ax2.set_yticks(y2); ax2.set_yticklabels([c[0] for c in comps2], fontsize=8.5)
ax2.set_xlim(-0.38, 0.14)
ax2.set_xlabel("Contribution to Adults 60+ vs. <60 Happiness Gap (0–10 pts)")
ax2.set_title("B. Age 60+ vs. <60 Gap (-0.244)", pad=10, fontsize=9.7)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig4_OaxacaBlinder_Income_and_Aging_Gaps.png"))
plt.close()
print("[OK] Generated all 4 300-DPI Figures in", FIG_DIR)
