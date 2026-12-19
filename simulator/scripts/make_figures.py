import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


C_RULE   = "#0072B2"
C_MARG   = "#009E73"
C_SHORT  = "#E69F00"
C_RL     = "#D55E00"
C_ORACLE = "#444444"
C_PURP   = "#CC79A7"
C_SKY    = "#56B4E9"

pb = json.load(open(os.path.join(REPO, "runs/paperb_complete.json")))
ld = json.load(open(os.path.join(REPO, "runs/ledger_sweep.json")))


ages = np.array([5.21, 8.22, 13.29, 18.91, 25.50, 26.38])
b_oracle = np.array([0.0730]*6)
b_marg   = np.array([0.1455, 0.1540, 0.1520, 0.1590, 0.1610, 0.1620])
b_rule   = np.array([0.1570, 0.1535, 0.1525, 0.1650, 0.1775, 0.1770])
b_short  = np.array([0.1700, 0.1650, 0.1720, 0.1805, 0.1925, 0.1925])
b_rl     = np.array([np.mean([r["blocking"] for r in pb["e5_learned"][p]])
                     for p in ("10", "20", "40", "80", "160", "320")])


ch_inf = np.array([0.0340, 0.0320, 0.0325, 0.0210, 0.0175, 0.0175])
ch_dec = np.array([0.0860, 0.0945, 0.1055, 0.1275, 0.1420, 0.1430])
ch_sX  = np.array([0.0500, 0.0385, 0.0340, 0.0320, 0.0330, 0.0320])
ch_sF  = np.array([0.0971, 0.0856, 0.0781, 0.0676, 0.0690, 0.0679])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.95), constrained_layout=True)

ax1.plot(ages, b_rl,     "^:",  color=C_RL,     lw=1.6, ms=5.0, label="Learned scorer (DDQN)")
ax1.plot(ages, b_short,  "s--", color=C_SHORT,  lw=1.5, ms=4.5, label="Advertised-shortest")
ax1.plot(ages, b_rule,   "o-",  color=C_RULE,   lw=1.7, ms=4.8, label="Age-aware rule")
ax1.plot(ages, b_marg,   "d-",  color=C_MARG,   lw=1.7, ms=4.6, label="Max. advertised margin")
ax1.plot(ages, b_oracle, "-.",  color=C_ORACLE, lw=1.3,         label="Fresh-state oracle")
ax1.set_xlabel("Mean measured post-commit age (sim. units)")
ax1.set_ylabel("Blocking probability")
ax1.set_title("(a) Blocking vs. measured age (mesh, 10 seeds)")
ax1.set_ylim(0.05, 0.245)
ax1.grid(True, alpha=0.25, ls=":")
ax1.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
           loc="lower right", fontsize=7.0, ncol=1)

x = np.arange(len(ages))
w = 0.54
ax2.bar(x, ch_inf, w, color="#999999", label="Infeasible (true state)")
ax2.bar(x, ch_dec, w, bottom=ch_inf, color=C_SKY, label="Declined: no candidate")
ax2.bar(x, ch_sX,  w, bottom=ch_inf + ch_dec, color=C_RL, alpha=0.88, label="Every setup failed")
ax2.plot(x, ch_sF, "ko-", lw=1.5, ms=4.5, label="1st-attempt setup fail rate")
ax2.set_xticks(x)
ax2.set_xticklabels([f"{a:.1f}" for a in ages])
ax2.set_xlabel("Mean measured post-commit age (sim. units)")
ax2.set_ylabel("Share of offered / attempted requests")
ax2.set_title("(b) Blocking channels vs. setup-fail rate (short.)")
ax2.set_ylim(0.0, 0.255)
ax2.grid(True, axis="y", alpha=0.25, ls=":")
ax2.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
           loc="upper left", fontsize=6.9)

fig.savefig(os.path.join(OUT, "fig_e5_staleness.pdf"), bbox_inches="tight")
plt.close(fig)


levels = ["node", "star", "mesh", "pathlet(3)"]
agg_short = [0.5160, 0.4870, 0.1720, 0.1135]
agg_marg  = [0.5110, 0.4845, 0.1520, 0.1055]
agg_rule  = [0.5180, 0.4845, 0.1525, 0.1080]
agg_rl    = [np.mean([r["blocking"] for r in pb["agg_learned"][k]])
             for k in ("node", "star", "mesh", "pathlet")]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.95),
                               gridspec_kw={"width_ratios": [1.05, 1.15]},
                               constrained_layout=True)

xa = np.arange(len(levels))
wa = 0.19
ax1.bar(xa - 1.5*wa, agg_short, wa, color=C_SHORT, label="Advertised-shortest")
ax1.bar(xa - 0.5*wa, agg_marg,  wa, color=C_MARG,  label="Max. margin")
ax1.bar(xa + 0.5*wa, agg_rule,  wa, color=C_RULE,  label="Age-aware rule")
ax1.bar(xa + 1.5*wa, agg_rl,    wa, color=C_RL,    label="Learned scorer")
ax1.axhline(0.0730, color=C_ORACLE, ls="-.", lw=1.2, label="Fresh oracle (0.073)")
ax1.set_xticks(xa)
ax1.set_xticklabels(levels)
ax1.set_ylabel("Blocking probability")
ax1.set_title("(a) Aggregation level ($T_{\\mathrm{adv}}=40$)")
ax1.set_ylim(0.0, 0.60)
ax1.grid(True, axis="y", alpha=0.25, ls=":")
ax1.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
           loc="upper right", fontsize=6.9)

ab = pb["ablate_summary"]
ab_keys = [
    ("first_candidate", "First candidate (short.)"),
    ("no_volatility",   "RL: no volatility"),
    ("full",            "RL: full model"),
    ("no_age",          "RL: no age"),
    ("no_aggregation",  "RL: no aggregation"),
    ("no_reputation",   "RL: no reputation"),
    ("max_advertised_margin", "Max. advertised margin"),
    ("age_aware_rule",  "Age-aware rule"),
    ("no_ledger",       "RL: no ledger ($L_c=0$)"),
]
labels = [lbl for _, lbl in ab_keys]
sf_vals = [ab[k]["setup_failure_rate"] for k, _ in ab_keys]
colors = [
    C_SHORT if k == "first_candidate" else
    C_MARG if k == "max_advertised_margin" else
    C_RULE if k == "age_aware_rule" else
    C_SKY if k == "no_ledger" else
    C_RL for k, _ in ab_keys
]
y = np.arange(len(labels))
ax2.barh(y, sf_vals, height=0.65, color=colors, alpha=0.90)
ax2.axvline(ab["full"]["setup_failure_rate"], color=C_RL, ls=":", lw=1.1)
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=7.5)
ax2.invert_yaxis()
ax2.set_xlabel("First-attempt setup failure rate")
ax2.set_title("(b) Ablations & controls ($T_{\\mathrm{adv}}=40$, mesh)")
ax2.set_xlim(0.0, 0.095)
for i, v in enumerate(sf_vals):
    ax2.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=6.9, color="#222222")
ax2.grid(True, axis="x", alpha=0.25, ls=":")

fig.savefig(os.path.join(OUT, "fig_agg_and_ablate.pdf"), bbox_inches="tight")
plt.close(fig)


lats = np.array(ld["latencies"], dtype=float)
post_c = np.array([ld["results"][str(l)]["post_commit_age"] for l in lats])
post_t = np.array([ld["results"][str(l)]["post_true_age"] for l in lats])
post_s = np.array([ld["results"][str(l)]["post_share"] for l in lats]) * 100.0
all_s  = np.array([ld["results"][str(l)]["all_share"] for l in lats]) * 100.0

sf_short = np.array([ld["results"][str(l)]["setup_failure"]["advertised_shortest"] for l in lats])
sf_marg  = np.array([ld["results"][str(l)]["setup_failure"]["max_advertised_margin"] for l in lats])
sf_rule  = np.array([ld["results"][str(l)]["setup_failure"]["age_aware_rule"] for l in lats])

blk_short = np.array([ld["results"][str(l)]["blocking"]["advertised_shortest"] for l in lats])
blk_rule  = np.array([ld["results"][str(l)]["blocking"]["age_aware_rule"] for l in lats])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.85), constrained_layout=True)

ax1.plot(lats, post_t, "o-", color=C_RL, lw=1.7, ms=4.8, label="True source age ($\\tau - s_i$)")
ax1.plot(lats, post_c, "s--", color=C_ORACLE, lw=1.5, ms=4.5, label="Commit-dated age ($\\tau - c_i$)")
ax1.set_xlabel("Modelled commit latency $L_c$ (sim. units)")
ax1.set_ylabel("Mean age, post-bootstrap (sim. units)")
ax1.set_title("(a) Hidden staleness under commit timestamps")
ax1.set_ylim(0, 132)
ax1.grid(True, alpha=0.25, ls=":")

ax1r = ax1.twinx()
ax1r.spines["top"].set_visible(False)
ax1r.plot(lats, post_s, "^:", color=C_RULE, lw=1.5, ms=4.8, label="Dissemination share (%)")
ax1r.set_ylabel("Dissemination share (%)", color=C_RULE)
ax1r.tick_params(axis="y", labelcolor=C_RULE)
ax1r.set_ylim(0, 100)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.90,
           edgecolor="none", loc="upper left", fontsize=6.9)

ax2.plot(lats, sf_short, "s--", color=C_SHORT, lw=1.5, ms=4.5, label="Setup fail: shortest")
ax2.plot(lats, sf_marg,  "d-.", color=C_MARG,  lw=1.4, ms=4.3, label="Setup fail: max. margin")
ax2.plot(lats, sf_rule,  "o-",  color=C_RULE,  lw=1.7, ms=4.8, label="Setup fail: age-aware rule")
ax2.plot(lats, blk_rule, "^:",  color=C_RL,    lw=1.5, ms=4.6, label="Blocking: age-aware rule")
ax2.set_xlabel("Modelled commit latency $L_c$ (sim. units)")
ax2.set_ylabel("Failure / blocking rate")
ax2.set_title("(b) Routing cost of commit latency ($T_{\\mathrm{adv}}=40$)")
ax2.set_ylim(0.0, 0.265)
ax2.grid(True, alpha=0.25, ls=":")
ax2.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
           loc="lower right", fontsize=7.0)

fig.savefig(os.path.join(OUT, "fig_ledger_latency.pdf"), bbox_inches="tight")
plt.close(fig)

print("Generated Paper B figures in", OUT)
