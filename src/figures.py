"""results/*.csv -> results/fig*.png (흑백 그래프)"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
out = sys.argv[1] if len(sys.argv) > 1 else "results"
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10,
                     "axes.unicode_minus": False, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
cfg = json.load(open(CFG_PATH)); rc = cfg["rep_condition"]
cur = pd.read_csv(f"{out}/curves.csv"); runs = pd.read_csv(f"{out}/runs.csv")
STY = {"Batch GD": dict(color="black", ls="-", marker="s"), "SGD": dict(color="black", ls=":", marker="o"),
       "Mini-8": dict(color="0.55", ls="-", marker="v"), "Mini-32": dict(color="0.35", ls="--", marker="^"),
       "Mini-128": dict(color="0.55", ls="-.", marker="D"), "Mini-512": dict(color="0.7", ls="-", marker="x")}
LBL = lambda m: m.replace("Mini-", "Mini · ")
c = cur[(cur.N == rc["N"]) & (cur.d == rc["d"]) & (cur.eta == rc["eta"])]
mean = c.groupby(["method", "epoch"])[["time_ms", "train_bce"]].mean().reset_index()
show = ["Batch GD", "SGD", "Mini-8", "Mini-32", "Mini-128", "Mini-512"]

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for m in show:
    g = mean[mean.method == m]; ax.plot(g.epoch, g.train_bce, label=LBL(m), ms=4, lw=1.2, mfc="white", **STY[m])
ax.axhline(cfg["target_bce"], color="0.6", lw=0.8, ls=(0, (2, 2)))
ax.text(12.1, cfg["target_bce"], "목표 0.50", va="center", fontsize=8, color="0.3")
ax.set_xlabel("epoch"); ax.set_ylabel("훈련 BCE"); ax.set_xticks(range(0, 13, 2))
ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=0.8); fig.tight_layout(); fig.savefig(f"{out}/fig1_epoch.png")

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for m in show:
    g = mean[(mean.method == m) & (mean.epoch > 0)]; ax.plot(g.time_ms, g.train_bce, label=LBL(m), ms=4, lw=1.2, mfc="white", **STY[m])
ax.axhline(cfg["target_bce"], color="0.6", lw=0.8, ls=(0, (2, 2)))
ax.set_xscale("log"); ax.set_xlabel("누적 학습 시간 (ms, 로그 축)"); ax.set_ylabel("훈련 BCE")
ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=0.8); fig.tight_layout(); fig.savefig(f"{out}/fig2_time.png")

fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
r = runs[runs.eta == rc["eta"]].groupby(["d", "N", "method"]).time_ms.mean().reset_index()
for ax, d in zip(axs, cfg["d_list"]):
    for m in ["Batch GD", "SGD", "Mini-32"]:
        g = r[(r.d == d) & (r.method == m)]; ax.plot(g.N, g.time_ms, label=LBL(m), ms=4, mfc="white", **STY[m])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"d = {d}", fontsize=10); ax.set_xlabel("훈련 표본 N (로그 축)")
axs[0].set_ylabel("12 epoch 학습 시간 (ms, 로그 축)"); axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/fig3_scale.png")

fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.set_ylim(0.40, 0.71)
Bmap = {"SGD": 1, "Mini-8": 8, "Mini-32": 32, "Mini-128": 128, "Mini-512": 512, "Batch GD": rc["N"]}
rr = runs[(runs.N == rc["N"]) & (runs.d == rc["d"])].copy(); rr["B"] = rr.method.map(Bmap)
g = rr.groupby(["eta", "B"]).test_bce.mean().reset_index()
for eta, st in zip(cfg["eta_list"], [dict(color="0.6", ls="-", marker="o"), dict(color="black", ls="-", marker="s"), dict(color="0.3", ls="--", marker="^")]):
    h = g[g.eta == eta]; ax.plot(h.B, h.test_bce, label=f"η = {eta}", mfc="white", ms=5, **st)
ax.axhline(0.4242, color="0.5", lw=0.8, ls=":"); ax.text(5000, 0.418, "참 모델의 테스트 BCE 0.424", fontsize=8, color="0.3", va="top", ha="right")
ax.set_xscale("log"); ax.set_xticks(list(Bmap.values())); ax.set_xticklabels(["1\n(SGD)", "8", "32", "128", "512", "5000\n(Batch)"])
ax.set_xlabel("배치 크기 B (로그 축)"); ax.set_ylabel("12 epoch 후 테스트 BCE"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/fig4_eta.png")

b = pd.read_csv(f"{out}/budget.csv").groupby("method").agg(tr=("train_bce", "mean"), sd=("train_bce", "std"), ep=("epochs", "mean")).reindex(show)
fig, ax = plt.subplots(figsize=(6.2, 3.2))
bars = ax.bar([LBL(m) for m in show], b.tr, yerr=b.sd, color="white", edgecolor="black", lw=0.8, capsize=3)
for bar, (tr, ep, sd) in zip(bars, zip(b.tr, b.ep, b.sd)):
    ax.text(bar.get_x() + bar.get_width() / 2, tr + sd + 0.0015, f"{tr:.4f}\n({ep:.1f} ep)", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0.38, 0.46); ax.set_ylabel("50 ms 후 훈련 BCE"); fig.tight_layout(); fig.savefig(f"{out}/fig5_budget.png")
print("figures saved")
