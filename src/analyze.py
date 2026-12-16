"""results/*.csv -> results/summary.json (보고서 표에 쓰는 집계값)"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
import json, sys
import pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else "results"
cfg = json.load(open(CFG_PATH)); rc = cfg["rep_condition"]
runs = pd.read_csv(f"{out}/runs.csv"); cur = pd.read_csv(f"{out}/curves.csv")
order = ["Batch GD", "SGD"] + [f"Mini-{b}" for b in cfg["batch_sizes"]]
S = {}
rep = runs[(runs.N == rc["N"]) & (runs.d == rc["d"]) & (runs.eta == rc["eta"])]
g = rep.groupby("method")
S["fixed"] = {m: dict(updates=int(g.updates.mean()[m]), t=g.time_ms.mean()[m], t_sd=g.time_ms.std()[m],
                      bce=g.test_bce.mean()[m], bce_sd=g.test_bce.std()[m], train=g.train_bce.mean()[m],
                      acc=100 * g.test_acc.mean()[m], acc_sd=100 * g.test_acc.std()[m],
                      us_per_upd=(rep[rep.method == m].time_ms * 1e3 / rep[rep.method == m].updates).mean(),
                      us_sd=(rep[rep.method == m].time_ms * 1e3 / rep[rep.method == m].updates).std(),
                      inc=g.loss_increases.mean()[m]) for m in order}
# target
c = cur[(cur.N == rc["N"]) & (cur.d == rc["d"]) & (cur.eta == rc["eta"]) & (cur.epoch > 0)]
tg = {}
for m in order:
    hits = []
    for r, gr in c[c.method == m].groupby("rep"):
        h = gr[gr.train_bce <= cfg["target_bce"]]
        if len(h): hits.append((int(h.epoch.iloc[0]), h.time_ms.iloc[0]))
    tg[m] = dict(n=len(hits), ep=min(e for e, _ in hits) if hits else None,
                 ep_max=max(e for e, _ in hits) if hits else None,
                 t=pd.Series([t for _, t in hits]).mean() if hits else None,
                 t_sd=pd.Series([t for _, t in hits]).std() if hits else None)
S["target"] = tg
# scale
sc = runs[(runs.eta == rc["eta"])].groupby(["N", "d", "method"]).time_ms.agg(["mean", "std"])
S["scale"] = {f"{N}|{d}|{m}": [sc.loc[(N, d, m), "mean"], sc.loc[(N, d, m), "std"]]
              for N in cfg["N_list"] for d in cfg["d_list"] for m in order}
# eta
e = runs[(runs.N == rc["N"]) & (runs.d == rc["d"])].groupby(["method", "eta"])
S["eta"] = {f"{m}|{eta}": [e.test_bce.mean()[(m, eta)], e.test_bce.std()[(m, eta)],
                           e.train_bce.mean()[(m, eta)], e.loss_increases.mean()[(m, eta)]]
            for m in order for eta in cfg["eta_list"]}
b = pd.read_csv(f"{out}/budget.csv").groupby("method"); mem = pd.read_csv(f"{out}/memory.csv").groupby("method")
S["budget"] = {m: dict(upd=b.updates.mean()[m], ep=b.epochs.mean()[m], tr=b.train_bce.mean()[m],
                       tr_sd=b.train_bce.std()[m], te=b.test_bce.mean()[m], te_sd=b.test_bce.std()[m],
                       mem=mem.peak_kib.mean()[m]) for m in order}
S["env"] = json.load(open(f"{out}/env.json"))
json.dump(S, open(f"{out}/summary.json", "w"), indent=1, default=float)
for k in ["fixed", "target", "budget"]:
    print(k); print(pd.DataFrame(S[k]).T.round(4))
print(pd.Series(S["eta"]).apply(lambda v: [round(x, 4) for x in v]).to_string())
print(pd.Series(S["scale"]).apply(lambda v: [round(x, 2) for x in v]).to_string())
print(S["env"])
