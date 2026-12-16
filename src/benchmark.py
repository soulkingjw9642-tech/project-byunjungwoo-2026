"""세 방법(+배치 크기 4종)을 동일 epoch / 동일 목표 / 동일 시간 / 추가 메모리 기준으로 측정.
사용: python benchmark.py --out results [--quick]"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
import argparse, csv, math, json, os, platform, random, time, tracemalloc
import numpy as np
from optim import *

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results")
ap.add_argument("--quick", action="store_true", help="N=1000,5000만, 반복 2회 (빠른 확인용)")
args = ap.parse_args()
cfg = json.load(open(CFG_PATH))
if args.quick:
    cfg["N_list"], cfg["repeats"] = [1000, 5000], 2
os.makedirs(args.out, exist_ok=True)
Xp, yp, Xt, yt = make_data(cfg)
M = methods(cfg["batch_sizes"])
pc = time.perf_counter

runs, curves = [], []
for N in cfg["N_list"]:
    for d in cfg["d_list"]:
        X, y, Xte, yte = prepare(Xp, yp, Xt, yt, N, d)
        jobs = [(m, eta, r) for m in M for eta in cfg["eta_list"] for r in range(cfg["repeats"])]
        # 워밍업
        for m in M:
            M[m](X, y, np.zeros(d + 1), 0.01, np.random.default_rng(0))
        random.Random(N * 1000 + d).shuffle(jobs)          # 실행 순서 섞기
        for m, eta, r in jobs:
            rng = np.random.default_rng(cfg["perm_seed_base"] + r)
            theta = np.zeros(d + 1)
            t_cum, upd = 0.0, 0
            prev = bce(X, y, theta)
            curves.append(dict(N=N, d=d, eta=eta, method=m, rep=r, epoch=0, time_ms=0.0,
                               updates=0, train_bce=prev, test_bce=bce(Xte, yte, theta)))
            ups = 0
            for ep in range(1, cfg["epochs"] + 1):
                t0 = pc()
                upd += M[m](X, y, theta, eta, rng)
                t_cum += pc() - t0
                tr = bce(X, y, theta)
                ups += tr > prev
                prev = tr
                curves.append(dict(N=N, d=d, eta=eta, method=m, rep=r, epoch=ep,
                                   time_ms=t_cum * 1e3, updates=upd, train_bce=tr,
                                   test_bce=bce(Xte, yte, theta)))
            runs.append(dict(N=N, d=d, eta=eta, method=m, rep=r, time_ms=t_cum * 1e3,
                             updates=upd, train_bce=tr, test_bce=bce(Xte, yte, theta),
                             test_acc=accuracy(Xte, yte, theta), loss_increases=ups))
        print(f"done N={N} d={d}", flush=True)

def write(name, rows):
    with open(os.path.join(args.out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
write("runs.csv", runs); write("curves.csv", curves)

# ---- 동일 시간 예산 (대표 조건) ----
rc = cfg["rep_condition"]
X, y, Xte, yte = prepare(Xp, yp, Xt, yt, rc["N"], rc["d"])
eta, budget = rc["eta"], cfg["budget_ms"] / 1e3
def run_budget(m, rng):
    """매 갱신 뒤 시계를 확인, 기한 안에 끝난 마지막 갱신의 모델을 반환."""
    n = X.shape[0]; theta = np.zeros(X.shape[1]); upd = seen = 0
    t0 = pc()
    while True:
        if m == "Batch GD":
            new = theta - eta * grad(X, y, theta)
            if pc() - t0 > budget: return theta, upd, seen
            theta = new; upd += 1; seen += n
        elif m == "SGD":   # 고정 epoch 실험과 같은 스칼라 갱신 경로
            for i in rng.permutation(n):
                xi = X[i]; z = float(xi @ theta)
                p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
                new = theta - (eta * (p - y[i])) * xi
                if pc() - t0 > budget: return theta, upd, seen
                theta = new; upd += 1; seen += 1
        else:
            B = int(m.split("-")[1])
            perm = rng.permutation(n)
            for s in range(0, n, B):
                idx = perm[s:s + B]
                new = theta - eta * grad(X[idx], y[idx], theta)
                if pc() - t0 > budget: return theta, upd, seen
                theta = new; upd += 1; seen += len(idx)
budget_rows = []
for r in range(cfg["repeats"]):
    order = list(M); random.Random(r).shuffle(order)
    for m in order:
        th, upd, seen = run_budget(m, np.random.default_rng(cfg["perm_seed_base"] + r))
        budget_rows.append(dict(method=m, rep=r, updates=upd, epochs=seen / X.shape[0],
                                train_bce=bce(X, y, th), test_bce=bce(Xte, yte, th)))
write("budget.csv", budget_rows)

# ---- 추가 메모리 (1 epoch, tracemalloc peak) ----
mem_rows = []
for r in range(cfg["repeats"]):
    for m in M:
        theta = np.zeros(X.shape[1]); rng = np.random.default_rng(cfg["perm_seed_base"] + r)
        tracemalloc.start(); tracemalloc.reset_peak()
        M[m](X, y, theta, eta, rng)
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        mem_rows.append(dict(method=m, rep=r, peak_kib=peak / 1024))
write("memory.csv", mem_rows)

env = dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
           python=platform.python_version(), numpy=np.__version__,
           threads=os.environ.get("OPENBLAS_NUM_THREADS"))
json.dump(env, open(os.path.join(args.out, "env.json"), "w"), indent=1)
print("saved to", args.out)
