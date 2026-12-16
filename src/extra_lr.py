"""보충 실험: Batch GD를 이론적 안전 학습률 1/L로 돌리면? (L = λmax(XᵀX)/(4N))"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
import json, time
import numpy as np
from optim import *
cfg = json.load(open(CFG_PATH)); rc = cfg["rep_condition"]
Xp, yp, Xt, yt = make_data(cfg); X, y, Xte, yte = prepare(Xp, yp, Xt, yt, rc["N"], rc["d"])
L = np.linalg.eigvalsh(X.T @ X / len(y)).max() / 4
print(f"L = {L:.4f}, 1/L = {1/L:.3f}")
for eta in [0.01, 0.1, 1 / L, 2 / L]:
    th = np.zeros(X.shape[1]); t = 0.0; first = None
    for ep in range(1, 101):
        t0 = time.perf_counter(); epoch_batch(X, y, th, eta, None); t += time.perf_counter() - t0
        tr = bce(X, y, th)
        if first is None and tr <= cfg["target_bce"]: first = ep
        if ep in (12, 100):
            print(f"eta={eta:7.3f} epoch={ep:3d} train={tr:.4f} test={bce(Xte, yte, th):.4f} time={t*1e3:.2f}ms target_epoch={first}")
