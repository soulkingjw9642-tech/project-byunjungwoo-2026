"""구현 검증: (1) 해석적 기울기 vs 중앙차분 (2) B=1 == SGD, B=N == Batch (3) 나머지 배치."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
import json
import numpy as np
from optim import *

cfg = json.load(open(CFG_PATH))
Xp, yp, Xt, yt = make_data(cfg)
X, y, _, _ = prepare(Xp, yp, Xt, yt, 200, 20)
rng = np.random.default_rng(0)
theta = rng.standard_normal(X.shape[1]) * 0.3

# 1. gradient check
g = grad(X, y, theta)
h = 1e-6
num = np.array([(bce(X, y, theta + h * e) - bce(X, y, theta - h * e)) / (2 * h)
                for e in np.eye(len(theta))])
err = np.max(np.abs(g - num))
print(f"[1] 기울기 최대 절대 오차: {err:.3e}")
assert err < 1e-7

# 2. B=1 == SGD (같은 순열 시드), B=N == Batch
t1, t2 = np.zeros(X.shape[1]), np.zeros(X.shape[1])
epoch_sgd(X, y, t1, 0.05, np.random.default_rng(7))
make_epoch_mini(1)(X, y, t2, 0.05, np.random.default_rng(7))
d1 = np.max(np.abs(t1 - t2)); print(f"[2a] SGD vs Mini(B=1) 최대 차이: {d1:.3e}")
assert d1 < 1e-12
t1, t2 = np.zeros(X.shape[1]), np.zeros(X.shape[1])
epoch_batch(X, y, t1, 0.05, None)
make_epoch_mini(X.shape[0])(X, y, t2, 0.05, np.random.default_rng(7))
d2 = np.max(np.abs(t1 - t2)); print(f"[2b] Batch vs Mini(B=N) 최대 차이: {d2:.3e}")
assert d2 < 1e-12

# 3. 11개 표본을 4개씩: 갱신 3회, 마지막 배치 3개
Xs, ys = X[:11], y[:11]
t = np.zeros(X.shape[1]); r = np.random.default_rng(3)
k = make_epoch_mini(4)(Xs, ys, t, 0.1, r)
perm = np.random.default_rng(3).permutation(11)
tr = np.zeros(X.shape[1])
for idx in (perm[0:4], perm[4:8], perm[8:11]):
    tr -= 0.1 * (Xs[idx].T @ (1 / (1 + np.exp(-Xs[idx] @ tr)) - ys[idx])) / len(idx)
d3 = np.max(np.abs(t - tr)); print(f"[3] N=11,B=4: 갱신 {k}회, 독립 계산과 최대 차이 {d3:.3e}")
assert k == 3 and d3 < 1e-12
print("모든 검증 통과")
