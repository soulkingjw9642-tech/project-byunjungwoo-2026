"""로지스틱 회귀와 세 가지 경사 하강법 (Batch GD, SGD, Mini-batch GD).
NumPy는 행렬곱/난수에만 쓰고, 갱신 규칙은 이 파일에서 직접 구현했다."""
import math
import numpy as np


def make_data(cfg):
    """로짓 생성기: 표준정규 특성 d_max개 중 앞 n_informative개만 라벨 확률에 기여."""
    rng = np.random.default_rng(cfg["data_seed"])
    n_total = cfg["pool_train"] + cfg["n_test"]
    X = rng.standard_normal((n_total, cfg["d_max"]))
    w = np.zeros(cfg["d_max"])
    k = cfg["n_informative"]
    w_inf = rng.standard_normal(k)
    w[:k] = w_inf / np.linalg.norm(w_inf) * cfg["coef_norm"]
    z = X @ w + cfg["intercept"]
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n_total) < p).astype(np.float64)
    ntr = cfg["pool_train"]
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


def prepare(Xtr_pool, ytr_pool, Xte, yte, N, d):
    """훈련 부분집합의 평균/표준편차로 표준화하고 절편용 1 열을 붙인다."""
    Xtr = Xtr_pool[:N, :d]
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    add1 = lambda A: np.hstack([(A - mu) / sd, np.ones((A.shape[0], 1))])
    return (np.ascontiguousarray(add1(Xtr)), ytr_pool[:N].copy(),
            np.ascontiguousarray(add1(Xte[:, :d])), yte.copy())


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce(X, y, theta):
    """J = mean(log(1+exp(z)) - y z), logaddexp로 수치적으로 안정적으로 계산."""
    z = X @ theta
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def accuracy(X, y, theta):
    return float(np.mean(((X @ theta) >= 0) == (y == 1)))


def grad(X, y, theta):
    """g = X^T (sigma(X theta) - y) / |S|"""
    return X.T @ (sigmoid(X @ theta) - y) / X.shape[0]


# ---- 한 epoch 단위 갱신 함수 ----
def epoch_batch(X, y, theta, eta, rng):
    theta -= eta * grad(X, y, theta)
    return 1


def epoch_sgd(X, y, theta, eta, rng):
    perm = rng.permutation(X.shape[0])
    exp = math.exp
    for i in perm:
        xi = X[i]
        z = float(xi @ theta)
        if z >= 0:
            p = 1.0 / (1.0 + exp(-z))
        else:
            ez = exp(z)
            p = ez / (1.0 + ez)
        theta -= (eta * (p - y[i])) * xi
    return X.shape[0]


def make_epoch_mini(B):
    def epoch_mini(X, y, theta, eta, rng):
        n = X.shape[0]
        perm = rng.permutation(n)
        k = 0
        for s in range(0, n, B):
            idx = perm[s:s + B]
            Xb, yb = X[idx], y[idx]          # 행 복사
            theta -= eta * grad(Xb, yb, theta)
            k += 1
        return k
    return epoch_mini


def methods(batch_sizes):
    m = {"Batch GD": epoch_batch, "SGD": epoch_sgd}
    for B in batch_sizes:
        m[f"Mini-{B}"] = make_epoch_mini(B)
    return m
