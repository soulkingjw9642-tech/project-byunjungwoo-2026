"""optim.py 유닛 테스트 (python3 -m unittest discover -s tests -v)

1. 해석적 기울기 == 중앙차분 수치 미분
2. Mini-batch(B=1) == SGD, Mini-batch(B=N) == Batch GD (같은 순열 시드)
3. N이 B로 나누어떨어지지 않을 때 마지막 배치 처리
4. BCE의 초기값(θ=0)이 ln 2, 큰 로짓에서도 넘침 없음
"""
import json, math, os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from optim import (make_data, prepare, bce, grad, sigmoid,  # noqa: E402
                   epoch_batch, epoch_sgd, make_epoch_mini)


class OptimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = json.load(open(os.path.join(ROOT, "config.json")))
        Xp, yp, Xt, yt = make_data(cfg)
        cls.X, cls.y, _, _ = prepare(Xp, yp, Xt, yt, 200, 20)

    def test_gradient_matches_central_difference(self):
        theta = np.random.default_rng(0).standard_normal(self.X.shape[1]) * 0.3
        g = grad(self.X, self.y, theta)
        h = 1e-6
        num = np.array([(bce(self.X, self.y, theta + h * e) - bce(self.X, self.y, theta - h * e)) / (2 * h)
                        for e in np.eye(len(theta))])
        self.assertLess(np.max(np.abs(g - num)), 1e-7)

    def test_minibatch_b1_equals_sgd(self):
        t1, t2 = np.zeros(self.X.shape[1]), np.zeros(self.X.shape[1])
        epoch_sgd(self.X, self.y, t1, 0.05, np.random.default_rng(7))
        make_epoch_mini(1)(self.X, self.y, t2, 0.05, np.random.default_rng(7))
        self.assertLess(np.max(np.abs(t1 - t2)), 1e-12)

    def test_minibatch_bn_equals_batch(self):
        t1, t2 = np.zeros(self.X.shape[1]), np.zeros(self.X.shape[1])
        epoch_batch(self.X, self.y, t1, 0.05, None)
        make_epoch_mini(self.X.shape[0])(self.X, self.y, t2, 0.05, np.random.default_rng(7))
        self.assertLess(np.max(np.abs(t1 - t2)), 1e-12)

    def test_last_partial_batch(self):
        Xs, ys = self.X[:11], self.y[:11]
        t = np.zeros(Xs.shape[1])
        k = make_epoch_mini(4)(Xs, ys, t, 0.1, np.random.default_rng(3))
        perm = np.random.default_rng(3).permutation(11)
        ref = np.zeros(Xs.shape[1])
        for idx in (perm[0:4], perm[4:8], perm[8:11]):
            ref -= 0.1 * grad(Xs[idx], ys[idx], ref)
        self.assertEqual(k, 3)
        self.assertLess(np.max(np.abs(t - ref)), 1e-12)

    def test_bce_initial_value_and_stability(self):
        self.assertAlmostEqual(bce(self.X, self.y, np.zeros(self.X.shape[1])), math.log(2), places=12)
        z = np.array([-800.0, 0.0, 800.0])
        p = sigmoid(z)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertAlmostEqual(p[0], 0.0); self.assertAlmostEqual(p[2], 1.0)


if __name__ == "__main__":
    unittest.main()
