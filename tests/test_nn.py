
"""Тесты ядра nn-lab: численная проверка градиентов, обучение, сериализация."""
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn_lab.nn import MLP, Dense, ReLU, SoftmaxCrossEntropy, SGD, Adam
from nn_lab.data import load_digits_data, split_data


def tiny_net(seed=3):
    """Мини-сеть 4 → 5 → 3 для градиентных проверок."""
    return MLP(sizes=(4, 5, 3), seed=seed)


def numerical_grad(net, x, y, param, eps=1e-5):
    """Центральные разности по каждому элементу параметра."""
    grads = np.zeros_like(param)
    flat = param.reshape(-1)
    gflat = grads.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        lp = net.loss.forward(net.forward(x), y)
        flat[i] = old - eps
        lm = net.loss.forward(net.forward(x), y)
        flat[i] = old
        gflat[i] = (lp - lm) / (2 * eps)
    return grads


class TestForward:
    def test_dense_shapes(self):
        rng = np.random.default_rng(0)
        d = Dense(4, 5, rng)
        out = d.forward(np.zeros((7, 4)))
        assert out.shape == (7, 5)

    def test_dense_values(self):
        rng = np.random.default_rng(1)
        d = Dense(3, 2, rng)
        d.W[...] = [[1, 0, 2], [0, 1, 2]]
        d.b[...] = [0.5, -0.5]
        out = d.forward(np.array([[1.0, 2.0, 3.0]]))
        assert np.allclose(out, [[7.5, 7.5]])

    def test_relu(self):
        r = ReLU()
        assert np.allclose(r.forward(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])

    def test_softmax_sums_to_one(self):
        ce = SoftmaxCrossEntropy()
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        ce.forward(logits, np.array([2, 1]))
        assert np.allclose(ce._probs.sum(axis=1), 1.0)

    def test_loss_zero_when_confident(self):
        ce = SoftmaxCrossEntropy()
        logits = np.array([[100.0, -100.0]])
        loss = ce.forward(logits, np.array([0]))
        assert loss < 1e-6

    def test_loss_higher_for_wrong(self):
        ce = SoftmaxCrossEntropy()
        good = ce.forward(np.array([[10.0, 0.0]]), np.array([0]))
        bad = ce.forward(np.array([[0.0, 10.0]]), np.array([0]))
        assert bad > good


class TestGradients:
    """Численная проверка backprop — главная проверка честности реализации."""

    def analytic_grads(self, net, x, y):
        """Прогон forward→loss→backward с нулевыми градиентами перед этим."""
        for layer in net.layers:
            layer.zero_grad()
        logits = net.forward(x)
        net.loss.forward(logits, y)
        grad = net.loss.backward()
        dx = None
        for layer in reversed(net.layers):
            dx = layer.backward(grad)
            grad = dx
        return dx

    def numerical_grad_param(self, net, x, y, param, eps=1e-5):
        grads = np.zeros_like(param)
        flat = param.reshape(-1)
        gflat = grads.reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps
            lp = net.loss.forward(net.forward(x), y)
            flat[i] = old - eps
            lm = net.loss.forward(net.forward(x), y)
            flat[i] = old
            gflat[i] = (lp - lm) / (2 * eps)
        return grads

    def numerical_grad_input(self, net, x, y, eps=1e-5):
        numeric = np.zeros_like(x)
        for i in range(x.size):
            xp = x.copy(); xp.flat[i] += eps
            xm = x.copy(); xm.flat[i] -= eps
            numeric.flat[i] = (net.loss.forward(net.forward(xp), y)
                               - net.loss.forward(net.forward(xm), y)) / (2 * eps)
        return numeric

    def test_dense_weight_grad(self):
        net = tiny_net()
        x = np.array([[0.1, -0.4, 0.7, 0.2]])
        y = np.array([1])
        self.analytic_grads(net, x, y)
        analytic = net.layers[0].dW.copy()
        numeric = self.numerical_grad_param(net, x, y, net.layers[0].W)
        assert np.allclose(analytic, numeric, atol=1e-6)

    def test_dense_bias_grad(self):
        net = tiny_net()
        x = np.array([[0.3, -0.2, 0.5, 0.1]])
        y = np.array([2])
        self.analytic_grads(net, x, y)
        analytic = net.layers[0].db.copy()
        numeric = self.numerical_grad_param(net, x, y, net.layers[0].b)
        assert np.allclose(analytic, numeric, atol=1e-6)

    def test_second_layer_grad(self):
        net = tiny_net()
        x = np.array([[0.5, 0.1, -0.3, 0.8]])
        y = np.array([0])
        self.analytic_grads(net, x, y)
        analytic = net.layers[2].dW.copy()
        numeric = self.numerical_grad_param(net, x, y, net.layers[2].W)
        assert np.allclose(analytic, numeric, atol=1e-6)

    def test_input_grad(self):
        """Градиент по входу — конец обратной цепочки — тоже сверяем с численным."""
        net = tiny_net()
        x = np.array([[0.4, -0.1, 0.6, 0.3]])
        y = np.array([1])
        dx = self.analytic_grads(net, x, y)
        numeric = self.numerical_grad_input(net, x, y)
        assert dx is not None
        assert np.allclose(dx, numeric, atol=1e-5)

    def test_batch_grad_matches_mean_of_single(self):
        """Градиент по батчу = среднее градиентов по отдельным примерам."""
        net = tiny_net()
        X = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0.2, 0.0]])
        y = np.array([1, 2])
        self.analytic_grads(net, X, y)
        batch_g = net.layers[0].dW.copy()
        single = np.zeros_like(batch_g)
        for xi, yi in zip(X, y):
            self.analytic_grads(net, xi[None, :], np.array([yi]))
            single += net.layers[0].dW
        assert np.allclose(batch_g, single / 2, atol=1e-8)


class TestTraining:
    def test_loss_decreases(self):
        X, y = load_digits_data()
        net = MLP(sizes=(64, 16, 10), seed=0)
        loss_before = net.train_step(X[:64], y[:64])
        for _ in range(30):
            net.train_step(X[:64], y[:64])
        loss_after = net.train_step(X[:64], y[:64])
        assert loss_after < loss_before

    def test_digits_accuracy(self):
        X, y = load_digits_data()
        X_tr, y_tr, X_te, y_te = split_data(X, y)
        net = MLP(sizes=(64, 32, 10), seed=0)
        net.train(X_tr, y_tr, epochs=60, batch=32, x_val=X_te, y_val=y_te)
        assert net.accuracy(X_te, y_te) > 0.90

    def test_adam_beats_sgd_slow_lr(self):
        """Adam при одинаковой маленькой скорости должен сходиться быстрее."""
        X, y = load_digits_data()
        X_tr, y_tr, _, _ = split_data(X, y)
        a = MLP(sizes=(64, 16, 10), seed=1, optimizer="adam", lr=0.003)
        s = MLP(sizes=(64, 16, 10), seed=1, optimizer="sgd", lr=0.003)
        a.train(X_tr, y_tr, epochs=5, batch=64)
        s.train(X_tr, y_tr, epochs=5, batch=64)
        assert a.accuracy(X_tr, y_tr) > s.accuracy(X_tr, y_tr)

    def test_deterministic_with_seed(self):
        X, y = load_digits_data()
        n1 = MLP(sizes=(64, 16, 10), seed=5)
        n2 = MLP(sizes=(64, 16, 10), seed=5)
        for net in (n1, n2):
            net.train(X[:100], y[:100], epochs=3, batch=16)
        assert np.allclose(n1.layers[0].W, n2.layers[0].W)

    def test_overfit_tiny_batch(self):
        """На 16 примерах сеть должна почти выучить их наизусть."""
        X, y = load_digits_data()
        net = MLP(sizes=(64, 64, 10), seed=2)
        net.train(X[:16], y[:16], epochs=150, batch=16)
        assert net.accuracy(X[:16], y[:16]) == 1.0


class TestSaveLoad:
    def test_roundtrip(self):
        X, y = load_digits_data()
        net = MLP(sizes=(64, 16, 10), seed=9)
        net.train(X[:100], y[:100], epochs=3, batch=16)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "model.npz")
            net.save(path)
            net2 = MLP(sizes=(64, 16, 10), seed=9)
            net2.load(path)
        assert np.allclose(net.predict(X[:50]), net2.predict(X[:50]))
        assert np.allclose(net.layers[0].W, net2.layers[0].W)

    def test_predictions_consistent(self):
        X, y = load_digits_data()
        net = MLP(sizes=(64, 16, 10), seed=4)
        net.train(X[:80], y[:80], epochs=2, batch=16)
        p1 = net.predict(X[:100])
        p2 = net.predict(X[:100])
        assert (p1 == p2).all()


class TestData:
    def test_shapes_and_range(self):
        X, y = load_digits_data()
        assert X.shape == (1797, 64)
        assert y.shape == (1797,)
        assert X.min() >= 0.0 and X.max() <= 1.0
        assert set(np.unique(y)) == set(range(10))

    def test_split_sizes_and_disjoint(self):
        X, y = load_digits_data()
        X_tr, y_tr, X_te, y_te = split_data(X, y, test_frac=0.2)
        assert len(X_tr) == 1438 and len(X_te) == 359
        assert len(X_tr) + len(X_te) == len(X)
        tr = set(map(tuple, X_tr.round(6)))
        te = set(map(tuple, X_te.round(6)))
        assert not (tr & te)


class TestOptimizers:
    def test_adam_step_changes_params(self):
        net = MLP(sizes=(4, 5, 3), seed=0)
        x = np.array([[0.1, 0.2, 0.3, 0.4]])
        y = np.array([1])
        before = net.layers[0].W.copy()
        net.train_step(x, y)
        assert not np.allclose(before, net.layers[0].W)

    def test_sgd_with_zero_lr_freezes(self):
        net = MLP(sizes=(4, 5, 3), seed=0, optimizer="sgd", lr=0.0)
        x = np.array([[0.1, 0.2, 0.3, 0.4]])
        y = np.array([1])
        before = net.layers[0].W.copy()
        net.train_step(x, y)
        assert np.allclose(before, net.layers[0].W)
