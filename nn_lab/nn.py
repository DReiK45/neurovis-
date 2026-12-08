"""Ядро нейросети: слои, функции потерь, оптимизаторы — всё на чистом numpy."""
import numpy as np


class Dense:
    """Полносвязный слой: forward X @ W.T + b, backward накапливает градиенты."""

    def __init__(self, n_in, n_out, rng):
        limit = np.sqrt(2.0 / n_in)               # инициализация He
        self.W = (rng.standard_normal((n_out, n_in)) * limit)
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W.T + self.b

    def backward(self, grad):
        x = self._x
        self.dW += grad.T @ x
        self.db += grad.sum(axis=0)
        return grad @ self.W

    def zero_grad(self):
        self.dW.fill(0.0)
        self.db.fill(0.0)

    def params(self):
        return ((self.W, self.dW), (self.b, self.db))


class ReLU:
    """Выпрямитель: max(0, x)."""

    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask

    def zero_grad(self):
        pass

    def params(self):
        return ()


class SoftmaxCrossEntropy:
    """Softmax + кросс-энтропия одним блоком — градиент численно стабилен."""

    def __init__(self):
        self._probs = None
        self._y = None

    def forward(self, logits, y):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        self._probs = exp / exp.sum(axis=1, keepdims=True)
        self._y = y
        n = len(y)
        return float(-np.log(self._probs[np.arange(n), y] + 1e-12).mean())

    def backward(self):
        grad = self._probs.copy()
        grad[np.arange(len(self._y)), self._y] -= 1.0
        return grad / len(self._y)


class SGD:
    """Стохастический градиентный спуск с инерцией."""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self._vel = {}

    def step(self, layers):
        for i, layer in enumerate(layers):
            for j, (param, grad) in enumerate(layer.params()):
                key = (i, j)
                v = self._vel.setdefault(key, np.zeros_like(param))
                v *= self.momentum
                v += grad
                param -= self.lr * v


class Adam:
    """Adam: адаптивные моменты первого и второго порядка."""

    def __init__(self, lr=0.003, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._m = {}
        self._v = {}

    def step(self, layers):
        self.t += 1
        for i, layer in enumerate(layers):
            for j, (param, grad) in enumerate(layer.params()):
                key = (i, j)
                m = self._m.setdefault(key, np.zeros_like(param))
                v = self._v.setdefault(key, np.zeros_like(param))
                m *= self.beta1
                m += (1 - self.beta1) * grad
                v *= self.beta2
                v += (1 - self.beta2) * grad * grad
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class MLP:
    """Многослойный перцептрон: Dense → ReLU → ... → Dense → SoftmaxCrossEntropy."""

    def __init__(self, sizes=(64, 32, 10), seed=0, optimizer="adam", lr=0.003):
        if len(sizes) < 2:
            raise ValueError("нужно минимум 2 размера (вход и выход)")
        self.rng = np.random.default_rng(seed)
        self.layers = []
        for a, b in zip(sizes[:-2], sizes[1:]):
            self.layers.append(Dense(a, b, self.rng))
            self.layers.append(ReLU())
        self.layers.append(Dense(sizes[-2], sizes[-1], self.rng))
        self.loss = SoftmaxCrossEntropy()
        self.optimizer = SGD(lr=lr) if optimizer == "sgd" else Adam(lr=lr)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def train_step(self, x, y):
        logits = self.forward(x)
        loss = self.loss.forward(logits, y)
        for layer in self.layers:
            layer.zero_grad()
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        self.optimizer.step(self.layers)
        return loss

    def predict(self, x):
        logits = self.forward(x)
        return logits.argmax(axis=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def train(self, x, y, epochs=60, batch=32, x_val=None, y_val=None, verbose=False):
        history = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
        n = len(x)
        for epoch in range(epochs):
            perm = self.rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                chunk = perm[start:start + batch]
                total += self.train_step(x[chunk], y[chunk]) * len(chunk)
            history["loss"].append(total / n)
            history["acc"].append(self.accuracy(x, y))
            if x_val is not None:
                logits = self.forward(x_val)
                history["val_loss"].append(self.loss.forward(logits, y_val))
                history["val_acc"].append(self.accuracy(x_val, y_val))
                if verbose:
                    print(f"эпоха {epoch + 1:3d}  loss {history['loss'][-1]:.4f}"
                          f"  test_acc {history['val_acc'][-1]:.4f}")
            elif verbose:
                print(f"эпоха {epoch + 1:3d}  loss {history['loss'][-1]:.4f}"
                      f"  acc {history['acc'][-1]:.4f}")
        return history

    def save(self, path):
        arrays = {}
        for i, layer in enumerate(self.layers):
            for j, (param, _) in enumerate(layer.params()):
                arrays[f"W{i}_{j}"] = param
        np.savez(path, **arrays)

    def load(self, path):
        with np.load(path) as z:
            for i, layer in enumerate(self.layers):
                for j, (param, _) in enumerate(layer.params()):
                    param[...] = z[f"W{i}_{j}"]
