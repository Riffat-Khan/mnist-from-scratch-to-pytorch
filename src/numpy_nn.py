"""A multilayer perceptron written from scratch in NumPy, backpropagation included.

    python src/numpy_nn.py --check     # gradient check + overfit-one-batch test
    python src/numpy_nn.py             # train on MNIST, save to runs/numpy_mlp/

Design: every layer implements forward(x) and backward(grad_out). backward
returns the gradient with respect to the layer's input and stores gradients for
its own parameters in layer.grads, keyed like layer.params. The optimiser only
ever sees those two dicts.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from data import MEAN, STD, load_mnist

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- layers ----

class Linear:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, dtype=np.float32):
        # He initialisation keeps activation variance stable through ReLU layers.
        w = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        self.params = {"W": w.astype(dtype), "b": np.zeros(n_out, dtype=dtype)}
        self.grads = {}

    def forward(self, x):
        self.x = x                                    # cached for backward
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out):
        # y = xW + b  =>  dL/dW = x^T g,  dL/db = sum_batch g,  dL/dx = g W^T
        self.grads["W"] = self.x.T @ grad_out
        self.grads["b"] = grad_out.sum(axis=0)
        return grad_out @ self.params["W"].T


class ReLU:
    params: dict = {}
    grads: dict = {}

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out):
        return grad_out * self.mask


def softmax_cross_entropy(logits, labels):
    """Mean cross-entropy and its gradient with respect to the logits.

    Combining softmax with the loss gives the simple gradient (p - onehot) / N
    and lets us use log-sum-exp, which avoids overflow in exp().
    """
    n = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(n), labels].mean()
    grad = np.exp(log_probs)
    grad[np.arange(n), labels] -= 1.0
    return loss, grad / n


# ----------------------------------------------------------------- model ----

class MLP:
    def __init__(self, sizes=(784, 256, 128, 10), seed: int = 0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.layers.append(Linear(n_in, n_out, rng, dtype))
            if i < len(sizes) - 2:                    # no activation after the last layer
                self.layers.append(ReLU())

    def forward(self, images):
        x = (images.reshape(len(images), -1) - MEAN) / STD
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self):
        """Yield (name, layer) pairs for every trainable tensor."""
        for layer in self.layers:
            for name in layer.params:
                yield name, layer

    def predict_proba(self, images, batch_size: int = 1000):
        out = []
        for i in range(0, len(images), batch_size):
            logits = self.forward(images[i:i + batch_size])
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            out.append(e / e.sum(axis=1, keepdims=True))
        return np.concatenate(out)

    def save(self, path: Path):
        arrays = {f"{i}.{n}": layer.params[n] for i, layer in enumerate(self.layers)
                  for n in layer.params}
        np.savez(path, sizes=np.array(self.sizes), **arrays)

    @classmethod
    def load(cls, path: Path) -> "MLP":
        data = np.load(path)
        model = cls(tuple(int(s) for s in data["sizes"]))
        for i, layer in enumerate(model.layers):
            for n in layer.params:
                layer.params[n] = data[f"{i}.{n}"]
        return model


# ------------------------------------------------------------- optimiser ----

class SGD:
    """SGD with momentum. Weight decay applies to weights only, not biases."""

    def __init__(self, model: MLP, lr: float, momentum: float = 0.9, weight_decay: float = 0.0):
        self.model, self.lr, self.momentum, self.wd = model, lr, momentum, weight_decay
        self.velocity = {(id(l), n): np.zeros_like(l.params[n]) for n, l in model.parameters()}

    def step(self):
        for name, layer in self.model.parameters():
            g = layer.grads[name]
            if self.wd and name == "W":
                g = g + self.wd * layer.params[name]
            v = self.velocity[(id(layer), name)]
            v *= self.momentum
            v -= self.lr * g
            layer.params[name] += v


# ---------------------------------------------------------------- checks ----

def gradient_check(n_checks: int = 30, eps: float = 1e-5) -> float:
    """Compare analytic gradients with centred finite differences in float64.

    Returns the worst relative error. Correct backprop gives roughly 1e-7 or
    smaller; a bug typically shows up as 1e-2 or worse.
    """
    rng = np.random.default_rng(1)
    model = MLP((784, 16, 12, 10), seed=1, dtype=np.float64)
    x = rng.random((8, 28, 28))
    y = rng.integers(0, 10, size=8)

    def loss_fn():
        return softmax_cross_entropy(model.forward(x), y)[0]

    _, grad = softmax_cross_entropy(model.forward(x), y)
    model.backward(grad)

    worst = 0.0
    for name, layer in model.parameters():
        p, g = layer.params[name], layer.grads[name]
        for _ in range(n_checks):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + eps
            plus = loss_fn()
            p[idx] = old - eps
            minus = loss_fn()
            p[idx] = old
            numeric = (plus - minus) / (2 * eps)
            rel = abs(numeric - g[idx]) / max(1e-12, abs(numeric) + abs(g[idx]))
            worst = max(worst, rel)
    return worst


def overfit_check(data, steps: int = 300) -> float:
    """A healthy model and training step must be able to memorise 64 examples."""
    x, y = data["train"][0][:64], data["train"][1][:64]
    model = MLP(seed=0)
    opt = SGD(model, lr=0.05)
    for _ in range(steps):
        loss, grad = softmax_cross_entropy(model.forward(x), y)
        model.backward(grad)
        opt.step()
    return float((model.forward(x).argmax(1) == y).mean())


# -------------------------------------------------------------- training ----

def evaluate(model: MLP, x, y, batch_size: int = 1000):
    total_loss, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        logits = model.forward(x[i:i + batch_size])
        loss, _ = softmax_cross_entropy(logits, y[i:i + batch_size])
        total_loss += loss * len(logits)
        correct += int((logits.argmax(1) == y[i:i + batch_size]).sum())
    return float(total_loss / len(x)), correct / len(x)


def train(args):
    data = load_mnist(seed=args.seed)
    x_train, y_train = data["train"]
    model = MLP(seed=args.seed)
    opt = SGD(model, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    out_dir = ROOT / "runs" / "numpy_mlp"
    out_dir.mkdir(parents=True, exist_ok=True)

    history, best_acc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        # cosine learning-rate decay: large steps early, fine steps at the end
        opt.lr = 0.5 * args.lr * (1 + np.cos(np.pi * (epoch - 1) / args.epochs))
        start = time.perf_counter()
        order = rng.permutation(len(x_train))
        running, seen = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            loss, grad = softmax_cross_entropy(model.forward(x_train[idx]), y_train[idx])
            model.backward(grad)
            opt.step()
            running += float(loss) * len(idx)
            seen += len(idx)

        val_loss, val_acc = evaluate(model, *data["val"])
        history.append({"epoch": epoch, "lr": float(opt.lr), "train_loss": running / seen,
                        "val_loss": val_loss, "val_acc": val_acc})
        marker = ""
        if val_acc > best_acc:                        # keep the best model, judged on validation only
            best_acc = val_acc
            model.save(out_dir / "best.npz")
            marker = "  * saved"
        print(f"epoch {epoch:2d}  lr {opt.lr:.4f}  train_loss {running / seen:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  "
              f"({time.perf_counter() - start:.1f}s){marker}")

    best = MLP.load(out_dir / "best.npz")
    test_loss, test_acc = evaluate(best, *data["test"])
    print(f"\nbest val_acc {best_acc:.4f}   test_acc {test_acc:.4f}   test_loss {test_loss:.4f}")
    metrics = {"model": "numpy_mlp", "sizes": list(model.sizes), "best_val_acc": best_acc,
               "test_acc": test_acc, "test_loss": test_loss, "args": vars(args)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="run gradient check and overfit test, then exit")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.check:
        err = gradient_check()
        print(f"gradient check: worst relative error {err:.2e}  "
              f"{'PASS' if err < 1e-6 else 'FAIL'}")
        acc = overfit_check(load_mnist(seed=args.seed))
        print(f"overfit 64 examples: train accuracy {acc:.3f}  {'PASS' if acc == 1.0 else 'FAIL'}")
        return
    train(args)


if __name__ == "__main__":
    main()
