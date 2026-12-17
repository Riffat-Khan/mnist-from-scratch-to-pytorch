"""PyTorch models for MNIST with a hand-written training loop.

    python src/torch_train.py --model mlp          # same architecture as the NumPy MLP
    python src/torch_train.py --model cnn          # the main model
    python src/torch_train.py --model cnn --no-augment

Runs on CUDA, Apple MPS or CPU, whichever is available. Outputs go to
runs/<model>/: best.pt (checkpoint), metrics.json, history.json and, if
matplotlib is installed, curves.png, confusion.png and mistakes.png.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import MEAN, STD, load_mnist

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- models ----

class Normalize(nn.Module):
    """Part of the model, so a checkpoint takes raw [0, 1] pixels with no extra setup."""

    def forward(self, x):
        return (x - MEAN) / STD


class MLP(nn.Module):
    """784-256-128-10, matching the NumPy network for a like-for-like comparison."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            Normalize(), nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),   # BatchNorm makes the bias redundant
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """Two conv blocks (28 -> 14 -> 7) and a small classifier head. About 0.47M parameters."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(Normalize(), conv_block(1, 32), conv_block(32, 64))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.head(self.features(x))


MODELS = {"mlp": MLP, "cnn": CNN}


# ------------------------------------------------------------ utilities ----

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_affine(x: torch.Tensor, max_deg: float = 10.0, max_shift_px: float = 2.0,
                  scale=(0.9, 1.1)) -> torch.Tensor:
    """Small random rotation, scale and shift, applied on the device in one call.

    Handwriting varies in exactly these ways, so this is cheap, realistic extra data.
    Flips are deliberately excluded: a mirrored 2 or 7 is not the same digit.
    """
    n = x.shape[0]
    angle = (torch.rand(n, device=x.device) * 2 - 1) * math.radians(max_deg)
    s = torch.empty(n, device=x.device).uniform_(*scale)
    shift = (torch.rand(n, 2, device=x.device) * 2 - 1) * (max_shift_px / (x.shape[-1] / 2))
    cos, sin = torch.cos(angle) / s, torch.sin(angle) / s
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int, device):
    ds = TensorDataset(torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      pin_memory=device.type == "cuda")


# --------------------------------------------------------- training loop ----

def run_epoch(model, loader, device, optimizer=None, scheduler=None, augment=False):
    """One pass over loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)                     # switches dropout and batch-norm behaviour
    total_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(training):    # no graph is built during evaluation
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if augment:
                x = random_affine(x)

            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05 if training else 0.0)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()              # OneCycle steps per batch, not per epoch

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(F.softmax(model(x.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)


def confusion_matrix(pred: torch.Tensor, true: torch.Tensor, n: int = 10) -> torch.Tensor:
    return torch.bincount(true * n + pred, minlength=n * n).reshape(n, n)


# --------------------------------------------------------------- reports ----

def save_plots(out_dir: Path, history, cm, x_test, y_test, pred, conf):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots")
        return

    ep = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    a.plot(ep, [h["train_loss"] for h in history], label="train")
    a.plot(ep, [h["val_loss"] for h in history], label="validation")
    a.set(xlabel="epoch", ylabel="loss", title="Loss")
    a.legend()
    b.plot(ep, [h["val_acc"] for h in history])
    b.set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    off_diag = cm.clone().float()
    off_diag.fill_diagonal_(float("nan"))     # colour only the errors, so they are visible
    ax.imshow(off_diag, cmap="Reds")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7)
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
           title="Test confusion matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion.png", dpi=120)
    plt.close(fig)

    wrong = (pred != torch.from_numpy(y_test)).nonzero().flatten()
    wrong = wrong[conf[wrong].argsort(descending=True)][:24]   # most confident mistakes first
    if len(wrong):
        fig, axes = plt.subplots(3, 8, figsize=(10, 4))
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, wrong.tolist()):
            ax.imshow(x_test[i], cmap="gray")
            ax.set_title(f"true {y_test[i]} / pred {int(pred[i])}\n{float(conf[i]):.0%}", fontsize=7)
        fig.suptitle("Most confident test mistakes")
        fig.tight_layout()
        fig.savefig(out_dir / "mistakes.png", dpi=120)
        plt.close(fig)


# ------------------------------------------------------------------ main ----

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="cnn")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3, help="peak learning rate of the OneCycle schedule")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    augment = args.model == "cnn" and not args.no_augment
    out_dir = ROOT / "runs" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_mnist(seed=args.seed)
    train_loader = make_loader(*data["train"], args.batch_size, True, args.seed, device)
    val_loader = make_loader(*data["val"], 1000, False, args.seed, device)
    test_loader = make_loader(*data["test"], 1000, False, args.seed, device)

    model = MODELS[args.model]().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device}  model {args.model}  params {n_params:,}  augment {augment}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    history, best_acc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, scheduler, augment)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        marker = ""
        if val_acc > best_acc:                # model selection uses validation data only
            best_acc = val_acc
            torch.save({"model": args.model, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_acc": val_acc, "args": vars(args)},
                       out_dir / "best.pt")
            marker = "  * saved"
        print(f"epoch {epoch:2d}  train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  "
              f"({time.perf_counter() - start:.1f}s){marker}")

    # Final evaluation: load the best checkpoint and touch the test set once.
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    probs, labels = predict_all(model, test_loader, device)
    conf, pred = probs.max(1)
    test_acc = (pred == labels).float().mean().item()
    cm = confusion_matrix(pred, labels)
    per_class = (cm.diag().float() / cm.sum(1).float()).tolist()

    print(f"\nbest epoch {ckpt['epoch']}  val_acc {best_acc:.4f}  test_acc {test_acc:.4f}  "
          f"test errors {int((pred != labels).sum())}/{len(labels)}")
    print("per-class test accuracy: " + "  ".join(f"{d}:{a:.3f}" for d, a in enumerate(per_class)))

    metrics = {"model": args.model, "params": n_params, "device": str(device),
               "best_epoch": ckpt["epoch"], "best_val_acc": best_acc, "test_acc": test_acc,
               "per_class_test_acc": per_class, "confusion_matrix": cm.tolist(), "args": vars(args)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    save_plots(out_dir, history, cm, data["test"][0], data["test"][1], pred, conf)


if __name__ == "__main__":
    main()
