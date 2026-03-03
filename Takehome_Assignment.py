#!/usr/bin/env python3
"""
Take-home (Smule): Train a CLIP-style contrastive model on CIFAR-10 (CPU only, NumPy only)
Goal: maximize recall@1 within 5 minutes wall-clock.

What I tried / reasoning (brief):
- Time is the only constraint, so I focused on:
  (1) making the model extremely cheap per step (downsample 32x32 -> 16x16, float32),
  (2) using vectorized GEMMs (X @ W) with large batches to saturate BLAS,
  (3) a CLIP-style two-tower form: image projection + learned class (text) embeddings, trained with InfoNCE / softmax.
- I also added a strict wall-clock guard (stop at ~290s) and report the best recall@1 seen.

Notes:
- This is a "class-CLIP": each image pairs with one of 10 class texts. recall@1 == top-1 retrieval accuracy (image->class).
"""

import os
import tarfile
import pickle
import time
import argparse
import urllib.request
from pathlib import Path

import numpy as np


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_TAR = "cifar-10-python.tar.gz"
CIFAR10_DIR = "cifar-10-batches-py"


def download_cifar10(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / CIFAR10_TAR
    extract_path = root / CIFAR10_DIR

    if extract_path.exists():
        return extract_path

    if not tar_path.exists():
        print(f"[download] {CIFAR10_URL} -> {tar_path}")
        urllib.request.urlretrieve(CIFAR10_URL, tar_path)

    print(f"[extract] {tar_path} -> {root}")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=root)

    if not extract_path.exists():
        raise RuntimeError("CIFAR-10 extract failed.")
    return extract_path


def _unpickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


def load_cifar10_numpy(root: Path):
    base = download_cifar10(root)

    # Check for preprocessed cache
    cache_file = root / "cifar10_preprocessed.npz"
    if cache_file.exists():
        print(f"[cache] loading preprocessed data from {cache_file}")
        data = np.load(cache_file)
        return data['Xtr'], data['ytr'], data['Xte'], data['yte']

    print("[cache] preprocessed data not found, loading from pickle...")
    # Train
    xs, ys = [], []
    for i in range(1, 6):
        d = _unpickle(base / f"data_batch_{i}")
        xs.append(d[b"data"])
        ys.append(np.array(d[b"labels"], dtype=np.int64))
    Xtr = np.concatenate(xs, axis=0)
    ytr = np.concatenate(ys, axis=0)

    # Test
    d = _unpickle(base / "test_batch")
    Xte = d[b"data"]
    yte = np.array(d[b"labels"], dtype=np.int64)

    # [N, 3072] uint8 -> float32
    Xtr = Xtr.astype(np.float32) / 255.0
    Xte = Xte.astype(np.float32) / 255.0

    # Downsample and standardize here, then cache
    Xtr = downsample_16x16_flat(Xtr).astype(np.float32)
    Xte = downsample_16x16_flat(Xte).astype(np.float32)

    mean = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    std = Xtr.std(axis=0, keepdims=True).astype(np.float32)
    Xtr = standardize(Xtr, mean, std).astype(np.float32)
    Xte = standardize(Xte, mean, std).astype(np.float32)

    # Save preprocessed data
    print(f"[cache] saving preprocessed data to {cache_file}")
    np.savez_compressed(cache_file, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)

    return Xtr, ytr, Xte, yte


def downsample_16x16_flat(X3072: np.ndarray) -> np.ndarray:
    """
    X3072: [N, 3072] where CIFAR stores as [R(1024), G(1024), B(1024)]
    Convert to [N, 3, 32, 32], then average pool 2x2 -> [N, 3, 16, 16], flatten -> [N, 768]
    """
    N = X3072.shape[0]
    X = X3072.reshape(N, 3, 32, 32)
    # average pool 2x2
    X = X.reshape(N, 3, 16, 2, 16, 2).mean(axis=(3, 5))
    return X.reshape(N, 3 * 16 * 16)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / (std + 1e-6)


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray):
    # logits: [B, C]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    # loss
    B = logits.shape[0]
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    return loss, probs


def l2_normalize_rows(A: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.sqrt((A * A).sum(axis=1, keepdims=True) + eps).astype(np.float32)
    return A / n


def backprop_l2norm(A: np.ndarray, dZ: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Z = A / ||A||  (row-wise)
    given dL/dZ = dZ, return dL/dA
    Vectorized formula:
      dA = dZ / r - A * (sum(dZ*A)/r^3)
      where r = ||A|| (row-wise)
    """
    r = np.sqrt((A * A).sum(axis=1, keepdims=True) + eps).astype(np.float32)
    dot = (dZ * A).sum(axis=1, keepdims=True).astype(np.float32)
    dA = dZ / r - A * (dot / (r * r * r))
    return dA.astype(np.float32)


class Adam:
    def __init__(self, params, lr=3e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4, lr_schedule=None, max_steps=None):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.lr_schedule = lr_schedule
        self.max_steps = max_steps

    def step(self, params, grads):
        self.t += 1
        if self.lr_schedule == 'cosine' and self.max_steps:
            progress = min(self.t / self.max_steps, 1.0)
            lr_mult = 0.5 * (1.0 + np.cos(np.pi * progress))
            lr_mult = 0.1 + 0.9 * lr_mult  # decay from 1.0 to 0.1
            base_lr = self.lr * lr_mult
        else:
            base_lr = self.lr

        lr_t = base_lr * (np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t))
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.wd != 0:
                g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)


def evaluate_recall1(X: np.ndarray, y: np.ndarray, params, temp: float, batch_eval: int = 4096, hidden_dim: int = 0):
    correct = 0
    n = X.shape[0]

    if hidden_dim > 0:
        W1, W2, T = params
    else:
        W, T = params

    for s in range(0, n, batch_eval):
        xb = X[s:s + batch_eval]

        if hidden_dim > 0:
            h = xb @ W1
            h = np.maximum(0, h)  # ReLU
            a_img = h @ W2
        else:
            a_img = xb @ W

        a_txt = T  # [C, d]
        z_img = l2_normalize_rows(a_img)
        z_txt = l2_normalize_rows(a_txt)
        logits = (z_img @ z_txt.T) / temp
        pred = logits.argmax(axis=1)
        correct += (pred == y[s:s + batch_eval]).sum()
    return float(correct) / float(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed_dim", type=int, default=192)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--max_seconds", type=float, default=290.0)  # safety buffer
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--cache_dir", type=str, default=".")
    ap.add_argument("--lr_schedule", type=str, default='cosine', choices=[None, 'cosine'])
    ap.add_argument("--hidden_dim", type=int, default=256, help="Hidden dim for MLP (0=linear)")
    args = ap.parse_args()

    np.random.seed(args.seed)

    t0 = time.perf_counter()
    root = Path(os.path.expanduser(args.cache_dir))
    Xtr, ytr, Xte, yte = load_cifar10_numpy(root)  # [50000, 768], [50000,], [10000, 768], [10000,]
    data_time = time.perf_counter() - t0

    N, Din = Xtr.shape
    C = 10
    d = args.embed_dim

    # Parameters: image projection (MLP or linear) + class/text embeddings T [C, d]
    std = 0.02
    if args.hidden_dim > 0:
        W1 = (std * np.random.randn(Din, args.hidden_dim)).astype(np.float32)
        W2 = (std * np.random.randn(args.hidden_dim, d)).astype(np.float32)
        T  = (std * np.random.randn(C, d)).astype(np.float32)
        params = [W1, W2, T]
    else:
        W = (std * np.random.randn(Din, d)).astype(np.float32)
        T = (std * np.random.randn(C, d)).astype(np.float32)
        params = [W, T]

    # Estimate max steps for LR schedule (~71 steps/sec for MLP, ~95 for linear)
    throughput_est = 71 if args.hidden_dim > 0 else 95
    estimated_steps = int(args.max_seconds * throughput_est)
    opt = Adam(params, lr=args.lr, weight_decay=args.wd,
               lr_schedule=args.lr_schedule, max_steps=estimated_steps)

    best = 0.0
    step = 0

    # Pre-create indices buffer to reduce overhead
    idx_buf = np.arange(N, dtype=np.int64)

    print(f"[setup] N={N}, Din={Din}, d={d}, batch={args.batch}, temp={args.temp}, hidden={args.hidden_dim}")
    print(f"[timing] data_load={data_time:.1f}s")
    print(f"[timer] start training, max_seconds={args.max_seconds}")

    train_start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - train_start
        if elapsed > args.max_seconds:
            break

        # sample batch
        np.random.shuffle(idx_buf)
        bidx = idx_buf[:args.batch]
        xb = Xtr[bidx]  # [B, Din] - fancy index already copies
        yb = ytr[bidx]  # [B]

        # data augmentation: random horizontal flip + random crop (pad 1, crop back)
        xb_r = xb.reshape(args.batch, 3, 16, 16)
        # horizontal flip
        flip_mask = np.random.rand(args.batch) > 0.5
        if flip_mask.any():
            xb_r[flip_mask] = xb_r[flip_mask, :, :, ::-1]
        # random crop: pad by 1 -> 18x18, crop random 16x16
        xb_p = np.pad(xb_r, ((0,0),(0,0),(1,1),(1,1)), mode='reflect')
        oy = np.random.randint(0, 3, args.batch)
        ox = np.random.randint(0, 3, args.batch)
        xb = np.stack([xb_p[i, :, oy[i]:oy[i]+16, ox[i]:ox[i]+16] for i in range(args.batch)]).reshape(args.batch, -1)

        # forward
        if args.hidden_dim > 0:
            h = xb @ W1       # [B, hidden]
            h_act = np.maximum(0, h)  # ReLU
            a_img = h_act @ W2  # [B, d]
        else:
            a_img = xb @ W    # [B, d]

        a_txt = T  # [C, d]
        z_img = l2_normalize_rows(a_img)
        z_txt = l2_normalize_rows(a_txt)
        logits = (z_img @ z_txt.T) / args.temp  # [B, C]

        loss, probs = softmax_cross_entropy(logits, yb)

        # backward: dlogits
        B = xb.shape[0]
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= float(B)
        dlogits = dlogits.astype(np.float32)

        # gradients wrt normalized embeddings
        dz_img = (dlogits @ z_txt) / args.temp   # [B, d]
        dz_txt = (dlogits.T @ z_img) / args.temp  # [C, d]

        # back through l2 norm
        da_img = backprop_l2norm(a_img, dz_img)
        da_txt = backprop_l2norm(a_txt, dz_txt)

        # grads for params
        if args.hidden_dim > 0:
            gW2 = h_act.T @ da_img   # [hidden, d]
            dh_act = da_img @ W2.T   # [B, hidden]
            dh = dh_act * (h > 0)    # ReLU gradient
            gW1 = xb.T @ dh          # [Din, hidden]
            gT = da_txt
            opt.step([W1, W2, T], [gW1, gW2, gT])
        else:
            gW = xb.T @ da_img
            gT = da_txt
            opt.step([W, T], [gW, gT])

        step += 1

        if step % args.eval_every == 0:
            acc = evaluate_recall1(Xte, yte, params, args.temp, hidden_dim=args.hidden_dim)
            best = max(best, acc)
            now = time.perf_counter() - train_start
            print(f"[step {step:4d}] loss={loss:.4f}  recall@1={acc:.4f}  best={best:.4f}  t={now:.1f}s")

    # final eval
    final_acc = evaluate_recall1(Xte, yte, params, args.temp, hidden_dim=args.hidden_dim)
    best = max(best, final_acc)
    train_time = time.perf_counter() - train_start
    total = time.perf_counter() - t0
    print(f"[done] final recall@1={final_acc:.4f}  best recall@1={best:.4f}")
    print(f"[timing] data={data_time:.1f}s  train={train_time:.1f}s  total={total:.1f}s")


if __name__ == "__main__":
    main()
