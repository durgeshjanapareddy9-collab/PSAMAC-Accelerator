"""CIFAR-10 ResNet-8, int8, through each design's LUT (Phase 3).

MNIST LeNet is too easy to rank multipliers (407 of 527 designs within
+-0.1 pp of exact). This adds a harder workload.

Network: ResNet-8 for CIFAR (He et al. 2016 layout, 16/32/64 channels, one
basic block per stage, ~12.5 M MACs per image). Trained in float with PyTorch
(CPU, 30 epochs, SGD + cosine schedule, random crop + flip, seed 0); the
weights are saved to results/study/cifar_resnet8.pt and reused.

Post-training quantization (same scheme as eval/cnn.py):
  * BatchNorm folded into the preceding convolution;
  * weights: symmetric int8 per layer (-127..127), bias in the accumulator scale;
  * activations: uint8 per tensor, scale = max over 2,000 training images;
  * every multiplication: sign(w) * LUT[activation, |w|]  (sign-magnitude MAC),
    accumulated exactly in integers;
  * requantization and the residual rescale (shortcut into the block's
    accumulator scale) are exact fixed-point operations, not multiplier calls,
    as in eval/cnn.py.
With the exact LUT the integer network must equal a plain integer
convolution (checked).

Designs: ResNet-8 through a LUT costs ~2.5e10 multiply-adds per design for
2,000 test images (~75 s on one CPU core), so we use the first 2,000 test
images (the same for every design, so comparisons are paired) and a fixed
subset of designs: every unique design of the
small families plus 100 EvoApprox8b designs stratified by MED (10 per decile,
seed 0). The subset is listed in the output CSV.

Writes results/study/cifar_accuracy.csv and build/study/hist/cifar.npz (the
pair histogram for the workload-weighted metrics); with --encoding offset,
cifar_offset_accuracy.csv and cifar_offset.npz (weights as unsigned w + 128).
Usage:  python -m study.cifar [--train] [--jobs 12] [--images 10000]
"""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from hashlib import file_digest, sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from study import pool
from study.metrics import HIST_DIR
from study.pool import EXACT, REPO, RESULTS

DATA = REPO / "build" / "data"
WEIGHTS = RESULTS / "cifar_resnet8.pt"
SEED = 0
BATCH = 100                     # images per LUT-inference batch (memory)


# ---- 1. Float network ---------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False),
                                    nn.BatchNorm2d(cout))

    def forward(self, x, rec=None, name=""):
        h = F.relu(self.b1(self.c1(x)))
        if rec is not None:
            rec[f"{name}.h"] = h
        out = F.relu(self.b2(self.c2(h)) + (x if self.sc is None else self.sc(x)))
        if rec is not None:
            rec[f"{name}.out"] = out
        return out


class ResNet8(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.blocks = nn.ModuleList([Block(16, 16, 1), Block(16, 32, 2), Block(32, 64, 2)])
        self.fc = nn.Linear(64, 10)

    def forward(self, x, rec=None):
        x = F.relu(self.bn(self.stem(x)))
        if rec is not None:
            rec["stem"] = x
        for k, b in enumerate(self.blocks):
            x = b(x, rec, f"b{k}")
        x = x.mean(dim=(2, 3))
        if rec is not None:
            rec["pool"] = x
        return self.fc(x)


def cifar():
    """uint8 N x 3 x 32 x 32 images and labels. Uses build/data/cifar10.npz when present
    (converted once from the official parquet copy, huggingface.co/datasets/uoft-cs/cifar10,
    because the torchvision mirror downloaded at ~30 KB/s); otherwise torchvision."""
    npz = DATA / "cifar10.npz"
    if npz.exists():
        z = np.load(npz)
        return z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    from torchvision import datasets
    tr = datasets.CIFAR10(DATA, train=True, download=True)
    te = datasets.CIFAR10(DATA, train=False, download=True)
    # uint8 N x 3 x 32 x 32
    return (tr.data.transpose(0, 3, 1, 2), np.array(tr.targets),
            te.data.transpose(0, 3, 1, 2), np.array(te.targets))


def to_float(x_u8):
    return torch.from_numpy(np.ascontiguousarray(x_u8)).float().div(255)


def train(xtr, ytr, epochs=30):
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = ResNet8()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * ((len(xtr) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps)
    x_all, y_all = to_float(xtr), torch.from_numpy(ytr).long()
    for ep in range(epochs):
        t = time.time()
        model.train()
        perm = torch.randperm(len(x_all), generator=g)
        for i in range(0, len(x_all), 128):
            idx = perm[i:i + 128]
            x = F.pad(x_all[idx], (4, 4, 4, 4))                       # random crop (per batch)
            dx, dy = torch.randint(0, 9, (2,), generator=g).tolist()
            x = x[:, :, dy:dy + 32, dx:dx + 32]
            flip = torch.rand(len(x), generator=g) < 0.5                # per-image flip
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y_all[idx])
            loss.backward()
            opt.step()
            sched.step()
        print(f"  epoch {ep + 1}/{epochs}: loss {loss.item():.3f} ({time.time() - t:.0f} s)", flush=True)
    model.eval()
    return model


def float_accuracy(model, x, y):
    with torch.no_grad():
        pred = torch.cat([model(to_float(x[i:i + 1000])).argmax(1) for i in range(0, len(x), 1000)])
    return float((pred.numpy() == y).mean())


# ---- 2. Quantization ----------------------------------------------------------------------

def fold(conv, bn):
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    w = (conv.weight.detach() * s[:, None, None, None]).numpy()
    b = (bn.bias.detach() - bn.running_mean * s).numpy()
    return w, b


def qlayer(w, b, s_in, stride, pad):
    s_w = float(np.abs(w).max()) / 127
    return {"wq": np.clip(np.round(w.reshape(w.shape[0], -1) / s_w), -127, 127).astype(np.int64),
            "bq": np.round(b / (s_in * s_w)).astype(np.int64), "k": w.shape[-1],
            "s_w": s_w, "s_in": s_in, "stride": stride, "pad": pad, "out": w.shape[0]}


def quantize(model, xcal):
    rec = {}
    with torch.no_grad():
        model(to_float(xcal), rec)
    sc = {k: float(v.max()) / 255 for k, v in rec.items()}
    q = {"s": sc}
    w, b = fold(model.stem, model.bn)
    q["stem"] = qlayer(w, b, 1 / 255, 1, 1)
    s_x = sc["stem"]
    for k, blk in enumerate(model.blocks):
        st = blk.c1.stride[0]
        w, b = fold(blk.c1, blk.b1)
        q[f"b{k}.c1"] = qlayer(w, b, s_x, st, 1)
        w, b = fold(blk.c2, blk.b2)
        q[f"b{k}.c2"] = qlayer(w, b, sc[f"b{k}.h"], 1, 1)
        if blk.sc is not None:
            w, b = fold(blk.sc[0], blk.sc[1])
            q[f"b{k}.sc"] = qlayer(w, b, s_x, st, 0)
        q[f"b{k}.s_x"] = s_x
        s_x = sc[f"b{k}.out"]
    q["fc"] = qlayer(model.fc.weight.detach().numpy()[:, :, None, None],
                     model.fc.bias.detach().numpy(), s_x, 1, 0)
    return q


# ---- 3. Integer inference through a LUT ---------------------------------------------------

def im2col(x, k, pad, stride):
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    n, c = x.shape[:2]
    cols = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    ho, wo = cols.shape[2], cols.shape[3]
    return cols.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k), (n, ho, wo)


# How a signed int8 weight goes through the unsigned 8x8 multiplier:
#   "signmag": sign(w) * LUT[a, |w|]               (sign applied after the multiplier)
#   "offset":  LUT[a, w + 128] - 128 * a           (offset/zero-point encoding: every
#              weight is an unsigned 1..255 operand; the 128*a term is an exact
#              shift, as in asymmetric quantization, Jacob et al. 2018)
# With "signmag" the multiplier's errors on positive and negative weights enter
# with opposite signs; with "offset" they all enter with the same sign.
ENC = {"mode": "signmag"}
TAG = {"signmag": "cifar", "offset": "cifar_offset"}     # output / histogram names


def lut_kernel(wq, table):
    """Build signed product rows for each (input position, activation)."""
    table = table.astype(np.int32, copy=False)
    if ENC["mode"] == "offset":
        products = table[:, (wq + 128).T].transpose(1, 0, 2)
        products -= 128 * np.arange(256, dtype=np.int32)[None, :, None]
    else:
        products = table[:, np.abs(wq).T].transpose(1, 0, 2)
        products *= np.sign(wq).astype(np.int32).T[:, None, :]
    zero = products[:, :1, :].copy()
    products -= zero
    values = np.ascontiguousarray(products.reshape(wq.shape[1] * 256, -1))
    return values, zero.sum(axis=0, dtype=np.int32)


def lut_matmul(acts, wq, table, kernels=None):
    """Sum exact integer LUT products, with each zero-activation term included in the base."""
    if kernels is None:
        values, zero = lut_kernel(wq, table)
    else:
        key = id(wq)
        if key not in kernels:
            kernels[key] = lut_kernel(wq, table)
        values, zero = kernels[key]
    n, width = acts.shape
    flat = acts.ravel()
    nonzero = np.flatnonzero(flat)
    cols = (nonzero % width) * 256 + flat[nonzero]
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(np.bincount(nonzero // width, minlength=n), out=indptr[1:])
    counts = np.ones(nonzero.size, dtype=np.int32)
    lookup = sp.csr_matrix((counts, cols, indptr), shape=(n, values.shape[0]))
    # At most 576 terms of magnitude below 2**17 in any layer, within int32.
    return (lookup @ values + zero).astype(np.int64)


def conv(x, L, table, check, kernels=None):
    cols, (n, ho, wo) = im2col(x, L["k"], L["pad"], L["stride"])
    acc = lut_matmul(cols, L["wq"], table, kernels)
    if check:
        assert np.array_equal(acc, cols @ L["wq"].T), "exact LUT != integer matmul"
    acc = acc + L["bq"]
    return acc.reshape(n, ho, wo, -1).transpose(0, 3, 1, 2)          # n, out, ho, wo


def requant(acc, mult):
    return np.clip(np.rint(acc * mult), 0, 255).astype(np.int64)


def int_inference(images, q, table, check=False, kernels=None):
    s = q["s"]
    L = q["stem"]
    x = requant(conv(images.astype(np.int64), L, table, check, kernels),
                L["s_in"] * L["s_w"] / s["stem"])
    for k in range(3):
        c1, c2, s_x = q[f"b{k}.c1"], q[f"b{k}.c2"], q[f"b{k}.s_x"]
        h = requant(conv(x, c1, table, check, kernels), c1["s_in"] * c1["s_w"] / s[f"b{k}.h"])
        acc = conv(h, c2, table, check, kernels)
        s_acc = c2["s_in"] * c2["s_w"]                                  # accumulator scale
        if f"b{k}.sc" in q:
            sc = q[f"b{k}.sc"]
            res = conv(x, sc, table, check, kernels) * (sc["s_in"] * sc["s_w"] / s_acc)
        else:
            res = x * (s_x / s_acc)
        x = requant(acc + np.rint(res).astype(np.int64), s_acc / s[f"b{k}.out"])
    pooled = np.rint(x.mean(axis=(2, 3))).astype(np.int64)            # n x 64, uint8 scale kept
    L = q["fc"]
    acc = lut_matmul(pooled, L["wq"], table, kernels) + L["bq"]
    return acc.argmax(axis=1)


# ---- 4. Driver ----------------------------------------------------------------------------

_W = {}


def _init(n_images, enc="signmag", prefix_images=0, use_cuda=False):
    ENC["mode"] = enc
    torch.set_num_threads(1)
    _, _, xte, yte = cifar()
    model = ResNet8()
    model.load_state_dict(torch.load(WEIGHTS))
    model.eval()
    xtr = cifar()[0]
    _W.update(q=quantize(model, xtr[:2000]), x=xte[:n_images], y=yte[:n_images],
              prefix_images=prefix_images)
    _W["cuda"] = None
    if use_cuda:
        from study.cifar_cuda import Inference
        _W["cuda"] = Inference


def top1(name):
    table = EXACT if name == "exact" else pool.get_lut(name)
    x, y, q = _W["x"], _W["y"], _W["q"]
    if _W["cuda"] is not None:
        predictor = _W["cuda"](q, table, lut_kernel)
        pred = np.concatenate([predictor.predict(x[i:i + BATCH]) for i in range(0, len(x), BATCH)])
        reference = int_inference(x[:12], q, table, check=(name == "exact"))
        if not np.array_equal(pred[:len(reference)], reference):
            raise RuntimeError(f"CUDA and CPU predictions disagree for {name}")
    else:
        kernels = {}
        pred = np.concatenate([int_inference(x[i:i + BATCH], q, table,
                                             check=(name == "exact" and i == 0), kernels=kernels)
                               for i in range(0, len(x), BATCH)])
    correct = pred == y
    row = {"design": name, "top1": float(correct.mean())}
    if _W["prefix_images"]:
        row["prefix_top1"] = float(correct[:_W["prefix_images"]].mean())
    return row


def evaluate(names, args, prefix_images):
    """Keep CPU and optional CUDA workers fed from one ordered design queue."""
    remaining = iter(names)
    with ExitStack() as stack:
        pending = {}
        init = (args.images, args.encoding, prefix_images)
        for count, use_cuda in ((args.jobs, False), (args.cuda_jobs, True)):
            if not count:
                continue
            options = {"mp_context": get_context("spawn")} if use_cuda else {}
            executor = stack.enter_context(ProcessPoolExecutor(count, initializer=_init,
                                                               initargs=(*init, use_cuda), **options))
            for name in (next(remaining, None) for _ in range(count)):
                if name is not None:
                    pending[executor.submit(top1, name)] = executor
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                executor = pending.pop(future)
                yield future.result()
                if (name := next(remaining, None)) is not None:
                    pending[executor.submit(top1, name)] = executor


def subset():
    tab = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    u = tab[tab.duplicate_of == ""]
    small = u[u.family != "e8b"].design.tolist()
    e = u[u.family == "e8b"].copy()
    med = [float(np.abs(pool.get_lut(d) - EXACT).mean()) for d in e.design]
    e["logmed"] = np.log10(np.array(med) + 1e-9)
    e["decile"] = pd.qcut(e.logmed, 10, labels=False, duplicates="drop")
    rng = np.random.default_rng(SEED)
    picked = []
    for _, g in e.groupby("decile"):
        picked += list(rng.choice(g.design.to_numpy(), size=min(10, len(g)), replace=False))
    return small + sorted(picked)


def write_hist(q, x):
    """(activation, |w|, sign) pair histogram over every layer, exact network."""
    pos, neg = np.zeros((256, 256)), np.zeros((256, 256))

    def add(acts, wq):
        hk = np.stack([np.bincount(acts[:, k], minlength=256) for k in range(acts.shape[1])])
        for o in range(wq.shape[0]):
            for k in range(wq.shape[1]):
                if ENC["mode"] == "offset":     # unsigned operand w + 128, error sign kept
                    pos[:, wq[o, k] + 128] += hk[k]
                else:
                    (pos if wq[o, k] >= 0 else neg)[:, abs(wq[o, k])] += hk[k]

    s = q["s"]
    x = x.astype(np.int64)
    L = q["stem"]
    add(im2col(x, L["k"], L["pad"], L["stride"])[0], L["wq"])
    x = requant(conv(x, L, EXACT, False), L["s_in"] * L["s_w"] / s["stem"])
    for k in range(3):
        c1, c2, s_x = q[f"b{k}.c1"], q[f"b{k}.c2"], q[f"b{k}.s_x"]
        add(im2col(x, c1["k"], c1["pad"], c1["stride"])[0], c1["wq"])
        h = requant(conv(x, c1, EXACT, False), c1["s_in"] * c1["s_w"] / s[f"b{k}.h"])
        add(im2col(h, c2["k"], c2["pad"], c2["stride"])[0], c2["wq"])
        acc = conv(h, c2, EXACT, False)
        s_acc = c2["s_in"] * c2["s_w"]
        if f"b{k}.sc" in q:
            sc = q[f"b{k}.sc"]
            add(im2col(x, sc["k"], sc["pad"], sc["stride"])[0], sc["wq"])
            res = conv(x, sc, EXACT, False) * (sc["s_in"] * sc["s_w"] / s_acc)
        else:
            res = x * (s_x / s_acc)
        x = requant(acc + np.rint(res).astype(np.int64), s_acc / s[f"b{k}.out"])
    add(np.rint(x.mean(axis=(2, 3))).astype(np.int64), q["fc"]["wq"])
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    tot = pos.sum() + neg.sum()
    np.savez_compressed(HIST_DIR / f"{TAG[ENC['mode']]}.npz", pos=pos / tot, neg=neg / tot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true", help="(re)train even if weights exist")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--cuda-jobs", type=int, default=0, help="additional CuPy workers on one CUDA GPU")
    p.add_argument("--images", type=int, default=2000,
                   help="first N test images (all designs see the same images)")
    p.add_argument("--designs", help="comma-separated designs instead of the default subset")
    p.add_argument("--encoding", choices=["signmag", "offset"], default="signmag",
                   help="how signed weights use the unsigned multiplier (see ENC)")
    p.add_argument("--out", type=Path, help="write accuracies to a separate CSV")
    p.add_argument("--checkpoint", type=Path, help="save and resume completed design evaluations")
    p.add_argument("--verify-prefix", type=Path,
                   help="verify each design on the initial images against an existing results CSV")
    args = p.parse_args()
    if min(args.jobs, args.cuda_jobs) < 0 or args.jobs + args.cuda_jobs == 0:
        p.error("at least one CPU or CUDA worker is required")
    ENC["mode"] = args.encoding
    xtr, ytr, xte, yte = cifar()
    if not 1 <= args.images <= len(xte):
        p.error(f"--images must be between 1 and {len(xte)}")
    if args.train or not WEIGHTS.exists():
        torch.set_num_threads(14)
        print(f"training ResNet-8 on CIFAR-10 (float, {args.epochs} epochs, seed {SEED}) ...")
        model = train(xtr, ytr, args.epochs)
        torch.save(model.state_dict(), WEIGHTS)
    model = ResNet8()
    model.load_state_dict(torch.load(WEIGHTS))
    model.eval()
    acc_float = float_accuracy(model, xte, yte)
    print(f"float top-1 {acc_float * 100:.2f} %")
    write_hist(quantize(model, xtr[:2000]), xte[:500])

    names = args.designs.split(",") if args.designs else subset()
    all_names = ["exact", *names]
    prefix_images = 0
    prefix = {}
    if args.verify_prefix:
        reference = pd.read_csv(args.verify_prefix).set_index("design")
        if not reference.index.is_unique or not set(names).issubset(reference.index):
            p.error("--verify-prefix must contain each design exactly once")
        if "encoding" in reference and set(reference["encoding"]) != {args.encoding}:
            p.error("--verify-prefix uses a different weight encoding")
        if reference["images"].nunique() != 1 or reference["exact_int8_top1"].nunique() != 1:
            p.error("--verify-prefix must use one image count and exact baseline")
        prefix_images = int(reference["images"].iloc[0])
        if not 1 <= prefix_images <= args.images:
            p.error("--verify-prefix image count exceeds this run")
        prefix = reference["top1"].to_dict()
        prefix["exact"] = float(reference["exact_int8_top1"].iloc[0])

    completed = {}
    run_id = None
    if args.checkpoint:
        inputs = sha256()
        for data in (xtr[:2000], xte[:args.images], yte[:args.images]):
            inputs.update(np.ascontiguousarray(data).view(np.uint8))
        with WEIGHTS.open("rb") as stream:
            weights = file_digest(stream, "sha256").hexdigest()
        run_id = {"encoding": args.encoding, "images": args.images, "designs": all_names,
                  "prefix_images": prefix_images, "prefix": prefix, "weights": weights,
                  "inputs": inputs.hexdigest()}
        if args.checkpoint.exists():
            state = json.loads(args.checkpoint.read_text())
            if state["run"] != run_id:
                p.error(f"checkpoint was created with different inputs: {args.checkpoint}")
            completed = state["completed"]
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    t = time.time()
    remaining = [name for name in all_names if name not in completed]
    print(f"{len(completed)}/{len(all_names)} designs already evaluated", flush=True)
    for row in evaluate(remaining, args, prefix_images):
        name = row["design"]
        if prefix and not np.isclose(row["prefix_top1"], prefix[name], atol=1e-12, rtol=0):
            raise RuntimeError(f"{name} disagrees on the first {prefix_images} images: "
                               f"{row['prefix_top1']} vs {prefix[name]}")
        completed[name] = row
        if args.checkpoint:
            temporary = args.checkpoint.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"run": run_id, "completed": completed}))
            temporary.replace(args.checkpoint)
            print(f"{len(completed)}/{len(all_names)} {name}: {row['top1']:.4%}", flush=True)
    df = pd.DataFrame([completed[name] for name in all_names])
    exact = float(df.loc[df.design == "exact", "top1"].iloc[0])
    df = df[df.design != "exact"].copy()
    df["exact_int8_top1"], df["float_top1"], df["images"] = exact, acc_float, args.images
    df["encoding"] = args.encoding
    if prefix_images:
        df["prefix_images"] = prefix_images
    df["drop_pp"] = (exact - df["top1"]) * 100
    tab = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)[["design", "family"]]
    df = df.merge(tab, on="design")
    output = args.out or RESULTS / f"{TAG[args.encoding]}_accuracy.csv"
    df.to_csv(output, index=False)
    print(f"exact int8 top-1 {exact * 100:.2f} % (float {acc_float * 100:.2f} %); "
          f"{len(df)} designs on {args.images} images in {time.time() - t:.0f} s")
    print(df.groupby("family").drop_pp.describe()[["count", "min", "50%", "max"]].round(2))


if __name__ == "__main__":
    main()
