"""Application quality for every pool design (Phase 3).

Image workloads, each on 11 grayscale images (skimage.data: camera, astronaut,
coins, moon, brick, grass, gravel, coffee, chelsea, rocket, and the
Shepp-Logan phantom as a stand-in for the MR images of Rather et al., which
are not public). Every multiplication goes through the design's LUT,
lut[pixel, |weight|]; the sign of a signed weight is applied afterwards, as a
sign-magnitude MAC would do.

    smooth   5x5 Gaussian (sigma 1, unsigned weights summing to 256), >> 8
             (the Milestone 2 kernel)
    sharpen  2*I - smooth(I)  (the "subtract the smoothed image from the
             amplitude-intensified original" of Rather et al. 2025; the same
             form as the sharpening used by Jiang et al. 2016). Only the
             smoothing multiplies; 2*I is a shift.
    sharpen_lap  Laplacian sharpening with a SIGNED kernel through the multiplier:
             centre weight 128, the four neighbours -16 (sum 64, i.e. I + (4I - sum
             of neighbours) / 4 in fixed point), >> 6. Added because `sharpen`
             above multiplies only in the smoothing, so its error is exactly the
             negated smoothing error and it ranks designs like `smooth`.
    edge     smooth, then horizontal and vertical Sobel kernels (signed weights
             -2..2, every tap including the zero ones goes through the LUT),
             magnitude (|gx| + |gy|) / 8, clipped to 0..255
    denoise  Rather et al.'s smoothing case: 256x256 cameraman + Gaussian noise
             (variance 0.01), 3x3 averaging filter (one image)

Quality is PSNR and SSIM against the same pipeline with the exact product.

CNN: the Milestone 2 LeNet on MNIST (eval/cnn.py: same weights, same int8
quantization, same integer inference), top-1 on all 10,000 test images.

Also writes the (a, |w|, sign) pair histograms of every workload
(build/study/hist/*.npz) for the workload-weighted metrics in study/metrics.py.

Designs with an identical LUT to an earlier design are not re-run; they get
the same numbers (study/pool.py marks them).

Writes results/study/image_quality.csv and results/study/cnn_accuracy.csv.
Usage:  python -m study.apps [--jobs 12] [--skip-cnn]
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
import pandas as pd
from skimage import color, data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from eval import image_conv
from study import pool
from study.pool import EXACT, REPO, RESULTS
from study.metrics import HIST_DIR

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
SOBEL_Y = SOBEL_X.T
GAUSS = image_conv.gaussian_kernel(5, 1.0)
AVG3 = image_conv.average_kernel(3)
LAP = np.array([[0, -16, 0], [-16, 128, -16], [0, -16, 0]])


@cache
def images():
    u8 = image_conv.to_u8
    gray = lambda f: u8(color.rgb2gray(f()))
    return {
        "camera": data.camera(), "astronaut": gray(data.astronaut), "coins": data.coins(),
        "moon": data.moon(), "brick": data.brick(), "grass": data.grass(),
        "gravel": data.gravel(), "coffee": gray(data.coffee), "chelsea": gray(data.chelsea),
        "rocket": gray(data.rocket), "phantom": u8(data.shepp_logan_phantom()),
    }


def conv_signed(img, kernel, table):
    """sum over taps of sign(w) * LUT[pixel, |w|] (every tap, zero weights too)."""
    k = kernel.shape[0]
    pad = np.pad(img, k // 2, mode="reflect")
    h, w = img.shape
    acc = np.zeros((h, w), dtype=np.int64)
    for u in range(k):
        for v in range(k):
            wt = int(kernel[u, v])
            term = table[pad[u:u + h, v:v + w], abs(wt)]
            acc += -term if wt < 0 else term
    return acc


def pipelines(img, table):
    s = np.clip(conv_signed(img, GAUSS, table) >> 8, 0, 255).astype(np.uint8)
    sharp = np.clip(2 * img.astype(np.int64) - s, 0, 255).astype(np.uint8)
    gx, gy = conv_signed(s, SOBEL_X, table), conv_signed(s, SOBEL_Y, table)
    edge = np.clip((np.abs(gx) + np.abs(gy)) // 8, 0, 255).astype(np.uint8)
    lap = np.clip(conv_signed(img, LAP, table) >> 6, 0, 255).astype(np.uint8)
    return {"smooth": s, "sharpen": sharp, "sharpen_lap": lap, "edge": edge}


@cache
def references():
    ref = {name: pipelines(img, EXACT) for name, img in images().items()}
    ref["denoise"] = image_conv.filter_image(image_conv.rather_noisy_camera(), AVG3, EXACT)
    return ref


def quality(ref, out):
    if np.array_equal(ref, out):
        return np.inf, 1.0
    return (peak_signal_noise_ratio(ref, out, data_range=255),
            structural_similarity(ref, out, data_range=255))


def image_rows(name):
    table = pool.get_lut(name)
    ref = references()
    rows = []
    for iname, img in images().items():
        outs = pipelines(img, table)
        for wl, out in outs.items():
            p, s = quality(ref[iname][wl], out)
            rows.append({"design": name, "workload": wl, "image": iname, "psnr_db": p, "ssim": s})
    out = image_conv.filter_image(image_conv.rather_noisy_camera(), AVG3, table)
    p, s = quality(ref["denoise"], out)
    rows.append({"design": name, "workload": "denoise", "image": "camera256_noisy",
                 "psnr_db": p, "ssim": s})
    return rows


# ---- Pair histograms (for the workload-weighted metrics) -------------------------------------

def _hist_add(pos, neg, a, wt):
    """Count every pixel value of `a` as one (pixel, |wt|) product."""
    counts = np.bincount(np.asarray(a).ravel(), minlength=256)
    (pos if wt >= 0 else neg)[:, abs(wt)] += counts


def write_image_histograms():
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    H = {wl: (np.zeros((256, 256)), np.zeros((256, 256))) for wl in ("smooth", "sharpen", "sharpen_lap", "edge", "denoise")}
    for img in images().values():
        pad = np.pad(img, 2, mode="reflect")
        h, w = img.shape
        s = references_smooth(img)
        pads = np.pad(s, 1, mode="reflect")
        for u in range(5):
            for v in range(5):
                win = pad[u:u + h, v:v + w]
                wt = int(GAUSS[u, v])
                _hist_add(*H["smooth"], win, wt)
                _hist_add(*H["edge"], win, wt)
                # sharpen = 2I - smooth: the smoothing products enter with a minus sign
                _hist_add(*H["sharpen"], win, -wt)
        padl = np.pad(img, 1, mode="reflect")
        for u in range(3):
            for v in range(3):
                _hist_add(*H["sharpen_lap"], padl[u:u + h, v:v + w], int(LAP[u, v]))
        for k in (SOBEL_X, SOBEL_Y):
            for u in range(3):
                for v in range(3):
                    _hist_add(*H["edge"], pads[u:u + h, v:v + w], int(k[u, v]))
    noisy = image_conv.rather_noisy_camera()
    pad = np.pad(noisy, 1, mode="reflect")
    for u in range(3):
        for v in range(3):
            _hist_add(*H["denoise"], pad[u:u + 256, v:v + 256], int(AVG3[u, v]))
    for wl, (pos, neg) in H.items():
        tot = pos.sum() + neg.sum()
        np.savez_compressed(HIST_DIR / f"{wl}.npz", pos=pos / tot, neg=neg / tot)


def references_smooth(img):
    return np.clip(conv_signed(img, GAUSS, EXACT) >> 8, 0, 255).astype(np.uint8)


# ---- CNN --------------------------------------------------------------------------------------

_CNN = {}


def _cnn_init():
    import torch
    from eval import cnn
    torch.set_num_threads(1)
    _, _, xte, yte = cnn.mnist()
    xtr = cnn.mnist()[0]
    model = cnn.LeNet()
    model.load_state_dict(torch.load(cnn.WEIGHTS))
    model.eval()
    _CNN.update(layers=cnn.quantize(model, xtr[:2000]), xte=xte, yte=yte,
                float_top1=cnn.float_accuracy(model, xte, yte))


def cnn_row(name):
    from eval import cnn
    if not _CNN:
        _cnn_init()
    table = pool.get_lut(name) if name != "exact" else EXACT
    xte, yte = _CNN["xte"], _CNN["yte"]
    pred = np.concatenate([cnn.int_inference(xte[i:i + 1000], _CNN["layers"], table)
                           for i in range(0, len(xte), 1000)])
    return {"design": name, "top1": float((pred == yte).mean()), "float_top1": _CNN["float_top1"]}


def write_cnn_histogram(n_images=1000):
    """(activation, |w|, sign) histogram over all four layers of the exact int8 network."""
    from eval import cnn
    if not _CNN:
        _cnn_init()
    pos, neg = np.zeros((256, 256)), np.zeros((256, 256))
    L = {l["name"]: l for l in _CNN["layers"]}
    x = _CNN["xte"][:n_images, None].astype(np.int64)

    def add(acts, wq):
        # every (activation, weight) product of this layer: acts n x K, wq out x K
        hk = np.stack([np.bincount(acts[:, k], minlength=256) for k in range(acts.shape[1])])
        for o in range(wq.shape[0]):
            for k in range(wq.shape[1]):
                (pos if wq[o, k] >= 0 else neg)[:, abs(wq[o, k])] += hk[k]

    cols, (n, ho, wo) = cnn.im2col(x, 5, 2)
    add(cols, L["conv1"]["wq"])
    a = cnn.requant(cols @ L["conv1"]["wq"].T + L["conv1"]["bq"], L["conv1"]["mult"])
    x = cnn.maxpool2(a.reshape(n, ho, wo, 6).transpose(0, 3, 1, 2))
    cols, (n, ho, wo) = cnn.im2col(x, 5, 0)
    add(cols, L["conv2"]["wq"])
    a = cnn.requant(cols @ L["conv2"]["wq"].T + L["conv2"]["bq"], L["conv2"]["mult"])
    x = cnn.maxpool2(a.reshape(n, ho, wo, 16).transpose(0, 3, 1, 2)).reshape(n, -1)
    add(x, L["fc1"]["wq"])
    x = cnn.requant(x @ L["fc1"]["wq"].T + L["fc1"]["bq"], L["fc1"]["mult"])
    add(x, L["fc2"]["wq"])
    tot = pos.sum() + neg.sum()
    np.savez_compressed(HIST_DIR / "mnist.npz", pos=pos / tot, neg=neg / tot)


# ---- Driver -----------------------------------------------------------------------------------

def _expand(df, tab):
    """Copy the results of each unique design to its duplicates."""
    dup = tab[tab.duplicate_of != ""]
    extra = []
    for _, r in dup.iterrows():
        src = df[df.design == r.duplicate_of].copy()
        if r.duplicate_of == "exact":
            continue        # identical to exact: filled in by the caller
        src["design"] = r.design
        extra.append(src)
    return pd.concat([df, *extra], ignore_index=True) if extra else df


def _assemble(new, old_path, run, uniq, tab, exact_fill):
    """Unique-design rows = freshly computed (`new`) + old rows of unique designs not
    re-run; then duplicates are copied from their source and exact duplicates filled."""
    base = new
    if old_path.exists() and set(run) != set(uniq):
        old = pd.read_csv(old_path)
        old = old[old.design.isin(set(uniq) - set(run))].drop(columns=["family"], errors="ignore")
        base = pd.concat([old, new], ignore_index=True)
    df = _expand(base, tab)
    for name in tab[tab.duplicate_of == "exact"].design:
        df = pd.concat([df, exact_fill(name)], ignore_index=True)
    return df.merge(tab[["design", "family"]], on="design")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--only", help="comma-separated families: evaluate just these and "
                   "keep the other designs' rows from the existing CSVs")
    args = p.parse_args()
    tab = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    uniq = tab[tab.duplicate_of == ""].design.tolist()
    run = uniq if not args.only else \
        [d for d in uniq if tab.set_index("design").loc[d, "family"] in args.only.split(",")]

    t = time.time()
    write_image_histograms()
    references()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = [r for rs in ex.map(image_rows, run, chunksize=4) for r in rs]
    cases = pd.DataFrame(rows)[["workload", "image"]].drop_duplicates()

    def img_exact(name):
        e = cases.copy()
        e["design"], e["psnr_db"], e["ssim"] = name, np.inf, 1.0
        return e

    img = _assemble(pd.DataFrame(rows), RESULTS / "image_quality.csv", run, uniq, tab, img_exact)
    img.to_csv(RESULTS / "image_quality.csv", index=False)
    print(f"images: {len(run)} designs evaluated x {len(cases)} (workload, image) cases "
          f"in {time.time() - t:.0f} s; {img.design.nunique()} designs in the table")

    if args.skip_cnn:
        return
    t = time.time()
    write_cnn_histogram()
    with ProcessPoolExecutor(args.jobs, initializer=_cnn_init) as ex:
        rows = list(ex.map(cnn_row, ["exact"] + run))
    exact_top1, float_top1 = rows[0]["top1"], rows[0]["float_top1"]
    new = pd.DataFrame(rows[1:])
    fill = lambda name: pd.DataFrame([{"design": name, "top1": exact_top1, "float_top1": float_top1}])
    cnn_df = _assemble(new, RESULTS / "cnn_accuracy.csv", run, uniq, tab, fill)
    cnn_df["exact_int8_top1"] = exact_top1
    cnn_df["drop_pp"] = (exact_top1 - cnn_df["top1"]) * 100
    cnn_df.to_csv(RESULTS / "cnn_accuracy.csv", index=False)
    print(f"cnn: exact int8 top-1 {exact_top1 * 100:.2f} %, {len(run)} designs in "
          f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
