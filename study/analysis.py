"""Which error metric predicts application quality? Phase 3, on the full pool.

Pool: every unique approximate function in results/study/pool.csv (designs
with the same LUT as an earlier one, or as the exact product, are left out).

Quality loss (higher = worse), per workload:
    smooth / sharpen / sharpen_lap / edge   mean over the 11 images of -PSNR (dB) and 1 - SSIM
    denoise                   -PSNR and 1 - SSIM on Rather et al.'s noisy cameraman
    mnist                     top-1 drop in percentage points vs exact int8
    cifar                     same, ResNet-8 on CIFAR-10 (subset of designs, study/cifar.py)
    cifar_offset              same network with offset-encoded (unsigned) weights
  An output identical to the exact one has PSNR = inf; it is capped at 100 dB.

Three tests:
  1. Rank correlation (Spearman rho, Kendall tau) between every metric and
     every quality loss, with a 95 % bootstrap interval for rho (2,000
     resamples of the designs), on the whole pool and leaving out one family
     at a time (the spread shows how much one family drives the result).
     Uniform metrics, plus the workload-weighted wMED / |wME| / wMSE of the
     same workload (study/metrics.py).
  2. Rather et al.'s claim directly: does EDmax or its frequency add anything
     once MED is known? Partial Spearman correlation of EDmax, EDmax_count and
     EDmax_freq with the quality loss, controlling for MED.
  3. Matched pairs: every pair of designs whose MED differs by at most 5 %.
     If Rather et al. are right, the design with the smaller EDmax_count (or
     EDmax) should more often have the smaller quality loss. Reported as the
     fraction of pairs that agree, with a Wilson 95 % interval.

Writes results/study/metric_correlation.csv, results/study/rather_test.csv.
Usage:  python -m study.analysis
"""

import itertools

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from study.pool import REPO, RESULTS

UNIFORM = ["ER", "abs_ME", "MED", "MRED", "MSE", "RMSE", "VarE", "EDmax", "EDmax_count",
           "EDmax_freq", "WCRE"]
WORKLOADS = ["smooth", "sharpen", "sharpen_lap", "edge", "denoise", "mnist", "cifar",
             "cifar_offset"]
RNG = np.random.default_rng(0)
BOOT = 2000


def load():
    pool = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    keep = pool[pool.duplicate_of == ""].design
    err = pd.read_csv(RESULTS / "error_metrics.csv").set_index("design").loc[keep]
    img = pd.read_csv(RESULTS / "image_quality.csv")
    img["psnr_db"] = img["psnr_db"].replace(np.inf, 100.0)
    q = {}
    for wl, g in img.groupby("workload"):
        m = g.groupby("design")[["psnr_db", "ssim"]].mean()
        q[f"{wl}:PSNR_loss"] = -m["psnr_db"]
        q[f"{wl}:SSIM_loss"] = 1 - m["ssim"]
    cnn_path = RESULTS / "cnn_accuracy.csv"
    if cnn_path.exists():
        q["mnist:top1_drop_pp"] = pd.read_csv(cnn_path).set_index("design")["drop_pp"]
    cifar_path = RESULTS / "cifar_accuracy.csv"
    if cifar_path.exists():        # a subset of the pool only (see study/cifar.py)
        q["cifar:top1_drop_pp"] = pd.read_csv(cifar_path).set_index("design")["drop_pp"]
    off_path = RESULTS / "cifar_offset_accuracy.csv"
    if off_path.exists():          # same network, weights as unsigned w + 128
        q["cifar_offset:top1_drop_pp"] = pd.read_csv(off_path).set_index("design")["drop_pp"]
    for workload in ("cifar", "cifar_offset"):
        path = RESULTS / f"{workload}_full_accuracy.csv"
        if path.exists():
            full = pd.read_csv(path).set_index("design")
            q[f"{workload}:full_top1_drop_pp"] = full["drop_pp"]
    q = pd.DataFrame(q).reindex(keep)
    for wl in WORKLOADS:
        if f"wME_{wl}" in err:
            err[f"abs_wME_{wl}"] = err[f"wME_{wl}"].abs()
    return err, q, pool.set_index("design").loc[keep, "family"]


def metrics_for(target, err):
    wl = target.split(":")[0]
    w = [c for c in (f"wMED_{wl}", f"abs_wME_{wl}", f"wMSE_{wl}") if c in err]
    return UNIFORM + w


def rho(x, y):
    return spearmanr(x, y).statistic


def boot_ci(x, y):
    n = len(x)
    vals = []
    for _ in range(BOOT):
        i = RNG.integers(0, n, n)
        r = rho(x[i], y[i])
        if np.isfinite(r):
            vals.append(r)
    return np.percentile(vals, [2.5, 97.5])


def correlation_table(err, q, fam):
    rows = []
    for target in q.columns:
        y = q[target].to_numpy()
        ok = np.isfinite(y)
        for m in metrics_for(target, err):
            x = err[m].to_numpy()
            lo, hi = boot_ci(x[ok], y[ok])
            lofo = [rho(x[ok & (fam != f).to_numpy()], y[ok & (fam != f).to_numpy()])
                    for f in sorted(fam.unique())]
            rows.append({"target": target, "metric": m, "n": int(ok.sum()),
                         "spearman": rho(x[ok], y[ok]), "ci_lo": lo, "ci_hi": hi,
                         "kendall": kendalltau(x[ok], y[ok]).statistic,
                         "lofo_min": np.nanmin(lofo), "lofo_max": np.nanmax(lofo)})
    df = pd.DataFrame(rows)
    df["rank_in_target"] = df.groupby("target")["spearman"].rank(ascending=False).astype(int)
    return df


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing the rank-linear effect of z."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    def resid(a):
        b = np.polyfit(rz, a, 1)
        return a - np.polyval(b, rz)
    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rather_test(err, q):
    rows = []
    med = err["MED"].to_numpy()
    pairs = [(i, j) for i, j in itertools.combinations(range(len(med)), 2)
             if med[i] > 0 and abs(med[i] - med[j]) <= 0.05 * max(med[i], med[j])]
    for target in q.columns:
        y = q[target].to_numpy()
        for m in ("EDmax", "EDmax_count", "EDmax_freq"):
            x = err[m].to_numpy()
            ok = np.isfinite(y)
            pr = partial_spearman(x[ok], y[ok], med[ok])
            # matched pairs: same MED (+-5 %), different x and different quality
            agree = total = 0
            for i, j in pairs:
                if x[i] == x[j] or y[i] == y[j] or not (np.isfinite(y[i]) and np.isfinite(y[j])):
                    continue
                total += 1
                agree += (x[i] < x[j]) == (y[i] < y[j])
            lo, hi = wilson(agree, total)
            rows.append({"target": target, "metric": m, "partial_spearman_given_MED": pr,
                         "matched_pairs": total, "pairs_agree": agree,
                         "agree_frac": agree / total if total else np.nan,
                         "agree_ci_lo": lo, "agree_ci_hi": hi})
    return pd.DataFrame(rows)


def main():
    err, q, fam = load()
    print(f"pool: {len(err)} unique designs; families: "
          + ", ".join(f"{k} {v}" for k, v in fam.value_counts().items()))
    corr = correlation_table(err, q, fam)
    corr.to_csv(RESULTS / "metric_correlation.csv", index=False)
    rt = rather_test(err, q)
    rt.to_csv(RESULTS / "rather_test.csv", index=False)
    pd.set_option("display.width", 160)
    best = corr.sort_values(["target", "spearman"], ascending=[True, False]).groupby("target").head(4)
    print(best[["target", "metric", "spearman", "ci_lo", "ci_hi", "lofo_min", "lofo_max"]]
          .round(3).to_string(index=False))
    print()
    print(corr[corr.metric.isin(["MED", "EDmax", "EDmax_count", "EDmax_freq", "ER", "abs_ME"])]
          .pivot(index="metric", columns="target", values="spearman").round(3).to_string())
    print()
    print(rt.round(3).to_string(index=False))
    print(f"\nwrote results/study/metric_correlation.csv and results/study/rather_test.csv")


if __name__ == "__main__":
    main()
