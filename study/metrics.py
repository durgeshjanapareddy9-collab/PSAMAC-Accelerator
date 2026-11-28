"""Error metrics for every pool design (Phase 3).

Uniform-input metrics (all 65,536 pairs equally likely), error = approx - exact:
    ER, ME (bias), abs_ME, MED, NMED, MRED, MSE, RMSE,
    VarE   variance of the signed error (MSE = VarE + ME^2)
    EDmax, EDmax_count, EDmax_freq = EDmax * EDmax_count / 65,536
    WCRE   worst-case relative error (pairs with exact product 0 skipped)
The extra ones (VarE, RMSE, ME as a separate metric) follow the metric
studies of Ansari et al. 2020, Mo et al. 2024 and Liu et al. 2024.

Workload-weighted metrics: the same error averaged with the probability of
each (a, b) pair in a real workload instead of uniformly, i.e. the WMED idea
of Vasicek et al. 2019. study/apps.py writes the pair histograms; for each
workload w we add wMED_<w>, wME_<w> (signed, with the sign of the weight for
signed kernels / CNN weights) and wMSE_<w>.

Writes results/study/error_metrics.csv.
Usage:  python -m study.metrics       (after study.apps has written the histograms)
"""

import numpy as np
import pandas as pd

from study import pool
from study.pool import BUILD, EXACT, REPO, RESULTS

HIST_DIR = BUILD / "hist"
NZ = EXACT != 0


def uniform_metrics(t):
    e = (t - EXACT).astype(np.float64)
    ed = np.abs(e)
    edmax = ed.max()
    cnt = int(np.count_nonzero(ed == edmax)) if edmax > 0 else 0
    return {
        "ER": float(np.mean(e != 0)), "ME": e.mean(), "abs_ME": abs(e.mean()),
        "MED": ed.mean(), "NMED": ed.mean() / 65025, "MRED": float(np.mean(ed[NZ] / EXACT[NZ])),
        "MSE": float(np.mean(e ** 2)), "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "VarE": float(e.var()), "EDmax": int(edmax), "EDmax_count": cnt,
        "EDmax_freq": float(edmax * cnt / 65536), "WCRE": float((ed[NZ] / EXACT[NZ]).max()),
    }


def histograms():
    """{workload: (P_pos, P_neg)}: probability of each (a, |w|) pair, split by the
    sign of the weight (P_neg is zero for unsigned workloads). Sums to 1."""
    out = {}
    for f in sorted(HIST_DIR.glob("*.npz")):
        z = np.load(f)
        out[f.stem] = (z["pos"], z["neg"])
    return out


def weighted_metrics(t, hists):
    e = (t - EXACT).astype(np.float64)
    row = {}
    for w, (pos, neg) in hists.items():
        p = pos + neg
        row[f"wMED_{w}"] = float((p * np.abs(e)).sum())
        row[f"wME_{w}"] = float((pos * e).sum() - (neg * e).sum())   # signed product error
        row[f"wMSE_{w}"] = float((p * e ** 2).sum())
    return row


def main():
    hists = histograms()
    if not hists:
        print("note: no workload histograms yet (run study.apps); uniform metrics only")
    rows = []
    for d in pool.designs():
        t = pool.get_lut(d.name)
        rows.append({"design": d.name, "family": d.family,
                     **uniform_metrics(t), **weighted_metrics(t, hists)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "error_metrics.csv", index=False)
    print(df.groupby("family")[["MED", "EDmax", "ER"]].median())
    print(f"wrote {(RESULTS / 'error_metrics.csv').relative_to(REPO)} "
          f"({len(df)} designs, {len(hists)} workload histograms)")


if __name__ == "__main__":
    main()
