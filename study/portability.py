"""Do published PPA rankings survive a change of cell library and flow? (Phase 3)

EvoApprox8b and EvoApproxLib print, for every circuit, the area, delay and
power their authors measured with a commercial 45 nm flow (and, for 8b,
180 nm). We re-synthesized the same netlists on sky130 with the open flow
(study/ppa.py). This script compares the two:

  1. rank agreement (Spearman rho, Kendall tau) of area, delay and power
     between the published 45 nm numbers and our sky130 numbers, per library;
  2. relative saving vs the exact design: published (vs the library's own
     exact seed circuits) and ours (vs our exact Dadda, N = 0); how many
     designs that save area in 45 nm cost area on sky130 ("sign flips");
  3. Pareto fronts (MED vs area): which designs are Pareto-optimal in each
     technology, and the overlap of the two fronts (Jaccard index).

We do not compare absolute numbers across technologies (different process,
library, tools); only rankings and relative savings.

Writes results/study/portability.csv and results/study/portability_designs.csv.
Usage:  python -m study.portability     (after study.ppa)
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from study.pool import REPO, RESULTS

# EvoApprox8b's exact seed circuits (header values, 45 nm): area um^2, power uW.
# Their mean is the published "exact" reference for relative savings.
E8B_EXACT_SEEDS = ["CarrySaveArrayMultiplier_Using_CarrySelectAdder",
                   "CarrySaveArrayMultiplier_Using_RippleCarryAdder", "RippleCarryArrayMultiplier",
                   "WallaceTreeMultiplier_Using_CarryLookaheadAdder",
                   "WallaceTreeMultiplier_Using_CarrySelectAdder"]


def pareto(cost, err):
    """Indices of designs not dominated in (cost, err), both minimized."""
    order = np.lexsort((err, cost))
    front, best = [], np.inf
    for i in order:
        if err[i] < best:
            front.append(i)
            best = err[i]
    return set(front)


def near_front(cost, err, tol):
    """Designs within `tol` (fraction) of the cheapest design that is at least as accurate."""
    out = set()
    for i in range(len(cost)):
        best = cost[err <= err[i]].min()
        if cost[i] <= best * (1 + tol):
            out.add(i)
    return out


def main():
    from study.pool import E8B_DIR, _header
    # ppa_power.csv (make ... power) has the same area/delay plus power and corners
    src = RESULTS / ("ppa_power.csv" if (RESULTS / "ppa_power.csv").exists() else "ppa.csv")
    ppa = pd.read_csv(src, keep_default_na=False)
    pool = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    err = pd.read_csv(RESULTS / "error_metrics.csv")
    exact_area = float(ppa.loc[ppa.design == "exact", "area_mul_um2"].iloc[0])
    df = ppa.merge(pool.drop(columns=["family", "duplicate_of"]), on="design").merge(
        err[["design", "MED"]], on="design")
    seeds = [_header(E8B_DIR / "source_v" / f"mul8_{s}.v") for s in E8B_EXACT_SEEDS]
    for c in [c for c in ppa.columns if c.startswith(("area_mul", "min_period", "power_image"))]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        ppa[c] = pd.to_numeric(ppa[c], errors="coerce")
    # Each library is compared with ITS OWN exact circuits, in both technologies:
    #   8b:   mean of the five exact seed circuits (published 45 nm / our sky130)
    #   Lite: its exact mul8u_1JFF (published 45 nm / our sky130)
    sky_exact = {"e8b": float(ppa[ppa.family == "e8b_seed"].area_mul_um2.mean()),
                 "evo": float(ppa.loc[ppa.design == "evo_1JFF", "area_mul_um2"].iloc[0])}
    pub_exact = {"e8b": np.mean([h["area_45"] for h in seeds]),
                 # EvoApproxLib Lite ships one exact 8x8 circuit, mul8u_1JFF (WCE 0)
                 "evo": float(pool.loc[pool.design == "evo_1JFF", "pub45_area_um2"].iloc[0])}
    rows, per = [], []
    for fam in ("e8b", "evo"):
        d = df[df.family == fam].copy()
        d["pub45_area_um2"] = pd.to_numeric(d["pub45_area_um2"], errors="coerce")
        d["pub45_delay_ns"] = pd.to_numeric(d["pub45_delay_ns"], errors="coerce")
        d["pub45_power_uW"] = pd.to_numeric(d["pub45_power_uW"], errors="coerce")
        for ours, theirs in (("area_mul_um2", "pub45_area_um2"), ("min_period_ns", "pub45_delay_ns"),
                             ("power_image_power_total_uW", "pub45_power_uW")):
            if ours not in d or d[theirs].isna().all():
                continue
            ok = d[ours].notna() & d[theirs].notna()
            x, y = pd.to_numeric(d.loc[ok, ours]), d.loc[ok, theirs]
            rows.append({"library": fam, "quantity": {"area_mul_um2": "area", "min_period_ns": "delay"}
                         .get(ours, "power"),
                         "n": int(ok.sum()), "spearman": spearmanr(x, y).statistic,
                         "kendall": kendalltau(x, y).statistic})
        d["sky130_area_saving_pct"] = (1 - d["area_mul_um2"] / sky_exact[fam]) * 100
        d["sky130_saving_vs_our_dadda_pct"] = (1 - d["area_mul_um2"] / exact_area) * 100
        if fam in pub_exact:
            d["pub45_area_saving_pct"] = (1 - d["pub45_area_um2"] / pub_exact[fam]) * 100
            flips = d[(d.pub45_area_saving_pct > 0) & (d.sky130_area_saving_pct < 0)]
            rows.append({"library": fam, "quantity": "area sign flips (saves in 45nm, costs on sky130)",
                         "n": len(d), "count": len(flips)})
        uniq = d[d.duplicate_of == ""]
        u = uniq.dropna(subset=["pub45_area_um2"])
        f45 = pareto(u.pub45_area_um2.to_numpy(), u.MED.to_numpy())
        f130 = pareto(u.area_mul_um2.to_numpy(float), u.MED.to_numpy())
        names = u.design.to_numpy()
        both = f45 & f130
        rows.append({"library": fam, "quantity": "Pareto front (MED vs area) overlap",
                     "n": len(u), "front_45nm": len(f45), "front_sky130": len(f130),
                     "both": len(both), "jaccard": len(both) / len(f45 | f130)})
        for tol in (0.02, 0.05):
            n45 = near_front(u.pub45_area_um2.to_numpy(), u.MED.to_numpy(), tol)
            n130 = near_front(u.area_mul_um2.to_numpy(float), u.MED.to_numpy(), tol)
            rows.append({"library": fam, "quantity": f"near-Pareto (within {tol:.0%} area) overlap",
                         "n": len(u), "front_45nm": len(n45), "front_sky130": len(n130),
                         "both": len(n45 & n130), "jaccard": len(n45 & n130) / len(n45 | n130)})
        # Null model: how much would the exact front reshuffle from scatter alone?
        # Fit log(sky130) = a + b log(45 nm); perturb the 45 nm areas with
        # log-normal noise of the residual size; Jaccard of the perturbed front
        # vs the original 45 nm front (200 draws, fixed seed).
        pos = (u.pub45_area_um2.to_numpy() > 0) & (u.area_mul_um2.to_numpy(float) > 0)
        lx, ly = np.log(u.pub45_area_um2.to_numpy()[pos]), np.log(u.area_mul_um2.to_numpy(float)[pos])
        b, a = np.polyfit(lx, ly, 1)                 # fit on designs with non-zero area
        sigma = float(np.std(ly - (a + b * lx)))
        lx = np.log(np.maximum(u.pub45_area_um2.to_numpy(), 1e-3))
        rng = np.random.default_rng(0)
        js = []
        for _ in range(200):
            fz = pareto(np.exp(lx + rng.normal(0, sigma, len(lx))), u.MED.to_numpy())
            js.append(len(fz & f45) / len(fz | f45))
        rows.append({"library": fam, "quantity": "null: front Jaccard from scatter alone",
                     "n": len(u), "residual_sigma_log": sigma,
                     "jaccard": float(np.mean(js)), "jaccard_p05": float(np.percentile(js, 5)),
                     "jaccard_p95": float(np.percentile(js, 95))})
        d["pareto_45nm"] = d.design.isin(names[list(f45)])
        d["pareto_sky130"] = d.design.isin(names[list(f130)])
        per.append(d)
    # Corner robustness: does the delay ranking at tt hold at ss and ff (same netlist)?
    u = df[(df.duplicate_of == "") & df.min_period_ns.notna()]
    for corner in [c for c in df.columns if c.startswith("min_period_ns_")]:
        ok = u[corner].notna()
        rows.append({"library": "all pool", "quantity": f"delay rank tt vs {corner[14:]}",
                     "n": int(ok.sum()),
                     "spearman": spearmanr(u.loc[ok, "min_period_ns"], u.loc[ok, corner]).statistic,
                     "kendall": kendalltau(u.loc[ok, "min_period_ns"], u.loc[ok, corner]).statistic})
    # Iso-delay (study/ppa.py --iso-ps): every design mapped to the same ABC delay
    # target. Who reaches the exact design's period, and do the savings rankings hold?
    iso_path = sorted(RESULTS.glob("ppa_iso*.csv"))
    if iso_path:
        iso = pd.read_csv(iso_path[0], keep_default_na=False)
        for c in ("area_mul_um2", "min_period_ns", "power_image_power_total_uW"):
            iso[c] = pd.to_numeric(iso[c], errors="coerce")
            ppa[c] = pd.to_numeric(ppa[c], errors="coerce") if c in ppa else np.nan
        m = ppa.merge(iso, on="design", suffixes=("_def", "_iso"))
        ex = m[m.design == "exact"].iloc[0]
        uu = m[(m.duplicate_of_def == "") & (m.design != "exact")
               & ~m.family_def.isin(["e8b_seed"])].copy()
        uu["meets"] = uu.min_period_ns_iso <= ex.min_period_ns_iso + 1e-9
        rows.append({"library": "all pool", "quantity": f"iso-delay ({iso_path[0].stem}): exact "
                     f"{ex.area_mul_um2_def:.1f}->{ex.area_mul_um2_iso:.1f} um^2, "
                     f"{ex.min_period_ns_def:.3f}->{ex.min_period_ns_iso:.3f} ns; designs reaching it",
                     "n": len(uu), "count": int(uu.meets.sum())})
        for fam, g in uu.groupby("family_def"):
            rows.append({"library": fam, "quantity": "iso-delay: fraction reaching exact's period",
                         "n": len(g), "fraction": float(g.meets.mean()),
                         "median_area_change_pct": float(np.median(g.area_mul_um2_iso / g.area_mul_um2_def - 1) * 100)})
        for q, lab in (("area_mul_um2", "area"), ("power_image_power_total_uW", "power")):
            sd = 1 - uu[f"{q}_def"] / ex[f"{q}_def"]
            si = 1 - uu[f"{q}_iso"] / ex[f"{q}_iso"]
            ok = sd.notna() & si.notna()
            rows.append({"library": "all pool", "quantity": f"{lab} saving rank: default vs iso-delay",
                         "n": int(ok.sum()), "spearman": spearmanr(sd[ok], si[ok]).statistic})
        uu[["design", "family_def", "area_mul_um2_def", "area_mul_um2_iso", "min_period_ns_def",
            "min_period_ns_iso", "meets", "power_image_power_total_uW_def",
            "power_image_power_total_uW_iso"]].to_csv(RESULTS / "iso_designs.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "portability.csv", index=False)
    cols = ["design", "family", "MED", "area_mul_um2", "pub45_area_um2", "sky130_area_saving_pct",
            "sky130_saving_vs_our_dadda_pct",
            "pub45_area_saving_pct", "min_period_ns", "pub45_delay_ns", "pareto_45nm", "pareto_sky130"]
    pd.concat(per)[[c for c in cols if c in pd.concat(per)]].to_csv(
        RESULTS / "portability_designs.csv", index=False)
    pd.set_option("display.width", 160)
    print(out.round(3).to_string(index=False))
    print(f"\nexact Dadda (N=0) on sky130: {exact_area:.1f} um^2; "
          f"EvoApprox8b exact seeds, published 45 nm mean: {pub_exact['e8b']:.1f} um^2; "
          f"Lite exact mul8u_1JFF: {pub_exact['evo']:.1f} um^2\n"
          f"same exact circuits re-synthesized on sky130: 8b seeds {sky_exact['e8b']:.1f} um^2, "
          f"1JFF {sky_exact['evo']:.1f} um^2")
    print("wrote results/study/portability.csv and results/study/portability_designs.csv")


if __name__ == "__main__":
    main()
