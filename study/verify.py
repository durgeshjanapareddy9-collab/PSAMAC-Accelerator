"""Verify every pool design (Phase 3).

Two independent checks:
  1. RTL vs LUT: the design's Verilog (through its uniform wrapper) is
     simulated with Icarus on all 65,536 pairs and compared with its LUT
     (study/pool.py: formula for our families, the library's own C model for
     EvoApprox). A mismatch is fatal.
  2. LUT vs published numbers (EvoApprox only): our MAE and WCE, computed from
     the LUT, must equal the values printed in the library's file header.

Writes results/study/verification.csv.
Usage:  python -m study.verify [--jobs 14]
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from study import pool
from study.pool import BUILD, EXACT, REPO, RESULTS

DUMP = BUILD / "dump"


def simulate(d):
    DUMP.mkdir(parents=True, exist_ok=True)
    vvp, out = DUMP / f"{d.name}.vvp", DUMP / f"{d.name}.txt"
    cmd = ["iverilog", "-g2012", "-Wall", "-Wno-timescale", "-Wno-implicit",
           f"-DMUL={d.module}", f"-Ptb_pool_exhaustive.N={d.N}",
           f'-Ptb_pool_exhaustive.OUT="{out}"', "-o", str(vvp),
           "study/tb_pool_exhaustive.sv", *d.srcs]
    for c in (cmd, ["vvp", "-n", str(vvp)]):
        r = subprocess.run(c, cwd=REPO, capture_output=True, text=True)
        if r.returncode != 0:
            return d.name, None, f"{' '.join(c)}\n{r.stdout}{r.stderr}"
    got = np.loadtxt(out, dtype=np.int64)
    vvp.unlink()
    out.unlink()                                     # 65,536 lines each; the result is kept
    return d.name, got.reshape(256, 256), ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--only", help="comma-separated families; re-check just these and "
                   "update their rows in the existing CSV")
    args = p.parse_args()
    ds = pool.designs() + pool.seed_designs()
    pool.write_mask_wrappers(ds)
    pool.write_evo_wrappers(ds)
    if args.only:
        ds = [d for d in ds if d.family in args.only.split(",")]
    rows, fatal = [], 0
    with ThreadPoolExecutor(args.jobs) as ex:
        for name, got, err in ex.map(simulate, ds):
            d = next(x for x in ds if x.name == name)
            ref = pool.get_lut(name)
            row = {"design": name, "family": d.family}
            if got is None:
                print(f"{name}: SIMULATION ERROR\n{err}")
                fatal += 1
                row.update(rtl_mismatches=-1, rtl_pass=False)
            else:
                bad = int(np.count_nonzero(got != ref))
                row.update(rtl_mismatches=bad, rtl_pass=bad == 0)
                fatal += bad != 0
            if d.family in ("e8b", "evo"):
                err = np.abs(ref - EXACT)
                mae, wce = float(err.mean()), int(err.max())
                pub_mae, pub_wce = d.params.get("pub_mae"), d.params.get("pub_wce")
                row.update(mae=mae, pub_mae=pub_mae, wce=wce, pub_wce=pub_wce,
                           pub_match=(pub_wce is not None and wce == int(pub_wce)
                                      and abs(mae - pub_mae) <= 0.5 + 1e-6))   # Lite headers round MAE
            rows.append(row)
    df = pd.DataFrame(rows)
    if args.only and (RESULTS / "verification.csv").exists():
        old = pd.read_csv(RESULTS / "verification.csv")
        df = pd.concat([old[~old.design.isin(df.design)], df], ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "verification.csv", index=False)
    print(df.groupby("family").agg(designs=("design", "size"), rtl_pass=("rtl_pass", "sum")))
    evo = df[df.family.isin(["e8b", "evo"])]
    print(f"\nEvoApprox LUT vs published MAE/WCE: {int(evo.pub_match.sum())}/{len(evo)} match")
    bad = evo[~evo.pub_match.astype(bool)]
    if len(bad):
        print(bad[["design", "mae", "pub_mae", "wce", "pub_wce"]].head(20).to_string(index=False))
    print(f"RTL vs LUT: {int(df.rtl_pass.sum())}/{len(df)} PASS")
    print(f"wrote {(RESULTS / 'verification.csv').relative_to(REPO)}")
    sys.exit(1 if fatal else 0)


if __name__ == "__main__":
    main()
