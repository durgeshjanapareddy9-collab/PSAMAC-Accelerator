"""Area, delay (and optionally power) for every pool design on sky130 (Phase 3).

Exactly the Milestone 2 flow -- flow/ppa.py (Yosys synth.tcl + OpenSTA
sta.tcl, mul_wrap with input/output flops, 10 ns clock, sky130_fd_sc_hd
tt 25C 1.80V) and flow/power.py (gate-level simulation with image stimulus,
OpenSTA report_power, every output checked against the design's LUT) -- only
pointed at the pool registry (study/pool.py) and at build/study/synth/, so the
Milestone 2 results/ are not touched.

Designs with an identical LUT are still synthesized: two different circuits
for the same function can differ in area (TruMD vs our N in Milestone 2).

Writes results/study/ppa.csv (one row per design).
Usage:  python -m study.ppa --lib <lib> --synth-lib <lib> --sta <sta> [--power
        --cell-models <dir>] [--jobs 14] [--only family,...]
"""

import argparse
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from study import pool
from study.pool import BUILD, REPO, RESULTS

sys.path.insert(0, str(REPO / "flow"))
import ppa as flow_ppa      # noqa: E402
import power as flow_power  # noqa: E402

SYNTH = BUILD / "synth"


def resolve(spec):
    if spec == "exact":       # the exact Dadda multiplier (our N = 0): the reference
        return {"tag": "wrap_exact", "design": "exact", "module": "approx_mul", "N": 0,
                "top": "mul_wrap", "srcs": pool.MUL_SRCS + ["rtl/approx_mul.sv", "rtl/mul_wrap.sv"],
                "defines": ["MUL=approx_mul"]}
    d = {x.name: x for x in pool.designs() + pool.seed_designs()}[spec]
    return {"tag": f"wrap_{d.name}", "design": d.name, "module": d.module, "N": d.N,
            "top": "mul_wrap", "srcs": d.srcs + ["rtl/mul_wrap.sv"],
            "defines": [f"MUL={d.module}"]}


def _patch(args=None):
    global SYNTH
    if args is not None and args.iso_ps:
        # Timing-driven mapping to a fixed delay target (ABC map -D, then gate
        # up/down-sizing). ABC cannot read a liberty path containing a space, so
        # the synthesis copy of the liberty file is placed in a temp directory.
        SYNTH = BUILD / f"synth_iso{args.iso_ps}"
        SYNTH.mkdir(parents=True, exist_ok=True)
        d = args.iso_ps
        os.environ["ABC_SCRIPT"] = (f"+strash;dch;map -D {d};topo;upsize -D {d};"
                                    f"dnsize -D {d};stime -p")
    flow_ppa.SYNTH_OUT = SYNTH
    flow_ppa.resolve = resolve
    flow_power.SYNTH_OUT = SYNTH
    flow_power.resolve = resolve
    flow_power.BUILD = BUILD / "power"
    flow_power.design_lut = lambda r: (pool.EXACT if r["design"] == "exact"
                                       else pool.get_lut(r["design"]))
    flow_power.stimulus.BUILD = BUILD / "power"


def one(job):
    name, args = job
    _patch(args)
    areas = flow_ppa.liberty_areas(args.lib)
    try:
        row = flow_ppa.ppa_one(name, args, areas)
    except SystemExit as e:
        # A degenerate design (e.g. EvoApproxLib mul8u_E9R, almost constant output)
        # can synthesize to tie cells only: no register-to-register path for
        # OpenSTA to time. Keep its area, leave the timing empty, record why.
        stat = SYNTH / f"wrap_{name}_stat.txt"
        if not stat.exists():
            raise
        counts, total = flow_ppa.parse_stat(stat)
        flops = sum(areas[c] * k for c, k in counts.items() if flow_ppa.is_flop(c))
        row = {"design": name, "module": resolve(name)["module"], "N": 0,
               "area_mul_um2": round(total - flops, 4),
               "cells_mul": sum(k for c, k in counts.items() if not flow_ppa.is_flop(c)),
               "area_wrap_um2": round(total, 4), "note": f"no timing: {str(e.code)[:120]}"}
    for corner in (args.corners or "").split(","):
        if not corner:
            continue
        # Same tt-mapped netlist, timed with another corner's liberty file
        # (a corner analysis of one netlist, not a re-synthesis per corner).
        lib = str(Path(args.lib).with_name(f"sky130_fd_sc_hd__{corner}.lib"))
        tag = f"wrap_{name}"
        out = flow_ppa.run([args.sta, "-no_init", "-no_splash", "-exit", "flow/sta.tcl"],
                           {"NETLIST": str(SYNTH / f"{tag}.v"), "LIB": lib,
                            "OUT": str(SYNTH / f"{tag}_{corner}"), "TOP": "mul_wrap"},
                           SYNTH / f"{tag}_{corner}_sta.log") if "note" not in row else ""
        m = re.search(r"^MIN_PERIOD_NS (-?[0-9.]+)$", out, re.M)
        row[f"min_period_ns_{corner}"] = float(m.group(1)) if m else None
    if args.power and "note" not in row:
        (BUILD / "power").mkdir(parents=True, exist_ok=True)
        pargs = SimpleNamespace(lib=args.lib, sta=args.sta, cell_models=args.cell_models,
                                iverilog="iverilog", vvp="vvp", stimulus="image",
                                clk_ns=10.0, cycles=5000, seed=1)
        pw = flow_power.power_one(name, pargs)
        row.update({f"power_image_{k}": pw[k] for k in
                    ("power_total_uW", "power_comb_uW", "power_seq_uW", "energy_pJ_per_op")})
    for f in SYNTH.glob(f"wrap_{name}.v"):
        f.unlink()                               # netlists are large; stats and reports are kept
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True)
    p.add_argument("--synth-lib", required=True)
    p.add_argument("--yosys", default="yosys")
    p.add_argument("--sta", required=True)
    p.add_argument("--power", action="store_true")
    p.add_argument("--corners", help="extra liberty corners to time the same netlist at, "
                   "e.g. ss_100C_1v60,ff_n40C_1v95")
    p.add_argument("--designs", help="comma-separated design names (overrides --only)")
    p.add_argument("--iso-ps", type=int, help="timing-driven synthesis to this delay "
                   "target in ps (iso-delay comparison); outputs to build/study/synth_iso<ps>")
    p.add_argument("--cell-models")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--only", help="comma-separated families")
    p.add_argument("--out", default=str(RESULTS / "ppa.csv"))
    p.add_argument("--merge", action="store_true",
                   help="update only the selected designs' rows in an existing --out CSV")
    args = p.parse_args()
    SYNTH.mkdir(parents=True, exist_ok=True)
    if args.iso_ps and " " in args.synth_lib + str(REPO):
        tmp = Path(tempfile.mkdtemp(prefix="axmac_lib_"))
        args.synth_lib = str(shutil.copy(REPO / args.synth_lib if not Path(args.synth_lib).is_absolute()
                                         else args.synth_lib, tmp / "synth.lib"))
    ds = pool.designs() + pool.seed_designs()
    pool.write_mask_wrappers(ds)
    pool.write_evo_wrappers(ds)
    if args.only:
        ds = [d for d in ds if d.family in args.only.split(",")]
    if args.designs:
        ds = [d for d in ds if d.name in args.designs.split(",")]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, [("exact", args)] + [(d.name, args) for d in ds]))
    tab = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)[["design", "family", "duplicate_of"]]
    tab = pd.concat([tab, pd.DataFrame([{"design": "exact", "family": "exact", "duplicate_of": ""}]
                                       + [{"design": d.name, "family": d.family, "duplicate_of": "exact"}
                                          for d in pool.seed_designs()])])
    df = pd.DataFrame(rows).merge(tab, on="design")
    if args.merge and Path(args.out).exists():
        old = pd.read_csv(args.out, keep_default_na=False)
        df = pd.concat([old[~old.design.isin(df.design)], df], ignore_index=True)
    df.to_csv(args.out, index=False)
    num = df[["family"]].assign(area_mul_um2=pd.to_numeric(df.area_mul_um2, errors="coerce"),
                                min_period_ns=pd.to_numeric(df.min_period_ns, errors="coerce"))
    print(num.groupby("family").median())
    print(f"wrote {Path(args.out).resolve().relative_to(REPO)} ({len(df)} designs)")


if __name__ == "__main__":
    main()
