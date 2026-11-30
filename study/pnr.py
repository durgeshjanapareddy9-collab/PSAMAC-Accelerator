"""Place and route a subset of pool designs with OpenROAD; post-route timing and power.

Pre-layout numbers (study/ppa.py) have no wires. This step lays out a subset of
designs (study/pnr.tcl: floorplan, placement, clock tree, global + detailed
route, OpenRCX extraction) and re-measures:
  * cell area after placement repair and CTS (buffers added), core area;
  * minimum clock period with extracted parasitics and propagated clock;
  * estimated power from the routed netlist's unit-delay simulation and
    extracted capacitance, using the same image stimulus as the pre-layout
    simulation and checking every output against the LUT.
Then it checks whether the pre-layout rankings survive layout (Spearman rho).

Designs: exact, our truncation N = 2..10 (even), +C and zero-gated at N = 6,
one each of BAM-style / perforation / operand truncation, the four Milestone 2
EvoApproxLib baselines, and 9 EvoApprox8b designs spread over the MED range.

Writes results/study/pnr.csv and build/study/pnr/<design>.* (SPEF, DRC, timing).
Usage:  make -f study/Makefile pnr OPENROAD=/path/to/openroad JOBS=4
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from study import pool, ppa as sppa
from study.pool import BUILD, REPO, RESULTS

PNR = BUILD / "pnr"
PDK = Path.home() / ".volare" / "sky130A"


def subset():
    names = ["exact"] + [f"trunc_N{n}" for n in (2, 4, 6, 8, 10)] + \
            ["comp_N6", "compz_N6", "bam_h2_v6", "perf_r3", "optr_k2",
             "evo_1446", "evo_GS2", "evo_185Q", "evo_JQQ"]
    tab = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    e8b = tab[(tab.family == "e8b") & (tab.duplicate_of == "")].design
    med = pd.Series({name: np.abs(pool.get_lut(name) - pool.EXACT).mean() for name in e8b})
    med = med.sort_values()
    picks = [med.index[int(q * (len(med) - 1))] for q in np.linspace(0.05, 0.95, 9)]
    return names + picks


def one(job):
    name, args = job
    sppa._patch()
    from study.ppa import flow_ppa, flow_power
    PNR.mkdir(parents=True, exist_ok=True)
    areas = flow_ppa.liberty_areas(args.lib)
    pre = flow_ppa.ppa_one(name, args, areas)                    # synthesis + pre-layout STA
    r = sppa.resolve(name)
    netlist = sppa.SYNTH / f"{r['tag']}.v"
    (BUILD / "power").mkdir(parents=True, exist_ok=True)
    pargs = SimpleNamespace(lib=args.lib, sta=args.sta, cell_models=args.cell_models,
                            iverilog="iverilog", vvp="vvp", stimulus="image",
                            clk_ns=10.0, cycles=5000, seed=1)
    pw_pre = flow_power.power_one(name, pargs)  # checks outputs against the LUT and removes the VCD
    out = PNR / name
    env = {"NETLIST": str(netlist), "LIB": args.lib, "SDC": str(REPO / "flow/mul_wrap.sdc"),
           "TLEF": str(args.pdk / "libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef"),
           "LEF": str(args.pdk / "libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef"),
           "RCX": str(args.pdk / "libs.tech/openlane/rules.openrcx.sky130A.nom.spef_extractor"),
           "OUT": str(out.relative_to(REPO)), "UTIL": str(args.util)}
    # OpenROAD does not quote the script argument when constructing its Tcl command.
    # The shared runner already starts the process from the repository root.
    log = flow_ppa.run([args.openroad, "-exit", "-no_init", "-no_splash", "-threads", "1", "study/pnr.tcl"],
                       env, PNR / f"{name}.log")
    kv = dict(re.findall(r"^([A-Z0-9_]+) (-?[0-9.eE+-]+)$", log, re.M))
    post_netlist, spef = out.with_suffix(".v"), out.with_suffix(".spef")
    if not spef.is_file() or not spef.stat().st_size:
        raise RuntimeError(f"Missing extracted parasitics for {name}: {spef}")
    post = {**r, "tag": f"{r['tag']}_post"}
    vcd = BUILD / "power" / f"{post['tag']}_image.vcd"
    _, _, check = flow_power.simulate_mul(post, post_netlist, vcd, pargs)
    power_log = flow_ppa.run([args.sta, "-no_init", "-no_splash", "-exit", "flow/power.tcl"],
                            {"NETLIST": str(post_netlist), "LIB": args.lib, "VCD": str(vcd),
                             "POWER_SPEF": str(spef), "SCOPE": "tb_power/dut",
                             "CLK_NS": str(pargs.clk_ns), "OUT": str(out)},
                            out.with_suffix(".power.log"))
    activity = re.search(r"^vcd\s+(\d+)\s*\nunannotated\s+(\d+)", power_log, re.M)
    total = re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", power_log, re.M)
    if not activity or int(activity.group(1)) == 0 or not total:
        raise RuntimeError(f"Missing routed power or activity for {name}: {out}.power.log")
    vcd.unlink()
    return {"design": name, "family": "exact" if name == "exact" else pool.by_name()[name].family,
            "pre_area_um2": pre["area_wrap_um2"], "pre_period_ns": pre["min_period_ns"],
            "pre_power_uW": pw_pre["power_total_uW"],
            "post_cell_area_um2": float(kv["CELL_AREA_UM2"]), "core_area_um2": float(kv["CORE_AREA_UM2"]),
            "post_period_ns": float(kv["MIN_PERIOD_NS"]),
            "post_setup_slack_ns": float(kv["SETUP_SLACK_NS"]),
            "post_hold_slack_ns": float(kv["HOLD_SLACK_NS"]),
            "post_power_uW": round(float(total.group(1)) * 1e6, 3),
            "post_annotated_pins": int(activity.group(1)),
            "post_unannotated_pins": int(activity.group(2)), "post_gate_level_check": check,
            "drc_violations": int(kv["DRC_VIOLATIONS"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--openroad", default="openroad")
    p.add_argument("--lib", required=True)
    p.add_argument("--synth-lib", required=True)
    p.add_argument("--yosys", default="yosys")
    p.add_argument("--sta", required=True)
    p.add_argument("--cell-models", required=True)
    p.add_argument("--pdk", type=Path, default=PDK)
    p.add_argument("--util", type=int, default=50)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", type=Path, default=RESULTS / "pnr.csv")
    p.add_argument("--designs", help="comma-separated names instead of the default subset")
    args = p.parse_args()
    args.iso_ps = None
    ds = pool.designs()
    pool.write_mask_wrappers(ds)
    pool.write_evo_wrappers(ds)
    names = args.designs.split(",") if args.designs else subset()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, [(n, args) for n in names]))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    for a, b in (("pre_area_um2", "post_cell_area_um2"), ("pre_period_ns", "post_period_ns"),
                 ("pre_power_uW", "post_power_uW")):
        ok = df[a].notna() & df[b].notna()
        if ok.sum() > 1:
            print(f"rank {a} vs {b}: Spearman {spearmanr(df.loc[ok, a], df.loc[ok, b]).statistic:.3f} (n={ok.sum()})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
