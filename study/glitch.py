"""Estimate routed multiplier power from SDF-timed switching activity."""

import argparse
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from study import pool, ppa
from study.pool import BUILD, REPO, RESULTS


PNR = BUILD / "pnr"
OUT = BUILD / "glitch"
CYCLES = 5000
PERIOD_FS = 10_000_000
MODULE = re.compile(r"^module\s+(\w+)\s*\((?:(?!^endmodule).)*^endmodule", re.M | re.S)
IOPATH = re.compile(r"\s*\(IOPATH (\w+) (\w+) \(([^()]+)\)(?: \(([^()]+)\))?\)\s*")
INTERCONNECT = re.compile(r"\s*\(INTERCONNECT (\S+) (\S+) \(([^()]+)\)(?: \(([^()]+)\))?\)\s*")
OUTPUT_ALIAS = re.compile(r"^ *assign (p_out\[\d+\]) = (p_out\[\d+\]);\n", re.M)


def typical(delay):
    return float(delay.split(":")[1] if ":" in delay else delay)


def split_output_aliases(netlist, raw, tied):
    """Model each extracted branch when OpenROAD aliases a dynamic output port."""
    aliases = dict(OUTPUT_ALIAS.findall(netlist))
    branches = defaultdict(list)
    for line in raw.splitlines():
        match = INTERCONNECT.fullmatch(line)
        if match and match[1].split("/")[0] not in tied:
            branches[match[1]].append(match.groups()[1:])
    moved = set()
    for driver, sinks in branches.items():
        ports = {target for target, *_ in sinks}
        if not ports.intersection(aliases):
            continue
        instance, pin = driver.rsplit("/", 1)
        if any(not re.fullmatch(r"p_out\[\d+\]", target) for target in ports):
            raise ValueError(f"Unexpected internal fanout on aliased output {driver}")
        name = f"axmac_output_{instance}"
        pattern = rf"(sky130_fd_sc_hd__\w+\s+{re.escape(instance)}\s*\([^;]*?\.{pin}\()([^()]+)(\))"
        match = re.search(pattern, netlist)
        if not match or match[2].strip() not in ports:
            raise ValueError(f"Cannot identify the driver for aliased output {driver}")
        netlist = netlist[:match.start(2)] + name + netlist[match.end(2):]
        netlist = OUTPUT_ALIAS.sub(lambda m: "" if m[1] in ports else m[0], netlist)
        header = re.search(r"\bmodule mul_wrap\s*\([^;]*;\n", netlist)
        if not header:
            raise ValueError("Missing mul_wrap module declaration")
        cut = header.end()
        netlist = netlist[:cut] + f" wire {name};\n" + netlist[cut:]
        statements = []
        for target, rise, fall in sinks:
            statements.append(f" assign #({typical(rise):.6f}, {typical(fall or rise):.6f}) "
                              f"{target} = {name};\n")
            moved.add((driver, target))
        netlist = netlist.replace("endmodule", "".join(statements) + "endmodule", 1)
    return netlist, moved


def normalize_sdf(raw, netlist):
    """Use typical propagation delays and combine indistinguishable Liberty arcs.

    OpenSTA can emit duplicate unconditional IOPATHs for the same pin pair.
    Average their typical rise and fall delays before annotation so the result
    is independent of record order. Setup and hold closure is checked by STA.
    """
    lines, arcs, output_pins = [], defaultdict(set), set()
    tied = set(re.findall(r"^\s*sky130_fd_sc_hd__conb_\d+\s+(\S+)\s*\(", netlist, re.M))
    netlist, moved = split_output_aliases(netlist, raw, tied)
    duplicates = wire_paths = tied_paths = 0
    for cell in re.split(r"(?=^ \(CELL\s*$)", raw, flags=re.M):
        cell = re.sub(r"^  \(TIMINGCHECK\n.*?^  \)\n", "", cell, flags=re.M | re.S)
        kind = re.search(r'^  \(CELLTYPE "(\w+)"\)', cell, re.M)
        instance = re.search(r"^  \(INSTANCE ([^()]+)\)", cell, re.M)
        delays = defaultdict(list)
        start = None
        for line in cell.splitlines():
            meta = re.fullmatch(r" (\((?:VOLTAGE|TEMPERATURE) )(-?[\d.]+)::-?[\d.]+\)", line)
            if meta:
                line = f" {meta[1]}{meta[2]})"
            if "(INTERCONNECT " in line:
                _, driver, target, *_ = line.split()
                if driver.split("/")[0] in tied:
                    # Constant drivers have settled well before the VCD window.
                    # OpenROAD writes tied outputs as aliases without a VVP timing path.
                    tied_paths += 1
                    continue
                wire_paths += 1
                if (driver, target) in moved:
                    continue
            if "(COND " in line:
                raise ValueError(f"Unexpected conditional SDF arc: {line.strip()}")
            if "(IOPATH " not in line:
                lines.append(line)
                continue
            match = IOPATH.fullmatch(line)
            if match is None or kind is None or instance is None:
                raise ValueError(f"Unsupported SDF IOPATH: {line.strip()}")
            if start is None:
                start = len(lines)
            src, dst, rise, fall = match.groups()
            delays[src, dst].append([typical(rise), typical(fall or rise)])
            arcs[kind[1]].add((src, dst))
            if not instance[1].startswith("clk") and not any(
                    s in kind[1] for s in ("__df", "__clk", "__dlygate")):
                output_pins.add((instance[1], dst))
        if start is not None:
            entries = []
            for (src, dst), samples in delays.items():
                rise, fall = np.mean(samples, axis=0)
                entries.append(f"    (IOPATH {src} {dst} ({rise:.6f}) ({fall:.6f}))")
                duplicates += len(samples) - 1
            lines[start:start] = entries
    return ("\n".join(lines) + "\n", netlist, arcs, output_pins, duplicates,
            wire_paths, tied_paths, len(moved))


def timing_models(source, arcs, netlist):
    """Add matching specify paths to the PDK's preprocessed functional models."""
    models = {match[1]: match[0] for match in MODULE.finditer(source)}
    parts = ["`timescale 1ns/1fs\n"]
    cells = set(re.findall(r"^\s*(sky130_fd_sc_hd__\w+)\s+[^\n(]+\(", netlist, re.M))
    for name in sorted(cells):
        ports = arcs.get(name, ())
        paths = "".join(f"    ({src} => {dst}) = (0, 0);\n" for src, dst in sorted(ports))
        parts.append(models[name].removesuffix("endmodule") +
                     "specify\n" + paths + "endspecify\nendmodule\n")
    return "\n".join(parts)


def activity(vcd, pins):
    """Count combinational output transitions and repeated edges within a cycle."""
    scopes, identifiers = [], set()
    last, in_cycle = {}, defaultdict(int)
    time, cycle, edges, pulse_edges, delayed_edges = 0, 0, 0, 0, 0
    with vcd.open() as stream:
        tick = None
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "$scope":
                scopes.append(fields[2])
            elif fields[0] == "$timescale":
                tick = next(stream).strip() if len(fields) == 1 else fields[1]
            elif fields[0] == "$upscope":
                scopes.pop()
            elif fields[0] == "$var" and len(scopes) == 3 and (scopes[-1], fields[4]) in pins:
                identifiers.add(fields[3])
            elif fields[0] == "$enddefinitions":
                break
        if tick != "1fs":
            raise ValueError(f"Expected a 1 fs VCD timescale in {vcd}, got {tick!r}")
        for line in stream:
            if line.startswith("#"):
                time = int(line[1:])
                next_cycle = time // PERIOD_FS
                if next_cycle != cycle:
                    pulse_edges += sum(count - count % 2 for count in in_cycle.values())
                    in_cycle.clear()
                    cycle = next_cycle
            elif line[0] in "01" and (key := line[1:].strip()) in identifiers:
                val = line[0]
                if key in last and val != last[key]:
                    edges += 1
                    in_cycle[key] += 1
                    delayed_edges += time % (PERIOD_FS // 2) != 0
                last[key] = val
    pulse_edges += sum(count - count % 2 for count in in_cycle.values())
    return edges, pulse_edges, delayed_edges


def measure(design, args, models):
    work = OUT / design
    work.mkdir(parents=True, exist_ok=True)
    netlist, spef = PNR / f"{design}.v", PNR / f"{design}.spef"
    raw, sdf = work / "routed.raw.sdf", work / "routed.sdf"
    local = lambda path: str(path.relative_to(REPO))
    ppa.flow_ppa.run([args.sta, "-no_init", "-no_splash", "-exit", "study/sdf.tcl"],
                    {"LIB": args.lib, "NETLIST": local(netlist), "SPEF": local(spef),
                     "SDF": local(raw)}, work / "sdf.log")
    netlist_text = netlist.read_text()
    (normalized, netlist_text, arcs, pins, duplicates,
     wire_paths, tied_paths, moved) = normalize_sdf(raw.read_text(), netlist_text)
    sdf.write_text(normalized)
    cell_models, sim_netlist = work / "cells.v", work / "netlist.v"
    cell_models.write_text(timing_models(models, arcs, netlist_text))
    sim_netlist.write_text("`timescale 1ns/1fs\n" + netlist_text)

    vcd, dump, exe = work / "timed.vcd", work / "products.txt", work / "sim.vvp"
    stim = ppa.flow_power.stimulus.write_mul(args.cycles + 20, f"sdf_{design}")
    ppa.flow_ppa.run([args.iverilog, "-g2012", "-gspecify", "-ginterconnect", "-Ttyp",
                      "-DSDF_TIMING", "-s", "tb_power", f"-Ptb_power.CYCLES={args.cycles}",
                      f'-Ptb_power.VCD_FILE="{local(vcd)}"',
                      f'-Ptb_power.DUMP_FILE="{local(dump)}"',
                      f'-Ptb_power.STIM_FILE="{local(stim)}"',
                      f'-Ptb_power.SDF_FILE="{local(sdf)}"',
                      "-o", local(exe), "tb/tb_power.sv", local(sim_netlist),
                      str(args.cell_models / "primitives.v"), local(cell_models)],
                     {}, work / "iverilog.log")
    ppa.flow_ppa.run([args.vvp, "-n", local(exe), "+sdf_warn"], {}, work / "vvp.log")
    diagnostics = (work / "vvp.log").read_text()
    if re.search(r"SDF\s+(WARNING|ERROR)", diagnostics):
        raise RuntimeError(f"Rejected SDF records for {design}; see {work / 'vvp.log'}")

    data = np.loadtxt(dump, dtype=np.int64, ndmin=2)
    lut = pool.EXACT if design == "exact" else pool.get_lut(design)
    if len(data) != args.cycles + 8 or not np.array_equal(lut[data[:, 0], data[:, 1]], data[:, 2]):
        raise RuntimeError(f"Timed gate-level outputs for {design} disagree with the LUT")
    edges, pulse_edges, delayed_edges = activity(vcd, pins)
    if not delayed_edges:
        raise RuntimeError(f"No delayed combinational transitions for {design}")

    output = ppa.flow_ppa.run([args.sta, "-no_init", "-no_splash", "-exit", "flow/power.tcl"],
                             {"LIB": args.lib, "NETLIST": local(netlist), "POWER_SPEF": local(spef),
                              "VCD": local(vcd), "SCOPE": "tb_power/dut", "OUT": local(work / "timed")},
                             work / "power.log")
    annotated = re.search(r"^vcd\s+(\d+)\s*\nunannotated\s+0\s*$", output, re.M)
    total = re.search(r"^Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", output, re.M)
    if not annotated or not total:
        raise RuntimeError(f"Incomplete activity or power report for {design}")
    if not args.keep_vcd:
        vcd.unlink()
    return {"design": design, "cycles": args.cycles, "checked_outputs": len(data),
            "annotated_pins": int(annotated[1]), "interconnect_paths": wire_paths,
            "tied_interconnect_paths": tied_paths,
            "aliased_output_paths": moved,
            "combined_iopaths": duplicates, "comb_edges": edges, "pulse_edges": pulse_edges,
            "delayed_comb_edges": delayed_edges, "sdf_switching_uW": float(total[2]) * 1e6,
            "sdf_total_uW": float(total[4]) * 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sta", required=True)
    parser.add_argument("--lib", required=True)
    parser.add_argument("--cell-models", type=Path, required=True)
    parser.add_argument("--iverilog", default="iverilog")
    parser.add_argument("--vvp", default="vvp")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--designs", help="comma-separated subset of routed designs")
    parser.add_argument("--out", type=Path, default=RESULTS / "glitch_power.csv")
    parser.add_argument("--keep-vcd", action="store_true")
    args = parser.parse_args()
    routes = pd.read_csv(RESULTS / "pnr.csv")
    designs = args.designs.split(",") if args.designs else routes.design.tolist()
    ppa.flow_power.stimulus.BUILD = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    functional = OUT / "functional.v"
    ppa.flow_ppa.run([args.iverilog, "-E", "-g2012", "-DFUNCTIONAL", "-DUNIT_DELAY=",
                      "-o", str(functional), str(args.cell_models / "sky130_fd_sc_hd.v")],
                     {}, OUT / "preprocess.log")
    models = functional.read_text()
    with ThreadPoolExecutor(args.jobs) as executor:
        rows = list(executor.map(lambda name: measure(name, args, models), designs))
    table = pd.DataFrame(rows).merge(routes[["design", "post_power_uW"]], on="design", validate="1:1")
    if len(table) != len(designs):
        raise RuntimeError("Missing unit-delay comparison for a routed design")
    if args.cycles == CYCLES:
        table["power_change_pct"] = 100 * (table.sdf_total_uW / table.post_power_uW - 1)
    table.to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
