"""Phase 3 design pool: every multiplier the publication study evaluates.

The Milestone 2 analysis had 17 designs, 12 of them from one family (our N
sweep), which is too few for rank correlations to mean much. This pool has
several hundred designs from seven families, all 8x8 unsigned, all with RTL,
all going through the same flow, metrics and workloads.

Families
  trunc    our column truncation, N = 1..12 (rtl/approx_mul.sv)
  comp     column truncation N plus the constant C = round(mean dropped value),
           which cancels the bias (the cheap correction reviewers expect)
  compz    the same, but zero-gated: C is added only when a != 0 and b != 0, so
           0 * x stays exactly 0
  bam      BAM-style mask on our Dadda tree: drop partial-product rows i < HBL
           and columns i + j < VBL (the two break levels of Mahdiani et al.
           2010). Their circuit is a carry-save array; ours keeps the Dadda tree,
           so this is the same *function family*, not their circuit.
  perf     partial-product perforation: drop one row, or two adjacent rows
  optr     operand truncation: drop the k lowest bits of both a and b
  e8b      EvoApprox8b (Mrazek et al., DATE 2017): all 500 approximate 8x8
           unsigned multipliers (the 5 exact seed circuits are left out)
  evo      EvoApproxLib Lite (Mrazek et al., JETCAS 2020): all 36 8x8 unsigned
           multipliers (includes the four Milestone 2 baselines)
  comp, bam, perf and optr use rtl/approx_mul_mask.sv (same Dadda tree).

Designs whose LUT is identical to an earlier design (or to the exact product)
are marked `duplicate_of` and left out of the statistics, so no function is
counted twice.

LUTs are cached in build/study/lut/<name>.npy; the pool table (one row per
design, with the published 45 nm / 180 nm numbers for EvoApprox designs) is
written to results/study/pool.csv.

Usage:  python -m study.pool          (via `make -f study/Makefile pool`)
"""

import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from model.approx_mul import exact_lut, lut as trunc_lut   # noqa: E402

BUILD = REPO / "build" / "study"
LUT_DIR = BUILD / "lut"
WRAP_DIR = BUILD / "rtl"
RESULTS = REPO / "results" / "study"
E8B_DIR = REPO / "build" / "evoapprox8b" / "multipliers_8"
LITE_DIR = REPO / "build" / "evoapproxlib" / "multiplers" / "8x8_unsigned"
MUL_SRCS = ["rtl/full_adder.sv", "rtl/half_adder.sv", "rtl/dadda8_reduce.sv"]
EXACT = exact_lut()
W = 2 ** np.add.outer(np.arange(8), np.arange(8))          # W[i, j] = 2^(i+j)


@dataclass
class PoolDesign:
    name: str
    family: str
    label: str
    module: str                     # RTL module with ports a, b -> p and parameter N
    N: int = 0
    srcs: list = field(default_factory=list)
    defines: list = field(default_factory=list)
    params: dict = field(default_factory=dict)   # family parameters (for the CSV)
    keep: np.ndarray | None = None  # 8x8 mask keep[i, j] (mask families)
    C: int = 0                      # constant correction (comp family)
    ZG: int = 0                     # 1 = constant only when both operands are non-zero


# ---- Mask families ---------------------------------------------------------------------

def mask_lut(keep, c=0, zg=0):
    """LUT of the mask multiplier: sum of kept a_j*b_i*2^(i+j), plus C (not added
    when zg and a or b is 0), mod 2^16."""
    a = np.arange(256)
    abits = (a[:, None] >> np.arange(8)) & 1               # abits[a, j]
    # value[a, b] = sum_{i,j} keep[i,j] * W[i,j] * a_j * b_i
    m = (keep * W).astype(np.int64)                         # m[i, j]
    table = abits @ m.T @ abits.T                           # [a, j] x [j, i] x [i, b]
    corr = np.full((256, 256), c, dtype=np.int64)
    if zg:
        corr[0, :] = 0
        corr[:, 0] = 0
    return (table + corr) % 65536


def keep_word(keep):
    """64-bit KEEP parameter: bit i*8+j = keep[i, j]."""
    return sum(1 << (i * 8 + j) for i in range(8) for j in range(8) if keep[i, j])


def _mask_designs():
    ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    ds = []

    def add(name, family, label, keep, c=0, zg=0, **params):
        ds.append(PoolDesign(name, family, label, f"pm_{name}", 0,
                             MUL_SRCS + ["rtl/approx_mul_mask.sv",
                                         str((WRAP_DIR / f"pm_{name}.sv").relative_to(REPO))],
                             params=params, keep=keep.astype(np.int64), C=int(c), ZG=zg))

    for n in range(1, 13):
        keep = ii + jj >= n
        mean_dropped = float(((~keep) * W).sum()) / 4      # E[a_j b_i] = 1/4 for uniform inputs
        add(f"comp_N{n}", "comp", f"Trunc N={n} + {int(round(mean_dropped))}",
            keep, round(mean_dropped), N=n, C=int(round(mean_dropped)))
    for n in range(1, 13):
        keep = ii + jj >= n
        c = int(round(float(((~keep) * W).sum()) / 4))
        add(f"compz_N{n}", "compz", f"Trunc N={n} + {c} (zero-gated)", keep, c, 1, N=n, C=c)
    for h in range(1, 5):
        for v in range(0, 13):
            add(f"bam_h{h}_v{v}", "bam", f"BAM-style HBL={h} VBL={v}",
                (ii >= h) & (ii + jj >= v), HBL=h, VBL=v)
    for k in range(8):
        add(f"perf_r{k}", "perf", f"Perforate row {k}", ii != k, rows=str(k))
    for k in range(7):
        add(f"perf_r{k}{k + 1}", "perf", f"Perforate rows {k},{k + 1}",
            (ii != k) & (ii != k + 1), rows=f"{k}{k + 1}")
    for k in range(1, 6):
        add(f"optr_k{k}", "optr", f"Operand trunc k={k}", (ii >= k) & (jj >= k), k=k)
    return ds


def write_mask_wrappers(ds):
    """One tiny wrapper per mask design, with the uniform interface (a, b, p, N)."""
    WRAP_DIR.mkdir(parents=True, exist_ok=True)
    for d in ds:
        if d.keep is None:
            continue
        text = (f"// GENERATED by study/pool.py -- {d.label}\n"
                f"module {d.module} #(parameter int N = 0) "
                f"(input logic [7:0] a, b, output logic [15:0] p);\n"
                f"    approx_mul_mask #(.KEEP(64'h{keep_word(d.keep):016X}), "
                f".C(16'd{d.C}), .ZG(1'b{d.ZG})) u (.a(a), .b(b), .p(p));\n"
                f"endmodule\n")
        path = WRAP_DIR / f"{d.module}.sv"
        if not path.exists() or path.read_text() != text:
            path.write_text(text)


# ---- EvoApprox families ------------------------------------------------------------------

def _header(path):
    """Published characteristics from an EvoApprox file header ('// Key = value')."""
    out = {}
    for line in path.read_text().splitlines()[:40]:
        m = re.match(r"^\s*(?://|///)\s*([A-Za-z0-9_%() ]+?)\s*=\s*([-0-9.]+)", line)
        if m:
            key = re.sub(r"[^A-Za-z0-9]+", "_", m.group(1)).strip("_").lower()
            out[key] = float(m.group(2))
    return out


def _evo_designs():
    ds = []
    if not E8B_DIR.exists() or not LITE_DIR.exists():
        sys.exit("ERROR: EvoApprox libraries missing -- run: bash study/fetch_evoapprox.sh")
    # The plain .v files are corrupted upstream; use the clean _pdk45.v netlists
    # with our behavioural cell models (see study/evo8b_cells.v).
    for v in sorted((E8B_DIR / "source_v").glob("mul8_[0-9][0-9][0-9]_pdk45.v")):
        cid = v.stem.removeprefix("mul8_").removesuffix("_pdk45")
        name = f"e8b_{cid}"
        h = _header(v)
        ds.append(PoolDesign(name, "e8b", f"EvoApprox8b mul8_{cid}", f"w_{name}", 0,
                             [str(v.relative_to(REPO)), "study/evo8b_cells.v",
                              str((WRAP_DIR / f"w_{name}.sv").relative_to(REPO))],
                             params={"pub45_area_um2": h.get("area_45"),
                                     "pub45_delay_ns": h.get("delay_45"),
                                     "pub45_power_uW": h.get("power_45"),
                                     "pub180_area": h.get("area_180"),
                                     "pub180_delay_ns": h.get("delay_180"),
                                     "pub180_power_uW": h.get("power_180"),
                                     "pub_wce": h.get("wce"), "pub_mae": h.get("mae")}))
    seen = set()
    for v in sorted(LITE_DIR.glob("*/mul8u_*.v")):
        if v.stem.endswith("_pdk45") or v.stem in seen:
            continue
        seen.add(v.stem)
        cid = v.stem.removeprefix("mul8u_")
        name = f"evo_{cid}"
        h = _header(v)
        ds.append(PoolDesign(name, "evo", f"EvoApproxLib mul8u_{cid}", f"w_{name}", 0,
                             [str(v.relative_to(REPO)),
                              str((WRAP_DIR / f"w_{name}.sv").relative_to(REPO))],
                             params={"pub45_area_um2": h.get("pdk45_area"),
                                     "pub45_delay_ns": h.get("pdk45_delay"),
                                     "pub45_power_uW": (h.get("pdk45_pwr") or np.nan) * 1000,
                                     "pub_wce": h.get("wce"), "pub_mae": h.get("mae")}))
    return ds


E8B_SEEDS = ["CarrySaveArrayMultiplier_Using_CarrySelectAdder",
             "CarrySaveArrayMultiplier_Using_RippleCarryAdder", "RippleCarryArrayMultiplier",
             "WallaceTreeMultiplier_Using_CarryLookaheadAdder",
             "WallaceTreeMultiplier_Using_CarrySelectAdder"]


def seed_designs():
    """EvoApprox8b's five EXACT seed circuits. Not part of the pool (they are exact);
    synthesized only as the library's own exact reference for the portability
    comparison, and verified against a * b (study/verify.py)."""
    ds = []
    for k, seed in enumerate(E8B_SEEDS):
        v = E8B_DIR / "source_v" / f"mul8_{seed}_pdk45.v"
        h = _header(v)
        name = f"e8bseed_{k}"
        ds.append(PoolDesign(name, "e8b_seed", f"EvoApprox8b exact seed {seed}", f"w_{name}", 0,
                             [str(v.relative_to(REPO)), "study/evo8b_cells.v",
                              str((WRAP_DIR / f"w_{name}.sv").relative_to(REPO))],
                             params={"pub45_area_um2": h.get("area_45"),
                                     "pub45_delay_ns": h.get("delay_45"),
                                     "pub45_power_uW": h.get("power_45"), "seed": seed}))
    return ds


def write_evo_wrappers(ds):
    WRAP_DIR.mkdir(parents=True, exist_ok=True)
    for d in ds:
        if d.family not in ("e8b", "evo", "e8b_seed"):
            continue
        inner = Path(d.srcs[0]).stem.removesuffix("_pdk45")
        text = (f"// GENERATED by study/pool.py -- {d.label} (circuit unchanged)\n"
                f"module {d.module} #(parameter int N = 0) "
                f"(input logic [7:0] a, b, output logic [15:0] p);\n"
                f"    {inner} u (.A(a), .B(b), .O(p));\n"
                f"endmodule\n")
        path = WRAP_DIR / f"{d.module}.sv"
        if not path.exists() or path.read_text() != text:
            path.write_text(text)


def _c_luts(ds, family):
    """Run every C model of a family on all 65,536 pairs in one program.

    EvoApprox8b:  uint16_t mul8_X(uint8_t a, uint8_t b)
    EvoApproxLib: uint64_t mul8u_X(const uint64_t B, const uint64_t A)
    We call each with (A = a, B = b) for the Verilog ports A, B; the exhaustive
    RTL check (study/verify.py) confirms the mapping for every design.
    """
    BUILD.mkdir(parents=True, exist_ok=True)
    src, exe, out = BUILD / f"{family}_luts.c", BUILD / f"{family}_luts", BUILD / f"{family}_luts.bin"
    lines = ["#include <stdio.h>", "#include <stdint.h>", "#include <stdlib.h>"]
    calls = []
    for d in ds:
        c = Path(d.srcs[0]).with_suffix(".c")
        if family == "e8b":                      # 8b keeps C and Verilog in separate folders
            c = c.parent.parent / "source_c" / c.name.replace("_pdk45", "")
        lines.append(f'#include "{REPO / c}"')
        fn = c.stem.removesuffix("_pdk45")
        calls.append(f"r = {fn}(a, b);" if family == "e8b" else f"r = {fn}(b, a);")
    lines.append("int main(void) { FILE *f = fopen(\"" + str(out) + "\", \"wb\"); uint16_t r;")
    for call in calls:
        lines.append("  for (unsigned a = 0; a < 256; a++) for (unsigned b = 0; b < 256; b++)"
                     f" {{ {call} fwrite(&r, 2, 1, f); }}")
    lines.append("  fclose(f); return 0; }")
    src.write_text("\n".join(lines) + "\n")
    subprocess.run(["gcc", "-O1", "-w", "-o", str(exe), str(src)], check=True)
    subprocess.run([str(exe)], check=True)
    data = np.fromfile(out, dtype=np.uint16).astype(np.int64).reshape(len(ds), 256, 256)
    return {d.name: data[k] for k, d in enumerate(ds)}


# ---- The pool ----------------------------------------------------------------------------

@cache
def designs():
    ds = [PoolDesign(f"trunc_N{n}", "trunc", f"Trunc N={n}", "approx_mul", n,
                     MUL_SRCS + ["rtl/approx_mul.sv"], params={"N": n}) for n in range(1, 13)]
    ds += _mask_designs()
    ds += _evo_designs()
    return ds


def by_name():
    return {d.name: d for d in designs()}


def build_luts():
    """Compute (or load) every LUT; returns {name: 256x256 int64}."""
    LUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = designs()
    luts = {}
    todo = {"e8b": [], "evo": []}
    for d in ds:
        path = LUT_DIR / f"{d.name}.npy"
        if path.exists():
            luts[d.name] = np.load(path)
        elif d.family == "trunc":
            luts[d.name] = trunc_lut(d.N)
        elif d.keep is not None:
            luts[d.name] = mask_lut(d.keep, d.C, d.ZG)
        else:
            todo[d.family].append(d)
    for fam, lst in todo.items():
        if lst:
            luts.update(_c_luts(lst, fam))
    for name, t in luts.items():
        path = LUT_DIR / f"{name}.npy"
        if not path.exists():
            np.save(path, t)
    return luts


@cache
def get_lut(name):
    if name.startswith("e8bseed_"):
        return EXACT
    path = LUT_DIR / f"{name}.npy"
    if not path.exists():
        build_luts()
    return np.load(path)


def lut_hash(t):
    return hashlib.sha1(np.ascontiguousarray(t, dtype=np.int64).tobytes()).hexdigest()


def pool_table(luts):
    """One row per design; duplicate_of names the first design with the same LUT."""
    first = {lut_hash(EXACT): "exact"}
    rows = []
    for d in designs():
        t = luts[d.name]
        h = lut_hash(t)
        dup = first.setdefault(h, d.name)
        # Overflow check for the constant-corrected designs: the true sum
        # (before the 16-bit wrap) must fit in 16 bits.
        overflow = False
        if d.keep is not None and d.C:
            overflow = bool((mask_lut(d.keep, 0) + d.C).max() > 65535)
        rows.append({"design": d.name, "family": d.family, "label": d.label,
                     "module": d.module, "N": d.N,
                     "duplicate_of": "" if dup == d.name else dup,
                     "overflow": overflow, "lut_sha1": h[:12], **d.params})
    return pd.DataFrame(rows)


def main():
    ds = designs()
    write_mask_wrappers(ds)
    write_evo_wrappers(ds)
    luts = build_luts()
    df = pool_table(luts)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "pool.csv", index=False)
    uniq = df[df.duplicate_of == ""]
    print(df.groupby("family").agg(designs=("design", "size"),
                                   unique=("duplicate_of", lambda s: int((s == "").sum()))))
    print(f"\n{len(df)} designs, {len(uniq)} unique approximate functions, "
          f"{int(df.overflow.sum())} with 16-bit overflow")
    print(f"wrote {(RESULTS / 'pool.csv').relative_to(REPO)}")


if __name__ == "__main__":
    main()
