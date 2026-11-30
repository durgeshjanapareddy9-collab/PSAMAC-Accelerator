# Phase 3: publication study (large design pool)

This folder holds the work needed before the project could be submitted to a
reviewed venue (see `docs/publication_assessment.md`, section 6). It does
**not** change any Milestone 2 file or result: everything it writes goes to
`results/study/`, `figures/study/` and `build/study/`.

## Why

The Milestone 2 metric analysis pooled 17 designs, 12 from one family. That
is too few for a rank correlation to support a claim. Reviewers will also ask
for the metrics and workloads that earlier metric studies used. This study:

1. **Grows the pool** to 632 designs (527 distinct functions) in seven
   families, all 8x8 unsigned, all with RTL:
   - our column truncation;
   - truncation + bias constant;
   - a BAM-style row/column mask;
   - row perforation;
   - operand truncation;
   - all 500 approximate EvoApprox8b multipliers;
   - all 36 EvoApproxLib Lite 8x8 unsigned multipliers.
2. **Verifies every design** on all 65,536 input pairs. The RTL is compared
   with the LUT, and the EvoApprox LUTs are compared with the MAE/WCE values
   the library publishes.
3. **Adds metrics:** ME (bias), VarE, RMSE and WCRE, plus workload-weighted
   wMED, wME and wMSE (the WMED idea of Vasicek et al. 2019).
4. **Adds workloads:**
   - smoothing, sharpening and Sobel edge detection on 11 images;
   - Rather et al.'s denoise case;
   - MNIST LeNet int8.
5. **Tests Rather et al.'s claim three ways:**
   - rank correlation with bootstrap CIs and leave-one-family-out;
   - partial correlation of EDmax and its frequency given MED;
   - matched pairs with equal MED.
6. **Re-synthesizes every design on sky130** and compares the area and delay
   rankings with the published 45 nm numbers (portability).

## Run

From the repository root, with the main Makefile's tools and venv:

```
make -f study/Makefile all JOBS=14
```

`all` runs: pool, verify, apps (images + MNIST), cifar (ResNet-8, trains once),
cifar_offset, metrics, analysis, ppa, power (+ ss/ff corners), iso (iso-delay synthesis),
portability and figures. Each step re-runs only when its inputs change.

| step | script | output |
|---|---|---|
| fetch | `study/fetch_evoapprox.sh` | `build/evoapprox8b`, `build/evoapproxlib` (pinned commits) |
| pool | `study/pool.py` | `results/study/pool.csv`, LUTs in `build/study/lut/` |
| verify | `study/verify.py` | `results/study/verification.csv` |
| apps | `study/apps.py` | `results/study/image_quality.csv`, `cnn_accuracy.csv` |
| metrics | `study/metrics.py` | `results/study/error_metrics.csv` |
| analysis | `study/analysis.py` | `results/study/metric_correlation.csv`, `rather_test.csv` |
| cifar | `study/cifar.py` | `results/study/cifar_accuracy.csv`, `cifar_resnet8.pt` |
| cifar_offset | `study/cifar.py --encoding offset` | `results/study/cifar_offset_accuracy.csv` |
| cifar_full | `study/cifar.py --images 10000` for both encodings | `results/study/cifar_full_accuracy.csv`, `cifar_offset_full_accuracy.csv` |
| ppa | `study/ppa.py` | `results/study/ppa.csv` |
| power | `study/ppa.py --power --corners ...` | `results/study/ppa_power.csv` (power, ss/ff delay) |
| iso | `study/ppa.py --iso-ps 2500` | `results/study/ppa_iso2500.csv` |
| pnr | `study/pnr.py` + `study/pnr.tcl` | `results/study/pnr.csv`, routed netlists and SPEF in `build/study/pnr/` |
| glitch_power | `study/glitch.py` + `study/sdf.tcl` | `results/study/glitch_power.csv` |
| portability | `study/portability.py` | `results/study/portability*.csv` |
| figures | `study/figures.py` | `figures/study/*.png` |

Run the physical-design subset separately with OpenROAD available on `PATH`:

```
make -f study/Makefile pnr JOBS=4
```

`OPENROAD=/path/to/openroad` selects a different executable. The routed netlist
is simulated against the same image stimulus and LUT as the synthesized netlist.
OpenSTA estimates post-route power from that unit-delay activity and extracted
parasitics. The separate SDF power target uses Icarus 13 with `-ginterconnect`
and the same routed netlists, extracted capacitance, and 5,000 measured cycles.
Point `IVERILOG` and `VVP` to the Icarus 13 binaries when the system version is older.

```
make -f study/Makefile glitch_power JOBS=2 IVERILOG=/path/to/iverilog VVP=/path/to/vvp
```

The SDF flow uses typical delays, averages duplicate unconditional IOPATHs
for the same pin pair, and omits constant-driver interconnect that has settled
before recording. Setup and hold use the post-route STA results. The physical
flow omits the power grid and sign-off DRC/LVS.

Run `make -f study/Makefile cifar_full` to evaluate the original 215-design
subset with both encodings on all 10,000 images. Each design is checked against
its previous accuracy on the first 2,000 images. Interrupted runs resume from
the checkpoints in `build/study/cifar_full/`. `CIFAR_CUDA_JOBS=1` adds an
optional CUDA worker when CuPy and its CUDA runtime are available.

## Notes and caveats

- **EvoApprox8b netlists.** The plain `.v` files at the pinned commit are
  corrupted upstream: a text replacement was applied twice, producing
  undefined cells such as `NPDKGEPDKGENNAND2X1` in 408 of 500 files. We use the
  clean `_pdk45.v` netlists with behavioural cell models
  (`study/evo8b_cells.v`). Every resulting netlist is checked against the
  library's own C model on all pairs.
- **BAM-style is a mask on our Dadda tree.** It applies the same row and
  column break levels as Mahdiani et al. 2010, but it is not their carry-save
  array circuit.
- **Sharpening multiplies only in the smoothing step.** It is computed as
  `2*I - smooth(I)`; the `2*I` is a shift. The Sobel taps use
  sign-magnitude: `|w|` goes through the LUT and the sign is applied
  afterwards.
- **The MR images of Rather et al. are not public.** The Shepp-Logan
  phantom is a stand-in, not a replica of their data.
- **Absolute numbers are not compared across technologies.** Only
  rankings and relative savings are.
- **Corner timing is a corner analysis, not a re-synthesis.** The tt-mapped
  netlist is re-timed with the ss_100C_1v60 and ff_n40C_1v95 liberty files.
- **Iso-delay needed two workarounds.** Yosys 0.33 ignores `abc -D` when a
  liberty file is given, so `flow/synth.tcl` takes an optional `ABC_SCRIPT`
  (map -D, upsize, dnsize). ABC also cannot open a liberty path containing a
  space, so `study/ppa.py` copies the synthesis liberty to a temp directory for
  this run. The default (Milestone 2) flow is unchanged.
- **CIFAR-10 comes from a converted copy.** It is read from
  `build/data/cifar10.npz`, converted once from the official parquet copy
  (huggingface.co/datasets/uoft-cs/cifar10) because the torchvision mirror was
  very slow. If the file is missing, torchvision downloads the dataset instead.
