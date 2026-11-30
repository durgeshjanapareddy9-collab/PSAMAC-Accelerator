# study/Makefile -- Phase 3 publication study (large design pool).
# Run from the repository root:   make -f study/Makefile all JOBS=14
# Uses the same tools, liberty file and Python venv as the main Makefile.
# File targets: a step re-runs only when its inputs (scripts or upstream
# results) change. `make -f study/Makefile clean` removes the study outputs.

include flow/config.mk
JOBS ?= 14
OPENROAD ?= openroad
CIFAR_JOBS ?= 6
CIFAR_CUDA_JOBS ?= 0
ISO_PS := 2500
SYNTH_LIB := build/sky130_fd_sc_hd_synth.lib
R := results/study
POOL_SRC := study/pool.py rtl/approx_mul_mask.sv study/evo8b_cells.v
FETCHED := build/evoapprox8b/LICENSE build/evoapproxlib/LICENSE.md

.PHONY: all fetch pool verify apps cifar cifar_offset cifar_full metrics analysis ppa portability power iso pnr glitch_power figures clean

all: analysis portability power iso figures

fetch: $(FETCHED)
$(FETCHED):
	bash study/fetch_evoapprox.sh

pool: $(R)/pool.csv
$(R)/pool.csv: $(POOL_SRC) | $(FETCHED)
	$(PYTHON) -m study.pool

verify: $(R)/verification.csv
$(R)/verification.csv: $(R)/pool.csv study/verify.py study/tb_pool_exhaustive.sv
	$(PYTHON) -m study.verify --jobs $(JOBS)

apps: $(R)/cnn_accuracy.csv
$(R)/cnn_accuracy.csv: $(R)/verification.csv study/apps.py eval/image_conv.py eval/cnn.py
	$(PYTHON) -m study.apps --jobs $(JOBS)

# CIFAR-10 ResNet-8 on a stratified subset of designs (trains once, ~25 min CPU;
# LUT inference ~1 h). Writes the cifar pair histogram used by study.metrics.
cifar: $(R)/cifar_accuracy.csv
$(R)/cifar_accuracy.csv: $(R)/verification.csv study/cifar.py
	$(PYTHON) -m study.cifar --jobs $(JOBS)

# The same network with weights encoded as unsigned w + 128 (tests whether the
# sign-magnitude MAC hides the multiplier's bias).
cifar_offset: $(R)/cifar_offset_accuracy.csv
$(R)/cifar_offset_accuracy.csv: $(R)/cifar_accuracy.csv study/cifar.py
	$(PYTHON) -m study.cifar --encoding offset --jobs $(JOBS)

cifar_full: $(R)/cifar_full_accuracy.csv $(R)/cifar_offset_full_accuracy.csv
$(R)/cifar_full_accuracy.csv: $(R)/cifar_accuracy.csv study/cifar.py study/cifar_cuda.py
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -u -m study.cifar --images 10000 \
	    --jobs $(CIFAR_JOBS) --cuda-jobs $(CIFAR_CUDA_JOBS) --verify-prefix "$<" \
	    --checkpoint build/study/cifar_full/signmag.json --out "$@"

$(R)/cifar_offset_full_accuracy.csv: $(R)/cifar_offset_accuracy.csv study/cifar.py study/cifar_cuda.py
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -u -m study.cifar --images 10000 --encoding offset \
	    --jobs $(CIFAR_JOBS) --cuda-jobs $(CIFAR_CUDA_JOBS) --verify-prefix "$<" \
	    --checkpoint build/study/cifar_full/offset.json --out "$@"

metrics: $(R)/error_metrics.csv
$(R)/error_metrics.csv: $(R)/cnn_accuracy.csv $(R)/cifar_accuracy.csv $(R)/cifar_offset_accuracy.csv study/metrics.py
	$(PYTHON) -m study.metrics

analysis: $(R)/rather_test.csv
$(R)/rather_test.csv: $(R)/error_metrics.csv study/analysis.py \
                    $(wildcard $(R)/cifar_full_accuracy.csv $(R)/cifar_offset_full_accuracy.csv)
	$(PYTHON) -m study.analysis

$(SYNTH_LIB):
	$(MAKE) $(SYNTH_LIB)

# Area and delay for every design (Yosys + OpenSTA), same flow as Milestone 2.
ppa: $(R)/ppa.csv
$(R)/ppa.csv: $(R)/verification.csv study/ppa.py flow/ppa.py flow/synth.tcl flow/sta.tcl | $(SYNTH_LIB)
	$(PYTHON) -m study.ppa --lib $(LIB) --synth-lib $(SYNTH_LIB) --yosys $(YOSYS) --sta $(STA) --jobs $(JOBS)

portability: $(R)/portability.csv
$(R)/portability.csv: $(R)/ppa.csv $(R)/ppa_power.csv $(R)/ppa_iso$(ISO_PS).csv $(R)/error_metrics.csv study/portability.py
	$(PYTHON) -m study.portability

# Area, delay at tt plus the same netlist timed at the ss and ff corners, and
# power with image stimulus (gate-level simulation, every output checked).
CORNERS := ss_100C_1v60,ff_n40C_1v95
power: $(R)/ppa_power.csv
$(R)/ppa_power.csv: $(R)/verification.csv study/ppa.py flow/power.py | $(SYNTH_LIB)
	$(PYTHON) -m study.ppa --lib $(LIB) --synth-lib $(SYNTH_LIB) --yosys $(YOSYS) --sta $(STA) \
	    --power --cell-models $(CELL_MODELS) --corners $(CORNERS) --jobs $(JOBS) --out $@

# Iso-delay: timing-driven synthesis of every design to the same 2.5 ns ABC target
# (exact Dadda then closes at 3.07 ns), with power; compares savings at equal speed.
iso: $(R)/ppa_iso$(ISO_PS).csv
$(R)/ppa_iso$(ISO_PS).csv: $(R)/verification.csv study/ppa.py flow/synth.tcl | $(SYNTH_LIB)
	$(PYTHON) -m study.ppa --lib $(LIB) --synth-lib $(SYNTH_LIB) --yosys $(YOSYS) --sta $(STA) \
	    --power --cell-models $(CELL_MODELS) --iso-ps $(ISO_PS) --jobs $(JOBS) --out $@

pnr: $(R)/pnr.csv
$(R)/pnr.csv: $(R)/pool.csv study/pnr.py study/pnr.tcl study/ppa.py \
              flow/synth.tcl flow/mul_wrap.sdc flow/power.tcl flow/power.py | $(SYNTH_LIB)
	$(PYTHON) -m study.pnr --openroad "$(OPENROAD)" --pdk "$(PDK_ROOT)/$(PDK)" \
	    --lib "$(LIB)" --synth-lib "$(SYNTH_LIB)" --yosys "$(YOSYS)" --sta "$(STA)" \
	    --cell-models "$(CELL_MODELS)" --jobs $(JOBS) --out "$@"

glitch_power: $(R)/glitch_power.csv
$(R)/glitch_power.csv: $(R)/pnr.csv study/glitch.py study/sdf.tcl tb/tb_power.sv flow/power.tcl
	$(PYTHON) -m study.glitch --lib "$(LIB)" --sta "$(STA)" --cell-models "$(CELL_MODELS)" \
	    --iverilog "$(IVERILOG)" --vvp "$(VVP)" --jobs $(JOBS) --out "$@"

figures: $(R)/rather_test.csv $(R)/portability.csv study/figures.py
	$(PYTHON) -m study.figures

clean:
	rm -rf $(R) figures/study build/study
