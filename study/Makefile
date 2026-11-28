# study/Makefile -- Phase 3 publication study (large design pool).
# Run from the repository root:   make -f study/Makefile all JOBS=14
# Uses the same tools, liberty file and Python venv as the main Makefile.
# File targets: a step re-runs only when its inputs (scripts or upstream
# results) change. `make -f study/Makefile clean` removes the study outputs.

include flow/config.mk
JOBS ?= 14
ISO_PS := 2500
SYNTH_LIB := build/sky130_fd_sc_hd_synth.lib
R := results/study
POOL_SRC := study/pool.py rtl/approx_mul_mask.sv study/evo8b_cells.v
FETCHED := build/evoapprox8b/LICENSE build/evoapproxlib/LICENSE.md

.PHONY: all fetch pool verify apps cifar metrics analysis ppa portability power iso figures clean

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

metrics: $(R)/error_metrics.csv
$(R)/error_metrics.csv: $(R)/cnn_accuracy.csv $(R)/cifar_accuracy.csv study/metrics.py
	$(PYTHON) -m study.metrics

analysis: $(R)/rather_test.csv
$(R)/rather_test.csv: $(R)/error_metrics.csv study/analysis.py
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

figures: $(R)/rather_test.csv $(R)/portability.csv study/figures.py
	$(PYTHON) -m study.figures

clean:
	rm -rf $(R) figures/study build/study
