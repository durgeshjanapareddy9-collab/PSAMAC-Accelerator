# study/Makefile -- Phase 3 publication study (large design pool).
# Run from the repository root:   make -f study/Makefile all JOBS=14
# Uses the same tools, liberty file and Python venv as the main Makefile.
# File targets: a step re-runs only when its inputs (scripts or upstream
# results) change. `make -f study/Makefile clean` removes the study outputs.

include flow/config.mk
JOBS ?= 14
SYNTH_LIB := build/sky130_fd_sc_hd_synth.lib
R := results/study
POOL_SRC := study/pool.py rtl/approx_mul_mask.sv study/evo8b_cells.v
FETCHED := build/evoapprox8b/LICENSE build/evoapproxlib/LICENSE.md

.PHONY: all fetch pool verify apps metrics analysis ppa portability power figures clean

all: analysis portability figures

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

metrics: $(R)/error_metrics.csv
$(R)/error_metrics.csv: $(R)/cnn_accuracy.csv study/metrics.py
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
$(R)/portability.csv: $(R)/ppa.csv $(R)/error_metrics.csv study/portability.py
	$(PYTHON) -m study.portability

# Also power with image stimulus (gate-level simulation per design; slow).
power: $(R)/ppa_power.csv
$(R)/ppa_power.csv: $(R)/verification.csv study/ppa.py flow/power.py | $(SYNTH_LIB)
	$(PYTHON) -m study.ppa --lib $(LIB) --synth-lib $(SYNTH_LIB) --yosys $(YOSYS) --sta $(STA) \
	    --power --cell-models $(CELL_MODELS) --jobs $(JOBS) --out $@

figures: $(R)/rather_test.csv $(R)/portability.csv study/figures.py
	$(PYTHON) -m study.figures

clean:
	rm -rf $(R) figures/study build/study
