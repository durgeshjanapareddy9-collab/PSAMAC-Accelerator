# flow/synth.tcl -- synthesize one design to sky130_fd_sc_hd standard cells.
#
# Run through Yosys in Tcl mode (normally via `make synth`):
#   TOP=mul_behav N=0 SRCS="rtl/mul_behav.sv" LIB=/path/to.lib OUT=results/synth \
#       yosys -c flow/synth.tcl
#
# Inputs (environment variables):
#   TOP   name of the top module
#   N     truncation depth passed to the top module's parameter N
#   SRCS  space-separated list of SystemVerilog files
#   LIB   liberty file (set in flow/config.mk)
#   OUT   output directory
#   DEFINES  (optional) Verilog macro defines, e.g. "-DMUL=mul_behav"
#   TAG      (optional) name for the output files (default <TOP>_N<N>)
#   ABC_SCRIPT (optional) ABC script for timing-driven mapping, used by the
#            Phase 3 iso-delay study (study/ppa.py --iso-ps). Not set by the
#            Milestone 2 flow, which keeps Yosys's default area-oriented mapping.
#
# Outputs:
#   $OUT/<TAG>_stat.txt     cell list, cell count and area (um^2)
#   $OUT/<TAG>_check.txt    structural checks on the final netlist
#   $OUT/<TAG>.v            gate-level netlist (used later by OpenSTA)
#
# (We use a .tcl script instead of a plain .ys script because .ys scripts
#  cannot take variables such as N or the liberty path.)

yosys -import

set top  $::env(TOP)
set n    $::env(N)
set lib  $::env(LIB)
set out  $::env(OUT)
set tag  [expr {[info exists ::env(TAG)] ? $::env(TAG) : "${top}_N${n}"}]
set defs [expr {[info exists ::env(DEFINES)] ? $::env(DEFINES) : ""}]
file mkdir $out

# 1. Read the RTL and pick the top module, setting its parameter N.
foreach f $::env(SRCS) { read_verilog -sv {*}$defs $f }
hierarchy -check -top $top -chparam N $n

# 2. Generic synthesis: turn the RTL into simple logic gates, flattened into
#    one module. Hardware whose inputs are constant 0 (the dropped partial
#    products) is removed here by constant propagation.
synth -flatten -top $top

# 3. Technology mapping: replace generic flip-flops and gates with real
#    sky130 cells from the liberty file.
dfflibmap -liberty $lib
if {[info exists ::env(ABC_SCRIPT)] && $::env(ABC_SCRIPT) ne ""} {
    abc -liberty $lib -script $::env(ABC_SCRIPT)
} else {
    abc -liberty $lib
}

# 4. Clean-up so the netlist is easy for OpenSTA to read:
#    constant 0/1 outputs are driven by a sky130 "tie" cell (conb_1),
#    and multi-bit internal wires are split into single bits (ports stay buses).
setundef -zero
hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
splitnets
opt_clean -purge

# 5. Reports and netlist.
tee -o $out/${tag}_stat.txt stat -liberty $lib
write_verilog -noattr -noexpr -nohex -nodec $out/${tag}.v

# 6. Structural check of the final netlist: wires nobody drives, wires with
#    more than one driver, and combinational loops. It ends with
#    "Found and reported N problems." (N should be 0).
#    `check` must know which sky130 cell pins are outputs (e.g. a flop's Q),
#    otherwise every output port driven by a flop looks undriven. read_liberty
#    -lib loads only the pin directions (empty "blackbox" cells); it comes
#    after the reports above so it cannot change them.
read_liberty -lib $lib
tee -o $out/${tag}_check.txt check
