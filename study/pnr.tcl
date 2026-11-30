# study/pnr.tcl -- place and route one mul_wrap netlist with OpenROAD (sky130_fd_sc_hd),
# then report area, post-route timing and power with extracted parasitics.
#
# Run by study/pnr.py:  openroad -exit -no_init study/pnr.tcl   with env:
#   NETLIST  Yosys gate-level netlist (study/ppa.py, same synthesis as the pool)
#   LIB      tt liberty file;  TLEF / LEF  sky130 tech and cell LEF;  RCX  OpenRCX rules
#   SDC      flow/mul_wrap.sdc
#   OUT      output prefix;  UTIL  core utilization in % (default 50)
#
# Steps (a minimal version of the OpenROAD/LibreLane flow):
#   floorplan -> tap cells -> I/O pins -> global placement -> repair_design ->
#   clock tree -> detailed placement -> global route -> detailed route ->
#   OpenRCX extraction -> STA with the extracted parasitics.
# No power grid is built: it does not change timing/power analysis here and keeps
# the run short. This is NOT a sign-off layout (no DRC/LVS); it gives post-route
# wire load for timing and power.

read_lef $::env(TLEF)
read_lef $::env(LEF)
read_liberty $::env(LIB)
read_verilog $::env(NETLIST)
link_design mul_wrap
read_sdc $::env(SDC)
set util [expr {[info exists ::env(UTIL)] ? $::env(UTIL) : 50}]

# Wire RC from the tech LEF for estimates during placement/CTS.
set_wire_rc -signal -layer met2
set_wire_rc -clock -layer met4

initialize_floorplan -utilization $util -aspect_ratio 1 -core_space 4 -site unithd
make_tracks
tapcell -distance 14 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 \
        -endcap_master sky130_fd_sc_hd__decap_3
place_pins -hor_layers met3 -ver_layers met2

global_placement -density [expr {$util / 100.0 + 0.1}]
estimate_parasitics -placement
repair_design
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 \
    -buf_list {sky130_fd_sc_hd__clkbuf_8 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_2}
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
# Repair input and register hold paths after CTS. Leave margin for routed RC.
repair_timing -hold -hold_margin 0.08
detailed_placement
check_placement

set_routing_layers -signal met1-met4 -clock met1-met4
global_route -allow_congestion
detailed_route -output_drc $::env(OUT).drc.rpt -verbose 0
extract_parasitics -ext_model_file $::env(RCX)
write_spef $::env(OUT).spef
read_spef $::env(OUT).spef
write_verilog -remove_cells {sky130_fd_sc_hd__tapvpwrvgnd_1 sky130_fd_sc_hd__decap_3} $::env(OUT).v

# Reports: "<KEY> <value>" lines are parsed by study/pnr.py.
set core [ord::get_core_area]
puts "CORE_AREA_UM2 [expr {([lindex $core 2]-[lindex $core 0])*([lindex $core 3]-[lindex $core 1])}]"
puts "CELL_AREA_UM2 [expr {[rsz::design_area] * 1e12}]"
puts "MIN_PERIOD_NS [expr {[sta::find_clk_min_period [get_clocks clk] 0] * 1e9}]"
puts "SETUP_SLACK_NS [worst_slack -max]"
puts "HOLD_SLACK_NS [worst_slack -min]"
report_checks -path_delay max -format full_clock_expanded -digits 3 > $::env(OUT).timing.txt
report_checks -path_delay min -format full_clock_expanded -digits 3 > $::env(OUT).hold.txt
puts "DRC_VIOLATIONS [detailed_route_num_drvs]"
