# Export typical SDF from the routed Verilog, liberty and OpenRCX parasitics.
read_liberty $::env(LIB)
read_verilog $::env(NETLIST)
link_design mul_wrap
read_sdc flow/mul_wrap.sdc
read_spef $::env(SPEF)
set_propagated_clock [all_clocks]
write_sdf -include_typ -digits 6 -no_timestamp $::env(SDF)
