# AMD Vivado Synthesis & Timing Script (Artix-7 Arty A7-35T)
# Usage: vivado -mode batch -source scripts/synth_vivado.tcl
set part "xc7a35ticsg324-1L"
file mkdir reports/vivado

foreach {arch tag} {0 seq 1 par 2 pipe_par} {
    read_verilog -sv rtl/mac_pe.sv rtl/axi4_lite_ctrl.sv rtl/gemm_engine.sv rtl/ai_accel_top.sv
    read_xdc constraints/arty_a7.xdc
    synth_design -top ai_accel_top -part $part -generic MAX_DIM=16 -generic ARCH_MODE=$arch -generic PAR_N=8
    report_utilization -file "reports/vivado/util_${tag}.rpt"
    report_timing_summary -file "reports/vivado/timing_${tag}.rpt"
    close_design
}
