# Quartus Prime Lite 18.1 Multi-Architecture Synthesis & Timing Comparison
# Synthesizes all 3 architectures of ai_accel_top (ARCH_MODE = 0, 1, 2) on EP4CE115F29C7
package require ::quartus::project
package require ::quartus::flow

set arch_list [list 0 1 2]
set names     [list "seq" "par" "pipe_par"]

file mkdir reports
set orig_dir [pwd]

for {set idx 0} {$idx < [llength $arch_list]} {incr idx} {
    set arch [lindex $arch_list $idx]
    set tag  [lindex $names $idx]
    set proj "ai_accel_${tag}"
    set bdir "build_quartus_${tag}"

    cd $orig_dir
    file mkdir $bdir
    cd $bdir

    if {[project_exists $proj]} {
        project_open -revision $proj $proj
    } else {
        project_new -revision $proj $proj
    }

    set_global_assignment -name FAMILY "Cyclone IV E"
    set_global_assignment -name DEVICE EP4CE115F29C7
    set_global_assignment -name TOP_LEVEL_ENTITY ai_accel_top
    set_global_assignment -name SYSTEMVERILOG_FILE ../rtl/mac_pe.sv
    set_global_assignment -name SYSTEMVERILOG_FILE ../rtl/axi4_lite_ctrl.sv
    set_global_assignment -name SYSTEMVERILOG_FILE ../rtl/gemm_engine.sv
    set_global_assignment -name SYSTEMVERILOG_FILE ../rtl/ai_accel_top.sv
    set_global_assignment -name SDC_FILE ../constraints/cyclone4e.sdc
    set_global_assignment -name NUM_PARALLEL_PROCESSORS ALL
    set_parameter -name MAX_DIM   16
    set_parameter -name ARCH_MODE $arch
    set_parameter -name PAR_N     8

    execute_module -tool map
    execute_module -tool fit
    execute_module -tool sta

    foreach ext [list "map.summary" "fit.summary" "sta.summary" "sta.rpt"] {
        if {[file exists "${proj}.${ext}"]} {
            file copy -force "${proj}.${ext}" "../reports/${proj}.${ext}"
        }
    }
    project_close
    puts "=== COMPLETED QUARTUS ARCH_MODE=$arch ($tag) ==="
}
cd $orig_dir
puts "ALL 3 AI ACCELERATOR ARCHITECTURES SYNTHESIZED & TIMED."
