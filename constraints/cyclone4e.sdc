# TimeQuest SDC Constraints — FPGA AI Hardware Accelerator (50 MHz target)
create_clock -name aclk -period 20.000 [get_ports {aclk}]
derive_clock_uncertainty
set_false_path -from [get_ports {aresetn}]
