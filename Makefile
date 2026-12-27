PYTHON    ?= python3
VERILATOR ?= verilator
YOSYS     ?= yosys

RTL_SRCS = rtl/mac_pe.sv rtl/axi4_lite_ctrl.sv rtl/gemm_engine.sv rtl/ai_accel_top.sv

.PHONY: all sim lint yosys clean

all: lint sim

sim:
	$(PYTHON) models/golden_gemm.py

lint:
	$(VERILATOR) --lint-only -Wall --top-module ai_accel_top $(RTL_SRCS)

yosys:
	mkdir -p reports
	$(YOSYS) -p "read_verilog -sv $(RTL_SRCS); synth -top ai_accel_top; stat" | tee reports/yosys_stat.rpt

clean:
	rm -rf results/*.vvp results/*.txt build_quartus_*
