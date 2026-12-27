# FPGA AI Hardware Accelerator — Quantized INT8 Matrix Multiplication & ReLU

> **Flagship Portfolio Project** — A parameterized, AXI4-Lite & AXI4-Stream quantized neural network hardware accelerator (`C = ReLU(A × B)`, INT8 × INT8 → INT32) featuring three synthesizable microarchitectures (**Sequential**, **Parallel 8-PE**, and **Pipelined Parallel 8-PE**), verified bit-exact against a NumPy golden model and quantitatively benchmarked through Intel Quartus Prime 18.1 place-and-route and TimeQuest static timing analysis.

## Engineering Problem Solved
Edge AI inference workloads (CNNs via im2col/GEMM, Transformer linear layers, MLPs) are dominated by quantized INT8 matrix multiplication. Achieving high throughput per watt on FPGAs requires exploiting spatial parallelism across DSP blocks, pipelining the multiply-accumulate critical path to raise clock frequency (`Fmax`), fusing activation functions (`ReLU`) into writeback, and cleanly decoupling host control (`AXI4-Lite`) from high-throughput streaming data movement (`AXI4-Stream`).

## Key Features
- **Quantized INT8 Arithmetic with INT32 Accumulation (`rtl/mac_pe.sv`)**: Signed `INT8 × INT8 → INT16` hardware multipliers feeding 32-bit signed accumulators with 33-bit extended signed overflow detection and optional multiplier pipeline register (`PIPE_MUL`).
- **Three Selectable Hardware Microarchitectures (`ARCH_MODE = 0, 1, 2`)** behind an identical AXI wrapper:
  1. **`ARCH_MODE = 0` — Sequential Baseline (1 PE)**: `1 MAC/cycle` theoretical peak.
  2. **`ARCH_MODE = 1` — Parallel Vector PE Array (8 PEs)**: Broadcasts `A[i,k]` across 8 parallel PEs (`8 MACs/cycle` peak) with single-cycle parallel tile writeback and fused ReLU.
  3. **`ARCH_MODE = 2` — Pipelined Parallel PE Array (8 PEs)**: Adds a dedicated multiplier-to-accumulator pipeline register inside every PE, cutting the critical path and raising measured FPGA `Fmax` by **+21.6%** (`62.66 MHz → 76.19 MHz`).
- **Standard AMBA AXI Integration (`rtl/axi4_lite_ctrl.sv`, `rtl/ai_accel_top.sv`)**:
  - **AXI4-Lite Slave**: Runtime matrix dimensions `(M, K, N)` up to `16×16`, `start`, `relu_en`, synchronous `soft_rst`, `busy`/`done`/`ovf_flag`, hardware compute `CYCLE_CNT`, and `ARCH_INFO` register; handles decoupled `AWVALID`/`WVALID` arrival order.
  - **AXI4-Stream Slave & Master**: Streams INT8 matrices `A` and `B` in and INT32 matrix `C` out with full `TVALID`/`TREADY`/`TLAST` input stall and output backpressure support.
- **Automated NumPy Golden Verification (`models/golden_gemm.py`)**: Tests random matrices (`8×8`, `16×16`), all-zeros (`4×4`), non-square negative-heavy (`6×5×7`, ReLU off), INT8 boundary extremes (`-128/+127`), randomized AXI-Stream stalls/backpressure, mid-operation reset recovery, and INT32 signed overflow detection.

## System Architecture

```mermaid
flowchart LR
    HOST["Host CPU / DMA"] <-->|AXI4-Lite<br/>CTRL/DIMS/STATUS/CYCLES| AXIL["axi4_lite_ctrl"]
    IN["AXI4-Stream In<br/>(INT8 A, B)"] -->|TVALID/TREADY| LD["Stream Input Loader"]
    LD --> MEMA["Buffer A<br/>(M9K BRAM, 256x8b)"]
    LD --> MEMB["Buffer B<br/>(Banked 16x16x8b)"]

    subgraph ENG["gemm_engine (ARCH_MODE = 0 / 1 / 2)"]
        FSM["Tile Control FSM &<br/>Cycle Counter"]
        MEMA -->|Broadcast A[i,k]| PE["Parallel MAC PE Array<br/>(1 or 8x INT8xINT8->INT32<br/>+ Optional Mult Pipe Reg)"]
        MEMB -->|8 Parallel Lanes B[k,j..j+7]| PE
        PE -->|Fused ReLU +<br/>Single-Cycle Writeback| MEMC["Output Buffer C<br/>(16x16x32b)"]
        FSM -.-> PE
    end

    MEMC --> DR["Stream Output Drainer"] -->|AXI4-Stream Out<br/>(INT32 C, TLAST)| OUT["Downstream DMA"]
    AXIL -.-> FSM
```

## Module Hierarchy
```text
ai_accel_top
├── axi4_lite_ctrl       (AXI4-Lite slave control, dimensions, status & cycle counter)
└── gemm_engine          (2D scratchpads, tile FSM, ReLU writeback, overflow detector)
    └── mac_pe [0..N-1]  (Parameterized INT8xINT8->INT32 signed MAC, PIPE_MUL=0/1)
```

## Verification Methodology & Numerical Correctness
`models/golden_gemm.py` generates all test suites with NumPy (`np.int64` reference cast to `np.int32` + optional ReLU) and executes `testbench/tb_ai_accel.sv` across **all three architectures (`ARCH_MODE = 0, 1, 2`)** in Icarus Verilog (`-g2012 -Wall`):
- **Total Self-Checking Assertions:** **524 / 524 PASS per architecture (`1,572 / 1,572` total, 0 failures)**
- **Numerical Correctness:** **100% bit-exact** across `RAND_8x8_RELU`, `RAND_8x8_STALLS`, `ZEROS_4x4`, `NEG_NORELU_6x5x7`, `INT8_MINMAX_8x8`, `RAND_16x16_RELU`, `POST_RESET_CHECK`, and `INT32 OVF_CHECK`.

## Measured Architectural Comparison (Simulated Cycles × Intel Quartus Prime 18.1 STA)
Target FPGA: **Intel Cyclone IV E `EP4CE115F29C7`** (`50.0 MHz` constraint, `MAX_DIM = 16`, `PAR_N = 8`, `16×16×16` GEMM = `4,096` MACs = `8,192` INT8 OPs).

> We explicitly distinguish **Theoretical Peak** (MACs/cycle), **Simulated Performance** (RTL cycle counts including tile drain/writeback), and **Measured Post-P&R FPGA Performance** (TimeQuest Slow 1200mV 85C `Fmax` × simulated MACs/cycle). Physical board execution was NOT RUN (`NOT APPLICABLE`).

| Metric | 1. Sequential (`ARCH=0`) | 2. Parallel (`ARCH=1`) | 3. Pipelined Parallel (`ARCH=2`) |
|---|---|---|---|
| Processing Elements (Theoretical Peak) | 1 PE (`1.00 MAC/cyc`) | 8 PEs (`8.00 MAC/cyc`) | 8 Pipelined PEs (`8.00 MAC/cyc`) |
| **Simulated Cycles (`8×8×8`, 512 MACs)** | 576 (`0.89 MAC/cyc`) | **72** (`7.11 MAC/cyc`) | 80 (`6.40 MAC/cyc`) |
| **Simulated Cycles (`16×16×16`, 4,096 MACs)** | 4,352 (`0.94 MAC/cyc`) | **544** (`7.53 MAC/cyc`) | 576 (`7.11 MAC/cyc`) |
| Simulated Cycle Speedup (`16×16`) | 1.00× | **8.00×** | 7.56× |
| Logic Elements (Quartus Fit) | **12,943** (11%) | 17,889 (16%) | 18,153 (16%) |
| Dedicated Logic Registers | **10,511** (9%) | 10,739 (9%) | 10,756 (9%) |
| BRAM Memory Bits (`mem_a` M9K) | 2,048 (<1%) | 2,048 (<1%) | 2,048 (<1%) |
| Embedded 9-bit DSP Multipliers | **1** (<1%) | **8** (2%) | **8** (2%) |
| Worst Setup Slack (Slow 85C @ 50 MHz) | +3.663 ns (0 TNS) | +4.042 ns (0 TNS) | **+6.875 ns (0 TNS)** |
| **Restricted Fmax (Slow 1200mV 85C)** | 61.21 MHz | 62.66 MHz | **76.19 MHz (+21.6%)** |
| **Measured Throughput (`16×16` MMAC/s)** | 57.61 MMAC/s | 471.81 MMAC/s | **541.80 MMAC/s** |
| **Measured Throughput (`16×16` INT8 GOPS)** | 0.115 GOPS | 0.944 GOPS | **1.084 GOPS** |
| **Measured Wall-Clock Speedup (`16×16`)** | 1.00× | 8.19× | **9.40×** |

![AI Accelerator Benchmark Comparison](results/benchmark_comparison.png)

## Engineering Trade-Offs
- **Pipelining Latency vs. Clock Frequency**: Inserting a multiplier pipeline register in `ARCH_MODE = 2` costs `+32` drain cycles (`+5.9%`) on a `16×16` matrix and only `+264` LEs (`+1.5%`), yet raises post-P&R `Fmax` by **`+21.6%`** (`62.66 → 76.19 MHz`), yielding a net **`+14.8%` real wall-clock throughput gain** over unpipelined parallel (`1.084` vs `0.944 GOPS`) and **`9.40×` over baseline**.
- **Scratchpad Register vs. BRAM Trade-Off**: `mem_a` synthesized cleanly into an M9K BRAM (`2,048` bits), while `mem_b` and `mem_c` synthesized into distributed registers (`~10.5k` FFs) to support single-cycle 8-lane parallel reads and 256-bit parallel tile writebacks. Scaling to larger matrices (`≥64×64`) should bank `mem_b` and `mem_c` across `PAR_N` separate single-port BRAMs.

## Validation Status

| Check | Tool / Target | Status | Details |
|---|---|---|---|
| NumPy Co-Simulation (3 Archs) | Icarus Verilog (`-g2012 -Wall`) + NumPy | **PASS** | 1,572 / 1,572 bit-exact checks (524 per architecture) |
| RTL Lint (3 Archs) | Verilator (`--lint-only -Wall`) | **PASS** | 0 errors, 0 warnings across `ARCH_MODE = 0, 1, 2` |
| Open-Source Synthesis | Yosys (`synth`) | **PASS** | Clean synthesis of `ai_accel_top` |
| FPGA Synthesis & P&R (3 Archs) | Intel Quartus Prime Lite 18.1 (`EP4CE115F29C7`) | **PASS** | All 3 architectures mapped, placed & routed cleanly |
| Static Timing Analysis (3 Archs) | Quartus TimeQuest (Slow 1200mV 85C) | **PASS** | 61.21 MHz / 62.66 MHz / **76.19 MHz** (0 TNS) |
| Vivado Synthesis (Artix-7) | AMD Vivado (`scripts/synth_vivado.tcl`) | **NOT RUN** | Reproducible script provided; Vivado not installed on host |
| Physical Board Hardware | DE2-115 / Arty A7 | **NOT APPLICABLE** | No physical FPGA board connected |

## Reproduction Instructions
```bash
# Run Verilator lint + NumPy golden generator + 3-architecture RTL verification
make all

# Run Intel Quartus Prime 18.1 synthesis & TimeQuest STA for all 3 architectures
quartus_sh -t scripts/synth_quartus_all.tcl

# Regenerate combined benchmark comparison figure
python3 scripts/plot_benchmarks.py
```

## Known Limitations & Future Improvements
- **Limitations**: On-chip scratchpad dimensions are parameterized up to `MAX_DIM = 16` without external DDR tiling DMA; output results are INT32 (no integrated INT32→INT8 requantization scaling/shift stage yet).
- **Future Improvements**: Implement 8-bank M9K/BRAM partitioning for `mem_b` and `mem_c` to cut FF usage by >80%, add double-buffered ping-pong DMA tiling for arbitrary `N×N` layers, and add a fused requantization + bias-add epilogue.

## Skills Demonstrated
- AI hardware acceleration & output-stationary parallel PE array architecture
- Quantized INT8×INT8→INT32 arithmetic, signed overflow detection, and fused ReLU
- AMBA AXI4-Lite slave control plane & AXI4-Stream backpressure-safe data plane
- Python/NumPy golden reference modeling and automated multi-architecture benchmarking
- Hardware pipelining optimization with measured FPGA resource & TimeQuest Fmax trade-offs
