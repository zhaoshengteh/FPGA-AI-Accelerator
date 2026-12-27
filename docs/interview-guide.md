# Technical Interview Guide — FPGA AI Hardware Accelerator (INT8 GEMM + ReLU)

## 1. Why This Architecture Was Chosen (Flagship Design Narrative)
Quantized INT8 matrix multiplication (`C = ReLU(A × B)`) with INT32 accumulation is the foundational computational kernel of modern neural network inference (CNNs via im2col/GEMM, Transformer linear projections, MLP layers). This accelerator was designed to mirror real industrial AI hardware (Google TPU / Xilinx DPU / NVIDIA Tensor Core design principles) at an inspectable, verifiable RTL scale:
- **AXI4-Lite Control Plane (`axi4_lite_ctrl.sv`)**: Allows a host CPU (Zynq ARM / MicroBlaze / PCIe host) to configure arbitrary matrix dimensions `(M, K, N)`, toggle ReLU, issue soft resets, poll status/overflow flags, and read exact hardware compute cycle counts.
- **AXI4-Stream Data Plane (`ai_accel_top.sv`)**: Streams INT8 activations (`A`) and weights (`B`) into on-chip scratchpads and streams INT32 results (`C`) out with full `TVALID`/`TREADY`/`TLAST` stall and backpressure compliance.
- **Three Parameterized Compute Microarchitectures (`ARCH_MODE = 0, 1, 2`)** behind an identical AXI wrapper, enabling controlled, apples-to-apples benchmarking of **area vs. cycle latency vs. Fmax vs. effective MAC/s throughput**:
  1. `ARCH_MODE = 0` (**Sequential Baseline**): 1 MAC PE (`1 MAC/cycle` peak).
  2. `ARCH_MODE = 1` (**Parallel 1D PE Array**): 8 parallel MAC PEs (`8 MACs/cycle` peak) broadcasting `A[i, k]` across 8 columns of `B[k, j..j+7]`.
  3. `ARCH_MODE = 2` (**Pipelined Parallel PE Array**): 8 **2-stage pipelined MAC PEs** inserting a dedicated pipeline register between the `INT8 × INT8 -> INT16` hardware multiplier and the `INT32` accumulator to shorten the critical path and boost achievable clock frequency (`Fmax`).

## 2. How Each Major Module Works
- **`mac_pe.sv`**: Computes signed `a_in * b_in` (`INT8 × INT8 -> INT16`), optionally registers the product (`PIPE_MUL = 1`), and accumulates into a 32-bit signed register using a 33-bit extended sum (`sum_ext`) to detect signed INT32 overflow (`sum_ext[32] != sum_ext[31]`).
- **`gemm_engine.sv`**: Manages 2D banked scratchpads (`mem_a`, `mem_b`, `mem_c`) and a 5-state FSM (`ST_IDLE -> ST_COMPUTE -> ST_DRAIN -> ST_WRITE -> ST_DONE`). Using 2D `[row][col]` indexing eliminates address multipliers on the critical path and enables **single-cycle parallel tile writeback** of all `PAR_N` PEs with fused ReLU (`(lat_relu && pe_acc[lane][31]) ? 0 : pe_acc[lane]`).
- **`axi4_lite_ctrl.sv`**: Handles decoupled `AWVALID`/`WVALID` arrival order (an AXI4-Lite master is legally allowed to present `AW` before `W`, `W` before `AW`, or simultaneously!) via `aw_captured` and `w_captured` staging latches.

## 3. Engineering Decisions & Trade-Offs
| Decision | Chosen Implementation | Alternative | Trade-Off |
|---|---|---|---|
| Dataflow mapping | Output-stationary (`PAR_N` accumulators stay in PEs across `k = 0..K-1`) | Weight-stationary systolic array | Output-stationary minimizes 32-bit partial-sum memory traffic (writes each `C[i,j]` only once!), ideal when `K` is moderate. |
| Precision | INT8 inputs/weights → INT32 accumulator | FP16 / BF16 | INT8 cuts memory bandwidth 4× and multiplier area ~8× vs FP32 while preserving >99% Top-1 inference accuracy under post-training quantization. |
| Pipelined PE (`ARCH_MODE=2`) | 1 register stage between Mult and Acc (`+1` drain cycle per tile) | Unpipelined comb Mult+Acc (`ARCH_MODE=1`) | Costs 1 extra drain cycle per `K`-step tile (`576` vs `544` cycles on 16×16), but breaks the DSP-to-32-bit-carry-chain critical path to increase Fmax! |
| Soft reset handling | Synchronous `soft_rst` port into `gemm_engine` | Gating `aresetn && !ctrl_soft_rst` | Never gate an asynchronous reset with combinational/register logic—avoids reset glitches and STA recovery/removal violations. |

## 4. Verification Challenges & Bugs Fixed
1. **Gated Async Reset Catch**: Initially connected `.rst_n(aresetn && !ctrl_soft_rst)` to `gemm_engine`. Refactored to keep `aresetn` pure async and pass `ctrl_soft_rst` as a clean synchronous reset input.
2. **Yosys Signed Port AST Limitation**: Passing `$signed(s_axis_tdata)` inline in a port map triggered a Yosys internal assertion; declaring an explicit `wire signed [7:0] s_axis_tdata_s` resolved synthesis cleanly across Yosys, Verilator, Icarus Verilog, and Quartus.
3. **INT32 Overflow Verification**: Since `16 × (-128) × (-128) = 262,144` cannot overflow INT32 within `MAX_DIM=16`, `tb_ai_accel.sv` instantiates a dedicated unit check forcing `acc_out = 32'sh7FFF_F000` and feeding `(-128) × (-128)` to prove `ovf_out` triggers on exact signed 32-bit wraparound.

## 5. Technical Interview Questions & Detailed Answers

1. **Why accumulate INT8 × INT8 products in INT32 instead of INT16?**
   Each INT8×INT8 product can reach `(-128)×(-128) = +16,384` (requires 15 magnitude bits + sign = 16 bits). Summing even 2 such products (`32,768`) overflows signed INT16 (`max +32,767`). INT32 supports accumulating up to `2^31 / 16384 = 131,072` worst-case MACs without overflow—covering large CNN and Transformer inner dimensions `K`.

2. **Explain Output-Stationary vs. Weight-Stationary vs. Input-Stationary dataflows.**
   - *Output-stationary* (used here): Partial sums stay stationary in each PE's 32-bit register while `A` and `B` stream past; minimizes expensive 32-bit read-modify-write memory traffic.
   - *Weight-stationary* (e.g., TPU v1): Weights stay pinned inside PEs while activations stream horizontally and partial sums accumulate vertically; best when batch size is large so weights are heavily reused.
   - *Input-stationary*: Activations stay pinned while weights stream past; rarely preferred except when activation reuse greatly exceeds weight reuse.

3. **Why does AXI4-Lite require independent handling of `AWVALID` and `WVALID`?**
   The AMBA AXI4-Lite specification explicitly forbids a slave from waiting for `AWVALID` before asserting `WREADY` (or vice versa) in a way that creates combinational deadlock, and allows masters to assert `AW` and `W` on different cycles. `axi4_lite_ctrl.sv` latches whichever channel arrives first (`aw_captured`/`w_captured`) and fires the register write as soon as both are present.

4. **How do you distinguish theoretical peak throughput, simulated throughput, and measured FPGA throughput?**
   - *Theoretical peak*: `NUM_PE` MACs/cycle (e.g., `8` MACs/cycle = `16` OPs/cycle).
   - *Simulated effective MACs/cycle*: `M*K*N / measured_compute_cycles` (accounts for tile writeback/drain overhead, e.g. `7.53 MACs/cyc` for `PAR`, `7.11 MACs/cyc` for `PIPE_PAR` on 16×16).
   - *Measured FPGA throughput*: `(simulated MACs/cycle) × (TimeQuest post-P&R Fmax)` in MMAC/s or GOPS.

5. **Why does `ARCH_MODE=2` take 576 cycles on 16×16 while `ARCH_MODE=1` takes 544 cycles, yet can still be faster in wall-clock time?**
   Adding the multiplier pipeline register adds 1 drain cycle per tile (`32 tiles × 1 = +32 cycles`, a 5.9% cycle overhead). Whenever pipelining boosts post-P&R `Fmax` by more than 5.9%, total wall-clock latency `cycles / Fmax` drops and real throughput (GOPS) rises!

6. **How is ReLU implemented in hardware, and why fuse it into tile writeback?**
   In two's-complement arithmetic, a signed integer is negative iff its MSB (`sign bit`, bit 31) is `1`. ReLU is simply a 2:1 mux: `acc[31] ? 32'sd0 : acc` (zero comparators, zero adders, single LUT layer!). Fusing it into `ST_WRITE` avoids a separate memory read/write pass over `mem_c`.

7. **How does `ai_accel_top` prevent data corruption under AXI4-Stream input stalls and output backpressure?**
   Input loader advances `(ld_row, ld_col)` strictly on `s_axis_tvalid && s_axis_tready`. Output drainer advances `(dr_row, dr_col)` strictly on `m_axis_tvalid && m_axis_tready` and holds `m_axis_tdata`/`m_axis_tlast` stable until accepted. Verified with randomized stalls & backpressure (`RAND_8x8_STALLS`, `NEG_NORELU_6x5x7`).

8. **What happens when matrix width `N` is not a multiple of `PAR_N` (e.g., `6×5×7` with `PAR_N = 8`)?**
   Out-of-bounds lanes (`col_tile + lane >= eff_n`) receive `pe_b[lane] = 0`, are masked out of `any_pe_ovf`, and are gated off during `ST_WRITE` so `mem_c` is never corrupted outside valid columns.

9. **Why is `mem_c` much more expensive in FPGA registers than `mem_a` and `mem_b`?**
   `mem_a` and `mem_b` are 8-bit (`256 × 8 = 2,048` bits each), whereas `mem_c` is 32-bit (`256 × 32 = 8,192` bits) AND supports single-cycle parallel 8-lane writes (`256` bits written per cycle), forcing synthesis to map `mem_c` to flip-flops rather than single-port M9K BRAM unless banked across 8 separate narrow BRAMs.

10. **How would you scale this accelerator to `1024 × 1024` GEMMs on a real Artix-7 or Cyclone FPGA?**
    Keep the on-chip PE array at e.g. `16×16` (256 PEs), store weights/activations in external DDR via **AXI4 HP DMA**, and implement **double-buffered (ping-pong) BRAM tiling** so the next `16×16` tile transfers over DMA while the PE array computes the current tile!

11. **What is the Roofline Model, and when is GEMM compute-bound vs. memory-bound?**
    Arithmetic intensity = `OPs / Byte` = `(2 M K N) / (M K + K N + 4 M N)`. For large square `N×N` matrices, intensity scales as `O(N)` — making large GEMMs **compute-bound** (ideal for scaling `PAR_N`). Small matrices or matrix-vector products (`M = 1`, GEMV) have intensity `< 2 OPs/Byte` and become **memory-bandwidth bound**.

12. **How would you add post-accumulation requantization (INT32 → INT8) for chaining multiple neural network layers?**
    Multiply each INT32 ReLU output by a fixed-point scale factor `M0` (`Q0.31`), right-shift by `shift` with convergent rounding, add the zero-point offset `z_out`, and saturate to `[-128, +127]` (`INT8`) inside the output drainer stage.

13. **Why did `mac_pe` use a 33-bit extended addition to check overflow instead of checking carry-out?**
    For signed two's-complement numbers, unsigned carry-out does NOT indicate signed overflow! Sign-extending both operands to 33 bits (`{acc[31], acc} + {{17{prod[15]}}, prod}`) makes signed overflow detection exact and single-gate: `sum_ext[32] != sum_ext[31]`.

14. **How do modern Xilinx/AMD DSP48E2 slices pack TWO INT8×INT8 multiplications into a single DSP?**
    Because a DSP48E2 has a `27×18` multiplier, you can pack two INT8 operands into the 27-bit input (`A1 << 18 | A2`) multiplied by a shared 8-bit `B`, extracting two independent 16-bit products from the 45-bit output (with a 1-bit sign-correction term when `A2*B` is negative) — doubling INT8 DSP density!

15. **What is the purpose of `s_axis_tlast` and `m_axis_tlast`?**
    `TLAST` marks packet/frame boundaries for DMA engines (like Xilinx AXI DMA), signaling the completion of a matrix transfer so the DMA raises an interrupt or switches scatter-gather descriptors automatically.
