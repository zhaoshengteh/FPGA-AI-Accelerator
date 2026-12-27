#!/usr/bin/env python3
"""NumPy Golden Reference Model, Test Vector Generator, and Multi-Architecture
Benchmark Runner for the FPGA AI Hardware Accelerator (INT8 GEMM + ReLU).
"""
import json
import os
import subprocess
import numpy as np


def golden_gemm(A: np.ndarray, B: np.ndarray, relu: bool) -> np.ndarray:
    """Exact INT8 x INT8 -> INT32 matrix multiplication with optional ReLU."""
    C = A.astype(np.int64) @ B.astype(np.int64)
    # Wrap to signed 32-bit like RTL accumulator
    C = C.astype(np.int32)
    if relu:
        C = np.maximum(C, np.int32(0))
    return C


def write_vector(path: str, A: np.ndarray, B: np.ndarray, relu: bool):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = golden_gemm(A, B, relu)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{M} {K} {N} {1 if relu else 0}\n")
        f.write(" ".join(str(int(x)) for x in A.flatten()) + "\n")
        f.write(" ".join(str(int(x)) for x in B.flatten()) + "\n")
        f.write(" ".join(str(int(x)) for x in C.flatten()) + "\n")


def generate_all_vectors():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Random 8x8 with ReLU
    A8 = rng.integers(-128, 128, size=(8, 8), dtype=np.int8)
    B8 = rng.integers(-128, 128, size=(8, 8), dtype=np.int8)
    write_vector("results/vec_rand_8x8.txt", A8, B8, relu=True)
    write_vector("results/vec_rand_8x8_st.txt", A8, B8, relu=True)

    # 2. All zeros 4x4
    write_vector("results/vec_zeros.txt", np.zeros((4, 4), dtype=np.int8), np.zeros((4, 4), dtype=np.int8), relu=True)

    # 3. Non-square 6x5x7 negative-heavy with ReLU OFF
    An = rng.integers(-128, 0, size=(6, 5), dtype=np.int8)
    Bn = rng.integers(1, 127, size=(5, 7), dtype=np.int8)
    write_vector("results/vec_neg_norelu.txt", An, Bn, relu=False)

    # 4. INT8 boundary extremes (-128 and +127)
    Ae = np.where((np.arange(64).reshape(8, 8) % 2) == 0, -128, 127).astype(np.int8)
    Be = np.where((np.arange(64).reshape(8, 8) % 3) == 0, -128, 127).astype(np.int8)
    write_vector("results/vec_extremes.txt", Ae, Be, relu=False)

    # 5. Random 16x16 with ReLU (4096 MACs)
    A16 = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
    B16 = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
    write_vector("results/vec_rand_16x16.txt", A16, B16, relu=True)


def run_all_architectures():
    rtl = ["rtl/mac_pe.sv", "rtl/axi4_lite_ctrl.sv", "rtl/gemm_engine.sv", "rtl/ai_accel_top.sv"]
    names = {0: "Sequential (1 PE)", 1: "Parallel (8 PEs)", 2: "Pipelined Parallel (8 PEs)"}
    results = []

    for arch in (0, 1, 2):
        vvp = f"results/tb_arch{arch}.vvp"
        subprocess.run(
            ["iverilog", "-g2012", "-Wall", f"-Ptb_ai_accel.ARCH_MODE={arch}", "-Ptb_ai_accel.PAR_N=8",
             "-o", vvp, *rtl, "testbench/tb_ai_accel.sv"],
            check=True
        )
        proc = subprocess.run(["vvp", vvp], check=True, capture_output=True, text=True)
        print(proc.stdout)
        for line in proc.stdout.splitlines():
            if line.startswith("SUMMARY_CSV,"):
                parts = line.split(",")
                results.append({
                    "arch_mode": int(parts[1]),
                    "name": names[int(parts[1])],
                    "cycles_8x8": int(parts[2]),
                    "cycles_16x16": int(parts[3]),
                    "pass_cnt": int(parts[4]),
                    "fail_cnt": int(parts[5]),
                    "macs_per_cyc_8x8": round(512.0 / int(parts[2]), 3),
                    "macs_per_cyc_16x16": round(4096.0 / int(parts[3]), 3),
                })

    base8 = results[0]["cycles_8x8"]
    base16 = results[0]["cycles_16x16"]
    for r in results:
        r["speedup_8x8"] = round(base8 / r["cycles_8x8"], 2)
        r["speedup_16x16"] = round(base16 / r["cycles_16x16"], 2)

    with open("results/sim_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== AI ACCELERATOR SIMULATED ARCHITECTURE COMPARISON ===")
    print(f"{'Architecture':<28} {'8x8 Cyc':>8} {'16x16 Cyc':>10} {'MAC/cyc(16)':>12} {'Speedup(16)':>12} {'Checks':>8}")
    for r in results:
        print(f"{r['name']:<28} {r['cycles_8x8']:>8} {r['cycles_16x16']:>10} "
              f"{r['macs_per_cyc_16x16']:>12.2f} {r['speedup_16x16']:>11.2f}x {r['pass_cnt']:>8}")


if __name__ == "__main__":
    generate_all_vectors()
    run_all_architectures()
