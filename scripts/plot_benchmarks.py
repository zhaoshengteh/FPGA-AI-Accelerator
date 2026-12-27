#!/usr/bin/env python3
"""Parse simulated benchmarks + Intel Quartus Prime 18.1 synthesis/STA reports
and generate benchmark_comparison.png for the FPGA AI Hardware Accelerator.
"""
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_quartus(tag: str):
    fit_path = f"reports/ai_accel_{tag}.fit.summary"
    sta_path = f"reports/ai_accel_{tag}.sta.rpt"
    res = {"les": 0, "regs": 0, "dsps": 0, "fmax_mhz": 0.0}
    if os.path.exists(fit_path):
        txt = open(fit_path, encoding="utf-8", errors="ignore").read()
        m = re.search(r"Total logic elements\s*:\s*([\d,]+)", txt)
        if m: res["les"] = int(m.group(1).replace(",", ""))
        m = re.search(r"Dedicated logic registers\s*:\s*([\d,]+)", txt)
        if m: res["regs"] = int(m.group(1).replace(",", ""))
        m = re.search(r"Embedded Multiplier 9-bit elements\s*:\s*([\d,]+)", txt)
        if m: res["dsps"] = int(m.group(1).replace(",", ""))
    if os.path.exists(sta_path):
        txt = open(sta_path, encoding="utf-8", errors="ignore").read()
        m = re.search(r"Restricted Fmax[^\n]*\n\+[^\n]*\n;\s*([\d.]+)\s*MHz", txt)
        if m: res["fmax_mhz"] = float(m.group(1))
    return res


def main():
    with open("results/sim_benchmarks.json", encoding="utf-8") as f:
        sim = json.load(f)

    tags = ["seq", "par", "pipe_par"]
    labels = ["Sequential\n(1 PE)", "Parallel\n(8 PEs)", "Pipelined Parallel\n(8 PEs)"]
    combined = []
    for row, tag in zip(sim, tags):
        q = parse_quartus(tag)
        # Effective measured throughput (MMAC/s) = MACs/cyc * Fmax(MHz)
        mmacs_16 = row["macs_per_cyc_16x16"] * q["fmax_mhz"]
        gops_16 = (2.0 * mmacs_16) / 1000.0  # 1 MAC = 2 OPs (mul + add)
        entry = {**row, **q, "mmacs_16x16": round(mmacs_16, 2), "gops_16x16": round(gops_16, 3)}
        combined.append(entry)

    with open("results/combined_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(json.dumps(combined, indent=2))

    # Generate 2x2 publication-grade comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    x = np.arange(len(labels))
    colors = ["#4c78a8", "#f58518", "#54a24b"]

    # 1. Cycle Speedup (16x16 GEMM)
    vals = [c["speedup_16x16"] for c in combined]
    bars = axes[0, 0].bar(x, vals, color=colors, width=0.55)
    axes[0, 0].set_title("Simulated Cycle Speedup (16x16 INT8 GEMM)", fontweight="bold")
    axes[0, 0].set_ylabel("Speedup vs. Sequential Baseline (x)")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(labels)
    axes[0, 0].grid(axis="y", alpha=0.35)
    for b, v in zip(bars, vals):
        axes[0, 0].text(b.get_x() + b.get_width()/2, v + 0.15, f"{v:.2f}x", ha="center", fontweight="bold")

    # 2. Measured Post-P&R Fmax (Quartus TimeQuest Slow 85C)
    vals = [c["fmax_mhz"] for c in combined]
    bars = axes[0, 1].bar(x, vals, color=colors, width=0.55)
    axes[0, 1].set_title("Measured FPGA Fmax (Cyclone IV E, Slow 85C)", fontweight="bold")
    axes[0, 1].set_ylabel("Restricted Fmax (MHz)")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(labels)
    axes[0, 1].grid(axis="y", alpha=0.35)
    for b, v in zip(bars, vals):
        axes[0, 1].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f} MHz", ha="center", fontweight="bold")

    # 3. Measured Effective Throughput (GOPS = 2 * MAC/cyc * Fmax)
    vals = [c["gops_16x16"] for c in combined]
    bars = axes[1, 0].bar(x, vals, color=colors, width=0.55)
    axes[1, 0].set_title("Measured Effective Throughput (16x16 GEMM, GOPS)", fontweight="bold")
    axes[1, 0].set_ylabel("Effective Throughput (INT8 GOPS)")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(labels)
    axes[1, 0].grid(axis="y", alpha=0.35)
    for b, v in zip(bars, vals):
        axes[1, 0].text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f} GOPS", ha="center", fontweight="bold")

    # 4. FPGA Resource Utilization (Logic Elements & DSP 9-bit Elements)
    les_k = [c["les"] / 1000.0 for c in combined]
    dsps  = [c["dsps"] for c in combined]
    ax4 = axes[1, 1]
    b1 = ax4.bar(x - 0.18, les_k, width=0.34, color="#4c78a8", label="Logic Elements (kLEs)")
    ax4.set_ylabel("Logic Elements (thousands)", color="#4c78a8", fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(labels)
    ax4.set_title("FPGA Resource Utilization (EP4CE115F29C7)", fontweight="bold")
    ax4.grid(axis="y", alpha=0.35)
    ax4b = ax4.twinx()
    b2 = ax4b.bar(x + 0.18, dsps, width=0.34, color="#e45756", label="9-bit DSP Multipliers")
    ax4b.set_ylabel("Embedded 9-bit Multipliers", color="#e45756", fontweight="bold")
    for b, v in zip(b1, les_k):
        ax4.text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.1f}k", ha="center", fontsize=8.5, color="#4c78a8", fontweight="bold")
    for b, v in zip(b2, dsps):
        ax4b.text(b.get_x() + b.get_width()/2, v + 0.2, f"{v}", ha="center", fontsize=8.5, color="#e45756", fontweight="bold")

    plt.suptitle("FPGA AI Accelerator — Architectural Benchmark (Simulated Cycles × Quartus Prime 18.1 STA)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/benchmark_comparison.png", dpi=150)
    print("Saved results/benchmark_comparison.png")


if __name__ == "__main__":
    main()
