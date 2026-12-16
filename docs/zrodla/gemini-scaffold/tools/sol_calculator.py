#!/usr/bin/env python3
"""
Speed-of-Light (Roofline) & Android LMKD RAM Budget Calculator for Pixel 10a (Tensor G4).
Reads JSON output from `p10a_calib --json` or uses theoretical 68.26 GB/s defaults.
"""

import json
import sys

THEORETICAL_PEAK_GBS = 68.26  # LPDDR5X-8533 64-bit on Tensor G4

MODELS = [
    ("0.6B (Drafter)", 0.6),
    ("1.0B (Gemma3/Llama)", 1.0),
    ("1.7B (Qwen3)", 1.7),
    ("2.0B (Gemma4 E2B)", 2.0),
    ("3.0B (Llama-3.2)", 3.0),
    ("4.0B (Qwen3/Phi4)", 4.0),
    ("7.0B (Qwen/Llama)", 7.0),
]

QUANTS = [
    ("Q4_0 (4.5 bpw)", 4.5),
    ("Q2_LUT (2.5 bpw)", 2.5),
    ("1.58b (1.75 bpw)", 1.75),
]


def main():
    b_eff = 46.0  # default analytical midpoint (GB/s)
    mem_avail_gb = 4.0
    q4_meas = None
    lut_meas = None

    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            data = json.load(f)
        b_eff = data.get("bw_decode_cluster_gbs", b_eff)
        mem_avail_gb = data.get("mem_available_mb", 4096.0) / 1024.0
        q4_meas = data.get("gemv_q4_0_gbs")
        lut_meas = data.get("gemv_q2_lut_gbs")
        print(f"Loaded calibration: B_eff={b_eff:.2f} GB/s ({100*b_eff/THEORETICAL_PEAK_GBS:.1f}% of 68.26 GB/s peak) | MemAvail={mem_avail_gb:.2f} GB")
        if q4_meas is not None:
            print(f"Measured kernels:   Q4_0={q4_meas:.2f} GB/s | Q2_LUT={lut_meas:.2f} GB/s\n")
    else:
        print(f"Using analytical default B_eff={b_eff:.2f} GB/s (pass calib_latest.json for real device data)\n")

    print(f"{'Model':<20} | {'Quant':<16} | {'Size (GB)':>9} | {'SoL tok/s':>9} | {'LMKD Status (8 GB RAM)'}")
    print("-" * 82)
    for name, params_b in MODELS:
        for qname, bpw in QUANTS:
            size_gb = params_b * (bpw / 8.0)
            sol_tps = b_eff / size_gb if size_gb > 0 else 0.0
            if size_gb > mem_avail_gb - 0.5:
                status = "RISK / OOM (LMKD)"
            elif size_gb > mem_avail_gb - 1.2:
                status = "TIGHT (use INT4 KV)"
            else:
                status = "SAFE"
            print(f"{name:<20} | {qname:<16} | {size_gb:9.2f} | {sol_tps:9.1f} | {status}")


if __name__ == "__main__":
    main()
