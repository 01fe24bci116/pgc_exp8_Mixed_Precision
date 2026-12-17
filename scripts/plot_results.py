"""Generate publication-quality charts from FP32 vs AMP benchmark results."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_history():
    rows = []
    with open(RESULTS / "epoch_history.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "mode": r["mode"],
                "batch_size": int(r["batch_size"]),
                "epoch": int(r["epoch"]),
                "epoch_time_s": float(r["epoch_time_s"]),
                "throughput_sps": float(r["throughput_sps"]),
                "train_loss": float(r["train_loss"]),
                "test_acc": float(r["test_acc"]),
            })
    return rows


def plot_performance_and_memory(comps: list[dict]):
    bs_labels = [str(c["batch_size"]) for c in comps]
    x = np.arange(len(bs_labels))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1. Total Training Time
    ax = axes[0, 0]
    b1 = ax.bar(x - w / 2, [c["fp32_total_s"] for c in comps], w, label="FP32", color="#2563eb")
    b2 = ax.bar(x + w / 2, [c["amp_total_s"] for c in comps], w, label="AMP (FP16)", color="#16a34a")
    ax.set_title("Total Training Time (5 Epochs, Lower is Better)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Total Time (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(bs_labels)
    ax.set_ylim(0, max(c["fp32_total_s"] for c in comps) * 1.22)
    ax.legend(loc="upper right")
    for b in (*b1, *b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.2f}", ha="center", fontsize=8.5)

    # 2. Peak GPU Memory Consumption
    ax = axes[0, 1]
    b1 = ax.bar(x - w / 2, [c["fp32_peak_mem_mb"] for c in comps], w, label="FP32", color="#2563eb")
    b2 = ax.bar(x + w / 2, [c["amp_peak_mem_mb"] for c in comps], w, label="AMP (FP16)", color="#16a34a")
    ax.set_title("Peak GPU Memory Allocated (Lower is Better)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(bs_labels)
    ax.set_ylim(0, max(c["fp32_total_s"] for c in comps) * 1.22)
    ax.legend(loc="upper right")
    for b in (*b1, *b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"{b.get_height():.0f}", ha="center", fontsize=8.5)

    # 3. Training Throughput (samples/s)
    ax = axes[1, 0]
    b1 = ax.bar(x - w / 2, [c["fp32_throughput_sps"] for c in comps], w, label="FP32", color="#2563eb")
    b2 = ax.bar(x + w / 2, [c["amp_throughput_sps"] for c in comps], w, label="AMP (FP16)", color="#16a34a")
    ax.set_title("Steady-State Training Throughput (Higher is Better)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (images/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(bs_labels)
    ax.set_ylim(0, max(c["fp32_total_s"] for c in comps) * 1.22)
    ax.legend(loc="upper right")
    for b in (*b1, *b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 250, f"{b.get_height():,.0f}", ha="center", fontsize=8)

    # 4. GPU Utilization (%)
    ax = axes[1, 1]
    b1 = ax.bar(x - w / 2, [c["fp32_gpu_util_pct"] for c in comps], w, label="FP32", color="#2563eb")
    b2 = ax.bar(x + w / 2, [c["amp_gpu_util_pct"] for c in comps], w, label="AMP (FP16)", color="#16a34a")
    ax.set_title("Average GPU Utilization (nvidia-smi, 50 ms Polling)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bs_labels)
    ax.set_ylim(0, 112)
    ax.legend()
    for b in (*b1, *b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)

    fig.suptitle("FP32 vs. Automatic Mixed Precision (AMP) — ResConvNet on RTX 3050", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = ASSETS / "01_fp32_vs_amp_overview.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_speedup_and_curves(comps: list[dict], history: list[dict]):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    # Panel 1: Speedup & Memory Savings vs Batch Size
    ax = axes[0]
    bs_labels = [str(c["batch_size"]) for c in comps]
    x = np.arange(len(bs_labels))
    speedups = [c["epoch_speedup_x"] for c in comps]
    bars = ax.bar(x, speedups, width=0.5, color="#ea580c", label="Steady-State Epoch Speedup")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Baseline (1.00x)")
    ax.set_title("AMP Speedup Across Batch Sizes")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Speedup (FP32 / AMP)")
    ax.set_xticks(x)
    ax.set_xticklabels(bs_labels)
    ax.set_ylim(0, max(speedups) * 1.25)
    ax.legend(loc="upper left", fontsize=8.5)
    for b, sp in zip(bars, speedups):
        ax.text(b.get_x() + b.get_width() / 2, sp + 0.04, f"{sp:.2f}x", ha="center", fontweight="bold")

    # Select largest batch size (e.g. 256 or 512) for epoch curves, or 256
    target_bs = 256 if any(r["batch_size"] == 256 for r in history) else comps[-1]["batch_size"]
    fp32_rows = [r for r in history if r["batch_size"] == target_bs and r["mode"] == "FP32"]
    amp_rows = [r for r in history if r["batch_size"] == target_bs and r["mode"] == "AMP"]
    epochs = [r["epoch"] for r in fp32_rows]

    # Panel 2: Training Loss Curve
    ax = axes[1]
    ax.plot(epochs, [r["train_loss"] for r in fp32_rows], "o-", color="#2563eb", label="FP32")
    ax.plot(epochs, [r["train_loss"] for r in amp_rows], "s--", color="#16a34a", label="AMP (FP16)")
    ax.set_title(f"Training Loss Curve (Batch Size = {target_bs})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.legend()

    # Panel 3: Test Accuracy Curve
    ax = axes[2]
    ax.plot(epochs, [r["test_acc"] for r in fp32_rows], "o-", color="#2563eb", label="FP32")
    ax.plot(epochs, [r["test_acc"] for r in amp_rows], "s--", color="#16a34a", label="AMP (FP16)")
    ax.set_title(f"Test Accuracy Curve (Batch Size = {target_bs})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(epochs)
    ax.legend(loc="lower right")

    fig.suptitle("AMP Speedup Scaling and Convergence Parity (FP32 vs. AMP)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS / "02_speedup_and_convergence.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "benchmark_results.json") as f:
        data = json.load(f)
    comps = data["comparisons"]
    history = load_history()

    plot_performance_and_memory(comps)
    plot_speedup_and_curves(comps, history)


if __name__ == "__main__":
    main()
