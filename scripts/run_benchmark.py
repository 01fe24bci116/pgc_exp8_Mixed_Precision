"""Run the full FP32 vs. AMP batch-size sweep and save CSV/JSON benchmark results."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from mixed_precision_train import ResConvNet, count_parameters, load_mnist, run_training

RESULTS_DIR = ROOT / "results"


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="FP32 vs AMP Batch-Size Sweep")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "mnist"))
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU is required.")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"GPU        : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch    : {torch.__version__} (CUDA {torch.version.cuda})")

    train_x, train_y, test_x, test_y = load_mnist(args.data_dir, device)
    sample_model = ResConvNet(in_ch=train_x.shape[1])
    param_count = count_parameters(sample_model)
    del sample_model
    print(f"Dataset    : MNIST train={tuple(train_x.shape)}, test={tuple(test_x.shape)}")
    print(f"Model      : ResConvNet ({param_count:,} trainable parameters)")

    summaries = []
    histories = []
    comparisons = []

    for bs in args.batch_sizes:
        print(f"\n=== Batch Size {bs} | FP32 ===")
        fp32_sum, fp32_hist = run_training(
            train_x, train_y, test_x, test_y,
            use_amp=False, batch_size=bs, epochs=args.epochs,
            lr=args.lr, seed=args.seed, device=device,
        )
        print(f"\n=== Batch Size {bs} | AMP (FP16) ===")
        amp_sum, amp_hist = run_training(
            train_x, train_y, test_x, test_y,
            use_amp=True, batch_size=bs, epochs=args.epochs,
            lr=args.lr, seed=args.seed, device=device,
        )

        summaries.extend([fp32_sum, amp_sum])
        histories.extend(fp32_hist)
        histories.extend(amp_hist)

        speedup_epoch = fp32_sum["avg_epoch_s"] / amp_sum["avg_epoch_s"]
        speedup_total = fp32_sum["total_s"] / amp_sum["total_s"]
        mem_saved_mb = fp32_sum["peak_mem_mb"] - amp_sum["peak_mem_mb"]
        mem_saved_pct = 100.0 * mem_saved_mb / fp32_sum["peak_mem_mb"]

        comparisons.append({
            "batch_size": bs,
            "fp32_total_s": fp32_sum["total_s"],
            "amp_total_s": amp_sum["total_s"],
            "fp32_avg_epoch_s": fp32_sum["avg_epoch_s"],
            "amp_avg_epoch_s": amp_sum["avg_epoch_s"],
            "epoch_speedup_x": round(speedup_epoch, 2),
            "total_speedup_x": round(speedup_total, 2),
            "fp32_throughput_sps": fp32_sum["throughput_sps"],
            "amp_throughput_sps": amp_sum["throughput_sps"],
            "fp32_peak_mem_mb": fp32_sum["peak_mem_mb"],
            "amp_peak_mem_mb": amp_sum["peak_mem_mb"],
            "mem_saved_mb": round(mem_saved_mb, 2),
            "mem_saved_pct": round(mem_saved_pct, 2),
            "fp32_gpu_util_pct": fp32_sum["avg_gpu_util_pct"],
            "amp_gpu_util_pct": amp_sum["avg_gpu_util_pct"],
            "fp32_best_acc": fp32_sum["best_acc"],
            "amp_best_acc": amp_sum["best_acc"],
        })

    write_csv(RESULTS_DIR / "summary.csv", summaries)
    write_csv(RESULTS_DIR / "epoch_history.csv", histories)
    with open(RESULTS_DIR / "benchmark_results.json", "w") as f:
        json.dump(
            {
                "gpu": torch.cuda.get_device_name(0),
                "pytorch": torch.__version__,
                "cuda": torch.version.cuda,
                "model": "ResConvNet",
                "parameters": param_count,
                "summaries": summaries,
                "comparisons": comparisons,
            },
            f,
            indent=2,
        )

    print("\nSaved results to:")
    print(f"  - {RESULTS_DIR / 'summary.csv'}")
    print(f"  - {RESULTS_DIR / 'epoch_history.csv'}")
    print(f"  - {RESULTS_DIR / 'benchmark_results.json'}")


if __name__ == "__main__":
    main()
