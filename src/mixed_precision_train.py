"""
FP32 vs. Automatic Mixed Precision (AMP) Training Benchmark on NVIDIA CUDA.

Inspired by standard PyTorch AMP benchmarking practices; independently implemented
with residual CNN architecture, GradScaler diagnostics, throughput metrics, and
nvidia-smi GPU utilization telemetry.
"""

import argparse
import csv
import gc
import gzip
import os
import struct
import subprocess
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_if_missing(filename: str, data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, filename)
    if not os.path.exists(dest):
        url = MNIST_MIRROR + filename
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def _read_idx_images(gz_path: str) -> torch.Tensor:
    with gzip.open(gz_path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic number {magic} in {gz_path}")
        buf = f.read(count * rows * cols)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(count, 1, rows, cols)
    return torch.from_numpy(arr.copy()).float() / 255.0


def _read_idx_labels(gz_path: str) -> torch.Tensor:
    with gzip.open(gz_path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic number {magic} in {gz_path}")
        buf = f.read(count)
    arr = np.frombuffer(buf, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).long()


def load_mnist(data_dir: str, device: torch.device):
    """Load, normalize, and stage MNIST tensors on GPU memory."""
    paths = {k: _download_if_missing(v, data_dir) for k, v in MNIST_FILES.items()}
    x_train = _read_idx_images(paths["train_images"])
    y_train = _read_idx_labels(paths["train_labels"])
    x_test = _read_idx_images(paths["test_images"])
    y_test = _read_idx_labels(paths["test_labels"])

    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return (
        x_train.to(device),
        y_train.to(device),
        x_test.to(device),
        y_test.to(device),
    )


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block with BatchNorm and optional projection shortcut."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class ResConvNet(nn.Module):
    """Residual CNN designed for fair FP32 vs. AMP Tensor Core benchmarking."""

    def __init__(self, in_ch: int = 1, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResidualBlock(64, 128, stride=2)   # 14x14
        self.stage2 = ResidualBlock(128, 256, stride=2)  # 7x7
        self.stage3 = ResidualBlock(256, 256, stride=1)  # 7x7
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, test_x: torch.Tensor, test_y: torch.Tensor, use_amp: bool) -> float:
    model.eval()
    correct = 0
    total = len(test_x)
    for i in range(0, total, 1000):
        x = test_x[i : i + 1000]
        y = test_y[i : i + 1000]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
    return 100.0 * correct / total


def _start_smi_monitor(csv_path: str):
    f = open(csv_path, "w", newline="")
    proc = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv",
            "-lms",
            "50",
        ],
        stdout=f,
        stderr=subprocess.DEVNULL,
    )
    return proc, f


def _stop_smi_monitor(proc, f, csv_path: str) -> tuple[float, float]:
    proc.terminate()
    proc.wait()
    f.close()
    utils = []
    with open(csv_path, newline="") as rf:
        reader = csv.reader(rf)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            try:
                utils.append(float(row[0].replace("%", "").strip()))
            except ValueError:
                continue
    if os.path.exists(csv_path):
        os.remove(csv_path)
    if not utils:
        return 0.0, 0.0
    return sum(utils) / len(utils), max(utils)


def run_training(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    use_amp: bool,
    batch_size: int,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
):
    label = "AMP" if use_amp else "FP32"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gc.collect()
    torch.cuda.empty_cache()

    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    model = ResConvNet(in_ch=train_x.shape[1]).to(device)
    # Confirm master weights remain FP32 in both modes
    master_dtype = str(next(model.parameters()).dtype).replace("torch.", "")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    init_scale = scaler.get_scale() if use_amp else 1.0
    skipped_steps = 0

    n = len(train_x)
    epoch_times = []
    history_rows = []
    best_acc = 0.0
    final_acc = 0.0

    smi_tmp = f"_smi_tmp_{label}_{batch_size}.csv"
    smi_proc, smi_file = _start_smi_monitor(smi_tmp)

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            order = torch.randperm(n, device=device)
            running_loss = 0.0
            num_steps = 0

            for i in range(0, n, batch_size):
                idx = order[i : i + batch_size]
                x = train_x[idx]
                y = train_y[idx]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)

                scaler.scale(loss).backward()
                scale_before = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                if use_amp and scaler.get_scale() < scale_before:
                    skipped_steps += 1

                running_loss += loss.item()
                num_steps += 1

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            avg_loss = running_loss / max(num_steps, 1)
            epoch_times.append(elapsed)

            final_acc = evaluate(model, test_x, test_y, use_amp)
            best_acc = max(best_acc, final_acc)
            throughput = n / elapsed

            history_rows.append({
                "mode": label,
                "batch_size": batch_size,
                "epoch": epoch,
                "epoch_time_s": round(elapsed, 4),
                "throughput_sps": round(throughput, 1),
                "train_loss": round(avg_loss, 4),
                "test_acc": round(final_acc, 2),
            })

            print(
                f"[{label:<4}] bs={batch_size:<3} epoch {epoch}/{epochs} | "
                f"time={elapsed:.3f}s | {throughput:,.0f} img/s | "
                f"loss={avg_loss:.4f} | acc={final_acc:.2f}%"
            )
    finally:
        avg_gpu_util, peak_gpu_util = _stop_smi_monitor(smi_proc, smi_file, smi_tmp)

    peak_mem_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2)
    steady_times = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    avg_epoch_s = sum(steady_times) / len(steady_times)
    total_s = sum(epoch_times)
    avg_throughput = n / avg_epoch_s
    final_scale = scaler.get_scale() if use_amp else 1.0

    summary = {
        "mode": label,
        "batch_size": batch_size,
        "epochs": epochs,
        "master_dtype": master_dtype,
        "avg_epoch_s": round(avg_epoch_s, 4),
        "total_s": round(total_s, 4),
        "throughput_sps": round(avg_throughput, 1),
        "final_loss": history_rows[-1]["train_loss"],
        "final_acc": round(final_acc, 2),
        "best_acc": round(best_acc, 2),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "avg_gpu_util_pct": round(avg_gpu_util, 2),
        "peak_gpu_util_pct": round(peak_gpu_util, 1),
        "scaler_init": init_scale,
        "scaler_final": final_scale,
        "scaler_skipped_steps": skipped_steps,
    }

    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()

    return summary, history_rows


def main():
    p = argparse.ArgumentParser(description="FP32 vs AMP Mixed Precision Training")
    p.add_argument("--mode", choices=["fp32", "amp", "both"], default="both")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="./data/mnist")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required.")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    train_x, train_y, test_x, test_y = load_mnist(args.data_dir, device)

    modes = [False] if args.mode == "fp32" else ([True] if args.mode == "amp" else [False, True])
    for use_amp in modes:
        summary, _ = run_training(
            train_x, train_y, test_x, test_y,
            use_amp=use_amp,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        print("Summary:", summary)


if __name__ == "__main__":
    main()
