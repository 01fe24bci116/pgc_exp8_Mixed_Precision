# Experiment 8: Mixed Precision Training (FP32 vs. Automatic Mixed Precision)

## 1. Experiment Title
**Performance, Memory, and Convergence Analysis of Automatic Mixed Precision (AMP) vs. Single-Precision (FP32) Deep Learning Training on NVIDIA Ampere Tensor Cores**

---

## 2. Aim
To implement, execute, and benchmark **Automatic Mixed Precision (AMP)** training against standard **Single-Precision (FP32)** training in PyTorch on an NVIDIA GeForce RTX 3050 GPU, measuring training time, steady-state epoch latency, throughput, peak GPU memory consumption, GPU utilization, and classification accuracy across batch sizes 64, 128, 256, and 512.

---

## 3. Objectives
1. Verify CUDA runtime, cuDNN, and 3rd-generation Ampere Tensor Core availability.
2. Implement an equivalent neural network training pipeline (`ResConvNet` on MNIST) supporting both FP32 and AMP (`torch.amp.autocast` + `torch.amp.GradScaler`).
3. Confirm FP32 master weights, FP16 forward/backward compute casting, and dynamic loss scaling behavior.
4. Measure CUDA-synchronized epoch times, total training time, throughput (`images/s`), peak VRAM (`MB`), `nvidia-smi` GPU utilization (`%`), training loss, and test accuracy (`%`).
5. Visualize speedup, memory savings, GPU utilization, and convergence parity across batch sizes.

---

## 4. Introduction
Modern deep neural networks are heavily constrained by both **arithmetic throughput** and **GPU memory bandwidth / VRAM capacity**. Standard training stores all weights, activations, and gradients in 32-bit IEEE-754 floating-point (**FP32**). On NVIDIA Volta, Turing, and Ampere architectures, dedicated **Tensor Cores** deliver substantially higher matrix multiply-accumulate throughput for 16-bit half-precision (**FP16**) operands while halving activation memory footprint. **Automatic Mixed Precision (AMP)** automates FP16 acceleration without sacrificing model convergence.

---

## 5. Theory of Mixed Precision Training
Mixed precision training combines FP16 and FP32 data types within a single training step:
- **Compute Acceleration:** Convolutions and matrix multiplications execute in FP16 on Tensor Cores, reducing arithmetic latency and DRAM bandwidth pressure.
- **Memory Footprint Reduction:** Activations saved during the forward pass for backpropagation occupy 2 bytes per element instead of 4 bytes, cutting activation VRAM usage and enabling larger batch sizes.
- **Numerical Stability:** Operations requiring high dynamic range or accumulation precision (reductions, `BatchNorm2d` statistics, softmax/cross-entropy, and optimizer weight updates) remain in FP32.

---

## 6. FP32 vs. FP16 Comparison

| Property | FP32 (IEEE-754 Single Precision) | FP16 (IEEE-754 Half Precision) |
|:---|:---:|:---:|
| **Bit Width** | 32 bits (4 bytes) | 16 bits (2 bytes) |
| **Sign / Exponent / Mantissa** | 1 / 8 / 23 bits | 1 / 5 / 10 bits |
| **Maximum Finite Value** | $\approx 3.40 \times 10^{38}$ | $65,504$ |
| **Smallest Positive Normal Value** | $\approx 1.18 \times 10^{-38}$ | $\approx 6.10 \times 10^{-5}$ |
| **Smallest Positive Subnormal Value** | $\approx 1.40 \times 10^{-45}$ | $\approx 5.96 \times 10^{-8}$ |
| **Execution Unit (Ampere)** | FP32 CUDA Cores | 3rd-Gen Tensor Cores (FP16) |
| **Primary Risk** | Higher VRAM & lower throughput | Gradient underflow ($< 6.1 \times 10^{-5}$) or overflow ($> 65,504$) |

---

## 7. Automatic Mixed Precision Architecture
PyTorch `torch.amp.autocast("cuda", dtype=torch.float16)` maintains a policy table for CUDA operators:
- **Cast to FP16 (Tensor Core accelerated):** `Conv2d`, `Linear`, `bmm`, `matmul`.
- **Preserved in FP32 (precision-sensitive):** `BatchNorm2d`, `LayerNorm`, `F.cross_entropy`, `exp`, `log`, `sum`, `mean`.
- **FP32 Master Weights:** Model parameters (`model.parameters()`) stay in `torch.float32` so small weight updates ($\eta \cdot \nabla L$) are not lost to FP16 mantissa rounding.

---

## 8. Gradient Scaling Explanation
Because FP16 cannot represent normal magnitudes below $\approx 6.10 \times 10^{-5}$, small gradients during backpropagation can underflow to zero. `torch.amp.GradScaler("cuda")` prevents this dynamically:

```text
Forward Pass (autocast: Conv2d/Linear in FP16, Loss in FP32)
        │
        ▼
Scale Loss: L_scaled = L * S   (initial S = 65536.0)
        │
        ▼
Backward Pass: Compute scaled FP16 gradients (shifted into representable range)
        │
        ▼
Unscale Gradients (÷ S) & Check for Inf / NaN
   ├── Overflow Detected ──► Skip optimizer.step(), halve S (S ← S / 2)
   └── Finite Gradients  ──► optimizer.step() on FP32 master weights; double S every 2000 clean steps
```

---

## 9. System Configuration

| Component | Verified Specification |
|:---|:---|
| **GPU** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere, Compute Capability 8.6, 20 SMs) |
| **Tensor Cores** | 3rd-Generation NVIDIA Tensor Cores (FP16 / BF16 / TF32) |
| **Total VRAM** | 6.00 GiB (6,143 MiB) |
| **Operating System** | Microsoft Windows 11 (64-bit) |
| **CUDA Runtime / cuDNN** | CUDA 12.8 / cuDNN 9.19 (`91900`) |
| **Compiler** | Visual Studio C++ Build Tools (`cl.exe` 19.50.35728 x64) |

---

## 10. Software Requirements

| Package / Tool | Verified Version |
|:---|:---|
| **Python** | 3.13.2 |
| **PyTorch** | `2.11.0+cu128` |
| **NumPy** | `2.2.3` |
| **Matplotlib** | `3.10.1` |
| **Telemetry** | `nvidia-smi` (50 ms polling) |

---

## 11. Implementation Methodology

### Dataset & Pre-Staging
- **MNIST** handwritten digits (60,000 training images, 10,000 test images, $1 \times 28 \times 28$ grayscale, 10 classes).
- Normalized using training-split mean and standard deviation and pre-staged on CUDA VRAM so timing isolates GPU compute, memory bandwidth, and Tensor Core performance rather than CPU `DataLoader` bottlenecks.

### Model Architecture (`ResConvNet` — 2,333,130 Trainable Parameters)
- **Stem:** `Conv2d(1 -> 64, k=3, pad=1)` + `BatchNorm2d(64)` + `ReLU`
- **Stage 1:** `ResidualBlock(64 -> 128, stride=2)` ($14 \times 14$)
- **Stage 2:** `ResidualBlock(128 -> 256, stride=2)` ($7 \times 7$)
- **Stage 3:** `ResidualBlock(256 -> 256, stride=1)` ($7 \times 7$)
- **Classifier Head:** `AdaptiveAvgPool2d(1)` + `Flatten()` + `Linear(256 -> 10)`

### Fair Comparison Controls
- Identical random seed (`42`), optimizer (`AdamW(lr=1e-3, weight_decay=1e-4)`), `torch.backends.cudnn.benchmark = True`, and 5 epochs per configuration.
- `torch.cuda.synchronize()` before and after each epoch for accurate wall-clock timing; steady-state epoch time averages Epochs 2–5 (excluding Epoch 1 cuDNN autotuning warmup).
- `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()` isolate per-run peak VRAM.

---

## 12. Repository Structure

```text
pgc_exp8_Mixed_Precision/
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   ├── check_env.py                  # CUDA, cuDNN, Tensor Core, & FP16/FP32 sanity verification
│   └── mixed_precision_train.py      # FP32 & AMP training engine with GradScaler & nvidia-smi telemetry
├── scripts/
│   ├── run_benchmark.py              # Full batch-size sweep [64, 128, 256, 512] -> CSV & JSON
│   └── plot_results.py               # Generates comparison charts in assets/
├── results/
│   ├── summary.csv                   # Per-configuration summary metrics
│   ├── epoch_history.csv             # Per-epoch time, throughput, loss, and accuracy
│   └── benchmark_results.json        # Complete structured results & pairwise comparisons
└── assets/
    ├── 01_fp32_vs_amp_overview.png   # Time, peak VRAM, throughput, and GPU utilization charts
    └── 02_speedup_and_convergence.png# Speedup scaling, training loss, and accuracy curves
```

---

## 13. Installation Instructions

```bash
git clone https://github.com/01fe24bci116/pgc_exp8_Mixed_Precision.git
cd pgc_exp8_Mixed_Precision
pip install -r requirements.txt
```
*(Ensure a CUDA-enabled PyTorch build matching your driver is installed, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu128`.)*

---

## 14. Execution Commands

```powershell
# 1. Verify CUDA, GPU, and Tensor Core support
python src/check_env.py

# 2. Run the full FP32 vs. AMP batch-size sweep (64, 128, 256, 512; 5 epochs each)
python scripts/run_benchmark.py

# 3. Generate PNG comparison charts in assets/
python scripts/plot_results.py

# (Optional) Run a single batch size directly
python src/mixed_precision_train.py --mode both --batch-size 256 --epochs 5
```

---

## 15. Experimental Results

### Environment Verification (`src/check_env.py`)
```text
Python version     : 3.13.2
PyTorch version    : 2.11.0+cu128
CUDA runtime       : 12.8
cuDNN version      : 91900
CUDA available     : True
GPU device         : NVIDIA GeForce RTX 3050 6GB Laptop GPU
Compute capability : 8.6
Total VRAM         : 6.00 GiB (6143 MiB)
SM count           : 20
Tensor Cores       : Yes (Ampere+ Gen 3 Tensor Cores: FP16/BF16/TF32)
Sanity matmul      : FP32 dtype=torch.float32, AMP dtype=torch.float16
```

### GradScaler & Master Weight Verification
- **Master Weights:** Confirmed `float32` across all FP32 and AMP runs.
- **GradScaler Behavior:** Initialized at `65536.0`; grew to `131072.0` at batch sizes 64 and 128 (with only 1 overflow-skipped step at `bs=64`, and 0 skipped steps at `bs=128, 256, 512`).

---

## 16. Performance Comparison Tables

### FP32 vs. AMP Summary Across Batch Sizes (5 Epochs Each)

| Batch Size | Mode | Total Time (s) | Steady Epoch Time (s) | Speedup (Epoch) | Throughput (img/s) | Peak VRAM (MB) | VRAM Saved | Avg GPU Util (%) | Final Loss | Best Test Acc (%) |
|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** | FP32 | 92.71 | 16.865 | 1.00x | 3,557.7 | 2,646.52 | — | 83.36% | 0.0184 | 99.27% |
| **64** | **AMP** | **79.98** | **12.555** | **1.34x** | **4,778.8** | **844.74** | **68.08%** | 65.30% | 0.0176 | **99.34%** |
| **128** | FP32 | 90.55 | 16.114 | 1.00x | 3,723.5 | 739.73 | — | 89.13% | 0.0169 | **98.99%** |
| **128** | **AMP** | **68.50** | **9.955** | **1.62x** | **6,027.1** | **328.57** | **55.58%** | 70.81% | 0.0166 | 98.91% |
| **256** | FP32 | 82.40 | 15.447 | 1.00x | 3,884.3 | 1,173.18 | — | 94.35% | 0.0125 | **99.35%** |
| **256** | **AMP** | **62.21** | **9.537** | **1.62x** | **6,291.4** | **437.70** | **62.69%** | 77.43% | 0.0138 | 99.21% |
| **512** | FP32 | 83.13 | 15.261 | 1.00x | 3,931.7 | 2,061.36 | — | 94.01% | 0.0110 | 99.20% |
| **512** | **AMP** | **60.23** | **9.097** | **1.68x** | **6,595.4** | **798.01** | **61.29%** | 78.21% | 0.0110 | **99.35%** |

---

## 17. Graphs and Visualizations

### 1. Training Time, Peak VRAM, Throughput, and GPU Utilization
![FP32 vs AMP Overview](assets/01_fp32_vs_amp_overview.png)

### 2. AMP Speedup Scaling and Convergence Parity
![Speedup and Convergence](assets/02_speedup_and_convergence.png)

---

## 18. Observations

1. **Consistent Tensor Core Acceleration:** AMP achieves **1.34x to 1.68x** steady-state epoch speedup over FP32 on the RTX 3050, scaling from `4,779 img/s` (`bs=64`) to `6,595 img/s` (`bs=512`, compared to `3,932 img/s` for FP32).
2. **Substantial VRAM Reduction (55.6%–68.1%):** Half-precision activations cut peak VRAM by **55.58% to 68.08%** (e.g., `2,061.36 MB` -> `798.01 MB` at `bs=512`). At `bs=64`, `cudnn.benchmark=True` selected a workspace-heavy FP32 convolution algorithm (`2,646.52 MB`), whereas AMP remained compact at `844.74 MB`.
3. **Lower `nvidia-smi` Utilization with Higher Throughput:** AMP reports lower average `nvidia-smi` GPU utilization (`78.21%` vs. `94.01%` at `bs=512`) while completing epochs **1.68x faster**, because Tensor Core kernels finish math phases much more rapidly between Python/CUDA launch boundaries and Epoch 1 `evaluate()`/`cudnn` warmup occupies a larger fraction of the shorter wall time.
4. **Convergence Parity:** Loss curves and test accuracies match closely across all batch sizes (`99.20%` FP32 vs. `99.35%` AMP at `bs=512`), confirming that FP32 master weights and `GradScaler` preserve training stability.

---

## 19. Conclusion
Automatic Mixed Precision (`torch.amp.autocast` + `torch.amp.GradScaler`) on the NVIDIA GeForce RTX 3050 delivers up to **1.68x steady-state training speedup** (**1.38x end-to-end 5-epoch speedup**), **61.29%–68.08% peak VRAM savings**, and **6,595 images/s** throughput at batch size 512 while achieving **99.35%** test accuracy—matching or exceeding FP32 convergence.

---

## 20. References
1. Micikevicius et al., *Mixed Precision Training*, ICLR 2018: https://arxiv.org/abs/1710.03740
2. PyTorch Documentation, *Automatic Mixed Precision (`torch.amp`)*: https://pytorch.org/docs/stable/amp.html
3. NVIDIA Deep Learning Performance Guide, *Training With Mixed Precision*: https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/
4. Reference Repository: https://github.com/Arihant-57/PGC-L9-Mixed-Precision-Training
