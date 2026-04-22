# Non-Serial Polyadic Dynamic Programming with GPU Parallelization

## Overview

This project implements **Non-Serial Polyadic Dynamic Programming (NPDP)** algorithms accelerated via **NVIDIA GPU CUDA kernels**. All dynamic programming computation runs **entirely on the GPU** — no CPU threading or CPU-based parallelism is used.

## Problems Implemented

### 1. Matrix Chain Multiplication (MCM)
- **Recurrence**: `m[i,j] = min over k { m[i,k] + m[k+1,j] + p_i * p_{k+1} * p_{j+1} }`
- **NPDP Properties**: Polyadic (2 dependent sub-terms), Non-serial (cross-diagonal dependencies)
- **GPU Strategy**: Diagonal wavefront — each anti-diagonal is computed in parallel by CUDA threads

### 2. Optimal Binary Search Tree (OBST)
- **Recurrence**: `e[i,j] = min over r { e[i,r-1] + e[r+1,j] + w[i,j] }`
- **NPDP Properties**: Polyadic (2 dependent sub-terms), Non-serial (cross-diagonal dependencies)
- **GPU Strategy**: Same diagonal wavefront parallelization with GPU-computed weight table

## Dataset

**Kaggle English Word Frequency** — https://www.kaggle.com/datasets/rtatman/english-word-frequency

- ~333,000 English words with web frequency counts
- Word frequencies → search probabilities for OBST
- Frequency distribution → matrix dimensions for MCM
- Downloaded automatically via `kagglehub`

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3 |
| GPU Framework | **Numba CUDA** (`@cuda.jit` kernels) |
| GPU Monitoring | **pynvml** (NVIDIA Management Library) |
| Visualization | **Plotly** (interactive charts) |
| Data | **Pandas**, **NumPy** |
| Platform | **Google Colab** (free T4 GPU) or local CUDA |

## How to Run

### Option 1: Google Colab (Recommended)
1. Upload `NPDP_GPU_Parallelization.ipynb` to Google Colab
2. Go to **Runtime → Change runtime type → GPU (T4)**
3. Run all cells sequentially

### Option 2: Local Machine (requires NVIDIA GPU + CUDA)
```bash
pip install numba kagglehub pynvml plotly pandas numpy
jupyter notebook NPDP_GPU_Parallelization.ipynb
```

## GPU-Only Guarantee

All DP computation is executed via `@cuda.jit` CUDA kernels:

```
CPU (Host)                          GPU (Device)
┌──────────┐   cuda.to_device()   ┌──────────────┐
│ Input     │ ──────────────────→ │ GPU VRAM     │
│ arrays    │                     │              │
└──────────┘                     │ CUDA Kernels │
                                  │ run here:    │
                                  │ • mcm_kernel │
                                  │ • obst_kernel│
┌──────────┐   copy_to_host()    │ • weight_kern│
│ Results   │ ←────────────────── │              │
└──────────┘                     └──────────────┘
```

**What runs on GPU**: All DP cell computations, min-cost comparisons, weight table construction  
**What runs on CPU**: Only the diagonal loop counter and kernel launch commands (trivial overhead)  
**NOT used**: No Python threading, no multiprocessing, no OpenMP, no CPU parallelism

## Project Structure

```
Mini Project/
├── NPDP_GPU_Parallelization.ipynb   # Main notebook (run this)
├── README.md                         # This file
└── data/                             # Dataset auto-downloaded here
```

## Expected Results

- **Speedup**: 5x–50x+ over sequential CPU depending on problem size and GPU
- **Scalability**: GPU handles n=4000+ keys; CPU struggles beyond n=1000
- **Empirical complexity**: GPU ~O(n²) vs CPU O(n³)

## References

1. Diwan & Tembhurne (2019). *Non-Serial Polyadic DP on Data-Parallel Many-core Architecture.*
2. Zhao et al. (2026). *From Sequential to Parallel: Reformulating DP as GPU Kernels.* ICLR 2026.
3. Cormen et al. (2009). *Introduction to Algorithms* (3rd ed.), Chapter 15.
4. Knuth (1971). *Optimum Binary Search Trees.* Acta Informatica.
