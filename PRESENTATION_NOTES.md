# Presentation Notes — NPDP GPU Parallelization

## Slide 1: Title
**Non-Serial Polyadic Dynamic Programming with GPU Parallelization**

## Slide 2: What is NPDP?
- **Dynamic Programming** = solve problems by breaking into overlapping subproblems
- **Polyadic** = recurrence has MULTIPLE dependent terms (e.g., m[i,k] + m[k+1,j])
- **Non-Serial** = dependencies span NON-CONSECUTIVE phases (not just previous row)
- NPDP is the MOST COMPLEX class of DP — hardest to parallelize

## Slide 3: Why GPU?
- NPDP has a "diagonal wavefront" pattern
- Subproblems on the SAME diagonal are INDEPENDENT
- GPUs have THOUSANDS of cores — perfect for processing entire diagonals
- Our approach: one CUDA kernel launch per diagonal, each GPU thread = one subproblem

## Slide 4: Problems We Solve

### Matrix Chain Multiplication (MCM)
- Given n matrices, find optimal parenthesization to minimize multiplications
- Recurrence: `m[i,j] = min_k { m[i,k] + m[k+1,j] + p_i * p_{k+1} * p_{j+1} }`
- This is POLYADIC: depends on m[i,k] AND m[k+1,j]
- This is NON-SERIAL: diagonal d depends on ALL diagonals 1..d-1

### Optimal Binary Search Tree (OBST)
- Given n keys with search probabilities, build BST minimizing expected search cost
- Recurrence: `e[i,j] = min_r { e[i,r-1] + e[r+1,j] + w[i,j] }`
- Same NPDP structure as MCM

## Slide 5: Dataset
- **Kaggle English Word Frequency** (333,000+ words)
- Source: https://www.kaggle.com/datasets/rtatman/english-word-frequency
- Word frequencies become search probabilities for OBST
- Frequency distribution generates matrix dimensions for MCM
- Real-world data, not synthetic!

## Slide 6: GPU Architecture Diagram
```
Diagonal 1:  [n-1 subproblems] → n-1 GPU threads in parallel
Diagonal 2:  [n-2 subproblems] → n-2 GPU threads in parallel
    ...
Diagonal n-1: [1 subproblem]   → 1 GPU thread
```
Each diagonal = one kernel launch, threads compute cells independently.

## Slide 7: Implementation
- Language: Python
- GPU Framework: Numba CUDA (@cuda.jit kernels)
- Platform: Google Colab (free T4 GPU)
- All DP computation on GPU — ZERO CPU threading

## Slide 8: Key Code (show in notebook)
- `@cuda.jit` decorator = CUDA kernel
- `cuda.grid(1)` = get thread ID
- `cuda.to_device()` = transfer to GPU memory
- `cuda.synchronize()` = wait for GPU to finish

## Slide 9: Results (show notebook output)
- GPU vs CPU timing tables
- Speedup charts (5x-50x+)
- GPU utilization monitoring
- DP table heatmaps

## Slide 10: Key Findings
- GPU speedup increases with problem size (more parallelism)
- Effective GPU complexity: O(n²) vs CPU O(n³)
- Real-world dataset validates practical applicability
- GPU utilization peaks during large diagonals
- All computation strictly on CUDA cores

## Slide 11: Q&A
- Prepared answers:
  - "Why not CPU threads?" → CUDA gives 1000s of cores vs 4-8 CPU threads
  - "Why diagonal wavefront?" → Only pattern that respects NPDP dependencies
  - "Why Numba not PyCUDA?" → Numba integrates with Python/NumPy, works on Colab
  - "Can it scale further?" → Yes, with shared memory + Knuth optimization
