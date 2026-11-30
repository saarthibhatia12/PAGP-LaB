# higgs-cuda-kernel

Custom CUDA normalization kernel benchmarked against PyTorch CPU baseline on CERN Higgs Boson data, with a CUDA Streams pipeline and PyTorch MLP classifier.

---

## Results

Timings vary across runs and hardware. Numbers below are from a single Colab T4 session and are representative of the order of magnitude, not exact reproducible values.

| Step | Typical Time | Approximate Speedup |
|---|---|---|
| PyTorch CPU normalization (250k x 30) | ~25 ms | baseline |
| Custom CUDA kernel, compute only | ~0.5 ms | ~50x |
| CUDA kernel, with data transfer | ~14 ms | ~1.8x |
| CUDA Streams + pinned memory | Recomputed on next run | — |
| MLP Validation AUC-ROC | Recomputed on each run | — |

**Key finding:** The kernel itself is roughly 50x faster than CPU. Data transfer (CPU to GPU and back) dominates total time at this dataset size. This is why streams exist, and why they matter more at larger scales where compute and transfer time are comparable.

---

## Why This Project

PyTorch's built-in normalization on tabular data runs on CPU by default. On large datasets processed repeatedly (once per training epoch, once per inference batch), this becomes a measurable bottleneck. This project:

1. Measures the baseline CPU normalization time
2. Writes a custom CUDA kernel with a specific optimization strategy (2D thread grid + coalesced memory access)
3. Adds CUDA Streams to pipeline data transfer with computation
4. Trains a PyTorch MLP classifier on the normalized data and reports AUC-ROC

---

## Architecture

```
Raw CERN Data (250k collision events)
   -> Stratified 80/20 train/validation split
   -> Fit missing-value imputation on training data only
   -> Fit normalization mean/std on training data only
   -> CPU baseline: PyTorch z-score normalization (timed)
   -> CUDA kernel: custom 2D grid normalization (timed)
   -> CUDA Streams: async pipelining with pinned memory (timed)
   -> PyTorch MLP: 30 -> 128 -> 64 -> 1 (sigmoid)
   -> AUC-ROC evaluation
```

---

## Implementation Decisions

**2D thread grid (x = features, y = rows)**  
Each thread handles one (row, feature) pair. The x-axis covers features so that threads in the same warp access consecutive features in the same row, which are consecutive memory addresses in row-major layout. This is coalesced memory access, the fastest access pattern on GPU global memory.

**Coalesced vs strided access**  
If x covered rows instead of features, warp threads would access the same feature across different rows, with addresses that are F elements apart in memory. Strided access significantly reduces memory throughput.

**CUDA Streams with pinned memory**  
Streams overlap data transfer of batch 2 with kernel execution on batch 1. This requires pinned (page-locked) host memory. The benchmark keeps a NumPy view over a PyTorch pinned tensor so the pointer passed to `cudaMemcpyAsync` remains pinned. The two chunks use independent row counts, so odd-sized inputs retain their final row. At 250k rows the kernel (~0.5ms) is too fast relative to transfer (~13ms) for meaningful overlap. At larger scales, where compute and transfer are comparable in duration, streams can provide a greater throughput benefit.

**Median for benchmarking**  
CPU timing has high variance from OS scheduling and cache state. Median of 10 runs is more robust than mean since one slow outlier does not skew the result. Standard practice in systems benchmarking.

**Training-only preprocessing**
The raw data is split before any preprocessing values are learned. Missing-value replacements, normalization means, and normalization standard deviations are fitted on the training partition and then applied to validation data. This prevents validation information from leaking into model training.

**Correctness before timing**
The setup compares CPU, single-stream CUDA, and two-stream CUDA results using an odd 10,001-row input. Benchmarking proceeds only when both CUDA implementations match the CPU reference within the configured floating-point tolerance.

---

## Dataset

**Kaggle Higgs Boson Machine Learning Challenge (2014)**  
CERN ATLAS experiment, simulated proton-proton collision events.

- 250,000 events, 30 kinematic features (DER_* derived, PRI_* primitive)
- Label: s = signal (Higgs boson decay), b = background noise
- Missing values encoded as -999.0 (measurement impossible, e.g. jet features when no jet fired)
- Class balance: 66% background, 34% signal

Download: [kaggle.com/competitions/higgs-boson](https://kaggle.com/competitions/higgs-boson)  
Accept competition rules before downloading.

---

## Setup and Usage

**Requirements:** Google Colab with T4 GPU runtime

**First time only:**
1. Accept the Higgs Boson competition rules on Kaggle
2. Open Kaggle Settings > API > Generate New Token and copy the `KGAT_...` token
3. In Colab, open the Secrets panel from the key icon in the left sidebar
4. Add `KAGGLE_API_TOKEN`, paste the token as its value, and enable notebook access
5. Run Section 1 of the notebook to download the dataset to Google Drive

**Every session:**
1. Open notebook in Colab, Runtime > Change Runtime Type > T4 GPU
2. Run the 6 Session Setup cells at the top in order
3. Run any section independently after that

The setup cells handle GPU checking, Drive mounting, train/validation splitting, training-only preprocessing, CUDA compilation, library loading, and CUDA output validation against the CPU reference.

---

## Files

| File | Description |
|---|---|
| `higgs_pipeline.ipynb` | Main notebook, full pipeline with explanations |
| `normalize.cu` | CUDA kernel: single-stream z-score normalization |
| `normalize_streams.cu` | CUDA kernel: two-stream async pipelining version |
| `README.md` | This file |

Compiled .so binaries are not committed. They are generated at runtime by Session Setup Cell 4 in the notebook.

---

## Connection to Larger Work

This project seeds a larger streaming inference pipeline (Kafka + Spark/Dask + Kubernetes) built on the same CERN Open Data. Same dataset, same preprocessing direction, extended into a full distributed ML system.

## Acknowledgements
> Documentation and README presentation cleaned up with assistance from Claude (Anthropic).
