# Endpoint-Preserving Quantization for 2–3-Bit KV Caches (v2)

Reproducible code, Kaggle notebooks, and raw result logs for **v2** of
*Endpoint-Preserving Quantization for 2–3-Bit KV Caches* (Meng Xie, December 2026).

Code archive (v1 release): [Zenodo DOI 10.5281/zenodo.25456054](https://doi.org/10.5281/zenodo.25456054)

v2 extends the v1 evaluation (`Qwen/Qwen2.5-3B`) to three additional models covering grouped-query
attention (GQA) and multi-head attention (MHA):

| Model | Attention | Layers | Q heads | KV heads | Head dim | Precision | Platform |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B` | GQA (7x) | 24 | 14 | 2 | 64 | FP32 | CPU |
| `EleutherAI/pythia-1.4b` | MHA | 24 | 16 | 16 | 128 | FP16 | Kaggle T4 x2 |
| `Qwen/Qwen2.5-7B` | GQA (7x) | 28 | 28 | 4 | 128 | FP16 | Kaggle T4 x2 |

All codebooks are calibrated on WikiText-2 `train` only. The KV layout follows KIVI
(per-channel keys, per-token values, group size `G=128`, with the most recent `R` tokens kept in FP16
unless stated otherwise). `L_quant = PPL_q - PPL_fp`; "reduction vs KIVI" denotes
`1 - L_quant(method) / L_quant(KIVI)`, i.e. the fraction of the KIVI quantization loss removed.

## v2 Key Results

### 2-bit, residual window `R=128`: WikiText-2 test

| Model | FP16/FP32 | KIVI-INT | LloydMax-Asym (unpinned) | Best endpoint-preserving | Reduction vs KIVI |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B` (FP32, 32 x 512 tokens) | 15.9857 | 23.5760 | not evaluated | 20.4442 (`v1-Global-Pinned`) | +41.3% |
| `pythia-1.4b` (4 x 2048 tokens) | 13.0656 | 17.5691 | 17.9232 | 16.3024 (`Pinned-c-MSE`) | +28.1% |
| `Qwen2.5-7B` (4 x 2048 tokens) | 6.0997 | 7.5968 | 8.6598 | 7.4275 (`Riemann-NN`) | +11.3% |

On `pythia-1.4b`, `Pinned-c-Attn` reaches 16.5510 (+22.6%) and `Riemann-NN` 16.3421 (+27.3%).
On `Qwen2.5-7B`, `Pinned-c-MSE` reaches 7.4305 (+11.1%) and `Pinned-c-Attn` 7.4370 (+10.7%).
On both models the unpinned `LloydMax-Asym` codebook is worse than KIVI-INT at 2-bit `R=128`.

### 2-bit, residual window `R=128`: C4 validation

| Model | FP16 | KIVI-INT | LloydMax-Asym (unpinned) | `Pinned-c-MSE` | `Pinned-c-Attn` | `Riemann-NN` |
|---|---|---|---|---|---|---|
| `pythia-1.4b` | 16.5547 | 20.5751 | 19.7217 | **19.4177** | 19.5856 | 19.4272 |
| `Qwen2.5-7B` | 12.4177 | 13.2666 | 13.4197 | 13.1147 | **13.1023** | 13.1263 |

C4 was not evaluated for `Qwen2.5-0.5B`. On `pythia-1.4b` C4, `LloydMax-Asym` (19.7217) is better than
KIVI-INT (20.5751) but worse than all three endpoint-preserving variants.

### 5-seed calibration stability (`pythia-1.4b`, WikiText-2 test, `R=128`)

Five disjoint 8192-token WikiText-2 train calibration slices give, for 2-bit `Pinned-c-Attn`,
PPL `16.5391 ± 0.1018` (KIVI-INT 17.5691; reduction `+22.9% ± 2.3%`), with
`c_K = 0.236 ± 0.009` and `c_V = 0.264 ± 0.005`. For 3-bit `Riemann-Attn-NN`,
PPL `13.5209 ± 0.0222` (KIVI-INT 13.6394; reduction `+20.7% ± 3.9%`).

### 3-bit, residual window `R=128`: WikiText-2 test

| Model | FP16 | KIVI-INT | LloydMax-Asym | `Pinned-LM-MSE` | `Pinned-LM-Tail` | `Riemann-Attn-NN` |
|---|---|---|---|---|---|---|
| `pythia-1.4b` | 13.0656 | 13.6394 | 13.8685 | **13.4652** | 13.4759 | 13.5568 |
| `Qwen2.5-7B` | 6.0997 | **6.3316** | 6.4924 | 6.3797 | 6.3321 | 6.3432 |

On `pythia-1.4b`, 3-bit `Pinned-LM-MSE` removes 30.3% of the KIVI quantization loss on WikiText-2 test,
and `Pinned-LM-Tail` removes 26.3% on C4 (16.9658 vs KIVI-INT 17.1126).
On `Qwen2.5-7B`, 3-bit KIVI-INT is already close to FP16 (6.3316 vs 6.0997 on WikiText-2 test;
12.5106 vs 12.4177 on C4), and the endpoint-preserving variants are essentially tied with KIVI-INT
(best 6.3321 on WikiText-2 test; 12.5250 vs 12.5106 on C4) while remaining better than `LloydMax-Asym`.

### No residual window (`R=0`), WikiText-2 test

| Model | Bits | KIVI-INT | LloydMax-Asym | Endpoint-preserving results |
|---|---|---|---|---|
| `Qwen2.5-0.5B` | 2 | 113.4183 | not evaluated | `v1-Global-Pinned` 81.9468; per-layer pinned 67.4013 |
| `pythia-1.4b` | 2 | 25.3211 | 24.9693 | `Riemann-NN` 23.3052; `Pinned-c-MSE` 23.6322; `Pinned-c-Attn` 24.2515 |
| `pythia-1.4b` | 3 | 14.2545 | 14.3910 | `Pinned-LM-MSE` 14.0474; `Riemann-Attn-NN` 14.1735; `Pinned-LM-Tail` 14.2814 |
| `Qwen2.5-7B` | 2 | 11.7401 | **10.0620** | `Riemann-TailMatched` 10.6429; `Riemann-NN` 11.2954; `Pinned-c-Attn` 11.3907; `Pinned-c-MSE` 11.7330 |
| `Qwen2.5-7B` | 3 | 6.6674 | 6.7821 | `Riemann-Attn-NN` 6.6478; `Pinned-LM-Tail` 6.6632; `Pinned-LM-MSE` 6.6739 |

Without a residual window the advantage of endpoint preservation is configuration-dependent:
at 2-bit `R=0` on `Qwen2.5-7B`, the unpinned `LloydMax-Asym` codebook outperforms every
endpoint-preserving variant. The consistent gains are observed for `R=128`.

### Retrieval and system metrics (`Qwen2.5-7B`)

- Needle-in-a-Haystack passkey exact match at `L=2048` and `L=4096`: 5/5 for FP16, KIVI-INT,
  `LloydMax-Asym`, `Riemann-NN`, and `Pinned-c-Attn` at 2-bit, and for KIVI-INT, `Pinned-LM-Tail`,
  and `Riemann-Attn-NN` at 3-bit (`L=4096`).
- Theoretical KV memory: FP16 57,344 B/token; 2-bit 8,064 B/token (7.11x); 3-bit 11,648 B/token (4.92x).
- Decode latency (prefill 2048, 64 generated tokens): FP16 86.65 ms/token, KIVI-INT 2-bit 86.65 ms/token,
  Pinned-LUT 2-bit 86.68 ms/token.

## v1 Key Results (`Qwen/Qwen2.5-3B`, FP16, `R=128`, `G=128`)

| Bits | Method | WT2 Test PPL (ΔNLL) | C4 Val PPL (ΔNLL) | 8K Needle (5 trials) | Quant. KV B/tok |
|---|---|---|---|---|---|
| FP16 | Unquantized | 8.7037 (0.0000) | 13.7271 (0.0000) | 5/5 | 36,864 |
| 2 | KIVI-INT | 11.0190 (0.2359) | 16.6694 (0.1942) | 3/5 | 5,184 |
| 2 | **Pinned-c-Attn** | **10.3550 (0.1737)** | **15.3367 (0.1109)** | 3/5 | 5,184 |
| 3 | KIVI-INT | **8.9226 (0.0248)** | 13.9240 (0.0142) | 5/5 | 7,488 |
| 3 | **Riemann-Attn-NN** | 8.9362 (0.0264) | **13.8857 (0.0115)** | 5/5 | 7,488 |

## Repository Layout

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── scripts/
│   ├── colab_stage0b_fair.py              # Exploratory Qwen2.5-0.5B symmetric KV + Hadamard-rotated activations (Appendix B)
│   ├── colab_stage1_3b_kivi.py            # Stage 1 Qwen2.5-3B KIVI-layout 2/3-bit baseline & Riemann screening
│   ├── colab_stage1b_3b_pinned.py         # Stage 1b Qwen2.5-3B v1 main results (Pinned-c-Attn, Riemann-Attn-NN, Needle, latency)
│   └── colab_stage2_pythia14b.py          # Stage 2 pythia-1.4b cross-architecture protocol (Colab version)
├── notebooks/
│   ├── kaggle_stage2_pythia14b.ipynb      # Stage 2: pythia-1.4b (MHA) on Kaggle GPU T4 x2, incl. 5-seed stability
│   └── kaggle_stage3_qwen7b.ipynb         # Stage 3: Qwen2.5-7B (GQA) on Kaggle GPU T4 x2 (device_map="auto")
└── results/
    ├── stage0b_fair_results.json          # Raw Stage 0b metrics (Qwen2.5-0.5B)
    ├── stage1_3b_kivi_results.json        # Raw Stage 1 metrics (Qwen2.5-3B)
    ├── stage1b_3b_pinned_results.json     # Raw Stage 1b metrics (Qwen2.5-3B v1 main tables)
    ├── v2_cpu_screen_qwen05b_results.json # v2 Qwen2.5-0.5B CPU FP32 screening (2-bit, R=128 and R=0, sink tokens, 2K NIAH)
    ├── stage2_pythia14b_results.json      # Stage 2 raw metrics (pythia-1.4b)
    ├── stage2_pythia14b_results.md        # Stage 2 tables (pythia-1.4b)
    ├── stage3_qwen7b_results.json         # Stage 3 raw metrics (Qwen2.5-7B)
    └── stage3_qwen7b_results.md           # Stage 3 tables (Qwen2.5-7B)
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the quick local smoke test (synthetic GQA attention unit test + `Qwen/Qwen2.5-0.5B` preview, runs on CPU or GPU):
```bash
python3 scripts/colab_stage1b_3b_pinned.py --smoke
```

3. Reproduce the v1 **Stage 1b** `Qwen/Qwen2.5-3B` (FP16) results on a 16 GB GPU (e.g., Google Colab NVIDIA T4):
```bash
python3 scripts/colab_stage1b_3b_pinned.py --model Qwen/Qwen2.5-3B --seed 0 --out stage1b_3b_pinned_results
```

4. Reproduce **Stage 1** (additional baselines: `Clip-INT`, `NF-affine`, `Burr-Riemann` collapse check):
```bash
python3 scripts/colab_stage1_3b_kivi.py
```

5. Reproduce **Appendix B** (Stage 0b exploratory `Qwen/Qwen2.5-0.5B` symmetric KV & QuaRot Hadamard-rotated activations):
```bash
python3 scripts/colab_stage0b_fair.py
```

6. Reproduce v2 **Stage 2** (`EleutherAI/pythia-1.4b`, 5 calibration seeds): import
`notebooks/kaggle_stage2_pythia14b.ipynb` into Kaggle with Accelerator = GPU T4 x2 and Internet = ON, then run all cells.
The same protocol is available as a script:
```bash
python3 scripts/colab_stage2_pythia14b.py --smoke   # quick pythia-70m verification
python3 scripts/colab_stage2_pythia14b.py           # full pythia-1.4b on GPU
```

7. Reproduce v2 **Stage 3** (`Qwen/Qwen2.5-7B`, FP16): import `notebooks/kaggle_stage3_qwen7b.ipynb` into
Kaggle with Accelerator = GPU T4 x2 and Internet = ON, then run all cells. The FP16 weights (~15.2 GB)
are split across both T4 GPUs with `device_map="auto"`.

## License

MIT License (see `LICENSE`).
