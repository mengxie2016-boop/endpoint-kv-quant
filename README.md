# Endpoint-Preserving Quantization for 2–3-Bit KV Caches

Reproducible code, Kaggle notebooks, and raw result logs for **v3** of
*Endpoint-Preserving Quantization for 2–3-Bit KV Caches* (Meng Xie, December 2026).

Code archive (v1 release): [Zenodo DOI 10.5281/zenodo.25456054](https://doi.org/10.5281/zenodo.25456054)

v2 extended the v1 evaluation (`Qwen/Qwen2.5-3B`) to additional models covering grouped-query
attention (GQA) and multi-head attention (MHA). v3 adds `mistralai/Mistral-Nemo-Base-2407`
(12.25B parameters, Mistral GQA 4x), a third model family:

| Model | Attention | Layers | Q heads | KV heads | Head dim | Precision | Platform |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B` | GQA (7x) | 24 | 14 | 2 | 64 | FP32 | CPU |
| `Qwen/Qwen2.5-3B` | GQA (8x) | 36 | 16 | 2 | 128 | FP16 | GPU |
| `EleutherAI/pythia-1.4b` | MHA | 24 | 16 | 16 | 128 | FP16 | Kaggle T4 x2 |
| `Qwen/Qwen2.5-7B` | GQA (7x) | 28 | 28 | 4 | 128 | FP16 | Kaggle T4 x2 |
| `mistralai/Mistral-Nemo-Base-2407` | GQA (4x) | 40 | 32 | 8 | 128 | FP16 | Kaggle T4 x2 |

All codebooks are calibrated on WikiText-2 `train` only. The KV layout follows KIVI
(per-channel keys, per-token values, group size `G=128`, with the most recent `R` tokens kept in FP16
unless stated otherwise). `L_quant = PPL_q - PPL_fp`; "reduction vs KIVI" denotes
`1 - L_quant(method) / L_quant(KIVI)`, i.e. the fraction of the KIVI quantization loss removed.

## v3 Key Results: `mistralai/Mistral-Nemo-Base-2407` (12.25B, FP16, 4 x 2048 tokens)

The FP16 weights (24,495,564,800 bytes) are split across two T4 GPUs with `device_map="auto"`.
The full run took 1367.9 s.

### 2-bit, WikiText-2 test

| Method | `R=128` PPL | `R=128` reduction vs KIVI | `R=0` PPL | `R=0` reduction vs KIVI |
|---|---|---|---|---|
| FP16 | 6.4016 | — | 6.4016 | — |
| KIVI-INT | 7.2531 | +0.0% | 9.3781 | +0.0% |
| LloydMax-Asym (unpinned) | 7.6669 | -48.6% | **8.5629** | +27.4% |
| Riemann-TailMatched | 7.2886 | -4.2% | 8.9480 | +14.5% |
| Riemann-NN | 7.1581 | +11.2% | 9.0483 | +11.1% |
| Pinned-c-MSE | 7.1561 | +11.4% | 8.9875 | +13.1% |
| Pinned-c-Tail | **7.1521** | +11.9% | 8.9863 | +13.2% |
| Pinned-c-Attn | 7.3131 | -7.0% | 10.1718 | -26.7% |

At 2-bit, the calibrated inner levels are `c_K = 0.27`, `c_V = 0.25` for `Pinned-c-MSE`
and `c_K = 0.27`, `c_V = 0.26` for `Pinned-c-Tail`. `Pinned-c-Attn` selects `c_K = 0.10`, `c_V = 0.26`
from the grid `linspace(0.05, 0.95, 91)` and is worse than KIVI-INT on WikiText-2 test at both
`R=128` and `R=0`, whereas the MSE-calibrated endpoint-preserving codebooks remain better than KIVI-INT.
As on `Qwen2.5-7B`, the unpinned `LloydMax-Asym` codebook is worse than KIVI-INT at 2-bit `R=128`
but better than every endpoint-preserving variant at 2-bit `R=0`.

### 3-bit, WikiText-2 test

| Method | `R=128` PPL | `R=128` reduction vs KIVI | `R=0` PPL | `R=0` reduction vs KIVI |
|---|---|---|---|---|
| FP16 | 6.4016 | — | 6.4016 | — |
| KIVI-INT | 6.5118 | +0.0% | 6.6911 | +0.0% |
| LloydMax-Asym (unpinned) | 6.6673 | -141.1% | 6.7494 | -20.1% |
| Riemann-TailMatched | **6.4965** | +13.9% | not evaluated | — |
| Pinned-LM-MSE | 6.5105 | +1.2% | **6.6611** | +10.4% |
| Pinned-LM-Tail | 6.5230 | -10.1% | 6.6916 | -0.2% |
| Riemann-Attn-NN | 6.5247 | -11.7% | 6.6686 | +7.8% |

As on `Qwen2.5-7B`, 3-bit KIVI-INT is already close to FP16 at `R=128` (6.5118 vs 6.4016), so the
absolute differences among methods are small.

### Cross-dataset evaluation (`R=128`)

| Dataset | Bits | FP16 | KIVI-INT | LloydMax-Asym | Best endpoint-preserving | Other endpoint-preserving |
|---|---|---|---|---|---|---|
| WikiText-2 valid | 2 | 4.1775 | 4.5648 | 4.6787 | **4.5230** (`Riemann-NN`) | 4.5359 (`Pinned-c-MSE`); 4.6539 (`Pinned-c-Attn`) |
| C4 validation | 2 | 10.0846 | 10.9973 | **10.8799** | 10.9060 (`Pinned-c-MSE`) | 10.9258 (`Pinned-c-Attn`); 10.9675 (`Riemann-NN`) |
| C4 validation | 3 | 10.0846 | **10.2191** | 10.2388 | 10.2205 (`Riemann-Attn-NN`) | 10.2263 (`Pinned-LM-Tail`) |

On C4 validation at 2-bit, all three endpoint-preserving variants improve on KIVI-INT
(`Pinned-c-MSE` +10.0%, `Pinned-c-Attn` +7.8%, `Riemann-NN` +3.3%), but the unpinned `LloydMax-Asym`
codebook is slightly better still (10.8799, +12.9%). On C4 validation at 3-bit, KIVI-INT remains best.

### Retrieval and system metrics

- Needle-in-a-Haystack passkey exact match at `L=2048` and `L=4096`: 5/5 for FP16, KIVI-INT,
  `LloydMax-Asym`, `Riemann-NN`, `Pinned-c-Attn`, and `Pinned-c-Tail` at 2-bit, and for KIVI-INT,
  `Pinned-LM-Tail`, and `Riemann-Attn-NN` at 3-bit (`L=4096`).
- Theoretical KV memory: FP16 163,840 B/token; 2-bit 23,040 B/token (7.11x); 3-bit 33,280 B/token (4.92x).
- Decode latency (prefill 2048, 64 generated tokens): FP16 143.36 ms/token, KIVI-INT 2-bit 143.28 ms/token,
  Pinned-LUT 2-bit 143.31 ms/token (+0.03 ms/token vs KIVI-INT), Pinned-LUT 3-bit 143.35 ms/token.

## Stage 5: LongBench Downstream Evaluation (`Qwen/Qwen2.5-7B`, 2-bit, `R=128`, `G=128`)

Downstream check on four LongBench tasks (Qasper, HotpotQA, TriviaQA: QA F1; LCC: code edit
similarity) run on Kaggle GPU T4 x2 (6052 s total).

Protocol:
- Methods: FP16, `KIVI-INT`, `LloydMax-Asym` (unpinned), `Pinned-c-MSE` (`EP2-MSE`; K c=0.27, V c=0.26),
  `Pinned-c-Attn` (`EP2-Attn`; K c=0.29, V c=0.27).
- Codebooks: the exact 2-bit Stage 3 `Qwen2.5-7B` codebooks calibrated on WikiText-2 `train` only
  (no LongBench calibration).
- Official LongBench prompt templates (base model, no chat template), middle truncation to 4096 tokens,
  greedy decoding, 64 new tokens for Qasper/LCC and 32 for HotpotQA/TriviaQA, official LongBench scorers.
- Subset: the first 40 examples per task (file order) whose prompt has at least 1024 tokens.
  This is a subset (LongBench has 200 examples per QA task and 500 for LCC), so absolute scores
  are not comparable to full-set LongBench results.
- Mean prompt tokens after truncation / prompts middle-truncated: Qasper 3900 / 28, HotpotQA 4033 / 38,
  TriviaQA 3952 / 35, LCC 2627 / 7.

| Method | Qasper (QA F1) | HotpotQA (QA F1) | TriviaQA (QA F1) | LCC (Code Sim) | Avg |
|---|---|---|---|---|---|
| FP16 | **14.93** | 19.62 | **87.75** | **79.10** | **50.35** |
| KIVI-INT | 13.09 | 23.51 | 77.85 | 56.45 | 42.72 |
| LloydMax-Asym | 12.73 | 17.96 | 55.28 | 73.83 | 39.95 |
| Pinned-c-MSE | 13.65 | 31.49 | 81.50 | 50.02 | 44.16 |
| Pinned-c-Attn | 14.79 | **33.37** | 83.84 | 58.55 | 47.64 |

Observations:
- FP16 has the highest official average (50.35); among quantized methods `Pinned-c-Attn` is highest (47.64),
  ahead of `Pinned-c-MSE` (44.16), KIVI-INT (42.72), and `LloydMax-Asym` (39.95).
- On LCC, `LloydMax-Asym` (73.83) beats both pinned variants (58.55, 50.02), and KIVI-INT (56.45) beats
  `Pinned-c-MSE` (50.02).
- On HotpotQA, KIVI-INT, `Pinned-c-MSE`, and `Pinned-c-Attn` score above FP16. Inspection of the saved
  per-example predictions shows that the base model often continues after the short answer with a new line
  of prompt-like text; the official scorer keeps this text for Qasper and HotpotQA, lowering precision.
  FP16 continues on 18/40 HotpotQA outputs vs 4/40 (`Pinned-c-MSE`) and 8/40 (`Pinned-c-Attn`), and on
  39/40 Qasper outputs.
- Diagnostic only (not the official protocol): scoring only the first line of Qasper and HotpotQA outputs
  gives Qasper 43.85 / 20.91 / 24.81 / 23.42 / 22.36 and HotpotQA 36.17 / 31.51 / 33.00 / 33.30 / 40.43
  (FP16 / KIVI-INT / LloydMax-Asym / Pinned-c-MSE / Pinned-c-Attn). Under this diagnostic, only
  `Pinned-c-Attn` stays above FP16 on HotpotQA (+4.26, paired bootstrap 95% CI [-2.76, +12.26]),
  and FP16 leads Qasper by about 19-23 points.
- With 40 examples per task, paired bootstrap intervals are wide.

The JSON file stores every per-example prediction, reference answer, and score.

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

## Stage 5 Downstream Evaluation: LongBench Subset (`Qwen/Qwen2.5-7B`, 2-bit, `R=128`)

Exploratory subset check on four LongBench tasks (`qasper`, `hotpotqa`, `triviaqa`, `lcc`; first `n=40` examples in file order with prompt length `>= 1,024` tokens, indices `0..39`, middle-truncated to `4,096` tokens, greedy decoding, base model without chat template). All codebooks are the exact WikiText-2 `train`-calibrated 2-bit `Qwen2.5-7B` codebooks (`Pinned-c-MSE`: `c_K=0.27, c_V=0.26`; `Pinned-c-Attn`: `c_K=0.29, c_V=0.27`).

| Method | Qasper (QA F1) | HotpotQA (QA F1) | TriviaQA (QA F1) | LCC (Code Sim) | Unweighted Desc. Avg |
|---|---|---|---|---|---|
| FP16 | **14.93** (1st-line: 43.85) | 19.62 (1st-line: 36.17) | **87.75** | **79.10** | **50.35** |
| KIVI-INT | 13.09 (20.91) | 23.51 (31.51) | 77.85 | 56.45 | 42.73 |
| LloydMax-Asym | 12.73 (24.81) | 17.96 (33.00) | 55.28 | 73.83 | 39.95 |
| Pinned-c-MSE (`EP2-MSE`) | 13.65 (23.42) | 31.49 (33.30) | 81.50 | 50.02 | 44.17 |
| Pinned-c-Attn (`EP2-Attn`) | 14.79 (22.36) | **33.37** (40.43) | 83.84 | 58.55 | 47.64 |

Key paired percentile bootstrap 95% CIs (10,000 resamples of the 40 example indices, `numpy.random.default_rng(42)` re-initialized for each comparison, the same indices applied to both methods, 2.5th/97.5th percentiles; ties are exact per-example score equality; nominal intervals, not adjusted for multiple comparisons; `n=40`):
- **TriviaQA**: `EP2-Attn` and `EP2-MSE` significantly beat `LloydMax-Asym` (`+28.56 [+18.08, +39.38]` and `+26.22 [+15.15, +37.56]`); differences vs `KIVI-INT` cross zero (`+6.00 [-2.99, +15.57]`, `+3.65 [-3.26, +11.49]`). `KIVI-INT` itself falls significantly below FP16 (`-9.90* [-20.30, -0.07]`, 1 win / 31 ties / 8 losses), whereas `EP2-Attn` and `EP2-MSE` do not.
- **LCC**: `LloydMax-Asym` significantly outperforms `KIVI-INT` (`+17.38 [+6.33, +28.55]`), `EP2-Attn` (`+15.28 [+4.40, +26.12]`), and `EP2-MSE` (`+23.80 [+14.12, +33.43]`); `EP2-MSE` is numerically weakest (`50.02` vs `KIVI-INT 56.45`, `-6.42 [-17.30, +5.10]`).
- **HotpotQA**: Under post-hoc first-line rescoring, `KIVI-INT` (`-4.66 [-14.16, +3.87]`) and `EP2-MSE` (`-2.87 [-10.71, +4.90]`) fall below FP16 (consistent with FP16 multi-line continuation), while `EP2-Attn` remains numerically above FP16 (`+4.26 [-2.76, +12.26]`, not statistically significant).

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
│   ├── kaggle_stage3_qwen7b.ipynb         # Stage 3: Qwen2.5-7B (GQA) on Kaggle GPU T4 x2 (device_map="auto")
│   ├── kaggle_stage4_12b.ipynb            # Stage 4: Mistral-Nemo-Base-2407 (12.25B, GQA 4x) on Kaggle GPU T4 x2 (device_map="auto")
│   └── kaggle_stage5_longbench.ipynb      # Stage 5: Qwen2.5-7B LongBench subset (4 tasks, 2-bit, R=128) on Kaggle GPU T4 x2
└── results/
    ├── stage0b_fair_results.json          # Raw Stage 0b metrics (Qwen2.5-0.5B)
    ├── stage1_3b_kivi_results.json        # Raw Stage 1 metrics (Qwen2.5-3B)
    ├── stage1b_3b_pinned_results.json     # Raw Stage 1b metrics (Qwen2.5-3B v1 main tables)
    ├── v2_cpu_screen_qwen05b_results.json # v2 Qwen2.5-0.5B CPU FP32 screening (2-bit, R=128 and R=0, sink tokens, 2K NIAH)
    ├── stage2_pythia14b_results.json      # Stage 2 raw metrics (pythia-1.4b)
    ├── stage2_pythia14b_results.md        # Stage 2 tables (pythia-1.4b)
    ├── stage3_qwen7b_results.json         # Stage 3 raw metrics (Qwen2.5-7B)
    ├── stage3_qwen7b_results.md           # Stage 3 tables (Qwen2.5-7B)
    ├── stage4_mistral_nemo_12b_results.json  # Stage 4 raw metrics (Mistral-Nemo-Base-2407)
    ├── stage4_mistral_nemo_12b_results.md    # Stage 4 tables (Mistral-Nemo-Base-2407)
    ├── stage5_qwen7b_longbench_results.json  # Stage 5 LongBench subset raw metrics and per-example predictions (Qwen2.5-7B)
    └── stage5_qwen7b_longbench_results.md    # Stage 5 LongBench subset tables (Qwen2.5-7B)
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

8. Reproduce v3 **Stage 4** (`mistralai/Mistral-Nemo-Base-2407`, FP16): import `notebooks/kaggle_stage4_12b.ipynb` into
Kaggle with Accelerator = GPU T4 x2 and Internet = ON, then run all cells. The FP16 weights (~24.5 GB)
are split across both T4 GPUs with `device_map="auto"`.

9. Reproduce **Stage 5** (`Qwen/Qwen2.5-7B` LongBench subset, 2-bit): import `notebooks/kaggle_stage5_longbench.ipynb` into
Kaggle with Accelerator = GPU T4 x2 and Internet = ON, then run all cells. The notebook downloads the LongBench
`data.zip` from Hugging Face; the raw LongBench data files are not stored in this repository.

## License

MIT License (see `LICENSE`).
