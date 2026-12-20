# Endpoint-Preserving, Attention-Calibrated Quantization for 2–3-Bit KV Caches

Official reproducible code and raw result logs for **arXiv v1**:
*Endpoint-Preserving, Attention-Calibrated Quantization for 2–3-Bit KV Caches* (Meng Xie, December 2026).

## Repository Layout

```
endpoint_kv_quant_code_v1/
├── README.md
├── requirements.txt
├── LICENSE
├── scripts/
│   ├── colab_stage0b_fair.py         # Exploratory Qwen2.5-0.5B symmetric KV + Hadamard-rotated activations (Appendix B)
│   ├── colab_stage1_3b_kivi.py       # Stage 1 Qwen2.5-3B KIVI-layout 2/3-bit baseline & Riemann screening
│   ├── colab_stage1b_3b_pinned.py    # Stage 1b Qwen2.5-3B main results (Pinned-c-Attn, Riemann-Attn-NN, Needle, latency)
│   └── colab_stage2_pythia14b.py     # Planned v2 cross-architecture validation (EleutherAI/pythia-1.4b + 5 seeds)
└── results/
    ├── stage0b_fair_results.json     # Raw Stage 0b metrics (Qwen2.5-0.5B)
    ├── stage1_3b_kivi_results.json   # Raw Stage 1 metrics (Qwen2.5-3B)
    └── stage1b_3b_pinned_results.json # Raw Stage 1b metrics (Qwen2.5-3B main paper tables)
```

## Quick Start (Google Colab T4 or Local GPU/CPU)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the quick local smoke test (synthetic GQA attention unit test + `Qwen/Qwen2.5-0.5B` preview, runs on CPU or GPU):
```bash
python3 scripts/colab_stage1b_3b_pinned.py --smoke
```

3. Reproduce the main **Stage 1b** `Qwen/Qwen2.5-3B` (FP16) results on a 16 GB GPU (e.g., Google Colab NVIDIA T4; ~13.7 min, peak 6.72 GB VRAM):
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

6. Run **Stage 2** (planned v2 cross-architecture validation on `EleutherAI/pythia-1.4b` with 5 calibration seeds):
```bash
python3 scripts/colab_stage2_pythia14b.py --smoke   # quick pythia-70m verification
python3 scripts/colab_stage2_pythia14b.py           # full pythia-1.4b on GPU
```

## Key Verified Results (`Qwen/Qwen2.5-3B`, FP16, `R=128`, `G=128`)

| Bits | Method | WT2 Test PPL (ΔNLL) | C4 Val PPL (ΔNLL) | 8K Needle (5 trials) | Quant. KV B/tok |
|---|---|---|---|---|---|
| FP16 | Unquantized | 8.7037 (0.0000) | 13.7271 (0.0000) | 5/5 | 36,864 |
| 2 | KIVI-INT | 11.0190 (0.2359) | 16.6694 (0.1942) | 3/5 | 5,184 |
| 2 | **Pinned-c-Attn** | **10.3550 (0.1737)** | **15.3367 (0.1109)** | 3/5 | 5,184 |
| 3 | KIVI-INT | **8.9226 (0.0248)** | 13.9240 (0.0142) | 5/5 | 7,488 |
| 3 | **Riemann-Attn-NN** | 8.9362 (0.0264) | **13.8857 (0.0115)** | 5/5 | 7,488 |

## License

MIT License (see `LICENSE`).
