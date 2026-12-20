# Stage 5 - Qwen/Qwen2.5-7B LongBench, 2-bit KV-cache quantization (R=128, G=128)

- Model: Qwen/Qwen2.5-7B (torch.float16), platform: Kaggle GPU T4 x2
- Codebooks: Stage 3 exact 2-bit K/V codebooks calibrated on WikiText-2 train only (zero LongBench leakage)
- Samples: first 40 examples per task with prompt >= 1024 tokens; middle truncation to 4096 tokens; greedy decoding
- Tasks completed: 4/4 (qasper, hotpotqa, triviaqa, lcc)

| Method | qasper (QA F1) | hotpotqa (QA F1) | triviaqa (QA F1) | lcc (Code Sim) | Avg |
|---|---|---|---|---|---|
| FP16 | 14.93 | 19.62 | 87.75 | 79.10 | 50.35 |
| KIVI-INT | 13.09 | 23.51 | 77.85 | 56.45 | 42.72 |
| LloydMax-Asym | 12.73 | 17.96 | 55.28 | 73.83 | 39.95 |
| Pinned-c-MSE | 13.65 | 31.49 | 81.50 | 50.02 | 44.16 |
| Pinned-c-Attn | 14.79 | 33.37 | 83.84 | 58.55 | 47.64 |

| Task | examples | mean prompt tokens | truncated | max_new_tokens |
|---|---|---|---|---|
| qasper | 40 | 3900 | 28 | 64 |
| hotpotqa | 40 | 4033 | 38 | 32 |
| triviaqa | 40 | 3952 | 35 | 32 |
| lcc | 40 | 2627 | 7 | 64 |

## Codebooks used (z-domain, Stage 3 WikiText-2-train calibration)

- KIVI-INT: K levels [-1.0, -0.333333, 0.333333, 1.0] thr [-0.666667, -0.0, 0.666667]; V levels [-1.0, -0.333333, 0.333333, 1.0] thr [-0.666667, -0.0, 0.666667]
- LloydMax-Asym: K levels [-0.632188, -0.192999, 0.191186, 0.63143] thr [-0.412593, -0.000906, 0.411308]; V levels [-0.597795, -0.186964, 0.170588, 0.588363] thr [-0.392379, -0.008188, 0.379475]
- Pinned-c-MSE: K levels [-1.0, -0.27, 0.27, 1.0] thr [-0.635, 0.0, 0.635]; V levels [-1.0, -0.26, 0.26, 1.0] thr [-0.63, 0.0, 0.63]
- Pinned-c-Attn: K levels [-1.0, -0.29, 0.29, 1.0] thr [-0.645, 0.0, 0.645]; V levels [-1.0, -0.27, 0.27, 1.0] thr [-0.635, 0.0, 0.635]

## Runtime

- qasper/FP16: 389 s
- qasper/KIVI-INT: 353 s
- qasper/LloydMax-Asym: 317 s
- qasper/Pinned-c-MSE: 315 s
- qasper/Pinned-c-Attn: 296 s
- hotpotqa/FP16: 239 s
- hotpotqa/KIVI-INT: 234 s
- hotpotqa/LloydMax-Asym: 264 s
- hotpotqa/Pinned-c-MSE: 195 s
- hotpotqa/Pinned-c-Attn: 208 s
- triviaqa/FP16: 265 s
- triviaqa/KIVI-INT: 292 s
- triviaqa/LloydMax-Asym: 284 s
- triviaqa/Pinned-c-MSE: 291 s
- triviaqa/Pinned-c-Attn: 284 s
- lcc/FP16: 324 s
- lcc/KIVI-INT: 345 s
- lcc/LloydMax-Asym: 348 s
- lcc/Pinned-c-MSE: 332 s
- lcc/Pinned-c-Attn: 345 s
- GPU memory: {"cuda:0": {"max_allocated_GB": 8.37, "max_reserved_GB": 8.674}, "cuda:1": {"max_allocated_GB": 8.063, "max_reserved_GB": 8.361}}
- Elapsed: 6052 s
