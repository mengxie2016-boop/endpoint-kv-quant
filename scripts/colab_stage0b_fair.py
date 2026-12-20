#!/usr/bin/env python3
"""Stage-0b FAIR (100% identical 1-scalar absmax per-group budget) on Google Colab GPU:
Real-LLM WikiText-2 PPL on Qwen/Qwen2.5-0.5B comparing 16-entry (4-bit) & 8-entry (3-bit)
symmetric [-1, 1] LUT codebooks induced by analytical invertible companding maps:
  - U-Compand:           U(u) = (u / (1 + c*u))^(1/s),  U^-1(y) = y^s / (1 - c*y^s)
  - Lorentz-Rapidity:    T(u) = asinh(c * u^q),         T^-1(y) = (sinh(y) / c)^(1/q)
  - Riemann-TailMatched: T(u) = 1 - (1 + u/b)^(-a),     T^-1(y) = b * ((1 - y)^(-1/a) - 1)
against strict 1-scalar-per-group baselines:
  - Uniform-INT (symmetric L-level mid-riser, alpha=1.0)
  - Clip-INT    (symmetric L-level mid-riser, calibrated alpha)
  - FP4-E2M1+clip (4-bit only)
  - NF4+clip / NF3+clip
  - LloydMax+clip (1D Lloyd-Max oracle on calibration split)

Tracks:
  1. KV-cache 4-bit & 3-bit (K post-RoPE and V calibrated separately, group size 128)
  2. Activations W16A4 & W16A3 (all 7 linear projections, group size 128, unrotated & Hadamard/QuaRot)
"""
import json, math, time, itertools, os
import numpy as np
import torch
from scipy.stats import norm

T0 = time.time()
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B")
SEQ = 2048
GS = 128
N_CAL_SEQ = 4
MAX_TEST_SEQ = int(os.environ.get("MAX_TEST_SEQ", 32))  # 0 = full WikiText-2 test (~140 seqs)
OUT = os.environ.get("OUT", "stage0b_fair_results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# --- Analytical invertible odd companders on z in [-1, 1] -> exact L-entry symmetric LUT ---
def U_f(u, p):
    s, c = p
    return (u / (1.0 + c * u)) ** (1.0 / s)

def U_i(y, p):
    s, c = p
    w = y ** s
    if c > 0:
        w = np.minimum(w, (1.0 - 1e-7) / c)
    return w / (1.0 - c * w)

def L_f(u, p):
    c, q = p
    return np.arcsinh(c * (u ** q))

def L_i(y, p):
    c, q = p
    return (np.sinh(y) / c) ** (1.0 / q)

def R_f(u, p):
    a, b = p
    return 1.0 - (1.0 + u / b) ** (-a)

def R_i(y, p):
    a, b = p
    y = np.minimum(y, 1.0 - 1e-7)
    return b * ((1.0 - y) ** (-1.0 / a) - 1.0)

def compander_lut(fwd, inv, p, L):
    """Exact L-entry symmetric [-1, 1] LUT from mid-riser uniform grid in T-space."""
    ymax = float(fwd(1.0, p))
    half = L // 2
    yk = (np.arange(half, dtype=np.float64) + 0.5) / half * ymax
    pos = inv(yk, p)
    cb = np.concatenate([-pos[::-1], pos]).astype(np.float32)
    return cb

def one_step_centroid(z_flat, cb):
    """1-step calibration centroid correction: E[z | bin_k] on the L bins (still exact L-entry LUT!)."""
    bnd = 0.5 * (cb[1:] + cb[:-1])
    idx = np.searchsorted(bnd, z_flat)
    L = len(cb)
    sums = np.bincount(idx, weights=z_flat.astype(np.float64), minlength=L)
    cnt = np.bincount(idx, minlength=L)
    new_cb = np.where(cnt > 0, sums / np.maximum(cnt, 1), cb)
    return np.sort(new_cb).astype(np.float32)

COMP = {
    "U-Compand": (U_f, U_i, list(itertools.product([0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]))),
    "Lorentz-Rapidity": (L_f, L_i, list(itertools.product([0.2, 0.5, 1.0, 3.0, 10.0, 30.0], [0.35, 0.5, 0.75, 1.0, 1.5]))),
    "Riemann-TailMatched": (R_f, R_i, list(itertools.product([0.1, 0.25, 0.5, 1.0, 2.0], [0.02, 0.06, 0.15, 0.4, 1.0, 3.0]))),
}
ALPHAS_B = [round(0.35 + 0.05 * i, 3) for i in range(14)]  # 0.35 .. 1.00
ALPHAS_C = [0.55, 0.7, 0.85, 1.0]

def nf_codebook(bits):
    off = 0.9677083
    half = 2 ** (bits - 1)
    v1 = norm.ppf(np.linspace(off, 0.5, half + 1)[:-1]).tolist()
    v3 = (-norm.ppf(np.linspace(off, 0.5, half)[:-1])).tolist()
    v = np.sort(np.array(v1 + [0.0] + v3))
    return (v / v.max()).astype(np.float32)

NF = {4: nf_codebook(4), 3: nf_codebook(3)}
FP4 = (np.sort(np.array([0.0] + [s * v for v in [0.5, 1, 1.5, 2, 3, 4, 6] for s in (1, -1)])) / 6.0).astype(np.float32)

def uniform_lut(L):
    half = L // 2
    pos = (np.arange(half, dtype=np.float64) + 0.5) / half
    return np.concatenate([-pos[::-1], pos]).astype(np.float32)

def lloyd_max(s, k, iters=60):
    s = np.clip(s.ravel(), -1.0, 1.0).astype(np.float64)
    nb = 4096
    h, edges = np.histogram(s, bins=nb, range=(-1.0, 1.0))
    ctr = 0.5 * (edges[1:] + edges[:-1])
    cw = np.cumsum(h)
    cb = np.interp((np.arange(k) + 0.5) / k * cw[-1], cw, ctr)
    for _ in range(iters):
        bnd = np.concatenate([[-1.0], 0.5 * (cb[1:] + cb[:-1]), [1.0]])
        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, k - 1)
        sums = np.bincount(bi, weights=h * ctr, minlength=k)
        cnt = np.bincount(bi, weights=h, minlength=k)
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1), cb)
        if np.max(np.abs(new - cb)) < 1e-9:
            cb = new
            break
        cb = new
    return np.sort(cb).astype(np.float32)

class LUTQuant:
    """100% fair 1-scalar-per-group (absmax) L-entry LUT quantizer."""
    def __init__(self, alpha, cb_np, meta=None):
        self.alpha = float(alpha)
        self.cb = torch.tensor(cb_np, device=DEV, dtype=torch.float32)
        self.bnd = (self.cb[1:] + self.cb[:-1]) * 0.5
        self.meta = meta or {}
    def __call__(self, g):
        # g: [G, GS] float32
        a = g.abs().amax(1, keepdim=True).clamp(min=1e-12)
        sc = self.alpha * a
        z = (g / sc).clamp(-1.0, 1.0)
        idx = torch.bucketize(z.contiguous(), self.bnd)
        return self.cb[idx] * sc

def eval_lut_sse(cal_np, a, alpha, cb):
    sc = alpha * a
    z = np.clip(cal_np / sc, -1.0, 1.0)
    bnd = 0.5 * (cb[1:] + cb[:-1])
    q = cb[np.searchsorted(bnd, z)] * sc
    return float(((q - cal_np) ** 2).sum(dtype=np.float64))

def calibrate_fair(cal_np, bits):
    """Calibrate ALL methods strictly under 1-scalar absmax L-entry LUT budget."""
    L = 2 ** bits
    # Subsample calibration groups if huge for fast calibration
    if cal_np.shape[0] > 16384:
        rng = np.random.default_rng(42)
        cal_np = cal_np[rng.choice(cal_np.shape[0], 16384, replace=False)]
    a = np.maximum(np.abs(cal_np).max(1, keepdims=True), 1e-12)
    out = {}

    # 1. Uniform-INT (alpha=1.0)
    u_cb = uniform_lut(L)
    out["Uniform-INT"] = LUTQuant(1.0, u_cb)

    # 2. Clip-INT
    al_u = min(ALPHAS_B, key=lambda al: eval_lut_sse(cal_np, a, al, u_cb))
    out["Clip-INT"] = LUTQuant(al_u, u_cb)

    # 3. FP4-E2M1+clip (4-bit only)
    if bits == 4:
        al_fp4 = min(ALPHAS_B, key=lambda al: eval_lut_sse(cal_np, a, al, FP4))
        out["FP4-E2M1+clip"] = LUTQuant(al_fp4, FP4)

    # 4. NF4+clip / NF3+clip
    al_nf = min(ALPHAS_B, key=lambda al: eval_lut_sse(cal_np, a, al, NF[bits]))
    out[f"NF{bits}+clip"] = LUTQuant(al_nf, NF[bits])

    # 5. LloydMax+clip (oracle)
    best_lm = None
    for al in ALPHAS_B:
        cb = lloyd_max(np.clip(cal_np / (al * a), -1.0, 1.0), L)
        e = eval_lut_sse(cal_np, a, al, cb)
        if best_lm is None or e < best_lm[0]:
            best_lm = (e, al, cb)
    out["LloydMax+clip"] = LUTQuant(best_lm[1], best_lm[2])

    # 6. Analytical invertible companders (pure analytical LUT + 1-step centroid LUT)
    for name, (fwd, inv, grid) in COMP.items():
        bp = bc = None
        for p in grid:
            cb = compander_lut(fwd, inv, p, L)
            for al in ALPHAS_C:
                e = eval_lut_sse(cal_np, a, al, cb)
                if bp is None or e < bp[0]:
                    bp = (e, al, cb, p)
                z_flat = np.clip(cal_np / (al * a), -1.0, 1.0).ravel()
                cb1 = one_step_centroid(z_flat, cb)
                e1 = eval_lut_sse(cal_np, a, al, cb1)
                if bc is None or e1 < bc[0]:
                    bc = (e1, al, cb1, p)
        out[name] = LUTQuant(bp[1], bp[2], {"params": list(bp[3])})
        out[name + "+1c"] = LUTQuant(bc[1], bc[2], {"params": list(bc[3])})
    return out

def hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)
HAD = hadamard(GS).to(DEV)

# --- Load model & WikiText-2 ---
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained(MODEL)
dtype = torch.bfloat16 if (DEV == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if DEV == "cuda" else torch.float32)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(DEV).eval()
print(f"Loaded {MODEL} ({dtype} on {DEV}) in {time.time()-T0:.1f}s", flush=True)

def load_wt(split):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]

train_ids = load_wt("train")
test_ids = load_wt("test")
if MAX_TEST_SEQ > 0:
    test_ids = test_ids[: MAX_TEST_SEQ * SEQ]
cal_ids = train_ids[: N_CAL_SEQ * SEQ]
print(f"Tokens: cal={cal_ids.numel()} ({N_CAL_SEQ} seqs), test={test_ids.numel()} ({test_ids.numel()//SEQ} seqs)", flush=True)

LAYERS = model.model.layers
ACT_LINEARS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
def act_modules():
    for li, lyr in enumerate(LAYERS):
        for nm in ACT_LINEARS:
            mod = getattr(lyr.self_attn, nm, None) if nm in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(lyr.mlp, nm)
            yield (li, nm), mod

STATE = {"mode": None, "quant": None, "rot": "none", "collect": None}

def groups_act(x, rot):
    shp = x.shape
    g = x.reshape(-1, GS).float()
    if rot == "H":
        g = g @ HAD
    return g, shp

def ungroup_act(g, shp, rot):
    if rot == "H":
        g = g @ HAD.T
    return g.reshape(shp)

def subsample(g, n=2048):
    if g.shape[0] > n:
        g = g[torch.randperm(g.shape[0], device=g.device)[:n]]
    return g

def act_hook(key):
    def hook(mod, args):
        x = args[0]
        st = STATE
        if st["mode"] is None or not st["mode"].endswith("act"):
            return None
        g, shp = groups_act(x, st["rot"])
        if st["mode"].startswith("collect"):
            st["collect"].setdefault(st["rot"], []).append(subsample(g, 1024).cpu().numpy())
            return None
        q = st["quant"][key]
        return (ungroup_act(q(g), shp, st["rot"]).to(x.dtype),) + tuple(args[1:])
    return hook

def kv_groups(x):
    B, Hh, T, Dh = x.shape
    pad = (-T) % GS
    xp = torch.nn.functional.pad(x.float(), (0, 0, 0, pad)) if pad else x.float()
    g = xp.permute(0, 1, 3, 2).reshape(-1, GS)
    return g, (B, Hh, T, Dh, pad)

def kv_ungroup(g, meta):
    B, Hh, T, Dh, pad = meta
    xp = g.reshape(B, Hh, Dh, -1).permute(0, 1, 3, 2)
    return xp[:, :, :T, :]

class KVHooks:
    def __init__(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.ALL = ALL_ATTENTION_FUNCTIONS
        self.impl_name = getattr(model.config, "_attn_implementation", "sdpa")
        self.orig = self.ALL[self.impl_name]
    def __enter__(self):
        orig = self.orig
        def wrapped(module, query, key, value, *args, **kwargs):
            st = STATE
            if st["mode"] is not None and st["mode"].endswith("kv"):
                li = module.layer_idx
                outs = []
                for tag, t in (("K", key), ("V", value)):
                    g, meta = kv_groups(t)
                    if st["mode"].startswith("collect"):
                        st["collect"].setdefault(tag, []).append(subsample(g, 1024).cpu().numpy())
                        outs.append(t)
                    else:
                        outs.append(kv_ungroup(st["quant"][(li, tag)](g), meta).to(t.dtype))
                key, value = outs
            return orig(module, query, key, value, *args, **kwargs)
        self.ALL[self.impl_name] = wrapped
        return self
    def __exit__(self, *a):
        self.ALL[self.impl_name] = self.orig

handles = [mod.register_forward_pre_hook(act_hook(key)) for key, mod in act_modules()]

@torch.no_grad()
def eval_ppl(ids):
    n = ids.numel() // SEQ
    nll, cnt = 0.0, 0
    for i in range(n):
        x = ids[i * SEQ:(i + 1) * SEQ].unsqueeze(0).to(DEV)
        out = model(x, labels=x)
        nll += out.loss.float().item() * (SEQ - 1)
        cnt += SEQ - 1
    return math.exp(nll / cnt)

@torch.no_grad()
def collect(track):
    store = {}
    STATE.update(mode="collect_" + track, collect=store)
    for i in range(N_CAL_SEQ):
        x = cal_ids[i * SEQ:(i + 1) * SEQ].unsqueeze(0).to(DEV)
        if track == "act":
            for rot in ("none", "H"):
                STATE["rot"] = rot
                model(x)
        else:
            model(x)
    STATE.update(mode=None, collect=None)
    return {k: np.concatenate(v, 0).astype(np.float32) for k, v in store.items()}

def fixed_names(bits):
    return ["Uniform-INT", "Clip-INT", f"NF{bits}+clip"] + (["FP4-E2M1+clip"] if bits == 4 else [])

ppl_fp = eval_ppl(test_ids)
print(f"FP baseline PPL = {ppl_fp:.4f}  ({time.time()-T0:.1f}s)", flush=True)

rows = []
with KVHooks():
    # Track 1: KV-cache (separate LUTs for K and V — zero extra runtime cost!)
    cal_kv = collect("kv")
    for bits in (4, 3):
        qK = calibrate_fair(cal_kv["K"], bits)
        qV = calibrate_fair(cal_kv["V"], bits)
        for name in qK.keys():
            STATE.update(mode="quant_kv", quant={(li, "K"): qK[name] for li in range(len(LAYERS))} | {(li, "V"): qV[name] for li in range(len(LAYERS))})
            p = eval_ppl(test_ids)
            STATE["mode"] = None
            rows.append(dict(track="KV", bits=bits, rot="none", method=name, ppl=p, L_quant=math.log(p / ppl_fp)))
            print(f"KV   {bits}bit {name:26s} PPL={p:.4f}  L={math.log(p/ppl_fp):.5f}  ({time.time()-T0:.0f}s)", flush=True)

    # Track 2: Activations W16A4 & W16A3 (unrotated and Hadamard/QuaRot)
    cal_act = collect("act")
    for rot in ("none", "H"):
        STATE["rot"] = rot
        for bits in (4, 3):
            qA = calibrate_fair(cal_act[rot], bits)
            for name, q in qA.items():
                STATE.update(mode="quant_act", quant={key: q for key, _ in act_modules()})
                p = eval_ppl(test_ids)
                STATE["mode"] = None
                rows.append(dict(track="ACT", bits=bits, rot=rot, method=name, ppl=p, L_quant=math.log(p / ppl_fp)))
                print(f"ACT {rot:4s} {bits}bit {name:26s} PPL={p:.4f}  L={math.log(p/ppl_fp):.5f}  ({time.time()-T0:.0f}s)", flush=True)

COMP_NAMES = [n + t for n in COMP for t in ("", "+1c")]
lines = [
    "| track | bits | rot | FP PPL | best fixed baseline | PPL | best ours | PPL | LloydMax PPL | % loss recovered |",
    "|---|---|---|---|---|---|---|---|---|---|"
]
summary = []
for track, rot in (("KV", "none"), ("ACT", "none"), ("ACT", "H")):
    for bits in (4, 3):
        sel = [r for r in rows if r["track"] == track and r["rot"] == rot and r["bits"] == bits]
        by = {r["method"]: r for r in sel}
        bf = min(fixed_names(bits), key=lambda m: by[m]["ppl"])
        bo = min(COMP_NAMES, key=lambda m: by[m]["ppl"])
        lb, lo_ = by[bf]["L_quant"], by[bo]["L_quant"]
        rec = 100.0 * (lb - lo_) / lb if lb > 1e-9 else 0.0
        summary.append(dict(track=track, bits=bits, rot=rot, best_fixed=bf, ppl_fixed=by[bf]["ppl"],
                            best_ours=bo, ppl_ours=by[bo]["ppl"], ppl_lloyd=by["LloydMax+clip"]["ppl"],
                            recovered_pct=rec))
        lines.append(f"| {track} | {bits} | {rot} | {ppl_fp:.4f} | {bf} | {by[bf]['ppl']:.4f} | {bo} | {by[bo]['ppl']:.4f} | {by['LloydMax+clip']['ppl']:.4f} | {rec:+.1f}% |")

md = "\n".join(lines)
print("\n=== SUMMARY ===\n" + md)
json.dump({"model": MODEL, "ppl_fp": ppl_fp, "summary": summary, "rows": rows, "runtime_s": time.time() - T0},
          open(OUT + ".json", "w"), indent=2)
open(OUT + ".md", "w").write(md + "\n")
print(f"DONE in {time.time()-T0:.1f}s")
