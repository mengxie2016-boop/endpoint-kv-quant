#!/usr/bin/env python3
"""Stage 1: Qwen2.5-3B (FP16) TRUE streaming KIVI-layout KV-Cache quantization, 3-bit & 2-bit,
+ 4K/8K Needle-in-a-Haystack passkey retrieval.

Protocol (ChatGPT Round 4, strict reviewer-proof):
  * KIVI layout, identical for ALL methods:
      - K: per-channel, grouped along the token axis, group G=128 tokens  -> min/max per (head, channel, 128-token block)
      - V: per-token,  grouped along the channel axis, group G=128 channels -> min/max per (head, token, 128-channel group)
      - Residual window R=128: the newest tokens (at least R, fewer than G+R) stay FP16.
      - Affine normalization for ALL methods: c=(M+m)/2, r=(M-m)/2+1e-8, z=(x-c)/r in [-1,1], x_hat=c+r*z_hat.
        => every method stores exactly the same 2 FP16 scalars (m, M) per group => B + 32/128 = B + 0.25 bits/elem.
  * TRUE streaming: prefill/eval in chunks of 128 tokens through a DynamicCache subclass; every chunk's attention
    really reads the (fake-)quantized past KV cache. Logits are never taken from an un-quantized forward pass.
  * Calibration: WikiText-2 train 4x2048 tokens, exact KIVI-normalized z of the blocks that get quantized,
    K and V fitted separately, parameters shared across the whole model (no per-layer / per-head parameters).
  * Codebooks are defined as (reconstruction levels, decision thresholds) on z in [-1,1]; every method is a
    fixed LUT at inference (2^B levels), so storage is identical.

Methods (3-bit and 2-bit):
  KIVI-INT           affine uniform L=2^B levels linspace(-1,1,L), nearest-neighbour
  Clip-INT           uniform levels scaled by calibrated alpha<=1
  NF-affine          NormalFloat (NF3/NF2) scaled to [-1,1], calibrated alpha
  LloydMax-Sym       calibration-fitted symmetric Lloyd-Max (NN)
  LloydMax-Asym      calibration-fitted asymmetric Lloyd-Max (NN)
  Riemann-TailMatched  T(z)=sgn(z)F(|z|)/F(1), F(t)=1-(1+t/b)^-a  (p=1), uniform in T-space (companding thresholds)
  Burr-Riemann       same with F(t)=1-(1+(t/b)^p)^-a, p in {1,1.5,2}
  Riemann-NN/Burr-NN ablation: same reconstruction levels as the compander, but nearest-neighbour thresholds
  R=0 ablation       KIVI-INT, LloydMax-Asym, Riemann-TailMatched, Burr-Riemann with no FP16 residual
"""
import json, math, os, time, random
import numpy as np
import torch
from scipy.stats import norm

T0 = time.time()
SMOKE = os.environ.get("SMOKE", "0") == "1"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B")
OUT = os.environ.get("OUT", "stage1_3b_kivi_results")
G = 128            # KIVI group size
R_MAIN = 128       # residual window
CHUNK = 128        # streaming chunk size (= G)
SEQ = 2048
N_CAL_SEQ = 4
N_TEST_SEQ = int(os.environ.get("N_TEST_SEQ", 4))
N_X_SEQ = 2        # cross-dataset sequences
NEEDLE_LENS = [int(x) for x in os.environ.get("NEEDLE_LENS", "4096,8192").split(",")]
NEEDLE_DEPTHS = [float(x) for x in os.environ.get("NEEDLE_DEPTHS", "0.2,0.5,0.8").split(",")]
NEEDLE_GEN = 16
CAL_MAX = 250_000
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def elapsed():
    return f"({time.time()-T0:.0f}s)"

# ============================================================================
# 1. Scalar codebooks on z in [-1, 1]: levels + decision thresholds (numpy, calibration/definition)
# ============================================================================
def nn_thresholds(levels):
    levels = np.sort(np.asarray(levels, dtype=np.float64))
    return 0.5 * (levels[1:] + levels[:-1])

def uniform_levels(L):
    return np.linspace(-1.0, 1.0, L)

def nf_codebook(bits):
    off = 0.9677083
    half = 2 ** (bits - 1)
    v1 = norm.ppf(np.linspace(off, 0.5, half + 1)[:-1]).tolist()
    v3 = (-norm.ppf(np.linspace(off, 0.5, half)[:-1])).tolist()
    v = np.sort(np.array(v1 + [0.0] + v3))
    return v / v.max()

def lloyd_max(s, k, iters=100, sym=False):
    """1D Lloyd-Max on histogram of s in [-1,1]; sym=True enforces a point-symmetric codebook."""
    s = np.clip(np.asarray(s).ravel(), -1.0, 1.0).astype(np.float64)
    nb = 4096
    h, edges = np.histogram(s, bins=nb, range=(-1.0, 1.0))
    ctr = 0.5 * (edges[1:] + edges[:-1])
    h = h.astype(np.float64)
    cw = np.cumsum(h)
    cb = np.interp((np.arange(k) + 0.5) / k * cw[-1], cw, ctr)
    cb = np.sort(cb)
    if sym:
        cb = np.sort(0.5 * (cb - cb[::-1]))
    for _ in range(iters):
        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])
        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, k - 1)
        sums = np.bincount(bi, weights=h * ctr, minlength=k)
        cnt = np.bincount(bi, weights=h, minlength=k)
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1), cb)
        new = np.sort(new)
        if sym:
            new = np.sort(0.5 * (new - new[::-1]))
        if np.max(np.abs(new - cb)) < 1e-10:
            cb = new
            break
        cb = new
    return np.sort(cb)

# ---- normalized Burr / Riemann companders (odd, T(-1)=-1, T(0)=0, T(1)=1) ----
def burr_F(t, a, b, p):
    return 1.0 - (1.0 + (t / b) ** p) ** (-a)

def burr_T(z, a, b, p):
    A = burr_F(1.0, a, b, p)
    return np.sign(z) * burr_F(np.abs(z), a, b, p) / A

def burr_Tinv(u, a, b, p):
    A = burr_F(1.0, a, b, p)
    v = np.clip(A * np.abs(u), 0.0, 1.0 - 1e-12)
    return np.sign(u) * b * np.maximum((1.0 - v) ** (-1.0 / a) - 1.0, 0.0) ** (1.0 / p)

def compander_codebook(a, b, p, L, nn=False):
    """Companding quantizer: levels z_k = T^-1(u_k), u_k = linspace(-1,1,L).
    nn=False: thresholds t_k = T^-1(midpoint(u_k, u_{k+1}))  (true companding decision)
    nn=True : thresholds = midpoints of the reconstruction levels (Euclidean nearest neighbour)."""
    u = uniform_levels(L)
    levels = burr_Tinv(u, a, b, p)
    if nn:
        thr = nn_thresholds(levels)
    else:
        thr = burr_Tinv(0.5 * (u[1:] + u[:-1]), a, b, p)
    return np.sort(levels), np.sort(thr)

def apply_cb_np(z, levels, thr):
    return levels[np.searchsorted(thr, z, side="left")]

def sse_x_np(groups, levels, thr):
    """Sum of squared reconstruction error in ORIGINAL x space for groups [N, G] (vectorized)."""
    m = groups.min(1, keepdims=True); M = groups.max(1, keepdims=True)
    c = (M + m) / 2; r = (M - m) / 2 + 1e-8
    z = np.clip((groups - c) / r, -1.0, 1.0)
    zh = apply_cb_np(z, levels, thr)
    return float((((zh - z) * r) ** 2).sum(dtype=np.float64)), int(groups.size)

# ============================================================================
# 2. Torch quantizer (used inside the streaming cache)
# ============================================================================
class TQ:
    def __init__(self, levels, thr, name="", meta=None):
        self.levels_np = np.sort(np.asarray(levels, dtype=np.float64))
        self.thr_np = np.sort(np.asarray(thr, dtype=np.float64))
        self.levels = torch.tensor(self.levels_np, dtype=torch.float32, device=DEV)
        self.thr = torch.tensor(self.thr_np, dtype=torch.float32, device=DEV)
        self.name = name
        self.meta = meta or {}
    def qz(self, z):
        idx = torch.bucketize(z.contiguous(), self.thr)
        return self.levels[idx]

# ============================================================================
# 3. KIVI grouping:  K per-channel along tokens, V per-token along channels
# ============================================================================
def k_groups(kb):
    """kb [B,H,T,D] -> groups [N,Gk] each = one (b, head, channel) across Gk tokens."""
    B, H, T, D = kb.shape
    return kb.float().permute(0, 1, 3, 2).reshape(-1, T)

def k_ungroup(g, shape):
    B, H, T, D = shape
    return g.reshape(B, H, D, T).permute(0, 1, 3, 2)

def v_groups(vb, Gv):
    """vb [B,H,T,D] -> groups [N,Gv] each = Gv consecutive channels of one (b, head, token)."""
    B, H, T, D = vb.shape
    return vb.float().reshape(-1, Gv)

def v_ungroup(g, shape):
    return g.reshape(shape)

def affine_norm(g):
    m = g.amin(1, keepdim=True); M = g.amax(1, keepdim=True)
    c = (M + m) * 0.5
    r = (M - m) * 0.5 + 1e-8
    z = ((g - c) / r).clamp(-1.0, 1.0)
    return z, c, r

# ============================================================================
# 4. Streaming KIVI-layout cache (transformers 4.x list storage AND 5.x layer storage)
# ============================================================================
from transformers.cache_utils import DynamicCache

class KIVICompandCache(DynamicCache):
    """Fake-quantized streaming KV cache with the exact KIVI layout.
    qk / qv: TQ quantizers for K and V (None => FP16 / no quantization).
    collect: optional dict to record KIVI-normalized z of every block that becomes quantized.
    stats:   optional dict accumulating reconstruction SSE (x-space and z-space)."""
    def __init__(self, qk=None, qv=None, R=R_MAIN, G=G, collect=None, stats=None):
        super().__init__()
        self.qk, self.qv = qk, qv
        self.R, self.G = R, G
        self.n_quant = {}
        self.collect = collect
        self.stats = stats
        self.Gv = None

    # --- storage accessors compatible with transformers 4.x and 5.x ---
    def _get(self, i):
        if hasattr(self, "layers"):
            return self.layers[i].keys, self.layers[i].values
        return self.key_cache[i], self.value_cache[i]

    def _set(self, i, k, v):
        if hasattr(self, "layers"):
            self.layers[i].keys, self.layers[i].values = k, v
        else:
            self.key_cache[i], self.value_cache[i] = k, v

    def _quant_block(self, x, kind):
        if kind == "K":
            g = k_groups(x); q = self.qk
        else:
            D = x.shape[-1]
            if self.Gv is None:
                self.Gv = self.G if D % self.G == 0 else (D if D < self.G else math.gcd(D, self.G))
            g = v_groups(x, self.Gv); q = self.qv
        z, c, r = affine_norm(g)
        if self.collect is not None:
            self.collect.setdefault(kind, []).append(z.reshape(-1).detach().float().cpu())
        if q is None:
            return x
        zh = q.qz(z)
        gh = c + r * zh
        if self.stats is not None:
            st = self.stats.setdefault(kind, [0.0, 0.0, 0])
            st[0] += float(((gh - g) ** 2).sum()); st[1] += float(((zh - z) ** 2).sum()); st[2] += g.numel()
        gh = gh.to(x.dtype)
        return k_ungroup(gh, tuple(x.shape)) if kind == "K" else v_ungroup(gh, tuple(x.shape))

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        k, v = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if k is None:  # some versions return None; fetch from storage
            k, v = self._get(layer_idx)
        T = k.shape[-2]
        nq = self.n_quant.get(layer_idx, 0)
        changed = False
        k = k.clone(); v = v.clone()
        # quantize every completed G-token block that lies entirely outside the newest R tokens
        while (T - nq) - self.R >= self.G:
            s, e = nq, nq + self.G
            k[:, :, s:e, :] = self._quant_block(k[:, :, s:e, :], "K")
            v[:, :, s:e, :] = self._quant_block(v[:, :, s:e, :], "V")
            nq = e
            changed = True
        self.n_quant[layer_idx] = nq
        if changed or True:
            self._set(layer_idx, k, v)
        return k, v

    def quantized_fraction(self, layer_idx=0):
        k, _ = self._get(layer_idx)
        T = k.shape[-2]
        return self.n_quant.get(layer_idx, 0), T

# ============================================================================
# 5. Model
# ============================================================================
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

if SMOKE:
    cfg = Qwen2Config(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=1000, max_position_embeddings=32768)
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).to(DEV).float().eval()
    tok = None
    DTYPE = torch.float32
else:
    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = dict(attn_implementation="sdpa")
    try:
        if DEV == "cuda":
            model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda", **kw).eval()
        else:
            model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=torch.float32, **kw).eval()
    except TypeError:
        model = Qwen2ForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if DEV == "cuda" else torch.float32,
                                                 device_map="cuda" if DEV == "cuda" else None, **kw).eval()
    DTYPE = torch.float16 if DEV == "cuda" else torch.float32
NLAYERS = model.config.num_hidden_layers
HEAD_DIM = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
print(f"Loaded {MODEL if not SMOKE else 'tiny random Qwen2'} ({DTYPE} on {DEV}), layers={NLAYERS}, head_dim={HEAD_DIM} {elapsed()}", flush=True)

def mem_log(tag):
    if DEV == "cuda":
        print(f"[mem] {tag}: max_allocated={torch.cuda.max_memory_allocated()/1e9:.2f} GB, "
              f"max_memory_reserved={torch.cuda.max_memory_reserved()/1e9:.2f} GB", flush=True)

def fwd(ids, cache):
    with torch.no_grad():
        try:
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        except TypeError:
            out = model(input_ids=ids, cache=cache, use_cache=True)
    return out.logits

# ============================================================================
# 6. Data
# ============================================================================
def _load_wt(split):
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    except Exception as e:
        import pandas as pd
        df = pd.read_parquet(f"/workspace/uspace_frontier/wt/{split}.parquet")
        return tok("\n\n".join(df["text"].tolist()), return_tensors="pt").input_ids[0]

if SMOKE:
    g_ = torch.Generator().manual_seed(1)
    train_ids = torch.randint(0, 1000, (N_CAL_SEQ * SEQ,), generator=g_)
    test_ids = torch.randint(0, 1000, (N_TEST_SEQ * SEQ,), generator=g_)
    filler_ids = torch.randint(0, 1000, (20000,), generator=g_)
    xdata = {"synthetic-xdomain": torch.randint(0, 1000, (N_X_SEQ * SEQ,), generator=g_)}
else:
    train_ids = _load_wt("train")
    test_ids = _load_wt("test")
    filler_ids = train_ids
    xdata = {}
    try:
        xdata["wikitext-2-valid"] = _load_wt("validation")[: N_X_SEQ * SEQ]
    except Exception as e:
        print("wikitext validation unavailable:", e)
    try:
        from datasets import load_dataset
        c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        txt, ntok = [], 0
        for ex in c4:
            txt.append(ex["text"])
            ntok += len(ex["text"]) // 3
            if ntok > N_X_SEQ * SEQ * 2:
                break
        c4_ids = tok("\n\n".join(txt), return_tensors="pt").input_ids[0]
        if c4_ids.numel() >= N_X_SEQ * SEQ:
            xdata["c4-validation"] = c4_ids[: N_X_SEQ * SEQ]
    except Exception as e:
        print("C4 streaming unavailable (skipped):", repr(e)[:200])
cal_ids = train_ids[: N_CAL_SEQ * SEQ]
test_ids = test_ids[: N_TEST_SEQ * SEQ]
print(f"Tokens: cal={cal_ids.numel()} test={test_ids.numel()} xdomain={ {k: v.numel() for k, v in xdata.items()} } {elapsed()}", flush=True)

# ============================================================================
# 7. TRUE streaming evaluation
# ============================================================================
def make_cache(qk=None, qv=None, R=R_MAIN, collect=None, stats=None):
    return KIVICompandCache(qk=qk, qv=qv, R=R, G=G, collect=collect, stats=stats)

@torch.no_grad()
def stream_nll(ids_1d, qk=None, qv=None, R=R_MAIN, stats=None):
    """Chunked streaming teacher forcing. logits at position t (computed while attending to the quantized
    past cache) predict token t+1."""
    ids = ids_1d.to(DEV)
    L = ids.numel()
    cache = make_cache(qk, qv, R, stats=stats)
    nll, cnt, prev_last = 0.0, 0, None
    for s in range(0, L, CHUNK):
        chunk = ids[s:s + CHUNK].unsqueeze(0)
        logits = fwd(chunk, cache)[0].float()
        C = chunk.shape[1]
        if prev_last is not None:
            nll += float(torch.nn.functional.cross_entropy(prev_last.unsqueeze(0), chunk[0, :1])); cnt += 1
        if C > 1:
            nll += float(torch.nn.functional.cross_entropy(logits[:-1], chunk[0, 1:], reduction="sum")); cnt += C - 1
        prev_last = logits[-1]
    return nll, cnt, cache

def eval_ppl(ids, n_seq, seq_len, qk=None, qv=None, R=R_MAIN, stats=None):
    nll, cnt = 0.0, 0
    last = None
    for i in range(n_seq):
        a, c, last = stream_nll(ids[i * seq_len:(i + 1) * seq_len], qk, qv, R, stats)
        nll += a; cnt += c
    return math.exp(nll / cnt), last

@torch.no_grad()
def full_forward_ppl(ids_1d):
    x = ids_1d.unsqueeze(0).to(DEV)
    logits = model(input_ids=x).logits[0].float()
    return math.exp(float(torch.nn.functional.cross_entropy(logits[:-1], x[0, 1:])))

# ============================================================================
# 8. Calibration
# ============================================================================
@torch.no_grad()
def collect_calibration():
    col = {}
    for i in range(N_CAL_SEQ):
        ids = cal_ids[i * SEQ:(i + 1) * SEQ].to(DEV)
        cache = make_cache(None, None, R_MAIN, collect=col)
        for s in range(0, SEQ, CHUNK):
            fwd(ids[s:s + CHUNK].unsqueeze(0), cache)
    out = {}
    rng = np.random.default_rng(SEED)
    for kind in ("K", "V"):
        z = torch.cat(col[kind]).numpy().astype(np.float64)
        if z.size > CAL_MAX:
            z = z[rng.choice(z.size, CAL_MAX, replace=False)]
        out[kind] = z
    return out

def calibrate(z, bits, kind):
    """Fit all codebooks on calibration z (normalized). Objective: MSE on z (identical for all methods)."""
    L = 2 ** bits
    res = {}
    def mse(levels, thr):
        zh = apply_cb_np(z, levels, thr)
        return float(np.mean((zh - z) ** 2))
    # KIVI-INT
    lv = uniform_levels(L)
    res["KIVI-INT"] = (lv, nn_thresholds(lv), {})
    # Clip-INT
    best = None
    for al in np.round(np.arange(0.30, 1.0001, 0.01), 3):
        l2 = al * lv; e = mse(l2, nn_thresholds(l2))
        if best is None or e < best[0]:
            best = (e, l2, al)
    res["Clip-INT"] = (best[1], nn_thresholds(best[1]), {"alpha": float(best[2])})
    # NF-affine
    nf = nf_codebook(bits)
    best = None
    for al in np.round(np.arange(0.30, 1.5001, 0.01), 3):
        l2 = np.clip(al * nf, -1, 1); e = mse(l2, nn_thresholds(l2))
        if best is None or e < best[0]:
            best = (e, l2, al)
    res["NF-affine"] = (best[1], nn_thresholds(best[1]), {"alpha": float(best[2])})
    # Lloyd-Max
    for nm, sym in (("LloydMax-Sym", True), ("LloydMax-Asym", False)):
        cb = lloyd_max(z, L, sym=sym)
        res[nm] = (cb, nn_thresholds(cb), {})
    # Companders: grid + local refinement on (log a, log b), p fixed or chosen
    def search(ps):
        best = None
        a_grid = np.geomspace(0.05, 8.0, 12)
        b_grid = np.geomspace(0.005, 10.0, 16)
        for p in ps:
            for a in a_grid:
                for b in b_grid:
                    lv_, th_ = compander_codebook(a, b, p, L)
                    e = mse(lv_, th_)
                    if best is None or e < best[0]:
                        best = (e, a, b, p)
        e, a, b, p = best
        step = 1.25
        for _ in range(40):
            improved = False
            for fa in (1 / step, 1.0, step):
                for fb in (1 / step, 1.0, step):
                    if fa == 1.0 and fb == 1.0:
                        continue
                    a2, b2 = a * fa, b * fb
                    lv_, th_ = compander_codebook(a2, b2, p, L)
                    e2 = mse(lv_, th_)
                    if e2 < e - 1e-15:
                        e, a, b, improved = e2, a2, b2, True
            if not improved:
                step = 1 + (step - 1) / 2
                if step < 1.005:
                    break
        return a, b, p, e
    a, b, p, e = search([1.0])
    lv_, th_ = compander_codebook(a, b, p, L)
    res["Riemann-TailMatched"] = (lv_, th_, {"a": float(a), "b": float(b), "p": 1.0})
    lvn, thn = compander_codebook(a, b, p, L, nn=True)
    res["Riemann-NN"] = (lvn, thn, {"a": float(a), "b": float(b), "p": 1.0})
    a, b, p, e = search([1.0, 1.5, 2.0])
    lv_, th_ = compander_codebook(a, b, p, L)
    res["Burr-Riemann"] = (lv_, th_, {"a": float(a), "b": float(b), "p": float(p)})
    lvn, thn = compander_codebook(a, b, p, L, nn=True)
    res["Burr-NN"] = (lvn, thn, {"a": float(a), "b": float(b), "p": float(p)})
    for nm in res:
        lv_, th_, meta = res[nm]
        meta["cal_mse_z"] = mse(lv_, th_)
    return res

METHODS = ["KIVI-INT", "Clip-INT", "NF-affine", "LloydMax-Sym", "LloydMax-Asym",
           "Riemann-TailMatched", "Burr-Riemann", "Riemann-NN", "Burr-NN"]
R0_METHODS = ["KIVI-INT", "LloydMax-Asym", "Riemann-TailMatched", "Burr-Riemann"]
X_METHODS = ["KIVI-INT", "Clip-INT", "LloydMax-Asym", "Riemann-TailMatched", "Burr-Riemann"]
NEEDLE_METHODS = ["KIVI-INT", "LloydMax-Asym", "Riemann-TailMatched", "Burr-Riemann"]

# ---- smoke: 128-token forward audit ----
with torch.no_grad():
    c0 = make_cache()
    lg = fwd(test_ids[:128].unsqueeze(0).to(DEV), c0)
    k0, v0 = c0._get(0)
    print(f"Smoke forward 128 tok: logits {tuple(lg.shape)}, K cache {tuple(k0.shape)}, V cache {tuple(v0.shape)} {elapsed()}", flush=True)
mem_log("after load + smoke forward")

ppl_fp_stream, lastc = eval_ppl(test_ids, N_TEST_SEQ, SEQ)
ppl_fp_full = float(np.exp(np.mean([math.log(full_forward_ppl(test_ids[i * SEQ:(i + 1) * SEQ])) for i in range(N_TEST_SEQ)])))
nq_, T_ = lastc.quantized_fraction(0)
print(f"FP16 PPL: streaming-chunked={ppl_fp_stream:.4f}  full-forward={ppl_fp_full:.4f}  (no-quant cache keeps all FP16) {elapsed()}", flush=True)

calz = collect_calibration()
print(f"Calibration z collected: K={calz['K'].size} V={calz['V'].size}  "
      f"K kurtosis={float(((calz['K']-calz['K'].mean())**4).mean()/calz['K'].var()**2):.2f} "
      f"V kurtosis={float(((calz['V']-calz['V'].mean())**4).mean()/calz['V'].var()**2):.2f} {elapsed()}", flush=True)

def bitrate(bits, L, R):
    """effective bits/elem incl. 2 FP16 scalars per 128-group and FP16 residual (average over a length-L sequence,
    KIVI blocking: quantized tokens = G*floor(max(L-R,0)/G))."""
    nq = G * (max(L - R, 0) // G)
    nr = L - nq
    return (nq * (bits + 32.0 / G) + nr * 16.0) / L, nq, nr

print("\nEffective bit-rate per element (quantized blocks: B + 2*16/128 = B + 0.25):")
BR = {}
for bits in (3, 2):
    for R in (R_MAIN, 0):
        for L in sorted(set([SEQ] + NEEDLE_LENS)):
            be, nq, nr = bitrate(bits, L, R)
            BR[f"{bits}bit_R{R}_L{L}"] = be
            print(f"  {bits}-bit R={R:3d} L={L:5d}: quantized={nq:5d} residual={nr:4d} -> {be:.3f} bits/elem")

results = {"model": MODEL if not SMOKE else "tiny-random-Qwen2", "dtype": str(DTYPE), "G": G, "R": R_MAIN,
           "seq": SEQ, "n_test_seq": N_TEST_SEQ, "ppl_fp16_streaming": ppl_fp_stream, "ppl_fp16_full": ppl_fp_full,
           "bitrate": BR, "ppl": [], "xdomain": [], "needle": [], "calibration": {}}
QS = {}   # (bits, method) -> (TQ_K, TQ_V)

for bits in (3, 2):
    cK = calibrate(calz["K"], bits, "K")
    cV = calibrate(calz["V"], bits, "V")
    for nm in METHODS:
        results["calibration"][f"{bits}bit/{nm}"] = {"K": cK[nm][2] | {"levels": cK[nm][0].tolist(), "thr": cK[nm][1].tolist()},
                                                     "V": cV[nm][2] | {"levels": cV[nm][0].tolist(), "thr": cV[nm][1].tolist()}}
        QS[(bits, nm)] = (TQ(cK[nm][0], cK[nm][1], nm), TQ(cV[nm][0], cV[nm][1], nm))
        print(f"  calib {bits}bit {nm:20s} K:{ {k: round(v, 4) for k, v in cK[nm][2].items()} }  "
              f"V:{ {k: round(v, 4) for k, v in cV[nm][2].items()} }", flush=True)
    print(f"Calibration {bits}-bit done {elapsed()}", flush=True)

    for R, mlist in ((R_MAIN, METHODS), (0, R0_METHODS)):
        for nm in mlist:
            qk, qv = QS[(bits, nm)]
            stats = {}
            t1 = time.time()
            p, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ, qk, qv, R, stats)
            tmse = {kd: stats[kd][0] / stats[kd][2] for kd in stats}
            tmse_z = {kd: stats[kd][1] / stats[kd][2] for kd in stats}
            row = dict(bits=bits, R=R, method=nm, ppl=p, L_quant=math.log(p / ppl_fp_stream),
                       cal_mse_z_K=cK[nm][2]["cal_mse_z"], cal_mse_z_V=cV[nm][2]["cal_mse_z"],
                       test_mse_x_K=tmse.get("K"), test_mse_x_V=tmse.get("V"),
                       test_mse_z_K=tmse_z.get("K"), test_mse_z_V=tmse_z.get("V"), secs=time.time() - t1)
            results["ppl"].append(row)
            print(f"PPL  {bits}bit R={R:3d} {nm:20s} PPL={p:.4f}  L={row['L_quant']:.5f}  "
                  f"testMSE_z K={tmse_z.get('K', float('nan')):.5f} V={tmse_z.get('V', float('nan')):.5f}  "
                  f"[{time.time()-t1:.1f}s] {elapsed()}", flush=True)
mem_log("after PPL")

# ---- cross-dataset ----
for dname, ids in xdata.items():
    n = ids.numel() // SEQ
    try:
        pfp, _ = eval_ppl(ids, n, SEQ)
        results["xdomain"].append(dict(dataset=dname, bits=16, R=R_MAIN, method="FP16", ppl=pfp))
        print(f"XDOM {dname} FP16 PPL={pfp:.4f} {elapsed()}", flush=True)
        for bits in (3, 2):
            for nm in X_METHODS:
                qk, qv = QS[(bits, nm)]
                p, _ = eval_ppl(ids, n, SEQ, qk, qv, R_MAIN)
                results["xdomain"].append(dict(dataset=dname, bits=bits, R=R_MAIN, method=nm, ppl=p,
                                               L_quant=math.log(p / pfp)))
                print(f"XDOM {dname} {bits}bit {nm:20s} PPL={p:.4f} {elapsed()}", flush=True)
    except Exception as e:
        print(f"XDOM {dname} failed (skipped): {repr(e)[:200]}")

# ============================================================================
# 9. Needle-in-a-Haystack (passkey retrieval), streaming prefill + greedy decode with quantized cache
# ============================================================================
def build_needle(total_len, depth, rng):
    code = "".join(str(int(d)) for d in rng.integers(0, 10, size=6))
    if SMOKE:
        needle = torch.tensor([11, 12, 13] + [int(ch) + 20 for ch in code] + [14, 15])
        q_pre = torch.tensor([16, 17]); q_post = torch.tensor([18])
    else:
        needle = tok(f"\nThe special magic passkey is {code}. Remember it.\n", return_tensors="pt", add_special_tokens=False).input_ids[0]
        q_pre = tok("\n\nWhat is the special magic passkey? The special magic passkey is", return_tensors="pt", add_special_tokens=False).input_ids[0]
        q_post = torch.tensor([], dtype=torch.long)
    bos = []
    if not SMOKE and tok.bos_token_id is not None:
        bos = [tok.bos_token_id]
    fixed = len(bos) + needle.numel() + q_pre.numel() + q_post.numel()
    fill_len = total_len - fixed
    start = (rng.integers(0, max(filler_ids.numel() - fill_len - 1, 1)))
    fill = filler_ids[start:start + fill_len]
    pos = int(depth * fill.numel())
    ids = torch.cat([torch.tensor(bos, dtype=torch.long), fill[:pos], needle, fill[pos:], q_pre, q_post])
    return ids, code

@torch.no_grad()
def needle_run(ids, qk, qv, R=R_MAIN):
    ids = ids.to(DEV)
    cache = make_cache(qk, qv, R)
    L = ids.numel()
    logits = None
    for s in range(0, L, CHUNK):
        logits = fwd(ids[s:s + CHUNK].unsqueeze(0), cache)
    nxt = int(logits[0, -1].argmax())
    gen = [nxt]
    for _ in range(NEEDLE_GEN - 1):
        logits = fwd(torch.tensor([[nxt]], device=DEV), cache)
        nxt = int(logits[0, -1].argmax())
        gen.append(nxt)
    if SMOKE:
        return "".join(str(t - 20) for t in gen if 20 <= t <= 29), gen
    return tok.decode(gen), gen

rng = np.random.default_rng(1234)
needles = []
for Ln in NEEDLE_LENS:
    for d in NEEDLE_DEPTHS:
        ids, code = build_needle(Ln, d, rng)
        needles.append((Ln, d, ids, code))
        print(f"needle built: len={Ln} actual={ids.numel()} depth={d} code={code}")

configs = [("FP16", 16, None, None)]
for bits in (3, 2):
    for nm in NEEDLE_METHODS:
        configs.append((nm, bits, QS[(bits, nm)][0], QS[(bits, nm)][1]))
for nm, bits, qk, qv in configs:
    hits = {}
    for Ln, d, ids, code in needles:
        t1 = time.time()
        try:
            txt, gen = needle_run(ids, qk, qv)
            ok = code in txt.replace(" ", "")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); txt, ok = "OOM", False
        hits.setdefault(Ln, [0, 0]); hits[Ln][0] += int(ok); hits[Ln][1] += 1
        results["needle"].append(dict(method=nm, bits=bits, length=Ln, depth=d, code=code, output=txt, correct=bool(ok)))
        print(f"NEEDLE {bits:2d}bit {nm:20s} L={Ln} depth={d:.1f} code={code} -> {txt[:40]!r} {'OK' if ok else 'MISS'} [{time.time()-t1:.1f}s] {elapsed()}", flush=True)
    print(f"NEEDLE summary {bits}bit {nm}: " + "  ".join(f"{L}:{h[0]}/{h[1]}" for L, h in hits.items()), flush=True)
mem_log("after needle")

# ============================================================================
# 10. Summary tables
# ============================================================================
def fmt(x, n=4):
    return "-" if x is None else f"{x:.{n}f}"

lines = [f"# Stage 1 KIVI-layout streaming KV-cache: {results['model']} ({DTYPE})", "",
         f"FP16 PPL (WikiText-2 test, {N_TEST_SEQ}x{SEQ} tokens): streaming={ppl_fp_stream:.4f}, full-forward={ppl_fp_full:.4f}", ""]
summary = []
for bits in (3, 2):
    for R in (R_MAIN, 0):
        rows = [r for r in results["ppl"] if r["bits"] == bits and r["R"] == R]
        if not rows:
            continue
        lines += [f"## {bits}-bit, R={R}  (quantized-block rate {bits}+0.25 bits/elem)", "",
                  "| method | PPL | quant loss L | vs KIVI-INT (PPL) | cal MSE z (K/V) | test MSE z (K/V) |", "|---|---|---|---|---|---|"]
        kv = [r for r in rows if r["method"] == "KIVI-INT"][0]["ppl"]
        for r in rows:
            lines.append(f"| {r['method']} | {r['ppl']:.4f} | {r['L_quant']:.5f} | {r['ppl']-kv:+.4f} | "
                         f"{r['cal_mse_z_K']:.5f}/{r['cal_mse_z_V']:.5f} | {fmt(r['test_mse_z_K'],5)}/{fmt(r['test_mse_z_V'],5)} |")
        lines.append("")
        if R == R_MAIN:
            by = {r["method"]: r for r in rows}
            summary.append(dict(bits=bits, kivi=kv, lloyd_asym=by["LloydMax-Asym"]["ppl"],
                                riemann=by["Riemann-TailMatched"]["ppl"], burr=by["Burr-Riemann"]["ppl"]))
if results["xdomain"]:
    lines += ["## Cross-dataset PPL", "", "| dataset | bits | method | PPL |", "|---|---|---|---|"]
    for r in results["xdomain"]:
        lines.append(f"| {r['dataset']} | {r['bits']} | {r['method']} | {r['ppl']:.4f} |")
    lines.append("")
lines += ["## Needle-in-a-Haystack (passkey exact match)", "", "| bits | method | " + " | ".join(f"L={L}" for L in NEEDLE_LENS) + " |",
          "|---|---|" + "---|" * len(NEEDLE_LENS)]
seen = []
for r in results["needle"]:
    key = (r["bits"], r["method"])
    if key not in seen:
        seen.append(key)
for bits, nm in seen:
    cells = []
    for L in NEEDLE_LENS:
        sel = [r for r in results["needle"] if r["bits"] == bits and r["method"] == nm and r["length"] == L]
        cells.append(f"{sum(r['correct'] for r in sel)}/{len(sel)}")
    lines.append(f"| {bits} | {nm} | " + " | ".join(cells) + " |")
lines += ["", "Effective bits/elem: " + ", ".join(f"{k}={v:.3f}" for k, v in BR.items())]
md = "\n".join(lines)
print("\n=== STAGE 1 SUMMARY ===\n" + md)
results["runtime_s"] = time.time() - T0
results["summary"] = summary
if DEV == "cuda":
    results["max_memory_allocated_GB"] = torch.cuda.max_memory_allocated() / 1e9
    results["max_memory_reserved_GB"] = torch.cuda.max_memory_reserved() / 1e9
json.dump(results, open(OUT + ".json", "w"), indent=2, default=float)
open(OUT + ".md", "w").write(md + "\n")
print(f"DONE in {time.time()-T0:.1f}s")
