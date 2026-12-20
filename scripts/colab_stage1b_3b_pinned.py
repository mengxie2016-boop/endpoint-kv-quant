#!/usr/bin/env python3
"""Stage 1b: Qwen2.5-3B (FP16) Endpoint-Pinned Codebooks & Calibration-Only Attention-Output Selection
for TRUE streaming KIVI-layout KV-Cache quantization (2-bit & 3-bit) + 4K/8K Needle-in-a-Haystack.

Protocol (ChatGPT Round 5, zero test-set leakage):
  * Exact KIVI streaming layout reused from Stage 1:
      - K: per-channel along tokens, G=128 tokens
      - V: per-token along channels, G=128 channels
      - Residual window R=128 (and R=0 pressure test)
      - Affine [m, M] -> [-1, 1] normalization for ALL methods (strictly 2 FP16 scalars / group => B + 0.25 bits/elem)
  * Calibration-only candidate selection (WikiText-2 train ONLY):
      - Collects real calibration z samples (K, V) AND real post-RoPE calibration (Q, K_raw, V_raw) blocks
      - Computes exact GQA-aware, causally-masked FP16 vs quantized attention-output MSE:
            J_K(q_K) = E[ || o(K_hat, V_raw) - o(K_raw, V_raw) ||_2^2 ]
            J_V(q_V) = E[ || o(K_raw, V_hat) - o(K_raw, V_raw) ||_2^2 ]
      - Tail-weighted MSE objective family (13 distinct (lambda, q) pairs):
            J(lambda, q) = E[ (1 + lambda |z|^q) (z - Q(z))^2 ]
            (lambda=0, q=2) U { q in {2,4,8} x lambda in {0.25, 1.0, 4.0, 16.0} }
  * 2-bit methods (7): KIVI-INT, LloydMax-Asym, Riemann-TailMatched, Riemann-NN,
                       Pinned-c-MSE, Pinned-c-Tail, Pinned-c-Attn
  * 3-bit methods (6): KIVI-INT, LloydMax-Asym, Riemann-TailMatched,
                       Pinned-LM-MSE, Pinned-LM-Tail, Riemann-Attn-NN
  * Burr dropped (consistently collapsed to p=1.0 in Stage 1).
  * System stats: theoretical KV bytes/token + measured per-token decode latency (ms/token).
"""
import argparse
import gc
import json
import math
import os
import random
import time
import numpy as np
import torch

# ============================================================================
# 0. CLI / Configuration
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Stage 1b Endpoint-Pinned KIVI KV-Cache Evaluation")
    p.add_argument("--smoke", action="store_true", help="Run synthetic unit tests + short Qwen2.5-0.5B CPU smoke test")
    p.add_argument("--model", type=str, default=os.environ.get("MODEL", "Qwen/Qwen2.5-3B"))
    p.add_argument("--out", type=str, default=os.environ.get("OUT", "stage1b_3b_pinned_results"))
    p.add_argument("--seed", type=int, default=0)
    args, _ = p.parse_known_args()
    return args

# ============================================================================
# 1. Scalar Codebooks on z in [-1, 1] (numpy, calibration)
# ============================================================================
TAIL_GRID = [(0.0, 2)] + [(lam, q) for q in (2, 4, 8) for lam in (0.25, 1.0, 4.0, 16.0)]
assert len(TAIL_GRID) == 13

C_GRID_2BIT = np.round(np.linspace(0.05, 0.95, 91), 4)

def nn_thresholds(levels):
    levels = np.sort(np.asarray(levels, dtype=np.float64))
    return 0.5 * (levels[1:] + levels[:-1])

def uniform_levels(L):
    return np.linspace(-1.0, 1.0, L)

def make_histogram(s, nb=4096):
    s = np.clip(np.asarray(s).ravel(), -1.0, 1.0).astype(np.float64)
    h, edges = np.histogram(s, bins=nb, range=(-1.0, 1.0))
    ctr = 0.5 * (edges[1:] + edges[:-1])
    return ctr, h.astype(np.float64)

def lloyd_max(s, k, iters=150, sym=False, pinned=False, lam=0.0, q=2, hist=None):
    """1D (tail-weighted, optionally endpoint-pinned) Lloyd-Max on histogram of s in [-1, 1]."""
    ctr, h = make_histogram(s) if hist is None else hist
    w = h * (1.0 + lam * (np.abs(ctr) ** q)) if lam > 0.0 else h
    cw = np.cumsum(w)
    if pinned:
        if k == 2:
            return np.array([-1.0, 1.0], dtype=np.float64)
        inner = np.interp(np.linspace(1, k - 2, k - 2) / (k - 1) * cw[-1], cw, ctr)
        inner = np.clip(inner, -0.999, 0.999)
        cb = np.concatenate([[-1.0], np.sort(inner), [1.0]])
    else:
        cb = np.interp((np.arange(k) + 0.5) / k * cw[-1], cw, ctr)
        cb = np.sort(cb)
    if sym:
        cb = np.sort(0.5 * (cb - cb[::-1]))
        if pinned:
            cb[0], cb[-1] = -1.0, 1.0
    for _ in range(iters):
        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])
        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, k - 1)
        sums = np.bincount(bi, weights=w * ctr, minlength=k)
        cnt = np.bincount(bi, weights=w, minlength=k)
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1e-30), cb)
        if pinned:
            new[0] = -1.0
            new[-1] = 1.0
            if k > 2:
                new[1:-1] = np.sort(np.clip(new[1:-1], -1.0 + 1e-6, 1.0 - 1e-6))
        else:
            new = np.sort(new)
        if sym:
            new = np.sort(0.5 * (new - new[::-1]))
            if pinned:
                new[0], new[-1] = -1.0, 1.0
        if np.max(np.abs(new - cb)) < 1e-10:
            cb = new
            break
        cb = new
    return np.sort(cb)

# ---- Riemann compander (p = 1.0; Burr dropped as it collapsed to p = 1.0) ----
def riemann_F(t, a, b):
    return 1.0 - (1.0 + (t / b)) ** (-a)

def riemann_Tinv(u, a, b):
    A = riemann_F(1.0, a, b)
    v = np.clip(A * np.abs(u), 0.0, 1.0 - 1e-12)
    return np.sign(u) * b * np.maximum((1.0 - v) ** (-1.0 / a) - 1.0, 0.0)

def riemann_codebook(a, b, L, nn=False):
    u = uniform_levels(L)
    levels = riemann_Tinv(u, a, b)
    levels[0], levels[-1] = -1.0, 1.0
    if nn:
        thr = nn_thresholds(levels)
    else:
        thr = riemann_Tinv(0.5 * (u[1:] + u[:-1]), a, b)
    return np.sort(levels), np.sort(thr)

def apply_cb_np(z, levels, thr):
    return levels[np.searchsorted(thr, z, side="left")]

def hist_weighted_mse(ctr, w, w_sum, levels, thr):
    zh = apply_cb_np(ctr, levels, thr)
    return float(np.dot(w, (zh - ctr) ** 2) / w_sum)

def sample_mse(z, levels, thr):
    zh = apply_cb_np(z, levels, thr)
    return float(np.mean((zh - z) ** 2))

def fit_riemann_exact_stage1(z, L):
    """Exact Stage 1 Riemann (a, b) search on unweighted z-MSE (companding thresholds), for continuity."""
    best = None
    a_grid = np.geomspace(0.05, 8.0, 12)
    b_grid = np.geomspace(0.005, 10.0, 16)
    for a in a_grid:
        for b in b_grid:
            lv, th = riemann_codebook(a, b, L, nn=False)
            e = sample_mse(z, lv, th)
            if best is None or e < best[0]:
                best = (e, a, b)
    e, a, b = best
    step = 1.25
    for _ in range(40):
        improved = False
        for fa in (1 / step, 1.0, step):
            for fb in (1 / step, 1.0, step):
                if fa == 1.0 and fb == 1.0:
                    continue
                a2, b2 = a * fa, b * fb
                lv, th = riemann_codebook(a2, b2, L, nn=False)
                e2 = sample_mse(z, lv, th)
                if e2 < e - 1e-15:
                    e, a, b, improved = e2, a2, b2, True
        if not improved:
            step = 1 + (step - 1) / 2
            if step < 1.005:
                break
    return float(a), float(b), float(e)

def fit_riemann_weighted_nn(ctr, h, L, lam, q):
    """Fit 2-param Riemann-NN (a, b) minimizing tail-weighted MSE J(lam, q) on histogram."""
    w = h * (1.0 + lam * (np.abs(ctr) ** q)) if lam > 0.0 else h
    w_sum = float(w.sum())
    best = None
    a_grid = np.geomspace(0.05, 8.0, 12)
    b_grid = np.geomspace(0.005, 10.0, 16)
    for a in a_grid:
        for b in b_grid:
            lv, th = riemann_codebook(a, b, L, nn=True)
            e = hist_weighted_mse(ctr, w, w_sum, lv, th)
            if best is None or e < best[0]:
                best = (e, a, b)
    e, a, b = best
    step = 1.25
    for _ in range(40):
        improved = False
        for fa in (1 / step, 1.0, step):
            for fb in (1 / step, 1.0, step):
                if fa == 1.0 and fb == 1.0:
                    continue
                a2, b2 = a * fa, b * fb
                lv, th = riemann_codebook(a2, b2, L, nn=True)
                e2 = hist_weighted_mse(ctr, w, w_sum, lv, th)
                if e2 < e - 1e-15:
                    e, a, b, improved = e2, a2, b2, True
        if not improved:
            step = 1 + (step - 1) / 2
            if step < 1.005:
                break
    lv, th = riemann_codebook(a, b, L, nn=True)
    return float(a), float(b), lv, th, float(e)

def pinned_2bit_cb(c):
    lv = np.array([-1.0, -float(c), float(c), 1.0], dtype=np.float64)
    return lv, nn_thresholds(lv)

def fit_pinned_c_weighted(ctr, h, lam, q):
    w = h * (1.0 + lam * (np.abs(ctr) ** q)) if lam > 0.0 else h
    w_sum = float(w.sum())
    best = None
    for c in C_GRID_2BIT:
        lv, th = pinned_2bit_cb(c)
        e = hist_weighted_mse(ctr, w, w_sum, lv, th)
        if best is None or e < best[0]:
            best = (e, float(c), lv, th)
    return best

# ============================================================================
# 2. Torch Quantizer & KIVI Grouping
# ============================================================================
class TQ:
    def __init__(self, levels, thr, dev, name="", meta=None):
        self.levels_np = np.sort(np.asarray(levels, dtype=np.float64))
        self.thr_np = np.sort(np.asarray(thr, dtype=np.float64))
        self.levels = torch.tensor(self.levels_np, dtype=torch.float32, device=dev)
        self.thr = torch.tensor(self.thr_np, dtype=torch.float32, device=dev)
        self.name = name
        self.meta = meta or {}

    def qz(self, z):
        idx = torch.bucketize(z.contiguous(), self.thr)
        return self.levels[idx]

def k_groups(kb):
    B, H, T, D = kb.shape
    return kb.float().permute(0, 1, 3, 2).reshape(-1, T)

def k_ungroup(g, shape):
    B, H, T, D = shape
    return g.reshape(B, H, D, T).permute(0, 1, 3, 2)

def v_groups(vb, Gv):
    return vb.float().reshape(-1, Gv)

def v_ungroup(g, shape):
    return g.reshape(shape)

def affine_norm(g):
    m = g.amin(1, keepdim=True)
    M = g.amax(1, keepdim=True)
    c = (M + m) * 0.5
    r = (M - m) * 0.5 + 1e-8
    z = ((g - c) / r).clamp(-1.0, 1.0)
    return z, c, r

def repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    B, H_kv, T, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, T, D).reshape(B, H_kv * n_rep, T, D)

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope_single(x, cos, sin):
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)

# ============================================================================
# 3. Streaming KIVI-layout Cache (transformers 4.x and 5.x compatible)
# ============================================================================
from transformers.cache_utils import DynamicCache

class KIVICompandCache(DynamicCache):
    def __init__(self, qk=None, qv=None, R=128, G=128, collect=None, stats=None):
        super().__init__()
        self.qk, self.qv = qk, qv
        self.R, self.G = R, G
        self.n_quant = {}
        self.collect = collect
        self.stats = stats
        self.Gv = None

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
            g = k_groups(x)
            q = self.qk
        else:
            D = x.shape[-1]
            if self.Gv is None:
                self.Gv = self.G if D % self.G == 0 else (D if D < self.G else math.gcd(D, self.G))
            g = v_groups(x, self.Gv)
            q = self.qv
        z, c, r = affine_norm(g)
        if self.collect is not None:
            self.collect.setdefault(kind, []).append(z.reshape(-1).detach().float().cpu())
        if q is None:
            return x
        zh = q.qz(z)
        gh = c + r * zh
        if self.stats is not None:
            st = self.stats.setdefault(kind, [0.0, 0.0, 0])
            st[0] += float(((gh - g) ** 2).sum())
            st[1] += float(((zh - z) ** 2).sum())
            st[2] += g.numel()
        gh = gh.to(x.dtype)
        return k_ungroup(gh, tuple(x.shape)) if kind == "K" else v_ungroup(gh, tuple(x.shape))

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        k, v = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if k is None:
            k, v = self._get(layer_idx)
        T = k.shape[-2]
        nq = self.n_quant.get(layer_idx, 0)
        if (T - nq) - self.R >= self.G:
            k = k.clone()
            v = v.clone()
            while (T - nq) - self.R >= self.G:
                s, e = nq, nq + self.G
                k[:, :, s:e, :] = self._quant_block(k[:, :, s:e, :], "K")
                v[:, :, s:e, :] = self._quant_block(v[:, :, s:e, :], "V")
                nq = e
            self.n_quant[layer_idx] = nq
            self._set(layer_idx, k, v)
        else:
            self.n_quant.setdefault(layer_idx, nq)
        return k, v

    def quantized_fraction(self, layer_idx=0):
        k, _ = self._get(layer_idx)
        return self.n_quant.get(layer_idx, 0), k.shape[-2]

# ============================================================================
# 4. Calibration Attention-Output MSE Block Collector & Evaluator (GQA-aware!)
# ============================================================================
class AttnCalibBlock:
    """Stores one calibration (Q_tail, K_raw, V_raw) block with pre-normalized KIVI past blocks
    and exact FP16 reference attention output o_ref & weights P_ref."""
    def __init__(self, q_tail, k_raw, v_raw, G, n_rep, dev):
        self.dev = dev
        self.G = G
        self.n_rep = n_rep
        self.T_all = k_raw.shape[2]
        self.T_q = q_tail.shape[2]
        self.T_past = self.T_all - self.T_q
        assert self.T_past > 0 and self.T_past % G == 0
        self.D = q_tail.shape[-1]
        self.scale = 1.0 / math.sqrt(self.D)
        self.Gv = G if self.D % G == 0 else (self.D if self.D < G else math.gcd(self.D, G))

        self.q_tail = q_tail.float().to(dev)
        self.k_res = k_raw[:, :, self.T_past:, :].float().to(dev)
        self.v_res = v_raw[:, :, self.T_past:, :].float().to(dev)
        self.k_past_shape = tuple(k_raw[:, :, :self.T_past, :].shape)
        self.v_past_shape = tuple(v_raw[:, :, :self.T_past, :].shape)

        k_past = k_raw[:, :, :self.T_past, :].float().to(dev)
        v_past = v_raw[:, :, :self.T_past, :].float().to(dev)
        n_blk = self.T_past // G
        self.k_blocks = []
        for bi in range(n_blk):
            kb = k_past[:, :, bi * G:(bi + 1) * G, :]
            g = k_groups(kb)
            z, c, r = affine_norm(g)
            self.k_blocks.append((z, c, r, tuple(kb.shape)))
        gv = v_groups(v_past, self.Gv)
        self.vz, self.vc, self.vr = affine_norm(gv)
        self.v_past_raw = v_past

        q_pos = torch.arange(self.T_past, self.T_all, device=dev)[:, None]
        k_pos = torch.arange(0, self.T_all, device=dev)[None, :]
        self.causal_mask = torch.where(k_pos <= q_pos, 0.0, float("-inf")).unsqueeze(0).unsqueeze(0)

        k_full_rep = repeat_kv(k_raw.float().to(dev), n_rep)
        v_full_rep = repeat_kv(v_raw.float().to(dev), n_rep)
        scores = torch.matmul(self.q_tail, k_full_rep.transpose(-2, -1)) * self.scale + self.causal_mask
        self.p_ref = torch.softmax(scores, dim=-1)
        self.o_ref = torch.matmul(self.p_ref, v_full_rep)
        self.v_full_rep = v_full_rep
        self.p_ref_past = self.p_ref[:, :, :, :self.T_past]

    @torch.no_grad()
    def eval_k_mse(self, qk):
        k_parts = []
        for z, c, r, shp in self.k_blocks:
            zh = qk.qz(z)
            gh = c + r * zh
            k_parts.append(k_ungroup(gh, shp))
        k_parts.append(self.k_res)
        k_hat_full = torch.cat(k_parts, dim=2)
        k_hat_rep = repeat_kv(k_hat_full, self.n_rep)
        scores = torch.matmul(self.q_tail, k_hat_rep.transpose(-2, -1)) * self.scale + self.causal_mask
        p_hat = torch.softmax(scores, dim=-1)
        o_hat = torch.matmul(p_hat, self.v_full_rep)
        return float(((o_hat - self.o_ref) ** 2).mean())

    @torch.no_grad()
    def eval_v_mse(self, qv):
        zh = qv.qz(self.vz)
        gh = self.vc + self.vr * zh
        v_hat_past = v_ungroup(gh, self.v_past_shape)
        dv_rep = repeat_kv(v_hat_past - self.v_past_raw, self.n_rep)
        do = torch.matmul(self.p_ref_past, dv_rep)
        return float((do ** 2).mean())

@torch.no_grad()
def collect_attn_calib_blocks(model, cal_ids, layer_indices, seq_len_attn, n_seq_attn, G, R, dev):
    head_dim = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_rep = n_q // n_kv
    captured = {}

    def make_hook(lidx):
        def pre_hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hs is None:
                return
            bsz, q_len, _ = hs.shape
            q = module.q_proj(hs).view(bsz, q_len, n_q, head_dim).transpose(1, 2)
            k = module.k_proj(hs).view(bsz, q_len, n_kv, head_dim).transpose(1, 2)
            v = module.v_proj(hs).view(bsz, q_len, n_kv, head_dim).transpose(1, 2)
            if pe is None:
                pos_ids = kwargs.get("position_ids", torch.arange(q_len, device=hs.device).unsqueeze(0))
                pe = model.model.rotary_emb(hs, pos_ids)
            cos, sin = pe
            q = apply_rope_single(q, cos, sin)
            k = apply_rope_single(k, cos, sin)
            captured[lidx] = (q[:, :, -R:, :].detach().cpu(), k.detach().cpu(), v.detach().cpu())
        return pre_hook

    hooks = [model.model.layers[li].self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True)
             for li in layer_indices]
    blocks = []
    try:
        for si in range(n_seq_attn):
            captured.clear()
            ids = cal_ids[si * seq_len_attn:(si + 1) * seq_len_attn].unsqueeze(0).to(dev)
            model(input_ids=ids, use_cache=False)
            for li in layer_indices:
                q_t, k_r, v_r = captured[li]
                blocks.append(AttnCalibBlock(q_t, k_r, v_r, G=G, n_rep=n_rep, dev=dev))
    finally:
        for h in hooks:
            h.remove()
    return blocks

def eval_attn_mse_blocks(blocks, tq, kind):
    tot = 0.0
    for blk in blocks:
        tot += blk.eval_k_mse(tq) if kind == "K" else blk.eval_v_mse(tq)
    return tot / len(blocks)

# ============================================================================
# 5. Synthetic Unit Tests (mandatory verification in --smoke)
# ============================================================================
def run_synthetic_unit_tests(dev):
    print("\n=== [UNIT TEST] Synthetic Qwen2 GQA + Pinned-LM + AttnCalib Verification ===", flush=True)
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(
        hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=2,
        vocab_size=500, max_position_embeddings=2048,
    )
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).to(dev).float().eval()
    g_ = torch.Generator().manual_seed(42)
    ids = torch.randint(0, 500, (1, 256), generator=g_, device=dev)

    ref_pre_oproj = {}
    def o_hook(module, args):
        ref_pre_oproj["val"] = args[0].detach().clone()
    h = m.model.layers[0].self_attn.o_proj.register_forward_pre_hook(o_hook)
    blocks = collect_attn_calib_blocks(m, ids[0], layer_indices=[0], seq_len_attn=256, n_seq_attn=1, G=64, R=64, dev=dev)
    h.remove()
    o_ours = blocks[0].o_ref.transpose(1, 2).reshape(1, 64, 256)
    o_hf = ref_pre_oproj["val"][:, -64:, :]
    max_diff = float((o_ours - o_hf).abs().max())
    print(f"  GQA (8Q/2KV) AttnCalibBlock o_ref vs HF SDPA max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"GQA attention mismatch: {max_diff}"

    z_syn = np.clip(np.random.default_rng(0).standard_t(df=3, size=50000) * 0.25, -1.0, 1.0)
    cb_pin = lloyd_max(z_syn, 8, pinned=True, lam=4.0, q=4)
    assert abs(cb_pin[0] + 1.0) < 1e-12 and abs(cb_pin[-1] - 1.0) < 1e-12, f"Endpoints not pinned: {cb_pin}"
    assert np.all(np.diff(cb_pin) > 0), f"Non-monotonic codebook: {cb_pin}"
    print(f"  Pinned-LM 3-bit levels = {np.round(cb_pin, 4).tolist()}", flush=True)

    lv2, th2 = pinned_2bit_cb(1.0 / 3.0)
    lv3 = uniform_levels(8); th3 = nn_thresholds(lv3)
    ek2 = eval_attn_mse_blocks(blocks, TQ(lv2, th2, dev), "K")
    ek3 = eval_attn_mse_blocks(blocks, TQ(lv3, th3, dev), "K")
    ev2 = eval_attn_mse_blocks(blocks, TQ(lv2, th2, dev), "V")
    ev3 = eval_attn_mse_blocks(blocks, TQ(lv3, th3, dev), "V")
    print(f"  Synthetic Attn-MSE: K 2b={ek2:.6f} > 3b={ek3:.6f}; V 2b={ev2:.6f} > 3b={ev3:.6f}", flush=True)
    assert math.isfinite(ek2) and math.isfinite(ek3) and ek3 < ek2
    assert math.isfinite(ev2) and math.isfinite(ev3) and ev3 < ev2
    print("  [UNIT TEST PASSED]", flush=True)

# ============================================================================
# 6. Main Experiment Runner
# ============================================================================
def main():
    args = parse_args()
    T0 = time.time()
    def elapsed():
        return f"({time.time()-T0:.0f}s)"

    SMOKE = args.smoke
    SEED = args.seed
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    if SMOKE:
        run_synthetic_unit_tests(DEV)

    MODEL = "Qwen/Qwen2.5-0.5B" if SMOKE else args.model
    OUT = "/workspace/uspace_frontier/smoke1b_05b_pinned_results" if SMOKE else args.out
    G = 128
    R_MAIN = 128
    CHUNK = 128
    SEQ = 512 if SMOKE else 2048
    N_CAL_SEQ = 1 if SMOKE else 4
    N_TEST_SEQ = 1 if SMOKE else 4
    N_X_SEQ = 1 if SMOKE else 2
    ATTN_SEQ_LEN = 512
    ATTN_N_SEQ = 1 if SMOKE else 4
    ATTN_N_LAYERS = 3 if SMOKE else 6
    NEEDLE_LENS = [512] if SMOKE else [4096, 8192]
    NEEDLE_DEPTHS = [0.25, 0.75] if SMOKE else [0.10, 0.30, 0.50, 0.70, 0.90]
    NEEDLE_GEN = 12 if SMOKE else 16
    CAL_MAX = 80_000 if SMOKE else 250_000
    LAT_PREFILL = 256 if SMOKE else 2048
    LAT_GEN = 8 if SMOKE else 64

    from transformers import AutoTokenizer, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = dict(attn_implementation="sdpa")
    DTYPE = torch.float16 if DEV == "cuda" else torch.float32
    try:
        if DEV == "cuda":
            model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda", **kw).eval()
        else:
            model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=torch.float32, **kw).eval()
    except TypeError:
        model = Qwen2ForCausalLM.from_pretrained(
            MODEL, torch_dtype=DTYPE, device_map="cuda" if DEV == "cuda" else None, **kw
        ).eval()

    NLAYERS = model.config.num_hidden_layers
    N_Q_HEADS = model.config.num_attention_heads
    N_KV_HEADS = model.config.num_key_value_heads
    HEAD_DIM = getattr(model.config, "head_dim", None) or model.config.hidden_size // N_Q_HEADS
    print(f"\nLoaded {MODEL} ({DTYPE} on {DEV}), layers={NLAYERS}, Q_heads={N_Q_HEADS}, "
          f"KV_heads={N_KV_HEADS} (GQA {N_Q_HEADS//N_KV_HEADS}x), head_dim={HEAD_DIM} {elapsed()}", flush=True)

    def mem_log(tag):
        if DEV == "cuda":
            print(f"[mem] {tag}: max_alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB, "
                  f"max_res={torch.cuda.max_memory_reserved()/1e9:.2f} GB", flush=True)

    def fwd(ids, cache):
        with torch.no_grad():
            try:
                out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            except TypeError:
                out = model(input_ids=ids, cache=cache, use_cache=True)
        return out.logits

    def make_cache(qk=None, qv=None, R=R_MAIN, collect=None, stats=None):
        return KIVICompandCache(qk=qk, qv=qv, R=R, G=G, collect=collect, stats=stats)

    def _load_wt(split):
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
        except Exception:
            import pandas as pd
            df = pd.read_parquet(f"/workspace/uspace_frontier/wt/{split}.parquet")
            return tok("\n\n".join(df["text"].tolist()), return_tensors="pt").input_ids[0]

    train_ids = _load_wt("train")
    test_ids = _load_wt("test")
    filler_ids = train_ids
    xdata = {}
    try:
        xdata["wikitext-2-valid"] = _load_wt("validation")[: N_X_SEQ * SEQ]
    except Exception as e:
        print("wikitext validation unavailable:", repr(e)[:160])
    if not SMOKE:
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
            print("C4 streaming unavailable (skipped):", repr(e)[:160])

    cal_ids = train_ids[: max(N_CAL_SEQ * SEQ, ATTN_N_SEQ * ATTN_SEQ_LEN)]
    test_ids = test_ids[: N_TEST_SEQ * SEQ]
    print(f"Tokens: cal={cal_ids.numel()} test={test_ids.numel()} xdomain={ {k: v.numel() for k, v in xdata.items()} } {elapsed()}", flush=True)

    @torch.no_grad()
    def stream_nll(ids_1d, qk=None, qv=None, R=R_MAIN, stats=None):
        ids = ids_1d.to(DEV)
        L = ids.numel()
        cache = make_cache(qk, qv, R, stats=stats)
        nll, cnt, prev_last = 0.0, 0, None
        for s in range(0, L, CHUNK):
            chunk = ids[s:s + CHUNK].unsqueeze(0)
            logits = fwd(chunk, cache)[0].float()
            C = chunk.shape[1]
            if prev_last is not None:
                nll += float(torch.nn.functional.cross_entropy(prev_last.unsqueeze(0), chunk[0, :1]))
                cnt += 1
            if C > 1:
                nll += float(torch.nn.functional.cross_entropy(logits[:-1], chunk[0, 1:], reduction="sum"))
                cnt += C - 1
            prev_last = logits[-1]
        return nll, cnt, cache

    def eval_ppl(ids, n_seq, seq_len, qk=None, qv=None, R=R_MAIN, stats=None):
        nll, cnt = 0.0, 0
        last = None
        for i in range(n_seq):
            a, c, last = stream_nll(ids[i * seq_len:(i + 1) * seq_len], qk, qv, R, stats)
            nll += a
            cnt += c
        return math.exp(nll / cnt), last

    t1 = time.time()
    ppl_fp_stream, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ)
    print(f"FP16 streaming PPL = {ppl_fp_stream:.4f} [{time.time()-t1:.1f}s] {elapsed()}", flush=True)

    # ---- Collect calibration z samples AND calibration (Q, K_raw, V_raw) blocks ----
    t1 = time.time()
    col = {}
    for i in range(N_CAL_SEQ):
        ids = cal_ids[i * SEQ:(i + 1) * SEQ].to(DEV)
        cache = make_cache(None, None, R_MAIN, collect=col)
        for s in range(0, SEQ, CHUNK):
            fwd(ids[s:s + CHUNK].unsqueeze(0), cache)
    rng = np.random.default_rng(SEED)
    calz = {}
    cal_hist = {}
    for kind in ("K", "V"):
        z = torch.cat(col[kind]).numpy().astype(np.float64)
        if z.size > CAL_MAX:
            z = z[rng.choice(z.size, CAL_MAX, replace=False)]
        calz[kind] = z
        cal_hist[kind] = make_histogram(z)
    del col
    print(f"Calibration z collected: K={calz['K'].size} V={calz['V'].size} [{time.time()-t1:.1f}s] {elapsed()}", flush=True)

    t1 = time.time()
    attn_layers = sorted(set(np.linspace(0, NLAYERS - 1, min(ATTN_N_LAYERS, NLAYERS), dtype=int).tolist()))
    attn_blocks = collect_attn_calib_blocks(
        model, cal_ids, layer_indices=attn_layers,
        seq_len_attn=ATTN_SEQ_LEN, n_seq_attn=ATTN_N_SEQ, G=G, R=R_MAIN, dev=DEV
    )
    print(f"Calibration attn blocks collected: {len(attn_blocks)} blocks "
          f"(layers={attn_layers}, seqs={ATTN_N_SEQ}, T={ATTN_SEQ_LEN}) [{time.time()-t1:.1f}s] {elapsed()}", flush=True)
    mem_log("after calib collection")

    # ========================================================================
    # 7. Calibration-Only Candidate Selection (ZERO test-set leakage!)
    # ========================================================================
    QS = {}
    calib_info = {}

    def register_method(bits, name, k_tuple, v_tuple):
        lvK, thK, metaK = k_tuple
        lvV, thV, metaV = v_tuple
        tqK = TQ(lvK, thK, DEV, f"{bits}b-{name}-K", metaK)
        tqV = TQ(lvV, thV, DEV, f"{bits}b-{name}-V", metaV)
        metaK = dict(metaK)
        metaV = dict(metaV)
        metaK["cal_mse_z"] = sample_mse(calz["K"], lvK, thK)
        metaV["cal_mse_z"] = sample_mse(calz["V"], lvV, thV)
        metaK["cal_attn_mse"] = eval_attn_mse_blocks(attn_blocks, tqK, "K")
        metaV["cal_attn_mse"] = eval_attn_mse_blocks(attn_blocks, tqV, "V")
        metaK["levels"] = [round(float(x), 6) for x in lvK]
        metaK["thr"] = [round(float(x), 6) for x in thK]
        metaV["levels"] = [round(float(x), 6) for x in lvV]
        metaV["thr"] = [round(float(x), 6) for x in thV]
        QS[(bits, name)] = (tqK, tqV)
        calib_info[f"{bits}bit/{name}"] = {"K": metaK, "V": metaV}
        print(f"  [{bits}bit] {name:20s} | "
              f"K: attn={metaK['cal_attn_mse']:.6f} zMSE={metaK['cal_mse_z']:.5f} lv={np.round(lvK,3).tolist()} | "
              f"V: attn={metaV['cal_attn_mse']:.6f} zMSE={metaV['cal_mse_z']:.5f} lv={np.round(lvV,3).tolist()}",
              flush=True)

    # ---- 2-BIT CALIBRATION (7 methods) ----
    print(f"\n=== 2-bit Calibration (zero test leakage) {elapsed()} ===", flush=True)
    t_cal2 = time.time()
    lv_u2 = uniform_levels(4); th_u2 = nn_thresholds(lv_u2)
    register_method(2, "KIVI-INT", (lv_u2, th_u2, {"c": 1.0 / 3.0}), (lv_u2, th_u2, {"c": 1.0 / 3.0}))

    lm2_K = lloyd_max(calz["K"], 4, pinned=False, hist=cal_hist["K"])
    lm2_V = lloyd_max(calz["V"], 4, pinned=False, hist=cal_hist["V"])
    register_method(2, "LloydMax-Asym", (lm2_K, nn_thresholds(lm2_K), {}), (lm2_V, nn_thresholds(lm2_V), {}))

    a2K, b2K, _ = fit_riemann_exact_stage1(calz["K"], 4)
    a2V, b2V, _ = fit_riemann_exact_stage1(calz["V"], 4)
    lv_rK, th_rK = riemann_codebook(a2K, b2K, 4, nn=False)
    lv_rV, th_rV = riemann_codebook(a2V, b2V, 4, nn=False)
    register_method(2, "Riemann-TailMatched",
                    (lv_rK, th_rK, {"a": a2K, "b": b2K, "c": float(lv_rK[2])}),
                    (lv_rV, th_rV, {"a": a2V, "b": b2V, "c": float(lv_rV[2])}))
    lv_rnK, th_rnK = riemann_codebook(a2K, b2K, 4, nn=True)
    lv_rnV, th_rnV = riemann_codebook(a2V, b2V, 4, nn=True)
    register_method(2, "Riemann-NN",
                    (lv_rnK, th_rnK, {"a": a2K, "b": b2K, "c": float(lv_rnK[2])}),
                    (lv_rnV, th_rnV, {"a": a2V, "b": b2V, "c": float(lv_rnV[2])}))

    _, c_mse_K, lv_cmK, th_cmK = fit_pinned_c_weighted(*cal_hist["K"], lam=0.0, q=2)
    _, c_mse_V, lv_cmV, th_cmV = fit_pinned_c_weighted(*cal_hist["V"], lam=0.0, q=2)
    register_method(2, "Pinned-c-MSE",
                    (lv_cmK, th_cmK, {"c": c_mse_K, "lam": 0.0, "q": 2}),
                    (lv_cmV, th_cmV, {"c": c_mse_V, "lam": 0.0, "q": 2}))

    best_tail_2 = {}
    for kind in ("K", "V"):
        best = None
        seen_c = {}
        for lam, q in TAIL_GRID:
            _, c_val, lv, th = fit_pinned_c_weighted(*cal_hist[kind], lam=lam, q=q)
            if c_val not in seen_c:
                seen_c[c_val] = eval_attn_mse_blocks(attn_blocks, TQ(lv, th, DEV), kind)
            amse = seen_c[c_val]
            if best is None or amse < best[0]:
                best = (amse, c_val, lam, q, lv, th)
        best_tail_2[kind] = best
        print(f"    2-bit Pinned-c-Tail [{kind}] chose (lam={best[2]}, q={best[3]}) -> c={best[1]:.2f}, cal_attn_mse={best[0]:.6f}", flush=True)
    register_method(2, "Pinned-c-Tail",
                    (best_tail_2["K"][4], best_tail_2["K"][5], {"c": best_tail_2["K"][1], "lam": best_tail_2["K"][2], "q": best_tail_2["K"][3]}),
                    (best_tail_2["V"][4], best_tail_2["V"][5], {"c": best_tail_2["V"][1], "lam": best_tail_2["V"][2], "q": best_tail_2["V"][3]}))

    best_attn_2 = {}
    for kind in ("K", "V"):
        best = None
        for c in C_GRID_2BIT:
            lv, th = pinned_2bit_cb(c)
            amse = eval_attn_mse_blocks(attn_blocks, TQ(lv, th, DEV), kind)
            if best is None or amse < best[0]:
                best = (amse, float(c), lv, th)
        best_attn_2[kind] = best
        print(f"    2-bit Pinned-c-Attn [{kind}] chose c={best[1]:.2f}, cal_attn_mse={best[0]:.6f}", flush=True)
    register_method(2, "Pinned-c-Attn",
                    (best_attn_2["K"][2], best_attn_2["K"][3], {"c": best_attn_2["K"][1]}),
                    (best_attn_2["V"][2], best_attn_2["V"][3], {"c": best_attn_2["V"][1]}))
    print(f"2-bit calibration done in {time.time()-t_cal2:.1f}s {elapsed()}", flush=True)

    # ---- 3-BIT CALIBRATION (6 methods) ----
    print(f"\n=== 3-bit Calibration (zero test leakage) {elapsed()} ===", flush=True)
    t_cal3 = time.time()
    lv_u3 = uniform_levels(8); th_u3 = nn_thresholds(lv_u3)
    register_method(3, "KIVI-INT", (lv_u3, th_u3, {}), (lv_u3, th_u3, {}))

    lm3_K = lloyd_max(calz["K"], 8, pinned=False, hist=cal_hist["K"])
    lm3_V = lloyd_max(calz["V"], 8, pinned=False, hist=cal_hist["V"])
    register_method(3, "LloydMax-Asym", (lm3_K, nn_thresholds(lm3_K), {}), (lm3_V, nn_thresholds(lm3_V), {}))

    a3K, b3K, _ = fit_riemann_exact_stage1(calz["K"], 8)
    a3V, b3V, _ = fit_riemann_exact_stage1(calz["V"], 8)
    lv_r3K, th_r3K = riemann_codebook(a3K, b3K, 8, nn=False)
    lv_r3V, th_r3V = riemann_codebook(a3V, b3V, 8, nn=False)
    register_method(3, "Riemann-TailMatched", (lv_r3K, th_r3K, {"a": a3K, "b": b3K}), (lv_r3V, th_r3V, {"a": a3V, "b": b3V}))

    plm3_K = lloyd_max(calz["K"], 8, pinned=True, lam=0.0, q=2, hist=cal_hist["K"])
    plm3_V = lloyd_max(calz["V"], 8, pinned=True, lam=0.0, q=2, hist=cal_hist["V"])
    register_method(3, "Pinned-LM-MSE",
                    (plm3_K, nn_thresholds(plm3_K), {"lam": 0.0, "q": 2}),
                    (plm3_V, nn_thresholds(plm3_V), {"lam": 0.0, "q": 2}))

    best_plm_tail = {}
    for kind in ("K", "V"):
        best = None
        for lam, q in TAIL_GRID:
            lv = lloyd_max(calz[kind], 8, pinned=True, lam=lam, q=q, hist=cal_hist[kind])
            th = nn_thresholds(lv)
            amse = eval_attn_mse_blocks(attn_blocks, TQ(lv, th, DEV), kind)
            if best is None or amse < best[0]:
                best = (amse, lam, q, lv, th)
        best_plm_tail[kind] = best
        print(f"    3-bit Pinned-LM-Tail [{kind}] chose (lam={best[1]}, q={best[2]}), cal_attn_mse={best[0]:.6f}", flush=True)
    register_method(3, "Pinned-LM-Tail",
                    (best_plm_tail["K"][3], best_plm_tail["K"][4], {"lam": best_plm_tail["K"][1], "q": best_plm_tail["K"][2]}),
                    (best_plm_tail["V"][3], best_plm_tail["V"][4], {"lam": best_plm_tail["V"][1], "q": best_plm_tail["V"][2]}))

    best_riem_attn = {}
    for kind in ("K", "V"):
        best = None
        for lam, q in TAIL_GRID:
            a, b, lv, th, _ = fit_riemann_weighted_nn(*cal_hist[kind], L=8, lam=lam, q=q)
            amse = eval_attn_mse_blocks(attn_blocks, TQ(lv, th, DEV), kind)
            if best is None or amse < best[0]:
                best = (amse, lam, q, a, b, lv, th)
        best_riem_attn[kind] = best
        print(f"    3-bit Riemann-Attn-NN [{kind}] chose (lam={best[1]}, q={best[2]}) a={best[3]:.4f} b={best[4]:.4f}, cal_attn_mse={best[0]:.6f}", flush=True)
    register_method(3, "Riemann-Attn-NN",
                    (best_riem_attn["K"][5], best_riem_attn["K"][6], {"lam": best_riem_attn["K"][1], "q": best_riem_attn["K"][2], "a": best_riem_attn["K"][3], "b": best_riem_attn["K"][4]}),
                    (best_riem_attn["V"][5], best_riem_attn["V"][6], {"lam": best_riem_attn["V"][1], "q": best_riem_attn["V"][2], "a": best_riem_attn["V"][3], "b": best_riem_attn["V"][4]}))
    print(f"3-bit calibration done in {time.time()-t_cal3:.1f}s {elapsed()}", flush=True)

    del attn_blocks
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    # ========================================================================
    # 8. Evaluation Suite (2-bit & 3-bit PPL, R=0, Cross-dataset, Needle, Latency)
    # ========================================================================
    M2_ALL = ["KIVI-INT", "LloydMax-Asym", "Riemann-TailMatched", "Riemann-NN",
              "Pinned-c-MSE", "Pinned-c-Tail", "Pinned-c-Attn"]
    M2_XDOM = ["KIVI-INT", "LloydMax-Asym", "Riemann-NN", "Pinned-c-MSE", "Pinned-c-Attn"]
    tail2_distinct = (
        abs(calib_info["2bit/Pinned-c-Tail"]["K"]["c"] - calib_info["2bit/Pinned-c-Attn"]["K"]["c"]) > 1e-6 or
        abs(calib_info["2bit/Pinned-c-Tail"]["V"]["c"] - calib_info["2bit/Pinned-c-Attn"]["V"]["c"]) > 1e-6
    )
    M2_NEEDLE = ["KIVI-INT", "LloydMax-Asym", "Riemann-NN", "Pinned-c-Attn"] + (["Pinned-c-Tail"] if tail2_distinct else [])

    M3_ALL = ["KIVI-INT", "LloydMax-Asym", "Riemann-TailMatched", "Pinned-LM-MSE", "Pinned-LM-Tail", "Riemann-Attn-NN"]
    M3_R0 = ["KIVI-INT", "LloydMax-Asym", "Pinned-LM-MSE", "Pinned-LM-Tail", "Riemann-Attn-NN"]
    M3_XDOM = ["KIVI-INT", "LloydMax-Asym", "Pinned-LM-Tail", "Riemann-Attn-NN"]
    M3_NEEDLE = ["KIVI-INT", "Pinned-LM-Tail", "Riemann-Attn-NN"]

    results = {
        "model": MODEL, "dtype": str(DTYPE), "smoke": SMOKE,
        "G": G, "R": R_MAIN, "seq": SEQ, "n_test_seq": N_TEST_SEQ,
        "num_layers": NLAYERS, "num_q_heads": N_Q_HEADS, "num_kv_heads": N_KV_HEADS, "head_dim": HEAD_DIM,
        "ppl_fp16_streaming": ppl_fp_stream,
        "calibration": calib_info,
        "ppl": [], "xdomain": [], "needle": [], "system": {},
    }

    print(f"\n=== WikiText-2 Test PPL (R={R_MAIN} & R=0) {elapsed()} ===", flush=True)
    for bits, r128_list, r0_list in ((2, M2_ALL, M2_ALL), (3, M3_ALL, M3_R0)):
        for R, mlist in ((R_MAIN, r128_list), (0, r0_list)):
            for nm in mlist:
                qk, qv = QS[(bits, nm)]
                stats = {}
                t1 = time.time()
                p, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ, qk, qv, R, stats)
                tmse_z = {kd: stats[kd][1] / stats[kd][2] for kd in stats}
                row = dict(
                    bits=bits, R=R, method=nm, ppl=p, L_quant=math.log(p / ppl_fp_stream),
                    cal_attn_mse_K=calib_info[f"{bits}bit/{nm}"]["K"]["cal_attn_mse"],
                    cal_attn_mse_V=calib_info[f"{bits}bit/{nm}"]["V"]["cal_attn_mse"],
                    test_mse_z_K=tmse_z.get("K"), test_mse_z_V=tmse_z.get("V"),
                    secs=round(time.time() - t1, 2),
                )
                results["ppl"].append(row)
                print(f"PPL  {bits}bit R={R:3d} {nm:20s} PPL={p:.4f}  L={row['L_quant']:.5f}  "
                      f"testMSE_z K={tmse_z.get('K', float('nan')):.5f} V={tmse_z.get('V', float('nan')):.5f}  "
                      f"[{row['secs']:.1f}s] {elapsed()}", flush=True)
    mem_log("after WikiText-2 PPL")

    print(f"\n=== Cross-dataset PPL (R={R_MAIN}) {elapsed()} ===", flush=True)
    for dname, ids in xdata.items():
        n = ids.numel() // SEQ
        if n == 0:
            continue
        pfp, _ = eval_ppl(ids, n, SEQ)
        results["xdomain"].append(dict(dataset=dname, bits=16, R=R_MAIN, method="FP16", ppl=pfp, L_quant=0.0))
        print(f"XDOM {dname:18s} FP16                 PPL={pfp:.4f} {elapsed()}", flush=True)
        for bits, mlist in ((2, M2_XDOM), (3, M3_XDOM if (dname == "c4-validation" or SMOKE) else [])):
            for nm in mlist:
                qk, qv = QS[(bits, nm)]
                p, _ = eval_ppl(ids, n, SEQ, qk, qv, R_MAIN)
                results["xdomain"].append(dict(dataset=dname, bits=bits, R=R_MAIN, method=nm, ppl=p, L_quant=math.log(p / pfp)))
                print(f"XDOM {dname:18s} {bits}bit {nm:20s} PPL={p:.4f} {elapsed()}", flush=True)

    print(f"\n=== Needle-in-a-Haystack (lengths={NEEDLE_LENS}, depths={NEEDLE_DEPTHS}) {elapsed()} ===", flush=True)
    def build_needle(total_len, depth, rng_n):
        code = "".join(str(int(d)) for d in rng_n.integers(0, 10, size=6))
        needle = tok(f"\nThe special magic passkey is {code}. Remember it.\n", return_tensors="pt", add_special_tokens=False).input_ids[0]
        q_pre = tok("\n\nWhat is the special magic passkey? The special magic passkey is", return_tensors="pt", add_special_tokens=False).input_ids[0]
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        fixed = len(bos) + needle.numel() + q_pre.numel()
        fill_len = max(total_len - fixed, 32)
        start = int(rng_n.integers(0, max(filler_ids.numel() - fill_len - 1, 1)))
        fill = filler_ids[start:start + fill_len]
        pos = int(depth * fill.numel())
        ids = torch.cat([torch.tensor(bos, dtype=torch.long), fill[:pos], needle, fill[pos:], q_pre])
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
        return tok.decode(gen), gen

    rng_n = np.random.default_rng(2026)
    needles_by_len = {}
    for Ln in NEEDLE_LENS:
        needles_by_len[Ln] = []
        for d in NEEDLE_DEPTHS:
            ids, code = build_needle(Ln, d, rng_n)
            needles_by_len[Ln].append((Ln, d, ids, code))
        print(f"  Built {len(needles_by_len[Ln])} needles for L={Ln} (actual={needles_by_len[Ln][0][2].numel()})", flush=True)

    needle_schedule = [("FP16", 16, None, None, NEEDLE_LENS)]
    for nm in M2_NEEDLE:
        needle_schedule.append((nm, 2, QS[(2, nm)][0], QS[(2, nm)][1], NEEDLE_LENS))
    max_len = max(NEEDLE_LENS)
    for nm in M3_NEEDLE:
        needle_schedule.append((nm, 3, QS[(3, nm)][0], QS[(3, nm)][1], [max_len]))

    for nm, bits, qk, qv, lens_to_run in needle_schedule:
        summary_parts = []
        for Ln in lens_to_run:
            hits = 0
            for _, d, ids, code in needles_by_len[Ln]:
                try:
                    txt, _ = needle_run(ids, qk, qv)
                    ok = code in txt.replace(" ", "")
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    txt, ok = "OOM", False
                hits += int(ok)
                results["needle"].append(dict(method=nm, bits=bits, length=Ln, depth=d, code=code, output=txt, correct=bool(ok)))
                if DEV == "cuda":
                    torch.cuda.empty_cache()
            summary_parts.append(f"L={Ln}:{hits}/{len(needles_by_len[Ln])}")
        print(f"NEEDLE {bits:2d}bit {nm:20s}  " + "  ".join(summary_parts) + f" {elapsed()}", flush=True)
    mem_log("after needle")

    print(f"\n=== System Stats & Decode Latency (prefill={LAT_PREFILL}, gen={LAT_GEN}) {elapsed()} ===", flush=True)
    kv_elems_per_tok = 2 * NLAYERS * N_KV_HEADS * HEAD_DIM
    kv_bytes_fp16 = kv_elems_per_tok * 2.0
    kv_bytes_3bit_kivi = kv_elems_per_tok * (3.25 / 8.0)
    kv_bytes_2bit_kivi = kv_elems_per_tok * (2.25 / 8.0)

    def effective_bits(bits, L, R):
        nq = G * (max(L - R, 0) // G)
        nr = L - nq
        return (nq * (bits + 32.0 / G) + nr * 16.0) / L

    @torch.no_grad()
    def bench_decode_ms(qk, qv):
        ids = test_ids[:LAT_PREFILL].to(DEV)
        cache = make_cache(qk, qv, R_MAIN)
        logits = None
        for s in range(0, LAT_PREFILL, CHUNK):
            logits = fwd(ids[s:s + CHUNK].unsqueeze(0), cache)
        nxt = int(logits[0, -1].argmax())
        for _ in range(2):
            logits = fwd(torch.tensor([[nxt]], device=DEV), cache)
            nxt = int(logits[0, -1].argmax())
        if DEV == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(LAT_GEN):
            logits = fwd(torch.tensor([[nxt]], device=DEV), cache)
            nxt = int(logits[0, -1].argmax())
        if DEV == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t_start) * 1000.0 / LAT_GEN

    lat_fp16 = bench_decode_ms(None, None)
    lat_kivi2 = bench_decode_ms(*QS[(2, "KIVI-INT")])
    lat_pin2 = bench_decode_ms(*QS[(2, "Pinned-c-Attn")])
    lat_pin3 = bench_decode_ms(*QS[(3, "Pinned-LM-Tail")])
    results["system"] = {
        "kv_elems_per_token": kv_elems_per_tok,
        "theoretical_kv_bytes_per_token": {
            "FP16": kv_bytes_fp16,
            "KIVI_3bit_3.25b": kv_bytes_3bit_kivi,
            "KIVI_2bit_2.25b": kv_bytes_2bit_kivi,
        },
        "compression_ratio_vs_fp16": {
            "KIVI_3bit_3.25b": round(16.0 / 3.25, 3),
            "KIVI_2bit_2.25b": round(16.0 / 2.25, 3),
        },
        "effective_bits_R128": {
            f"{b}bit_L{L}": round(effective_bits(b, L, R_MAIN), 4)
            for b in (3, 2) for L in (2048, 4096, 8192)
        },
        "decode_latency_ms_per_token": {
            "prefill_len": LAT_PREFILL, "gen_tokens": LAT_GEN,
            "FP16": round(lat_fp16, 3),
            "KIVI-INT-2bit": round(lat_kivi2, 3),
            "Pinned-LUT-2bit": round(lat_pin2, 3),
            "Pinned-LUT-3bit": round(lat_pin3, 3),
        },
    }
    print(f"  KV bytes/token: FP16={kv_bytes_fp16:.0f} B, 3-bit KIVI(3.25b)={kv_bytes_3bit_kivi:.0f} B "
          f"({16/3.25:.2f}x), 2-bit KIVI(2.25b)={kv_bytes_2bit_kivi:.0f} B ({16/2.25:.2f}x)", flush=True)
    print(f"  Decode latency (ms/tok): FP16={lat_fp16:.2f}, KIVI-INT-2b={lat_kivi2:.2f}, "
          f"Pinned-LUT-2b={lat_pin2:.2f}, Pinned-LUT-3b={lat_pin3:.2f}", flush=True)

    # ========================================================================
    # 9. Markdown Report & JSON Serialization
    # ========================================================================
    bt = chr(96)
    lines = [
        f"# Stage 1b Endpoint-Pinned KIVI KV-Cache Results: {MODEL} ({DTYPE})",
        "",
        f"- **FP16 streaming PPL** (WikiText-2 test, {N_TEST_SEQ}x{SEQ} tokens): **{ppl_fp_stream:.4f}**",
        f"- **Architecture**: layers={NLAYERS}, Q_heads={N_Q_HEADS}, KV_heads={N_KV_HEADS} (GQA {N_Q_HEADS//N_KV_HEADS}x), head_dim={HEAD_DIM}",
        f"- **Calibration**: WikiText-2 train ONLY (zero test leakage); attention-output MSE on {ATTN_N_LAYERS} layers x {ATTN_N_SEQ}x{ATTN_SEQ_LEN} blocks.",
        "",
        "## 1. Selected Calibration Codebooks & Hyperparameters",
        "",
        "| bits | method | K params | K levels | K cal_attn_mse | V params | V levels | V cal_attn_mse |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for bits, mlist in ((2, M2_ALL), (3, M3_ALL)):
        for nm in mlist:
            ck = calib_info[f"{bits}bit/{nm}"]["K"]
            cv = calib_info[f"{bits}bit/{nm}"]["V"]
            pk = {k: round(v, 4) if isinstance(v, float) else v for k, v in ck.items() if k in ("c", "lam", "q", "a", "b")}
            pv = {k: round(v, 4) if isinstance(v, float) else v for k, v in cv.items() if k in ("c", "lam", "q", "a", "b")}
            lk = [round(x, 3) for x in ck["levels"]]
            lv = [round(x, 3) for x in cv["levels"]]
            lines.append(f"| {bits} | {nm} | {bt}{pk}{bt} | {bt}{lk}{bt} | {ck['cal_attn_mse']:.6f} | {bt}{pv}{bt} | {bt}{lv}{bt} | {cv['cal_attn_mse']:.6f} |")
    lines.append("")

    for bits in (2, 3):
        for R in (R_MAIN, 0):
            rows = [r for r in results["ppl"] if r["bits"] == bits and r["R"] == R]
            if not rows:
                continue
            kv = next(r["ppl"] for r in rows if r["method"] == "KIVI-INT")
            lines += [
                f"## {bits}-bit WikiText-2 Test PPL (R={R})",
                "",
                "| method | PPL | L_quant | dPPL vs KIVI-INT | cal_attn_mse (K/V) | test_mse_z (K/V) |",
                "|---|---|---|---|---|---|",
            ]
            for r in rows:
                lines.append(
                    f"| {r['method']} | {r['ppl']:.4f} | {r['L_quant']:.5f} | {r['ppl']-kv:+.4f} | "
                    f"{r['cal_attn_mse_K']:.6f}/{r['cal_attn_mse_V']:.6f} | "
                    f"{r['test_mse_z_K']:.5f}/{r['test_mse_z_V']:.5f} |"
                )
            lines.append("")

    if results["xdomain"]:
        lines += ["## Cross-Dataset PPL (R=128)", "", "| dataset | bits | method | PPL | L_quant |", "|---|---|---|---|---|"]
        for r in results["xdomain"]:
            lines.append(f"| {r['dataset']} | {r['bits']} | {r['method']} | {r['ppl']:.4f} | {r['L_quant']:.5f} |")
        lines.append("")

    lines += [
        "## Needle-in-a-Haystack (passkey exact match)",
        "",
        "| bits | method | " + " | ".join(f"L={L}" for L in NEEDLE_LENS) + " |",
        "|---|---|" + "---|" * len(NEEDLE_LENS),
    ]
    seen = []
    for r in results["needle"]:
        if (r["bits"], r["method"]) not in seen:
            seen.append((r["bits"], r["method"]))
    for bits, nm in seen:
        cells = []
        for L in NEEDLE_LENS:
            sel = [r for r in results["needle"] if r["bits"] == bits and r["method"] == nm and r["length"] == L]
            cells.append(f"{sum(r['correct'] for r in sel)}/{len(sel)}" if sel else "-")
        lines.append(f"| {bits} | {nm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## System / Memory & Decode Latency",
        "",
        f"- **Theoretical KV bytes/token** ({kv_elems_per_tok} KV elems/token): "
        f"FP16 = **{kv_bytes_fp16:.0f} B**, 3-bit KIVI (3.25 b/elem) = **{kv_bytes_3bit_kivi:.0f} B** ({16/3.25:.2f}x), "
        f"2-bit KIVI (2.25 b/elem) = **{kv_bytes_2bit_kivi:.0f} B** ({16/2.25:.2f}x).",
        f"- **Decode latency** (prefill={LAT_PREFILL}, gen={LAT_GEN}): "
        f"FP16 = **{lat_fp16:.2f} ms/tok**, KIVI-INT-2bit = **{lat_kivi2:.2f} ms/tok**, "
        f"Pinned-LUT-2bit = **{lat_pin2:.2f} ms/tok**, Pinned-LUT-3bit = **{lat_pin3:.2f} ms/tok**.",
    ]

    md = "\n".join(lines)
    results["runtime_s"] = round(time.time() - T0, 2)
    if DEV == "cuda":
        results["max_memory_allocated_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        results["max_memory_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

    json_path = OUT + ".json"
    md_path = OUT + ".md"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    with open(md_path, "w") as f:
        f.write(md + "\n")

    print("\n=== STAGE 1B SUMMARY ===\n" + md, flush=True)
    print(f"\nSaved: {json_path} and {md_path}")
    print(f"DONE in {results['runtime_s']:.1f}s", flush=True)

    if not SMOKE:
        try:
            from google.colab import files as colab_files
            colab_files.download(json_path)
            colab_files.download(md_path)
        except Exception:
            pass

if __name__ == "__main__":
    main()
