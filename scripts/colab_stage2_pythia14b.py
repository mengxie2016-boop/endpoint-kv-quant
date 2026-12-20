#!/usr/bin/env python3
"""Stage 2: Cross-Architecture Validation on EleutherAI/pythia-1.4b (GPT-NeoX MHA, FP16)
Endpoint-Preserving, Attention-Calibrated Quantization for 2-3-Bit Streaming KIVI KV Caches.

Protocol (ChatGPT Round 6, zero test-set leakage):
  * Architecture: EleutherAI/pythia-1.4b (GPT-NeoX MHA, 24 layers, 16 Q=KV heads,
    head_dim=128, partial RoPE rotary_pct=0.25, max_position_embeddings=2048, Apache 2.0).
  * Exact KIVI streaming layout:
      - K: per-channel along tokens, G=128 tokens
      - V: per-token along channels, G=128 channels
      - Residual window R=128 (and R=0 pure-quantization pressure test)
      - Strict 2-scalar affine [m, M] -> [-1, 1] normalization for ALL methods
        (B + 0.25 bits/elem => 2.25 b/elem for 2-bit [7.11x], 3.25 b/elem for 3-bit [4.92x]).
  * Calibration-only candidate selection (WikiText-2 train ONLY):
      - Collects real calibration z samples (K, V) AND real post-RoPE (partial RoPE)
        calibration (Q, K_raw, V_raw) blocks directly from GPTNeoXAttention.
      - Computes exact causally-masked FP16 vs quantized attention-output MSE:
            J_K(q_K) = E[ || o(K_hat, V_raw) - o(K_raw, V_raw) ||_2^2 ]
            J_V(q_V) = E[ || o(K_raw, V_hat) - o(K_raw, V_raw) ||_2^2 ]
  * Methods:
      - 2-bit (R=128 & R=0): FP16, KIVI-INT, LloydMax-Asym, Riemann-NN, Pinned-c-MSE, Pinned-c-Attn
      - 3-bit (R=128 & R=0): FP16, KIVI-INT, LloydMax-Asym, Pinned-LM-MSE, Pinned-LM-Tail, Riemann-Attn-NN
  * Datasets:
      - WikiText-2 test (4 x 2048 tokens, R=128 and R=0)
      - C4 validation (2 x 2048 tokens, R=128)
  * 5-Seed Calibration Stability Check:
      - 5 disjoint 8192-token slices from WikiText-2 train for 2-bit Pinned-c-Attn and
        3-bit Riemann-Attn-NN, reporting mean +/- std of selected parameters and
        WikiText-2 test PPL (R=128).
  * Metrics (explicit, zero formula ambiguity):
      - DeltaPPL = PPL_q - PPL_fp
      - DeltaNLL = log(PPL_q) - log(PPL_fp)
      - Rel_DeltaPPL_Red = 1 - DeltaPPL / DeltaPPL_kivi
      - Rel_DeltaNLL_Red = 1 - DeltaNLL / DeltaNLL_kivi
"""
import argparse
import gc
import inspect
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
    p = argparse.ArgumentParser(description="Stage 2 Pythia-1.4B (GPT-NeoX) Endpoint-Pinned KIVI Evaluation")
    p.add_argument("--smoke", action="store_true",
                   help="Run synthetic GPT-NeoX unit tests + short Pythia-70M CPU smoke test")
    p.add_argument("--model", type=str, default=os.environ.get("MODEL", "EleutherAI/pythia-1.4b"))
    p.add_argument("--out", type=str, default=os.environ.get("OUT", "stage2_pythia14b_results"))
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
        c = np.concatenate(([-1.0], inner, [1.0]))
    else:
        c = np.interp(np.linspace(0.5 / k, 1.0 - 0.5 / k, k) * cw[-1], cw, ctr)
    if sym:
        c = 0.5 * (c - c[::-1])
        if pinned:
            c[0], c[-1] = -1.0, 1.0
    for _ in range(iters):
        t = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(t, ctr)
        nc = c.copy()
        j_start = 1 if pinned else 0
        j_end = k - 1 if pinned else k
        for j in range(j_start, j_end):
            m = (idx == j)
            wj = w[m].sum()
            if wj > 0:
                nc[j] = (w[m] * ctr[m]).sum() / wj
        if sym:
            nc = 0.5 * (nc - nc[::-1])
        if pinned:
            nc[0], nc[-1] = -1.0, 1.0
        if np.max(np.abs(nc - c)) < 1e-7:
            c = nc
            break
        c = nc
    return np.sort(c)


def riemann_F(t, a, b):
    t = np.asarray(t, dtype=np.float64)
    return np.sign(t) * (np.abs(t) ** a) * np.exp(-b * np.abs(t))


def riemann_Tinv(u, a, b):
    u = np.asarray(u, dtype=np.float64)
    s = np.sign(u)
    y = np.abs(u)
    t = np.clip(y ** (1.0 / max(a, 0.05)), 0.0, 1.0)
    for _ in range(25):
        f = (t ** a) * np.exp(-b * t) - y
        df = np.maximum((t ** (a - 1.0)) * np.exp(-b * t) * (a - b * t), 1e-12)
        t = np.clip(t - f / df, 0.0, 1.0)
    return s * t


def riemann_codebook(a, b, L, nn=False):
    U = math.exp(-b)
    lv_u = np.linspace(-U, U, L)
    lv_z = riemann_Tinv(lv_u, a, b)
    lv_z[0], lv_z[-1] = -1.0, 1.0
    if nn:
        th_z = nn_thresholds(lv_z)
    else:
        th_u = 0.5 * (lv_u[:-1] + lv_u[1:])
        th_z = riemann_Tinv(th_u, a, b)
    return lv_z, th_z


def apply_cb_np(z, levels, thr):
    return levels[np.searchsorted(thr, z)]


def hist_weighted_mse(ctr, w, w_sum, levels, thr):
    idx = np.searchsorted(thr, ctr)
    err = ctr - levels[idx]
    return float(np.dot(w, err * err) / w_sum)


def sample_mse(z, levels, thr):
    return float(np.mean((z - apply_cb_np(z, levels, thr)) ** 2))


def fit_riemann_exact_stage1(z, L):
    """Exact Stage 1 Riemann-TailMatched fit on calibration z samples (unweighted MSE)."""
    from scipy.optimize import minimize
    best = (1e9, 1.0, 0.0)
    for a in np.linspace(0.4, 2.2, 10):
        for b in np.linspace(0.0, max(0.0, a - 0.12), 7):
            lv, th = riemann_codebook(a, b, L, nn=False)
            e = sample_mse(z, lv, th)
            if e < best[0]:
                best = (e, float(a), float(b))
    def obj(p):
        a, r = p
        if not (0.25 <= a <= 3.0 and 0.0 <= r <= 0.92):
            return 1e6
        lv, th = riemann_codebook(a, r * a, L, nn=False)
        return sample_mse(z, lv, th)
    res = minimize(obj, [best[1], best[2] / max(best[1], 1e-6)], method="Nelder-Mead",
                   options={"maxiter": 140, "xatol": 5e-3, "fatol": 1e-6})
    a = float(np.clip(res.x[0], 0.25, 3.0))
    b = float(np.clip(res.x[1], 0.0, 0.92) * a)
    e = obj([a, b / a])
    if e > best[0]:
        return best[1], best[2], best[0]
    return a, b, float(e)


def fit_riemann_weighted_nn(ctr, h, L, lam, q):
    """Fit Riemann (a, b) with Voronoi NN thresholds on tail-weighted histogram MSE."""
    from scipy.optimize import minimize
    w = h * (1.0 + lam * (np.abs(ctr) ** q)) if lam > 0.0 else h
    w_sum = float(w.sum())
    best = (1e9, 1.0, 0.0)
    for a in np.linspace(0.35, 2.5, 12):
        for r in np.linspace(0.0, 0.92, 8):
            b = r * a
            lv, th = riemann_codebook(a, b, L, nn=True)
            e = hist_weighted_mse(ctr, w, w_sum, lv, th)
            if e < best[0]:
                best = (e, float(a), float(b))
    def obj(p):
        a, r = p
        if not (0.25 <= a <= 3.5 and 0.0 <= r <= 0.94):
            return 1e6
        lv, th = riemann_codebook(a, r * a, L, nn=True)
        return hist_weighted_mse(ctr, w, w_sum, lv, th)
    res = minimize(obj, [best[1], best[2] / max(best[1], 1e-6)], method="Nelder-Mead",
                   options={"maxiter": 160, "xatol": 3e-3, "fatol": 1e-7})
    a = float(np.clip(res.x[0], 0.25, 3.5))
    b = float(np.clip(res.x[1], 0.0, 0.94) * a)
    lv, th = riemann_codebook(a, b, L, nn=True)
    e = hist_weighted_mse(ctr, w, w_sum, lv, th)
    if e > best[0]:
        a, b = best[1], best[2]
        lv, th = riemann_codebook(a, b, L, nn=True)
        e = best[0]
    return a, b, lv, th, float(e)


def pinned_2bit_cb(c):
    lv = np.array([-1.0, -float(c), float(c), 1.0], dtype=np.float64)
    return lv, nn_thresholds(lv)


def fit_pinned_c_weighted(ctr, h, lam=0.0, q=2):
    w = h * (1.0 + lam * (np.abs(ctr) ** q)) if lam > 0.0 else h
    w_sum = float(w.sum())
    best = (1e9, 1.0 / 3.0, None, None)
    for c in C_GRID_2BIT:
        lv, th = pinned_2bit_cb(c)
        e = hist_weighted_mse(ctr, w, w_sum, lv, th)
        if e < best[0]:
            best = (e, float(c), lv, th)
    return best


# ============================================================================
# 2. PyTorch KIVI Quantizer & GPT-NeoX Partial RoPE Helpers
# ============================================================================
class TQ:
    def __init__(self, levels, thr, dev, name="", meta=None):
        self.lv = torch.tensor(levels, dtype=torch.float32, device=dev)
        self.th = torch.tensor(thr, dtype=torch.float32, device=dev)
        self.name = name
        self.meta = meta or {}

    def qz(self, z):
        idx = torch.bucketize(z, self.th)
        return self.lv[idx]


def k_groups(kb):
    # kb: [B, H, G, D] -> per-channel along G tokens -> [B*H*D, G]
    B, H, G_, D = kb.shape
    return kb.permute(0, 1, 3, 2).reshape(-1, G_).float()


def k_ungroup(g, shape):
    B, H, G_, D = shape
    return g.reshape(B, H, D, G_).permute(0, 1, 3, 2)


def v_groups(vb, Gv):
    # vb: [B, H, T, D] -> per-token along Gv channels -> [B*H*T*(D//Gv), Gv]
    return vb.reshape(-1, Gv).float()


def v_ungroup(g, shape):
    return g.reshape(*shape)


def affine_norm(g):
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    c = 0.5 * (mn + mx)
    r = (0.5 * (mx - mn)).clamp_min(1e-6)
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


def apply_partial_rope(q, k, cos, sin):
    """Exact GPT-NeoX partial RoPE (matches transformers.models.gpt_neox.apply_rotary_pos_emb)."""
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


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
# 4. Calibration Attention-Output MSE Block Collector & Evaluator (GPT-NeoX)
# ============================================================================
class AttnCalibBlock:
    """Stores one calibration (Q_tail, K_raw, V_raw) block with pre-normalized KIVI past blocks
    and exact FP16/FP32 reference attention output o_ref & weights P_ref."""
    def __init__(self, q_tail, k_raw, v_raw, G, n_rep, dev, scale=None):
        self.dev = dev
        self.G = G
        self.n_rep = n_rep
        self.T_all = k_raw.shape[2]
        self.T_q = q_tail.shape[2]
        self.T_past = self.T_all - self.T_q
        assert self.T_past > 0 and self.T_past % G == 0
        self.D = q_tail.shape[-1]
        self.scale = (1.0 / math.sqrt(self.D)) if scale is None else float(scale)
        self.Gv = G if self.D % G == 0 else (self.D if self.D < G else math.gcd(self.D, G))

        self.q_tail = q_tail.float().to(dev)
        self.k_res = k_raw[:, :, self.T_past:, :].float().to(dev)
        k_past = k_raw[:, :, :self.T_past, :].float().to(dev)
        v_past = v_raw[:, :, :self.T_past, :].float().to(dev)
        self.v_past_shape = tuple(v_past.shape)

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
def collect_attn_calib_blocks_neox(model, cal_ids, layer_indices, seq_len_attn, n_seq_attn, G, R, dev):
    """Collect post-partial-RoPE (Q_tail, K_raw, V_raw) blocks directly from GPTNeoXAttention."""
    n_q = model.config.num_attention_heads
    n_kv = getattr(model.config, "num_key_value_heads", None) or n_q
    n_rep = n_q // n_kv
    head_dim = model.config.hidden_size // n_q
    captured = {}

    def make_hook(lidx):
        def pre_hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            pe = kwargs.get("position_embeddings", None)
            if hs is None:
                return
            input_shape = hs.shape[:-1]
            hsize = getattr(module, "head_size", head_dim)
            hidden_shape = (*input_shape, -1, 3 * hsize)
            qkv = module.query_key_value(hs).view(hidden_shape).transpose(1, 2)
            q, k, v = qkv.chunk(3, dim=-1)
            if pe is None:
                pos_ids = kwargs.get("position_ids", None)
                if pos_ids is None:
                    pos_ids = torch.arange(hs.shape[1], device=hs.device).unsqueeze(0)
                pe = model.gpt_neox.rotary_emb(hs, pos_ids)
            cos, sin = pe
            q, k = apply_partial_rope(q, k, cos, sin)
            scale = getattr(module, "scaling", 1.0 / math.sqrt(hsize))
            captured[lidx] = (q[:, :, -R:, :].detach().cpu(), k.detach().cpu(), v.detach().cpu(), float(scale))
        return pre_hook

    hooks = [
        model.gpt_neox.layers[li].attention.register_forward_pre_hook(make_hook(li), with_kwargs=True)
        for li in layer_indices
    ]
    blocks = []
    try:
        for si in range(n_seq_attn):
            captured.clear()
            ids = cal_ids[si * seq_len_attn:(si + 1) * seq_len_attn].unsqueeze(0).to(dev)
            model(input_ids=ids, use_cache=False)
            for li in layer_indices:
                q_t, k_r, v_r, sc = captured[li]
                blocks.append(AttnCalibBlock(q_t, k_r, v_r, G=G, n_rep=n_rep, dev=dev, scale=sc))
    finally:
        for h in hooks:
            h.remove()
    return blocks


def eval_attn_mse_blocks(blocks, tq, kind):
    if kind == "K":
        return float(np.mean([b.eval_k_mse(tq) for b in blocks]))
    return float(np.mean([b.eval_v_mse(tq) for b in blocks]))


# ============================================================================
# 5. Metrics Helper (Explicit DeltaPPL & DeltaNLL, zero formula ambiguity)
# ============================================================================
def compute_metrics(ppl_q, ppl_fp, ppl_kivi=None):
    assert math.isfinite(ppl_q) and ppl_q > 0, f"Invalid ppl_q={ppl_q}"
    assert math.isfinite(ppl_fp) and ppl_fp > 0, f"Invalid ppl_fp={ppl_fp}"
    nll_q = math.log(ppl_q)
    nll_fp = math.log(ppl_fp)
    dppl = ppl_q - ppl_fp
    dnll = nll_q - nll_fp
    out = {
        "ppl": round(float(ppl_q), 4),
        "nll": round(float(nll_q), 6),
        "delta_ppl": round(float(dppl), 4),
        "delta_nll": round(float(dnll), 6),
    }
    if ppl_kivi is not None:
        dppl_k = ppl_kivi - ppl_fp
        dnll_k = math.log(ppl_kivi) - nll_fp
        out["rel_ppl_red_vs_kivi"] = round(float(1.0 - dppl / dppl_k), 4) if abs(dppl_k) > 1e-12 else 0.0
        out["rel_nll_red_vs_kivi"] = round(float(1.0 - dnll / dnll_k), 4) if abs(dnll_k) > 1e-12 else 0.0
    return out


def make_fwd_fn(model):
    """Returns warning-free forward helper compatible with transformers 4.x (past_key_values) & 5.x (cache)."""
    sig = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in sig else "past_key_values"

    @torch.no_grad()
    def fwd(ids, cache):
        return model(input_ids=ids, use_cache=True, **{cache_kw: cache}).logits

    return fwd, cache_kw


# ============================================================================
# 6. Synthetic GPT-NeoX Unit Tests (o_ref < 1e-6 & Streaming == Full-Forward)
# ============================================================================
def run_synthetic_unit_tests(dev):
    print("\n=== Synthetic GPT-NeoX Unit Tests ===", flush=True)
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(42)
    cfg = GPTNeoXConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=512,
        rotary_pct=0.25,
    )
    cfg._attn_implementation = "sdpa"
    m = GPTNeoXForCausalLM(cfg).to(dev).float().eval()
    fwd, cache_kw = make_fwd_fn(m)

    G_u, R_u, T_u, CHUNK_u = 32, 32, 128, 32
    ids = torch.randint(0, 256, (T_u,), device=dev)

    # 1) Verify o_ref matches HF SDPA pre-dense output to < 1e-6
    dense_inputs = {}
    def make_dense_hook(li):
        def pre_hook(mod, args):
            dense_inputs[li] = args[0].detach().float().cpu()
        return pre_hook

    dhooks = [m.gpt_neox.layers[li].attention.dense.register_forward_pre_hook(make_dense_hook(li))
              for li in range(cfg.num_hidden_layers)]
    try:
        blocks = collect_attn_calib_blocks_neox(
            m, ids, layer_indices=list(range(cfg.num_hidden_layers)),
            seq_len_attn=T_u, n_seq_attn=1, G=G_u, R=R_u, dev=dev
        )
    finally:
        for h in dhooks:
            h.remove()

    max_err = 0.0
    for li, blk in enumerate(blocks):
        o_ref_flat = blk.o_ref.transpose(1, 2).reshape(1, R_u, -1).cpu()
        hf_pre_dense = dense_inputs[li][:, -R_u:, :]
        err = float((o_ref_flat - hf_pre_dense).abs().max())
        max_err = max(max_err, err)
    print(f"  [Check 1] o_ref vs HF SDPA pre-dense max_abs_err = {max_err:.3e} (< 1e-6 required)", flush=True)
    assert max_err < 1e-6, f"o_ref mismatch: {max_err}"

    # 2) Verify streaming FP32 PPL matches full-forward FP32 PPL
    with torch.no_grad():
        logits_full = m(input_ids=ids.unsqueeze(0), use_cache=False).logits[0].float()
    nll_full = float(torch.nn.functional.cross_entropy(logits_full[:-1], ids[1:], reduction="sum"))
    ppl_full = math.exp(nll_full / (T_u - 1))

    cache = KIVICompandCache(None, None, R=R_u, G=G_u)
    nll_s, cnt_s, prev_last = 0.0, 0, None
    for s in range(0, T_u, CHUNK_u):
        ch = ids[s:s + CHUNK_u].unsqueeze(0)
        lg = fwd(ch, cache)[0].float()
        C = ch.shape[1]
        if prev_last is not None:
            nll_s += float(torch.nn.functional.cross_entropy(prev_last.unsqueeze(0), ch[0, :1]))
            cnt_s += 1
        if C > 1:
            nll_s += float(torch.nn.functional.cross_entropy(lg[:-1], ch[0, 1:], reduction="sum"))
            cnt_s += C - 1
        prev_last = lg[-1]
    ppl_stream = math.exp(nll_s / cnt_s)
    ppl_diff = abs(ppl_stream - ppl_full)
    nq, tot = cache.quantized_fraction(0)
    print(f"  [Check 2] Full PPL={ppl_full:.6f} vs Stream PPL={ppl_stream:.6f} (diff={ppl_diff:.3e}, cache_kw={cache_kw}, n_quant={nq}/{tot})", flush=True)
    assert ppl_diff < 1e-4, f"Streaming PPL mismatch: {ppl_diff}"
    assert nq == T_u - R_u and tot == T_u, f"Expected n_quant={T_u - R_u}, got {nq}/{tot}"

    # 3) Verify R=0 quantizes full sequence & Attn-MSE 3-bit < 2-bit
    cache_r0 = KIVICompandCache(None, None, R=0, G=G_u)
    for s in range(0, T_u, CHUNK_u):
        fwd(ids[s:s + CHUNK_u].unsqueeze(0), cache_r0)
    nq0, tot0 = cache_r0.quantized_fraction(0)
    assert nq0 == T_u and tot0 == T_u, f"R=0 expected {T_u}/{T_u}, got {nq0}/{tot0}"

    lv2 = uniform_levels(4); th2 = nn_thresholds(lv2)
    lv3 = uniform_levels(8); th3 = nn_thresholds(lv3)
    ek2 = eval_attn_mse_blocks(blocks, TQ(lv2, th2, dev), "K")
    ek3 = eval_attn_mse_blocks(blocks, TQ(lv3, th3, dev), "K")
    ev2 = eval_attn_mse_blocks(blocks, TQ(lv2, th2, dev), "V")
    ev3 = eval_attn_mse_blocks(blocks, TQ(lv3, th3, dev), "V")
    print(f"  [Check 3] Attn-MSE: K 2b={ek2:.6f} > 3b={ek3:.6f}; V 2b={ev2:.6f} > 3b={ev3:.6f}; R=0 n_quant={nq0}/{tot0}", flush=True)
    assert math.isfinite(ek2) and math.isfinite(ek3) and ek3 < ek2
    assert math.isfinite(ev2) and math.isfinite(ev3) and ev3 < ev2
    print("  [ALL SYNTHETIC GPT-NEOX UNIT TESTS PASSED]", flush=True)
    return {"o_ref_max_abs_err": max_err, "ppl_full": ppl_full, "ppl_stream": ppl_stream, "ppl_diff": ppl_diff}


# ============================================================================
# 7. Main Experiment Runner
# ============================================================================
def main():
    args = parse_args()
    T0 = time.time()

    def elapsed():
        return f"({time.time()-T0:.0f}s)"

    SMOKE = args.smoke
    SEED = args.seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    unit_test_info = None
    if SMOKE:
        unit_test_info = run_synthetic_unit_tests(DEV)

    MODEL = "EleutherAI/pythia-70m" if SMOKE else args.model
    OUT = "/workspace/uspace_frontier/smoke2_pythia70m_results" if SMOKE else args.out
    G = 128
    R_MAIN = 128
    CHUNK = 128
    SEQ = 512 if SMOKE else 2048
    N_CAL_SEQ = 1 if SMOKE else 4         # 8192 tokens per calib slice in full run
    N_TEST_SEQ = 1 if SMOKE else 4        # 4 x 2048 = 8192 tokens WikiText-2 test
    N_X_SEQ = 1 if SMOKE else 2           # 2 x 2048 = 4096 tokens C4 validation
    ATTN_SEQ_LEN = 512
    ATTN_N_SEQ = 1 if SMOKE else 4        # 4 x 512 = 2048 tokens for attn calib blocks
    ATTN_N_LAYERS = 3 if SMOKE else 6
    CAL_MAX = 60_000 if SMOKE else 250_000
    N_STABILITY_SEEDS = 5
    CAL_SLICE_LEN = max(N_CAL_SEQ * SEQ, ATTN_N_SEQ * ATTN_SEQ_LEN)  # 512 in smoke, 8192 in full

    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = dict(attn_implementation="sdpa")
    DTYPE = torch.float16 if DEV == "cuda" else torch.float32
    try:
        if DEV == "cuda":
            model = GPTNeoXForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda", **kw).eval()
        else:
            model = GPTNeoXForCausalLM.from_pretrained(MODEL, dtype=torch.float32, **kw).eval()
    except TypeError:
        model = GPTNeoXForCausalLM.from_pretrained(
            MODEL, torch_dtype=DTYPE, device_map="cuda" if DEV == "cuda" else None, **kw
        ).eval()

    NLAYERS = model.config.num_hidden_layers
    N_Q_HEADS = model.config.num_attention_heads
    N_KV_HEADS = getattr(model.config, "num_key_value_heads", None) or N_Q_HEADS
    HEAD_DIM = model.config.hidden_size // N_Q_HEADS
    ROTARY_PCT = getattr(model.config, "rotary_pct", 0.25)
    MAX_POS = model.config.max_position_embeddings
    fwd, cache_kw = make_fwd_fn(model)
    print(f"\nLoaded {MODEL} ({DTYPE} on {DEV}), layers={NLAYERS}, Q_heads={N_Q_HEADS}, "
          f"KV_heads={N_KV_HEADS} (MHA), head_dim={HEAD_DIM}, rotary_pct={ROTARY_PCT}, "
          f"max_pos={MAX_POS}, cache_kw={cache_kw} {elapsed()}", flush=True)

    def mem_log(tag):
        if DEV == "cuda":
            print(f"[mem] {tag}: max_alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB, "
                  f"max_res={torch.cuda.max_memory_reserved()/1e9:.2f} GB", flush=True)

    def make_cache(qk=None, qv=None, R=R_MAIN, collect=None, stats=None):
        return KIVICompandCache(qk=qk, qv=qv, R=R, G=G, collect=collect, stats=stats)

    def _load_wt(split):
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
        except Exception:
            import pandas as pd
            fname = {"train": "train-00000-of-00001.parquet",
                     "validation": "validation-00000-of-00001.parquet",
                     "test": "test-00000-of-00001.parquet"}[split]
            df = pd.read_parquet(f"hf://datasets/Salesforce/wikitext/wikitext-2-raw-v1/{fname}")
            return tok("\n\n".join(df["text"].tolist()), return_tensors="pt").input_ids[0]

    train_ids = _load_wt("train")
    test_ids = _load_wt("test")[: N_TEST_SEQ * SEQ]

    c4_ids = None
    c4_source = "c4-validation"
    try:
        from datasets import load_dataset
        c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        txt, ntok = [], 0
        for ex in c4:
            txt.append(ex["text"])
            ntok += len(ex["text"]) // 3
            if ntok > N_X_SEQ * SEQ * 2:
                break
        c4_all = tok("\n\n".join(txt), return_tensors="pt").input_ids[0]
        if c4_all.numel() >= N_X_SEQ * SEQ:
            c4_ids = c4_all[: N_X_SEQ * SEQ]
    except Exception as e:
        print(f"C4 streaming unavailable ({repr(e)[:160]})", flush=True)
        if SMOKE:
            c4_ids = _load_wt("validation")[: N_X_SEQ * SEQ]
            c4_source = "wikitext-2-valid-fallback"

    assert train_ids.numel() >= N_STABILITY_SEEDS * CAL_SLICE_LEN, (
        f"train_ids too short ({train_ids.numel()}) for {N_STABILITY_SEEDS} x {CAL_SLICE_LEN}"
    )
    print(f"Tokens: train={train_ids.numel()} (cal_slice={CAL_SLICE_LEN} x {N_STABILITY_SEEDS} seeds), "
          f"test={test_ids.numel()}, {c4_source}={0 if c4_ids is None else c4_ids.numel()} {elapsed()}", flush=True)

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

    # ---- Verify streaming FP16/FP32 PPL matches full-forward on first test seq ----
    with torch.no_grad():
        seq0 = test_ids[:SEQ].to(DEV)
        lg0 = model(input_ids=seq0.unsqueeze(0), use_cache=False).logits[0].float()
        nll0_full = float(torch.nn.functional.cross_entropy(lg0[:-1], seq0[1:], reduction="sum"))
        ppl0_full = math.exp(nll0_full / (SEQ - 1))
        nll0_s, cnt0_s, _ = stream_nll(seq0, None, None, R_MAIN)
        ppl0_stream = math.exp(nll0_s / cnt0_s)
    print(f"FP consistency check (seq 0): full={ppl0_full:.4f} vs stream={ppl0_stream:.4f} "
          f"(abs diff={abs(ppl0_stream - ppl0_full):.4e}) {elapsed()}", flush=True)
    assert abs(ppl0_stream - ppl0_full) / max(ppl0_full, 1e-6) < 2e-3, (
        f"Streaming FP PPL diverged from full-forward: {ppl0_stream} vs {ppl0_full}"
    )

    t1 = time.time()
    ppl_fp_wt, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ)
    print(f"FP16 streaming PPL (WikiText-2 test, {N_TEST_SEQ}x{SEQ}) = {ppl_fp_wt:.4f} [{time.time()-t1:.1f}s] {elapsed()}", flush=True)

    # ---- Helper: Collect calibration z + attn_blocks for a given disjoint train slice ----
    attn_layers = sorted(set(np.linspace(0, NLAYERS - 1, min(ATTN_N_LAYERS, NLAYERS), dtype=int).tolist()))

    def collect_calibration_slice(slice_ids, seed_idx):
        col = {}
        for i in range(N_CAL_SEQ):
            ids = slice_ids[i * SEQ:(i + 1) * SEQ].to(DEV)
            cache = make_cache(None, None, R_MAIN, collect=col)
            for s in range(0, SEQ, CHUNK):
                fwd(ids[s:s + CHUNK].unsqueeze(0), cache)
        rng = np.random.default_rng(SEED + seed_idx * 1009)
        calz_s, cal_hist_s = {}, {}
        for kind in ("K", "V"):
            z = torch.cat(col[kind]).numpy().astype(np.float64)
            if z.size > CAL_MAX:
                z = z[rng.choice(z.size, CAL_MAX, replace=False)]
            calz_s[kind] = z
            cal_hist_s[kind] = make_histogram(z)
        del col
        blocks_s = collect_attn_calib_blocks_neox(
            model, slice_ids, layer_indices=attn_layers,
            seq_len_attn=ATTN_SEQ_LEN, n_seq_attn=ATTN_N_SEQ, G=G, R=R_MAIN, dev=DEV
        )
        return calz_s, cal_hist_s, blocks_s

    # ---- Main Calibration (Seed 0 slice: train_ids[0 : CAL_SLICE_LEN]) ----
    t1 = time.time()
    calz, cal_hist, attn_blocks = collect_calibration_slice(train_ids[:CAL_SLICE_LEN], seed_idx=0)
    print(f"Seed-0 calibration collected: K={calz['K'].size} V={calz['V'].size}, "
          f"attn_blocks={len(attn_blocks)} (layers={attn_layers}) [{time.time()-t1:.1f}s] {elapsed()}", flush=True)
    mem_log("after seed-0 calib collection")

    # ========================================================================
    # 8. Main Calibration-Only Candidate Selection (ZERO test-set leakage!)
    # ========================================================================
    QS = {}
    calib_info = {}

    def register_method(bits, name, k_tuple, v_tuple):
        lvK, thK, metaK = k_tuple
        lvV, thV, metaV = v_tuple
        tqK = TQ(lvK, thK, DEV, f"{bits}b-{name}-K", metaK)
        tqV = TQ(lvV, thV, DEV, f"{bits}b-{name}-V", metaV)
        metaK, metaV = dict(metaK), dict(metaV)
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
        print(f"  [{bits}bit] {name:18s} | "
              f"K: attn={metaK['cal_attn_mse']:.6f} zMSE={metaK['cal_mse_z']:.5f} lv={np.round(lvK,3).tolist()} | "
              f"V: attn={metaV['cal_attn_mse']:.6f} zMSE={metaV['cal_mse_z']:.5f} lv={np.round(lvV,3).tolist()}",
              flush=True)

    # ---- 2-BIT CALIBRATION (5 quantized methods) ----
    print(f"\n=== 2-bit Calibration (zero test leakage) {elapsed()} ===", flush=True)
    t_cal2 = time.time()
    lv_u2 = uniform_levels(4); th_u2 = nn_thresholds(lv_u2)
    register_method(2, "KIVI-INT", (lv_u2, th_u2, {"c": 1.0 / 3.0}), (lv_u2, th_u2, {"c": 1.0 / 3.0}))

    lm2_K = lloyd_max(calz["K"], 4, pinned=False, hist=cal_hist["K"])
    lm2_V = lloyd_max(calz["V"], 4, pinned=False, hist=cal_hist["V"])
    register_method(2, "LloydMax-Asym", (lm2_K, nn_thresholds(lm2_K), {}), (lm2_V, nn_thresholds(lm2_V), {}))

    a2K, b2K, _ = fit_riemann_exact_stage1(calz["K"], 4)
    a2V, b2V, _ = fit_riemann_exact_stage1(calz["V"], 4)
    lv_rn2K, th_rn2K = riemann_codebook(a2K, b2K, 4, nn=True)
    lv_rn2V, th_rn2V = riemann_codebook(a2V, b2V, 4, nn=True)
    register_method(2, "Riemann-NN",
                    (lv_rn2K, th_rn2K, {"a": a2K, "b": b2K, "c": float(lv_rn2K[2])}),
                    (lv_rn2V, th_rn2V, {"a": a2V, "b": b2V, "c": float(lv_rn2V[2])}))

    _, c2K_mse, lv_p2K_m, th_p2K_m = fit_pinned_c_weighted(*cal_hist["K"], lam=0.0, q=2)
    _, c2V_mse, lv_p2V_m, th_p2V_m = fit_pinned_c_weighted(*cal_hist["V"], lam=0.0, q=2)
    register_method(2, "Pinned-c-MSE",
                    (lv_p2K_m, th_p2K_m, {"c": c2K_mse}),
                    (lv_p2V_m, th_p2V_m, {"c": c2V_mse}))

    def calibrate_pinned_c_attn(blocks_in):
        res = {}
        for kind in ("K", "V"):
            best = None
            for c in C_GRID_2BIT:
                lv, th = pinned_2bit_cb(c)
                amse = eval_attn_mse_blocks(blocks_in, TQ(lv, th, DEV), kind)
                if best is None or amse < best[0]:
                    best = (amse, float(c), lv, th)
            res[kind] = best
        return res

    best_attn_2 = calibrate_pinned_c_attn(attn_blocks)
    register_method(2, "Pinned-c-Attn",
                    (best_attn_2["K"][2], best_attn_2["K"][3], {"c": best_attn_2["K"][1]}),
                    (best_attn_2["V"][2], best_attn_2["V"][3], {"c": best_attn_2["V"][1]}))
    print(f"2-bit calibration done in {time.time()-t_cal2:.1f}s {elapsed()}", flush=True)

    # ---- 3-BIT CALIBRATION (5 quantized methods) ----
    print(f"\n=== 3-bit Calibration (zero test leakage) {elapsed()} ===", flush=True)
    t_cal3 = time.time()
    lv_u3 = uniform_levels(8); th_u3 = nn_thresholds(lv_u3)
    register_method(3, "KIVI-INT", (lv_u3, th_u3, {}), (lv_u3, th_u3, {}))

    lm3_K = lloyd_max(calz["K"], 8, pinned=False, hist=cal_hist["K"])
    lm3_V = lloyd_max(calz["V"], 8, pinned=False, hist=cal_hist["V"])
    register_method(3, "LloydMax-Asym", (lm3_K, nn_thresholds(lm3_K), {}), (lm3_V, nn_thresholds(lm3_V), {}))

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
    register_method(3, "Pinned-LM-Tail",
                    (best_plm_tail["K"][3], best_plm_tail["K"][4], {"lam": best_plm_tail["K"][1], "q": best_plm_tail["K"][2]}),
                    (best_plm_tail["V"][3], best_plm_tail["V"][4], {"lam": best_plm_tail["V"][1], "q": best_plm_tail["V"][2]}))

    def calibrate_riemann_attn_3bit(cal_hist_in, blocks_in):
        res = {}
        for kind in ("K", "V"):
            best = None
            for lam, q in TAIL_GRID:
                a, b, lv, th, _ = fit_riemann_weighted_nn(*cal_hist_in[kind], L=8, lam=lam, q=q)
                amse = eval_attn_mse_blocks(blocks_in, TQ(lv, th, DEV), kind)
                if best is None or amse < best[0]:
                    best = (amse, lam, q, a, b, lv, th)
            res[kind] = best
        return res

    best_riem_attn = calibrate_riemann_attn_3bit(cal_hist, attn_blocks)
    register_method(3, "Riemann-Attn-NN",
                    (best_riem_attn["K"][5], best_riem_attn["K"][6],
                     {"lam": best_riem_attn["K"][1], "q": best_riem_attn["K"][2],
                      "a": best_riem_attn["K"][3], "b": best_riem_attn["K"][4]}),
                    (best_riem_attn["V"][5], best_riem_attn["V"][6],
                     {"lam": best_riem_attn["V"][1], "q": best_riem_attn["V"][2],
                      "a": best_riem_attn["V"][3], "b": best_riem_attn["V"][4]}))
    print(f"3-bit calibration done in {time.time()-t_cal3:.1f}s {elapsed()}", flush=True)

    del attn_blocks, calz, cal_hist
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    # ========================================================================
    # 9. Main Evaluations (WikiText-2 test R=128 & R=0, C4 validation R=128)
    # ========================================================================
    M2 = ["KIVI-INT", "LloydMax-Asym", "Riemann-NN", "Pinned-c-MSE", "Pinned-c-Attn"]
    M3 = ["KIVI-INT", "LloydMax-Asym", "Pinned-LM-MSE", "Pinned-LM-Tail", "Riemann-Attn-NN"]

    def run_eval_suite(ids, n_seq, seq_len, R_val, tag, ppl_fp_val):
        suite = {"FP16": compute_metrics(ppl_fp_val, ppl_fp_val)}
        for bits, mlist in [(2, M2), (3, M3)]:
            bkey = f"{bits}bit"
            suite[bkey] = {}
            raw = {}
            for nm in mlist:
                t1 = time.time()
                qk, qv = QS[(bits, nm)]
                st = {}
                ppl, last = eval_ppl(ids, n_seq, seq_len, qk, qv, R=R_val, stats=st)
                nq, tot = last.quantized_fraction(0)
                raw[nm] = (ppl, st, nq, tot, time.time() - t1)
            ppl_kivi = raw["KIVI-INT"][0]
            for nm in mlist:
                ppl, st, nq, tot, dt = raw[nm]
                m_dict = compute_metrics(ppl, ppl_fp_val, ppl_kivi=ppl_kivi)
                m_dict["zMSE_K"] = round(st["K"][1] / st["K"][2], 6)
                m_dict["zMSE_V"] = round(st["V"][1] / st["V"][2], 6)
                m_dict["n_quant"] = nq
                m_dict["seq_len"] = tot
                suite[bkey][nm] = m_dict
                print(f"  [{tag} | {bkey} | R={R_val}] {nm:16s} | PPL={m_dict['ppl']:.4f} "
                      f"(dPPL={m_dict['delta_ppl']:+.4f}, red={m_dict['rel_ppl_red_vs_kivi']*100:+.1f}%) | "
                      f"dNLL={m_dict['delta_nll']:+.5f} (red={m_dict['rel_nll_red_vs_kivi']*100:+.1f}%) | "
                      f"zMSE={m_dict['zMSE_K']:.5f}/{m_dict['zMSE_V']:.5f} [{dt:.1f}s]", flush=True)
        return suite

    print(f"\n=== Eval 1: WikiText-2 test (R={R_MAIN}, {N_TEST_SEQ}x{SEQ}) {elapsed()} ===", flush=True)
    wt_r128 = run_eval_suite(test_ids, N_TEST_SEQ, SEQ, R_MAIN, "WT2-test", ppl_fp_wt)

    print(f"\n=== Eval 2: WikiText-2 test (R=0 pressure test, {N_TEST_SEQ}x{SEQ}) {elapsed()} ===", flush=True)
    wt_r0 = run_eval_suite(test_ids, N_TEST_SEQ, SEQ, 0, "WT2-R0", ppl_fp_wt)

    c4_r128 = None
    ppl_fp_c4 = None
    if c4_ids is not None:
        print(f"\n=== Eval 3: {c4_source} (R={R_MAIN}, {N_X_SEQ}x{SEQ}) {elapsed()} ===", flush=True)
        t1 = time.time()
        ppl_fp_c4, _ = eval_ppl(c4_ids, N_X_SEQ, SEQ)
        print(f"  [{c4_source}] FP16 PPL = {ppl_fp_c4:.4f} [{time.time()-t1:.1f}s]", flush=True)
        c4_r128 = run_eval_suite(c4_ids, N_X_SEQ, SEQ, R_MAIN, c4_source, ppl_fp_c4)

    # ========================================================================
    # 10. 5-Seed Calibration Stability Check (5 Disjoint WikiText-2 train slices)
    # ========================================================================
    print(f"\n=== Eval 4: 5-Seed Calibration Stability Check ({N_STABILITY_SEEDS} x {CAL_SLICE_LEN} tok slices) {elapsed()} ===", flush=True)
    ppl_kivi2_wt = wt_r128["2bit"]["KIVI-INT"]["ppl"]
    ppl_kivi3_wt = wt_r128["3bit"]["KIVI-INT"]["ppl"]

    stab_2bit = []
    stab_3bit = []

    # Seed 0 reuses main calibration & WikiText-2 test R=128 eval (exact consistency!)
    s0_2m = wt_r128["2bit"]["Pinned-c-Attn"]
    stab_2bit.append({
        "seed": 0,
        "slice_range": [0, CAL_SLICE_LEN],
        "c_K": calib_info["2bit/Pinned-c-Attn"]["K"]["c"],
        "c_V": calib_info["2bit/Pinned-c-Attn"]["V"]["c"],
        "cal_attn_mse_K": calib_info["2bit/Pinned-c-Attn"]["K"]["cal_attn_mse"],
        "cal_attn_mse_V": calib_info["2bit/Pinned-c-Attn"]["V"]["cal_attn_mse"],
        **{k: s0_2m[k] for k in ("ppl", "nll", "delta_ppl", "delta_nll", "rel_ppl_red_vs_kivi", "rel_nll_red_vs_kivi")},
    })
    s0_3m = wt_r128["3bit"]["Riemann-Attn-NN"]
    stab_3bit.append({
        "seed": 0,
        "slice_range": [0, CAL_SLICE_LEN],
        "lam_K": calib_info["3bit/Riemann-Attn-NN"]["K"]["lam"],
        "q_K": calib_info["3bit/Riemann-Attn-NN"]["K"]["q"],
        "a_K": calib_info["3bit/Riemann-Attn-NN"]["K"]["a"],
        "b_K": calib_info["3bit/Riemann-Attn-NN"]["K"]["b"],
        "lam_V": calib_info["3bit/Riemann-Attn-NN"]["V"]["lam"],
        "q_V": calib_info["3bit/Riemann-Attn-NN"]["V"]["q"],
        "a_V": calib_info["3bit/Riemann-Attn-NN"]["V"]["a"],
        "b_V": calib_info["3bit/Riemann-Attn-NN"]["V"]["b"],
        "cal_attn_mse_K": calib_info["3bit/Riemann-Attn-NN"]["K"]["cal_attn_mse"],
        "cal_attn_mse_V": calib_info["3bit/Riemann-Attn-NN"]["V"]["cal_attn_mse"],
        **{k: s0_3m[k] for k in ("ppl", "nll", "delta_ppl", "delta_nll", "rel_ppl_red_vs_kivi", "rel_nll_red_vs_kivi")},
    })
    print(f"  [Seed 0] 2b Pinned-c-Attn: c=({stab_2bit[0]['c_K']:.2f}, {stab_2bit[0]['c_V']:.2f}) PPL={stab_2bit[0]['ppl']:.4f} | "
          f"3b Riemann-Attn-NN: K=({stab_3bit[0]['lam_K']},{stab_3bit[0]['q_K']}) V=({stab_3bit[0]['lam_V']},{stab_3bit[0]['q_V']}) PPL={stab_3bit[0]['ppl']:.4f}",
          flush=True)

    for sidx in range(1, N_STABILITY_SEEDS):
        ts = time.time()
        lo, hi = sidx * CAL_SLICE_LEN, (sidx + 1) * CAL_SLICE_LEN
        _, ch_s, blk_s = collect_calibration_slice(train_ids[lo:hi], seed_idx=sidx)

        b2 = calibrate_pinned_c_attn(blk_s)
        tq2K = TQ(b2["K"][2], b2["K"][3], DEV)
        tq2V = TQ(b2["V"][2], b2["V"][3], DEV)
        ppl2_s, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ, tq2K, tq2V, R=R_MAIN)
        m2_s = compute_metrics(ppl2_s, ppl_fp_wt, ppl_kivi=ppl_kivi2_wt)
        stab_2bit.append({
            "seed": sidx,
            "slice_range": [lo, hi],
            "c_K": b2["K"][1],
            "c_V": b2["V"][1],
            "cal_attn_mse_K": b2["K"][0],
            "cal_attn_mse_V": b2["V"][0],
            **m2_s,
        })

        b3 = calibrate_riemann_attn_3bit(ch_s, blk_s)
        tq3K = TQ(b3["K"][5], b3["K"][6], DEV)
        tq3V = TQ(b3["V"][5], b3["V"][6], DEV)
        ppl3_s, _ = eval_ppl(test_ids, N_TEST_SEQ, SEQ, tq3K, tq3V, R=R_MAIN)
        m3_s = compute_metrics(ppl3_s, ppl_fp_wt, ppl_kivi=ppl_kivi3_wt)
        stab_3bit.append({
            "seed": sidx,
            "slice_range": [lo, hi],
            "lam_K": b3["K"][1],
            "q_K": b3["K"][2],
            "a_K": b3["K"][3],
            "b_K": b3["K"][4],
            "lam_V": b3["V"][1],
            "q_V": b3["V"][2],
            "a_V": b3["V"][3],
            "b_V": b3["V"][4],
            "cal_attn_mse_K": b3["K"][0],
            "cal_attn_mse_V": b3["V"][0],
            **m3_s,
        })

        print(f"  [Seed {sidx}] 2b Pinned-c-Attn: c=({b2['K'][1]:.2f}, {b2['V'][1]:.2f}) PPL={m2_s['ppl']:.4f} | "
              f"3b Riemann-Attn-NN: K=({b3['K'][1]},{b3['K'][2]}) V=({b3['V'][1]},{b3['V'][2]}) PPL={m3_s['ppl']:.4f} "
              f"[{time.time()-ts:.1f}s] {elapsed()}", flush=True)
        del ch_s, blk_s
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    def summarize_keys(rows, keys):
        out = {}
        for k in keys:
            arr = np.array([float(r[k]) for r in rows], dtype=np.float64)
            out[k] = {
                "mean": round(float(arr.mean()), 6),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
                "min": round(float(arr.min()), 6),
                "max": round(float(arr.max()), 6),
            }
        return out

    stab_2_sum = summarize_keys(
        stab_2bit, ["c_K", "c_V", "ppl", "delta_ppl", "delta_nll", "rel_ppl_red_vs_kivi", "rel_nll_red_vs_kivi"]
    )
    stab_3_sum = summarize_keys(
        stab_3bit, ["lam_K", "q_K", "a_K", "b_K", "lam_V", "q_V", "a_V", "b_V",
                    "ppl", "delta_ppl", "delta_nll", "rel_ppl_red_vs_kivi", "rel_nll_red_vs_kivi"]
    )

    # ========================================================================
    # 11. System / Theoretical KV Memory Stats
    # ========================================================================
    kv_elems_per_tok = 2 * NLAYERS * N_KV_HEADS * HEAD_DIM
    kv_bytes_fp16 = kv_elems_per_tok * 2.0
    kv_bytes_3bit = kv_elems_per_tok * (3.25 / 8.0)
    kv_bytes_2bit = kv_elems_per_tok * (2.25 / 8.0)

    # ========================================================================
    # 12. Save JSON & Markdown Summary
    # ========================================================================
    results = {
        "model": MODEL,
        "architecture": "GPT-NeoX (MHA)",
        "dtype": str(DTYPE),
        "device": DEV,
        "smoke": SMOKE,
        "config": {
            "num_hidden_layers": NLAYERS,
            "num_attention_heads": N_Q_HEADS,
            "num_key_value_heads": N_KV_HEADS,
            "head_dim": HEAD_DIM,
            "rotary_pct": ROTARY_PCT,
            "max_position_embeddings": MAX_POS,
            "G": G,
            "R_main": R_MAIN,
            "chunk": CHUNK,
            "seq_len": SEQ,
            "n_cal_seq": N_CAL_SEQ,
            "n_test_seq": N_TEST_SEQ,
            "n_x_seq": N_X_SEQ,
            "attn_layers": attn_layers,
            "attn_seq_len": ATTN_SEQ_LEN,
            "attn_n_seq": ATTN_N_SEQ,
            "n_stability_seeds": N_STABILITY_SEEDS,
            "cal_slice_len": CAL_SLICE_LEN,
        },
        "unit_tests": unit_test_info,
        "fp_consistency": {
            "seq0_full_ppl": round(ppl0_full, 6),
            "seq0_stream_ppl": round(ppl0_stream, 6),
            "abs_diff": round(abs(ppl0_stream - ppl0_full), 8),
        },
        "calibration_seed0": calib_info,
        "wikitext2_test_r128": wt_r128,
        "wikitext2_test_r0": wt_r0,
        "c4_validation_r128": {"source": c4_source, "results": c4_r128},
        "stability_5seed": {
            "2bit_Pinned-c-Attn": {"per_seed": stab_2bit, "summary": stab_2_sum},
            "3bit_Riemann-Attn-NN": {"per_seed": stab_3bit, "summary": stab_3_sum},
        },
        "system": {
            "kv_elems_per_tok": kv_elems_per_tok,
            "kv_bytes_fp16": kv_bytes_fp16,
            "kv_bytes_3bit_kivi": kv_bytes_3bit,
            "kv_bytes_2bit_kivi": kv_bytes_2bit,
            "compression_3bit": round(16.0 / 3.25, 2),
            "compression_2bit": round(16.0 / 2.25, 2),
        },
    }

    def fmt_table(suite, bits, mlist):
        fp_m = suite["FP16"]
        rows = [
            "| Method | PPL | ΔPPL | Rel ΔPPL Red vs KIVI | NLL | ΔNLL | Rel ΔNLL Red vs KIVI | zMSE (K / V) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| FP16 | {fp_m['ppl']:.4f} | +0.0000 | — | {fp_m['nll']:.5f} | +0.00000 | — | — |",
        ]
        bdata = suite[f"{bits}bit"]
        for nm in mlist:
            m = bdata[nm]
            rows.append(
                f"| {nm} | {m['ppl']:.4f} | {m['delta_ppl']:+.4f} | {m['rel_ppl_red_vs_kivi']*100:+.1f}% | "
                f"{m['nll']:.5f} | {m['delta_nll']:+.5f} | {m['rel_nll_red_vs_kivi']*100:+.1f}% | "
                f"{m['zMSE_K']:.5f} / {m['zMSE_V']:.5f} |"
            )
        return rows

    lines = [
        f"# Stage 2: Cross-Architecture Validation on `{MODEL}` (GPT-NeoX MHA)",
        "",
        f"- **Architecture**: GPT-NeoX MHA (`L={NLAYERS}`, `H_q=H_kv={N_Q_HEADS}`, `D={HEAD_DIM}`, `rotary_pct={ROTARY_PCT}`, `max_pos={MAX_POS}`)",
        f"- **KIVI Layout**: `G={G}`, per-channel K / per-token V, strict 2-scalar affine `[m, M] -> [-1, 1]` (`2.25 b/elem` @ 2-bit = `7.11x`, `3.25 b/elem` @ 3-bit = `4.92x`)",
        f"- **Calibration**: WikiText-2 `train` ONLY (zero test-set leakage); FP streaming consistency diff = `{abs(ppl0_stream - ppl0_full):.3e}`",
        "- **Metric definitions**: `ΔPPL = PPL_q - PPL_fp`, `ΔNLL = log(PPL_q) - log(PPL_fp)`, "
        "`Rel ΔPPL Red = 1 - ΔPPL / ΔPPL_kivi`, `Rel ΔNLL Red = 1 - ΔNLL / ΔNLL_kivi`.",
        "",
        f"## 1. WikiText-2 Test (`R={R_MAIN}`, `{N_TEST_SEQ} x {SEQ}` tokens)",
        "",
        "### 2-bit (`R=128`)",
        *fmt_table(wt_r128, 2, M2),
        "",
        "### 3-bit (`R=128`)",
        *fmt_table(wt_r128, 3, M3),
        "",
        f"## 2. WikiText-2 Test Pure Quantization Pressure Test (`R=0`, `{N_TEST_SEQ} x {SEQ}` tokens)",
        "",
        "### 2-bit (`R=0`)",
        *fmt_table(wt_r0, 2, M2),
        "",
        "### 3-bit (`R=0`)",
        *fmt_table(wt_r0, 3, M3),
        "",
    ]
    if c4_r128 is not None:
        lines += [
            f"## 3. Cross-Dataset `{c4_source}` (`R={R_MAIN}`, `{N_X_SEQ} x {SEQ}` tokens)",
            "",
            "### 2-bit (`R=128`)",
            *fmt_table(c4_r128, 2, M2),
            "",
            "### 3-bit (`R=128`)",
            *fmt_table(c4_r128, 3, M3),
            "",
        ]

    lines += [
        f"## 4. 5-Seed Calibration Stability Check ({N_STABILITY_SEEDS} Disjoint `{CAL_SLICE_LEN}`-Token WikiText-2 Train Slices, Evaluated on WikiText-2 Test `R={R_MAIN}`)",
        "",
        "### 2-bit `Pinned-c-Attn`",
        f"- **Selected `c_K`**: `{stab_2_sum['c_K']['mean']:.4f} ± {stab_2_sum['c_K']['std']:.4f}` (range `[{stab_2_sum['c_K']['min']:.2f}, {stab_2_sum['c_K']['max']:.2f}]`)",
        f"- **Selected `c_V`**: `{stab_2_sum['c_V']['mean']:.4f} ± {stab_2_sum['c_V']['std']:.4f}` (range `[{stab_2_sum['c_V']['min']:.2f}, {stab_2_sum['c_V']['max']:.2f}]`)",
        f"- **WikiText-2 test PPL (`R=128`)**: **`{stab_2_sum['ppl']['mean']:.4f} ± {stab_2_sum['ppl']['std']:.4f}`** "
        f"(vs `KIVI-INT = {ppl_kivi2_wt:.4f}`; `ΔPPL = {stab_2_sum['delta_ppl']['mean']:+.4f} ± {stab_2_sum['delta_ppl']['std']:.4f}`, "
        f"`Rel ΔPPL Red = {stab_2_sum['rel_ppl_red_vs_kivi']['mean']*100:+.1f}% ± {stab_2_sum['rel_ppl_red_vs_kivi']['std']*100:.1f}%`, "
        f"`Rel ΔNLL Red = {stab_2_sum['rel_nll_red_vs_kivi']['mean']*100:+.1f}% ± {stab_2_sum['rel_nll_red_vs_kivi']['std']*100:.1f}%`)",
        "",
        "| Seed | Slice | c_K | c_V | PPL | ΔPPL | Rel ΔPPL Red | ΔNLL | Rel ΔNLL Red |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {r['seed']} | {r['slice_range'][0]}:{r['slice_range'][1]} | {r['c_K']:.2f} | {r['c_V']:.2f} | "
            f"{r['ppl']:.4f} | {r['delta_ppl']:+.4f} | {r['rel_ppl_red_vs_kivi']*100:+.1f}% | "
            f"{r['delta_nll']:+.5f} | {r['rel_nll_red_vs_kivi']*100:+.1f}% |"
            for r in stab_2bit
        ],
        "",
        "### 3-bit `Riemann-Attn-NN`",
        f"- **Selected K `(λ, q)`**: `λ = {stab_3_sum['lam_K']['mean']:.2f} ± {stab_3_sum['lam_K']['std']:.2f}`, `q = {stab_3_sum['q_K']['mean']:.2f} ± {stab_3_sum['q_K']['std']:.2f}`",
        f"- **Selected V `(λ, q)`**: `λ = {stab_3_sum['lam_V']['mean']:.2f} ± {stab_3_sum['lam_V']['std']:.2f}`, `q = {stab_3_sum['q_V']['mean']:.2f} ± {stab_3_sum['q_V']['std']:.2f}`",
        f"- **WikiText-2 test PPL (`R=128`)**: **`{stab_3_sum['ppl']['mean']:.4f} ± {stab_3_sum['ppl']['std']:.4f}`** "
        f"(vs `KIVI-INT = {ppl_kivi3_wt:.4f}`; `ΔPPL = {stab_3_sum['delta_ppl']['mean']:+.4f} ± {stab_3_sum['delta_ppl']['std']:.4f}`, "
        f"`Rel ΔPPL Red = {stab_3_sum['rel_ppl_red_vs_kivi']['mean']*100:+.1f}% ± {stab_3_sum['rel_ppl_red_vs_kivi']['std']*100:.1f}%`, "
        f"`Rel ΔNLL Red = {stab_3_sum['rel_nll_red_vs_kivi']['mean']*100:+.1f}% ± {stab_3_sum['rel_nll_red_vs_kivi']['std']*100:.1f}%`)",
        "",
        "| Seed | Slice | K (λ, q) | V (λ, q) | PPL | ΔPPL | Rel ΔPPL Red | ΔNLL | Rel ΔNLL Red |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
        *[
            f"| {r['seed']} | {r['slice_range'][0]}:{r['slice_range'][1]} | ({r['lam_K']}, {r['q_K']}) | ({r['lam_V']}, {r['q_V']}) | "
            f"{r['ppl']:.4f} | {r['delta_ppl']:+.4f} | {r['rel_ppl_red_vs_kivi']*100:+.1f}% | "
            f"{r['delta_nll']:+.5f} | {r['rel_nll_red_vs_kivi']*100:+.1f}% |"
            for r in stab_3bit
        ],
        "",
        "## 5. System / KV Memory Footprint",
        f"- **Theoretical KV bytes/token** ({kv_elems_per_tok} KV elems/token): "
        f"FP16 = **{kv_bytes_fp16:.0f} B**, 3-bit KIVI (3.25 b/elem) = **{kv_bytes_3bit:.0f} B** ({16/3.25:.2f}x), "
        f"2-bit KIVI (2.25 b/elem) = **{kv_bytes_2bit:.0f} B** ({16/2.25:.2f}x).",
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

    print("\n=== STAGE 2 SUMMARY ===\n" + md, flush=True)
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
