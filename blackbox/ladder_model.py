"""Two-layer transformer decoder ladder (NumPy and optional PyTorch backends).

The ladder consumes backbone token embeddings, performs causal self-attention
and cross-attention to Lmid / Llast rows, and emits a bias added to the
backbone's final norm (result_norm).  The PyTorch backend is used when torch is
installed (training + inference); the NumPy backend is a dependency-free
inference fallback with identical semantics.
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:  # torch is optional: core inference works with NumPy only
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _HAS_TORCH = False


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) *
                                    (x + 0.044715 * x ** 3)))


@dataclass
class LadderConfig:
    n_layers: int = 2
    n_embd: int = 4096
    d_model: int = 512
    n_heads: int = 8
    d_ff: Optional[int] = None
    act_dim: Optional[int] = None
    mid_dim: Optional[int] = None
    last_dim: Optional[int] = None
    n_embd_in: Optional[int] = None
    mlp_act: str = "swiglu"
    pos_encoding: str = "rope"
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    cross_sources: Tuple[str, ...] = ("mid", "last")
    lmid_node: str = "l_out-19"
    llast_node: str = "result_norm"
    toknod_node: str = "inp_tokens"

    def __post_init__(self):
        self.n_layers = int(self.n_layers)
        self.n_embd = int(self.n_embd)
        self.d_model = int(self.d_model)
        self.n_heads = int(self.n_heads)
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        self.d_ff = int(self.d_ff)
        if self.act_dim is None:
            self.act_dim = self.n_embd
        self.act_dim = int(self.act_dim)
        if self.mid_dim is None:
            self.mid_dim = self.act_dim
        if self.last_dim is None:
            self.last_dim = self.act_dim
        self.mid_dim = int(self.mid_dim)
        self.last_dim = int(self.last_dim)
        if self.n_embd_in is None:
            self.n_embd_in = self.n_embd
        self.n_embd_in = int(self.n_embd_in)
        if isinstance(self.cross_sources, str):
            self.cross_sources = tuple(self.cross_sources.split(","))
        else:
            self.cross_sources = tuple(self.cross_sources)
        if not self.cross_sources:
            self.cross_sources = ("mid", "last")
        while len(self.cross_sources) < self.n_layers:
            self.cross_sources = self.cross_sources + (self.cross_sources[-1],)
        self.cross_sources = self.cross_sources[:self.n_layers]
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model (%d) must be divisible by n_heads (%d)" %
                             (self.d_model, self.n_heads))
        if (self.d_model // self.n_heads) % 2 != 0 and self.pos_encoding == "rope":
            raise ValueError("head_dim must be even for RoPE")
        if self.mlp_act not in ("swiglu", "gelu"):
            raise ValueError("mlp_act must be 'swiglu' or 'gelu'")
        if self.pos_encoding not in ("rope", "none"):
            raise ValueError("pos_encoding must be 'rope' or 'none'")

    def source_dim(self, layer_idx: int) -> int:
        src = self.cross_sources[layer_idx]
        if src == "mid":
            return self.mid_dim
        if src == "last":
            return self.last_dim
        raise ValueError("unknown cross source %r" % (src,))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cross_sources"] = list(self.cross_sources)
        return d

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]] = None, **overrides) -> "LadderConfig":
        d = dict(d or {})
        d.update({k: v for k, v in overrides.items() if v is not None})
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in names}
        return cls(**d)

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def items(self):
        return self.to_dict().items()

    def keys(self):
        return self.to_dict().keys()


def resolve_config(config: Any = None, **kwargs) -> LadderConfig:
    if isinstance(config, LadderConfig):
        cfg = config
        if kwargs:
            cfg = LadderConfig.from_dict(cfg.to_dict(), **kwargs)
        return cfg
    if isinstance(config, dict):
        return LadderConfig.from_dict(config, **kwargs)
    if config is None:
        return LadderConfig.from_dict({}, **kwargs)
    raise TypeError("config must be LadderConfig, dict or None")


# ---------------------------------------------------------------- NumPy backend
def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def _softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _rope_np(x: np.ndarray, pos, theta: float) -> np.ndarray:
    # x: (..., H, Dh); pos: (...) matching all dims except H, Dh
    Dh = x.shape[-1]
    half = Dh // 2
    inv = (theta ** (-np.arange(0, Dh, 2, dtype=np.float64) / Dh))
    ang = np.asarray(pos, dtype=np.float64)[..., None] * inv
    cos = np.cos(ang)[..., None, :].astype(x.dtype)
    sin = np.sin(ang)[..., None, :].astype(x.dtype)
    xr = x.reshape(*x.shape[:-1], half, 2)
    even = xr[..., 0]
    odd = xr[..., 1]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    return np.stack([out_even, out_odd], axis=-1).reshape(x.shape)


class LadderStateNumpy:
    def __init__(self, model: "TransformerLadderNumpy"):
        self.model = model
        self.pos = 0
        self.self_k = [None] * model.config.n_layers
        self.self_v = [None] * model.config.n_layers
        self.cross_k = [None] * model.config.n_layers
        self.cross_v = [None] * model.config.n_layers

    def clone(self):
        s = LadderStateNumpy(self.model)
        s.pos = self.pos
        s.self_k = [None if x is None else x.copy() for x in self.self_k]
        s.self_v = [None if x is None else x.copy() for x in self.self_v]
        s.cross_k = [None if x is None else x.copy() for x in self.cross_k]
        s.cross_v = [None if x is None else x.copy() for x in self.cross_v]
        return s

    def step(self, x_t, lmid_t, llast_t):
        return self.model._step_np(x_t, lmid_t, llast_t, self)


class TransformerLadderNumpy:
    def __init__(self, config: Any = None, seed: int = 0, **kwargs):
        self.config = resolve_config(config, **kwargs)
        self.cfg = self.config
        self.device = "cpu"
        self.training = True
        self.state: Dict[str, np.ndarray] = {}
        self._init_params(seed)

    def _init_params(self, seed: int = 0):
        cfg = self.config
        rng = np.random.RandomState(seed)
        d, H, ff = cfg.d_model, cfg.n_heads, cfg.d_ff
        out = cfg.n_embd

        def randn(*shape, std=0.02):
            return (rng.randn(*shape) * std).astype(np.float32)

        st: Dict[str, np.ndarray] = {}
        if cfg.n_embd_in != d:
            st["in_proj.weight"] = randn(d, cfg.n_embd_in)
        for i in range(cfg.n_layers):
            p = "layers.%d." % i
            src_dim = cfg.source_dim(i)
            st[p + "norm1.weight"] = np.ones(d, dtype=np.float32)
            st[p + "self_attn.q_proj.weight"] = randn(d, d)
            st[p + "self_attn.k_proj.weight"] = randn(d, d)
            st[p + "self_attn.v_proj.weight"] = randn(d, d)
            st[p + "self_attn.o_proj.weight"] = randn(d, d)
            st[p + "norm2.weight"] = np.ones(d, dtype=np.float32)
            st[p + "cross_attn.q_proj.weight"] = randn(d, d)
            st[p + "cross_attn.k_proj.weight"] = randn(d, src_dim)
            st[p + "cross_attn.v_proj.weight"] = randn(d, src_dim)
            st[p + "cross_attn.o_proj.weight"] = randn(d, d)
            st[p + "norm3.weight"] = np.ones(d, dtype=np.float32)
            if cfg.mlp_act == "swiglu":
                st[p + "mlp.gate_proj.weight"] = randn(ff, d)
                st[p + "mlp.up_proj.weight"] = randn(ff, d)
                st[p + "mlp.down_proj.weight"] = randn(d, ff)
            else:
                st[p + "mlp.fc1.weight"] = randn(ff, d)
                st[p + "mlp.fc2.weight"] = randn(d, ff)
        st["ln_f.weight"] = np.ones(d, dtype=np.float32)
        st["head.weight"] = np.zeros((out, d), dtype=np.float32)
        st["head.bias"] = np.zeros(out, dtype=np.float32)
        self.state = st

    def parameters(self):
        return list(self.state.values())

    def named_parameters(self):
        return list(self.state.items())

    def state_dict(self):
        return {k: v.copy() for k, v in self.state.items()}

    def load_state_dict(self, state: Dict[str, np.ndarray], strict: bool = True):
        missing = [k for k in self.state if k not in state]
        unexpected = [k for k in state if k not in self.state] if strict else []
        if strict and (missing or unexpected):
            raise KeyError("state_dict mismatch: missing=%s unexpected=%s" %
                           (missing, unexpected))
        for k in self.state:
            if k in state:
                v = np.asarray(state[k], dtype=np.float32)
                if v.shape != self.state[k].shape:
                    raise ValueError("shape mismatch for %s: %s vs %s" %
                                     (k, v.shape, self.state[k].shape))
                self.state[k] = v
        return self

    def eval(self):
        self.training = False
        return self

    def train(self, mode: bool = True):
        self.training = bool(mode)
        return self

    def to(self, device=None, dtype=None):
        return self

    def _w(self, name: str) -> np.ndarray:
        return self.state[name]

    def _project_input(self, x: np.ndarray) -> np.ndarray:
        if "in_proj.weight" in self.state:
            return x @ self._w("in_proj.weight").T
        return x

    def _mlp_np(self, h: np.ndarray, p: str) -> np.ndarray:
        cfg = self.config
        if cfg.mlp_act == "swiglu":
            g = h @ self._w(p + "mlp.gate_proj.weight").T
            u = h @ self._w(p + "mlp.up_proj.weight").T
            m = _silu(g) * u
            return m @ self._w(p + "mlp.down_proj.weight").T
        m = h @ self._w(p + "mlp.fc1.weight").T
        m = _gelu_tanh(m)
        return m @ self._w(p + "mlp.fc2.weight").T

    def _forward_full(self, x, lmid, llast, collect_caches=False):
        cfg = self.config
        x = np.asarray(x, dtype=np.float32)
        lmid = np.asarray(lmid, dtype=np.float32)
        llast = np.asarray(llast, dtype=np.float32)
        squeeze = False
        if x.ndim == 2:
            x = x[None]
            lmid = lmid[None]
            llast = llast[None]
            squeeze = True
        if x.ndim != 3:
            raise ValueError("x must be (B,T,D) or (T,D)")
        B, T, _ = x.shape
        if lmid.shape[:2] != (B, T) or llast.shape[:2] != (B, T):
            raise ValueError("lmid/llast shape must match x (B,T,...): %s %s %s" %
                             (x.shape, lmid.shape, llast.shape))
        h = self._project_input(x)
        eps = cfg.norm_eps
        dh = cfg.d_model // cfg.n_heads
        scale = 1.0 / math.sqrt(dh)
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)
        pos = np.arange(T, dtype=np.float64)[None, :].repeat(B, axis=0)
        caches = None
        if collect_caches:
            caches = {"self_k": [], "self_v": [], "cross_k": [], "cross_v": []}

        for li in range(cfg.n_layers):
            p = "layers.%d." % li
            cfg_src = cfg.cross_sources[li]
            src = lmid if cfg_src == "mid" else llast

            # self attention
            n1 = _rms_norm_np(h, self._w(p + "norm1.weight"), eps)
            q = (n1 @ self._w(p + "self_attn.q_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            k = (n1 @ self._w(p + "self_attn.k_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            v = (n1 @ self._w(p + "self_attn.v_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            if cfg.pos_encoding == "rope":
                q = _rope_np(q, pos, cfg.rope_theta)
                k = _rope_np(k, pos, cfg.rope_theta)
            scores = np.einsum("bthd,bshd->bhts", q, k) * scale
            scores = np.where(causal[None, None, :, :], -np.inf, scores)
            attn = _softmax_np(scores)
            out = np.einsum("bhts,bshd->bthd", attn, v).reshape(B, T, cfg.d_model)
            out = out @ self._w(p + "self_attn.o_proj.weight").T
            h = h + out

            # cross attention
            n2 = _rms_norm_np(h, self._w(p + "norm2.weight"), eps)
            qc = (n2 @ self._w(p + "cross_attn.q_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            kc = (src @ self._w(p + "cross_attn.k_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            vc = (src @ self._w(p + "cross_attn.v_proj.weight").T).reshape(B, T, cfg.n_heads, dh)
            cscores = np.einsum("bthd,bshd->bhts", qc, kc) * scale
            cscores = np.where(causal[None, None, :, :], -np.inf, cscores)
            cattn = _softmax_np(cscores)
            cout = np.einsum("bhts,bshd->bthd", cattn, vc).reshape(B, T, cfg.d_model)
            cout = cout @ self._w(p + "cross_attn.o_proj.weight").T
            h = h + cout

            # MLP
            n3 = _rms_norm_np(h, self._w(p + "norm3.weight"), eps)
            h = h + self._mlp_np(n3, p)

            if collect_caches:
                caches["self_k"].append(k[0].copy())
                caches["self_v"].append(v[0].copy())
                caches["cross_k"].append(kc[0].copy())
                caches["cross_v"].append(vc[0].copy())

        hn = _rms_norm_np(h, self._w("ln_f.weight"), eps)
        bias = hn @ self._w("head.weight").T + self._w("head.bias")
        if squeeze:
            return bias[0], h[0], caches
        return bias, h, caches

    def forward(self, x, lmid=None, llast=None, return_states=False):
        old_api = (llast is None and lmid is not None)
        if old_api:
            # legacy 2-arg SeqLadder API: (lmid_rows, last_rows) -> biased y
            old_lmid, old_llast = x, lmid
            bias, h, _ = self._forward_full(old_lmid, old_lmid, old_llast,
                                            collect_caches=False)
            y = old_llast + bias
            return (y, h) if return_states else y
        if lmid is None or llast is None:
            raise TypeError("forward expects (x, lmid, llast)")
        bias, h, _ = self._forward_full(x, lmid, llast, collect_caches=False)
        if return_states:
            return bias, h
        return bias

    def __call__(self, x, lmid=None, llast=None, return_states=False):
        return self.forward(x, lmid, llast, return_states=return_states)

    def forward_biased(self, x, lmid, llast):
        bias = self.forward(x, lmid, llast)
        return llast + bias, bias

    def states(self, x, lmid=None, llast=None):
        if llast is None and lmid is not None:
            old_lmid, old_llast = x, lmid
            _, h, _ = self._forward_full(old_lmid, old_lmid, old_llast,
                                         collect_caches=False)
            return h
        if lmid is None or llast is None:
            raise TypeError("states expects (x, lmid, llast) or (lmid, llast)")
        _, h, _ = self._forward_full(x, lmid, llast, collect_caches=False)
        return h

    def _step_np(self, x_t, lmid_t, llast_t, state: LadderStateNumpy):
        cfg = self.config
        x_t = np.asarray(x_t, dtype=np.float32)
        lmid_t = np.asarray(lmid_t, dtype=np.float32).reshape(-1)
        llast_t = np.asarray(llast_t, dtype=np.float32).reshape(-1)
        squeeze = False
        if x_t.ndim == 2 and x_t.shape[0] == 1:
            x_t = x_t[0]
            squeeze = True
        elif x_t.ndim != 1:
            raise ValueError("incremental step expects one row")
        h = self._project_input(x_t)
        eps = cfg.norm_eps
        dh = cfg.d_model // cfg.n_heads
        scale = 1.0 / math.sqrt(dh)
        pos = state.pos
        for li in range(cfg.n_layers):
            p = "layers.%d." % li
            src_t = lmid_t if cfg.cross_sources[li] == "mid" else llast_t
            n1 = _rms_norm_np(h, self._w(p + "norm1.weight"), eps)
            q = (n1 @ self._w(p + "self_attn.q_proj.weight").T).reshape(cfg.n_heads, dh)
            k = (n1 @ self._w(p + "self_attn.k_proj.weight").T).reshape(cfg.n_heads, dh)
            v = (n1 @ self._w(p + "self_attn.v_proj.weight").T).reshape(cfg.n_heads, dh)
            if cfg.pos_encoding == "rope":
                q = _rope_np(q, pos, cfg.rope_theta)
                k = _rope_np(k, pos, cfg.rope_theta)
            if state.self_k[li] is None:
                state.self_k[li] = k[None].copy()
                state.self_v[li] = v[None].copy()
            else:
                state.self_k[li] = np.concatenate([state.self_k[li], k[None]], axis=0)
                state.self_v[li] = np.concatenate([state.self_v[li], v[None]], axis=0)
            scores = np.einsum("hd,shd->hs", q, state.self_k[li]) * scale
            attn = _softmax_np(scores)
            out = np.einsum("hs,shd->hd", attn, state.self_v[li]).reshape(cfg.d_model)
            h = h + out @ self._w(p + "self_attn.o_proj.weight").T

            n2 = _rms_norm_np(h, self._w(p + "norm2.weight"), eps)
            qc = (n2 @ self._w(p + "cross_attn.q_proj.weight").T).reshape(cfg.n_heads, dh)
            kc = (src_t @ self._w(p + "cross_attn.k_proj.weight").T).reshape(cfg.n_heads, dh)
            vc = (src_t @ self._w(p + "cross_attn.v_proj.weight").T).reshape(cfg.n_heads, dh)
            if state.cross_k[li] is None:
                state.cross_k[li] = kc[None].copy()
                state.cross_v[li] = vc[None].copy()
            else:
                state.cross_k[li] = np.concatenate([state.cross_k[li], kc[None]], axis=0)
                state.cross_v[li] = np.concatenate([state.cross_v[li], vc[None]], axis=0)
            cscores = np.einsum("hd,shd->hs", qc, state.cross_k[li]) * scale
            cattn = _softmax_np(cscores)
            cout = np.einsum("hs,shd->hd", cattn, state.cross_v[li]).reshape(cfg.d_model)
            h = h + cout @ self._w(p + "cross_attn.o_proj.weight").T

            n3 = _rms_norm_np(h, self._w(p + "norm3.weight"), eps)
            h = h + self._mlp_np(n3, p)
        state.pos += 1
        hn = _rms_norm_np(h, self._w("ln_f.weight"), eps)
        bias = hn @ self._w("head.weight").T + self._w("head.bias")
        return bias[None] if squeeze else bias

    def step(self, *args):
        if len(args) == 3:
            # legacy (lmid_row, last_row, state) -> bias
            prev_t, act_t, state = args
            return self._step_np(prev_t, prev_t, act_t, state)
        if len(args) == 4:
            x_t, lmid_t, llast_t, state = args
            return self._step_np(x_t, lmid_t, llast_t, state)
        raise TypeError("step expects (lmid, last, state) or (x, lmid, last, state)")

    def prefill(self, x, lmid, llast):
        x_arr = np.asarray(x, dtype=np.float32)
        lmid_arr = np.asarray(lmid, dtype=np.float32)
        llast_arr = np.asarray(llast, dtype=np.float32)
        squeeze = x_arr.ndim == 2
        if squeeze:
            x3 = x_arr[None]
            l3 = lmid_arr[None]
            n3 = llast_arr[None]
        else:
            x3, l3, n3 = x_arr, lmid_arr, llast_arr
        if x3.shape[0] != 1:
            raise ValueError("prefill supports a single sequence (B=1)")
        bias, _, caches = self._forward_full(x3, l3, n3, collect_caches=True)
        state = LadderStateNumpy(self)
        state.pos = x3.shape[1]
        state.self_k = caches["self_k"]
        state.self_v = caches["self_v"]
        state.cross_k = caches["cross_k"]
        state.cross_v = caches["cross_v"]
        if squeeze:
            return bias[0], state
        return bias, state


# ---------------------------------------------------------------- PyTorch backend
if _HAS_TORCH:
    def _rms_norm_t(x, w, eps):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * w

    def _rope_t(x, pos, theta):
        # x: (..., H, Dh); pos: (...) matching dims before H
        Dh = x.shape[-1]
        half = Dh // 2
        inv = theta ** (-torch.arange(0, Dh, 2, dtype=torch.float32,
                                      device=x.device) / Dh)
        ang = pos.to(torch.float32)[..., None] * inv
        cos = torch.cos(ang)[..., None, :].to(x.dtype)
        sin = torch.sin(ang)[..., None, :].to(x.dtype)
        xr = x.reshape(*x.shape[:-1], half, 2)
        even = xr[..., 0]
        odd = xr[..., 1]
        out = torch.stack([even * cos - odd * sin,
                           even * sin + odd * cos], dim=-1)
        return out.reshape(x.shape)

    class _LinearNoBias(nn.Module):
        def __init__(self, out_f, in_f):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.02)

        def forward(self, x):
            return F.linear(x, self.weight)

    class _RMSNorm(nn.Module):
        def __init__(self, d, eps):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return _rms_norm_t(x, self.weight, self.eps)

    class _MLPTorch(nn.Module):
        def __init__(self, d_model, d_ff, act):
            super().__init__()
            self.act = act
            if act == "swiglu":
                self.gate_proj = _LinearNoBias(d_ff, d_model)
                self.up_proj = _LinearNoBias(d_ff, d_model)
                self.down_proj = _LinearNoBias(d_model, d_ff)
            else:
                self.fc1 = _LinearNoBias(d_ff, d_model)
                self.fc2 = _LinearNoBias(d_model, d_ff)

        def forward(self, x):
            if self.act == "swiglu":
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
            return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

    class _AttentionTorch(nn.Module):
        def __init__(self, d_model, key_dim):
            super().__init__()
            self.q_proj = _LinearNoBias(d_model, d_model)
            self.k_proj = _LinearNoBias(d_model, key_dim)
            self.v_proj = _LinearNoBias(d_model, key_dim)
            self.o_proj = _LinearNoBias(d_model, d_model)

    class _LadderLayerTorch(nn.Module):
        def __init__(self, cfg: LadderConfig, layer_idx: int):
            super().__init__()
            d = cfg.d_model
            self.norm1 = _RMSNorm(d, cfg.norm_eps)
            self.self_attn = _AttentionTorch(d, d)
            self.norm2 = _RMSNorm(d, cfg.norm_eps)
            self.cross_attn = _AttentionTorch(d, cfg.source_dim(layer_idx))
            self.norm3 = _RMSNorm(d, cfg.norm_eps)
            self.mlp = _MLPTorch(d, cfg.d_ff, cfg.mlp_act)

    class LadderStateTorch:
        def __init__(self, model: "TransformerLadderTorch"):
            self.model = model
            self.pos = 0
            self.self_k = [None] * model.config.n_layers
            self.self_v = [None] * model.config.n_layers
            self.cross_k = [None] * model.config.n_layers
            self.cross_v = [None] * model.config.n_layers

        def clone(self):
            s = LadderStateTorch(self.model)
            s.pos = self.pos
            s.self_k = [None if x is None else x.clone() for x in self.self_k]
            s.self_v = [None if x is None else x.clone() for x in self.self_v]
            s.cross_k = [None if x is None else x.clone() for x in self.cross_k]
            s.cross_v = [None if x is None else x.clone() for x in self.cross_v]
            return s

        def step(self, x_t, lmid_t, llast_t):
            return self.model._step(x_t, lmid_t, llast_t, self)

    class TransformerLadderTorch(nn.Module):
        def __init__(self, config: Any = None, seed: Optional[int] = None, **kwargs):
            super().__init__()
            self.config = resolve_config(config, **kwargs)
            self.cfg = self.config
            cfg = self.config
            if seed is not None:
                torch.manual_seed(seed)
            self.in_proj = (_LinearNoBias(cfg.d_model, cfg.n_embd_in)
                            if cfg.n_embd_in != cfg.d_model else None)
            self.layers = nn.ModuleList(
                [_LadderLayerTorch(cfg, i) for i in range(cfg.n_layers)])
            self.ln_f = _RMSNorm(cfg.d_model, cfg.norm_eps)
            self.head = nn.Linear(cfg.d_model, cfg.n_embd, bias=True)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def _project_input(self, x):
            return self.in_proj(x) if self.in_proj is not None else x

        def _forward_full(self, x, lmid, llast, collect_caches=False,
                          select_rows=None):
            cfg = self.config
            squeeze = x.dim() == 2
            if squeeze:
                x = x.unsqueeze(0)
                lmid = lmid.unsqueeze(0)
                llast = llast.unsqueeze(0)
            # Inputs may arrive in fp16/bf16 (halves host/GPU transfer memory);
            # compute in the module parameter dtype.
            dt = self.ln_f.weight.dtype
            if x.dtype != dt:
                x = x.to(dt)
            if lmid.dtype != dt:
                lmid = lmid.to(dt)
            if llast.dtype != dt:
                llast = llast.to(dt)
            B, T, _ = x.shape
            h = self._project_input(x)
            dh = cfg.d_model // cfg.n_heads
            scale = 1.0 / math.sqrt(dh)
            use_sdpa = hasattr(F, "scaled_dot_product_attention")
            causal = (None if use_sdpa else
                      torch.triu(torch.ones((T, T), dtype=torch.bool,
                                            device=x.device), 1))
            positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)

            def _attend(q, k, v):
                # q, k, v are (B, T, H, dh); SDPA avoids materializing the
                # O(B*H*T^2) attention matrix, which is essential for T=8192.
                if use_sdpa:
                    out = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2),
                        v.transpose(1, 2), attn_mask=None, dropout_p=0.0,
                        is_causal=True)
                    return out.transpose(1, 2).reshape(B, T, cfg.d_model)
                scores = torch.einsum("bthd,bshd->bhts", q, k) * scale
                scores = scores.masked_fill(causal[None, None, :, :],
                                            float("-inf"))
                attn = torch.softmax(scores, dim=-1)
                return torch.einsum("bhts,bshd->bthd", attn, v).reshape(
                    B, T, cfg.d_model)

            caches = ({"self_k": [], "self_v": [], "cross_k": [], "cross_v": []}
                      if collect_caches else None)
            for li, layer in enumerate(self.layers):
                src = lmid if cfg.cross_sources[li] == "mid" else llast
                n1 = layer.norm1(h)
                q = layer.self_attn.q_proj(n1).reshape(B, T, cfg.n_heads, dh)
                k = layer.self_attn.k_proj(n1).reshape(B, T, cfg.n_heads, dh)
                v = layer.self_attn.v_proj(n1).reshape(B, T, cfg.n_heads, dh)
                if cfg.pos_encoding == "rope":
                    q = _rope_t(q, positions, cfg.rope_theta)
                    k = _rope_t(k, positions, cfg.rope_theta)
                out = _attend(q, k, v)
                h = h + layer.self_attn.o_proj(out)

                n2 = layer.norm2(h)
                qc = layer.cross_attn.q_proj(n2).reshape(B, T, cfg.n_heads, dh)
                kc = layer.cross_attn.k_proj(src).reshape(B, T, cfg.n_heads, dh)
                vc = layer.cross_attn.v_proj(src).reshape(B, T, cfg.n_heads, dh)
                cout = _attend(qc, kc, vc)
                h = h + layer.cross_attn.o_proj(cout)

                h = h + layer.mlp(layer.norm3(h))
                if collect_caches:
                    caches["self_k"].append(k[0].detach().clone())
                    caches["self_v"].append(v[0].detach().clone())
                    caches["cross_k"].append(kc[0].detach().clone())
                    caches["cross_v"].append(vc[0].detach().clone())
            hn = self.ln_f(h)
            if select_rows is not None:
                # Apply the frozen head only to the requested rows (typically
                # the last valid row per batch entry) -> avoids the full
                # (B, T, n_embd) bias tensor and its T x d_model x n_embd matmul.
                rows = torch.arange(h.shape[0], device=h.device)
                bias = self.head(hn[rows, select_rows])
            else:
                bias = self.head(hn)
            if squeeze:
                return bias[0], h[0], caches
            return bias, h, caches

        def forward_last(self, x, lmid, llast, lengths):
            """Return (bias_last, h_last) for the last valid row per entry.

            Same trunk as ``forward`` but the frozen head is applied only to
            the selected row per batch entry.  ``lengths`` is a 1-D tensor of
            valid (causal window) lengths, one per batch entry.
            """
            squeeze = x.dim() == 2
            if squeeze:
                x = x.unsqueeze(0)
                lmid = lmid.unsqueeze(0)
                llast = llast.unsqueeze(0)
            lengths = torch.as_tensor(lengths, dtype=torch.long,
                                      device=x.device).reshape(-1)
            if squeeze:
                lengths = lengths.expand(1)
            idx = (lengths - 1).clamp_min(0)
            bias, h, _ = self._forward_full(x, lmid, llast, select_rows=idx)
            rows = torch.arange(x.shape[0], device=h.device)
            h_last = h[rows, idx]
            if squeeze:
                return bias[0], h_last[0]
            return bias, h_last

        def forward(self, x, lmid=None, llast=None, return_states=False):
            if llast is None and lmid is not None:
                old_lmid, old_llast = x, lmid
                bias, h, _ = self._forward_full(old_lmid, old_lmid, old_llast,
                                                collect_caches=False)
                y = old_llast + bias
                return (y, h) if return_states else y
            if lmid is None or llast is None:
                raise TypeError("forward expects (x, lmid, llast)")
            bias, h, _ = self._forward_full(x, lmid, llast,
                                            collect_caches=False)
            if return_states:
                return bias, h
            return bias

        def forward_biased(self, x, lmid, llast):
            bias = self.forward(x, lmid, llast)
            return llast + bias, bias

        def states(self, x, lmid=None, llast=None):
            if llast is None and lmid is not None:
                old_lmid, old_llast = x, lmid
                _, h, _ = self._forward_full(old_lmid, old_lmid, old_llast,
                                             collect_caches=False)
                return h
            if lmid is None or llast is None:
                raise TypeError("states expects (x, lmid, llast) or (lmid, llast)")
            _, h, _ = self._forward_full(x, lmid, llast, collect_caches=False)
            return h

        def _step(self, x_t, lmid_t, llast_t, state: LadderStateTorch):
            cfg = self.config
            param = next(self.parameters())
            dev, dt = param.device, param.dtype
            x_t = torch.as_tensor(x_t, dtype=dt, device=dev)
            lmid_t = torch.as_tensor(lmid_t, dtype=dt, device=dev)
            llast_t = torch.as_tensor(llast_t, dtype=dt, device=dev)
            squeeze = False
            if x_t.dim() == 2 and x_t.shape[0] == 1:
                x_t = x_t[0]
                squeeze = True
            lmid_t = lmid_t.reshape(-1)
            llast_t = llast_t.reshape(-1)
            h = self._project_input(x_t)
            dh = cfg.d_model // cfg.n_heads
            scale = 1.0 / math.sqrt(dh)
            pos = torch.tensor([state.pos], device=dev, dtype=torch.float32)
            for li, layer in enumerate(self.layers):
                src_t = lmid_t if cfg.cross_sources[li] == "mid" else llast_t
                n1 = layer.norm1(h)
                q = layer.self_attn.q_proj(n1).reshape(cfg.n_heads, dh)
                k = layer.self_attn.k_proj(n1).reshape(cfg.n_heads, dh)
                v = layer.self_attn.v_proj(n1).reshape(cfg.n_heads, dh)
                if cfg.pos_encoding == "rope":
                    q = _rope_t(q, pos[0], cfg.rope_theta)
                    k = _rope_t(k, pos[0], cfg.rope_theta)
                if state.self_k[li] is None:
                    state.self_k[li] = k.unsqueeze(0)
                    state.self_v[li] = v.unsqueeze(0)
                else:
                    state.self_k[li] = torch.cat([state.self_k[li], k.unsqueeze(0)], dim=0)
                    state.self_v[li] = torch.cat([state.self_v[li], v.unsqueeze(0)], dim=0)
                scores = torch.einsum("hd,shd->hs", q, state.self_k[li]) * scale
                attn = torch.softmax(scores, dim=-1)
                out = torch.einsum("hs,shd->hd", attn, state.self_v[li]).reshape(cfg.d_model)
                h = h + layer.self_attn.o_proj(out)

                n2 = layer.norm2(h)
                qc = layer.cross_attn.q_proj(n2).reshape(cfg.n_heads, dh)
                kc = layer.cross_attn.k_proj(src_t).reshape(cfg.n_heads, dh)
                vc = layer.cross_attn.v_proj(src_t).reshape(cfg.n_heads, dh)
                if state.cross_k[li] is None:
                    state.cross_k[li] = kc.unsqueeze(0)
                    state.cross_v[li] = vc.unsqueeze(0)
                else:
                    state.cross_k[li] = torch.cat([state.cross_k[li], kc.unsqueeze(0)], dim=0)
                    state.cross_v[li] = torch.cat([state.cross_v[li], vc.unsqueeze(0)], dim=0)
                cscores = torch.einsum("hd,shd->hs", qc, state.cross_k[li]) * scale
                cattn = torch.softmax(cscores, dim=-1)
                cout = torch.einsum("hs,shd->hd", cattn, state.cross_v[li]).reshape(cfg.d_model)
                h = h + layer.cross_attn.o_proj(cout)
                h = h + layer.mlp(layer.norm3(h))
            state.pos += 1
            bias = self.head(self.ln_f(h))
            return bias.unsqueeze(0) if squeeze else bias

        def step(self, *args):
            if len(args) == 3:
                prev_t, act_t, state = args
                return self._step(prev_t, prev_t, act_t, state)
            if len(args) == 4:
                x_t, lmid_t, llast_t, state = args
                return self._step(x_t, lmid_t, llast_t, state)
            raise TypeError("step expects (lmid, last, state) or (x, lmid, last, state)")

        def prefill(self, x, lmid, llast):
            squeeze = x.dim() == 2
            x3 = x.unsqueeze(0) if squeeze else x
            l3 = lmid.unsqueeze(0) if squeeze else lmid
            n3 = llast.unsqueeze(0) if squeeze else llast
            if x3.shape[0] != 1:
                raise ValueError("prefill supports a single sequence (B=1)")
            bias, _, caches = self._forward_full(x3, l3, n3, collect_caches=True)
            state = LadderStateTorch(self)
            state.pos = x3.shape[1]
            state.self_k = caches["self_k"]
            state.self_v = caches["self_v"]
            state.cross_k = caches["cross_k"]
            state.cross_v = caches["cross_v"]
            if squeeze:
                return bias[0], state
            return bias, state
else:  # pragma: no cover
    TransformerLadderTorch = None
    LadderStateTorch = None


def make_ladder(config: Any = None, backend: str = "auto", seed: Optional[int] = None,
                **kwargs):
    """Build a ladder model. backend='auto' picks torch if installed else numpy."""
    cfg = resolve_config(config, **kwargs)
    if backend == "auto":
        backend = "torch" if _HAS_TORCH else "numpy"
    if backend == "torch":
        if not _HAS_TORCH:
            raise ImportError("PyTorch backend requested but torch is not installed")
        return TransformerLadderTorch(cfg, seed=seed)
    if backend == "numpy":
        return TransformerLadderNumpy(cfg, seed=0 if seed is None else seed)
    raise ValueError("unknown backend %r" % (backend,))


class TransformerLadder:
    """Factory class: TransformerLadder(cfg_or_kwargs) dispatches to the backend."""
    def __new__(cls, config: Any = None, backend: str = "auto",
                seed: Optional[int] = None, **kwargs):
        return make_ladder(config, backend=backend, seed=seed, **kwargs)


def SeqLadder(config: Any = None, **kwargs):
    return make_ladder(config, **kwargs)


def ladder_state(model):
    if TransformerLadderTorch is not None and isinstance(model, TransformerLadderTorch):
        return LadderStateTorch(model)
    if isinstance(model, TransformerLadderNumpy):
        return LadderStateNumpy(model)
    raise TypeError("unsupported ladder model %r" % (type(model),))


# ---------------------------------------------------------------- checkpoints
def _is_npz(path: str) -> bool:
    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        return any(n.endswith(".npy") for n in names)
    except Exception:
        return False


def save_ladder(ladder, path: str, extra: Optional[Dict[str, Any]] = None) -> str:
    cfg = resolve_config(ladder.config).to_dict()
    if isinstance(ladder, TransformerLadderNumpy):
        arrays = {k: np.asarray(v) for k, v in ladder.state_dict().items()}
        arrays["__cfg__"] = np.array(json.dumps(cfg))
        arrays["__meta__"] = np.array(json.dumps(extra or {}))
        with open(path, "wb") as f:
            np.savez(f, **arrays)
        return path
    if TransformerLadderTorch is not None and isinstance(ladder, TransformerLadderTorch):
        ckpt = {"cfg": cfg, "state": ladder.state_dict()}
        if extra:
            ckpt["meta"] = extra
        torch.save(ckpt, path)
        return path
    raise TypeError("unsupported ladder model %r" % (type(ladder),))


def load_ladder(path: str, device=None, return_metadata: bool = False):
    if _is_npz(path):
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(str(z["__cfg__"].item()))
            meta = json.loads(str(z["__meta__"].item())) if "__meta__" in z else {}
            state = {k: z[k] for k in z.files if not k.startswith("__")}
        model = TransformerLadderNumpy(cfg)
        model.load_state_dict(state)
        model.eval()
        return (model, meta) if return_metadata else model
    if not _HAS_TORCH:
        raise ImportError("cannot load torch checkpoint without torch installed")
    try:
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device or "cpu")
    cfg = ckpt.get("cfg", ckpt.get("config", {}))
    state = ckpt.get("state", ckpt.get("state_dict", ckpt))
    model = TransformerLadderTorch(cfg)
    model.load_state_dict(state)
    if device is not None:
        model.to(device)
    model.eval()
    meta = ckpt.get("meta", ckpt.get("metadata", {}))
    return (model, meta) if return_metadata else model


LadderModel = TransformerLadder
LadderModelConfig = LadderConfig

__all__ = [
    "LadderModel", "LadderModelConfig",
    "LadderConfig", "resolve_config", "TransformerLadderNumpy",
    "TransformerLadderTorch", "TransformerLadder", "SeqLadder",
    "LadderStateNumpy", "LadderStateTorch", "ladder_state",
    "make_ladder", "save_ladder", "load_ladder", "HAS_TORCH",
]
HAS_TORCH = _HAS_TORCH
