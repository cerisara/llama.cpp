"""One-time extraction/cache of frozen backbone token embeddings and LM head.

The ladder does not own an embedding matrix: it looks up rows of the frozen
backbone `token_embd.weight` and projects its bias through the frozen
`output.weight` (tied to token_embd when the model has no separate head).
Both matrices are extracted once from a GGUF file into a small static artifact
(readable without importing torch or gguf).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, Optional, Tuple, List

import numpy as np


def _repo_gguf_py() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        cand = os.path.join(base, "gguf-py")
        if os.path.isdir(os.path.join(cand, "gguf")):
            return cand
    return None


def _import_gguf():
    try:
        import gguf
        return gguf
    except Exception:
        p = _repo_gguf_py()
        if p is not None and p not in sys.path:
            sys.path.insert(0, p)
        import gguf
        return gguf


def _sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _field_value(reader, name, default=None):
    f = reader.fields.get(name)
    if f is None:
        return default
    try:
        return f.contents()
    except Exception:
        return default


def _tensor_to_matrix(t, gguf, name: str) -> np.ndarray:
    data = np.asarray(t.data)
    try:
        w = gguf.dequantize(data, t.tensor_type)
    except Exception:
        w = data
    w = np.asarray(w, dtype=np.float32)
    shape = [int(x) for x in t.shape]
    # GGUF stores ne0..ne3; trailing singletons are not meaningful here.
    shape = [d for d in shape if d != 1]
    # GGUF shapes are stored as ne0, ne1; the matrix is (vocab, n_embd).
    if len(shape) != 2:
        raise ValueError("unexpected %s tensor shape %s" % (name, t.shape))
    n_embd, n_vocab = shape[0], shape[1]
    if w.size != n_embd * n_vocab:
        raise ValueError("size mismatch for %s: %d vs %s" %
                         (name, w.size, shape))
    if w.shape != (n_vocab, n_embd):
        w = w.reshape(n_vocab, n_embd)
    return w


def _split_part_paths(reader, model_path: str) -> List[str]:
    """All files of a split GGUF (``name-00001-of-00002.gguf`` conventions).

    gguf-py has no split support, but every part is itself a valid GGUF holding
    the shared metadata plus only its own tensors, so the wanted tensors are
    looked up part by part.
    """
    paths = [model_path]
    count = _field_value(reader, "split.count", 1) or 1
    try:
        count = int(count)
    except (TypeError, ValueError):
        return paths
    if count <= 1:
        return paths
    import re
    base = os.path.basename(model_path)
    if not re.search(r"\d{5}-of-\d{5}", base):
        return paths
    d = os.path.dirname(os.path.abspath(model_path))
    for i in range(1, count + 1):
        name = re.sub(r"\d{5}-of-\d{5}", "%05d-of-%05d" % (i, count), base)
        p = os.path.join(d, name)
        if p not in [os.path.abspath(x) for x in paths] and os.path.exists(p):
            paths.append(p)
    return paths


def _find_tensor(readers, name: str):
    for rd in readers:
        for t in rd.tensors:
            if t.name == name:
                return rd, t
    return None, None


def extract_static_weights(model_path: str, out_path: Optional[str] = None,
                           dtype: str = "float32",
                           full_hash: bool = True) -> Dict[str, Any]:
    """Extract token_embd.weight + output.weight from GGUF into an .npz artifact.

    Returns the metadata dict; if out_path is given the artifact is written and
    its path is stored under metadata['artifact'].
    """
    gguf = _import_gguf()
    if dtype not in ("float32", "float16"):
        raise ValueError("dtype must be float32 or float16")
    np_dtype = np.float32 if dtype == "float32" else np.float16
    reader = gguf.GGUFReader(model_path)
    parts = _split_part_paths(reader, model_path)
    readers = [reader]
    for p in parts[1:]:
        readers.append(gguf.GGUFReader(p))
    names = set()
    for rd in readers:
        names.update(t.name for t in rd.tensors)
    if "token_embd.weight" not in names:
        raise KeyError("token_embd.weight not found in %s (have %s)" %
                       (model_path, sorted(names)[:20]))
    tok_t = _find_tensor(readers, "token_embd.weight")[1]
    token_embd = _tensor_to_matrix(tok_t, gguf, "token_embd.weight")
    if "output.weight" in names:
        out_t = _find_tensor(readers, "output.weight")[1]
        output = _tensor_to_matrix(out_t, gguf, "output.weight")
        tied = False
        out_qtype = str(out_t.tensor_type.name)
    else:
        output = token_embd
        tied = True
        out_qtype = str(tok_t.tensor_type.name)
    tok_qtype = str(tok_t.tensor_type.name)
    if output.shape[1] != token_embd.shape[1]:
        raise ValueError("token_embd dim %s != output dim %s" %
                         (token_embd.shape, output.shape))
    if output.shape[0] != token_embd.shape[0]:
        # some models tie output transposed or have different padded vocab
        if output.shape[0] < token_embd.shape[0]:
            token_embd = token_embd[:output.shape[0]]
        else:
            output = output[:token_embd.shape[0]]
    meta: Dict[str, Any] = {
        "gguf_path": os.path.abspath(model_path),
        "model_name": _field_value(reader, "general.name", ""),
        "architecture": _field_value(reader, "general.architecture", ""),
        "block_count": _field_value(
            reader,
            "%s.block_count" % _field_value(reader, "general.architecture", "")),
        "n_vocab": int(output.shape[0]),
        "n_embd": int(output.shape[1]),
        "tied": bool(tied),
        "token_embd_type": tok_qtype,
        "output_type": out_qtype,
        "dtype": dtype,
        "bos_token_id": _field_value(reader, "tokenizer.ggml.bos_token_id"),
        "eos_token_id": _field_value(reader, "tokenizer.ggml.eos_token_id"),
        "pad_token_id": _field_value(reader, "tokenizer.ggml.pad_token_id"),
        "file_size": os.path.getsize(model_path),
        "gguf_parts": [os.path.abspath(p) for p in parts],
    }
    if full_hash:
        meta["sha256"] = _sha256_file(model_path)
    if out_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tok_save = token_embd.astype(np_dtype, copy=False)
        out_save = output.astype(np_dtype, copy=False)
        with open(out_path, "wb") as f:
            np.savez(f, token_embd=tok_save, output=out_save,
                     __meta__=np.array(json.dumps(meta)))
        meta["artifact"] = os.path.abspath(out_path)
    return meta


def load_legacy_detembeds(dims_path: str, bin_path: str) -> np.ndarray:
    dims = [int(x) for x in open(dims_path).read().split()]
    if len(dims) < 4:
        raise ValueError("bad detembeds.dims: %s" % dims)
    ne1, ne0 = dims[-2], dims[-1]
    w = np.fromfile(bin_path, dtype=np.float32)
    if w.size != ne1 * ne0:
        raise ValueError("detembeds size mismatch: %d vs %d*%d" %
                         (w.size, ne1, ne0))
    return w.reshape(ne1, ne0)


class StaticWeights:
    """Frozen token embedding lookup + LM head projection."""

    def __init__(self, token_embd: np.ndarray, output: Optional[np.ndarray] = None,
                 metadata: Optional[Dict[str, Any]] = None, tied: Optional[bool] = None):
        te = np.asarray(token_embd)
        if te.ndim != 2:
            raise ValueError("token_embd must be 2-D (vocab, n_embd)")
        if output is None:
            out = te
            tied = True if tied is None else tied
        else:
            out = np.asarray(output)
            if out.ndim != 2:
                raise ValueError("output must be 2-D (vocab, n_embd)")
            if out.shape[1] != te.shape[1]:
                raise ValueError("token_embd/output n_embd mismatch: %s vs %s" %
                                 (te.shape, out.shape))
            tied = False if tied is None else tied
            if out.shape[0] != te.shape[0]:
                n = min(out.shape[0], te.shape[0])
                te = te[:n]
                out = out[:n]
        self.token_embd = te
        self.output = out
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.tied = bool(tied)
        self.n_vocab = int(self.output.shape[0])
        self.n_embd = int(self.output.shape[1])
        # The fp32 transpose of the full vocab head is 3.2 GB for the 95B
        # backbone; build it lazily only when the NumPy logits path is used.
        self._output_t_f32 = None
        self._torch_output = None
        self._torch_device = None
        self._torch_dtype = None

    @property
    def bos_token_id(self):
        return self.metadata.get("bos_token_id")

    @property
    def eos_token_id(self):
        return self.metadata.get("eos_token_id")

    @property
    def pad_token_id(self):
        return self.metadata.get("pad_token_id")

    @classmethod
    def load(cls, path: str) -> "StaticWeights":
        if path.endswith(".npz") or (os.path.exists(path) and
                                     _is_zipfile(path)):
            with np.load(path, allow_pickle=False) as z:
                meta = {}
                if "__meta__" in z:
                    meta = json.loads(str(z["__meta__"].item()))
                if "token_embd" not in z:
                    raise KeyError("static artifact missing token_embd: %s" % path)
                te = z["token_embd"]
                out = z["output"] if "output" in z else None
            return cls(te, out, metadata=meta)
        raise ValueError("unsupported static weights artifact: %s" % path)

    @classmethod
    def from_output_bin(cls, dims_path: str, bin_path: str,
                        token_embd: Optional[np.ndarray] = None) -> "StaticWeights":
        out = load_legacy_detembeds(dims_path, bin_path)
        if token_embd is None:
            token_embd = out
        meta = {"output_bin": os.path.abspath(bin_path),
                "dims_path": os.path.abspath(dims_path),
                "source": "detembeds"}
        return cls(token_embd, out, metadata=meta)

    def save(self, path: str) -> str:
        meta = dict(self.metadata)
        if "token_embd" in getattr(self, "_saved_names", ()):
            pass
        with open(path, "wb") as f:
            np.savez(f, token_embd=self.token_embd, output=self.output,
                     __meta__=np.array(json.dumps(meta)))
        return path

    def embed(self, token_ids) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        return self.token_embd[ids]

    def embed_float32(self, token_ids) -> np.ndarray:
        return np.asarray(self.embed(token_ids), dtype=np.float32)

    def logits(self, hidden) -> np.ndarray:
        # Works with NumPy arrays and (when torch is present) torch tensors.
        if hasattr(hidden, "detach") and not isinstance(hidden, np.ndarray):
            try:
                import torch
                if not isinstance(hidden, torch.Tensor):
                    raise TypeError
                out_w = self._torch_output_for(hidden)
                return hidden.to(out_w.dtype) @ out_w.T
            except Exception:
                hidden = hidden.detach().cpu().numpy()
        h = np.asarray(hidden, dtype=np.float32)
        orig = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        out = flat @ self._output_t_f32_cached()
        return out.reshape(orig + (self.n_vocab,))

    def _output_t_f32_cached(self):
        if self._output_t_f32 is None:
            self._output_t_f32 = np.ascontiguousarray(
                self.output.T, dtype=np.float32)
        return self._output_t_f32

    def _torch_output_for(self, hidden):
        if self._torch_output is None or \
           self._torch_device != hidden.device or \
           self._torch_dtype != hidden.dtype:
            self._torch_output = _to_torch_tensor(self.output, hidden.device,
                                                  hidden.dtype)
            self._torch_device = hidden.device
            self._torch_dtype = hidden.dtype
        return self._torch_output

    def logits_topk(self, hidden, k: int = 2, chunk_rows: int = 64):
        """Return (top1_ids, top2_ids, top1_vals, top2_vals, margins)."""
        if hasattr(hidden, "detach") and not isinstance(hidden, np.ndarray):
            try:
                import torch
                if isinstance(hidden, torch.Tensor):
                    logits = self.logits(hidden)
                    vals, idx = torch.topk(logits, k=2, dim=-1)
                    margin = vals[..., 0] - vals[..., 1]
                    return (idx[..., 0].detach().cpu().numpy(),
                            idx[..., 1].detach().cpu().numpy(),
                            vals[..., 0].detach().cpu().numpy(),
                            vals[..., 1].detach().cpu().numpy(),
                            margin.detach().cpu().numpy())
            except Exception:
                hidden = hidden.detach().cpu().numpy()
        h = np.asarray(hidden, dtype=np.float32)
        orig = h.shape[:-1]
        flat = h.reshape(-1, h.shape[-1])
        n = flat.shape[0]
        t1 = np.empty(n, dtype=np.int64)
        t2 = np.empty(n, dtype=np.int64)
        v1 = np.empty(n, dtype=np.float32)
        v2 = np.empty(n, dtype=np.float32)
        out_t = self._output_t_f32_cached()
        for s in range(0, n, max(1, chunk_rows)):
            e = min(n, s + max(1, chunk_rows))
            lo = flat[s:e] @ out_t
            i1 = np.argmax(lo, axis=-1)
            v1_c = lo[np.arange(e - s), i1]
            lo[np.arange(e - s), i1] = -np.inf
            i2 = np.argmax(lo, axis=-1)
            v2_c = lo[np.arange(e - s), i2]
            t1[s:e] = i1
            t2[s:e] = i2
            v1[s:e] = v1_c
            v2[s:e] = v2_c
        return (t1.reshape(orig), t2.reshape(orig), v1.reshape(orig),
                v2.reshape(orig), (v1 - v2).reshape(orig))

    def argmax_with_margin(self, hidden):
        t1, t2, v1, v2, margin = self.logits_topk(hidden, k=2)
        if np.asarray(t1).ndim == 0:
            return int(t1), float(margin)
        return t1, margin


def _is_zipfile(path: str) -> bool:
    import zipfile
    try:
        return zipfile.is_zipfile(path)
    except Exception:
        return False


def _to_torch_tensor(arr, device, dtype):
    import torch
    if isinstance(arr, np.ndarray):
        # avoid a writable warning and copy once
        t = torch.from_numpy(np.ascontiguousarray(arr))
    else:
        t = arr
    return t.to(device=device, dtype=dtype)


def load_static_weights(path: Optional[str] = None, model_path: Optional[str] = None,
                        dtype: str = "float32") -> StaticWeights:
    if path:
        return StaticWeights.load(path)
    if model_path:
        import tempfile
        tmp = os.path.join(tempfile.mkdtemp(prefix="static_"), "static.npz")
        extract_static_weights(model_path, tmp, dtype=dtype)
        return StaticWeights.load(tmp)
    raise ValueError("provide either static artifact path or GGUF model path")


__all__ = [
    "StaticWeights", "extract_static_weights", "load_static_weights",
    "load_legacy_detembeds",
]
