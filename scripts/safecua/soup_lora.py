#!/usr/bin/env python3
"""Merge two LoRA adapters from the same base model into one rank-r PEFT adapter (checkpoint soup).

Supports both direct parameter averaging (`param`) and exact optimal rank-r weight-space averaging (`svd`)
using thin QR + 2r x 2r SVD (fast on CPU, mathematically optimal by Eckart-Young).

Does NOT upload to Hugging Face unless `--upload-subfolder` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download


def load_hf_token(env_path: Path) -> str | None:
    """Read HF_TOKEN from environment or a .env file without printing it."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "HF_TOKEN":
                return v.strip().strip('"').strip("'")
    return None


def read_safetensors_raw(path: Path) -> tuple[dict[str, tuple[np.ndarray, str]], dict]:
    """Read safetensors into float32 numpy arrays while preserving original dtype tags (including BF16)."""
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    body = memoryview(data)[8 + header_len :]
    metadata = header.pop("__metadata__", {})
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    for name, info in header.items():
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        raw = body[start:end]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).copy()
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype {dtype!r} for tensor {name}")
        tensors[name] = (arr, dtype)
    return tensors, metadata


def float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 raw bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round to nearest even (handle NaN preservation safely)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    rounded = u32 + rounding_bias
    bf16 = (rounded >> 16).astype(np.uint16)
    return bf16.tobytes()


def write_safetensors_raw(path: Path, tensors: dict[str, tuple[np.ndarray, str]], metadata: dict) -> None:
    """Write float32 arrays back to safetensors in their target dtypes (BF16 / F32 / F16)."""
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr, dtype = tensors[name]
        if dtype == "BF16":
            raw = float32_to_bf16_bytes(arr)
        elif dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        else:
            raise ValueError(f"Unsupported dtype {dtype!r} for tensor {name}")
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def qr_svd_merge(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, w1: float, w2: float
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute exact rank-r SVD merge of w1*(B1@A1) + w2*(B2@A2) and compare against direct param avg.

    Returns (A_svd, B_svd, rel_err_svd, rel_err_param, cos_dw).
    """
    r = a1.shape[0]
    b_cat = np.concatenate([w1 * b1, w2 * b2], axis=1)  # (d_out, 2r)
    a_cat = np.concatenate([a1, a2], axis=0)            # (2r, d_in)

    # Thin QR: B_cat = Q_b @ R_b, A_cat.T = Q_a @ R_a
    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")      # (d_out, k), (k, 2r)
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")    # (d_in, k), (k, 2r)
    core = r_b @ r_a.T                                  # (k, k), exact representation of dW_exact

    u, s, vt = np.linalg.svd(core, full_matrices=False)
    total_norm_sq = float(np.sum(s**2))
    tail_norm_sq = float(np.sum(s[r:] ** 2)) if len(s) > r else 0.0
    rel_err_svd = float(np.sqrt(tail_norm_sq / total_norm_sq)) if total_norm_sq > 0 else 0.0

    k_keep = min(r, len(s))
    sq = np.sqrt(np.maximum(s[:k_keep], 0.0))
    b_svd = (q_b @ u[:, :k_keep]) * sq[None, :]         # (d_out, k_keep)
    a_svd = (sq[:, None]) * (vt[:k_keep, :] @ q_a.T)    # (k_keep, d_in)
    if k_keep < r:
        b_svd = np.pad(b_svd, ((0, 0), (0, r - k_keep)))
        a_svd = np.pad(a_svd, ((0, r - k_keep), (0, 0)))

    # Measure direct param avg error in the exact same Q_b / Q_a subspace (exact since param_b, param_a lie in span!)
    # Express w1*B1 + w2*B2 in Q_b coords and w1*A1 + w2*A2 in Q_a coords
    b_avg = w1 * b1 + w2 * b2
    a_avg = w1 * a1 + w2 * a2
    core_param = (q_b.T @ b_avg) @ (a_avg @ q_a)
    diff_param = float(np.linalg.norm(core_param - core))
    rel_err_param = diff_param / float(np.sqrt(total_norm_sq)) if total_norm_sq > 0 else 0.0

    # Cosine similarity between dW1 and dW2 using Q_b / Q_a subspace
    c1 = (q_b.T @ b1) @ (a1 @ q_a)
    c2 = (q_b.T @ b2) @ (a2 @ q_a)
    cos_dw = cosine(c1, c2)

    return a_svd.astype(np.float32), b_svd.astype(np.float32), rel_err_svd, rel_err_param, cos_dw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="dudesurfin/safecua-inkling2-mini")
    p.add_argument("--ckpt1", default="safecua-sft-v3.1/checkpoint-225")
    p.add_argument("--ckpt2", default="safecua-sft-v3.1/checkpoint-450")
    p.add_argument("--w1", type=float, default=0.4, help="Weight on ckpt1 (default 0.4 for E1)")
    p.add_argument("--w2", type=float, default=0.6, help="Weight on ckpt2 (default 0.6 for E2)")
    p.add_argument("--method", choices=["svd", "param", "auto"], default="svd",
                   help="svd = exact optimal rank-r merge; param = direct A/B avg; auto = pick lower error")
    p.add_argument("--work-dir", default="/home/ateeksh/halo_completition_inkling/safecua_v31_work/soup_work")
    p.add_argument("--out-dir", default="/home/ateeksh/halo_completition_inkling/safecua_v31_work/soup_work/safecua-sft-v3.1-soup")
    p.add_argument("--env-file", default="/home/ateeksh/halo_completition_inkling/halocomp/.env")
    p.add_argument("--upload-subfolder", default=None,
                   help="If set, upload merged adapter to --repo at this subfolder (opt-in only).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if abs((args.w1 + args.w2) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {args.w1} + {args.w2}")

    token = load_hf_token(Path(args.env_file))
    if not token:
        raise RuntimeError("HF_TOKEN not found in env or --env-file")

    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "downloaded"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Download only the two checkpoint subfolders
    local_root = Path(
        snapshot_download(
            repo_id=args.repo,
            repo_type="model",
            allow_patterns=[f"{args.ckpt1}/*", f"{args.ckpt2}/*"],
            local_dir=str(cache_dir),
            token=token,
        )
    )
    dir1 = local_root / args.ckpt1
    dir2 = local_root / args.ckpt2

    cfg1 = json.loads((dir1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((dir2 / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg1 != cfg2:
        raise ValueError("adapter_config.json differs between checkpoints")

    t1, meta1 = read_safetensors_raw(dir1 / "adapter_model.safetensors")
    t2, _ = read_safetensors_raw(dir2 / "adapter_model.safetensors")
    if set(t1.keys()) != set(t2.keys()):
        raise ValueError("Tensor keys differ between checkpoints")

    a_keys = sorted(k for k in t1 if ".lora_A." in k)
    other_keys = [k for k in t1 if ".lora_A." not in k and ".lora_B." not in k]
    if other_keys:
        raise ValueError(f"Unexpected non-LoRA keys: {other_keys[:5]}")

    out_tensors: dict[str, tuple[np.ndarray, str]] = {}
    cos_a_list, cos_b_list, cos_dw_list = [], [], []
    err_svd_list, err_param_list = [], []
    chosen_methods = {"svd": 0, "param": 0}

    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in t1:
            raise ValueError(f"Missing matching B key for {ak}")
        a1, dt_a = t1[ak]
        b1, dt_b = t1[bk]
        a2, _ = t2[ak]
        b2, _ = t2[bk]

        cos_a_list.append(cosine(a1, a2))
        cos_b_list.append(cosine(b1, b2))
        a_svd, b_svd, err_svd, err_param, cos_dw = qr_svd_merge(a1, b1, a2, b2, args.w1, args.w2)
        cos_dw_list.append(cos_dw)
        err_svd_list.append(err_svd)
        err_param_list.append(err_param)

        use_svd = args.method == "svd" or (args.method == "auto" and err_svd <= err_param)
        if use_svd:
            out_a, out_b = a_svd, b_svd
            chosen_methods["svd"] += 1
        else:
            out_a = (args.w1 * a1 + args.w2 * a2).astype(np.float32)
            out_b = (args.w1 * b1 + args.w2 * b2).astype(np.float32)
            chosen_methods["param"] += 1

        if not (np.isfinite(out_a).all() and np.isfinite(out_b).all()):
            raise RuntimeError(f"Non-finite values produced for {ak}")
        out_tensors[ak] = (out_a, dt_a)
        out_tensors[bk] = (out_b, dt_b)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config & non-weight files (e.g. README/tokenizer if any) from ckpt2
    for fname in ("adapter_config.json", "README.md"):
        src = dir2 / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    out_meta = dict(meta1)
    out_meta["soup_sources"] = f"{args.ckpt1}:{args.w1},{args.ckpt2}:{args.w2}"
    out_meta["soup_method"] = args.method
    write_safetensors_raw(out_dir / "adapter_model.safetensors", out_tensors, out_meta)

    # Round-trip read verification
    check_t, _ = read_safetensors_raw(out_dir / "adapter_model.safetensors")
    assert len(check_t) == len(t1), "Round-trip tensor count mismatch"
    for k, (arr, _) in check_t.items():
        assert np.isfinite(arr).all(), f"Non-finite in saved {k}"

    summary = {
        "modules": len(a_keys),
        "weights": {args.ckpt1: args.w1, args.ckpt2: args.w2},
        "method": args.method,
        "chosen_methods": chosen_methods,
        "cos_A_mean_min": [round(float(np.mean(cos_a_list)), 4), round(float(np.min(cos_a_list)), 4)],
        "cos_B_mean_min": [round(float(np.mean(cos_b_list)), 4), round(float(np.min(cos_b_list)), 4)],
        "cos_dW_mean_min": [round(float(np.mean(cos_dw_list)), 4), round(float(np.min(cos_dw_list)), 4)],
        "rel_err_svd_mean_max": [round(float(np.mean(err_svd_list)), 4), round(float(np.max(err_svd_list)), 4)],
        "rel_err_param_mean_max": [round(float(np.mean(err_param_list)), 4), round(float(np.max(err_param_list)), 4)],
        "dtypes": sorted({dt for _, dt in out_tensors.values()}),
        "out_dir": str(out_dir),
        "size_mb": round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
        "uploaded": False,
    }

    if args.upload_subfolder:
        api = HfApi(token=token)
        info = api.repo_info(repo_id=args.repo, repo_type="model")
        if not info.private:
            raise RuntimeError(f"Refusing to upload to non-private repo {args.repo}")
        api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=str(out_dir),
            path_in_repo=args.upload_subfolder,
            commit_message=f"Add v3.1 E1+E2 LoRA soup ({args.w1}/{args.w2}, {args.method})",
        )
        summary["uploaded"] = True
        summary["upload_path"] = f"{args.repo}/{args.upload_subfolder}"

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
