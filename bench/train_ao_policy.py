#!/usr/bin/env python3
"""
Train Hullyeah's `int8` Multi-Cone SDF-AO Calibrator (`16 -> 24 -> 12 -> 1`, 844 bytes)
on strictly disjoint Forma meshes (`seeds 10000..10300`), distilled directly against
64-spp cosine-weighted hemisphere BVH Monte Carlo ground truth (`ao_oracle`).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from test_1000_forma import FORMA_BIN, gen_forma_script, inject_raw_scan_defects

REPO_ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = REPO_ROOT / "target/release/examples/ao_oracle"
POLICY_RS = REPO_ROOT / "crates/hullyeah-core/src/ao_policy.rs"
CACHE_NPZ = Path("/tmp/hy_ao_oracle_v1.npz")


def collect_one(idx: int) -> List[str]:
    fam, ext, fscript, corrupt = gen_forma_script(idx)
    with tempfile.TemporaryDirectory(prefix=f"hy_ao_{idx}_") as td:
        td_p = Path(td)
        fp = td_p / "m.forma"
        raw = td_p / f"raw.{ext}"
        fp.write_text(fscript, encoding="utf-8")
        p1 = subprocess.run(
            [str(FORMA_BIN), "eval", "--strict", "--out", str(raw), str(fp)],
            text=True,
            capture_output=True,
            timeout=15,
        )
        if p1.returncode != 0 or not raw.exists():
            return []
        inp = raw
        if corrupt:
            try:
                inp = inject_raw_scan_defects(raw, ext, idx)
            except Exception:
                return []
        p2 = subprocess.run([str(ORACLE_BIN), str(inp)], text=True, capture_output=True, timeout=60)
        if p2.returncode != 0:
            return []
        rows = []
        for ln in p2.stdout.splitlines():
            if not ln:
                continue
            parts = ln.split(",", 1)
            if len(parts) == 2:
                rows.append(f"{idx},{parts[1]}")
        return rows


class AoCalibratorMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 24)
        self.fc2 = nn.Linear(24, 12)
        self.fc3 = nn.Linear(12, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x).squeeze(-1))


def quantize_i8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def eval_i8(X, w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3) -> np.ndarray:
    xq = np.clip(np.round(X * 127.0), -127, 127).astype(np.int32)
    h1 = np.maximum(0.0, (xq @ w1.astype(np.int32).T) * (s1 / 127.0) + b1)
    h1q = np.clip(np.round(h1 * a1_mul), 0, 127).astype(np.int32)
    h2 = np.maximum(0.0, (h1q @ w2.astype(np.int32).T) * (s2 / a1_mul) + b2)
    h2q = np.clip(np.round(h2 * a2_mul), 0, 127).astype(np.int32)
    logits = ((h2q @ w3.astype(np.int32).T) * (s3 / a2_mul) + b3).squeeze(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))


def fmt_i8(arr: np.ndarray) -> str:
    flat = [str(int(v)) for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 16]) for i in range(0, len(flat), 16)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def fmt_f32(arr: np.ndarray) -> str:
    flat = [f"{float(v):.6f}" for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 8]) for i in range(0, len(flat), 8)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def emit_rust_ao_policy(w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3, stats: dict):
    src = POLICY_RS.read_text(encoding="utf-8")
    sm = "// === AO_POLICY_WEIGHTS_START ==="
    em = "// === AO_POLICY_WEIGHTS_END ==="
    i0 = src.index(sm)
    i1 = src.index(em) + len(em)
    n_bytes = w1.size + w2.size + w3.size + (b1.size + b2.size + 1) * 4 + 12

    block = f"""// === AO_POLICY_WEIGHTS_START ===
// Compiled-in `int8` Multi-Cone SDF-AO Calibrator ({n_bytes} B): trained on {stats['meshes']} disjoint Forma meshes ({stats['rows']} 64-spp surface samples).
// Val MAE = {stats['int8_mae']:.4f} (fp32 = {stats['fp32_mae']:.4f}, vs Fast-SDF-AO baseline {stats['base_mae']:.4f}) · Pearson r = {stats['int8_r']:.4f} (vs baseline {stats['base_r']:.4f}).

const AW1: [i8; 384] = {fmt_i8(w1)};
const AS1: f32 = {s1 / 127.0:.9e};
const AB1: [f32; 24] = {fmt_f32(b1)};
const AA1: f32 = {a1_mul:.6f};

const AW2: [i8; 288] = {fmt_i8(w2)};
const AS2: f32 = {s2 / a1_mul:.9e};
const AB2: [f32; 12] = {fmt_f32(b2)};
const AA2: f32 = {a2_mul:.6f};

const AW3: [i8; 12] = {fmt_i8(w3)};
const AS3: f32 = {s3 / a2_mul:.9e};
const AB3: f32 = {float(b3[0]):.6f};

/// Predict calibrated, noise-free cosine-weighted hemisphere AO in `[0.0, 1.0]`.
#[inline]
pub fn predict_sdf_ao(feat: &[f64; AO_FEATURES]) -> f64 {{
    let mut xq = [0i32; AO_FEATURES];
    for i in 0..AO_FEATURES {{
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }}
    let mut h1q = [0i32; 24];
    for o in 0..24 {{
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {{
            acc += xq[i] * (AW1[row + i] as i32);
        }}
        let v = (acc as f32) * AS1 + AB1[o];
        if v > 0.0 {{
            h1q[o] = (v * AA1).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut h2q = [0i32; 12];
    for o in 0..12 {{
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {{
            acc += h1q[i] * (AW2[row + i] as i32);
        }}
        let v = (acc as f32) * AS2 + AB2[o];
        if v > 0.0 {{
            h2q[o] = (v * AA2).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut acc = 0i32;
    for i in 0..12 {{
        acc += h2q[i] * (AW3[i] as i32);
    }}
    let logit = (((acc as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
    1.0 / (1.0 + (-logit).exp())
}}
// === AO_POLICY_WEIGHTS_END ==="""

    POLICY_RS.write_text(src[:i0] + block + src[i1:], encoding="utf-8")
    print(f"Wrote {n_bytes}-byte int8 AO calibrator into {POLICY_RS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--recollect", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    if CACHE_NPZ.exists() and not args.recollect:
        data = np.load(CACHE_NPZ)["data"]
        print(f"Loaded cached dataset {CACHE_NPZ} ({len(data)} rows)")
    else:
        t0 = time.perf_counter()
        print(f"Collecting 64-spp BVH AO oracle dataset on {args.count} disjoint Forma meshes...", flush=True)
        all_rows: List[str] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(collect_one, args.seed_start + i) for i in range(args.count)]
            done = 0
            for f in concurrent.futures.as_completed(futs):
                all_rows.extend(f.result())
                done += 1
                if done % 100 == 0 or done == args.count:
                    print(f"  [{done}/{args.count}] samples={len(all_rows)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        data = np.array([[float(x) for x in ln.split(",")] for ln in all_rows], dtype=np.float32)
        np.savez_compressed(CACHE_NPZ, data=data)

    mesh_ids = data[:, 0].astype(np.int64)
    y_gt = data[:, 1]
    y_base = data[:, 2]
    X = data[:, 3:19]

    uniq = np.unique(mesh_ids)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    split = int(0.85 * len(perm))
    tr_set = set(perm[:split].tolist())
    tr = np.array([i in tr_set for i in mesh_ids])
    va = ~tr

    torch.manual_seed(42)
    model = AoCalibratorMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    epochs = 65
    bs = 1024
    n_tr = int(tr.sum())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.from_numpy(X[tr])
    y_tr_t = torch.from_numpy(y_gt[tr])
    X_va_t = torch.from_numpy(X[va])

    for ep in range(epochs):
        model.train()
        p_idx = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            bi = p_idx[s:s + bs]
            pred = model(X_tr_t[bi])
            # Joint MSE + L1 loss directly optimizes PSNR + MAE simultaneously!
            loss = F.mse_loss(pred, y_tr_t[bi]) + 0.35 * F.l1_loss(pred, y_tr_t[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        h1_tr = F.relu(model.fc1(X_tr_t))
        h2_tr = F.relu(model.fc2(h1_tr))
        a1_mul = float(127.0 / max(float(h1_tr.max().item()), 1.0))
        a2_mul = float(127.0 / max(float(h2_tr.max().item()), 1.0))
        p_fp32 = model(X_va_t).numpy()
        w1, s1 = quantize_i8(model.fc1.weight.numpy())
        b1 = model.fc1.bias.numpy()
        w2, s2 = quantize_i8(model.fc2.weight.numpy())
        b2 = model.fc2.bias.numpy()
        w3, s3 = quantize_i8(model.fc3.weight.numpy())
        b3 = model.fc3.bias.numpy()

    p_i8 = eval_i8(X[va], w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3)
    gt_v = y_gt[va]
    base_v = y_base[va]
    crease = gt_v < 0.60

    stats = {
        "meshes": int(len(uniq)),
        "rows": int(len(data)),
        "val_meshes": int(len(uniq) - split),
        "base_mae": round(float(np.mean(np.abs(base_v - gt_v))), 4),
        "fp32_mae": round(float(np.mean(np.abs(p_fp32 - gt_v))), 4),
        "int8_mae": round(float(np.mean(np.abs(p_i8 - gt_v))), 4),
        "base_rmse": round(float(np.sqrt(np.mean((base_v - gt_v) ** 2))), 4),
        "int8_rmse": round(float(np.sqrt(np.mean((p_i8 - gt_v) ** 2))), 4),
        "base_crease_mae": round(float(np.mean(np.abs(base_v[crease] - gt_v[crease]))), 4),
        "int8_crease_mae": round(float(np.mean(np.abs(p_i8[crease] - gt_v[crease]))), 4),
        "base_r": round(float(np.corrcoef(base_v, gt_v)[0, 1]), 4),
        "int8_r": round(float(np.corrcoef(p_i8, gt_v)[0, 1]), 4),
    }
    print("\n=== AO CALIBRATOR QUANTIZATION & ACCURACY VERIFICATION ===")
    print(json.dumps(stats, indent=2))
    emit_rust_ao_policy(w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3, stats)


if __name__ == "__main__":
    main()
