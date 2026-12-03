#!/usr/bin/env python3
"""
Train Hullyeah's `int8` Feature-Preserving QEM Edge-Collapse Policy (`14 -> 24 -> 12 -> 1`,
796 bytes) on strictly disjoint Forma meshes (`seeds 10000..10300`), using multi-stage
(100%, 50%, 25% tris) marginal BVH surface-deviation + normal-error + volume-drift labels
from `qem_oracle` and mini-batch Smooth-L1 + Pairwise Ranking loss.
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
ORACLE_BIN = REPO_ROOT / "target/release/examples/qem_oracle"
POLICY_RS = REPO_ROOT / "crates/hullyeah-core/src/qem_policy.rs"
CACHE_NPZ = Path("/tmp/hy_qem_multistage_v2.npz")


def collect_one(idx: int) -> List[str]:
    fam, ext, fscript, corrupt = gen_forma_script(idx)
    with tempfile.TemporaryDirectory(prefix=f"hy_qem_{idx}_") as td:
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
                stage = int(parts[0]) % 3
                rows.append(f"{idx},{idx * 3 + stage},{parts[1]}")
        return rows


class QemEdgeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(14, 24)
        self.fc2 = nn.Linear(24, 12)
        self.fc3 = nn.Linear(12, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def quantize_i8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def eval_i8(X, w1, s1, b1, w2, s2, b2, w3, s3, b3) -> np.ndarray:
    xq = np.clip(np.round(X * 127.0), -127, 127).astype(np.int32)
    h1 = np.maximum(0.0, (xq @ w1.astype(np.int32).T) * (s1 / 127.0) + b1)
    h1q = np.clip(np.round(h1 * 32.0), 0, 127).astype(np.int32)
    h2 = np.maximum(0.0, (h1q @ w2.astype(np.int32).T) * (s2 / 32.0) + b2)
    h2q = np.clip(np.round(h2 * 32.0), 0, 127).astype(np.int32)
    return ((h2q @ w3.astype(np.int32).T) * (s3 / 32.0) + b3).squeeze(-1)


def fmt_i8(arr: np.ndarray) -> str:
    flat = [str(int(v)) for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 16]) for i in range(0, len(flat), 16)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def fmt_f32(arr: np.ndarray) -> str:
    flat = [f"{float(v):.6f}" for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 8]) for i in range(0, len(flat), 8)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def emit_rust_qem_policy(w1, s1, b1, w2, s2, b2, w3, s3, b3, stats: dict):
    src = POLICY_RS.read_text(encoding="utf-8")
    sm = "// === QEM_POLICY_WEIGHTS_START ==="
    em = "// === QEM_POLICY_WEIGHTS_END ==="
    i0 = src.index(sm)
    i1 = src.index(em) + len(em)
    n_bytes = w1.size + w2.size + w3.size + (b1.size + b2.size + 1) * 4 + 12

    block = f"""// === QEM_POLICY_WEIGHTS_START ===
// Compiled-in `int8` QEM Feature-Preservation MLP ({n_bytes} B): trained on {stats['meshes']} disjoint Forma meshes ({stats['rows']} multi-stage edges).
// Val Pearson r = {stats['int8_corr']:.4f} (fp32 = {stats['fp32_corr']:.4f}) · Stage Spearman rho = {stats['int8_spearman']:.4f} (vs vanilla QEM {stats['vanilla_spearman']:.4f}).

const QW1: [i8; 336] = {fmt_i8(w1)};
const QS1: f32 = {s1 / 127.0:.9e};
const QB1: [f32; 24] = {fmt_f32(b1)};

const QW2: [i8; 288] = {fmt_i8(w2)};
const QS2: f32 = {s2 / 32.0:.9e};
const QB2: [f32; 12] = {fmt_f32(b2)};

const QW3: [i8; 12] = {fmt_i8(w3)};
const QS3: f32 = {s3 / 32.0:.9e};
const QB3: f32 = {float(b3[0]):.6f};

/// Predict positive feature-preservation cost multiplier `exp(log_delta)` for QEM edge `(u, v)`.
#[inline]
pub fn score_qem_multiplier(feat: &[f64; QEM_FEATURES]) -> f64 {{
    let mut xq = [0i32; QEM_FEATURES];
    for i in 0..QEM_FEATURES {{
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }}
    let mut h1q = [0i32; 24];
    for o in 0..24 {{
        let row = o * 14;
        let mut acc = 0i32;
        for i in 0..14 {{
            acc += xq[i] * (QW1[row + i] as i32);
        }}
        let v = (acc as f32) * QS1 + QB1[o];
        if v > 0.0 {{
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut h2q = [0i32; 12];
    for o in 0..12 {{
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {{
            acc += h1q[i] * (QW2[row + i] as i32);
        }}
        let v = (acc as f32) * QS2 + QB2[o];
        if v > 0.0 {{
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut acc = 0i32;
    for i in 0..12 {{
        acc += h2q[i] * (QW3[i] as i32);
    }}
    let log_delta = ((((acc as f32) * QS3 + QB3) as f64) * 0.60).clamp(-1.5, 2.0);
    log_delta.exp()
}}
// === QEM_POLICY_WEIGHTS_END ==="""

    POLICY_RS.write_text(src[:i0] + block + src[i1:], encoding="utf-8")
    print(f"Wrote {n_bytes}-byte int8 QEM policy into {POLICY_RS}")


def mean_group_spearman(gids: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    vals = []
    for gid in np.unique(gids):
        m = gids == gid
        if np.sum(m) < 10:
            continue
        r, _ = spearmanr(a[m], b[m])
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else 0.0


def build_stage_pairs(gids: np.ndarray, y_true: np.ndarray, seed: int = 42, pairs_per_group: int = 120):
    rng = np.random.default_rng(seed)
    ii, jj = [], []
    for gid in np.unique(gids):
        idx = np.where(gids == gid)[0]
        if len(idx) < 8:
            continue
        a = rng.choice(idx, size=pairs_per_group * 2, replace=True)
        b = rng.choice(idx, size=pairs_per_group * 2, replace=True)
        diff = y_true[a] - y_true[b]
        keep = np.abs(diff) > 0.20
        a, b, diff = a[keep], b[keep], diff[keep]
        if len(a) == 0:
            continue
        hi = np.where(diff > 0, a, b)[:pairs_per_group]
        lo = np.where(diff > 0, b, a)[:pairs_per_group]
        ii.append(hi)
        jj.append(lo)
    return np.concatenate(ii), np.concatenate(jj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--recollect", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    if CACHE_NPZ.exists() and not args.recollect:
        z = np.load(CACHE_NPZ)
        data = z["data"]
        print(f"Loaded cached dataset {CACHE_NPZ} ({len(data)} rows)")
    else:
        t0 = time.perf_counter()
        print(f"Collecting multi-stage BVH-exact QEM oracle dataset on {args.count} disjoint Forma meshes...", flush=True)
        all_rows: List[str] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(collect_one, args.seed_start + i) for i in range(args.count)]
            done = 0
            for f in concurrent.futures.as_completed(futs):
                all_rows.extend(f.result())
                done += 1
                if done % 100 == 0 or done == args.count:
                    print(f"  [{done}/{args.count}] edges={len(all_rows)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        data = np.array([[float(x) for x in ln.split(",")] for ln in all_rows], dtype=np.float32)
        np.savez_compressed(CACHE_NPZ, data=data)

    mesh_ids = data[:, 0].astype(np.int64)
    stage_ids = data[:, 1].astype(np.int64)
    true_log = data[:, 2]
    base_log = data[:, 3]
    true_lin = data[:, 4]
    X = data[:, 5:19]

    uniq = np.unique(mesh_ids)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    split = int(0.85 * len(perm))
    tr_set = set(perm[:split].tolist())
    tr = np.array([i in tr_set for i in mesh_ids])
    va = ~tr

    tr_hi, tr_lo = build_stage_pairs(stage_ids[tr], true_log[tr], seed=42, pairs_per_group=140)
    # Center the log-residual so mean(target_delta) == 0 (adding a constant to log-cost does not change heap order!)
    res_offset = float(np.median(true_log[tr] - base_log[tr]))
    y_res_tr = np.clip((true_log[tr] - base_log[tr]) - res_offset, -2.0, 2.5).astype(np.float32)
    y_centered_va = (true_log[va] - res_offset).astype(np.float32)
    print(
        f"Train rows={tr.sum()} pairs={len(tr_hi)} | Val rows={va.sum()} | "
        f"res_offset={res_offset:.2f} res_std={y_res_tr.std():.2f}"
    )

    torch.manual_seed(42)
    model = QemEdgeMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 80
    bs = 512
    n_pairs = len(tr_hi)
    n_tr = int(tr.sum())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.from_numpy(X[tr])
    base_tr_t = torch.from_numpy(base_log[tr])
    y_res_t = torch.from_numpy(y_res_tr)
    hi_t = torch.from_numpy(tr_hi)
    lo_t = torch.from_numpy(tr_lo)
    X_va_t = torch.from_numpy(X[va])

    for ep in range(epochs):
        model.train()
        p_idx = torch.randperm(n_tr)
        r_idx = torch.randperm(n_pairs)
        steps = max(1, n_tr // bs)
        p_bs = max(1, n_pairs // steps)
        for s in range(steps):
            bi = p_idx[s * bs:(s + 1) * bs]
            ri = r_idx[s * p_bs:(s + 1) * p_bs]
            hi_b = hi_t[ri]
            lo_b = lo_t[ri]

            delta = model(X_tr_t[bi])
            reg_loss = F.smooth_l1_loss(delta, y_res_t[bi], beta=0.5)

            d_hi = model(X_tr_t[hi_b])
            d_lo = model(X_tr_t[lo_b])
            rank_diff = (base_tr_t[hi_b] + d_hi) - (base_tr_t[lo_b] + d_lo)
            rank_loss = F.softplus(-rank_diff).mean()

            loss = reg_loss + 2.5 * rank_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        p_fp32 = np.clip(model(X_va_t).numpy(), -2.0, 2.5)
        w1, s1 = quantize_i8(model.fc1.weight.numpy())
        b1 = model.fc1.bias.numpy()
        w2, s2 = quantize_i8(model.fc2.weight.numpy())
        b2 = model.fc2.bias.numpy()
        w3, s3 = quantize_i8(model.fc3.weight.numpy())
        b3 = model.fc3.bias.numpy()

    p_i8 = np.clip(eval_i8(X[va], w1, s1, b1, w2, s2, b2, w3, s3, b3), -2.0, 2.5)
    pred_fp32 = base_log[va] + p_fp32
    pred_i8 = base_log[va] + p_i8

    fp32_corr = float(np.corrcoef(pred_fp32, y_centered_va)[0, 1])
    i8_corr = float(np.corrcoef(pred_i8, y_centered_va)[0, 1])
    van_sp = mean_group_spearman(stage_ids[va], base_log[va], true_lin[va])
    i8_sp = mean_group_spearman(stage_ids[va], pred_i8, true_lin[va])

    stats = {
        "meshes": int(len(uniq)),
        "rows": int(len(data)),
        "val_meshes": int(len(uniq) - split),
        "delta_min": round(float(p_i8.min()), 3),
        "delta_max": round(float(p_i8.max()), 3),
        "delta_std": round(float(p_i8.std()), 3),
        "fp32_corr": round(fp32_corr, 4),
        "int8_corr": round(i8_corr, 4),
        "vanilla_spearman": round(van_sp, 4),
        "int8_spearman": round(i8_sp, 4),
    }
    print("\n=== QEM POLICY QUANTIZATION & RANKING VERIFICATION ===")
    print(json.dumps(stats, indent=2))
    emit_rust_qem_policy(w1, s1, b1, w2, s2, b2, w3, s3, b3, stats)


if __name__ == "__main__":
    main()
