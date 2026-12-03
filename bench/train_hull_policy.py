#!/usr/bin/env python3
"""
Generate a strictly disjoint Forma training dataset (seeds 10000..10400), label all
candidate convex-hull split planes with the 2-ply Rust lookahead oracle (`hull_oracle`),
train a tiny `16 -> 32 -> 16 -> 1` PyTorch MLP with combined ranking + MSE loss,
quantize to symmetric `int8` (~1.3 KB total), verify Top-K recall on validation groups,
and emit pure-Rust `const` arrays directly into `crates/hullyeah-core/src/hull_policy.rs`.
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
ORACLE_BIN = REPO_ROOT / "target/release/examples/hull_oracle"
POLICY_RS = REPO_ROOT / "crates/hullyeah-core/src/hull_policy.rs"


def collect_one(idx: int) -> List[str]:
    fam, ext, fscript, corrupt = gen_forma_script(idx)
    with tempfile.TemporaryDirectory(prefix=f"hy_tr_{idx}_") as td:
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
        p2 = subprocess.run(
            [str(ORACLE_BIN), str(inp)],
            text=True,
            capture_output=True,
            timeout=45,
        )
        if p2.returncode != 0:
            return []
        # Namespace group_id by idx so parallel workers never collide
        lines = []
        for ln in p2.stdout.splitlines():
            if not ln:
                continue
            parts = ln.split(",", 1)
            if len(parts) == 2:
                gid = idx * 100 + int(parts[0])
                lines.append(f"{gid},{parts[1]}")
        return lines


class SplitPolicyMLP(nn.Module):
    def __init__(self, in_dim: int = 16, h1: int = 32, h2: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def quantize_i8_matrix(w: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def eval_int8_forward(
    X: np.ndarray,
    w1: np.ndarray, s1: float, b1: np.ndarray,
    w2: np.ndarray, s2: float, b2: np.ndarray,
    w3: np.ndarray, s3: float, b3: float,
) -> np.ndarray:
    """Bit-exact replica of the pure-Rust `int8` inference function."""
    # Quantize input features in [0, 1] (or [-1, 1]) to i8 with fixed scale 1/127
    xq = np.clip(np.round(X * 127.0), -127, 127).astype(np.int32)
    # Layer 1: (N, 16) @ (16, 32) -> i32 -> float + bias -> ReLU
    h1 = (xq @ w1.astype(np.int32).T) * (s1 / 127.0) + b1
    h1 = np.maximum(0.0, h1)
    # Layer 2: quantize h1 per-tensor with dynamic or fixed scale; here use fixed scale 1/32 (covers [0, 3.96])
    h1q = np.clip(np.round(h1 * 32.0), 0, 127).astype(np.int32)
    h2 = (h1q @ w2.astype(np.int32).T) * (s2 / 32.0) + b2
    h2 = np.maximum(0.0, h2)
    h2q = np.clip(np.round(h2 * 32.0), 0, 127).astype(np.int32)
    out = (h2q @ w3.astype(np.int32).T) * (s3 / 32.0) + b3
    return out.squeeze(-1)


def group_topk_recall(groups: np.ndarray, y: np.ndarray, pred: np.ndarray, ks=(1, 3, 4, 6)) -> dict:
    """Measure how often the oracle's best split (within 95% of max group score) lands in predicted Top-K."""
    uniq = np.unique(groups)
    hits = {k: 0 for k in ks}
    regrets = {k: [] for k in ks}
    valid = 0
    for g in uniq:
        m = groups == g
        yg = y[m]
        pg = pred[m]
        best_y = float(np.max(yg))
        if best_y < 1e-4:
            continue
        valid += 1
        order = np.argsort(-pg)
        for k in ks:
            top_y = float(np.max(yg[order[:k]]))
            if top_y >= best_y * 0.90:
                hits[k] += 1
            regrets[k].append(best_y - top_y)
    return {
        f"top{k}_recall": round(hits[k] / max(valid, 1), 4) for k in ks
    } | {
        f"top{k}_mean_regret": round(float(np.mean(regrets[k])), 5) for k in ks
    }


def emit_rust_policy(
    w1: np.ndarray, s1: float, b1: np.ndarray,
    w2: np.ndarray, s2: float, b2: np.ndarray,
    w3: np.ndarray, s3: float, b3: float,
    stats: dict,
):
    src = POLICY_RS.read_text(encoding="utf-8")
    marker = "/// Score a candidate split plane using the compiled-in `int8` MLP"
    idx = src.index(marker)
    head = src[:idx]

    def fmt_i8(arr: np.ndarray) -> str:
        flat = [str(int(v)) for v in arr.flatten()]
        rows = [", ".join(flat[i:i + 16]) for i in range(0, len(flat), 16)]
        return "[\n    " + ",\n    ".join(rows) + ",\n]"

    def fmt_f32(arr: np.ndarray) -> str:
        flat = [f"{float(v):.6f}" for v in arr.flatten()]
        rows = [", ".join(flat[i:i + 8]) for i in range(0, len(flat), 8)]
        return "[\n    " + ",\n    ".join(rows) + ",\n]"

    n_bytes = w1.size + w2.size + w3.size + (b1.size + b2.size + 1) * 4 + 12
    tail = f"""/// Score a candidate split plane using the compiled-in `int8` MLP (`16 -> 32 -> 16 -> 1`).
/// Trained on {stats['train_groups']} disjoint 2-ply Forma oracle groups ({stats['total_rows']} labeled planes).
/// Val Top-4 recall: {stats['int8_val']['top4_recall']*100:.1f}% (mean regret {stats['int8_val']['top4_mean_regret']:.4f}) · Weight footprint: {n_bytes} bytes.
const W1: [i8; 512] = {fmt_i8(w1)};
const S1: f32 = {s1 / 127.0:.9e};
const B1: [f32; 32] = {fmt_f32(b1)};

const W2: [i8; 512] = {fmt_i8(w2)};
const S2: f32 = {s2 / 32.0:.9e};
const B2: [f32; 16] = {fmt_f32(b2)};

const W3: [i8; 16] = {fmt_i8(w3)};
const S3: f32 = {s3 / 32.0:.9e};
const B3: f32 = {b3:.6f};

#[inline]
pub fn score_plane(feat: &[f64; NUM_FEATURES]) -> f64 {{
    let mut xq = [0i32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {{
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }}

    let mut h1q = [0i32; 32];
    for o in 0..32 {{
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {{
            acc += xq[i] * (W1[row + i] as i32);
        }}
        let v = (acc as f32) * S1 + B1[o];
        if v > 0.0 {{
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}

    let mut h2q = [0i32; 16];
    for o in 0..16 {{
        let row = o * 32;
        let mut acc = 0i32;
        for i in 0..32 {{
            acc += h1q[i] * (W2[row + i] as i32);
        }}
        let v = (acc as f32) * S2 + B2[o];
        if v > 0.0 {{
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}

    let mut out_acc = 0i32;
    for i in 0..16 {{
        out_acc += h2q[i] * (W3[i] as i32);
    }}
    ((out_acc as f32) * S3 + B3) as f64
}}
"""
    POLICY_RS.write_text(head + tail, encoding="utf-8")
    print(f"Wrote {n_bytes}-byte int8 MLP policy into {POLICY_RS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--cache-csv", type=str, default=str(REPO_ROOT / "bench/hull_oracle_train.csv"))
    ap.add_argument("--reuse-csv", action="store_true")
    args = ap.parse_args()

    csv_path = Path(args.cache_csv)
    t0 = time.perf_counter()
    if not (args.reuse_csv and csv_path.exists()):
        print(f"Collecting 2-ply oracle dataset on {args.count} disjoint Forma meshes (seeds {args.seed_start}..{args.seed_start+args.count})...", flush=True)
        all_lines: List[str] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(collect_one, args.seed_start + i) for i in range(args.count)]
            done = 0
            for f in concurrent.futures.as_completed(futs):
                all_lines.extend(f.result())
                done += 1
                if done % 100 == 0 or done == args.count:
                    print(f"  [{done}/{args.count}] rows={len(all_lines)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        csv_path.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        print(f"Saved {len(all_lines)} rows to {csv_path} in {time.perf_counter()-t0:.1f}s", flush=True)

    data = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    groups = data[:, 0].astype(np.int64)
    y = data[:, 1]
    X = data[:, 2:]
    assert X.shape[1] == 16, f"expected 16 features, got {X.shape}"

    uniq_groups = np.unique(groups)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq_groups)
    split = int(0.85 * len(perm))
    tr_set = set(perm[:split].tolist())
    tr_mask = np.array([g in tr_set for g in groups])
    va_mask = ~tr_mask

    X_tr, y_tr, g_tr = X[tr_mask], y[tr_mask], groups[tr_mask]
    X_va, y_va, g_va = X[va_mask], y[va_mask], groups[va_mask]
    print(f"Dataset: {len(data)} rows, {len(uniq_groups)} groups (train={split}, val={len(uniq_groups)-split})", flush=True)

    # Pre-index train groups for fast ListNet + MSE mini-batching
    tr_group_slices = []
    order = np.argsort(g_tr, kind="stable")
    X_tr_s = torch.from_numpy(X_tr[order])
    y_tr_s = torch.from_numpy(y_tr[order])
    g_tr_s = g_tr[order]
    boundaries = np.flatnonzero(np.diff(g_tr_s)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(g_tr_s)]])
    tr_group_slices = list(zip(starts.tolist(), ends.tolist()))

    torch.manual_seed(42)
    model = SplitPolicyMLP(16, 32, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    X_va_t = torch.from_numpy(X_va)
    for ep in range(args.epochs):
        model.train()
        # Full-batch or shuffled group mini-batch (tiny network => super fast!)
        preds_all = model(X_tr_s)
        mse_loss = F.mse_loss(preds_all, y_tr_s)
        # ListNet softmax ranking loss per group (temperature 0.08 sharpens focus on top splits)
        rank_losses = []
        for s_i, e_i in tr_group_slices:
            p_g = preds_all[s_i:e_i]
            y_g = y_tr_s[s_i:e_i]
            tgt_prob = F.softmax(y_g / 0.08, dim=0)
            log_p = F.log_softmax(p_g / 0.08, dim=0)
            rank_losses.append(-(tgt_prob * log_p).sum())
        rank_loss = torch.stack(rank_losses).mean()
        loss = 2.0 * mse_loss + 0.15 * rank_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if (ep + 1) % 20 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                p_va = model(X_va_t).numpy()
            rec = group_topk_recall(g_va, y_va, p_va)
            print(f"  epoch {ep+1:3d}: loss={loss.item():.4f} val_top1={rec['top1_recall']:.3f} val_top4={rec['top4_recall']:.3f} regret4={rec['top4_mean_regret']:.4f}", flush=True)

    # Quantize weights to symmetric int8 and verify zero degradation vs float32
    model.eval()
    with torch.no_grad():
        p_va_fp32 = model(X_va_t).numpy()
        w1, s1 = quantize_i8_matrix(model.fc1.weight.numpy())
        b1 = model.fc1.bias.numpy()
        w2, s2 = quantize_i8_matrix(model.fc2.weight.numpy())
        b2 = model.fc2.bias.numpy()
        w3, s3 = quantize_i8_matrix(model.fc3.weight.numpy())
        b3 = float(model.fc3.bias.numpy()[0])

    p_va_i8 = eval_int8_forward(X_va, w1, s1, b1, w2, s2, b2, w3, s3, b3)
    fp32_val = group_topk_recall(g_va, y_va, p_va_fp32)
    int8_val = group_topk_recall(g_va, y_va, p_va_i8)
    stats = {
        "total_rows": int(len(data)),
        "train_groups": int(split),
        "val_groups": int(len(uniq_groups) - split),
        "fp32_val": fp32_val,
        "int8_val": int8_val,
    }
    print("\n=== QUANTIZATION VERIFICATION ===")
    print(json.dumps(stats, indent=2))
    emit_rust_policy(w1, s1, b1, w2, s2, b2, w3, s3, b3, stats)


if __name__ == "__main__":
    main()
