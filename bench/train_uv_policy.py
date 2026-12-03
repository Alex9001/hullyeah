#!/usr/bin/env python3
"""
Train Hullyeah's two compiled-in `int8` UV micro-MLP policies on strictly disjoint
Forma meshes (`seeds 10000..10400`, zero overlap with held-out `0..1000` suite):
  1) Per-Edge UV Seam Scorer (`12 -> 24 -> 12 -> 1`, ~0.7 KB `int8`)
  2) Per-Mesh UV Strategy Controller (`16 -> 32 -> 16 -> 12`, ~1.3 KB `int8`)

Verifies `fp32` vs `int8` Top-2 coverage capture and edge-seam accuracy on held-out
validation splits, then emits pure-Rust `const` arrays into `crates/hullyeah-core/src/uv_policy.rs`.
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
ORACLE_BIN = REPO_ROOT / "target/release/examples/uv_oracle"
POLICY_RS = REPO_ROOT / "crates/hullyeah-core/src/uv_policy.rs"


def collect_one(idx: int, emit_edges: bool = True) -> Tuple[List[str], List[str]]:
    fam, ext, fscript, corrupt = gen_forma_script(idx)
    with tempfile.TemporaryDirectory(prefix=f"hy_uv_{idx}_") as td:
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
            return [], []
        inp = raw
        if corrupt:
            try:
                inp = inject_raw_scan_defects(raw, ext, idx)
            except Exception:
                return [], []
        cmd = [str(ORACLE_BIN)] + ([] if emit_edges else ["--no-edges"]) + [str(inp)]
        p2 = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
        if p2.returncode != 0:
            return [], []
        m_rows, e_rows = [], []
        for ln in p2.stdout.splitlines():
            if ln.startswith("M,"):
                m_rows.append(f"{idx},{ln[2:]}")
            elif ln.startswith("E,"):
                e_rows.append(f"{idx},{ln[2:]}")
        return m_rows, e_rows


class EdgeSeamMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(12, 24)
        self.fc2 = nn.Linear(24, 12)
        self.fc3 = nn.Linear(12, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


class MeshPackMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def quantize_i8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def eval_i8_mlp(
    X: np.ndarray,
    w1: np.ndarray, s1: float, b1: np.ndarray,
    w2: np.ndarray, s2: float, b2: np.ndarray,
    w3: np.ndarray, s3: float, b3: np.ndarray,
    act_scale: float = 32.0,
) -> np.ndarray:
    xq = np.clip(np.round(X * 127.0), -127, 127).astype(np.int32)
    h1 = np.maximum(0.0, (xq @ w1.astype(np.int32).T) * (s1 / 127.0) + b1)
    h1q = np.clip(np.round(h1 * act_scale), 0, 127).astype(np.int32)
    h2 = np.maximum(0.0, (h1q @ w2.astype(np.int32).T) * (s2 / act_scale) + b2)
    h2q = np.clip(np.round(h2 * act_scale), 0, 127).astype(np.int32)
    return (h2q @ w3.astype(np.int32).T) * (s3 / act_scale) + b3


def fmt_i8(arr: np.ndarray) -> str:
    flat = [str(int(v)) for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 16]) for i in range(0, len(flat), 16)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def fmt_f32(arr: np.ndarray) -> str:
    flat = [f"{float(v):.6f}" for v in arr.flatten()]
    rows = [", ".join(flat[i:i + 8]) for i in range(0, len(flat), 8)]
    return "[\n    " + ",\n    ".join(rows) + ",\n]"


def emit_rust_uv_policies(mesh_q, edge_q, stats: dict):
    src = POLICY_RS.read_text(encoding="utf-8")
    start_m = "// === POLICY_WEIGHTS_START ==="
    end_m = "// === POLICY_WEIGHTS_END ==="
    i0 = src.index(start_m)
    i1 = src.index(end_m) + len(end_m)

    mw1, ms1, mb1, mw2, ms2, mb2, mw3, ms3, mb3 = mesh_q
    ew1, es1, eb1, ew2, es2, eb2, ew3, es3, eb3 = edge_q

    m_bytes = mw1.size + mw2.size + mw3.size + (mb1.size + mb2.size + mb3.size) * 4 + 12
    e_bytes = ew1.size + ew2.size + ew3.size + (eb1.size + eb2.size + eb3.size) * 4 + 12

    block = f"""// === POLICY_WEIGHTS_START ===
// Compiled-in `int8` UV Policies trained on {stats['mesh_count']} disjoint Forma meshes ({stats['edge_rows']} labeled edges).
// Per-Mesh Controller ({m_bytes} B): Val Top-2 capture = {stats['mesh_int8_top2_capture']*100:.2f}% of exhaustive 12-config oracle.
// Per-Edge Seam Scorer ({e_bytes} B): Val accuracy = {stats['edge_int8_acc']*100:.2f}% (F1 = {stats['edge_int8_f1']:.3f}).

const MW1: [i8; 512] = {fmt_i8(mw1)};
const MS1: f32 = {ms1 / 127.0:.9e};
const MB1: [f32; 32] = {fmt_f32(mb1)};

const MW2: [i8; 512] = {fmt_i8(mw2)};
const MS2: f32 = {ms2 / 32.0:.9e};
const MB2: [f32; 16] = {fmt_f32(mb2)};

const MW3: [i8; 192] = {fmt_i8(mw3)};
const MS3: f32 = {ms3 / 32.0:.9e};
const MB3: [f32; 12] = {fmt_f32(mb3)};

pub fn score_uv_configs(feat: &[f64; MESH_FEATURES]) -> [f64; NUM_CONFIGS] {{
    let mut xq = [0i32; MESH_FEATURES];
    for i in 0..MESH_FEATURES {{
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }}
    let mut h1q = [0i32; 32];
    for o in 0..32 {{
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {{
            acc += xq[i] * (MW1[row + i] as i32);
        }}
        let v = (acc as f32) * MS1 + MB1[o];
        if v > 0.0 {{
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut h2q = [0i32; 16];
    for o in 0..16 {{
        let row = o * 32;
        let mut acc = 0i32;
        for i in 0..32 {{
            acc += h1q[i] * (MW2[row + i] as i32);
        }}
        let v = (acc as f32) * MS2 + MB2[o];
        if v > 0.0 {{
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut out = [0.0_f64; NUM_CONFIGS];
    for o in 0..NUM_CONFIGS {{
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {{
            acc += h2q[i] * (MW3[row + i] as i32);
        }}
        out[o] = ((acc as f32) * MS3 + MB3[o]) as f64;
    }}
    out
}}

const EW1: [i8; 288] = {fmt_i8(ew1)};
const ES1: f32 = {es1 / 127.0:.9e};
const EB1: [f32; 24] = {fmt_f32(eb1)};

const EW2: [i8; 288] = {fmt_i8(ew2)};
const ES2: f32 = {es2 / 32.0:.9e};
const EB2: [f32; 12] = {fmt_f32(eb2)};

const EW3: [i8; 12] = {fmt_i8(ew3)};
const ES3: f32 = {es3 / 32.0:.9e};
const EB3: f32 = {float(eb3[0]):.6f};

#[inline]
pub fn score_edge_seam(feat: &[f64; EDGE_FEATURES]) -> f64 {{
    let mut xq = [0i32; EDGE_FEATURES];
    for i in 0..EDGE_FEATURES {{
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }}
    let mut h1q = [0i32; 24];
    for o in 0..24 {{
        let row = o * 12;
        let mut acc = 0i32;
        for i in 0..12 {{
            acc += xq[i] * (EW1[row + i] as i32);
        }}
        let v = (acc as f32) * ES1 + EB1[o];
        if v > 0.0 {{
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut h2q = [0i32; 12];
    for o in 0..12 {{
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {{
            acc += h1q[i] * (EW2[row + i] as i32);
        }}
        let v = (acc as f32) * ES2 + EB2[o];
        if v > 0.0 {{
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }}
    }}
    let mut acc = 0i32;
    for i in 0..12 {{
        acc += h2q[i] * (EW3[i] as i32);
    }}
    let logit = ((acc as f32) * ES3 + EB3) as f64;
    1.0 / (1.0 + (-logit.clamp(-12.0, 12.0)).exp())
}}
// === POLICY_WEIGHTS_END ==="""

    POLICY_RS.write_text(src[:i0] + block + src[i1:], encoding="utf-8")
    print(f"Wrote UV policies into {POLICY_RS}: mesh={m_bytes}B + edge={e_bytes}B = {m_bytes+e_bytes}B total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Collecting UV oracle dataset on {args.count} disjoint Forma meshes (seeds {args.seed_start}..{args.seed_start+args.count})...", flush=True)
    m_lines, e_lines = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(collect_one, args.seed_start + i, True) for i in range(args.count)]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            ml, el = f.result()
            m_lines.extend(ml)
            e_lines.extend(el)
            done += 1
            if done % 100 == 0 or done == args.count:
                print(f"  [{done}/{args.count}] meshes={len(m_lines)} edges={len(e_lines)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    m_data = np.array([[float(x) for x in ln.split(",")] for ln in m_lines], dtype=np.float32)
    e_data = np.array([[float(x) for x in ln.split(",")] for ln in e_lines], dtype=np.float32)

    m_ids = m_data[:, 0].astype(np.int64)
    m_scores = m_data[:, 1:13]
    m_X = m_data[:, 13:29]

    e_ids = e_data[:, 0].astype(np.int64)
    e_y = e_data[:, 1]
    e_X = e_data[:, 2:14]

    # Strict mesh-level 85/15 train/val split (shared by both models)
    rng = np.random.default_rng(42)
    perm_ids = rng.permutation(np.unique(m_ids))
    split = int(0.85 * len(perm_ids))
    tr_ids = set(perm_ids[:split].tolist())

    m_tr = np.array([i in tr_ids for i in m_ids])
    m_va = ~m_tr
    e_tr = np.array([i in tr_ids for i in e_ids])
    e_va = ~e_tr

    # --- 1. Train Per-Edge UV Seam Scorer (12 -> 24 -> 12 -> 1) ---
    torch.manual_seed(42)
    edge_model = EdgeSeamMLP()
    pos_rate = float(np.mean(e_y[e_tr]))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], dtype=torch.float32)
    opt_e = torch.optim.AdamW(edge_model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=100)

    Xe_tr_t = torch.from_numpy(e_X[e_tr])
    ye_tr_t = torch.from_numpy(e_y[e_tr])
    Xe_va_t = torch.from_numpy(e_X[e_va])
    ye_va = e_y[e_va]

    for ep in range(100):
        edge_model.train()
        logits = edge_model(Xe_tr_t)
        loss = F.binary_cross_entropy_with_logits(logits, ye_tr_t, pos_weight=pos_weight)
        opt_e.zero_grad()
        loss.backward()
        opt_e.step()
        sched_e.step()

    edge_model.eval()
    with torch.no_grad():
        ew1, es1 = quantize_i8(edge_model.fc1.weight.numpy())
        eb1 = edge_model.fc1.bias.numpy()
        ew2, es2 = quantize_i8(edge_model.fc2.weight.numpy())
        eb2 = edge_model.fc2.bias.numpy()
        ew3, es3 = quantize_i8(edge_model.fc3.weight.numpy())
        eb3 = edge_model.fc3.bias.numpy()

    e_logits_i8 = eval_i8_mlp(e_X[e_va], ew1, es1, eb1, ew2, es2, eb2, ew3, es3, eb3).squeeze(-1)
    e_pred = (e_logits_i8 > 0.0).astype(np.float32)
    e_acc = float(np.mean(e_pred == ye_va))
    tp = float(np.sum((e_pred == 1) & (ye_va == 1)))
    fp = float(np.sum((e_pred == 1) & (ye_va == 0)))
    fn = float(np.sum((e_pred == 0) & (ye_va == 1)))
    e_f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
    print(f"Edge Seam MLP (int8): val_acc={e_acc:.4f} val_f1={e_f1:.4f} (pos_rate={pos_rate:.3f})", flush=True)

    # --- 2. Train Per-Mesh UV Strategy Controller (16 -> 32 -> 16 -> 12) ---
    torch.manual_seed(42)
    mesh_model = MeshPackMLP()
    opt_m = torch.optim.AdamW(mesh_model.parameters(), lr=4e-3, weight_decay=2e-4)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=220)

    Xm_tr_t = torch.from_numpy(m_X[m_tr])
    ym_tr_t = torch.from_numpy(m_scores[m_tr])
    Xm_va_t = torch.from_numpy(m_X[m_va])
    ym_va = m_scores[m_va]

    for ep in range(220):
        mesh_model.train()
        pred = mesh_model(Xm_tr_t)
        mse = F.mse_loss(pred, ym_tr_t)
        tgt_p = F.softmax(ym_tr_t / 0.025, dim=1)
        log_p = F.log_softmax(pred / 0.025, dim=1)
        rank = -(tgt_p * log_p).sum(dim=1).mean()
        loss = 4.0 * mse + 0.15 * rank
        opt_m.zero_grad()
        loss.backward()
        opt_m.step()
        sched_m.step()

    mesh_model.eval()
    with torch.no_grad():
        pm_fp32 = mesh_model(Xm_va_t).numpy()
        mw1, ms1 = quantize_i8(mesh_model.fc1.weight.numpy())
        mb1 = mesh_model.fc1.bias.numpy()
        mw2, ms2 = quantize_i8(mesh_model.fc2.weight.numpy())
        mb2 = mesh_model.fc2.bias.numpy()
        mw3, ms3 = quantize_i8(mesh_model.fc3.weight.numpy())
        mb3 = mesh_model.fc3.bias.numpy()

    pm_i8 = eval_i8_mlp(m_X[m_va], mw1, ms1, mb1, mw2, ms2, mb2, mw3, ms3, mb3)

    oracle_best = float(np.mean(np.max(ym_va, axis=1)))
    baseline_cfg7 = float(np.mean(ym_va[:, 7]))  # zero-split classic baseline

    def eval_topk(p_mat, k):
        idxs = np.argsort(-p_mat, axis=1)[:, :k]
        vals = [float(np.max(ym_va[r, idxs[r]])) for r in range(len(ym_va))]
        return float(np.mean(vals))

    fp32_top2 = eval_topk(pm_fp32, 2)
    i8_top1 = eval_topk(pm_i8, 1)
    i8_top2 = eval_topk(pm_i8, 2)

    stats = {
        "mesh_count": int(len(m_data)),
        "edge_rows": int(len(e_data)),
        "val_meshes": int(np.sum(m_va)),
        "baseline_no_split_obj": round(baseline_cfg7, 4),
        "oracle_12cfg_best_obj": round(oracle_best, 4),
        "mesh_fp32_top2_obj": round(fp32_top2, 4),
        "mesh_int8_top1_obj": round(i8_top1, 4),
        "mesh_int8_top2_obj": round(i8_top2, 4),
        "mesh_int8_top2_capture": round(i8_top2 / max(oracle_best, 1e-6), 4),
        "edge_int8_acc": round(e_acc, 4),
        "edge_int8_f1": round(e_f1, 4),
    }
    print("\n=== UV POLICY QUANTIZATION VERIFICATION ===")
    print(json.dumps(stats, indent=2))

    emit_rust_uv_policies(
        (mw1, ms1, mb1, mw2, ms2, mb2, mw3, ms3, mb3),
        (ew1, es1, eb1, ew2, es2, eb2, ew3, es3, eb3),
        stats,
    )


if __name__ == "__main__":
    main()
