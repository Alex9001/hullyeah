#!/usr/bin/env python3
"""Measure exact bidirectional BVH surface/normal/volume fidelity at aggressive LODs
on held-out Forma models (`seeds 0..N`) using `target/release/examples/qem_eval`."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
from pathlib import Path
from test_1000_forma import FORMA_BIN, gen_forma_script

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_BIN = REPO_ROOT / "target/release/examples/qem_eval"


def gen_one(idx: int, out_dir: Path) -> str:
    fam, ext, fscript, _ = gen_forma_script(idx)
    fp = out_dir / f"m_{idx}.forma"
    raw = out_dir / f"m_{idx}.{ext}"
    fp.write_text(fscript, encoding="utf-8")
    p = subprocess.run([str(FORMA_BIN), "eval", "--strict", "--out", str(raw), str(fp)], capture_output=True, timeout=15)
    return str(raw) if p.returncode == 0 and raw.exists() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("-n", "--count", type=int, default=200)
    ap.add_argument("--label", type=str, default="qem")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="hy_qem_eval_") as td:
        td_p = Path(td)
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
            futs = [ex.submit(gen_one, args.seed_start + i, td_p) for i in range(args.count)]
            paths = [f.result() for f in futs if f.result()]
        out = {"label": args.label, "held_out_meshes": len(paths)}
        for target in [240, 120]:
            p = subprocess.run([str(EVAL_BIN), str(target)] + paths, text=True, capture_output=True, check=True)
            out[f"lod_{target}"] = json.loads(p.stdout.strip())
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
