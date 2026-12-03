#!/usr/bin/env python3
"""Evaluate end-to-end 256x256 `bake_maps` AO accuracy & speed vs 64-spp BVH Raytrace ground truth
on strictly held-out Forma models (`seeds 0..N`)."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
from pathlib import Path
from test_1000_forma import FORMA_BIN, gen_forma_script

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_BIN = REPO_ROOT / "target/release/examples/ao_eval"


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
    ap.add_argument("-n", "--count", type=int, default=60)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--label", type=str, default="ao")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="hy_ao_eval_") as td:
        td_p = Path(td)
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
            futs = [ex.submit(gen_one, args.seed_start + i, td_p) for i in range(args.count)]
            paths = [f.result() for f in futs if f.result()]
        p = subprocess.run([str(EVAL_BIN), str(args.res)] + paths, text=True, capture_output=True, check=True)
        out = json.loads(p.stdout.strip())
        out["label"] = args.label
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
