#!/usr/bin/env python3
"""Real-scale stress benchmark for Hullyeah v0.3 (10k-40k tri noisy/non-manifold/rotated meshes)."""
import json
import subprocess
import tempfile
import time
from pathlib import Path
import tiktoken

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target/release/hullyeah"
MCP_BIN = REPO_ROOT / "target/release/hullyeah-mcp"
ENC = tiktoken.get_encoding("o200k_base")


def run_case(label: str, script: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hy_stress_") as td:
        td_p = Path(td)
        sp = td_p / "pipe.hull"
        out_glb = td_p / "out.glb"
        out_png = td_p / "preview.png"
        sp.write_text(script, encoding="utf-8")
        t0 = time.perf_counter()
        p = subprocess.run(
            [str(BIN), "eval", "--strict", "--out", str(out_glb), "--render", str(out_png), str(sp)],
            text=True,
            capture_output=True,
            timeout=60,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        assert p.returncode == 0, f"{label} failed:\n{p.stdout}\n{p.stderr}"
        return {
            "case": label,
            "wall_ms": round(ms, 1),
            "glb_kb": round(out_glb.stat().st_size / 1024.0, 1),
            "png_kb": round(out_png.stat().st_size / 1024.0, 1),
            "summary": p.stdout.strip().splitlines()[:5],
        }


def measure_mcp_tokens() -> dict:
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n"
    p_nat = subprocess.run([str(MCP_BIN)], input=req, text=True, capture_output=True, timeout=10)
    nat_tools = json.dumps(json.loads(p_nat.stdout.strip())["result"])
    p_wasm = subprocess.run(["node", str(REPO_ROOT / "bin/hullyeah-mcp.mjs")], input=req, text=True, capture_output=True, timeout=10)
    wasm_tools = json.dumps(json.loads(p_wasm.stdout.strip())["result"])
    return {
        "native_mcp_o200k_tokens": len(ENC.encode(nat_tools)),
        "wasm_mcp_o200k_tokens": len(ENC.encode(wasm_tools)),
    }


def main():
    cases = [
        (
            "high_res_statue_20k_full_pbr",
            """
statue = scan_fixture("statue", subdiv=24, noise=0.004, holes=8, floaters=8, flip=0.25, scale=100)
  | weld(eps=1e-4)
  | repair_non_manifold()
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=1200)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | bake_maps(res=256, samples=16, ao="sdf")
  | decompose(max_hulls=8, concavity=0.08, max_verts=32)
assert watertight
assert grounded
assert components == 1
assert tris <= 1250
assert uv_coverage >= 0.45
""",
        ),
        (
            "rotated_arch_45deg_pca_hulls",
            """
arch = scan_fixture("arch", subdiv=6, noise=0.002, holes=2, floaters=4, flip=0.15, scale=10)
  | weld(eps=1e-4)
  | repair_non_manifold()
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | rotate(x=25, y=0, z=45)
  | normalize(height=2.3, center=true, ground=true)
  | remesh(tris=600, iters=2)
  | decimate(tris=420)
  | uv_pack(angle=45, margin=0.01)
  | bake_maps(res=256, samples=16, ao="sdf")
  | decompose(max_hulls=6, concavity=0.08, max_verts=32)
assert watertight
assert grounded
assert hulls <= 6
assert concavity <= 0.12
""",
        ),
    ]
    results = [run_case(name, script) for name, script in cases]
    toks = measure_mcp_tokens()
    print(json.dumps({"mcp_tokens": toks, "stress_cases": results}, indent=2))
    assert toks["native_mcp_o200k_tokens"] < 800, f"MCP schema budget exceeded: {toks}"
    assert toks["wasm_mcp_o200k_tokens"] < 800, f"WASM MCP schema budget exceeded: {toks}"


if __name__ == "__main__":
    main()
