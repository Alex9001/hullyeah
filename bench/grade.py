#!/usr/bin/env python3
"""Objective external trimesh oracle grader for Hullyeah Phase-2 LLM Ablation."""
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import tiktoken
import trimesh

from tasks import TASKS, fixture_path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
HULLYEAH_BIN = Path(os.environ.get("HULLYEAH_BIN", str(REPO_ROOT / "target/release/hullyeah")))
ENC = tiktoken.get_encoding("o200k_base")


def extract_code(text: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def count_o200k(text: str) -> int:
    return len(ENC.encode(text))


def inspect_glb_oracle(glb_path: Path, task: Dict[str, Any]) -> Dict[str, Any]:
    if not glb_path.exists() or glb_path.stat().st_size < 100:
        return {"passed": False, "error": "OUTPUT_GLB missing or empty"}
    try:
        loaded = trimesh.load(str(glb_path))
    except Exception as e:
        return {"passed": False, "error": f"trimesh failed loading GLB: {e}"}

    if isinstance(loaded, trimesh.Trimesh):
        geoms = {"mesh": loaded}
    else:
        geoms = dict(loaded.geometry)

    if not geoms:
        return {"passed": False, "error": "GLB has 0 meshes"}

    hulls = {
        k: g
        for k, g in geoms.items()
        if "ucx" in k.lower() or "hull" in k.lower() or "col" in k.lower()
    }
    visuals = {k: g for k, g in geoms.items() if k not in hulls}
    if not visuals:
        return {"passed": False, "error": "GLB has no visual mesh (only collision hulls)"}

    _, vis = max(visuals.items(), key=lambda kv: len(kv[1].faces))
    # Topological watertightness check (welds UV seam vertex splits)
    vis_topo = trimesh.Trimesh(vertices=vis.vertices, faces=vis.faces, process=True)
    wt_ok = bool(vis_topo.is_watertight)
    comps = len(vis_topo.split(only_watertight=False))
    comp_ok = comps == 1

    bounds = vis_topo.bounds
    height = float(bounds[1][1] - bounds[0][1])
    min_y = float(bounds[0][1])
    height_ok = abs(height - task["target_height"]) <= 0.08
    ground_ok = abs(min_y) <= 0.04

    tris = int(len(vis.faces))
    tris_ok = (task["max_tris"] is None) or (tris <= task["max_tris"])

    uv_ok = True
    uv_area = 0.0
    if task["require_uv"]:
        uv = getattr(vis.visual, "uv", None)
        if uv is None or len(uv) == 0:
            uv_ok = False
        else:
            uv = np.asarray(uv, dtype=np.float64)
            in_unit = np.mean(
                (uv[:, 0] >= -0.02)
                & (uv[:, 0] <= 1.02)
                & (uv[:, 1] >= -0.02)
                & (uv[:, 1] <= 1.02)
            )
            p0 = uv[vis.faces[:, 0]]
            p1 = uv[vis.faces[:, 1]]
            p2 = uv[vis.faces[:, 2]]
            uv_area = float(
                0.5
                * np.sum(
                    np.abs(
                        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
                    )
                )
            )
            uv_ok = (in_unit >= 0.95) and (uv_area >= task["min_uv_area"])

    hulls_ok = True
    hull_count = len(hulls)
    concavity = 0.0
    hull_err = ""
    if task["require_hulls"]:
        if not (task["min_hulls"] <= hull_count <= task["max_hulls"]):
            hulls_ok = False
            hull_err = f"hull_count={hull_count} outside [{task['min_hulls']}..{task['max_hulls']}]"
        else:
            total_hv = 0.0
            for hk, hg in hulls.items():
                hg2 = trimesh.Trimesh(vertices=hg.vertices, faces=hg.faces, process=True)
                if not hg2.is_watertight:
                    hulls_ok = False
                    hull_err = f"hull {hk} not watertight"
                    break
                if not hg2.is_convex:
                    hulls_ok = False
                    hull_err = f"hull {hk} not convex"
                    break
                if len(hg2.vertices) > 34:
                    hulls_ok = False
                    hull_err = f"hull {hk} has {len(hg2.vertices)} verts (>32)"
                    break
                total_hv += abs(float(hg2.volume))
            mesh_v = abs(float(vis_topo.volume))
            concavity = max(0.0, (total_hv - mesh_v) / max(total_hv, 1e-9))
            if hulls_ok and concavity > task["max_concavity"] + 0.01:
                hulls_ok = False
                hull_err = f"concavity={concavity:.3f} > {task['max_concavity']}"

    passed = wt_ok and comp_ok and height_ok and ground_ok and tris_ok and uv_ok and hulls_ok
    errs = []
    if not wt_ok:
        errs.append("not watertight")
    if not comp_ok:
        errs.append(f"components={comps} != 1")
    if not height_ok:
        errs.append(f"height={height:.3f}m != {task['target_height']}m")
    if not ground_ok:
        errs.append(f"min_y={min_y:.3f}m != 0")
    if not tris_ok:
        errs.append(f"tris={tris} > {task['max_tris']}")
    if not uv_ok:
        errs.append(f"uv invalid/area={uv_area:.3f} < {task['min_uv_area']}")
    if not hulls_ok:
        errs.append(f"hulls failed: {hull_err}")

    return {
        "passed": passed,
        "wt_ok": wt_ok,
        "comp_ok": comp_ok,
        "height_ok": height_ok,
        "ground_ok": ground_ok,
        "tris": tris,
        "tris_ok": tris_ok,
        "uv_ok": uv_ok,
        "uv_area": round(uv_area, 3),
        "hull_count": hull_count,
        "concavity": round(concavity, 4),
        "hulls_ok": hulls_ok,
        "error": "; ".join(errs),
    }


def grade_trial(
    task: Dict[str, Any],
    condition: str,
    raw_reply: str,
    hullyeah_bin: Path | None = None,
) -> Dict[str, Any]:
    code = extract_code(raw_reply)
    toks = count_o200k(code)
    fixture = str(fixture_path(task))
    fname = Path(fixture).name
    bin_path = hullyeah_bin or HULLYEAH_BIN

    with tempfile.TemporaryDirectory(prefix="hy_grade_") as td:
        td_p = Path(td)
        out_glb = td_p / "out.glb"
        t0 = time.perf_counter()

        if condition == "hullyeah":
            patched = code.replace("INPUT_OBJ", f'"{fixture}"').replace('""', '"')
            patched = patched.replace(f'"{fname}"', f'"{fixture}"')
            script_p = td_p / "trial.hull"
            script_p.write_text(patched, encoding="utf-8")
            try:
                p = subprocess.run(
                    [str(bin_path), "eval", "--strict", "--out", str(out_glb), str(script_p)],
                    text=True,
                    capture_output=True,
                    timeout=15,
                )
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "code_tokens": toks,
                    "engine_ms": 15000.0,
                    "error": "hullyeah timeout",
                }
            ms = (time.perf_counter() - t0) * 1000.0
            if p.returncode != 0:
                return {
                    "passed": False,
                    "code_tokens": toks,
                    "engine_ms": round(ms, 2),
                    "error": (p.stdout + p.stderr).strip()[:320],
                }
        elif condition == "python":
            py_p = td_p / "trial.py"
            prelude = f"INPUT_OBJ = {fixture!r}\nOUTPUT_GLB = {str(out_glb)!r}\n"
            patched = code.replace(f'"{fname}"', f'"{fixture}"').replace(
                f"'{fname}'", f"'{fixture}'"
            )
            py_p.write_text(prelude + "\n" + patched, encoding="utf-8")
            try:
                p = subprocess.run(
                    ["python3", str(py_p), fixture, str(out_glb)],
                    text=True,
                    capture_output=True,
                    timeout=35,
                    env={**os.environ, "INPUT_OBJ": fixture, "OUTPUT_GLB": str(out_glb)},
                )
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "code_tokens": toks,
                    "engine_ms": 35000.0,
                    "error": "python timeout (>35s)",
                }
            ms = (time.perf_counter() - t0) * 1000.0
            if p.returncode != 0:
                return {
                    "passed": False,
                    "code_tokens": toks,
                    "engine_ms": round(ms, 2),
                    "error": (p.stderr or p.stdout).strip()[-350:],
                }
        else:
            raise ValueError(f"Unknown condition: {condition}")

        res = inspect_glb_oracle(out_glb, task)
        res["code_tokens"] = toks
        res["engine_ms"] = round(ms, 2)
        return res


if __name__ == "__main__":
    refs = {
        "M1_repair_ground_rock": (
            'm = load("m1_rock.obj") | weld(eps=1e-4) | keep_largest(1) | fix_normals() '
            "| fill_holes(max_edges=64) | normalize(height=1.5, center=true, ground=true)\n"
            "assert watertight\nassert grounded\nassert components == 1"
        ),
        "M2_statue_decimate_uv": (
            'm = load("m2_statue.obj") | weld(eps=1e-4) | keep_largest(1) | fix_normals() '
            "| fill_holes(max_edges=64) | normalize(height=1.8, center=true, ground=true) "
            "| decimate(tris=340) | uv_pack(angle=45, margin=0.01)\n"
            "assert watertight\nassert grounded\nassert tris <= 360"
        ),
        "M3_concave_arch_collision": (
            'm = load("m3_arch.obj") | weld(eps=1e-4) | keep_largest(1) | fix_normals() '
            "| fill_holes(max_edges=64) | normalize(height=2.3, center=true, ground=true) "
            "| decimate(tris=400) | uv_pack(angle=45, margin=0.01) "
            "| decompose(max_hulls=6, concavity=0.05, max_verts=32)\n"
            "assert watertight\nassert hulls <= 6"
        ),
        "M4_full_game_ready_pipeline": (
            'm = load("m4_statue_hard.obj") | weld(eps=1e-4) | keep_largest(1) | fix_normals() '
            "| fill_holes(max_edges=64) | normalize(height=2.0, center=true, ground=true) "
            "| decimate(tris=300) | uv_pack(angle=45, margin=0.01) "
            "| decompose(max_hulls=6, concavity=0.08, max_verts=32)\n"
            "assert watertight\nassert hulls <= 6"
        ),
    }
    for t in TASKS:
        g = grade_trial(t, "hullyeah", refs[t["id"]])
        print(f"{t['id']} REF PASS={g['passed']} tok={g['code_tokens']} ms={g['engine_ms']} err={g.get('error','')}")
        assert g["passed"], f"Reference failed on {t['id']}: {g}"
    print("ALL 4 REFERENCE SCRIPTS PASSED EXTERNAL TRIMESH ORACLE!")
