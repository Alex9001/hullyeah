#!/usr/bin/env python3
"""
1,000-Model Forma -> Hullyeah End-to-End Stress & Oracle Verification Suite.

Generates 1,000 diverse, deterministic parametric 3D models using the native Forma
CAD/mesh engine across 10 geometry families (flanges, hollow enclosures, rotated concave
arches/brackets, handled mugs, threaded bolts, revolved vessels, twisted lofts, pipe
sweeps/tori, radial assemblies, and defect-injected raw-scan Forma exports across .glb,
.obj, and .stl), runs Hullyeah v0.3 strict conditioning + PBR bake + LOD + PCA convex
hull decomposition, and grades every exported .glb with the independent `trimesh` oracle.
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
HULLYEAH_BIN = Path(os.environ.get("HULLYEAH_BIN", str(REPO_ROOT / "target/release/hullyeah")))
FORMA_BIN = Path(
    os.environ.get("FORMA_BIN")
    or shutil.which("forma")
    or str(REPO_ROOT.parent / "forma/target/release/forma")
)


def fnum(x: float) -> str:
    return f"{x:.4f}"


def gen_forma_script(idx: int) -> Tuple[str, str, str, bool]:
    """Return `(family, export_ext, forma_script, inject_scan_defects)` for model `idx`."""
    rng = random.Random(0xF02AA_1000 + idx)
    fam_idx = idx % 10
    rcol = f"({rng.uniform(0.15,0.9):.2f}, {rng.uniform(0.15,0.9):.2f}, {rng.uniform(0.15,0.9):.2f})"

    if fam_idx == 0:
        # Family 0: Multi-hole mounting flanges & plates (genus 1..5, high-aspect plates)
        w = rng.uniform(1.6, 4.2)
        d = rng.uniform(1.0, 2.8)
        h = rng.uniform(0.18, 0.55)
        r_mid = min(w, d) * rng.uniform(0.16, 0.26)
        r_bol = min(w, d) * rng.uniform(0.06, 0.11)
        ox = w * rng.uniform(0.28, 0.36)
        oy = d * rng.uniform(0.24, 0.34)
        rot_x = rng.choice([0, 0, 15, 35, 90])
        rot_z = rng.uniform(0, 90)
        script = f"""
flange = box({fnum(w)}, {fnum(d)}, {fnum(h)}, z0=0)
  | cut(cyl({fnum(r_mid)}, {fnum(h*3.0)}, segs=24))
  | cut(cyl({fnum(r_bol)}, {fnum(h*3.0)}, segs=16), at=[({fnum(-ox)},{fnum(-oy)},0), ({fnum(-ox)},{fnum(oy)},0), ({fnum(ox)},{fnum(-oy)},0), ({fnum(ox)},{fnum(oy)},0)])
  | rot({rot_x}, 0, {fnum(rot_z)})
  | mat("steel", color={rcol}, metallic=0.8, roughness=0.3)
"""
        return ("flange_multi_hole", "glb", script, False)

    elif fam_idx == 1:
        # Family 1: Beveled hollow enclosures (concave cavities, thin walls)
        w = rng.uniform(1.2, 3.2)
        d = rng.uniform(1.0, 2.6)
        h = rng.uniform(0.6, 1.8)
        bw = min(w, d) * rng.uniform(0.06, 0.14)
        t = min(w, d, h) * rng.uniform(0.08, 0.16)
        segs = rng.choice([1, 2, 3])
        rot_z = rng.uniform(0, 60)
        script = f"""
enc = box({fnum(w)}, {fnum(d)}, {fnum(h)}, z0=0)
  | bevel(vertical, {fnum(bw)}, segs={segs})
  | shell({fnum(t)}, open_top=true)
  | rot(0, 0, {fnum(rot_z)})
  | mat("enclosure", color={rcol}, metallic=0.5, roughness=0.4)
"""
        return ("beveled_enclosure", "glb", script, False)

    elif fam_idx == 2:
        # Family 2: Concave U-arches & L-brackets (rotated off-axis for PCA hulls!)
        span = rng.uniform(1.4, 3.0)
        depth = rng.uniform(0.4, 1.0)
        height = rng.uniform(1.4, 2.8)
        pw = span * rng.uniform(0.18, 0.28)
        lh = height * rng.uniform(0.18, 0.28)
        rot_x = rng.uniform(-25, 25)
        rot_z = rng.uniform(0, 90)
        if idx % 20 < 10:
            # U-arch portal
            off = span * 0.5 - pw * 0.5
            script = f"""
left = box({fnum(pw)}, {fnum(depth)}, {fnum(height)}, at=({fnum(-off)}, 0, 0), z0=0)
right = box({fnum(pw)}, {fnum(depth)}, {fnum(height)}, at=({fnum(off)}, 0, 0), z0=0)
top = box({fnum(span)}, {fnum(depth)}, {fnum(lh)}, z0={fnum(height - lh)})
arch = left | add(right) | add(top)
  | rot({fnum(rot_x)}, 0, {fnum(rot_z)})
  | mat("stone", color={rcol}, metallic=0.1, roughness=0.8)
"""
        else:
            # L-bracket with gusset
            script = f"""
base = box({fnum(span)}, {fnum(depth)}, {fnum(lh)}, z0=0)
wall = box({fnum(pw)}, {fnum(depth)}, {fnum(height)}, at=({fnum(-span*0.5 + pw*0.5)}, 0, 0), z0=0)
bracket = base | add(wall)
  | rot({fnum(rot_x)}, 0, {fnum(rot_z)})
  | mat("alloy", color={rcol}, metallic=0.7, roughness=0.35)
"""
        return ("concave_arch_bracket", "glb", script, False)

    elif fam_idx == 3:
        # Family 3: Ceramic mugs / handled vessels (shell + curved arc_tube handle)
        rad = rng.uniform(0.35, 0.75)
        h = rng.uniform(0.7, 1.5)
        t = rad * rng.uniform(0.12, 0.20)
        hr = rad * rng.uniform(0.10, 0.16)
        rx = rad * rng.uniform(0.45, 0.65)
        rz = h * rng.uniform(0.24, 0.34)
        segs = rng.choice([20, 24, 32])
        script = f"""
body = cyl({fnum(rad)}, {fnum(h)}, segs={segs}, z0=0) | shell({fnum(t)}, open_top=true)
handle = arc_tube(center=({fnum(rad - t*0.35)}, 0, {fnum(h*0.52)}), rx={fnum(rx)}, rz={fnum(rz)}, start=-82, end=82, r={fnum(hr)})
mug = body | add(handle)
  | mat("ceramic", color={rcol}, metallic=0.05, roughness=0.65)
"""
        return ("mug_vessel", "glb", script, False)

    elif fam_idx == 4:
        # Family 4: Helical threaded bolts & mechanical fasteners
        r_head = rng.uniform(0.45, 0.90)
        h_head = rng.uniform(0.25, 0.50)
        r0 = r_head * rng.uniform(0.40, 0.52)
        r1 = r0 * rng.uniform(1.18, 1.32)
        pitch = rng.uniform(0.12, 0.24)
        turns = rng.randint(3, 6)
        sides = rng.choice([6, 8, 16])
        script = f"""
head = cyl({fnum(r_head)}, {fnum(h_head)}, segs={sides}, z0=0)
shank = thread({fnum(r0)}, {fnum(r1)}, {fnum(pitch)}, {turns}) | align_z0({fnum(h_head - 0.03)})
bolt = head | add(shank)
  | mat("titanium", color={rcol}, metallic=0.9, roughness=0.25)
"""
        return ("threaded_bolt", "stl", script, False)

    elif fam_idx == 5:
        # Family 5: Lathe-revolved organic/architectural profiles (vases, chess pawns, spindles)
        h = rng.uniform(1.0, 2.4)
        segs = rng.choice([18, 24, 32])
        r1 = rng.uniform(0.25, 0.55)
        r2 = rng.uniform(0.14, 0.45)
        r3 = rng.uniform(0.30, 0.65)
        r4 = rng.uniform(0.12, 0.35)
        r5 = rng.uniform(0.20, 0.45)
        pts = [
            (0.0, 0.0),
            (r1, 0.0),
            (r1 * 0.95, h * 0.12),
            (r2, h * 0.35),
            (r3, h * 0.58),
            (r4, h * 0.80),
            (r5, h * 0.95),
            (0.0, h),
        ]
        pstr = ", ".join(f"({fnum(r)}, {fnum(z)})" for r, z in pts)
        script = f"""
vase = revolve([{pstr}], segs={segs})
  | mat("lathe", color={rcol}, metallic=0.2, roughness=0.5)
"""
        return ("revolved_lathe", "obj", script, False)

    elif fam_idx == 6:
        # Family 6: Multi-section twisted/tapered lofts (organic/aero shapes)
        h = rng.uniform(1.0, 2.5)
        n_sides = rng.choice([5, 6, 8, 10])
        twist = rng.uniform(0.15, 0.9)
        r_bot = rng.uniform(0.35, 0.80)
        r_mid = rng.uniform(0.25, 0.90)
        r_top = rng.uniform(0.20, 0.65)
        ecc = rng.uniform(0.7, 1.35)

        def ring(rad: float, ang0: float) -> str:
            pts = []
            for k in range(n_sides):
                a = ang0 + 2.0 * math.pi * k / n_sides
                pts.append(f"({fnum(rad * math.cos(a))}, {fnum(rad * ecc * math.sin(a))})")
            return "[" + ", ".join(pts) + "]"

        s0 = ring(r_bot, 0.0)
        s1 = ring(r_mid, twist * 0.5)
        s2 = ring(r_top, twist)
        script = f"""
blade = loft([(0.0, {s0}), ({fnum(h*0.5)}, {s1}), ({fnum(h)}, {s2})], segs=24)
  | mat("composite", color={rcol}, metallic=0.35, roughness=0.45)
"""
        return ("twisted_loft", "glb", script, False)

    elif fam_idx == 7:
        # Family 7: Pipe sweeps, hollow pipes & tori (genus >= 1 curved tubes)
        sub = idx % 3
        if sub == 0:
            R = rng.uniform(0.45, 1.1)
            r = R * rng.uniform(0.20, 0.36)
            rot_x = rng.uniform(0, 75)
            script = f"""
ring = torus({fnum(R)}, {fnum(r)})
  | rot({fnum(rot_x)}, 0, 0)
  | mat("brass", color={rcol}, metallic=0.85, roughness=0.28)
"""
        elif sub == 1:
            ro = rng.uniform(0.35, 0.85)
            ri = ro * rng.uniform(0.50, 0.78)
            h = rng.uniform(0.8, 2.2)
            script = f"""
p = pipe({fnum(ro)}, {fnum(ri)}, {fnum(h)})
  | rot({fnum(rng.uniform(0, 60))}, 0, {fnum(rng.uniform(0, 90))})
  | mat("pipe", color={rcol}, metallic=0.6, roughness=0.4)
"""
        else:
            r = rng.uniform(0.08, 0.16)
            x1 = rng.uniform(0.5, 1.2)
            y1 = rng.uniform(0.4, 1.0)
            z1 = rng.uniform(0.6, 1.4)
            script = f"""
rail = tube([(0,0,0), ({fnum(x1)}, 0, 0), ({fnum(x1)}, {fnum(y1)}, {fnum(z1*0.5)}), (0, {fnum(y1)}, {fnum(z1)})], r={fnum(r)})
  | mat("rail", color={rcol}, metallic=0.7, roughness=0.3)
"""
        return ("tubes_and_tori", "obj", script, False)

    elif fam_idx == 8:
        # Family 8: Radial hubs & patterned mechanical assemblies
        n_spokes = rng.randint(3, 6)
        hub_r = rng.uniform(0.35, 0.60)
        h = rng.uniform(0.25, 0.55)
        arm_l = rng.uniform(0.55, 1.1)
        arm_w = rng.uniform(0.14, 0.24)
        hole_r = hub_r * rng.uniform(0.32, 0.48)
        script = f"""
hub = cyl({fnum(hub_r)}, {fnum(h)}, segs=24, z0=0)
spokes = box({fnum(arm_l)}, {fnum(arm_w)}, {fnum(h*0.75)}, at=({fnum(hub_r*0.7 + arm_l*0.45)}, 0, 0), z0={fnum(h*0.125)}) | radial({n_spokes}, r=0, axis=z)
part = hub | add(spokes) | cut(cyl({fnum(hole_r)}, {fnum(h*3.0)}, segs=20))
  | mat("hub", color={rcol}, metallic=0.8, roughness=0.3)
"""
        return ("radial_assembly", "glb", script, False)

    else:
        # Family 9: Defect-injected raw-scan Forma models (holes + floaters + flipped tris + non-manifold fins + 50x scale!)
        kind = idx % 3
        ext = ["obj", "stl", "glb"][idx % 3]
        if kind == 0:
            w, d, h = rng.uniform(1.2, 2.2), rng.uniform(0.8, 1.8), rng.uniform(0.8, 1.8)
            script = f"""
blk = box({fnum(w)}, {fnum(d)}, {fnum(h)}, z0=0)
  | cut(box({fnum(w*0.5)}, {fnum(d*1.5)}, {fnum(h*0.55)}, at=(0, 0, {fnum(h*0.25)})))
  | mat("raw", color={rcol})
"""
        elif kind == 1:
            r = rng.uniform(0.5, 1.0)
            script = f"""
orb = sphere({fnum(r)}) | add(cyl({fnum(r*0.45)}, {fnum(r*2.2)}, segs=20))
  | mat("raw", color={rcol})
"""
        else:
            r = rng.uniform(0.4, 0.8)
            h = rng.uniform(1.0, 2.0)
            script = f"""
cone_part = cone({fnum(r)}, {fnum(r*0.45)}, {fnum(h)}) | add(box({fnum(r*1.5)}, {fnum(r*0.5)}, {fnum(h*0.35)}))
  | mat("raw", color={rcol})
"""
        return ("corrupted_scan_forma", ext, script, True)


def inject_raw_scan_defects(mesh_path: Path, ext: str, seed: int) -> Path:
    """Corrupt a clean Forma mesh with real-world scan/GenAI defects (holes, floaters,
    flipped normals, non-manifold fins, duplicate faces, 50x scale & shift)."""
    rng = random.Random(seed ^ 0xBAD5CA1)
    loaded = trimesh.load(str(mesh_path), force="mesh")
    verts = np.asarray(loaded.vertices, dtype=np.float64).copy()
    faces = np.asarray(loaded.faces, dtype=np.int64).copy()

    # 1. Scale 50x and translate off origin
    verts = (verts + np.array([1.7, -0.9, 0.6])) * 50.0

    # 2. Punch 2-4 single-triangle holes (well-separated so ear-clipping/hole-fill can close cleanly)
    n_f = len(faces)
    if n_f > 24:
        n_holes = rng.randint(2, 4)
        drop = set()
        step = max(4, n_f // (n_holes + 1))
        for k in range(n_holes):
            drop.add((k * step + 2) % n_f)
        faces = np.array([f for i, f in enumerate(faces) if i not in drop], dtype=np.int64)

    # 3. Flip 20% of triangle windings
    for i in range(len(faces)):
        if rng.random() < 0.20:
            faces[i] = [faces[i][0], faces[i][2], faces[i][1]]

    # 4. Inject 1-2 non-manifold fin triangles + 1 duplicate reversed face
    extra_verts = []
    extra_faces = []
    if len(faces) > 6:
        t0 = faces[0]
        extra_faces.append([int(t0[0]), int(t0[2]), int(t0[1])])  # duplicate reversed
        fin_idx = len(verts) + len(extra_verts)
        extra_verts.append(verts[t0[0]] + np.array([12.0, 9.0, 15.0]))
        extra_faces.append([int(t0[0]), int(t0[1]), fin_idx])  # dangling non-manifold fin

    # 5. Add 3 stray floating debris tetrahedra outside the mesh
    bb_max = verts.max(axis=0)
    for k in range(3):
        c = bb_max + np.array([25.0 + k * 8.0, -15.0 + k * 6.0, 10.0])
        b = len(verts) + len(extra_verts)
        extra_verts.extend([c + [0, 0, 2.0], c + [2.0, 0, -2.0], c + [-2.0, 2.0, -2.0], c + [-2.0, -2.0, -2.0]])
        extra_faces.extend([[b, b + 1, b + 2], [b, b + 2, b + 3], [b, b + 3, b + 1], [b + 1, b + 3, b + 2]])

    if extra_verts:
        verts = np.vstack([verts, np.array(extra_verts, dtype=np.float64)])
    if extra_faces:
        faces = np.vstack([faces, np.array(extra_faces, dtype=np.int64)])

    out_path = mesh_path.with_name(f"corrupt_{seed}.{ext}")
    corrupt_m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    corrupt_m.export(str(out_path))
    return out_path


def run_single_model(idx: int, do_bake_every: int = 10) -> Dict[str, Any]:
    family, ext, forma_script, inject_defects = gen_forma_script(idx)
    target_h = 1.5
    max_tris = 480
    max_hulls = 8
    do_bake = (idx % do_bake_every == 0)

    with tempfile.TemporaryDirectory(prefix=f"hy_f{idx}_") as td:
        td_p = Path(td)
        f_script_p = td_p / "model.forma"
        raw_mesh_p = td_p / f"raw.{ext}"
        out_glb_p = td_p / "ready.glb"
        h_script_p = td_p / "cond.hull"
        f_script_p.write_text(forma_script, encoding="utf-8")

        # Stage 1: Generate model with Forma
        t0 = time.perf_counter()
        fp = subprocess.run(
            [str(FORMA_BIN), "eval", "--strict", "--out", str(raw_mesh_p), str(f_script_p)],
            text=True,
            capture_output=True,
            timeout=15,
        )
        forma_ms = (time.perf_counter() - t0) * 1000.0
        if fp.returncode != 0 or not raw_mesh_p.exists():
            return {
                "idx": idx,
                "family": family,
                "ext": ext,
                "stage": "forma",
                "passed": False,
                "forma_ms": round(forma_ms, 2),
                "error": (fp.stdout + fp.stderr).strip()[:300],
            }

        input_mesh_p = raw_mesh_p
        if inject_defects:
            try:
                input_mesh_p = inject_raw_scan_defects(raw_mesh_p, ext, idx)
            except Exception as e:
                return {
                    "idx": idx,
                    "family": family,
                    "ext": ext,
                    "stage": "corrupt",
                    "passed": False,
                    "forma_ms": round(forma_ms, 2),
                    "error": f"defect injection failed: {e}",
                }

        # Stage 2: Condition with Hullyeah v0.3 (--strict)
        bake_stage = '  | bake_maps(res=128, samples=8, ao="sdf")\n' if do_bake else ""
        h_script = (
            f'asset = load("{input_mesh_p}")\n'
            f"  | weld(eps=1e-4)\n"
            f"  | repair_non_manifold()\n"
            f"  | keep_largest(1)\n"
            f"  | fix_normals()\n"
            f"  | fill_holes(max_edges=96)\n"
            f"  | normalize(height={target_h}, center=true, ground=true)\n"
            f"  | decimate(tris={max_tris})\n"
            f"  | lod(0.5)\n"
            f"  | uv_pack(angle=45, margin=0.01)\n"
            f"{bake_stage}"
            f"  | decompose(max_hulls={max_hulls}, concavity=0.08, max_verts=32)\n"
            f"assert watertight\n"
            f"assert grounded\n"
            f"assert components == 1\n"
            f"assert tris <= {max_tris + 20}\n"
            f"assert hulls <= {max_hulls}\n"
            f"assert uv_coverage >= 0.15\n"
        )
        h_script_p.write_text(h_script, encoding="utf-8")

        t1 = time.perf_counter()
        hp = subprocess.run(
            [str(HULLYEAH_BIN), "eval", "--strict", "--out", str(out_glb_p), str(h_script_p)],
            text=True,
            capture_output=True,
            timeout=25,
        )
        hy_ms = (time.perf_counter() - t1) * 1000.0
        if hp.returncode != 0 or not out_glb_p.exists():
            return {
                "idx": idx,
                "family": family,
                "ext": ext,
                "stage": "hullyeah",
                "passed": False,
                "forma_ms": round(forma_ms, 2),
                "hy_ms": round(hy_ms, 2),
                "error": (hp.stdout + hp.stderr).strip()[:360],
            }

        # Stage 3: Independent external `trimesh` oracle verification
        try:
            loaded = trimesh.load(str(out_glb_p))
            geoms = {"mesh": loaded} if isinstance(loaded, trimesh.Trimesh) else dict(loaded.geometry)
            hulls = {k: g for k, g in geoms.items() if "ucx" in k.lower()}
            lods = {k: g for k, g in geoms.items() if "_lod" in k.lower()}
            visuals = {k: g for k, g in geoms.items() if k not in hulls and k not in lods}
            if not visuals:
                raise ValueError("no visual mesh in exported GLB")
            _, vis = max(visuals.items(), key=lambda kv: len(kv[1].faces))
            vis_topo = trimesh.Trimesh(vertices=vis.vertices, faces=vis.faces, process=True)

            errs = []
            if not vis_topo.is_watertight:
                errs.append("oracle: visual not watertight")
            comps = len(vis_topo.split(only_watertight=False))
            if comps != 1:
                errs.append(f"oracle: components={comps}")
            b = vis_topo.bounds
            h_meas = float(b[1][1] - b[0][1])
            min_y = float(b[0][1])
            if abs(h_meas - target_h) > 0.08:
                errs.append(f"oracle: height={h_meas:.3f} != {target_h}")
            if abs(min_y) > 0.04:
                errs.append(f"oracle: min_y={min_y:.3f} != 0")
            if len(vis.faces) > max_tris + 20:
                errs.append(f"oracle: tris={len(vis.faces)} > {max_tris + 20}")

            # Verify UVs
            uv = getattr(vis.visual, "uv", None)
            if uv is None or len(uv) == 0:
                errs.append("oracle: missing UVs")
                uv_area = 0.0
            else:
                uv = np.asarray(uv, dtype=np.float64)
                in_unit = float(np.mean((uv[:, 0] >= -0.02) & (uv[:, 0] <= 1.02) & (uv[:, 1] >= -0.02) & (uv[:, 1] <= 1.02)))
                p0, p1, p2 = uv[vis.faces[:, 0]], uv[vis.faces[:, 1]], uv[vis.faces[:, 2]]
                uv_area = float(0.5 * np.sum(np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))))
                if in_unit < 0.95 or uv_area < 0.14:
                    errs.append(f"oracle: bad UVs in_unit={in_unit:.2f} area={uv_area:.3f}")

            # Verify LOD1 exported
            if not lods:
                errs.append("oracle: missing LOD1")

            # Verify every UCX_* convex hull
            if not (1 <= len(hulls) <= max_hulls):
                errs.append(f"oracle: hull_count={len(hulls)}")
            total_hv = 0.0
            for hk, hg in hulls.items():
                hg2 = trimesh.Trimesh(vertices=hg.vertices, faces=hg.faces, process=True)
                if not hg2.is_watertight:
                    errs.append(f"oracle: {hk} not watertight")
                    break
                if not hg2.is_convex:
                    errs.append(f"oracle: {hk} not convex")
                    break
                if len(hg2.vertices) > 34:
                    errs.append(f"oracle: {hk} verts={len(hg2.vertices)} > 32")
                    break
                total_hv += abs(float(hg2.volume))
            mesh_v = abs(float(vis_topo.volume))
            concavity = max(0.0, (total_hv - mesh_v) / max(total_hv, 1e-9))

            return {
                "idx": idx,
                "family": family,
                "ext": ext,
                "baked": do_bake,
                "stage": "ok" if not errs else "oracle",
                "passed": len(errs) == 0,
                "forma_ms": round(forma_ms, 2),
                "hy_ms": round(hy_ms, 2),
                "tris": int(len(vis.faces)),
                "uv_area": round(uv_area, 3),
                "hulls": len(hulls),
                "concavity": round(concavity, 4),
                "glb_bytes": out_glb_p.stat().st_size,
                "error": "; ".join(errs),
            }
        except Exception as e:
            return {
                "idx": idx,
                "family": family,
                "ext": ext,
                "stage": "oracle",
                "passed": False,
                "forma_ms": round(forma_ms, 2),
                "hy_ms": round(hy_ms, 2),
                "error": f"oracle exception: {e}",
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--count", type=int, default=1000)
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    ap.add_argument("--bake-every", type=int, default=10)
    ap.add_argument("--out-json", type=str, default=str(REPO_ROOT / "bench/forma_1000_results.json"))
    args = ap.parse_args()

    assert FORMA_BIN.exists(), f"Forma binary not found: {FORMA_BIN}"
    assert HULLYEAH_BIN.exists(), f"Hullyeah binary not found: {HULLYEAH_BIN}"

    t_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_single_model, i, args.bake_every) for i in range(args.count)]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
            done += 1
            if done % 200 == 0 or done == args.count:
                ok_so_far = sum(1 for r in results if r["passed"])
                print(f"[{done}/{args.count}] pass={ok_so_far}/{done} ({100.0*ok_so_far/done:.1f}%) elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    results.sort(key=lambda r: r["idx"])
    total_wall_s = time.perf_counter() - t_start

    passed = [r for r in results if r["passed"]]
    failed = [r for r in results if not r["passed"]]
    by_stage = Counter(r["stage"] for r in results)

    fam_stats = {}
    by_fam = defaultdict(list)
    for r in results:
        by_fam[r["family"]].append(r)
    for fam, rows in sorted(by_fam.items()):
        p_rows = [r for r in rows if r["passed"]]
        fam_stats[fam] = {
            "total": len(rows),
            "passed": len(p_rows),
            "pass_rate": round(len(p_rows) / len(rows), 4),
            "hy_ms_median": round(statistics.median([r["hy_ms"] for r in p_rows]), 2) if p_rows else None,
            "uv_area_mean": round(statistics.mean([r["uv_area"] for r in p_rows]), 3) if p_rows else None,
            "concavity_mean": round(statistics.mean([r["concavity"] for r in p_rows]), 4) if p_rows else None,
            "hulls_mean": round(statistics.mean([r["hulls"] for r in p_rows]), 2) if p_rows else None,
        }

    hy_times = [r["hy_ms"] for r in passed]
    forma_times = [r["forma_ms"] for r in passed]
    summary = {
        "count": args.count,
        "passed": len(passed),
        "failed": len(failed),
        "pass_rate_pct": round(100.0 * len(passed) / args.count, 2),
        "total_wall_s": round(total_wall_s, 2),
        "by_stage": dict(by_stage),
        "forma_ms_median": round(statistics.median(forma_times), 2) if forma_times else None,
        "hullyeah_ms_median": round(statistics.median(hy_times), 2) if hy_times else None,
        "hullyeah_ms_p95": round(sorted(hy_times)[int(0.95 * len(hy_times))], 2) if hy_times else None,
        "uv_coverage_mean": round(statistics.mean([r["uv_area"] for r in passed]), 3) if passed else None,
        "concavity_mean": round(statistics.mean([r["concavity"] for r in passed]), 4) if passed else None,
        "by_family": fam_stats,
        "sample_failures": failed[:25],
    }

    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 1,000-MODEL FORMA -> HULLYEAH SUMMARY ===")
    print(json.dumps(summary, indent=2))
    sys.exit(0 if len(failed) == 0 else 1)


if __name__ == "__main__":
    main()
