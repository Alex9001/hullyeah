#!/usr/bin/env python3
"""Benchmark task suite for Hullyeah Phase-2 LLM Language Ablation (M1-M4)."""
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"

TASKS = [
    {
        "id": "M1_repair_ground_rock",
        "fixture": "m1_rock.obj",
        "prompt": (
            "Condition the raw noisy 3D scan at INPUT_OBJ (`m1_rock.obj`, Z-up, raw ~100x cm scale, "
            "contains open holes, 4 floating debris shards, and 25% flipped triangle normals) into a "
            "game-ready Y-up glTF 2.0 binary file at OUTPUT_GLB:\n"
            "1. Weld coincident vertices, remove floating debris (keep largest 1 component), fix triangle winding outward, and fill all holes so the mesh is strictly watertight.\n"
            "2. Normalize scale so total height = 1.5m, center horizontally on origin, and ground the bottom flush on the floor (z=0 in Z-up -> y=0 in Y-up glTF).\n"
            "Verify watertightness, single component, and grounded height=1.5m."
        ),
        "target_height": 1.5,
        "max_tris": None,
        "require_uv": False,
        "min_uv_area": 0.0,
        "require_hulls": False,
        "min_hulls": 0,
        "max_hulls": 0,
        "max_concavity": 1.0,
    },
    {
        "id": "M2_statue_decimate_uv",
        "fixture": "m2_statue.obj",
        "prompt": (
            "Condition the raw GenAI statue scan at INPUT_OBJ (`m2_statue.obj`, Z-up, raw ~100x cm scale, "
            "open holes, 5 floating debris shards, 20% flipped normals) into a game-ready Y-up `.glb` at OUTPUT_GLB:\n"
            "1. Weld, keep largest 1 component, fix outward normals, fill all holes -> strictly watertight.\n"
            "2. Normalize to height = 1.8m, center horizontally, ground bottom on floor.\n"
            "3. Decimate to <= 360 triangles while preserving watertightness.\n"
            "4. Generate clean packed UVs in [0, 1]^2 (UV coverage >= 0.20, non-overlapping charts)."
        ),
        "target_height": 1.8,
        "max_tris": 380,
        "require_uv": True,
        "min_uv_area": 0.18,
        "require_hulls": False,
        "min_hulls": 0,
        "max_hulls": 0,
        "max_concavity": 1.0,
    },
    {
        "id": "M3_concave_arch_collision",
        "fixture": "m3_arch.obj",
        "prompt": (
            "Condition the raw concave stone arch scan at INPUT_OBJ (`m3_arch.obj`, Z-up, holes, "
            "3 floating debris shards, 15% flipped normals) into a game-ready Y-up `.glb` at OUTPUT_GLB:\n"
            "1. Weld, keep largest 1 component, fix outward normals, fill all holes -> strictly watertight.\n"
            "2. Normalize to height = 2.3m, center horizontally, ground bottom on floor.\n"
            "3. Decimate to <= 420 triangles while preserving watertightness, and pack UVs in [0, 1]^2 (coverage >= 0.25).\n"
            "4. Decompose into 2 to 6 strictly convex collision hulls embedded as separate meshes named `UCX_*` in OUTPUT_GLB "
            "(each hull <= 32 vertices, watertight & convex), keeping the arch doorway hollow so combined hull concavity "
            "`(sum(hull_vol) - mesh_vol) / sum(hull_vol) <= 0.15`."
        ),
        "target_height": 2.3,
        "max_tris": 440,
        "require_uv": True,
        "min_uv_area": 0.22,
        "require_hulls": True,
        "min_hulls": 2,
        "max_hulls": 6,
        "max_concavity": 0.15,
    },
    {
        "id": "M4_full_game_ready_pipeline",
        "fixture": "m4_statue_hard.obj",
        "prompt": (
            "Condition the raw GenAI statue at INPUT_OBJ (`m4_statue_hard.obj`, Z-up, 50x scale, 6 holes, "
            "6 floating debris shards, 30% flipped normals) into a full game-ready Y-up `.glb` at OUTPUT_GLB:\n"
            "1. Weld, keep largest 1 component, fix outward normals, fill all holes -> strictly watertight.\n"
            "2. Normalize to height = 2.0m, center horizontally, ground bottom on floor.\n"
            "3. Decimate to <= 320 triangles while staying watertight, and pack UVs in [0, 1]^2 (coverage >= 0.20).\n"
            "4. Decompose into 2 to 6 strictly convex `UCX_*` collision hulls embedded in OUTPUT_GLB "
            "(each hull <= 32 vertices, watertight & convex, combined concavity <= 0.12)."
        ),
        "target_height": 2.0,
        "max_tris": 340,
        "require_uv": True,
        "min_uv_area": 0.18,
        "require_hulls": True,
        "min_hulls": 2,
        "max_hulls": 6,
        "max_concavity": 0.12,
    },
]


def fixture_path(task: dict) -> Path:
    return FIXTURES_DIR / task["fixture"]
