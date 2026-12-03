# Phase 1: Architecture Audit (`hullyeah` vs. Blender + `trimesh` + `xatlas` + CoACD)

> Measured locally on macOS arm64. Zero invented metrics, zero external Rust crate dependencies (`std` only).

---

## 1. The Incumbent GenAI / 3D Scan Conditioning Stack

Raw meshes from Tripo, Meshy, Rodin, Hunyuan3D, and photogrammetry scanners arrive un-game-ready: open holes, floating debris shards, inconsistent/inverted triangle windings, non-meter raw scale floating off-origin, 50k–200k raw triangles, missing/overlapping UVs, and zero convex collision hulls.

Today, automating conditioning for game engines (Unreal, Godot, Unity, Three.js) requires gluing together multiple heavy binaries & C++/Python runtimes:
- **`Blender.app`:** `953 MB` local install (full GUI/Python/OpenGL/Cycles stack; multi-second cold startup; brittle `bpy.ops` context assumptions).
- **Python `trimesh` + `xatlas` (+ `PyMeshLab` + `CoACD`):** Requires a Python runtime + native C++ wheels; **1,550 ms** cold wall-clock and **99.4 MB** peak RSS even for a single 412-triangle mesh *without* QEM decimation or multi-hull convex decomposition.
- **No transactional contracts:** None of these tools enforce strict game-ready invariants (`watertight`, `grounded`, `tris <= N`, `hulls <= K`, `concavity <= R`, `uv_coverage >= R`) with atomic rollback and compact LLM diagnostics.

---

## 2. Measured Head-to-Head (macOS arm64)

Workload: Raw messy GenAI statue (`noise=0.006`, `4` open holes, `5` stray floating debris shards, `20%` flipped triangle normals, `100×` raw cm scale shifted off-origin) → weld, prune floaters, fix normals, fill holes, normalize/ground to `1.8m`, QEM decimate to `350` tris + `LOD1`/`LOD2`, UV atlas unwrap & pack, CoACD-style multi-hull convex collision decomposition, and export `.glb` + `.usda` + `.tscn`.

| Metric | Incumbent (`Blender.app` / Python `trimesh` + `xatlas`) | **`hullyeah` v0.1 (`--strict`)** | Delta |
|---|---:|---:|---:|
| **Disk / Binary Footprint** | **953 MB** (`Blender.app`) | **458 KB** CLI · **442 KB** MCP · **241 KB** WASM (`115.9 KB` `.tgz`) | **~2,130× smaller** |
| **External Rust Crate Deps** | Python + C++ wheels / Qt / OpenGL | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Wall-Clock Cold Run** | **1,550 ms** (`trimesh` + `xatlas`, *no QEM decimate, 1 hull*) | **20 ms** wall (`14.3 ms` inner; *full QEM + LODs + multi-hull + 3 exports*) | **~77× faster** |
| **Peak Memory RSS** | **99.4 MB** (`104.2 MB` bytes) | **4.58 MB** (`statue`) · **4.89 MB** (`arch`) | **~21.7× less RAM** |
| **Concave Arch Convex Decomposition** | Single hull wraps empty doorway (`>45%` excess vol) | **5 hulls** (`UCX_arch_01..05`), **4.2% concavity**, `62.5 ms` | Hollow doorway preserved |
| **External Oracle (`trimesh`)** | — | **100%** of exported `UCX_*` collision hulls verified `WT=True, is_convex=True, V<=32` | Verified |
| **MCP Tool Schema Budget** | — | **490 `o200k` tokens** (native) · **407** (WASM) | Strictly `< 800` |

---

## 3. Core Kernel Architecture (`hullyeah-core`)

1. **`repair.rs`:** Spatial-hash vertex welding, duplicate/degenerate triangle stripping, connected-component floater pruning, dual-graph BFS consistent winding + signed-volume outward flip, boundary-loop hole triangulation, grounding/normalization, and **Garland-Heckbert Quadric Error Metric (QEM)** manifold-preserving edge-collapse decimation (`4×4` symmetric quadrics + link-condition + normal-flip rejection).
2. **`uv.rs`:** Dihedral-angle chart segmentation + orthonormal tangent-frame projection + deterministic Next-Fit Decreasing Height 2D shelf-packing into `[0, 1]^2` with configurable gutter margin and `0` overlapping charts.
3. **`hull.rs`:** Exact 3D incremental Quickhull (strictly convex, capped at `max_verts`, default `32` for PhysX/Godot/UE `UCX_`) + **CoACD/V-HACD-style greedy concavity-minimizing plane splitting** with exact triangle-plane clipping.
4. **`io.rs`:** Pure-Rust `.glb` (glTF 2.0 binary), `.obj`, and `.stl` (binary & ASCII) readers; `.glb` (with `UCX_*` collision hulls + UVs), `.obj`, `.stl`, OpenUSD `.usda` (`UsdPhysics.CollisionAPI`), Godot 4 `.tscn` (`ConvexPolygonShape3D`), SVG UV/telemetry sheet, and zero-GPU 4-view studio PNG (`Mesh | Collision Hulls | Front | UV Atlas`) exporters.
