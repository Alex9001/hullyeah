---
name: hullyeah
description: Condition, repair, decimate, UV-pack, generate LODs, and compute convex collision hulls for raw 3D scan / GenAI meshes (.glb, .obj, .stl) in milliseconds using Hullyeah (`hullyeah-3d`, pure-Rust/WASM). Use whenever a task involves turning messy Tripo/Meshy/Rodin/photogrammetry meshes into watertight, grounded, game-engine-ready assets for Unreal, Godot, Unity, or Three.js.
---

# Hullyeah (`hullyeah-3d`) — Headless 3D Mesh Conditioner & Convex Hull Engine

Zero-dependency pure-Rust/WASM headless mesh pipeline (`eval`, `inspect`, `tx`, `export`).

## MCP Setup (Zero-Install)
```json
{
  "mcpServers": {
    "hullyeah": {
      "command": "npx",
      "args": ["-y", "-p", "hullyeah-3d", "hullyeah-3d-mcp"]
    }
  }
}
```

## `Hullyeah-Pipe` v0.3 Quick Reference (Z-up meters; Y-up auto-converted on `.glb`/`.tscn`)
- **Sources:** `load("mesh.glb" | ".obj" | ".stl")` (preserves glTF node transforms, UVs, colors & PNG albedo) · `scan_fixture("statue"|"arch"|"chair"|"rock"|"crate", subdiv=, noise=, holes=, floaters=, flip=, scale=)`
- **Repair & Orient:** `| weld(eps=1e-4)` · `| repair_non_manifold()` · `| keep_largest(1)` · `| prune_small(min_ratio=0.01)` · `| fix_normals()` · `| fill_holes(max_edges=64)` · `| rotate(x=, y=, z=)` · `| reorient(up="y")` · `| normalize(height=1.8, center=true, ground=true)`
- **Optimize & Bake:** `| remesh(tris=800, iters=3)` (crease-preserving Botsch-Kobbelt) · `| decimate(tris=1000)` (Garland-Heckbert QEM) · `| lod(0.5, 0.25)` (exported in `.glb`/`.usda`) · `| uv_pack(angle=45, margin=0.01)` (ARAP-relaxed OBB + MaxRects BSSF) · `| bake_maps(res=256, samples=16, ao="sdf")` (high→low tangent Normal + Fast-SDF-AO + Albedo transfer embedded in `.glb`)
- **Collision:** `| decompose(max_hulls=8, concavity=0.08, max_verts=32)` (PCA + axis CoACD-style recursive convex hull decomposition)
- **Strict Contracts (standalone or piped `| assert(...)`):** `assert watertight`, `assert grounded`, `assert components == 1`, `assert tris <= N`, `assert hulls <= K`, `assert concavity <= R`, `assert uv_coverage >= R`, `assert texel_cv <= R`, `assert mean_ao >= R`
