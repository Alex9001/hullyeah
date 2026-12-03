# Hullyeah (`hullyeah-3d`)

**A 540 KB native (~300 KB `wasm-opt` WASM) pure-Rust, zero-dependency headless 3D scan & GenAI mesh conditioner, isotropic remesher, QEM decimator, OBB+MaxRects UV atlas packer, Fast-SDF-AO + Normal Map PBR baker, LOD generator, and CoACD-style convex collision hull engine built for AI agents — CLI, MCP server, and npm/WASM.**

Hullyeah replaces the ~1 GB **Blender + PyMeshLab + xatlas + CoACD + xNormal** conditioning stack with a single zero-dependency Rust/WASM binary that turns messy Tripo / Meshy / Rodin / photogrammetry `.glb`, `.obj`, and `.stl` meshes into watertight, grounded, remeshed/decimated, tightly UV-packed, normal+AO-baked, multi-hull collision-ready game assets in milliseconds.

---

## Measured Head-to-Head (`macOS arm64`)

| Metric | Incumbent (`Blender.app` / Python `trimesh` + `xatlas`) | **`hullyeah` v0.2 (`--strict`)** | Delta |
|---|---:|---:|---:|
| **Binary / Install Footprint** | **953 MB** (`Blender.app`) | **540 KB** CLI · **523 KB** MCP · **~300 KB** WASM (`wasm-opt -Oz`) | **~1,800× smaller** |
| **External Rust Crate Deps** | Python + C++ wheels / Qt / OpenGL | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Cold Run Latency (Repair + UV + Hull + Export)** | **1,550 ms** (`trimesh` + `xatlas`, *no QEM, 1 hull*) | **20 ms** wall (`3.5–14 ms` inner, *+ QEM + LODs + multi-hull*) | **~77× faster** |
| **Peak Memory RSS** | **99.4 MB** | **4.58 MB** (`statue`) · **4.89 MB** (`arch`) | **~21.7× less RAM** |
| **MCP Tool Schema Budget** | — | **562 `o200k` tokens** (native) · **478** (WASM) | Strictly `< 800` |
| **UV Atlas Coverage (`v0.2` OBB + MaxRects BSSF)** | 61.7%–70.6% (C++ `xatlas`) | **58.1%** (`statue`, `texel_cv=0.04`) · **69.3%** (`arch`, `texel_cv=0.00`) | **+12–17 pp** vs v0.1 |
| **CPU Normal + AO Bake (`Fast-SDF-AO` Hybrid)** | 141–549 ms (`Ray16`) · 479–1,720 ms (`Ray64`) | **41.4 ms** (`256²`) · **143.9 ms** (`512²`), `MAE=0.0121` vs `Ray64` | **3.4×–3.8×** vs `Ray16`, **11.6×–12.0×** vs `Ray64` |
| **External Oracle (`trimesh`)** | — | **100%** of `UCX_*` hulls verified `WT=True, is_convex=True, V<=32` + embedded glTF `normalTexture`/`occlusionTexture`/`TANGENT` | Verified |

### Phase-2 Blind LLM Ablation (`Hullyeah-Pipe` vs. Python `trimesh + xatlas + numpy + scipy`)

Across **24 blind trials** (`flash_lite`, `flash`, `pro` × 4 tasks `M1`–`M4` × 2 conditions), graded symmetrically by an external `trimesh` oracle on exported Y-up `.glb` files:

| Metric | Python (`trimesh` + `xatlas`) | **`Hullyeah-Pipe`** | Delta |
|---|---:|---:|---:|
| **Overall `Pass@1`** | 5/12 (41.7%) | **10/12 (83.3%)** · **11/12 (91.7%)** *(post `\| assert(...)` fix)* | **+41.7 pp → +50.0 pp** |
| **Overall `Pass@3`** | 10/12 (83.3%) | **12/12 (100.0%)** *(100% by Turn 2)* | **+16.7 pp** |
| **`flash` + `pro` `Pass@1`** | 4/8 (50.0%) | **8/8 (100.0%)** | **2.0× Pass@1** |
| **Mean Turn-1 Code Tokens (`o200k`)** | 6,228.5 | **141.2** | **44.1× fewer tokens** |
| **Mean Cumulative Tokens** | 12,443.6 | **162.0** | **76.8× fewer tokens** |
| **Mean Passing Latency** | 5,129.3 ms *(med 1,616.6 ms)* | **28.7 ms** *(med 26.6 ms)* | **178.7× faster mean** |

Full audits: [`docs/PHASE1_ARCHITECTURE_AUDIT.md`](docs/PHASE1_ARCHITECTURE_AUDIT.md) · [`docs/PHASE2_LANGUAGE_ABLATION.md`](docs/PHASE2_LANGUAGE_ABLATION.md) · Reproducible harness: [`bench/eval_ablation.py`](bench/eval_ablation.py).

---

## Zero-Install Quickstart (`npx hullyeah-3d`)

### Connect via MCP (`hullyeah-3d-mcp`)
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

### Run via CLI
```bash
# Inspect any raw .glb, .obj, or .stl mesh
hullyeah inspect raw_scan.glb

# Condition, verify strict game-ready contracts, and export for Unreal / Godot / Three.js
hullyeah eval --strict \
  --out asset_ready.glb \
  --usda asset_ready.usda \
  --tscn asset_ready.tscn \
  --draw uv_sheet.svg \
  --render preview_4view.png \
  examples/concave_arch.hull
```

### Embed in Node.js / Browsers / Edge Workers (`hullyeah-3d`)
```js
import { evalPipe, exportAsset } from "hullyeah-3d";

const pipeline = `
  arch = scan_fixture("arch", subdiv=5, noise=0.004, holes=2, floaters=3, flip=0.15)
    | weld(eps=1e-4)
    | keep_largest(1)
    | fix_normals()
    | fill_holes(max_edges=64)
    | normalize(height=2.3, center=true, ground=true)
    | remesh(tris=500, iters=2)
    | decimate(tris=400)
    | uv_pack(angle=45, margin=0.01)
    | bake_maps(res=256, samples=16, ao="sdf")
    | decompose(max_hulls=6, concavity=0.05, max_verts=32)

  assert watertight
  assert grounded
  assert components == 1
  assert tris <= 420
  assert hulls <= 6
  assert concavity <= 0.15
  assert uv_coverage >= 0.45
  assert texel_cv <= 0.25
`;

const diag = await evalPipe(pipeline, { strict: true });
const glbBytes    = await exportAsset(pipeline, "glb");        // glTF 2.0 + embedded Normal/AO PBR + TANGENT + UCX_* hulls
const normalBytes = await exportAsset(pipeline, "normal_png"); // Baked tangent-space Normal Map PNG
const aoBytes     = await exportAsset(pipeline, "ao_png");     // Baked Fast-SDF-AO Map PNG
const usdaBytes   = await exportAsset(pipeline, "usda");       // OpenUSD + UsdPhysics.CollisionAPI
const tscnBytes   = await exportAsset(pipeline, "tscn");       // Godot 4 StaticBody3D + ConvexPolygonShape3D
const pngBytes    = await exportAsset(pipeline, "png");        // Zero-GPU 4-view (Mesh | Hulls | Front | UV)
```

---

## Build From Source

```bash
cargo test
cargo build --release
npm run build:wasm
npm test
```

## License

Dual-licensed under [MIT or Apache-2.0](LICENSE).
