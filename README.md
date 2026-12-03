# Hullyeah (`hullyeah-3d`)

**A 458 KB native (241 KB WASM, 115.9 KB npm tarball) pure-Rust, zero-dependency headless 3D scan & GenAI mesh conditioner, QEM decimator, UV atlas packer, LOD generator, and convex collision hull decomposition engine built for AI agents — CLI, MCP server, and npm/WASM.**

Hullyeah replaces the ~1 GB **Blender + PyMeshLab + xatlas + CoACD** conditioning stack with a single zero-dependency Rust/WASM binary that turns messy Tripo / Meshy / Rodin / photogrammetry `.glb`, `.obj`, and `.stl` meshes into watertight, grounded, decimated, UV-packed, multi-hull collision-ready game assets in milliseconds.

---

## Measured Head-to-Head (`macOS arm64`)

| Metric | Incumbent (`Blender.app` / Python `trimesh` + `xatlas`) | **`hullyeah` v0.1 (`--strict`)** | Delta |
|---|---:|---:|---:|
| **Binary / Install Footprint** | **953 MB** (`Blender.app`) | **458 KB** CLI · **442 KB** MCP · **242 KB** WASM (`116 KB` `.tgz`) | **~2,130× smaller** |
| **External Rust Crate Deps** | Python + C++ wheels / Qt / OpenGL | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Cold Run Latency (Repair + UV + Hull + Export)** | **1,550 ms** (`trimesh` + `xatlas`, *no QEM, 1 hull*) | **20 ms** wall (`14.3 ms` inner, *+ QEM + LODs + multi-hull + `.glb`/`.usda`/`.tscn`*) | **~77× faster** |
| **Peak Memory RSS** | **99.4 MB** | **4.58 MB** (`statue`) · **4.89 MB** (`arch`) | **~21.7× less RAM** |
| **MCP Tool Schema Budget** | — | **490 `o200k` tokens** (native) · **407** (WASM) | Strictly `< 800` |
| **External Oracle (`trimesh`)** | — | **100%** of `UCX_*` hulls verified `WT=True, is_convex=True, V<=32` | Verified |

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
    | decimate(tris=400)
    | uv_pack(angle=45, margin=0.01)
    | decompose(max_hulls=6, concavity=0.05, max_verts=32)

  assert watertight
  assert grounded
  assert components == 1
  assert tris <= 420
  assert hulls <= 6
  assert concavity <= 0.15
  assert uv_coverage >= 0.25
`;

const diag = await evalPipe(pipeline, { strict: true });
const glbBytes  = await exportAsset(pipeline, "glb");   // glTF 2.0 + UVs + UCX_* hulls
const usdaBytes = await exportAsset(pipeline, "usda");  // OpenUSD + UsdPhysics.CollisionAPI
const tscnBytes = await exportAsset(pipeline, "tscn");  // Godot 4 StaticBody3D + ConvexPolygonShape3D
const pngBytes  = await exportAsset(pipeline, "png");   // Zero-GPU 4-view (Mesh | Hulls | Front | UV)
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
