# Using Hullyeah with AI Agents

Hullyeah (`hullyeah-3d`) is a pure-Rust/WASM zero-dependency headless 3D scan & GenAI mesh conditioner, repair, Garland-Heckbert QEM decimation, UV atlas packer, LOD generator, and CoACD-style convex collision hull decomposition engine built for AI agents.

## 1. Connect via MCP (`hullyeah-3d-mcp`)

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

### Exposed Tools (strictly `< 600` `o200k` tokens total)
| Tool | Purpose |
|---|---|
| `eval` | Execute transactional `Hullyeah-Pipe` v0.2 mesh conditioning code (`remesh`, `decimate`, `uv_pack`, `bake_maps`, `decompose`; `strict: true` auto-rolls back failed contracts, standalone or piped `\| assert(...)`). |
| `inspect` | Inspect mesh topology (`WT`, `B`, `NM`, `WC`, `C`, volume, bbox, UV coverage/`texel_cv`, baked maps, collision hulls) without mutating state. |
| `tx` | O(1) copy-on-write state control: `checkpoint`, `rollback`, `undo`, `reset`. |
| `export` | Export conditioned asset to `.glb` (with embedded baked Normal/AO PBR + `TANGENT` + `UCX_*` collision hulls), `.obj`, `.stl`, OpenUSD `.usda`, Godot 4 `.tscn`, UV `.svg`, 4-view `.png`, or standalone baked `normal`/`ao` PNGs. |

## 2. Shell CLI

```bash
hullyeah inspect raw_tripo_asset.glb
hullyeah eval --strict --out ready.glb --usda ready.usda --tscn ready.tscn --render preview.png <<'EOF'
asset = load("raw_tripo_asset.glb")
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=1500)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | decompose(max_hulls=8, concavity=0.08, max_verts=32)

assert watertight
assert grounded
assert components == 1
assert tris <= 1600
assert hulls <= 8
assert uv_coverage >= 0.30
EOF
```
