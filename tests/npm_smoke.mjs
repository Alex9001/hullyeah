import assert from "node:assert/strict";
import { evalPipe, exportAsset, getHullyeah } from "../lib/index.mjs";

const script = `
statue = scan_fixture("statue", subdiv=6, noise=0.006, holes=4, floaters=5, flip=0.2, scale=100)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | bake_maps(res=128, samples=16, ao="sdf")
  | decompose(max_hulls=6, concavity=0.10, max_verts=32)

assert watertight
assert grounded
assert components == 1
assert tris <= 320
assert hulls <= 6
assert uv_coverage >= 0.45
assert mean_ao >= 0.20
`;

const engine = await getHullyeah();
assert.ok(engine.spec(false).includes("Hullyeah-Pipe v0.2"));
assert.ok(engine.spec(true).includes("root"));

const res = await evalPipe(script, { strict: true });
assert.equal(res.ok, true, `WASM eval failed:\n${res.text}`);
assert.ok(res.text.includes("WT=ok"));
assert.ok(res.text.includes("bake:"));

const glbBytes = await exportAsset(script, "glb");
assert.equal(new TextDecoder().decode(glbBytes.slice(0, 4)), "glTF");

const normalBytes = await exportAsset(script, "normal_png");
assert.deepEqual([...normalBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

const aoBytes = await exportAsset(script, "ao_png");
assert.deepEqual([...aoBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

const usdaBytes = await exportAsset(script, "usda");
assert.ok(new TextDecoder().decode(usdaBytes).includes("PhysicsMeshCollisionAPI"));

const tscnBytes = await exportAsset(script, "tscn");
assert.ok(new TextDecoder().decode(tscnBytes).includes("ConvexPolygonShape3D"));

const svgBytes = await exportAsset(script, "svg");
assert.ok(new TextDecoder().decode(svgBytes).startsWith("<svg"));

const pngBytes = await exportAsset(script, "png");
assert.deepEqual([...pngBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

// Test WASM binary GLB ingestion round-trip!
const s = engine.createSession();
const loaded = s.loadMesh("reloaded", "glb", glbBytes);
assert.equal(loaded.ok, true, `WASM loadMesh(.glb) failed: ${loaded.text}`);
s.free();

// Verify strict rollback on impossible contract
const bad = await evalPipe(`${script}\nassert tris <= 10\n`, { strict: true });
assert.equal(bad.ok, false, "WASM strict mode must reject failed contract");

console.log(`PASS: hullyeah-3d WASM smoke suite (.glb=${glbBytes.length}B, .usda=${usdaBytes.length}B, .tscn=${tscnBytes.length}B, .svg=${svgBytes.length}B, .png=${pngBytes.length}B)`);
