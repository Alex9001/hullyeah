#!/usr/bin/env node
import { createInterface } from "node:readline";
import { readFileSync, writeFileSync } from "node:fs";
import { getHullyeah } from "../lib/index.mjs";

const TOOLS = {
  tools: [
    {
      name: "eval",
      description:
        "Run transactional Hullyeah-Pipe v0.3 mesh conditioning code (Z-up meters). Strict mode auto-rolls back failed contracts while reporting candidate diagnostics. Sources: load(path); scan_fixture(statue|arch|chair|rock|crate,subdiv=,noise=,holes=,floaters=,flip=,scale=). Ops: | weld(eps=); | repair_non_manifold(); | keep_largest(n); | prune_small(min_ratio=); | fix_normals(); | fill_holes(max_edges=); | rotate(x=,y=,z=); | reorient(up=); | normalize(height=,center=,ground=); | remesh(tris=,iters=); | decimate(tris=); | lod(0.5,0.25); | uv_pack(angle=,margin=); | bake_maps(res=256,samples=16,ao=sdf); | decompose(max_hulls=,concavity=,max_verts=). Asserts (standalone or piped): assert watertight; grounded; components==1; tris<=N; hulls<=K; concavity<=R; uv_coverage>=R; texel_cv<=R; mean_ao>=R.",
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          load_path: { type: "string", description: "Optional local .glb/.obj/.stl file to load before running code." },
          strict: { type: "boolean", default: true },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description:
        "Inspect current mesh topology (WT, B, NM, C, volume, bbox, UV coverage/texel_cv, baked maps, LODs, collision hulls) without mutating state.",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "tx",
      description: "O(1) copy-on-write state control: checkpoint, rollback, undo, or reset.",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description:
        "Export conditioned asset to .glb (embedded baked PBR + LODs + UCX_* hulls), .obj, .stl, .usda, .tscn, .svg, 4-view .png, or baked normal/ao/albedo PNG.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          include_hulls: { type: "boolean", default: true },
          map: { type: "string", enum: ["studio", "normal", "ao", "albedo"] },
        },
        required: ["path"],
      },
    },
  ],
};

const engine = await getHullyeah();
const session = engine.createSession();
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", (line) => {
  const t = line.trim();
  if (!t) return;
  let req;
  try { req = JSON.parse(t); } catch { return; }
  if (req.id === undefined) return;

  if (req.method === "initialize") {
    send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2024-11-05", capabilities: { tools: {} }, serverInfo: { name: "hullyeah-3d-mcp", version: "0.3.0" } } });
  } else if (req.method === "tools/list") {
    send({ jsonrpc: "2.0", id: req.id, result: TOOLS });
  } else if (req.method === "tools/call") {
    const { name, arguments: a = {} } = req.params || {};
    let text = "", isError = false;
    try {
      if (name === "eval") {
        if (a.load_path) {
          const ext = String(a.load_path).split(".").pop().toLowerCase();
          const mname = String(a.load_path).split("/").pop().split(".")[0] || "mesh";
          const lr = session.loadMesh(mname, ext, readFileSync(a.load_path));
          if (!lr.ok) throw new Error(lr.text);
        }
        const r = session.eval(a.code ?? "", { strict: a.strict ?? true });
        text = r.text; isError = !r.ok;
      } else if (name === "inspect") {
        text = session.inspect();
      } else if (name === "tx") {
        const r = session.tx(a.action ?? "", a.tag ?? "default");
        text = r.text; isError = !r.ok;
      } else if (name === "export") {
        const lower = String(a.path || "").toLowerCase();
        let fmt = lower.split(".").pop();
        if (fmt === "png") {
          if (a.map === "normal" || lower.endsWith("_normal.png") || lower.endsWith("normal.png")) fmt = "normal_png";
          else if (a.map === "ao" || lower.endsWith("_ao.png") || lower.endsWith("ao.png")) fmt = "ao_png";
          else if (a.map === "albedo" || lower.endsWith("_albedo.png") || lower.endsWith("albedo.png")) fmt = "albedo_png";
        }
        const bytes = session.exportBytes(fmt, { includeHulls: a.include_hulls ?? true });
        writeFileSync(a.path, bytes);
        text = `exported ${a.path} (${bytes.length} bytes)`;
      } else {
        text = `unknown tool '${name}'`; isError = true;
      }
    } catch (e) {
      text = String(e.message || e); isError = true;
    }
    send({ jsonrpc: "2.0", id: req.id, result: { content: [{ type: "text", text }], isError } });
  } else {
    send({ jsonrpc: "2.0", id: req.id, error: { code: -32601, message: "method not found" } });
  }
});

function send(obj) { process.stdout.write(JSON.stringify(obj) + "\n"); }
