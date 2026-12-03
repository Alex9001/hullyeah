#!/usr/bin/env node
import { createInterface } from "node:readline";
import { readFileSync, writeFileSync } from "node:fs";
import { getHullyeah } from "../lib/index.mjs";

const TOOLS = {
  tools: [
    {
      name: "eval",
      description:
        "Run transactional Hullyeah-Pipe v0.1 mesh conditioning code (Z-up meters). Strict mode auto-rolls back failed contracts. Sources: scan_fixture(statue|arch|chair|rock|crate,...). Ops: | weld(eps=); | keep_largest(n); | prune_small(min_ratio=); | fix_normals(); | fill_holes(max_edges=); | normalize(height=,center=,ground=); | decimate(tris=); | lod(0.5,0.25); | uv_pack(angle=,margin=); | decompose(max_hulls=,concavity=,max_verts=). Asserts: assert watertight; assert grounded; assert components==1; assert tris<=N; assert hulls<=K; assert concavity<=R; assert uv_coverage>=R.",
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
    { name: "inspect", description: "Inspect current mesh topology (WT, B, NM, C, volume, bbox, UV, hulls).", inputSchema: { type: "object", properties: {} } },
    {
      name: "export",
      description: "Export conditioned asset to .glb (with UCX_* hulls), .obj, .stl, .usda, .tscn, .svg, or 4-view .png.",
      inputSchema: {
        type: "object",
        properties: { path: { type: "string" }, include_hulls: { type: "boolean", default: true } },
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
    send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2024-11-05", capabilities: { tools: {} }, serverInfo: { name: "hullyeah-3d-mcp", version: "0.1.0" } } });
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
      } else if (name === "export") {
        const ext = String(a.path || "").split(".").pop().toLowerCase();
        const bytes = session.exportBytes(ext, { includeHulls: a.include_hulls ?? true });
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
