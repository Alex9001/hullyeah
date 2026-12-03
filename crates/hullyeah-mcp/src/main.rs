use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use hullyeah_core::io::{
    export_ao_png, export_glb, export_godot_tscn, export_normal_png, export_obj,
    export_stl_binary, export_studio_png, export_svg_sheet, export_usda,
};
use hullyeah_lang::Session;

/// Compact 4-tool MCP schema strictly < 600 o200k tokens total.
const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Run transactional Hullyeah-Pipe v0.2 mesh conditioning code (Z-up meters). Strict mode auto-rolls back failed contracts. Sources: load(path); scan_fixture(statue|arch|chair|rock|crate,subdiv=,noise=,holes=,floaters=,flip=,scale=). Pipe ops: | weld(eps=); | keep_largest(n); | prune_small(min_ratio=); | fix_normals(); | fill_holes(max_edges=); | normalize(height=,center=,ground=); | remesh(tris=,iters=); | decimate(tris=); | lod(0.5,0.25); | uv_pack(angle=,margin=); | bake_maps(res=256,samples=16,ao=sdf); | decompose(max_hulls=,concavity=,max_verts=). Asserts (standalone or piped): assert watertight; grounded; components==1; tris<=N; hulls<=K; concavity<=R; uv_coverage>=R; texel_cv<=R; mean_ao>=R.","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"strict":{"type":"boolean","default":true}},"required":["code"]}},{"name":"inspect","description":"Inspect current mesh topology (WT, B, NM, C, volume, bbox, UV coverage/texel_cv, baked maps, collision hulls) without mutating state.","inputSchema":{"type":"object","properties":{}}},{"name":"tx","description":"O(1) state control: checkpoint, rollback, undo, or reset.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export conditioned asset to .glb (embedded baked PBR + UCX_* hulls), .obj, .stl, .usda, .tscn, .svg, 4-view .png, or baked normal_png/ao_png.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"include_hulls":{"type":"boolean","default":true},"map":{"type":"string","enum":["studio","normal","ao"]}},"required":["path"]}}]}"#;

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = Session::new();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(req) = parse_json(trimmed) else { continue };
        let Some(id) = req.get("id") else { continue };
        let id_str = json_encode(id);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => format!(
                r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"hullyeah-mcp","version":"0.2.0"}}}}}}"#
            ),
            "tools/list" => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"result":{TOOLS_LIST_JSON}}}"#),
            "tools/call" => {
                let params = req.get("params");
                let name = params.and_then(|p| p.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                let (text, is_err) = handle_tool(&mut session, name, args);
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"content":[{{"type":"text","text":{}}}],"isError":{is_err}}}}}"#,
                    json_escape(&text)
                )
            }
            _ => format!(r#"{{"jsonrpc":"2.0","id":{id_str},"error":{{"code":-32601,"message":"method not found"}}}}"#),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

fn handle_tool(session: &mut Session, name: &str, args: Option<&JsonVal>) -> (String, bool) {
    match name {
        "eval" => {
            let code = args.and_then(|a| a.get("code")).and_then(|v| v.as_str()).unwrap_or("");
            let strict = args.and_then(|a| a.get("strict")).and_then(|v| v.as_bool()).unwrap_or(true);
            let out = session.eval(code, strict);
            (out.summary, !out.ok && strict)
        }
        "inspect" => (session.inspect(), false),
        "tx" => {
            let action = args.and_then(|a| a.get("action")).and_then(|v| v.as_str()).unwrap_or("");
            let tag = args.and_then(|a| a.get("tag")).and_then(|v| v.as_str()).unwrap_or("default");
            match action {
                "checkpoint" => { session.checkpoint(tag); (format!("checkpoint '{tag}' saved"), false) }
                "rollback" => match session.rollback(tag) { Ok(()) => (format!("rolled back to '{tag}'"), false), Err(e) => (e, true) },
                "undo" => match session.undo() { Ok(()) => ("undid last op".into(), false), Err(e) => (e, true) },
                "reset" => { session.reset(); ("asset reset".into(), false) }
                _ => (format!("unknown tx action '{action}'"), true),
            }
        }
        "export" => {
            let Some(path) = args.and_then(|a| a.get("path")).and_then(|v| v.as_str()) else {
                return ("missing 'path'".into(), true);
            };
            let hulls = args.and_then(|a| a.get("include_hulls")).and_then(|v| v.as_bool()).unwrap_or(true);
            let lower = path.to_ascii_lowercase();
            let res: Result<usize, String> = if lower.ends_with(".glb") {
                let b = export_glb(&session.asset, hulls);
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".obj") {
                let s = export_obj(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".stl") {
                let b = export_stl_binary(&session.asset.mesh);
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".usda") {
                let s = export_usda(&session.asset, 1.0);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".tscn") {
                let s = export_godot_tscn(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".svg") {
                let s = export_svg_sheet(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".png") {
                let map_kind = args.and_then(|a| a.get("map")).and_then(|v| v.as_str()).unwrap_or("studio");
                let bytes_res = match map_kind {
                    "normal" => export_normal_png(&session.asset),
                    "ao" => export_ao_png(&session.asset),
                    _ if lower.ends_with("_normal.png") || lower.ends_with("normal.png") => export_normal_png(&session.asset),
                    _ if lower.ends_with("_ao.png") || lower.ends_with("ao.png") => export_ao_png(&session.asset),
                    _ => Ok(export_studio_png(&session.asset, 760, 560)),
                };
                bytes_res.and_then(|b| {
                    let n = b.len();
                    fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
                })
            } else {
                Err("unsupported extension (use .glb, .obj, .stl, .usda, .tscn, .svg, or .png)".into())
            };
            match res {
                Ok(n) => (format!("exported {path} ({n} bytes)"), false),
                Err(e) => (format!("export failed: {e}"), true),
            }
        }
        other => (format!("unknown tool '{other}'"), true),
    }
}

#[derive(Debug, Clone)]
enum JsonVal {
    Null, Bool(bool), Num(f64), Str(String), Arr(Vec<JsonVal>), Obj(BTreeMap<String, JsonVal>),
}
impl JsonVal {
    fn get(&self, k: &str) -> Option<&JsonVal> { match self { JsonVal::Obj(m) => m.get(k), _ => None } }
    fn as_str(&self) -> Option<&str> { match self { JsonVal::Str(s) => Some(s), _ => None } }
    fn as_bool(&self) -> Option<bool> { match self { JsonVal::Bool(b) => Some(*b), _ => None } }
}
fn parse_json(s: &str) -> Result<JsonVal, String> { let mut i = 0; parse_val(s.as_bytes(), &mut i) }
fn skip_ws(b: &[u8], i: &mut usize) { while *i < b.len() && b[*i].is_ascii_whitespace() { *i += 1; } }
fn parse_val(b: &[u8], i: &mut usize) -> Result<JsonVal, String> {
    skip_ws(b, i);
    if *i >= b.len() { return Err("eof".into()); }
    match b[*i] {
        b'{' => {
            *i += 1; let mut m = BTreeMap::new();
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(JsonVal::Obj(m)); }
                let k = parse_str(b, i)?;
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b':' { *i += 1; }
                let v = parse_val(b, i)?;
                m.insert(k, v);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        b'[' => {
            *i += 1; let mut a = Vec::new();
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(JsonVal::Arr(a)); }
                a.push(parse_val(b, i)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        b'"' => Ok(JsonVal::Str(parse_str(b, i)?)),
        b't' => { *i += 4; Ok(JsonVal::Bool(true)) }
        b'f' => { *i += 5; Ok(JsonVal::Bool(false)) }
        b'n' => { *i += 4; Ok(JsonVal::Null) }
        _ => {
            let st = *i;
            while *i < b.len() && matches!(b[*i], b'-'|b'+'|b'0'..=b'9'|b'.'|b'e'|b'E') { *i += 1; }
            let n = std::str::from_utf8(&b[st..*i]).unwrap_or("0").parse().map_err(|_| "num")?;
            Ok(JsonVal::Num(n))
        }
    }
}
fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' { return Err("str".into()); }
    *i += 1; let mut out = String::new();
    while *i < b.len() {
        let c = b[*i]; *i += 1;
        if c == b'"' { return Ok(out); }
        if c == b'\\' && *i < b.len() {
            let e = b[*i]; *i += 1;
            out.push(match e { b'n' => '\n', b'r' => '\r', b't' => '\t', b'"' => '"', b'\\' => '\\', _ => e as char });
        } else { out.push(c as char); }
    }
    Err("unterm".into())
}
fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"), _ => o.push(c) }
    }
    o.push('"'); o
}
fn json_encode(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => "null".into(),
        JsonVal::Bool(b) => b.to_string(),
        JsonVal::Num(n) => if (n - n.round()).abs() < 1e-9 { format!("{}", *n as i64) } else { format!("{n}") },
        JsonVal::Str(s) => json_escape(s),
        JsonVal::Arr(a) => format!("[{}]", a.iter().map(json_encode).collect::<Vec<_>>().join(",")),
        JsonVal::Obj(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", json_escape(k), json_encode(v))).collect::<Vec<_>>().join(",")),
    }
}
