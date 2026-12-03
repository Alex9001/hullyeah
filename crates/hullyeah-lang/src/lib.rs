use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use hullyeah_core::bake::{bake_pbr_maps_with_mode, AoMode};
use hullyeah_core::hull::decompose_convex_hulls;
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::mesh::{generate_scan_fixture, AssetState};
#[cfg(not(target_arch = "wasm32"))]
use hullyeah_core::mesh::Mesh;
use hullyeah_core::remesh::remesh_isotropic;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, reorient_up,
    repair_non_manifold, rotate_euler, weld,
};
use hullyeah_core::uv::unwrap_and_pack_uvs;

const MAX_HISTORY: usize = 64;

#[cfg(not(target_arch = "wasm32"))]
fn start_timer() -> Instant { Instant::now() }
#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms(t0: Instant) -> f64 { t0.elapsed().as_secs_f64() * 1000.0 }
#[cfg(target_arch = "wasm32")]
fn start_timer() -> () { () }
#[cfg(target_arch = "wasm32")]
fn elapsed_ms(_: ()) -> f64 { 0.0 }

#[derive(Debug, Clone)]
pub struct EvalOutcome {
    pub ok: bool,
    pub elapsed_ms: f64,
    pub summary: String,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Session {
    pub asset: Arc<AssetState>,
    history: VecDeque<Arc<AssetState>>,
    checkpoints: BTreeMap<String, Arc<AssetState>>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            asset: Arc::new(AssetState::new()),
            history: VecDeque::new(),
            checkpoints: BTreeMap::new(),
        }
    }

    fn push_history(&mut self, snap: Arc<AssetState>) {
        if self.history.len() >= MAX_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(snap);
    }

    pub fn load_bytes(&mut self, name: &str, ext: &str, bytes: &[u8]) -> Result<String, String> {
        let m = match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "glb" => parse_glb(bytes, name)?,
            "stl" => parse_stl(bytes, name)?,
            "obj" => {
                let s = std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in OBJ")?;
                parse_obj(s, name)?
            }
            other => return Err(format!("unsupported input mesh format '{other}' (use .glb, .obj, or .stl)")),
        };
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = Arc::new(AssetState {
            mesh: m,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
        });
        Ok(self.inspect())
    }

    /// O(1) copy-on-write checkpoint (Arc pointer clone).
    pub fn checkpoint(&mut self, tag: &str) {
        self.checkpoints.insert(tag.to_string(), Arc::clone(&self.asset));
    }

    /// O(1) copy-on-write rollback to a named checkpoint.
    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let snap = self
            .checkpoints
            .get(tag)
            .cloned()
            .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = snap;
        Ok(())
    }

    /// O(1) copy-on-write undo of the previous mutation.
    pub fn undo(&mut self) -> Result<(), String> {
        let prev = self.history.pop_back().ok_or_else(|| "nothing to undo".to_string())?;
        self.asset = prev;
        Ok(())
    }

    pub fn reset(&mut self) {
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = Arc::new(AssetState::new());
    }

    pub fn inspect(&self) -> String {
        format_summary(true, 0.0, &self.asset, self.asset.mesh.tris.len(), &[])
    }

    pub fn eval(&mut self, script: &str, strict: bool) -> EvalOutcome {
        let t0 = start_timer();
        let prev_tris = self.asset.mesh.tris.len();
        let snapshot = Arc::clone(&self.asset);
        let mut work = (*self.asset).clone();
        let mut errors: Vec<String> = Vec::new();
        let mut asserts: Vec<String> = Vec::new();

        for (line_no, raw) in join_pipe_statements(script) {
            let stmt = raw.trim();
            if stmt.is_empty() { continue; }
            if let Some(expr) = parse_assert_clause(stmt) {
                asserts.push(expr);
                continue;
            }
            if let Err(e) = exec_pipe(&mut work, stmt, &mut asserts) {
                errors.push(format!("line {line_no}: {e}"));
                break;
            }
        }

        if errors.is_empty() {
            let st = work.mesh.stats();
            for expr in &asserts {
                if let Err(msg) = check_assert(&work, &st, expr) {
                    errors.push(msg);
                }
            }
        }

        let ok = errors.is_empty();
        let ms = elapsed_ms(t0);
        // Report candidate `work` telemetry even on strict rollback so agents can diagnose contract failures!
        let summary = format_summary(ok, ms, &work, prev_tris, &errors);
        if ok || !strict {
            self.push_history(snapshot);
            self.asset = Arc::new(work);
        }
        EvalOutcome { ok, elapsed_ms: ms, summary, errors }
    }
}

fn check_assert(asset: &AssetState, st: &hullyeah_core::mesh::MeshStats, expr: &str) -> Result<(), String> {
    let compact = expr.replace(' ', "");
    match compact.as_str() {
        "watertight" | "watertight==true" | "wt==ok" => {
            if !st.watertight {
                return Err(format!(
                    "assert watertight failed: B={} NM={} WC={} degen={}",
                    st.boundary_edges, st.non_manifold_edges, st.winding_conflicts, st.degenerate_tris
                ));
            }
            return Ok(());
        }
        "grounded" | "grounded==true" => {
            if !st.grounded {
                return Err(format!("assert grounded failed: min.z={:.4}m", st.bbox.min.z));
            }
            return Ok(());
        }
        _ => {}
    }

    let (lhs, op, rhs_s) = if let Some((l, r)) = expr.split_once("<=") {
        (l.trim(), "<=", r.trim())
    } else if let Some((l, r)) = expr.split_once(">=") {
        (l.trim(), ">=", r.trim())
    } else if let Some((l, r)) = expr.split_once("==") {
        (l.trim(), "==", r.trim())
    } else if let Some((l, r)) = expr.split_once('<') {
        (l.trim(), "<", r.trim())
    } else if let Some((l, r)) = expr.split_once('>') {
        (l.trim(), ">", r.trim())
    } else {
        return Err(format!("unsupported assert expression '{expr}'"));
    };
    let rhs: f64 = rhs_s.parse().map_err(|_| format!("expected numeric rhs in assert '{expr}'"))?;

    let val = match lhs {
        "tris" | "faces" => st.tris as f64,
        "verts" => st.verts as f64,
        "components" => st.components as f64,
        "boundary" | "boundary_edges" => st.boundary_edges as f64,
        "non_manifold" => st.non_manifold_edges as f64,
        "height" => st.bbox.size().z,
        "hulls" => asset.hull_report.as_ref().map_or(0.0, |h| h.hulls.len() as f64),
        "max_hull_verts" => asset.hull_report.as_ref().map_or(0.0, |h| h.max_verts_per_hull as f64),
        "concavity" => asset.hull_report.as_ref().map_or(1.0, |h| h.concavity_ratio),
        "uv_coverage" => asset.uv_report.as_ref().map_or(0.0, |u| u.coverage),
        "uv_charts" => asset.uv_report.as_ref().map_or(0.0, |u| u.charts as f64),
        "texel_cv" => asset.uv_report.as_ref().map_or(1.0, |u| u.texel_cv),
        "mean_ao" => asset.bake_report.as_ref().map_or(0.0, |b| b.mean_ao),
        "lods" => asset.lods.len() as f64,
        other => return Err(format!("unknown assert metric '{other}'")),
    };

    let pass = match op {
        "<=" => val <= rhs + 1e-6,
        ">=" => val + 1e-6 >= rhs,
        "==" => (val - rhs).abs() <= 1e-6,
        "<" => val < rhs - 1e-9,
        ">" => val > rhs + 1e-9,
        _ => false,
    };
    if !pass {
        return Err(format!("assert {lhs} {op} {rhs} failed: got {val:.4}"));
    }
    Ok(())
}

fn format_summary(ok: bool, ms: f64, asset: &AssetState, prev_tris: usize, errors: &[String]) -> String {
    let st = asset.mesh.stats();
    let status = if ok { "OK" } else { "ROLLBACK" };
    let dt = st.tris as isize - prev_tris as isize;
    let sz = st.bbox.size();
    let wt = if st.watertight { "ok" } else { "open" };
    let genus = st.genus.map(|g| format!(" g={g}")).unwrap_or_default();
    let mut out = format!(
        "{status} [{ms:.2}ms] asset={} V={} F={} ({:+}) WT={wt} B={} NM={} WC={} C={}{genus}\n",
        asset.mesh.name, st.verts, st.tris, dt, st.boundary_edges, st.non_manifold_edges, st.winding_conflicts, st.components
    );
    out.push_str(&format!(
        "bounds: vol={:.4}m3 area={:.3}m2 size=[{:.2},{:.2},{:.2}] grounded={}\n",
        st.signed_volume, st.surface_area, sz.x, sz.y, sz.z, st.grounded
    ));
    if let Some(ref uv) = asset.uv_report {
        out.push_str(&format!(
            "uv: charts={} coverage={:.1}% overlap={} texel_cv={:.2}\n",
            uv.charts, uv.coverage * 100.0, uv.overlapping_charts, uv.texel_cv
        ));
    }
    if let Some(ref br) = asset.bake_report {
        let alb_s = if br.albedo_png.is_some() { " albedo=yes" } else { "" };
        out.push_str(&format!(
            "bake: res={}x{} texels={} mean_ao={:.2} avg_nrm_delta={:.1}deg{alb_s}\n",
            br.resolution, br.resolution, br.baked_texels, br.mean_ao, br.mean_normal_delta_deg
        ));
    }
    if !asset.lods.is_empty() {
        let ls = asset.lods.iter().map(|(n, m)| format!("{n}:{}t", m.tris.len())).collect::<Vec<_>>().join(" ");
        out.push_str(&format!("lods: {ls}\n"));
    }
    if let Some(ref hr) = asset.hull_report {
        out.push_str(&format!(
            "hulls: count={} max_verts={} concavity={:.1}% hull_vol={:.4}m3\n",
            hr.hulls.len(), hr.max_verts_per_hull, hr.concavity_ratio * 100.0, hr.total_hull_volume
        ));
    }
    for e in errors {
        out.push_str(&format!("error: {e}\n"));
    }
    out
}

fn join_pipe_statements(src: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let ln = idx + 1;
        let stripped = strip_comment(raw).trim();
        if stripped.is_empty() { continue; }
        if stripped.starts_with('|') {
            if let Some(last) = out.last_mut() {
                last.1.push(' ');
                last.1.push_str(stripped);
            } else {
                out.push((ln, stripped.to_string()));
            }
        } else {
            out.push((ln, stripped.to_string()));
        }
    }
    out
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    for (i, ch) in line.char_indices() {
        if ch == '"' { in_str = !in_str; }
        else if ch == '#' && !in_str { return &line[..i]; }
    }
    line
}

#[derive(Debug, Clone)]
enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
}

impl Val {
    fn as_f64(&self) -> Result<f64, String> {
        match self { Val::Num(n) => Ok(*n), _ => Err(format!("expected number, got {self:?}")) }
    }
    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Str(s) if s == "true" => Ok(true),
            Val::Str(s) if s == "false" => Ok(false),
            _ => Err(format!("expected bool, got {self:?}")),
        }
    }
    fn as_str(&self) -> Result<String, String> {
        match self {
            Val::Str(s) => Ok(s.clone()),
            Val::Num(n) => Ok(format!("{n}")),
            Val::Bool(b) => Ok(format!("{b}")),
        }
    }
}

struct Call {
    name: String,
    pos: Vec<Val>,
    kw: BTreeMap<String, Val>,
}

fn parse_assert_clause(s: &str) -> Option<String> {
    let trimmed = s.trim();
    let rest = trimmed.strip_prefix("assert")?;
    let next = rest.chars().next()?;
    if next.is_ascii_alphanumeric() || next == '_' {
        return None;
    }
    let rest = rest.trim();
    let expr = if let Some(inner) = rest.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        inner.trim()
    } else {
        rest
    };
    if expr.is_empty() { None } else { Some(expr.to_string()) }
}

fn exec_pipe(asset: &mut AssetState, stmt: &str, asserts: &mut Vec<String>) -> Result<(), String> {
    let (lhs_name, rhs) = if let Some((l, r)) = split_assign(stmt) {
        (Some(l.trim().to_string()), r.trim())
    } else {
        (None, stmt)
    };
    let stages = split_top_level(rhs, '|');
    for (idx, st) in stages.iter().enumerate() {
        let trimmed = st.trim();
        if let Some(expr) = parse_assert_clause(trimmed) {
            asserts.push(expr);
            continue;
        }
        if idx == 0 && !trimmed.contains('(') {
            continue;
        }
        let call = parse_call(trimmed)?;
        match call.name.as_str() {
            "scan_fixture" | "fixture" => {
                let kind = get_str(&call, 0, "kind")?;
                let subdiv = opt_f64(&call, "subdiv")?.unwrap_or(6.0) as usize;
                let noise = opt_f64(&call, "noise")?.unwrap_or(0.0);
                let holes = opt_f64(&call, "holes")?.unwrap_or(0.0) as usize;
                let floaters = opt_f64(&call, "floaters")?.unwrap_or(0.0) as usize;
                let flip = opt_f64(&call, "flip")?.unwrap_or(0.0);
                let scale = opt_f64(&call, "scale")?.unwrap_or(1.0);
                let mut m = generate_scan_fixture(&kind, subdiv, noise, holes, floaters, flip, scale)?;
                if let Some(ref n) = lhs_name { m.name = n.clone(); }
                *asset = AssetState {
                    mesh: m,
                    high_mesh: None,
                    lods: Arc::new(Vec::new()),
                    hull_report: None,
                    uv_report: None,
                    bake_report: None,
                };
            }
            "load" => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let path = get_str(&call, 0, "path")?;
                    let bytes = fs::read(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
                    let ext = path.rsplit('.').next().unwrap_or("");
                    let name = lhs_name.clone().unwrap_or_else(|| {
                        path.rsplit('/').next().unwrap_or("asset").split('.').next().unwrap_or("asset").to_string()
                    });
                    let m: Mesh = match ext.to_ascii_lowercase().as_str() {
                        "glb" => parse_glb(&bytes, name)?,
                        "stl" => parse_stl(&bytes, name)?,
                        "obj" => {
                            let s = std::str::from_utf8(&bytes).map_err(|_| "invalid UTF-8 OBJ")?;
                            parse_obj(s, name)?
                        }
                        other => return Err(format!("unsupported format '{other}'")),
                    };
                    *asset = AssetState {
                        mesh: m,
                        high_mesh: None,
                        lods: Arc::new(Vec::new()),
                        hull_report: None,
                        uv_report: None,
                        bake_report: None,
                    };
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = call;
                    return Err("load(path) requires native filesystem; in WASM pass bytes via loadMesh()".into());
                }
            }
            "weld" => {
                let eps = opt_f64_pos(&call, 0, "eps")?.unwrap_or(1e-4);
                weld(&mut asset.mesh, eps);
            }
            "repair_non_manifold" | "fix_manifold" => {
                repair_non_manifold(&mut asset.mesh);
            }
            "keep_largest" => {
                let n = opt_f64_pos(&call, 0, "n")?.unwrap_or(1.0).max(1.0) as usize;
                prune_components(&mut asset.mesh, Some(n), 0.0);
            }
            "prune_small" => {
                let min_ratio = opt_f64_pos(&call, 0, "min_ratio")?.unwrap_or(0.01);
                prune_components(&mut asset.mesh, None, min_ratio);
            }
            "fix_normals" => {
                fix_normals(&mut asset.mesh);
            }
            "fill_holes" => {
                let max_edges = opt_f64_pos(&call, 0, "max_edges")?.unwrap_or(64.0).max(3.0) as usize;
                fill_holes(&mut asset.mesh, max_edges);
            }
            "rotate" => {
                let rx = opt_f64(&call, "x")?.or(opt_f64_pos(&call, 0, "x")?).unwrap_or(0.0);
                let ry = opt_f64(&call, "y")?.or(opt_f64_pos(&call, 1, "y")?).unwrap_or(0.0);
                let rz = opt_f64(&call, "z")?.or(opt_f64_pos(&call, 2, "z")?).unwrap_or(0.0);
                rotate_euler(&mut asset.mesh, rx, ry, rz);
                if let Some(ref mut hm) = asset.high_mesh {
                    rotate_euler(Arc::make_mut(hm), rx, ry, rz);
                }
            }
            "reorient" | "up_axis" => {
                let up = get_str(&call, 0, "up")?;
                reorient_up(&mut asset.mesh, &up)?;
                if let Some(ref mut hm) = asset.high_mesh {
                    reorient_up(Arc::make_mut(hm), &up)?;
                }
            }
            "normalize" => {
                let h = opt_f64(&call, "height")?;
                let center = opt_bool(&call, "center")?.unwrap_or(true);
                let ground = opt_bool(&call, "ground")?.unwrap_or(true);
                normalize(&mut asset.mesh, h, center, ground);
                if let Some(ref mut hm) = asset.high_mesh {
                    normalize(Arc::make_mut(hm), h, center, ground);
                }
            }
            "remesh" | "retopo" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let target = opt_f64_pos(&call, 0, "tris")?
                    .or(opt_f64(&call, "target")?)
                    .unwrap_or(asset.mesh.tris.len() as f64) as usize;
                let iters = opt_f64(&call, "iters")?.unwrap_or(3.0) as usize;
                remesh_isotropic(&mut asset.mesh, target, iters);
                asset.uv_report = None;
                asset.bake_report = None;
            }
            "decimate" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let target = opt_f64_pos(&call, 0, "tris")?
                    .or(opt_f64(&call, "target")?)
                    .ok_or("decimate requires tris=N")? as usize;
                decimate_qem(&mut asset.mesh, target);
                asset.uv_report = None;
                asset.bake_report = None;
            }
            "lod" => {
                let mut new_lods = Vec::new();
                let ratios: Vec<f64> = if !call.pos.is_empty() {
                    call.pos.iter().filter_map(|v| v.as_f64().ok()).collect()
                } else {
                    vec![0.5, 0.25]
                };
                let base_tris = asset.mesh.tris.len();
                for (i, r) in ratios.into_iter().enumerate() {
                    let mut m = asset.mesh.clone();
                    let target = ((base_tris as f64) * r.clamp(0.05, 0.95)).round() as usize;
                    decimate_qem(&mut m, target.max(8));
                    new_lods.push((format!("LOD{}", i + 1), m));
                }
                asset.lods = Arc::new(new_lods);
            }
            "uv_pack" => {
                let angle = opt_f64(&call, "angle")?.unwrap_or(45.0);
                let margin = opt_f64(&call, "margin")?.unwrap_or(0.01);
                let rep = unwrap_and_pack_uvs(&mut asset.mesh, angle, margin);
                asset.uv_report = Some(rep);
            }
            "bake_maps" | "bake" => {
                let res = opt_f64_pos(&call, 0, "res")?
                    .or(opt_f64(&call, "size")?)
                    .unwrap_or(256.0) as u32;
                let samples = opt_f64(&call, "samples")?.unwrap_or(16.0) as usize;
                let ao_mode = match call.kw.get("ao").and_then(|v| v.as_str().ok()).as_deref() {
                    Some("ray") | Some("raytrace") => AoMode::Raytrace,
                    _ => AoMode::FastSdf,
                };
                let high = asset.high_mesh.as_deref().unwrap_or(&asset.mesh);
                let br = bake_pbr_maps_with_mode(&asset.mesh, high, res, samples, ao_mode)?;
                asset.bake_report = Some(Arc::new(br));
            }
            "decompose" | "hulls" => {
                let max_hulls = opt_f64(&call, "max_hulls")?
                    .or(opt_f64_pos(&call, 0, "max_hulls")?)
                    .unwrap_or(8.0) as usize;
                let max_conc = opt_f64(&call, "concavity")?
                    .or(opt_f64(&call, "max_concavity")?)
                    .unwrap_or(0.08);
                let max_v = opt_f64(&call, "max_verts")?.unwrap_or(32.0) as usize;
                let hr = decompose_convex_hulls(&asset.mesh, max_hulls, max_conc, max_v);
                asset.hull_report = Some(Arc::new(hr));
            }
            other => return Err(format!("unknown operation '{other}'")),
        }
    }
    Ok(())
}

fn split_assign(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'"' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth -= 1,
            b'=' if !in_str && depth == 0 => {
                let next_eq = b.get(i + 1) == Some(&b'=');
                let prev_op = i > 0 && matches!(b[i - 1], b'=' | b'!' | b'<' | b'>');
                if !next_eq && !prev_op { return Some((&s[..i], &s[i + 1..])); }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_str = false;
    for ch in s.chars() {
        if ch == '"' { in_str = !in_str; cur.push(ch); }
        else if !in_str && (ch == '(' || ch == '[') { depth += 1; cur.push(ch); }
        else if !in_str && (ch == ')' || ch == ']') { depth -= 1; cur.push(ch); }
        else if !in_str && depth == 0 && ch == delim { out.push(cur.trim().to_string()); cur.clear(); }
        else { cur.push(ch); }
    }
    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
    out
}

fn parse_call(s: &str) -> Result<Call, String> {
    let open = s.find('(').ok_or_else(|| format!("expected function call, got '{s}'"))?;
    let close = s.rfind(')').ok_or_else(|| format!("missing ')' in '{s}'"))?;
    let name = s[..open].trim().to_string();
    let inner = s[open + 1..close].trim();
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    if !inner.is_empty() {
        for part in split_top_level(inner, ',') {
            if let Some((k, v)) = split_assign(&part) {
                kw.insert(k.trim().to_string(), parse_val(v.trim())?);
            } else {
                pos.push(parse_val(&part)?);
            }
        }
    }
    Ok(Call { name, pos, kw })
}

fn parse_val(s: &str) -> Result<Val, String> {
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(Val::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" { return Ok(Val::Bool(true)); }
    if s == "false" { return Ok(Val::Bool(false)); }
    if let Ok(n) = s.parse::<f64>() { return Ok(Val::Num(n)); }
    Ok(Val::Str(s.to_string()))
}

fn get_str(c: &Call, idx: usize, key: &str) -> Result<String, String> {
    if let Some(v) = c.kw.get(key) { return v.as_str(); }
    c.pos.get(idx).ok_or_else(|| format!("missing arg '{key}'"))?.as_str()
}
fn opt_f64(c: &Call, key: &str) -> Result<Option<f64>, String> {
    match c.kw.get(key) { Some(v) => Ok(Some(v.as_f64()?)), None => Ok(None) }
}
fn opt_f64_pos(c: &Call, idx: usize, key: &str) -> Result<Option<f64>, String> {
    if let Some(v) = c.kw.get(key) { return Ok(Some(v.as_f64()?)); }
    match c.pos.get(idx) { Some(v) => Ok(Some(v.as_f64()?)), None => Ok(None) }
}
fn opt_bool(c: &Call, key: &str) -> Result<Option<bool>, String> {
    match c.kw.get(key) { Some(v) => Ok(Some(v.as_bool()?)), None => Ok(None) }
}

/// Compact ~360-token zero-shot language reference.
pub fn spec_text() -> &'static str {
    r#"# Hullyeah-Pipe v0.3 Spec (Z-up, meters; glTF/Godot Y-up auto-converted)
Syntax: `name = source | op | op` (multi-line `|` ok, `#` comments).

Sources:
  load("raw_mesh.glb" | ".obj" | ".stl")  # preserves glTF node transforms, UVs, colors & PNG albedo
  scan_fixture("statue"|"arch"|"chair"|"rock"|"crate", subdiv=6, noise=0, holes=0, floaters=0, flip=0, scale=1)

Conditioning Pipeline (pure-Rust, zero external deps):
  | weld(eps=1e-4)                        # 27-neighbor spatial weld + strip degenerate/duplicate tris
  | repair_non_manifold()                 # prune non-manifold fins & split pinch vertices
  | keep_largest(1)                       # remove stray photogrammetry/GenAI floaters
  | prune_small(min_ratio=0.01)           # drop components < ratio of tris
  | fix_normals()                         # consistent dual-graph winding + positive outward volume
  | fill_holes(max_edges=64)              # Newell-plane ear-clipping hole cap -> watertight
  | rotate(x=0, y=0, z=0)                 # Euler rotation in degrees
  | reorient(up="y")                      # convert source up-axis (y|-y|x|-x|z|-z) to Z-up
  | normalize(height=1.8, center=true, ground=true)
  | remesh(tris=800, iters=3)             # crease-preserving Botsch-Kobbelt remesh + BVH projection
  | decimate(tris=1000)                   # Garland-Heckbert QEM manifold edge collapse
  | lod(0.5, 0.25)                        # generate & export QEM LOD chain (LOD1/LOD2)
  | uv_pack(angle=45, margin=0.01)        # ARAP-relaxed OBB + MaxRects BSSF UV atlas in [0,1]^2
  | bake_maps(res=256, samples=16, ao="sdf") # high->low Normal + Fast-SDF-AO + Albedo transfer in .glb
  | decompose(max_hulls=8, concavity=0.08, max_verts=32)  # PCA+axis CoACD-style convex collision hulls

Strict Game-Ready Contracts (standalone or piped `| assert(...)`, auto-rollback on fail):
  assert watertight                       # WT=ok, B=0, NM=0, WC=0
  assert grounded                         # min.z == 0
  assert components == 1
  assert tris <= 1500
  assert hulls <= 8
  assert concavity <= 0.15
  assert uv_coverage >= 0.45
  assert texel_cv <= 0.35
  assert mean_ao >= 0.30
"#
}

pub fn gbnf_grammar() -> &'static str {
    r#"root        ::= (ws stmt nl)+
stmt        ::= assert-stmt | assign-stmt | pipe-expr
assert-expr ::= "watertight" | "grounded" | ident ws ("<=" | ">=" | "==" | "<" | ">") ws number
assert-stmt ::= "assert" (ws assert-expr | "(" ws assert-expr ws ")")
assign-stmt ::= ident ws "=" ws pipe-expr
pipe-expr   ::= stage (ws "|" ws stage)*
stage       ::= assert-stmt | call
call        ::= ident "(" ws arg-list? ws ")"
arg-list    ::= arg (ws "," ws arg)*
arg         ::= (ident ws "=" ws)? val
val         ::= number | string | "true" | "false" | ident
number      ::= "-"? [0-9]+ ("." [0-9]+)? ("e" "-"? [0-9]+)?
string      ::= "\"" [^"\n]* "\""
ident       ::= [a-zA-Z_][a-zA-Z0-9_]*
ws          ::= [ \t]*
nl          ::= ("\r"? "\n" ws)+
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsl_full_genai_conditioning_pipeline_and_strict_rollback() {
        let mut s = Session::new();
        let script = r#"
statue = scan_fixture("statue", subdiv=6, noise=0.006, holes=4, floaters=5, flip=0.2, scale=100)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | decompose(max_hulls=6, concavity=0.10, max_verts=32)

assert watertight
assert grounded
assert components == 1
assert tris <= 320
assert hulls <= 6
assert uv_coverage >= 0.20
"#;
        let out = s.eval(script, true);
        assert!(out.ok, "expected OK, got:\n{}", out.summary);
        let saved_tris = s.asset.mesh.tris.len();

        // Impossible contract must auto-rollback cleanly!
        let bad = "assert tris <= 10\n";
        let out_bad = s.eval(bad, true);
        assert!(!out_bad.ok, "must rollback on impossible tris budget");
        assert_eq!(s.asset.mesh.tris.len(), saved_tris);
    }

    #[test]
    fn dsl_piped_and_parenthesized_asserts() {
        let mut s = Session::new();
        let script = r#"
statue = scan_fixture("statue", subdiv=5, noise=0.004, holes=2, floaters=2, flip=0.1, scale=10)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | uv_pack(angle=45, margin=0.01)
  | assert(watertight)
  | assert(grounded)
  | assert(components == 1)
  | assert(tris <= 300)
  | assert(uv_coverage >= 0.20)
"#;
        let out = s.eval(script, true);
        assert!(out.ok, "piped assert(...) should succeed, got:\n{}", out.summary);

        let out_bad = s.eval("assert(tris < 10)\n", true);
        assert!(!out_bad.ok, "parenthesized strict assert must enforce contract");
    }

    #[test]
    fn dsl_rollback_diagnostics_and_new_ops() {
        // Strict rollback on turn 1 must still report candidate mesh stats (not empty F=0!)
        let mut s = Session::new();
        let bad = r#"
a = scan_fixture("rock", subdiv=4, holes=2, floaters=2)
  | weld()
  | repair_non_manifold()
  | keep_largest(1)
  | fix_normals()
  | fill_holes()
  | rotate(x=0, y=0, z=45)
  | reorient(up="z")
  | normalize(height=1.5)
assert tris <= 5
"#;
        let out = s.eval(bad, true);
        assert!(!out.ok);
        assert!(out.summary.contains("ROLLBACK"));
        assert!(out.summary.contains("WT=ok"), "rollback must display candidate telemetry:\n{}", out.summary);
        assert_eq!(s.asset.mesh.tris.len(), 0, "session state must remain rolled back");

        // Verify O(1) Arc CoW checkpoint & rollback
        let ok_res = s.eval("m = scan_fixture(\"crate\", subdiv=3) | weld() | fix_normals() | normalize(height=1.0)\nassert watertight\n", true);
        assert!(ok_res.ok, "{}", ok_res.summary);
        s.checkpoint("base");
        let base_ptr = Arc::as_ptr(&s.asset);
        let dec_res = s.eval("| decimate(tris=24)\n", true);
        assert!(dec_res.ok);
        assert!(s.asset.mesh.tris.len() <= 28);
        s.rollback("base").unwrap();
        assert_eq!(Arc::as_ptr(&s.asset), base_ptr, "rollback must reuse O(1) Arc snapshot");
    }
}
