//! Offline exhaustive UV unwrap & seam oracle for training Hullyeah's two `int8` UV policies:
//! 1) Per-mesh 12-strategy UV Pack Controller (`M,score0..score11,f0..f15`)
//! 2) Per-edge UV Seam Classifier (`E,is_seam,ef0..ef11`) from the winning oracle chart layout.
//!
//! Adds ZERO bytes to production `hullyeah` / `hullyeah-mcp` / `hullyeah.wasm` binaries.

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};

use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld,
};
use hullyeah_core::uv::{build_edge_tris, unwrap_with_config};
use hullyeah_core::uv_policy::{
    extract_edge_seam_features, extract_mesh_uv_features, NUM_CONFIGS, UV_CONFIGS,
};

fn process_mesh(path: &str, emit_edges: bool, out: &mut BufWriter<io::StdoutLock>) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let mut mesh = match ext.as_str() {
        "glb" => parse_glb(&bytes, "m")?,
        "stl" => parse_stl(&bytes, "m")?,
        "obj" => parse_obj(std::str::from_utf8(&bytes).map_err(|_| "utf8")?, "m")?,
        _ => return Err(format!("unsupported ext {ext}")),
    };

    weld(&mut mesh, 1e-4);
    repair_non_manifold(&mut mesh);
    prune_components(&mut mesh, Some(1), 0.0);
    fix_normals(&mut mesh);
    fill_holes(&mut mesh, 96);
    normalize(&mut mesh, Some(1.5), true, true);
    decimate_qem(&mut mesh, 480);

    if mesh.tris.len() < 8 {
        return Ok(());
    }

    let max_angle_deg = 45.0;
    let margin = 0.01;
    let normals: Vec<_> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();
    let areas: Vec<_> = mesh.tris.iter().map(|&t| mesh.tri_area(t).max(1e-9)).collect();
    let edge_tris = build_edge_tris(&mesh);
    let m_feat = extract_mesh_uv_features(&mesh, &normals, &areas, &edge_tris, max_angle_deg, margin);

    // Exhaustively evaluate all 12 UV strategies (for stage 1, configs 0..8 are pure geometric,
    // and configs 8..11 use the current edge seam scorer)
    let mut scores = [0.0_f64; NUM_CONFIGS];
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_charts: Vec<usize> = Vec::new();

    for ci in 0..NUM_CONFIGS {
        let (_, rep, tri_charts) = unwrap_with_config(&mesh, max_angle_deg, margin, UV_CONFIGS[ci]);
        let obj = rep.coverage - 0.08 * rep.texel_cv;
        scores[ci] = obj;
        if obj > best_obj {
            best_obj = obj;
            best_charts = tri_charts;
        }
    }

    // Emit mesh-level row: `M,s0..s11,f0..f15`
    let _ = write!(out, "M");
    for s in scores {
        let _ = write!(out, ",{s:.6}");
    }
    for f in m_feat {
        let _ = write!(out, ",{f:.5}");
    }
    let _ = writeln!(out);

    // Emit per-edge seam labels from the winning oracle segmentation: `E,label,ef0..ef11`
    if emit_edges && best_charts.len() == mesh.tris.len() {
        let mut v_deg = vec![0usize; mesh.verts.len()];
        let mut edge_len_sum = 0.0;
        let mut edge_len_cnt = 0usize;
        for &(u, v) in edge_tris.keys() {
            v_deg[u] += 1;
            v_deg[v] += 1;
            edge_len_sum += (mesh.verts[v] - mesh.verts[u]).len();
            edge_len_cnt += 1;
        }
        let mean_e = edge_len_sum / edge_len_cnt.max(1) as f64;
        let bb = mesh.aabb();
        let bb_sz = bb.size();

        for (&(u, v), ts) in &edge_tris {
            if ts.len() == 2 {
                let is_seam = if best_charts[ts[0]] != best_charts[ts[1]] { 1 } else { 0 };
                let ef = extract_edge_seam_features(
                    &mesh, u, v, ts[0], ts[1], &normals, &areas, &v_deg, bb.min, bb_sz, mean_e,
                );
                let _ = write!(out, "E,{is_seam}");
                for f in ef {
                    let _ = write!(out, ",{f:.5}");
                }
                let _ = writeln!(out);
            }
        }
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: uv_oracle [--no-edges] <mesh1> [mesh2 ...]");
        std::process::exit(2);
    }
    let mut emit_edges = true;
    let mut paths = Vec::new();
    for a in args {
        if a == "--no-edges" {
            emit_edges = false;
        } else {
            paths.push(a);
        }
    }
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for path in &paths {
        if let Err(e) = process_mesh(path, emit_edges, &mut out) {
            eprintln!("warn: {path}: {e}");
        }
    }
    let _ = out.flush();
}
