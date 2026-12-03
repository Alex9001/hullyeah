//! Exact bidirectional BVH geometric fidelity evaluator for aggressive QEM decimation.
//! Compares decimated meshes against the original high-poly mesh:
//!   - Bidirectional RMS surface distance (% of bbox diag)
//!   - P95 & Max Hausdorff surface deviation (% of bbox diag)
//!   - Mean surface normal angle error (degrees)
//!   - Relative volume drift (%)
//!
//! Usage: `qem_eval <target_tris> <mesh1> [mesh2 ...]` -> JSON summary on stdout.

use std::env;
use std::fs;

use hullyeah_core::bvh::TriBvh;
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::math::Vec3;
use hullyeah_core::mesh::Mesh;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld,
};

fn sample_mesh_surface(mesh: &Mesh, max_tris: usize) -> Vec<(Vec3, Vec3)> {
    let step = (mesh.tris.len() / max_tris.max(1)).max(1);
    let mut pts = Vec::with_capacity(mesh.tris.len().min(max_tris) * 4);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        if ti % step != 0 {
            continue;
        }
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let n = (b - a).cross(c - a).norm();
        if n.len_sq() < 1e-12 {
            continue;
        }
        pts.push(((a + b + c) * (1.0 / 3.0), n));
        pts.push(((a + b) * 0.5, n));
        pts.push(((b + c) * 0.5, n));
        pts.push(((c + a) * 0.5, n));
    }
    pts
}

fn eval_one(path: &str, target_tris: usize) -> Option<(f64, f64, f64, f64, f64)> {
    let bytes = fs::read(path).ok()?;
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let mut high = match ext.as_str() {
        "glb" => parse_glb(&bytes, "m").ok()?,
        "stl" => parse_stl(&bytes, "m").ok()?,
        "obj" => parse_obj(std::str::from_utf8(&bytes).ok()?, "m").ok()?,
        _ => return None,
    };
    weld(&mut high, 1e-4);
    repair_non_manifold(&mut high);
    prune_components(&mut high, Some(1), 0.0);
    fix_normals(&mut high);
    fill_holes(&mut high, 96);
    normalize(&mut high, Some(1.5), true, true);

    // Only benchmark meshes that actually require meaningful decimation (> target_tris * 1.25)
    if high.tris.len() <= (target_tris * 5) / 4 {
        return None;
    }
    let diag = high.aabb().size().len().max(1e-5);
    let vol_hi = high.signed_volume().abs().max(1e-9);

    let mut low = high.clone();
    decimate_qem(&mut low, target_tris);
    let vol_lo = low.signed_volume().abs();
    let vol_err_pct = ((vol_lo - vol_hi).abs() / vol_hi) * 100.0;

    let bvh_hi = TriBvh::build(&high);
    let bvh_lo = TriBvh::build(&low);

    let s_hi = sample_mesh_surface(&high, 400);
    let s_lo = sample_mesh_surface(&low, 400);

    let mut dists: Vec<f64> = Vec::with_capacity(s_hi.len() + s_lo.len());
    let mut d2_sum = 0.0;
    let mut n_deg_sum = 0.0;
    let mut n_cnt = 0usize;

    for &(p, n) in &s_hi {
        if let Some((_, rn, _, d2)) = bvh_lo.closest_point(p) {
            let d = d2.sqrt() / diag * 100.0;
            dists.push(d);
            d2_sum += d * d;
            n_deg_sum += n.dot(rn).abs().clamp(0.0, 1.0).acos().to_degrees();
            n_cnt += 1;
        }
    }
    for &(p, n) in &s_lo {
        if let Some((_, rn, _, d2)) = bvh_hi.closest_point(p) {
            let d = d2.sqrt() / diag * 100.0;
            dists.push(d);
            d2_sum += d * d;
            n_deg_sum += n.dot(rn).abs().clamp(0.0, 1.0).acos().to_degrees();
            n_cnt += 1;
        }
    }
    if dists.is_empty() {
        return None;
    }
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rms = (d2_sum / dists.len() as f64).sqrt();
    let p95 = dists[(dists.len() * 95) / 100];
    let max_d = *dists.last().unwrap();
    let norm_deg = n_deg_sum / n_cnt.max(1) as f64;
    Some((rms, p95, max_d, norm_deg, vol_err_pct))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: qem_eval <target_tris> <mesh1> [mesh2 ...]");
        std::process::exit(2);
    }
    let target_tris: usize = args[0].parse().expect("target_tris");
    let mut rms_v = Vec::new();
    let mut p95_v = Vec::new();
    let mut max_v = Vec::new();
    let mut nrm_v = Vec::new();
    let mut vol_v = Vec::new();

    for path in &args[1..] {
        if let Some((rms, p95, mx, nd, ve)) = eval_one(path, target_tris) {
            rms_v.push(rms);
            p95_v.push(p95);
            max_v.push(mx);
            nrm_v.push(nd);
            vol_v.push(ve);
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!(
        "{{\"evaluated\":{},\"target_tris\":{},\"rms_pct_diag\":{:.4},\"p95_pct_diag\":{:.4},\"max_pct_diag\":{:.4},\"normal_err_deg\":{:.3},\"vol_err_pct\":{:.3}}}",
        rms_v.len(),
        target_tris,
        mean(&rms_v),
        mean(&p95_v),
        mean(&max_v),
        mean(&nrm_v),
        mean(&vol_v),
    );
}
