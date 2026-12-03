//! 64-spp Cosine-Weighted Hemisphere BVH Ground-Truth AO Oracle for `ao_policy.rs`.
//!
//! For each input mesh, builds the exact high-poly `TriBvh` and `SdfGrid(48)`, generates a
//! realistic decimated low-poly companion so `n_hi · n_low` matches real `bake_maps` usage,
//! and outputs CSV rows:
//!   `mesh_id,gt_ao_64spp,baseline_fast_sdf_ao,f0,f1,...,f15`

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};

use hullyeah_core::ao_policy::extract_ao_features;
use hullyeah_core::bake::SdfGrid;
use hullyeah_core::bvh::TriBvh;
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::math::Vec3;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld,
};

fn fibonacci_cosine_hemisphere(n: usize) -> Vec<Vec3> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut dirs = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64;
        let r = u.sqrt();
        let theta = golden * i as f64;
        let z = (1.0 - u).max(1e-6).sqrt();
        dirs.push(Vec3::new(r * theta.cos(), r * theta.sin(), z).norm());
    }
    dirs
}

fn baseline_fast_sdf_ao(
    sdf: &SdfGrid,
    bvh: &TriBvh,
    p_hi: Vec3,
    n_hi: Vec3,
    ao_radius: f64,
    ray_eps: f64,
    contact_dirs: &[Vec3],
    seed: usize,
) -> f64 {
    const SDF_TAPS: [f64; 4] = [0.142857, 0.428571, 0.714286, 1.0];
    const SDF_WEIGHTS: [f64; 4] = [1.0, 0.816667, 0.633333, 0.45];
    const SDF_WEIGHT_SUM: f64 = 2.9;
    let bias = sdf.voxel * 0.35;
    let mut occ_weighted = 0.0;
    for k in 0..4 {
        let r = SDF_TAPS[k] * ao_radius;
        let d = sdf.sample(p_hi + n_hi * r);
        let occ = ((r - d - bias) / r).clamp(0.0, 1.0);
        occ_weighted += SDF_WEIGHTS[k] * occ;
    }
    let sdf_ao = (1.0 - 0.92 * occ_weighted / SDF_WEIGHT_SUM).clamp(0.0, 1.0);
    let contact_r = (sdf.voxel * 2.0).min(ao_radius * 0.30);
    let empty_probe = sdf.sample(p_hi + n_hi * contact_r);
    if sdf_ao >= 0.98 || empty_probe >= contact_r * 0.82 {
        return sdf_ao;
    }
    let ao_orig = p_hi + n_hi * ray_eps;
    let up = if n_hi.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let ao_t = up.cross(n_hi).norm();
    let ao_b = n_hi.cross(ao_t).norm();
    let spin = ((seed.wrapping_mul(73856093) ^ (seed >> 3).wrapping_mul(19349663)) & 0xFFFF) as f64
        * (std::f64::consts::TAU / 65536.0);
    let (ss, cs) = spin.sin_cos();
    let mut hits = 0usize;
    for d in contact_dirs {
        let rx = d.x * cs - d.y * ss;
        let ry = d.x * ss + d.y * cs;
        let world_dir = (ao_t * rx + ao_b * ry + n_hi * d.z).norm();
        if bvh.any_hit(ao_orig, world_dir, ray_eps, contact_r * 1.5) {
            hits += 1;
        }
    }
    let contact_ao = 1.0 - (hits as f64 / contact_dirs.len() as f64);
    sdf_ao.min(0.55 * sdf_ao + 0.45 * contact_ao)
}

fn process_mesh(
    path: &str,
    mesh_id: usize,
    gt_dirs: &[Vec3],
    contact_dirs: &[Vec3],
    out: &mut BufWriter<io::StdoutLock>,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let mut high = match ext.as_str() {
        "glb" => parse_glb(&bytes, "m")?,
        "stl" => parse_stl(&bytes, "m")?,
        "obj" => parse_obj(std::str::from_utf8(&bytes).map_err(|_| "utf8")?, "m")?,
        _ => return Err(format!("unsupported ext {ext}")),
    };

    weld(&mut high, 1e-4);
    repair_non_manifold(&mut high);
    prune_components(&mut high, Some(1), 0.0);
    fix_normals(&mut high);
    fill_holes(&mut high, 96);
    fix_normals(&mut high);
    normalize(&mut high, Some(1.5), true, true);
    if high.tris.len() < 24 {
        return Ok(());
    }

    let mut low = high.clone();
    if low.tris.len() > 300 {
        let target = (low.tris.len() / 2).clamp(160, 600);
        decimate_qem(&mut low, target);
    }

    let bb = low.aabb();
    let diag = bb.size().len().max(1e-4);
    let ao_radius = diag * 0.40;
    let ray_eps = diag * 4.0e-3;
    let max_ray_dist = diag * 0.08;

    let bvh = TriBvh::build(&high);
    let sdf = SdfGrid::build(&high, 48);

    // Smooth vertex normals on low-poly mesh
    let mut low_vnorms = vec![Vec3::ZERO; low.verts.len()];
    for &t in &low.tris {
        let n = (low.verts[t[1]] - low.verts[t[0]]).cross(low.verts[t[2]] - low.verts[t[0]]);
        low_vnorms[t[0]] = low_vnorms[t[0]] + n;
        low_vnorms[t[1]] = low_vnorms[t[1]] + n;
        low_vnorms[t[2]] = low_vnorms[t[2]] + n;
    }
    for n in &mut low_vnorms {
        *n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
    }

    // Sample up to ~900 surface points across low-poly triangles projected onto high-poly
    let max_tris = 300usize;
    let step = (low.tris.len() / max_tris.max(1)).max(1);
    const BARY_SAMPLES: [[f64; 3]; 3] = [
        [0.3333333, 0.3333333, 0.3333334],
        [0.65, 0.20, 0.15],
        [0.15, 0.65, 0.20],
    ];

    let mut sample_idx = 0usize;
    for (ti, &t) in low.tris.iter().enumerate() {
        if ti % step != 0 {
            continue;
        }
        let p0 = low.verts[t[0]];
        let p1 = low.verts[t[1]];
        let p2 = low.verts[t[2]];
        let n0 = low_vnorms[t[0]];
        let n1 = low_vnorms[t[1]];
        let n2 = low_vnorms[t[2]];

        for b in &BARY_SAMPLES {
            sample_idx += 1;
            let pos = p0 * b[0] + p1 * b[1] + p2 * b[2];
            let n_low_raw = n0 * b[0] + n1 * b[1] + n2 * b[2];
            let n_low = if n_low_raw.len_sq() > 1e-18 { n_low_raw.norm() } else { Vec3::new(0.0, 0.0, 1.0) };

            // Exact same high-to-low surface projection as `bake.rs`
            let ray_start = pos + n_low * max_ray_dist;
            let ray_dir = n_low * -1.0;
            let (p_hi, n_hi) = if let Some((dist, nh, _, _)) = bvh.ray_hit_bary(ray_start, ray_dir, 0.0, max_ray_dist * 2.0) {
                if nh.dot(n_low) > 0.05 {
                    (ray_start + ray_dir * dist, nh)
                } else if let Some((pt, nh2, _, _, _)) = bvh.closest_point_bary(pos) {
                    (pt, if nh2.dot(n_low) >= 0.0 { nh2 } else { nh2 * -1.0 })
                } else {
                    (pos, n_low)
                }
            } else if let Some((pt, nh2, _, _, _)) = bvh.closest_point_bary(pos) {
                (pt, if nh2.dot(n_low) >= 0.0 { nh2 } else { nh2 * -1.0 })
            } else {
                (pos, n_low)
            };

            // 64-spp exact cosine-weighted hemisphere BVH Monte Carlo ground truth
            let ao_orig = p_hi + n_hi * ray_eps;
            let up = if n_hi.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
            let ao_t = up.cross(n_hi).norm();
            let ao_b = n_hi.cross(ao_t).norm();
            let spin = ((sample_idx.wrapping_mul(73856093) ^ mesh_id.wrapping_mul(19349663)) & 0xFFFF) as f64
                * (std::f64::consts::TAU / 65536.0);
            let (ss, cs) = spin.sin_cos();
            let mut hits = 0usize;
            for d in gt_dirs {
                let rx = d.x * cs - d.y * ss;
                let ry = d.x * ss + d.y * cs;
                let world_dir = (ao_t * rx + ao_b * ry + n_hi * d.z).norm();
                if bvh.any_hit(ao_orig, world_dir, ray_eps * 0.5, ao_radius) {
                    hits += 1;
                }
            }
            let gt_ao = 1.0 - (hits as f64 / gt_dirs.len() as f64);
            let base_ao = baseline_fast_sdf_ao(&sdf, &bvh, p_hi, n_hi, ao_radius, ray_eps, contact_dirs, sample_idx);
            let feat = extract_ao_features(&sdf, &bb, p_hi, n_hi, n_low, ao_radius);

            let _ = write!(out, "{mesh_id},{gt_ao:.5},{base_ao:.5}");
            for f in feat {
                let _ = write!(out, ",{f:.5}");
            }
            let _ = writeln!(out);
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let gt_dirs = fibonacci_cosine_hemisphere(64);
    let contact_dirs = fibonacci_cosine_hemisphere(6);
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (idx, path) in args.iter().enumerate() {
        let _ = process_mesh(path, idx, &gt_dirs, &contact_dirs, &mut out);
    }
    let _ = out.flush();
}
