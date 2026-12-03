//! Multi-stage BVH-exact QEM edge-collapse oracle data collector.
//!
//! For each input mesh, builds the exact reference `TriBvh` on the ORIGINAL full-res mesh,
//! then evaluates candidate edge collapses at 3 trajectory stages (100%, 50%, 25% tris)
//! using exact LIVE 1-ring features and exact MARGINAL BVH error `(after - before)` +
//! local volume drift + sliver penalty.
//!
//! Output CSV per row:
//!   `group_id,log_mult,true_err,f0,f1,...,f13`

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};

use hullyeah_core::bvh::TriBvh;
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::math::{SymMat4, Vec3};
use hullyeah_core::mesh::Mesh;
use hullyeah_core::qem_policy::extract_live_qem_features;
use hullyeah_core::repair::{decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld};

fn eval_stage(
    mesh: &Mesh,
    ref_bvh: &TriBvh,
    diag: f64,
    group_id: usize,
    max_edges: usize,
    out: &mut BufWriter<io::StdoutLock>,
) {
    let nv = mesh.verts.len();
    let nt = mesh.tris.len();
    if nt < 60 {
        return;
    }
    let diag3 = diag * diag * diag;

    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut quadrics = vec![SymMat4::zero(); nv];
    let mut edge_cnt: HashMap<(usize, usize), usize> = HashMap::with_capacity(nt * 2);

    for (ti, &t) in mesh.tris.iter().enumerate() {
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let n = (b - a).cross(c - a).norm();
        if n.len_sq() > 1e-12 {
            let d = -n.dot(a);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d);
            for &vi in &t {
                quadrics[vi] = quadrics[vi].add(&q);
            }
        }
        for &vi in &t {
            vert_tris[vi].push(ti);
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(k).or_insert(0) += 1;
        }
    }

    let mut is_b = vec![false; nv];
    for (&(u, v), &cnt) in &edge_cnt {
        if cnt == 1 {
            is_b[u] = true;
            is_b[v] = true;
            let e = (mesh.verts[v] - mesh.verts[u]).norm();
            let up = if e.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
            let n = e.cross(up).norm();
            let d = -n.dot(mesh.verts[u]);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d).scale(25.0);
            quadrics[u] = quadrics[u].add(&q);
            quadrics[v] = quadrics[v].add(&q);
        }
    }

    let tri_alive = vec![true; nt];
    let mut edges: Vec<(usize, usize)> = edge_cnt.keys().copied().collect();
    edges.sort_unstable();
    let step = (edges.len() / max_edges.max(1)).max(1);

    for &(u, v) in edges.iter().step_by(step) {
        if is_b[u] != is_b[v] {
            continue;
        }
        let pu = mesh.verts[u];
        let pv = mesh.verts[v];
        let mid = (pu + pv) * 0.5;
        let q = quadrics[u].add(&quadrics[v]);
        let (pos, raw_cost) = if let Some(opt) = q.solve_optimal() {
            let edge_len = (pv - pu).len().max(1e-6);
            if (opt - mid).len() <= edge_len * 1.5 {
                (opt, q.eval(opt).max(0.0))
            } else {
                let c0 = q.eval(pu).max(0.0);
                let c1 = q.eval(pv).max(0.0);
                let cm = q.eval(mid).max(0.0);
                if cm <= c0 && cm <= c1 { (mid, cm) } else if c0 <= c1 { (pu, c0) } else { (pv, c1) }
            }
        } else {
            let c0 = q.eval(pu).max(0.0);
            let c1 = q.eval(pv).max(0.0);
            let cm = q.eval(mid).max(0.0);
            if cm <= c0 && cm <= c1 { (mid, cm) } else if c0 <= c1 { (pu, c0) } else { (pv, c1) }
        };

        let Some(feat) = extract_live_qem_features(
            &mesh.verts,
            &mesh.tris,
            &tri_alive,
            &vert_tris,
            u,
            v,
            pos,
            raw_cost,
            diag,
            is_b[u] || is_b[v],
        ) else {
            continue;
        };

        // Gather surviving 1-ring triangles of u and v
        let mut ring: HashSet<usize> = HashSet::new();
        let mut vol_before = 0.0_f64;
        for &ti in vert_tris[u].iter().chain(vert_tris[v].iter()) {
            let t = mesh.tris[ti];
            let has_u = t[0] == u || t[1] == u || t[2] == u;
            let has_v = t[0] == v || t[1] == v || t[2] == v;
            if has_u && has_v {
                let a = mesh.verts[t[0]] - mid;
                let b = mesh.verts[t[1]] - mid;
                let c = mesh.verts[t[2]] - mid;
                vol_before += a.dot(b.cross(c)) / 6.0;
            } else {
                ring.insert(ti);
            }
        }
        // Each shared tri was visited twice (once in u, once in v)
        vol_before *= 0.5;
        if ring.is_empty() {
            continue;
        }

        // Measure EXACT marginal BVH error (post-collapse minus pre-collapse) on surviving 1-ring!
        let mut sq_before = 0.0_f64;
        let mut sq_after = 0.0_f64;
        let mut max_before = 0.0_f64;
        let mut max_after = 0.0_f64;
        let mut norm_before = 0.0_f64;
        let mut norm_after = 0.0_f64;
        let mut area_b_sum = 0.0_f64;
        let mut area_a_sum = 0.0_f64;
        let mut n_samples = 0usize;
        let mut vol_after = 0.0_f64;

        for &ti in &ring {
            let t = mesh.tris[ti];
            let oa = mesh.verts[t[0]];
            let ob = mesh.verts[t[1]];
            let oc = mesh.verts[t[2]];
            vol_before += (oa - mid).dot((ob - mid).cross(oc - mid)) / 6.0;

            let old_cr = (ob - oa).cross(oc - oa);
            let old_len = old_cr.len();
            let old_a = 0.5 * old_len;
            let old_n = if old_len > 1e-14 { old_cr / old_len } else { Vec3::ZERO };

            let p0 = if t[0] == u || t[0] == v { pos } else { oa };
            let p1 = if t[1] == u || t[1] == v { pos } else { ob };
            let p2 = if t[2] == u || t[2] == v { pos } else { oc };
            vol_after += (p0 - mid).dot((p1 - mid).cross(p2 - mid)) / 6.0;

            let new_cr = (p1 - p0).cross(p2 - p0);
            let new_len = new_cr.len();
            let new_a = 0.5 * new_len;
            let new_n = if new_len > 1e-14 { new_cr / new_len } else { Vec3::ZERO };

            let old_pts = [(oa + ob + oc) * (1.0 / 3.0), (oa + ob) * 0.5, (oa + oc) * 0.5];
            let new_pts = [(p0 + p1 + p2) * (1.0 / 3.0), (p0 + p1) * 0.5, (p0 + p2) * 0.5];

            for k in 0..3 {
                if let Some((_, ref_n, _, d2)) = ref_bvh.closest_point(old_pts[k]) {
                    let d = d2.sqrt();
                    sq_before += d2 * old_a;
                    if d > max_before { max_before = d; }
                    norm_before += old_a * (1.0 - old_n.dot(ref_n).clamp(-1.0, 1.0));
                    area_b_sum += old_a;
                }
                if let Some((_, ref_n, _, d2)) = ref_bvh.closest_point(new_pts[k]) {
                    let d = d2.sqrt();
                    sq_after += d2 * new_a;
                    if d > max_after { max_after = d; }
                    norm_after += new_a * (1.0 - new_n.dot(ref_n).clamp(-1.0, 1.0));
                    area_a_sum += new_a;
                    n_samples += 1;
                }
            }
        }
        if n_samples == 0 || area_a_sum < 1e-14 {
            continue;
        }
        if let Some((_, _, _, d2)) = ref_bvh.closest_point(pos) {
            max_after = max_after.max(d2.sqrt());
        }

        let diag2 = diag * diag;
        let _ = area_b_sum;
        let d_rms_global = ((sq_after - sq_before).max(0.0) / (diag2 * diag2)).sqrt();
        let d_max = ((max_after - max_before) / diag).max(0.0);
        let d_norm_global = ((norm_after - norm_before).max(0.0) / diag2).sqrt();
        let vol_drift = (vol_after - vol_before).abs() / diag3;

        let true_lin = d_rms_global + 0.25 * d_max + 0.015 * d_norm_global + 0.40 * vol_drift;
        let true_log_err = (true_lin * true_lin + 1e-10).ln();
        let base_log_qem = (raw_cost / diag2 + 1e-10).ln();

        let _ = write!(out, "{group_id},{true_log_err:.5},{base_log_qem:.5},{true_lin:.6}");
        for f in feat {
            let _ = write!(out, ",{f:.5}");
        }
        let _ = writeln!(out);
    }
}

fn process_mesh(path: &str, group_id: usize, out: &mut BufWriter<io::StdoutLock>) -> Result<(), String> {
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
    fill_holes(&mut mesh, 64);
    fix_normals(&mut mesh);
    normalize(&mut mesh, Some(1.0), true, true);

    let nt0 = mesh.tris.len();
    if nt0 < 120 {
        return Ok(());
    }
    let diag = mesh.aabb().size().len().max(1e-5);
    let ref_bvh = TriBvh::build(&mesh);

    // Sample 3 trajectory stages against the ORIGINAL full-res BVH:
    // Stage 0 (100% tris), Stage 1 (50% tris), Stage 2 (25% tris)
    eval_stage(&mesh, &ref_bvh, diag, group_id * 3, 120, out);

    let t1 = (nt0 / 2).max(160);
    if nt0 > t1 + 20 {
        decimate_qem(&mut mesh, t1);
        eval_stage(&mesh, &ref_bvh, diag, group_id * 3 + 1, 100, out);
    }

    let t2 = (nt0 / 4).max(120);
    if mesh.tris.len() > t2 + 20 {
        decimate_qem(&mut mesh, t2);
        eval_stage(&mesh, &ref_bvh, diag, group_id * 3 + 2, 100, out);
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (idx, path) in args.iter().enumerate() {
        let _ = process_mesh(path, idx, &mut out);
    }
    let _ = out.flush();
}
