//! Pure-Rust Botsch-Kobbelt incremental isotropic remeshing with BVH surface re-projection.

use std::collections::{HashMap, HashSet};
use crate::bvh::TriBvh;
use crate::math::Vec3;
use crate::mesh::Mesh;

/// Regularizes a watertight triangle mesh toward uniform isotropic triangles near `target_tris`:
/// split long edges (> 4/3 L), collapse short edges (< 4/5 L, link-condition safe),
/// flip edges for valence-6 regularity, and tangentially smooth + project onto the reference BVH.
pub fn remesh_isotropic(mesh: &mut Mesh, target_tris: usize, iters: usize) {
    if mesh.tris.len() < 4 || target_tris < 12 {
        return;
    }
    let ref_bvh = TriBvh::build(mesh);
    let area = mesh.surface_area().max(1e-8);
    let target_l = (4.0 * area / (3.0_f64.sqrt() * target_tris as f64)).sqrt().max(1e-5);
    let hi_len = target_l * (4.0 / 3.0);
    let lo_len = target_l * (4.0 / 5.0);
    let iters = iters.clamp(1, 8);

    for _ in 0..iters {
        split_long_edges(mesh, hi_len, target_tris.saturating_mul(3).max(64));
        collapse_short_edges(mesh, lo_len, target_tris.min(mesh.tris.len()).max(12));
        flip_for_valence(mesh);
        tangential_smooth_and_project(mesh, &ref_bvh, 0.35);
    }

    mesh.uvs.clear();
    mesh.colors.clear();
    crate::repair::compact_unused_verts(mesh);
}

/// Cos(35°) threshold for sharp crease feature preservation during remeshing.
const CREASE_COS: f64 = 0.819152;

#[inline]
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn split_long_edges(mesh: &mut Mesh, max_len: f64, tri_cap: usize) {
    let max_len_sq = max_len * max_len;
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(mesh.tris.len() * 2);
    for (fi, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edge_faces.entry(edge_key(u, v)).or_default().push(fi);
        }
    }

    let mut long_edges: Vec<((usize, usize), f64)> = edge_faces
        .iter()
        .filter_map(|(&(u, v), fs)| {
            if fs.len() != 2 {
                return None;
            }
            let d2 = (mesh.verts[v] - mesh.verts[u]).len_sq();
            if d2 > max_len_sq { Some(((u, v), d2)) } else { None }
        })
        .collect();
    long_edges.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Track touched faces in this sweep so each face is split at most once per pass (preserves manifoldness!)
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let mut touched = vec![false; mesh.tris.len()];
    let mut additions: Vec<[usize; 3]> = Vec::new();
    let mut add_mats: Vec<u16> = Vec::new();
    let mut add_parts: Vec<u16> = Vec::new();

    for ((u, v), _) in long_edges {
        if mesh.tris.len() + additions.len() >= tri_cap {
            break;
        }
        let Some(fs) = edge_faces.get(&(u, v)) else { continue };
        if fs.len() != 2 { continue; }
        let f0 = fs[0];
        let f1 = fs[1];
        if touched[f0] || touched[f1] { continue; }

        let mid_idx = mesh.verts.len();
        let mid_pos = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        mesh.verts.push(mid_pos);

        let split_tri = |t: [usize; 3]| -> Option<([usize; 3], [usize; 3])> {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                let c = t[(k + 2) % 3];
                if edge_key(a, b) == (u, v) {
                    return Some(([a, mid_idx, c], [mid_idx, b, c]));
                }
            }
            None
        };

        let Some((t0a, t0b)) = split_tri(mesh.tris[f0]) else { continue };
        let Some((t1a, t1b)) = split_tri(mesh.tris[f1]) else { continue };
        mesh.tris[f0] = t0a;
        mesh.tris[f1] = t1a;
        additions.push(t0b);
        additions.push(t1b);
        if keep_mats {
            add_mats.push(mesh.tri_mat[f0]);
            add_mats.push(mesh.tri_mat[f1]);
        }
        if keep_parts {
            add_parts.push(mesh.tri_part[f0]);
            add_parts.push(mesh.tri_part[f1]);
        }
        touched[f0] = true;
        touched[f1] = true;
    }

    mesh.tris.extend(additions);
    if keep_mats {
        mesh.tri_mat.extend(add_mats);
    }
    if keep_parts {
        mesh.tri_part.extend(add_parts);
    }
}

fn collapse_short_edges(mesh: &mut Mesh, min_len: f64, min_tris: usize) {
    let min_len_sq = min_len * min_len;
    let n_v = mesh.verts.len();
    let mut v_faces: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    let mut f_alive = vec![true; mesh.tris.len()];
    let mut v_alive = vec![true; n_v];
    let mut active_tris = mesh.tris.len();

    for (fi, &t) in mesh.tris.iter().enumerate() {
        v_faces[t[0]].push(fi);
        v_faces[t[1]].push(fi);
        v_faces[t[2]].push(fi);
    }

    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(mesh.tris.len() * 2);
    for &t in &mesh.tris {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = edge_key(u, v);
            if seen.insert(k) {
                let d2 = (mesh.verts[k.1] - mesh.verts[k.0]).len_sq();
                if d2 < min_len_sq {
                    candidates.push((d2, k.0, k.1));
                }
            }
        }
    }
    candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    for (_, u, v) in candidates {
        if active_tris <= min_tris {
            break;
        }
        if !v_alive[u] || !v_alive[v] {
            continue;
        }
        if (mesh.verts[v] - mesh.verts[u]).len_sq() >= min_len_sq {
            continue;
        }

        // Gather live incident faces
        let fu: Vec<usize> = v_faces[u].iter().copied().filter(|&f| f_alive[f]).collect();
        let fv: Vec<usize> = v_faces[v].iter().copied().filter(|&f| f_alive[f]).collect();
        let shared: Vec<usize> = fu.iter().copied().filter(|f| fv.contains(f)).collect();
        if shared.len() != 2 {
            continue;
        }
        // Protect multi-material & multi-part seam edges from collapsing across different materials/parts
        if (keep_mats && mesh.tri_mat[shared[0]] != mesh.tri_mat[shared[1]])
            || (keep_parts && mesh.tri_part[shared[0]] != mesh.tri_part[shared[1]])
        {
            continue;
        }

        // Link condition: |N(u) ∩ N(v)| == 2
        let mut nu: HashSet<usize> = HashSet::new();
        for &fi in &fu {
            for &x in &mesh.tris[fi] {
                if x != u { nu.insert(x); }
            }
        }
        let mut nv: HashSet<usize> = HashSet::new();
        for &fi in &fv {
            for &x in &mesh.tris[fi] {
                if x != v { nv.insert(x); }
            }
        }
        let common: Vec<usize> = nu.intersection(&nv).copied().collect();
        if common.len() != 2 {
            continue;
        }

        // Preserve minimum vertex degree >= 3 for shared opposite vertices
        let deg_ok = common.iter().all(|&w| {
            let mut nbrs: HashSet<usize> = HashSet::new();
            for &fi in &v_faces[w] {
                if f_alive[fi] {
                    for &x in &mesh.tris[fi] {
                        if x != w { nbrs.insert(x); }
                    }
                }
            }
            nbrs.len() >= 4
        });
        if !deg_ok {
            continue;
        }

        // Check normal continuity when moving merged vertex to midpoint
        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        let mut fold = false;
        for &fi in fu.iter().chain(fv.iter()) {
            if shared.contains(&fi) {
                continue;
            }
            let t = mesh.tris[fi];
            let old_n = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
            let p0 = if t[0] == u || t[0] == v { mid } else { mesh.verts[t[0]] };
            let p1 = if t[1] == u || t[1] == v { mid } else { mesh.verts[t[1]] };
            let p2 = if t[2] == u || t[2] == v { mid } else { mesh.verts[t[2]] };
            let new_n = (p1 - p0).cross(p2 - p0);
            let o2 = old_n.len_sq();
            let n2 = new_n.len_sq();
            if n2 < 1e-20 || (o2 > 1e-20 && old_n.dot(new_n) <= 0.25 * (o2 * n2).sqrt()) {
                fold = true;
                break;
            }
        }
        if fold {
            continue;
        }

        // Perform collapse v -> u
        mesh.verts[u] = mid;
        v_alive[v] = false;
        for &sf in &shared {
            f_alive[sf] = false;
            active_tris -= 1;
        }
        for &fi in &fv {
            if !f_alive[fi] { continue; }
            for x in &mut mesh.tris[fi] {
                if *x == v { *x = u; }
            }
            v_faces[u].push(fi);
        }
        v_faces[v].clear();
    }

    mesh.tris = mesh
        .tris
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| if f_alive[i] { Some(t) } else { None })
        .collect();
    if keep_mats {
        mesh.tri_mat = mesh
            .tri_mat
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| if f_alive[i] { Some(m) } else { None })
            .collect();
    }
    if keep_parts {
        mesh.tri_part = mesh
            .tri_part
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| if f_alive[i] { Some(p) } else { None })
            .collect();
    }
}

fn flip_for_valence(mesh: &mut Mesh) {
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let n_v = mesh.verts.len();
    let mut deg: Vec<isize> = vec![0; n_v];
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(mesh.tris.len() * 2);

    for (fi, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = edge_key(u, v);
            let entry = edge_faces.entry(k).or_default();
            if entry.is_empty() {
                deg[k.0] += 1;
                deg[k.1] += 1;
            }
            entry.push(fi);
        }
    }

    let keys: Vec<(usize, usize)> = edge_faces.keys().copied().collect();
    let mut touched = vec![false; mesh.tris.len()];

    for (u, v) in keys {
        let Some(fs) = edge_faces.get(&(u, v)) else { continue };
        if fs.len() != 2 { continue; }
        let f0 = fs[0];
        let f1 = fs[1];
        if touched[f0] || touched[f1] { continue; }
        // Never flip edges separating different PBR materials or named assembly parts
        if (keep_mats && mesh.tri_mat[f0] != mesh.tri_mat[f1])
            || (keep_parts && mesh.tri_part[f0] != mesh.tri_part[f1])
        {
            continue;
        }

        let t0 = mesh.tris[f0];
        let t1 = mesh.tris[f1];

        // Find directed orientation (a, b, opp) for each triangle along edge (u, v)
        let find_opp = |t: [usize; 3]| -> Option<(usize, usize, usize)> {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                let c = t[(k + 2) % 3];
                if edge_key(a, b) == (u, v) {
                    return Some((a, b, c));
                }
            }
            None
        };
        let Some((a0, b0, c0)) = find_opp(t0) else { continue };
        let Some((a1, b1, c1)) = find_opp(t1) else { continue };
        // Must have opposite directed edge across manifold edge
        if !(a0 == b1 && b0 == a1) || c0 == c1 {
            continue;
        }
        // Do not flip if diagonal (c0, c1) already exists!
        if edge_faces.contains_key(&edge_key(c0, c1)) {
            continue;
        }

        let dev_before = (deg[a0] - 6).abs() + (deg[b0] - 6).abs() + (deg[c0] - 6).abs() + (deg[c1] - 6).abs();
        let dev_after = (deg[a0] - 7).abs() + (deg[b0] - 7).abs() + (deg[c0] - 5).abs() + (deg[c1] - 5).abs();
        if dev_after >= dev_before {
            continue;
        }

        // Check geometric normal quality of flipped triangles: [a0, c1, c0] and [b0, c0, c1]
        let old_n0 = (mesh.verts[b0] - mesh.verts[a0]).cross(mesh.verts[c0] - mesh.verts[a0]);
        let old_n1 = (mesh.verts[a0] - mesh.verts[b0]).cross(mesh.verts[c1] - mesh.verts[b0]);
        // Protect sharp crease edges (dihedral angle > 35°) from edge flips
        if old_n0.norm().dot(old_n1.norm()) < CREASE_COS {
            continue;
        }
        let new_n0 = (mesh.verts[c1] - mesh.verts[a0]).cross(mesh.verts[c0] - mesh.verts[a0]);
        let new_n1 = (mesh.verts[c0] - mesh.verts[b0]).cross(mesh.verts[c1] - mesh.verts[b0]);
        let min_area2 = 1e-16;
        if new_n0.len_sq() < min_area2 || new_n1.len_sq() < min_area2 {
            continue;
        }
        let avg_old = (old_n0.norm() + old_n1.norm()).norm();
        if new_n0.norm().dot(avg_old) < 0.35 || new_n1.norm().dot(avg_old) < 0.35 {
            continue;
        }

        mesh.tris[f0] = [a0, c1, c0];
        mesh.tris[f1] = [b0, c0, c1];
        deg[a0] -= 1;
        deg[b0] -= 1;
        deg[c0] += 1;
        deg[c1] += 1;
        touched[f0] = true;
        touched[f1] = true;
    }
}

fn tangential_smooth_and_project(mesh: &mut Mesh, ref_bvh: &TriBvh, lambda: f64) {
    let n_v = mesh.verts.len();
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    let mut v_norms = vec![Vec3::ZERO; n_v];
    let mut edge_faces: HashMap<(usize, usize), Vec<Vec3>> = HashMap::with_capacity(mesh.tris.len() * 2);

    for &t in &mesh.tris {
        let n = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        let n_unit = n.norm();
        v_norms[t[0]] = v_norms[t[0]] + n;
        v_norms[t[1]] = v_norms[t[1]] + n;
        v_norms[t[2]] = v_norms[t[2]] + n;
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            nbrs[a].push(b);
            nbrs[b].push(a);
            edge_faces.entry(edge_key(a, b)).or_default().push(n_unit);
        }
    }

    // Identify boundary vertices (pinned) and crease vertices (1D-smoothed along crease or pinned at corners)
    let mut is_boundary = vec![false; n_v];
    let mut crease_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_v];
    for (&(a, b), ns) in &edge_faces {
        if ns.len() == 1 {
            is_boundary[a] = true;
            is_boundary[b] = true;
        } else if ns.len() == 2 && ns[0].dot(ns[1]) < CREASE_COS {
            crease_nbrs[a].push(b);
            crease_nbrs[b].push(a);
        }
    }

    let mut next_verts = mesh.verts.clone();
    for vi in 0..n_v {
        if nbrs[vi].is_empty() || is_boundary[vi] {
            continue;
        }
        let c_cnt = crease_nbrs[vi].len();
        if c_cnt >= 3 || c_cnt == 1 {
            // Corner or crease endpoint: keep sharp corner pinned
            continue;
        }
        if c_cnt == 2 {
            // Smooth strictly along the 1D crease line between the 2 crease neighbors
            let p0 = mesh.verts[crease_nbrs[vi][0]];
            let p1 = mesh.verts[crease_nbrs[vi][1]];
            let mid = (p0 + p1) * 0.5;
            let tangent = (p1 - p0).norm();
            if tangent.len_sq() > 1e-12 {
                let disp = mid - mesh.verts[vi];
                let slide = tangent * disp.dot(tangent);
                let cand = mesh.verts[vi] + slide * (lambda * 0.5);
                if let Some((proj, _, _, _)) = ref_bvh.closest_point(cand) {
                    next_verts[vi] = proj;
                } else {
                    next_verts[vi] = cand;
                }
            }
            continue;
        }

        nbrs[vi].sort_unstable();
        nbrs[vi].dedup();
        let mut avg = Vec3::ZERO;
        for &nb in &nbrs[vi] {
            avg = avg + mesh.verts[nb];
        }
        avg = avg * (1.0 / nbrs[vi].len() as f64);
        let disp = avg - mesh.verts[vi];
        let n = if v_norms[vi].len_sq() > 1e-18 { v_norms[vi].norm() } else { Vec3::ZERO };
        let tang = disp - n * disp.dot(n);
        let cand = mesh.verts[vi] + tang * lambda;
        if let Some((proj, _, _, _)) = ref_bvh.closest_point(cand) {
            next_verts[vi] = proj;
        } else {
            next_verts[vi] = cand;
        }
    }
    mesh.verts = next_verts;
}
