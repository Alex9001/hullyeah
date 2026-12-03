use std::collections::{HashMap, HashSet};
use crate::math::{Aabb, Vec3};
use crate::mesh::{ConvexHull, HullReport, Mesh};

/// Exact 3D incremental Quickhull (zero external crates).
/// Computes a strictly convex, outward-oriented watertight triangle mesh enclosing `points`,
/// capped at `max_verts` (PhysX/Godot/Unreal `UCX_` compatibility, e.g. `32` vertices/hull).
pub fn compute_convex_hull(points: &[Vec3], max_verts: usize, name: impl Into<String>) -> Option<ConvexHull> {
    let max_verts = max_verts.clamp(4, 256);
    if points.len() < 4 {
        return None;
    }

    // Deduplicate near-identical points
    let mut pts: Vec<Vec3> = Vec::with_capacity(points.len());
    let mut seen: HashSet<(i64, i64, i64)> = HashSet::with_capacity(points.len());
    for &p in points {
        let k = ((p.x * 1e4).round() as i64, (p.y * 1e4).round() as i64, (p.z * 1e4).round() as i64);
        if seen.insert(k) {
            pts.push(p);
        }
    }
    if pts.len() < 4 {
        return None;
    }

    // Step 1: Pick 4 maximally non-coplanar seed points for the initial tetrahedron
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    for (i, p) in pts.iter().enumerate() {
        if p.x < pts[i0].x { i0 = i; }
        if p.x > pts[i1].x { i1 = i; }
    }
    if (pts[i1] - pts[i0]).len_sq() < 1e-10 {
        for (i, &p) in pts.iter().enumerate() {
            if (p - pts[i0]).len_sq() > (pts[i1] - pts[i0]).len_sq() {
                i1 = i;
            }
        }
    }
    let e01 = pts[i1] - pts[i0];
    if e01.len_sq() < 1e-12 {
        return None;
    }

    // Farthest point from line (i0, i1)
    let mut i2 = i0;
    let mut best_d2 = -1.0;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 { continue; }
        let d2 = (p - pts[i0]).cross(e01).len_sq();
        if d2 > best_d2 {
            best_d2 = d2;
            i2 = i;
        }
    }
    if best_d2 < 1e-12 {
        return None;
    }

    // Farthest point from plane (i0, i1, i2)
    let n012 = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).norm();
    let mut i3 = i0;
    let mut best_h = -1.0;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 { continue; }
        let h = (p - pts[i0]).dot(n012).abs();
        if h > best_h {
            best_h = h;
            i3 = i;
        }
    }
    if best_h < 1e-8 {
        return None;
    }

    // Orient tetrahedron so all 4 faces point strictly outward
    let mut faces: Vec<[usize; 3]> = if (pts[i3] - pts[i0]).dot(n012) > 0.0 {
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };

    let face_plane = |f: [usize; 3]| -> (Vec3, f64) {
        let a = pts[f[0]];
        let n = (pts[f[1]] - a).cross(pts[f[2]] - a).norm();
        (n, n.dot(a))
    };

    let mut used_count = 4usize;
    let mut in_hull = vec![false; pts.len()];
    in_hull[i0] = true;
    in_hull[i1] = true;
    in_hull[i2] = true;
    in_hull[i3] = true;

    // Step 2: Incrementally insert the farthest exterior point (up to `max_verts` hull vertices)
    let eps = 1e-5;
    while used_count < max_verts {
        // Precompute planes
        let planes: Vec<(Vec3, f64)> = faces.iter().map(|&f| face_plane(f)).collect();

        // Find globally farthest point outside any face
        let mut best_pt: Option<usize> = None;
        let mut best_dist = eps;
        for (pi, &p) in pts.iter().enumerate() {
            if in_hull[pi] {
                continue;
            }
            let mut max_outside = 0.0_f64;
            for &(n, d) in &planes {
                let dist = n.dot(p) - d;
                if dist > max_outside {
                    max_outside = dist;
                }
            }
            if max_outside > best_dist {
                best_dist = max_outside;
                best_pt = Some(pi);
            }
        }

        let Some(p_idx) = best_pt else { break };
        let p = pts[p_idx];

        // Collect all faces visible from `p`
        let mut visible = vec![false; faces.len()];
        let mut vis_cnt = 0usize;
        for (fi, &(n, d)) in planes.iter().enumerate() {
            if n.dot(p) - d > eps * 0.5 {
                visible[fi] = true;
                vis_cnt += 1;
            }
        }
        if vis_cnt == 0 {
            break;
        }

        // Horizon edges = directed edges of visible faces whose reverse edge is NOT also on a visible face
        let mut vis_edges: HashSet<(usize, usize)> = HashSet::with_capacity(vis_cnt * 3);
        for (fi, &f) in faces.iter().enumerate() {
            if visible[fi] {
                vis_edges.insert((f[0], f[1]));
                vis_edges.insert((f[1], f[2]));
                vis_edges.insert((f[2], f[0]));
            }
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(u, v) in &vis_edges {
            if !vis_edges.contains(&(v, u)) {
                horizon.push((u, v));
            }
        }
        if horizon.len() < 3 {
            break;
        }

        // Keep non-visible faces and stitch horizon edges to `p_idx`
        let mut next_faces = Vec::with_capacity(faces.len() - vis_cnt + horizon.len());
        for (fi, &f) in faces.iter().enumerate() {
            if !visible[fi] {
                next_faces.push(f);
            }
        }
        for (u, v) in horizon {
            next_faces.push([u, v, p_idx]);
        }
        faces = next_faces;
        in_hull[p_idx] = true;
        used_count += 1;
    }

    // Compact hull vertices to only those referenced by surviving faces
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut h_verts: Vec<Vec3> = Vec::new();
    let mut h_tris: Vec<[usize; 3]> = Vec::with_capacity(faces.len());
    let mut bb = Aabb::empty();

    for f in faces {
        let mut nf = [0usize; 3];
        for k in 0..3 {
            let vi = *remap.entry(f[k]).or_insert_with(|| {
                let idx = h_verts.len();
                h_verts.push(pts[f[k]]);
                bb.expand(pts[f[k]]);
                idx
            });
            nf[k] = vi;
        }
        h_tris.push(nf);
    }

    // Verify positive outward volume
    let mut vol6 = 0.0;
    for &t in &h_tris {
        vol6 += h_verts[t[0]].dot(h_verts[t[1]].cross(h_verts[t[2]]));
    }
    if vol6 < 0.0 {
        for t in &mut h_tris {
            t.swap(1, 2);
        }
        vol6 = -vol6;
    }

    Some(ConvexHull {
        name: name.into(),
        verts: h_verts,
        tris: h_tris,
        volume: vol6 / 6.0,
        aabb: bb,
    })
}

/// Partition triangle indices by clipping/sorting against plane `p[axis] = cut`.
/// Returns `(left_tris, right_tris, left_pts, right_pts)` where straddling triangles are
/// clipped cleanly against the cut plane so child hulls fit tight with zero overhang!
fn split_by_plane(
    mesh: &Mesh,
    tri_indices: &[usize],
    axis: usize,
    cut: f64,
) -> (Vec<usize>, Vec<usize>, Vec<Vec3>, Vec<Vec3>) {
    let mut l_tris = Vec::new();
    let mut r_tris = Vec::new();
    let mut l_pts = Vec::new();
    let mut r_pts = Vec::new();

    for &ti in tri_indices {
        let t = mesh.tris[ti];
        let v = [mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]];
        let d = [v[0].get(axis) - cut, v[1].get(axis) - cut, v[2].get(axis) - cut];
        let c_val = (d[0] + d[1] + d[2]) / 3.0;
        if c_val <= 0.0 {
            l_tris.push(ti);
        } else {
            r_tris.push(ti);
        }

        // Exact triangle-plane clipping for tight sub-hull point clouds
        for k in 0..3 {
            let a = v[k];
            let b = v[(k + 1) % 3];
            let da = d[k];
            let db = d[(k + 1) % 3];
            if da <= 0.0 { l_pts.push(a); }
            if da >= 0.0 { r_pts.push(a); }
            if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                let t_lerp = da / (da - db);
                let mid = a + (b - a) * t_lerp;
                l_pts.push(mid);
                r_pts.push(mid);
            }
        }
    }

    (l_tris, r_tris, l_pts, r_pts)
}

/// CoACD / V-HACD-style recursive concavity-guided convex collision hull decomposition.
/// Greedily splits the most concave partition along the cut plane that maximizes convex hull
/// volume reduction until `hulls <= max_hulls` and `concavity <= max_concavity`.
pub fn decompose_convex_hulls(
    mesh: &Mesh,
    max_hulls: usize,
    max_concavity: f64,
    max_verts_per_hull: usize,
) -> HullReport {
    let max_hulls = max_hulls.clamp(1, 64);
    let mesh_vol = mesh.signed_volume().abs();
    if mesh.tris.len() < 4 {
        return HullReport {
            hulls: Vec::new(),
            total_hull_volume: 0.0,
            mesh_volume: mesh_vol,
            concavity_ratio: 0.0,
            max_verts_per_hull: 0,
        };
    }

    struct Part {
        tri_indices: Vec<usize>,
        _pts: Vec<Vec3>,
        hull: ConvexHull,
    }

    let all_tris: Vec<usize> = (0..mesh.tris.len()).collect();
    let Some(root_hull) = compute_convex_hull(&mesh.verts, max_verts_per_hull, "UCX_01") else {
        return HullReport {
            hulls: Vec::new(),
            total_hull_volume: 0.0,
            mesh_volume: mesh_vol,
            concavity_ratio: 0.0,
            max_verts_per_hull: 0,
        };
    };

    let mut parts: Vec<Part> = vec![Part {
        tri_indices: all_tris,
        _pts: mesh.verts.clone(),
        hull: root_hull,
    }];

    // Greedy CoACD-style splitting loop: always pick the split across all current parts that
    // achieves the largest reduction in total convex-hull excess volume!
    while parts.len() < max_hulls {
        let total_hv: f64 = parts.iter().map(|p| p.hull.volume).sum();
        let cur_concavity = if total_hv > 1e-9 && mesh_vol > 1e-9 {
            ((total_hv - mesh_vol) / total_hv).max(0.0)
        } else {
            0.0
        };
        if cur_concavity <= max_concavity {
            break;
        }

        let mut best_gain = 1e-5 * total_hv;
        let mut best_choice: Option<(usize, Part, Part)> = None;

        for (pi, part) in parts.iter().enumerate() {
            if part.tri_indices.len() < 8 {
                continue;
            }
            let bb = part.hull.aabb;
            let sz = bb.size();
            for axis in 0..3 {
                let span = sz.get(axis);
                if span < 1e-4 {
                    continue;
                }
                let lo = bb.min.get(axis);
                // Probe 7 candidate split positions along this axis
                for &frac in &[0.15, 0.25, 0.375, 0.50, 0.625, 0.75, 0.85] {
                    let cut = lo + span * frac;
                    let (lt, rt, lp, rp) = split_by_plane(mesh, &part.tri_indices, axis, cut);
                    if lt.len() < 4 || rt.len() < 4 || lp.len() < 4 || rp.len() < 4 {
                        continue;
                    }
                    let Some(lh) = compute_convex_hull(&lp, max_verts_per_hull, "tmp_l") else { continue };
                    let Some(rh) = compute_convex_hull(&rp, max_verts_per_hull, "tmp_r") else { continue };
                    let gain = part.hull.volume - (lh.volume + rh.volume);
                    if gain > best_gain {
                        best_gain = gain;
                        best_choice = Some((
                            pi,
                            Part { tri_indices: lt, _pts: lp, hull: lh },
                            Part { tri_indices: rt, _pts: rp, hull: rh },
                        ));
                    }
                }
            }
        }

        if let Some((pi, left, right)) = best_choice {
            parts.swap_remove(pi);
            parts.push(left);
            parts.push(right);
        } else {
            break;
        }
    }

    // Sort hulls deterministically by centroid and name `UCX_<name>_01..`
    parts.sort_by(|a, b| {
        let ca = a.hull.aabb.center();
        let cb = b.hull.aabb.center();
        ca.x.partial_cmp(&cb.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ca.z.partial_cmp(&cb.z).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut hulls = Vec::with_capacity(parts.len());
    let mut total_hull_volume = 0.0;
    let mut max_v = 0usize;
    for (idx, mut part) in parts.into_iter().enumerate() {
        part.hull.name = format!("UCX_{}_{:02}", mesh.name, idx + 1);
        total_hull_volume += part.hull.volume;
        max_v = max_v.max(part.hull.verts.len());
        hulls.push(part.hull);
    }

    let concavity_ratio = if total_hull_volume > 1e-9 && mesh_vol > 1e-9 {
        ((total_hull_volume - mesh_vol) / total_hull_volume).max(0.0)
    } else {
        0.0
    };

    HullReport {
        hulls,
        total_hull_volume,
        mesh_volume: mesh_vol,
        concavity_ratio,
        max_verts_per_hull: max_v,
    }
}
